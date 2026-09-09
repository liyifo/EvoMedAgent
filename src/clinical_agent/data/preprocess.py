from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from clinical_agent.llm.client import LLMClient
from clinical_agent.llm.prompt_catalog import load_prompt


DatasetName = Literal["MIMIC-III", "MIMIC-IV"]
SAFE_NOTE_SECTIONS = (
    "chief complaint",
    "history of present illness",
    "past medical history",
    "family history",
    "allergies",
    "medication history",
)
SECTION_ALIASES = {
    "chief complaint": ("chief complaint", "reason for admission"),
    "history of present illness": (
        "history of present illness",
        "history of the present illness",
        "history of presenting illness",
    ),
    "past medical history": (
        "past medical history",
        "previous medical history",
        "prior medical history",
    ),
    "family history": ("family history",),
    "allergies": ("allergies", "allergy"),
    "medication history": (
        "medications on admission",
        "admission medications",
        "home medications",
        "medications prior to admission",
    ),
}
ALIAS_TO_SECTION = {
    alias: section for section, aliases in SECTION_ALIASES.items() for alias in aliases
}
HEADING = re.compile(
    r"(?m)^[ \t]*(?P<title>[A-Za-z][A-Za-z0-9 /&()#,_'.-]{1,80})[ \t]*:[ \t]*"
)


@dataclass
class Vocabulary:
    idx2word: dict[int, str] = field(default_factory=dict)
    word2idx: dict[str, int] = field(default_factory=dict)

    def add_many(self, values: Iterable[str]) -> None:
        for value in values:
            value = str(value).strip()
            if value and value not in self.word2idx:
                index = len(self.word2idx)
                self.word2idx[value] = index
                self.idx2word[index] = value


@dataclass(frozen=True)
class PreparedVisit:
    subject_id: int
    hadm_id: int
    admit_time: pd.Timestamp
    diagnoses: tuple[str, ...]
    diagnosis_codes: tuple[tuple[str, int], ...]
    procedures: tuple[str, ...]
    procedure_codes: tuple[tuple[str, int], ...]
    medications: tuple[str, ...]
    labs: tuple[str, ...]
    note_sections: dict[str, str]
    gender: str
    age: int


class NoteSummary(BaseModel):
    """Strict allow-list for information retained from a discharge note."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    chief_complaint: str = Field(default="", alias="chief complaint")
    history_of_present_illness: str = Field(
        default="", alias="history of present illness"
    )
    past_medical_history: str = Field(default="", alias="past medical history")
    family_history: str = Field(default="", alias="family history")
    allergies: str = ""
    medication_history: str = Field(default="", alias="medication history")


def _read(path: Path, *, usecols: list[str] | None = None, dtype: Any = None) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required MIMIC table is missing: {path}")
    frame = pd.read_csv(path, usecols=usecols, dtype=dtype, low_memory=False)
    frame.columns = [str(column).casefold() for column in frame.columns]
    return frame


def _table(root: Path, *candidates: str) -> Path:
    for candidate in candidates:
        path = root / candidate
        if path.is_file():
            return path
    raise FileNotFoundError(
        "Could not locate a required table. Tried: "
        + ", ".join(str(root / candidate) for candidate in candidates)
    )


def _normalize_icd(code: Any, version: int, *, diagnosis: bool) -> str:
    text = str(code).strip().replace(".", "")
    if version != 9:
        return text
    if diagnosis:
        split = 4 if text.startswith("E") else 3
    else:
        split = 2
    return text if len(text) <= split else f"{text[:split]}.{text[split:]}"


def _load_medication_mapping(path: Path) -> dict[str, tuple[str, ...]]:
    frame = pd.read_csv(path, low_memory=False)
    normalized_columns = {str(column).casefold(): column for column in frame.columns}
    raw_column = next(
        (
            normalized_columns[name]
            for name in ("raw_name", "mimic_original", "source_name")
            if name in normalized_columns
        ),
        None,
    )
    name_column = next(
        (
            normalized_columns[name]
            for name in ("standardized_name", "drugbank_names", "drug_name")
            if name in normalized_columns
        ),
        None,
    )
    if raw_column is None or name_column is None:
        raise ValueError(
            "Medication mapping requires raw_name/MIMIC_Original and "
            "standardized_name/DrugBank_Names columns."
        )
    result: dict[str, tuple[str, ...]] = {}
    for row in frame[[raw_column, name_column]].dropna().itertuples(index=False, name=None):
        raw_name, standardized = str(row[0]).strip().casefold(), str(row[1])
        values = tuple(dict.fromkeys(value.strip() for value in standardized.split("|") if value.strip()))
        if raw_name and values:
            result[raw_name] = values
    if not result:
        raise ValueError("Medication mapping contains no usable rows.")
    return result


def _extract_sections(note: Any, *, max_chars: int = 6000) -> dict[str, str]:
    if not isinstance(note, str) or not note.strip():
        return {}
    headings = list(HEADING.finditer(note))
    sections: dict[str, str] = {}
    for index, heading in enumerate(headings):
        title = " ".join(heading.group("title").casefold().split())
        canonical = ALIAS_TO_SECTION.get(title)
        if canonical is None or canonical in sections:
            continue
        stop = headings[index + 1].start() if index + 1 < len(headings) else len(note)
        value = " ".join(note[heading.end() : stop].split()).strip()
        if value:
            sections[canonical] = value[:max_chars].rstrip()
    return sections


def _format_sections(sections: dict[str, str]) -> str:
    return "\n".join(
        f"{name.title()}: {sections[name]}" for name in SAFE_NOTE_SECTIONS if sections.get(name)
    )


def _load_note_table(dataset: DatasetName, root: Path) -> pd.DataFrame:
    if dataset == "MIMIC-III":
        notes = _read(
            _table(root, "NOTEEVENTS.csv", "NOTEEVENTS.csv.gz"),
            usecols=["SUBJECT_ID", "HADM_ID", "CATEGORY", "ISERROR", "TEXT"],
        )
        notes = notes[
            notes["category"].astype(str).str.casefold().eq("discharge summary")
            & ~notes["iserror"].astype(str).eq("1")
        ]
    else:
        notes = _read(
            _table(root, "note/discharge.csv.gz", "note/discharge.csv"),
            usecols=["subject_id", "hadm_id", "text"],
        )
    notes = notes.dropna(subset=["subject_id", "hadm_id", "text"])
    return (
        notes.groupby(["subject_id", "hadm_id"], sort=False)["text"]
        .agg("\n".join)
        .reset_index()
    )


def _load_medications(
    dataset: DatasetName,
    root: Path,
    mapping: dict[str, tuple[str, ...]],
) -> pd.DataFrame:
    if dataset == "MIMIC-III":
        frame = _read(
            _table(root, "PRESCRIPTIONS.csv", "PRESCRIPTIONS.csv.gz"),
            usecols=["SUBJECT_ID", "HADM_ID", "DRUG_TYPE", "DRUG_NAME_GENERIC", "STARTDATE"],
        )
        frame = frame[frame["drug_type"].astype(str).str.upper().eq("MAIN")]
        raw_name, start_column = "drug_name_generic", "startdate"
    else:
        frame = _read(
            _table(root, "hosp/prescriptions.csv.gz", "hosp/prescriptions.csv"),
            usecols=["subject_id", "hadm_id", "drug_type", "drug", "starttime"],
        )
        frame = frame[frame["drug_type"].astype(str).str.upper().eq("MAIN")]
        raw_name, start_column = "drug", "starttime"
    frame = frame.dropna(subset=["subject_id", "hadm_id", raw_name])
    rows: list[dict[str, Any]] = []
    for row in frame[["subject_id", "hadm_id", raw_name, start_column]].itertuples(
        index=False, name=None
    ):
        names = mapping.get(str(row[2]).strip().casefold(), ())
        for name in names:
            rows.append(
                {
                    "subject_id": int(row[0]),
                    "hadm_id": int(row[1]),
                    "medication": name,
                    "start_time": pd.to_datetime(row[3], errors="coerce"),
                }
            )
    if not rows:
        raise ValueError("No prescription rows matched the supplied medication mapping.")
    return pd.DataFrame(rows).drop_duplicates()


def _load_codes(dataset: DatasetName, root: Path, *, diagnosis: bool) -> pd.DataFrame:
    if dataset == "MIMIC-III":
        source_name = "DIAGNOSES_ICD" if diagnosis else "PROCEDURES_ICD"
        dictionary_name = "D_ICD_DIAGNOSES" if diagnosis else "D_ICD_PROCEDURES"
        source = _read(
            _table(root, f"{source_name}.csv", f"{source_name}.csv.gz"),
            usecols=["SUBJECT_ID", "HADM_ID", "SEQ_NUM", "ICD9_CODE"],
        ).rename(columns={"icd9_code": "code"})
        source["version"] = 9
        dictionary = _read(
            _table(root, f"{dictionary_name}.csv", f"{dictionary_name}.csv.gz"),
            usecols=["ICD9_CODE", "LONG_TITLE"],
        ).rename(columns={"icd9_code": "code"})
        dictionary["version"] = 9
    else:
        source_name = "diagnoses_icd" if diagnosis else "procedures_icd"
        dictionary_name = "d_icd_diagnoses" if diagnosis else "d_icd_procedures"
        columns = ["subject_id", "hadm_id", "seq_num", "icd_code", "icd_version"]
        if not diagnosis:
            columns.append("chartdate")
        source = _read(
            _table(root, f"hosp/{source_name}.csv.gz", f"hosp/{source_name}.csv"),
            usecols=columns,
        ).rename(columns={"icd_code": "code", "icd_version": "version"})
        dictionary = _read(
            _table(root, f"hosp/{dictionary_name}.csv.gz", f"hosp/{dictionary_name}.csv"),
            usecols=["icd_code", "icd_version", "long_title"],
        ).rename(columns={"icd_code": "code", "icd_version": "version"})
    source = source.dropna(subset=["subject_id", "hadm_id", "code", "version"])
    source["code"] = source["code"].astype(str)
    source["version"] = source["version"].astype(int)
    dictionary["code"] = dictionary["code"].astype(str)
    dictionary["version"] = dictionary["version"].astype(int)
    source = source.merge(
        dictionary[["code", "version", "long_title"]].drop_duplicates(),
        on=["code", "version"],
        how="left",
    )
    source["description"] = source["long_title"].fillna(source["code"])
    source["normalized_code"] = [
        _normalize_icd(code, version, diagnosis=diagnosis)
        for code, version in zip(source["code"], source["version"], strict=True)
    ]
    return source[
        ["subject_id", "hadm_id", "seq_num", "description", "normalized_code", "version"]
    ].sort_values(["subject_id", "hadm_id", "seq_num"])


def _load_demographics(dataset: DatasetName, root: Path) -> pd.DataFrame:
    if dataset == "MIMIC-III":
        admissions = _read(
            _table(root, "ADMISSIONS.csv", "ADMISSIONS.csv.gz"),
            usecols=["SUBJECT_ID", "HADM_ID", "ADMITTIME"],
        ).rename(columns={"admittime": "admit_time"})
        patients = _read(
            _table(root, "PATIENTS.csv", "PATIENTS.csv.gz"),
            usecols=["SUBJECT_ID", "GENDER", "DOB"],
        )
        merged = admissions.merge(patients, on="subject_id", how="inner")
        merged["admit_time"] = pd.to_datetime(merged["admit_time"], errors="coerce")
        merged["dob"] = pd.to_datetime(merged["dob"], errors="coerce")
        merged["age"] = (merged["admit_time"] - merged["dob"]).dt.days.div(365.2425)
    else:
        admissions = _read(
            _table(root, "hosp/admissions.csv.gz", "hosp/admissions.csv"),
            usecols=["subject_id", "hadm_id", "admittime"],
        ).rename(columns={"admittime": "admit_time"})
        patients = _read(
            _table(root, "hosp/patients.csv.gz", "hosp/patients.csv"),
            usecols=["subject_id", "gender", "anchor_age", "anchor_year"],
        )
        merged = admissions.merge(patients, on="subject_id", how="inner")
        merged["admit_time"] = pd.to_datetime(merged["admit_time"], errors="coerce")
        merged["age"] = merged["anchor_age"] + (
            merged["admit_time"].dt.year - merged["anchor_year"]
        )
    merged = merged.dropna(subset=["subject_id", "hadm_id", "admit_time", "age"])
    merged["age"] = merged["age"].round().clip(lower=0, upper=91).astype(int)
    merged["gender"] = merged["gender"].map({"F": "female", "M": "male"}).fillna(
        merged["gender"].astype(str).str.casefold()
    )
    return merged[["subject_id", "hadm_id", "admit_time", "gender", "age"]].drop_duplicates(
        ["subject_id", "hadm_id"]
    )


def _load_labs(
    dataset: DatasetName,
    root: Path,
    medications: pd.DataFrame,
    *,
    lab_window: Literal["all", "pre-medication-48h"],
) -> pd.DataFrame:
    if dataset == "MIMIC-III":
        labs = _read(
            _table(root, "LABEVENTS.csv", "LABEVENTS.csv.gz"),
            usecols=[
                "SUBJECT_ID", "HADM_ID", "ITEMID", "CHARTTIME", "VALUE", "VALUENUM",
                "VALUEUOM", "FLAG",
            ],
        )
        items = _read(
            _table(root, "D_LABITEMS.csv", "D_LABITEMS.csv.gz"),
            usecols=["ITEMID", "LABEL"],
        )
    else:
        labs = _read(
            _table(root, "hosp/labevents.csv.gz", "hosp/labevents.csv"),
            usecols=[
                "subject_id", "hadm_id", "itemid", "charttime", "value", "valuenum",
                "valueuom", "flag",
            ],
        )
        items = _read(
            _table(root, "hosp/d_labitems.csv.gz", "hosp/d_labitems.csv"),
            usecols=["itemid", "label"],
        )
    labs = labs.merge(items, on="itemid", how="inner")
    labs = labs.dropna(subset=["subject_id", "hadm_id", "itemid", "charttime", "label"])
    labs = labs[labs["flag"].astype(str).str.casefold().eq("abnormal")].copy()
    labs["charttime"] = pd.to_datetime(labs["charttime"], errors="coerce")
    labs = labs.dropna(subset=["charttime"])
    if lab_window == "pre-medication-48h":
        times = (
            medications.dropna(subset=["start_time"])
            .groupby(["subject_id", "hadm_id"])["start_time"]
            .apply(lambda values: np.sort(values.values.astype("datetime64[ns]")))
            .to_dict()
        )

        def eligible(row: pd.Series) -> bool:
            starts = times.get((int(row["subject_id"]), int(row["hadm_id"])))
            if starts is None or not len(starts):
                return False
            chart = np.datetime64(row["charttime"])
            position = np.searchsorted(starts, chart, side="left")
            return position < len(starts) and starts[position] <= chart + np.timedelta64(48, "h")

        labs = labs[labs.apply(eligible, axis=1)]
    labs = labs.sort_values(["subject_id", "hadm_id", "charttime"]).drop_duplicates(
        ["subject_id", "hadm_id", "itemid"], keep="first"
    )

    def format_lab(row: pd.Series) -> str:
        raw = str(row["value"]).strip() if pd.notna(row["value"]) else ""
        if not raw or raw == "___":
            raw = f"{float(row['valuenum']):g}" if pd.notna(row["valuenum"]) else "abnormal"
        unit = f" {row['valueuom']}" if pd.notna(row["valueuom"]) else ""
        return f"{row['label']}: {raw}{unit}"

    labs["lab"] = labs.apply(format_lab, axis=1)
    return labs[["subject_id", "hadm_id", "lab"]]


def _group_values(frame: pd.DataFrame, value: str) -> dict[tuple[int, int], tuple[Any, ...]]:
    return {
        (int(subject), int(hadm)): tuple(dict.fromkeys(values))
        for (subject, hadm), values in frame.groupby(["subject_id", "hadm_id"])[value]
    }


def _group_clinical_codes(
    frame: pd.DataFrame,
) -> tuple[
    dict[tuple[int, int], tuple[str, ...]],
    dict[tuple[int, int], tuple[tuple[str, int], ...]],
]:
    descriptions: dict[tuple[int, int], tuple[str, ...]] = {}
    codes: dict[tuple[int, int], tuple[tuple[str, int], ...]] = {}
    for raw_key, group in frame.groupby(["subject_id", "hadm_id"], sort=False):
        key = (int(raw_key[0]), int(raw_key[1]))
        seen: set[tuple[str, int]] = set()
        paired: list[tuple[str, tuple[str, int]]] = []
        for row in group.itertuples(index=False):
            code = (str(row.normalized_code), int(row.version))
            if code in seen:
                continue
            seen.add(code)
            paired.append((str(row.description), code))
        descriptions[key] = tuple(description for description, _code in paired)
        codes[key] = tuple(code for _description, code in paired)
    return descriptions, codes


def _prepare_visits(
    dataset: DatasetName,
    root: Path,
    medication_mapping: Path,
    *,
    lab_window: Literal["all", "pre-medication-48h"],
    icu_only: bool,
) -> list[PreparedVisit]:
    mapping = _load_medication_mapping(medication_mapping)
    medications = _load_medications(dataset, root, mapping)
    diagnoses = _load_codes(dataset, root, diagnosis=True)
    procedures = _load_codes(dataset, root, diagnosis=False)
    demographics = _load_demographics(dataset, root)
    notes = _load_note_table(dataset, root)
    labs = _load_labs(dataset, root, medications, lab_window=lab_window)

    allowed_visits: set[tuple[int, int]] | None = None
    if dataset == "MIMIC-IV" and icu_only:
        stays = _read(
            _table(root, "icu/icustays.csv.gz", "icu/icustays.csv"),
            usecols=["subject_id", "hadm_id"],
        ).dropna()
        allowed_visits = {
            (int(row.subject_id), int(row.hadm_id)) for row in stays.itertuples(index=False)
        }

    meds_by_visit = _group_values(medications, "medication")
    diag_by_visit, diag_codes_by_visit = _group_clinical_codes(diagnoses)
    proc_by_visit, proc_codes_by_visit = _group_clinical_codes(procedures)
    labs_by_visit = _group_values(labs, "lab")
    note_by_visit = {
        (int(row.subject_id), int(row.hadm_id)): _extract_sections(row.text)
        for row in notes.itertuples(index=False)
    }

    visits: list[PreparedVisit] = []
    for row in demographics.itertuples(index=False):
        key = (int(row.subject_id), int(row.hadm_id))
        if allowed_visits is not None and key not in allowed_visits:
            continue
        medications_for_visit = meds_by_visit.get(key, ())
        diagnoses_for_visit = diag_by_visit.get(key, ())
        procedures_for_visit = proc_by_visit.get(key, ())
        if not medications_for_visit or not (diagnoses_for_visit or procedures_for_visit):
            continue
        visits.append(
            PreparedVisit(
                subject_id=key[0],
                hadm_id=key[1],
                admit_time=row.admit_time,
                diagnoses=tuple(str(value) for value in diagnoses_for_visit),
                diagnosis_codes=diag_codes_by_visit.get(key, ()),
                procedures=tuple(str(value) for value in procedures_for_visit),
                procedure_codes=proc_codes_by_visit.get(key, ()),
                medications=tuple(str(value) for value in medications_for_visit),
                labs=tuple(str(value) for value in labs_by_visit.get(key, ())),
                note_sections=note_by_visit.get(key, {}),
                gender=str(row.gender),
                age=int(row.age),
            )
        )
    return visits


class NoteSummarizer:
    def __init__(
        self, *, prompt_path: Path | None, cache_path: Path, workers: int
    ) -> None:
        self.client = LLMClient()
        self.system_prompt = (
            prompt_path.read_text(encoding="utf-8").strip()
            if prompt_path is not None
            else load_prompt("data/note_summary.md")
        )
        self.cache_path = cache_path
        self.workers = workers
        self.cache = self._load_cache()

    def _load_cache(self) -> dict[str, dict[str, str]]:
        if not self.cache_path.is_file():
            return {}
        return {
            str(item["key"]): dict(item["summary"])
            for line in self.cache_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and isinstance((item := json.loads(line)).get("summary"), dict)
        }

    def summarize_all(self, values: list[dict[str, str]]) -> list[dict[str, str]]:
        result: list[dict[str, str] | None] = [None] * len(values)
        pending: dict[Any, tuple[int, str]] = {}
        with ThreadPoolExecutor(max_workers=self.workers) as executor:
            for index, sections in enumerate(values):
                key = hashlib.sha256(
                    json.dumps(sections, sort_keys=True).encode("utf-8")
                ).hexdigest()
                if key in self.cache:
                    result[index] = self.cache[key]
                else:
                    pending[executor.submit(self._summarize_one, sections)] = (index, key)
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a", encoding="utf-8") as cache_file:
                for future in as_completed(pending):
                    index, key = pending[future]
                    summary = future.result()
                    result[index] = summary
                    cache_file.write(json.dumps({"key": key, "summary": summary}) + "\n")
                    cache_file.flush()
        return [value or {} for value in result]

    def _summarize_one(self, sections: dict[str, str]) -> dict[str, str]:
        response = self.client.generate_structured(
            self.system_prompt,
            json.dumps(sections, ensure_ascii=True),
            NoteSummary,
        )
        payload = response.model_dump(by_alias=True)
        return {
            section: str(payload.get(section, "")).strip()
            for section in SAFE_NOTE_SECTIONS
            if str(payload.get(section, "")).strip()
        }


def _patient_records(
    visits: list[PreparedVisit],
    *,
    min_visits: int,
    note_mode: Literal["extract", "llm"],
    note_summarizer: NoteSummarizer | None,
) -> list[list[dict[str, Any]]]:
    by_patient: dict[int, list[PreparedVisit]] = {}
    for visit in visits:
        by_patient.setdefault(visit.subject_id, []).append(visit)
    retained: list[list[PreparedVisit]] = []
    for patient_visits in by_patient.values():
        ordered = sorted(patient_visits, key=lambda value: value.admit_time)
        last_note = next(
            (index for index in range(len(ordered) - 1, -1, -1) if ordered[index].note_sections),
            -1,
        )
        if last_note + 1 >= min_visits:
            retained.append(ordered[: last_note + 1])
    retained.sort(key=lambda values: (values[0].subject_id, values[0].admit_time))

    summaries = [visit.note_sections for patient in retained for visit in patient]
    if note_mode == "llm":
        assert note_summarizer is not None
        summaries = note_summarizer.summarize_all(summaries)
    iterator = iter(summaries)
    records: list[list[dict[str, Any]]] = []
    for patient in retained:
        record: list[dict[str, Any]] = []
        for visit in patient:
            sections = next(iterator)
            record.append(
                {
                    "diagnoses": list(visit.diagnoses),
                    "diagnosis_codes": [list(value) for value in visit.diagnosis_codes],
                    "procedures": list(visit.procedures),
                    "procedure_codes": [list(value) for value in visit.procedure_codes],
                    "medications": list(visit.medications),
                    "original_note": _format_sections(sections),
                    "summary": sections,
                    "demographics": {"gender": visit.gender, "age": visit.age},
                    "labs": list(visit.labs),
                }
            )
        records.append(record)
    return records


def _write_artifacts(
    records: list[list[dict[str, Any]]],
    output_dir: Path,
    ddi_path: Path,
    *,
    dataset: DatasetName,
    lab_window: str,
    note_mode: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    records_path = output_dir / "records_final_final.jsonl"
    with records_path.open("w", encoding="utf-8") as handle:
        for patient in records:
            handle.write(json.dumps(patient, ensure_ascii=True, separators=(",", ":")) + "\n")

    diag_voc, med_voc, proc_voc = Vocabulary(), Vocabulary(), Vocabulary()
    for patient in records:
        for visit in patient:
            diag_voc.add_many(value[0] for value in visit["diagnosis_codes"])
            med_voc.add_many(visit["medications"])
            proc_voc.add_many(value[0] for value in visit["procedure_codes"])
    with (output_dir / "voc_final.pkl").open("wb") as handle:
        pickle.dump({"diag_voc": diag_voc, "med_voc": med_voc, "pro_voc": proc_voc}, handle)

    size = len(med_voc.word2idx)
    count = len(records)
    train_end, validation_end = int(count * 0.66), int(count * 0.83)
    ehr = np.zeros((size, size), dtype=np.int64)
    for patient in records[:train_end]:
        for visit in patient:
            indices = [med_voc.word2idx[name] for name in visit["medications"]]
            for left_position, left in enumerate(indices):
                for right in indices[left_position + 1 :]:
                    ehr[left, right] += 1
                    ehr[right, left] += 1
    with (output_dir / "ehr_adj_final.pkl").open("wb") as handle:
        pickle.dump(ehr, handle)

    ddi = np.zeros((size, size), dtype=np.int8)
    interactions = pd.read_csv(ddi_path, low_memory=False)
    columns = {str(column).casefold(): column for column in interactions.columns}
    left_column = columns.get("drug1_name") or columns.get("drug_a")
    right_column = columns.get("drug2_name") or columns.get("drug_b")
    if left_column is None or right_column is None:
        raise ValueError("DDI CSV requires drug1_name and drug2_name columns.")
    normalized_vocabulary = {name.casefold(): index for name, index in med_voc.word2idx.items()}
    for left_name, right_name in interactions[[left_column, right_column]].dropna().itertuples(
        index=False, name=None
    ):
        left = normalized_vocabulary.get(str(left_name).strip().casefold())
        right = normalized_vocabulary.get(str(right_name).strip().casefold())
        if left is not None and right is not None and left != right:
            ddi[left, right] = ddi[right, left] = 1
    with (output_dir / "ddi_A_final.pkl").open("wb") as handle:
        pickle.dump(ddi, handle)

    manifest = {
        "format_version": 1,
        "dataset": dataset,
        "patient_count": count,
        "visit_count": sum(len(patient) for patient in records),
        "vocabulary": {
            "diagnoses": len(diag_voc.word2idx),
            "procedures": len(proc_voc.word2idx),
            "medications": len(med_voc.word2idx),
        },
        "split_indices": {
            "train": [0, train_end],
            "validation": [train_end, validation_end],
            "test": [validation_end, count],
        },
        "lab_window": lab_window,
        "note_mode": note_mode,
        "ehr_adjacency_split": "train",
        "contains_raw_patient_identifiers": False,
        "records_sha256": hashlib.sha256(records_path.read_bytes()).hexdigest(),
    }
    (output_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build the label-safe EvoMedAgent benchmark files from credentialed MIMIC data."
    )
    parser.add_argument("--dataset", choices=("MIMIC-III", "MIMIC-IV"), required=True)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--medication-mapping", type=Path, required=True)
    parser.add_argument("--ddi-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-visits", type=int, default=2)
    parser.add_argument(
        "--lab-window",
        choices=("all", "pre-medication-48h"),
        default="all",
        help="Use all abnormal visit labs or the legacy 48-hour pre-prescription windows.",
    )
    parser.add_argument("--note-mode", choices=("extract", "llm"), default="extract")
    parser.add_argument("--note-workers", type=int, default=8)
    parser.add_argument(
        "--note-prompt",
        type=Path,
        default=None,
        help="Optional override for the packaged safe-note summarization contract.",
    )
    parser.add_argument("--note-cache", type=Path, default=Path("outputs/note_summary_cache.jsonl"))
    parser.add_argument(
        "--icu-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="For MIMIC-IV, retain admissions represented in icustays.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.min_visits < 1 or args.note_workers < 1:
        raise SystemExit("--min-visits and --note-workers must be positive")
    visits = _prepare_visits(
        args.dataset,
        args.raw_dir,
        args.medication_mapping,
        lab_window=args.lab_window,
        icu_only=args.icu_only,
    )
    summarizer = (
        NoteSummarizer(
            prompt_path=args.note_prompt,
            cache_path=args.note_cache,
            workers=args.note_workers,
        )
        if args.note_mode == "llm"
        else None
    )
    records = _patient_records(
        visits,
        min_visits=args.min_visits,
        note_mode=args.note_mode,
        note_summarizer=summarizer,
    )
    if not records:
        raise SystemExit("No patients satisfied the cohort criteria.")
    _write_artifacts(
        records,
        args.output_dir,
        args.ddi_csv,
        dataset=args.dataset,
        lab_window=args.lab_window,
        note_mode=args.note_mode,
    )
    print(f"Prepared {len(records):,} patients in {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

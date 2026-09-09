from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from clinical_agent.data.preprocess import _extract_sections, main


def _write_csv(root: Path, name: str, rows: list[dict[str, object]]) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def test_note_extraction_is_an_explicit_allow_list() -> None:
    sections = _extract_sections(
        "Chief Complaint: cough\n"
        "History of Present Illness: symptoms before admission\n"
        "Hospital Course: received Hidden Future Drug\n"
        "Discharge Medications: Hidden Label\n"
        "Allergies: none"
    )

    assert sections == {
        "chief complaint": "cough",
        "history of present illness": "symptoms before admission",
        "allergies": "none",
    }
    assert "Hidden" not in json.dumps(sections)


def test_mimic_iii_builder_emits_anonymous_reproducible_artifacts(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    admissions = [
        {"SUBJECT_ID": 99, "HADM_ID": 101, "ADMITTIME": "2010-01-01"},
        {"SUBJECT_ID": 99, "HADM_ID": 102, "ADMITTIME": "2012-01-01"},
    ]
    _write_csv(raw, "ADMISSIONS.csv", admissions)
    _write_csv(
        raw,
        "PATIENTS.csv",
        [{"SUBJECT_ID": 99, "GENDER": "F", "DOB": "1970-01-01"}],
    )
    _write_csv(
        raw,
        "PRESCRIPTIONS.csv",
        [
            {
                "SUBJECT_ID": 99,
                "HADM_ID": hadm,
                "DRUG_TYPE": "MAIN",
                "DRUG_NAME_GENERIC": drug,
                "STARTDATE": start,
            }
            for hadm, drug, start in (
                (101, "raw a", "2010-01-03"),
                (102, "raw a", "2012-01-03"),
                (102, "raw b", "2012-01-04"),
            )
        ],
    )
    _write_csv(
        raw,
        "DIAGNOSES_ICD.csv",
        [
            {"SUBJECT_ID": 99, "HADM_ID": hadm, "SEQ_NUM": 1, "ICD9_CODE": code}
            for hadm, code in ((101, "25000"), (102, "4019"))
        ],
    )
    _write_csv(
        raw,
        "D_ICD_DIAGNOSES.csv",
        [
            {"ICD9_CODE": "25000", "LONG_TITLE": "Synthetic diagnosis A"},
            {"ICD9_CODE": "4019", "LONG_TITLE": "Synthetic diagnosis B"},
        ],
    )
    _write_csv(
        raw,
        "PROCEDURES_ICD.csv",
        [
            {"SUBJECT_ID": 99, "HADM_ID": hadm, "SEQ_NUM": 1, "ICD9_CODE": "9901"}
            for hadm in (101, 102)
        ],
    )
    _write_csv(
        raw,
        "D_ICD_PROCEDURES.csv",
        [{"ICD9_CODE": "9901", "LONG_TITLE": "Synthetic procedure"}],
    )
    _write_csv(
        raw,
        "NOTEEVENTS.csv",
        [
            {
                "SUBJECT_ID": 99,
                "HADM_ID": hadm,
                "CATEGORY": "Discharge summary",
                "ISERROR": 0,
                "TEXT": "Chief Complaint: synthetic complaint\nHospital Course: future text\nAllergies: none",
            }
            for hadm in (101, 102)
        ],
    )
    _write_csv(
        raw,
        "LABEVENTS.csv",
        [
            {
                "SUBJECT_ID": 99,
                "HADM_ID": hadm,
                "ITEMID": 7,
                "CHARTTIME": chart,
                "VALUE": "12",
                "VALUENUM": 12,
                "VALUEUOM": "unit",
                "FLAG": "abnormal",
            }
            for hadm, chart in ((101, "2010-01-02"), (102, "2012-01-02"))
        ],
    )
    _write_csv(raw, "D_LABITEMS.csv", [{"ITEMID": 7, "LABEL": "Synthetic lab"}])
    mapping = tmp_path / "mapping.csv"
    _write_csv(
        tmp_path,
        "mapping.csv",
        [
            {"raw_name": "raw a", "standardized_name": "Example drug A"},
            {"raw_name": "raw b", "standardized_name": "Example drug B"},
        ],
    )
    ddi = tmp_path / "ddi.csv"
    _write_csv(
        tmp_path,
        "ddi.csv",
        [{"drug1_name": "Example drug A", "drug2_name": "Example drug B"}],
    )
    output = tmp_path / "prepared"

    assert main(
        [
            "--dataset",
            "MIMIC-III",
            "--raw-dir",
            str(raw),
            "--medication-mapping",
            str(mapping),
            "--ddi-csv",
            str(ddi),
            "--output-dir",
            str(output),
            "--lab-window",
            "pre-medication-48h",
            "--note-mode",
            "extract",
        ]
    ) == 0

    patients = [json.loads(line) for line in (output / "records_final_final.jsonl").read_text().splitlines()]
    assert len(patients) == 1
    assert len(patients[0]) == 2
    assert patients[0][1]["diagnoses"] == ["Synthetic diagnosis B"]
    assert patients[0][1]["diagnosis_codes"] == [["401.9", 9]]
    assert patients[0][1]["labs"] == ["Synthetic lab: 12 unit"]
    serialized = json.dumps(patients)
    assert "SUBJECT_ID" not in serialized and "HADM_ID" not in serialized
    assert "future text" not in serialized

    with (output / "ddi_A_final.pkl").open("rb") as handle:
        ddi_matrix = np.asarray(pickle.load(handle))
    assert ddi_matrix.tolist() == [[0, 1], [1, 0]]
    manifest = json.loads((output / "dataset_manifest.json").read_text())
    assert manifest["contains_raw_patient_identifiers"] is False
    assert manifest["ehr_adjacency_split"] == "train"
    assert manifest["split_indices"]["train"] == [0, 0]

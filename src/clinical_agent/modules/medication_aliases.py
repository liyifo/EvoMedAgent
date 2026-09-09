from __future__ import annotations

import csv
from functools import lru_cache

from clinical_agent.data.loaders import resolve_records_path


def normalize_medication_name(value: str) -> str:
    return " ".join(str(value).strip().casefold().split())


@lru_cache(maxsize=4)
def medication_alias_rows(
    dataset_name: str,
) -> tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]:
    """Return unambiguous source-name to DrugBank-name mappings for a dataset."""

    dataset_slug = {
        "mimic-iii": "mimic-iii",
        "mimic iii": "mimic-iii",
        "mimic-iv": "mimic-iv",
        "mimic iv": "mimic-iv",
    }.get(normalize_medication_name(dataset_name))
    if dataset_slug is None:
        return ()
    try:
        path = resolve_records_path(
            f"data/{dataset_slug}/mimic_to_drugbank_final.csv"
        )
        method_rank = {
            "Exact_Name": 0,
            "Exact_Prod": 1,
            "Exact_Name_NoSalt": 2,
            "Exact_Syn": 3,
        }
        best_by_alias: dict[str, tuple[int, str, set[tuple[str, ...]]]] = {}
        with path.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                canonical_names = tuple(
                    name.strip()
                    for name in str(row.get("DrugBank_Names") or "").split("|")
                    if name.strip()
                )
                if not canonical_names:
                    continue
                rank = method_rank.get(str(row.get("Match_Method") or ""), 10)
                aliases = _dedupe(
                    [
                        str(row.get(column) or "").strip()
                        for column in ("MIMIC_Original", "Clean_Name")
                        if str(row.get(column) or "").strip()
                    ]
                )
                for alias in aliases:
                    key = normalize_medication_name(alias)
                    previous = best_by_alias.get(key)
                    if previous is None or rank < previous[0]:
                        best_by_alias[key] = (rank, alias, {canonical_names})
                    elif rank == previous[0]:
                        previous[2].add(canonical_names)
        rows = []
        for _rank, alias, target_sets in best_by_alias.values():
            if len(target_sets) == 1:
                rows.append(((alias,), next(iter(target_sets))))
        return tuple(rows)
    except (FileNotFoundError, OSError, csv.Error):
        return ()


def _dedupe(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))

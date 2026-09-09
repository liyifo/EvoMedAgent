# Data contract

`records_final_final.jsonl` contains one JSON array per patient, ordered chronologically. Each visit is a JSON object with these fields:

| Field | Type | Meaning |
|:--|:--|:--|
| `diagnoses` | `list[str]` | Current coded diagnosis descriptions |
| `diagnosis_codes` | `list[[str, int]]` | Normalized ICD code and version |
| `procedures` | `list[str]` | Current coded procedure descriptions |
| `procedure_codes` | `list[[str, int]]` | Normalized ICD code and version |
| `medications` | `list[str]` | Standardized target labels; hidden by prediction-time projection |
| `original_note` | `str` | Six-section pre-treatment projection, never the complete discharge note |
| `summary` | `dict[str, str]` | Extracted/summarized safe note sections |
| `demographics` | `dict` | Age and gender fields used by the benchmark |
| `labs` | `list[str]` | Compact abnormal name/value/unit observations |

No source patient or admission identifier is serialized. The pipeline assigns opaque `patient-<index>` and `visit-<index>` identifiers at runtime.

## Credentialed source tables

The unified builder reads only the following official tables. They stay outside version control.

| MIMIC-III v1.4 | MIMIC-IV |
|:--|:--|
| `ADMISSIONS` | `hosp/admissions` |
| `PATIENTS` | `hosp/patients` |
| `PRESCRIPTIONS` | `hosp/prescriptions` |
| `DIAGNOSES_ICD`, `D_ICD_DIAGNOSES` | `hosp/diagnoses_icd`, `hosp/d_icd_diagnoses` |
| `PROCEDURES_ICD`, `D_ICD_PROCEDURES` | `hosp/procedures_icd`, `hosp/d_icd_procedures` |
| `LABEVENTS`, `D_LABITEMS` | `hosp/labevents`, `hosp/d_labitems` |
| `NOTEEVENTS` | `note/discharge` |
| Not applicable | `icu/icustays` when `--icu-only` is enabled |

The repository publishes the transformation code, this contract, synthetic examples, and CSV schemas. It does **not** publish MIMIC rows, extracted notes, subject/admission identifiers, generated patient artifacts, trained patient representations, DrugBank-derived mappings, or API credentials.

## Required private mappings

The medication mapping accepts either public column names:

```csv
raw_name,standardized_name
```

or the internal compatibility names:

```csv
MIMIC_Original,DrugBank_Names
```

Use `|` to expand a combination product into multiple standardized ingredients. The DDI file must expose `drug1_name,drug2_name`; optional severity and description columns are preserved for the online checker but are not required to build the binary metric adjacency.

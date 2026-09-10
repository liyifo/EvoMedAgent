<div align="center">

# EvoMedAgent

### Auditable Reasoning and Failure-Driven Memory Evolution for Medication Recommendation

**Clinical Decomposition · Unit Reasoning · Evidence Reconciliation · Trace Review**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-Apache--2.0-4c1)](LICENSE)
[![Anonymous](https://img.shields.io/badge/release-anonymous-6f42c1)](#-citation)

[**🌐 Live Anonymous Demo**](https://evomedagent-demo.anonymous-page.workers.dev/)

</div>

> [!IMPORTANT]
> Research software for retrospective experiments only. EvoMedAgent is not a medical device and must not be used for clinical decisions.

## 🧭 Overview

EvoMedAgent is an agentic framework for fine-grained, visit-level medication-set recommendation from longitudinal electronic health records. It combines:

- 🔎 **Auditable reasoning:** every recommendation is linked to a clinical problem unit, supporting evidence, reconciled decision, review finding, and faithful summary.
- 🧠 **Failure-Driven Memory Evolution:** errors on training visits become typed FailureCards, scoped memory proposals, and validated updates.
- 🛡️ **Strict boundaries:** test labels are isolated; medication identities are vocabulary constrained; every changed prediction is reviewed again.

This anonymous release contains the complete method, prompts, schemas, data builders, resumable runners, predictive tools, metrics, and a compact public test suite. It contains no MIMIC records, patient artifacts, credentials, private endpoints, or trained weights.

## 🏆 Results

Held-out patient results using standardized, fine-grained medication names:

| Dataset | Jaccard ↑ | F1 ↑ | DDI ↓ |
|:--|--:|--:|--:|
| MIMIC-III | **48.61** | **64.18** | 7.18 |
| MIMIC-IV | **50.18** | **65.52** | 6.41 |

Values are percentages under the paper protocol. DDI rate is a visit-set interaction proxy, not a measure of confirmed concurrent exposure.

## 🧩 Method

<p align="center">
  <img src="assets/framework.png" alt="EvoMedAgent framework: auditable reasoning pipeline and failure-driven memory evolution" width="100%">
</p>

### Auditable Reasoning Pipeline

The paper defines five coordinated stages implemented by six role contracts:

| Paper role | Purpose | Authority boundary |
|:--|:--|:--|
| **Clinical Decomposition** | Organize the patient state into clinical problem units | No medication selection or tool use |
| **Unit Reasoning** | Produce local medication decisions with uncertainty and provenance | No target labels or drugs outside the candidate boundary |
| **Evidence Reconciliation** | Consolidate local judgments into coherent patient-level decisions | Predictive advice cannot serve as clinical evidence |
| **Trace Review** | Independently assess hard safety, clinical adequacy, and evidence coherence | No direct medication-set modification |
| **Correction** | Apply actionable critiques and repair affected rationales | No unsupported additions or replacements |
| **Faithful Summarization** | Present the final reviewed state and drug-level rationales | No medication addition, deletion, or renaming |

Memory retrieval and deterministic materialization are supporting operators, not additional reasoning stages. The **Pre-reconciliation calibration** and **Post-reconciliation residual** components are advisory predictive tools. They are fitted per dataset on training labels, with configurations and thresholds selected on validation data; Evidence Reconciliation, Trace Review, and Correction retain their paper-defined authority.

### Failure-Driven Memory Evolution

After a training prediction is frozen, the observed set is used to build a CaseCard. Failure attribution maps discrepancies to the narrowest scope:

| Paper failure type | Targeted memory scope |
|:--|:--|
| **Candidate failure** | Candidate memory |
| **Selection failure** | Experiential memory |
| **Safety failure** | Experiential memory |
| **Reasoning failure** | Strategic memory |
| **Decomposition failure** | General heuristic memory |

The four memory layers remain separate: 💊 **Candidate memory**, 📒 **Experiential memory**, 🧭 **Strategic memory**, and 💡 **General heuristic memory**. Memory proposals undergo provenance, scope, and layer-specific Update Validation before incorporation. Test-time memory evolution is disabled.

## 🗂️ Layout

```text
.
├── scripts/                  # Public runners and ARMR adapters
├── src/clinical_agent/
│   ├── calibration/          # Pre-reconciliation calibration and post-reconciliation residual
│   ├── data/                 # MIMIC builders and loaders
│   ├── evolver/              # FailureCards, proposal, validation, commit
│   ├── memory/               # Four scoped stores and retrieval
│   ├── modules/              # Six auditable-reasoning role implementations
│   ├── prompts/              # Reviewable role instructions
│   ├── schemas/              # Strict cross-stage contracts
│   └── workflow/             # Durable checkpoints and resume ledgers
├── data/specs/               # Public input schemas only
├── data/examples/            # Synthetic smoke-test record
├── docs/                     # Data contract and full reproduction guide
└── tests/                    # Small public confidence suite
```

No `configs/` directory is needed. Non-secret examples live in `.env.example` and `api_profiles.example.json`; credentials belong in ignored local files or environment variables.

## ⚙️ Quick Start

```bash
git clone https://github.com/ANONYMOUS/evomedagent.git
cd evomedagent
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev,online-tools]'
cp .env.example .env
cp api_profiles.example.json api_profiles.json
```

Run the zero-cost public checks and synthetic example:

```bash
USE_MOCK_LLM=true PYTHONPATH=src python -B -m pytest -p no:cacheprovider
USE_MOCK_LLM=true PYTHONPATH=src python -B examples/run_mock_case.py \
  --path data/examples/synthetic_records.jsonl \
  --dataset MIMIC-III \
  --index 0
```

## 🧪 Data

MIMIC-III and MIMIC-IV are credentialed PhysioNet resources and are not redistributed. Obtain authorized copies from [MIMIC-III v1.4](https://physionet.org/content/mimiciii/1.4/) or [MIMIC-IV](https://physionet.org/content/mimiciv/), then run the unified builder:

```bash
PYTHONPATH=src python -u scripts/prepare_data.py \
  --dataset MIMIC-III \
  --raw-dir data/raw/mimic-iii \
  --medication-mapping data/private/mimic-iii-medication-mapping.csv \
  --ddi-csv data/private/ddi-pairs.csv \
  --output-dir data/mimic-iii/agent_input \
  --lab-window all \
  --note-mode llm \
  --note-workers 8
```

Use `--dataset MIMIC-IV` and add `--icu-only` for the paper's MIMIC-IV cohort. `--note-mode extract` is a deterministic no-API preprocessing check. The builder removes source identifiers and writes a manifest containing policies, split boundaries, counts, and hashes.

See [docs/DATA.md](docs/DATA.md) for source tables and private mapping schemas.

## 🔑 Configuration

The runtime uses an OpenAI-compatible Chat Completions endpoint. Select a profile from `api_profiles.json` and keep the key in an environment variable:

```bash
export EVOMED_LLM_API_KEY=YOUR_PRIVATE_KEY
export OPENAI_API_PROFILE=paper-model
```

Only use endpoints approved for the data being processed. Local governance and the PhysioNet data-use agreement still apply to de-identified MIMIC data.

## 🚀 Reproduction

The paper workflow has five resumable steps:

1. Perform training-only Bootstrap Initialization.
2. Run the Auditable Reasoning Pipeline and construct CaseCards.
3. Run Failure Attribution, Memory Proposal, and Update Validation.
4. Generate train/validation traces and fit the two predictive tools.
5. Run the held-out test split and calculate Jaccard, F1, DDI, and Avg Med.

Exact MIMIC-III and MIMIC-IV commands, ARMR-based similar-case retrieval setup, artifact paths, and resume behavior are in **[docs/REPRODUCTION.md](docs/REPRODUCTION.md)**. The guide uses three orchestration interfaces: `run_bootstrap.py`, `run_pipeline.py`, and `run_phase2.py`.

## 📏 Metrics

- **Jaccard:** per-visit intersection over union.
- **F1:** per-visit set F1.
- **DDI rate:** interacting predicted pairs divided by all predicted pairs.
- **Avg Med:** mean number of recommended medications per visit.

Predicted names must exactly match the dataset vocabulary. Routes, conditions, explanations, or doses appended to names fail validation instead of being silently normalized.

## 🛡️ Reproducibility

- Patient-level contiguous split: train `66%`, validation `17%`, test `17%`.
- Bootstrap Initialization, Failure-Driven Memory Evolution, ARMR fitting, and predictive-tool fitting use training labels only.
- Validation labels select predictive-tool configurations and thresholds; test labels are metric-only.
- Target-visit medications are removed from prediction-time state and masked in ARMR input.
- Memory, patient representations, and predictive-tool artifacts record dataset, split, hashes, policies, and source provenance.
- Medication-changing actions are schema validated and followed by another review.
- Faithful Summarization preserves the exact reviewed medication set.

Before release, run:

```bash
PYTHONPATH=src python scripts/privacy_check.py .
python -B -m compileall -q src scripts
```

## 📚 Citation

```bibtex
@inproceedings{anonymous2027evomedagent,
  title     = {EvoMedAgent: Auditable Reasoning and Failure-Driven Memory Evolution for Medication Recommendation},
  author    = {Anonymous},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```

## 🙏 Acknowledgements

This project builds on MIMIC-III, MIMIC-IV, PhysioNet, DrugBank/DDInter-derived resources, and ARMR. Consult each upstream resource for access, citation, and licensing terms.

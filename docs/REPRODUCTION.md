# Reproduction guide

This guide reproduces the paper protocol with **training-only learning** and held-out test evaluation. Commands are resumable and use the same interface for MIMIC-III and MIMIC-IV.

## 1. Prepare the environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[online-tools,prior]'
cp .env.example .env
cp api_profiles.example.json api_profiles.json
export EVOMED_LLM_API_KEY=YOUR_PRIVATE_KEY
export OPENAI_API_PROFILE=paper-model
```

Prepare each credentialed dataset as described in [DATA.md](DATA.md). The expected records are:

```text
data/mimic-iii/agent_input/records_final_final.jsonl
data/mimic-iv/agent_input/records_final_final.jsonl
```

## 2. Optional ARMR-based similar-case retrieval

The paper's Similar-Case Retriever uses dataset-specific, training-only ARMR medication-response representations as weak cohort evidence. They are not patient facts or mandatory recommendations. The current-visit medication vector is masked when representations are generated. ARMR source is not vendored because the pinned upstream revision does not declare a license.

```bash
git clone https://github.com/seucoin/armr2.git third_party/armr2
git -C third_party/armr2 checkout c0de843d43a1f2867d45ede836b918abd11a0fda
```

For MIMIC-III:

```bash
PYTHONPATH=src python scripts/prepare_armr_input.py \
  --agent-input-dir data/mimic-iii/agent_input \
  --output-dir outputs/armr/data/mimic-iii

PYTHONPATH=src python scripts/train_armr_prior.py \
  --armr-root third_party/armr2 \
  --data-dir outputs/armr/data/mimic-iii \
  --output outputs/armr/weights/mimic-iii.pth \
  --device cuda:0

PYTHONPATH=src python scripts/extract_armr_logits.py \
  --armr-root third_party/armr2 \
  --data-dir outputs/armr/data/mimic-iii \
  --weights outputs/armr/weights/mimic-iii.pth \
  --output outputs/armr/patient_representations/mimic-iii_logits.pkl \
  --device cuda:0

PYTHONPATH=src python scripts/build_medication_prior_provenance.py \
  --dataset MIMIC-III \
  --pipeline-records data/mimic-iii/agent_input/records_final_final.jsonl \
  --armr-records outputs/armr/data/mimic-iii/records_final.json \
  --vocabulary outputs/armr/data/mimic-iii/voc_final.json \
  --logits outputs/armr/patient_representations/mimic-iii_logits.pkl \
  --metadata outputs/armr/patient_representations/mimic-iii_logits.pkl.meta.json \
  --weights outputs/armr/weights/mimic-iii.pth \
  --output outputs/armr/patient_representations/mimic-iii_logits.pkl.provenance.json

export MEDICATION_PRIOR_LOGITS_PATH=outputs/armr/patient_representations/mimic-iii_logits.pkl
```

Repeat with the MIMIC-IV paths and `--dataset MIMIC-IV`. Never share patient representations, vocabulary, memory, or predictive-tool artifacts across datasets.

## 3. MIMIC-III

### Bootstrap Initialization

```bash
PYTHONPATH=src python -u scripts/run_bootstrap.py \
  --records-path data/mimic-iii/agent_input/records_final_final.jsonl \
  --dataset-name MIMIC-III \
  --split train \
  --output-dir outputs/evolver/bootstrap_mimic_iii_train \
  --workers 20 \
  --timeout-seconds 600 \
  --llm-retries 2
```

### Auditable Reasoning Pipeline and CaseCards

```bash
PYTHONPATH=src python -u scripts/run_pipeline.py \
  --dataset MIMIC-III \
  --split train \
  --output-version paper-train-v1 \
  --memory-path outputs/evolver/bootstrap_mimic_iii_train/bootstrap_memory.json \
  --workers 20 \
  --timeout-seconds 600 \
  --llm-retries 2 \
  --max-patch-loops 1 \
  --no-bootstrap-replay
```

Answer `n` before Faithful Summarization, then construct CaseCards without another LLM call:

```bash
PYTHONPATH=src python -u scripts/run_pipeline.py \
  --stage case_card \
  --dataset MIMIC-III \
  --split train \
  --output-version paper-train-v1 \
  --memory-path outputs/evolver/bootstrap_mimic_iii_train/bootstrap_memory.json \
  --bootstrap-case-output-dir outputs/evolver/bootstrap_mimic_iii_train/case_outputs \
  --workers 32 \
  --max-patch-loops 1 \
  --no-bootstrap-replay
```

### Failure-Driven Memory Evolution

```bash
PYTHONPATH=src python -u scripts/run_phase2.py \
  --stage attribution \
  --dataset MIMIC-III \
  --split train \
  --pipeline-version paper-train-v1 \
  --output-version paper-phase2-v1 \
  --memory-path outputs/evolver/bootstrap_mimic_iii_train/bootstrap_memory.json \
  --workers 20 \
  --timeout-seconds 600 \
  --llm-retries 2

PYTHONPATH=src python -u scripts/run_phase2.py \
  --stage evolution \
  --dataset MIMIC-III \
  --split train \
  --pipeline-version paper-train-v1 \
  --output-version paper-phase2-v1 \
  --memory-path outputs/evolver/bootstrap_mimic_iii_train/bootstrap_memory.json \
  --workers 20 \
  --timeout-seconds 600 \
  --llm-retries 2
```

The implementation first performs Failure Attribution and then evolves experiential, strategic, and general memory through Memory Proposal and Update Validation. It cannot advance while its current stage has unresolved failures. The final memory is:

```text
outputs/evolver/phase2/mimic_iii/paper-phase2-v1/evolution/memory_final_train_metrics.json
```

### Fit the predictive tools

Generate final-memory traces for train and validation. The Pre-reconciliation Calibration and Post-reconciliation Residual tools are fitted on training labels; validation labels only select their configurations, thresholds, and enablement.

```bash
PYTHONPATH=src python -u scripts/run_pipeline.py \
  --dataset MIMIC-III \
  --split train+val \
  --output-version paper-calibration-v1 \
  --memory-path outputs/evolver/phase2/mimic_iii/paper-phase2-v1/evolution/memory_final_train_metrics.json \
  --workers 20 \
  --timeout-seconds 600 \
  --llm-retries 2 \
  --max-patch-loops 1 \
  --no-bootstrap-replay
```

Stop before Faithful Summarization.

### Held-out test

```bash
PYTHONPATH=src python -u scripts/run_pipeline.py \
  --dataset MIMIC-III \
  --split test \
  --output-version paper-test-v1 \
  --memory-path outputs/evolver/phase2/mimic_iii/paper-phase2-v1/evolution/memory_final_train_metrics.json \
  --workers 20 \
  --timeout-seconds 600 \
  --llm-retries 2 \
  --max-patch-loops 1 \
  --auto-supervised-calibration \
  --supervised-fit-version paper-calibration-v1 \
  --no-bootstrap-replay

PYTHONPATH=src python scripts/evaluate_pipeline.py \
  --dataset MIMIC-III \
  --output-version paper-test-v1 \
  --split test \
  --stage audit \
  --loop-index 2
```

## 4. MIMIC-IV

Use the same stages with dataset-specific inputs and artifacts:

| Setting | MIMIC-IV value |
|:--|:--|
| Dataset | `MIMIC-IV` |
| Records | `data/mimic-iv/agent_input/records_final_final.jsonl` |
| Bootstrap | `outputs/evolver/bootstrap_mimic_iv_train` |
| Failure-evolution output root | `outputs/evolver/phase2/mimic_iv` |
| Similar-case representations | `outputs/armr/patient_representations/mimic-iv_logits.pkl` |

For clarity, the complete command sequence is:

```bash
export MEDICATION_PRIOR_LOGITS_PATH=outputs/armr/patient_representations/mimic-iv_logits.pkl

PYTHONPATH=src python -u scripts/run_bootstrap.py \
  --records-path data/mimic-iv/agent_input/records_final_final.jsonl \
  --dataset-name MIMIC-IV --split train \
  --output-dir outputs/evolver/bootstrap_mimic_iv_train \
  --workers 20 --timeout-seconds 600 --llm-retries 2

PYTHONPATH=src python -u scripts/run_pipeline.py \
  --dataset MIMIC-IV --split train --output-version paper-train-v1 \
  --memory-path outputs/evolver/bootstrap_mimic_iv_train/bootstrap_memory.json \
  --workers 20 --timeout-seconds 600 --llm-retries 2 \
  --max-patch-loops 1 --no-bootstrap-replay

PYTHONPATH=src python -u scripts/run_pipeline.py \
  --stage case_card --dataset MIMIC-IV --split train \
  --output-version paper-train-v1 \
  --memory-path outputs/evolver/bootstrap_mimic_iv_train/bootstrap_memory.json \
  --bootstrap-case-output-dir outputs/evolver/bootstrap_mimic_iv_train/case_outputs \
  --workers 32 --max-patch-loops 1 --no-bootstrap-replay

PYTHONPATH=src python -u scripts/run_phase2.py \
  --stage attribution --dataset MIMIC-IV --split train \
  --pipeline-version paper-train-v1 --output-version paper-phase2-v1 \
  --memory-path outputs/evolver/bootstrap_mimic_iv_train/bootstrap_memory.json \
  --workers 20 --timeout-seconds 600 --llm-retries 2

PYTHONPATH=src python -u scripts/run_phase2.py \
  --stage evolution --dataset MIMIC-IV --split train \
  --pipeline-version paper-train-v1 --output-version paper-phase2-v1 \
  --memory-path outputs/evolver/bootstrap_mimic_iv_train/bootstrap_memory.json \
  --workers 20 --timeout-seconds 600 --llm-retries 2

PYTHONPATH=src python -u scripts/run_pipeline.py \
  --dataset MIMIC-IV --split train+val \
  --output-version paper-calibration-v1 \
  --memory-path outputs/evolver/phase2/mimic_iv/paper-phase2-v1/evolution/memory_final_train_metrics.json \
  --workers 20 --timeout-seconds 600 --llm-retries 2 \
  --max-patch-loops 1 --no-bootstrap-replay

PYTHONPATH=src python -u scripts/run_pipeline.py \
  --dataset MIMIC-IV --split test --output-version paper-test-v1 \
  --memory-path outputs/evolver/phase2/mimic_iv/paper-phase2-v1/evolution/memory_final_train_metrics.json \
  --workers 20 --timeout-seconds 600 --llm-retries 2 \
  --max-patch-loops 1 --auto-supervised-calibration \
  --supervised-fit-version paper-calibration-v1 --no-bootstrap-replay

PYTHONPATH=src python scripts/evaluate_pipeline.py \
  --dataset MIMIC-IV --output-version paper-test-v1 --split test \
  --stage audit --loop-index 2
```

Stop the training and predictive-tool fitting runs before Faithful Summarization; allow Faithful Summarization on the held-out test run.

## 5. Resume and verification

Re-run the same command after an interruption. Durable stage manifests skip valid completed work. Advancement prompts default to yes after the configured timeout, except the final summary prompt, which defaults to no.

Normal resume trusts validated manifests. Use `--verify-artifacts` only for an explicit full integrity audit; it is intentionally slower. Never copy checkpoints between datasets, output versions, memory versions, or source trees.

Metrics are stored below:

```text
outputs/pipeline/<dataset>/<output-version>/<split>/metrics/
```

# Prompt catalog

These files are the stable role contracts used by EvoMedAgent. Python modules construct dynamic, schema-shaped payloads; the catalog defines what each role may decide.

- `pipeline/`: prediction-time decomposition, unit reasoning, reconciliation, review, correction, and summary.
- `evolution/`: training-only bootstrap attribution, failure attribution, proposal, and repair roles.
- `data/`: label-safe note summarization.

Set `EVOMED_PROMPT_ROOT` only when evaluating a deliberately versioned prompt variant. Prompt files are included in source-tree provenance, so a changed prompt cannot silently resume an incompatible checkpoint.

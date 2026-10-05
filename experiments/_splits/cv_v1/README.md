# Frozen cv_v1

Canonical [validation](../../../skills/gemma4-developer-agent/validation.md).
Actual IDs were generated from `data/tasks.jsonl`; hashes/grouping are in
[manifest.json](manifest.json). Dev75, selection27, final_holdout27, smoke13 within dev.
Temporal whole groups use repo+base_commit; singleton HTTPX is dev-only.

The original unused LORO placeholders were removed. This directory contains the
previously frozen real split, renamed without changing ID hashes or resampling.
The manifest retains the frozen dataset/ID checksums and information-exposure status.

```bash
make split-check
```

Do not edit the pools. Final candidate/model feedback stays closed throughout training,
until one preregistered campaign-end paired batch. The
[access log](final_access.jsonl) is append-only. External executable validation is not built.
The log records public discussion metadata and user-authorized all129 evaluator-only
gold/base environment audits. Their detailed held-out results stay in
`.runtime/closed-health`, outside published dev evidence and optimizer inputs.
No final candidate/model audit has run. Keep every ID and qualify local blindness;
independent external_blind confirmation is required. Exposure metadata was updated
on 2026-10-05 without changing the dataset or any ID checksum.

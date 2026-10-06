# Frozen cv_v1

[manifest.json](manifest.json) owns the dataset/ID hashes, assignment and exposure
metadata. The [validation contract](../../../skills/gemma4-developer-agent/validation.md)
owns permitted feedback, metrics and final access. These pools are already frozen;
do not edit or resample them.

```bash
make split-check
```

[final_access.jsonl](final_access.jsonl) is append-only and records public metadata
exposure and authorized evaluator-only environment audits. Held-out details remain
in `.runtime/closed-health`. Local-final blindness is qualified; independent
external_blind confirmation remains required by the validation contract.

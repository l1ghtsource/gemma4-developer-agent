# Baseline candidates

[no-lora-sample](no-lora-sample/agent.yaml) is the user-selected initial baseline,
copied byte for byte from `/data/projects/a_akifev/gemma4-agent/agents/gemma_kaggle`
on `stage-h200-node2`. It uses the pinned Gemma 4 31B QAT base without adapters.

The [evaluation YAML](no-lora-sample/eval_config.yaml) owns operational limits,
[sampling YAML](no-lora-sample/configs/sampling.yaml) owns generation settings,
and [system prompt](no-lora-sample/prompts/system.md) owns solver instructions.
[Source provenance](no-lora-sample.source.json) pins the four borrowed files.
Do not edit the downloaded organizer sample in `data/sample_submission/`.

Use the [runtime guide](../runtime/README.md) for compatibility and registered
development evaluation. The local runner uses the frozen Docker health environment
and sequential GPU 7 execution. Andrey's runner used patched Python 3.13 subprocess
sandboxes and sharding. This reproduces his candidate in our environment; his
results are not our measured baseline or an identical-environment comparison.

Every changed candidate needs a separate experiment snapshot and declared changes.

# 2026-10-15_364_teacher-bakeoff-qwen — do candidate teachers solve more than Gemma?

Canonical format: [experiments.md](../../skills/gemma4-developer-agent/experiments.md).
Teacher policy: [mining.md](../../skills/gemma4-developer-agent/mining.md), section "Teacher
bake-off and collection". Student data: [pilot-v1](../../src/gemma4_agent/traces/pilot-v1/report.md).

## Registered before run

| Field | Value |
|---|---|
| exp_id / UTC date / phase / run_type | 2026-10-15_364_teacher-bakeoff-qwen / 2026-10-15 / C / trace_collection |
| hypothesis | A candidate teacher solves more pilot tasks than Gemma under the same package and budget, including tasks Gemma never solved in four runs |
| teachers | Qwen3.8-27B (FP8, Apache-2.0) and Qwen3-Coder-Next (FP8, Apache-2.0), exact revisions in `run.json` |
| student | Gemma 4 31B QAT, pilot-v1 unbounded runs u1–u4 on the same tasks (pass@1 36.0%, pass@4 45.0% of 240) |
| intentional change | Only the `model:` line of the exp331 package; same prompts, tools, sampling and unbounded budget (30 min L4-paced, 150 tools, 200 turns, 300 s commands, temperature 0.6, thinking budget 4096) |
| tasks | The 240 gate-passed pilot-v1 tasks; one unbounded run per task per teacher |
| serving | vLLM 0.19.1 on GPUs 4–7: Coder-Next TP2 on 4–5, Qwen3.8-27B TP1 on 6 and 7; settings in `run.json` |
| analysis | Per task: teacher resolved vs Gemma k of 4; repository-cluster bootstrap of the summed difference (2,000 replicates, seed 548) |

Criteria, fixed before the run: a teacher is useful when (1) its pass@1 is at least Gemma's
pass@4 and (2) it resolves at least 15% of the tasks Gemma never resolved. Each teacher is
judged separately; costs (L4 seconds, tool calls, output tokens, timeouts) are reported.

GLM-5.3-Flash was the intended reference but could not be served on this server (driver 560,
CUDA 12.6): vLLM gates off pipeline parallelism for it, FP8 does not fit four H100s, and the
4-bit checkpoint needs JIT toolchains of CUDA 12.9 or newer. It is not part of this run.

## Results from artifacts

Pending.

## Failure analysis and decision

Pending.

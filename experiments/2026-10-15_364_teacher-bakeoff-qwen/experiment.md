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

Both teachers ran 2026-10-15 12:02–15:38 UTC; all 240 runs finished for each. Reports:
[Qwen3.8-27B](../../src/gemma4_agent/traces/teacher-bakeoff/qwen3.8-27b/report.md),
[Qwen3-Coder-Next](../../src/gemma4_agent/traces/teacher-bakeoff/qwen3-coder-next/report.md).

| Metric | Gemma (4 runs per task) | Qwen3.8-27B | Qwen3-Coder-Next |
|---|---:|---:|---:|
| pass@1 | 0.360 | 0.421 | 0.321 |
| Teacher − Gemma pass@1, summed over tasks (95% repository-cluster interval) | | +14.5 (+5.75 to +23.75) | −9.5 (−19.25 to 0.0) |
| Gemma pass@4 | 0.450 (108 tasks) | | |
| Tasks Gemma never resolved that the teacher resolved | | 9 of 132 | 5 of 132 |
| Tasks Gemma always resolved that the teacher missed | | 3 | 12 |
| Timeouts | 7 of 960 runs | 42 of 240 | 9 of 240 |
| L4 seconds median / p90 | 212.6 / 622.1 | 535.4 / 1822.8 | 397.1 / 970.8 |
| Tool calls median | 15 | 23 | 62.5 |
| Output tokens median | 6,313 | 16,782 | 8,939 |

Gemma's four runs and both teachers together resolve 120 of 240 tasks; the two teachers add
12 tasks to Gemma's 108, two of them by both.

## Failure analysis and decision

Decision `reject` under the registered criteria: neither teacher is useful. Qwen3.8-27B is
stronger than one Gemma run (pass@1 0.421 against 0.360, interval excluding zero) but below
Gemma's own four runs (0.450), and it resolves only 9 of the 132 tasks Gemma never resolved
(the criterion needs 20). It also spends far more: 2.7 times the output tokens and 42
timeouts at the 30-minute budget. Qwen3-Coder-Next is weaker than one Gemma run.

For this task pool, a same-size teacher mostly re-solves what Gemma already solves: of the
101 tasks Qwen3.8-27B resolved, 58 were resolved by all four Gemma runs. More Gemma samples
recover nearly as much as either teacher. The open question for the team's GLM teacher is
whether a much larger model resolves the tasks no Gemma run does; GLM-5.3-Flash could not
be served on this server and remains unmeasured here.

Limitations: one run per task per teacher; the exp331 package, prompts and thinking budget
were written for Gemma and not tuned for the teachers; teachers use Gemma's L4-paced clock,
so the 30-minute budget counts their longer outputs as Gemma time; the pilot tasks were
selected for Gemma's environment and tool set.

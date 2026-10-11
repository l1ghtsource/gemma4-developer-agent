# Automatic grounded action SFT on the fixed100 cohort

Registered phase C trace_collection, training100_v1/external_dev. Same100 IDs, source order, owners, snapshots and native environment bindings as350. Bundled system comparison, not an isolated prompt effect.

Eligibility excludes only complete disclosed solutions or essential issue/patch mismatch, with literal evidence and independent rejection review. A failed judge reproducer no longer excludes a task. Teacher privately receives production patch, original issue and real tools. Public trajectory feedback may repair source/check/dependency/budget errors; hidden test_patch/native labels/errors never enter teacher or compressor inputs.

Compression selects exact actual action indices with explicit omissions, retains source/callers/checks/error recovery, replays from clean base and deterministically removes rewritten reasoning/final prose from loss targets. This is actions-only SFT, not teacher reasoning distillation. Two automatic semantic calls, original/replay two independent native F2P/P2P checks and exact Gemma lineage/token/mask audit gate sft-approved.jsonl and automatic-approval.json. New Python checks under /tmp or regression tests absent from the pinned snapshot may remain in actions; existing tests/configuration and symlink aliases are excluded, and creation precedes execution. Independent audit recomputes these permissions. No human per-record export selection. Automatic reviewers remain fallible.

Actual three-case fresh eligibility/replay/native/audit gates completed before registration, with positive/negative eligibility probes. No diagnostic outcomes/judgments reused here. Keep earlier failed diagnostic branches and costs separate.

GLM-5.3-Flash TP4, only GPUs4–7,131072 context,8 workers, teacher3600s/400tools/300turns,16384 response,64K compaction. Up to3 teacher and4 compression attempts. Student32768 context/sequence,8192 generated,28tools,60turns,60s command,360 estimatedL4s. Preserve7200s global reserve. H200 replay does not certify L4 or Gemma solving. An owned Docker daemon on /data replaces the PID-exhausted private daemon and full system /var; native image IDs/archives are identical and fresh gates use the new socket. GLM CPU thread pools are bounded. No training/publishing/submission.

Report all100 denominators, eligibility versus operational/check/generation/compression/native failures, first/any attempt yield, cost including unknown requests, accepted lengths and automatic audit lineage. Results pending.

## Actual automatic result

```json
{
  "schema": "verified_teacher_collection_report_v1",
  "complete": true,
  "planned": 100,
  "completed": 100,
  "pending": 0,
  "teacher_attempts_completed": 186,
  "teacher_success_first_attempt": 77,
  "teacher_success_any_attempt": 80,
  "teacher_any_attempt_yield_all_planned": 0.8,
  "compression_attempts_completed": 331,
  "compression_budget_rejections": 0,
  "compression_errors": 295,
  "verified_replay_attempts": 36,
  "accepted_by_producer": 36,
  "accepted_by_audit": 36,
  "sft_yield_all_planned": 0.36,
  "sft_retention_of_teacher_solved_tasks": 0.45,
  "n_families": 100,
  "license_counts": {
    "BSD-2-Clause": 3,
    "MIT": 66,
    "Apache-2.0": 22,
    "BSD-3-Clause": 9
  },
  "provider_cost": {
    "observed_calls": 7110,
    "calls_with_usage": 7110,
    "prompt_tokens_known": 181288511,
    "completion_tokens_known": 3338868,
    "reasoning_tokens_known": 1806609,
    "sum_call_wall_s": 74649.04853600793,
    "interrupted_calls_possible": [
      {
        "stage": "artifacts/timvink__mkdocs-git-revision-date-localized-plugin-165/teacher-1",
        "error": "LlmCallsLimitExceededError: Max number of llm calls limit of `300` exceeded",
        "additional_usage": null
      },
      {
        "stage": "artifacts/timvink__mkdocs-git-revision-date-localized-plugin-165/teacher-2",
        "error": "LlmCallsLimitExceededError: Max number of llm calls limit of `300` exceeded",
        "additional_usage": null
      }
    ],
    "unfinished_requests": [],
    "complete_cost": false,
    "note": "Summed call latency includes concurrent queue time; it is not GPU-hours or an API-price estimate. Missing interrupted usage stays unknown."
  },
  "scope": "Privileged actual teacher rollouts after issue/patch judgment, dependency-closed compression and causal replay; not blind teacher pass@1. All100 IDs, costs and skips retained. No Gemma training/deployment quality claim.",
  "mode": "reference_rollout",
  "alignment_accepted": 80,
  "alignment_skipped": 20,
  "teacher_causal_qualified_tasks": 68,
  "teacher_causal_qualified_attempts": 106
}
```

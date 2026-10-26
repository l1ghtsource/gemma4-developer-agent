# Issue and test corpus curation

The 2026-10-26 human request makes task data the current objective. The collector
freezes our mined tasks and Andrey's explicitly allowed training sources, propagates
protected evaluation exclusions through duplicate components, and preserves raw
rows and aliases. No trajectory generation or training runs in this pipeline.

Each candidate receives a private DeepSeek review of solution disclosure and
issue/test alignment, with reference-patch consistency and preservation of original
requirements as supporting checks. Reproducers and expected behavior are legitimate
specification, not automatically solution disclosure. Malformed, truncated, oversized
or uncosted answers are technical failures, not semantic rejections or passes.
New runs record a structured `technical_failure` with the precise stage, category
and evidence: citation field/check, provider finish reason, usage completeness,
context overflow, HTTP/transport failure, JSON syntax or schema mismatch. A known
truncated response remains fully costed; unknown usage remains unknown. This
diagnostic classification does not retry requests or relax any acceptance check.

A passing original remains unchanged. A failed or uncertain semantic review permits
up to two repair rounds. Issue repair removes implementation recipes without adding
hidden requirements. Test repair uses exact replacements in original post-patch test
files; the controller derives an applicable unified diff against frozen base bytes.
It never edits the production reference. Each repair receives a fresh full-source
judge call without the previous verdict or repair rationale. Original requirements
remain visible to prevent a jointly weakened issue and test from passing.

The export `judge_passed_tasks.jsonl` contains task objects and curation metadata:
source hashes, duplicate aliases, original/derived versions, all verdicts, changes,
repair flags, native revalidation status and actual provider costs. Raw requests,
responses and errors remain per task. The output is a semantic-filtered task corpus;
a judge pass is not a fresh execution proof. Changed tests invalidate inherited
FAIL_TO_PASS/PASS_TO_PASS labels; originals remain in provenance and the derived
export requires remeasurement before executable collection. No result constitutes
SFT trajectory or training qualification. Same-model rejudgment is not independent
external validation. Runtime verification belongs to the existing NativeSandbox.

Run the immutable registration once from the frozen source pack:

```bash
python -m scripts.task_curation.run --registration /absolute/path/registration.json
```

The runner refuses an existing output directory. Maximum calls are one initial
judge plus two repair/rejudge pairs per task, with no hidden request retries. Worker
count, source versions, IDs, policies, context and completion limits are registered
before model calls. Completed work is never overwritten to hide failures.

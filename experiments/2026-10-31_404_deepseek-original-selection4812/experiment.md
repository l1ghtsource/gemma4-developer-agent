# Original-only full corpus selection

The human explicitly requested on2026-10-31 to suspend repairs and select suitable
unchanged tasks from the entire permitted corpus. This new run uses all4812 frozen
original rows:1740own,61external,1288rebench,1723smith. Protected isolation, dedup,
original order and source snapshots are unchanged. No old answer or outcome enters
review. No stopped controller is resumed.

The existing repository_review_v3 reviewer checks absence of solution disclosure,
coverage of the main requested behavior and unsupported test assertions. Accepted
originals are exported unchanged. Repair rounds are zero; repair policy is not loaded.
Separate reference review remains disabled. This measures semantic selection, not
native solvability or RL/RFT reward validity. Preserve originals and distinguish
semantic refusal from unreviewed context/source/provider failures.

Two workers, no model-turn/tool/global-request cap or overall controller deadline.
Thinking LOW,T1.0/top_p0.95,65536requested completion including reasoning,131072context,
16384minimum completion plus1024reserve,3600second HTTP timeout. No retries, evidence
truncation, output salvage or task execution. Oversized complete-source inputs may
remain unreviewed, as observed in403; they are not relabelled as invalid tasks.

Source22 inherits exact frozen21 plus declared task_curation/tests changes. No model
prompt/schema changes. Local3942tests passed/3skipped, makecheck/splits/precommit passed.
Official3.12.15 and serving3.12.11 each completed a new51-row mocked full-selection
route:17original acceptances,17semantic refusals,17synthetic unknown-response failures,
with zero retries/repair/reference calls. All51request wires in each runtime equal
the prior frozen21 proven original fixture. No model, tokenizer rerun or task execution
in this proof; unchanged installed wrapper/context proof is linked, not rerun.

Registration e4328f81 binds5208input hashes; source manifest4f94f5c0,383files.
Job .runtime/diagnostics/task-curation/20261026/corpus-v1/original-selection-full4812-v1.
Entered once2026-10-31T07:59:08.780510+00:00, owner2323692/controller2324467.
Server identity, GPU4–7 and health checked before controller entry.
Report actual coverage, costs and failure reasons without
claiming positive-label recall or a clean training yield. Accepted originals need
native reward validation before training. Subsequent2026 SWE literature review and
RL/RFT design follow selection; neither training nor trajectory collection starts here.

Human-stopped2026-10-31T09:05:10.945332Z to switch to RFT-initialized RL. Controller
returned-15; owner completed and both owned groups are absent.74closed outcomes:
43accepted originals,30semantic refusals,1context hold. Interrupted work and partial
costs remain in the immutable node journals; no complete cost/native-quality claim.
This controller will not resume.

# Reference-guided GLM executable SFT100

## Registered before run

Phase C, trace_collection, training100_v1 external_dev. Hypothesis: giving the offline teacher the correct production patch and compiling literal source actions avoids blind solution ambiguity and exact-string corruption, increasing verified concise SFT yield. This is a bundled system revision, not a component ablation or blind solve comparison. Exactly the same100 task IDs, source order,100 owner families and pinned environments as345/346 are retained. Full settings, versions and hashes are in run.json.

GLM-5.3-Flash runs on GPUs4–7, TP4,131072 context. Each of up to4 guided plans uses explicit low effort,32768 output cap,temperature0.2 and constrained JSON action IDs. The controller compiles exact patch-hunk replacements and bounded actual source reads; GLM selects required actions and writes short task-specific intentions. No model rewrites observations or edit literals. The student policy derives from w4-nvg with the bounded-check adaptation explicitly pinned. This is not unchanged w4-nvg inference.

## Validity

The user explicitly permits the offline teacher to see the production patch. Hidden tests, expected values and verifier errors remain controller-only. Student messages contain only the original issue, deployment policy, actual actions and fresh observations. Private attachment, catalog IDs and private reasoning are excluded from SFT. Existing replacements must be grounded in preceding actual source reads. Shell patch shortcuts are forbidden. Reference and replay each require two clean native verifications with F2P/P2P and no missing tests/new skips/errors; replay file hashes must exactly match the complete reference target.

An independently audited two-task actual GLM fixture passed on the separately frozen identical implementation before registration. Its outcomes/cost remain technical evidence and are excluded from the research100. Source, official SDK, runtime dependency pins, model revision, policies, tool schema and cohort are frozen. Only one full100 controller is allowed.

Student caps:32768 context/sequence,8192 generated tokens,28 tools,60 turns,60s command watchdog,360 estimated L4 seconds. All observations are masked, including within Gemma model turns. Global12h/120task objective retains7200s reserve. Replay/H200 timing does not certify Gemma solve quality or actual L4 deployment.

## Results from artifacts

Completed100/100 with88 independently audited SFT records and12 preserved rejections. All88 accepted on the first plan. Both automatic and separate final audits accepted the same88 records without additional rejection. Factory wall time to the final independent audit/report was approximately10.5 minutes with8 workers; this is reference reconstruction, not blind solving. Report reference verification, first-plan and any-plan reconstruction, all rejects, complete/unknown provider cost and audited SFT yield with the full100 denominator. Privileged reference reconstruction is never reported as blind teacher pass@1. Old346 stopped at10 outcomes/3 accepted/7 rejected/90 unfinished; its bulk evidence and unknown interrupted cost remain separate.

## Failure analysis and decision

Keep the88 audited records with privileged-reference provenance. Seven rejections were exact source-grounding mismatches caused by the official read tool omitting its final line delimiter; two were optional diff-format checks encountering whitespace already in the reference. One reference hunk was ambiguous for exact-edit, one plan omitted required actions, and one exceeded the28-tool target. Preserve all12; do not rewrite completed outcomes. A separately frozen follow-up tests line-boundary handling and omission of a known failing optional whitespace check. Preserve oversized solutions, public executor failures, native verification failures, retries and unsuccessful plans. Export only audited actual fresh replays. Bulk data stays on the node. No training, publishing or submission.

Accepted records: median5700.5/max18818 sequence tokens; median892.5/max5079 generated tokens; median6/max26 tool calls; median32.92/max179.11 estimated L4 seconds. All target limits passed. Mean44.55 estimated L4 seconds does not certify actual Gemma/L4 inference. Provider usage is complete for136 requests:888918 input,44358 output including10431 reasoning tokens. Prior345/346 and fixtures remain separate costs.

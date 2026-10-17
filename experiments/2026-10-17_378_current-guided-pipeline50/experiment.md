# Current guided teacher pipeline on50 tasks

## Question and fixed protocol

Measure the strongest retained joint full-reference GLM teacher on50 predetermined tasks selected by a fixed hash ordering from the original development-exposed training1000. The sample spans50 repositories and includes two tasks seen in the earlier first12; every generation is fresh. This is a single-method yield measurement, not a causal comparison or blind score.

Use frozen source25, original production-reference guidance and unchanged source/replay/quality implementations. At most two fresh source attempts per task, two global workers,4096 tokens per response and8192 actual total source completion tokens including thinking, arguments and final. All original student32768 context/sequence,8192 generated,60 turns/tools,60-second commands,360 estimated L4 seconds and minimum64 genuine native-thinking tokens remain. Factory time and all failed/unknown request costs stay separate from student time. The first complete budget/native source is selected before quality review; retain all original thoughts, actions, observations and final.

Every selected path receives fresh replay, actual Gemma encoding, double native verification and unchanged public/factual reviews. Count each reached stage over the full50 denominator, including environment errors, invalid paths, timeouts and unstarted stages. Preserve original reviewer refusals and distinguish their semantic errors during later inspection. No old source, answer, judgment or completed record is a model input.

## Decision and scope

A working scale signal is at least25/50 all-measured-check passes, no critical semantic defect among those paths after complete retained-reasoning inspection, a reported Wilson95 interval and complete independent artifact/cost audits. This is a declared research threshold, not an optimal sample size or predicted500-record yield. Inspect every selected complete trajectory and every pass candidate; report the coverage actually inspected.

The approved strict69 factual/30 public calibration remains failed. Eligibility and a separate private expert are unassessed by this current-method diagnostic. Every result is permanently accepted=false and training_qualified=false, with no SFT export or later promotion. Measured quality yield is reported separately from qualified yield; no outstanding full-admission gate is waived. The direct human instruction authorizes this50-task pilot and makes later1000-scale collection and SFT conditional on its outcome and actual readiness; neither runs here.

The377 model calibration and exact-source audit completed once. Its first data-only context inventory failed on decoding the request message-list schema and is preserved; a separately registered v2 completed without changing any answer or target. The full377 semantic decision remains pending and does not change this fixed-method pilot's inputs. The latest direct human instruction supplies independent bounded pilot authority.

## Research follow-up

If yield or reasoning quality is poor, compare a new concrete alternative using mechanisms in [research-basis.json](config/research-basis.json): P2T process supervision, SWE-Gym demonstrations, SWE-smith execution-grounded collection, SWE-Prime selection and SWE-Master curation. These are research candidates, not implemented methods or an exhaustive SOTA review. Freeze method changes in a new comparison after this pilot; do not alter active inputs or repair its records.

## Status and evidence

One dispatch actually started on2026-10-17T17:39:15.666610Z. Launcher3922484/start95030469, preparer3922485 and controller3923744/start95030649 were verified against the registered argv and UID1517. Execution registration3fe8de407a33ab82da6aae5b8dd46fd68453bf9560448d80c565a6604ebc5b0b pins823 inputs; actual server identity/runtime/health/served root passed before model calls. The first two fresh sources have real recorded provider requests/responses. No pilot yield or final cost is claimed yet. The new completed-analysis reader/preparer are prepared and AST/F821 checked only; they may enter once after actual all50 closure, owned exit and cleanup. Immutable settings, exact cohort, driver and source binding are in [run.json](run.json), [protocol.json](config/protocol.json) and [selection.json](splits/selection.json). Full journals/native evidence stay on the node; mirror compact exact receipts only.

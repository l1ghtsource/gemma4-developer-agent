# 2026-10-10_345_glm-w4-verified-compression100 — Wide GLM teacher and verified action compression

## Registered before run

Phase C, trace_collection, external_dev. The fixed100 cohort has100 owner families, excludes cv_v1/cv_v2 owners and conservative public SWE benchmark owners, and uses accepted pinned native environments. Model: GLM-5.3-Flash revision eb9eb208eb0d988989d07a6a12d0fdeb5f52574a on H200 GPUs4–7, TP4, context128K. Original w4-nvg, derived teacher policy, student policy and pipeline source are frozen in config/. All settings and hashes are in run.json.

The comparison pairs each independently verified wide rollout with a compressed action plan and fresh replay. This does not measure a Gemma solve-rate improvement. Teacher maximum60min/400tools/300turns with32768 output tokens per call; up to3 attempts. Compressor may propose up to4 plans. Student targets:32768 context/sequence,8192 total generated tokens,28 total tool calls,60 turns,360 estimated L4 seconds and60 seconds per command. These are research targets, not organizer per-task rules.

## Validity

Solver receives only the original issue and a clean base-only repository. Hidden test patch, native labels and reference patch stay in the controller/verifier. Compressor receives successful observable execution, reasoning and source changes; it cannot supply observations. Two fresh independent native verifications are required for teacher and replay patches. Tool outputs are regenerated and masked from SFT loss. Missing provider usage, failed replay or budget failure rejects export.

First five fixed IDs check the complete pipeline, then the same frozen cohort resumes to100 without reselection. First valid compressed replay is selected per task; retries are reported, not called pass@1. Unknown benchmark/pretraining overlap remains documented.

## Results from artifacts

Aborted after the original first-five gate completed:0 verified originals in15 attempts;0 SFT records. Three attempts exceeded context and one had an empty production patch. The remaining95 tasks were never run. All five reference controls passed two clean native verifications in technical diagnostics. This is not a100-task yield estimate. Dataset and full raw artifacts remain on the node at /data/projects/ryzhichkin/gemma4-developer-agent/data/trajectories/glm-w4-100-v2. metrics.json and per_item.jsonl will contain all100 outcomes. Long originals are preserved even if compression fails.

## Failure analysis and decision

Do not resume this implementation. Context overflow and inconsistent student/compression check instructions require separately registered changes. Experiment346 retains the exact cohort and environments. No teacher success or compression quality was established; interrupted request cost remains unknown. Long failures and frozen inputs are retained. The12h/120task objective retains7200s reserve; H200 timing does not qualify real L4 submission. Training is outside this run.

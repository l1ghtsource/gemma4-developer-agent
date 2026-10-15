# Experiments

Use the [contract](../skills/gemma4-developer-agent/experiments.md),
[template](../skills/gemma4-developer-agent/experiment-template.md), and
[validation](../skills/gemma4-developer-agent/validation.md).

Each experiment tests a stated idea with a declared budget and measured outcomes.
Examples: a baseline evaluation, harness or prompt comparison, training objective,
teacher comparison, or data-selection method. Register before execution and retain
exact inputs, complete results and unsuccessful comparisons.

Smoke/debug checks, installation, dependency resolution, model downloads and
gold-patch audits belong in ignored `.runtime/diagnostics/`. They never enter this
index. Unit tests and documentation checks also do not create experiments.

| Protocol | Purpose |
|---|---|
| dev/external_dev | Method development and ablations |
| selection/external_selection | Limited aggregate candidate/checkpoint choice |
| final_holdout/external_blind | One final paired audit after configuration freeze |
| none | Training or a data-method comparison without an execution score |

## Run index

Registered research evaluations are listed below. Partial runs cannot establish gains.
Setup and environment differences are in the [runtime guide](../runtime/README.md).

| Experiment | Protocol | Observations | Status | Decision |
|---|---|---:|---|---|
| [2026-10-14_362_baseline-action-sft360-sft60-regression](2026-10-14_362_baseline-action-sft360-sft60-regression/experiment.md) | cv_v2 fixed60,360s; final old-action LoRA | 12/60 =20.00% | 2 gains/12 losses; one unknown-usage case | done; reject |
| [2026-10-14_361_baseline-control360-sft60-regression](2026-10-14_361_baseline-control360-sft60-regression/experiment.md) | cv_v2 fixed60,360s; contemporaneous no-LoRA | 22/60 =36.67% | Complete measured usage; H200 only | done; reference |
| [2026-10-14_360_gemma-action-sft643](2026-10-14_360_gemma-action-sft643/experiment.md) | Old action-SFT; completed matched60 cv_v2 | 643 traces;41 optimizer steps | Mean training loss0.404351;75min | done; adapter rejected |
| [2026-10-10_339_baseline-control360-regression](2026-10-10_339_baseline-control360-regression/experiment.md) | cv_v2 component_search, 360s | 106/159 observed | — | aborted; inconclusive |
| [2026-10-10_340_baseline-contract-loop-early-skill360-regression](2026-10-10_340_baseline-contract-loop-early-skill360-regression/experiment.md) | cv_v2 component_search, 360s | 106/159 observed | — | aborted; inconclusive |
| [2026-10-10_341_baseline-contract-context-early-skill360-regression](2026-10-10_341_baseline-contract-context-early-skill360-regression/experiment.md) | cv_v2 component_search, 360s | 105/159 observed | — | aborted; inconclusive |
| [2026-10-10_342_baseline-contract-edit-early-skill360-regression](2026-10-10_342_baseline-contract-edit-early-skill360-regression/experiment.md) | cv_v2 component_search, 360s | 104/159 observed | — | aborted; inconclusive |
| [2026-10-10_343_baseline-contract-probe-early-skill360-regression](2026-10-10_343_baseline-contract-probe-early-skill360-regression/experiment.md) | cv_v2 component_search, 360s | 106/159 observed | — | aborted; inconclusive |
| [2026-10-10_344_baseline-contract-combined-early-skill360-regression](2026-10-10_344_baseline-contract-combined-early-skill360-regression/experiment.md) | cv_v2 component_search, 360s | 105/159 observed | — | aborted; inconclusive |
| [2026-10-10_302_baseline-literal-headroom6144-regression](2026-10-10_302_baseline-literal-headroom6144-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40 | done | 11/40; unstable; narrow fitted reserve |
| [2026-10-10_301_baseline-headroom6144-regression](2026-10-10_301_baseline-headroom6144-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40 | done | 8/40; second headroom regression |
| [2026-10-10_300_baseline-literal-edits360-regression](2026-10-10_300_baseline-literal-edits360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40 | done | 10/40; literal gain not reproduced |
| [2026-10-10_299_baseline-control360-regression](2026-10-10_299_baseline-control360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40 | done | 10/40; reference; incomplete usage |
| [2026-10-10_298_baseline-headroom6144-regression](2026-10-10_298_baseline-headroom6144-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40 | done | 11/40; complete cost; diagnostic reference only |
| [2026-10-10_297_baseline-literal-edits360-regression](2026-10-10_297_baseline-literal-edits360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40 | done | 13/40; unstable; repeat unchanged |
| [2026-10-10_296_baseline-shell-edits360-regression](2026-10-10_296_baseline-shell-edits360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40 | done | 10/40; shell gain not stable |
| [2026-10-10_295_baseline-control360-regression](2026-10-10_295_baseline-control360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40 | done | 12/40; reference; incomplete usage |
| [2026-10-10_294_baseline-shell-edits360-regression](2026-10-10_294_baseline-shell-edits360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40 | done | 9/40; gain not reproduced |
| [2026-10-10_293_baseline-control360-regression](2026-10-10_293_baseline-control360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40 | done | 10/40; reference; incomplete usage |
| [2026-10-10_292_baseline-shell-edits360-regression](2026-10-10_292_baseline-shell-edits360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40 | done; 14/40 PASS | inconclusive |
| [2026-10-10_291_baseline-tool-arguments360-regression](2026-10-10_291_baseline-tool-arguments360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40 | done; 9/40 PASS | reject |
| [2026-10-10_290_baseline-control360-regression](2026-10-10_290_baseline-control360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40 | done; 10/40 PASS | reference |
| [2026-10-10_289_alpha-agent-filtered-finish360-regression](2026-10-10_289_alpha-agent-filtered-finish360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40 | done; 11/40 PASS | inconclusive |
| [2026-10-10_288_alpha-agent-control360-regression](2026-10-10_288_alpha-agent-control360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40 | done; 10/40 PASS | reference |
| [2026-10-10_287_baseline-control360-regression](2026-10-10_287_baseline-control360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40 | done; 11/40 PASS | reference |
| [2026-10-10_284_baseline-control360-regression](2026-10-10_284_baseline-control360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40 | done; 15/40 PASS | reference |
| [2026-10-10_285_alpha-agent-control360-regression](2026-10-10_285_alpha-agent-control360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40 | done; 10/40 PASS | reference |
| [2026-10-10_286_alpha-agent-boundary-behavior360-regression](2026-10-10_286_alpha-agent-boundary-behavior360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40 | done; 9/40 PASS | reject |
| [2026-10-10_281_baseline-control360-regression](2026-10-10_281_baseline-control360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40; 11 PASS | [Done; 27.50% all](2026-10-10_281_baseline-control360-regression/metrics.json) | baseline |
| [2026-10-10_282_alpha-agent-control360-regression](2026-10-10_282_alpha-agent-control360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40; 10 PASS | [Done; 25.00% all](2026-10-10_282_alpha-agent-control360-regression/metrics.json) | baseline |
| [2026-10-10_283_alpha-agent-filtered-finish360-regression](2026-10-10_283_alpha-agent-filtered-finish360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40; 11 PASS | [Done; 27.50% all](2026-10-10_283_alpha-agent-filtered-finish360-regression/metrics.json) | inconclusive |
| [2026-10-10_278_baseline-control360-regression](2026-10-10_278_baseline-control360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40; 9 PASS | [Done; 22.50% all](2026-10-10_278_baseline-control360-regression/metrics.json) | baseline |
| [2026-10-10_279_alpha-agent-control360-regression](2026-10-10_279_alpha-agent-control360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40; 11 PASS | [Done; 27.50% all](2026-10-10_279_alpha-agent-control360-regression/metrics.json) | baseline |
| [2026-10-10_280_alpha-agent-boundaries360-regression](2026-10-10_280_alpha-agent-boundaries360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40; 12 PASS | [Done; 30.00% all](2026-10-10_280_alpha-agent-boundaries360-regression/metrics.json) | inconclusive |
| [2026-10-10_277_qwen-code-complete-import360-regression](2026-10-10_277_qwen-code-complete-import360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40; 12 PASS | [Done; 30.00% all](2026-10-10_277_qwen-code-complete-import360-regression/metrics.json) | inconclusive |
| [2026-10-10_276_qwen-code-control360-regression](2026-10-10_276_qwen-code-control360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40; 11 PASS | [Done; 27.50% all](2026-10-10_276_qwen-code-control360-regression/metrics.json) | baseline |
| [2026-10-10_275_openhands-complete-test360-regression](2026-10-10_275_openhands-complete-test360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40; 10 PASS | [Done; 25.00% all](2026-10-10_275_openhands-complete-test360-regression/metrics.json) | reject |
| [2026-10-10_274_openhands-control360-regression](2026-10-10_274_openhands-control360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40; 13 PASS | [Done; 32.50% all](2026-10-10_274_openhands-control360-regression/metrics.json) | baseline |
| [2026-10-10_273_swe-agent-single-payload360-regression](2026-10-10_273_swe-agent-single-payload360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40; 8 PASS | [Done; 20.00% all](2026-10-10_273_swe-agent-single-payload360-regression/metrics.json) | reject |
| [2026-10-10_272_swe-agent-control360-regression](2026-10-10_272_swe-agent-control360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40; 14 PASS | [Done; 35.00% all](2026-10-10_272_swe-agent-control360-regression/metrics.json) | baseline |
| [2026-10-10_271_alpha-agent-boundaries360-regression](2026-10-10_271_alpha-agent-boundaries360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40; 14 PASS | [Done; 35.00% all](2026-10-10_271_alpha-agent-boundaries360-regression/metrics.json) | inconclusive |
| [2026-10-10_270_alpha-agent-control360-regression](2026-10-10_270_alpha-agent-control360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40; 11 PASS | [Done; 27.50% all](2026-10-10_270_alpha-agent-control360-regression/metrics.json) | baseline |
| [2026-10-10_269_baseline-andrey-compact360-regression](2026-10-10_269_baseline-andrey-compact360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40; 12 PASS | [Done; 30.00% all](2026-10-10_269_baseline-andrey-compact360-regression/metrics.json) | reject |
| [2026-10-10_268_baseline-control360-regression](2026-10-10_268_baseline-control360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40; 14 PASS | [Done; 35.00% all](2026-10-10_268_baseline-control360-regression/metrics.json) | baseline |
| [2026-10-09_267_baseline-andrey-w4-nvg-repeat360-regression](2026-10-09_267_baseline-andrey-w4-nvg-repeat360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40; 9 PASS | [Done; 22.50% all](2026-10-09_267_baseline-andrey-w4-nvg-repeat360-regression/metrics.json) | reject |
| [2026-10-09_266_baseline-control360-regression](2026-10-09_266_baseline-control360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40; 12 PASS | [Done; 30.00% all](2026-10-09_266_baseline-control360-regression/metrics.json) | baseline |
| [2026-10-09_265_qwen-code-complete-import360-regression](2026-10-09_265_qwen-code-complete-import360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40; 12 PASS | [Done; 30.00% all](2026-10-09_265_qwen-code-complete-import360-regression/metrics.json) | inconclusive |
| [2026-10-09_264_qwen-code-control360-regression](2026-10-09_264_qwen-code-control360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40; 10 PASS | [Done; 25.00% all](2026-10-09_264_qwen-code-control360-regression/metrics.json) | baseline |
| [2026-10-09_263_opencode-complete-test360-regression](2026-10-09_263_opencode-complete-test360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40; 10 PASS | [Done; 25.00% all](2026-10-09_263_opencode-complete-test360-regression/metrics.json) | reject |
| [2026-10-09_262_opencode-control360-regression](2026-10-09_262_opencode-control360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40; 10 PASS | [Done; 25.00% all](2026-10-09_262_opencode-control360-regression/metrics.json) | baseline |
| [2026-10-09_261_openhands-complete-test360-regression](2026-10-09_261_openhands-complete-test360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40; 12 PASS | [Done; 30.00% all](2026-10-09_261_openhands-complete-test360-regression/metrics.json) | inconclusive |
| [2026-10-09_260_openhands-control360-regression](2026-10-09_260_openhands-control360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40; 11 PASS | [Done; 27.50% all](2026-10-09_260_openhands-control360-regression/metrics.json) | baseline |
| [2026-10-09_259_swe-agent-complete-import360-regression](2026-10-09_259_swe-agent-complete-import360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40; 9 PASS | [Done; 22.50% all](2026-10-09_259_swe-agent-complete-import360-regression/metrics.json) | reject |
| [2026-10-09_258_swe-agent-control360-regression](2026-10-09_258_swe-agent-control360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40; 13 PASS | [Done; 32.50% all](2026-10-09_258_swe-agent-control360-regression/metrics.json) | baseline |
| [2026-10-09_257_live-swe-agent-complete-test360-regression](2026-10-09_257_live-swe-agent-complete-test360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40; 9 PASS | [Done; 22.50% all](2026-10-09_257_live-swe-agent-complete-test360-regression/metrics.json) | reject |
| [2026-10-09_256_live-swe-agent-control360-regression](2026-10-09_256_live-swe-agent-control360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40; 12 PASS | [Done; 30.00% all](2026-10-09_256_live-swe-agent-control360-regression/metrics.json) | baseline |
| [2026-10-09_255_mini-swe-agent-complete-import360-regression](2026-10-09_255_mini-swe-agent-complete-import360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40; 10 PASS | [Done; 25.00% all](2026-10-09_255_mini-swe-agent-complete-import360-regression/metrics.json) | reject |
| [2026-10-09_254_mini-swe-agent-control360-regression](2026-10-09_254_mini-swe-agent-control360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40/40; 10 PASS | [Done; 25.00% all](2026-10-09_254_mini-swe-agent-control360-regression/metrics.json) | baseline |
| [2026-10-09_253_baseline-andrey-w4-nvg360-regression](2026-10-09_253_baseline-andrey-w4-nvg360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40 | 12/40 | done; inconclusive |
| [2026-10-09_252_baseline-baseline-fast360-regression](2026-10-09_252_baseline-baseline-fast360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40 | 11/40 | done; reject |
| [2026-10-09_251_openhands-stock360-regression](2026-10-09_251_openhands-stock360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40 | 10/40 | done; reject |
| [2026-10-09_250_mini-swe-agent-mini-fast360-regression](2026-10-09_250_mini-swe-agent-mini-fast360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40 | 9/40 | done; reject |
| [2026-10-09_249_baseline-control360-regression](2026-10-09_249_baseline-control360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40 | 11/40 | done; baseline |
| [2026-10-09_248_alpha-agent-deep-regression](2026-10-09_248_alpha-agent-deep-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40 | 10/40 | done; reject |
| [2026-10-09_247_alpha-agent-fast-regression](2026-10-09_247_alpha-agent-fast-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40 | 9/40 | done; reject |
| [2026-10-09_246_alpha-agent-adaptive-regression](2026-10-09_246_alpha-agent-adaptive-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40 | 12/40 | done; inconclusive |
| [2026-10-09_245_alpha-agent-test-regression](2026-10-09_245_alpha-agent-test-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40 | 11/40 | done; reject |
| [2026-10-09_244_alpha-agent-contract-regression](2026-10-09_244_alpha-agent-contract-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40 | 12/40 | done; inconclusive |
| [2026-10-09_243_alpha-agent-import-regression](2026-10-09_243_alpha-agent-import-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40 | 13/40 | done; inconclusive |
| [2026-10-09_242_baseline-andrey-w4-nvg240-regression](2026-10-09_242_baseline-andrey-w4-nvg240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 20 | 6/20 | done; inconclusive |
| [2026-10-09_241_baseline-complete-test-regression](2026-10-09_241_baseline-complete-test-regression/experiment.md) | cv_v2 targeted_regression, 240s | 20 | 4/20 | done; reject |
| [2026-10-09_240_baseline-complete-import-regression](2026-10-09_240_baseline-complete-import-regression/experiment.md) | cv_v2 targeted_regression, 240s | 20 | 2/20 | done; reject |
| [2026-10-09_239_baseline-control240-regression](2026-10-09_239_baseline-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 20 | 4/20 | done; baseline |
| [2026-10-09_238_qwen-code-complete-test-regression](2026-10-09_238_qwen-code-complete-test-regression/experiment.md) | cv_v2 targeted_regression, 240s | 20 | 4/20 | done; reject |
| [2026-10-09_237_qwen-code-complete-import-regression](2026-10-09_237_qwen-code-complete-import-regression/experiment.md) | cv_v2 targeted_regression, 240s | 20 | 6/20 | done; inconclusive |
| [2026-10-09_236_qwen-code-control240-regression](2026-10-09_236_qwen-code-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 20 | 4/20 | done; baseline |
| [2026-10-09_235_opencode-complete-test-regression](2026-10-09_235_opencode-complete-test-regression/experiment.md) | cv_v2 targeted_regression, 240s | 20 | 5/20 | done; inconclusive |
| [2026-10-09_234_opencode-complete-import-regression](2026-10-09_234_opencode-complete-import-regression/experiment.md) | cv_v2 targeted_regression, 240s | 20 | 4/20 | done; inconclusive |
| [2026-10-09_233_opencode-control240-regression](2026-10-09_233_opencode-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 20 | 3/20 | done; baseline |
| [2026-10-09_232_openhands-complete-test-regression](2026-10-09_232_openhands-complete-test-regression/experiment.md) | cv_v2 targeted_regression, 240s | 20 | 6/20 | done; inconclusive |
| [2026-10-09_231_openhands-complete-import-regression](2026-10-09_231_openhands-complete-import-regression/experiment.md) | cv_v2 targeted_regression, 240s | 20 | 4/20 | done; reject |
| [2026-10-09_230_openhands-control240-regression](2026-10-09_230_openhands-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 20 | 5/20 | done; baseline |
| [2026-10-09_229_agentless-complete-test-regression](2026-10-09_229_agentless-complete-test-regression/experiment.md) | cv_v2 targeted_regression, 240s | 20 | 4/20 | done; reject |
| [2026-10-09_228_agentless-complete-import-regression](2026-10-09_228_agentless-complete-import-regression/experiment.md) | cv_v2 targeted_regression, 240s | 20 | 3/20 | done; reject |
| [2026-10-09_227_agentless-control240-regression](2026-10-09_227_agentless-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 20 | 6/20 | done; baseline |
| [2026-10-09_226_swe-agent-complete-test-regression](2026-10-09_226_swe-agent-complete-test-regression/experiment.md) | cv_v2 targeted_regression, 240s | 20 | 4/20 | done; reject |
| [2026-10-09_225_swe-agent-complete-import-regression](2026-10-09_225_swe-agent-complete-import-regression/experiment.md) | cv_v2 targeted_regression, 240s | 20 | 6/20 | done; inconclusive |
| [2026-10-09_224_swe-agent-control240-regression](2026-10-09_224_swe-agent-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 20 | 4/20 | done; baseline |
| [2026-10-09_223_live-swe-agent-complete-test-regression](2026-10-09_223_live-swe-agent-complete-test-regression/experiment.md) | cv_v2 targeted_regression, 240s | 20 | 7/20 | done; inconclusive |
| [2026-10-09_222_live-swe-agent-complete-import-regression](2026-10-09_222_live-swe-agent-complete-import-regression/experiment.md) | cv_v2 targeted_regression, 240s | 20 | 4/20 | done; reject |
| [2026-10-09_221_live-swe-agent-control240-regression](2026-10-09_221_live-swe-agent-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 20 | 4/20 | done; baseline |
| [2026-10-09_220_mini-swe-agent-complete-test-regression](2026-10-09_220_mini-swe-agent-complete-test-regression/experiment.md) | cv_v2 targeted_regression, 240s | 20 | 5/20 | done; reject |
| [2026-10-09_219_mini-swe-agent-complete-import-regression](2026-10-09_219_mini-swe-agent-complete-import-regression/experiment.md) | cv_v2 targeted_regression, 240s | 20 | 7/20 | done; inconclusive |
| [2026-10-09_218_mini-swe-agent-control240-regression](2026-10-09_218_mini-swe-agent-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 20 | 5/20 | done; baseline |
| [2026-10-09_217_baseline-builtin-action-fast-regression](2026-10-09_217_baseline-builtin-action-fast-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40 | 6/40 | done; inconclusive |
| [2026-10-09_216_baseline-builtin-action-regression](2026-10-09_216_baseline-builtin-action-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40 | 1/40 | done; reject |
| [2026-10-09_215_baseline-control240-regression](2026-10-09_215_baseline-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40 | 4/40 | done; baseline |
| [2026-10-09_214_qwen-code-builtin-action-fast-regression](2026-10-09_214_qwen-code-builtin-action-fast-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40 | 1/40 | done; reject |
| [2026-10-09_213_qwen-code-builtin-action-regression](2026-10-09_213_qwen-code-builtin-action-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40 | 5/40 | done; reject |
| [2026-10-09_212_qwen-code-control240-regression](2026-10-09_212_qwen-code-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40 | 5/40 | done; baseline |
| [2026-10-09_211_opencode-builtin-action-fast-regression](2026-10-09_211_opencode-builtin-action-fast-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40 | 5/40 | done; reject |
| [2026-10-09_210_opencode-builtin-action-regression](2026-10-09_210_opencode-builtin-action-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40 | 5/40 | done; reject |
| [2026-10-09_209_opencode-control240-regression](2026-10-09_209_opencode-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40 | 6/40 | done; baseline |
| [2026-10-09_208_openhands-builtin-action-fast-regression](2026-10-09_208_openhands-builtin-action-fast-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40 | 5/40 | done; reject |
| [2026-10-09_207_openhands-builtin-action-regression](2026-10-09_207_openhands-builtin-action-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40 | 7/40 | done; inconclusive |
| [2026-10-09_206_openhands-control240-regression](2026-10-09_206_openhands-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40 | 5/40 | done; baseline |
| [2026-10-09_205_agentless-builtin-action-fast-regression](2026-10-09_205_agentless-builtin-action-fast-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40 | 1/40 | done; reject |
| [2026-10-09_204_agentless-builtin-action-regression](2026-10-09_204_agentless-builtin-action-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40 | 1/40 | done; reject |
| [2026-10-09_203_agentless-control240-regression](2026-10-09_203_agentless-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40 | 1/40 | done; baseline |
| [2026-10-09_202_swe-agent-builtin-action-fast-regression](2026-10-09_202_swe-agent-builtin-action-fast-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40 | 8/40 | done; reject |
| [2026-10-09_201_swe-agent-builtin-action-regression](2026-10-09_201_swe-agent-builtin-action-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40 | 8/40 | done; reject |
| [2026-10-09_200_swe-agent-control240-regression](2026-10-09_200_swe-agent-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40 | 7/40 | done; baseline |
| [2026-10-09_199_live-swe-agent-builtin-action-fast-regression](2026-10-09_199_live-swe-agent-builtin-action-fast-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40 | 4/40 | done; reject |
| [2026-10-09_198_live-swe-agent-builtin-action-regression](2026-10-09_198_live-swe-agent-builtin-action-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40 | 1/40 | done; reject |
| [2026-10-09_197_live-swe-agent-control240-regression](2026-10-09_197_live-swe-agent-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40 | 7/40 | done; baseline |
| [2026-10-09_196_mini-swe-agent-builtin-action-fast-regression](2026-10-09_196_mini-swe-agent-builtin-action-fast-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40 | 9/40 | done; inconclusive |
| [2026-10-09_195_mini-swe-agent-builtin-action-regression](2026-10-09_195_mini-swe-agent-builtin-action-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40 | 5/40 | done; reject |
| [2026-10-09_194_mini-swe-agent-control240-regression](2026-10-09_194_mini-swe-agent-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40 | 7/40 | done; baseline |
| [2026-10-09_193_baseline-command-workbench-staged-regression](2026-10-09_193_baseline-command-workbench-staged-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 0/40 PASS | reject |
| [2026-10-09_192_baseline-control240-regression](2026-10-09_192_baseline-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 4/40 PASS | baseline |
| [2026-10-09_191_qwen-code-command-workbench-staged-regression](2026-10-09_191_qwen-code-command-workbench-staged-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 1/40 PASS | reject |
| [2026-10-09_190_qwen-code-control240-regression](2026-10-09_190_qwen-code-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 6/40 PASS | baseline |
| [2026-10-09_189_opencode-command-workbench-staged-regression](2026-10-09_189_opencode-command-workbench-staged-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 3/40 PASS | reject |
| [2026-10-09_188_opencode-control240-regression](2026-10-09_188_opencode-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 3/40 PASS | baseline |
| [2026-10-09_187_openhands-command-workbench-staged-regression](2026-10-09_187_openhands-command-workbench-staged-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 2/40 PASS | reject |
| [2026-10-09_186_openhands-control240-regression](2026-10-09_186_openhands-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 5/40 PASS | baseline |
| [2026-10-09_185_agentless-command-workbench-staged-regression](2026-10-09_185_agentless-command-workbench-staged-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 2/40 PASS | reject |
| [2026-10-09_184_agentless-control240-regression](2026-10-09_184_agentless-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 4/40 PASS | baseline |
| [2026-10-09_183_swe-agent-command-workbench-staged-regression](2026-10-09_183_swe-agent-command-workbench-staged-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 2/40 PASS | reject |
| [2026-10-09_182_swe-agent-control240-regression](2026-10-09_182_swe-agent-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 3/40 PASS | baseline |
| [2026-10-09_181_live-swe-agent-command-workbench-staged-regression](2026-10-09_181_live-swe-agent-command-workbench-staged-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 1/40 PASS | reject |
| [2026-10-09_180_live-swe-agent-control240-regression](2026-10-09_180_live-swe-agent-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 1/40 PASS | baseline |
| [2026-10-09_179_mini-swe-agent-command-workbench-staged-regression](2026-10-09_179_mini-swe-agent-command-workbench-staged-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 1/40 PASS | reject |
| [2026-10-09_178_mini-swe-agent-control240-regression](2026-10-09_178_mini-swe-agent-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 4/40 PASS | baseline |
| [2026-10-09_177_baseline-guarded-tools-v2-regression](2026-10-09_177_baseline-guarded-tools-v2-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 6/40 PASS | inconclusive |
| [2026-10-09_176_baseline-control240-regression](2026-10-09_176_baseline-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 5/40 PASS | baseline |
| [2026-10-09_175_qwen-code-guarded-tools-v2-regression](2026-10-09_175_qwen-code-guarded-tools-v2-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 5/40 PASS | inconclusive |
| [2026-10-09_174_qwen-code-control240-regression](2026-10-09_174_qwen-code-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 5/40 PASS | baseline |
| [2026-10-09_173_opencode-guarded-tools-v2-regression](2026-10-09_173_opencode-guarded-tools-v2-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 4/40 PASS | reject |
| [2026-10-09_172_opencode-control240-regression](2026-10-09_172_opencode-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 5/40 PASS | baseline |
| [2026-10-09_171_openhands-guarded-tools-v2-regression](2026-10-09_171_openhands-guarded-tools-v2-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 4/40 PASS | reject |
| [2026-10-09_170_openhands-control240-regression](2026-10-09_170_openhands-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 6/40 PASS | baseline |
| [2026-10-09_169_agentless-guarded-tools-v2-regression](2026-10-09_169_agentless-guarded-tools-v2-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 3/40 PASS | inconclusive |
| [2026-10-09_168_agentless-control240-regression](2026-10-09_168_agentless-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 1/40 PASS | baseline |
| [2026-10-09_167_swe-agent-guarded-tools-v2-regression](2026-10-09_167_swe-agent-guarded-tools-v2-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 6/40 PASS | inconclusive |
| [2026-10-09_166_swe-agent-control240-regression](2026-10-09_166_swe-agent-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 6/40 PASS | baseline |
| [2026-10-09_165_live-swe-agent-guarded-tools-v2-regression](2026-10-09_165_live-swe-agent-guarded-tools-v2-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 5/40 PASS | inconclusive |
| [2026-10-09_164_live-swe-agent-control240-regression](2026-10-09_164_live-swe-agent-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 5/40 PASS | baseline |
| [2026-10-09_163_mini-swe-agent-guarded-tools-v2-regression](2026-10-09_163_mini-swe-agent-guarded-tools-v2-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 1/40 PASS | reject |
| [2026-10-09_162_mini-swe-agent-control240-regression](2026-10-09_162_mini-swe-agent-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 6/40 PASS | baseline |
| [2026-10-09_161_agentless-retained-finish-regression](2026-10-09_161_agentless-retained-finish-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 4/40 PASS | inconclusive |
| [2026-10-09_160_agentless-retained-regression](2026-10-09_160_agentless-retained-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 3/40 PASS | inconclusive |
| [2026-10-09_159_baseline-command-only-regression](2026-10-09_159_baseline-command-only-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 4/40 PASS | reject |
| [2026-10-09_158_baseline-control240-regression](2026-10-09_158_baseline-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 5/40 PASS | baseline |
| [2026-10-09_157_qwen-code-command-only-regression](2026-10-09_157_qwen-code-command-only-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 4/40 PASS | reject |
| [2026-10-09_156_qwen-code-control240-regression](2026-10-09_156_qwen-code-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 6/40 PASS | baseline |
| [2026-10-09_155_opencode-command-only-regression](2026-10-09_155_opencode-command-only-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 2/40 PASS | reject |
| [2026-10-09_154_opencode-control240-regression](2026-10-09_154_opencode-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 2/40 PASS | baseline |
| [2026-10-09_153_openhands-command-only-regression](2026-10-09_153_openhands-command-only-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 7/40 PASS | inconclusive |
| [2026-10-09_152_openhands-control240-regression](2026-10-09_152_openhands-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 2/40 PASS | baseline |
| [2026-10-09_151_agentless-command-only-regression](2026-10-09_151_agentless-command-only-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 3/40 PASS | inconclusive |
| [2026-10-09_150_agentless-control240-regression](2026-10-09_150_agentless-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 1/40 PASS | baseline |
| [2026-10-09_149_swe-agent-command-only-regression](2026-10-09_149_swe-agent-command-only-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 5/40 PASS | reject |
| [2026-10-09_148_swe-agent-control240-regression](2026-10-09_148_swe-agent-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 5/40 PASS | baseline |
| [2026-10-09_147_live-swe-agent-command-only-regression](2026-10-09_147_live-swe-agent-command-only-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 5/40 PASS | reject |
| [2026-10-09_146_live-swe-agent-control240-regression](2026-10-09_146_live-swe-agent-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 6/40 PASS | baseline |
| [2026-10-09_145_mini-swe-agent-command-only-regression](2026-10-09_145_mini-swe-agent-command-only-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 4/40 PASS | reject |
| [2026-10-09_144_mini-swe-agent-control240-regression](2026-10-09_144_mini-swe-agent-control240-regression/experiment.md) | cv_v2 targeted_regression, 240s | 40/40 | done; 8/40 PASS | baseline |
| [2026-10-09_143_baseline-retained-finish-regression](2026-10-09_143_baseline-retained-finish-regression/experiment.md) | cv_v2 regression, 240s | 20 | 3/20 | done |
| [2026-10-09_142_baseline-retained-regression](2026-10-09_142_baseline-retained-regression/experiment.md) | cv_v2 regression, 240s | 20 | 3/20 | done |
| [2026-10-09_141_qwen-code-retained-finish-regression](2026-10-09_141_qwen-code-retained-finish-regression/experiment.md) | cv_v2 regression, 240s | 20 | 3/20 | done |
| [2026-10-09_140_qwen-code-retained-regression](2026-10-09_140_qwen-code-retained-regression/experiment.md) | cv_v2 regression, 240s | 20 | 1/20 | done |
| [2026-10-09_139_opencode-retained-finish-regression](2026-10-09_139_opencode-retained-finish-regression/experiment.md) | cv_v2 regression, 240s | 20 | 3/20 | done |
| [2026-10-09_138_opencode-retained-regression](2026-10-09_138_opencode-retained-regression/experiment.md) | cv_v2 regression, 240s | 20 | 2/20 | done |
| [2026-10-09_137_openhands-retained-finish-regression](2026-10-09_137_openhands-retained-finish-regression/experiment.md) | cv_v2 regression, 240s | 20 | 1/20 | done |
| [2026-10-09_136_openhands-retained-regression](2026-10-09_136_openhands-retained-regression/experiment.md) | cv_v2 regression, 240s | 20 | 2/20 | done |
| [2026-10-09_135_agentless-retained-finish-regression](2026-10-09_135_agentless-retained-finish-regression/experiment.md) | cv_v2 regression, 240s | 20 | 0/20 | done |
| [2026-10-09_134_agentless-retained-regression](2026-10-09_134_agentless-retained-regression/experiment.md) | cv_v2 regression, 240s | 20 | 1/20 | done |
| [2026-10-09_133_swe-agent-retained-finish-regression](2026-10-09_133_swe-agent-retained-finish-regression/experiment.md) | cv_v2 regression, 240s | 20 | 2/20 | done |
| [2026-10-09_132_swe-agent-retained-regression](2026-10-09_132_swe-agent-retained-regression/experiment.md) | cv_v2 regression, 240s | 20 | 2/20 | done |
| [2026-10-09_131_live-swe-agent-retained-finish-regression](2026-10-09_131_live-swe-agent-retained-finish-regression/experiment.md) | cv_v2 regression, 240s | 20 | 2/20 | done |
| [2026-10-09_130_live-swe-agent-retained-regression](2026-10-09_130_live-swe-agent-retained-regression/experiment.md) | cv_v2 regression, 240s | 20 | 2/20 | done |
| [2026-10-09_129_mini-swe-agent-retained-finish-regression](2026-10-09_129_mini-swe-agent-retained-finish-regression/experiment.md) | cv_v2 regression, 240s | 20 | 1/20 | done |
| [2026-10-09_128_mini-swe-agent-retained-regression](2026-10-09_128_mini-swe-agent-retained-regression/experiment.md) | cv_v2 regression, 240s | 20 | 2/20 | done |
| [2026-10-09_127_baseline-guarded-finish-regression](2026-10-09_127_baseline-guarded-finish-regression/experiment.md) | cv_v2 regression, 240s | 20 | 2/20 | done |
| [2026-10-09_126_baseline-efficient-finish-regression](2026-10-09_126_baseline-efficient-finish-regression/experiment.md) | cv_v2 regression, 240s | 20 | 3/20 | done |
| [2026-10-09_125_baseline-guarded-tools-v2-regression](2026-10-09_125_baseline-guarded-tools-v2-regression/experiment.md) | cv_v2 regression, 240s | 20 | 3/20 | done |
| [2026-10-09_124_baseline-control240-regression](2026-10-09_124_baseline-control240-regression/experiment.md) | cv_v2 regression, 240s | 20 | 2/20 | done |
| [2026-10-09_123_qwen-code-guarded-finish-regression](2026-10-09_123_qwen-code-guarded-finish-regression/experiment.md) | cv_v2 regression, 240s | 20 | 2/20 | done |
| [2026-10-09_122_qwen-code-efficient-finish-regression](2026-10-09_122_qwen-code-efficient-finish-regression/experiment.md) | cv_v2 regression, 240s | 20 | 5/20 | done |
| [2026-10-09_121_qwen-code-guarded-tools-v2-regression](2026-10-09_121_qwen-code-guarded-tools-v2-regression/experiment.md) | cv_v2 regression, 240s | 20 | 4/20 | done |
| [2026-10-09_120_qwen-code-control240-regression](2026-10-09_120_qwen-code-control240-regression/experiment.md) | cv_v2 regression, 240s | 20 | 2/20 | done |
| [2026-10-09_119_opencode-guarded-finish-regression](2026-10-09_119_opencode-guarded-finish-regression/experiment.md) | cv_v2 regression, 240s | 20 | 1/20 | done |
| [2026-10-09_118_opencode-efficient-finish-regression](2026-10-09_118_opencode-efficient-finish-regression/experiment.md) | cv_v2 regression, 240s | 20 | 2/20 | done |
| [2026-10-09_117_opencode-guarded-tools-v2-regression](2026-10-09_117_opencode-guarded-tools-v2-regression/experiment.md) | cv_v2 regression, 240s | 20 | 3/20 | done |
| [2026-10-09_116_opencode-control240-regression](2026-10-09_116_opencode-control240-regression/experiment.md) | cv_v2 regression, 240s | 20 | 0/20 | done |
| [2026-10-09_115_openhands-guarded-finish-regression](2026-10-09_115_openhands-guarded-finish-regression/experiment.md) | cv_v2 regression, 240s | 20 | 2/20 | done |
| [2026-10-09_114_openhands-efficient-finish-regression](2026-10-09_114_openhands-efficient-finish-regression/experiment.md) | cv_v2 regression, 240s | 20 | 1/20 | done |
| [2026-10-09_113_openhands-guarded-tools-v2-regression](2026-10-09_113_openhands-guarded-tools-v2-regression/experiment.md) | cv_v2 regression, 240s | 20 | 3/20 | done |
| [2026-10-09_112_openhands-control240-regression](2026-10-09_112_openhands-control240-regression/experiment.md) | cv_v2 regression, 240s | 20 | 1/20 | done |
| [2026-10-09_111_agentless-guarded-finish-regression](2026-10-09_111_agentless-guarded-finish-regression/experiment.md) | cv_v2 regression, 240s | 20 | 2/20 | done |
| [2026-10-09_110_agentless-efficient-finish-regression](2026-10-09_110_agentless-efficient-finish-regression/experiment.md) | cv_v2 regression, 240s | 20 | 2/20 | done |
| [2026-10-09_109_agentless-guarded-tools-v2-regression](2026-10-09_109_agentless-guarded-tools-v2-regression/experiment.md) | cv_v2 regression, 240s | 20 | 3/20 | done |
| [2026-10-09_108_agentless-control240-regression](2026-10-09_108_agentless-control240-regression/experiment.md) | cv_v2 regression, 240s | 20 | 0/20 | done |
| [2026-10-09_107_swe-agent-guarded-finish-regression](2026-10-09_107_swe-agent-guarded-finish-regression/experiment.md) | cv_v2 regression, 240s | 20 | 3/20 | done |
| [2026-10-09_106_swe-agent-efficient-finish-regression](2026-10-09_106_swe-agent-efficient-finish-regression/experiment.md) | cv_v2 regression, 240s | 20 | 1/20 | done |
| [2026-10-09_105_swe-agent-guarded-tools-v2-regression](2026-10-09_105_swe-agent-guarded-tools-v2-regression/experiment.md) | cv_v2 regression, 240s | 20 | 2/20 | done |
| [2026-10-09_104_swe-agent-control240-regression](2026-10-09_104_swe-agent-control240-regression/experiment.md) | cv_v2 regression, 240s | 20 | 1/20 | done |
| [2026-10-09_103_live-swe-agent-guarded-finish-regression](2026-10-09_103_live-swe-agent-guarded-finish-regression/experiment.md) | cv_v2 regression, 240s | 20 | 2/20 | done |
| [2026-10-09_102_live-swe-agent-efficient-finish-regression](2026-10-09_102_live-swe-agent-efficient-finish-regression/experiment.md) | cv_v2 regression, 240s | 20 | 2/20 | done |
| [2026-10-09_101_live-swe-agent-guarded-tools-v2-regression](2026-10-09_101_live-swe-agent-guarded-tools-v2-regression/experiment.md) | cv_v2 regression, 240s | 20 | 3/20 | done |
| [2026-10-09_100_live-swe-agent-control240-regression](2026-10-09_100_live-swe-agent-control240-regression/experiment.md) | cv_v2 regression, 240s | 20 | 2/20 | done |
| [2026-10-09_099_mini-swe-agent-guarded-finish-regression](2026-10-09_099_mini-swe-agent-guarded-finish-regression/experiment.md) | cv_v2 regression, 240s | 20 | 2/20 | done |
| [2026-10-09_098_mini-swe-agent-efficient-finish-regression](2026-10-09_098_mini-swe-agent-efficient-finish-regression/experiment.md) | cv_v2 regression, 240s | 20 | 2/20 | done |
| [2026-10-09_097_mini-swe-agent-guarded-tools-v2-regression](2026-10-09_097_mini-swe-agent-guarded-tools-v2-regression/experiment.md) | cv_v2 regression, 240s | 20 | 2/20 | done |
| [2026-10-09_096_mini-swe-agent-control240-regression](2026-10-09_096_mini-swe-agent-control240-regression/experiment.md) | cv_v2 regression, 240s | 20 | 2/20 | done |
| [2026-10-09_095_baseline-guarded-regression](2026-10-09_095_baseline-guarded-regression/experiment.md) | cv_v2 targeted regression, 240s | 40 | 1/40 diagnostic | done; reject |
| [2026-10-09_094_baseline-efficient-regression](2026-10-09_094_baseline-efficient-regression/experiment.md) | cv_v2 targeted regression, 240s | 40 | 3/40 diagnostic | done; reject |
| [2026-10-09_093_baseline-control240-regression](2026-10-09_093_baseline-control240-regression/experiment.md) | cv_v2 targeted regression, 240s | 40 | 4/40 diagnostic | done; baseline |
| [2026-10-09_092_qwen-code-guarded-regression](2026-10-09_092_qwen-code-guarded-regression/experiment.md) | cv_v2 targeted regression, 240s | 40 | 3/40 diagnostic | done; reject |
| [2026-10-09_091_qwen-code-efficient-regression](2026-10-09_091_qwen-code-efficient-regression/experiment.md) | cv_v2 targeted regression, 240s | 40 | 4/40 diagnostic | done; reject |
| [2026-10-09_090_qwen-code-control240-regression](2026-10-09_090_qwen-code-control240-regression/experiment.md) | cv_v2 targeted regression, 240s | 40 | 4/40 diagnostic | done; baseline |
| [2026-10-09_089_opencode-guarded-regression](2026-10-09_089_opencode-guarded-regression/experiment.md) | cv_v2 targeted regression, 240s | 40 | 1/40 diagnostic | done; reject |
| [2026-10-09_088_opencode-efficient-regression](2026-10-09_088_opencode-efficient-regression/experiment.md) | cv_v2 targeted regression, 240s | 40 | 4/40 diagnostic | done; reject |
| [2026-10-09_087_opencode-control240-regression](2026-10-09_087_opencode-control240-regression/experiment.md) | cv_v2 targeted regression, 240s | 40 | 7/40 diagnostic | done; baseline |
| [2026-10-09_086_openhands-guarded-regression](2026-10-09_086_openhands-guarded-regression/experiment.md) | cv_v2 targeted regression, 240s | 40 | 1/40 diagnostic | done; reject |
| [2026-10-09_085_openhands-efficient-regression](2026-10-09_085_openhands-efficient-regression/experiment.md) | cv_v2 targeted regression, 240s | 40 | 7/40 diagnostic | done; inconclusive |
| [2026-10-09_084_openhands-control240-regression](2026-10-09_084_openhands-control240-regression/experiment.md) | cv_v2 targeted regression, 240s | 40 | 6/40 diagnostic | done; baseline |
| [2026-10-09_083_agentless-guarded-regression](2026-10-09_083_agentless-guarded-regression/experiment.md) | cv_v2 targeted regression, 240s | 40 | 1/40 diagnostic | done; reject |
| [2026-10-09_082_agentless-efficient-regression](2026-10-09_082_agentless-efficient-regression/experiment.md) | cv_v2 targeted regression, 240s | 40 | 5/40 diagnostic | done; inconclusive |
| [2026-10-09_081_agentless-control240-regression](2026-10-09_081_agentless-control240-regression/experiment.md) | cv_v2 targeted regression, 240s | 40 | 3/40 diagnostic | done; baseline |
| [2026-10-09_080_swe-agent-guarded-regression](2026-10-09_080_swe-agent-guarded-regression/experiment.md) | cv_v2 targeted regression, 240s | 40 | 2/40 diagnostic | done; reject |
| [2026-10-09_079_swe-agent-efficient-regression](2026-10-09_079_swe-agent-efficient-regression/experiment.md) | cv_v2 targeted regression, 240s | 40 | 5/40 diagnostic | done; inconclusive |
| [2026-10-09_078_swe-agent-control240-regression](2026-10-09_078_swe-agent-control240-regression/experiment.md) | cv_v2 targeted regression, 240s | 40 | 2/40 diagnostic | done; baseline |
| [2026-10-09_077_live-swe-agent-guarded-regression](2026-10-09_077_live-swe-agent-guarded-regression/experiment.md) | cv_v2 targeted regression, 240s | 40 | 2/40 diagnostic | done; reject |
| [2026-10-09_076_live-swe-agent-efficient-regression](2026-10-09_076_live-swe-agent-efficient-regression/experiment.md) | cv_v2 targeted regression, 240s | 40 | 3/40 diagnostic | done; reject |
| [2026-10-09_075_live-swe-agent-control240-regression](2026-10-09_075_live-swe-agent-control240-regression/experiment.md) | cv_v2 targeted regression, 240s | 40 | 4/40 diagnostic | done; baseline |
| [2026-10-09_074_mini-swe-agent-guarded-regression](2026-10-09_074_mini-swe-agent-guarded-regression/experiment.md) | cv_v2 targeted regression, 240s | 40 | 2/40 diagnostic | done; reject |
| [2026-10-09_073_mini-swe-agent-efficient-regression](2026-10-09_073_mini-swe-agent-efficient-regression/experiment.md) | cv_v2 targeted regression, 240s | 40 | 7/40 diagnostic | done; inconclusive |
| [2026-10-09_072_mini-swe-agent-control240-regression](2026-10-09_072_mini-swe-agent-control240-regression/experiment.md) | cv_v2 targeted regression, 240s | 40 | 3/40 diagnostic | done; baseline |
| [2026-10-08_071_baseline-recovery-v1-kaggle-cv2](2026-10-08_071_baseline-recovery-v1-kaggle-cv2/experiment.md) | cv_v2 external317, recovery-v1, parser repair | 317/317; 91 PASS | [Done: 28.71%](2026-10-08_071_baseline-recovery-v1-kaggle-cv2/metrics.json) | development result; deployment pending |
| [2026-10-08_070_qwen-code-recovery-v1-kaggle-cv2](2026-10-08_070_qwen-code-recovery-v1-kaggle-cv2/experiment.md) | cv_v2 external317, recovery-v1, parser repair | 317/317; 87 PASS | [Done: 27.44%](2026-10-08_070_qwen-code-recovery-v1-kaggle-cv2/metrics.json) | development result; deployment pending |
| [2026-10-08_069_opencode-recovery-v1-kaggle-cv2](2026-10-08_069_opencode-recovery-v1-kaggle-cv2/experiment.md) | cv_v2 external317, recovery-v1, parser repair | 317/317; 79 PASS | [Done: 24.92%](2026-10-08_069_opencode-recovery-v1-kaggle-cv2/metrics.json) | development result; deployment pending |
| [2026-10-08_068_openhands-recovery-v1-kaggle-cv2](2026-10-08_068_openhands-recovery-v1-kaggle-cv2/experiment.md) | cv_v2 external317, recovery-v1, parser repair | 317/317; 88 PASS | [Done: 27.76%](2026-10-08_068_openhands-recovery-v1-kaggle-cv2/metrics.json) | development result; deployment pending |
| [2026-10-08_067_agentless-recovery-v1-kaggle-cv2](2026-10-08_067_agentless-recovery-v1-kaggle-cv2/experiment.md) | cv_v2 external317, recovery-v1, parser repair | 317/317; 70 PASS | [Done: 22.08%](2026-10-08_067_agentless-recovery-v1-kaggle-cv2/metrics.json) | development result; deployment pending |
| [2026-10-08_066_swe-agent-recovery-v1-kaggle-cv2](2026-10-08_066_swe-agent-recovery-v1-kaggle-cv2/experiment.md) | cv_v2 external317, recovery-v1, parser repair | 317/317; 84 PASS | [Done: 26.50%](2026-10-08_066_swe-agent-recovery-v1-kaggle-cv2/metrics.json) | development result; deployment pending |
| [2026-10-08_065_live-swe-agent-recovery-v1-kaggle-cv2](2026-10-08_065_live-swe-agent-recovery-v1-kaggle-cv2/experiment.md) | cv_v2 external317, recovery-v1, parser repair | 317/317; 81 PASS | [Done: 25.55%](2026-10-08_065_live-swe-agent-recovery-v1-kaggle-cv2/metrics.json) | development result; deployment pending |
| [2026-10-08_064_mini-swe-agent-recovery-v1-kaggle-cv2](2026-10-08_064_mini-swe-agent-recovery-v1-kaggle-cv2/experiment.md) | cv_v2 external317, recovery-v1, parser repair | 317/317; 84 PASS | [Done: 26.50%](2026-10-08_064_mini-swe-agent-recovery-v1-kaggle-cv2/metrics.json) | development result; deployment pending |
| [2026-10-08_063_baseline-recovery-v1-kaggle-cv2](2026-10-08_063_baseline-recovery-v1-kaggle-cv2/experiment.md) | cv_v2 external317, recovery-v1 | 67/317 partial; 6 PASS | [Aborted: serving stall](2026-10-08_063_baseline-recovery-v1-kaggle-cv2/metrics.json) | inconclusive |
| [2026-10-08_062_qwen-code-recovery-v1-kaggle-cv2](2026-10-08_062_qwen-code-recovery-v1-kaggle-cv2/experiment.md) | cv_v2 external317, recovery-v1 | 67/317 partial; 4 PASS | [Aborted: serving stall](2026-10-08_062_qwen-code-recovery-v1-kaggle-cv2/metrics.json) | inconclusive |
| [2026-10-08_061_opencode-recovery-v1-kaggle-cv2](2026-10-08_061_opencode-recovery-v1-kaggle-cv2/experiment.md) | cv_v2 external317, recovery-v1 | 67/317 partial; 5 PASS | [Aborted: serving stall](2026-10-08_061_opencode-recovery-v1-kaggle-cv2/metrics.json) | inconclusive |
| [2026-10-08_060_openhands-recovery-v1-kaggle-cv2](2026-10-08_060_openhands-recovery-v1-kaggle-cv2/experiment.md) | cv_v2 external317, recovery-v1 | 67/317 partial; 6 PASS | [Aborted: serving stall](2026-10-08_060_openhands-recovery-v1-kaggle-cv2/metrics.json) | inconclusive |
| [2026-10-08_059_agentless-recovery-v1-kaggle-cv2](2026-10-08_059_agentless-recovery-v1-kaggle-cv2/experiment.md) | cv_v2 external317, recovery-v1 | 68/317 partial; 5 PASS | [Aborted: serving stall](2026-10-08_059_agentless-recovery-v1-kaggle-cv2/metrics.json) | inconclusive |
| [2026-10-08_058_swe-agent-recovery-v1-kaggle-cv2](2026-10-08_058_swe-agent-recovery-v1-kaggle-cv2/experiment.md) | cv_v2 external317, recovery-v1 | 68/317 partial; 6 PASS | [Aborted: serving stall](2026-10-08_058_swe-agent-recovery-v1-kaggle-cv2/metrics.json) | inconclusive |
| [2026-10-08_057_live-swe-agent-recovery-v1-kaggle-cv2](2026-10-08_057_live-swe-agent-recovery-v1-kaggle-cv2/experiment.md) | cv_v2 external317, recovery-v1 | 68/317 partial; 6 PASS | [Aborted: serving stall](2026-10-08_057_live-swe-agent-recovery-v1-kaggle-cv2/metrics.json) | inconclusive |
| [2026-10-08_056_mini-swe-agent-recovery-v1-kaggle-cv2](2026-10-08_056_mini-swe-agent-recovery-v1-kaggle-cv2/experiment.md) | cv_v2 external317, recovery-v1 | 68/317 partial; 7 PASS | [Aborted: serving stall](2026-10-08_056_mini-swe-agent-recovery-v1-kaggle-cv2/metrics.json) | inconclusive |
| [2026-10-08_055_baseline-recovery-v1-kaggle-cv2](2026-10-08_055_baseline-recovery-v1-kaggle-cv2/experiment.md) | cv_v2 external317, Kaggle ADK | 0/317 canonical; interrupted | [Aborted audit](2026-10-08_055_baseline-recovery-v1-kaggle-cv2/metrics.json) | inconclusive |
| [2026-10-08_054_qwen-code-recovery-v1-kaggle-cv2](2026-10-08_054_qwen-code-recovery-v1-kaggle-cv2/experiment.md) | cv_v2 external317, Kaggle ADK | 0/317 canonical; interrupted | [Aborted audit](2026-10-08_054_qwen-code-recovery-v1-kaggle-cv2/metrics.json) | inconclusive |
| [2026-10-08_053_opencode-recovery-v1-kaggle-cv2](2026-10-08_053_opencode-recovery-v1-kaggle-cv2/experiment.md) | cv_v2 external317, Kaggle ADK | 0/317 canonical; interrupted | [Aborted audit](2026-10-08_053_opencode-recovery-v1-kaggle-cv2/metrics.json) | inconclusive |
| [2026-10-08_052_openhands-recovery-v1-kaggle-cv2](2026-10-08_052_openhands-recovery-v1-kaggle-cv2/experiment.md) | cv_v2 external317, Kaggle ADK | 0/317 canonical; interrupted | [Aborted audit](2026-10-08_052_openhands-recovery-v1-kaggle-cv2/metrics.json) | inconclusive |
| [2026-10-08_051_agentless-recovery-v1-kaggle-cv2](2026-10-08_051_agentless-recovery-v1-kaggle-cv2/experiment.md) | cv_v2 external317, Kaggle ADK | 0/317 canonical; interrupted | [Aborted audit](2026-10-08_051_agentless-recovery-v1-kaggle-cv2/metrics.json) | inconclusive |
| [2026-10-08_050_swe-agent-recovery-v1-kaggle-cv2](2026-10-08_050_swe-agent-recovery-v1-kaggle-cv2/experiment.md) | cv_v2 external317, Kaggle ADK | 0/317 canonical; interrupted | [Aborted audit](2026-10-08_050_swe-agent-recovery-v1-kaggle-cv2/metrics.json) | inconclusive |
| [2026-10-08_049_live-swe-agent-recovery-v1-kaggle-cv2](2026-10-08_049_live-swe-agent-recovery-v1-kaggle-cv2/experiment.md) | cv_v2 external317, Kaggle ADK | 0/317 canonical; interrupted | [Aborted audit](2026-10-08_049_live-swe-agent-recovery-v1-kaggle-cv2/metrics.json) | inconclusive |
| [2026-10-08_048_mini-swe-agent-recovery-v1-kaggle-cv2](2026-10-08_048_mini-swe-agent-recovery-v1-kaggle-cv2/experiment.md) | cv_v2 external317, Kaggle ADK | 0/317 canonical; interrupted | [Aborted audit](2026-10-08_048_mini-swe-agent-recovery-v1-kaggle-cv2/metrics.json) | inconclusive |
| [2026-10-08_040_mini-swe-agent-kaggle-cv2](2026-10-08_040_mini-swe-agent-kaggle-cv2/experiment.md) | cv_v2 external317, Andrey budgets | 317/317; 77 PASS | [Done; 24.29% all](2026-10-08_040_mini-swe-agent-kaggle-cv2/metrics.json) | inconclusive |
| [2026-10-08_041_live-swe-agent-kaggle-cv2](2026-10-08_041_live-swe-agent-kaggle-cv2/experiment.md) | cv_v2 external317, Andrey budgets | 317/317; 78 PASS | [Done; 24.61% all](2026-10-08_041_live-swe-agent-kaggle-cv2/metrics.json) | inconclusive |
| [2026-10-08_042_swe-agent-kaggle-cv2](2026-10-08_042_swe-agent-kaggle-cv2/experiment.md) | cv_v2 external317, Andrey budgets | 317/317; 73 PASS | [Done; 23.03% all](2026-10-08_042_swe-agent-kaggle-cv2/metrics.json) | inconclusive |
| [2026-10-08_043_agentless-kaggle-cv2](2026-10-08_043_agentless-kaggle-cv2/experiment.md) | cv_v2 external317, Andrey budgets | 317/317; 16 PASS | [Done; 5.05% all](2026-10-08_043_agentless-kaggle-cv2/metrics.json) | inconclusive |
| [2026-10-08_044_openhands-kaggle-cv2](2026-10-08_044_openhands-kaggle-cv2/experiment.md) | cv_v2 external317, Andrey budgets | 317/317; 52 PASS | [Done; 16.40% all](2026-10-08_044_openhands-kaggle-cv2/metrics.json) | inconclusive |
| [2026-10-08_045_opencode-kaggle-cv2](2026-10-08_045_opencode-kaggle-cv2/experiment.md) | cv_v2 external317, Andrey budgets | 317/317; 88 PASS | [Done; 27.76% all](2026-10-08_045_opencode-kaggle-cv2/metrics.json) | inconclusive |
| [2026-10-08_046_qwen-code-kaggle-cv2](2026-10-08_046_qwen-code-kaggle-cv2/experiment.md) | cv_v2 external317, Andrey budgets | 317/317; 58 PASS | [Done; 18.30% all](2026-10-08_046_qwen-code-kaggle-cv2/metrics.json) | inconclusive |
| [2026-10-08_047_baseline-kaggle-cv2](2026-10-08_047_baseline-kaggle-cv2/experiment.md) | cv_v2 external317, Andrey budgets | 317/317; 84 PASS | [Done; 26.50% all](2026-10-08_047_baseline-kaggle-cv2/metrics.json) | inconclusive |
| [2026-10-08_032_mini-swe-agent-kaggle-cv2](2026-10-08_032_mini-swe-agent-kaggle-cv2/experiment.md) | cv_v2 external317, 32-worker pilot | 0/317 partial; 0 PASS | [Stopped metrics](2026-10-08_032_mini-swe-agent-kaggle-cv2/metrics.json) | aborted/inconclusive |
| [2026-10-08_033_live-swe-agent-kaggle-cv2](2026-10-08_033_live-swe-agent-kaggle-cv2/experiment.md) | cv_v2 external317, 32-worker pilot | 1/317 partial; 0 PASS | [Stopped metrics](2026-10-08_033_live-swe-agent-kaggle-cv2/metrics.json) | aborted/inconclusive |
| [2026-10-08_034_swe-agent-kaggle-cv2](2026-10-08_034_swe-agent-kaggle-cv2/experiment.md) | cv_v2 external317, 32-worker pilot | 0/317 partial; 0 PASS | [Stopped metrics](2026-10-08_034_swe-agent-kaggle-cv2/metrics.json) | aborted/inconclusive |
| [2026-10-08_035_agentless-kaggle-cv2](2026-10-08_035_agentless-kaggle-cv2/experiment.md) | cv_v2 external317, 32-worker pilot | 1/317 partial; 0 PASS | [Stopped metrics](2026-10-08_035_agentless-kaggle-cv2/metrics.json) | aborted/inconclusive |
| [2026-10-08_036_openhands-kaggle-cv2](2026-10-08_036_openhands-kaggle-cv2/experiment.md) | cv_v2 external317, 32-worker pilot | 1/317 partial; 0 PASS | [Stopped metrics](2026-10-08_036_openhands-kaggle-cv2/metrics.json) | aborted/inconclusive |
| [2026-10-08_037_opencode-kaggle-cv2](2026-10-08_037_opencode-kaggle-cv2/experiment.md) | cv_v2 external317, 32-worker pilot | 0/317 partial; 0 PASS | [Stopped metrics](2026-10-08_037_opencode-kaggle-cv2/metrics.json) | aborted/inconclusive |
| [2026-10-08_038_qwen-code-kaggle-cv2](2026-10-08_038_qwen-code-kaggle-cv2/experiment.md) | cv_v2 external317, 32-worker pilot | 1/317 partial; 0 PASS | [Stopped metrics](2026-10-08_038_qwen-code-kaggle-cv2/metrics.json) | aborted/inconclusive |
| [2026-10-08_039_baseline-kaggle-cv2](2026-10-08_039_baseline-kaggle-cv2/experiment.md) | cv_v2 external317, 32-worker pilot | 0/317 partial; 0 PASS | [Stopped metrics](2026-10-08_039_baseline-kaggle-cv2/metrics.json) | aborted/inconclusive |
| [2026-10-08_025_mini-swe-agent-kaggle-cv2](2026-10-08_025_mini-swe-agent-kaggle-cv2/experiment.md) | cv_v2 external317, unbounded Kaggle ADK | 3/317 partial; 1 PASS | [Stopped metrics](2026-10-08_025_mini-swe-agent-kaggle-cv2/metrics.json) | aborted/inconclusive |
| [2026-10-08_026_live-swe-agent-kaggle-cv2](2026-10-08_026_live-swe-agent-kaggle-cv2/experiment.md) | cv_v2 external317, unbounded Kaggle ADK | 5/317 partial; 2 PASS | [Stopped metrics](2026-10-08_026_live-swe-agent-kaggle-cv2/metrics.json) | aborted/inconclusive |
| [2026-10-08_027_swe-agent-kaggle-cv2](2026-10-08_027_swe-agent-kaggle-cv2/experiment.md) | cv_v2 external317, unbounded Kaggle ADK | 5/317 partial; 2 PASS | [Stopped metrics](2026-10-08_027_swe-agent-kaggle-cv2/metrics.json) | aborted/inconclusive |
| [2026-10-08_028_agentless-kaggle-cv2](2026-10-08_028_agentless-kaggle-cv2/experiment.md) | cv_v2 external317, unbounded Kaggle ADK | 1/317 partial; 1 PASS | [Stopped metrics](2026-10-08_028_agentless-kaggle-cv2/metrics.json) | aborted/inconclusive |
| [2026-10-08_029_openhands-kaggle-cv2](2026-10-08_029_openhands-kaggle-cv2/experiment.md) | cv_v2 external317, unbounded Kaggle ADK | 3/317 partial; 0 PASS | [Stopped metrics](2026-10-08_029_openhands-kaggle-cv2/metrics.json) | aborted/inconclusive |
| [2026-10-08_030_opencode-kaggle-cv2](2026-10-08_030_opencode-kaggle-cv2/experiment.md) | cv_v2 external317, unbounded Kaggle ADK | 6/317 partial; 1 PASS | [Stopped metrics](2026-10-08_030_opencode-kaggle-cv2/metrics.json) | aborted/inconclusive |
| [2026-10-08_031_qwen-code-kaggle-cv2](2026-10-08_031_qwen-code-kaggle-cv2/experiment.md) | cv_v2 external317, unbounded Kaggle ADK | 5/317 partial; 2 PASS | [Stopped metrics](2026-10-08_031_qwen-code-kaggle-cv2/metrics.json) | aborted/inconclusive |
| [2026-10-08_018_mini-swe-agent-kaggle-cv2](2026-10-08_018_mini-swe-agent-kaggle-cv2/experiment.md) | cv_v2 external317, Kaggle ADK | 8/317 partial | [Stopped metrics](2026-10-08_018_mini-swe-agent-kaggle-cv2/metrics.json) | aborted/inconclusive |
| [2026-10-08_019_live-swe-agent-kaggle-cv2](2026-10-08_019_live-swe-agent-kaggle-cv2/experiment.md) | cv_v2 external317, Kaggle ADK | 7/317 partial | [Stopped metrics](2026-10-08_019_live-swe-agent-kaggle-cv2/metrics.json) | aborted/inconclusive |
| [2026-10-08_020_swe-agent-kaggle-cv2](2026-10-08_020_swe-agent-kaggle-cv2/experiment.md) | cv_v2 external317, Kaggle ADK | 8/317 partial | [Stopped metrics](2026-10-08_020_swe-agent-kaggle-cv2/metrics.json) | aborted/inconclusive |
| [2026-10-08_021_agentless-kaggle-cv2](2026-10-08_021_agentless-kaggle-cv2/experiment.md) | cv_v2 external317, Kaggle ADK | 5/317 partial | [Stopped metrics](2026-10-08_021_agentless-kaggle-cv2/metrics.json) | aborted/inconclusive |
| [2026-10-08_022_openhands-kaggle-cv2](2026-10-08_022_openhands-kaggle-cv2/experiment.md) | cv_v2 external317, Kaggle ADK | 4/317 partial | [Stopped metrics](2026-10-08_022_openhands-kaggle-cv2/metrics.json) | aborted/inconclusive |
| [2026-10-08_023_opencode-kaggle-cv2](2026-10-08_023_opencode-kaggle-cv2/experiment.md) | cv_v2 external317, Kaggle ADK | 8/317 partial | [Stopped metrics](2026-10-08_023_opencode-kaggle-cv2/metrics.json) | aborted/inconclusive |
| [2026-10-08_024_qwen-code-kaggle-cv2](2026-10-08_024_qwen-code-kaggle-cv2/experiment.md) | cv_v2 external317, Kaggle ADK | 5/317 partial | [Stopped metrics](2026-10-08_024_qwen-code-kaggle-cv2/metrics.json) | aborted/inconclusive |
| [2026-10-08_017_qwen-code-qwen-context-v1-native](2026-10-08_017_qwen-code-qwen-context-v1-native/experiment.md) | cv_v1 dev, native | 55/75 partial | [Stopped metrics](2026-10-08_017_qwen-code-qwen-context-v1-native/metrics.json) | aborted/inconclusive |
| [2026-10-08_016_opencode-provider-budget-v1-native](2026-10-08_016_opencode-provider-budget-v1-native/experiment.md) | cv_v1 dev, native | 68/75 partial | [Stopped metrics](2026-10-08_016_opencode-provider-budget-v1-native/metrics.json) | aborted/inconclusive |
| [2026-10-08_015_agentless-agentless-context-v1-native](2026-10-08_015_agentless-agentless-context-v1-native/experiment.md) | cv_v1 dev, native | 29/75 partial | [Stopped metrics](2026-10-08_015_agentless-agentless-context-v1-native/metrics.json) | aborted/inconclusive |
| [2026-10-08_014_openhands-native](2026-10-08_014_openhands-native/experiment.md) | cv_v1 dev, native | 28/75 partial | [Stopped metrics](2026-10-08_014_openhands-native/metrics.json) | aborted/inconclusive |
| [2026-10-07_013_swe-agent-swe-context-v1-native](2026-10-07_013_swe-agent-swe-context-v1-native/experiment.md) | cv_v1 dev, native unseeded | 42/75; 25 PASS, stopped after shell import loop | [Aborted](2026-10-07_013_swe-agent-swe-context-v1-native/metrics.json) | inconclusive |
| [2026-10-07_012_agentless-native](2026-10-07_012_agentless-native/experiment.md) | cv_v1 dev, native unseeded | 9/75; 1 PASS, user-stopped | [Aborted](2026-10-07_012_agentless-native/metrics.json) | inconclusive |
| [2026-10-07_011_swe-agent-heredoc-v1-native](2026-10-07_011_swe-agent-heredoc-v1-native/experiment.md) | cv_v1 dev, native unseeded | 11/75; 2 PASS, stopped after context exits | [Aborted](2026-10-07_011_swe-agent-heredoc-v1-native/metrics.json) | inconclusive |
| [2026-10-07_010_mini-swe-agent-context-v1-native](2026-10-07_010_mini-swe-agent-context-v1-native/experiment.md) | cv_v1 dev, native unseeded | 12/75; 4 PASS, user-stopped | [Aborted](2026-10-07_010_mini-swe-agent-context-v1-native/metrics.json) | inconclusive |
| [2026-10-07_009_live-swe-agent-context-v1-native](2026-10-07_009_live-swe-agent-context-v1-native/experiment.md) | cv_v1 dev, native unseeded | 75/75 | [Metrics](2026-10-07_009_live-swe-agent-context-v1-native/metrics.json) | inconclusive |
| [2026-10-07_008_agentless-native](2026-10-07_008_agentless-native/experiment.md) | cv_v1 dev, native unseeded | 16/75; invalid visible-test collection | [Invalid](2026-10-07_008_agentless-native/metrics.json) | inconclusive |
| [2026-10-07_007_swe-agent-native](2026-10-07_007_swe-agent-native/experiment.md) | cv_v1 dev, native unseeded | 66/75; 14 PASS, user-stopped | [Aborted](2026-10-07_007_swe-agent-native/metrics.json) | inconclusive |
| [2026-10-07_006_agentless-native](2026-10-07_006_agentless-native/experiment.md) | cv_v1 dev, native unseeded | 3/75; invalid transport | [Invalid](2026-10-07_006_agentless-native/metrics.json) | inconclusive |
| [2026-10-07_005_swe-agent-native](2026-10-07_005_swe-agent-native/experiment.md) | cv_v1 dev, native unseeded | 20/75; invalid transport | [Invalid](2026-10-07_005_swe-agent-native/metrics.json) | inconclusive |
| [2026-10-07_004_live-swe-agent-native](2026-10-07_004_live-swe-agent-native/experiment.md) | cv_v1 dev, native unseeded | 75/75; 30 PASS | [Done; 40.00% all / 42.37% healthy](2026-10-07_004_live-swe-agent-native/metrics.json) | inconclusive |
| [2026-10-07_003_mini-swe-agent-native](2026-10-07_003_mini-swe-agent-native/experiment.md) | cv_v1 dev, native unseeded | 75/75; 31 PASS | [Done; 41.33% all / 47.46% healthy](2026-10-07_003_mini-swe-agent-native/metrics.json) | inconclusive |
| [2026-10-07_002_no-lora-selection](2026-10-07_002_no-lora-selection/experiment.md) | cv_v1 selection, aggregate only | 27/27 | [Metrics](2026-10-07_002_no-lora-selection/metrics.json) | baseline |
| [2026-10-06_001_no-lora-sample](2026-10-06_001_no-lora-sample/experiment.md) | cv_v1 dev, unseeded replicate | 75/75; 38 PASS | [Done; 50.67% all / 55.93% healthy](2026-10-06_001_no-lora-sample/metrics.json) | baseline |

The user-stopped organizer sample is retained in ignored `.runtime/stopped-runs/`.
The historical cv_v1 baseline is the [no-LoRA sample](2026-10-06_001_no-lora-sample/experiment.md).
Its results cannot reuse the stopped sample's rows.

## Frozen splits

Active [cv_v2](_splits/cv_v2/manifest.json) uses Andrey's exact external317 across 194 repositories. New run scores use this set; historical cv_v1 scores are not directly comparable.

[cv_v1](_splits/cv_v1/README.md): dev75 / selection27 / final27, with smoke13 inside dev.
Historical IDs and hashes are unchanged.
The append-only final access log retains public metadata exposure and earlier
user-authorized all129 environment audits. Those records are not research experiments.
Local-final blindness remains qualified; independent external_blind confirmation is required.
| [2026-10-10_303_baseline-control360-regression](2026-10-10_303_baseline-control360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40 | done | 11/40; reference; incomplete DVC usage |
| [2026-10-10_304_baseline-greedy360-regression](2026-10-10_304_baseline-greedy360-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40 | done | 13/40;4 gains2 losses;repeat unchanged |
| [2026-10-10_305_baseline-literal-headroom6144-regression](2026-10-10_305_baseline-literal-headroom6144-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40 | done | 8/40;combined gain not stable |
| [2026-10-10_306_baseline-literal-greedy6144-regression](2026-10-10_306_baseline-literal-greedy6144-regression/experiment.md) | cv_v2 targeted_regression, 360s | 40 | done | 10/40;within-policy net+2;below baseline;incomplete usage |
| [2026-10-10_307_baseline-control360-regression](2026-10-10_307_baseline-control360-regression/experiment.md) | cv_v2 targeted_regression,360s | 40 | done | 12/40;complete usage;reference only |
| [2026-10-10_308_baseline-greedy360-regression](2026-10-10_308_baseline-greedy360-regression/experiment.md) | cv_v2 targeted_regression,360s | 40 | done | 12/40;4 gains4 losses;PASS gain does not repeat;lower fitted mean |
| [2026-10-10_309_baseline-shell-edits360-regression](2026-10-10_309_baseline-shell-edits360-regression/experiment.md) | cv_v2 targeted_regression,360s | 40 | done | 12/40;4 gains4 losses versus baseline;no stable shell gain |
| [2026-10-10_310_baseline-shell-greedy360-regression](2026-10-10_310_baseline-shell-greedy360-regression/experiment.md) | cv_v2 targeted_regression,360s | 40 | done | 10/40;3 gains5 losses versus shell control;incomplete DVC usage |
| [2026-10-10_311_baseline-control360-regression](2026-10-10_311_baseline-control360-regression/experiment.md) | cv_v2 targeted_regression,360s | 40 | done | 10/40;complete usage;reference only |
| [2026-10-10_312_baseline-behavior360-regression](2026-10-10_312_baseline-behavior360-regression/experiment.md) | cv_v2 targeted_regression,360s | 40 | done | 13/40;5 gains2 losses;quality inconclusive;missing compaction usage and fails2h reserve |
| [2026-10-10_313_baseline-greedy360-regression](2026-10-10_313_baseline-greedy360-regression/experiment.md) | cv_v2 targeted_regression,360s | 40 | done | 12/40;3 gains1 loss versus0.2;no stable repeated temperature quality gain |
| [2026-10-10_314_baseline-behavior-greedy360-regression](2026-10-10_314_baseline-behavior-greedy360-regression/experiment.md) | cv_v2 targeted_regression,360s | 40 | done | 10/40;1 gain3 losses versus greedy control;missing compaction usage and fails2h reserve |
| [2026-10-10_315_baseline-control360-regression](2026-10-10_315_baseline-control360-regression/experiment.md) | cv_v2 targeted_regression,360s | 40 | done | 13/40;complete usage;fitted reserve passes;reference only |
| [2026-10-10_316_baseline-behavior360-regression](2026-10-10_316_baseline-behavior360-regression/experiment.md) | cv_v2 targeted_regression,360s | 40 | done | 8/40;2 gains7 losses versus315;complete usage;fails2h reserve |
| [2026-10-10_317_baseline-behavior-inline360-regression](2026-10-10_317_baseline-behavior-inline360-regression/experiment.md) | cv_v2 targeted_regression,360s | 40 | done | 11/40;6 gains3 losses versus316 but2 gains4 losses versus315;reserve margin61s;no promotion |
| [2026-10-10_318_baseline-behavior-direct360-regression](2026-10-10_318_baseline-behavior-direct360-regression/experiment.md) | cv_v2 targeted_regression,360s | 40 | done | 15/40;6 gains2 losses versus317;3 gains1 loss versus315;quality inconclusive;fails2h reserve by846s |
| [2026-10-10_319_baseline-control360-regression](2026-10-10_319_baseline-control360-regression/experiment.md) | cv_v2 targeted_regression,360s | 40 | done | 10/40;complete usage;reference only |
| [2026-10-10_320_baseline-behavior-direct360-regression](2026-10-10_320_baseline-behavior-direct360-regression/experiment.md) | cv_v2 targeted_regression,360s | 40 | done | 12/40;5 gains3 losses;one unknown model usage;no promotion |
| [2026-10-10_321_baseline-import-direct360-regression](2026-10-10_321_baseline-import-direct360-regression/experiment.md) | cv_v2 targeted_regression,360s | 40 | done | 10/40;3 gains3 losses;complete usage;no promotion |
| [2026-10-10_322_baseline-behavior-inline-only360-regression](2026-10-10_322_baseline-behavior-inline-only360-regression/experiment.md) | cv_v2 targeted_regression,360s | 40 | done | 13/40;7 gains4 losses versus baseline;6 gains5 losses versus320;18s fitted reserve margin;no promotion |
| [2026-10-10_323_baseline-control360-cv2](2026-10-10_323_baseline-control360-cv2/experiment.md) | cv_v2 full_comparison,360s | 6/317 observed | — | stopped,technical rejection |
| [2026-10-10_324_baseline-behavior-inline-only360-cv2](2026-10-10_324_baseline-behavior-inline-only360-cv2/experiment.md) | cv_v2 full_comparison,360s | 6/317 observed | — | stopped,technical rejection |
| [2026-10-10_325_baseline-staged-review-required360-cv2](2026-10-10_325_baseline-staged-review-required360-cv2/experiment.md) | cv_v2 full_comparison,360s | 5/317 observed | — | stopped,technical rejection |
| [2026-10-10_326_baseline-staged-review-conditional360-cv2](2026-10-10_326_baseline-staged-review-conditional360-cv2/experiment.md) | cv_v2 full_comparison,360s | 5/317 observed | — | stopped,technical rejection |
| [2026-10-10_327_baseline-staged-analyze-medium360-cv2](2026-10-10_327_baseline-staged-analyze-medium360-cv2/experiment.md) | cv_v2 full_comparison,360s | 6/317 observed | — | stopped,technical rejection |
| [2026-10-10_328_baseline-staged-analyze-deep360-cv2](2026-10-10_328_baseline-staged-analyze-deep360-cv2/experiment.md) | cv_v2 full_comparison,360s | 6/317 observed | — | stopped,technical rejection |
| [2026-10-10_329_baseline-staged-repair-medium360-cv2](2026-10-10_329_baseline-staged-repair-medium360-cv2/experiment.md) | cv_v2 full_comparison,360s | 6/317 observed | — | stopped,technical rejection |
| [2026-10-10_330_baseline-staged-repair-deep360-cv2](2026-10-10_330_baseline-staged-repair-deep360-cv2/experiment.md) | cv_v2 full_comparison,360s | 4/317 observed | — | stopped,technical rejection |
| [2026-10-10_331_baseline-control360-cv2](2026-10-10_331_baseline-control360-cv2/experiment.md) | cv_v2 full_comparison, 360s | 106/317 = 33.44% | Complete outcomes; usage unknown in 1 | done; baseline |
| [2026-10-10_332_baseline-behavior-inline-only360-cv2](2026-10-10_332_baseline-behavior-inline-only360-cv2/experiment.md) | cv_v2 full_comparison, 360s | 102/317 = 32.18% | Complete outcomes; usage unknown in 2 | done; inconclusive |
| [2026-10-10_333_baseline-staged-review-required-single360-cv2](2026-10-10_333_baseline-staged-review-required-single360-cv2/experiment.md) | cv_v2 full_comparison, 360s | 79/317 = 24.92% | Complete outcomes; usage unknown in 3 | done; reject |
| [2026-10-10_334_baseline-staged-review-conditional-single360-cv2](2026-10-10_334_baseline-staged-review-conditional-single360-cv2/experiment.md) | cv_v2 full_comparison, 360s | 77/317 = 24.29% | Complete outcomes; usage unknown in 3 | done; reject |
| [2026-10-10_335_baseline-staged-analyze-medium-single360-cv2](2026-10-10_335_baseline-staged-analyze-medium-single360-cv2/experiment.md) | cv_v2 full_comparison, 360s | 70/317 = 22.08% | Complete outcomes; usage unknown in 4 | done; reject |
| [2026-10-10_336_baseline-staged-analyze-deep-single360-cv2](2026-10-10_336_baseline-staged-analyze-deep-single360-cv2/experiment.md) | cv_v2 full_comparison, 360s | 55/317 = 17.35% | Complete outcomes; usage unknown in 5 | done; reject |
| [2026-10-10_337_baseline-staged-repair-medium-single360-cv2](2026-10-10_337_baseline-staged-repair-medium-single360-cv2/experiment.md) | cv_v2 full_comparison, 360s | 95/317 = 29.97% | Complete outcomes; usage unknown in 2 | done; reject |
| [2026-10-10_338_baseline-staged-repair-deep-single360-cv2](2026-10-10_338_baseline-staged-repair-deep-single360-cv2/experiment.md) | cv_v2 full_comparison, 360s | 86/317 = 27.13% | Complete outcomes; usage unknown in 2 | done; reject |
| [2026-10-10_345_glm-w4-verified-compression100](2026-10-10_345_glm-w4-verified-compression100/experiment.md) | external development,100 families | 0 verified originals/5 observed;15 attempts | Wide GLM → action compression → fresh replay | aborted; context failure;95 unrun |
| [2026-10-10_346_glm-w4-compaction-compression100](2026-10-10_346_glm-w4-compaction-compression100/experiment.md) | Same fixed100 development tasks | 10 outcomes;3 independently audited SFT records;90 unfinished | Audited compaction → verified action replay | aborted; user changed teacher contract |
| [2026-10-10_347_glm-reference-guided100](2026-10-10_347_glm-reference-guided100/experiment.md) | Same fixed100 development tasks | 88 audited catalog replays/100 outcomes | Privileged reference → literal actions → fresh verified replay | done; full solver SFT unapproved |
| [2026-10-10_348_glm-reference-grounding100](2026-10-10_348_glm-reference-grounding100/experiment.md) | Same fixed100 development tasks | 96 audited catalog replays/100;8 gains/0 losses | Official read boundaries + optional format-check retry | done; full solver SFT unapproved |
| [2026-10-11_349_glm-reference-rollout-quality100](2026-10-11_349_glm-reference-rollout-quality100/experiment.md) | Same fixed100 development tasks | — | Judgment → actual tool rollout → causal compressed replay | aborted: ADK literal-source interpolation |
| [2026-10-11_350_glm-literal-rollout-quality100](2026-10-11_350_glm-literal-rollout-quality100/experiment.md) | Same fixed100 development tasks | 100 outcomes;23 audited;7 manually approved | Literal-source judging → real rollout → causal replay | done;16 manual holds preserved |
| [2026-10-11_351_glm-automatic-action-sft100](2026-10-11_351_glm-automatic-action-sft100/experiment.md) | Same fixed100 mined development tasks | 100 outcomes;36 automatically and independently approved | Automatic eligibility → real solve → actions-only causal replay | done; two possible unknown interrupted costs |
| [2026-10-11_352_glm-automatic-guarded-action-sft100](2026-10-11_352_glm-automatic-guarded-action-sft100/experiment.md) | Same fixed100 mined development tasks | — | Automatic eligibility → real solve → actions-only causal replay | stopped; partial3/100 |
| [2026-10-11_353_glm-automatic-shell-probe-sft100](2026-10-11_353_glm-automatic-shell-probe-sft100/experiment.md) | Same fixed100 mined development tasks | 63 initial;76/100 after separately registered guard audit | Automatic eligibility → real solve → dependency-closed shell-probe replay | done; original and derived exports preserved |
| [2026-10-12_354_frozen-original-compression20](2026-10-12_354_frozen-original-compression20/experiment.md) | Fixed20 saved qualified originals, four matched arms | A10, B10, C15, D7 audited/20; negative-control diagnosis withdrawn | Omission selector, causal retention and evidence-bound semantic review | done; initial semantic selection unqualified |
| [2026-10-12_355_indexed-review-compression20](2026-10-12_355_indexed-review-compression20/experiment.md) | Same fixed20 saved originals, matched A/E arms | A11, E12 audited/20 | Causal omission compression + indexed actual-output requirement review | done;5 gains/4 losses; negative label withdrawn |
| [2026-10-12_356_evidence-review-compression100](2026-10-12_356_evidence-review-compression100/experiment.md) | Complete same100 saved originals, matched E/F arms | E55/100; F66/100 | Exact schema quotation recovers13, loses2; 200 outcomes, fresh usage complete | done; original negative-control label withdrawn, no semantic promotion |
| [2026-10-12_357_issue-authority-compression100](2026-10-12_357_issue-authority-compression100/experiment.md) | Complete same100 saved originals, matched F/G arms | F63/100; G75/100 | Original-issue authority and bounded citation/JSON repair;16 gains/4 losses | done F63/100 G75/100; user selected353 for scale |
| [2026-10-12_358_glm-restore76-sft1000](2026-10-12_358_glm-restore76-sft1000/experiment.md) | Frozen1000 mined tasks,591 families; fresh all stages | — | User-selected353 + audit-v4; same policies/budgets; reproduced76/100 | stopped977/1000;643 provisional action-only acceptances, final audit incomplete |
| [2026-10-14_359_glm-causal-reasoning-sft1000](2026-10-14_359_glm-causal-reasoning-sft1000/experiment.md) | Exact358 fixed1000 IDs,591 families; fresh all stages | — | Verified reasoning/action SFT; prefix claim checks, real replay, target masks and native/semantic audits | stopped63/1000;37 provisional acceptances, final audit incomplete |
| [2026-10-14_360_gemma-action-sft643](2026-10-14_360_gemma-action-sft643/experiment.md) | All643 independently audited old358 action-only records | One epoch; adapter rejected after matched60 evaluation | QAT-compatible rank16 LoRA, no truncation/packing | done; no further SFT authorized |
| [2026-10-14_361_baseline-control360-sft60-regression](2026-10-14_361_baseline-control360-sft60-regression/experiment.md) | Fixed60 external317 development tasks | 22/60 | Contemporaneous unchanged331 no-LoRA control | done |
| [2026-10-14_362_baseline-action-sft360-sft60-regression](2026-10-14_362_baseline-action-sft360-sft60-regression/experiment.md) | Same fixed60 development tasks | 12/60;2 gains/12 losses | Sole final old-action LoRA versus361 | done; adapter rejected |
| [2026-10-15_363_natural-causal-selection24](2026-10-15_363_natural-causal-selection24/experiment.md) | First24 source-order tasks from unchanged1000; two fresh arms | 0/24 vs1/24 audited | Natural public re-solving, common causal factual audit; single generation versus pending response selection | 48/48 complete; one gain, higher cost and inconsistent critic calibration; no promotion |

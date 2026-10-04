# Ready tools for executable SWE data

Primary-source review: 2026-10-04. This catalog covers discovery, parsing, environment
construction, synthesis, cleaning, deduplication and trajectory generation. Listed
tools are available upstream; **none has yet been reproduced in our pipeline**.
Canonical task/verifier/trace contracts: [mining.md](mining.md). Validation: [cv_v1](validation.md).

## Discovery and parsing

| Tool/source | Ready component | What we must still implement/check |
|---|---|---|
| [GitHub REST pull requests](https://docs.github.com/en/rest/pulls/pulls), issues/comments/commits | Historical PR metadata, links, commit/file/diff endpoints and pagination | Complete pagination, rate-limit/retry cache, pre-fix text provenance, license and base-parent resolution |
| [GH Archive](https://www.gharchive.org/) | Public GitHub event history for large candidate discovery | Events are an index, not complete PR snapshots or executable tasks; hydrate via API/git |
| [SWE-bench collection code](https://github.com/SWE-bench/SWE-bench/tree/main/swebench/collect) | Existing PR/issue collection and task-schema reference | Extend repo diversity, historical text/leak checks, robust merge history and our compatibility rules |
| [SWE-Factory](https://github.com/DeepSoftwareAnalytics/swe-factory) | GitHub issue/PR collection in data_collection/collect plus environment building | Ready end-to-end candidate; inspect patterns, licenses, leak checks and functional-versus-error failures |
| [SWE-Next](https://github.com/TIGER-AI-Lab/SWE-Next), [paper](https://arxiv.org/abs/2603.20691) | Released real-PR pipeline and reusable repo-quarter environment profiles; Apache-2.0 toolkit | Set PR_GEN_TRAJ=0 before A+B freeze; quarter caches require per-base verification; inspect synthetic issue generation and image publishing |
| Git checkout/archive with exact SHA | Historical production snapshot and diff | Reproducible caches; submodule/LFS checks; never substitute current default branch |
| [Tree-sitter Python bindings](https://github.com/tree-sitter/py-tree-sitter), Python ast | Symbol/source inventories and structural parsing | Include async; pin grammar; tolerate syntax-version gaps; no complete call-graph claim |
| [python-unidiff](https://github.com/matiasb/python-unidiff) | Unified-diff parsing and file/hunk metadata | Test/production separation is semantic and task-specific, not a filename-only filter |

PR API body fields can be edited after the fix. Preserve timestamp/source evidence
and quarantine solution-bearing text. Event timestamps alone do not reconstruct a
historical issue version. Graphs and search assets use the base checkout only.

## Environment builders, verifiers and synthesis

| Source | Released component | Local adoption boundary |
|---|---|---|
| [SWE-bench](https://github.com/SWE-bench/SWE-bench) | Docker evaluation, test-spec/log parsing and benchmark schema | Adapt protected-file restoration, nonempty required JUnit and solver/evaluator separation |
| [SWE-rebench-V2 builder](https://github.com/SWE-rebench/SWE-rebench-V2) | Annotation/installer prompts, base/instance Docker construction, evaluation and log parsers; MIT toolkit | This repo does not expose the entire internal discovery crawler. Supply normalized candidate data; generated descriptions/parsers need leak and FAIL→PASS audits |
| [OpenSWE / daVinci-Env](https://github.com/GAIR-NLP/OpenSWE), [paper](https://arxiv.org/abs/2603.13023) | Agentic Docker/eval construction, distributed build and quality filtering; AGPL-3.0 | Supply source repo cache and PR records. Released environment scale, curated subset and licensing variants differ; exact protected-test behavior needs review |
| [SWE-Factory/SWE-Builder](https://github.com/DeepSoftwareAnalytics/swe-factory), [paper](https://arxiv.org/abs/2506.10954) | Repository exploration, Docker/eval generation, environment memory and Fail2Pass validation | Source collector is released; independently reject error-to-pass and leaked tests, then adapt competition constraints |
| [SWE-smith](https://github.com/SWE-bench/SWE-smith), [paper](https://arxiv.org/abs/2504.21798) | Environment/task synthesis and trajectory pipeline; MIT toolkit | Linux/Docker; real-PR controls, upstream licenses and repo-disjoint synthetic data |
| [SWE-Gym](https://github.com/SWE-Gym/SWE-Gym) | Executable Python tasks/environments and agent-trajectory recipes | Bootstrap/control pool after overlap, dependency and evaluator audit |
| [R2E-Gym](https://github.com/R2E-Gym/R2E-Gym) | Procedural executable environments and training/rollout integration | Synthetic branch; Full/Subset releases differ; port exact tool/verification semantics |
| [SWE-Universe](https://arxiv.org/abs/2602.02361), [Scale-SWE](https://arxiv.org/abs/2602.09892) | Scalable PR/environment construction methods | Paper/published data availability is not proof of a complete reusable crawler or our attainable throughput |

Concrete SWE-rebench-V2 entry points reviewed in its README:
`scripts/annotation_script.py`, `scripts/build_base_images.py`,
`scripts/build_instance_images.py`, `scripts/eval.py`, `lib/agent/log_parsers.py`,
and `prompts/annotations/` / `prompts/installer/`. Its annotation generation is
optional; no paid model calls are implied by choosing this tool.

OpenSWE exposes `scripts/prepare_baseimg.py`, `examples/run_one.sh`,
`examples/run.sh` and `scripts/build_images.py`. It expects historical PR JSONL and
repository caches; its builder is not a substitute for correct discovery/text provenance.
These paths describe upstream entry points, not commands already executed here.

SWE-Factory exposes data_collection/collect, app/main.py, evaluation/ and
scripts/judge_fail2pass.py. SWE-Next exposes run_pr_pipeline.zsh and a dataset-only
PR_GEN_TRAJ=0 mode. Before adopting its wrapper, inspect model calls, Docker pushes
and default side effects; choose local unpublished artifacts and the gated trajectory
mode explicitly. Environment reuse saves build cost only if each historical base
retains an independently checked functional verifier.

## Cleaning, deduplication, annotation and orchestration

| Tool | Ready functionality | Correct role in our data |
|---|---|---|
| [DataTrove](https://github.com/huggingface/datatrove) | Readers/writers, composable pipelines, MinHash, sentence/exact-substring dedup examples | CPU pilot curation and scale-out; retain whole task/trajectory objects rather than independently deleting turns |
| [NVIDIA NeMo Curator](https://github.com/NVIDIA-NeMo/Curator) | GPU/distributed filtering, classification, transformation and deduplication | Scale option after CPU pilot; current 2026 Ray architecture differs from old recipes; not a SWE verifier |
| [Data-Juicer](https://github.com/datajuicer/data-juicer) | Configurable cleaning/filtering/dedup recipes and agent-interaction quality operators | Metadata/trace quality and bad-case reports; structural/causal trace validation still required |
| [distilabel](https://github.com/argilla-io/distilabel) | Synthetic text/annotation and AI-feedback pipelines | Issue/skill annotation orchestration only after leak review; current README notes maintainer transition, so pin a tested revision |
| [NeMo Data Designer](https://github.com/NVIDIA-NeMo/DataDesigner) | Synthetic-data generation from scratch or seed records | Structured annotations/task variations; never an executable-task or patch verifier |
| [mini-SWE-agent](https://github.com/SWE-agent/mini-swe-agent), [OpenHands](https://github.com/All-Hands-AI/OpenHands) | Existing agent/tool trajectory engines | Offline teacher factories; compare against frozen A+B policy, then project/re-execute compatible actions |
| [gskill](https://gepa-ai.github.io/gepa/blog/2026/02/18/automatically-learning-skills-for-coding-agents/), [GEPA releases](https://github.com/gepa-ai/gepa/releases) | Released gepa.gskill module: SWE-smith tasks plus GEPA skill evolution | Development-only skill generation; unseen-repo selection and compressed deployment artifacts |

Use exact hashes for IDs/patches/tests and similarity checks for problem/code objects.
Deduplication connects repo/fork families, issue/PR chains, same-base tasks and near-
duplicate changes **before** pool assignment. Blanket boilerplate removal from code,
licenses, prompts or tool logs can corrupt causality/attribution. Preserve raw originals,
transform hashes, reason-coded rejects and accepted task IDs.

LLM judges are optional quality triage; only fresh functional execution assigns accepted
task/trajectory labels. A generic text-generation tool cannot prove a task is solvable,
a patch passes, or a projected trajectory could occur under competition tools.

## Adoption sequence and acceptance report

1. During A+B, build a small external validation pilot using existing collector/schema
   plus a ready builder and manual pinned templates. No Gemma training or mass teacher
   traces are needed to establish these environments.
2. Freeze repo/fork/component pools before construction outputs or skills enter training.
3. Compare builders on the same candidate PRs: accepted functional tasks, build/setup
   cost, leakage/flake rejects, compatibility and diversity. Pin source commits/licenses.
4. Apply minimal structural/exact dedup first; add fuzzy/semantic processing only when
   it finds useful duplicates without damaging executable records.
5. After A+B freeze, scale accepted tasks and run the matched teacher bake-off; then
   collect verified observable trajectories under mining.md. Stage D follows its gates.

Report discovery→normalized→built→functional FAIL→gold PASS→competition-compatible→
accepted trace counts, per-repo/family coverage, costs/times, flakes, leak rejects,
licenses and hashes. Quarantine rejected tasks; never inflate counts by mixing raw
candidates, environment images, curated tasks and successful trajectories.

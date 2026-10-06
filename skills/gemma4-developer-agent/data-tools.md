# Ready tools for executable SWE data

Primary-source review: 2026-10-06. This catalog covers discovery, parsing, environment
construction, synthesis, cleaning, deduplication and trajectory generation. Listed
tools are available upstream. The local pilot executes Repo2RLEnv's GitHub collector
and Harbor emitter, unidiff parsing, datasketch MinHash and our strict Docker/JUnit gate.
The other builders have source-level audits, not matched execution comparisons.
Canonical task/verifier/trace contracts: [mining.md](mining.md). Validation: [cv_v1](validation.md).

## Discovery and parsing

| Tool/source | Ready component | What we must still implement/check |
|---|---|---|
| [GitHub REST pull requests](https://docs.github.com/en/rest/pulls/pulls), issues/comments/commits | Historical PR metadata, links, commit/file/diff endpoints and pagination | Complete pagination, rate-limit/retry cache, pre-fix text provenance, license and base-parent resolution |
| [GH Archive](https://www.gharchive.org/) | Public GitHub event history for large candidate discovery | Events are an index, not complete PR snapshots or executable tasks; hydrate via API/git |
| [SWE-bench collection code](https://github.com/SWE-bench/SWE-bench/tree/main/swebench/collect) | Existing PR/issue collection and task-schema reference | Extend repo diversity, historical text/leak checks, robust merge history and our compatibility rules |
| [Repo2RLEnv](https://github.com/huggingface/Repo2RLEnv) | Released GitHub collector, real-PR runtime tasks, environment bootstrap and Harbor emitter | Adopt collector/emitter; strengthen historical text, full-suite/repeat checks and import-error handling. Do not use pr_diff similarity as execution acceptance |
| [PyDriller](https://github.com/ishepard/pydriller), [GitPython](https://github.com/gitpython-developers/GitPython) | Commit traversal, file/diff/source metadata | Useful commit-only discovery branch; they do not link original issues or prove executable F2P. Exact git SHAs suffice for the bounded PR pilot |
| [PyGithub](https://github.com/PyGithub/PyGithub), [ghapi](https://github.com/fastai/ghapi), [GitHub CLI](https://cli.github.com/manual/gh_api) | Authenticated REST/GraphQL interfaces | Client choice does not solve temporal leakage, complete hydration or split isolation. The pilot uses gh credentials without exporting tokens |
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
| [SWE-bench-Live](https://github.com/microsoft/SWE-bench-Live), [RepoLaunch](https://github.com/microsoft/RepoLaunch) | Released repository/issue-PR crawling, task creation, agentic environment building and reusable setup results | Candidate for unknown repo setup. RepoLaunch 1.4.3 pins Pydantic 2.11.7, conflicting with this controller; isolate its worker environment. Builder readiness can tolerate some failures, so our stricter task gate remains mandatory |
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
| [datasketch](https://github.com/ekzhu/datasketch) | Small CPU MinHash/LSH primitives | Adopt deterministic signatures plus exact similarity confirmation for the bounded pilot; add scalable indexing and changed-code dedup before corpus scale |
| [NVIDIA NeMo Curator](https://github.com/NVIDIA-NeMo/Curator) | GPU/distributed filtering, classification, transformation and deduplication | Scale option after CPU pilot; current 2026 Ray architecture differs from old recipes; not a SWE verifier |
| [Data-Juicer](https://github.com/datajuicer/data-juicer) | Configurable cleaning/filtering/dedup recipes and agent-interaction quality operators | Metadata/trace quality and bad-case reports; structural/causal trace validation still required |
| [distilabel](https://github.com/argilla-io/distilabel) | Synthetic text/annotation and AI-feedback pipelines | Issue/skill annotation orchestration only after leak review; current README notes maintainer transition, so pin a tested revision |
| [NeMo Data Designer](https://github.com/NVIDIA-NeMo/DataDesigner) | Synthetic-data generation from scratch or seed records | Structured annotations/task variations; never an executable-task or patch verifier |
| [mini-SWE-agent](https://github.com/SWE-agent/mini-swe-agent), [OpenHands](https://github.com/All-Hands-AI/OpenHands) | Existing agent/tool trajectory engines | Offline teacher factories; compare against frozen A+B policy, then project/re-execute compatible actions |
| [Harbor](https://github.com/harbor-framework/harbor), [OpenEnv](https://github.com/huggingface/OpenEnv) | Portable task/agent execution and RL environment interfaces | Harbor task format is adopted through Repo2RLEnv. OpenEnv supplies step/reset/state integration, not a GitHub dataset crawler. Neither replaces original-issue provenance or our F2P verifier |
| [gskill](https://gepa-ai.github.io/gepa/blog/2026/02/18/automatically-learning-skills-for-coding-agents/), [GEPA releases](https://github.com/gepa-ai/gepa/releases) | Released gepa.gskill module: SWE-smith tasks plus GEPA skill evolution | Development-only skill generation; unseen-repo selection and compressed deployment artifacts |

Use exact hashes for IDs/patches/tests and similarity checks for problem/code objects.
Deduplication connects repo/fork families, issue/PR chains, same-base tasks and near-
duplicate changes **before** pool assignment. Blanket boilerplate removal from code,
licenses, prompts or tool logs can corrupt causality/attribution. Preserve raw originals,
transform hashes, reason-coded rejects and accepted task IDs.

LLM judges are optional quality triage; only fresh functional execution assigns accepted
task/trajectory labels. A generic text-generation tool cannot prove a task is solvable,
a patch passes, or a projected trajectory could occur under competition tools.

## Source audit and current implementation

[Source pins and license-file hashes](../../configs/data_pipeline/tools.lock.json) cover
20 downloaded public repositories. Selected entry points were inspected; this does
not imply exhaustive review of every file or end-to-end reproduction of every tool.
[The working pipeline](../../src/gemma4_agent/data_pipeline/README.md) is implemented
under src, with a thin scripts/data_pipeline entry point. No LLM API calls, teacher
rollouts, image publishing or upstream cache-pruning wrappers ran in this pilot.

Source findings that changed the adoption decision:

- SWE-bench collect/build_dataset.py and collect/utils.py provide useful normalization,
  but filename-substring splitting and current issue text need stricter treatment.
  The legacy Repo helper logs a token prefix; it is not used with our credentials.
- Repo2RLEnv github.py and emitter/harbor.py are reused directly at package 0.9.3.
  pipelines/pr_runtime_validate.py permits ERROR-to-PASS and reuses a sandbox; its
  final acceptance does not require every post-fix test to pass. Our gate instead
  uses clean independent containers, complete-suite gold PASS and stable repeats.
  Its PR-body fallback is disabled in our issue extraction.
- SWE-Factory scripts/judge_fail2pass.py relies on base/gold exit codes. This can
  accept environment-error-to-PASS unless independently checked against test-level
  records. SWE-rebench-V2 exposes builders and parsers, not its complete crawler.
- SWE-Next run_pr_pipeline.zsh defaults to synthetic issue generation and image
  pushing/cache pruning. It was inspected, not executed unchanged.
- SWE-bench-Live Development.md exposes the full crawl/build sequence. RepoLaunch's
  setup verifier prompt tolerates some failures as environment readiness; that is
  a different contract from accepting an individual task with a clean gold suite.
- DataTrove's MinHash stages are useful at scale. NeMo Curator's Ray/GPU workflows
  do not fit the current Mac CPU pilot. Data-Juicer includes trace coherence/tool
  quality operators; their text judgments still need causal/execution validation.

Measured technical pilot: 120 PRs listed, 16 normalized, six considered by the
verification stage (one duplicate excluded; five executed), four execution PASS,
three after original-issue/test alignment and explicit solution-leakage review.
Artifacts and failed attempts remain in ignored data/diagnostic storage. This is
not a builder-comparison experiment or measured model gain. The controller now also
implements partitioned broad discovery, frozen owner pools, a metadata PR queue and
bounded resumable normalization; its broad crawl has no verified corpus claim yet.
Broad external validation,
submodule/LFS support, code-semantic dedup, benchmark overlap auditing and automated
builder comparisons remain scale gates. Selection/blind repositories stayed closed.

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

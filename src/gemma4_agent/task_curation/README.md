# Issue and test corpus curation

## Original-only corpus selection

For the human-authorized full original selection, use `repository_review_v3` with
`repair_rounds: 0`, `selection_mode: originals_only_full_corpus`,
`human_authorized_full_corpus: true` and `reference_review_enabled: false`.
Only `test_review_policy` is required. The unchanged issue/test reviewer checks
solution disclosure, coverage of the requested behavior and unsupported assertions.
No repair or separate reference review runs; accepted exports equal the original rows.
Historical pilot registrations retain their 50-task bound. Full selection is a new
registration and output directory, never a restart of a stopped run.

Keep semantic rejection separate from unreviewed inputs (context, source or provider
failures). Preserve every original and all usage. Accepted originals are candidates
for native validation, not certified RL/RFT environments. Before training, use the
existing native verifier to establish meaningful base failures, reference passes and
usable reward tests. Source provenance, protected isolation and dedup remain frozen.

## Single original-first review

Opt-in `repository_review_v3` disables the separate reference-patch judgment at the
human's request. One issue/test review accepts an unchanged original or reports a
concrete defect. One repair attempt is followed by a fresh issue/test review; original
and current issues are supplied together so removal of solution hints cannot silently
remove behavioral requirements. The test reviewer still cannot see gold production
or prior answers. Repair can inspect the immutable production patch as before.

Register `repository_limits: null`, `max_model_requests: null`, `repair_rounds: 0` or
`1`, and only `test_review_policy` (`repository_single_tests.md`) and `repair_policy`.
No reference policy is required or invoked. Results explicitly set
`reference_review_performed: false` and `reference_consistency_verified: false`.
Acceptance is an issue/test judgment, not verification of the reference patch. Existing
context, accounting, source isolation and deterministic repair guards remain. Older
profiles preserve their behavior. No new fixed step or controller deadline is added.

## Direct original-first review

The human prioritizes retaining suitable originals and requested a shorter pipeline
without fixed review-step limits. Opt-in `repository_review_v2` keeps two judgments:
issue/test suitability and separate reference/issue consistency. A passing original
is immediately exported unchanged; it never enters repair. No additional checklist,
challenge stage or model-based acceptance override is introduced.

Complete current test files and relevant pre-fix production files are supplied in
the first test-review message. Reference review starts with complete base/current
production files and original/current issues; tests remain hidden. Core reads carry
exact source bytes, versions and hashes and satisfy the existing full-read check.
No patch implementation or previous verdict enters test review. The entire payload
is counted before HTTP; oversized evidence is not cut or silently omitted.

Both reviews should decide from that source. Extra repository lookup remains
available for a specific fact such as an imported fixture, not an open-ended tour.
`read_file` now returns a complete file by default; optional offset/limit are explicitly
characters. There is no per-session model-turn cap, tool-call cap or global request
cap. A session may continue until submission, physical context exhaustion, provider
failure or human stop. Complete history, native reasoning and all usage are retained;
HTTP calls still have the existing3600-second network timeout,65536 requested answer
budget including reasoning,131072 context and16384 minimum headroom plus1024 reserve.
These physical/provider constraints are not task-quality judgments. Unlimited steps
do not guarantee termination or good reasoning.

A concrete defect permits one repair attempt, followed by two fresh source-only
reviews. This is a short repair branch, not a repeated refinement loop. Production
is immutable; original source and initial assessments remain saved even if repair or
later review fails. Existing syntax, patch, bounded-edit and static-name checks apply.
Missing essential external context does not trigger speculative repair. Neither an
incomplete review nor a failed repair is silently admitted as a good original.

For a new frozen registration use `protocol: repository_review_v2`, explicit
`repository_limits: null`, `max_model_requests: null`, and `repair_rounds: 0` or `1`.
Use `repository_direct_tests.md`, `repository_direct_reference.md` and the existing
`repository_repair.md` as policies; sessions load `repository_direct.md`. The historic
v1 registration and wire behavior remain available unchanged. The current pilot-size
and worker checks still apply; full collection is a separate human-authorized action.

Offline HTTP tests cover two-answer original acceptance, preservation/isolation,
whole files beyond the old read-page size, lookup beyond the old maximum caps,
optional fixture search, one repair with fresh reviews, retained partial assessments,
unknown/truncated responses and explicit uncapped registration. These synthetic tests
are engineering evidence, not measured original retention. Fresh installed-runtime
proof and a separately registered original-task diagnostic precede readiness claims.

## Earlier repository profile

The human stopped399 because selecting only changed files made ordinary repository
lookup look like missing task information. The successor `repository_review_v1`
is a small read-only repository agent, not another fixed context list or extra
semantic checklist. Its implementation and offline checks precede any new model run.

### Flow

1. Validate the frozen original row, snapshot and exact patches. Build virtual views
   without extracting, importing or executing repository code.
2. Review the current issue and tests. The agent can list paths, search literal text
   and read exact file ranges from the whole base snapshot with current tests overlaid.
   Gold production changes and previous judgments are unavailable in this session.
3. Review reference consistency and original-issue preservation in a fresh session.
   Its current view overlays the production patch; base and current source versions
   are explicitly labelled. Candidate tests and conventional test files are hidden.
4. If either reviewer reports a concrete repairable problem, a separate repair session
   can inspect source and the findings and propose edits to the issue/current tests.
   Production is immutable. Existing patch, syntax and new-unbound-name checks run
   before a candidate is created. At most two repair rounds are allowed.
5. Rejudge each candidate in new sessions without prior answers or repair rationale.
   Accept only when both reviewers report no problems or essential missing evidence.
   Export semantic candidates with native/training qualification false.

### Repository tools and context

Use ordinary function calling: `list_files`, `search_text`, `read_file` and a final
`submit_review` or `submit_repair`. File lookup errors are tool observations, so a
wrong path can be corrected during the same session. They do not reject the task.
No shell, network, installs or repository execution are exposed. Symlinks, non-UTF8
files and oversized files are listed with their access limitation, never followed
or represented as nonexistent. Duplicate/unsafe archive paths are input failures.

All tool results identify the source version and exact source hash. Listing, search
and reads expose continuation positions; a page is explicitly a page, not a claimed
complete file or search. Search returns matching file paths and character offsets.
Read returns exact text ranges. Reviewers must read complete changed files before
submitting; reference review also reads their existing base versions. Repairs must
read complete files they edit. A missing-context conclusion requires a repository
search first. This checks that retrieval occurred, not that model reasoning is true.
The model must distinguish an absent external requirement from an unread local file.

Preserve complete conversation history, native reasoning, tool calls and source
observations. Count the actual model wrapper including tools before every HTTP call.
Never silently cut evidence or rewrite an old answer. Context exhaustion or the
registered model/tool-call limit ends as `review_budget_exhausted`, not a semantic
rejection or a bad task. Native calls are journalled as immediate task subdirectories
so known/unknown cost accounting covers every interaction. No HTTP retry is added.
DeepSeek and GLM use their existing transports; provider switching is explicit.

### Outcomes and operating limits

- `accepted_original` / `accepted_repaired`: static/model review passed; not execution proof.
- `semantic_rejected` / `repair_not_possible`: concrete unresolved source findings.
- `repair_no_change`: the proposed repair did not change the candidate.
- `needs_external_context`: essential information reported absent after repository lookup.
- `review_budget_exhausted`: incomplete review due to context, model-call or tool budget.
- `input_unsupported`: unreadable snapshot or unsupported original patch/source shape.
- `technical_failure`: malformed provider/final answer, timeout, truncation or transport failure.

Every outcome retains sources, all partial responses and known/unknown costs. A human
stop closes owned controller groups and preserves partial work. No stopped run is
resumed and no full run follows automatically. A registration declares per-session
model/tool limits, workers and repair rounds, and derives a global maximum call count.
No model is guaranteed to be error-free; the aim is ordinary repository access,
controlled repairs and measurable failure rates with clear reasons.

Run through the existing `python -m scripts.task_curation.run --registration PATH`
entry point in the registered frozen environment. In addition to existing source,
config, task IDs, worker, repair-round and input-hash fields, registrations specify:

```json
{
  "protocol": "repository_review_v1",
  "repository_limits": {"max_model_calls": 12, "max_tool_calls": 48},
  "test_review_policy": ".../repository_tests.md",
  "reference_review_policy": ".../repository_reference.md",
  "repair_policy": ".../repository_repair.md"
}
```

`max_model_requests` must equal task count × (2 + 3 × repair rounds) × session
model-call limit. The CLI verifies this bound and keeps the new profile limited to
50 tasks. Per-session limits count final submissions as tool calls. This bound is
not a target consumption. Include all implementation/policy/config/snapshot files
in the frozen registration; the shared `repository_review.md` is loaded by sessions.
The source adapter rejects binary reference changes, candidate-test deletion and
unsupported test rename/insertion shapes before model calls. These explicit input
limitations do not classify the task as semantically invalid.

Offline acceptance tests must cover fixture discovery through search/read, pre-fix
versus post-fix source, gold isolation, pagination, broken paths, symlinks/duplicates,
missing external context, budgets, unknown/truncated responses, repair constraints,
fresh rejudge and full multi-turn cost capture. Subsequent installed-runtime checks
must verify native tool serialization/token counting and a small live interaction
before a separately registered original-task run. No further inference is authorized
by implementation or by tests passing alone in this engineering turn.

## Historical simple pipeline

The human requested a simpler verification and repair pipeline after stopping396.
The opt-in `simple_review_v1` replaces the layered specification, citation, challenge
and coverage forms with two source reviews per version. Each answer contains only
`problems: list[str]` and `missing_context: list[str]`. There are no status flags or
cross-field dispositions. Any missing context holds the task; any problem requires
repair or rejection; acceptance requires both reviews to have two empty lists.
Empty lists mean no defect identified, not a correctness proof.

The test reviewer sees the current issue, complete current tests and base files.
It checks solution disclosure, practical required-behavior coverage and unnecessary
test constraints, without gold production or prior judgments. The reference reviewer
sees only original/current issues, complete production base files and the immutable
production patch. It checks reference consistency and preservation of original
behavior, without tests. Both complete inputs are budget-checked before the first
model call. Missing snapshots, invalid patches and insufficient headroom fail before
those calls, with no source truncation.

A failed review permits up to two bounded logical-line repairs. Existing path/range,
patch round-trip, Python syntax and new unresolved-global checks remain. Production
cannot be edited. A repair receives both reviews; its fresh rejudges receive neither
prior answers nor repair explanations. Maximum calls fall from18 to8 per task:
two initial reviews and at most two repair-plus-two-review rounds. The default
requested65536 completion including reasoning,131072 context,16384 minimum headroom,
1024 reserve,temperature0.6 and no-retry behavior remain unchanged.

Original and revised candidates, raw answers, applied edits, exact checks and all
known/unknown costs remain recorded. Technical errors remain technical errors,
not semantic passes or hidden exclusions. Revised tests lose inherited transition
labels in exports. No task source is imported or executed by these static checks.
Native execution validation, independent quality assessment and training remain
separate. Runtime and bounded live checks are recorded in the plan; their finite results do not
establish a corpus error rate or guaranteed repair success. Any new pilot is a separate run;
the stopped390 and396 queues must not resume. Older profiles below are historical
and retain their exact schemas and behavior. The unfinished grounded-coverage
proposal was saved in diagnostics and removed from the active code.

## Practical review profile

The opt-in `practical_review_v1` retains the two-review, at-most-eight-call route.
It explicitly labels base files as pre-fix source: a regression test failing on
that source or a requested new API being absent is not itself a test defect.
Reference review assesses the immutable patch applied to that base. Optional
background and exhaustive edge-case coverage are not required for acceptance;
essential missing evidence still holds the task.

Complete root `pyproject.toml`, `setup.cfg`, `setup.py`, `requirements.txt`,
`pytest.ini` and `tox.ini`, when present in the frozen snapshot, accompany reviews
and repairs. They are read as source data, never imported or executed. Unsafe or
duplicate archive entries are refused. Saved metadata bytes and hashes bind this
context; the complete inputs still undergo the same headroom checks without
truncation. Test review remains reference-blind and fresh rejudges exclude previous
answers. This does not resolve every external fixture or dependency automatically.

This profile uses temperature1.0 and explicit top_p0.95, with thinking LOW and the
existing completion/context limits. It accepts the existing DeepSeek and GLM
teacher transports; model identity and installed-runtime compatibility must be
verified in each registration. GLM support in code is not a completed GLM model
comparison. Earlier profiles retain their exact wires. Three selected failed
DeepSeek reviews completed under these sampling values in experiment398, but that
small diagnostic did not establish semantic quality or a corpus failure rate.
New source/runtime proof and a bounded real-task run precede any full collection.
The stopped390,396 and397 campaigns must not resume.

## Historical protocols and common provenance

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

The opt-in `bounded_evidence_v2` protocol is restricted to registered pilots of at
most 50 tasks. It changes a declared bundle: larger DeepSeek thinking answer budgets,
candidate evidence line coordinates, explicit separation of original
behavior from disclosed implementation recipes, and complete reference-patched
production files for grounded review and repair. The default quoted/thinking wire
remains available. This is a reliability and semantic-quality hypothesis, not a
measured improvement or authorization for a full queue.

Evidence coordinates select existing contiguous lines of one original candidate
source, without an arbitrary line-count limit. The controller resolves them losslessly and applies the existing citation
and alignment checks; invalid coordinates fail without fuzzy matching or retries.
The raw referenced answer remains alongside the resolved verdict. No judge verdict
or repair explanation enters a rejudge request. Production context comes from exact
frozen base bytes plus the immutable production patch, without executing code. When
that reconstruction is unavailable, the request declares it missing; repair must
not invent missing API signatures. Whole context overflow remains a technical
failure rather than silently dropping sources. Thinking controls and the pinned
serving encoder remain unchanged. The proposed
pilot requests up to 65,536 completion tokens including thinking. The effective
cap is the smaller of that budget and the full 131,072 context minus the actual
counted input and a 1,024-token reserve, with a 16,384-token minimum. Smaller
headroom refuses the request without cutting evidence. The new per-call timeout
is 3,600 seconds; old runs retain their original budgets. Semantic uncertainty
remains a hold; valid JSON alone does not qualify
a task. Existing passed or failed versions are not rewritten or promoted.

The opt-in `source_contract_v3` adds an initial issue-only interpretation before
exposing the model to production patches or tests. It distinguishes requested
observable behavior from implementation hints and missing necessary context.
An insufficient issue stops as `issue_context_insufficient`; linked pages are not
treated as supplied content. The immutable interpretation, with original issue
coordinates and hashes, accompanies later reviews and repairs. It is model-generated
evidence about the specification, not an independent truth certificate; the complete
original issue remains authoritative. Rejudges receive no previous verdict or repair
rationale. Any nonempty list of unsupported test requirements vetoes acceptance,
even if all four status fields say pass.

Version 3 repairs identify disjoint inclusive line ranges in the current post-patch
test files. Every range refers to the same pre-edit version, so earlier changes do
not shift later coordinates. Repeated text elsewhere is allowed; overlapping,
out-of-range, unchanged and unsupported-path edits fail. Provenance stores exact
removed text and pre-edit file hashes. The derived diff must round-trip against the
original base. These static checks do not establish test meaning or execution.
This protocol adds one specification call to the existing five-call maximum, for
at most six calls per task. It retains thinking, adaptive completion budgeting and
the 50-task pilot ceiling. Its reliability and semantic quality require a new
registered pilot; older passing records are unchanged.

The prospective `scoped_contract_v4` separates two per-version reviews. A disclosure
request sees only the current candidate issue and emits only its disclosure check.
An alignment request sees original/candidate sources and the issue-only contract,
and emits the other three checks. It cannot emit or override the disclosure status.
The controller combines these disjoint outputs without changing either answer's
status or reason, retaining both original provider records and answer hashes. All
four checks and the unsupported-requirements veto are still mandatory. Original
recipes therefore remain available for preservation comparisons but never enter
candidate-only disclosure requests after removal. A failed disclosure can still
receive conservative repair, followed by two fresh reviews of the new candidate.
With the initial specification call and up to two repair rounds, the maximum is
nine calls per task. This is a declared multi-call protocol, not independent-model
validation or a proof against all semantic errors. Previous protocols and records
remain frozen; this route needs its own technical and live controls before a pilot.

The opt-in `behavioral_contract_v5` separates essential specification gaps from
nonblocking background. Its issue-only schema binds each blocking gap to the issue
and explains why it prevents judging required behavior. Insufficient status, any
blocker or no supported requirement stops the task. Notes cannot override blockers.
Earlier schemas and their saved decisions remain unchanged.

Each candidate then receives three disjoint reviews: current-issue-only disclosure,
reference-blind test alignment, and reference/requirement preservation. Test alignment
sees the current issue, whole current test files and exact base files for paths touched
by the original patches. It receives no gold patch, post-patch production source,
original test diff, original implementation hints, previous verdict or repair reason.
Descriptive issue-only requirements are passed without stale original coordinates.
The reference reviewer receives no tests and cannot override their verdict. The
repair request retains provenance and gold source but uses a single current test
file view for edit coordinates, with no competing test diffs. Missing complete file
context refuses this route; evidence is never truncated or silently substituted.

Test findings bind each assessed expectation to current test evidence and an issue,
base-contract or logical basis. A claimed supported requirement needs source support;
base support cannot cite newly introduced test text. Unsupported/uncertain findings
and stated alternative correct implementations veto acceptance even when the check
status says pass. This targets arbitrary internal choices, exact output formats and
new API spellings while retaining justified existing compatibility. Evidence binding
and model-supplied finding lists do not prove exhaustive coverage or semantic truth.

This protocol adds one test review per candidate: at most one specification plus
three sets of three reviews and two repairs, or twelve calls per task. Thinking,
adaptive 65,536 completion budgeting, 131,072 context, no retries, two repair rounds
and the 50-task pilot ceiling remain. Original sources are immutable; rejudges never
receive earlier judgments. New source-specific grammar/context, route and live
controls are required before a pilot. No collection-ready or full-scale claim is
made from local tests.

The prospective `source_bound_behavioral_v6` restricts decoding evidence identifiers
to actual supplied catalog keys, with issue-only and test-only references separated
from base support. The exact same bound schema appears in the prompt and HTTP wire;
any mismatch refuses the call. Reference reviews must emit null test evidence.
Line ranges and source meaning remain independently validated; this does not repair
old citations or make them true. Earlier protocol schemas remain unchanged.

Each test finding also supplies a concrete alternative production implementation,
with separate decisions about required behavior, public compatibility and whether
the test would reject it. A contract-preserving counterexample vetoes acceptance.
These model judgments do not prove logical necessity or execution; fresh controls
must measure whether the extra structure improves decisions. The number of calls,
thinking budget, immutable originals and bounded pilot requirement are unchanged.
This profile also uses temperature 0.6 instead of 0.1 as an explicit hypothesis
against repeated reasoning. It is a bundled change, not an isolated sampling effect
or a measured reliability gain. Earlier protocols retain their original temperature.

The opt-in `robust_source_v7` addresses three observed technical boundaries while
retaining all semantic vetoes, thinking, temperature 0.6, adaptive answer budgets
and the 50-task ceiling. Earlier protocol routes and frozen outputs are unchanged.

Repairs emit `new_lines`, an array of logical lines without embedded CR/LF. An empty
array deletes the selected range. The controller serializes using the replaced
boundary's LF/CRLF convention, retains an unterminated final line where applicable,
and records both the original array and exact applied text. This is an explicit
serialization contract, not post-hoc correction of an old response. Overlapping,
out-of-range, unchanged, unsupported-path and syntactically invalid edits still
fail. New syntax failures have a specific diagnostic category and location.

Evidence decoding binds each source identifier to that source's actual line count.
Issue/base/logical support findings require non-null evidence of the appropriate
kind. Ordering, nonblank spans and semantic relevance remain independently checked;
finite bounds alone do not make a citation true. Original requirement coordinates
must never be treated as current issue coordinates after an issue edit.

Repair requests encode the reference production source as complete original base
files plus the exact immutable production patch, instead of additionally repeating
whole post-patch production files. The builder reconstructs every reference file
and requires exact equality before recording its resulting hash. Current test files
remain complete and canonical. No source is truncated; inputs that still exceed
context are refused. This representation changes the model's reading task and must
be assessed prospectively, not assumed equivalent in model performance.

The policy also distinguishes preserved compatibility from requiring fixes to
unrelated pre-existing bugs. All new wire schemas, serialization and context routes
require frozen official/installed-serving technical proof and fresh bounded model
controls before another pilot. Local synthetic tests do not establish reduced real
failure rates or full-corpus readiness.

The opt-in `compact_repair_v8` preserves the complete parsed `robust_source_v7`
repair payload and serializes its JSON with compact separators. Whitespace inside
source strings is unchanged, including indentation, line endings and literal
punctuation. Only repair user-message serialization changes; all other messages,
policies, schemas, semantic vetoes, sampling and budgets remain identical. The
provider journal retains the actual compact request for lineage reconstruction.
This reduces representation overhead without dropping evidence. Actual token counts
still determine completion headroom and may refuse oversized tasks. It needs a new
frozen source, exact runtime request/context proof and a bounded prospective pilot;
size savings alone do not establish model quality or full-corpus readiness.

The opt-in `preserved_issue_v9` compacts JSON for every stage while retaining the
complete parsed payload and source strings. Reference review now emits only its
reference-consistency check. A separate preservation review sees original and
current issue text and the fallible issue-only interpretation; it receives no
production patch, tests, previous judgment or repair rationale. Each extracted
requirement must be assessed exactly once with its original coordinates. Preserved
items need current-issue evidence. Missing, changed, uncertain, additional missing
or unassessed requirements veto acceptance even when the overall model flag says
pass. An interpretation may be classified as an implementation hint with original
text support; this classification remains a model judgment, not proven truth.

The raw independent answers, their hashes, the preservation findings and its
separate deterministic gate are retained. Repair sees all failed checks and the
preservation findings, but fresh reviews see only the new source version. The test
review policy also asks about conditional core assertions and mock assumptions
that can miss valid alternative layouts. Existing unsupported-requirement and
counterexample vetoes remain mandatory. With two repair rounds the bound is one
specification plus three sets of four reviews plus two repairs: fifteen calls per
task. The 50-task pilot ceiling, thinking, adaptive budgets and no-retry policy are
unchanged. New frozen official/serving schema and context proof and bounded live
controls are required before a new pilot. Historical profiles and outputs retain
their original behavior; no previously rejected record is promoted.

The opt-in `static_repair_v10` keeps every v9 model request, schema and policy byte
unchanged. Before committing a derived test version or sending it for rejudge, a
stdlib lexical check compares complete pre-edit and derived Python files. A newly
unresolved global name in a lexical scope stops as `repair_unresolved_global`.
The saved report binds both source hashes, baseline and derived findings, scope
coordinates and dynamic-namespace markers. Successful change provenance binds the
report hash. Raw proposals and known costs remain even when the check refuses the
repair; it never retries, fixes output or executes/imports task code.

This is a limited binding check, not a complete linter or executable validation.
Line-offset changes alone do not create new findings; old findings remain visible.
A same-name baseline finding in the same scope does not count repeated occurrences.
Flow-dependent bindings, local-before-assignment, import availability, attributes
and semantic test necessity are outside its coverage. Wildcard imports and dynamic
namespace calls can supply otherwise unresolved names; they are recorded, and new
unresolved references still require a hold. Passing this check cannot override any
model semantic veto or establish runtime correctness. Original accepted tasks and
old profiles are unchanged. New runtime proof and controls are required before a
new bounded pilot; repetition/truncation and mock-contract weaknesses remain open.

The opt-in `bounded_repair_v11` adds a finite repair-output budget to v10. All five
non-repair request bodies remain byte-identical. Repair places the overall
explanation before its decision and each edit's reason before the source lines.
Its schema restricts paths to supported current Python tests and coordinates to
that file's line count. It permits at most 32 edits, additionally bounded by the
available source lines, and at most `min(512, max(32, 2 * current_file_lines))`
replacement lines per edit. A zero-file catalog permits an issue-only repair.
The full input sources, compact serialization, thinking and completion budgets
remain unchanged. Historical protocols keep their original schemas.

These are declared small-repair limits, not bounds on every valid repair. A repair
that cannot fit must be held without dropping required behavior. Runtime checks
independently reject out-of-budget paths, coordinates or line counts before
candidate admission; successful provenance binds `repair-bounds-N.json` along with
the static report. Existing overlap, syntax, unresolved-name and semantic checks
still apply. Individual strings and explanations remain unbounded within the
existing total completion budget. Schema-valid repetition or rationale inside a
code string can still occur. Ordering and array bounds are reliability hypotheses,
not a demonstrated cure for output loops; installed-decoder proof and fresh
bounded controls are required before a new pilot.


The opt-in `required_coverage_v12` adds an independent source-only coverage review
for each candidate. It sees the current issue, complete current tests, base files
and descriptive issue-only requirements. It sees no gold production changes,
previous verdicts, repair rationale or necessity review. The six existing request
kinds retain v11 bytes for identical inputs; repair additionally receives the new
coverage findings. Every extracted requirement must be assessed once. The model
separates observable properties, proposes a concrete invalid implementation, and
traces whether it would pass the actual current tests. A covered property needs
current test evidence and a cited assertion that rejects its invalid example.

A passing overall flag cannot override a gap, uncertainty, missing assessment,
nonviolating example or invalid implementation reported to pass all current tests.
The gate is separate from preservation, reference consistency and the analysis of
valid implementations rejected by tests. All existing vetoes still apply. Hint
classification is allowed with current issue evidence because the initial
interpretation can be wrong. These are model judgments, not executed mutation tests
or exhaustive coverage proofs; neither a favorable trace nor one rejected example
establishes that all defects are detected. The policy does not demand impossible
finite-test completeness or add arbitrary private implementation requirements.

The saved version binds five review answers, coverage findings and its independent
gate. Repairs see these findings; fresh reviews receive only the new source version.
Bounded logical edits and the static derived-test guard remain active. The maximum
with two repair rounds is one specification, three sets of five reviews, and two
repairs: eighteen calls per task. This opt-in profile needs new frozen runtime
schema/context proof and fresh bounded live controls before another original-task
pilot. The corpus size, protected isolation and full-scale authorization gate stay
unchanged.


The opt-in `challenge_coverage_v13` extends each required property's coverage review
with explicit constant-from-test, constant-from-base and ignored-dependency/effect
challenges. Each family needs source-grounded applicability and a concrete trace
when applicable. A passing invalid challenge, uncertainty or missing evidence vetoes
admission independently of the original invalid-example check. Relevant supplied
base scenarios also need explicit current-test coverage. Base behavior is not itself
the specification; arbitrary historical assertions and private mechanisms are not
required to survive. A single rejected constant does not establish input dependence.
These finite model challenges are not execution or exhaustive correctness proofs.

Only the coverage schema and policy change for identical inputs; the six other
stage wires retain v12 bytes. Repair receives the resulting coverage findings, and
fresh review stays source-only. All previous gates, budgets, static checks, bounded
repairs and provenance remain active. This profile requires new frozen runtime and
installed-schema proof plus fresh bounded live controls before a corpus pilot.

For finite suites containing multiple task roots, use
`case_costs.saved_case_costs(cases, request_bounds=...)` with explicit named roots and
positive per-case request bounds. It rejects overlapping roots and journals at the
wrong depth; it reports per-case and aggregate known costs, unknown responses,
missing IDs, duplicate IDs and journal failures. `control_accounting_passed` also
requires request bounds, complete costs, unique present IDs and successful status.
Empty cases cannot pass those bounds. Reasoning remains included in completion.
The historical `costs.saved_cost` remains a single-task API; its results and old
producer artifacts are not rewritten by the multi-case API.

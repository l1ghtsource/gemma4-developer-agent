# Training-data quality review

The frozen export contains96 native-accepted demonstrations from100 planned tasks.
It is technically well formed but insufficient as a full-agent SFT set. Its dominant
mechanism is privileged, already-localized edit imitation. Nine records need specific
semantic review/correction before any training use. No training was started.

## Scope and evidence

The review independently inspected all96 serialized records, token IDs/labels,
actual tool observations, original issues, production diffs and action intentions.
Human review covered changed implementation and intentions for every record, with
full issue inspection for flagged cases. Full observation bodies were audited
programmatically; every line of every long historical provider conversation was not
manually read. The per-record assessment records findings rather than treating an
absence of a detected problem as proof of correctness. All four native export
rejections are retained. Five public probes were independently executed in fresh
base/fix containers without any withheld test patch. Earlier blind346 executions
provide historical examples of actual investigation and checking.

The dataset SHA256 is
`dc456b0b2e2515cb0864ffd4703b31b1f3c6032e814aefa5d52f871bc9076679`.
Read-only analysis and probe implementations were pinned before execution under
experiment348 registrations. These reports do not rewrite canonical data, native
outcomes, prompts or producer inputs.

## Technical result

All96 accepted records reproduced their frozen token IDs with the local Gemma
chat template. Label lengths, mask/label parity and assistant target counts passed.
Literal observation-body spans were independently located in rendered text; none
intersects a loss-bearing token. This matters because Gemma renders some tool
responses inside a model turn. No truncated read, error-result trace, action on a
withheld test path or direct private-answer attachment was found in the accepted
replays. Original reference and replay native verifications were already checked
by the completed artifact audit; these facts do not establish issue completeness.

There are118,992 total assistant target tokens across96 repositories. Median target
fraction is15.8%. Licenses are MIT62, Apache-2.022, BSD-3-Clause9 and BSD-2-Clause3.
No exact patch duplicate or normalized issue pair above the declared0.8 similarity
threshold was detected. This is not a complete changed-code/fork deduplication proof.
No collected issue timestamp was flagged as created/edited after the fixing commit;
this does not recover historical GitHub body versions. Teacher pretraining overlap
and broader benchmark exposure remain unknown.

Median serialized length is5744 tokens, maximum18839. Median generated target
budget is890.5 tokens, maximum5100. Median tool count is6, maximum26. The accepted
records fit the configured32768 context/sequence,8192 generated tokens,28 calls,
60 turns and360 estimated L4 seconds. Median estimated L4 cost is32.45 seconds,
maximum179.79. Deterministic replay timing does not establish Gemma/L4 solve time.
Factory costs, student replay costs and deployment qualification remain separate.

## Instructional weakness

All96 replays lack repository search and behavioral validation. They contain239
read_file,319 edit_file,1 write_file,91 run_command and96 submit_patch calls. Every
run_command is git diff --check. That command checks patch formatting, not issue
behavior. No genuine recovery chain appears. The teacher was supplied a production
patch, corresponding base excerpts and a required literal action catalog. It selected
action IDs and wrote short intentions; the controller expanded exact edit strings.
Thus brevity was largely produced by privileged localization and mandatory gold-hunk
reconstruction rather than good compression of a genuine solve.

Positive examples still teach useful implementation details: updating a helper and
its callers, retaining defaults/fallbacks, preserving exact issue contracts and
using unique exact replacements. The port-condition correction, positional-only
argument handling and SSE parser fix have independent blind rediscovery evidence.
That makes them plausible edit demonstrations. It does not mean the compiled traces
teach how to discover those locations, diagnose the defect or validate a solution.
Forcing all production hunks also copies incidental refactors, dead structures,
formatting and assumptions unrelated to an issue.

## Specific findings and corrected suspicions

| Task | Finding | Evidence and interpretation |
|---|---|---|
| mkdocs locale165 | Confirmed neighboring behavior regression and inaccurate rationale | The same public call formats `Year %Y` as `Year 2024` on base and `20241AMr 2024` with the patch; `%c`/`%x`/`%X` become empty. The intention also claims removal of trailing whitespace although the patch retains it. |
| starlette_exporter89 | False compatibility claim | A configured /a.b matches only /a.b on base, but also /axb after every string is compiled as a regex. This contradicts the generated claim of preserving exact-string behavior; it does not by itself disprove the requested regex feature. |
| validators411 | Reported bug fixed, additional acceptance needs review | Both issue examples return True at base and False patched. The initial alignment concern is therefore withdrawn. An unquoted nonbreaking-space address becomes newly accepted after the change. This extra Unicode behavior is not specified by the issue; its correctness needs a contract decision, not an assumed standards verdict. |
| dbt354 | Alignment/scope needs review | The literal quoted SQL example transitions from an erroneous placeholder table name to no table error. An ordinary ref/unnest query already passes at base. The added table/json_table handling is not the reported unnest defect. This is nuanced evidence, not proof that the patch has no relevant effect. |
| camelot789 | Original failure not demonstrated | The issue uses stream and a nonzero region; the diff changes lattice and malformed/zero-area validation. Parsing the supplied region yields the same tuple on both versions. The original PDF is unavailable, so this probe cannot prove whether the reported full PDF failure persists. Hold rather than claim reproduction. |
| PyrateLimiter285 | Requirement/solution gap | The issue questions reversing rate-check order; the diff instead centralizes validation and keeps the order. The original issue alone does not justify all transferred behavior. |
| wireup107 | Privileged explanation and incidental structure | An intention says mirroring the production change for future dependency metadata. An unused FactoryDependencyTarget dataclass is copied. This is unsuitable student rationale even if the main async override fix works. |
| schemachange355 | Unsupported rationale and extra mechanism | The trace claims absence of trailing whitespace although literal gold bytes retain it. An extra connection/private session-parameter access requires justification and a meaningful public check. |
| notebooklm2262 | Missing explicit acceptance behavior | The issue asks for per-item partial-failure aggregation/failed bucket; the copied implementation lacks it. Existing batch-capable backend support means the earlier suspicion of an invented batch API was incorrect. |

All nine remain held conservatively in the manual manifest, including nuanced cases
that need further review. This is an audit recommendation, not an additional native
FAIL count. Other qualified concerns include omitted supporting definitions,
incidental formatting/refactors and unmeasured performance/SDK contracts. The manifest
contains a note for every accepted record. No record is approved here as a complete
high-quality solver trajectory.

Two other initial suspicions were withdrawn after reading full original issues:
docling104 explicitly permits keeping the remote default and improving its error;
python-hcl2318 explicitly narrows the whitespace change while retaining established
final-newline behavior. Such corrections demonstrate why a superficial LLM judgment
must not be treated as definitive alignment truth.

## Blind GLM comparison

The stopped346 run has10 completed outcomes out of100, with3 accepted compact replays,
7 rejections and90 tasks not run. Its long teachers used27–303 tools per attempt.
The three accepted originals used36,36 and27 tools, respectively, with meaningful
search and repeated public/pytest checking. Aerleon investigated both protocol
branches, ssort inspected the positional-argument convention in a supporting module,
and genai-bench searched sibling parsers and tested actual parser behavior. Their
compact blind replays used6,6 and12 tools and still retained behavioral checking;
two lost initial localization, and the ssort first intention states a source fact
before its corresponding read. Even these successful compact examples need causal
explanation review.

The new reference reconstruction drops search and all behavior checks from those
same tasks. This shows a mechanism loss in the data representation. It does not
establish a causal patch-access effect: historical budgets, retries, prompts and
producer implementations differ, and the blind run was stopped early. Native
strictness can also disagree with a reasonable issue solution, such as requiring an
exact cookie-warning string not specified by the original issue. Do not teach that
withheld string through retry feedback. The comparison preserves native results and
uses their limited denominator honestly.

## Training decision and revised producer

Keep the original dataset as reproducibility evidence. Do not start full-agent SFT
from these96 records. At most the87 unflagged cases are candidates for a small
auxiliary edit-imitation objective after additional review; lack of a flagged concern
is not approval. The full set is small and does not cover localization, behavioral
verification, effective recovery or realistic tool errors.

The user-authorized successor changes the mechanism, not merely a prompt paragraph:
issue/reference alignment judgment with a real unchanged public base/fix probe;
actual privileged teacher tool execution with search, source diagnosis and checks;
evidence-preserving compression with action lineage, explicit omission reasons,
requirement coverage and fresh causal replay. Private teacher reasoning and attachment
stay outside student messages. Essential evidence that cannot fit causes rejection.
A semantic executed-trace review complements mechanical checks and repeated native
verification. Actual GLM positive/negative compatibility gates precede a frozen
same100-task collection. These gates cannot guarantee semantic perfection or downstream
training benefit; inspect final accepted trajectories again.

Training must consume pretokenized input_ids and preserved labels, pad labels with
-100 and keep real observations masked. A generic language-model collator that
regenerates labels from input_ids would corrupt this contract. Raw messages alone
also do not establish preservation of Gemma thinking/tool syntax. Packing requires
correct attention/sequence boundaries. No training loader or optimizer step was
qualified by this review; eventual downstream evaluation is a separate gate.

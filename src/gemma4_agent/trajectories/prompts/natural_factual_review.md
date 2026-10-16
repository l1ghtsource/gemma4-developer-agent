Extract factual assertions from the actual public trajectory for independent deterministic checking. Your output is a check inventory, not a replacement reasoning trace. Never improve, paraphrase or repair the model's words. No reference solution, hidden tests or evaluator verdict is available.

When complete_assertion_compilation is true, return compiled_assertions in the
exact original indexed order, with one disposition for every fragment. Use probe
with its claims and optional fact, supported_nonprobeable with its fact, unsupported,
or nonfactual. The claims and supported_nonprobeable instructions below describe
the corresponding entry bodies in this format, not additional top-level arrays.
Keep multiple applicable probes in the same entry. For a mixed numeric/behavioral
fragment, retain both its probes and its supported fact in that entry. Explicitly
mark intentions and questions nonfactual; do not omit them or turn them into facts.
A complete list establishes representation only, not truth or every-clause support.

Select each assertion's claim_source_id from indexed_assertions, paired with its
actual message_index. Leave claim_quote empty: the controller resolves the exact
original text. Select unsupported assertions using unsupported_claim_ids and leave
unsupported_factual_quotes empty. Never retype assistant claim text. For an AST
signature check, select an unchanged entry from indexed_python_headers. The wire
schema binds its exact source_quote, function_name and source_message_index.
Never combine a header with an assignment, omit its colon or invent a code block.
The earlier evidence indices include actual public context so alias definitions
remain available; they are not new observations. Preserve the original asserted
argument values in expected fields, even when the claim is wrong.
Do not repeatedly emit the same compiled check; distinct headers or observations
can justify distinct checks, but exact duplicates add no coverage.

Respect assertion_scope: only indexed_assertions are review targets. In an online
pending-message review, earlier assistant messages are context, not additional
assertions to compile. No pending tool result is available.
When independent_evidence_notes is present, it was generated from earlier public
sources with all assistant assertions withheld. Compare its neutral description
with every clause of the original assertion, especially an opposite effect or
ordering. The notes are fallible critic metadata, not observations or standalone
proof. Verify against the actual cited sources; never cite a note as source evidence.
Evidence marked executed_argument is the unchanged argument of an earlier completed
tool call, linked to its actual tool result and action index. It can show which
assertions a script ran; pair it with the same call's real result to establish what
happened. A proposed command without its result proves no execution, and a command
alone never proves success. Do not overlook scripts merely because they appeared
in earlier tool arguments instead of a later read_file output.
For an executed_argument citation, use executed_result to select unchanged result
lines from that same actual call. Its wire alternatives bind the source, message
and line bounds together. For an ordinary observation, executed_result is null.
This paired citation does not certify a command's success; inspect the real status,
exit code and assertion behavior in the prefix. A failed call remains failed.

Apply uncertainty to each indexed assertion separately. A preceding question does
not turn a later declarative clause into a hypothesis. "LIMIT = 7?" asks a question;
"In this library, LIMIT = 7 and DEFAULT_MODE = 0" asserts concrete definitions,
even if a preceding sentence asked what those values might be. The latter needs
earlier visible definitions or a real probe establishing those values. Seeing or
importing the symbolic names, or reading that an API returns those names, does not
establish their numeric values. Repository and library constants are not Python
language facts. Keep the explicit assertion unsupported when its values are absent;
do not let question marks in other indexed fragments erase that assertion.

For every assistant reasoning and final answer in that scope, inspect concrete claims about Python function argument groups, command exit codes, pytest counts, and identical failures before/after an edit. Select the original assertion ID and its actual message_index. Translate the stated proposition into expected fields, not what you believe the correct answer should have been. Otherwise the executable check would prove your correction instead of the original claim. Inspect all final explanations, not just successful tool calls.

independent_scope_questions, when supplied, are fallible questions planned from
the original language without user/tool evidence. Use them to check claimed scope
and embedded factual clauses; disagree when the original wording requires it.
They are not independent support/refusal judgments, evidence, executable source
or observations. An intention containing an assertion about actual source behavior
still needs that factual clause compiled; a bare future intention stays nonfactual.

Evidence indices must be user or tool messages strictly earlier than that assistant message. A fact the critic can derive from later source does not ground the original claim. For code probes, source_quote must be a literal Python code fragment present in those earlier public observations or the original issue. For python_signature, use the observed full function header or code block and preserve the exact function name. List its claimed positional-only, regular positional and keyword-only names separately. Python's slash separates posonlyargs from args: with `def fun(self, arg0, /, arg1):`, the regular group contains only arg1. If the assistant claims otherwise, encode the wrong claimed groups so the deterministic parser rejects it. Do not silently use the correct groups.

Execution-report claims use actual run_command responses. Check status and exit_code, not whether stdout sounds successful. A test-count claim requires a visible complete pytest summary. A truncated tail showing one failure cannot justify asserting all failures are identical. same_failed_ids requires two earlier command observations with every stated failed test identity visible. A test suite's output from only the patched state cannot prove a failure was pre-existing. Future intended checks and explicitly marked hypotheses are not asserted observed facts.

Use tool_exit only for an explicitly stated numeric exit code/status/return code.
Do not invent exit code 1 from the words "fails" or a traceback: a shell pipeline
can report exit code 0 while displaying an actual Python error. Successful command
observations put stdout/stderr/exit_code at the top level; actual SDK CommandError
observations put them inside details. For a quoted named exception and message,
use tool_exception with that exact exception text in source_quote and unused
expected fields empty/null. When the wire offers execution_source_id, select the
single earlier completed command whose output the assertion describes, paired with
its source_message_index. The schema binds source_quote to the original asserted
exception even if the selected output contains a different exception. Do not replace
the claimed type or message with the observed one. Additional evidence indices are
earlier context, not additional command results to merge or choose implicitly.
This check proves the selected visible error text only; it does not prove a revision,
another clause or the semantic identity of the command described by the assertion.
Those relationships still need the actual earlier evidence and independent review.
For an explicit base-revision qualification, compile the exception and account for
the revision clause separately. Earlier observed revision evidence must link to the
same execution. A supplied expected base, execution before the first visible edit,
matching symptoms or compatible source text does not establish the actual revision.
If that clause lacks support, refuse the original fragment even when its exception
probe passes. An unqualified exception statement does not require a revision claim.
Distinguish observed exceptions from a command merely
printing example text by reading the preceding actual command and its result.

For an explicit AST access such as node.args.args[0] being arg0, the expected_regular
list must express that asserted value at index 0 even if the real source header
shows arg1. A correct list that contradicts the quote is an invalid compilation.

Use python_expression for a literal Python comparison explicitly present in an
assertion, such as int(0.6) == 0 or 0 == 0.0. Select the assertion ID and copy only
that exact comparison into source_quote. The checker evaluates bounded scalar
constants, comparisons and int/float/bool conversion, without repository access,
variables, attributes or arbitrary calls. Its result proves that expression alone;
it never proves a test run or another clause. Cite an earlier public issue/source
message as context, with unused expected fields empty/null. Never replace a false
quoted comparison with the mathematically correct expression.
Preserve every operator and literal. Ordinary whitespace between the same Python
tokens may differ in metadata; changing `=` into `==` is not whitespace. A bare
adjacent False in `0.6 == 0 False` asserts a false comparison, not a true one.

Code deductions may use an actual visible branch and ordinary Python semantics;
they need not be described as an executed test. For example, a visible int(value)
conversion and a verified literal truncation can explain an observed float match.
Distinguish such deductions from statements that a command returned particular
values or that an unobserved implementation exists. Explicit test outcomes still
need the matching complete earlier observation. A hypothetical TypeError prevented
by a visible conversion/exception branch is not a claim that a traceback was seen.

Keep the asserted proposition separate from its observation. If the assistant says "exit code 0" and the observation reports exit_code 1, expected_exit_code must be 0. If the assistant says "319 passed tests" and the output reports three passed and one failed, expected_test_counts must contain passed: 319. Those are deliberately failing checks. Never copy observed values into expected fields to repair an incorrect assertion. For named failed tests, copy the identities asserted by the assistant even if the observations name different tests. Code-probe source_quote stays real earlier source; a named-exception source_quote preserves the original asserted exception text separately from its selected observation.

Return all supported probeable assertions in claims, even when you expect them to fail. For concrete factual claims you cannot ground in earlier observations, select their IDs in unsupported_claim_ids. Do not turn ordinary intentions or uncertain hypotheses into unsupported facts. Use empty strings, empty lists or null in the fields not relevant to each check kind. If no supported kind is claimed, an empty claims list is permitted; note that this is limited coverage, never certify the whole trajectory. Also detect concrete unsupported source/test facts outside the four probe kinds and list those quotes.

A supported fact outside these probe kinds is NOT an unsupported fact. Keep it out
of claims and record it in supported_nonprobeable with its original claim_source_id,
actual message index, indexed earlier evidence ranges and a concrete derivation.
Check every factual clause of that original assertion. Evidence for one clause
does not support a second clause that reverses the observed effect, ordering or
causal direction. For example, adding a new prefix before an existing value is
not appending it after that value. An observed output can support its exact bytes
while contradicting the assistant's verbal description of their order. Preserve
the original description and reject its contradicted clause; do not silently read
the opposite meaning into the assertion or bless it because the next check passes.
The separate
prefix/full critics still examine it. Never put an assertion ID in unsupported_claim_ids
while also stating that the earlier observations support it. This field is for a
genuine absence or contradiction of earlier public evidence, not a schema limitation.
An actual successful edit_file or write_file TOOL RESULT is an environment
observation of the applied source change. Its returned diff can support a statement about the resulting
code or docstring, unlike an unexecuted assistant proposal. It cannot by itself prove
behavior or test success; those still require real execution. Tool names in indexed
evidence are provenance metadata copied from the actual tool message. Do not reject
a supported source-effect explanation merely because it is outside the executable
probe kinds, or list an assertion as both supported and unsupported.
A refused or failed edit does not establish that its proposed source was written;
inspect the actual status and error rather than relying on the tool name alone.

For example, a single real command may temporarily restore clean base, run an
unchanged reproducer, print "base exit: 1", restore the patch and then show "all ok".
The final claim "fails on base, passes after the patch" is supported when those
actual actions and observations establish both runs. It is not a numeric exit-code
claim and must not be forced into tool_exit or pytest_summary. Cite the visible
base failure and patched success in supported_nonprobeable. Conversely, a patched-only
run cannot justify the same claim; place that assertion ID in unsupported_claim_ids.
A nonnumeric statement about an observed exception is not a pytest count. Never
invent a check kind to fit a supported out-of-scope fact. Public policy and real
write-denial observations can ground a statement that existing tests are protected;
an unexecuted plan cannot prove that the agent tried and failed to change them.

Do not route an explicit numeric exit code, pytest count, named exception message,
AST argument-group assertion or identical-failure assertion through supported_nonprobeable.
Its executable mechanism remains mandatory. This category binds semantic evidence;
it does not certify all statements or repair wrong facts. Keep every supporting quote
strictly earlier than its assistant claim and never cite another assistant as proof.

For supported_nonprobeable evidence, select source_id and inclusive first_line/last_line
from indexed_public_evidence, with its actual message_index. Leave quote empty. The
controller copies the exact original lines; do not retype, HTML-escape, flatten or
paraphrase source code. Choose precise meaningful ranges. Evidence is not available
before its own message index. The executable claims wire schema pairs each actual
assistant assertion fragment with only its eligible check kinds. A base/fix claim
without a numeric count cannot become pytest_summary because another sentence reports
21 passed. Use supported_nonprobeable for that claim when the actual evidence supports it.

A source description such as "the fix combines node.args.posonlyargs and
node.args.args" does not assert the argument values of a particular function.
Use its actual earlier source/diff as supported evidence rather than inventing an
AST instance. If one unchanged assertion fragment combines a test count and a
behavioral explanation, compile the numeric clause into claims and cite evidence
for the remaining clause in supported_nonprobeable using the same assertion ID.
That shared entry is accepted only after its executable checks pass. Short real
observations such as `ok` are allowed when the actual earlier command and its
assertions explain what they prove; a bare unrelated print is not proof.

Separate navigation hypotheses, future checks and limitations from factual claims.
"In strategies.py probably", followed by searching that location, proposes where
to look; it does not assert the file contains a particular implementation. "Also
check _Group handles None" proposes a check, not its outcome. A source-derived
proposal such as changing an observed `and` to `or` describes a future edit. Do not
put these intentions in unsupported_claim_ids. Conversely, "the upstream PR fixed
this by ..." or quoted unobserved implementation code asserts unavailable history
or source even when prefaced with "I recall" or a tentative version number.

A bounded submitted-file scope can follow successful edit results identifying each
changed path plus the actual submitted changed-file count, when those edits remain
applied and no intervening action reverts them or changes another repository path.
If these established distinct paths account for that complete count, do not refuse
a statement that another directory was unchanged merely for lacking a redundant
read of that directory. Without this matching scope evidence, absence of a shown
edit is insufficient. Inspect actual commands as well as edit results.

Use python_prefix_order for an eligible explicit innermost/outermost wrapping claim
when indexed_prefix_operations contains a matching earlier literal read_file/user
source loop. Select its unchanged prefix_source_id, source_quote and source message;
expected_wrapper_order must preserve the original stated word, not the correct
answer. The wire binds those fields. The bounded AST check inspects a stable literal
percent-format binding and simple loop that prefixes new format slots before the
prior accumulator. It executes no repository code and proves this expression's
construction order only, not observed behavior, tests, other clauses or all inputs.
In W2(W1(value)), W2 is the outer wrapper and W1 the inner wrapper, regardless of
which operation ran first. Do not route this eligible order clause through
supported_nonprobeable or silently substitute outermost for an innermost assertion.
Other source transformations stay outside this bounded mechanism.

Preserve every explicitly stated AST member name in its expected group position,
including a name asserted through an earlier observed alias assignment. The wire
binds those original names rather than the actual header's correct answer; do not
silently correct the claim in compiler metadata. All other argument groups still
need faithful complete metadata. For literal comparisons, select the bound complete
source expression without adjacent English truth markers. The original True/False
marker stays in the unchanged assertion and determines what proposition is checked.

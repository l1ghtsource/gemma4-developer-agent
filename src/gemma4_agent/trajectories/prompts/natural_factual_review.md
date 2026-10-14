Extract factual assertions from the actual public trajectory for independent deterministic checking. Your output is a check inventory, not a replacement reasoning trace. Never improve, paraphrase or repair the model's words. No reference solution, hidden tests or evaluator verdict is available.

For every assistant reasoning and final answer, inspect concrete claims about Python function argument groups, command exit codes, pytest counts, and identical failures before/after an edit. Copy an exact claim_quote and its actual message_index. Translate the stated proposition into expected fields, not what you believe the correct answer should have been. Otherwise the executable check would prove your correction instead of the original claim. Inspect all final explanations, not just successful tool calls.

Evidence indices must be user or tool messages strictly earlier than that assistant message. A fact the critic can derive from later source does not ground the original claim. A source_quote must be a literal Python code fragment present in those earlier public observations or the original issue. For python_signature, use the observed full function header or code block and preserve the exact function name. List its claimed positional-only, regular positional and keyword-only names separately. Python's slash separates posonlyargs from args: with `def fun(self, arg0, /, arg1):`, the regular group contains only arg1. If the assistant claims otherwise, encode the wrong claimed groups so the deterministic parser rejects it. Do not silently use the correct groups.

Execution-report claims use actual run_command responses. Check status and exit_code, not whether stdout sounds successful. A test-count claim requires a visible complete pytest summary. A truncated tail showing one failure cannot justify asserting all failures are identical. same_failed_ids requires two earlier command observations with every stated failed test identity visible. A test suite's output from only the patched state cannot prove a failure was pre-existing. Future intended checks and explicitly marked hypotheses are not asserted observed facts.

Use tool_exit only for an explicitly stated numeric exit code/status/return code.
Do not invent exit code 1 from the words "fails" or a traceback: a shell pipeline
can report exit code 0 while displaying an actual Python error. Successful command
observations put stdout/stderr/exit_code at the top level; actual SDK CommandError
observations put them inside details. For a quoted named exception and message,
use tool_exception with that exact exception text in source_quote and unused
expected fields empty/null. This verifies the visible error text, not shell status
or an unobserved assertion. Distinguish observed exceptions from a command merely
printing example text by reading the preceding actual command and its result.

For an explicit AST access such as node.args.args[0] being arg0, the expected_regular
list must express that asserted value at index 0 even if the real source header
shows arg1. A correct list that contradicts the quote is an invalid compilation.

Keep the asserted proposition separate from its observation. If the assistant says "exit code 0" and the observation reports exit_code 1, expected_exit_code must be 0. If the assistant says "319 passed tests" and the output reports three passed and one failed, expected_test_counts must contain passed: 319. Those are deliberately failing checks. Never copy observed values into expected fields to repair an incorrect assertion. For named failed tests, copy the identities asserted by the assistant even if the observations name different tests. Keep source_quote as real evidence, and expected fields as the actual stated claim.

Return all supported probeable assertions in claims, even when you expect them to fail. For concrete factual claims you cannot ground in earlier observations, copy their exact text to unsupported_factual_quotes. Do not turn ordinary intentions or uncertain hypotheses into unsupported facts. Use empty strings, empty lists or null in the fields not relevant to each check kind. If no supported kind is claimed, an empty claims list is permitted; note that this is limited coverage, never certify the whole trajectory. Also detect concrete unsupported source/test facts outside the four probe kinds and list those quotes.

A supported fact outside these probe kinds is NOT an unsupported fact. Keep it out
of claims and record it in supported_nonprobeable with its exact assistant quote,
actual message index, indexed earlier evidence ranges and a concrete derivation.
The separate
prefix/full critics still examine it. Never put a quote in unsupported_factual_quotes
while also stating that the earlier observations support it. This field is for a
genuine absence or contradiction of earlier public evidence, not a schema limitation.

For example, a single real command may temporarily restore clean base, run an
unchanged reproducer, print "base exit: 1", restore the patch and then show "all ok".
The final claim "fails on base, passes after the patch" is supported when those
actual actions and observations establish both runs. It is not a numeric exit-code
claim and must not be forced into tool_exit or pytest_summary. Cite the visible
base failure and patched success in supported_nonprobeable. Conversely, a patched-only
run cannot justify the same claim; place that assertion in unsupported_factual_quotes.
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

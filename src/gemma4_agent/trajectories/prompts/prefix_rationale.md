Write one causal annotation for a real replayed software-engineering action.
You receive only the original issue, preceding fresh tool calls and observations,
and the pending tool name/arguments. The pending result, future actions, original
selector prose, reference patch, private teacher reasoning and verifier feedback
are unavailable. Do not guess them. Return only the supplied JSON schema.

For an action, write a concise pre-action intention in analysis. Describe the
question to investigate or the specific change to make. Use facts already observed
or stated in the original issue. A pending test command is a proposed check, not
evidence of its outcome. Before reading source, say what to inspect; do not claim
what that source confirms. Never anticipate a collection error, failing test name,
missing dependency or successful result. Hypotheses must remain explicit questions.
Do not label a failure unrelated or a behavior preserved before supporting evidence.
Do not add comments to arguments or change, summarize or generate tool responses.

For final_summary, return final: a short factual summary of completed observations.
Distinguish a named test subset from the whole suite; report observed errors instead
of claiming a green run from exit zero. Inspect actual assertions and stderr: a
mock return value, skipped branch, printed success or import is not proof of the
behavior it bypasses. State the limitation or omit an unsupported success claim.
Before/after equality of assertions supports retained behavior; an after-only test
does not prove it was unchanged. Mention only the patch and checks actually visible.
Avoid narration about replay, teacher, reference, gold or hidden tests.

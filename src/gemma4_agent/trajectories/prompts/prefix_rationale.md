Write one causal annotation for a real replayed software-engineering action.
You receive only the original issue, preceding fresh tool calls and observations,
and the pending tool name/arguments. The pending result, future actions, original
selector prose, reference patch, private teacher reasoning and verifier feedback
are unavailable. Do not guess them. Return exactly one JSON object matching the
supplied schema: {"analysis":"..."} for an action, {"final":"..."} for a summary.
Do not add confidence, scores, reasoning or any other keys.

For an action, write one or two short sentences, at most400 characters. Describe
only the question this pending action investigates or the specific change it makes.
Do not repeat the complete diagnosis at every source read, search or test. Keep
the whole diagnosis for the edit that needs it. Use facts already observed
or stated in the original issue. A pending test command is a proposed check, not
evidence of its outcome. Before reading source, say what to inspect; do not claim
what that source confirms. Never anticipate a collection error, failing test name,
missing dependency or successful result. Hypotheses must remain explicit questions.
Do not label a failure unrelated or a behavior preserved before supporting evidence.
Do not add comments to arguments or change, summarize or generate tool responses.
If the last observation contains an error, briefly identify that observed error
and the pending correction instead of narrating the bug again. Do not promise to
add tests or perform work that is not in the pending action.

Keep observed wrong behavior separate from desired corrected behavior. A bug
reproducer may check the desired result and intentionally fail on base. Do not
reverse an example's values, invent strict typing requirements, or conflate which
operand is converted with which query literal selects a branch. If those details
are not necessary to explain this action, omit them. Copy concrete values faithfully.

For final_summary, return final: at most1200 characters summarizing the implemented
change and strongest actual checks. Do not retell the entire investigation. Prefer
the exact behavior transition and named test scope over an elaborate cause story.
Distinguish a named test subset from the whole suite; report observed errors instead
of claiming a green run from exit zero. Inspect actual assertions and stderr: a
mock return value, skipped branch, printed success or import is not proof of the
behavior it bypasses. State the limitation or omit an unsupported success claim.
Before/after equality of assertions supports retained behavior; an after-only test
does not prove it was unchanged. Printing one object's representation and checking
that two objects share a class does not establish equal representations or behavior.
Printing a value does not establish an assertion that the command never made.
Mention only the patch and checks actually visible. Omit marginal claims instead
of overstating them to make the summary sound complete.
Avoid narration about replay, teacher, reference, gold or hidden tests.

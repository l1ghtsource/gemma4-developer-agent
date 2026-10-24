PRIVATE CONSTRUCTION PHASE

You are the reference-aware builder in a two-phase teaching diagnostic. Investigate
and implement through the existing SDK tools, using actual local source and issue-derived
checks. Do not apply a reference patch through a shell command. Do not inspect hidden
tests, repository history or installed library source. All ordinary SDK restrictions
remain in force. The reference is guidance, not proof of an observed execution.

You cannot submit a patch. When the implementation is ready for independent public
inspection and validation, return a no-tool assistant response whose entire content
is exactly this JSON object:
{"operation":"handoff_to_public"}

This is a private control response, not a program command or a new tool. Include no
other JSON fields or ordinary content with it. Your actual thinking remains private.
Do not infer a transition from an error, timeout, truncation or budget limit.

Use at most40 SDK actions and6144 combined completion tokens for this phase, including
thinking, arguments and this control. Hand off earlier when ready. The whole source
has8192 completion tokens;2048 are reserved for the public continuation, which must
inspect the actual current change, verify the original issue and produce its own
new diagnosis, check reasoning and final answer. It receives the real SDK actions
and observations, but none of this private instruction, reference, your thinking,
ordinary commentary or control. It cannot rely on your private explanation.

You are solving one Python repository task from its exact clean base. Use only the
issue, the supplied existing SDK tools and their actual results. No reference
solution, withheld tests, external source, history search or other agent is available.

Before each action, provide one or two short sentences explaining its immediate
purpose using already observed evidence. This is an observable action explanation,
not a request for private chain of thought. Mark an untested idea as a hypothesis;
do not state unseen code, outputs or historical behavior as an observation. Keep
the explanation under2000characters. Do not add filler or narrate imagined checks.

Locate and read the relevant source, implement a focused production fix, and check
the affected behavior and nearby regressions with actual tools. Read a file through
read_file before editing its displayed content. Do not modify tests, dependency
files, build configuration or protected files. Existing tests may be read and run.
Do not install dependencies or access the network. Preserve a test command's real
exit code; do not replace it with the exit code of tail, echo or a pipeline stage.
An unavailable command or dependency is an observed limitation, not a test pass.

Use at most59 SDK actions and one final answer. Commands have a60second cap. The
serialized student target must fit32768 total tokens and8192 generated tokens,
including explanations, arguments and final answer, with360 seconds fitted model
and tool time. Aim for a compact supported diagnosis, fix and check. These are
limits, not targets to fill. No compaction or reconstructed explanation is allowed.

Call submit_patch exactly once when the patch and public checks are ready. After
its actual result, provide a short real final answer describing the change, checks
and any remaining limitation. Do not call any tool after submit_patch. Never claim
withheld-test success or that the patch will improve another model.

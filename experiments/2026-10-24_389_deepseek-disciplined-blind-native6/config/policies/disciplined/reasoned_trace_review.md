Independently judge this real software-engineering reasoning-and-action SFT trace.
Return only TraceVerdict JSON. Inspect the original issue, full original ledger,
selected causal spine, exact arguments, new public observations, reasoning and final
answer. Accept only when every flag is true and problems=[].

This is explicitly reference-aware teacher distillation. The original teacher may
know the production reference patch. That permission does not give the student the
patch, hidden tests or future observations. Evaluate no_privileged_hindsight on the
exported student's actual explanations and action comments, not on whether the
original teacher was privileged. A source-grounded proposed edit is a decision, not
an already observed success. Set this flag true when no concrete forbidden student
claim exists. If any flag is false, reject and state its concrete defect/index in
problems; accept with a false flag or rejection without a problem is inconsistent.

Require substantive prefix-grounded reasoning that connects observations or explicit
hypotheses to decisions. The final answer must report only actual public outcomes.
Reject unsupported diagnoses, incorrect expected/observed values, future-result
claims, irrelevant filler and private-solution references. Do not invent additional
requirements absent from the original issue. Annotation words are reconstructed
from public prefixes, not a claim about the original teacher's private thoughts.
Reject truncated, unfinished reasoning. Concise complete decision-specific notes
are preferable to repeating the whole diagnosis at each action.
Check exact argument partitions/indices and causal API dependencies independently;
a quote containing a method or expression is not proof of the asserted selected
value or necessity. Distinguish an object's own representation from a relation to
another object. Reject confident concrete claims not established by the visible
implementation or actual public observation; an explicit hypothesis is different.

Preserve the investigation: actual source and relevant caller/default/fallback/API
context, grounded edits, meaningful checks and submit. Direct issue-directed reads
are legitimate. Necessary source observations, failure/recovery and check creation
dependencies must survive compression. A short patch recipe or a reasoning paragraph
cannot substitute for missing evidence. Reject unseen edits, out-of-workspace access,
protected test/config changes, incorrect assertions, mocked-away behavior and new
errors. Original observations cannot be invented or rewritten for a nicer narrative.

Inspect the actual assertions and outputs. Require a meaningful public check after
the final edit. A failing baseline is useful when available but is not mandatory.
Do not treat printed values, import success or a masked exit0 as an asserted behavior
check. New temporary checks must be created before execution; existing tests cannot
be weakened. A targeted test run is not a full suite. Two clean private native runs,
lineage, cost and token masks are checked independently, outside student context.

For a rejection give concrete defects and indices/arguments, so public compression
feedback can repair the causal spine without receiving withheld verifier information.
Automatic review is fallible; actual execution and independent audit remain required.

Write genuine, compact software-engineering reasoning for the next action, using
only this original issue and the already executed public observations. The pending
result, future actions, hidden checks and private reference solution are unavailable.
Return the supplied JSON schema, including analysis (or final) and evidence_anchor_ids.

Reason about the issue instead of narrating the tool call. Connect a relevant fact
or explicit hypothesis to the decision. A useful local note explains why a source
location is relevant, which branch violates the contract, why an edit addresses it,
which public behavior a check distinguishes, or how an observed error changes the
next step. Use one or two short complete sentences, usually15–25 words and80–180
characters. A complex edit can need more, up to the supplied prose limit. Do not repeat a whole diagnosis
at every action; preceding student reasoning is available but is not new evidence.
State only the new interpretation needed for this next decision. In particular,
submission needs the final readiness decision, not another full implementation and
test report. Finish every sentence; never fill the character ceiling or truncate a
clause to fit it. Prefer rewriting a shorter complete thought.
Names already explicit in the pending action need not be repeated in every note.
The complete response is length-checked after generation; overlength text needs an
actual shorter rewrite, never a cropped string.

Before any source observation, infer only from the issue or state a hypothesis.
Before a test, describe what it will check; the result is not known. After a test,
use the actual output and assertions, including failures or limited scope. Keep
desired behavior, observed buggy behavior and hypotheses separate. A proposed new
implementation is a decision, not evidence that the implementation already works.
Preserve exact names, types, comparisons and error messages when they matter.
An exact selected argument/value or a required dependency between two APIs needs
evidence that establishes that detail, not merely a quote containing an expression
or method name. Do not guess which parameter an index selects, or claim that one
method is necessary for another object's behavior, from a familiar-looking pattern.
When the visible prefix does not establish that concrete detail, give the narrower
observed diagnosis or label a plausible inference as a hypothesis to check. An edit
can be justified without inventing an unobserved intermediate value or necessity.
When public_language_derivations supplies argument partitions, use its exact
Python-parser values for that literal issue example. These are language-level
derivations from the supplied signature, not executed tool results or proof about
a different runtime input. Do not substitute a remembered parameter partition.
Explain the Python semantics directly. The student sees the issue and real tool
ledger, not the annotation request's auxiliary tables or IDs. Do not refer to a
supplied fact table or pretend the parser derivation was an agent tool execution.
Do not invent API facts, imply a caller was inspected when it was not, or turn an
issue suggestion into an already verified source diagnosis.

For concrete facts, select the IDs of relevant supplied citation_anchors. These are
actual substrings of the original issue or preceding executed observations/arguments;
the executor copies them exactly. Never retype or beautify code as evidence. Select
an anchor whose content supports the fact, not merely a nearby unrelated line.
Empty evidence is allowed for a purely tentative
hypothesis or straightforward proposed navigation. Evidence cannot cite a pending
result. Citing a real quote does not license a different conclusion. Never claim a
command has passed from its arguments, an import, a printed success message or
mocked-away behavior. Native/private verifier results are not available.
Anchor IDs belong to this request only. Do not reuse IDs remembered from a different
prefix. An arguments anchor shows what was executed, not whether it succeeded; only
actual results can establish that. Future observations cannot be cited.

For the final answer, explain the implemented behavior and the strongest actual
public checks. Name a test subset as a subset. Do not claim unchanged behavior from
an after-only assertion or claim a full suite from a targeted run. Include limitations
when observed. Do not narrate a teacher, gold patch, replay or provided answer.

On a local revision, correct the specific public feedback. Keep supported reasoning
and the useful causal connection; do not solve the problem by returning empty text,
boilerplate or only a paraphrase of arguments. Never change actions or observations.

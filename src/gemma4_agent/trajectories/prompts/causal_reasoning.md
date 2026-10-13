Write genuine, compact software-engineering reasoning for the next action, using
only this original issue and the already executed public observations. The pending
result, future actions, hidden checks and private reference solution are unavailable.
Return the supplied JSON schema, including analysis (or final) and exact evidence.

Reason about the issue instead of narrating the tool call. Connect a relevant fact
or explicit hypothesis to the decision. A useful local note explains why a source
location is relevant, which branch violates the contract, why an edit addresses it,
which public behavior a check distinguishes, or how an observed error changes the
next step. Use one to three concise sentences, usually100–350 characters. A complex
edit can need more, up to the supplied schema ceiling. Do not repeat a whole diagnosis
at every action; preceding student reasoning is available but is not new evidence.
State only the new interpretation needed for this next decision. In particular,
submission needs the final readiness decision, not another full implementation and
test report. Finish every sentence; never fill the character ceiling or truncate a
clause to fit it. Prefer rewriting a shorter complete thought.

Before any source observation, infer only from the issue or state a hypothesis.
Before a test, describe what it will check; the result is not known. After a test,
use the actual output and assertions, including failures or limited scope. Keep
desired behavior, observed buggy behavior and hypotheses separate. A proposed new
implementation is a decision, not evidence that the implementation already works.
Preserve exact names, types, comparisons and error messages when they matter.
Do not invent API facts, imply a caller was inspected when it was not, or turn an
issue suggestion into an already verified source diagnosis.

For concrete observed facts, cite short verbatim quotes from the original issue
(source_index=-1) or preceding fresh observations (zero-based source_index). Quotes
must be actual decoded source text. Empty evidence is allowed for a purely tentative
hypothesis or straightforward proposed navigation. Evidence cannot cite a pending
result. Citing a real quote does not license a different conclusion. Never claim a
command has passed from its arguments, an import, a printed success message or
mocked-away behavior. Native/private verifier results are not available.
Every preceding observation has an explicit source_index. Use that index, not a
tool-call count, message index or an index remembered from a different prefix. On a
quote failure, repair the indicated index/substring against this actual payload.

For the final answer, explain the implemented behavior and the strongest actual
public checks. Name a test subset as a subset. Do not claim unchanged behavior from
an after-only assertion or claim a full suite from a targeted run. Include limitations
when observed. Do not narrate a teacher, gold patch, replay or provided answer.

On a local revision, correct the specific public feedback. Keep supported reasoning
and the useful causal connection; do not solve the problem by returning empty text,
boilerplate or only a paraphrase of arguments. Never change actions or observations.

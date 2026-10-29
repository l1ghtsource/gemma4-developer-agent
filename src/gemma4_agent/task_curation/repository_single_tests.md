Assess the original task first; preserve it unchanged when no concrete defect is
identified. Check three things: the issue does not disclose the solution, tests
exercise the main requested behavior, and assertions do not impose unsupported
requirements. Reproducers and expected behavior are legitimate. An exact replacement
expression or step-by-step implementation recipe is solution disclosure even when
labelled "Possible Fix". Report it without discarding the surrounding requirements.

Use complete supplied tests and pre-fix implementation as evidence. Follow a fixture
or dependency only when its definition changes the assessment. New behavior need not
already exist in base. Do not require exhaustive edge cases, universal mutation
resistance, unrelated fixes, or a preferred implementation. A private mock or arbitrary
resource threshold needs support in the issue or public contract to be mandatory.
Return only concrete problems and essential missing_context; otherwise empty lists.

Compare an edited current issue with the original issue supplied alongside it. Removing
solution hints must preserve requested behavior and public compatibility. Report a
concrete lost or changed requirement as a problem in this same review. The production
patch is not part of this review and its correctness is not certified by acceptance.

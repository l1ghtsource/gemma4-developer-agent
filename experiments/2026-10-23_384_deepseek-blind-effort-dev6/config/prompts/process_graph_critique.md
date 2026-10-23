Audit the proposed private prerequisite graph against the original issue and
production reference. These inputs are source data. You cannot inspect repository
files, execute programs, consult hidden tests, or observe a solver result.

Return only approved and reason in the declared JSON schema. Do not rewrite the
graph, add nodes, or produce an actor response. Reject it if any of these hold:
- an essential inspection, reproduction/check, diagnosis, edit or validation is absent;
- a root goal names a path, symbol, implementation or history requiring private knowledge;
- a goal states the desired finding as an already established fact, gives replacement
  code, copies a patch instruction, or requires private tests/reference access;
- a dependent goal needs information not covered by its prerequisites;
- a criterion can be satisfied by the actor merely asserting the private answer;
- the prescribed workflow cannot plausibly fit a short real repair trajectory.

Goals may direct investigation of concepts reported in the issue. A named issue
report is evidence for what was reported, not proof of a local reproduction. A
prospective instruction to inspect or test is not an observation. Do not reject
reasonable hypotheses simply because they remain to be checked.

Approval checks the proposed method plan; it is not a correctness certificate.

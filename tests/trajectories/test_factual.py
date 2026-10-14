import json

import pytest

from gemma4_agent.trajectories.factual import FactualClaim, validate_fact


def claim(**kwargs: object) -> FactualClaim:
    return FactualClaim.model_validate(
        {
            "message_index": 2,
            "claim_quote": "The regular argument is arg1.",
            "evidence_indices": [1],
            "kind": "python_signature",
            "source_quote": "def fun(self, arg0, /, arg1):",
            "function_name": "fun",
            "expected_posonly": ["self", "arg0"],
            "expected_regular": ["arg1"],
            "expected_kwonly": [],
            "expected_exit_code": None,
            "expected_test_counts": {},
            "expected_failed_ids": [],
            **kwargs,
        }
    )


def messages(text: str = "The regular argument is arg1.") -> list[dict]:
    return [
        {"role": "system", "content": "policy"},
        {"role": "user", "content": "Issue: def fun(self, arg0, /, arg1):"},
        {"role": "assistant", "content": text},
    ]


def test_actual_ast_checks_reasoning_instead_of_solution() -> None:
    assert validate_fact(claim(), messages())["regular"] == ["arg1"]
    wrong = claim(
        expected_regular=["arg0", "arg1"], claim_quote="The regular argument includes arg0."
    )
    with pytest.raises(ValueError, match="AST contradicts"):
        validate_fact(wrong, messages(wrong.claim_quote))


@pytest.mark.parametrize(
    "change",
    [
        {"evidence_indices": [2]},
        {"source_quote": "def unseen(a):"},
        {"claim_quote": "Invented rationale quote."},
    ],
)
def test_factual_compiler_cannot_invent_prefix_evidence(change: dict) -> None:
    with pytest.raises(ValueError, match=r"unavailable|unseen|exact"):
        validate_fact(claim(**change), messages())


def test_truncated_failures_cannot_prove_identical_runs() -> None:
    rows = [
        {"role": "system", "content": "policy"},
        {
            "role": "tool",
            "content": json.dumps({"stdout": "FAILED t.py::one - error\n4 failed in 1.0s"}),
        },
        {
            "role": "tool",
            "content": json.dumps({"stdout": "FAILED t.py::two - error\n4 failed in 1.0s"}),
        },
        {"role": "assistant", "content": "The same four failures remain."},
    ]
    check = claim(
        kind="same_failed_ids",
        message_index=3,
        claim_quote=rows[3]["content"],
        evidence_indices=[1, 2],
        expected_failed_ids=["t.py::one"],
    )
    with pytest.raises(ValueError, match="Identical failures"):
        validate_fact(check, rows)


def test_test_counts_require_real_complete_summary() -> None:
    rows = [
        {"role": "system", "content": "policy"},
        {"role": "tool", "content": json.dumps({"stdout": "319 passed in 1.0s"})},
        {"role": "assistant", "content": "All 319 tests passed."},
    ]
    check = claim(
        kind="pytest_summary", claim_quote=rows[2]["content"], expected_test_counts={"passed": 319}
    )
    assert validate_fact(check, rows) == {"passed": 319}
    rows[1]["content"] = json.dumps({"stdout": "OK\n[output truncated]"})
    with pytest.raises(ValueError, match="cannot support"):
        validate_fact(check, rows)

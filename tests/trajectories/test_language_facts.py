import pytest

from gemma4_agent.trajectories.language_facts import literal_comparison


@pytest.mark.parametrize(
    "expression", ["int(0.6) == 0", "0 == 0.0", "int(-0.6) == 0", "float('5') == 5", "0 < 0.6 < 1"]
)
def test_literal_python_proofs_are_semantics_not_repository_observations(expression: str) -> None:
    result = literal_comparison(expression)
    assert result["value"] is True
    assert result["expression"] == expression
    assert "no repository or test-result observation" in result["scope"]


@pytest.mark.parametrize("expression", ["int(0.6) == 1", "0.6 == 0", "0 > 0.0"])
def test_false_literal_claims_are_not_silently_corrected(expression: str) -> None:
    with pytest.raises(ValueError, match="comparison is false"):
        literal_comparison(expression)


def test_negative_comparison_assertions_keep_python_short_circuit_semantics() -> None:
    assert literal_comparison("0 > 1 < 'x'", asserted_truth=False)["value"] is False
    with pytest.raises(ValueError, match="arbitrary calls"):
        literal_comparison("0 > 1 < obj.value", asserted_truth=False)


@pytest.mark.parametrize(
    "expression",
    [
        "unknown == 0",
        "obj.value == 0",
        "__import__('os').getpid() == 0",
        "sum([1, 2]) == 3",
        "2 ** 10000 == 0",
        "float('inf') > 0",
        "int('" + "9" * 100 + "') == 1",
    ],
)
def test_literal_proofs_do_not_access_repository_or_unbounded_computation(expression: str) -> None:
    with pytest.raises(ValueError, match=r"Language proof|Literal language"):
        literal_comparison(expression)

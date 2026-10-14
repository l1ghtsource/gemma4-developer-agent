import pytest

from gemma4_agent.trajectories.public_derivations import issue_argument_partitions


@pytest.mark.parametrize(
    ("signature", "expected"),
    [
        ("def example(self, first, /, last)", {"posonlyargs": ["self", "first"], "args": ["last"]}),
        ("async def example(a, *, enabled=False)", {"args": ["a"], "kwonlyargs": ["enabled"]}),
        ("def example(*items, **options)", {"vararg": "items", "kwarg": "options"}),
        ("def example(x=factory())", {"args": ["x"]}),
    ],
)
def test_public_signature_derivation_is_literal_and_never_runs_defaults(
    signature: str, expected: dict[str, object]
) -> None:
    facts = issue_argument_partitions("The issue includes `" + signature + "`: investigate it.")
    assert len(facts) == 1
    assert facts[0]["source_fragment"] == signature
    assert all(facts[0][name] == value for name, value in expected.items())
    assert "pass" in facts[0]["parser_input"]


def test_unavailable_or_invalid_signatures_do_not_create_facts() -> None:
    assert (
        issue_argument_partitions(
            "The repository might contain a function; no source was supplied."
        )
        == []
    )
    assert issue_argument_partitions("def invalid(???):") == []

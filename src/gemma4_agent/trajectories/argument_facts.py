import re
from copy import deepcopy
from typing import Any

GROUP_FIELDS = {
    "posonlyargs": "expected_posonly",
    "args": "expected_regular",
    "kwonlyargs": "expected_kwonly",
}


def asserted_argument_members(
    text: str, evidence: list[dict[str, Any]]
) -> list[tuple[str, int, str]]:
    """Read explicit original member values, including aliases bound by earlier observed text."""
    from gemma4_agent.trajectories.factual import public_strings

    members = [
        (group, int(index), name)
        for group, index, name in re.findall(
            r"(?:\w+\.)?args\.(posonlyargs|args|kwonlyargs)\[(\d+)\](?:\.arg)?`?"
            r"\s+(?:is|would be|will be|contains)\s+(?:actually\s+)?`([A-Za-z_]\w*)`",
            text,
        )
    ]
    for row in evidence:
        if row["role"] not in {"user", "tool"}:
            continue
        for source in public_strings(row, include_result=False):
            for alias, group, index in re.findall(
                r"\b(\w+)\s*=\s*(?:\w+\.)?args\.(posonlyargs|args|kwonlyargs)"
                r"\[(\d+)\]\.arg",
                source,
            ):
                stated = re.search(
                    rf"\b{re.escape(alias)}`?\s+(?:is|would be|will be)\s+"
                    r"(?:actually\s+)?`([A-Za-z_]\w*)`",
                    text,
                )
                if stated:
                    members.append((group, int(index), stated[1]))
    return sorted(set(members))


def bind_argument_members(
    variant: dict[str, Any], text: str, evidence: list[dict[str, Any]]
) -> dict[str, Any]:
    """Bind stated positions, never substituting actual header values for the original claim."""
    selected = deepcopy(variant)
    for group, index, name in asserted_argument_members(text, evidence):
        if index > 64:
            continue
        field = selected["properties"][GROUP_FIELDS[group]]
        positions = field.setdefault("prefixItems", [])
        positions.extend({"type": "string"} for _ in range(index + 1 - len(positions)))
        bound = {"type": "string", "const": name}
        if "const" in positions[index] and positions[index] != bound:
            raise ValueError("Original AST member assertions conflict at the same position")
        positions[index] = bound
        field["minItems"] = max(field.get("minItems", 0), index + 1)
    return selected

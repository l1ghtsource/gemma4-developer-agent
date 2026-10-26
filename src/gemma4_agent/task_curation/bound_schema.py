from copy import deepcopy
from typing import Any


def bind_evidence_schema(
    schema: dict[str, Any], kind: str, catalog: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Constrain source identifiers to actual supplied evidence, without fuzzy aliases."""
    result = deepcopy(schema)
    definitions = result.get("$defs", {})
    evidence = definitions.get("EvidenceRef")
    if evidence is None:
        return result
    sources = {
        "issue": ["issue"],
        "test": sorted(key for key, item in catalog.items() if item["kind"] == "test"),
        "support": sorted(
            key for key, item in catalog.items() if item["kind"] in {"issue", "base"}
        ),
    }

    def replacement(value: Any, allowed: list[str]) -> Any:
        if isinstance(value, dict):
            if value.get("$ref") == "#/$defs/EvidenceRef":
                if not allowed:
                    return {"type": "null"}
                bounded = deepcopy(evidence)
                bounded["properties"]["source"]["enum"] = allowed
                return bounded
            return {key: replacement(child, allowed) for key, child in value.items()}
        if isinstance(value, list):
            return [replacement(child, allowed) for child in value]
        return value

    for node in [result, *definitions.values()]:
        properties = node.get("properties", {})
        for field in list(properties):
            if field in {"issue_evidence", "evidence"}:
                properties[field] = replacement(properties[field], sources["issue"])
            elif field == "test_evidence":
                properties[field] = (
                    {"type": "null"}
                    if kind == "judge"
                    else replacement(properties[field], sources["test"])
                )
            elif field == "support_evidence":
                properties[field] = replacement(properties[field], sources["support"])
    return result

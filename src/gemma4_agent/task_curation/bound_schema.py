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


def bind_line_ranges(
    schema: dict[str, Any], kind: str, catalog: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Bind each source to its own finite range; runtime still checks ordering/content."""
    result = deepcopy(schema)
    definitions = result.get("$defs", {})
    evidence = definitions.get("EvidenceRef")
    if evidence is None:
        return result

    def bounded(kinds: set[str]) -> dict[str, Any]:
        branches = []
        for name, source in sorted(catalog.items()):
            count = len(source.get("lines", []))
            if source["kind"] not in kinds or count == 0:
                continue
            branch = deepcopy(evidence)
            branch["properties"]["source"]["enum"] = [name]
            for key in ("start_line", "end_line"):
                branch["properties"][key].update(minimum=1, maximum=count)
            branches.append(branch)
        return {"anyOf": branches} if branches else {"type": "null"}

    def replace(value: Any, kinds: set[str]) -> Any:
        if isinstance(value, dict):
            if value.get("$ref") == "#/$defs/EvidenceRef":
                return bounded(kinds)
            return {key: replace(child, kinds) for key, child in value.items()}
        if isinstance(value, list):
            return [replace(child, kinds) for child in value]
        return value

    for node in [result, *definitions.values()]:
        properties = node.get("properties", {})
        for field in list(properties):
            if field in {"issue_evidence", "evidence"}:
                properties[field] = replace(properties[field], {"issue"})
            elif field == "test_evidence":
                properties[field] = (
                    {"type": "null"} if kind == "judge" else replace(properties[field], {"test"})
                )
            elif field == "support_evidence":
                properties[field] = replace(properties[field], {"issue", "base"})
            elif field == "source_evidence":
                properties[field] = replace(properties[field], {"issue", "base", "test"})
            elif field == "baseline_evidence":
                properties[field] = replace(properties[field], {"base"})
    finding = definitions.get("AnalyzedTestRequirement")
    if finding is not None:
        variants = []
        for bases, kinds in [
            (["issue"], {"issue"}),
            (["base_contract"], {"base"}),
            (["logical_implication"], {"issue", "base"}),
            (["unsupported", "uncertain"], None),
        ]:
            variant = deepcopy(finding)
            variant["properties"]["basis"] = {"type": "string", "enum": bases}
            if kinds is not None:
                variant["properties"]["support_evidence"] = bounded(kinds)
            variants.append(variant)
        definitions["AnalyzedTestRequirement"] = {"anyOf": variants}
    return result

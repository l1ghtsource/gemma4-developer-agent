from copy import deepcopy
from typing import Any


def bound_fact_evidence(template: dict[str, Any], sources: list[dict[str, Any]]) -> dict[str, Any]:
    """Bind each metadata citation and executed-result pair to one actual public source."""
    variants = []
    for source in sources:
        variant = deepcopy(template)
        fields = variant["properties"]
        fields["message_index"] = {"type": "integer", "const": source["message_index"]}
        fields["source_id"] = {"type": "string", "const": source["source_id"]}
        fields["quote"] = {"type": "string", "maxLength": 0}
        for name in ["first_line", "last_line"]:
            fields[name] = {"type": "integer", "minimum": 1, "maximum": len(source["lines"])}
        fields["executed_result"] = {"type": "null"}
        if source["source_kind"] == "executed_argument":
            results = [
                row
                for row in sources
                if row["message_index"] == source["message_index"]
                and row["source_kind"] == "observation"
            ]
            if not results:
                continue
            fields["executed_result"] = {
                "anyOf": [
                    {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["source_id", "first_line", "last_line"],
                        "properties": {
                            "source_id": {"type": "string", "const": row["source_id"]},
                            **{
                                name: {
                                    "type": "integer",
                                    "minimum": 1,
                                    "maximum": len(row["lines"]),
                                }
                                for name in ["first_line", "last_line"]
                            },
                        },
                    }
                    for row in results
                ]
            }
        variant["required"] = [
            "message_index",
            "source_id",
            "first_line",
            "last_line",
            "executed_result",
        ]
        variants.append(variant)
    if not variants:
        raise ValueError("Factual evidence schema needs actual nonempty public sources")
    return {"anyOf": variants}

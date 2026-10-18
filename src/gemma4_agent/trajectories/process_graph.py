import json
from copy import deepcopy
from typing import Any, Literal

from pydantic import ConfigDict, Field, model_validator

from gemma4_agent.trajectories.contracts import CollectionConfig, StrictRecord, json_digest
from gemma4_agent.trajectories.natural import NaturalSettings, public_generation_request

ACTOR_FACTORY_LIMIT = 24576
PRIVATE_FACTORY_LIMIT = 32768
SELECTED_LIMIT = 8192
FINAL_RESERVE = 256
WINDOW_ACTIONS = 4
MAX_WINDOWS = 15


class GraphNode(StrictRecord):
    model_config = ConfigDict(extra="forbid", strict=True)

    id: str = Field(pattern=r"^n[0-9]{1,2}$")
    kind: Literal["inspect", "reproduce", "diagnose", "edit", "validate"]
    prerequisites: list[str] = Field(max_length=12)
    goal: str = Field(min_length=8, max_length=600)
    criterion: str = Field(min_length=8, max_length=1200)


class ProcessGraph(StrictRecord):
    model_config = ConfigDict(extra="forbid", strict=True)

    nodes: list[GraphNode] = Field(min_length=5, max_length=16)

    @model_validator(mode="after")
    def ordered_prerequisites(self) -> "ProcessGraph":
        seen: dict[str, GraphNode] = {}
        kinds = set()
        for node in self.nodes:
            if (
                node.id in seen
                or len(set(node.prerequisites)) != len(node.prerequisites)
                or not set(node.prerequisites) <= seen.keys()
                or len(node.goal.split()) > 90
            ):
                raise ValueError(
                    "Process graph repeats nodes, has future/cyclic edges or long goals"
                )
            ancestors = set(node.prerequisites)
            for parent in node.prerequisites:
                ancestors.update(_ancestors(seen, parent))
            required = {
                "diagnose": {"inspect", "reproduce"},
                "edit": {"diagnose"},
                "validate": {"edit"},
            }.get(node.kind, set())
            if not required <= {seen[parent].kind for parent in ancestors}:
                raise ValueError("Process graph omits investigation/edit/validation prerequisites")
            kinds.add(node.kind)
            seen[node.id] = node
        if kinds != {"inspect", "reproduce", "diagnose", "edit", "validate"}:
            raise ValueError("Process graph must cover investigation through validation")
        return self


def _ancestors(nodes: dict[str, GraphNode], identifier: str) -> set[str]:
    result = set(nodes[identifier].prerequisites)
    for parent in tuple(result):
        result.update(_ancestors(nodes, parent))
    return result


class GraphCritique(StrictRecord):
    model_config = ConfigDict(extra="forbid", strict=True)

    approved: bool
    reason: str = Field(min_length=1, max_length=2400)


class EvidenceQuote(StrictRecord):
    model_config = ConfigDict(extra="forbid", strict=True)

    message_index: int = Field(ge=1)
    quote: str = Field(min_length=1, max_length=1600)


class Establishment(StrictRecord):
    model_config = ConfigDict(extra="forbid", strict=True)

    node_id: str
    after_message: int = Field(ge=2)
    evidence: list[EvidenceQuote] = Field(min_length=1, max_length=6)


class GroundingJudgment(StrictRecord):
    model_config = ConfigDict(extra="forbid", strict=True)

    assistant_index: int = Field(ge=2)
    grounded: bool
    reason: str = Field(min_length=1, max_length=1000)
    evidence: list[EvidenceQuote] = Field(max_length=6)


class WindowAssessment(StrictRecord):
    model_config = ConfigDict(extra="forbid", strict=True)

    established: list[Establishment] = Field(max_length=16)
    grounding: list[GroundingJudgment] = Field(min_length=1, max_length=5)


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Private graph response repeats a decoded JSON key")
        result[key] = value
    return result


def _nonfinite(value: str) -> Any:
    raise ValueError("Private graph response contains a nonfinite constant: " + value)


def response_usage(response: dict[str, Any]) -> int:
    usage = response.get("usage", {})
    if any(
        type(usage.get(k)) is not int or usage[k] < 0
        for k in ("prompt_tokens", "completion_tokens")
    ):
        raise ValueError("Graph generation needs complete nonnegative provider usage")
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise ValueError("Graph generation needs one original assistant response")
    choice = choices[0]
    raw = choice.get("message", {})
    if choice.get("finish_reason") not in {"stop", "tool_calls"} or raw.get("role") != "assistant":
        raise ValueError("Graph generation has a missing or truncated response")
    if (
        raw.get("reasoning")
        and raw.get("reasoning_content")
        and raw["reasoning"] != raw["reasoning_content"]
    ):
        raise ValueError("Graph generation has conflicting native reasoning fields")
    return usage["completion_tokens"]


def private_answer(response: dict[str, Any], model: type[StrictRecord]) -> Any:
    response_usage(response)
    raw = response["choices"][0]["message"]
    if raw.get("tool_calls") or not isinstance(raw.get("content"), str):
        raise ValueError("Private graph stages require original JSON content without actions")
    payload = json.loads(raw["content"], object_pairs_hook=_unique_keys, parse_constant=_nonfinite)
    return model.model_validate(payload)


def private_graph_request(
    config: CollectionConfig,
    policy: str,
    stage: Literal["graph", "critique", "assessment"],
    payload: dict[str, Any],
    remaining: int,
) -> dict[str, Any]:
    models = {"graph": ProcessGraph, "critique": GraphCritique, "assessment": WindowAssessment}
    ceiling = min(4096 if stage != "graph" else 6144, remaining)
    if not policy.strip() or ceiling < 512:
        raise ValueError("Private graph policy or remaining factory budget is unavailable")
    return {
        "model": config.model,
        "messages": [
            {"role": "system", "content": policy},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        "temperature": 0.1,
        "max_tokens": ceiling,
        "stream": False,
        "chat_template_kwargs": {"reasoning_effort": "low"},
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "process_graph_" + stage + "_v1",
                "strict": True,
                "schema": models[stage].model_json_schema(),
            },
        },
    }


def graph_actor_request(
    config: CollectionConfig,
    settings: NaturalSettings,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    goal: str | None,
    final: bool,
    selected_used: int,
    factory_remaining: int,
) -> dict[str, Any]:
    """Generate a fresh original native response; a temporary goal is declared privilege."""
    if settings.teaching_mode != "unassisted" or (final and goal is not None):
        raise ValueError("Graph actors require reference-free settings and unhinted final answers")
    request = public_generation_request(config, settings, messages, tools, final=final)
    if goal is not None:
        if not goal.strip() or len(goal) > 600 or len(goal.split()) > 90:
            raise ValueError("Graph goal exceeds its original bounded field")
        request["messages"][0]["content"] += (
            "\n\nPrivate collection goal for this response only:\n"
            + goal
            + "\nThis is a privileged investigation suggestion, not an observation or proof. "
            "Use the public history to establish facts. Do not cite this instruction as evidence. "
            "Generate your own original reasoning and one existing SDK action."
        )
    remaining = SELECTED_LIMIT - selected_used - (0 if final else FINAL_RESERVE)
    ceiling = min(settings.response_tokens, remaining, factory_remaining)
    if ceiling < 1:
        raise ValueError("Graph actor exhausted selected/factory completion or real-final reserve")
    request["max_tokens"] = ceiling
    return request


def frontier(graph: ProcessGraph, established: dict[str, int]) -> list[GraphNode]:
    if not established.keys() <= {node.id for node in graph.nodes}:
        raise ValueError("Established graph state contains an unknown node")
    return [
        n
        for n in graph.nodes
        if n.id not in established and set(n.prerequisites) <= established.keys()
    ]


def _quote(evidence: EvidenceQuote, messages: list[dict[str, Any]], before: int) -> None:
    if evidence.message_index >= before or evidence.message_index >= len(messages):
        raise ValueError("Graph evidence is future information or an invalid index")
    message = messages[evidence.message_index]
    if message["role"] not in {"user", "tool"} or evidence.quote not in message.get("content", ""):
        raise ValueError("Graph evidence must quote original issue or actual tool output")


def assess_window(
    graph: ProcessGraph,
    previous: dict[str, int],
    messages: list[dict[str, Any]],
    start: int,
    assessment: WindowAssessment,
) -> dict[str, Any]:
    """Validate causal citations and dependencies; a model's entailment still needs review."""
    indices = [i for i in range(start, len(messages)) if messages[i]["role"] == "assistant"]
    if [row.assistant_index for row in assessment.grounding] != indices:
        raise ValueError("Window grounding does not cover every whole original assistant response")
    for row in assessment.grounding:
        for quote in row.evidence:
            _quote(quote, messages, row.assistant_index)
    result = deepcopy(previous)
    by_id = {node.id: node for node in graph.nodes}
    for row in sorted(assessment.established, key=lambda r: (r.after_message, r.node_id)):
        if row.node_id not in by_id or row.node_id in result:
            raise ValueError("Window establishes an unknown or previously established graph node")
        node = by_id[row.node_id]
        if not start <= row.after_message < len(messages):
            raise ValueError("Node establishment requires an actual new causal boundary")
        boundary = messages[row.after_message]
        diagnosis = node.kind == "diagnose"
        if diagnosis:
            if (
                boundary["role"] != "assistant"
                or not (boundary.get("reasoning_content", "") + boundary.get("content", "")).strip()
            ):
                raise ValueError(
                    "Diagnosis milestone requires an actual nonempty assistant artifact"
                )
        elif boundary["role"] != "tool":
            raise ValueError("Node establishment requires an actual new SDK observation")
        if any(
            parent not in result or result[parent] >= row.after_message
            for parent in node.prerequisites
        ):
            raise ValueError("Node is established before its actual prerequisites")
        if not diagnosis and not any(e.message_index == row.after_message for e in row.evidence):
            raise ValueError("Node establishment must bind its actual observation boundary")
        for quote in row.evidence:
            _quote(quote, messages, row.after_message if diagnosis else row.after_message + 1)
        result[row.node_id] = row.after_message
    return {
        "grounded": all(row.grounded for row in assessment.grounding),
        "established": result,
        "progress": len(result) - len(previous),
        "assessment_sha256": json_digest(assessment.model_dump()),
        "semantic_truth_proven": False,
    }


def select_window(candidates: list[dict[str, Any]], stalled: int) -> str:
    """Prefer the shortest grounded progress window; permit one declared exploration window."""
    valid = [
        c
        for c in candidates
        if c.get("error") is None and c.get("assessment", {}).get("grounded") is True
    ]
    progressing = [c for c in valid if c["assessment"]["progress"] >= 1]
    pool = progressing or (valid if stalled == 0 else [])
    if not pool:
        raise ValueError("No grounded progress window; no response repair or unbounded fallback")
    return min(pool, key=lambda c: (c["new_completion_tokens"], c["id"]))["id"]

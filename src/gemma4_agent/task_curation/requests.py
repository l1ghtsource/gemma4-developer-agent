import asyncio
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx

from gemma4_agent.task_curation.behavioral_contract import (
    AnalyzedTestAlignmentVerdict,
    BehavioralContract,
    ReferenceVerdict,
    TestAlignmentVerdict,
    behavioral_payload,
)
from gemma4_agent.task_curation.bound_schema import bind_evidence_schema, bind_line_ranges
from gemma4_agent.task_curation.bounded_repairs import bounded_repair_schema
from gemma4_agent.task_curation.challenge_coverage import challenge_schema
from gemma4_agent.task_curation.contracts import Repair, Verdict, save
from gemma4_agent.task_curation.coverage import coverage_schema
from gemma4_agent.task_curation.evidence import (
    AlignmentVerdict,
    DisclosureVerdict,
    ReferencedVerdict,
    evidence_catalog,
)
from gemma4_agent.task_curation.failures import TechnicalFailure, completed_response, failure_record
from gemma4_agent.task_curation.issue_contract import IssueContract
from gemma4_agent.task_curation.line_repairs import LineRepair
from gemma4_agent.task_curation.logical_repairs import LogicalLineRepair
from gemma4_agent.task_curation.preservation import (
    ReferenceOnlyVerdict,
    preservation_payload,
    preservation_schema,
)
from gemma4_agent.task_curation.protocol import Protocol, completion_budget
from gemma4_agent.task_curation.robust_payload import lossless_repair_sources
from gemma4_agent.task_curation.simple_review import simple_schema
from gemma4_agent.trajectories.contracts import CollectionConfig
from gemma4_agent.trajectories.provider import ProviderCapture, teacher_client
from gemma4_agent.trajectories.teacher_protocol import teacher_options, teacher_request_tokens


def wire_schema(
    kind: str,
    protocol: Protocol = "quoted_thinking_v1",
    catalog: dict[str, dict[str, Any]] | None = None,
    requirement_count: int = 0,
) -> dict[str, Any]:
    if protocol in ("simple_review_v1", "practical_review_v1"):
        return simple_schema(kind, catalog or {})
    if protocol == "challenge_coverage_v13":
        if kind == "test_coverage":
            return challenge_schema(catalog or {}, requirement_count)
        protocol = "required_coverage_v12"
    if protocol == "required_coverage_v12":
        if kind == "test_coverage":
            return coverage_schema(catalog or {}, requirement_count)
        protocol = "bounded_repair_v11"
    if protocol == "bounded_repair_v11" and kind == "repair":
        return bounded_repair_schema(catalog or {})
    if protocol in ("static_repair_v10", "bounded_repair_v11"):
        protocol = "preserved_issue_v9"
    separate_preservation = protocol == "preserved_issue_v9"
    if protocol in ("compact_repair_v8", "preserved_issue_v9"):
        protocol = "robust_source_v7"
    judge = Verdict if protocol == "quoted_thinking_v1" else ReferencedVerdict
    if protocol == "scoped_contract_v4":
        judge = AlignmentVerdict
    if protocol in ("behavioral_contract_v5", "source_bound_behavioral_v6", "robust_source_v7"):
        judge = ReferenceVerdict
    if separate_preservation:
        judge = ReferenceOnlyVerdict
    repair = (
        LineRepair
        if protocol
        in (
            "source_contract_v3",
            "scoped_contract_v4",
            "behavioral_contract_v5",
            "source_bound_behavioral_v6",
        )
        else Repair
    )
    if protocol == "robust_source_v7":
        repair = LogicalLineRepair
    schema = (
        preservation_schema(catalog or {}, requirement_count)
        if (separate_preservation and kind == "preservation")
        else {
            "judge": judge,
            "repair": repair,
            "specification": BehavioralContract
            if protocol
            in ("behavioral_contract_v5", "source_bound_behavioral_v6", "robust_source_v7")
            else IssueContract,
            "test_alignment": AnalyzedTestAlignmentVerdict
            if protocol in ("source_bound_behavioral_v6", "robust_source_v7")
            else TestAlignmentVerdict,
            "disclosure": DisclosureVerdict,
        }[kind].model_json_schema()
    )

    def strip(value: Any) -> None:
        if isinstance(value, dict):
            # Installed grammar length restrictions do not safely handle JSON escapes.
            value.pop("minLength", None)
            value.pop("maxLength", None)
            for child in value.values():
                strip(child)
        elif isinstance(value, list):
            for child in value:
                strip(child)

    strip(schema)
    if separate_preservation and kind == "preservation":
        return schema
    if protocol == "robust_source_v7":
        return bind_line_ranges(schema, kind, catalog or {})
    if protocol == "source_bound_behavioral_v6":
        return bind_evidence_schema(schema, kind, catalog or {"issue": {"kind": "issue"}})
    return schema


def messages(
    kind: str,
    original: dict[str, Any],
    candidate: dict[str, Any],
    policy: str,
    *,
    verdict: dict[str, Any] | None = None,
    test_files: dict[str, str] | None = None,
    production_files: dict[str, str] | None = None,
    base_production_files: dict[str, str] | None = None,
    base_test_files: dict[str, str] | None = None,
    issue_contract: dict[str, Any] | None = None,
    protocol: Protocol = "quoted_thinking_v1",
) -> list[dict[str, str]]:
    if protocol == "challenge_coverage_v13":
        request = messages(
            kind,
            original,
            candidate,
            policy,
            verdict=verdict,
            test_files=test_files,
            production_files=production_files,
            base_production_files=base_production_files,
            base_test_files=base_test_files,
            issue_contract=issue_contract,
            protocol="required_coverage_v12",
        )
        if kind == "test_coverage":
            payload = json.loads(request[1]["content"])
            payload["output_schema"] = challenge_schema(
                payload["candidate_evidence"], len(payload["issue_only_observable_requirements"])
            )
            request[0]["content"] += (
                "\n" + Path(__file__).with_name("judge_coverage_challenges.md").read_text()
            )
            request[1]["content"] = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        return request
    if protocol == "required_coverage_v12":
        if kind != "test_coverage":
            protocol = "bounded_repair_v11"
        else:
            request = messages(
                "test_alignment",
                original,
                candidate,
                policy,
                test_files=test_files,
                production_files=production_files,
                base_production_files=base_production_files,
                base_test_files=base_test_files,
                issue_contract=issue_contract,
                protocol="bounded_repair_v11",
            )
            payload = json.loads(request[1]["content"])
            payload["output_schema"] = coverage_schema(
                payload["candidate_evidence"], len(payload["issue_only_observable_requirements"])
            )
            payload["review_scope"] = (
                "Independent required-behavior coverage. No previous verdict, repair rationale, reference implementation or necessity review. Examples are source reasoning, not execution."
            )
            request[1]["content"] = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            return request
    if protocol == "bounded_repair_v11":
        request = messages(
            kind,
            original,
            candidate,
            policy,
            verdict=verdict,
            test_files=test_files,
            production_files=production_files,
            base_production_files=base_production_files,
            base_test_files=base_test_files,
            issue_contract=issue_contract,
            protocol="static_repair_v10",
        )
        if kind == "repair":
            payload = json.loads(request[1]["content"])
            payload["output_schema"] = bounded_repair_schema(payload["candidate_evidence"])
            request[0]["content"] += (
                "\n" + Path(__file__).with_name("repair_bounded.md").read_text()
            )
            request[1]["content"] = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        return request
    if protocol == "static_repair_v10":
        protocol = "preserved_issue_v9"
    profile = protocol
    compact = protocol == "preserved_issue_v9" or (
        protocol == "compact_repair_v8" and kind == "repair"
    )
    if protocol in ("compact_repair_v8", "preserved_issue_v9"):
        protocol = "robust_source_v7"
    issue_catalog = {
        "issue": {
            "kind": "issue",
            "lines": candidate["problem_statement"].splitlines(keepends=True),
        }
    }
    if protocol == "robust_source_v7" and kind != "preservation":
        policy += "\n" + Path(__file__).with_name("robust_source.md").read_text()

    def serialize(payload: dict[str, Any]) -> str:
        return (
            json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            if compact
            else json.dumps(payload, ensure_ascii=False)
        )

    if profile == "preserved_issue_v9" and kind == "preservation":
        payload = preservation_payload(original, candidate, issue_contract)
        payload["output_schema"] = wire_schema(
            kind,
            profile,
            payload["candidate_evidence"],
            len((issue_contract or {})["requirements"]),
        )
        return [
            {"role": "system", "content": policy},
            {"role": "user", "content": serialize(payload)},
        ]
    if profile == "preserved_issue_v9" and kind == "test_alignment":
        policy += "\n" + Path(__file__).with_name("judge_test_coverage.md").read_text()
    if kind == "disclosure":
        payload = {
            "candidate_issue": [
                [i, text]
                for i, text in enumerate(
                    candidate["problem_statement"].splitlines(keepends=True), 1
                )
            ],
            "output_schema": wire_schema(kind, profile, issue_catalog)
            if protocol == "robust_source_v7"
            else wire_schema(kind, protocol),
        }
        return [
            {"role": "system", "content": policy},
            {"role": "user", "content": serialize(payload)},
        ]
    if kind == "specification":
        payload = {
            "repository": original["repo"],
            "original_issue": [
                [i, text]
                for i, text in enumerate(original["problem_statement"].splitlines(keepends=True), 1)
            ],
            "output_schema": wire_schema(
                kind,
                protocol,
                {
                    "issue": {
                        "kind": "issue",
                        "lines": original["problem_statement"].splitlines(keepends=True),
                    }
                },
            )
            if protocol == "robust_source_v7"
            else wire_schema(kind, protocol),
        }
        return [
            {"role": "system", "content": policy},
            {"role": "user", "content": serialize(payload)},
        ]
    if protocol in ("behavioral_contract_v5", "source_bound_behavioral_v6", "robust_source_v7"):
        payload = behavioral_payload(
            kind,
            original,
            candidate,
            test_files=test_files,
            production_files=production_files,
            base_production_files=base_production_files,
            base_test_files=base_test_files,
            issue_contract=issue_contract,
            verdict=verdict,
        )
        if protocol == "robust_source_v7" and kind == "repair":
            payload = lossless_repair_sources(payload, production_files or {})
        payload["output_schema"] = wire_schema(kind, profile, payload["candidate_evidence"])
        content = serialize(payload)
        return [
            {"role": "system", "content": policy},
            {"role": "user", "content": content},
        ]
    payload = {
        "repository": original["repo"],
        "base_commit": original["base_commit"],
        "original_issue": original["problem_statement"],
        "candidate_issue": candidate["problem_statement"],
        "production_patch": original["patch"],
        "candidate_test_patch": candidate["test_patch"],
        "original_test_patch": original["test_patch"],
        "output_schema": wire_schema(kind, protocol),
    }
    if test_files is not None:
        payload["current_post_patch_test_files"] = test_files
    if protocol != "quoted_thinking_v1":
        payload["original_reference_post_patch_files"] = production_files
        if kind == "judge" or protocol in ("source_contract_v3", "scoped_contract_v4"):
            payload["candidate_evidence"] = {
                key: {**source, "lines": [[i, text] for i, text in enumerate(source["lines"], 1)]}
                for key, source in evidence_catalog(candidate, test_files).items()
            }
            for key in ("candidate_issue", "candidate_test_patch", "current_post_patch_test_files"):
                payload.pop(key, None)
    if protocol in ("source_contract_v3", "scoped_contract_v4"):
        payload["original_issue_contract_before_patch_and_test_exposure"] = issue_contract
    if kind == "repair":
        payload["judge_verdict"] = verdict
    return [
        {"role": "system", "content": policy},
        {"role": "user", "content": serialize(payload)},
    ]


@lru_cache(maxsize=2)
def tokenizer_for(path: str) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path, local_files_only=True)


def request_body(
    config: CollectionConfig,
    request: list[dict[str, str]],
    kind: str,
    protocol: Protocol = "quoted_thinking_v1",
) -> dict[str, Any]:
    requested_profile = protocol
    if protocol in (
        "static_repair_v10",
        "bounded_repair_v11",
        "required_coverage_v12",
        "challenge_coverage_v13",
    ):
        protocol = "preserved_issue_v9"
    profile = (
        requested_profile
        if requested_profile
        in ("bounded_repair_v11", "required_coverage_v12", "challenge_coverage_v13")
        else protocol
    )
    if protocol in ("compact_repair_v8", "preserved_issue_v9"):
        protocol = "robust_source_v7"
    options = teacher_options(config, config.planner_reasoning_effort)
    schema = wire_schema(kind, profile)
    if protocol in (
        "source_bound_behavioral_v6",
        "robust_source_v7",
        "simple_review_v1",
        "practical_review_v1",
    ):
        payload = json.loads(request[1]["content"])
        catalog = payload.get("candidate_evidence")
        if protocol == "robust_source_v7" and kind in ("disclosure", "specification"):
            field = "candidate_issue" if kind == "disclosure" else "original_issue"
            catalog = {"issue": {"kind": "issue", "lines": payload[field]}}
        schema = wire_schema(
            kind,
            profile,
            catalog,
            len(payload.get("issue_only_observable_requirements", []))
            if kind == "test_coverage"
            else len(payload.get("original_issue_only_interpretation", {}).get("requirements", [])),
        )
        if payload["output_schema"] != schema:
            raise TechnicalFailure(
                "source_schema_mismatch",
                "Prompt and decoding schema must bind the same supplied sources",
            )
    return {
        "model": config.model,
        "messages": request,
        **({"top_p": 0.95} if protocol == "practical_review_v1" else {}),
        "temperature": 1.0
        if protocol == "practical_review_v1"
        else 0.6
        if protocol in ("source_bound_behavioral_v6", "robust_source_v7", "simple_review_v1")
        else 0.1,
        "max_tokens": config.planner_output_tokens,
        "stream": False,
        **options,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "task_curation_" + kind,
                "strict": True,
                "schema": schema,
            },
        },
    }


async def call(
    config: CollectionConfig,
    directory: Path,
    request: list[dict[str, str]],
    kind: str,
    *,
    protocol: Protocol = "quoted_thinking_v1",
    transport: httpx.AsyncBaseTransport | None = None,
    count_tokens: Any = None,
) -> str:
    directory.mkdir(parents=True, exist_ok=False)
    body = request_body(config, request, kind, protocol)
    count = (
        count_tokens(body)
        if count_tokens
        else teacher_request_tokens(config, tokenizer_for(str(config.teacher_tokenizer)), body)
    )
    effective_cap = completion_budget(
        count, config.planner_output_tokens, config.teacher_context_tokens, protocol
    )
    body["max_tokens"] = effective_cap
    save(directory / "request.json", body)
    save(
        directory / "context.json",
        {
            "estimated_prompt_tokens": count,
            "requested_output_tokens": config.planner_output_tokens,
            "effective_output_tokens": effective_cap,
            "context_tokens": config.teacher_context_tokens,
            "serialization_reserve": 1024,
            "protocol": protocol,
        },
    )
    capture = ProviderCapture(directory)
    client = (
        teacher_client(capture, config)
        if transport is None
        else httpx.AsyncClient(
            transport=transport,
            event_hooks={"request": [capture.request], "response": [capture.response]},
        )
    )
    if protocol != "quoted_thinking_v1":
        client.timeout = httpx.Timeout(3600)
    try:
        async with asyncio.timeout(1200 if protocol == "quoted_thinking_v1" else 3600), client:
            response = await client.post(config.endpoint + "/chat/completions", json=body)
            response.raise_for_status()
            payload = response.json()
    except httpx.HTTPStatusError as exc:
        raise TechnicalFailure(
            "provider_http_error",
            "Provider returned a non-success HTTP status",
            status_code=exc.response.status_code,
        ) from exc
    except (TimeoutError, httpx.TimeoutException) as exc:
        raise TechnicalFailure("request_timeout", "Provider request timed out") from exc
    except httpx.TransportError as exc:
        raise TechnicalFailure(
            "transport_error", "Provider transport failed", transport_type=type(exc).__name__
        ) from exc
    except json.JSONDecodeError as exc:
        raise TechnicalFailure(
            "invalid_provider_json",
            "Provider returned malformed JSON",
            line=exc.lineno,
            column=exc.colno,
        ) from exc
    finally:
        save(directory / "usage.json", capture.summary())
    try:
        text = completed_response(payload, capture.summary(), effective_cap)
    except TechnicalFailure as exc:
        save(directory / "technical-failure.json", failure_record(exc, kind))
        raise
    (directory / "answer.txt").write_text(text)
    return text

import asyncio
import hashlib
import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from gemma4_agent.trajectories.agent import context, instrument_tools
from gemma4_agent.trajectories.budgets import check_limits, gemma_messages
from gemma4_agent.trajectories.contracts import (
    CollectionConfig,
    append_json,
    json_digest,
    write_json,
)
from gemma4_agent.trajectories.natural import (
    NaturalSettings,
    check_observation_claims,
    check_pending_budget,
    check_trajectory_reasoning,
    natural_student_messages,
    normalize_response,
    public_prefix,
    public_tool_declarations,
)
from gemma4_agent.trajectories.process_graph import (
    ACTOR_FACTORY_LIMIT,
    MAX_WINDOWS,
    PRIVATE_FACTORY_LIMIT,
    WINDOW_ACTIONS,
    GraphCritique,
    ProcessGraph,
    WindowAssessment,
    assess_window,
    frontier,
    graph_actor_request,
    private_answer,
    private_graph_request,
    response_usage,
    select_window,
)
from gemma4_agent.trajectories.process_graph_evidence import graph_assessment_context
from gemma4_agent.trajectories.provider import ProviderCapture
from gemma4_agent.trajectories.sandbox import NativeSandbox
from gemma4_agent.trajectories.teaching_handoff_rollout import require_handoff_budgets
from gemma4_agent.trajectories.teaching_hints import ReferenceSolutionHint, require_hint_task


def check_graph_context(config: CollectionConfig, request: dict[str, Any], tokenizer: Any) -> None:
    """Count the complete actual GLM request on a copy; never shorten provider input."""
    messages = gemma_messages(request["messages"])
    encoded = tokenizer.apply_chat_template(
        messages,
        tools=request.get("tools"),
        tokenize=True,
        add_generation_prompt=True,
        reasoning_effort=request["chat_template_kwargs"]["reasoning_effort"],
    )
    if isinstance(encoded, Mapping):
        encoded = encoded["input_ids"]
    if len(encoded) + request["max_tokens"] > config.teacher_context_tokens:
        raise ValueError("Complete graph request exceeds actual teacher context")


def assessment_payload(
    graph: ProcessGraph, established: dict[str, int], messages: list[dict[str, Any]], start: int
) -> dict[str, Any]:
    return {
        "private_graph": graph.model_dump(),
        "previously_established": established,
        "new_messages_start": start,
        "public_messages": messages,
        **graph_assessment_context(messages, start),
    }


@dataclass
class GraphBranch:
    id: str
    container: str
    ctx: Any
    functions: dict[str, Any]
    messages: list[dict[str, Any]]
    origins: list[dict[str, Any]]
    record: dict[str, Any]
    directory: Path

    @property
    def seconds(self) -> float:
        return sum(row.get("tool_wall_s", 0.0) for row in self.origins)

    @property
    def used(self) -> int:
        return sum(row["completion_tokens"] for row in self.origins)


class GraphRollout:
    """Execute short real branches and retain an unchanged, causally replayed path."""

    def __init__(
        self,
        config: CollectionConfig,
        settings: NaturalSettings,
        sandbox: NativeSandbox,
        task: dict[str, Any],
        policy: str,
        policies: dict[str, str],
        hint: ReferenceSolutionHint,
        directory: Path,
        tokenizer: Any,
        teacher_tokenizer: Any,
    ) -> None:
        require_handoff_budgets(config)
        require_hint_task(hint, task)
        if (
            hashlib.sha256(hint.production_reference.encode()).hexdigest()
            != hint.reference_patch_sha256
        ):
            raise ValueError("Graph original reference bytes differ from their declared digest")
        if (
            settings.teaching_mode != "unassisted"
            or settings.minimum_trajectory_reasoning_tokens < 64
        ):
            raise ValueError(
                "Graph rollout needs reference-free actor settings and native thinking"
            )
        if set(policies) != {"graph", "critique", "assessment"}:
            raise ValueError("Graph rollout requires all original private stage policies")
        self.config, self.settings, self.sandbox = config, settings, sandbox
        self.task = {
            k: task[k] for k in ("instance_id", "repo", "base_commit", "problem_statement")
        }
        self.policy, self.policies, self.hint = policy, policies, hint
        self.directory, self.tokenizer, self.teacher_tokenizer = (
            directory,
            tokenizer,
            teacher_tokenizer,
        )
        self.capture = ProviderCapture(directory)
        self.branches: list[GraphBranch] = []
        self.next_branch_id = 0
        self.actor_used = self.private_used = 0
        self.graph: ProcessGraph | None = None
        self.manifest: dict[str, Any] = {
            "schema": "process_graph_realization_v2",
            "public_task": self.task,
            "public_policy": policy,
            "private_policies": policies,
            "private_reference": hint.model_dump(),
            "branches": [],
            "windows": [],
            "model_events": [],
            "accepted": False,
            "training_qualified": False,
            "no_sft_export": True,
            "no_later_promotion": True,
        }

    def save(self) -> None:
        write_json(self.directory / "private-process-graph.json", self.manifest)
        for branch in self.branches:
            write_json(branch.directory / "messages.json", branch.messages)

    async def call(
        self,
        client: Any,
        request: dict[str, Any],
        kind: str,
        branch: str | None = None,
        event_context: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], int, int]:
        check_graph_context(self.config, request, self.teacher_tokenizer)
        index = len(self.capture.requests)
        self.manifest["model_events"].append(
            {
                "request_index": index,
                "kind": kind,
                "branch": branch,
                "context": event_context,
            }
        )
        self.save()
        async with asyncio.timeout(1900 if kind == "actor" else 120):
            response = await client.post(
                self.config.endpoint.rstrip("/") + "/chat/completions", json=request
            )
        response.raise_for_status()
        if not self.capture.summary()["usage_complete"]:
            raise ValueError("Graph factory has an unknown or uncosted request; no retry")
        payload = response.json()
        # Count all known usage before checking finish/shape, including rejected responses.
        usage = payload.get("usage", {})
        used = usage.get("completion_tokens")
        if type(used) is not int or used < 0 or used > request["max_tokens"]:
            raise ValueError("Graph response usage exceeds its actual ceiling or is unknown")
        if kind == "actor":
            self.actor_used += used
        else:
            self.private_used += used
        if self.actor_used > ACTOR_FACTORY_LIMIT or self.private_used > PRIVATE_FACTORY_LIMIT:
            raise ValueError("Graph factory completion budget exceeded")
        response_usage(payload)
        return payload, index, used

    async def private(
        self,
        client: Any,
        stage: Literal["graph", "critique", "assessment"],
        payload: dict[str, Any],
        segment: str | None = None,
    ) -> dict[str, Any]:
        request = private_graph_request(
            self.config,
            self.policies[stage],
            stage,
            payload,
            PRIVATE_FACTORY_LIMIT - self.private_used,
        )
        response, index, _ = await self.call(
            client,
            request,
            stage,
            segment,
            {
                "payload_sha256": json_digest(payload),
            },
        )
        return {"response": response, "request_index": index}

    async def plan(self, client: Any) -> ProcessGraph:
        payload = {
            "public_task": self.task,
            "private_production_reference": self.hint.production_reference,
        }
        proposed = await self.private(client, "graph", payload)
        graph = private_answer(proposed["response"], ProcessGraph)
        self.manifest["graph"] = graph.model_dump()
        self.manifest["graph_request_index"] = proposed["request_index"]
        critique = await self.private(
            client, "critique", {**payload, "proposed_graph": graph.model_dump()}
        )
        verdict = private_answer(critique["response"], GraphCritique)
        self.manifest["critique_request_index"] = critique["request_index"]
        self.save()
        if not verdict.approved:
            raise ValueError("Private graph failed independent critique; no silent graph repair")
        self.graph = graph
        return graph

    def attach(
        self, container: str, parent: GraphBranch | None, window: int, mode: str
    ) -> GraphBranch:
        identifier = "branch-" + str(self.next_branch_id)
        self.next_branch_id += 1
        directory = self.directory / identifier
        directory.mkdir()
        execution = self.config.model_copy(
            update={
                "teacher_seconds": self.settings.attempt_seconds,
                "teacher_tool_calls": 60,
                "teacher_turns": 60,
                "teacher_command_seconds": 60,
            }
        )
        ctx = context(execution, self.sandbox, container, self.task, directory, teacher=True)
        functions = instrument_tools(
            ctx,
            directory,
            guarded_file_tools=True,
            guarded_source_edits=True,
            guarded_arguments=True,
        )
        tools = public_tool_declarations(functions)
        names = [tool.get("function", {}).get("name") for tool in tools]
        if (
            len(set(names)) != len(names)
            or set(names) != set(functions)
            or "submit_patch" not in names
        ):
            ctx.stop_agent_session()
            raise ValueError("Graph declarations differ from the actual original SDK executor")
        if "public_tools" in self.manifest and tools != self.manifest["public_tools"]:
            ctx.stop_agent_session()
            raise ValueError("Replay branch SDK declarations changed")
        self.manifest["public_tools"] = tools
        write_json(self.directory / "declared-tools.json", tools)
        messages = deepcopy(parent.messages) if parent else public_prefix(self.task, self.policy)
        origins = deepcopy(parent.origins) if parent else []
        record: dict[str, Any] = {
            "id": identifier + "-w" + str(window),
            "branch": identifier,
            "parent": parent.record["id"] if parent else None,
            "window": window,
            "mode": mode,
            "start": len(messages),
            "prefix_sha256": json_digest(messages),
            "inherited_origins": deepcopy(origins),
            "steps": [],
            "replay": [],
            "error": None,
        }
        branch = GraphBranch(
            identifier, container, ctx, functions, messages, origins, record, directory
        )
        self.branches.append(branch)
        self.manifest["branches"].append(record)
        self.save()
        return branch

    def continue_branch(self, branch: GraphBranch, window: int) -> None:
        previous = branch.record["id"]
        branch.record = {
            "id": branch.id + "-w" + str(window),
            "branch": branch.id,
            "parent": previous,
            "window": window,
            "mode": "goal",
            "start": len(branch.messages),
            "prefix_sha256": json_digest(branch.messages),
            "inherited_origins": deepcopy(branch.origins),
            "steps": [],
            "replay": [],
            "continued_live_context": True,
            "error": None,
        }
        self.manifest["branches"].append(branch.record)
        self.save()

    async def replay(self, branch: GraphBranch) -> None:
        """Re-execute every ancestor SDK call; an unequal actual result refuses this branch."""
        for message in branch.messages[2:]:
            if message["role"] != "assistant":
                continue
            call = message["tool_calls"][0]
            function = call["function"]
            if function["name"] == "submit_patch":
                raise ValueError("Cannot fork a terminal submitted prefix")
            result = await asyncio.to_thread(
                branch.functions[function["name"]], **json.loads(function["arguments"])
            )
            actual = json.dumps(result, ensure_ascii=False)
            expected = next(m for m in branch.messages if m.get("tool_call_id") == call["id"])
            branch.record["replay"].append(
                {
                    "tool_call_id": call["id"],
                    "matches": actual == expected["content"],
                    "actual_result_sha256": json_digest(result),
                }
            )
            self.save()
            if actual != expected["content"]:
                raise ValueError(
                    "Actual branch replay observation differs; no normalized/fabricated result"
                )

    def check_prefix(self, branch: GraphBranch) -> None:
        student, _ = natural_student_messages(branch.messages)
        measured = check_limits(
            self.tokenizer,
            student,
            self.manifest["public_tools"],
            self.config.student,
            branch.seconds,
        )
        if not measured["passed"]:
            raise ValueError(
                "Graph student prefix exceeds budget: " + "; ".join(measured["errors"])
            )

    async def grow(self, client: Any, branch: GraphBranch, goal: str | None) -> None:
        for step in range(WINDOW_ACTIONS):
            final = bool(branch.ctx.patch_submitted)
            if len(branch.origins) >= 60 or (not final and len(branch.origins) >= 59):
                raise ValueError("Graph selected turn/action ceiling exhausted before real final")
            self.check_prefix(branch)
            current_goal = goal if step == 0 and not final else None
            request = graph_actor_request(
                self.config,
                self.settings,
                branch.messages,
                self.manifest["public_tools"],
                goal=current_goal,
                final=final,
                selected_used=branch.used,
                factory_remaining=ACTOR_FACTORY_LIMIT - self.actor_used,
            )
            response, index, used = await self.call(
                client,
                request,
                "actor",
                branch.id,
                {
                    "segment": branch.record["id"],
                    "message_index": len(branch.messages),
                    "public_prefix_sha256": json_digest(branch.messages),
                    "goal": current_goal,
                },
            )
            message = normalize_response(
                response,
                set(branch.functions),
                final=final,
                minimum_reasoning=self.settings.minimum_reasoning_characters,
            )
            check_observation_claims(branch.messages, message)
            if self.settings.protect_documented_options:
                from gemma4_agent.trajectories.retention import check_table_retention

                check_table_retention(self.task["problem_statement"], message)
            check_pending_budget(
                self.tokenizer,
                branch.messages,
                message,
                self.manifest["public_tools"],
                self.config,
                branch.seconds,
            )
            origin: dict[str, Any] = {
                "branch": branch.id,
                "segment": branch.record["id"],
                "request_index": index,
                "completion_tokens": used,
                "goal": current_goal,
            }
            branch.messages.append(message)
            branch.origins.append(origin)
            branch.record["steps"].append(origin)
            self.save()
            if final:
                self.check_prefix(branch)
                return
            call = message["tool_calls"][0]
            if any(
                call["id"] == c["id"] for m in branch.messages[:-1] for c in m.get("tool_calls", [])
            ):
                raise ValueError("Graph actor reused an SDK call identifier")
            function = call["function"]
            result = await asyncio.to_thread(
                branch.functions[function["name"]], **json.loads(function["arguments"])
            )
            rows = list(
                map(json.loads, (branch.directory / "tools.jsonl").read_text().splitlines())
            )
            origin.update(tool_row_index=len(rows) - 1, tool_wall_s=rows[-1]["wall_s"])
            branch.messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "name": function["name"],
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )
            if function["name"] == "submit_patch" and not branch.ctx.patch_submitted:
                raise ValueError("Graph submit SDK call did not actually submit a patch")
            self.save()
            # A submit at the window boundary still requires an actual ordinary final.
            if branch.ctx.patch_submitted and step == WINDOW_ACTIONS - 1:
                await self.finish(client, branch)
                return

    async def finish(self, client: Any, branch: GraphBranch) -> None:
        """Complete a real submitted branch without a goal, new tools or forced content."""
        if not branch.ctx.patch_submitted:
            raise ValueError("Graph final answer has no actual terminal submit")
        await self.grow(client, branch, None)

    async def score(self, client: Any, branch: GraphBranch, established: dict[str, int]) -> None:
        if self.graph is None:
            raise ValueError("Graph score has no approved graph")
        payload = assessment_payload(
            self.graph, established, branch.messages, branch.record["start"]
        )
        branch.record["end"] = len(branch.messages)
        response = await self.private(client, "assessment", payload, branch.record["id"])
        parsed = private_answer(response["response"], WindowAssessment)
        measured = assess_window(
            self.graph, established, branch.messages, branch.record["start"], parsed
        )
        branch.record["assessment_request_index"] = response["request_index"]
        branch.record["assessment"] = measured
        branch.record["new_completion_tokens"] = sum(
            row["completion_tokens"] for row in branch.record["steps"]
        )
        if branch.ctx.patch_submitted and set(measured["established"]) != {
            node.id for node in self.graph.nodes
        }:
            raise ValueError("Terminal graph branch omitted required observed milestones")
        self.save()

    def stop(self, branch: GraphBranch) -> None:
        if branch.container not in self.sandbox.containers:
            return
        raw = self.sandbox.exec(
            branch.container, "git add -N . && git diff --binary _swegemma_baseline"
        )
        (branch.directory / "workspace.diff").write_text(raw.stdout)
        (branch.directory / "patch.diff").write_text(branch.ctx.submitted_patch or "")
        branch.record["workspace_available"] = raw.exit_code == 0
        branch.ctx.stop_agent_session()
        self.sandbox.stop(branch.container)

    def export_path(self, branch: GraphBranch) -> None:
        """Project only unchanged actual selected pairs; retain explicit per-row ancestry."""
        self.manifest["selected_branch"] = branch.id
        self.manifest["selected_origins"] = branch.origins
        write_json(self.directory / "messages.json", branch.messages)
        (self.directory / "patch.diff").write_text(branch.ctx.submitted_patch or "")
        target = self.directory / "tools.jsonl"
        target.write_text("")
        for row in branch.origins:
            if "tool_row_index" not in row:
                continue
            source = self.directory / row["branch"] / "tools.jsonl"
            actual = list(map(json.loads, source.read_text().splitlines()))[row["tool_row_index"]]
            append_json(target, actual)
        raw = self.sandbox.exec(
            branch.container, "git add -N . && git diff --binary _swegemma_baseline"
        )
        (self.directory / "workspace.diff").write_text(raw.stdout)
        from gemma4_agent.trajectories.tool_guards import check_workspace_writes

        if raw.exit_code:
            raise ValueError("Graph source workspace diff is unavailable")
        check_workspace_writes(raw.stdout)
        self.save()


async def process_graph_rollout(
    config: CollectionConfig,
    settings: NaturalSettings,
    sandbox: NativeSandbox,
    container: str,
    task: dict[str, Any],
    policy: str,
    policies: dict[str, str],
    directory: Path,
    tokenizer: Any,
    teacher_tokenizer: Any,
    *,
    teaching_hint: ReferenceSolutionHint,
    image: str,
    snapshot: Path,
    prepare_commands: list[list[str]],
) -> dict[str, Any]:
    """Real bounded two-branch windows, fresh native alternatives and exact causal replay."""
    directory.mkdir(parents=True, exist_ok=False)
    session = GraphRollout(
        config,
        settings,
        sandbox,
        task,
        policy,
        policies,
        teaching_hint,
        directory,
        tokenizer,
        teacher_tokenizer,
    )
    chosen = None
    error = None
    live: list[GraphBranch] = []
    established: dict[str, int] = {}
    stalled = 0
    try:
        async with asyncio.timeout(settings.attempt_seconds), session.capture.client() as client:
            graph = await session.plan(client)
            for window in range(MAX_WINDOWS):
                available = frontier(graph, established)
                goal = (
                    available[0].goal
                    if available
                    else "Review the observed fix and checks, then submit the production patch."
                )
                record: dict[str, Any] = {
                    "index": window,
                    "established_before": deepcopy(established),
                    "candidates": [],
                    "selected": None,
                }
                session.manifest["windows"].append(record)
                # Keep the live guided branch. A blind comparison branch is eligible
                # only after exact real replay. Nondeterminism rejects that branch,
                # retaining its actual results and factory cost, never faking a prefix.
                parent = chosen
                seed = session.attach(container, None, window, "goal") if parent is None else parent
                live = [seed]
                candidate_container = None
                try:
                    candidate_container = await asyncio.to_thread(
                        sandbox.start,
                        image,
                        snapshot,
                        task["base_commit"],
                        str(directory) + f"/window-{window}-alternative",
                    )
                    await asyncio.to_thread(sandbox.prepare, candidate_container, prepare_commands)
                    alternative = session.attach(candidate_container, parent, window, "blind")
                    live.append(alternative)
                    await session.replay(alternative)
                except Exception as exc:
                    record["fork_error"] = f"{type(exc).__name__}: {exc}"
                    if len(live) == 2:
                        alternative.record["error"] = record["fork_error"]
                        await asyncio.to_thread(session.stop, alternative)
                    elif candidate_container is not None:
                        await asyncio.to_thread(sandbox.stop, candidate_container)
                if parent is not None:
                    session.continue_branch(seed, window)
                for branch in live:
                    record["candidates"].append(branch.record["id"])
                    if branch.record["error"]:
                        continue
                    try:
                        await session.grow(client, branch, goal if branch is seed else None)
                        await session.score(client, branch, established)
                    except Exception as exc:
                        branch.record["error"] = f"{type(exc).__name__}: {exc}"
                    session.save()
                    if not session.capture.summary()["usage_complete"]:
                        raise ValueError("Unknown graph factory cost invalidates the whole attempt")
                selected = select_window([b.record for b in live], stalled)
                chosen = next(b for b in live if b.record["id"] == selected)
                record["selected"] = selected
                measured = chosen.record["assessment"]
                established = measured["established"]
                stalled = 0 if measured["progress"] else stalled + 1
                for branch in live:
                    if branch is not chosen:
                        await asyncio.to_thread(session.stop, branch)
                live = [chosen]
                session.save()
                if chosen.ctx.patch_submitted:
                    if not chosen.ctx.submitted_patch:
                        raise ValueError("Graph terminal source patch is empty")
                    check_trajectory_reasoning(tokenizer, chosen.messages, settings)
                    session.export_path(chosen)
                    break
            else:
                raise ValueError("Graph window ceiling reached without a complete real final")
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            if chosen is not None and not (directory / "messages.json").exists():
                session.export_path(chosen)
        except Exception as exc:
            error = error or f"{type(exc).__name__}: {exc}"
        for branch in session.branches:
            try:
                await asyncio.to_thread(session.stop, branch)
            except Exception as exc:
                error = error or f"Owned graph branch cleanup failed: {type(exc).__name__}: {exc}"
        session.save()
        summary = {
            "method": "process_graph_realization_v2",
            "submitted": bool(chosen and chosen.ctx.patch_submitted),
            "error": error,
            "provider": session.capture.summary(),
            "tool_wall_s": chosen.seconds if chosen else 0.0,
            "selected_completion_tokens": chosen.used if chosen else 0,
            "actor_factory_completion_tokens": session.actor_used,
            "private_factory_completion_tokens": session.private_used,
            "accepted": False,
            "training_qualified": False,
        }
        write_json(directory / "solve.json", summary)
    return summary

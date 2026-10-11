# Compacted trajectories Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Accept trajectories that pass through the scoring harness's context compaction, export them as one row per context segment plus one row per summary, and rerun the pilot ladder as pilot-v2.

**Architecture:** The trajectory loader learns to tell agent requests from summarization requests. The scripted replay model forwards summarization requests to the live Gemma server and checks synchronization against the most recently served messages instead of a count. Cost counts summaries as model time but not turns, acceptance drops the compaction rule, export splits accepted runs at summaries, and the CLI gains `ladder --redo` and `--instance-id` for the rerun.

**Tech Stack:** Python 3.13 (project venv) and 3.12 (`.venv-eval` on the server), httpx, pytest, the official swegemma/ADK harness, vLLM.

**Spec:** `src/gemma4_agent/traces/README.md`, sections Cost model, Replay, Acceptance, Export and storage, Status, resumption and failures, Testing, Pilot report and scale decision, Pilot v2: compaction.

## Global Constraints

- All code, comments, documents and commit messages are in English.
- Commits: `git -c user.name=msm1rnov -c user.email=nepovtorimaria@gmail.com commit`, message body ends with the paragraph `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Implementers never push.
- No new runtime dependencies. No module docstrings, no `from __future__ import annotations`.
- Code must run under Python 3.12 (`.venv-eval`) as well as 3.13.
- Shared checks before every commit: `uv --no-config run --locked pytest tests/traces -q`, `uv --no-config run --locked ruff check`, `uv --no-config run --locked ruff format --check`, `uv --no-config run --locked ty check` (only the pre-existing `openai` unresolved import is allowed).
- Pytest runs with `--import-mode=importlib`; use the fixtures in `tests/traces/conftest.py` (`audit`, `make_task`) and keep imports at the top of test files.
- Server work uses only GPUs 6 and 7 (ports 8600 and 8601). pilot-v1 tasks, gate results and rollouts are reused unchanged; no task in this plan reruns rollouts.
- The real compacted audit fixture is `tests/traces/data/compacted_audit/` (trimmed copy of pilot-v1 `aaugustin__websockets-543/u1`, public repository): 13 agent requests and 1 summarization request (request 12); usages per response, in order: `(3171,198) (3419,76) (3939,116) (4498,114) (6340,70) (7969,1093) (9242,1585) (11552,1258) (13979,52) (14065,269) (14544,58) (3983,612) (3171,18) (3226,131)`.

## Review Focus

- Two compactions in one run: segments and summary rows must alternate and the scripted model must stay synchronized after the second summary (tests in Tasks 3 and 5).
- A summarization request that the Gemma server fails to answer must end the replay as a recorded script error, not crash the job (test in Task 3).
- pilot-v1 status records have no `summaries` field and count the summary call as a turn; they must still load and native acceptance must count 13 turns, not 14 (tests in Tasks 2 and 4).
- A post-compaction request whose assistant messages are not the most recently served ones must be rejected, not answered (test in Task 3).
- A compaction right before the last agent request leaves a final segment with only the final reply; its row must start loss at that reply (test in Task 5).

---

### Task 1: Agent and summary exchanges in the trajectory loader

**Files:**
- Modify: `src/gemma4_agent/traces/trajectory.py`
- Modify: `src/gemma4_agent/traces/compress.py:318` (prune result)
- Use (committed with this plan): `tests/traces/data/compacted_audit/http_requests.jsonl`, `tests/traces/data/compacted_audit/http_responses.jsonl`
- Test: `tests/traces/test_trajectory.py`, `tests/traces/test_compress.py`

**Interfaces:**
- Produces: `AGENT_KIND = "agent"`, `SUMMARY_KIND = "summary"`, `Exchange(kind: str, request: dict, response: dict)`, `exchanges(directory: Path) -> list[Exchange]`; `agent_exchanges(directory)` keeps its signature `-> tuple[list[tuple[dict, dict]], bool]`; `Trajectory` gains `summaries: tuple[str, ...] = ()` as its last field.

- [ ] **Step 1: Write the failing tests**

Add to `tests/traces/test_trajectory.py` (top-level imports: `from gemma4_agent.traces.trajectory import AGENT_KIND, SUMMARY_KIND, exchanges, load_trajectory`):

```python
COMPACTED = Path(__file__).parent / "data" / "compacted_audit"


def test_exchanges_mark_summarization_requests() -> None:
    kinds = [item.kind for item in exchanges(COMPACTED)]
    assert kinds == [AGENT_KIND] * 11 + [SUMMARY_KIND] + [AGENT_KIND] * 2


def test_a_compacted_run_keeps_every_step_and_its_results() -> None:
    trajectory = load_trajectory(COMPACTED, "aaugustin__websockets-543", "u1")
    assert len(trajectory.steps) == 12
    assert trajectory.tool_names[-1] == "submit_patch"
    assert all(all(result for result in step.observations) for step in trajectory.steps)
    assert len(trajectory.usages) == 13
    assert trajectory.compacted
    assert len(trajectory.summaries) == 1
    assert trajectory.summaries[0].startswith("The conversation focuses on implementing support")


def test_summaries_are_read_from_synthetic_audits(
    tmp_path: Path, audit: Callable[[Path, list[dict[str, Any]]], None]
) -> None:
    call = {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
    audit(
        tmp_path,
        [
            {"request": {"messages": []}, "message": {"role": "assistant", "tool_calls": [call]}},
            {
                "request": {"messages": [{"role": "user", "content": "summarize"}]},
                "kind": "official_compaction",
                "message": {"role": "assistant", "content": "Short summary."},
            },
            {
                "request": {"messages": [{"role": "tool", "tool_call_id": "c1", "content": "x"}]},
                "message": {"role": "assistant", "content": "Done."},
            },
        ],
    )
    trajectory = load_trajectory(tmp_path, "t", "s")
    assert trajectory.summaries == ("Short summary.",)
    assert len(trajectory.usages) == 2
```

Add to `tests/traces/test_compress.py`:

```python
def test_prune_drops_recorded_summaries() -> None:
    step = Step("", "", (ToolCall("c1", "submit_patch", {}),), ('{"status": "ok"}',))
    trajectory = Trajectory("t", "s", (step,), "Done.", compacted=True, summaries=("old",))
    pruned = prune(trajectory)
    assert (pruned.compacted, pruned.summaries) == (False, ())
```

- [ ] **Step 2: Run the tests and see them fail**

Run: `uv --no-config run --locked pytest tests/traces/test_trajectory.py tests/traces/test_compress.py -q`
Expected: FAIL — `ImportError` for `AGENT_KIND`/`exchanges` and `TypeError` for the `summaries` argument.

- [ ] **Step 3: Implement**

In `src/gemma4_agent/traces/trajectory.py`, after `COMPACTION_KIND`:

```python
AGENT_KIND = "agent"
SUMMARY_KIND = "summary"
```

Add the field to `Trajectory` (after `compacted`):

```python
    summaries: tuple[str, ...] = ()
```

Add after `parse_arguments` and rewrite `agent_exchanges`:

```python
@dataclass(frozen=True)
class Exchange:
    kind: str
    request: dict[str, Any]
    response: dict[str, Any]


def exchanges(directory: Path) -> list[Exchange]:
    """Answered model requests in order: agent turns and harness summarization requests."""
    requests = read_jsonl(directory / "http_requests.jsonl")
    responses = {
        item["request_number"]: item for item in read_jsonl(directory / "http_responses.jsonl")
    }
    answered: list[Exchange] = []
    for number, record in enumerate(requests, start=1):
        response = responses.get(number)
        if response is None or not response.get("choices"):
            continue
        kind = SUMMARY_KIND if record.get("request_kind") == COMPACTION_KIND else AGENT_KIND
        answered.append(Exchange(kind, record["request"], response))
    return answered


def agent_exchanges(directory: Path) -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], bool]:
    """Pair agent requests with their responses and report whether compaction ran."""
    answered = exchanges(directory)
    pairs = [(item.request, item.response) for item in answered if item.kind == AGENT_KIND]
    return pairs, any(item.kind == SUMMARY_KIND for item in answered)
```

In `load_trajectory`, replace the first line and the return:

```python
    answered = exchanges(directory)
    pairs = [(item.request, item.response) for item in answered if item.kind == AGENT_KIND]
    summaries = tuple(
        message_text(item.response["choices"][0]["message"].get("content"))
        for item in answered
        if item.kind == SUMMARY_KIND
    )
```

```python
    return Trajectory(
        task_id,
        sample_id,
        tuple(steps),
        final_text,
        reasoning_key,
        tuple(usages),
        bool(summaries),
        summaries,
    )
```

In `src/gemma4_agent/traces/compress.py`, the prune return becomes:

```python
    return replace(trajectory, steps=tuple(steps), usages=(), compacted=False, summaries=())
```

- [ ] **Step 4: Run the tests** — `uv --no-config run --locked pytest tests/traces -q`. Expected: all pass.

- [ ] **Step 5: Shared checks and commit**

```bash
git add src/gemma4_agent/traces/trajectory.py src/gemma4_agent/traces/compress.py tests/traces/test_trajectory.py tests/traces/test_compress.py
git -c user.name=msm1rnov -c user.email=nepovtorimaria@gmail.com commit -m "Read summarization requests as separate exchanges" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 2: Summaries in the cost model

**Files:**
- Modify: `src/gemma4_agent/traces/cost.py`
- Modify: `src/gemma4_agent/traces/jobs.py` (`_rollout`), `src/gemma4_agent/traces/ladder.py` (`counted_cost`, `replay_level`)
- Test: `tests/traces/test_cost.py`, every test that calls `trace_cost(..., compacted=...)` (`grep -rn "compacted=" tests/traces`)

**Interfaces:**
- Consumes: `exchanges`, `SUMMARY_KIND`, `Trajectory.summaries` (Task 1).
- Produces: `TraceCost.summaries: int = 0` (last field); `trace_cost(usages, tool_calls, command_seconds, *, summaries: int = 0) -> TraceCost` (the `compacted` keyword is removed; `compacted` is derived as `summaries > 0`); `budget_violations` no longer returns `"compaction"`; `counted_cost(run, trajectory)` also sets `turns`, `summaries`, `compacted` from the trajectory.

- [ ] **Step 1: Write the failing tests** in `tests/traces/test_cost.py`:

```python
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from gemma4_agent.traces.cost import TraceCost, budget_violations, trace_cost

COMPACTED = Path(__file__).parent / "data" / "compacted_audit"


def test_summarization_requests_add_time_but_not_turns() -> None:
    usages = [(3000, 100), (14544, 58), (3983, 612), (3171, 18)]
    plain = trace_cost(usages, 3, 2.0)
    compacted = trace_cost(usages, 3, 2.0, summaries=1)
    assert compacted.l4_seconds == plain.l4_seconds
    assert (compacted.turns, compacted.summaries, compacted.compacted) == (3, 1, True)
    assert (plain.turns, plain.summaries, plain.compacted) == (4, 0, False)


def test_compaction_is_not_a_budget_violation() -> None:
    assert budget_violations(trace_cost([(3000, 100), (3983, 612)], 1, 1.0, summaries=1)) == []


def test_more_summaries_than_model_calls_is_rejected() -> None:
    with pytest.raises(ValueError, match="summarization"):
        trace_cost([(10, 1)], 0, 0.0, summaries=2)


def test_a_cost_recorded_before_summaries_existed_still_loads() -> None:
    record = asdict(trace_cost([(10, 1)], 0, 0.0))
    del record["summaries"]
    assert TraceCost(**record).summaries == 0


def test_the_real_compacted_run_costs_what_the_harness_clock_measured() -> None:
    responses = [
        json.loads(line) for line in (COMPACTED / "http_responses.jsonl").read_text().splitlines()
    ]
    usages = [(r["usage"]["prompt_tokens"], r["usage"]["completion_tokens"]) for r in responses]
    cost = trace_cost(usages, 11, 3.2126568779349327, summaries=1)
    assert cost.model_l4_seconds == pytest.approx(183.96496)
    assert cost.l4_seconds == pytest.approx(187.17761687793495)
    assert (cost.turns, cost.summaries, cost.peak_prompt_tokens) == (13, 1, 14544)
```

Remove or rewrite any existing test in `test_cost.py` that expects `"compaction"` from `budget_violations`.

- [ ] **Step 2: Run** `uv --no-config run --locked pytest tests/traces/test_cost.py -q` — Expected: FAIL (`summaries` keyword unknown).

- [ ] **Step 3: Implement** in `src/gemma4_agent/traces/cost.py`:

```python
@dataclass(frozen=True)
class TraceCost:
    l4_seconds: float
    model_l4_seconds: float
    command_seconds: float
    tool_calls: int
    turns: int
    peak_prompt_tokens: int
    output_tokens: int
    compacted: bool
    summaries: int = 0
```

```python
def trace_cost(
    usages: list[tuple[int, int]],
    tool_calls: int,
    command_seconds: float,
    *,
    summaries: int = 0,
) -> TraceCost:
    """Apply the team's sequential TP4 L4 fit to (prompt, completion) token pairs.

    `usages` lists every model call in order, summarization requests included: they add
    L4 time but are not agent turns.
    """
    if command_seconds < 0:
        raise ValueError("Negative command time")
    if not 0 <= summaries <= len(usages):
        raise ValueError("More summarization requests than model calls")
    clock = L4Clock()
    for prompt, output in usages:
        clock.record(prompt, output, 0.0)
    return TraceCost(
        l4_seconds=clock.model_l4_s + command_seconds,
        model_l4_seconds=clock.model_l4_s,
        command_seconds=command_seconds,
        tool_calls=tool_calls,
        turns=len(usages) - summaries,
        peak_prompt_tokens=max((prompt for prompt, _ in usages), default=0),
        output_tokens=sum(output for _, output in usages),
        compacted=summaries > 0,
        summaries=summaries,
    )


def budget_violations(cost: TraceCost, limits: BudgetLimits = DEFAULT_LIMITS) -> list[str]:
    checks = {
        "l4_seconds": cost.l4_seconds > limits.l4_seconds,
        "tool_calls": cost.tool_calls > limits.tool_calls,
        "turns": cost.turns > limits.turns,
        "context": cost.peak_prompt_tokens + limits.max_output_tokens > limits.context_tokens,
    }
    return [name for name, violated in checks.items() if violated]
```

In `src/gemma4_agent/traces/jobs.py::_rollout`, replace the `agent_exchanges` line and the cost call (import `SUMMARY_KIND, exchanges` from `trajectory`; drop the unused `agent_exchanges` import):

```python
    summaries = sum(item.kind == SUMMARY_KIND for item in exchanges(job.directory / "audit"))
    cost = trace_cost(
        list(result.usages), result.tool_calls, result.command_seconds, summaries=summaries
    )
```

In `src/gemma4_agent/traces/ladder.py`:

```python
def counted_cost(run: dict[str, Any], trajectory: Trajectory) -> TraceCost:
    """The run's cost with calls, turns and summaries counted from its audit.

    The harness tool counter saturates at the budget, and pilot-v1 records counted the
    summarization request as a turn.
    """
    return replace(
        TraceCost(**run["cost"]),
        tool_calls=counted_tool_calls(trajectory.tool_names),
        turns=len(trajectory.usages),
        summaries=len(trajectory.summaries),
        compacted=bool(trajectory.summaries),
    )
```

and in `replay_level` the cost call becomes:

```python
    cost = trace_cost(
        list(result.usages),
        counted_tool_calls(replayed.tool_names),
        result.command_seconds,
        summaries=len(replayed.summaries),
    )
```

Update every test that passed `compacted=` to `trace_cost` (drop the keyword or pass `summaries=`).

- [ ] **Step 4: Run** `uv --no-config run --locked pytest tests/traces -q` — Expected: all pass.

- [ ] **Step 5: Shared checks and commit**

```bash
git add src/gemma4_agent/traces/cost.py src/gemma4_agent/traces/jobs.py src/gemma4_agent/traces/ladder.py tests/traces
git -c user.name=msm1rnov -c user.email=nepovtorimaria@gmail.com commit -m "Count summarization requests as model time, not turns" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 3: The scripted model forwards summaries and follows compaction

**Files:**
- Modify: `src/gemma4_agent/traces/scripted_model.py`, `src/gemma4_agent/traces/replay.py` (`replay`)
- Test: `tests/traces/test_scripted_model.py`

**Interfaces:**
- Consumes: `load_trajectory`, `message_text` (trajectory), `scripted_messages` (replay).
- Produces: `Summarizer = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]`; `ScriptedModel(messages, count_prompt, count_completion, compaction_prefix, summarize: Summarizer | None = None)` with counters `served` and `summaries`; `same_message(seen: dict, sent: dict) -> bool`; `vllm_summarizer(port: int) -> Summarizer`.

- [ ] **Step 1: Write the failing tests** in `tests/traces/test_scripted_model.py` (reuse the file's existing helpers for building requests and counters if present; otherwise use these):

```python
import asyncio
import json
from pathlib import Path
from typing import Any

import httpx

from gemma4_agent.traces.replay import scripted_messages
from gemma4_agent.traces.scripted_model import ScriptedModel, same_message
from gemma4_agent.traces.trajectory import load_trajectory

PREFIX = "The following is a conversation history"
COMPACTED = Path(__file__).parent / "data" / "compacted_audit"


async def one(_: dict[str, Any]) -> int:
    return 1


def call(identifier: str) -> dict[str, Any]:
    return {
        "id": identifier,
        "type": "function",
        "function": {"name": "read_file", "arguments": "{}"},
    }


def served(identifier: str) -> dict[str, Any]:
    return {"role": "assistant", "content": None, "tool_calls": [call(identifier)]}


def post(model: ScriptedModel, messages: list[dict[str, Any]]) -> httpx.Response:
    request = httpx.Request(
        "POST",
        "http://127.0.0.1:8600/v1/chat/completions",
        json={"model": "m", "messages": messages},
    )
    return asyncio.run(model.handle(request))


def summary_request() -> list[dict[str, Any]]:
    return [{"role": "user", "content": PREFIX + " ..."}]


def summarizer(body: dict[str, Any]):
    async def summarize(_: dict[str, Any]) -> dict[str, Any]:
        return body

    return summarize


SUMMARY_BODY = {
    "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "S"}, "finish_reason": "stop"}
    ],
    "usage": {"prompt_tokens": 50, "completion_tokens": 5, "total_tokens": 55},
}


def model_with(messages: list[dict[str, Any]], **kwargs: Any) -> ScriptedModel:
    return ScriptedModel(messages, one, one, PREFIX, **kwargs)


def test_summarization_requests_go_to_the_live_model() -> None:
    model = model_with([served("a"), served("b")], summarize=summarizer(SUMMARY_BODY))
    response = post(model, summary_request())
    assert response.status_code == 200
    assert response.json() == SUMMARY_BODY
    assert (model.served, model.summaries, model.errors) == (0, 1, [])


def test_after_a_summary_only_the_latest_served_messages_may_remain() -> None:
    model = model_with([served("a"), served("b"), served("c")], summarize=summarizer(SUMMARY_BODY))
    post(model, [{"role": "user", "content": "task"}])
    post(model, [{"role": "user", "content": "task"}, served("a")])
    post(model, summary_request())
    response = post(model, [{"role": "user", "content": "S"}, served("b")])
    assert response.status_code == 200
    assert model.served == 3


def test_retained_messages_that_are_not_the_latest_are_rejected() -> None:
    model = model_with([served("a"), served("b"), served("c")], summarize=summarizer(SUMMARY_BODY))
    post(model, [{"role": "user", "content": "task"}])
    post(model, [{"role": "user", "content": "task"}, served("a")])
    post(model, summary_request())
    response = post(model, [{"role": "user", "content": "S"}, served("a")])
    assert response.status_code == 400
    assert "most recently served" in model.errors[-1]


def test_missing_messages_without_a_summary_are_rejected() -> None:
    model = model_with([served("a"), served("b")])
    post(model, [{"role": "user", "content": "task"}])
    response = post(model, [{"role": "user", "content": "task"}])
    assert response.status_code == 400


def test_a_failed_summary_is_recorded_not_raised() -> None:
    async def broken(_: dict[str, Any]) -> dict[str, Any]:
        raise httpx.ConnectError("refused")

    model = model_with([served("a")], summarize=broken)
    response = post(model, summary_request())
    assert response.status_code == 400
    assert model.errors[-1].startswith("summary failed")


def test_two_compactions_keep_the_replay_synchronized() -> None:
    model = model_with(
        [served("a"), served("b"), served("c"), served("d")], summarize=summarizer(SUMMARY_BODY)
    )
    post(model, [{"role": "user", "content": "task"}])
    post(model, [{"role": "user", "content": "task"}, served("a")])
    post(model, summary_request())
    post(model, [{"role": "user", "content": "S"}, served("b")])
    post(model, summary_request())
    response = post(model, [{"role": "user", "content": "S2"}, served("c")])
    assert response.status_code == 200
    assert (model.served, model.summaries, model.errors) == (4, 2, [])


def test_text_only_messages_match_by_content() -> None:
    assert same_message(
        {"role": "assistant", "content": "x"}, {"role": "assistant", "content": "x"}
    )
    assert not same_message(
        {"role": "assistant", "content": "x"}, {"role": "assistant", "content": "y"}
    )


def test_the_real_compacted_run_replays_in_sync() -> None:
    trajectory = load_trajectory(COMPACTED, "aaugustin__websockets-543", "u1")
    model = model_with(scripted_messages(trajectory), summarize=summarizer(SUMMARY_BODY))
    requests = [
        json.loads(line) for line in (COMPACTED / "http_requests.jsonl").read_text().splitlines()
    ]
    for record in requests:
        assert post(model, record["request"]["messages"]).status_code == 200, model.errors
    assert (model.served, model.summaries, model.errors) == (13, 1, [])
```

The fixture's summarization request (request 12) starts with the ADK prompt "The following is a conversation history between a user and an AI agent.", so `PREFIX` matches it unchanged.

- [ ] **Step 2: Run** `uv --no-config run --locked pytest tests/traces/test_scripted_model.py -q` — Expected: FAIL (`summarize` keyword, `same_message` missing).

- [ ] **Step 3: Implement** in `src/gemma4_agent/traces/scripted_model.py` (import `message_text` from `trajectory`):

```python
Counter = Callable[[dict[str, Any]], Awaitable[int]]
Summarizer = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


def same_message(seen: dict[str, Any], sent: dict[str, Any]) -> bool:
    """Match a history message to a served one by tool-call ids, or by text without calls."""
    sent_ids = [call.get("id") for call in sent.get("tool_calls") or []]
    if sent_ids:
        return [call.get("id") for call in seen.get("tool_calls") or []] == sent_ids
    return message_text(seen.get("content")) == message_text(sent.get("content"))


@dataclass
class ScriptedModel:
    """Answer harness requests with prepared assistant messages, in order."""

    messages: list[dict[str, Any]]
    count_prompt: Counter
    count_completion: Counter
    compaction_prefix: str
    summarize: Summarizer | None = None
    served: int = 0
    summaries: int = 0
    errors: list[str] = field(default_factory=list)

    async def handle(self, request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        history = payload.get("messages", [])
        if any(
            isinstance(item.get("content"), str)
            and item["content"].startswith(self.compaction_prefix)
            for item in history
        ):
            return await self._summary(payload)
        assistant = [item for item in history if item.get("role") == "assistant"]
        if not self._in_sync(assistant):
            return self._reject(
                f"history does not end with the {len(assistant)} most recently served "
                f"of {self.served} messages"
            )
        if self.served >= len(self.messages):
            return self._reject("script exhausted")
        message = self.messages[self.served]
        prompt = await self.count_prompt(payload)
        completion = await self.count_completion(message)
        self.served += 1
        return httpx.Response(
            200,
            json={
                "id": f"scripted-{self.served}",
                "object": "chat.completion",
                "created": 0,
                "model": payload.get("model", ""),
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": "tool_calls" if message.get("tool_calls") else "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt,
                    "completion_tokens": completion,
                    "total_tokens": prompt + completion,
                },
            },
        )

    async def _summary(self, payload: dict[str, Any]) -> httpx.Response:
        """Summaries are not scripted: the live model writes them for the replayed history."""
        if self.summarize is None:
            return self._reject("compaction request")
        try:
            body = await self.summarize(payload)
        except httpx.HTTPError as error:
            return self._reject(f"summary failed: {error!r}")
        self.summaries += 1
        return httpx.Response(200, json=body)

    def _in_sync(self, assistant: list[dict[str, Any]]) -> bool:
        """Before compaction every served message is present; after it, the latest ones."""
        count = len(assistant)
        if count > self.served or (count < self.served and self.summaries == 0):
            return False
        expected = self.messages[self.served - count : self.served]
        return all(same_message(seen, sent) for seen, sent in zip(assistant, expected, strict=True))
```

Keep `_reject`, `complete`, `transport`, `completion_text` and `vllm_counters` as they are, and add:

```python
def vllm_summarizer(port: int) -> Summarizer:
    """Send a harness summarization request unchanged to the running Gemma server."""
    url = f"http://127.0.0.1:{port}/v1/chat/completions"

    async def summarize(payload: dict[str, Any]) -> dict[str, Any]:
        async with httpx.AsyncClient(trust_env=False, timeout=600) as client:
            response = await client.post(url, json=payload)
            response.raise_for_status()
            return response.json()

    return summarize
```

In `src/gemma4_agent/traces/replay.py::replay`:

```python
    model = ScriptedModel(
        scripted_messages(trajectory),
        count_prompt,
        count_completion,
        compaction_prefix(),
        summarize=vllm_summarizer(port),
    )
```

(import `vllm_summarizer` next to `ScriptedModel`).

- [ ] **Step 4: Run** `uv --no-config run --locked pytest tests/traces -q` — Expected: all pass. Existing tests that expected a rejection for a smaller assistant count still pass (no summary was served).

- [ ] **Step 5: Shared checks and commit**

```bash
git add src/gemma4_agent/traces/scripted_model.py src/gemma4_agent/traces/replay.py tests/traces/test_scripted_model.py
git -c user.name=msm1rnov -c user.email=nepovtorimaria@gmail.com commit -m "Let the live model summarize during scripted replay" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 4: Acceptance of compacted runs

**Files:**
- Modify: `src/gemma4_agent/traces/compress.py` (`mentions_hidden_tests`), `src/gemma4_agent/traces/ladder.py` (`replay_level`)
- Test: `tests/traces/test_compress.py`, `tests/traces/test_ladder.py`

**Interfaces:**
- Consumes: `Trajectory.summaries` (Task 1), `counted_cost`, `trace_cost(summaries=)` (Task 2).
- Produces: hidden-test checks cover summaries; `replay_level` judges the variant together with the replay's summaries.

- [ ] **Step 1: Write the failing tests**

`tests/traces/test_compress.py`:

```python
def test_a_summary_that_names_a_hidden_test_is_flagged() -> None:
    step = Step("look", "", (ToolCall("c1", "read_file", {"filepath": "a.py"}),), ("{}",))
    clean = Trajectory("t", "s", (step,), "Done.")
    leaking = replace(clean, summaries=("Next run test_flags_none to confirm.",))
    assert not mentions_hidden_tests(clean, TEST_PATCH)
    assert mentions_hidden_tests(leaking, TEST_PATCH)
```

(`TEST_PATCH` is importable from `tests.traces.conftest`; it adds `test_flags_none`.)

`tests/traces/test_ladder.py`:

```python
COMPACTED = Path(__file__).parent / "data" / "compacted_audit"


def pilot_v1_record() -> dict[str, Any]:
    """A pilot-v1 rollout status: the summary call counted as a turn, no summaries field."""
    cost = asdict(trace_cost([(3171, 198)] * 14, 11, 3.2))
    cost.update(turns=14, compacted=True)
    del cost["summaries"]
    phase1 = {"clock_complete": True, "http_errors": [], "error": None}
    return {"resolved": True, "cost": cost, "phase1": phase1}


def test_a_compacted_bounded_run_is_accepted_natively(make_task: Callable[..., TaskRecord]) -> None:
    assert native_reasons(make_task(), pilot_v1_record(), COMPACTED) == []


def test_native_cost_counts_turns_and_summaries_from_the_audit() -> None:
    trajectory = load_trajectory(COMPACTED, "aaugustin__websockets-543", "bounded")
    cost = counted_cost(pilot_v1_record(), trajectory)
    assert (cost.turns, cost.summaries, cost.compacted, cost.tool_calls) == (13, 1, True, 11)


def test_replay_level_judges_the_summaries_written_during_replay(
    tmp_path: Path,
    audit: Callable[[Path, list[dict[str, Any]]], None],
    make_task: Callable[..., TaskRecord],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call = {"id": "c1", "type": "function", "function": {"name": "submit_patch", "arguments": "{}"}}
    variant = Trajectory(
        "t",
        "s",
        (Step("", "", (ToolCall("c1", "submit_patch", {}),), ('{"status": "ok"}',)),),
        "Done.",
    )

    async def fake_replay(
        task: TaskRecord, trajectory: Trajectory, submission: Path, output: Path, port: int
    ):
        audit(
            output,
            [
                {
                    "request": {"messages": []},
                    "message": {"role": "assistant", "tool_calls": [call]},
                },
                {
                    "request": {"messages": [{"role": "user", "content": "summarize"}]},
                    "kind": "official_compaction",
                    "message": {"role": "assistant", "content": "Then run test_flags_none."},
                },
                {
                    "request": {
                        "messages": [
                            {"role": "tool", "tool_call_id": "c1", "content": '{"status": "ok"}'}
                        ]
                    },
                    "message": {"role": "assistant", "content": "Done."},
                },
            ],
        )
        result = Phase1Result(
            "diff", None, 0, 3, 10.0, 9.0, True, ((100, 10), (50, 5), (120, 3)), ()
        )
        return result, SimpleNamespace(complete=True, errors=[])

    monkeypatch.setattr(ladder, "replay", fake_replay)
    monkeypatch.setattr(ladder, "verify_patch", lambda *_: SimpleNamespace(resolved=True))
    verdict, cost, attempt = replay_level(make_task(), "L0", variant, tmp_path, tmp_path, 0)
    assert "hidden_test_mention" in verdict.reasons
    assert (cost.turns, cost.summaries) == (2, 1)
```

(Top-level imports needed: `asdict`, `SimpleNamespace`, `Phase1Result` from `gemma4_agent.traces.harness`, `trace_cost`, `counted_cost`, `native_reasons`, `replay_level`, `load_trajectory`, `Step`, `ToolCall`, `Trajectory`, and the `ladder` module. If `make_task()`'s default `test_patch` adds a test whose name the fixture's thoughts mention, pass `test_patch=""` to `make_task` in the native test.)

- [ ] **Step 2: Run** `uv --no-config run --locked pytest tests/traces/test_compress.py tests/traces/test_ladder.py -q` — Expected: FAIL (summary not checked; replay_level ignores replay summaries).

- [ ] **Step 3: Implement**

`src/gemma4_agent/traces/compress.py::mentions_hidden_tests`:

```python
def mentions_hidden_tests(trajectory: Trajectory, test_patch: str) -> bool:
    text = " ".join(
        [
            *(f"{step.reasoning} {step.content}" for step in trajectory.steps),
            trajectory.final_text,
            *trajectory.summaries,
        ]
    )
    return any(
        re.search(rf"(?<!\w){re.escape(marker)}(?!\w)", text)
        for marker in hidden_test_markers(test_patch)
    )
```

`src/gemma4_agent/traces/ladder.py::replay_level`: after `replayed = load_trajectory(...)` and the cost (Task 2), judge the variant with the replay's summaries:

```python
    judged = replace(variant, summaries=replayed.summaries)
    verdict = acceptance(
        replay_complete=model.complete and result.error is None,
        resolved=verification.resolved,
        cost=cost,
        trajectory=judged,
        test_patch=task.test_patch,
        usage_complete=result.clock_complete,
        http_errors=result.http_errors,
        action_reasons=tuple(action_failures(variant, replayed)),
    )
```

- [ ] **Step 4: Run** `uv --no-config run --locked pytest tests/traces -q` — Expected: all pass.

- [ ] **Step 5: Shared checks and commit**

```bash
git add src/gemma4_agent/traces/compress.py src/gemma4_agent/traces/ladder.py tests/traces/test_compress.py tests/traces/test_ladder.py
git -c user.name=msm1rnov -c user.email=nepovtorimaria@gmail.com commit -m "Accept compacted runs and check their summaries for hidden tests" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 5: Export rows per context segment

**Files:**
- Modify: `src/gemma4_agent/traces/export.py`, `src/gemma4_agent/traces/cli.py` (`command_export`)
- Test: `tests/traces/test_export.py`, `tests/traces/test_cli.py` (export test)

**Interfaces:**
- Consumes: `exchanges`, `AGENT_KIND`, `Exchange` (Task 1), `TraceCost.summaries` (Task 2).
- Produces: `EXPORT_FIELDS` in the spec's order; `conversation_rows(audit: Path) -> list[dict[str, Any]]` with keys `row_kind`, `segment`, `loss_from`, `messages`, `tools`. `final_conversation` is removed.

- [ ] **Step 1: Write the failing tests** in `tests/traces/test_export.py` (replace the `final_conversation` tests):

```python
COMPACTED = Path(__file__).parent / "data" / "compacted_audit"
ALLOWED_ASSISTANT_KEYS = {"role", "content", "tool_calls", "reasoning_content"}


def test_a_compacted_run_splits_into_segments_and_a_summary() -> None:
    rows = conversation_rows(COMPACTED)
    assert [(r["row_kind"], r["segment"], r["loss_from"], len(r["messages"])) for r in rows] == [
        ("agent", 0, 2, 23),
        ("summary", 0, 1, 2),
        ("agent", 1, 8, 11),
    ]
    assert rows[1]["tools"] == [] and rows[0]["tools"] and rows[2]["tools"]
    assert rows[1]["messages"][1]["content"].startswith("The conversation focuses")
    for row in rows:
        assert row["messages"][row["loss_from"]]["role"] == "assistant"
        for message in row["messages"]:
            if message["role"] == "assistant":
                assert set(message) <= ALLOWED_ASSISTANT_KEYS


def test_a_run_without_compaction_gives_one_agent_row(
    tmp_path: Path, audit: Callable[[Path, list[dict[str, Any]]], None]
) -> None:
    tools = [{"type": "function", "function": {"name": "read_file"}}]
    last = {
        "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "task"}],
        "tools": tools,
    }
    audit(
        tmp_path,
        [
            {"request": {"messages": []}, "message": {"role": "assistant", "content": "a"}},
            {
                "request": last,
                "message": {"role": "assistant", "content": "Done.", "refusal": None},
            },
        ],
    )
    [row] = conversation_rows(tmp_path)
    assert (row["row_kind"], row["segment"], row["loss_from"], row["tools"]) == (
        "agent",
        0,
        2,
        tools,
    )
    assert row["messages"][-1] == {"role": "assistant", "content": "Done."}


def test_two_compactions_alternate_segments_and_summaries(
    tmp_path: Path, audit: Callable[[Path, list[dict[str, Any]]], None]
) -> None:
    def agent(history: list[dict[str, Any]], text: str) -> dict[str, Any]:
        return {"request": {"messages": history}, "message": {"role": "assistant", "content": text}}

    def summary(text: str) -> dict[str, Any]:
        return {
            "request": {"messages": [{"role": "user", "content": "summarize"}]},
            "kind": "official_compaction",
            "message": {"role": "assistant", "content": text},
        }

    user = {"role": "user", "content": "task"}
    audit(
        tmp_path,
        [
            agent([user], "a"),
            summary("S1"),
            agent([user, {"role": "assistant", "content": "a"}], "b"),
            summary("S2"),
            agent([user, {"role": "assistant", "content": "b"}], "c"),
        ],
    )
    rows = conversation_rows(tmp_path)
    assert [(r["row_kind"], r["segment"], r["loss_from"]) for r in rows] == [
        ("agent", 0, 1),
        ("summary", 0, 1),
        ("agent", 1, 2),
        ("summary", 1, 1),
        ("agent", 2, 2),
    ]


def test_a_final_segment_with_only_the_final_reply_starts_loss_at_it(
    tmp_path: Path, audit: Callable[[Path, list[dict[str, Any]]], None]
) -> None:
    user = {"role": "user", "content": "task"}
    retained = {"role": "assistant", "content": "a"}
    audit(
        tmp_path,
        [
            {"request": {"messages": [user]}, "message": retained},
            {
                "request": {"messages": [{"role": "user", "content": "summarize"}]},
                "kind": "official_compaction",
                "message": {"role": "assistant", "content": "S"},
            },
            {
                "request": {"messages": [user, retained]},
                "message": {"role": "assistant", "content": "Done."},
            },
        ],
    )
    final = conversation_rows(tmp_path)[-1]
    assert final["loss_from"] == len(final["messages"]) - 1
```

Keep `test_export_row_enforces_the_schema` and `test_package_digest_tracks_names_and_bytes`. Update the CLI export test in `tests/traces/test_cli.py` to assert the new fields (`row_kind == "agent"`, `segment == 0`, `loss_from`, `summaries`) for its accepted task.

- [ ] **Step 2: Run** `uv --no-config run --locked pytest tests/traces/test_export.py tests/traces/test_cli.py -q` — Expected: FAIL (`conversation_rows` missing).

- [ ] **Step 3: Implement** in `src/gemma4_agent/traces/export.py` (imports: `AGENT_KIND, Exchange, exchanges` from `trajectory`; drop `agent_exchanges`):

```python
EXPORT_FIELDS = (
    "task_id",
    "source_dataset",
    "dataset_revision",
    "image_digest",
    "package_sha256",
    "teacher",
    "sample_id",
    "compression_level",
    "row_kind",
    "segment",
    "loss_from",
    "messages",
    "tools",
    "l4_seconds_before",
    "l4_seconds_after",
    "tool_calls",
    "turns",
    "summaries",
    "peak_prompt_tokens",
)
```

Replace `final_conversation` with:

```python
def _row(
    kind: str, segment: int, loss_from: int, messages: list[dict[str, Any]], tools: list[Any]
) -> dict[str, Any]:
    return {
        "row_kind": kind,
        "segment": segment,
        "loss_from": loss_from,
        "messages": [uniform_message(message) for message in messages],
        "tools": tools,
    }


def _agent_row(segment: int, first: dict[str, Any], last: Exchange) -> dict[str, Any]:
    """The segment's last request plus its reply; loss starts at the first message it generated."""
    messages = [*last.request["messages"], last.response["choices"][0]["message"]]
    retained = sum(item.get("role") == "assistant" for item in first["messages"])
    generated = [index for index, item in enumerate(messages) if item.get("role") == "assistant"]
    return _row(
        "agent", segment, generated[retained], messages, list(last.request.get("tools") or [])
    )


def conversation_rows(audit: Path) -> list[dict[str, Any]]:
    """One row per context segment and per summarization request of an accepted run."""
    rows: list[dict[str, Any]] = []
    segment = 0
    first: dict[str, Any] | None = None
    last: Exchange | None = None
    for item in exchanges(audit):
        if item.kind == AGENT_KIND:
            first = first if first is not None else item.request
            last = item
            continue
        if first is not None and last is not None:
            rows.append(_agent_row(segment, first, last))
        messages = [*item.request["messages"], item.response["choices"][0]["message"]]
        rows.append(_row("summary", segment, len(item.request["messages"]), messages, []))
        segment += 1
        first = last = None
    if first is not None and last is not None:
        rows.append(_agent_row(segment, first, last))
    if not any(row["row_kind"] == "agent" for row in rows):
        raise ValueError(f"No answered agent request in {audit}")
    return rows
```

In `src/gemma4_agent/traces/cli.py::command_export`, replace the per-task block (import `conversation_rows` instead of `final_conversation`):

```python
    rows = []
    trajectories = 0
    for task_id in read_tasks(args.campaign / "tasks.jsonl"):
        status = _status(args.campaign, "ladder", task_id)
        if not status or status.get("status") != "accepted":
            continue
        trajectories += 1
        before, after = TraceCost(**status["cost_before"]), TraceCost(**status["cost_after"])
        for part in conversation_rows(Path(status["audit"])):
            rows.append(
                export_row(
                    task_id=task_id,
                    source_dataset=SOURCE_DATASET,
                    dataset_revision=source["revision"],
                    image_digest=images[task_id],
                    package_sha256=package,
                    teacher=MODEL_ALIAS,
                    sample_id=status["sample"],
                    compression_level=status["level"],
                    row_kind=part["row_kind"],
                    segment=part["segment"],
                    loss_from=part["loss_from"],
                    messages=part["messages"],
                    tools=part["tools"],
                    l4_seconds_before=before.l4_seconds,
                    l4_seconds_after=after.l4_seconds,
                    tool_calls=after.tool_calls,
                    turns=after.turns,
                    summaries=after.summaries,
                    peak_prompt_tokens=after.peak_prompt_tokens,
                )
            )
    (args.campaign / "dataset.jsonl").write_text("".join(json.dumps(item) + "\n" for item in rows))
    print(f"exported {len(rows)} rows from {trajectories} trajectories", flush=True)
```

- [ ] **Step 4: Run** `uv --no-config run --locked pytest tests/traces -q` — Expected: all pass.

- [ ] **Step 5: Shared checks and commit**

```bash
git add src/gemma4_agent/traces/export.py src/gemma4_agent/traces/cli.py tests/traces/test_export.py tests/traces/test_cli.py
git -c user.name=msm1rnov -c user.email=nepovtorimaria@gmail.com commit -m "Export one row per context segment and per summary" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 6: Compaction in the report and ladder rerun flags

**Files:**
- Modify: `src/gemma4_agent/traces/cli.py` (`build_report`, `_dispatch`, `command_ladder`, `build_parser`), `src/gemma4_agent/traces/report.py` (`render_markdown`)
- Test: `tests/traces/test_cli.py`, `tests/traces/test_report.py`

**Interfaces:**
- Consumes: `TraceCost.summaries` (Task 2), export rows with `row_kind` (Task 5).
- Produces: report key `"compaction": {"accepted_compacted": int, "summarization_requests": int, "agent_rows": int, "summary_rows": int}` rendered as `## Compaction`; `ladder --redo` and `ladder --instance-id ID` (repeatable).

- [ ] **Step 1: Write the failing tests**

`tests/traces/test_report.py`: add `"compaction": {"accepted_compacted": 1, "summarization_requests": 2, "agent_rows": 3, "summary_rows": 2}` to the report dict of `test_render_markdown_has_every_section` and assert `"## Compaction" in text` and `"| summary_rows | 2 |" in text`; add the same key to every other report dict passed to `render_markdown` in that file.

`tests/traces/test_cli.py` (reuse the file's existing helpers for `select` rows and statuses):

```python
def test_report_counts_compaction_and_rows_by_kind(tmp_path: Path) -> None:
    campaign = selected_campaign(
        tmp_path, 1
    )  # helper: run `select` on one row, as in the existing tests
    cost = asdict(trace_cost([(1000, 100), (900, 300), (1100, 50)], 1, 5.0, summaries=1))
    jobs = campaign / "jobs"
    write_status(jobs / "gate" / "r__r-0" / "all", {"status": "gate_passed"})
    write_status(
        jobs / "ladder" / "r__r-0" / "all",
        {"status": "accepted", "level": "native", "cost_before": cost, "cost_after": cost},
    )
    (campaign / "dataset.jsonl").write_text(
        "".join(json.dumps({"row_kind": kind}) + "\n" for kind in ("agent", "summary", "agent"))
    )
    report = build_report(campaign)
    assert report["compaction"] == {
        "accepted_compacted": 1,
        "summarization_requests": 1,
        "agent_rows": 2,
        "summary_rows": 1,
    }


def test_ladder_redo_reruns_finished_jobs_for_the_chosen_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    campaign = selected_campaign(tmp_path, 2)
    for task_id in ("r__r-0", "r__r-1"):
        write_status(campaign / "jobs" / "gate" / task_id / "all", {"status": "gate_passed"})
        write_status(campaign / "jobs" / "ladder" / task_id / "all", {"status": "not_fit"})
    dispatched: list[list[str]] = []
    monkeypatch.setattr(cli, "server_healthy", lambda port: True)
    monkeypatch.setattr(
        cli,
        "run_pool",
        lambda jobs, worker, max_workers: dispatched.append([j.task_id for j in jobs]) or [],
    )
    main(["ladder", "--campaign", str(campaign)])
    main(["ladder", "--campaign", str(campaign), "--redo", "--instance-id", "r__r-1"])
    main(["ladder", "--campaign", str(campaign), "--redo"])
    assert dispatched == [["r__r-1"], ["r__r-0", "r__r-1"]]
```

If `test_cli.py` has no `selected_campaign` helper, add it from the existing `select` test code: write `n` rows with `row(f"r__r-{i}", f"r{i}/r")`, an empty cv2 manifest, run `main(["select", ...])` and return the campaign path.

- [ ] **Step 2: Run** `uv --no-config run --locked pytest tests/traces/test_cli.py tests/traces/test_report.py -q` — Expected: FAIL.

- [ ] **Step 3: Implement**

`src/gemma4_agent/traces/cli.py`:

In `build_report`, before the `return`, compute (the accepted ladder costs are already collected in `costs["accepted_after"]`):

```python
    compacted_costs = [cost for cost in costs["accepted_after"] if cost.summaries]
    dataset = campaign / "dataset.jsonl"
    kinds = Counter(
        json.loads(line).get("row_kind", "agent")
        for line in (dataset.read_text().splitlines() if dataset.is_file() else [])
        if line.strip()
    )
```

and add to the returned dict:

```python
        "compaction": {
            "accepted_compacted": len(compacted_costs),
            "summarization_requests": sum(cost.summaries for cost in compacted_costs),
            "agent_rows": kinds["agent"],
            "summary_rows": kinds["summary"],
        },
```

(`from collections import Counter`.)

In `_dispatch`, replace the `todo` line:

```python
    todo = list(jobs) if getattr(args, "redo", False) else pending(jobs, retry_errors=args.retry_errors)
```

`command_ladder`:

```python
def command_ladder(args: argparse.Namespace) -> None:
    chosen = set(args.instance_id)
    targets = [
        (task_id, "all")
        for task_id in _passed_gate(args.campaign)
        if not chosen or task_id in chosen
    ]
    _dispatch(args, "ladder", targets)
```

In `build_parser`, inside the stage loop next to the `rollout` branch:

```python
        if name == "ladder":
            sub.add_argument(
                "--redo",
                action="store_true",
                help="Recompute every selected ladder job; earlier results are archived",
            )
            sub.add_argument(
                "--instance-id", action="append", default=[], help="Restrict to these task IDs"
            )
```

`run_job` already archives an existing job directory before running, so `--redo` needs no other change.

`src/gemma4_agent/traces/report.py::render_markdown`, after the compression levels table:

```python
    lines += ["", "## Compaction", "", *_table(report["compaction"])]
```

Also update the README sentence in "Status, resumption and failures" to: "`ladder --redo` archives every selected ladder status and recomputes it; `--instance-id` restricts the stage to given tasks."

- [ ] **Step 4: Run** `uv --no-config run --locked pytest tests/traces -q` — Expected: all pass.

- [ ] **Step 5: Shared checks and commit**

```bash
git add src/gemma4_agent/traces/cli.py src/gemma4_agent/traces/report.py src/gemma4_agent/traces/README.md tests/traces/test_cli.py tests/traces/test_report.py
git -c user.name=msm1rnov -c user.email=nepovtorimaria@gmail.com commit -m "Report compaction and rerun selected ladder jobs" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 7: Live check on the server

Controller task (no implementer). `S=mvlsmirnov@avi-gn-fsk44.msk.avito.ru`, `C=$HOME/gemma4-traces/pilot-v1`, `R="env PYTHONPATH=src:. .venv-eval/bin/python -m scripts.traces.run"` from `~/gemma4-developer-agent`.

- [ ] **Step 1 (Mac): sync code** — `rsync -a --exclude .git --exclude .superpowers --exclude .venv --exclude .venv-eval --exclude third_party --exclude models --exclude data/swe-rebench-v2 --exclude .runtime --exclude __pycache__ --exclude .pytest_cache --exclude .ruff_cache ./ "$S:gemma4-developer-agent/"`.
- [ ] **Step 2: tests under the runtime** — `PYTHONPATH=src:.:$HOME/gemma4-traces/pytest-overlay .venv-eval/bin/python -m pytest tests/traces -q -p no:cacheprovider`. Expected: all pass.
- [ ] **Step 3: keep pilot-v1 outputs** — `cp $C/dataset.jsonl $C/dataset.v1.jsonl; cp $C/report.md $C/report.v1.md; cp $C/metrics.json $C/metrics.v1.json`.
- [ ] **Step 4: serve** — `setsid nohup $R serve --campaign $C --gpus 6,7 --base-port 8600 > $C/serve-v2.log 2>&1 < /dev/null &`, then wait until `curl -sf http://127.0.0.1:8600/health && curl -sf http://127.0.0.1:8601/health` succeed.
- [ ] **Step 5: choose three compaction rejects** —

```bash
python3 - <<'EOF'
import json, glob
hits = []
for path in sorted(glob.glob("/home/mvlsmirnov/gemma4-traces/pilot-v1/jobs/ladder/*/all/status.json")):
    status = json.load(open(path))
    reasons = {r for a in status.get("attempts", []) for r in a.get("reasons", [])}
    errors = {e for a in status.get("attempts", []) for e in a.get("script_errors") or []}
    if status["status"] == "not_fit" and ("compaction request" in errors or "budget_compaction" in reasons):
        hits.append(path.split("/")[-3])
print(" ".join(hits[:3]))
EOF
```

- [ ] **Step 6: rerun them** — `$R ladder --campaign $C --redo --workers 3 --instance-id A --instance-id B --instance-id C` with the three IDs.
- [ ] **Step 7: judge** — for each task print `status`, `level`, `cost_after.summaries`, and every attempt's `reasons` and `script_errors`. Expected: no `compaction request` script error; at least one replayed attempt with `cost.summaries ≥ 1`. A `history does not end with…` error or a crash is a defect: reproduce it with a unit test from the failing audit, fix it in a new commit, and repeat Steps 1–6.
- [ ] **Step 8: rows** — `$R export --campaign $C` and check with a short script that each accepted task yields `agent`/`summary` rows whose `messages[loss_from]` is an assistant message and whose `summaries` field equals the number of `summary` rows.

---

### Task 8: pilot-v2 rerun and record

Controller task. Same variables as Task 7; the servers from Task 7 stay up.

- [ ] **Step 1: rerun the ladder for every task** — `$R ladder --campaign $C --redo --workers 12 > $C/ladder-v2.log 2>&1`.
- [ ] **Step 2: export and report** — `$R export --campaign $C && $R report --campaign $C && cat $C/report.md`.
- [ ] **Step 3: stop serving** — send SIGINT to the `serve` process (`kill -INT <pid>`), then confirm `nvidia-smi` shows GPUs 6 and 7 free.
- [ ] **Step 4 (Mac): record** — copy `report.md` and `metrics.json` into `src/gemma4_agent/traces/pilot-v2/`; in the README section "Pilot v2: compaction" add a result paragraph and a table comparing pilot-v1 and pilot-v2: accepted tasks by level, `not_fit`, accepted trajectories with compaction, summarization requests, rows by kind, median and p90 L4 seconds after compression, and the scale decision; update the status line at the top. Run `make check` (baseline failures only: `openai` import, `tests/harnesses/test_native_repograph_agentless.py::test_isolated_console_entry_ignores_conflicting_host_package`, docs links under `experiments/`), commit `Record the pilot-v2 compaction result`, push the branch.

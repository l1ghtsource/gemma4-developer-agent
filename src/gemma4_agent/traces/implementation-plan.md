# Compact Gemma trajectories — implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and run the pilot that turns successful unbounded Gemma runs on ~300 SWE-rebench-V2 tasks into budget-fitting, replay-verified SFT trajectories.

**Architecture:** Pure, unit-tested modules (task selection, cost, trajectory parsing, pruning, scripted model, acceptance, export, report) wrap a thin integration layer that runs the official swegemma harness in per-task Docker images and verifies patches in a second container. A CLI drives resumable stages (select → pull → gate → rollout → ladder → export → report) through a spawned process pool, with Gemma served by two vLLM replicas.

**Tech Stack:** Python 3.13 project env (uv, pytest, ruff, ty) for tests; Python 3.12 evaluator env with the official wheelhouse (swegemma 0.2.11, adk-submission 0.2.13, google-adk 1.36.1, patched vLLM 0.19.1); Docker; httpx; PyYAML; unidiff; pyarrow.

**Spec:** [README.md](README.md)

## Global Constraints

- All maintained text, code comments, prompts and commit messages are English.
- No module docstrings; typed interfaces; no `from __future__ import annotations`.
- Reusable logic in `src/gemma4_agent/traces/`, CLI entry in `scripts/traces/run.py`, tests in `tests/traces/`.
- Lazy imports of evaluator-only packages carry `# ty: ignore[unresolved-import]`.
- Model alias and context: `gemma-4-31b-it-qat-w4a16-ct`, 32768 tokens, `max_output_tokens: 8192`.
- Bounded profile: 6.0 minutes virtual L4, 40 tools, 60 turns, 60 s commands, temperature 0.2.
- Unbounded profile: 30 minutes, 150 tools, 200 turns, 300 s commands, temperature 0.6.
- Fit: L4 ≤ 330 s, tools ≤ 40, turns ≤ 60, `prompt + 8192 ≤ 32768`, no compaction.
- L4 formula: `0.0289*completion + 0.00069*new_prompt + 0.000055*prompt` (team `L4Clock`).
- GPUs 6 and 7 only. Server `mvlsmirnov@avi-gn-fsk44.msk.avito.ru`, repo at `~/gemma4-developer-agent`, data at `~/gemma4-traces/`.
- Never use external317 (cv_v2) repositories or the four public competition repositories.
- The Kaggle token never leaves the Mac controller.
- `make check`-equivalent (`ruff check`, `ruff format --check`, `ty check`, `pytest`) passes before each commit.
- Commit identity: `git -c user.name=msm1rnov -c user.email=nepovtorimaria@gmail.com commit`; trailer `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

Shared checks command used in every task (run from the repository root on the Mac). Format first, because the code blocks below are not pre-wrapped to 100 columns:

```bash
uv --no-config run --locked ruff format src/gemma4_agent/traces scripts/traces tests/traces
```

```bash
uv --no-config run --locked ruff check src/gemma4_agent/traces scripts/traces tests/traces && uv --no-config run --locked ruff format --check src/gemma4_agent/traces scripts/traces tests/traces && uv --no-config run --locked ty check && uv --no-config run --locked pytest tests/traces -q
```

---

### Task 1: Development environment, package skeleton and cost model

**Files:**
- Create: `src/gemma4_agent/traces/__init__.py`, `src/gemma4_agent/traces/cost.py`
- Create: `scripts/traces/__init__.py`
- Create: `tests/traces/conftest.py`, `tests/traces/test_cost.py`

**Interfaces:**
- Produces: `UNCOUNTED_TOOLS`, `BudgetLimits`, `DEFAULT_LIMITS`, `TraceCost`, `counted_tool_calls(names: list[str]) -> int`, `trace_cost(usages: list[tuple[int, int]], tool_calls: int, command_seconds: float, *, compacted: bool) -> TraceCost`, `budget_violations(cost: TraceCost, limits: BudgetLimits = DEFAULT_LIMITS) -> list[str]`.
- Produces fixtures: `make_task` (callable building `TaskRecord`, defined in Task 2) and `audit` (callable writing HTTP audit logs).

- [ ] **Step 1: Install uv on the Mac and sync the project environment**

```bash
python3 -m pip install --quiet uv && uv --version && uv --no-config sync --locked
```

Expected: uv version printed; `.venv` created without errors.

- [ ] **Step 2: Create empty package files**

`src/gemma4_agent/traces/__init__.py` and `scripts/traces/__init__.py` are empty files.

- [ ] **Step 3: Write the shared test fixtures**

`tests/traces/conftest.py`:

```python
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest


def write_audit(directory: Path, exchanges: list[dict[str, Any]]) -> None:
    """Write HttpObserver-shaped logs: one request line and one response line per exchange."""
    directory.mkdir(parents=True, exist_ok=True)
    request_lines = []
    response_lines = []
    for number, exchange in enumerate(exchanges, start=1):
        request_lines.append(
            json.dumps(
                {"request": exchange["request"], "request_kind": exchange.get("kind", "agent")}
            )
        )
        usage = exchange.get("usage", {"prompt_tokens": 100 * number, "completion_tokens": 10})
        response_lines.append(
            json.dumps(
                {
                    "request_number": number,
                    "choices": [{"message": exchange["message"]}],
                    "usage": usage,
                }
            )
        )
    (directory / "http_requests.jsonl").write_text("\n".join(request_lines) + "\n")
    (directory / "http_responses.jsonl").write_text("\n".join(response_lines) + "\n")


@pytest.fixture
def audit() -> Callable[[Path, list[dict[str, Any]]], None]:
    return write_audit
```

- [ ] **Step 4: Write the failing cost tests**

`tests/traces/test_cost.py`:

```python
import pytest

from gemma4_agent.evaluation.l4_clock import L4Clock
from gemma4_agent.traces.cost import budget_violations, counted_tool_calls, trace_cost


def test_trace_cost_matches_team_clock() -> None:
    usages = [(5000, 400), (6200, 900), (3000, 100)]
    clock = L4Clock()
    for prompt, output in usages:
        clock.record(prompt, output, 1.0)
    cost = trace_cost(usages, 2, 12.5, compacted=False)
    assert cost.model_l4_seconds == pytest.approx(clock.model_l4_s)
    assert cost.l4_seconds == pytest.approx(clock.model_l4_s + 12.5)
    assert (cost.tool_calls, cost.turns, cost.peak_prompt_tokens, cost.output_tokens) == (
        2,
        3,
        6200,
        1400,
    )


def test_counted_tool_calls_skip_free_tools() -> None:
    assert counted_tool_calls(["read_file", "get_status", "edit_file", "submit_patch"]) == 2


def test_budget_violations_name_every_exceeded_limit() -> None:
    cost = trace_cost([(25000, 9000)], 41, 100.0, compacted=True)
    assert budget_violations(cost) == ["l4_seconds", "tool_calls", "context", "compaction"]


def test_short_trace_fits() -> None:
    cost = trace_cost([(8000, 1500)] * 5, 10, 30.0, compacted=False)
    assert budget_violations(cost) == []


def test_negative_command_time_is_rejected() -> None:
    with pytest.raises(ValueError, match="Negative command time"):
        trace_cost([], 0, -1.0, compacted=False)
```

- [ ] **Step 5: Run the tests and see them fail**

Run: `uv --no-config run --locked pytest tests/traces/test_cost.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'gemma4_agent.traces.cost'`.

- [ ] **Step 6: Implement the cost model**

`src/gemma4_agent/traces/cost.py`:

```python
from dataclasses import dataclass

from gemma4_agent.evaluation.l4_clock import L4Clock

UNCOUNTED_TOOLS = frozenset({"submit_patch", "get_status"})


@dataclass(frozen=True)
class BudgetLimits:
    l4_seconds: float = 330.0
    tool_calls: int = 40
    turns: int = 60
    context_tokens: int = 32768
    max_output_tokens: int = 8192


DEFAULT_LIMITS = BudgetLimits()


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


def counted_tool_calls(names: list[str]) -> int:
    return sum(name not in UNCOUNTED_TOOLS for name in names)


def trace_cost(
    usages: list[tuple[int, int]],
    tool_calls: int,
    command_seconds: float,
    *,
    compacted: bool,
) -> TraceCost:
    """Apply the team's sequential TP4 L4 fit to (prompt, completion) token pairs."""
    if command_seconds < 0:
        raise ValueError("Negative command time")
    clock = L4Clock()
    for prompt, output in usages:
        clock.record(prompt, output, 0.0)
    return TraceCost(
        l4_seconds=clock.model_l4_s + command_seconds,
        model_l4_seconds=clock.model_l4_s,
        command_seconds=command_seconds,
        tool_calls=tool_calls,
        turns=len(usages),
        peak_prompt_tokens=max((prompt for prompt, _ in usages), default=0),
        output_tokens=sum(output for _, output in usages),
        compacted=compacted,
    )


def budget_violations(cost: TraceCost, limits: BudgetLimits = DEFAULT_LIMITS) -> list[str]:
    checks = {
        "l4_seconds": cost.l4_seconds > limits.l4_seconds,
        "tool_calls": cost.tool_calls > limits.tool_calls,
        "turns": cost.turns > limits.turns,
        "context": cost.peak_prompt_tokens + limits.max_output_tokens > limits.context_tokens,
        "compaction": cost.compacted,
    }
    return [name for name, violated in checks.items() if violated]
```

- [ ] **Step 7: Run the shared checks**

Run the shared checks command. Expected: all pass.

- [ ] **Step 8: Commit**

```bash
git add src/gemma4_agent/traces/__init__.py src/gemma4_agent/traces/cost.py scripts/traces/__init__.py tests/traces/conftest.py tests/traces/test_cost.py
git -c user.name=msm1rnov -c user.email=nepovtorimaria@gmail.com commit -m "Add the L4 trajectory cost model" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 2: Task selection from SWE-rebench-V2

**Files:**
- Create: `src/gemma4_agent/traces/tasks.py`
- Modify: `tests/traces/conftest.py` (add `make_task` fixture)
- Test: `tests/traces/test_tasks.py`

**Interfaces:**
- Produces: `TaskRecord` (fields `instance_id, repo, base_commit, problem_statement, patch, test_patch, created_at, image_name, test_cmd, fail_to_pass: tuple[str, ...], pass_to_pass: tuple[str, ...], license, interface`; property `repo_dir`), `node_ids(value) -> tuple[str, ...]`, `from_row(row) -> TaskRecord`, `new_definitions(patch) -> set[str]`, `unguessable_names(task) -> set[str]`, `rejection_reason(row, excluded_repos) -> str | None`, `sample_rank(instance_id) -> str`, `select_tasks(rows, excluded_repos, *, size=300, per_repo=3, only=frozenset()) -> tuple[list[TaskRecord], dict[str, int]]`, `excluded_repositories(manifest: Path) -> set[str]`, `organizer_row(task) -> dict[str, str]`, `write_tasks(path, tasks)`, `read_tasks(path) -> dict[str, TaskRecord]`, `load_rows(path) -> list[dict]`.

- [ ] **Step 1: Add the `make_task` fixture**

Append to `tests/traces/conftest.py`:

```python
from gemma4_agent.traces.tasks import TaskRecord

TEST_PATCH = (
    "diff --git a/tests/test_fields.py b/tests/test_fields.py\n"
    "--- a/tests/test_fields.py\n"
    "+++ b/tests/test_fields.py\n"
    "@@ -1,1 +1,3 @@\n"
    "+def test_flags_none():\n"
    "+    assert True\n"
)
GOLD_PATCH = (
    "diff --git a/wtforms/fields/core.py b/wtforms/fields/core.py\n"
    "--- a/wtforms/fields/core.py\n"
    "+++ b/wtforms/fields/core.py\n"
    "@@ -1,1 +1,1 @@\n"
    "-x = False\n"
    "+x = None\n"
)


def build_task(**overrides: Any) -> TaskRecord:
    values: dict[str, Any] = {
        "instance_id": "wtforms__wtforms-614",
        "repo": "wtforms/wtforms",
        "base_commit": "848d28d67e45cda7a06c4c8ed2768e6a8cb1c016",
        "problem_statement": "Flags should return None for missing attributes.",
        "patch": GOLD_PATCH,
        "test_patch": TEST_PATCH,
        "created_at": "2020-05-31 15:27:12",
        "image_name": "docker.io/swerebenchv2/wtforms-wtforms:614-848d28d",
        "test_cmd": "pytest -rA tests/test_fields.py",
        "fail_to_pass": ("tests/test_fields.py::test_flags_none",),
        "pass_to_pass": ("tests/test_fields.py::test_other",),
        "license": "BSD-3-Clause",
        "interface": "",
    }
    values.update(overrides)
    return TaskRecord(**values)


@pytest.fixture
def make_task() -> Callable[..., TaskRecord]:
    return build_task
```

Move the new import to the top import block so ruff's isort rule passes.

- [ ] **Step 2: Write the failing selection tests**

`tests/traces/test_tasks.py`:

```python
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.traces.tasks import (
    TaskRecord,
    excluded_repositories,
    node_ids,
    organizer_row,
    read_tasks,
    rejection_reason,
    select_tasks,
    unguessable_names,
    write_tasks,
)


def make_row(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "instance_id": "wtforms__wtforms-614",
        "repo": "wtforms/wtforms",
        "base_commit": "a" * 40,
        "problem_statement": "Flags should return None.",
        "patch": "+x = None\n",
        "test_patch": "",
        "created_at": "2020-05-31 15:27:12",
        "image_name": "docker.io/swerebenchv2/wtforms-wtforms:614-848d28d",
        "language": "python",
        "license": "BSD-3-Clause",
        "interface": "",
        "FAIL_TO_PASS": ["tests/test_fields.py::test_a"],
        "PASS_TO_PASS": [],
        "install_config": {"test_cmd": "pytest -rA", "log_parser": "parse_log_pytest"},
        "meta": {
            "llm_metadata": {
                "detected_issues": {"B1": False, "B2": False},
                "intent_completeness": "complete",
                "test_alignment_issues": [],
            }
        },
    }
    row.update(overrides)
    return row


def test_eligible_row_has_no_rejection() -> None:
    assert rejection_reason(make_row(), set()) is None


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"language": "js"}, "not_python_pytest"),
        (
            {"install_config": {"test_cmd": "go test", "log_parser": "parse_log_go"}},
            "not_python_pytest",
        ),
        ({"license": "GPL-3.0"}, "license"),
        ({"license": "custom-check-github"}, "license"),
        ({"repo": "fastapi/fastapi"}, "excluded_repository"),
        ({"repo": "schemathesis/schemathesis"}, "excluded_repository"),
        ({"FAIL_TO_PASS": []}, "quality"),
        (
            {
                "meta": {
                    "llm_metadata": {
                        "detected_issues": {"B1": True},
                        "intent_completeness": "complete",
                        "test_alignment_issues": [],
                    }
                }
            },
            "quality",
        ),
        (
            {
                "meta": {
                    "llm_metadata": {
                        "detected_issues": {},
                        "intent_completeness": "partial",
                        "test_alignment_issues": [],
                    }
                }
            },
            "quality",
        ),
    ],
)
def test_rejection_reasons(overrides: dict[str, Any], reason: str) -> None:
    excluded = {"schemathesis/schemathesis"}
    assert rejection_reason(make_row(**overrides), excluded) == reason


def test_names_missing_from_the_issue_are_rejected() -> None:
    row = make_row(
        interface="Method: Widget.render_flag(self)\nLocation: wtforms/widgets.py",
        patch="+    def render_flag(self):\n+        return None\n",
    )
    assert rejection_reason(row, set()) == "unguessable_names"
    named = make_row(
        interface=row["interface"],
        patch=row["patch"],
        problem_statement="Add Widget.render_flag returning None.",
    )
    assert rejection_reason(named, set()) is None


def test_private_and_existing_names_are_not_required(make_task: Callable[..., TaskRecord]) -> None:
    task = make_task(
        interface="Method: Flags.__getattr__(self, name)\nFunction: helper()",
        patch="+    def __getattr__(self, name):\n-def helper():\n+def helper():\n",
    )
    assert unguessable_names(task) == set()


def test_selection_caps_each_repository_and_is_deterministic() -> None:
    rows = [make_row(instance_id=f"a__a-{i}", repo="a/a") for i in range(5)]
    rows += [make_row(instance_id=f"b__b-{i}", repo="b/b") for i in range(2)]
    first, funnel = select_tasks(rows, set(), size=10, per_repo=3)
    second, _ = select_tasks(list(reversed(rows)), set(), size=10, per_repo=3)
    assert [task.instance_id for task in first] == [task.instance_id for task in second]
    assert sum(task.repo == "a/a" for task in first) == 3
    assert funnel == {"input": 7, "eligible": 7, "selected": 5}
    limited, _ = select_tasks(rows, set(), size=2, per_repo=3)
    assert len(limited) == 2


def test_selection_can_target_ids() -> None:
    rows = [make_row(instance_id="x__x-1", repo="x/x"), make_row(instance_id="y__y-1", repo="y/y")]
    tasks, funnel = select_tasks(rows, set(), only=frozenset({"y__y-1"}))
    assert [task.instance_id for task in tasks] == ["y__y-1"]
    assert funnel["input"] == 1


def test_node_ids_accepts_lists_and_python_list_strings() -> None:
    assert node_ids("['t.py::a', 't.py::b']") == ("t.py::a", "t.py::b")
    assert node_ids(["t.py::a"]) == ("t.py::a",)
    assert node_ids(None) == ()


def test_organizer_row_hides_the_solution(make_task: Callable[..., TaskRecord]) -> None:
    row = organizer_row(make_task())
    assert row["patch"] == row["test_patch"] == row["hints_text"] == ""
    assert row["problem_statement"].startswith("Flags should")


def test_tasks_round_trip(tmp_path: Path, make_task: Callable[..., TaskRecord]) -> None:
    task = make_task()
    write_tasks(tmp_path / "tasks.jsonl", [task])
    assert read_tasks(tmp_path / "tasks.jsonl") == {task.instance_id: task}
    assert task.repo_dir == "/wtforms"


def test_excluded_repositories_read_the_cv2_manifest(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"metadata": [{"repo": "a/a"}, {"repo": "b/b"}]}))
    assert excluded_repositories(manifest) == {"a/a", "b/b"}
```

- [ ] **Step 3: Run the tests and see them fail**

Run: `uv --no-config run --locked pytest tests/traces/test_tasks.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'gemma4_agent.traces.tasks'`.

- [ ] **Step 4: Implement task selection**

`src/gemma4_agent/traces/tasks.py`:

```python
import ast
import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

PERMISSIVE_LICENSES = frozenset(
    {"MIT", "MIT-0", "BSD-2-Clause", "BSD-3-Clause", "Apache-2.0", "ISC", "Unlicense", "CC0-1.0"}
)
PUBLIC_REPOS = frozenset({"fastapi/fastapi", "Textualize/rich", "psf/requests", "encode/httpx"})
SAMPLE_SALT = "compact-traces-pilot-v1"
INTERFACE_NAME = re.compile(
    r"^\s*(?:Method|Function|Class|Attribute|Property|Constant)\s*:\s*([\w.]+)", re.MULTILINE
)
ADDED_DEFINITION = re.compile(
    r"^\+\s*(?:async\s+)?(?:def|class)\s+(\w+)|^\+(\w+)\s*[:=]", re.MULTILINE
)
REMOVED_DEFINITION = re.compile(
    r"^-\s*(?:async\s+)?(?:def|class)\s+(\w+)|^-(\w+)\s*[:=]", re.MULTILINE
)


@dataclass(frozen=True)
class TaskRecord:
    instance_id: str
    repo: str
    base_commit: str
    problem_statement: str
    patch: str
    test_patch: str
    created_at: str
    image_name: str
    test_cmd: str
    fail_to_pass: tuple[str, ...]
    pass_to_pass: tuple[str, ...]
    license: str
    interface: str

    @property
    def repo_dir(self) -> str:
        return "/" + self.repo.split("/", 1)[1]


def node_ids(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        items = ast.literal_eval(value) if value.lstrip().startswith("[") else [value]
        return tuple(str(item) for item in items)
    return tuple(str(item) for item in value)


def from_row(row: dict[str, Any]) -> TaskRecord:
    config = row.get("install_config") or {}
    return TaskRecord(
        instance_id=row["instance_id"],
        repo=row["repo"],
        base_commit=row["base_commit"],
        problem_statement=row.get("problem_statement") or "",
        patch=row.get("patch") or "",
        test_patch=row.get("test_patch") or "",
        created_at=str(row.get("created_at") or ""),
        image_name=row.get("image_name") or "",
        test_cmd=config.get("test_cmd") or "",
        fail_to_pass=node_ids(row.get("FAIL_TO_PASS")),
        pass_to_pass=node_ids(row.get("PASS_TO_PASS")),
        license=row.get("license") or "",
        interface=row.get("interface") or "",
    )


def new_definitions(patch: str) -> set[str]:
    added = {first or second for first, second in ADDED_DEFINITION.findall(patch)}
    removed = {first or second for first, second in REMOVED_DEFINITION.findall(patch)}
    return added - removed


def unguessable_names(task: TaskRecord) -> set[str]:
    """Public names the hidden tests need that the issue never mentions."""
    named = {part for match in INTERFACE_NAME.findall(task.interface) for part in match.split(".")}
    required = {name for name in named if not name.startswith("_")} & new_definitions(task.patch)
    return {name for name in required if name not in task.problem_statement}


def rejection_reason(row: dict[str, Any], excluded_repos: set[str]) -> str | None:
    config = row.get("install_config") or {}
    meta = (row.get("meta") or {}).get("llm_metadata") or {}
    if row.get("language") != "python" or config.get("log_parser") != "parse_log_pytest":
        return "not_python_pytest"
    if row.get("license") not in PERMISSIVE_LICENSES:
        return "license"
    if row["repo"] in excluded_repos or row["repo"] in PUBLIC_REPOS:
        return "excluded_repository"
    if (
        any((meta.get("detected_issues") or {}).values())
        or meta.get("intent_completeness") != "complete"
        or meta.get("test_alignment_issues")
        or not node_ids(row.get("FAIL_TO_PASS"))
    ):
        return "quality"
    if unguessable_names(from_row(row)):
        return "unguessable_names"
    return None


def sample_rank(instance_id: str) -> str:
    return hashlib.sha256(f"{SAMPLE_SALT}:{instance_id}".encode()).hexdigest()


def select_tasks(
    rows: Iterable[dict[str, Any]],
    excluded_repos: set[str],
    *,
    size: int = 300,
    per_repo: int = 3,
    only: frozenset[str] = frozenset(),
) -> tuple[list[TaskRecord], dict[str, int]]:
    funnel: dict[str, int] = {"input": 0}
    eligible: list[TaskRecord] = []
    for row in rows:
        if only and row["instance_id"] not in only:
            continue
        funnel["input"] += 1
        reason = rejection_reason(row, excluded_repos)
        if reason is None:
            eligible.append(from_row(row))
        else:
            funnel[reason] = funnel.get(reason, 0) + 1
    funnel["eligible"] = len(eligible)
    selected: list[TaskRecord] = []
    per: dict[str, int] = {}
    for task in sorted(eligible, key=lambda item: sample_rank(item.instance_id)):
        if len(selected) == size:
            break
        if per.get(task.repo, 0) < per_repo:
            per[task.repo] = per.get(task.repo, 0) + 1
            selected.append(task)
    funnel["selected"] = len(selected)
    return selected, funnel


def excluded_repositories(manifest: Path) -> set[str]:
    return {item["repo"] for item in json.loads(manifest.read_text())["metadata"]}


def organizer_row(task: TaskRecord) -> dict[str, str]:
    """Solver-side row: the gold patch and tests never enter container A."""
    return {
        "instance_id": task.instance_id,
        "repo": task.repo,
        "base_commit": task.base_commit,
        "problem_statement": task.problem_statement,
        "hints_text": "",
        "patch": "",
        "test_patch": "",
        "created_at": task.created_at,
    }


def write_tasks(path: Path, tasks: list[TaskRecord]) -> None:
    path.write_text("".join(json.dumps(asdict(task)) + "\n" for task in tasks))


def read_tasks(path: Path) -> dict[str, TaskRecord]:
    tasks: dict[str, TaskRecord] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            values = json.loads(line)
            values["fail_to_pass"] = tuple(values["fail_to_pass"])
            values["pass_to_pass"] = tuple(values["pass_to_pass"])
            tasks[values["instance_id"]] = TaskRecord(**values)
    return tasks


def load_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    import pyarrow.parquet as parquet  # ty: ignore[unresolved-import]

    return parquet.read_table(path).to_pylist()
```

- [ ] **Step 5: Run the shared checks** — expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add src/gemma4_agent/traces/tasks.py tests/traces/conftest.py tests/traces/test_tasks.py
git -c user.name=msm1rnov -c user.email=nepovtorimaria@gmail.com commit -m "Select permissive SWE-rebench-V2 Python tasks outside validation repositories" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 3: Container B verification and the task gate

**Files:**
- Create: `src/gemma4_agent/traces/verify.py`
- Test: `tests/traces/test_verify.py`

**Interfaces:**
- Consumes: `TaskRecord` (Task 2).
- Produces: `HISTORY_CHECK: str`, `SANDBOX_LIMITS`, `is_protected(path) -> bool`, `filter_protected(patch) -> str`, `parse_log_pytest(log) -> dict[str, str]`, `verification_script(task) -> str`, `docker_command(image, patch_dir, script) -> list[str]`, `Verification(resolved, exit_code, failed_tests, log_tail)`, `verify_patch(task, agent_patch, workdir, *, runner=subprocess.run, timeout=600) -> Verification`, `Gate(passed, reason)`, `gate_task(task, workdir, *, runner=subprocess.run) -> Gate`.

- [ ] **Step 1: Write the failing tests**

`tests/traces/test_verify.py`:

```python
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.traces.tasks import TaskRecord
from gemma4_agent.traces.verify import (
    docker_command,
    filter_protected,
    gate_task,
    is_protected,
    parse_log_pytest,
    verification_script,
    verify_patch,
)

PASSING = "PASSED tests/test_fields.py::test_flags_none\nPASSED tests/test_fields.py::test_other\n"
FAILING = (
    "FAILED tests/test_fields.py::test_flags_none - AssertionError\n"
    "PASSED tests/test_fields.py::test_other\n"
)


class FakeRunner:
    def __init__(self, logs: dict[str, str], history_code: int = 0) -> None:
        self.logs = logs
        self.history_code = history_code
        self.commands: list[list[str]] = []

    def __call__(self, command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        self.commands.append(command)
        if "rev-list" in command[-1]:
            return subprocess.CompletedProcess(command, self.history_code, "", "")
        mount = next(part for part in command if part.endswith(":/patches:ro"))
        label = Path(mount.removesuffix(":/patches:ro")).name
        return subprocess.CompletedProcess(command, 0, self.logs[label], "")


@pytest.mark.parametrize(
    ("path", "protected"),
    [
        ("tests/test_fields.py", True),
        ("src/pkg/tests/helpers.py", True),
        ("pkg/core_test.py", True),
        ("pyproject.toml", True),
        ("conftest.py", True),
        ("site/extra.pth", True),
        ("wtforms/fields/core.py", False),
        ("docs/tests.rst", False),
    ],
)
def test_protected_paths(path: str, protected: bool) -> None:
    assert is_protected(path) is protected


def test_filter_protected_keeps_only_source_files() -> None:
    patch = (
        "diff --git a/wtforms/core.py b/wtforms/core.py\n--- a/wtforms/core.py\n"
        "+++ b/wtforms/core.py\n@@ -1 +1 @@\n-a\n+b\n"
        "diff --git a/tests/test_core.py b/tests/test_core.py\n--- a/tests/test_core.py\n"
        "+++ b/tests/test_core.py\n@@ -1 +1 @@\n-a\n+b\n"
    )
    kept = filter_protected(patch)
    assert "wtforms/core.py" in kept
    assert "tests/test_core.py" not in kept
    assert filter_protected("") == ""


def test_parse_log_pytest_reads_summary_lines() -> None:
    log = "collected 2\n" + FAILING + "ERROR tests/x.py::test_e\nSKIPPED [1] tests/x.py:3: no\n"
    assert parse_log_pytest(log) == {
        "tests/test_fields.py::test_flags_none": "FAILED",
        "tests/test_fields.py::test_other": "PASSED",
        "tests/x.py::test_e": "ERROR",
        "[1]": "SKIPPED",
    }


def test_script_applies_patches_before_tests(make_task: Callable[..., TaskRecord]) -> None:
    script = verification_script(make_task())
    assert script.index("/patches/agent.diff") < script.index("/patches/test.diff")
    assert script.splitlines()[0] == "cd /wtforms || exit 92"
    assert script.splitlines()[-1] == "pytest -rA tests/test_fields.py"


def test_docker_command_matches_sandbox_limits(tmp_path: Path) -> None:
    command = docker_command("img", tmp_path, "true")
    assert command[:9] == [
        "docker",
        "run",
        "--rm",
        "--network",
        "none",
        "--memory",
        "4g",
        "--cpus",
        "2",
    ]
    assert f"{tmp_path.resolve()}:/patches:ro" in command


def test_verify_patch_requires_every_listed_test(
    tmp_path: Path, make_task: Callable[..., TaskRecord]
) -> None:
    task = make_task()
    passed = verify_patch(task, task.patch, tmp_path / "ok", runner=FakeRunner({"ok": PASSING}))
    failed = verify_patch(task, task.patch, tmp_path / "bad", runner=FakeRunner({"bad": FAILING}))
    assert passed.resolved
    assert not failed.resolved
    assert failed.failed_tests == ("tests/test_fields.py::test_flags_none",)
    assert (tmp_path / "ok" / "test.diff").read_text() == task.test_patch


def test_verify_patch_reports_timeouts(
    tmp_path: Path, make_task: Callable[..., TaskRecord]
) -> None:
    def runner(command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(command, 600)

    result = verify_patch(make_task(), "", tmp_path / "t", runner=runner)
    assert (result.resolved, result.exit_code) == (False, 124)


def test_gate_accepts_a_healthy_task(tmp_path: Path, make_task: Callable[..., TaskRecord]) -> None:
    runner = FakeRunner({"gold-1": PASSING, "gold-2": PASSING, "empty": FAILING})
    gate = gate_task(make_task(), tmp_path, runner=runner)
    assert (gate.passed, gate.reason) == (True, "ok")


@pytest.mark.parametrize(
    ("logs", "history", "reason"),
    [
        ({"gold-1": PASSING, "gold-2": PASSING, "empty": FAILING}, 1, "future_history"),
        ({"gold-1": FAILING, "gold-2": PASSING, "empty": FAILING}, 0, "gold_failed_1"),
        ({"gold-1": PASSING, "gold-2": FAILING, "empty": FAILING}, 0, "gold_failed_2"),
        ({"gold-1": PASSING, "gold-2": PASSING, "empty": PASSING}, 0, "empty_patch_resolves"),
    ],
)
def test_gate_rejections(
    tmp_path: Path,
    make_task: Callable[..., TaskRecord],
    logs: dict[str, str],
    history: int,
    reason: str,
) -> None:
    gate = gate_task(make_task(), tmp_path, runner=FakeRunner(logs, history))
    assert (gate.passed, gate.reason) == (False, reason)
```

- [ ] **Step 2: Run the tests and see them fail**

Run: `uv --no-config run --locked pytest tests/traces/test_verify.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'gemma4_agent.traces.verify'`.

- [ ] **Step 3: Implement verification**

`src/gemma4_agent/traces/verify.py`:

```python
import shlex
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from unidiff import PatchSet
from unidiff.errors import UnidiffParseError

from gemma4_agent.traces.tasks import TaskRecord

PROTECTED_NAMES = frozenset(
    {
        "conftest.py",
        "pytest.ini",
        ".pytest.ini",
        "pyproject.toml",
        "tox.ini",
        "setup.cfg",
        "sitecustomize.py",
        "usercustomize.py",
        "_swegemma_stubs.py",
    }
)
TEST_DIRECTORIES = frozenset({"tests", "test", "testing"})
STATUSES = ("PASSED", "FAILED", "SKIPPED", "ERROR", "XFAIL", "XPASS")
SUCCESS = frozenset({"PASSED", "XFAIL"})
HISTORY_CHECK = (
    "git config --global --add safe.directory '*' && "
    'test -z "$(git rev-list --all --not HEAD)" && '
    "! (git fsck --unreachable --no-reflogs 2>/dev/null | grep -q commit)"
)
SANDBOX_LIMITS = ("--network", "none", "--memory", "4g", "--cpus", "2")

Runner = Callable[..., Any]


def is_protected(path: str) -> bool:
    parts = PurePosixPath(path).parts
    name = parts[-1] if parts else ""
    if name in PROTECTED_NAMES or name.endswith(".pth"):
        return True
    return name.endswith(".py") and (
        name.startswith("test_")
        or name.endswith("_test.py")
        or any(part in TEST_DIRECTORIES for part in parts[:-1])
    )


def filter_protected(patch: str) -> str:
    """Drop test and runner-configuration files, as swegemma does before verification."""
    if not patch.strip():
        return ""
    try:
        files = PatchSet(patch)
    except UnidiffParseError:
        return patch
    return "".join(str(item) for item in files if not is_protected(item.path))


def parse_log_pytest(log: str) -> dict[str, str]:
    """SWE-bench's parse_log_pytest: '<STATUS> <node id>' summary lines from `pytest -rA`."""
    statuses: dict[str, str] = {}
    for line in log.splitlines():
        if not line.startswith(STATUSES):
            continue
        fields = (line.replace(" - ", " ") if line.startswith("FAILED") else line).split()
        if len(fields) > 1:
            statuses[fields[1]] = fields[0]
    return statuses


def verification_script(task: TaskRecord) -> str:
    return "\n".join(
        [
            f"cd {shlex.quote(task.repo_dir)} || exit 92",
            "git config --global --add safe.directory '*'",
            "if [ -s /patches/agent.diff ]; then",
            "  git apply --whitespace=nowarn /patches/agent.diff"
            " || git apply --3way --whitespace=nowarn /patches/agent.diff"
            " || { echo APPLY_AGENT_FAILED; exit 90; }",
            "fi",
            "git apply --whitespace=nowarn /patches/test.diff || { echo APPLY_TEST_FAILED; exit 91; }",
            task.test_cmd,
        ]
    )


def docker_command(image: str, patch_dir: Path, script: str) -> list[str]:
    mount = f"{patch_dir.resolve()}:/patches:ro"
    return ["docker", "run", "--rm", *SANDBOX_LIMITS, "-v", mount, image, "/bin/bash", "-c", script]


@dataclass(frozen=True)
class Verification:
    resolved: bool
    exit_code: int
    failed_tests: tuple[str, ...]
    log_tail: str


def verify_patch(
    task: TaskRecord,
    agent_patch: str,
    workdir: Path,
    *,
    runner: Runner = subprocess.run,
    timeout: int = 600,
) -> Verification:
    """Apply the filtered agent patch and the hidden tests in a fresh task container."""
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "agent.diff").write_text(filter_protected(agent_patch))
    (workdir / "test.diff").write_text(task.test_patch)
    required = (*task.fail_to_pass, *task.pass_to_pass)
    command = docker_command(task.image_name, workdir, verification_script(task))
    try:
        completed = runner(command, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return Verification(False, 124, required, "verification timeout")
    log = completed.stdout + completed.stderr
    (workdir / "test.log").write_text(log)
    statuses = parse_log_pytest(log)
    failed = tuple(test for test in required if statuses.get(test) not in SUCCESS)
    return Verification(
        bool(task.fail_to_pass) and not failed, completed.returncode, failed, log[-4000:]
    )


@dataclass(frozen=True)
class Gate:
    passed: bool
    reason: str


def gate_task(task: TaskRecord, workdir: Path, *, runner: Runner = subprocess.run) -> Gate:
    """Reject tasks with future history, unstable gold results or a passing empty patch."""
    check = f"cd {shlex.quote(task.repo_dir)} && {HISTORY_CHECK}"
    command = ["docker", "run", "--rm", *SANDBOX_LIMITS, task.image_name, "/bin/bash", "-c", check]
    history = runner(command, capture_output=True, text=True, timeout=600, check=False)
    if history.returncode != 0:
        return Gate(False, "future_history")
    for attempt in (1, 2):
        gold = verify_patch(task, task.patch, workdir / f"gold-{attempt}", runner=runner)
        if not gold.resolved:
            return Gate(False, f"gold_failed_{attempt}")
    empty = verify_patch(task, "", workdir / "empty", runner=runner)
    if not set(task.fail_to_pass) & set(empty.failed_tests):
        return Gate(False, "empty_patch_resolves")
    return Gate(True, "ok")
```

- [ ] **Step 4: Run the shared checks** — expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/gemma4_agent/traces/verify.py tests/traces/test_verify.py
git -c user.name=msm1rnov -c user.email=nepovtorimaria@gmail.com commit -m "Verify patches in fresh task containers and gate tasks on gold stability" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 4: Container A setup inside prebuilt task images

**Files:**
- Create: `src/gemma4_agent/traces/environment.py`
- Test: `tests/traces/test_environment.py`

**Interfaces:**
- Consumes: `HISTORY_CHECK` (Task 3).
- Produces: `SKIPPED_SETUP: tuple[str, ...]`, `EnvironmentSetupError`, `relocate_command(repo_dir) -> str`, `task_extract_snapshot(repo_dir) -> Callable`, `install_task_setup(repo_dir, runner_module=None) -> None`.
- Facts from swegemma 0.2.11 `harness/agent_runner.py`: `run_agent_sandbox` calls the module-level names `setup_container_wheels(docker, id, config)`, `extract_snapshot(docker, id, snapshot_path, patch_path=..., base_snapshot_path=...)`, `setup_git_exclude`, `install_editable_package(docker, id)`, `install_test_dependencies(docker, id, repo, config=...)`, `setup_workspace_test_config(docker, id, repo=...)`, `setup_baseline_commit(docker, id, 'baseline')`. `docker.exec(container_id, command)` returns an object with `exit_code`, `stdout`, `stderr`.

- [ ] **Step 1: Write the failing tests**

`tests/traces/test_environment.py`:

```python
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gemma4_agent.traces.environment import (
    SKIPPED_SETUP,
    EnvironmentSetupError,
    install_task_setup,
    relocate_command,
)


class FakeDocker:
    def __init__(self, codes: list[int]) -> None:
        self.codes = codes
        self.commands: list[str] = []

    def exec(self, container_id: str, command: str, *, timeout: int | None = None) -> Any:
        self.commands.append(command)
        return SimpleNamespace(exit_code=self.codes.pop(0), stdout="", stderr="boom")


def patched_module() -> Any:
    module = SimpleNamespace(**{name: object() for name in (*SKIPPED_SETUP, "extract_snapshot")})
    install_task_setup("/wtforms", runner_module=module)
    return module


def test_relocation_moves_the_repository_to_workspace() -> None:
    command = relocate_command("/wtforms")
    assert "rm -rf /workspace" in command
    assert "mv /wtforms /workspace" in command
    assert "ln -s /workspace /wtforms" in command
    assert "user.email" in command


def test_install_replaces_setup_steps() -> None:
    module = patched_module()
    for name in SKIPPED_SETUP:
        assert getattr(module, name)("docker", "cid", repo="x") is None
    docker = FakeDocker([0, 0])
    module.extract_snapshot(
        docker, "cid", Path("ignored.tgz"), patch_path=None, base_snapshot_path=None
    )
    assert docker.commands[0] == relocate_command("/wtforms")
    assert "rev-list" in docker.commands[1]


@pytest.mark.parametrize(
    ("codes", "message"), [([1], "relocation"), ([0, 1], "after the base commit")]
)
def test_setup_failures_raise(codes: list[int], message: str) -> None:
    module = patched_module()
    with pytest.raises(EnvironmentSetupError, match=message):
        module.extract_snapshot(FakeDocker(codes), "cid", Path("ignored.tgz"))
```

- [ ] **Step 2: Run the tests and see them fail**

Run: `uv --no-config run --locked pytest tests/traces/test_environment.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'gemma4_agent.traces.environment'`.

- [ ] **Step 3: Implement the setup patch**

`src/gemma4_agent/traces/environment.py`:

```python
import shlex
from collections.abc import Callable
from pathlib import Path
from typing import Any

from gemma4_agent.traces.verify import HISTORY_CHECK

SKIPPED_SETUP = (
    "setup_container_wheels",
    "install_editable_package",
    "install_test_dependencies",
    "setup_workspace_test_config",
)


class EnvironmentSetupError(RuntimeError):
    """The task image cannot provide a clean /workspace repository."""


def relocate_command(repo_dir: str) -> str:
    quoted = shlex.quote(repo_dir)
    return " && ".join(
        [
            "cd /",
            "rm -rf /workspace",
            f"mv {quoted} /workspace",
            f"ln -s /workspace {quoted}",
            "git config --global --add safe.directory '*'",
            "git config --global user.email swegemma@localhost",
            "git config --global user.name swegemma",
        ]
    )


def _skip(*args: Any, **kwargs: Any) -> None:
    return None


def task_extract_snapshot(repo_dir: str) -> Callable[..., None]:
    def extract(
        docker: Any,
        container_id: str,
        snapshot_path: Path,
        *,
        patch_path: Path | None = None,
        base_snapshot_path: Path | None = None,
    ) -> None:
        moved = docker.exec(container_id, relocate_command(repo_dir))
        if moved.exit_code != 0:
            raise EnvironmentSetupError("Repository relocation failed: " + str(moved.stderr))
        history = docker.exec(container_id, "cd /workspace && " + HISTORY_CHECK)
        if history.exit_code != 0:
            raise EnvironmentSetupError("Commits after the base commit are present")

    return extract


def install_task_setup(repo_dir: str, runner_module: Any = None) -> None:
    """Point swegemma's container-A setup at the repository prebuilt in the task image."""
    if runner_module is None:
        from swegemma.harness import agent_runner  # ty: ignore[unresolved-import]

        runner_module = agent_runner
    for name in SKIPPED_SETUP:
        setattr(runner_module, name, _skip)
    runner_module.extract_snapshot = task_extract_snapshot(repo_dir)
```

- [ ] **Step 4: Run the shared checks** — expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/gemma4_agent/traces/environment.py tests/traces/test_environment.py
git -c user.name=msm1rnov -c user.email=nepovtorimaria@gmail.com commit -m "Prepare container A from prebuilt task images" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 5: Budget profiles and one official-harness run

**Files:**
- Create: `src/gemma4_agent/traces/harness.py`
- Test: `tests/traces/test_harness.py`

**Interfaces:**
- Consumes: `TaskRecord`, `organizer_row` (Task 2), `install_task_setup` (Task 4), team `HttpObserver`, `L4Clock`, `install_pacing`.
- Produces: `MODEL_ALIAS`, `Profile`, `BOUNDED`, `UNBOUNDED`, `write_submission(source, target, profile)`, `Phase1Result` (fields `patch, error, tool_calls, model_calls, agent_virtual_s, model_l4_s, clock_complete, usages, http_errors`; property `command_seconds`), `compaction_prefix() -> str`, `async run_phase1(task, submission, output, port, transport=None) -> Phase1Result`.
- `run_phase1` is integration code exercised in Task 13; its unit tests cover only the pure parts.

- [ ] **Step 1: Write the failing tests**

`tests/traces/test_harness.py`:

```python
from pathlib import Path

import yaml

from gemma4_agent.traces.harness import BOUNDED, UNBOUNDED, Phase1Result, write_submission


def make_package(root: Path) -> Path:
    package = root / "package"
    (package / "configs").mkdir(parents=True)
    (package / "prompts").mkdir()
    (package / "agent.yaml").write_text("name: swe_agent\n")
    (package / "prompts/system.md").write_text("Fix the issue.\n")
    (package / "eval_config.yaml").write_text("evaluation:\n  max_time_minutes: 6.0\n")
    (package / "configs/sampling.yaml").write_text(
        "temperature: 0.2\ntop_p: 0.95\nmax_output_tokens: 8192\n"
    )
    return package


def test_profiles_match_the_spec() -> None:
    assert (BOUNDED.max_time_minutes, BOUNDED.max_tool_calls, BOUNDED.max_turns) == (6.0, 40, 60)
    assert (BOUNDED.timeout_seconds, BOUNDED.temperature) == (60, 0.2)
    assert (UNBOUNDED.max_time_minutes, UNBOUNDED.max_tool_calls, UNBOUNDED.max_turns) == (
        30.0,
        150,
        200,
    )
    assert (UNBOUNDED.timeout_seconds, UNBOUNDED.temperature) == (300, 0.6)


def test_write_submission_changes_only_budget_and_temperature(tmp_path: Path) -> None:
    source = make_package(tmp_path)
    target = tmp_path / "unbounded"
    write_submission(source, target, UNBOUNDED)
    assert yaml.safe_load((target / "eval_config.yaml").read_text()) == {
        "evaluation": {
            "max_time_minutes": 30.0,
            "max_tool_calls": 150,
            "max_turns": 200,
            "timeout_seconds": 300,
        }
    }
    sampling = yaml.safe_load((target / "configs/sampling.yaml").read_text())
    assert sampling == {"temperature": 0.6, "top_p": 0.95, "max_output_tokens": 8192}
    assert (target / "prompts/system.md").read_text() == "Fix the issue.\n"
    assert "temperature: 0.2" in (source / "configs/sampling.yaml").read_text()


def test_command_seconds_excludes_model_time() -> None:
    result = Phase1Result("", None, 3, 4, 100.0, 70.0, True, ((1, 1),), ())
    assert result.command_seconds == 30.0
```

- [ ] **Step 2: Run the tests and see them fail**

Run: `uv --no-config run --locked pytest tests/traces/test_harness.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'gemma4_agent.traces.harness'`.

- [ ] **Step 3: Implement the harness module**

`src/gemma4_agent/traces/harness.py`:

```python
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import yaml

from gemma4_agent.evaluation.http_observer import HttpObserver
from gemma4_agent.evaluation.l4_clock import L4Clock, install_pacing
from gemma4_agent.traces.environment import install_task_setup
from gemma4_agent.traces.tasks import TaskRecord, organizer_row

MODEL_ALIAS = "gemma-4-31b-it-qat-w4a16-ct"


@dataclass(frozen=True)
class Profile:
    name: str
    max_time_minutes: float
    max_tool_calls: int
    max_turns: int
    timeout_seconds: int
    temperature: float


BOUNDED = Profile("bounded", 6.0, 40, 60, 60, 0.2)
UNBOUNDED = Profile("unbounded", 30.0, 150, 200, 300, 0.6)


def write_submission(source: Path, target: Path, profile: Profile) -> None:
    """Copy a packaged agent and change only its budget and root temperature."""
    shutil.copytree(source, target)
    budget = {
        "evaluation": {
            "max_time_minutes": profile.max_time_minutes,
            "max_tool_calls": profile.max_tool_calls,
            "max_turns": profile.max_turns,
            "timeout_seconds": profile.timeout_seconds,
        }
    }
    (target / "eval_config.yaml").write_text(yaml.safe_dump(budget, sort_keys=False))
    sampling_path = target / "configs/sampling.yaml"
    sampling = yaml.safe_load(sampling_path.read_text())
    sampling["temperature"] = profile.temperature
    sampling_path.write_text(yaml.safe_dump(sampling, sort_keys=False))


@dataclass(frozen=True)
class Phase1Result:
    patch: str
    error: str | None
    tool_calls: int
    model_calls: int
    agent_virtual_s: float
    model_l4_s: float
    clock_complete: bool
    usages: tuple[tuple[int, int], ...]
    http_errors: tuple[str, ...]

    @property
    def command_seconds(self) -> float:
        return max(0.0, self.agent_virtual_s - self.model_l4_s)


def compaction_prefix() -> str:
    from google.adk.apps.llm_event_summarizer import (  # ty: ignore[unresolved-import]
        LlmEventSummarizer,
    )

    return LlmEventSummarizer._DEFAULT_PROMPT_TEMPLATE.split("{conversation_history}")[0]


async def run_phase1(
    task: TaskRecord,
    submission: Path,
    output: Path,
    port: int,
    transport: httpx.AsyncBaseTransport | None = None,
) -> Phase1Result:
    """Run container A once through the official harness; return its patch and usage."""
    from adk_submission import ModelRegistry, validate_directory  # ty: ignore[unresolved-import]
    from google.adk.agents.context_cache_config import (  # ty: ignore[unresolved-import]
        ContextCacheConfig,
    )
    from google.adk.apps._configs import EventsCompactionConfig  # ty: ignore[unresolved-import]
    from google.adk.models.lite_llm import LiteLlm  # ty: ignore[unresolved-import]
    from openai import AsyncOpenAI  # ty: ignore[unresolved-import]
    from swegemma.config import (  # ty: ignore[unresolved-import]
        EvalConfig,
        EvaluationBudget,
        HarnessLimits,
    )
    from swegemma.context import SwegemmaContext  # ty: ignore[unresolved-import]
    from swegemma.evaluate import Evaluator  # ty: ignore[unresolved-import]
    from swegemma.models import load_tasks  # ty: ignore[unresolved-import]

    output.mkdir(parents=True, exist_ok=False)
    task_file = output / "task.jsonl"
    task_file.write_text(json.dumps(organizer_row(task)) + "\n")
    swe_task = load_tasks(task_file)[0]
    snapshot = output / "snapshots" / f"{task.instance_id}.tgz"
    snapshot.parent.mkdir()
    snapshot.write_bytes(b"")
    validate_directory(submission)
    budgets = yaml.safe_load((submission / "eval_config.yaml").read_text())["evaluation"]
    sampling = yaml.safe_load((submission / "configs/sampling.yaml").read_text())
    audit = HttpObserver(output, sampling, compaction_prefix())
    if transport is None:
        http_client = audit.client()
    else:
        http_client = httpx.AsyncClient(
            transport=transport,
            timeout=1900,
            trust_env=False,
            event_hooks={"request": [audit.request], "response": [audit.response]},
        )

    class SharedProviderClient(AsyncOpenAI):
        def __deepcopy__(self, memo: dict[int, Any]) -> "SharedProviderClient":
            memo[id(self)] = self
            return self

    base_url = f"http://127.0.0.1:{port}/v1"
    provider = SharedProviderClient(
        api_key="EMPTY", base_url=base_url, http_client=http_client, timeout=1900, max_retries=0
    )
    models = ModelRegistry()
    models.register(
        MODEL_ALIAS,
        LiteLlm(
            model="openai/" + MODEL_ALIAS,
            api_base=base_url,
            api_key="EMPTY",
            client=provider,
            timeout=1900,
            num_retries=0,
        ),
    )
    clock = L4Clock()
    install_pacing(clock)
    install_task_setup(task.repo_dir)
    config = EvalConfig(
        tasks_path=task_file,
        snapshots_dir=snapshot.parent,
        results_dir=output / "evaluator",
        submission_dir=submission,
        models=models,
        budget=EvaluationBudget(
            time_minutes=budgets["max_time_minutes"],
            tool_calls=budgets["max_tool_calls"],
            turns=budgets["max_turns"],
        ),
        harness=HarnessLimits(command_timeout_seconds=budgets["timeout_seconds"]),
        sandbox="docker",
        image=task.image_name,
        display_mode="quiet",
        graph_dir=str(output / "no-graphs"),
        embeddings_dir=str(output / "no-embeddings"),
        context_cache_config=ContextCacheConfig(
            min_tokens=2048, ttl_seconds=1800, cache_intervals=10
        ),
        events_compaction_config=EventsCompactionConfig(
            compaction_interval=5, overlap_size=2, token_threshold=14336, event_retention_size=5
        ),
    )
    evaluator = Evaluator(config)
    context = SwegemmaContext(
        docker_manager=evaluator.sandbox,
        container_id="",
        problem_statement=swe_task.problem_statement,
        hints_text="",
        task=swe_task,
        repo=swe_task.repo,
        graph_dir=config.graph_dir,
        embeddings_dir=config.embeddings_dir,
        budget=config.budget,
        harness=config.harness,
    )
    try:
        patch, error, _ = await evaluator._run_agent_sandbox(
            swe_task, snapshot, 1, 1, context=context
        )
        virtual = context.agent_elapsed_seconds if context.agent_start_time is not None else 0.0
        return Phase1Result(
            patch=patch or "",
            error=error,
            tool_calls=context.tool_calls_used,
            model_calls=len(clock.calls),
            agent_virtual_s=virtual,
            model_l4_s=clock.model_l4_s,
            clock_complete=clock.complete,
            usages=tuple((call["prompt_tokens"], call["output_tokens"]) for call in clock.calls),
            http_errors=tuple(audit.errors),
        )
    finally:
        evaluator.sandbox.cleanup_all()
        await provider.close()
```

- [ ] **Step 4: Run the shared checks** — expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/gemma4_agent/traces/harness.py tests/traces/test_harness.py
git -c user.name=msm1rnov -c user.email=nepovtorimaria@gmail.com commit -m "Run container A through the official harness with budget profiles" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 6: Trajectories from the HTTP audit

**Files:**
- Create: `src/gemma4_agent/traces/trajectory.py`
- Test: `tests/traces/test_trajectory.py`

**Interfaces:**
- Produces: `REASONING_KEYS`, `COMPACTION_KIND`, `ToolCall(id, name, arguments)`, `Step(reasoning, content, tool_calls, observations)`, `Trajectory(task_id, sample_id, steps, final_text, reasoning_key="reasoning_content", usages=(), compacted=False)` with property `tool_names`, `read_jsonl(path)`, `message_text(content) -> str`, `parse_arguments(raw) -> dict`, `agent_exchanges(directory) -> tuple[list[tuple[dict, dict]], bool]`, `load_trajectory(directory, task_id, sample_id) -> Trajectory`.
- Audit format (team `HttpObserver`): `http_requests.jsonl` lines `{"request": <chat payload>, "request_kind": "agent" | "official_compaction", ...}`; `http_responses.jsonl` lines `{"request_number": n, "usage": {...}, "choices": [{"message": {...}}], ...}`; request numbers start at 1 in request-file order.

- [ ] **Step 1: Write the failing tests**

`tests/traces/test_trajectory.py`:

```python
from collections.abc import Callable
from pathlib import Path
from typing import Any

from gemma4_agent.traces.trajectory import load_trajectory, message_text, parse_arguments


def call(identifier: str, name: str, arguments: str) -> dict[str, Any]:
    return {
        "id": identifier,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def test_load_trajectory_rebuilds_actions_and_results(
    tmp_path: Path, audit: Callable[[Path, list[dict[str, Any]]], None]
) -> None:
    system = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]
    read = call("c1", "read_file", '{"filepath": "a.py"}')
    edit = call("c2", "edit_file", '{"filepath": "a.py", "old_string": "x", "new_string": "y"}')
    submit = call("c3", "submit_patch", "{}")
    turn1 = {"role": "assistant", "content": None, "tool_calls": [read]}
    turn2 = {"role": "assistant", "content": None, "tool_calls": [edit]}
    turn3 = {"role": "assistant", "content": None, "tool_calls": [submit]}
    audit(
        tmp_path,
        [
            {"request": {"messages": system}, "message": {**turn1, "reasoning_content": "look"}},
            {
                "request": {
                    "messages": [
                        *system,
                        turn1,
                        {"role": "tool", "tool_call_id": "c1", "content": "1 x"},
                    ]
                },
                "message": {**turn2, "reasoning_content": "fix"},
            },
            {
                "request": {"messages": [{"role": "user", "content": "summary"}]},
                "kind": "official_compaction",
                "message": {"role": "assistant", "content": "s"},
            },
            {
                "request": {
                    "messages": [
                        *system,
                        turn1,
                        turn2,
                        {
                            "role": "tool",
                            "tool_call_id": "c2",
                            "content": [{"type": "text", "text": "ok"}],
                        },
                    ]
                },
                "message": turn3,
            },
            {
                "request": {
                    "messages": [
                        *system,
                        turn3,
                        {"role": "tool", "tool_call_id": "c3", "content": "{}"},
                    ]
                },
                "message": {"role": "assistant", "content": "Done."},
            },
        ],
    )
    trajectory = load_trajectory(tmp_path, "t", "u1")
    assert [step.tool_calls[0].name for step in trajectory.steps] == [
        "read_file",
        "edit_file",
        "submit_patch",
    ]
    assert [step.observations for step in trajectory.steps] == [("1 x",), ("ok",), ("{}",)]
    assert trajectory.steps[1].tool_calls[0].arguments["new_string"] == "y"
    assert trajectory.steps[0].reasoning == "look"
    assert trajectory.final_text == "Done."
    assert trajectory.compacted
    assert trajectory.usages == ((100, 10), (200, 10), (400, 10), (500, 10))
    assert trajectory.tool_names == ["read_file", "edit_file", "submit_patch"]


def test_reasoning_key_follows_the_server(
    tmp_path: Path, audit: Callable[[Path, list[dict[str, Any]]], None]
) -> None:
    audit(
        tmp_path,
        [
            {
                "request": {"messages": []},
                "message": {
                    "role": "assistant",
                    "reasoning": "r",
                    "tool_calls": [call("c1", "get_status", "{}")],
                },
            },
            {
                "request": {"messages": [{"role": "tool", "tool_call_id": "c1", "content": "s"}]},
                "message": {"role": "assistant", "content": "end"},
            },
        ],
    )
    trajectory = load_trajectory(tmp_path, "t", "s")
    assert (trajectory.reasoning_key, trajectory.steps[0].reasoning) == ("reasoning", "r")


def test_message_helpers_tolerate_provider_shapes() -> None:
    assert message_text([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]) == "ab"
    assert message_text(None) == ""
    assert parse_arguments('{"a": 1}') == {"a": 1}
    assert parse_arguments("not json") == {"_raw": "not json"}
    assert parse_arguments({"a": 1}) == {"a": 1}
```

- [ ] **Step 2: Run the tests and see them fail**

Run: `uv --no-config run --locked pytest tests/traces/test_trajectory.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'gemma4_agent.traces.trajectory'`.

- [ ] **Step 3: Implement trajectory parsing**

`src/gemma4_agent/traces/trajectory.py`:

```python
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REASONING_KEYS = ("reasoning_content", "reasoning")
COMPACTION_KIND = "official_compaction"


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class Step:
    reasoning: str
    content: str
    tool_calls: tuple[ToolCall, ...]
    observations: tuple[str, ...]


@dataclass(frozen=True)
class Trajectory:
    task_id: str
    sample_id: str
    steps: tuple[Step, ...]
    final_text: str
    reasoning_key: str = "reasoning_content"
    usages: tuple[tuple[int, int], ...] = ()
    compacted: bool = False

    @property
    def tool_names(self) -> list[str]:
        return [call.name for step in self.steps for call in step.tool_calls]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return ""


def parse_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return {"_raw": raw}
    return value if isinstance(value, dict) else {"_raw": raw}


def agent_exchanges(directory: Path) -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], bool]:
    """Pair agent requests with their responses and report whether compaction ran."""
    requests = read_jsonl(directory / "http_requests.jsonl")
    responses = {
        item["request_number"]: item for item in read_jsonl(directory / "http_responses.jsonl")
    }
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    compacted = False
    for number, record in enumerate(requests, start=1):
        if record.get("request_kind") == COMPACTION_KIND:
            compacted = True
            continue
        response = responses.get(number)
        if response is not None and response.get("choices"):
            pairs.append((record["request"], response))
    return pairs, compacted


def load_trajectory(directory: Path, task_id: str, sample_id: str) -> Trajectory:
    """Rebuild agent actions and their tool results from one run's HTTP audit."""
    pairs, compacted = agent_exchanges(directory)
    steps: list[Step] = []
    usages: list[tuple[int, int]] = []
    final_text = ""
    reasoning_key = "reasoning_content"
    for index, (_, response) in enumerate(pairs):
        message = response["choices"][0]["message"]
        usage = response.get("usage") or {}
        usages.append(
            (int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0))
        )
        reasoning = ""
        for key in REASONING_KEYS:
            if message.get(key):
                reasoning_key, reasoning = key, message_text(message[key])
                break
        content = message_text(message.get("content"))
        calls = tuple(
            ToolCall(
                str(item.get("id", "")),
                item["function"]["name"],
                parse_arguments(item["function"].get("arguments")),
            )
            for item in message.get("tool_calls") or []
        )
        if not calls and index == len(pairs) - 1:
            final_text = content
            continue
        following = pairs[index + 1][0].get("messages", []) if index + 1 < len(pairs) else []
        results = {
            item.get("tool_call_id"): message_text(item.get("content"))
            for item in following
            if item.get("role") == "tool"
        }
        steps.append(Step(reasoning, content, calls, tuple(results.get(c.id, "") for c in calls)))
    return Trajectory(
        task_id, sample_id, tuple(steps), final_text, reasoning_key, tuple(usages), compacted
    )
```

- [ ] **Step 4: Run the shared checks** — expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/gemma4_agent/traces/trajectory.py tests/traces/test_trajectory.py
git -c user.name=msm1rnov -c user.email=nepovtorimaria@gmail.com commit -m "Rebuild agent trajectories from the HTTP audit" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 7: Pruning and trajectory checks (ladder levels L1 and checks)

**Files:**
- Create: `src/gemma4_agent/traces/compress.py`
- Test: `tests/traces/test_compress.py`

**Interfaces:**
- Consumes: `Step`, `ToolCall`, `Trajectory` (Task 6).
- Produces: `normalize_path`, `edited_path(call)`, `read_path(call)`, `is_inspection(call)`, `is_check(call)`, `is_failed(call, observation) -> bool`, `prune(trajectory) -> Trajectory`, `reads_before_edits(trajectory) -> bool`, `hidden_test_markers(test_patch) -> set[str]`, `mentions_hidden_tests(trajectory, test_patch) -> bool`.

- [ ] **Step 1: Write the failing tests**

`tests/traces/test_compress.py`:

```python
from itertools import count
from typing import Any

import pytest

from gemma4_agent.traces.compress import (
    hidden_test_markers,
    is_failed,
    mentions_hidden_tests,
    prune,
    reads_before_edits,
)
from gemma4_agent.traces.trajectory import Step, ToolCall, Trajectory

IDS = count()


def tool(name: str, **arguments: Any) -> ToolCall:
    return ToolCall(f"c{next(IDS)}", name, arguments)


def step(*pairs: tuple[ToolCall, str], reasoning: str = "think") -> Step:
    return Step(reasoning, "", tuple(c for c, _ in pairs), tuple(o for _, o in pairs))


def trajectory(*steps: Step, final_text: str = "Done.") -> Trajectory:
    return Trajectory("t", "u1", tuple(steps), final_text, usages=((1, 1),), compacted=True)


CORE = "wtforms/fields/core.py"


def test_prune_keeps_the_solution_path() -> None:
    source = trajectory(
        step(
            (tool("run_command", command="grep -rn render_flag ."), f"{CORE}:10: def render_flag")
        ),
        step((tool("run_command", command="ls docs"), "index.rst conf.py")),
        step((tool("read_file", filepath=CORE), "10 def render_flag(self):\n11     return False")),
        step(
            (
                tool(
                    "edit_file",
                    filepath=f"/workspace/{CORE}",
                    old_string="return Fals",
                    new_string="return None",
                ),
                "Error: old_string not found",
            )
        ),
        step(
            (
                tool(
                    "edit_file",
                    filepath=f"/workspace/{CORE}",
                    old_string="return False",
                    new_string="return None",
                ),
                "Edited.",
            )
        ),
        step((tool("read_file", filepath=CORE), "10 def render_flag(self):\n11     return None")),
        step((tool("get_status"), '{"remaining": 10}')),
        Step("hmm", "Let me think.", (), ()),
        step((tool("run_command", command="pytest tests/test_fields.py -q"), "1 failed")),
        step((tool("run_command", command="pytest tests/test_fields.py -q"), "1 passed")),
        step((tool("submit_patch"), '{"patch_size": 10}')),
        step((tool("read_file", filepath=CORE), "after submit")),
    )
    pruned = prune(source)
    assert [s.tool_calls[0].name for s in pruned.steps] == [
        "run_command",
        "read_file",
        "edit_file",
        "run_command",
        "submit_patch",
    ]
    assert pruned.steps[2].observations == ("Edited.",)
    assert pruned.steps[3].observations == ("1 passed",)
    assert (pruned.usages, pruned.compacted, pruned.final_text) == ((), False, "Done.")
    assert reads_before_edits(pruned)


def test_identical_reads_without_state_change_collapse() -> None:
    read = tool("read_file", filepath=CORE)
    again = ToolCall("other", "read_file", {"filepath": CORE})
    source = trajectory(
        step((read, "1 x")),
        step((again, "1 x")),
        step((tool("edit_file", filepath=CORE, old_string="x", new_string="y"), "Edited.")),
    )
    pruned = prune(source)
    assert [s.tool_calls[0].name for s in pruned.steps] == ["read_file", "edit_file"]
    assert pruned.steps[0].tool_calls[0].id == read.id


@pytest.mark.parametrize(
    ("name", "observation", "failed"),
    [
        ("edit_file", "Error: old_string not found in file", True),
        ("read_file", '"Error: file does not exist"', True),
        ("run_command", '{"exit_code": 1, "stdout": "FAILED"}', False),
        ("run_command", "Unknown tool: search", True),
        ("read_file", "1 import os", False),
        ("write_file", '{"status": "error", "message": "denied"}', True),
    ],
)
def test_failed_call_detection(name: str, observation: str, failed: bool) -> None:
    assert is_failed(tool(name), observation) is failed


def test_edit_without_read_is_detected() -> None:
    blind = trajectory(
        step((tool("edit_file", filepath=CORE, old_string="a", new_string="b"), "Edited."))
    )
    created = trajectory(
        step((tool("write_file", filepath="pkg/new.py", content="x = 1\n"), "Written."))
    )
    via_shell = trajectory(
        step((tool("run_command", command=f"sed -n 1,40p {CORE}"), "x")),
        step((tool("edit_file", filepath=f"./{CORE}", old_string="a", new_string="b"), "Edited.")),
    )
    assert not reads_before_edits(blind)
    assert reads_before_edits(created)
    assert reads_before_edits(via_shell)


NEW_TEST_FILE = (
    "diff --git a/tests/test_new.py b/tests/test_new.py\nnew file mode 100644\n"
    "--- /dev/null\n+++ b/tests/test_new.py\n@@ -0,0 +1,2 @@\n+def test_brand_new():\n+    pass\n"
)
EXISTING_TEST_FILE = (
    "diff --git a/tests/test_fields.py b/tests/test_fields.py\n--- a/tests/test_fields.py\n"
    "+++ b/tests/test_fields.py\n@@ -1 +1,3 @@\n+def test_flags_none():\n+    pass\n"
)


def test_hidden_markers_are_new_tests_only() -> None:
    assert hidden_test_markers(NEW_TEST_FILE) == {"test_brand_new", "test_new.py"}
    assert hidden_test_markers(EXISTING_TEST_FILE) == {"test_flags_none"}


def test_mentions_of_hidden_tests_are_flagged() -> None:
    leaked = trajectory(step((tool("get_status"), "{}"), reasoning="test_flags_none should pass"))
    visible = trajectory(step((tool("get_status"), "{}"), reasoning="see tests/test_fields.py"))
    assert mentions_hidden_tests(leaked, EXISTING_TEST_FILE)
    assert not mentions_hidden_tests(visible, EXISTING_TEST_FILE)
```

- [ ] **Step 2: Run the tests and see them fail**

Run: `uv --no-config run --locked pytest tests/traces/test_compress.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'gemma4_agent.traces.compress'`.

- [ ] **Step 3: Implement pruning and checks**

`src/gemma4_agent/traces/compress.py`:

```python
import json
import re
from dataclasses import replace
from pathlib import PurePosixPath

from gemma4_agent.traces.trajectory import Step, ToolCall, Trajectory

EDIT_TOOLS = frozenset({"edit_file", "write_file"})
INSPECTION_TOOLS = frozenset(
    {"read_file", "get_code_neighbors", "search_similar_code", "get_code_subgraph"}
)
READ_COMMAND = re.compile(
    r"(?:^|&&|;)\s*(?:cat|head|tail|nl|sed\s+-n\s+\S+)\s+(?:-\S+\s+)*([\w./-]+)"
)
SEARCH_COMMAND = re.compile(
    r"^\s*(?:cd\s+\S+\s*&&\s*)?(?:grep|rg|git\s+grep|git\s+log|find|ls|cat|head|tail|nl|wc|tree|sed\s+-n)\b"
)
CHECK_COMMAND = re.compile(r"\bpytest\b|\bpython3?\s+(?:-m\s+pytest|-c|\S+\.py)")
PATH_TOKEN = re.compile(r"[\w.-]+(?:/[\w.-]+)*\.(?:py|pyi|cfg|toml|txt|md|rst|json|yaml|yml|ini)\b")
IDENTIFIER = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{3,}\b")
STOPWORDS = frozenset(
    {
        "self",
        "return",
        "import",
        "from",
        "None",
        "True",
        "False",
        "class",
        "pass",
        "raise",
        "with",
        "assert",
        "print",
        "else",
        "elif",
        "while",
        "lambda",
        "yield",
        "async",
        "await",
        "test",
        "tests",
        "value",
        "name",
        "data",
        "args",
        "kwargs",
        "type",
        "this",
        "that",
        "file",
        "line",
        "error",
        "workspace",
    }
)
FAILED_PREFIXES = ("error", "invalid", "unknown tool", "failed")
NEW_FILE = re.compile(r"^--- /dev/null\n\+\+\+ b/(\S+)", re.MULTILINE)
ADDED_TEST = re.compile(r"^\+\s*(?:async\s+)?def\s+(test_\w+)", re.MULTILINE)
REMOVED_TEST = re.compile(r"^-\s*(?:async\s+)?def\s+(test_\w+)", re.MULTILINE)


def normalize_path(path: str) -> str:
    path = path.strip()
    for prefix in ("/workspace/", "workspace/", "./"):
        if path.startswith(prefix):
            path = path[len(prefix) :]
    return path


def _command(call: ToolCall) -> str:
    return str(call.arguments.get("command", ""))


def edited_path(call: ToolCall) -> str | None:
    target = call.arguments.get("filepath")
    return normalize_path(target) if call.name in EDIT_TOOLS and isinstance(target, str) else None


def read_path(call: ToolCall) -> str | None:
    target = call.arguments.get("filepath")
    if call.name == "read_file" and isinstance(target, str):
        return normalize_path(target)
    if call.name == "run_command" and (match := READ_COMMAND.search(_command(call))):
        return normalize_path(match.group(1))
    return None


def is_inspection(call: ToolCall) -> bool:
    if call.name in INSPECTION_TOOLS:
        return True
    return call.name == "run_command" and bool(SEARCH_COMMAND.match(_command(call)))


def is_check(call: ToolCall) -> bool:
    return call.name == "run_command" and bool(CHECK_COMMAND.search(_command(call)))


def is_failed(call: ToolCall, observation: str) -> bool:
    """Calls that changed nothing because the tool rejected them."""
    text = observation.strip()
    try:
        parsed = json.loads(text)
    except ValueError:
        parsed = None
    if isinstance(parsed, str):
        text = parsed.strip()
    if isinstance(parsed, dict):
        if str(parsed.get("status", "")).lower() in {"error", "failed"}:
            return True
        if parsed.get("error") and call.name != "run_command":
            return True
        text = str(parsed.get("output") or parsed.get("result") or text)
    lowered = text.lower()
    if call.name == "run_command":
        return lowered.startswith(("unknown tool", "invalid"))
    if call.name == "edit_file" and ("not found" in lowered or "no match" in lowered):
        return True
    return lowered.startswith(FAILED_PREFIXES)


def _tokens(text: str) -> set[str]:
    tokens = {word for word in IDENTIFIER.findall(text) if word not in STOPWORDS}
    for path in PATH_TOKEN.findall(text):
        tokens |= {path, normalize_path(path), PurePosixPath(path).name}
    return tokens


def _signature(call: ToolCall) -> str:
    return call.name + json.dumps(call.arguments, sort_keys=True)


def _until_submit(steps: list[Step]) -> list[Step]:
    for index, step in enumerate(steps):
        if any(call.name == "submit_patch" for call in step.tool_calls):
            return steps[: index + 1]
    return steps


def _without_repeats(steps: list[Step]) -> list[Step]:
    kept: list[Step] = []
    seen: set[tuple[str, str]] = set()
    for step in steps:
        if not all(is_inspection(call) for call in step.tool_calls):
            seen.clear()
            kept.append(step)
            continue
        keys = {(_signature(c), o) for c, o in zip(step.tool_calls, step.observations, strict=True)}
        if keys <= seen:
            continue
        seen |= keys
        kept.append(step)
    return kept


def _last_check_only(steps: list[Step]) -> list[Step]:
    last_edit = max(
        (i for i, s in enumerate(steps) if any(c.name in EDIT_TOOLS for c in s.tool_calls)),
        default=-1,
    )
    checks = [
        i for i, s in enumerate(steps) if i > last_edit and all(is_check(c) for c in s.tool_calls)
    ]
    dropped = set(checks[:-1])
    return [step for index, step in enumerate(steps) if index not in dropped]


def _without_dead_ends(steps: list[Step]) -> list[Step]:
    kept: list[Step] = []
    later_tokens: set[str] = set()
    later_edits: set[str] = set()
    for step in reversed(steps):
        if all(is_inspection(call) for call in step.tool_calls):
            protected = any(read_path(call) in later_edits for call in step.tool_calls)
            found = set().union(*(_tokens(o) for o in step.observations))
            if not protected and not found & later_tokens:
                continue
        kept.append(step)
        for call in step.tool_calls:
            later_tokens |= _tokens(json.dumps(call.arguments, sort_keys=True))
            if path := edited_path(call):
                later_edits.add(path)
    return list(reversed(kept))


def prune(trajectory: Trajectory) -> Trajectory:
    """Ladder level L1: deterministic removal of actions that do not lead to the patch."""
    steps = _until_submit(list(trajectory.steps))
    steps = [s for s in steps if s.tool_calls]
    steps = [s for s in steps if not all(c.name == "get_status" for c in s.tool_calls)]
    steps = [
        s
        for s in steps
        if not all(is_failed(c, o) for c, o in zip(s.tool_calls, s.observations, strict=True))
    ]
    steps = _without_dead_ends(_last_check_only(_without_repeats(steps)))
    return replace(trajectory, steps=tuple(steps), usages=(), compacted=False)


def reads_before_edits(trajectory: Trajectory) -> bool:
    """Every edit_file target was read earlier; write_file may create new files."""
    read: set[str] = set()
    for step in trajectory.steps:
        for call in step.tool_calls:
            if path := read_path(call):
                read.add(path)
            if call.name == "edit_file" and edited_path(call) not in read:
                return False
    return True


def hidden_test_markers(test_patch: str) -> set[str]:
    names = set(ADDED_TEST.findall(test_patch)) - set(REMOVED_TEST.findall(test_patch))
    return names | {PurePosixPath(path).name for path in NEW_FILE.findall(test_patch)}


def mentions_hidden_tests(trajectory: Trajectory, test_patch: str) -> bool:
    markers = hidden_test_markers(test_patch)
    text = " ".join(f"{s.reasoning} {s.content}" for s in trajectory.steps) + trajectory.final_text
    return any(marker in text for marker in markers)
```

Run `uv --no-config run --locked ruff format src/gemma4_agent/traces/compress.py` once after writing it so the STOPWORDS literal takes the formatter's layout.

- [ ] **Step 4: Run the shared checks** — expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/gemma4_agent/traces/compress.py tests/traces/test_compress.py
git -c user.name=msm1rnov -c user.email=nepovtorimaria@gmail.com commit -m "Prune trajectories and check read-before-edit and hidden-test mentions" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 8: Thought shortening (ladder level L2)

**Files:**
- Modify: `src/gemma4_agent/traces/compress.py`
- Test: `tests/traces/test_compress.py` (append)

**Interfaces:**
- Consumes: `MODEL_ALIAS` (Task 5).
- Produces: `RewriteRequest(problem_statement, history, reasoning, next_action)`, `REWRITE_INSTRUCTION`, `rewrite_requests(trajectory, problem_statement) -> list[RewriteRequest]`, `shorten_reasoning(trajectory, problem_statement, rewrite) -> Trajectory`, `rewrite_messages(request) -> list[dict[str, str]]`, `gemma_rewriter(port, *, max_tokens=120) -> Callable[[RewriteRequest], str]`.

- [ ] **Step 1: Append the failing tests**

Append to `tests/traces/test_compress.py` (and extend its import of `gemma4_agent.traces.compress` with `RewriteRequest, rewrite_messages, shorten_reasoning`):

```python
def test_shorten_reasoning_uses_only_earlier_context() -> None:
    source = trajectory(
        step((tool("read_file", filepath=CORE), "11 return False"), reasoning="long " * 50),
        step((tool("submit_patch"), "{}"), reasoning=""),
    )
    seen: list[RewriteRequest] = []

    def rewrite(request: RewriteRequest) -> str:
        seen.append(request)
        return " short "

    shortened = shorten_reasoning(source, "Flags should return None.", rewrite)
    assert [s.reasoning for s in shortened.steps] == ["short", ""]
    assert len(seen) == 1
    assert seen[0].history == ""
    assert '"read_file"' in seen[0].next_action
    assert seen[0].problem_statement == "Flags should return None."


def test_rewrite_messages_carry_issue_history_and_action() -> None:
    request = RewriteRequest(
        "Issue text", "ACTION read_file", "original", '[{"name": "edit_file"}]'
    )
    messages = rewrite_messages(request)
    assert messages[0]["role"] == "system"
    assert "Issue text" in messages[1]["content"]
    assert "original" in messages[1]["content"]
    assert "edit_file" in messages[1]["content"]
```

- [ ] **Step 2: Run the tests and see them fail**

Run: `uv --no-config run --locked pytest tests/traces/test_compress.py -q`
Expected: FAIL with `ImportError: cannot import name 'RewriteRequest'`.

- [ ] **Step 3: Implement shortening**

Add to `src/gemma4_agent/traces/compress.py` (imports at the top: `from collections.abc import Callable`, `from dataclasses import dataclass, replace`, `import httpx`, `from gemma4_agent.traces.harness import MODEL_ALIAS`):

```python
MAX_RESULT_CHARS = 1500
REWRITE_INSTRUCTION = (
    "You shorten the private reasoning of a coding agent. Using only the issue, the actions "
    "and results so far and the original reasoning, write at most three sentences (under 80 "
    "tokens) that justify the next action. Do not mention anything the agent has not seen yet. "
    "Output only the sentences."
)


@dataclass(frozen=True)
class RewriteRequest:
    problem_statement: str
    history: str
    reasoning: str
    next_action: str


def rewrite_requests(trajectory: Trajectory, problem_statement: str) -> list[RewriteRequest]:
    requests: list[RewriteRequest] = []
    history: list[str] = []
    for step in trajectory.steps:
        action = json.dumps([{"name": c.name, "arguments": c.arguments} for c in step.tool_calls])
        requests.append(
            RewriteRequest(problem_statement, "\n".join(history), step.reasoning, action)
        )
        for call, result in zip(step.tool_calls, step.observations, strict=True):
            arguments = json.dumps(call.arguments)[:500]
            history.append(f"ACTION {call.name} {arguments}\nRESULT {result[:MAX_RESULT_CHARS]}")
    return requests


def shorten_reasoning(
    trajectory: Trajectory, problem_statement: str, rewrite: Callable[[RewriteRequest], str]
) -> Trajectory:
    """Ladder level L2: replace each thought with a short rationale for the same action."""
    steps = tuple(
        replace(step, reasoning=rewrite(request).strip()) if step.reasoning else step
        for step, request in zip(
            trajectory.steps, rewrite_requests(trajectory, problem_statement), strict=True
        )
    )
    return replace(trajectory, steps=steps)


def rewrite_messages(request: RewriteRequest) -> list[dict[str, str]]:
    history = request.history[-12000:] or "(nothing yet)"
    return [
        {"role": "system", "content": REWRITE_INSTRUCTION},
        {
            "role": "user",
            "content": (
                f"Issue:\n{request.problem_statement}\n\nSo far:\n{history}\n\n"
                f"Original reasoning:\n{request.reasoning}\n\nNext action:\n{request.next_action}"
            ),
        },
    ]


def gemma_rewriter(port: int, *, max_tokens: int = 120) -> Callable[[RewriteRequest], str]:
    def rewrite(request: RewriteRequest) -> str:
        response = httpx.post(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            json={
                "model": MODEL_ALIAS,
                "messages": rewrite_messages(request),
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=300,
            trust_env=False,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"] or ""

    return rewrite
```

- [ ] **Step 4: Run the shared checks** — expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/gemma4_agent/traces/compress.py tests/traces/test_compress.py
git -c user.name=msm1rnov -c user.email=nepovtorimaria@gmail.com commit -m "Shorten thoughts without hindsight for ladder level L2" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 9: Scripted model transport

**Files:**
- Create: `src/gemma4_agent/traces/scripted_model.py`
- Test: `tests/traces/test_scripted_model.py`

**Interfaces:**
- Consumes: `MODEL_ALIAS` (Task 5).
- Produces: `Counter = Callable[[dict[str, Any]], Awaitable[int]]`, `ScriptedModel(messages, count_prompt, count_completion, compaction_prefix, served=0, errors=[])` with `async handle(request) -> httpx.Response`, property `complete` (no errors and at most the closing text unused), `transport() -> httpx.MockTransport`; `vllm_counters(port) -> tuple[Counter, Counter]`.

- [ ] **Step 1: Write the failing tests**

`tests/traces/test_scripted_model.py`:

```python
import asyncio
from typing import Any

import httpx

from gemma4_agent.traces.scripted_model import ScriptedModel

CALL = {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
SCRIPT = [
    {"role": "assistant", "content": None, "tool_calls": [CALL]},
    {"role": "assistant", "content": "done"},
]


async def seven(_: dict[str, Any]) -> int:
    return 7


def exchange(model: ScriptedModel, histories: list[list[dict[str, Any]]]) -> list[httpx.Response]:
    async def scenario() -> list[httpx.Response]:
        async with httpx.AsyncClient(
            transport=model.transport(), base_url="http://scripted"
        ) as client:
            return [
                await client.post("/v1/chat/completions", json={"model": "m", "messages": history})
                for history in histories
            ]

    return asyncio.run(scenario())


def test_serves_messages_in_order() -> None:
    model = ScriptedModel(SCRIPT, seven, seven, "SUMMARIZE:")
    first, second = exchange(
        model,
        [
            [{"role": "user", "content": "task"}],
            [
                {"role": "user", "content": "task"},
                SCRIPT[0],
                {"role": "tool", "tool_call_id": "c1", "content": "x"},
            ],
        ],
    )
    assert first.json()["choices"][0]["finish_reason"] == "tool_calls"
    assert first.json()["usage"] == {"prompt_tokens": 7, "completion_tokens": 7, "total_tokens": 14}
    assert second.json()["choices"][0]["message"]["content"] == "done"
    assert model.complete


def test_unused_closing_text_still_completes() -> None:
    model = ScriptedModel(SCRIPT, seven, seven, "SUMMARIZE:")
    exchange(model, [[{"role": "user", "content": "task"}]])
    assert model.complete


def test_unexpected_history_is_rejected() -> None:
    model = ScriptedModel(SCRIPT, seven, seven, "SUMMARIZE:")
    (response,) = exchange(model, [[{"role": "user", "content": "t"}, SCRIPT[0]]])
    assert response.status_code == 400
    assert not model.complete
    assert model.errors == ["expected 0 prior assistant messages, got 1"]


def test_compaction_and_exhaustion_are_rejected() -> None:
    model = ScriptedModel([], seven, seven, "SUMMARIZE:")
    compaction, exhausted = exchange(
        model,
        [[{"role": "user", "content": "SUMMARIZE: events"}], [{"role": "user", "content": "t"}]],
    )
    assert (compaction.status_code, exhausted.status_code) == (400, 400)
    assert model.errors == ["compaction request", "script exhausted"]
```

- [ ] **Step 2: Run the tests and see them fail**

Run: `uv --no-config run --locked pytest tests/traces/test_scripted_model.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'gemma4_agent.traces.scripted_model'`.

- [ ] **Step 3: Implement the scripted model**

`src/gemma4_agent/traces/scripted_model.py`:

```python
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from gemma4_agent.traces.harness import MODEL_ALIAS

Counter = Callable[[dict[str, Any]], Awaitable[int]]


@dataclass
class ScriptedModel:
    """Answer harness requests with prepared assistant messages, in order."""

    messages: list[dict[str, Any]]
    count_prompt: Counter
    count_completion: Counter
    compaction_prefix: str
    served: int = 0
    errors: list[str] = field(default_factory=list)

    async def handle(self, request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        history = payload.get("messages", [])
        if any(
            isinstance(item.get("content"), str)
            and item["content"].startswith(self.compaction_prefix)
            for item in history
        ):
            return self._reject("compaction request")
        prior = sum(item.get("role") == "assistant" for item in history)
        if prior != self.served:
            return self._reject(f"expected {self.served} prior assistant messages, got {prior}")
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

    def _reject(self, reason: str) -> httpx.Response:
        self.errors.append(reason)
        return httpx.Response(
            400,
            json={
                "error": {"message": "scripted replay: " + reason, "type": "invalid_request_error"}
            },
        )

    @property
    def complete(self) -> bool:
        """The closing text may stay unused when the harness stops right after submit_patch."""
        return not self.errors and self.served >= len(self.messages) - 1

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)


def vllm_counters(port: int) -> tuple[Counter, Counter]:
    """Count tokens with the served Gemma tokenizer and chat template."""
    url = f"http://127.0.0.1:{port}/tokenize"

    async def tokenize(body: dict[str, Any]) -> int:
        async with httpx.AsyncClient(trust_env=False, timeout=120) as client:
            response = await client.post(url, json={"model": MODEL_ALIAS, **body})
            response.raise_for_status()
            return int(response.json()["count"])

    async def prompt(payload: dict[str, Any]) -> int:
        return await tokenize(
            {
                "messages": payload["messages"],
                "tools": payload.get("tools"),
                "add_generation_prompt": True,
            }
        )

    async def completion(message: dict[str, Any]) -> int:
        text = "".join(
            str(message.get(key) or "") for key in ("reasoning_content", "reasoning", "content")
        )
        text += json.dumps(message.get("tool_calls") or [])
        return await tokenize({"prompt": text, "add_special_tokens": False})

    return prompt, completion
```

- [ ] **Step 4: Run the shared checks** — expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/gemma4_agent/traces/scripted_model.py tests/traces/test_scripted_model.py
git -c user.name=msm1rnov -c user.email=nepovtorimaria@gmail.com commit -m "Serve prepared assistant messages through a scripted transport" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 10: Replay, acceptance and the compression ladder

**Files:**
- Create: `src/gemma4_agent/traces/replay.py`, `src/gemma4_agent/traces/ladder.py`
- Test: `tests/traces/test_replay.py`, `tests/traces/test_ladder.py`

**Interfaces:**
- Consumes: Tasks 1, 3, 5, 6, 7, 8, 9.
- Produces (`replay.py`): `FALLBACK_FINAL_TEXT`, `scripted_messages(trajectory) -> list[dict]`, `Acceptance(accepted, reasons)`, `acceptance(*, replay_complete, resolved, cost, trajectory, test_patch, limits=DEFAULT_LIMITS) -> Acceptance`, `async replay(task, trajectory, submission, output, port) -> tuple[Phase1Result, ScriptedModel]`.
- Produces (`ladder.py`): `ladder_variants(trajectory, problem_statement, rewrite) -> Iterator[tuple[str, Trajectory]]`, `native_reasons(task, run, audit) -> list[str]`, `best_unbounded(runs: dict[str, dict]) -> str | None`, `climb(task, rollout_dir, sample, workdir, submission, port, rewrite) -> dict`.
- Run records (written by Task 11): `{"status": "rollout_done", "resolved": bool, "cost": asdict(TraceCost), ...}`.

- [ ] **Step 1: Write the failing tests**

`tests/traces/test_replay.py`:

```python
import json

from gemma4_agent.traces.cost import trace_cost
from gemma4_agent.traces.replay import FALLBACK_FINAL_TEXT, acceptance, scripted_messages
from gemma4_agent.traces.trajectory import Step, ToolCall, Trajectory

READ = ToolCall("c1", "read_file", {"filepath": "a.py"})
EDIT = ToolCall("c2", "edit_file", {"filepath": "a.py", "old_string": "x", "new_string": "y"})
STEPS = (Step("look", "", (READ,), ("1 x",)), Step("", "", (EDIT,), ("Edited.",)))
FITS = trace_cost([(8000, 500)] * 3, 2, 10.0, compacted=False)


def test_scripted_messages_rebuild_provider_replies() -> None:
    messages = scripted_messages(Trajectory("t", "s", STEPS, "", reasoning_key="reasoning"))
    assert messages[0]["reasoning"] == "look"
    assert "reasoning" not in messages[1]
    assert json.loads(messages[1]["tool_calls"][0]["function"]["arguments"]) == EDIT.arguments
    assert messages[-1] == {"role": "assistant", "content": FALLBACK_FINAL_TEXT}


def test_acceptance_requires_every_criterion() -> None:
    good = Trajectory("t", "s", STEPS, "Done.")
    assert acceptance(
        replay_complete=True, resolved=True, cost=FITS, trajectory=good, test_patch=""
    ).accepted
    blind = Trajectory("t", "s", STEPS[1:], "Done.")
    leaking = Trajectory(
        "t", "s", (Step("test_hidden passes", "", (READ,), ("1",)), *STEPS[1:]), "Done."
    )
    slow = trace_cost([(30000, 11000)], 2, 10.0, compacted=False)
    result = acceptance(
        replay_complete=False, resolved=False, cost=slow, trajectory=blind, test_patch=""
    )
    assert result.reasons == (
        "replay_failed",
        "verify_failed",
        "budget_l4_seconds",
        "budget_context",
        "edit_without_read",
    )
    leaked = acceptance(
        replay_complete=True,
        resolved=True,
        cost=FITS,
        trajectory=leaking,
        test_patch="+def test_hidden():\n",
    )
    assert leaked.reasons == ("hidden_test_mention",)
```

`tests/traces/test_ladder.py`:

```python
from dataclasses import asdict
from typing import Any

from gemma4_agent.traces.cost import trace_cost
from gemma4_agent.traces.ladder import best_unbounded, ladder_variants
from gemma4_agent.traces.trajectory import Step, ToolCall, Trajectory


def run(seconds: float, resolved: bool) -> dict[str, Any]:
    cost = trace_cost([], 0, seconds, compacted=False)
    return {"status": "rollout_done", "resolved": resolved, "cost": asdict(cost)}


def test_best_unbounded_prefers_the_cheapest_success() -> None:
    runs = {
        "bounded": run(10, True),
        "u1": run(500, True),
        "u2": run(300, True),
        "u3": run(100, False),
    }
    assert best_unbounded(runs) == "u2"
    assert best_unbounded({"bounded": run(10, True), "u1": run(5, False)}) is None


def test_ladder_computes_l2_lazily() -> None:
    calls: list[str] = []
    step = Step("long thought", "", (ToolCall("c1", "submit_patch", {}),), ("{}",))
    source = Trajectory("t", "s", (step,), "Done.")

    def rewrite(_: object) -> str:
        calls.append("rewrite")
        return "short"

    variants = ladder_variants(source, "issue", rewrite)
    assert next(variants)[0] == "L0"
    assert next(variants)[0] == "L1"
    assert calls == []
    level, shortened = next(variants)
    assert (level, shortened.steps[0].reasoning, calls) == ("L2", "short", ["rewrite"])
```

- [ ] **Step 2: Run the tests and see them fail**

Run: `uv --no-config run --locked pytest tests/traces/test_replay.py tests/traces/test_ladder.py -q`
Expected: FAIL with `ModuleNotFoundError` for `replay` and `ladder`.

- [ ] **Step 3: Implement replay and acceptance**

`src/gemma4_agent/traces/replay.py`:

```python
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gemma4_agent.traces.compress import mentions_hidden_tests, reads_before_edits
from gemma4_agent.traces.cost import DEFAULT_LIMITS, BudgetLimits, TraceCost, budget_violations
from gemma4_agent.traces.harness import Phase1Result, compaction_prefix, run_phase1
from gemma4_agent.traces.scripted_model import ScriptedModel, vllm_counters
from gemma4_agent.traces.tasks import TaskRecord
from gemma4_agent.traces.trajectory import Trajectory

FALLBACK_FINAL_TEXT = "The fix is implemented and the patch is submitted."


def scripted_messages(trajectory: Trajectory) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    for step in trajectory.steps:
        message: dict[str, Any] = {
            "role": "assistant",
            "content": step.content or None,
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
                }
                for call in step.tool_calls
            ],
        }
        if step.reasoning:
            message[trajectory.reasoning_key] = step.reasoning
        messages.append(message)
    messages.append({"role": "assistant", "content": trajectory.final_text or FALLBACK_FINAL_TEXT})
    return messages


@dataclass(frozen=True)
class Acceptance:
    accepted: bool
    reasons: tuple[str, ...]


def acceptance(
    *,
    replay_complete: bool,
    resolved: bool,
    cost: TraceCost,
    trajectory: Trajectory,
    test_patch: str,
    limits: BudgetLimits = DEFAULT_LIMITS,
) -> Acceptance:
    reasons = [] if replay_complete else ["replay_failed"]
    if not resolved:
        reasons.append("verify_failed")
    reasons.extend("budget_" + name for name in budget_violations(cost, limits))
    if not reads_before_edits(trajectory):
        reasons.append("edit_without_read")
    if mentions_hidden_tests(trajectory, test_patch):
        reasons.append("hidden_test_mention")
    return Acceptance(not reasons, tuple(reasons))


async def replay(
    task: TaskRecord, trajectory: Trajectory, submission: Path, output: Path, port: int
) -> tuple[Phase1Result, ScriptedModel]:
    """Re-execute fixed model actions through the official harness and real tools."""
    count_prompt, count_completion = vllm_counters(port)
    model = ScriptedModel(
        scripted_messages(trajectory), count_prompt, count_completion, compaction_prefix()
    )
    result = await run_phase1(task, submission, output, port, transport=model.transport())
    return result, model
```

- [ ] **Step 4: Implement the ladder**

`src/gemma4_agent/traces/ladder.py`:

```python
import asyncio
from collections.abc import Callable, Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any

from gemma4_agent.traces.compress import (
    RewriteRequest,
    mentions_hidden_tests,
    prune,
    reads_before_edits,
    shorten_reasoning,
)
from gemma4_agent.traces.cost import TraceCost, budget_violations, trace_cost
from gemma4_agent.traces.replay import acceptance, replay
from gemma4_agent.traces.tasks import TaskRecord
from gemma4_agent.traces.trajectory import Trajectory, agent_exchanges, load_trajectory
from gemma4_agent.traces.verify import verify_patch


def ladder_variants(
    trajectory: Trajectory, problem_statement: str, rewrite: Callable[[RewriteRequest], str]
) -> Iterator[tuple[str, Trajectory]]:
    yield "L0", trajectory
    pruned = prune(trajectory)
    yield "L1", pruned
    yield "L2", shorten_reasoning(pruned, problem_statement, rewrite)


def native_reasons(task: TaskRecord, run: dict[str, Any], audit: Path) -> list[str]:
    """Reasons the bounded run cannot be used without replay."""
    trajectory = load_trajectory(audit, task.instance_id, "bounded")
    reasons = [] if run["resolved"] else ["verify_failed"]
    reasons.extend("budget_" + name for name in budget_violations(TraceCost(**run["cost"])))
    if not reads_before_edits(trajectory):
        reasons.append("edit_without_read")
    if mentions_hidden_tests(trajectory, task.test_patch):
        reasons.append("hidden_test_mention")
    return reasons


def best_unbounded(runs: dict[str, dict[str, Any]]) -> str | None:
    solved = [
        (TraceCost(**record["cost"]).l4_seconds, sample)
        for sample, record in runs.items()
        if sample != "bounded" and record["resolved"]
    ]
    return min(solved)[1] if solved else None


def climb(
    task: TaskRecord,
    rollout_dir: Path,
    sample: str,
    workdir: Path,
    submission: Path,
    port: int,
    rewrite: Callable[[RewriteRequest], str],
) -> dict[str, Any]:
    """Try L0, L1 and L2 of one successful run until a replay is accepted."""
    source = load_trajectory(rollout_dir / sample / "audit", task.instance_id, sample)
    attempts: list[dict[str, Any]] = []
    previous: Trajectory | None = None
    for level, variant in ladder_variants(source, task.problem_statement, rewrite):
        if previous is not None and variant.steps == previous.steps:
            continue
        previous = variant
        output = workdir / level
        result, model = asyncio.run(replay(task, variant, submission, output / "audit", port))
        verification = verify_patch(task, result.patch, output / "verify")
        _, compacted = agent_exchanges(output / "audit")
        cost = trace_cost(
            list(result.usages), result.tool_calls, result.command_seconds, compacted=compacted
        )
        verdict = acceptance(
            replay_complete=model.complete and result.error is None,
            resolved=verification.resolved,
            cost=cost,
            trajectory=variant,
            test_patch=task.test_patch,
        )
        attempts.append(
            {
                "level": level,
                "reasons": list(verdict.reasons),
                "cost": asdict(cost),
                "script_errors": model.errors,
                "harness_error": result.error,
            }
        )
        if verdict.accepted:
            return {
                "status": "accepted",
                "level": level,
                "sample": sample,
                "audit": str(output / "audit"),
                "cost_after": asdict(cost),
                "attempts": attempts,
            }
    return {"status": "not_fit", "sample": sample, "attempts": attempts}
```

- [ ] **Step 5: Run the shared checks** — expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add src/gemma4_agent/traces/replay.py src/gemma4_agent/traces/ladder.py tests/traces/test_replay.py tests/traces/test_ladder.py
git -c user.name=msm1rnov -c user.email=nepovtorimaria@gmail.com commit -m "Replay compressed trajectories and climb the compression ladder" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 11: Jobs, resumable pool, export and report

**Files:**
- Create: `src/gemma4_agent/traces/jobs.py`, `src/gemma4_agent/traces/pool.py`, `src/gemma4_agent/traces/export.py`, `src/gemma4_agent/traces/report.py`
- Test: `tests/traces/test_jobs.py`, `tests/traces/test_export.py`, `tests/traces/test_report.py`

**Interfaces:**
- Produces (`jobs.py`): `Job(kind, task_id, sample, port, campaign, submission)` with property `directory`, `write_status(directory, record) -> dict`, `read_status(directory) -> dict | None`, `run_job(job) -> dict`.
- Produces (`pool.py`): `pending(jobs, *, retry_errors=False) -> list[Job]`, `run_pool(jobs, worker, *, max_workers) -> list[Any]`.
- Produces (`export.py`): `EXPORT_FIELDS`, `final_conversation(audit) -> tuple[list[dict], list[dict]]`, `package_digest(directory) -> str`, `export_row(**fields) -> dict`.
- Produces (`report.py`): `funnel(statuses) -> dict[str, int]`, `headroom(bounded, unbounded) -> dict[str, float]`, `distribution(values) -> dict[str, float]`, `scale_decision(head, accepted, solvable) -> bool`, `render_markdown(report) -> str`.
- Campaign layout: `<campaign>/tasks.jsonl`, `<campaign>/jobs/<kind>/<task_id>/<sample>/status.json` (`sample` is `all` for gate and ladder; `bounded`, `u1`…`uN` for rollouts).

- [ ] **Step 1: Write the failing tests**

`tests/traces/test_jobs.py`:

```python
from pathlib import Path

from gemma4_agent.traces.jobs import Job, read_status, write_status
from gemma4_agent.traces.pool import pending, run_pool


def test_status_round_trip(tmp_path: Path) -> None:
    job = Job("gate", "t1", "all", 0, tmp_path, tmp_path)
    assert job.directory == tmp_path / "jobs" / "gate" / "t1" / "all"
    assert read_status(job.directory) is None
    write_status(job.directory, {"status": "gate_passed"})
    assert read_status(job.directory) == {"status": "gate_passed"}


def test_pending_skips_finished_jobs_and_optionally_retries_errors(tmp_path: Path) -> None:
    jobs = [Job("gate", f"t{i}", "all", 0, tmp_path, tmp_path) for i in range(3)]
    write_status(jobs[0].directory, {"status": "gate_passed"})
    write_status(jobs[1].directory, {"status": "gate_error"})
    assert pending(jobs) == [jobs[2]]
    assert pending(jobs, retry_errors=True) == [jobs[1], jobs[2]]


def test_run_pool_runs_every_job_in_child_processes() -> None:
    assert sorted(run_pool([3, 1, 2], str, max_workers=2)) == ["1", "2", "3"]
```

`tests/traces/test_export.py`:

```python
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.traces.export import EXPORT_FIELDS, export_row, final_conversation, package_digest


def test_final_conversation_is_the_last_agent_request_plus_reply(
    tmp_path: Path, audit: Callable[[Path, list[dict[str, Any]]], None]
) -> None:
    tools = [{"type": "function", "function": {"name": "read_file"}}]
    last = {"messages": [{"role": "user", "content": "task"}], "tools": tools}
    audit(
        tmp_path,
        [
            {"request": {"messages": []}, "message": {"role": "assistant", "content": "a"}},
            {"request": last, "message": {"role": "assistant", "content": "Done."}},
            {
                "request": {"messages": []},
                "kind": "official_compaction",
                "message": {"role": "assistant", "content": "s"},
            },
        ],
    )
    messages, schemas = final_conversation(tmp_path)
    assert messages == [
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "Done."},
    ]
    assert schemas == tools


def test_export_row_enforces_the_schema() -> None:
    fields = {name: name for name in EXPORT_FIELDS}
    assert list(export_row(**fields)) == list(EXPORT_FIELDS)
    with pytest.raises(ValueError, match="missing"):
        export_row(task_id="t")


def test_package_digest_tracks_names_and_bytes(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("1")
    first = package_digest(tmp_path)
    (tmp_path / "a.txt").write_text("2")
    assert package_digest(tmp_path) != first
```

`tests/traces/test_report.py`:

```python
import pytest

from gemma4_agent.traces.report import (
    distribution,
    funnel,
    headroom,
    render_markdown,
    scale_decision,
)


def test_funnel_counts_statuses() -> None:
    assert funnel(["accepted", "not_fit", "accepted"]) == {"accepted": 2, "not_fit": 1}


def test_headroom_compares_bounded_with_unbounded() -> None:
    head = headroom({"a": True, "b": False}, {"a": [True, False], "b": [False, True]})
    assert head == {
        "tasks": 2,
        "bounded_solve_rate": 0.5,
        "unbounded_pass_at_1": 0.5,
        "unbounded_pass_at_k": 1.0,
    }
    assert headroom({}, {})["tasks"] == 0


def test_distribution_reports_median_and_p90() -> None:
    assert distribution([float(v) for v in range(1, 11)]) == {
        "count": 10,
        "median": 5.5,
        "p90": 9.0,
    }
    assert distribution([]) == {"count": 0, "median": 0.0, "p90": 0.0}


@pytest.mark.parametrize(
    ("bounded", "pass_k", "accepted", "solvable", "scale"),
    [
        (0.30, 0.40, 30, 100, True),
        (0.35, 0.40, 30, 100, False),
        (0.30, 0.45, 29, 100, False),
        (0.3, 0.5, 0, 0, False),
    ],
)
def test_scale_decision(
    bounded: float, pass_k: float, accepted: int, solvable: int, scale: bool
) -> None:
    head = {"bounded_solve_rate": bounded, "unbounded_pass_at_k": pass_k}
    assert scale_decision(head, accepted, solvable) is scale


def test_render_markdown_has_every_section() -> None:
    text = render_markdown(
        {
            "funnel": {"accepted": 1},
            "headroom": {
                "tasks": 1,
                "bounded_solve_rate": 0.0,
                "unbounded_pass_at_1": 1.0,
                "unbounded_pass_at_k": 1.0,
            },
            "costs": {"bounded": distribution([1.0])},
            "levels": {"L1": 1},
            "accepted": 1,
            "solvable": 1,
            "scale": True,
        }
    )
    for heading in (
        "## Funnel",
        "## Headroom",
        "## Cost",
        "## Compression levels",
        "## Scale decision",
    ):
        assert heading in text
```

- [ ] **Step 2: Run the tests and see them fail**

Run: `uv --no-config run --locked pytest tests/traces/test_jobs.py tests/traces/test_export.py tests/traces/test_report.py -q`
Expected: FAIL with `ModuleNotFoundError` for `jobs`, `export` and `report`.

- [ ] **Step 3: Implement jobs**

`src/gemma4_agent/traces/jobs.py`:

```python
import asyncio
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from gemma4_agent.traces.compress import gemma_rewriter
from gemma4_agent.traces.cost import trace_cost
from gemma4_agent.traces.harness import BOUNDED, UNBOUNDED, run_phase1, write_submission
from gemma4_agent.traces.ladder import best_unbounded, climb, native_reasons
from gemma4_agent.traces.tasks import TaskRecord, read_tasks
from gemma4_agent.traces.trajectory import agent_exchanges
from gemma4_agent.traces.verify import gate_task, verify_patch


@dataclass(frozen=True)
class Job:
    kind: str
    task_id: str
    sample: str
    port: int
    campaign: Path
    submission: Path

    @property
    def directory(self) -> Path:
        return self.campaign / "jobs" / self.kind / self.task_id / self.sample


def write_status(directory: Path, record: dict[str, Any]) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "status.json").write_text(json.dumps(record, indent=2))
    return record


def read_status(directory: Path) -> dict[str, Any] | None:
    path = directory / "status.json"
    return json.loads(path.read_text()) if path.is_file() else None


def _archive_previous_attempt(directory: Path) -> None:
    if not directory.exists():
        return
    attempt = 1
    while (archived := directory.with_name(f"{directory.name}.attempt{attempt}")).exists():
        attempt += 1
    directory.rename(archived)


def _gate(job: Job, task: TaskRecord) -> dict[str, Any]:
    gate = gate_task(task, job.directory / "work")
    return {"status": "gate_passed" if gate.passed else "gate_failed", "reason": gate.reason}


def _rollout(job: Job, task: TaskRecord) -> dict[str, Any]:
    profile = BOUNDED if job.sample == "bounded" else UNBOUNDED
    submission = job.directory / "submission"
    write_submission(job.submission, submission, profile)
    result = asyncio.run(run_phase1(task, submission, job.directory / "audit", job.port))
    verification = verify_patch(task, result.patch, job.directory / "verify")
    _, compacted = agent_exchanges(job.directory / "audit")
    cost = trace_cost(
        list(result.usages), result.tool_calls, result.command_seconds, compacted=compacted
    )
    return {
        "status": "rollout_done",
        "profile": profile.name,
        "resolved": verification.resolved,
        "phase1": {**asdict(result), "command_seconds": result.command_seconds},
        "verification": asdict(verification),
        "cost": asdict(cost),
    }


def _ladder(job: Job, task: TaskRecord) -> dict[str, Any]:
    rollouts = job.campaign / "jobs" / "rollout" / task.instance_id
    runs: dict[str, dict[str, Any]] = {}
    for directory in sorted(rollouts.iterdir()):
        status = read_status(directory)
        if "." not in directory.name and status and status["status"] == "rollout_done":
            runs[directory.name] = status
    if "bounded" in runs and not native_reasons(
        task, runs["bounded"], rollouts / "bounded" / "audit"
    ):
        cost = runs["bounded"]["cost"]
        audit = str(rollouts / "bounded" / "audit")
        return {
            "status": "accepted",
            "level": "native",
            "sample": "bounded",
            "audit": audit,
            "cost_before": cost,
            "cost_after": cost,
            "attempts": [],
        }
    sample = best_unbounded(runs)
    if sample is None:
        return {"status": "no_success"}
    submission = job.directory / "submission"
    write_submission(job.submission, submission, BOUNDED)
    record = climb(
        task, rollouts, sample, job.directory, submission, job.port, gemma_rewriter(job.port)
    )
    return {**record, "cost_before": runs[sample]["cost"]}


def run_job(job: Job) -> dict[str, Any]:
    """Run one stage for one task in this process and record its status."""
    task = read_tasks(job.campaign / "tasks.jsonl")[job.task_id]
    _archive_previous_attempt(job.directory)
    stages = {"gate": _gate, "rollout": _rollout, "ladder": _ladder}
    try:
        record = stages[job.kind](job, task)
    except Exception as error:
        record = {"status": f"{job.kind}_error", "error": repr(error)}
    return write_status(job.directory, {"job": [job.kind, job.task_id, job.sample], **record})
```

Format with `uv --no-config run --locked ruff format src/gemma4_agent/traces/jobs.py` so the long return line is wrapped.

- [ ] **Step 4: Implement the pool**

`src/gemma4_agent/traces/pool.py`:

```python
import multiprocessing
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

from gemma4_agent.traces.jobs import Job, read_status


def pending(jobs: list[Job], *, retry_errors: bool = False) -> list[Job]:
    selected: list[Job] = []
    for job in jobs:
        status = read_status(job.directory)
        if status is None or (retry_errors and str(status.get("status", "")).endswith("_error")):
            selected.append(job)
    return selected


def run_pool(jobs: list[Any], worker: Callable[[Any], Any], *, max_workers: int) -> list[Any]:
    """Run each job in a fresh spawned process so harness patches never leak between jobs."""
    context = multiprocessing.get_context("spawn")
    results: list[Any] = []
    with ProcessPoolExecutor(
        max_workers=max_workers, mp_context=context, max_tasks_per_child=1
    ) as pool:
        futures = [pool.submit(worker, job) for job in jobs]
        for future in as_completed(futures):
            try:
                results.append(future.result())
            except Exception as error:
                results.append({"status": "infrastructure_error", "error": repr(error)})
    return results
```

- [ ] **Step 5: Implement export**

`src/gemma4_agent/traces/export.py`:

```python
import hashlib
from pathlib import Path
from typing import Any

from gemma4_agent.traces.trajectory import COMPACTION_KIND, read_jsonl

EXPORT_FIELDS = (
    "task_id",
    "source_dataset",
    "dataset_revision",
    "image_digest",
    "package_sha256",
    "teacher",
    "sample_id",
    "compression_level",
    "messages",
    "tools",
    "l4_seconds_before",
    "l4_seconds_after",
    "tool_calls",
    "turns",
    "peak_prompt_tokens",
)


def final_conversation(audit: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The last agent request's messages plus the final reply, and its tool schemas."""
    requests = read_jsonl(audit / "http_requests.jsonl")
    responses = {
        item["request_number"]: item for item in read_jsonl(audit / "http_responses.jsonl")
    }
    number = max(
        index
        for index, record in enumerate(requests, start=1)
        if record.get("request_kind") != COMPACTION_KIND and index in responses
    )
    request = requests[number - 1]["request"]
    reply = responses[number]["choices"][0]["message"]
    return [*request["messages"], reply], list(request.get("tools") or [])


def package_digest(directory: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(item for item in directory.rglob("*") if item.is_file()):
        digest.update(path.relative_to(directory).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def export_row(**fields: Any) -> dict[str, Any]:
    missing = [name for name in EXPORT_FIELDS if name not in fields]
    extra = sorted(set(fields) - set(EXPORT_FIELDS))
    if missing or extra:
        raise ValueError(f"Export fields differ: missing={missing} extra={extra}")
    return {name: fields[name] for name in EXPORT_FIELDS}
```

- [ ] **Step 6: Implement the report**

`src/gemma4_agent/traces/report.py`:

```python
import math
import statistics
from collections import Counter
from typing import Any


def funnel(statuses: list[str]) -> dict[str, int]:
    return dict(sorted(Counter(statuses).items()))


def headroom(bounded: dict[str, bool], unbounded: dict[str, list[bool]]) -> dict[str, float]:
    ids = sorted(set(bounded) & set(unbounded))
    if not ids:
        return {
            "tasks": 0,
            "bounded_solve_rate": 0.0,
            "unbounded_pass_at_1": 0.0,
            "unbounded_pass_at_k": 0.0,
        }
    count = len(ids)
    return {
        "tasks": count,
        "bounded_solve_rate": sum(bounded[i] for i in ids) / count,
        "unbounded_pass_at_1": sum(
            sum(unbounded[i]) / len(unbounded[i]) for i in ids if unbounded[i]
        )
        / count,
        "unbounded_pass_at_k": sum(any(unbounded[i]) for i in ids) / count,
    }


def distribution(values: list[float]) -> dict[str, float]:
    if not values:
        return {"count": 0, "median": 0.0, "p90": 0.0}
    ordered = sorted(values)
    return {
        "count": len(ordered),
        "median": statistics.median(ordered),
        "p90": ordered[math.ceil(0.9 * len(ordered)) - 1],
    }


def scale_decision(head: dict[str, float], accepted: int, solvable: int) -> bool:
    gap = head["unbounded_pass_at_k"] - head["bounded_solve_rate"]
    return solvable > 0 and gap >= 0.10 - 1e-9 and accepted >= 0.30 * solvable


def _table(rows: dict[str, Any]) -> list[str]:
    return [
        "| Key | Value |",
        "|---|---:|",
        *(f"| {key} | {value} |" for key, value in rows.items()),
    ]


def render_markdown(report: dict[str, Any]) -> str:
    lines = ["# Compact traces pilot report", "", "## Funnel", "", *_table(report["funnel"])]
    lines += ["", "## Headroom", "", *_table(report["headroom"])]
    lines += ["", "## Cost", "", "| Set | Count | Median L4 s | p90 L4 s |", "|---|---:|---:|---:|"]
    lines += [
        f"| {name} | {row['count']} | {row['median']:.1f} | {row['p90']:.1f} |"
        for name, row in report["costs"].items()
    ]
    lines += ["", "## Compression levels", "", *_table(report["levels"])]
    lines += [
        "",
        "## Scale decision",
        "",
        f"Accepted {report['accepted']} of {report['solvable']} tasks with any success; "
        f"scale: {'yes' if report['scale'] else 'no'}.",
        "",
    ]
    return "\n".join(lines)
```

- [ ] **Step 7: Run the shared checks** — expected: all pass.

- [ ] **Step 8: Commit**

```bash
git add src/gemma4_agent/traces/jobs.py src/gemma4_agent/traces/pool.py src/gemma4_agent/traces/export.py src/gemma4_agent/traces/report.py tests/traces/test_jobs.py tests/traces/test_export.py tests/traces/test_report.py
git -c user.name=msm1rnov -c user.email=nepovtorimaria@gmail.com commit -m "Add resumable jobs, export rows and the pilot report" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 12: Serving and the command-line stages

**Files:**
- Create: `src/gemma4_agent/traces/serving.py`, `src/gemma4_agent/traces/cli.py`, `scripts/traces/run.py`
- Test: `tests/traces/test_cli.py`

**Interfaces:**
- Consumes: everything above; team `verified_serving_overlay`, `apply_serving_overlay`, `build_parser_overlay`, `apply_parser_overlay`.
- Produces: `start_servers(root, diagnostic, gpus, base_port) -> list`, `serve_forever(root, diagnostic, gpus, base_port) -> None`, `build_parser() -> argparse.ArgumentParser`, `main(argv=None) -> None`, `build_report(campaign) -> dict`.
- Subcommands: `select`, `pull`, `serve`, `gate`, `rollout`, `ladder`, `export`, `report`, `inspect`.

- [ ] **Step 1: Write the failing CLI tests**

`tests/traces/test_cli.py`:

```python
import json
from dataclasses import asdict
from pathlib import Path

from gemma4_agent.traces.cli import build_report, main
from gemma4_agent.traces.cost import trace_cost
from gemma4_agent.traces.jobs import write_status


def row(identifier: str, repo: str) -> dict[str, object]:
    return {
        "instance_id": identifier,
        "repo": repo,
        "base_commit": "a" * 40,
        "problem_statement": "Fix it.",
        "patch": "+x = 1\n",
        "test_patch": "",
        "created_at": "2024-01-01",
        "image_name": "img",
        "language": "python",
        "license": "MIT",
        "interface": "",
        "FAIL_TO_PASS": ["t.py::test_a"],
        "PASS_TO_PASS": [],
        "install_config": {"test_cmd": "pytest -rA", "log_parser": "parse_log_pytest"},
        "meta": {
            "llm_metadata": {
                "detected_issues": {},
                "intent_completeness": "complete",
                "test_alignment_issues": [],
            }
        },
    }


def test_select_writes_tasks_and_funnel(tmp_path: Path) -> None:
    rows = tmp_path / "rows.jsonl"
    rows.write_text("".join(json.dumps(row(f"r__r-{i}", f"r{i}/r")) + "\n" for i in range(3)))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"metadata": [{"repo": "r0/r"}]}))
    campaign = tmp_path / "campaign"
    main(
        [
            "select",
            "--rows",
            str(rows),
            "--campaign",
            str(campaign),
            "--cv2-manifest",
            str(manifest),
            "--size",
            "5",
            "--revision",
            "abc",
        ]
    )
    assert len((campaign / "tasks.jsonl").read_text().splitlines()) == 2
    assert json.loads((campaign / "selection_funnel.json").read_text())["excluded_repository"] == 1
    assert json.loads((campaign / "source.json").read_text())["revision"] == "abc"


def test_report_summarizes_statuses(tmp_path: Path) -> None:
    rows = tmp_path / "rows.jsonl"
    rows.write_text("".join(json.dumps(row(f"r__r-{i}", f"r{i}/r")) + "\n" for i in range(2)))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"metadata": []}))
    campaign = tmp_path / "campaign"
    main(
        [
            "select",
            "--rows",
            str(rows),
            "--campaign",
            str(campaign),
            "--cv2-manifest",
            str(manifest),
            "--revision",
            "abc",
        ]
    )
    cost = asdict(trace_cost([(1000, 100)], 1, 5.0, compacted=False))
    jobs = campaign / "jobs"
    write_status(jobs / "gate" / "r__r-0" / "all", {"status": "gate_passed"})
    write_status(jobs / "gate" / "r__r-1" / "all", {"status": "gate_failed"})
    write_status(
        jobs / "rollout" / "r__r-0" / "bounded",
        {"status": "rollout_done", "resolved": False, "cost": cost},
    )
    write_status(
        jobs / "rollout" / "r__r-0" / "u1",
        {"status": "rollout_done", "resolved": True, "cost": cost},
    )
    write_status(
        jobs / "ladder" / "r__r-0" / "all",
        {"status": "accepted", "level": "L1", "cost_before": cost, "cost_after": cost},
    )
    report = build_report(campaign)
    assert report["funnel"] == {"accepted": 1, "gate_failed": 1}
    assert report["headroom"]["unbounded_pass_at_k"] == 1.0
    assert report["levels"] == {"L1": 1}
    main(["report", "--campaign", str(campaign)])
    assert "## Funnel" in (campaign / "report.md").read_text()
```

- [ ] **Step 2: Run the tests and see them fail**

Run: `uv --no-config run --locked pytest tests/traces/test_cli.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'gemma4_agent.traces.cli'`.

- [ ] **Step 3: Implement serving**

`src/gemma4_agent/traces/serving.py`:

```python
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx

from gemma4_agent.evaluation.gemma4_parser import apply_parser_overlay, build_parser_overlay
from gemma4_agent.traces.harness import MODEL_ALIAS
from scripts.runtime.serving_overlay import apply_serving_overlay, verified_serving_overlay


def start_servers(root: Path, diagnostic: Path, gpus: list[int], base_port: int) -> list[Any]:
    """Start one TP1 Gemma replica per allocated GPU with the team's serving overlays."""
    from adk_submission import VllmConfig, VllmServer  # ty: ignore[unresolved-import]

    diagnostic.mkdir(parents=True, exist_ok=True)
    overlay, _ = verified_serving_overlay(root)
    parser, _ = build_parser_overlay(root, diagnostic / "parser-overlay")
    servers: list[Any] = []
    for offset, gpu in enumerate(gpus):
        server = VllmServer(
            VllmConfig(
                model=str(root / "models" / MODEL_ALIAS),
                port=base_port + offset,
                host="127.0.0.1",
                tool_call_parser="gemma4",
                reasoning_parser="gemma4",
                max_model_len=32768,
                dtype="bfloat16",
                enable_lora=False,
                tensor_parallel_size=1,
                gpu_memory_utilization=0.90,
                startup_timeout=1200,
                extra_args=["--max-num-seqs", "64", "--served-model-name", MODEL_ALIAS],
            )
        )
        server.log_path = str(diagnostic / f"vllm-gpu{gpu}.log")
        apply_serving_overlay(server, overlay)
        apply_parser_overlay(server, parser)
        build = server.build_env

        def environment(build: Any = build, gpu: int = gpu) -> dict[str, str]:
            return build() | {
                "CUDA_VISIBLE_DEVICES": str(gpu),
                "GLOO_SOCKET_IFNAME": "lo",
                "NCCL_SOCKET_IFNAME": "lo",
                "VLLM_HOST_IP": "127.0.0.1",
                "HF_HUB_OFFLINE": "1",
            }

        server.build_env = environment
        servers.append(server)
    with ThreadPoolExecutor(max_workers=len(servers)) as pool:
        list(pool.map(lambda item: item.start(), servers))
    for offset in range(len(gpus)):
        httpx.get(
            f"http://127.0.0.1:{base_port + offset}/health", trust_env=False, timeout=30
        ).raise_for_status()
    return servers


def serve_forever(root: Path, diagnostic: Path, gpus: list[int], base_port: int) -> None:
    servers = start_servers(root, diagnostic, gpus, base_port)
    print(f"Serving {MODEL_ALIAS} on ports {base_port}-{base_port + len(gpus) - 1}", flush=True)
    try:
        while True:
            time.sleep(60)
    finally:
        for server in servers:
            server.stop()
```

- [ ] **Step 4: Implement the CLI**

`src/gemma4_agent/traces/cli.py`:

```python
import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

from gemma4_agent.traces.cost import TraceCost
from gemma4_agent.traces.export import export_row, final_conversation, package_digest
from gemma4_agent.traces.harness import MODEL_ALIAS
from gemma4_agent.traces.jobs import Job, read_status, run_job
from gemma4_agent.traces.pool import pending, run_pool
from gemma4_agent.traces.report import (
    distribution,
    funnel,
    headroom,
    render_markdown,
    scale_decision,
)
from gemma4_agent.traces.tasks import (
    excluded_repositories,
    load_rows,
    read_tasks,
    select_tasks,
    write_tasks,
)
from gemma4_agent.traces.trajectory import load_trajectory
from scripts import ROOT

DEFAULT_SUBMISSION = ROOT / "experiments/2026-10-10_331_baseline-control360-cv2/config/submission"
DEFAULT_MANIFEST = ROOT / "experiments/_splits/cv_v2/manifest.json"
SOURCE_DATASET = "nebius/SWE-rebench-V2"


def _ports(text: str) -> list[int]:
    return [int(port) for port in text.split(",") if port]


def _status(campaign: Path, kind: str, task_id: str, sample: str = "all") -> dict[str, Any] | None:
    return read_status(campaign / "jobs" / kind / task_id / sample)


def _passed_gate(campaign: Path) -> list[str]:
    return [
        task_id
        for task_id in read_tasks(campaign / "tasks.jsonl")
        if (_status(campaign, "gate", task_id) or {}).get("status") == "gate_passed"
    ]


def _dispatch(args: argparse.Namespace, kind: str, targets: list[tuple[str, str]]) -> None:
    ports = _ports(args.ports)
    jobs = [
        Job(kind, task_id, sample, ports[index % len(ports)], args.campaign, args.submission)
        for index, (task_id, sample) in enumerate(targets)
    ]
    todo = pending(jobs, retry_errors=args.retry_errors)
    print(f"{kind}: {len(todo)} of {len(jobs)} jobs pending", flush=True)
    results = run_pool(todo, run_job, max_workers=args.workers)
    print(json.dumps(funnel([str(result.get("status")) for result in results])), flush=True)


def command_select(args: argparse.Namespace) -> None:
    rows = load_rows(args.rows)
    tasks, counts = select_tasks(
        rows,
        excluded_repositories(args.cv2_manifest),
        size=args.size,
        only=frozenset(args.instance_id),
    )
    args.campaign.mkdir(parents=True, exist_ok=True)
    write_tasks(args.campaign / "tasks.jsonl", tasks)
    (args.campaign / "selection_funnel.json").write_text(json.dumps(counts, indent=2))
    source = {"dataset": SOURCE_DATASET, "revision": args.revision, "rows": str(args.rows)}
    (args.campaign / "source.json").write_text(json.dumps(source, indent=2))
    print(json.dumps(counts), flush=True)


def command_pull(args: argparse.Namespace) -> None:
    path = args.campaign / "images.json"
    images: dict[str, str] = json.loads(path.read_text()) if path.is_file() else {}
    for task in read_tasks(args.campaign / "tasks.jsonl").values():
        if task.instance_id in images:
            continue
        pulled = subprocess.run(
            ["docker", "pull", "-q", task.image_name], capture_output=True, text=True, check=False
        )
        if pulled.returncode != 0:
            if "toomanyrequests" in pulled.stderr:
                print("Docker Hub pull limit reached; rerun later to continue", flush=True)
                break
            images[task.instance_id] = "pull_failed: " + pulled.stderr.strip()[-200:]
            continue
        digest = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{index .RepoDigests 0}}", task.image_name],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        images[task.instance_id] = digest
        path.write_text(json.dumps(images, indent=2))
    path.write_text(json.dumps(images, indent=2))
    print(
        f"{sum(not v.startswith('pull_failed') for v in images.values())} images available",
        flush=True,
    )


def command_serve(args: argparse.Namespace) -> None:
    from gemma4_agent.traces.serving import serve_forever

    serve_forever(
        ROOT, args.campaign / "serving", [int(gpu) for gpu in args.gpus.split(",")], args.base_port
    )


def command_gate(args: argparse.Namespace) -> None:
    images = json.loads((args.campaign / "images.json").read_text())
    targets = [
        (task_id, "all")
        for task_id in read_tasks(args.campaign / "tasks.jsonl")
        if not str(images.get(task_id, "pull_failed")).startswith("pull_failed")
    ]
    _dispatch(args, "gate", targets)


def command_rollout(args: argparse.Namespace) -> None:
    samples = ["bounded", *(f"u{index}" for index in range(1, args.unbounded_samples + 1))]
    _dispatch(
        args,
        "rollout",
        [(task_id, sample) for task_id in _passed_gate(args.campaign) for sample in samples],
    )


def command_ladder(args: argparse.Namespace) -> None:
    _dispatch(args, "ladder", [(task_id, "all") for task_id in _passed_gate(args.campaign)])


def command_export(args: argparse.Namespace) -> None:
    source = json.loads((args.campaign / "source.json").read_text())
    images = json.loads((args.campaign / "images.json").read_text())
    package = package_digest(args.submission)
    rows = []
    for task_id in read_tasks(args.campaign / "tasks.jsonl"):
        status = _status(args.campaign, "ladder", task_id)
        if not status or status.get("status") != "accepted":
            continue
        messages, tools = final_conversation(Path(status["audit"]))
        before, after = TraceCost(**status["cost_before"]), TraceCost(**status["cost_after"])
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
                messages=messages,
                tools=tools,
                l4_seconds_before=before.l4_seconds,
                l4_seconds_after=after.l4_seconds,
                tool_calls=after.tool_calls,
                turns=after.turns,
                peak_prompt_tokens=after.peak_prompt_tokens,
            )
        )
    (args.campaign / "dataset.jsonl").write_text("".join(json.dumps(item) + "\n" for item in rows))
    print(f"exported {len(rows)} trajectories", flush=True)


def build_report(campaign: Path) -> dict[str, Any]:
    final: list[str] = []
    bounded: dict[str, bool] = {}
    unbounded: dict[str, list[bool]] = {}
    costs: dict[str, list[float]] = {
        "bounded": [],
        "unbounded_solved": [],
        "accepted_before": [],
        "accepted_after": [],
    }
    levels: dict[str, int] = {}
    for task_id in read_tasks(campaign / "tasks.jsonl"):
        gate = _status(campaign, "gate", task_id) or {"status": "pending"}
        rollout_root = campaign / "jobs" / "rollout" / task_id
        for directory in sorted(rollout_root.iterdir()) if rollout_root.is_dir() else []:
            run = read_status(directory)
            if "." in directory.name or not run or run.get("status") != "rollout_done":
                continue
            seconds = TraceCost(**run["cost"]).l4_seconds
            if directory.name == "bounded":
                bounded[task_id] = bool(run["resolved"])
                costs["bounded"].append(seconds)
            else:
                unbounded.setdefault(task_id, []).append(bool(run["resolved"]))
                if run["resolved"]:
                    costs["unbounded_solved"].append(seconds)
        ladder = _status(campaign, "ladder", task_id)
        if gate["status"] != "gate_passed":
            final.append(gate["status"])
        elif ladder is None:
            final.append("pending")
        else:
            final.append(ladder["status"])
            if ladder["status"] == "accepted":
                levels[ladder["level"]] = levels.get(ladder["level"], 0) + 1
                costs["accepted_before"].append(TraceCost(**ladder["cost_before"]).l4_seconds)
                costs["accepted_after"].append(TraceCost(**ladder["cost_after"]).l4_seconds)
    head = headroom(bounded, unbounded)
    solvable = sum(
        bounded.get(i, False) or any(unbounded.get(i, [])) for i in set(bounded) | set(unbounded)
    )
    accepted = sum(levels.values())
    return {
        "funnel": funnel(final),
        "headroom": head,
        "costs": {name: distribution(values) for name, values in costs.items()},
        "levels": dict(sorted(levels.items())),
        "accepted": accepted,
        "solvable": solvable,
        "scale": scale_decision(head, accepted, solvable),
    }


def command_report(args: argparse.Namespace) -> None:
    report = build_report(args.campaign)
    (args.campaign / "metrics.json").write_text(json.dumps(report, indent=2))
    (args.campaign / "report.md").write_text(render_markdown(report))
    print(json.dumps(report["funnel"]), flush=True)


def command_inspect(args: argparse.Namespace) -> None:
    trajectory = load_trajectory(args.run, "inspect", "inspect")
    print(
        f"reasoning_key={trajectory.reasoning_key} compacted={trajectory.compacted} usages={len(trajectory.usages)}"
    )
    for index, step in enumerate(trajectory.steps):
        for call, result in zip(step.tool_calls, step.observations, strict=True):
            arguments = json.dumps(call.arguments)[:120]
            print(
                f"{index:02d} {call.name} {arguments} -> {result[:120]!r} (thought {len(step.reasoning)} chars)"
            )
    print(f"final: {trajectory.final_text[:200]!r}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compact Gemma trajectories under the L4 budget")
    commands = parser.add_subparsers(dest="command", required=True)

    def stage(name: str, handler: Any, help_text: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument(
            "--campaign", type=Path, required=name != "inspect", help="Campaign directory"
        )
        sub.set_defaults(handler=handler)
        return sub

    select = stage("select", command_select, "Filter and sample SWE-rebench-V2 tasks")
    select.add_argument("--rows", type=Path, required=True, help="Parquet file or JSONL rows")
    select.add_argument("--revision", required=True, help="Dataset revision of the rows")
    select.add_argument(
        "--cv2-manifest", type=Path, default=DEFAULT_MANIFEST, help="cv_v2 manifest"
    )
    select.add_argument("--size", type=int, default=300, help="Number of tasks to sample")
    select.add_argument("--instance-id", action="append", default=[], help="Restrict to these IDs")
    stage("pull", command_pull, "Pull task images and record digests")
    serve = stage("serve", command_serve, "Serve Gemma replicas until interrupted")
    serve.add_argument("--gpus", default="6,7", help="Comma-separated physical GPU indices")
    serve.add_argument("--base-port", type=int, default=8600, help="Port of the first replica")
    for name, handler in (
        ("gate", command_gate),
        ("rollout", command_rollout),
        ("ladder", command_ladder),
        ("export", command_export),
    ):
        sub = stage(name, handler, f"Run the {name} stage")
        sub.add_argument(
            "--submission", type=Path, default=DEFAULT_SUBMISSION, help="Agent package"
        )
        sub.add_argument("--ports", default="8600,8601", help="Comma-separated replica ports")
        sub.add_argument("--workers", type=int, default=8, help="Parallel jobs")
        sub.add_argument(
            "--retry-errors", action="store_true", help="Rerun jobs that ended with *_error"
        )
        if name == "rollout":
            sub.add_argument(
                "--unbounded-samples", type=int, default=4, help="Unbounded runs per task"
            )
    stage("report", command_report, "Write metrics.json and report.md")
    inspect = stage("inspect", command_inspect, "Print a parsed trajectory")
    inspect.add_argument("--run", type=Path, required=True, help="Audit directory of one run")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.handler(args)
```

Format the file with `uv --no-config run --locked ruff format src/gemma4_agent/traces/cli.py`.

`scripts/traces/run.py`:

```python
from gemma4_agent.traces.cli import main

if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Run the shared checks** — expected: all pass.

- [ ] **Step 6: Commit and push the branch**

```bash
git add src/gemma4_agent/traces/serving.py src/gemma4_agent/traces/cli.py scripts/traces/run.py tests/traces/test_cli.py
git -c user.name=msm1rnov -c user.email=nepovtorimaria@gmail.com commit -m "Add Gemma serving and command-line pilot stages" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
GIT_SSH_COMMAND="ssh -o BatchMode=yes" git push origin msm1rnov/compact-traces
```

---

### Task 13: Server bootstrap

All commands run on the server unless marked **Mac**. `SERVER=mvlsmirnov@avi-gn-fsk44.msk.avito.ru`.

- [ ] **Step 1 (Mac): Copy the repository to the server**

```bash
rsync -a --exclude .venv --exclude .venv-eval --exclude third_party --exclude models --exclude data/swe-rebench-v2 ./ "$SERVER:gemma4-developer-agent/"
```

- [ ] **Step 2: Install uv and Python interpreters**

```bash
python3 -m pip install --user --quiet uv && ~/.local/bin/uv --version
~/.local/bin/uv python install 3.12 3.13
```

- [ ] **Step 3 (Mac → server): Fetch the official wheelhouse through a signed URL**

```bash
URL=$(curl -s -o /dev/null -w '%{redirect_url}' -H "Authorization: Bearer $(cat ~/.kaggle/access_token)" https://www.kaggle.com/api/v1/datasets/download/metric/gemma-4-developer-agent-wheelhouse)
ssh "$SERVER" "mkdir -p gemma4-developer-agent/third_party/wheelhouse && cd gemma4-developer-agent/third_party/wheelhouse && curl -sL -o wheelhouse.zip '$URL' && unzip -q -o wheelhouse.zip && rm wheelhouse.zip && ls *.whl | wc -l"
```

Expected: `41`. If `URL` is empty, stream instead: `curl -sL -H "Authorization: Bearer ..." <api url> | ssh "$SERVER" 'cat > gemma4-developer-agent/third_party/wheelhouse/wheelhouse.zip'`, then unzip on the server.

- [ ] **Step 4: Write the wheelhouse manifest**

```bash
cd ~/gemma4-developer-agent/third_party/wheelhouse && python3 - <<'EOF'
import hashlib, json, pathlib
files = [
    {"path": p.name, "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    for p in sorted(pathlib.Path(".").glob("*.whl"))
]
pathlib.Path("download_manifest.json").write_text(
    json.dumps({"source": "kaggle:metric/gemma-4-developer-agent-wheelhouse", "files": files}, indent=2)
)
print(len(files))
EOF
```

- [ ] **Step 5: Build the evaluator environment**

```bash
cd ~/gemma4-developer-agent
~/.local/bin/uv venv .venv-eval --python 3.12
~/.local/bin/uv pip sync runtime/eval.lock --python .venv-eval/bin/python --require-hashes --find-links third_party/wheelhouse --torch-backend cu128
~/.local/bin/uv pip install --python .venv-eval/bin/python --no-deps --reinstall third_party/wheelhouse/vllm-0.19.1-cp38-abi3-manylinux_2_31_x86_64.whl third_party/wheelhouse/swegemma-0.2.11-py3-none-any.whl third_party/wheelhouse/adk_submission-0.2.13-py3-none-any.whl
~/.local/bin/uv pip install --python .venv-eval/bin/python unidiff==0.7.5
.venv-eval/bin/python -c "import swegemma, adk_submission, vllm, unidiff, pyarrow, docker; print(swegemma.__version__ if hasattr(swegemma, '__version__') else 'ok')"
```

Expected: the import line prints without errors.

- [ ] **Step 6 (Mac → server): Fetch the Gemma weights through a signed URL**

```bash
URL=$(curl -s -o /dev/null -w '%{redirect_url}' -H "Authorization: Bearer $(cat ~/.kaggle/access_token)" https://www.kaggle.com/api/v1/models/google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2/download)
ssh "$SERVER" "mkdir -p gemma4-developer-agent/models/gemma-4-31b-it-qat-w4a16-ct && cd gemma4-developer-agent/models/gemma-4-31b-it-qat-w4a16-ct && curl -sL '$URL' | tar -xz && ls"
```

Expected: `config.json`, tokenizer files and `*.safetensors`.

- [ ] **Step 7: Fetch SWE-rebench-V2 at the pinned revision**

```bash
mkdir -p ~/gemma4-developer-agent/data/swe-rebench-v2 && curl -sL -o ~/gemma4-developer-agent/data/swe-rebench-v2/train.parquet https://huggingface.co/datasets/nebius/SWE-rebench-V2/resolve/10483de0f50fe5da545942705a76c6150171af7f/data/train-00000-of-00001.parquet && ls -la ~/gemma4-developer-agent/data/swe-rebench-v2/
```

- [ ] **Step 8: Sync the project environment and run the unit tests on the server**

```bash
cd ~/gemma4-developer-agent && ~/.local/bin/uv --no-config sync --locked && ~/.local/bin/uv --no-config run --locked pytest tests/traces -q
```

Expected: all tests pass.

---

### Task 14: Single-task smoke run (wtforms-614)

`EVAL="env PYTHONPATH=src:. .venv-eval/bin/python -m scripts.traces.run"` from `~/gemma4-developer-agent`; `C=~/gemma4-traces/smoke-wtforms`.

- [ ] **Step 1: Select the smoke task**

```bash
$EVAL select --rows data/swe-rebench-v2/train.parquet --revision 10483de0f50fe5da545942705a76c6150171af7f --campaign $C --instance-id wtforms__wtforms-614
```

Expected: `{"input": 1, "eligible": 1, "selected": 1}`. If it is rejected, pick the first eligible ID from a 5-task selection (`--size 5`) and keep using that one.

- [ ] **Step 2: Pull, gate and serve**

```bash
$EVAL pull --campaign $C && $EVAL gate --campaign $C --workers 1 && cat $C/jobs/gate/*/all/status.json
nohup $EVAL serve --campaign $C --gpus 6,7 --base-port 8600 > $C/serve.log 2>&1 &
until curl -sf http://127.0.0.1:8600/health && curl -sf http://127.0.0.1:8601/health; do sleep 20; done
```

Expected: gate status `gate_passed`; both health checks return.

- [ ] **Step 3: One bounded and one unbounded rollout**

```bash
$EVAL rollout --campaign $C --unbounded-samples 1 --workers 2 && cat $C/jobs/rollout/*/*/status.json | head -60
$EVAL inspect --run $C/jobs/rollout/*/u1/audit
```

Expected: both statuses `rollout_done`; `inspect` prints steps with non-empty observations.

- [ ] **Step 4: Check the parser assumptions against the real audit**

Compare the real audit with the unit-test fixtures:
- `reasoning_key` printed by `inspect` is `reasoning_content` or `reasoning`;
- every step shows an observation (tool messages carry `tool_call_id`);
- read the raw text of one failed `edit_file`, if present, and one tool error, if present: `grep -h '"role": "tool"' -o $C/jobs/rollout/*/u1/audit/http_requests.jsonl | head`.

If a format differs (for example tool errors use another prefix), first add a failing unit test reproducing the real string in `tests/traces/test_compress.py` or `tests/traces/test_trajectory.py`, then adjust `is_failed` or `load_trajectory`, run the shared checks, and commit with message `Match real swegemma tool result formats`.

- [ ] **Step 5: Ladder, export and report**

```bash
$EVAL ladder --campaign $C --workers 1 && cat $C/jobs/ladder/*/all/status.json
$EVAL export --campaign $C && $EVAL report --campaign $C && cat $C/report.md
```

Expected: ladder status `accepted`, `not_fit` or `no_success` with per-level reasons; any `ladder_error` or `script_errors` other than budget/verification reasons is a defect: reproduce it in a unit test, fix, commit.

- [ ] **Step 6: Measure throughput and fix the pilot sample count**

Use `phase1.agent_virtual_s` and the real wall time of the unbounded run (`stat` times of `audit/http_requests.jsonl`) to project the pilot: `projected_hours = 300 × (1 bounded + N unbounded) × mean_wall_minutes / (60 × 24 workers)`. Choose the largest `N ≤ 4` with `projected_hours ≤ 24` and record it for Task 15.

---

### Task 15: Pilot run and report

`C=~/gemma4-traces/pilot-v1`; servers from Task 14 stay up on ports 8600/8601.

- [ ] **Step 1: Select and pull**

```bash
$EVAL select --rows data/swe-rebench-v2/train.parquet --revision 10483de0f50fe5da545942705a76c6150171af7f --campaign $C --size 300
nohup sh -c "while ! $EVAL pull --campaign $C | grep -q 'images available'; do sleep 1800; done" > $C/pull.log 2>&1 &
```

Rerun `$EVAL pull --campaign $C` until it reports no rate-limit stop (it resumes from `images.json`).

- [ ] **Step 2: Gate, rollouts, ladder**

```bash
nohup sh -c "$EVAL gate --campaign $C --workers 16 && $EVAL rollout --campaign $C --unbounded-samples $N --workers 24 && $EVAL ladder --campaign $C --workers 12" > $C/pipeline.log 2>&1 &
```

Rerun any stage with `--retry-errors` after fixing an infrastructure cause; completed jobs are skipped.

- [ ] **Step 3: Export and report**

```bash
$EVAL export --campaign $C && $EVAL report --campaign $C && cat $C/report.md
```

- [ ] **Step 4: Record the pilot in the repository**

Copy `report.md` and `metrics.json` into `src/gemma4_agent/traces/pilot-v1/` (on the Mac via `rsync`), add a short "Pilot result" section to `README.md` with the funnel, headroom, accepted count, cost before/after, the chosen `N`, and the scale decision. Run the shared checks, commit (`Record the compact-traces pilot result`), push the branch.

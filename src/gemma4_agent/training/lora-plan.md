# LoRA signal check Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train one LoRA adapter on the pilot-v2 compact traces and compare the tuned Gemma with the untuned one on held-out SWE-rebench-V2 tasks under the competition harness and budget.

**Architecture:** A new `gemma4_agent.training` package renders dataset rows with the official chat template into token masks, trains a LoRA adapter on the dequantized QAT weights with a loss computed only at trained positions, checks and packages the adapter, and compares two evaluation campaigns. The traces pipeline gains held-out task selection, LoRA serving with per-GPU memory fractions, and adapter registration in rollouts, so both arms run through the existing gate/rollout/verify stages.

**Tech Stack:** Python 3.13 (project venv, tests) and 3.12 (server: `.venv-eval` for serving and rollouts, a new `.venv-train` for training), jinja2, PEFT, transformers 5.13.1, torch 2.10, vLLM 0.19.1, pytest.

**Spec:** `src/gemma4_agent/training/README.md`

## Global Constraints

- All code, comments, documents and commit messages are in English.
- Commits: `git -c user.name=msm1rnov -c user.email=nepovtorimaria@gmail.com commit`, message body ends with the paragraph `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Implementers never push.
- No module docstrings, no `from __future__ import annotations`; annotate interfaces.
- The project venv gets no new runtime dependency: torch, transformers and PEFT are imported lazily inside the functions that need them; pure helpers are tested offline. Training dependencies live in `runtime/training.in` / `runtime/training.lock` (Task 9).
- Code must run under Python 3.12 as well as 3.13.
- Shared checks before every commit: `uv --no-config run --locked pytest tests/traces tests/training -q`, `uv --no-config run --locked ruff check`, `uv --no-config run --locked ruff format --check`, `uv --no-config run --locked ty check` (only the pre-existing `openai` unresolved import is allowed).
- Pytest runs with `--import-mode=importlib`; reuse fixtures in `tests/traces/conftest.py`; imports at the top of test files.
- Pilot defaults stay unchanged: selection salt `compact-traces-pilot-v1`, 3 tasks per repository, serving without LoRA at memory fraction 0.90 on an empty GPU.
- Server work uses only GPUs 6 and 7; another user's process on them is never stopped. The scored model alias is `gemma-4-31b-it-qat-w4a16-ct`; the adapter name is `compact-v1`.

## Review Focus

- A dataset row whose rendering is not prefix-stable (template drift) must be skipped and counted, never trained with wrong spans (Task 4 test).
- An adapter that contains vision-tower or non-LoRA tensors, rank above 128 or no `lora_B` must be rejected before serving (Task 5 test).
- A GPU with too little free memory must stop the stage with the measured numbers instead of starting vLLM or training (Tasks 3 and 6 tests).
- A candidate package without its adapter in the live server's model list must stop serving, not silently run the base model (Task 3 test).
- Arms with different gate-passed task sets must be compared only on their intersection (Task 8 test).

---

### Task 1: Held-out task selection

**Files:**
- Modify: `src/gemma4_agent/traces/tasks.py` (`sample_rank`, `select_tasks`; add `campaign_repositories`)
- Modify: `src/gemma4_agent/traces/cli.py` (`command_select`, `select` parser)
- Test: `tests/traces/test_tasks.py`, `tests/traces/test_cli.py`

**Interfaces:**
- Produces: `sample_rank(instance_id, salt=SAMPLE_SALT) -> str`; `select_tasks(rows, excluded_repos, *, size=300, per_repo=3, only=frozenset(), salt=SAMPLE_SALT, excluded_names=frozenset())`; `campaign_repositories(tasks_file: Path) -> frozenset[str]`; CLI `select --per-repo N --salt S --exclude-campaign DIR` (repeatable).

- [ ] **Step 1: Write the failing tests**

`tests/traces/test_tasks.py` (reuse the file's existing row builder; it builds SWE-rebench rows that pass every filter):

```python
def test_a_salt_changes_the_sample_order() -> None:
    assert sample_rank("a") != sample_rank("a", "lora-signal-heldout-v1")
    assert sample_rank("a") == sample_rank("a", SAMPLE_SALT)


def test_repositories_of_an_earlier_campaign_are_excluded_by_name(tmp_path: Path) -> None:
    rows = [
        row("x__lib-1", "x/lib"),
        row("y__other-1", "new-owner/other"),
        row("z__keep-1", "z/keep"),
    ]
    tasks, funnel = select_tasks(rows, set(), size=10, excluded_names=frozenset({"lib", "other"}))
    assert [task.instance_id for task in tasks] == ["z__keep-1"]
    assert funnel["seen_repository"] == 2


def test_campaign_repositories_are_owner_insensitive_names(tmp_path: Path) -> None:
    write_tasks(
        tmp_path / "tasks.jsonl",
        [build_task(repo="Owner/Lib"), build_task(instance_id="b__c-1", repo="b/c")],
    )
    assert campaign_repositories(tmp_path / "tasks.jsonl") == frozenset({"lib", "c"})
```

(Use the existing `row(...)` helper in `test_tasks.py` if its signature differs; the rows must otherwise pass every filter. `build_task` comes from `tests/traces/conftest.py`.)

`tests/traces/test_cli.py`:

```python
def test_select_excludes_an_earlier_campaign_and_records_the_salt(tmp_path: Path) -> None:
    earlier = select_campaign(tmp_path / "earlier", 2)  # existing helper: selects r0/r, r1/r
    rows = tmp_path / "rows.jsonl"
    rows.write_text("".join(json.dumps(row(f"r__r-{i}", f"r{i}/r")) + "\n" for i in range(4)))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"metadata": []}))
    campaign = tmp_path / "heldout"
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
            "--salt",
            "lora-signal-heldout-v1",
            "--per-repo",
            "2",
            "--exclude-campaign",
            str(earlier),
        ]
    )
    selected = {
        json.loads(line)["repo"] for line in (campaign / "tasks.jsonl").read_text().splitlines()
    }
    assert selected.isdisjoint(
        {json.loads(line)["repo"] for line in (earlier / "tasks.jsonl").read_text().splitlines()}
    )
    source = json.loads((campaign / "source.json").read_text())
    assert source["salt"] == "lora-signal-heldout-v1"
    assert source["per_repo"] == 2
    assert source["excluded_campaigns"] == [str(earlier.resolve())]
```

Adapt to the existing `select_campaign` helper's signature (it selects `n` rows `r__r-i` from repos `ri/r` into a campaign and returns its path); if it builds the rows itself, call it for the earlier campaign only.

- [ ] **Step 2: Run** `uv --no-config run --locked pytest tests/traces/test_tasks.py tests/traces/test_cli.py -q` — Expected: FAIL (`salt` / `excluded_names` / `campaign_repositories` / CLI options unknown).

- [ ] **Step 3: Implement** in `src/gemma4_agent/traces/tasks.py`:

```python
def sample_rank(instance_id: str, salt: str = SAMPLE_SALT) -> str:
    return hashlib.sha256(f"{salt}:{instance_id}".encode()).hexdigest()
```

In `select_tasks`, add keyword-only `salt: str = SAMPLE_SALT` and `excluded_names: frozenset[str] = frozenset()`; after `reason = rejection_reason(row, excluded_repos)` add:

```python
        if reason is None and repository_name(row["repo"]) in excluded_names:
            reason = "seen_repository"
```

and sort with `key=lambda item: sample_rank(item.instance_id, salt)`. Add:

```python
def campaign_repositories(tasks_file: Path) -> frozenset[str]:
    """Repository names of a campaign's tasks, owner-insensitive, for excluding them later."""
    return frozenset(repository_name(task.repo) for task in read_tasks(tasks_file).values())
```

In `cli.py`, `command_select` becomes:

```python
def command_select(args: argparse.Namespace) -> None:
    rows = load_rows(args.rows)
    earlier = [path.resolve() for path in args.exclude_campaign]
    names = frozenset().union(*(campaign_repositories(path / "tasks.jsonl") for path in earlier))
    tasks, counts = select_tasks(
        rows,
        excluded_repositories(args.cv2_manifest),
        size=args.size,
        per_repo=args.per_repo,
        only=frozenset(args.instance_id),
        salt=args.salt,
        excluded_names=names,
    )
    args.campaign.mkdir(parents=True, exist_ok=True)
    write_tasks(args.campaign / "tasks.jsonl", tasks)
    _write_json(args.campaign / "selection_funnel.json", counts)
    source = {
        "dataset": SOURCE_DATASET,
        "revision": args.revision,
        "rows": str(args.rows),
        "salt": args.salt,
        "per_repo": args.per_repo,
        "excluded_campaigns": [str(path) for path in earlier],
    }
    _write_json(args.campaign / "source.json", source)
    print(json.dumps(counts), flush=True)
```

and the parser:

```python
    select.add_argument("--per-repo", type=int, default=3, help="Maximum tasks per repository")
    select.add_argument("--salt", default=SAMPLE_SALT, help="Sampling salt")
    select.add_argument(
        "--exclude-campaign",
        type=Path,
        action="append",
        default=[],
        help="Exclude every repository of this campaign's tasks",
    )
```

(import `SAMPLE_SALT` and `campaign_repositories` from `traces.tasks`).

- [ ] **Step 4: Run** `uv --no-config run --locked pytest tests/traces -q` — Expected: all pass; the pilot's selection funnel test still passes unchanged.

- [ ] **Step 5: Shared checks and commit**

```bash
git add src/gemma4_agent/traces/tasks.py src/gemma4_agent/traces/cli.py tests/traces/test_tasks.py tests/traces/test_cli.py
git -c user.name=msm1rnov -c user.email=nepovtorimaria@gmail.com commit -m "Select held-out tasks outside earlier campaigns" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 2: Adapters in rollouts

**Files:**
- Modify: `src/gemma4_agent/traces/harness.py` (`run_phase1`; add `adapter_manifest`, `register_models`)
- Test: `tests/traces/test_harness.py`

**Interfaces:**
- Produces: `adapter_manifest(submission: Path) -> Any` (the official `AdapterManifest`); `register_models(models: Any, names: list[str], make_model: Callable[[str], Any]) -> None` registering `MODEL_ALIAS` and each adapter name; `run_phase1` passes `adapter_manifest=` to `EvalConfig` when the package has adapters.

- [ ] **Step 1: Write the failing tests** in `tests/traces/test_harness.py`:

```python
class FakeRegistry:
    def __init__(self) -> None:
        self.models: dict[str, str] = {}

    def register(self, name: str, model: str) -> None:
        self.models[name] = model


def test_the_base_model_and_every_adapter_are_registered() -> None:
    registry = FakeRegistry()
    register_models(registry, ["compact-v1"], lambda name: "openai/" + name)
    assert registry.models == {
        "gemma-4-31b-it-qat-w4a16-ct": "openai/gemma-4-31b-it-qat-w4a16-ct",
        "compact-v1": "openai/compact-v1",
    }


def test_adapters_are_discovered_with_the_official_extensions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, object]] = []

    def discover(path: str, adapter_extensions: object = None) -> object:
        calls.append((path, adapter_extensions))
        return types.SimpleNamespace(adapters={"compact-v1": object()})

    monkeypatch.setitem(
        sys.modules, "adk_submission", types.SimpleNamespace(discover_adapters=discover)
    )
    monkeypatch.setitem(
        sys.modules,
        "swegemma.config",
        types.SimpleNamespace(ALLOWED_ADAPTER_EXTENSIONS=frozenset({".safetensors"})),
    )
    manifest = adapter_manifest(tmp_path)
    assert sorted(manifest.adapters) == ["compact-v1"]
    assert calls == [(str(tmp_path), frozenset({".safetensors"}))]


def test_write_submission_keeps_the_adapters(tmp_path: Path) -> None:
    source = tmp_path / "package"
    (source / "configs").mkdir(parents=True)
    (source / "configs/sampling.yaml").write_text("temperature: 0.2\n")
    (source / "adapters/compact-v1").mkdir(parents=True)
    (source / "adapters/compact-v1/adapter_config.json").write_text("{}")
    write_submission(source, tmp_path / "out", BOUNDED)
    assert (tmp_path / "out/adapters/compact-v1/adapter_config.json").is_file()
```

(Top-level imports: `sys`, `types`, `pytest`, and `BOUNDED, adapter_manifest, register_models, write_submission` from `gemma4_agent.traces.harness`.)

- [ ] **Step 2: Run** `uv --no-config run --locked pytest tests/traces/test_harness.py -q` — Expected: FAIL (names missing).

- [ ] **Step 3: Implement** in `harness.py`:

```python
def adapter_manifest(submission: Path) -> Any:
    """The package's adapters as the official harness discovers them."""
    from adk_submission import discover_adapters  # ty: ignore[unresolved-import]
    from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS  # ty: ignore[unresolved-import]

    return discover_adapters(str(submission), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)


def register_models(models: Any, names: list[str], make_model: Callable[[str], Any]) -> None:
    """Register the base model and each adapter; vLLM serves an adapter under its own name."""
    models.register(MODEL_ALIAS, make_model(MODEL_ALIAS))
    for name in names:
        models.register(name, make_model(name))
```

In `run_phase1`, replace the `models = ModelRegistry()` block with:

```python
def make_model(name: str) -> Any:
    return LiteLlm(
        model="openai/" + name,
        api_base=base_url,
        api_key="EMPTY",
        client=provider,
        timeout=1900,
        num_retries=0,
    )


adapters = adapter_manifest(submission)
models = ModelRegistry()
register_models(models, sorted(adapters.adapters), make_model)
```

and add to the `EvalConfig(...)` call `**({"adapter_manifest": adapters} if adapters.adapters else {})`. Import `Callable` from `collections.abc`.

- [ ] **Step 4: Run** `uv --no-config run --locked pytest tests/traces -q` — Expected: all pass.

- [ ] **Step 5: Shared checks and commit**

```bash
git add src/gemma4_agent/traces/harness.py tests/traces/test_harness.py
git -c user.name=msm1rnov -c user.email=nepovtorimaria@gmail.com commit -m "Register a package's adapters in rollouts" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 3: LoRA serving and memory fractions

**Files:**
- Modify: `src/gemma4_agent/traces/serving.py` (`start_servers`, `serve_forever`; add `gpu_memory`, `memory_fraction`, `LORA_SETTINGS`)
- Modify: `src/gemma4_agent/traces/cli.py` (`command_serve`, `serve` parser)
- Test: `tests/traces/test_serving.py`, `tests/traces/test_cli.py`

**Interfaces:**
- Consumes: `harness.adapter_manifest` (Task 2).
- Produces: `gpu_memory(gpus: list[int]) -> dict[int, tuple[int, int]]` (free, total MiB); `memory_fraction(free_mib: int, total_mib: int, reserve_mib: int = 4096, ceiling: float = 0.90) -> float`; `start_servers(root, diagnostic, gpus, base_port, cuda_compat=None, *, adapters_from: Path | None = None, memory: dict[int, float] | None = None)`; `serve_forever(..., adapters_from=None, memory=None)`; CLI `serve --adapters-from PACKAGE`.

- [ ] **Step 1: Write the failing tests** in `tests/traces/test_serving.py`. First extend the fakes: `FakeConfig.__init__` keeps every field (`self.fields = fields; self.port = fields["port"]`); `FakeServer.__init__(self, config, adapter_manifest=None)` stores `self.config = config` and `self.adapter_manifest = adapter_manifest`. The existing `fake_vllm` fixture must also patch the health/models HTTP call; add a `models` list it returns for `GET /v1/models` (shape `{"data": [{"id": name}, ...]}`) and keep `/health` returning 200. Then:

```python
@pytest.mark.parametrize(
    ("free", "total", "expected"),
    [(81000, 81559, 0.90), (64000, 81559, 0.735), (30000, 81559, None)],
)
def test_memory_fraction_leaves_room_for_other_processes(
    free: int, total: int, expected: float | None
) -> None:
    if expected is None:
        with pytest.raises(RuntimeError, match="30000 MiB free"):
            memory_fraction(free, total)
    else:
        assert memory_fraction(free, total) == expected


def test_defaults_serve_without_lora(fake_vllm: Any, tmp_path: Path) -> None:
    start_servers(tmp_path, tmp_path / "diag", [6, 7], 8600)
    configs = [server.config.fields for server in FakeServer.started]
    assert all(c["enable_lora"] is False and c["gpu_memory_utilization"] == 0.90 for c in configs)
    assert all(server.adapter_manifest is None for server in FakeServer.started)


def test_an_adapter_package_enables_lora_with_competition_settings(
    fake_vllm: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = types.SimpleNamespace(adapters={"compact-v1": object()})
    monkeypatch.setattr(serving, "adapter_manifest", lambda path: manifest)
    fake_vllm.models = ["gemma-4-31b-it-qat-w4a16-ct", "compact-v1"]
    start_servers(
        tmp_path, tmp_path / "diag", [6, 7], 8600, adapters_from=tmp_path, memory={6: 0.735}
    )
    fields = [server.config.fields for server in FakeServer.started]
    assert [(f["enable_lora"], f["max_loras"], f["max_lora_rank"]) for f in fields] == [
        (True, 8, 128)
    ] * 2
    assert [f["gpu_memory_utilization"] for f in fields] == [0.735, 0.90]
    assert all(server.adapter_manifest is manifest for server in FakeServer.started)


def test_a_missing_adapter_stops_serving(
    fake_vllm: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = types.SimpleNamespace(adapters={"compact-v1": object()})
    monkeypatch.setattr(serving, "adapter_manifest", lambda path: manifest)
    fake_vllm.models = ["gemma-4-31b-it-qat-w4a16-ct"]
    with pytest.raises(RuntimeError, match="compact-v1"):
        start_servers(tmp_path, tmp_path / "diag", [6], 8600, adapters_from=tmp_path)
    assert all(server.stopped for server in FakeServer.started)


def test_a_package_without_adapters_is_refused(
    fake_vllm: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        serving, "adapter_manifest", lambda path: types.SimpleNamespace(adapters={})
    )
    with pytest.raises(ValueError, match="no adapters"):
        start_servers(tmp_path, tmp_path / "diag", [6], 8600, adapters_from=tmp_path)


def test_gpu_memory_reads_free_and_total(monkeypatch: pytest.MonkeyPatch) -> None:
    output = "6, 64000, 81559\n7, 81000, 81559\n"
    monkeypatch.setattr(
        serving.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout=output)
    )
    assert gpu_memory([7]) == {7: (81000, 81559)}
```

In `tests/traces/test_cli.py`, a test that `main(["serve", "--campaign", c, "--gpus", "6,7", "--adapters-from", pkg])` calls `serving.serve_forever` (monkeypatched to record its arguments) with `adapters_from=Path(pkg)` and `memory` computed from a monkeypatched `serving.gpu_memory` returning `{6: (64000, 81559), 7: (81000, 81559)}` → `{6: 0.735, 7: 0.9}`.

- [ ] **Step 2: Run** `uv --no-config run --locked pytest tests/traces/test_serving.py tests/traces/test_cli.py -q` — Expected: FAIL.

- [ ] **Step 3: Implement** in `serving.py` (import `subprocess` and `from gemma4_agent.traces.harness import MODEL_ALIAS, adapter_manifest`):

```python
LORA_SETTINGS = {"enable_lora": True, "max_loras": 8, "max_lora_rank": 128}


def gpu_memory(gpus: list[int]) -> dict[int, tuple[int, int]]:
    """Free and total MiB of the given physical GPUs."""
    output = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    table = {}
    for line in output.strip().splitlines():
        index, free, total = (int(value) for value in line.split(","))
        table[index] = (free, total)
    return {gpu: table[gpu] for gpu in gpus}


def memory_fraction(
    free_mib: int, total_mib: int, reserve_mib: int = 4096, ceiling: float = 0.90
) -> float:
    """vLLM's memory fraction, leaving room for processes already on the GPU."""
    fraction = min(ceiling, (free_mib - reserve_mib) / total_mib)
    if fraction <= 0.5:
        raise RuntimeError(f"GPU has {free_mib} MiB free of {total_mib}; not enough to serve")
    return round(fraction, 3)
```

`start_servers` gains `*, adapters_from: Path | None = None, memory: dict[int, float] | None = None`. Before building servers:

```python
    manifest = adapter_manifest(adapters_from) if adapters_from is not None else None
    if manifest is not None and not manifest.adapters:
        raise ValueError(f"Package {adapters_from} has no adapters")
    lora = LORA_SETTINGS if manifest is not None else {"enable_lora": False}
```

In `VllmConfig(...)` replace `enable_lora=False` with `**lora` and `gpu_memory_utilization=0.90` with `gpu_memory_utilization=(memory or {}).get(gpu, 0.90)`; construct `VllmServer(config, adapter_manifest=manifest)` when `manifest` is not None, else `VllmServer(config)`. After the health loop (inside the same `try`), when `manifest` is not None:

```python
            for offset in range(len(gpus)):
                served = httpx.get(
                    f"http://127.0.0.1:{base_port + offset}/v1/models", trust_env=False, timeout=30
                ).json()
                names = {item["id"] for item in served["data"]}
                missing = sorted(set(manifest.adapters) - names)
                if missing:
                    raise RuntimeError(f"Adapters {missing} are absent from the live model list")
```

`serve_forever` passes `adapters_from` and `memory` through. In `cli.py`:

```python
def command_serve(args: argparse.Namespace) -> None:
    from gemma4_agent.traces import serving

    gpus = [int(gpu) for gpu in args.gpus.split(",")]
    memory = {
        gpu: serving.memory_fraction(*values) for gpu, values in serving.gpu_memory(gpus).items()
    }
    serving.serve_forever(
        ROOT,
        args.campaign / "serving",
        gpus,
        args.base_port,
        Path(args.cuda_compat).expanduser() if args.cuda_compat else None,
        adapters_from=args.adapters_from,
        memory=memory,
    )
```

and `serve.add_argument("--adapters-from", type=Path, default=None, help="Submission package whose adapters vLLM serves")`. With an empty GPU the computed fraction is 0.90, as before.

- [ ] **Step 4: Run** `uv --no-config run --locked pytest tests/traces -q` — Expected: all pass.

- [ ] **Step 5: Shared checks and commit**

```bash
git add src/gemma4_agent/traces/serving.py src/gemma4_agent/traces/cli.py tests/traces/test_serving.py tests/traces/test_cli.py
git -c user.name=msm1rnov -c user.email=nepovtorimaria@gmail.com commit -m "Serve adapters and fit vLLM into the free GPU memory" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 4: Training rows, spans and token masks

**Files:**
- Create: `src/gemma4_agent/training/__init__.py` (empty), `src/gemma4_agent/training/data.py`
- Test: `tests/training/test_data.py`

**Interfaces:**
- Produces: `IGNORE = -100`; `Render = Callable[[list[dict], list[dict], bool], str]`; `Tokenize = Callable[[str], tuple[list[int], list[tuple[int, int]]]]`; `RowMismatch(ValueError)`; `Example(key: str, input_ids: tuple[int, ...], labels: tuple[int, ...])`; `vllm_messages(messages) -> list[dict]`; `trained_spans(messages, tools, loss_from, render) -> tuple[str, tuple[tuple[int, int], ...]]`; `token_labels(ids, offsets, spans) -> list[int]`; `build_examples(rows, render, tokenize, max_tokens=32768) -> tuple[list[Example], Counter[str]]`; `template_renderer(model_dir: Path) -> Render`; `template_tokenizer(model_dir: Path) -> Tokenize`.

- [ ] **Step 1: Write the failing tests** `tests/training/test_data.py`:

```python
import json
from collections.abc import Callable
from typing import Any

import jinja2
import pytest

from gemma4_agent.training.data import (
    IGNORE,
    RowMismatch,
    build_examples,
    token_labels,
    trained_spans,
    vllm_messages,
)

# Reproduces the real template's shape: one model turn per episode, thoughts of tool-calling
# turns kept, tool calls ending with <|tool_response>, tool results inside the model turn.
TEMPLATE = (
    "{%- for m in messages -%}"
    "{%- if m.role in ['system', 'user'] -%}<|turn>{{ m.role }}\n{{ m.content }}<turn|>\n"
    "{%- elif m.role == 'assistant' -%}"
    "{%- if loop.index0 == 0 or messages[loop.index0 - 1].role != 'tool' -%}<|turn>model\n{%- endif -%}"
    "{%- if m.reasoning_content and m.tool_calls -%}<|channel>thought\n{{ m.reasoning_content }}\n<channel|>{%- endif -%}"
    "{%- for c in m.tool_calls or [] -%}<|tool_call>call:{{ c.function.name }}{{ c.function.arguments | tojson }}<tool_call|>{%- endfor -%}"
    "{%- if m.tool_calls -%}<|tool_response>{%- else -%}{{ m.content }}<turn|>\n{%- endif -%}"
    "{%- elif m.role == 'tool' -%}tool:{{ m.content }}<tool_response|>"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt and messages[-1].role != 'tool' -%}<|turn>model\n{%- endif -%}"
)


def render(messages: list[dict[str, Any]], tools: list[dict[str, Any]], generation: bool) -> str:
    return jinja2.Template(TEMPLATE).render(
        messages=messages, tools=tools, add_generation_prompt=generation
    )


def characters(text: str) -> tuple[list[int], list[tuple[int, int]]]:
    return [ord(c) for c in text], [(i, i + 1) for i in range(len(text))]


def call(identifier: str, name: str, arguments: str) -> dict[str, Any]:
    return {
        "id": identifier,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


EPISODE = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "task"},
    {
        "role": "assistant",
        "reasoning_content": "t1",
        "tool_calls": [call("a", "read", '{"p": "x"}')],
    },
    {"role": "tool", "tool_call_id": "a", "content": "X"},
    {"role": "assistant", "reasoning_content": "t2", "tool_calls": [call("b", "edit", "")]},
    {"role": "tool", "tool_call_id": "b", "content": "ok"},
    {"role": "assistant", "content": "Done."},
]


def test_vllm_messages_parse_arguments_like_vllm() -> None:
    prepared = vllm_messages(EPISODE + [{"role": "assistant", "content": "x", "tool_calls": []}])
    assert prepared[2]["tool_calls"][0]["function"]["arguments"] == {"p": "x"}
    assert prepared[4]["tool_calls"][0]["function"]["arguments"] == {}
    assert "tool_calls" not in prepared[-1]
    assert EPISODE[2]["tool_calls"][0]["function"]["arguments"] == '{"p": "x"}'


def test_spans_are_exactly_what_the_model_generated() -> None:
    text, spans = trained_spans(EPISODE, [], 2, render)
    assert [text[a:b] for a, b in spans] == [
        '<|channel>thought\nt1\n<channel|><|tool_call>call:read{"p": "x"}<tool_call|><|tool_response>',
        "<|channel>thought\nt2\n<channel|><|tool_call>call:edit{}<tool_call|><|tool_response>",
        "Done.<turn|>\n",
    ]
    assert "tool:X" not in "".join(text[a:b] for a, b in spans)


def test_messages_before_loss_from_are_context() -> None:
    _, spans = trained_spans(EPISODE, [], 4, render)
    assert len(spans) == 2


def test_a_template_that_rewrites_history_is_refused() -> None:
    def unstable(
        messages: list[dict[str, Any]], tools: list[dict[str, Any]], generation: bool
    ) -> str:
        return render(messages, tools, generation) + f"[{len(messages)}]"

    with pytest.raises(RowMismatch):
        trained_spans(EPISODE, [], 2, unstable)


def test_labels_keep_only_tokens_inside_spans() -> None:
    ids, offsets = characters("abcdef")
    assert token_labels(ids, offsets, ((1, 3),)) == [
        IGNORE,
        ord("b"),
        ord("c"),
        IGNORE,
        IGNORE,
        IGNORE,
    ]


def test_build_examples_counts_what_it_skips() -> None:
    good = {
        "task_id": "t",
        "row_kind": "agent",
        "segment": 0,
        "loss_from": 2,
        "messages": EPISODE,
        "tools": [],
    }
    long = good | {
        "task_id": "long",
        "messages": EPISODE[:2] + [{"role": "assistant", "content": "y" * 500}],
    }
    examples, skipped = build_examples([good, long], render, characters, max_tokens=300)
    assert [example.key for example in examples] == ["t:agent:0"]
    assert skipped == {"too_long": 1}
    assert sum(label != IGNORE for label in examples[0].labels) > 0
```

The first span starts after the generation prompt `<|turn>model\n`, which is context the harness adds, not text the model generated.

- [ ] **Step 2: Run** `uv --no-config run --locked pytest tests/training/test_data.py -q` — Expected: FAIL (module missing).

- [ ] **Step 3: Implement** `src/gemma4_agent/training/data.py`:

```python
import copy
import json
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

IGNORE = -100
MAX_TOKENS = 32768
TEMPLATE_KWARGS = {"enable_thinking": True}

Render = Callable[[list[dict[str, Any]], list[dict[str, Any]], bool], str]
Tokenize = Callable[[str], tuple[list[int], list[tuple[int, int]]]]


class RowMismatch(ValueError):
    """A rendering that is not a prefix of the next one; its spans cannot be trusted."""


@dataclass(frozen=True)
class Example:
    key: str
    input_ids: tuple[int, ...]
    labels: tuple[int, ...]


def vllm_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Messages as vLLM hands them to the chat template: tool-call arguments as objects."""
    prepared = copy.deepcopy(messages)
    for message in prepared:
        if message.get("role") != "assistant" or "tool_calls" not in message:
            continue
        calls = message["tool_calls"]
        if not isinstance(calls, list):
            continue
        if not calls:
            message.pop("tool_calls")
            continue
        for item in calls:
            arguments = item["function"].get("arguments")
            if not arguments:
                item["function"]["arguments"] = {}
            elif not isinstance(arguments, dict | list):
                item["function"]["arguments"] = json.loads(arguments)
    return prepared


def trained_spans(
    messages: list[dict[str, Any]], tools: list[dict[str, Any]], loss_from: int, render: Render
) -> tuple[str, tuple[tuple[int, int], ...]]:
    """The full rendering and the character spans the model generated from `loss_from` on."""
    prepared = vllm_messages(messages)
    full = render(prepared, tools, False)
    spans: list[tuple[int, int]] = []
    for index in range(loss_from, len(prepared)):
        if prepared[index].get("role") != "assistant":
            continue
        before = render(prepared[:index], tools, True)
        after = render(prepared[: index + 1], tools, False)
        if not after.startswith(before) or not full.startswith(after):
            raise RowMismatch(f"Rendering of message {index} is not prefix-stable")
        spans.append((len(before), len(after)))
    return full, tuple(spans)


def token_labels(
    ids: list[int], offsets: list[tuple[int, int]], spans: tuple[tuple[int, int], ...]
) -> list[int]:
    """Keep a token's id only when the token lies fully inside a generated span."""
    labels = []
    for token, (start, end) in zip(ids, offsets, strict=True):
        inside = end > start and any(low <= start and end <= high for low, high in spans)
        labels.append(token if inside else IGNORE)
    return labels


def build_examples(
    rows: Iterable[dict[str, Any]], render: Render, tokenize: Tokenize, max_tokens: int = MAX_TOKENS
) -> tuple[list[Example], Counter[str]]:
    examples: list[Example] = []
    skipped: Counter[str] = Counter()
    for row in rows:
        key = f"{row['task_id']}:{row['row_kind']}:{row['segment']}"
        try:
            text, spans = trained_spans(row["messages"], row["tools"], row["loss_from"], render)
        except RowMismatch:
            skipped["prefix_mismatch"] += 1
            continue
        ids, offsets = tokenize(text)
        if len(ids) > max_tokens:
            skipped["too_long"] += 1
            continue
        labels = token_labels(ids, offsets, spans)
        if all(label == IGNORE for label in labels):
            skipped["no_trained_tokens"] += 1
            continue
        examples.append(Example(key, tuple(ids), tuple(labels)))
    return examples, skipped


def template_renderer(model_dir: Path) -> Render:
    """Render with the model's own chat template, as vLLM does for scoring."""
    from transformers import AutoTokenizer  # ty: ignore[unresolved-import]

    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    def render(
        messages: list[dict[str, Any]], tools: list[dict[str, Any]], generation: bool
    ) -> str:
        return tokenizer.apply_chat_template(
            messages,
            tools=tools or None,
            add_generation_prompt=generation,
            tokenize=False,
            **TEMPLATE_KWARGS,
        )

    return render


def template_tokenizer(model_dir: Path) -> Tokenize:
    from transformers import AutoTokenizer  # ty: ignore[unresolved-import]

    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    def tokenize(text: str) -> tuple[list[int], list[tuple[int, int]]]:
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        return list(encoded["input_ids"]), [tuple(pair) for pair in encoded["offset_mapping"]]

    return tokenize
```

- [ ] **Step 4: Run** `uv --no-config run --locked pytest tests/training -q` — Expected: pass.

- [ ] **Step 5: Shared checks and commit**

```bash
git add src/gemma4_agent/training/__init__.py src/gemma4_agent/training/data.py tests/training/test_data.py
git -c user.name=msm1rnov -c user.email=nepovtorimaria@gmail.com commit -m "Render training rows into generated-token masks" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 5: Adapter checks and the zero adapter

**Files:**
- Create: `src/gemma4_agent/training/adapter.py`
- Test: `tests/training/test_adapter.py`

**Interfaces:**
- Produces: `ADAPTER_NAME = "compact-v1"`, `MAX_RANK = 128`, `MAX_BYTES = 3 * 1024**3`; `safetensors_header(path) -> dict`; `adapter_problems(directory: Path) -> list[str]`; `zero_lora_b(source: Path, target: Path) -> int`.

- [ ] **Step 1: Write the failing tests** `tests/training/test_adapter.py` (a tiny safetensors writer in the test, no library):

```python
import json
import struct
from pathlib import Path

from gemma4_agent.training.adapter import adapter_problems, safetensors_header, zero_lora_b

LANGUAGE = "base_model.model.model.language_model.layers.0.self_attn.q_proj"


def write_safetensors(path: Path, tensors: dict[str, bytes]) -> None:
    header: dict[str, object] = {}
    offset = 0
    for name, data in tensors.items():
        header[name] = {
            "dtype": "F32",
            "shape": [len(data) // 4],
            "data_offsets": [offset, offset + len(data)],
        }
        offset += len(data)
    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"".join(tensors.values()))


def adapter(tmp_path: Path, tensors: dict[str, bytes], rank: int = 16) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "adapter_config.json").write_text(json.dumps({"r": rank, "lora_alpha": 32}))
    write_safetensors(tmp_path / "adapter_model.safetensors", tensors)
    return tmp_path


GOOD = {f"{LANGUAGE}.lora_A.weight": b"\x01" * 8, f"{LANGUAGE}.lora_B.weight": b"\x02" * 8}


def test_a_language_lora_adapter_passes(tmp_path: Path) -> None:
    assert adapter_problems(adapter(tmp_path, GOOD)) == []


def test_vision_tensors_high_rank_and_missing_files_are_reported(tmp_path: Path) -> None:
    vision = GOOD | {
        "base_model.model.model.vision_tower.encoder.layers.0.q_proj.lora_A.weight": b"\x00" * 4
    }
    assert any("vision_tower" in p for p in adapter_problems(adapter(tmp_path / "a", vision)))
    assert any("rank 256" in p for p in adapter_problems(adapter(tmp_path / "b", GOOD, rank=256)))
    assert any(
        "lora_B" in p
        for p in adapter_problems(
            adapter(tmp_path / "c", {f"{LANGUAGE}.lora_A.weight": b"\x01" * 4})
        )
    )
    (tmp_path / "d").mkdir()
    assert any("adapter_config.json" in p for p in adapter_problems(tmp_path / "d"))


def test_zero_lora_b_zeroes_only_lora_b(tmp_path: Path) -> None:
    source = adapter(tmp_path / "s", GOOD)
    target = tmp_path / "t"
    assert zero_lora_b(source, target) == 1
    data = (target / "adapter_model.safetensors").read_bytes()
    header = safetensors_header(target / "adapter_model.safetensors")
    start = 8 + struct.unpack("<Q", data[:8])[0]
    a, b = (header[f"{LANGUAGE}.lora_{x}.weight"]["data_offsets"] for x in "AB")
    assert data[start + a[0] : start + a[1]] == b"\x01" * 8
    assert data[start + b[0] : start + b[1]] == b"\x00" * 8
    assert json.loads((target / "adapter_config.json").read_text())["r"] == 16
```

- [ ] **Step 2: Run** `uv --no-config run --locked pytest tests/training/test_adapter.py -q` — Expected: FAIL.

- [ ] **Step 3: Implement** `src/gemma4_agent/training/adapter.py`:

```python
import json
import shutil
import struct
from pathlib import Path
from typing import Any

ADAPTER_NAME = "compact-v1"
MAX_RANK = 128
MAX_BYTES = 3 * 1024**3
FILES = ("adapter_config.json", "adapter_model.safetensors")


def safetensors_header(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        (length,) = struct.unpack("<Q", handle.read(8))
        return json.loads(handle.read(length))


def adapter_problems(directory: Path) -> list[str]:
    """Reasons the adapter cannot ship or would touch more than the language model's LoRA."""
    problems = [f"missing {name}" for name in FILES if not (directory / name).is_file()]
    if problems:
        return problems
    rank = json.loads((directory / "adapter_config.json").read_text()).get("r", 0)
    if not 0 < rank <= MAX_RANK:
        problems.append(f"rank {rank} outside 1..{MAX_RANK}")
    keys = [key for key in safetensors_header(directory / FILES[1]) if key != "__metadata__"]
    problems += [
        f"not a language-model LoRA tensor: {key}"
        for key in keys
        if ".language_model." not in key or "lora_" not in key
    ]
    if not any("lora_B" in key for key in keys):
        problems.append("no lora_B tensors")
    size = sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())
    if size >= MAX_BYTES:
        problems.append(f"size {size} bytes is not under 3 GiB")
    return problems


def zero_lora_b(source: Path, target: Path) -> int:
    """Copy an adapter with every lora_B tensor zeroed: served, it must equal the base model."""
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source / FILES[0], target / FILES[0])
    data = bytearray((source / FILES[1]).read_bytes())
    (length,) = struct.unpack("<Q", data[:8])
    start = 8 + length
    zeroed = 0
    for key, info in safetensors_header(source / FILES[1]).items():
        if key != "__metadata__" and "lora_B" in key:
            low, high = info["data_offsets"]
            data[start + low : start + high] = bytes(high - low)
            zeroed += 1
    (target / FILES[1]).write_bytes(bytes(data))
    return zeroed
```

- [ ] **Step 4: Run** `uv --no-config run --locked pytest tests/training -q` — Expected: pass.

- [ ] **Step 5: Shared checks and commit**

```bash
git add src/gemma4_agent/training/adapter.py tests/training/test_adapter.py
git -c user.name=msm1rnov -c user.email=nepovtorimaria@gmail.com commit -m "Check adapters and build a zero adapter" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 6: Training base, memory budget and parity

**Files:**
- Create: `src/gemma4_agent/training/weights.py`
- Test: `tests/training/test_weights.py`

**Interfaces:**
- Consumes: `traces.serving.gpu_memory` (Task 3).
- Produces: `RESERVE_MIB = 6144`; `training_memory(free_mib: dict[int, int], reserve_mib=RESERVE_MIB) -> dict[int, str]` (keys are logical CUDA indices in the given order); `Parity(positions, agreement, mean_abs_diff, passed)`; `parity(reference: list[tuple[int, float]], served: list[tuple[int, float]], *, min_agreement=0.99, max_mean_diff=0.05) -> Parity`; `load_dequantized(model_dir, max_memory) -> Any`; `hf_top1(model, prompt_ids, last=64) -> list[tuple[int, float]]`; `vllm_top1(port, prompt_ids, last=64) -> list[tuple[int, float]]`.

- [ ] **Step 1: Write the failing tests** `tests/training/test_weights.py`:

```python
import pytest

from gemma4_agent.training.weights import parity, training_memory


def test_training_memory_keeps_a_reserve_on_every_gpu() -> None:
    assert training_memory({6: 64000, 7: 81000}) == {0: "57856MiB", 1: "74856MiB"}


def test_a_gpu_without_room_stops_training() -> None:
    with pytest.raises(RuntimeError, match="GPU 6: 20000 MiB free"):
        training_memory({6: 20000, 7: 81000})


def test_parity_tolerates_one_near_tie_in_a_hundred() -> None:
    reference = [(t, -0.1) for t in range(100)]
    served = [(t, -0.12) for t in range(99)] + [(999, -0.7)]
    result = parity(reference, served)
    assert (result.positions, result.agreement, result.passed) == (100, 0.99, True)
    assert result.mean_abs_diff == pytest.approx(0.02)


def test_parity_fails_on_disagreement_or_drift() -> None:
    reference = [(t, -0.1) for t in range(10)]
    assert not parity(reference, [(t + 1, -0.1) for t in range(10)]).passed
    assert not parity(reference, [(t, -0.3) for t in range(10)]).passed
```

- [ ] **Step 2: Run** `uv --no-config run --locked pytest tests/training/test_weights.py -q` — Expected: FAIL.

- [ ] **Step 3: Implement** `src/gemma4_agent/training/weights.py`:

```python
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from gemma4_agent.traces.harness import MODEL_ALIAS

RESERVE_MIB = 6144
MIN_USABLE_MIB = 16384


def training_memory(free_mib: dict[int, int], reserve_mib: int = RESERVE_MIB) -> dict[int, str]:
    """`max_memory` for `device_map="auto"`: each GPU keeps `reserve_mib` free for others."""
    budget: dict[int, str] = {}
    for logical, (gpu, free) in enumerate(free_mib.items()):
        usable = free - reserve_mib
        if usable < MIN_USABLE_MIB:
            raise RuntimeError(
                f"GPU {gpu}: {free} MiB free; training needs at least {MIN_USABLE_MIB + reserve_mib}"
            )
        budget[logical] = f"{usable}MiB"
    return budget


@dataclass(frozen=True)
class Parity:
    positions: int
    agreement: float
    mean_abs_diff: float
    passed: bool


def parity(
    reference: list[tuple[int, float]],
    served: list[tuple[int, float]],
    *,
    min_agreement: float = 0.99,
    max_mean_diff: float = 0.05,
) -> Parity:
    """Compare greedy next tokens and their log-probabilities position by position."""
    pairs = list(zip(reference, served, strict=True))
    same = [(a, b) for a, b in pairs if a[0] == b[0]]
    agreement = len(same) / len(pairs)
    diff = sum(abs(a[1] - b[1]) for a, b in same) / len(same) if same else float("inf")
    return Parity(
        len(pairs), round(agreement, 4), diff, agreement >= min_agreement and diff <= max_mean_diff
    )


def load_dequantized(model_dir: Path, max_memory: dict[int, str]) -> Any:
    """The QAT checkpoint dequantized to bfloat16 and split across the visible GPUs."""
    import torch  # ty: ignore[unresolved-import]
    from transformers import AutoModelForImageTextToText  # ty: ignore[unresolved-import]
    from transformers.utils.quantization_config import (  # ty: ignore[unresolved-import]
        CompressedTensorsConfig,
    )

    return AutoModelForImageTextToText.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,
        device_map="auto",
        max_memory=max_memory,
        quantization_config=CompressedTensorsConfig(run_compressed=False),
    )


def hf_top1(model: Any, prompt_ids: list[int], last: int = 64) -> list[tuple[int, float]]:
    """Greedy token and its log-probability predicting each of the last `last` prompt tokens."""
    import torch  # ty: ignore[unresolved-import]

    text = model.model.language_model
    with torch.no_grad():
        ids = torch.tensor([prompt_ids], device=text.embed_tokens.weight.device)
        hidden = text(input_ids=ids, use_cache=False).last_hidden_state[0]
        picked = hidden[len(prompt_ids) - last - 1 : len(prompt_ids) - 1]
        logits = model.lm_head(picked.to(model.lm_head.weight.device)).float()
        cap = model.config.get_text_config().final_logit_softcapping
        if cap:
            logits = torch.tanh(logits / cap) * cap
        best = torch.log_softmax(logits, dim=-1).max(dim=-1)
    return list(zip(best.indices.tolist(), best.values.tolist(), strict=True))


def vllm_top1(port: int, prompt_ids: list[int], last: int = 64) -> list[tuple[int, float]]:
    """The served model's greedy token and log-probability at the same positions."""
    response = httpx.post(
        f"http://127.0.0.1:{port}/v1/completions",
        json={
            "model": MODEL_ALIAS,
            "prompt": prompt_ids,
            "max_tokens": 1,
            "temperature": 0,
            "prompt_logprobs": 1,
        },
        timeout=600,
        trust_env=False,
    )
    response.raise_for_status()
    positions = response.json()["choices"][0]["prompt_logprobs"][-last:]
    result = []
    for entry in positions:
        token, info = min(entry.items(), key=lambda item: item[1]["rank"])
        result.append((int(token), float(info["logprob"])))
    return result
```

(`hf_top1` row `j` uses hidden state `j - 1`, matching vLLM's `prompt_logprobs[j]`, which scores token `j` given the prefix.)

- [ ] **Step 4: Run** `uv --no-config run --locked pytest tests/training -q` — Expected: pass.

- [ ] **Step 5: Shared checks and commit**

```bash
git add src/gemma4_agent/training/weights.py tests/training/test_weights.py
git -c user.name=msm1rnov -c user.email=nepovtorimaria@gmail.com commit -m "Load dequantized weights within a memory budget and check parity" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 7: LoRA training loop

**Files:**
- Create: `src/gemma4_agent/training/train.py`
- Test: `tests/training/test_train.py`

**Interfaces:**
- Consumes: `Example`, `IGNORE` (Task 4); `load_dequantized` (Task 6).
- Produces: `TrainConfig` (rank 16, alpha 32, dropout 0.05, epochs 3, learning_rate 1e-4, warmup_fraction 0.05, accumulation 8, seed 20261012, max_grad_norm 1.0); `TARGET_MODULES`; `lora_settings(config) -> dict`; `epoch_orders(count, epochs, seed) -> list[list[int]]`; `optimizer_steps(count, epochs, accumulation) -> int`; `sliced_loss(model, input_ids, labels) -> Any`; `train(examples, model_dir, output, config, max_memory, log) -> Path`.

- [ ] **Step 1: Write the failing tests** `tests/training/test_train.py`:

```python
import re

from gemma4_agent.training.train import (
    TARGET_MODULES,
    TrainConfig,
    epoch_orders,
    lora_settings,
    optimizer_steps,
)


def test_targets_are_language_model_projections_only() -> None:
    pattern = re.compile(TARGET_MODULES)
    assert pattern.fullmatch("model.language_model.layers.3.self_attn.q_proj")
    assert pattern.fullmatch("model.language_model.layers.3.mlp.down_proj")
    assert not pattern.fullmatch("model.vision_tower.encoder.layers.0.self_attn.q_proj")
    assert not pattern.fullmatch("lm_head")


def test_lora_settings_follow_the_spec() -> None:
    settings = lora_settings(TrainConfig())
    assert (settings["r"], settings["lora_alpha"], settings["lora_dropout"]) == (16, 32, 0.05)
    assert settings["target_modules"] == TARGET_MODULES


def test_epochs_reshuffle_deterministically() -> None:
    first = epoch_orders(10, 3, 7)
    assert first == epoch_orders(10, 3, 7)
    assert all(sorted(order) == list(range(10)) for order in first)
    assert first[0] != first[1]


def test_optimizer_steps_count_partial_windows() -> None:
    assert optimizer_steps(217, 3, 8) == 3 * 28
```

- [ ] **Step 2: Run** `uv --no-config run --locked pytest tests/training/test_train.py -q` — Expected: FAIL.

- [ ] **Step 3: Implement** `src/gemma4_agent/training/train.py`:

```python
import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gemma4_agent.training.data import IGNORE, Example
from gemma4_agent.training.weights import load_dequantized

TARGET_MODULES = (
    r".*\.language_model\..*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
)


@dataclass(frozen=True)
class TrainConfig:
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    epochs: int = 3
    learning_rate: float = 1e-4
    warmup_fraction: float = 0.05
    accumulation: int = 8
    seed: int = 20261012
    max_grad_norm: float = 1.0


def lora_settings(config: TrainConfig) -> dict[str, Any]:
    return {
        "r": config.rank,
        "lora_alpha": config.alpha,
        "lora_dropout": config.dropout,
        "target_modules": TARGET_MODULES,
        "bias": "none",
    }


def epoch_orders(count: int, epochs: int, seed: int) -> list[list[int]]:
    rng = random.Random(seed)
    orders = []
    for _ in range(epochs):
        order = list(range(count))
        rng.shuffle(order)
        orders.append(order)
    return orders


def optimizer_steps(count: int, epochs: int, accumulation: int) -> int:
    return epochs * math.ceil(count / accumulation)


def sliced_loss(model: Any, input_ids: tuple[int, ...], labels: tuple[int, ...]) -> Any:
    """Cross-entropy at trained positions only, with the model's final logit soft-capping."""
    import torch  # ty: ignore[unresolved-import]

    inner = model.base_model.model
    text = inner.model.language_model
    ids = torch.tensor([input_ids], device=text.embed_tokens.weight.device)
    hidden = text(input_ids=ids, use_cache=False).last_hidden_state[0]
    target = torch.tensor(labels[1:], device=hidden.device)
    keep = (target != IGNORE).nonzero().squeeze(-1)
    picked = hidden[:-1][keep].to(inner.lm_head.weight.device)
    logits = inner.lm_head(picked).float()
    cap = inner.config.get_text_config().final_logit_softcapping
    if cap:
        logits = torch.tanh(logits / cap) * cap
    return torch.nn.functional.cross_entropy(logits, target[keep].to(logits.device))


def train(
    examples: list[Example],
    model_dir: Path,
    output: Path,
    config: TrainConfig,
    max_memory: dict[int, str],
    log: Callable[[dict[str, Any]], None],
) -> Path:
    """Train the adapter and save it after every epoch; return the last epoch's directory."""
    import torch  # ty: ignore[unresolved-import]
    from peft import LoraConfig, get_peft_model  # ty: ignore[unresolved-import]
    from transformers import get_cosine_schedule_with_warmup  # ty: ignore[unresolved-import]

    torch.manual_seed(config.seed)
    base = load_dequantized(model_dir, max_memory)
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    model = get_peft_model(base, LoraConfig(**lora_settings(config)))
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config.learning_rate, weight_decay=0.0)
    steps = optimizer_steps(len(examples), config.epochs, config.accumulation)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, max(1, round(steps * config.warmup_fraction)), steps
    )
    model.train()
    step = 0
    orders = epoch_orders(len(examples), config.epochs, config.seed)
    for epoch, order in enumerate(orders, start=1):
        pending, loss_sum, tokens, started = 0, 0.0, 0, time.monotonic()
        for position, index in enumerate(order, start=1):
            example = examples[index]
            loss = sliced_loss(model, example.input_ids, example.labels)
            (loss / config.accumulation).backward()
            pending += 1
            loss_sum += float(loss)
            tokens += sum(label != IGNORE for label in example.labels)
            if pending == config.accumulation or position == len(order):
                torch.nn.utils.clip_grad_norm_(params, config.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                log(
                    {
                        "epoch": epoch,
                        "step": step,
                        "loss": loss_sum / pending,
                        "trained_tokens": tokens,
                        "seconds": time.monotonic() - started,
                        "learning_rate": scheduler.get_last_lr()[0],
                    }
                )
                pending, loss_sum, tokens, started = 0, 0.0, 0, time.monotonic()
        model.save_pretrained(output / f"epoch-{epoch}")
    return output / f"epoch-{config.epochs}"
```

- [ ] **Step 4: Run** `uv --no-config run --locked pytest tests/training -q` — Expected: pass.

- [ ] **Step 5: Shared checks and commit**

```bash
git add src/gemma4_agent/training/train.py tests/training/test_train.py
git -c user.name=msm1rnov -c user.email=nepovtorimaria@gmail.com commit -m "Train the LoRA adapter with a loss at trained positions only" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 8: Paired comparison

**Files:**
- Create: `src/gemma4_agent/training/compare.py`
- Test: `tests/training/test_compare.py`

**Interfaces:**
- Consumes: rollout status records (`jobs/rollout/<task>/bounded/status.json`: `status`, `resolved`, `cost` with `l4_seconds`, `tool_calls`, `output_tokens`, `summaries`, `phase1.error`) and `traces.tasks.read_tasks`.
- Produces: `load_arm(campaign: Path) -> dict[str, dict]` (task → bounded status, only `rollout_done`); `paired(control, candidate) -> dict`; `cluster_interval(control, candidate, repos, replicates=2000, seed=548) -> tuple[float, float]`; `decision(net, n, interval) -> str`; `arm_metrics(statuses) -> dict`; `report(control_campaign, candidate_campaign) -> dict`; `render(report) -> str`.

- [ ] **Step 1: Write the failing tests** `tests/training/test_compare.py`:

```python
from dataclasses import asdict
from pathlib import Path

from gemma4_agent.traces.cost import trace_cost
from gemma4_agent.traces.jobs import write_status
from gemma4_agent.traces.tasks import write_tasks
from gemma4_agent.training.compare import (
    arm_metrics,
    cluster_interval,
    decision,
    load_arm,
    paired,
    report,
)


def test_paired_counts_gains_and_losses_on_shared_tasks() -> None:
    result = paired({"a": True, "b": False, "c": False}, {"a": True, "b": True, "d": True})
    assert result == {
        "tasks": 2,
        "control_resolved": 1,
        "candidate_resolved": 2,
        "gained": ["b"],
        "lost": [],
        "net": 1,
    }


def test_cluster_interval_is_deterministic_and_covers_the_effect() -> None:
    control = {f"t{i}": False for i in range(40)}
    candidate = {f"t{i}": i < 20 for i in range(40)}
    repos = {f"t{i}": f"r{i % 10}" for i in range(40)}
    low, high = cluster_interval(control, candidate, repos)
    assert (low, high) == cluster_interval(control, candidate, repos)
    assert 0 < low <= 20 <= high


def test_decision_thresholds_scale_with_the_task_count() -> None:
    assert decision(8, 160, (1.0, 15.0)) == "signal"
    assert decision(8, 160, (-1.0, 15.0)) == "no_effect"
    assert decision(-8, 160, (-15.0, -1.0)) == "hurts"
    assert decision(3, 160, (0.5, 6.0)) == "no_effect"


def test_arm_metrics_summarize_costs_and_timeouts() -> None:
    cost = asdict(trace_cost([(1000, 100), (900, 50)], 3, 5.0, summaries=1))
    statuses = [
        {"resolved": True, "cost": cost, "phase1": {"error": None}},
        {
            "resolved": False,
            "cost": cost,
            "phase1": {"error": "Agent exceeded session timeout (6.0 min)"},
        },
    ]
    metrics = arm_metrics(statuses)
    assert (metrics["resolved"], metrics["timeouts"], metrics["tasks"]) == (1, 1, 2)
    assert metrics["summaries"]["median"] == 1


def test_report_reads_two_campaigns(tmp_path: Path, make_task) -> None:
    for name, outcome in (("control", False), ("candidate", True)):
        campaign = tmp_path / name
        write_tasks(campaign / "tasks.jsonl", [make_task()])
        cost = asdict(trace_cost([(1000, 100)], 1, 1.0))
        write_status(
            campaign / "jobs/rollout" / make_task().instance_id / "bounded",
            {
                "status": "rollout_done",
                "resolved": outcome,
                "cost": cost,
                "phase1": {"error": None},
            },
        )
    result = report(tmp_path / "control", tmp_path / "candidate")
    assert result["paired"]["gained"] == [make_task().instance_id]
    assert load_arm(tmp_path / "control")[make_task().instance_id]["resolved"] is False
```

(`make_task` is the conftest fixture; add it as a typed parameter.)

- [ ] **Step 2: Run** `uv --no-config run --locked pytest tests/training/test_compare.py -q` — Expected: FAIL.

- [ ] **Step 3: Implement** `src/gemma4_agent/training/compare.py`:

```python
import random
from pathlib import Path
from typing import Any

from gemma4_agent.traces.jobs import read_status
from gemma4_agent.traces.report import distribution
from gemma4_agent.traces.tasks import read_tasks

THRESHOLD = 0.05


def load_arm(campaign: Path) -> dict[str, dict[str, Any]]:
    """The bounded rollout status of every task of the campaign that finished its rollout."""
    arm = {}
    for task_id in read_tasks(campaign / "tasks.jsonl"):
        status = read_status(campaign / "jobs/rollout" / task_id / "bounded")
        if status and status.get("status") == "rollout_done":
            arm[task_id] = status
    return arm


def paired(control: dict[str, bool], candidate: dict[str, bool]) -> dict[str, Any]:
    shared = sorted(set(control) & set(candidate))
    gained = [t for t in shared if candidate[t] and not control[t]]
    lost = [t for t in shared if control[t] and not candidate[t]]
    return {
        "tasks": len(shared),
        "control_resolved": sum(control[t] for t in shared),
        "candidate_resolved": sum(candidate[t] for t in shared),
        "gained": gained,
        "lost": lost,
        "net": len(gained) - len(lost),
    }


def cluster_interval(
    control: dict[str, bool],
    candidate: dict[str, bool],
    repos: dict[str, str],
    replicates: int = 2000,
    seed: int = 548,
) -> tuple[float, float]:
    """95% interval of the resolved difference, resampling repositories with replacement."""
    shared = sorted(set(control) & set(candidate))
    clusters: dict[str, list[str]] = {}
    for task in shared:
        clusters.setdefault(repos[task], []).append(task)
    names = sorted(clusters)
    rng = random.Random(seed)
    values = []
    for _ in range(replicates):
        sample = [rng.choice(names) for _ in names]
        values.append(
            sum(int(candidate[t]) - int(control[t]) for name in sample for t in clusters[name])
        )
    values.sort()
    return float(values[int(0.025 * replicates)]), float(values[int(0.975 * replicates) - 1])


def decision(net: int, n: int, interval: tuple[float, float]) -> str:
    if net >= THRESHOLD * n and interval[0] > 0:
        return "signal"
    if net <= -THRESHOLD * n:
        return "hurts"
    return "no_effect"


def arm_metrics(statuses: list[dict[str, Any]]) -> dict[str, Any]:
    costs = [status["cost"] for status in statuses]
    return {
        "tasks": len(statuses),
        "resolved": sum(bool(status["resolved"]) for status in statuses),
        "timeouts": sum(
            "timeout" in str(status["phase1"].get("error") or "").lower() for status in statuses
        ),
        **{
            metric: distribution([float(cost.get(metric, 0)) for cost in costs])
            for metric in ("l4_seconds", "tool_calls", "output_tokens", "summaries")
        },
    }


def report(control_campaign: Path, candidate_campaign: Path) -> dict[str, Any]:
    control, candidate = load_arm(control_campaign), load_arm(candidate_campaign)
    shared = sorted(set(control) & set(candidate))
    tasks = read_tasks(control_campaign / "tasks.jsonl")
    outcome_control = {t: bool(control[t]["resolved"]) for t in shared}
    outcome_candidate = {t: bool(candidate[t]["resolved"]) for t in shared}
    pair = paired(outcome_control, outcome_candidate)
    interval = cluster_interval(
        outcome_control, outcome_candidate, {t: tasks[t].repo for t in shared}
    )
    return {
        "paired": pair,
        "interval": interval,
        "decision": decision(pair["net"], pair["tasks"], interval),
        "control": arm_metrics([control[t] for t in shared]),
        "candidate": arm_metrics([candidate[t] for t in shared]),
    }


def render(result: dict[str, Any]) -> str:
    pair, low_high = result["paired"], result["interval"]
    lines = [
        "# LoRA signal check",
        "",
        f"Tasks: {pair['tasks']}; control {pair['control_resolved']}, candidate {pair['candidate_resolved']}; "
        f"gained {len(pair['gained'])}, lost {len(pair['lost'])}, net {pair['net']:+d}; "
        f"95% repository-cluster interval {low_high[0]:+.0f} to {low_high[1]:+.0f}; decision: {result['decision']}.",
        "",
        "| Arm | Resolved | Timeouts | L4 s median / p90 | Tool calls median | Output tokens median | Summaries median |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("control", "candidate"):
        m = result[name]
        lines.append(
            f"| {name} | {m['resolved']} | {m['timeouts']} | {m['l4_seconds']['median']:.1f} / {m['l4_seconds']['p90']:.1f} "
            f"| {m['tool_calls']['median']:.0f} | {m['output_tokens']['median']:.0f} | {m['summaries']['median']:.0f} |"
        )
    lines += [
        "",
        "Gained: " + ", ".join(pair["gained"]),
        "",
        "Lost: " + ", ".join(pair["lost"]),
        "",
    ]
    return "\n".join(lines)
```

- [ ] **Step 4: Run** `uv --no-config run --locked pytest tests/training -q` — Expected: pass.

- [ ] **Step 5: Shared checks and commit**

```bash
git add src/gemma4_agent/training/compare.py tests/training/test_compare.py
git -c user.name=msm1rnov -c user.email=nepovtorimaria@gmail.com commit -m "Compare two evaluation campaigns task by task" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 9: Training CLI and environment

**Files:**
- Create: `src/gemma4_agent/training/cli.py`, `scripts/training/__init__.py` (empty), `scripts/training/run.py`, `runtime/training.in`, `runtime/training.lock`
- Test: `tests/training/test_cli.py`

**Interfaces:**
- Consumes: Tasks 4–8 and `traces.serving.gpu_memory`.
- Produces: `python -m scripts.training.run` with subcommands `examples`, `parity-reference`, `parity-served`, `parity-compare`, `same-completions`, `train`, `check-adapter`, `zero-adapter`, `package`, `compare`; `prompt_ids(example: Example, after: int = 64) -> list[int]`; `package_candidate(control: Path, adapter: Path, output: Path, name: str = ADAPTER_NAME) -> Path`.

- [ ] **Step 1: Write the failing tests** `tests/training/test_cli.py`:

```python
import json
from pathlib import Path

from gemma4_agent.training.cli import main, package_candidate


def control_package(tmp_path: Path) -> Path:
    package = tmp_path / "control"
    (package / "configs").mkdir(parents=True)
    (package / "agent.yaml").write_text(
        "name: swe_agent\nmodel: gemma-4-31b-it-qat-w4a16-ct\ninstruction: !include prompts/system.md\n"
    )
    (package / "configs/sampling.yaml").write_text("temperature: 0.2\n")
    return package


def test_package_adds_the_adapter_and_selects_it(tmp_path: Path) -> None:
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    (adapter / "adapter_model.safetensors").write_bytes(b"x")
    out = package_candidate(control_package(tmp_path), adapter, tmp_path / "candidate")
    text = (out / "agent.yaml").read_text()
    assert "model: gemma-4-31b-it-qat-w4a16-ct\nadapter: compact-v1\n" in text
    assert "!include prompts/system.md" in text
    assert (out / "adapters/compact-v1/adapter_model.safetensors").read_bytes() == b"x"


def test_check_adapter_exits_with_the_problems(tmp_path: Path, capsys) -> None:
    (tmp_path / "empty").mkdir()
    code = main(["check-adapter", "--adapter", str(tmp_path / "empty")])
    assert code == 1
    assert "missing adapter_config.json" in capsys.readouterr().out
```

Also a `compare` CLI test writing two tiny campaigns as in Task 8's report test and asserting `report.md` and `metrics.json` exist with the right decision; a `prompt_ids` test (an example whose first trained label is at index 10 and length 200 gives 74 ids; a short example gives all its ids); and a `parity-compare` test on two small JSON files (passing and failing exit codes).

- [ ] **Step 2: Run** `uv --no-config run --locked pytest tests/training/test_cli.py -q` — Expected: FAIL.

- [ ] **Step 3: Implement** `src/gemma4_agent/training/cli.py` — `main(argv=None) -> int` with argparse subcommands:
  - `examples --dataset FILE --model-dir DIR --output FILE`: `build_examples(read JSONL rows, template_renderer, template_tokenizer)`; write one JSON line per example (`key`, `input_ids`, `labels`) and print `{"examples": n, "skipped": {...}, "trained_tokens": t}`; also write that summary to `<output>.summary.json`.
  - Parity runs in three commands, because the dequantized model needs both GPUs and must be gone before vLLM starts. All use the same prompts: the first 8 examples' `input_ids`, each cut to its first trained token plus 64 tokens (`prompt_ids(example)`; a prompt has at least 65 tokens).
    - `parity-reference --model-dir DIR --examples FILE --gpus 6,7 --output FILE`: load `load_dequantized` with `training_memory` from `gpu_memory`, write `hf_top1` per prompt as JSON.
    - `parity-served --examples FILE --port P --output FILE`: write `vllm_top1` per prompt as JSON.
    - `parity-compare --reference FILE --served FILE --output FILE`: concatenate both, write `asdict(parity(...))` plus per-prompt agreement; return 0 when passed, 1 otherwise.
  - `same-completions --examples FILE --port P --prompts 8 --tokens 64 --models A,B --output FILE`: for each prompt, request `/v1/completions` (prompt as token ids, temperature 0, `max_tokens` 64) from both model names and record whether the texts are identical; return 0 only when all are.
  - `train --model-dir DIR --examples FILE --output DIR --gpus 6,7`: read examples, compute `max_memory = training_memory({g: free for g, (free, total) in gpu_memory(gpus).items()})`, append each log record as a JSON line to `<output>/train_log.jsonl`, call `train(..., TrainConfig(), ...)`, print the final adapter directory.
  - `check-adapter --adapter DIR`: print each problem; return 1 if any, else print `ok` and return 0.
  - `zero-adapter --source DIR --target DIR`: print the number of zeroed tensors.
  - `package --control DIR --adapter DIR --output DIR`: `package_candidate`.
  - `compare --control CAMPAIGN --candidate CAMPAIGN --output DIR`: write `metrics.json` (the `report` dict) and `report.md` (`render`).

  `train` and `parity-reference` set `os.environ["CUDA_VISIBLE_DEVICES"]` from `--gpus` before importing torch, so logical device 0 is the first listed GPU.

  `package_candidate`:

```python
def package_candidate(control: Path, adapter: Path, output: Path, name: str = ADAPTER_NAME) -> Path:
    """The control package plus the adapter, selected by `adapter:` after the model line."""
    shutil.copytree(control, output)
    shutil.copytree(adapter, output / "adapters" / name)
    agent = output / "agent.yaml"
    text = agent.read_text()
    line = f"model: {MODEL_ALIAS}\n"
    if line not in text:
        raise ValueError(f"{agent} does not declare model {MODEL_ALIAS}")
    agent.write_text(text.replace(line, line + f"adapter: {name}\n", 1))
    return output
```

  (text edit, because `agent.yaml` uses `!include` tags that a plain YAML load rejects.)

  `scripts/training/run.py`:

```python
import sys

from gemma4_agent.training.cli import main

if __name__ == "__main__":
    sys.exit(main())
```

  `runtime/training.in` pins the training environment to the evaluator's versions:

```text
torch==2.10.0
transformers==5.13.1
accelerate==1.15.0
compressed-tensors==0.15.0.1
peft==0.17.1
safetensors
jinja2
httpx
pyyaml
```

  Generate `runtime/training.lock` with `uv pip compile runtime/training.in --python-version 3.12 --python-platform x86_64-manylinux_2_31 --torch-backend cu128 --generate-hashes -o runtime/training.lock` (if `peft==0.17.1` does not resolve against `transformers==5.13.1`, use the newest PEFT release that does and record it in the commit message).

- [ ] **Step 4: Run** `uv --no-config run --locked pytest tests/training tests/traces -q` — Expected: pass.

- [ ] **Step 5: Shared checks and commit**

```bash
git add src/gemma4_agent/training/cli.py scripts/training runtime/training.in runtime/training.lock tests/training/test_cli.py
git -c user.name=msm1rnov -c user.email=nepovtorimaria@gmail.com commit -m "Add the training command line and its pinned environment" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 10: Train on the server

Controller task. `S=mvlsmirnov@avi-gn-fsk44.msk.avito.ru`; repository `~/gemma4-developer-agent`; `M=models/gemma-4-31b-it-qat-w4a16-ct`; `T=$HOME/gemma4-train/compact-v1`; `TR="env PYTHONPATH=src:. .venv-train/bin/python -m scripts.training.run"`; `EV="env PYTHONPATH=src:. .venv-eval/bin/python -m scripts.traces.run"`.

- [ ] **Step 1 (Mac): sync code** with the rsync command used for the traces work.
- [ ] **Step 2: training environment** — `~/.local/bin/uv venv .venv-train --python 3.12 && ~/.local/bin/uv pip sync runtime/training.lock --python .venv-train/bin/python --torch-backend cu128`. Run the training and traces tests under `.venv-eval` with the pytest overlay, as for traces.
- [ ] **Step 3: examples** — `$TR examples --dataset ~/gemma4-traces/pilot-v1/dataset.jsonl --model-dir $M --output $T/examples.jsonl`. Expected: most of the 217 rows used; any `prefix_mismatch` is a defect in rendering parity to investigate before training.
- [ ] **Step 4: parity** — `$TR parity-reference --model-dir $M --examples $T/examples.jsonl --gpus 6,7 --output $T/parity-reference.json`; then serve the base model alone (`$EV serve --campaign $T/serve-base --gpus 6,7 --base-port 8610`), wait for `/health`, `$TR parity-served --examples $T/examples.jsonl --port 8610 --output $T/parity-served.json`, stop the server with SIGTERM; `$TR parity-compare --reference $T/parity-reference.json --served $T/parity-served.json --output $T/parity.json`. Expected: `passed: true`. If not, record the numbers and switch to the fallback checkpoint (spec, Training base).
- [ ] **Step 5: train** — check GPUs 6 and 7 free memory, then `$TR train --model-dir $M --examples $T/examples.jsonl --output $T/run --gpus 6,7` in the background with its log. Expected: loss decreases over the first epoch; three epoch directories.
- [ ] **Step 6: adapter checks** — copy `$T/run/epoch-3/adapter_config.json` and `adapter_model.safetensors` into `$T/adapter`; `$TR check-adapter --adapter $T/adapter` must print `ok`; `$TR zero-adapter --source $T/adapter --target $T/zero`.
- [ ] **Step 7: serving checks** — `$TR package --control experiments/2026-10-10_331_baseline-control360-cv2/config/submission --adapter $T/zero --output $T/pkg-zero`; serve it (`$EV serve --campaign $T/serve-zero --gpus 6,7 --base-port 8600 --adapters-from $T/pkg-zero`); `$TR same-completions --examples $T/examples.jsonl --port 8600 --models gemma-4-31b-it-qat-w4a16-ct,compact-v1 --output $T/zero-check.json` must exit 0. Record vLLM's KV-cache token count from the server logs. Stop; then package the trained adapter (`--adapter $T/adapter --output $T/pkg-candidate`), serve it, record the KV-cache count with LoRA, and inspect completions on 3 dataset tasks for unparsed tool calls or empty turns. Leave this server running for Task 11.
- [ ] **Step 8: register** the training run as an experiment_v2 folder `experiments/2026-10-12_NNN_compact-lora-train/` (copy `experiment-template.md`; `run.json` with dataset SHA-256, model manifest, TrainConfig, versions from `runtime/training.lock`; `metrics.json` with examples summary, parity, final loss, adapter size, KV-cache numbers; adapter config under `config/`), add its row to `experiments/README.md`, commit.

### Task 11: Held-out evaluation and decision

Controller task. Same variables; `H=$HOME/gemma4-traces/heldout-v1`, `HC=$H-control`, `HA=$H-adapter`.

- [ ] **Step 1: select** — `$EV select --rows data/swe-rebench-v2/train.parquet --revision 10483de0f50fe5da545942705a76c6150171af7f --campaign $HC --size 200 --per-repo 2 --salt lora-signal-heldout-v1 --exclude-campaign ~/gemma4-traces/pilot-v1`; check that no selected repository name occurs in the pilot's `tasks.jsonl`.
- [ ] **Step 2: pull and gate** — `$EV pull --campaign $HC` (repeat until no rate-limit stop), `$EV gate --campaign $HC --workers 16`. Copy `tasks.jsonl`, `source.json`, `selection_funnel.json`, `images.json` and `jobs/gate` to `$HA` so both arms share the same gate-passed tasks.
- [ ] **Step 3: rollouts** — with the candidate server from Task 10 Step 7 running (LoRA enabled, both model names served), start both arms at the same time: `$EV rollout --campaign $HC --submission experiments/2026-10-10_331_baseline-control360-cv2/config/submission --unbounded-samples 0 --workers 12` and `$EV rollout --campaign $HA --submission $T/pkg-candidate --unbounded-samples 0 --workers 12`. Check on a few audits that candidate requests use model `compact-v1` and control requests the base name.
- [ ] **Step 4: compare** — `$TR compare --control $HC --candidate $HA --output $T/heldout-report`; stop the server with SIGTERM and confirm GPUs 6 and 7 are released.
- [ ] **Step 5: record** — register the evaluation as an experiment_v2 folder (`experiments/2026-10-12_NNN_compact-lora-heldout/` with run.json, metrics.json, per_task.jsonl, report), copy the report into `src/gemma4_agent/training/heldout-v1/`, add a "Result" section to `src/gemma4_agent/training/README.md` with the decision and its numbers, run `make check` (baseline failures only), commit and push the branch.

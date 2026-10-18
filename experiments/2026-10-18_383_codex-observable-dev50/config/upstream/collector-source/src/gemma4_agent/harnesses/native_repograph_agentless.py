import ast
import hashlib
import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

from gemma4_agent.harnesses.native_repograph import collect_repograph_outputs
from gemma4_agent.harnesses.native_repograph_context import install_repograph_skeletons
from gemma4_agent.harnesses.native_transport import NativeTransportError

CONTAINER_RUNTIME = "/tmp/native-repograph"
TEXT_CONTEXT_BUDGET = 32768 - 1024 - 512

GRAPH_PROGRAM = """
import json,pickle,sys,time
from pathlib import Path
root=Path('/tmp/native-repograph')
sys.path[:0]=[str(root/'builder'),str(root/'site')]
from construct_graph import CodeGraph
data=json.load(sys.stdin)
start=time.monotonic()
builder=CodeGraph(root='/workspace')
files=builder.find_files(['/workspace'])
# Match the authors' original scratch-graph filter before construction.
if not data['instance_id'].startswith('pytest'):
    files=[path for path in files if 'test' not in path]
if not files:
    raise ValueError('Original RepoGraph filter retained no Python files')
tags,graph=builder.get_code_graph(files)
with (root/'graph.pkl').open('wb') as stream:
    pickle.dump(graph,stream)
with (root/'tags.json').open('w') as stream:
    for tag in tags:
        stream.write(json.dumps(tag._asdict())+'\\n')
(root/'graph_manifest.json').write_text(json.dumps({
    'instance_id':data['instance_id'],'n_files':len(files),'n_tags':len(tags),
    'n_nodes':len(graph.nodes),'n_edges':len(graph.edges),
    'wall_s':time.monotonic()-start,
    'source':'Prepared base /workspace only; original filtered Python files',
})+'\\n')
"""


def native_recipe(output: Path) -> list[tuple[str, list[str]]]:
    """Retain the complete authors' three-stage, ten-sample shell recipe."""
    return [
        (
            "agentless.fl.localize",
            [
                "--file_level",
                "--related_level",
                "--fine_grain_line_level",
                "--output_folder",
                str(output / "locations"),
                "--top_n",
                "3",
                "--compress",
                "--context_window",
                "10",
                "--repo_graph",
            ],
        ),
        (
            "agentless.repair.repair",
            [
                "--loc_file",
                str(output / "locations/loc_outputs.jsonl"),
                "--output_folder",
                str(output / "repairs"),
                "--loc_interval",
                "--top_n",
                "3",
                "--context_window",
                "10",
                "--max_samples",
                "10",
                "--cot",
                "--diff_format",
                "--gen_and_process",
                "--repo_graph",
            ],
        ),
        (
            "agentless.repair.rerank",
            [
                "--patch_folder",
                str(output / "repairs"),
                "--num_samples",
                "10",
                "--deduplicate",
                "--plausible",
                "--output_file",
                str(output / "all_preds.jsonl"),
            ],
        ),
    ]


def load_context_module(name: str, source: Path, events: list[dict[str, Any]]) -> ModuleType:
    """Substitute numeric context comparisons without changing prompt string constants."""
    spec = importlib.util.spec_from_file_location(name, source)
    if spec is None:
        raise NativeTransportError("RepoGraph native stage has no module specification")
    module = importlib.util.module_from_spec(spec)
    tree = ast.parse(source.read_text())

    class ContextConstants(ast.NodeTransformer):
        def visit_Constant(self, node: ast.Constant) -> ast.Constant:
            if node.value == 128000:
                events.append(
                    {
                        "module": name,
                        "line": node.lineno,
                        "original_context_tokens": 128000,
                        "adapted_text_tokens": TEXT_CONTEXT_BUDGET,
                        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                    }
                )
                return ast.copy_location(ast.Constant(value=TEXT_CONTEXT_BUDGET), node)
            return node

    tree = ContextConstants().visit(tree)
    sys.modules[name] = module
    exec(compile(tree, str(source), "exec"), module.__dict__)
    return module


def build_base_graph(request: dict[str, Any], output: Path) -> dict[str, Any]:
    """Execute repository import inspection only in the network-disabled task container."""
    container = request["container_id"]
    mounts = json.loads(subprocess.check_output(["docker", "inspect", container]))[0]["Mounts"]
    temporary = next(Path(m["Source"]) for m in mounts if m["Destination"] == "/tmp")
    runtime = temporary / "native-repograph"
    runtime.mkdir()
    graph_assets = Path(request["repograph_graph_assets"])
    for name in ("builder", "site"):
        shutil.copytree(graph_assets / name, runtime / name)
    (runtime / "build_graph.py").write_text(GRAPH_PROGRAM)
    with (output / "graph.log").open("w") as stream:
        result = subprocess.run(
            [
                "docker",
                "exec",
                "-i",
                "-w",
                CONTAINER_RUNTIME,
                container,
                "python",
                "-I",
                "-S",
                CONTAINER_RUNTIME + "/build_graph.py",
            ],
            input=json.dumps({"instance_id": request["instance_id"]}),
            text=True,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
    if result.returncode:
        raise NativeTransportError("Original RepoGraph base construction failed")
    raw = output / "raw-graph"
    raw.mkdir()
    for name in ("graph.pkl", "tags.json", "graph_manifest.json"):
        shutil.copyfile(runtime / name, raw / name)
    collected = collect_repograph_outputs(
        raw, output / "repo_structures/graph", request["instance_id"]
    )
    manifest = json.loads((raw / "graph_manifest.json").read_text()) | collected
    (output / "graph_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def install_model_bridge(
    request: dict[str, Any], output: Path, api: Any, tokenizer: Any
) -> list[dict[str, Any]]:
    """Keep original sampling and retries while checking actual Gemma request capacity."""
    import httpx

    model = request["model_name"].removeprefix("openai/")
    api.num_tokens_from_messages = lambda message, model=None: len(
        tokenizer.encode(
            message[0]["content"] if isinstance(message, list) else message,
            add_special_tokens=False,
        ).ids
    )
    original_config = api.create_chatgpt_config
    original_engine = api.request_chatgpt_engine
    events: list[dict[str, Any]] = []

    def config(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return original_config(*args, **kwargs) | {"model": model}

    def engine(payload: dict[str, Any]) -> Any:
        token_payload = {
            "model": model,
            "messages": payload["messages"],
            "add_generation_prompt": True,
        }
        endpoint = request["api_base"].removesuffix("/v1") + "/tokenize"
        with httpx.Client(timeout=60, trust_env=False) as client:
            response = client.post(endpoint, json=token_payload)
        response.raise_for_status()
        count = response.json()["count"]
        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            raise NativeTransportError("RepoGraph provider returned an invalid token count")
        reserved = count + payload["max_tokens"] + 128
        event = {
            "stage": sys.argv[0],
            "request_sha256": hashlib.sha256(
                json.dumps(payload, sort_keys=True).encode()
            ).hexdigest(),
            "prompt_tokens": count,
            "reserved_context_tokens": reserved,
            "n": payload["n"],
            "max_tokens": payload["max_tokens"],
            "temperature": payload["temperature"],
        }
        with (output / "context_events.jsonl").open("a") as stream:
            stream.write(json.dumps(event) + "\n")
        if reserved > 32768:
            raise ValueError("RepoGraph native prompt and completion exceed the 32k ceiling")
        started = time.monotonic()
        result = original_engine(payload)
        event.update(wall_s=time.monotonic() - started, usage=result.usage.model_dump())
        (output / f"response-{len(events):03d}.json").write_text(result.model_dump_json() + "\n")
        events.append(event)
        stats = {
            "n_tool_calls": 1,
            "n_model_calls": len(events),
            "input_tokens": sum(item["usage"]["prompt_tokens"] for item in events),
            "output_tokens": sum(item["usage"]["completion_tokens"] for item in events),
            "max_context_tokens": max(item["reserved_context_tokens"] for item in events),
        }
        (output / "execution_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
        (output / "model_events.json").write_text(json.dumps(events, indent=2) + "\n")
        return result

    api.create_chatgpt_config = config
    api.request_chatgpt_engine = engine
    return events


def run_repograph_agentless(request: dict[str, Any], output: Path) -> dict[str, Any]:
    """Run the pinned original RepoGraph Agentless recipe on a sanitized base and issue."""
    assets = Path(request["repograph_agent_assets"])
    sys.path[:0] = [str(assets / "agent"), str(assets / "agent/agentless"), str(assets / "site")]
    from gemma4_agent.harnesses.native_assets import install_console_scripts

    os.environ.update(
        OPENAI_API_KEY="EMPTY",
        OPENAI_BASE_URL=request["api_base"],
        HF_DATASETS_OFFLINE="1",
        TIKTOKEN_CACHE_DIR=str(assets / "tiktoken-cache"),
    )
    commands = output / "native-bin"
    entries = install_console_scripts(
        Path(sys.executable), commands, ["flake8"], site=assets / "site"
    )
    os.environ["PATH"] = str(commands) + os.pathsep + os.environ["PATH"]
    (output / "console_scripts.json").write_text(json.dumps(entries, indent=2) + "\n")
    os.chdir(output)
    task = {
        key: request[key] for key in ("instance_id", "problem_statement", "repo", "base_commit")
    }
    datasets: Any = importlib.import_module("datasets")
    datasets.load_dataset = lambda *args, **kwargs: [task]
    graph = build_base_graph(request, output)
    copied = output / "base-repository"
    subprocess.run(
        ["docker", "cp", request["container_id"] + ":/workspace", str(copied)], check=True
    )
    structure_module = importlib.import_module("get_repo_structure.get_repo_structure")
    structure = structure_module.create_structure(str(copied))
    (output / "repo_structures" / (task["instance_id"] + ".json")).write_text(
        json.dumps(task | {"structure": structure}) + "\n"
    )
    api = importlib.import_module("agentless.util.api_requests")
    tokenizer = importlib.import_module("tokenizers").Tokenizer.from_file(request["tokenizer_path"])
    model_events = install_model_bridge(request, output, api, tokenizer)
    context_edits: list[dict[str, Any]] = []
    fl = load_context_module("agentless.fl.FL", assets / "agent/agentless/fl/FL.py", context_edits)
    localization_views: dict[str, Any] = {}
    if request.get("repograph_context_policy") is not None:
        localization_views = install_repograph_skeletons(
            fl,
            request,
            output,
            lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids),
        )
    stages: list[dict[str, Any]] = []
    for name, arguments in native_recipe(output):
        sys.argv = [name, *arguments]
        stage = {"module": name, "arguments": arguments, "completed": False}
        stages.append(stage)
        (output / "stages.json").write_text(json.dumps(stages, indent=2) + "\n")
        module = load_context_module(
            name, assets / "agent" / (name.replace(".", "/") + ".py"), context_edits
        )
        (output / "context_comparisons.json").write_text(json.dumps(context_edits, indent=2) + "\n")
        module.main()
        stage["completed"] = True
        (output / "stages.json").write_text(json.dumps(stages, indent=2) + "\n")
    predictions = [
        json.loads(line) for line in (output / "all_preds.jsonl").read_text().splitlines()
    ]
    if len(predictions) != 1 or predictions[0]["instance_id"] != task["instance_id"]:
        raise NativeTransportError("RepoGraph original reranker returned a different task")
    trajectory = {"stages": stages, "model_events": model_events, "graph": graph}
    (output / "trajectory.json").write_text(json.dumps(trajectory, indent=2) + "\n")
    stats = json.loads((output / "execution_stats.json").read_text())
    original = Path(request["source"])
    return {
        **stats,
        "patch": predictions[0]["model_patch"],
        "error": None,
        "native_recipe_complete": True,
        "localization_views": localization_views,
        "native_classes": {"agent": "Original RepoGraph LLMFL and Agentless three-stage recipe"},
        "graph_manifest": graph,
        "token_usage_note": "Actual provider usage includes all ten repair samples. n_tool_calls counts the deterministic graph construction, not interactive model tools. Original plausible voting supplies no executed regression/reproduction tests.",
        "prompt_sha256": {
            path: hashlib.sha256((original / path).read_bytes()).hexdigest()
            for path in (
                "agentless/fl/FL.py",
                "agentless/repair/repair.py",
                "run_repograph_agentless.sh",
            )
        },
    }

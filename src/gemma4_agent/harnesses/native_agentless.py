import argparse
import ast
import copy
import hashlib
import importlib
import json
import math
import os
import re
import runpy
import shlex
import subprocess
import sys
import uuid
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from gemma4_agent.harnesses.native_agentless_context import AgentlessContext
from gemma4_agent.harnesses.native_agentless_structure import (
    AGENTLESS_STRUCTURE_POLICY,
    include_async_definitions,
    record_recovery,
    recover_locations,
)
from gemma4_agent.harnesses.native_assets import install_console_scripts
from gemma4_agent.harnesses.native_transport import NativeTransportError


class LocalTaskDataset:
    """The row iteration and column access used by the unchanged Agentless stages."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self.rows)

    def __getitem__(self, key: int | str) -> Any:
        return [row[key] for row in self.rows] if isinstance(key, str) else self.rows[key]


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def lexical_retrieval(files: list[tuple[str, list[str]]], query: str) -> list[str]:
    """Declared BM25 replacement for unavailable external OpenAI embeddings."""
    documents = [
        Counter(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", name + " " + "\n".join(lines)))
        for name, lines in files
    ]
    terms = set(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", query))
    if not documents:
        return []
    lengths = [sum(document.values()) for document in documents]
    average = sum(lengths) / len(lengths) or 1.0
    frequency = Counter(term for document in documents for term in document.keys() & terms)
    scores = []
    for index, document in enumerate(documents):
        score = 0.0
        for term in terms:
            count = document[term]
            if count:
                inverse = math.log(
                    1 + (len(documents) - frequency[term] + 0.5) / (frequency[term] + 0.5)
                )
                score += (
                    inverse * count * 2.5 / (count + 1.5 * (0.25 + 0.75 * lengths[index] / average))
                )
        scores.append((score, index))
    return [files[index][0] for _, index in sorted(scores, key=lambda pair: (-pair[0], pair[1]))]


CHECK_PROGRAM = """
import json,os,pathlib,shutil,subprocess,sys
data=json.load(sys.stdin)
directory=pathlib.Path('/tmp')/data['name']
shutil.copytree('/workspace',directory,symlinks=True)
try:
    failed_apply=False
    for index,patch in enumerate(data['patches']):
        if not patch:
            continue
        patch_file=pathlib.Path('/tmp')/(data['name']+str(index)+'.diff')
        patch_file.write_text(patch)
        applied=subprocess.run(['git','apply',str(patch_file)],cwd=directory,capture_output=True,text=True)
        patch_file.unlink()
        if applied.returncode:
            failed_apply=True
            print(json.dumps({'apply_error':applied.stderr,'returncode':applied.returncode}))
            break
    if not failed_apply:
        environment=os.environ.copy()
        paths=[]
        for path in environment.get('PYTHONPATH','').split(os.pathsep):
            if path=='/workspace' or path.startswith('/workspace/'):
                paths.append(str(directory)+path[len('/workspace'):])
            elif path:
                paths.append(path)
        extras=[data['extra_site']] if data.get('extra_site') else []
        environment['PYTHONPATH']=os.pathsep.join([str(directory),str(directory/'src'),*extras,*paths])
        result=subprocess.run(data['command'],cwd=directory,env=environment,capture_output=True,text=True,timeout=data['timeout_s'])
        junit=directory/'native-visible.xml'
        print(json.dumps({'returncode':result.returncode,'stdout':result.stdout,'stderr':result.stderr,
                          'junit':junit.read_text() if junit.exists() else None}))
except subprocess.TimeoutExpired as error:
    print(json.dumps({'timeout':True,'returncode':-1,'stdout':str(error.stdout),'stderr':str(error.stderr)}))
finally:
    shutil.rmtree(directory)
"""


class VisibleExecutor:
    def __init__(self, container: str, output: Path, *, extra_site: str | None = None) -> None:
        self.container = container
        self.output = output
        self.calls = 0
        self.extra_site = extra_site

    def run(
        self, patches: list[str], command: list[str], *, timeout_s: int = 600
    ) -> dict[str, Any]:
        self.calls += 1
        stats_path = self.output / "execution_stats.json"
        stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}
        stats["n_tool_calls"] = self.calls
        stats_path.write_text(json.dumps(stats))
        payload = {
            "name": "agentless-" + uuid.uuid4().hex,
            "patches": patches,
            "command": command,
            "timeout_s": timeout_s,
            "extra_site": self.extra_site,
        }
        process = subprocess.run(
            [
                "docker",
                "exec",
                "-i",
                self.container,
                "bash",
                "-lc",
                "exec python -c " + shlex.quote(CHECK_PROGRAM),
            ],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            timeout=timeout_s + 120,
        )
        try:
            result = json.loads(process.stdout.splitlines()[-1])
        except (IndexError, json.JSONDecodeError) as error:
            raise RuntimeError(f"Visible-test executor failed: {process.stderr}") from error
        (self.output / f"visible-check-{self.calls:04d}.json").write_text(
            json.dumps(result, indent=2)
        )
        return result


def junit_states(xml: str | None) -> dict[str, bool]:
    """Read only agent-run visible tests; official acceptance labels are inaccessible."""
    from defusedxml import ElementTree

    if xml is None:
        return {}
    root = ElementTree.fromstring(xml)
    states = {}
    for case in root.iter("testcase"):
        classname = case.attrib.get("classname", "").replace(".", "/")
        name = case.attrib["name"]
        # pytest's JUnit classname encodes module and optional class, separated by dots.
        parts = case.attrib.get("classname", "").split(".")
        class_name = parts[-1] if parts and parts[-1].startswith("Test") else None
        module = "/".join(parts[:-1] if class_name else parts)
        nodeid = module + ".py::" + ((class_name + "::") if class_name else "") + name
        if not classname:
            continue
        states[nodeid] = not any(child.tag in {"failure", "error", "skipped"} for child in case)
    return states


def passing_baseline_tests(result: dict[str, Any]) -> list[str]:
    """Reject collection/setup failures instead of silently disabling regression checks."""
    if result.get("junit") is None or result.get("returncode") not in {0, 1}:
        raise NativeTransportError(
            "Visible regression baseline did not complete collection: "
            + json.dumps(result, ensure_ascii=False)
        )
    passing = [node for node, passed in junit_states(result["junit"]).items() if passed]
    if not passing:
        raise NativeTransportError("Visible regression baseline contains no passing test cases")
    return passing


def reproduction_checker(source: Path) -> Any:
    """Load the unchanged upstream stdout acceptance functions without its benchmark image builder."""
    path = source / "agentless/test/run_tests.py"
    tree = ast.parse(path.read_text())
    functions: list[ast.stmt] = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"remove_ansi_sequences", "txt_file_contains_string"}
    ]
    if len(functions) != 2:
        raise ValueError("Missing original Agentless reproduction criteria")
    namespace: dict[str, Any] = {"re": re}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["txt_file_contains_string"]


def invoke_native_stage(module: str) -> None:
    """Keep the adapted context constant in the original regression-selection entry point."""
    if module == "agentless.test.select_regression_tests":
        importlib.import_module(module).main()
    else:
        runpy.run_module(module, run_name="__main__")


def run_agentless(request: dict[str, Any], output: Path) -> dict[str, Any]:
    """Execute the original documented multi-sample recipe with declared local-data/execution bridges."""
    source = Path(request["source"])
    sys.path.insert(0, str(source))
    os.environ["OPENAI_BASE_URL"] = request["api_base"]
    os.environ["OPENAI_API_KEY"] = "EMPTY"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    commands = output / "native-bin"
    entries = install_console_scripts(Path(sys.executable), commands, ["flake8"])
    os.environ["PATH"] = str(commands) + os.pathsep + os.environ["PATH"]
    (output / "console_scripts.json").write_text(json.dumps(entries, indent=2) + "\n")
    project_files = output / "base-structure"
    project_files.mkdir()
    os.environ["PROJECT_FILE_LOC"] = str(project_files)
    datasets: Any = importlib.import_module("datasets")
    task = {
        key: request[key] for key in ("instance_id", "problem_statement", "repo", "base_commit")
    }
    dataset = LocalTaskDataset([task])
    datasets.load_dataset = lambda *args, **kwargs: (
        dataset if kwargs.get("split") else {"test": dataset}
    )
    api: Any = importlib.import_module("agentless.util.api_requests")
    tokenizers = importlib.import_module("tokenizers")
    tokenizer = tokenizers.Tokenizer.from_file(request["tokenizer_path"])
    api.num_tokens_from_messages = lambda message, model=None: len(
        tokenizer.encode(message[0]["content"] if isinstance(message, list) else message).ids
    )
    usage = []
    context = (
        AgentlessContext(request, output, api)
        if request.get("agentless_context_policy") is not None
        else None
    )
    original_request = api.request_chatgpt_engine

    def observed_request(*args: Any, **kwargs: Any) -> Any:
        if context is not None:
            if args:
                args = (context.prepare(args[0], sys.argv[0]), *args[1:])
            else:
                kwargs = kwargs | {"config": context.prepare(kwargs["config"], sys.argv[0])}
        response = original_request(*args, **kwargs)
        if response is not None:
            if context is not None:
                context.observe_response(response)
            usage.append(response.usage.model_dump())
            stats_path = output / "execution_stats.json"
            stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}
            stats.update(
                n_model_calls=len(usage),
                input_tokens=sum(item.get("prompt_tokens", 0) for item in usage),
                output_tokens=sum(item.get("completion_tokens", 0) for item in usage),
            )
            if context is not None:
                stats["agentless_context_stats"] = context.stats
            stats_path.write_text(json.dumps(stats))
        return response

    api.request_chatgpt_engine = observed_request
    parser_method = argparse.ArgumentParser.parse_args

    def native_args(
        parser: argparse.ArgumentParser, *args: Any, **kwargs: Any
    ) -> argparse.Namespace:
        parsed = parser_method(parser, *args, **kwargs)
        if hasattr(parsed, "model"):
            parsed.model = request["model_name"].removeprefix("openai/")
        return parsed

    argparse.ArgumentParser.parse_args = native_args
    copied = output / "base-repository" / request["repo"].split("/")[-1]
    copied.parent.mkdir()
    subprocess.run(
        ["docker", "cp", request["container_id"] + ":/workspace", str(copied)], check=True
    )
    structure_module: Any = importlib.import_module("get_repo_structure.get_repo_structure")
    structure_policy = request.get("agentless_context_policy") == AGENTLESS_STRUCTURE_POLICY
    if structure_policy:
        structure_module.parse_python_file = include_async_definitions(
            structure_module.parse_python_file
        )
    structure = structure_module.create_structure(str(copied))
    (project_files / (task["instance_id"] + ".json")).write_text(
        json.dumps(task | {"structure": structure})
    )
    fl: Any = importlib.import_module("agentless.fl.FL")
    # Upstream reduction compares prompt text alone; reserve completion and chat framing.
    fl.MAX_CONTEXT_LENGTH = 32768 - 2048 - 256
    select: Any = importlib.import_module("agentless.test.select_regression_tests")
    select.MAX_CONTEXT_LENGTH = 32768 - 1024 - 256
    if context is not None:
        context.install_localization(fl, select)
    stages = []

    def stage(module: str, arguments: list[str]) -> None:
        sys.argv = [module, *arguments]
        stages.append({"module": module, "arguments": arguments})
        (output / "stages.json").write_text(json.dumps(stages, indent=2))
        (output / "trajectory.json").write_text(
            json.dumps({"stages": stages, "usage": usage}, indent=2)
        )
        invoke_native_stage(module)

    paths = {
        name: output / name
        for name in (
            "files",
            "irrelevant",
            "retrieval",
            "combined",
            "related",
            "locations",
            "merged",
            "regression",
            "reproductions",
        )
    }
    stage("agentless.fl.localize", ["--file_level", "--output_folder", str(paths["files"])])
    stage(
        "agentless.fl.localize",
        ["--file_level", "--irrelevant", "--output_folder", str(paths["irrelevant"])],
    )
    preprocess = importlib.import_module("agentless.util.preprocess_data")
    filtered = copy.deepcopy(structure)
    preprocess.filter_none_python(filtered)
    preprocess.filter_out_test_files(filtered)
    files, _, _ = preprocess.get_full_file_paths_and_classes_and_functions(filtered)
    allowed = read_rows(paths["irrelevant"] / "loc_outputs.jsonl")[0]["found_files"]
    retrieved = lexical_retrieval(
        [item for item in files if item[0] in allowed], task["problem_statement"]
    )
    retrieval_file = paths["retrieval"] / "retrieve_locs.jsonl"
    write_rows(retrieval_file, [{"instance_id": task["instance_id"], "found_files": retrieved}])
    stage(
        "agentless.fl.combine",
        [
            "--retrieval_loc_file",
            str(retrieval_file),
            "--model_loc_file",
            str(paths["files"] / "loc_outputs.jsonl"),
            "--top_n",
            "3",
            "--output_folder",
            str(paths["combined"]),
        ],
    )
    stage(
        "agentless.fl.localize",
        [
            "--related_level",
            "--compress_assign",
            "--compress",
            "--top_n",
            "3",
            "--start_file",
            str(paths["combined"] / "combined_locs.jsonl"),
            "--output_folder",
            str(paths["related"]),
        ],
    )
    if structure_policy:
        path = paths["related"] / "loc_outputs.jsonl"
        recovered, event = recover_locations(read_rows(path)[0], structure, preprocess, fine=False)
        record_recovery(path, recovered, event)
    stage(
        "agentless.fl.localize",
        [
            "--fine_grain_line_level",
            "--compress",
            "--top_n",
            "3",
            "--temperature",
            "0.8",
            "--num_samples",
            "4",
            "--start_file",
            str(paths["related"] / "loc_outputs.jsonl"),
            "--output_folder",
            str(paths["locations"]),
        ],
    )
    if structure_policy:
        path = paths["locations"] / "loc_outputs.jsonl"
        recovered, event = recover_locations(read_rows(path)[0], structure, preprocess, fine=True)
        record_recovery(path, recovered, event)
    stage(
        "agentless.fl.localize",
        [
            "--merge",
            "--num_samples",
            "4",
            "--top_n",
            "3",
            "--start_file",
            str(paths["locations"] / "loc_outputs.jsonl"),
            "--output_folder",
            str(paths["merged"]),
        ],
    )
    repairs = []
    for index in range(4):
        repair = output / f"repair-{index}"
        repairs.append(repair)
        stage(
            "agentless.repair.repair",
            [
                "--loc_file",
                str(paths["merged"] / f"loc_merged_{index}-{index}_outputs.jsonl"),
                "--output_folder",
                str(repair),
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
            ],
        )
    subprocess.run(
        [
            "docker",
            "cp",
            request["visible_extra_site"],
            request["container_id"] + ":/opt/native-visible-extras",
        ],
        check=True,
    )
    executor = VisibleExecutor(
        request["container_id"], output, extra_site="/opt/native-visible-extras"
    )
    baseline = executor.run(
        [], ["python", "-m", "pytest", "--junitxml=native-visible.xml", "-q"], timeout_s=1200
    )
    passing = passing_baseline_tests(baseline)
    (output / "baseline_validation.json").write_text(
        json.dumps({"passing_tests": len(passing), "returncode": baseline["returncode"]}, indent=2)
        + "\n"
    )
    passing_file = output / "passing-tests.jsonl"
    write_rows(
        passing_file,
        [{"instance_id": task["instance_id"], "tests_passing_in_original_repo": passing}],
    )
    stage(
        "agentless.test.select_regression_tests",
        ["--passing_tests", str(passing_file), "--output_folder", str(paths["regression"])],
    )
    selected_tests = read_rows(paths["regression"] / "output.jsonl")[0][
        "tests_passing_in_original_repo"
    ]
    stage(
        "agentless.test.generate_reproduction_tests",
        ["--max_samples", "40", "--output_folder", str(paths["reproductions"])],
    )
    checker = reproduction_checker(source)
    for index in range(40):
        path = paths["reproductions"] / f"output_{index}_processed_reproduction_test.jsonl"
        test = read_rows(path)[0]
        result = executor.run([test["test_patch"]], ["python", "reproduce_bug.py"])
        text = output / f"reproducer-base-{index}.txt"
        text.write_text(result.get("stdout", "") + result.get("stderr", ""))
        verified = not result.get("apply_error") and checker(
            str(text), "Issue reproduced", ["Issue resolved", "Other issues"]
        )
        write_rows(
            path.with_name(path.stem + "_verified.jsonl"),
            [test | {"verified": True}] if verified else [],
        )
    stage(
        "agentless.test.generate_reproduction_tests",
        [
            "--max_samples",
            "40",
            "--output_folder",
            str(paths["reproductions"]),
            "--output_file",
            "reproduction_tests.jsonl",
            "--select",
        ],
    )
    selected_repro = read_rows(paths["reproductions"] / "reproduction_tests.jsonl")
    for repair in repairs:
        for index in range(10):
            path = repair / f"output_{index}_processed.jsonl"
            candidate = read_rows(path)[0]
            result = executor.run(
                [candidate["model_patch"]],
                ["python", "-m", "pytest", "--junitxml=native-visible.xml", "-q", *selected_tests],
                timeout_s=1200,
            )
            states = junit_states(result.get("junit"))
            failed = [node for node in selected_tests if not states.get(node, False)]
            if (
                result.get("apply_error")
                or result.get("timeout")
                or result.get("junit") is None
                or result.get("returncode") not in {0, 1}
            ):
                failed = selected_tests or ["native-execution-failure"]
            write_rows(
                path.with_name(f"output_{index}_regression_test_results.jsonl"),
                [candidate | {"regression": failed}],
            )
            reproduced = False
            if selected_repro:
                result = executor.run(
                    [candidate["model_patch"], selected_repro[0]["test_patch"]],
                    ["python", "reproduce_bug.py"],
                )
                text = output / f"reproducer-fixed-{repair.name}-{index}.txt"
                text.write_text(result.get("stdout", "") + result.get("stderr", ""))
                reproduced = not result.get("apply_error") and checker(
                    str(text), "Issue resolved", ["Issue reproduced", "Other issues"]
                )
            write_rows(
                path.with_name(f"output_{index}_reproduction_test_results.jsonl"),
                [candidate | {"reproduction": reproduced}],
            )
    stage(
        "agentless.repair.rerank",
        [
            "--patch_folder",
            ",".join(str(path) for path in repairs),
            "--num_samples",
            "40",
            "--deduplicate",
            "--regression",
            "--reproduction",
            "--output_file",
            str(output / "all_preds.jsonl"),
        ],
    )
    prediction = read_rows(output / "all_preds.jsonl")[0]
    prompts = {
        key: hashlib.sha256(value.encode()).hexdigest()
        for key, value in vars(fl.LLMFL).items()
        if isinstance(value, str) and "prompt" in key
    }
    (output / "trajectory.json").write_text(
        json.dumps({"stages": stages, "usage": usage, "prediction": prediction}, indent=2)
    )
    return {
        "patch": prediction["model_patch"],
        "error": None,
        "native_recipe_complete": True,
        "agentless_context_stats": context.stats if context is not None else {},
        "agentless_structure_policy": AGENTLESS_STRUCTURE_POLICY if structure_policy else None,
        "visible_regression_baseline": {
            "passing_tests": len(passing),
            "returncode": baseline["returncode"],
        },
        "n_tool_calls": executor.calls,
        "n_model_calls": len(usage),
        "input_tokens": sum(item.get("prompt_tokens", 0) for item in usage),
        "output_tokens": sum(item.get("completion_tokens", 0) for item in usage),
        "max_context_tokens": None,
        "max_request_prompt_tokens": max(
            (item.get("prompt_tokens", 0) for item in usage), default=None
        ),
        "token_usage_note": "Native API completion usage aggregates batch samples; per-sequence maximum context is unavailable",
        "native_classes": {
            "localizer": "agentless.fl.FL.LLMFL",
            "model": "agentless.util.model.OpenAIChatDecoder",
            "recipe": "Original README_swebench.md: 4 localization sets, 40 patches, 40 reproducers and native rerank",
        },
        "prompt_sha256": prompts,
    }

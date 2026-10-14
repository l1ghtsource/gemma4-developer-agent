import argparse
import json
import os
import subprocess
import sys
import types
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.traces.cost import trace_cost
from gemma4_agent.traces.jobs import write_status
from gemma4_agent.traces.tasks import write_tasks
from gemma4_agent.training import cli
from gemma4_agent.training.cli import (
    gpu_list,
    limit_gpus,
    main,
    package_candidate,
    prompt_ids,
    read_examples,
)
from gemma4_agent.training.data import IGNORE, Example
from gemma4_agent.training.train import TrainConfig
from tests.traces.conftest import build_task
from tests.training.test_adapter import GOOD
from tests.training.test_adapter import adapter as write_adapter


def control_package(tmp_path: Path) -> Path:
    package = tmp_path / "control"
    (package / "configs").mkdir(parents=True)
    (package / "agent.yaml").write_text(
        "name: swe_agent\nmodel: gemma-4-31b-it-qat-w4a16-ct\ninstruction: !include prompts/system.md\n"
    )
    (package / "configs/sampling.yaml").write_text("temperature: 0.2\n")
    return package


def example(first: int, length: int, key: str = "t:agent:0") -> Example:
    """An example whose first `first` tokens are context and the rest is trained."""
    ids = tuple(range(1000, 1000 + length))
    return Example(key, ids, tuple(IGNORE if i < first else ids[i] for i in range(length)))


def write_examples(path: Path, examples: list[Example]) -> Path:
    path.write_text("".join(json.dumps(asdict(item)) + "\n" for item in examples))
    return path


def strict_json(path: Path) -> Any:
    def reject(constant: str) -> None:
        raise ValueError(f"{constant} is not strict JSON")

    return json.loads(path.read_text(), parse_constant=reject)


def test_package_adds_the_adapter_and_selects_it(tmp_path: Path) -> None:
    adapter = write_adapter(tmp_path / "adapter", GOOD)
    out = package_candidate(control_package(tmp_path), adapter, tmp_path / "candidate")
    text = (out / "agent.yaml").read_text()
    assert "model: gemma-4-31b-it-qat-w4a16-ct\nadapter: compact-v1\n" in text
    assert "!include prompts/system.md" in text
    shipped = out / "adapters/compact-v1/adapter_model.safetensors"
    assert shipped.read_bytes() == (adapter / "adapter_model.safetensors").read_bytes()


def test_package_ships_only_the_two_competition_files(tmp_path: Path) -> None:
    adapter = write_adapter(tmp_path / "adapter", GOOD)
    (adapter / "README.md").write_text("model card")
    (adapter / "checkpoint").mkdir()
    (adapter / "checkpoint/optimizer.pt").write_bytes(b"state")
    out = package_candidate(control_package(tmp_path), adapter, tmp_path / "candidate")
    assert sorted(path.name for path in (out / "adapters/compact-v1").iterdir()) == [
        "adapter_config.json",
        "adapter_model.safetensors",
    ]


def test_package_refuses_an_adapter_with_problems_before_creating_anything(
    tmp_path: Path,
) -> None:
    vision = GOOD | {
        "base_model.model.model.vision_tower.encoder.layers.0.q_proj.lora_A.weight": b"\x00" * 4
    }
    control = control_package(tmp_path)
    adapter = write_adapter(tmp_path / "adapter", vision)
    with pytest.raises(ValueError, match="vision_tower"):
        package_candidate(control, adapter, tmp_path / "candidate")
    assert not (tmp_path / "candidate").exists()
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match=r"missing adapter_config\.json"):
        package_candidate(control, tmp_path / "empty", tmp_path / "candidate")
    assert not (tmp_path / "candidate").exists()


def test_package_rejects_a_control_for_another_model(tmp_path: Path) -> None:
    control = control_package(tmp_path)
    (control / "agent.yaml").write_text("name: swe_agent\nmodel: other\n")
    with pytest.raises(ValueError, match="does not declare model gemma-4-31b-it-qat-w4a16-ct"):
        package_candidate(control, tmp_path / "adapter", tmp_path / "candidate")
    assert not (tmp_path / "candidate").exists()


def test_package_command_prints_the_candidate(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    source = write_adapter(tmp_path / "adapter", GOOD)
    code = main(
        [
            "package",
            "--control",
            str(control_package(tmp_path)),
            "--adapter",
            str(source),
            "--output",
            str(tmp_path / "candidate"),
        ]
    )
    assert code == 0
    assert capsys.readouterr().out.strip() == str(tmp_path / "candidate")
    assert (tmp_path / "candidate/adapters/compact-v1/adapter_config.json").is_file()


def test_package_command_names_the_shipped_adapter(tmp_path: Path) -> None:
    source = write_adapter(tmp_path / "adapter", GOOD)
    code = main(
        [
            "package",
            "--control",
            str(control_package(tmp_path)),
            "--adapter",
            str(source),
            "--output",
            str(tmp_path / "candidate"),
            "--name",
            "compact-v2",
        ]
    )
    candidate = tmp_path / "candidate"
    assert code == 0
    assert (candidate / "adapters/compact-v2/adapter_config.json").is_file()
    assert (candidate / "adapters/compact-v2/adapter_model.safetensors").is_file()
    assert [path.name for path in (candidate / "adapters").iterdir()] == ["compact-v2"]
    assert "adapter: compact-v2\n" in (candidate / "agent.yaml").read_text()


def test_check_adapter_exits_with_the_problems(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    (tmp_path / "empty").mkdir()
    code = main(["check-adapter", "--adapter", str(tmp_path / "empty")])
    assert code == 1
    assert "missing adapter_config.json" in capsys.readouterr().out


def test_check_adapter_accepts_a_language_lora(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    code = main(["check-adapter", "--adapter", str(write_adapter(tmp_path / "good", GOOD))])
    assert code == 0
    assert capsys.readouterr().out.strip() == "ok"


def test_zero_adapter_prints_the_number_of_zeroed_tensors(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    source = write_adapter(tmp_path / "source", GOOD)
    code = main(["zero-adapter", "--source", str(source), "--target", str(tmp_path / "zero")])
    assert code == 0
    assert capsys.readouterr().out.strip() == "1"
    assert (tmp_path / "zero/adapter_model.safetensors").is_file()


def test_prompt_ids_end_64_tokens_after_the_first_trained_token() -> None:
    long = example(first=10, length=200)
    assert prompt_ids(long) == list(long.input_ids[:74])
    assert prompt_ids(long, after=0) == list(long.input_ids[:10])
    short = example(first=2, length=30)
    assert prompt_ids(short) == list(short.input_ids)


def test_prompt_ids_need_a_trained_token() -> None:
    with pytest.raises(ValueError, match="no trained token"):
        prompt_ids(Example("k", (1, 2, 3), (IGNORE, IGNORE, IGNORE)))


@pytest.mark.parametrize(
    ("text", "expected"), [("6,7", [6, 7]), ("7,6", [7, 6]), ("3", [3])], ids=str
)
def test_gpu_list_keeps_the_given_order(text: str, expected: list[int]) -> None:
    assert gpu_list(text) == expected


@pytest.mark.parametrize("text", ["", "6,6", "a,7", "-1"])
def test_gpu_list_rejects_empty_repeated_and_invalid_indices(text: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        gpu_list(text)


@pytest.mark.parametrize("command", ["train", "parity-reference"])
def test_gpu_commands_default_to_gpus_6_and_7(command: str) -> None:
    arguments = ["--model-dir", "m", "--examples", "e", "--output", "o"]
    assert cli.build_parser().parse_args([command, *arguments]).gpus == [6, 7]


def chat_render(
    messages: list[dict[str, Any]], tools: list[dict[str, Any]], generation: bool
) -> str:
    parts = [
        f"<{'model' if message['role'] == 'assistant' else message['role']}>{message['content']}<end>"
        for message in messages
    ]
    return "".join(parts) + ("<model>" if generation else "")


def characters(text: str) -> tuple[list[int], list[tuple[int, int]]]:
    return [ord(c) for c in text], [(i, i + 1) for i in range(len(text))]


def test_examples_command_writes_the_examples_and_their_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setattr(cli, "template_renderer", lambda model_dir: chat_render)
    monkeypatch.setattr(cli, "template_tokenizer", lambda model_dir: characters)
    reply = {"role": "assistant", "content": "a", "reasoning_content": "r"}
    messages = [{"role": "user", "content": "q"}, reply]
    row = {"task_id": "t", "row_kind": "agent", "messages": messages, "tools": []}
    rows = [{**row, "segment": 0, "loss_from": 1}, {**row, "segment": 1, "loss_from": 2}]
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text("".join(json.dumps(row) + "\n" for row in rows))
    output = tmp_path / "examples.jsonl"
    code = main(
        [
            "examples",
            "--dataset",
            str(dataset),
            "--model-dir",
            str(tmp_path),
            "--output",
            str(output),
        ]
    )
    assert code == 0
    trained = "<|channel>thought\nr<channel|>a<end>"
    summary = {"examples": 1, "skipped": {"no_trained_tokens": 1}, "trained_tokens": len(trained)}
    assert json.loads(capsys.readouterr().out) == summary
    assert json.loads((tmp_path / "examples.jsonl.summary.json").read_text()) == summary
    [loaded] = read_examples(output)
    assert loaded.key == "t:agent:0"
    assert loaded.input_ids == tuple(ord(c) for c in "<user>q<end><model>" + trained)
    assert sum(label != IGNORE for label in loaded.labels) == len(trained)


def test_read_examples_restores_the_tuples(tmp_path: Path) -> None:
    items = [example(2, 5, "a"), example(1, 4, "b")]
    assert read_examples(write_examples(tmp_path / "e.jsonl", items)) == items


def fake_torch(calls: list[tuple[float, int]]) -> types.SimpleNamespace:
    def set_fraction(fraction: float, device: int) -> None:
        calls.append((fraction, device))

    return types.SimpleNamespace(
        cuda=types.SimpleNamespace(set_per_process_memory_fraction=set_fraction)
    )


def test_limit_gpus_pins_the_devices_and_caps_every_process_fraction(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    calls: list[tuple[float, int]] = []
    seen: list[str] = []

    def fake_memory(gpus: list[int]) -> dict[int, tuple[int, int]]:
        seen.append(os.environ["CUDA_VISIBLE_DEVICES"])
        order.append(os.environ["CUDA_DEVICE_ORDER"])
        assert gpus == [7, 6]
        return {7: (60000, 81559), 6: (64000, 81559)}

    order: list[str] = []
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "FASTEST_FIRST")
    monkeypatch.setitem(sys.modules, "torch", fake_torch(calls))
    monkeypatch.setattr(cli, "gpu_memory", fake_memory)
    assert limit_gpus([7, 6]) == {0: "53856MiB", 1: "57856MiB"}
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "7,6"
    assert os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert seen == ["7,6"]
    assert order == ["PCI_BUS_ID"]
    assert calls == [(0.66, 0), (0.709, 1)]
    budget = json.loads(capsys.readouterr().err)
    assert budget == {
        "max_memory": {"0": "53856MiB", "1": "57856MiB"},
        "fractions": {"0": 0.66, "1": 0.709},
    }


def test_limit_gpus_stops_before_torch_when_a_gpu_is_too_full(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[float, int]] = []
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setitem(sys.modules, "torch", fake_torch(calls))
    monkeypatch.setattr(cli, "gpu_memory", lambda gpus: {6: (20000, 81559), 7: (81000, 81559)})
    with pytest.raises(RuntimeError, match="GPU 6: 20000 MiB free"):
        limit_gpus([6, 7])
    assert calls == []


def test_train_logs_every_record_and_prints_the_final_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    items = [example(2, 5, "a"), example(1, 4, "b")]
    given: dict[str, Any] = {}

    def fake_limit(gpus: list[int]) -> dict[int, str]:
        given["gpus"] = gpus
        return {0: "20000MiB", 1: "30000MiB"}

    def fake_train(
        examples: list[Example],
        model_dir: Path,
        output: Path,
        config: TrainConfig,
        max_memory: dict[int, str],
        log: Any,
    ) -> Path:
        given.update(examples=examples, model_dir=model_dir, config=config, max_memory=max_memory)
        log({"devices": ["0", "1"]})
        log({"epoch": 1, "step": 1, "loss": 2.5})
        return output / "epoch-3"

    monkeypatch.setattr(cli, "limit_gpus", fake_limit)
    monkeypatch.setattr(cli, "train", fake_train)
    output = tmp_path / "run"
    code = main(
        [
            "train",
            "--model-dir",
            "model",
            "--examples",
            str(write_examples(tmp_path / "e.jsonl", items)),
            "--output",
            str(output),
            "--gpus",
            "6,7",
        ]
    )
    assert code == 0
    assert capsys.readouterr().out.strip() == str(output / "epoch-3")
    assert given["gpus"] == [6, 7]
    assert given["examples"] == items
    assert given["model_dir"] == Path("model")
    assert given["config"] == TrainConfig()
    assert given["max_memory"] == {0: "20000MiB", 1: "30000MiB"}
    records = [json.loads(line) for line in (output / "train_log.jsonl").read_text().splitlines()]
    assert records == [{"devices": ["0", "1"]}, {"epoch": 1, "step": 1, "loss": 2.5}]


def test_train_refuses_an_output_directory_that_already_has_a_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(cli, "limit_gpus", lambda gpus: calls.append("limit_gpus") or {})
    monkeypatch.setattr(cli, "train", lambda *args: calls.append("train"))
    output = tmp_path / "run"
    output.mkdir()
    (output / "train_log.jsonl").write_text('{"epoch": 1}\n')
    arguments = [
        "train",
        "--model-dir",
        "model",
        "--examples",
        str(write_examples(tmp_path / "e.jsonl", [example(2, 5)])),
        "--output",
        str(output),
    ]
    with pytest.raises(ValueError, match=r"train_log\.jsonl exists; use a new output directory"):
        main(arguments)
    assert calls == []
    assert (output / "train_log.jsonl").read_text() == '{"epoch": 1}\n'


def parity_examples(tmp_path: Path, count: int = 9) -> Path:
    return write_examples(
        tmp_path / "e.jsonl", [example(3, 100, f"t:agent:{index}") for index in range(count)]
    )


def test_parity_reference_records_the_placement_and_top1_per_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    given: dict[str, Any] = {"prompts": []}
    model = types.SimpleNamespace(name="dequantized")

    def fake_limit(gpus: list[int]) -> dict[int, str]:
        given["gpus"] = gpus
        return {0: "1MiB"}

    def fake_load(model_dir: Path, max_memory: dict[int, str]) -> Any:
        given.update(model_dir=model_dir, max_memory=max_memory)
        return model

    def fake_top1(loaded: Any, ids: list[int]) -> list[tuple[int, float]]:
        assert loaded is model
        given["prompts"].append(ids)
        return [(ids[-1], -0.25)] * 64

    def fake_placement(loaded: Any) -> list[str]:
        assert loaded is model
        return ["0", "1"]

    monkeypatch.setattr(cli, "limit_gpus", fake_limit)
    monkeypatch.setattr(cli, "load_dequantized", fake_load)
    monkeypatch.setattr(cli, "gpu_placement", fake_placement)
    monkeypatch.setattr(cli, "hf_top1", fake_top1)
    output = tmp_path / "reference.json"
    code = main(
        [
            "parity-reference",
            "--model-dir",
            "model",
            "--examples",
            str(parity_examples(tmp_path)),
            "--gpus",
            "6,7",
            "--output",
            str(output),
        ]
    )
    assert code == 0
    assert given["gpus"] == [6, 7]
    assert given["model_dir"] == Path("model")
    assert given["max_memory"] == {0: "1MiB"}
    assert len(given["prompts"]) == 8
    assert all(len(ids) == 67 for ids in given["prompts"])
    result = strict_json(output)
    assert result["placement"] == ["0", "1"]
    assert [item["key"] for item in result["prompts"]] == [f"t:agent:{i}" for i in range(8)]
    assert result["prompts"][0]["top1"][0] == [1066, -0.25]
    assert len(result["prompts"][0]["top1"]) == 64


def test_parity_served_records_top1_per_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ports: list[int] = []

    def fake_top1(port: int, ids: list[int]) -> list[tuple[int, float]]:
        ports.append(port)
        return [(ids[-1], -0.5)] * 64

    monkeypatch.setattr(cli, "vllm_top1", fake_top1)
    output = tmp_path / "served.json"
    code = main(
        [
            "parity-served",
            "--examples",
            str(parity_examples(tmp_path)),
            "--port",
            "8600",
            "--output",
            str(output),
        ]
    )
    assert code == 0
    assert ports == [8600] * 8
    result = strict_json(output)
    assert [item["key"] for item in result["prompts"]] == [f"t:agent:{i}" for i in range(8)]
    assert result["prompts"][3]["top1"][-1] == [1066, -0.5]


def test_parity_runs_need_eight_prompts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "vllm_top1", lambda port, ids: [])
    with pytest.raises(ValueError, match="2 examples; need 8"):
        main(
            [
                "parity-served",
                "--examples",
                str(parity_examples(tmp_path, count=2)),
                "--port",
                "8600",
                "--output",
                str(tmp_path / "served.json"),
            ]
        )


def test_parity_prompts_need_more_than_64_tokens(tmp_path: Path) -> None:
    examples = write_examples(
        tmp_path / "e.jsonl", [example(1, 30, f"t:agent:{index}") for index in range(8)]
    )
    with pytest.raises(ValueError, match="more than 64 tokens: t:agent:0"):
        cli.parity_prompts(examples)


def top1_file(path: Path, prompts: dict[str, list[tuple[int, float]]]) -> Path:
    path.write_text(
        json.dumps({"prompts": [{"key": key, "top1": top1} for key, top1 in prompts.items()]})
    )
    return path


def run_parity_compare(tmp_path: Path, reference: Path, served: Path) -> int:
    return main(
        [
            "parity-compare",
            "--reference",
            str(reference),
            "--served",
            str(served),
            "--output",
            str(tmp_path / "parity.json"),
        ]
    )


def test_parity_compare_passes_when_the_served_model_agrees(tmp_path: Path) -> None:
    tokens = list(range(100))
    reference = top1_file(
        tmp_path / "r.json", {"a": [(t, -0.1) for t in tokens], "b": [(t, -0.2) for t in tokens]}
    )
    served = top1_file(
        tmp_path / "s.json", {"a": [(t, -0.12) for t in tokens], "b": [(t, -0.2) for t in tokens]}
    )
    assert run_parity_compare(tmp_path, reference, served) == 0
    result = strict_json(tmp_path / "parity.json")
    assert (result["positions"], result["agreement"], result["passed"]) == (200, 1.0, True)
    assert result["mean_abs_diff"] == pytest.approx(0.01)
    assert result["prompts"] == [
        {"key": "a", "agreement": 1.0},
        {"key": "b", "agreement": 1.0},
    ]


def test_parity_compare_fails_on_disagreement_and_reports_each_prompt(tmp_path: Path) -> None:
    reference = top1_file(
        tmp_path / "r.json",
        {"a": [(t, -0.1) for t in range(4)], "b": [(t, -0.1) for t in range(4)]},
    )
    served = top1_file(
        tmp_path / "s.json",
        {"a": [(t, -0.1) for t in range(4)], "b": [(t + 1, -0.1) for t in range(4)]},
    )
    assert run_parity_compare(tmp_path, reference, served) == 1
    result = strict_json(tmp_path / "parity.json")
    assert (result["agreement"], result["passed"]) == (0.5, False)
    assert result["prompts"] == [
        {"key": "a", "agreement": 1.0},
        {"key": "b", "agreement": 0.0},
    ]


def test_parity_compare_writes_strict_json_when_nothing_agrees(tmp_path: Path) -> None:
    reference = top1_file(tmp_path / "r.json", {"a": [(1, -0.1), (2, -0.1)]})
    served = top1_file(tmp_path / "s.json", {"a": [(3, -0.1), (4, -0.1)]})
    assert run_parity_compare(tmp_path, reference, served) == 1
    result = strict_json(tmp_path / "parity.json")
    assert result["mean_abs_diff"] is None
    assert result["passed"] is False


def test_parity_compare_rejects_runs_on_different_prompts(tmp_path: Path) -> None:
    reference = top1_file(tmp_path / "r.json", {"a": [(1, -0.1)]})
    served = top1_file(tmp_path / "s.json", {"b": [(1, -0.1)]})
    with pytest.raises(ValueError, match="different prompts"):
        run_parity_compare(tmp_path, reference, served)
    assert not (tmp_path / "parity.json").exists()


def test_same_completions_pass_only_when_every_text_is_identical(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    texts = {"base": "same", "compact-v1": "same"}
    posts: list[tuple[str, dict[str, Any]]] = []

    def fake_post(url: str, **kwargs: Any) -> types.SimpleNamespace:
        posts.append((url, kwargs["json"]))
        body = {"choices": [{"text": texts[kwargs["json"]["model"]]}]}
        return types.SimpleNamespace(raise_for_status=lambda: None, json=lambda: body)

    monkeypatch.setattr(cli.httpx, "post", fake_post)
    arguments = [
        "same-completions",
        "--examples",
        str(parity_examples(tmp_path, count=3)),
        "--port",
        "8600",
        "--prompts",
        "2",
        "--tokens",
        "16",
        "--models",
        "base,compact-v1",
        "--output",
        str(tmp_path / "same.json"),
    ]
    assert main(arguments) == 0
    assert len(posts) == 4
    assert {url for url, _ in posts} == {"http://127.0.0.1:8600/v1/completions"}
    assert [body["model"] for _, body in posts] == ["base", "compact-v1"] * 2
    assert all(body["temperature"] == 0 and body["max_tokens"] == 16 for _, body in posts)
    assert posts[0][1]["prompt"] == list(range(1000, 1003))
    result = strict_json(tmp_path / "same.json")
    assert result["identical"] is True
    assert [item["identical"] for item in result["prompts"]] == [True, True]

    texts["compact-v1"] = "different"
    assert main(arguments) == 1
    result = strict_json(tmp_path / "same.json")
    assert result["identical"] is False
    assert result["prompts"][0]["texts"] == {"base": "same", "compact-v1": "different"}


def test_same_completions_need_two_model_names() -> None:
    with pytest.raises(SystemExit):
        main(
            [
                "same-completions",
                "--examples",
                "e",
                "--port",
                "1",
                "--models",
                "only-one",
                "--output",
                "o",
            ]
        )


def campaign(path: Path, tasks: list[str], resolved: dict[str, bool]) -> Path:
    """A campaign with the given selected tasks, each in its own repository."""
    path.mkdir(parents=True)
    write_tasks(
        path / "tasks.jsonl",
        [build_task(instance_id=name, repo=f"org/{name}") for name in tasks],
    )
    cost = asdict(trace_cost([(1000, 100)], 1, 1.0))
    for task_id, outcome in resolved.items():
        write_status(
            path / "jobs/rollout" / task_id / "bounded",
            {
                "status": "rollout_done",
                "resolved": outcome,
                "cost": cost,
                "phase1": {"error": None},
            },
        )
    return path


def run_compare(tmp_path: Path) -> int:
    return main(
        [
            "compare",
            "--control",
            str(tmp_path / "control"),
            "--candidate",
            str(tmp_path / "candidate"),
            "--output",
            str(tmp_path / "out"),
        ]
    )


@pytest.mark.parametrize(
    ("control", "candidate", "expected"),
    [(False, True, "signal"), (True, False, "hurts"), (True, True, "no_effect")],
)
def test_compare_writes_the_metrics_and_the_report(
    tmp_path: Path, control: bool, candidate: bool, expected: str
) -> None:
    names = [f"task-{index}" for index in range(8)]
    campaign(tmp_path / "control", names, dict.fromkeys(names, control))
    campaign(tmp_path / "candidate", names, dict.fromkeys(names, candidate))
    assert run_compare(tmp_path) == 0
    metrics = strict_json(tmp_path / "out/metrics.json")
    assert metrics["decision"] == expected
    assert metrics["coverage"]["shared"] == 8
    assert f"decision: {expected}" in (tmp_path / "out/report.md").read_text()


def test_compare_stops_when_no_task_finished_in_both_arms(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    campaign(tmp_path / "control", ["task-a", "task-b"], {"task-a": True})
    campaign(tmp_path / "candidate", ["task-a", "task-b"], {"task-b": True})
    assert run_compare(tmp_path) == 1
    assert "no task finished in both arms" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_compare_warns_about_tasks_finished_in_one_arm_only(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    campaign(tmp_path / "control", ["task-a", "task-b"], {"task-a": True, "task-b": True})
    campaign(tmp_path / "candidate", ["task-a", "task-b"], {"task-a": True})
    assert run_compare(tmp_path) == 0
    assert "finished in one arm only: control 1, candidate 0" in capsys.readouterr().err
    assert (tmp_path / "out/report.md").is_file()


def test_the_command_line_imports_without_torch() -> None:
    script = (
        "import sys\n"
        "for name in ('torch', 'transformers', 'peft'):\n"
        "    sys.modules[name] = None\n"
        "import gemma4_agent.training.cli\n"
    )
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(path for path in sys.path if path)}
    result = subprocess.run(
        [sys.executable, "-c", script], env=environment, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr

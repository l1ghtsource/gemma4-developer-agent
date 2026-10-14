import argparse
import json
import math
import os
import shutil
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx

from gemma4_agent.traces.harness import MODEL_ALIAS
from gemma4_agent.traces.serving import gpu_memory
from gemma4_agent.training.adapter import ADAPTER_NAME, FILES, adapter_problems, zero_lora_b
from gemma4_agent.training.compare import render as render_report
from gemma4_agent.training.compare import report as compare_report
from gemma4_agent.training.data import (
    IGNORE,
    Example,
    Render,
    Tokenize,
    build_examples,
    template_renderer,
    template_tokenizer,
)
from gemma4_agent.training.train import TrainConfig, train
from gemma4_agent.training.weights import (
    gpu_placement,
    hf_top1,
    load_dequantized,
    memory_fractions,
    parity,
    training_memory,
    vllm_top1,
)

PARITY_PROMPTS = 8
PARITY_POSITIONS = 64


def fail(message: str) -> int:
    print(message, file=sys.stderr)
    return 1


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def read_examples(path: Path) -> list[Example]:
    return [
        Example(row["key"], tuple(row["input_ids"]), tuple(row["labels"]))
        for row in read_jsonl(path)
    ]


def first_examples(path: Path, count: int) -> list[Example]:
    examples = read_examples(path)
    if len(examples) < count:
        raise ValueError(f"{path} has {len(examples)} examples; need {count}")
    return examples[:count]


def prompt_ids(example: Example, after: int = PARITY_POSITIONS) -> list[int]:
    """The example's tokens up to `after` tokens past its first trained one."""
    first = next((i for i, label in enumerate(example.labels) if label != IGNORE), None)
    if first is None:
        raise ValueError(f"{example.key} has no trained token")
    return list(example.input_ids[: first + after])


def parity_prompts(path: Path) -> list[tuple[str, list[int]]]:
    """The prompts of the first examples; the compared positions are the last 64 tokens of each."""
    prompts = [(item.key, prompt_ids(item)) for item in first_examples(path, PARITY_PROMPTS)]
    short = [key for key, ids in prompts if len(ids) <= PARITY_POSITIONS]
    if short:
        raise ValueError(f"prompts need more than {PARITY_POSITIONS} tokens: {', '.join(short)}")
    return prompts


def top1_record(key: str, top1: list[tuple[int, float]]) -> dict[str, Any]:
    return {"key": key, "top1": [[token, logprob] for token, logprob in top1]}


def export_examples(
    rows: list[dict[str, Any]], output: Path, render: Render, tokenize: Tokenize
) -> dict[str, Any]:
    """Write one JSON line per example and a summary next to it; return the summary."""
    examples, skipped = build_examples(rows, render, tokenize)
    with output.open("w") as handle:
        for item in examples:
            line = {"key": item.key, "input_ids": item.input_ids, "labels": item.labels}
            handle.write(json.dumps(line) + "\n")
    summary = {
        "examples": len(examples),
        "skipped": dict(skipped),
        "trained_tokens": sum(label != IGNORE for item in examples for label in item.labels),
    }
    write_json(output.with_name(output.name + ".summary.json"), summary)
    return summary


def limit_gpus(gpus: list[int]) -> dict[int, str]:
    """Show this process only `gpus`, numbered as nvidia-smi does, and keep each at least the
    reserve free.

    Returns `max_memory` for weight placement; the per-process memory fraction bounds
    activations and optimizer state too.
    """
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(gpu) for gpu in gpus)
    memory = gpu_memory(gpus)
    max_memory = training_memory({gpu: free for gpu, (free, _total) in memory.items()})
    fractions = memory_fractions(memory)
    print(json.dumps({"max_memory": max_memory, "fractions": fractions}), file=sys.stderr)
    import torch  # ty: ignore[unresolved-import]

    for logical, fraction in fractions.items():
        torch.cuda.set_per_process_memory_fraction(fraction, logical)
    return max_memory


def package_candidate(control: Path, adapter: Path, output: Path, name: str = ADAPTER_NAME) -> Path:
    """The control package plus the adapter's two competition files, selected by `adapter:`.

    The adapter is checked first; one with problems is refused before anything is created.
    """
    text = (control / "agent.yaml").read_text()
    line = f"model: {MODEL_ALIAS}\n"
    if line not in text:
        raise ValueError(f"{control / 'agent.yaml'} does not declare model {MODEL_ALIAS}")
    if problems := adapter_problems(adapter):
        raise ValueError(f"{adapter} cannot ship: {'; '.join(problems)}")
    shutil.copytree(control, output)
    shipped = output / "adapters" / name
    shipped.mkdir(parents=True)
    for file in FILES:
        shutil.copy2(adapter / file, shipped / file)
    (output / "agent.yaml").write_text(text.replace(line, line + f"adapter: {name}\n", 1))
    return output


def complete(port: int, model: str, prompt: list[int], tokens: int) -> str:
    response = httpx.post(
        f"http://127.0.0.1:{port}/v1/completions",
        json={"model": model, "prompt": prompt, "max_tokens": tokens, "temperature": 0},
        timeout=600,
        trust_env=False,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["text"]


def agreement(reference: list[Any], served: list[Any]) -> float:
    pairs = list(zip(reference, served, strict=True))
    return round(sum(a[0] == b[0] for a, b in pairs) / len(pairs), 4)


def command_examples(args: argparse.Namespace) -> int:
    summary = export_examples(
        read_jsonl(args.dataset),
        args.output,
        template_renderer(args.model_dir),
        template_tokenizer(args.model_dir),
    )
    print(json.dumps(summary))
    return 0


def command_parity_reference(args: argparse.Namespace) -> int:
    prompts = parity_prompts(args.examples)
    model = load_dequantized(args.model_dir, limit_gpus(args.gpus))
    placement = gpu_placement(model)
    results = [top1_record(key, hf_top1(model, ids)) for key, ids in prompts]
    write_json(args.output, {"placement": placement, "prompts": results})
    return 0


def command_parity_served(args: argparse.Namespace) -> int:
    results = [
        top1_record(key, vllm_top1(args.port, ids)) for key, ids in parity_prompts(args.examples)
    ]
    write_json(args.output, {"prompts": results})
    return 0


def command_parity_compare(args: argparse.Namespace) -> int:
    reference = json.loads(args.reference.read_text())["prompts"]
    served = json.loads(args.served.read_text())["prompts"]
    if [item["key"] for item in reference] != [item["key"] for item in served]:
        raise ValueError("the reference and served runs used different prompts")

    def pairs(prompts: list[dict[str, Any]]) -> list[tuple[int, float]]:
        return [(int(token), float(logprob)) for item in prompts for token, logprob in item["top1"]]

    result = parity(pairs(reference), pairs(served))
    summary = {
        **asdict(result),
        "mean_abs_diff": result.mean_abs_diff if math.isfinite(result.mean_abs_diff) else None,
    }
    per_prompt = [
        {"key": a["key"], "agreement": agreement(a["top1"], b["top1"])}
        for a, b in zip(reference, served, strict=True)
    ]
    write_json(args.output, {**summary, "prompts": per_prompt})
    print(json.dumps(summary))
    return 0 if result.passed else 1


def command_same_completions(args: argparse.Namespace) -> int:
    results = []
    for item in first_examples(args.examples, args.prompts):
        ids = prompt_ids(item, after=0)
        texts = {model: complete(args.port, model, ids, args.tokens) for model in args.models}
        results.append(
            {"key": item.key, "identical": len(set(texts.values())) == 1, "texts": texts}
        )
    identical = all(result["identical"] for result in results)
    write_json(args.output, {"models": args.models, "identical": identical, "prompts": results})
    print(json.dumps({"prompts": len(results), "identical": identical}))
    return 0 if identical else 1


def command_train(args: argparse.Namespace) -> int:
    log_path = args.output / "train_log.jsonl"
    if log_path.exists():
        raise ValueError(f"{log_path} exists; use a new output directory")
    examples = read_examples(args.examples)
    max_memory = limit_gpus(args.gpus)
    args.output.mkdir(parents=True, exist_ok=True)

    def log(record: dict[str, Any]) -> None:
        with log_path.open("a") as handle:
            handle.write(json.dumps(record) + "\n")

    print(train(examples, args.model_dir, args.output, TrainConfig(), max_memory, log))
    return 0


def command_check_adapter(args: argparse.Namespace) -> int:
    problems = adapter_problems(args.adapter)
    for problem in problems:
        print(problem)
    if not problems:
        print("ok")
    return 1 if problems else 0


def command_zero_adapter(args: argparse.Namespace) -> int:
    print(zero_lora_b(args.source, args.target))
    return 0


def command_package(args: argparse.Namespace) -> int:
    print(package_candidate(args.control, args.adapter, args.output, name=args.name))
    return 0


def command_compare(args: argparse.Namespace) -> int:
    result = compare_report(args.control, args.candidate)
    coverage = result["coverage"]
    if coverage["shared"] == 0:
        return fail(
            "no task finished in both arms "
            f"(control {coverage['control_done']}, candidate {coverage['candidate_done']}); "
            "nothing to compare"
        )
    if coverage["only_control"] or coverage["only_candidate"]:
        print(
            "warning: finished in one arm only: "
            f"control {len(coverage['only_control'])}, candidate {len(coverage['only_candidate'])}",
            file=sys.stderr,
        )
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "metrics.json", result)
    text = render_report(result)
    (args.output / "report.md").write_text(text)
    print(text)
    return 0


def gpu_list(text: str) -> list[int]:
    """Physical GPU indices in the order they become CUDA devices 0, 1, ..."""
    try:
        gpus = [int(part) for part in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a comma-separated list of GPUs: {text!r}") from None
    if min(gpus) < 0 or len(set(gpus)) != len(gpus):
        raise argparse.ArgumentTypeError(f"GPU indices must be distinct and not negative: {text!r}")
    return gpus


def model_pair(text: str) -> list[str]:
    names = text.split(",")
    if len(names) != 2 or not all(names) or names[0] == names[1]:
        raise argparse.ArgumentTypeError(f"expected two different model names, A,B: {text!r}")
    return names


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build examples, check parity, train and package the compact-trace adapter"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name: str, handler: Any, help_text: str, **paths: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=help_text)
        sub.set_defaults(handler=handler)
        for option, description in paths.items():
            flag = "--" + option.replace("_", "-")
            sub.add_argument(flag, type=Path, required=True, help=description)
        return sub

    def gpus(sub: argparse.ArgumentParser) -> None:
        sub.add_argument(
            "--gpus",
            type=gpu_list,
            default="6,7",
            help="Comma-separated physical GPU indices; the first becomes CUDA device 0",
        )

    command(
        "examples",
        command_examples,
        "Render dataset rows into token ids and generated-token labels",
        dataset="Dataset JSONL",
        model_dir="Model directory with the chat template and tokenizer",
        output="Examples JSONL",
    )
    parity_reference = command(
        "parity-reference",
        command_parity_reference,
        "Greedy tokens of the dequantized model in transformers",
        model_dir="QAT model directory",
        examples="Examples JSONL",
        output="Reference JSON",
    )
    gpus(parity_reference)
    parity_served = command(
        "parity-served",
        command_parity_served,
        "Greedy tokens of the served model in vLLM",
        examples="Examples JSONL",
        output="Served JSON",
    )
    parity_served.add_argument("--port", type=int, required=True, help="Port of the vLLM server")
    command(
        "parity-compare",
        command_parity_compare,
        "Compare the reference and served tokens; exit 1 when parity fails",
        reference="Reference JSON",
        served="Served JSON",
        output="Parity JSON",
    )
    same = command(
        "same-completions",
        command_same_completions,
        "Compare greedy completions of two served model names; exit 1 on any difference",
        examples="Examples JSONL",
        output="Result JSON",
    )
    same.add_argument("--port", type=int, required=True, help="Port of the vLLM server")
    same.add_argument("--prompts", type=int, default=PARITY_PROMPTS, help="Number of prompts")
    same.add_argument("--tokens", type=int, default=64, help="Tokens to generate per prompt")
    same.add_argument(
        "--models", type=model_pair, required=True, help="Two served model names, A,B"
    )
    train_parser = command(
        "train",
        command_train,
        "Train the LoRA adapter",
        model_dir="QAT model directory",
        examples="Examples JSONL",
        output="Output directory for the log and the per-epoch adapters",
    )
    gpus(train_parser)
    command(
        "check-adapter",
        command_check_adapter,
        "List the problems of an adapter; exit 1 when there are any",
        adapter="Adapter directory",
    )
    command(
        "zero-adapter",
        command_zero_adapter,
        "Copy an adapter with every lora_B tensor zeroed",
        source="Adapter directory",
        target="Directory of the zero adapter",
    )
    package = command(
        "package",
        command_package,
        "Add an adapter to a copy of the control package and select it",
        control="Control package",
        adapter="Adapter directory",
        output="Candidate package to create",
    )
    package.add_argument(
        "--name", default=ADAPTER_NAME, help="Directory name of the adapter in the package"
    )
    command(
        "compare",
        command_compare,
        "Compare the rollouts of two campaigns task by task",
        control="Control campaign",
        candidate="Candidate campaign",
        output="Directory for metrics.json and report.md",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.handler(args)

import argparse
import json
from pathlib import Path

from gemma4_agent.trajectories.quality import quality_review


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read-only census of verified SFT traces for human review"
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path)
    args = parser.parse_args()
    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    report = quality_review(args.root.resolve(), args.output.resolve(), tokenizer=tokenizer)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

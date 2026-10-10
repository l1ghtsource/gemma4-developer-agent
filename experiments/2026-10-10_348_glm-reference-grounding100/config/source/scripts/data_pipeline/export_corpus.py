import argparse
import json
from pathlib import Path

from gemma4_agent.data_pipeline.corpus_export import export_corpus


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Assemble an immutable dataset from the full verification queue"
    )
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review-root", type=Path, action="append", default=[])
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    manifest = export_corpus(
        args.run.resolve(),
        args.output.resolve(),
        review_roots=[path.resolve() for path in args.review_root],
        allow_partial=args.allow_partial,
    )
    print(
        json.dumps(
            {
                key: manifest[key]
                for key in ["is_final", "total_candidates", "accepted_count", "states"]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

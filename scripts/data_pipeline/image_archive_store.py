import argparse
import json
from pathlib import Path

from gemma4_agent.data_pipeline.image_archive_store import (
    compact_image_archive,
    migrate_image_archives,
    pack_image_archive,
    restore_image_archive,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Store identical image archive blobs once and restore the exact original archive"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("pack")
    pack.add_argument("--source", type=Path, required=True)
    pack.add_argument("--store", type=Path, required=True)
    compact = commands.add_parser("compact")
    compact.add_argument("--source", type=Path, required=True)
    compact.add_argument("--store", type=Path, required=True)
    migrate = commands.add_parser("migrate")
    migrate.add_argument("--directory", type=Path, required=True)
    migrate.add_argument("--store", type=Path, required=True)
    migrate.add_argument("--protected", type=Path, required=True)
    migrate.add_argument("--workers", type=int, default=4)
    migrate.add_argument("--report", type=Path, required=True)
    migrate.add_argument("--aliases", type=Path)
    migrate.add_argument("--allow-linked", action="store_true")
    restore = commands.add_parser("restore")
    restore.add_argument("--reference", type=Path, required=True)
    restore.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "pack":
        reference = pack_image_archive(args.source.resolve(), args.store.resolve())
        print(json.dumps({"reference": str(reference), "source_preserved": True}))
    elif args.command == "compact":
        reference = compact_image_archive(args.source.resolve(), args.store.resolve())
        print(json.dumps({"reference": str(reference), "original_sha256_verified": True}))
    elif args.command == "migrate":
        protected = set(json.loads(args.protected.read_text())["protected_paths"])
        print(
            json.dumps(
                migrate_image_archives(
                    args.directory.resolve(),
                    args.store.resolve(),
                    protected=protected,
                    workers=args.workers,
                    report_path=args.report.resolve(),
                    aliases=[Path(p) for p in json.loads(args.aliases.read_text())["archive_paths"]]
                    if args.aliases
                    else None,
                    allow_linked=args.allow_linked,
                )
            )
        )
    else:
        restore_image_archive(args.reference.resolve(), args.output.resolve())
        print(
            json.dumps({"restored": str(args.output.resolve()), "original_sha256_verified": True})
        )


if __name__ == "__main__":
    main()

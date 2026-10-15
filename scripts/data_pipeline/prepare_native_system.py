import argparse
from pathlib import Path

from gemma4_agent.data_pipeline.native_system import (
    clone_available_debian_repository,
    prepare_debian_repository,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a complete offline native Debian index")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--existing", type=Path)
    parser.add_argument("--image")
    parser.add_argument("--suite", choices=["bookworm", "trixie"])
    parser.add_argument("--package-proxy")
    parser.add_argument("--package", action="append", default=[])
    args = parser.parse_args()
    if args.existing:
        print(clone_available_debian_repository(args.existing.resolve(), args.output.resolve()))
    elif args.image and args.suite and args.package_proxy:
        prepare_debian_repository(
            args.output.resolve(),
            image=args.image,
            suite=args.suite,
            proxy=args.package_proxy,
            packages=args.package,
        )
    else:
        parser.error("Specify --existing or --image, --suite and --package-proxy")


if __name__ == "__main__":
    main()

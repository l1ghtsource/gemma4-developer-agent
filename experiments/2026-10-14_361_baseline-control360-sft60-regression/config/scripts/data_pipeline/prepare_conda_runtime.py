import argparse
import subprocess
import time
from pathlib import Path

from gemma4_agent.data_pipeline.conda_runtime import prepare_conda_runtime
from gemma4_agent.data_pipeline.dependency_errors import transient_dependency_failure


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare genuine Conda and offline interpreter packages"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--package-proxy", required=True)
    parser.add_argument("--attempts", type=int, default=3)
    args = parser.parse_args()
    if args.attempts < 1:
        parser.error("--attempts must be positive")
    for attempt in range(args.attempts):
        try:
            prepare_conda_runtime(args.output.resolve(), image=args.image, proxy=args.package_proxy)
            break
        except (RuntimeError, subprocess.TimeoutExpired) as error:
            if attempt + 1 == args.attempts or not transient_dependency_failure(error):
                raise
            time.sleep(5)


if __name__ == "__main__":
    main()

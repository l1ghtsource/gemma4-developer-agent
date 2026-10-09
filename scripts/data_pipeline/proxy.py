import argparse

from gemma4_agent.data_pipeline.network_proxy import serve


def main() -> None:
    parser = argparse.ArgumentParser(description="Local HTTPS CONNECT relay with a host allowlist")
    parser.add_argument("--port", type=int, default=18082)
    parser.add_argument("--packages", action="store_true")
    args = parser.parse_args()
    serve(args.port, packages=args.packages)


if __name__ == "__main__":
    main()

import argparse

from gemma4_agent.data_pipeline.network_proxy import serve


def main() -> None:
    parser = argparse.ArgumentParser(description="Local HTTPS CONNECT relay for GitHub only")
    parser.add_argument("--port", type=int, default=18082)
    args = parser.parse_args()
    serve(args.port)


if __name__ == "__main__":
    main()

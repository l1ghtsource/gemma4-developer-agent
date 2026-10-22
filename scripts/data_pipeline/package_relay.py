import argparse
from pathlib import Path

from gemma4_agent.data_pipeline.network_proxy import serve_socket_relay


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Expose a reconnectable private Unix package tunnel on a stable loopback TCP port"
    )
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--socket", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not args.socket.is_absolute() or ".." in args.socket.parts:
        parser.error("A valid port and absolute Unix socket path are required")
    serve_socket_relay(args.port, args.socket)


if __name__ == "__main__":
    main()

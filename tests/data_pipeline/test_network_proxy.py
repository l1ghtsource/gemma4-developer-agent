import socket
import socketserver
import tempfile
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from gemma4_agent.data_pipeline.network_proxy import (
    PackageTunnel,
    TunnelServer,
    UnixPackageRelay,
)


@contextmanager
def running(server: socketserver.BaseServer) -> Iterator[socketserver.BaseServer]:
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
        assert not thread.is_alive()


def backend(path: Path, prefix: bytes) -> socketserver.UnixStreamServer:
    class Handler(socketserver.BaseRequestHandler):
        def handle(self) -> None:
            self.request.settimeout(2)
            data = b""
            while chunk := self.request.recv(1024):
                data += chunk
            self.request.sendall(prefix + data)

    return socketserver.UnixStreamServer(str(path), Handler)


def frontend(path: Path) -> TunnelServer:
    class Handler(UnixPackageRelay):
        pass

    Handler.socket_path = path
    return TunnelServer(("127.0.0.1", 0), Handler)


def exchange(server: socketserver.BaseServer, payload: bytes) -> bytes:
    address = server.server_address
    assert isinstance(address, tuple)
    assert len(address) == 2
    host, port = address
    assert isinstance(host, str)
    assert isinstance(port, int)
    with socket.create_connection((host, port), timeout=3) as client:
        client.sendall(payload)
        client.shutdown(socket.SHUT_WR)
        data = b""
        while chunk := client.recv(1024):
            data += chunk
        return data


def test_stable_tcp_relay_reconnects_while_old_unix_listener_remains_alive() -> None:
    # Short paths also fit the stricter macOS sockaddr_un path limit.
    with tempfile.TemporaryDirectory(prefix="g4-relay-", dir="/tmp") as directory:
        path = Path(directory) / "tunnel.sock"
        with running(backend(path, b"first:")), running(frontend(path)) as relay:
            assert exchange(relay, b"package") == b"first:package"
            path.unlink()
            with running(backend(path, b"second:")):
                assert exchange(relay, b"package") == b"second:package"


def test_missing_tunnel_returns_retryable_proxy_failure() -> None:
    with (
        tempfile.TemporaryDirectory(prefix="g4-relay-", dir="/tmp") as directory,
        running(frontend(Path(directory) / "missing.sock")) as relay,
    ):
        response = exchange(relay, b"CONNECT pypi.org:443 HTTP/1.1\r\n\r\n")
    assert response.startswith(b"HTTP/1.1 503 Service Unavailable\r\n")


def test_package_host_allowlist_remains_enforced() -> None:
    with running(TunnelServer(("127.0.0.1", 0), PackageTunnel)) as relay:
        response = exchange(relay, b"CONNECT example.com:443 HTTP/1.1\r\n\r\n")
    assert response.startswith(b"HTTP/1.1 403 Forbidden\r\n")

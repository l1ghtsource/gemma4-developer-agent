import socket
import threading
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from gemma4_agent.harnesses.native_socket import SocketRelay


@pytest.fixture
def socket_directory() -> Iterator[Path]:
    # Unix socket path limits are shorter than the default macOS pytest directory.
    with TemporaryDirectory(prefix="g4relay-", dir="/tmp") as directory:
        yield Path(directory)


def test_double_relay_preserves_http_bytes_and_half_close(socket_directory: Path) -> None:
    request = b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 4\r\n\r\n\x00\xff{}"
    response = b"HTTP/1.1 400 Bad Request\r\nContent-Length: 5\r\n\r\n\xff\x00bad"
    received: list[bytes] = []
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()

        def upstream() -> None:
            with server.accept()[0] as connection:
                chunks = []
                while chunk := connection.recv(65536):
                    chunks.append(chunk)
                received.append(b"".join(chunks))
                connection.sendall(response)

        thread = threading.Thread(target=upstream, daemon=True)
        thread.start()
        host = SocketRelay(socket_directory / "api.sock", server.getsockname())
        container = SocketRelay(("127.0.0.1", 0), socket_directory / "api.sock")
        host.start()
        container.start()
        try:
            assert isinstance(container.address, tuple)
            with socket.create_connection(container.address, timeout=3) as client:
                client.sendall(request)
                client.shutdown(socket.SHUT_WR)
                chunks = []
                while chunk := client.recv(65536):
                    chunks.append(chunk)
                assert b"".join(chunks) == response
            thread.join(timeout=3)
            assert received == [request]
            assert host.errors == container.errors == []
        finally:
            container.stop()
            host.stop()
    assert not (socket_directory / "api.sock").exists()


def test_streaming_event_arrives_before_upstream_finishes(socket_directory: Path) -> None:
    first = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: first\n\n"
    last = b"data: [DONE]\n\n"
    release = threading.Event()
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()

        def upstream() -> None:
            with server.accept()[0] as connection:
                connection.recv(65536)
                connection.sendall(first)
                release.wait(timeout=5)
                connection.sendall(last)

        thread = threading.Thread(target=upstream, daemon=True)
        thread.start()
        host = SocketRelay(socket_directory / "stream.sock", server.getsockname())
        container = SocketRelay(("127.0.0.1", 0), socket_directory / "stream.sock")
        host.start()
        container.start()
        try:
            assert isinstance(container.address, tuple)
            with socket.create_connection(container.address, timeout=3) as client:
                client.sendall(b"GET /events HTTP/1.1\r\n\r\n")
                with client.makefile("rb") as stream:
                    assert stream.read(len(first)) == first
                    assert not release.is_set()
                    release.set()
                    assert stream.read() == last
            thread.join(timeout=3)
            assert host.errors == container.errors == []
        finally:
            release.set()
            container.stop()
            host.stop()

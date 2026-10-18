import selectors
import signal
import socket
import threading
from contextlib import suppress
from pathlib import Path

type Endpoint = Path | tuple[str, int]


class SocketRelay:
    """Forward bytes between TCP and Unix sockets, including streamed HTTP responses."""

    def __init__(self, listen: Endpoint, target: Endpoint) -> None:
        self.listen = listen
        self.target = target
        self.address: Endpoint = listen
        self.errors: list[str] = []
        self._stopped = threading.Event()
        self._lock = threading.Lock()
        self._connections: set[socket.socket] = set()
        self._workers: list[threading.Thread] = []
        self._listener = socket.socket(
            socket.AF_UNIX if isinstance(listen, Path) else socket.AF_INET, socket.SOCK_STREAM
        )
        self._thread = threading.Thread(target=self._accept, daemon=True)
        self._bound = False

    def start(self) -> None:
        self._listener.bind(str(self.listen) if isinstance(self.listen, Path) else self.listen)
        self._bound = True
        self._listener.listen()
        self._listener.settimeout(0.2)
        if not isinstance(self.listen, Path):
            self.address = self._listener.getsockname()
        self._thread.start()

    def stop(self) -> None:
        self._stopped.set()
        self._listener.close()
        with self._lock:
            connections = list(self._connections)
        for connection in connections:
            with suppress(OSError):
                connection.shutdown(socket.SHUT_RDWR)
        if self._thread.is_alive():
            self._thread.join(timeout=2)
        for worker in self._workers:
            worker.join(timeout=2)
        if self._bound and isinstance(self.listen, Path):
            self.listen.unlink(missing_ok=True)

    def _accept(self) -> None:
        while not self._stopped.is_set():
            try:
                connection, _ = self._listener.accept()
            except TimeoutError:
                continue
            except OSError as error:
                if not self._stopped.is_set():
                    self.errors.append(str(error))
                break
            with self._lock:
                self._connections.add(connection)
            worker = threading.Thread(target=self._forward, args=(connection,), daemon=True)
            self._workers.append(worker)
            worker.start()

    def _forward(self, downstream: socket.socket) -> None:
        upstream = socket.socket(
            socket.AF_UNIX if isinstance(self.target, Path) else socket.AF_INET,
            socket.SOCK_STREAM,
        )
        with self._lock:
            self._connections.add(upstream)
        try:
            upstream.settimeout(10)
            upstream.connect(str(self.target) if isinstance(self.target, Path) else self.target)
            upstream.settimeout(None)
            with selectors.DefaultSelector() as selector:
                selector.register(downstream, selectors.EVENT_READ, upstream)
                selector.register(upstream, selectors.EVENT_READ, downstream)
                while selector.get_map() and not self._stopped.is_set():
                    for key, _ in selector.select(timeout=0.2):
                        current = key.fileobj
                        assert isinstance(current, socket.socket)
                        peer: socket.socket = key.data
                        data = current.recv(65536)
                        if data:
                            peer.sendall(data)
                        else:
                            selector.unregister(current)
                            peer.shutdown(socket.SHUT_WR)
        except OSError as error:
            if not self._stopped.is_set():
                self.errors.append(str(error))
        finally:
            with self._lock:
                self._connections.discard(downstream)
                self._connections.discard(upstream)
            downstream.close()
            upstream.close()


def serve_tcp_to_unix(socket_path: Path, port: int) -> None:
    """Expose a mounted Unix socket at container localhost without external networking."""
    relay = SocketRelay(("127.0.0.1", port), socket_path)

    def terminate(signum: int, frame: object) -> None:
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, terminate)
    relay.start()
    try:
        threading.Event().wait()
    finally:
        relay.stop()

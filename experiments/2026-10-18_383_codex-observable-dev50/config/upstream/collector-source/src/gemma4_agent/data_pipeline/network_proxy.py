import selectors
import socket
import socketserver
from contextlib import suppress


class GitHubTunnel(socketserver.BaseRequestHandler):
    allowed_hosts = frozenset({"github.com:443", "api.github.com:443"})

    def handle(self) -> None:
        self.request.settimeout(30)
        header = b""
        while b"\r\n\r\n" not in header and len(header) < 8192:
            part = self.request.recv(1024)
            if not part:
                return
            header += part
        first = header.split(b"\r\n", 1)[0].decode("ascii", errors="replace").split()
        if len(first) != 3 or first[0] != "CONNECT" or first[1] not in self.allowed_hosts:
            self.request.sendall(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
            return
        host = first[1].split(":", 1)[0]
        try:
            upstream = socket.create_connection((host, 443), timeout=30)
        except OSError:
            self.request.sendall(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n")
            return
        with upstream, selectors.DefaultSelector() as selector:
            self.request.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            for connection in (self.request, upstream):
                if connection.family in {socket.AF_INET, socket.AF_INET6}:
                    connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                connection.settimeout(30)
            selector.register(self.request, selectors.EVENT_READ, upstream)
            selector.register(upstream, selectors.EVENT_READ, self.request)
            while selector.get_map():
                events = selector.select(timeout=120)
                if not events:
                    return
                for key, _ in events:
                    source = key.fileobj
                    if not isinstance(source, socket.socket):
                        return
                    try:
                        payload = source.recv(65536)
                        if not payload:
                            selector.unregister(source)
                            with suppress(OSError):
                                key.data.shutdown(socket.SHUT_WR)
                            continue
                        key.data.sendall(payload)
                    except OSError:
                        return


class TunnelServer(socketserver.ThreadingTCPServer):
    request_queue_size = 256
    allow_reuse_address = True
    daemon_threads = True


class PackageTunnel(GitHubTunnel):
    allowed_hosts = frozenset(
        {
            "pypi.org:443",
            "files.pythonhosted.org:443",
            "github.com:443",
            "gitlab.com:443",
            "tzrec.oss-accelerate.aliyuncs.com:443",
            "feature-store-py.oss-accelerate.aliyuncs.com:443",
            "data.dgl.ai:443",
            "storage.googleapis.com:443",
            "deb.debian.org:443",
            "conda.anaconda.org:443",
            "codeload.github.com:443",
            "objects.githubusercontent.com:443",
            "release-assets.githubusercontent.com:443",
            "download.pytorch.org:443",
            "download-r2.pytorch.org:443",
        }
    )


def serve(port: int, *, packages: bool = False) -> None:
    with TunnelServer(("127.0.0.1", port), PackageTunnel if packages else GitHubTunnel) as server:
        server.serve_forever()

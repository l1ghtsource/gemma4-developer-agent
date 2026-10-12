from html.parser import HTMLParser
from typing import Any
from urllib.parse import parse_qs, unquote, urljoin, urlparse

from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

PACKAGE_CDN_HOSTS = {"files.pythonhosted.org", "download.pytorch.org", "download-r2.pytorch.org"}
PYTORCH_PACKAGES = {"torch", "torchvision", "torchaudio"}


class WheelLinks(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            self.links.extend(value for key, value in attrs if key == "href" and value)


def cpu_index_wheels(text: str, name: str, version: str) -> list[dict[str, Any]]:
    parser = WheelLinks()
    parser.feed(text)
    base = f"https://download.pytorch.org/whl/cpu/{name}/"
    results = []
    for link in parser.links:
        url = urljoin(base, link)
        filename = unquote(urlparse(url).path.rsplit("/", 1)[-1])
        if not filename.endswith(".whl"):
            continue
        package, wheel_version, _, _ = parse_wheel_filename(filename)
        if package != canonicalize_name(name) or wheel_version != Version(version):
            continue
        hashes = parse_qs(urlparse(url).fragment).get("sha256", [])
        if len(hashes) != 1 or len(hashes[0]) != 64:
            raise ValueError("CPU wheel index does not provide a SHA256 hash")
        results.append(
            {
                "filename": filename,
                "url": url,
                "digests": {"sha256": hashes[0]},
                "yanked": False,
                "packagetype": "bdist_wheel",
            }
        )
    return results

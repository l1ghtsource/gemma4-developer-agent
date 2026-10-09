import argparse
import json
import shutil
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from scripts.runtime.runtime_tools import sha256


class Links(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.urls: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a" and (href := dict(attrs).get("href")):
            self.urls.append(href)


def fetch(entry: dict[str, Any], root: Path, index: str) -> dict[str, str]:
    name = entry["path"]
    destination = root / name
    temporary = destination.with_suffix(".mirror-partial")
    try:
        if destination.is_file() and sha256(destination) == entry["sha256"]:
            return {"path": name, "status": "present"}
        package = name.split("-", 1)[0].replace("_", "-")
        page = index.rstrip("/") + "/" + package + "/"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(page, timeout=20) as response:
            links = Links()
            links.feed(response.read().decode())
        url = next(
            urllib.parse.urljoin(page, link).split("#", 1)[0]
            for link in links.urls
            if urllib.parse.unquote(urllib.parse.urlsplit(link).path).rsplit("/", 1)[-1] == name
        )
        if urllib.parse.urlsplit(url).hostname != urllib.parse.urlsplit(index).hostname:
            raise ValueError("Mirror points outside its own host")
        with opener.open(url, timeout=120) as response, temporary.open("wb") as output:
            shutil.copyfileobj(response, output)
        if temporary.stat().st_size != entry["bytes"] or sha256(temporary) != entry["sha256"]:
            raise ValueError("Mirror wheel differs from the pinned asset")
        temporary.replace(destination)
        return {"path": name, "status": "downloaded"}
    except Exception as error:
        temporary.unlink(missing_ok=True)
        return {"path": name, "status": "needs_transfer", "reason": type(error).__name__}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download hash-verified runtime wheels from the configured mirror."
    )
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--min-bytes", type=int, default=50_000_000)
    args = parser.parse_args()
    entries = json.loads((args.directory / "download_manifest.json").read_text())["files"]
    entries = [entry for entry in entries if entry["bytes"] > args.min_bytes]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda entry: fetch(entry, args.directory, args.index), entries))
    path = args.directory / "mirror-transfer-status.json"
    path.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

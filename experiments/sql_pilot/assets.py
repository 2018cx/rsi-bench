"""Fetch the pinned BIRD annotations and selected official SQLite databases."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from urllib.request import Request, urlopen

from pilot import DATA_SHA256, DATABASES


HF_REVISION = "5b256b5a9c17478f06ed6912612e9a14d17065c8"
DOCKER_REPO = "3036197201/bird-mini-dev-sqlite"
DB_LAYER = "sha256:97c3f6677572c5009850b157ab28748230732a41128102e8d6e3f5db40b4732a"


def download(url, headers=None):
    return urlopen(Request(url, headers={"User-Agent": "rsi-sql-pilot", **(headers or {})}),
                   timeout=90)


def fetch(root):
    data = root / "data"
    databases = data / "db"
    databases.mkdir(parents=True, exist_ok=True)
    hf = f"https://huggingface.co/datasets/birdsql/bird_mini_dev/resolve/{HF_REVISION}/data/"
    for name in ("mini_dev_sqlite.jsonl", "manifest.json"):
        with download(hf + name) as response:
            contents = response.read()
        if name.endswith(".jsonl") and hashlib.sha256(contents).hexdigest() != DATA_SHA256:
            raise ValueError("BIRD annotation checksum mismatch")
        (data / name).write_bytes(contents)
    token_url = (
        "https://auth.docker.io/token?service=registry.docker.io"
        f"&scope=repository:{DOCKER_REPO}:pull"
    )
    with download(token_url) as response:
        token = json.load(response)["token"]
    found = set()
    url = f"https://registry-1.docker.io/v2/{DOCKER_REPO}/blobs/{DB_LAYER}"
    with download(url, {"Authorization": f"Bearer {token}"}) as response:
        with tarfile.open(fileobj=response, mode="r|*") as archive:
            for entry in archive:
                name = PurePosixPath(entry.name)
                if (not entry.isfile() or name.stem not in DATABASES
                        or name.suffix not in (".sqlite", ".db")):
                    continue
                if name.stem in found:
                    raise ValueError(f"duplicate database {name.stem}")
                target = databases / f"{name.stem}.sqlite"
                temporary = target.with_suffix(".part")
                with archive.extractfile(entry) as source, temporary.open("wb") as output:
                    shutil.copyfileobj(source, output)
                temporary.replace(target)
                found.add(name.stem)
    if found != set(DATABASES):
        raise ValueError(f"Missing databases {sorted(set(DATABASES) - found)}")
    print("Fetched", ", ".join(sorted(found)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    fetch(parser.parse_args().root)

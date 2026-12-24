"""Fetch only the pinned MCAPs in the reviewed inventory, resume and verify them."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
from time import sleep

import requests

from spacedreamer_tasks import active_inventory


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def fetch(task, episode, root, cache):
    filename = Path(episode["path"]).name
    target = root / task["task"] / episode["episode"] / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    cached = cache / episode["episode"] / filename if cache else None
    for path in (target, cached):
        if (
            path
            and path.is_file()
            and path.stat().st_size == episode["bytes"]
            and digest(path) == episode["sha256"]
        ):
            if path != target:
                target.symlink_to(path.resolve())
            return
    if target.exists():
        raise ValueError(f"Unverified existing file: {target}")
    partial = target.with_suffix(".partial")
    url = f"https://huggingface.co/datasets/{task['repo']}/resolve/{task['revision']}/{episode['path']}"
    for attempt in range(5):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset == episode["bytes"]:
            break
        try:
            with requests.get(
                url,
                params={"download": "true", "start": offset},
                headers={"Range": f"bytes={offset}-"},
                stream=True,
                timeout=(30, 90),
            ) as response:
                response.raise_for_status()
                if response.status_code == 206:
                    expected = f"bytes {offset}-{episode['bytes']-1}/{episode['bytes']}"
                    if response.headers.get("Content-Range") != expected:
                        raise ValueError("Server returned a different byte range")
                elif offset or response.status_code != 200:
                    raise ValueError("Server did not resume the requested file")
                with partial.open("ab") as output:
                    for block in response.iter_content(1 << 20):
                        output.write(block)
            break
        except requests.RequestException:
            if attempt == 4:
                raise
            sleep(2**attempt)
    if (
        partial.stat().st_size != episode["bytes"]
        or digest(partial) != episode["sha256"]
    ):
        raise ValueError(f"Invalid download: {partial}")
    partial.replace(target)
    print(task["task"], filename, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--existing", type=Path)
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [
            pool.submit(fetch, t, e, args.output, args.existing)
            for t in active_inventory(args.inventory)
            for e in t["episodes"]
        ]
        for job in jobs:
            job.result()

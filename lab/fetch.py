"""Download model files from Hugging Face with resume and a SHA-256 check, showing progress on the status page.

    PYTHONPATH=. .venv/bin/python lab/fetch.py <job name> <repo>:<file>:<dest folder> ...

A file that is already there with the right checksum is not downloaded again.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import httpx
from huggingface_hub import HfApi

from lab.jobs import Job


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def main(name: str, specs: list) -> int:
    api = HfApi()
    files = []
    for spec in specs:
        repo, file, dest = spec.split(":", 2)
        meta = next(s for s in api.model_info(repo, files_metadata=True).siblings if s.rfilename == file)
        files.append({"repo": repo, "file": file, "dest": Path(dest).expanduser() / Path(file).name,
                      "size": meta.size, "sha": meta.lfs.sha256 if meta.lfs else None})
    job = Job(name, "Downloading models", total=sum(f["size"] for f in files), unit="bytes")
    job.update(items=[{"name": f["file"], "state": "waiting"} for f in files], force=True)
    done_before = 0
    failed = False
    for i, f in enumerate(files):
        items = job.data["items"]
        dest, part = f["dest"], f["dest"].with_name(f["dest"].name + ".part")
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.stat().st_size == f["size"] and (not f["sha"] or sha256(dest) == f["sha"]):
            items[i]["state"] = "already here"
        else:
            items[i]["state"] = "downloading"
            have = part.stat().st_size if part.exists() else 0
            url = f"https://huggingface.co/{f['repo']}/resolve/main/{f['file']}"
            with httpx.stream("GET", url, headers={"Range": f"bytes={have}-"} if have else {}, follow_redirects=True,
                              timeout=httpx.Timeout(60, read=120)) as r:
                r.raise_for_status()
                if have and r.status_code != 206:
                    have = 0  # the server ignored the range: start over
                with open(part, "ab" if have else "wb") as out:
                    for chunk in r.iter_bytes(1 << 20):
                        out.write(chunk)
                        have += len(chunk)
                        job.update(done=done_before + have, items=items)
            items[i]["state"] = "checking"
            job.update(force=True, items=items)
            if f["sha"] and sha256(part) != f["sha"]:
                items[i]["state"] = "checksum wrong, deleted"
                part.unlink()
                failed = True
            else:
                part.replace(dest)
                items[i]["state"] = "done, checksum ok" if f["sha"] else "done"
        done_before += f["size"]
        job.update(force=True, done=done_before, items=items)
    job.finish("failed" if failed else "done")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2:]))

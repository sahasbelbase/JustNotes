"""Download AMI Mix-Headset recordings with resume and retry, showing progress on the lab status page.

    .venv/bin/python -I lab/ami/fetch_audio.py <dest dir> <meeting id> ...

Each meeting goes to <dest>/<id>.Mix-Headset.wav (via a .part file that is resumed after a failure).
A file whose size already matches the server's Content-Length is not downloaded again.
This only downloads and checks sizes. prepare.py reads the WAV headers.
"""

from __future__ import annotations

import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

sys.path.append(str(Path(__file__).resolve().parents[2]))  # repo root, for lab.jobs (works under python -I)
from lab.jobs import Job  # noqa: E402

MIRROR = "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus"
WORKERS = 6
ATTEMPTS = 10


def url_for(mid: str) -> str:
    return f"{MIRROR}/{mid}/audio/{mid}.Mix-Headset.wav"


def remote_size(client: httpx.Client, url: str) -> int:
    r = client.head(url)
    r.raise_for_status()
    return int(r.headers["content-length"])


def main(dest: Path, ids: list) -> int:
    dest.mkdir(parents=True, exist_ok=True)
    client = httpx.Client(follow_redirects=True, timeout=httpx.Timeout(60, read=120))
    sizes = {mid: remote_size(client, url_for(mid)) for mid in ids}
    job = Job("ami-audio", "Downloading AMI meeting audio", total=sum(sizes.values()), unit="bytes")
    items = [{"name": f"{mid}.Mix-Headset.wav", "state": "waiting"} for mid in ids]
    have = {mid: 0 for mid in ids}
    lock = threading.Lock()

    def report(i: int, mid: str, got: int, state: str | None = None, force: bool = False) -> None:
        with lock:
            have[mid] = got
            if state:
                items[i]["state"] = state
            job.update(force=force, done=sum(have.values()), items=items)

    def fetch(i: int, mid: str) -> bool:
        size, final = sizes[mid], dest / f"{mid}.Mix-Headset.wav"
        part = final.with_name(final.name + ".part")
        if final.exists() and final.stat().st_size == size:
            report(i, mid, size, "already here", force=True)
            return True
        for attempt in range(1, ATTEMPTS + 1):
            got = part.stat().st_size if part.exists() else 0
            if got > size:
                part.unlink()
                got = 0
            report(i, mid, got, "downloading" if attempt == 1 else f"retry {attempt}", force=True)
            try:
                if got < size:
                    headers = {"Range": f"bytes={got}-"} if got else {}
                    with client.stream("GET", url_for(mid), headers=headers) as r:
                        r.raise_for_status()
                        if got and r.status_code != 206:
                            got = 0  # the server ignored the range: start over
                        with open(part, "ab" if got else "wb") as out:
                            for chunk in r.iter_bytes(1 << 20):
                                out.write(chunk)
                                got += len(chunk)
                                report(i, mid, got)
                if part.stat().st_size == size:
                    part.replace(final)
                    report(i, mid, size, "done, size ok", force=True)
                    return True
            except (httpx.HTTPError, OSError) as e:
                report(i, mid, got, f"error ({type(e).__name__}), retrying", force=True)
            time.sleep(min(60, 5 * attempt))
        report(i, mid, part.stat().st_size if part.exists() else 0, "failed", force=True)
        return False

    with ThreadPoolExecutor(WORKERS) as pool:
        ok = list(pool.map(lambda a: fetch(*a), enumerate(ids)))
    failed = [mid for mid, good in zip(ids, ok) if not good]
    job.finish("failed" if failed else "done", note=f"failed: {', '.join(failed)}" if failed else "")
    print("failed:", failed if failed else "none")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]).expanduser(), sys.argv[2:]))

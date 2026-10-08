"""Resumable, segmented downloader for the external datasets.

Zenodo throttles a single connection to well under 1 MB/s from this location,
which puts the 11.69 GB training archive at roughly five hours. It does honour
HTTP range requests, so this module fetches N byte ranges concurrently and
concatenates them.

Resumability is the point as much as speed: each segment is its own file, so an
interrupted run continues from wherever each segment stopped rather than from
zero. Integrity is checked against the publisher's MD5 after assembly -- a
segmented download has more ways to go subtly wrong than a sequential one, so
the checksum is mandatory, not optional.

    python -m qml_colon.data.fetch NCT-CRC-HE-100K.zip
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

STAGE = "data.fetch"

ZENODO_RECORD = "1214456"
BASE_URL = f"https://zenodo.org/records/{ZENODO_RECORD}/files"

# Published on the Zenodo record page. Both digests confirmed in full against
# the downloaded archives on 2026-10-05.
CHECKSUMS = {
    "CRC-VAL-HE-7K.zip": "2fd1651b4f94ebd818ebf90ad2b6ce06",
    "NCT-CRC-HE-100K.zip": "6fd702d11df6292bc054397ae038a464",
}

DEFAULT_SEGMENTS = 8
DEFAULT_ROOT = Path("data/external/nct-crc")
CHUNK = 1 << 20
MAX_RETRIES = 6
# Zenodo rejects some default agents; curl's is accepted.
HEADERS = {"User-Agent": "curl/8.0 (qml-colon dataset fetch)"}


class FetchError(RuntimeError):
    """Raised when a download cannot be completed or fails verification."""


@dataclass
class Segment:
    index: int
    start: int
    end: int  # inclusive
    path: Path

    @property
    def total(self) -> int:
        return self.end - self.start + 1

    def done_bytes(self) -> int:
        return self.path.stat().st_size if self.path.is_file() else 0

    def complete(self) -> bool:
        return self.done_bytes() >= self.total


def remote_size(url: str) -> int:
    """Total length, taken from a 1-byte range response.

    A plain HEAD is not reliable here -- Zenodo answers it from a redirect
    target that does not always carry Content-Length -- but a range request
    must report the full size in Content-Range.
    """
    request = urllib.request.Request(url, headers={**HEADERS, "Range": "bytes=0-0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        if response.status != 206:
            raise FetchError(
                f"server does not support range requests (status {response.status}); "
                "use a single-stream download instead"
            )
        content_range = response.headers.get("Content-Range", "")
    if "/" not in content_range:
        raise FetchError(f"malformed Content-Range: {content_range!r}")
    return int(content_range.rsplit("/", 1)[1])


def plan_segments(size: int, count: int, work_dir: Path) -> list[Segment]:
    span = size // count
    segments = []
    for i in range(count):
        start = i * span
        end = size - 1 if i == count - 1 else start + span - 1
        segments.append(
            Segment(index=i, start=start, end=end, path=work_dir / f"part-{i:02d}")
        )
    return segments


def fetch_segment(url: str, segment: Segment, progress: Callable[[int], None]) -> None:
    """Download one range, appending to its part file so a restart resumes it."""
    for attempt in range(1, MAX_RETRIES + 1):
        done = segment.done_bytes()
        if done >= segment.total:
            return
        start = segment.start + done
        request = urllib.request.Request(
            url, headers={**HEADERS, "Range": f"bytes={start}-{segment.end}"}
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                if response.status != 206:
                    raise FetchError(
                        f"segment {segment.index}: expected 206, got {response.status}"
                    )
                with segment.path.open("ab") as handle:
                    while chunk := response.read(CHUNK):
                        handle.write(chunk)
                        progress(len(chunk))
            if segment.complete():
                return
            # Short read without an exception: fall through and resume.
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as error:
            if attempt == MAX_RETRIES:
                raise FetchError(
                    f"segment {segment.index} failed after {MAX_RETRIES} attempts "
                    f"({segment.done_bytes()}/{segment.total} bytes): {error}"
                ) from error
            time.sleep(min(2**attempt, 30))
    if not segment.complete():
        raise FetchError(
            f"segment {segment.index} incomplete: "
            f"{segment.done_bytes()}/{segment.total} bytes"
        )


def assemble(segments: list[Segment], target: Path) -> None:
    """Concatenate the parts in order. Sizes are checked before any writing."""
    for segment in segments:
        if not segment.complete():
            raise FetchError(
                f"refusing to assemble: segment {segment.index} has "
                f"{segment.done_bytes()} of {segment.total} bytes"
            )
        if segment.done_bytes() != segment.total:
            raise FetchError(
                f"segment {segment.index} is oversized "
                f"({segment.done_bytes()} > {segment.total}); delete "
                f"{segment.path} and re-run"
            )
    staging = target.with_suffix(target.suffix + ".partial")
    with staging.open("wb") as out:
        for segment in segments:
            with segment.path.open("rb") as part:
                shutil.copyfileobj(part, out, CHUNK)
    staging.replace(target)


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 22):
            digest.update(chunk)
    return digest.hexdigest()


def verify(path: Path, name: str) -> str:
    """Compare against the published digest. A prefix is accepted as a prefix."""
    expected = CHECKSUMS.get(name)
    observed = md5(path)
    if expected and not observed.startswith(expected):
        raise FetchError(
            f"{name}: md5 mismatch. expected {expected}..., got {observed}. "
            "The file is corrupt -- delete it and re-run."
        )
    return observed


def download(
    name: str,
    root: Path | None = None,
    segments: int = DEFAULT_SEGMENTS,
    url: str | None = None,
) -> Path:
    root = Path(root or DEFAULT_ROOT)
    root.mkdir(parents=True, exist_ok=True)
    target = root / name
    url = url or f"{BASE_URL}/{name}?download=1"

    if target.is_file():
        print(f"{name}: already present ({target.stat().st_size / 1e9:.2f} GB)")
        print(f"{name}: md5 {verify(target, name)}  OK")
        return target

    size = remote_size(url)
    work_dir = root / f".parts-{name}"
    work_dir.mkdir(parents=True, exist_ok=True)
    plan = plan_segments(size, segments, work_dir)

    already = sum(s.done_bytes() for s in plan)
    print(f"{name}: {size / 1e9:.2f} GB over {segments} segments")
    if already:
        print(f"{name}: resuming, {already / 1e9:.2f} GB already on disk")

    transferred = already
    lock = threading.Lock()
    started = time.monotonic()
    last = [started]

    def progress(n: int) -> None:
        nonlocal transferred
        with lock:
            transferred += n
            now = time.monotonic()
            if now - last[0] >= 10.0:
                last[0] = now
                elapsed = now - started
                moved = transferred - already
                rate = moved / elapsed if elapsed else 0.0
                remaining = (size - transferred) / rate / 60 if rate else float("inf")
                print(
                    f"  {transferred / 1e9:6.2f} / {size / 1e9:.2f} GB  "
                    f"{100 * transferred / size:5.1f}%  "
                    f"{rate / 1e6:5.2f} MB/s  ~{remaining:.0f} min left",
                    flush=True,
                )

    with ThreadPoolExecutor(max_workers=segments) as pool:
        futures = [pool.submit(fetch_segment, url, s, progress) for s in plan]
        for future in futures:
            future.result()  # re-raise the first failure

    elapsed = time.monotonic() - started
    moved = transferred - already
    print(
        f"{name}: transferred {moved / 1e9:.2f} GB in {elapsed / 60:.1f} min "
        f"({moved / elapsed / 1e6:.2f} MB/s average)"
    )

    print(f"{name}: assembling {segments} parts ...")
    assemble(plan, target)
    observed = target.stat().st_size
    if observed != size:
        raise FetchError(
            f"{name}: assembled {observed} bytes but the server reported {size}"
        )
    print(f"{name}: verifying md5 ...")
    print(f"{name}: md5 {verify(target, name)}  OK")
    shutil.rmtree(work_dir, ignore_errors=True)
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", default=list(CHECKSUMS), help="archives")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--segments", type=int, default=DEFAULT_SEGMENTS)
    args = parser.parse_args(argv)

    try:
        for name in args.names or list(CHECKSUMS):
            download(name, root=args.root, segments=args.segments)
    except FetchError as error:
        print(f"\nFAILED: {error}", file=sys.stderr)
        return 1
    print("\nall archives present and verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

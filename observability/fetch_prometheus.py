"""Download one pinned release of Prometheus (with promtool) and refuse it unless its checksum is right.

    python -m observability.fetch_prometheus --dest DIR

Only the official release page of github.com/prometheus/prometheus is used. The archive must have
the SHA-256 that the same release's sha256sums.txt lists for it, and the one written below, which
was read from that file when the version was pinned (2026-12-07). If either differs, everything
that was downloaded is deleted and nothing is unpacked. Nothing is started: Prometheus itself is
meant to run inside a batch job, listening on localhost only.

The version is the newest patch of the 3.13 line, the long-term-support line at the time of
pinning (supported until 2027-07-31 according to prometheus.io/docs/introduction/release-cycle/).
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

VERSION = "3.13.6"
NAME = f"prometheus-{VERSION}.linux-amd64"
ARCHIVE = f"{NAME}.tar.gz"
SHA256 = "19b5624e7a7af7459131b8187264e2bc9a00babc5400b556c73134307985e7af"
RELEASE = f"https://github.com/prometheus/prometheus/releases/download/v{VERSION}"
RECORD = "FETCHED.txt"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def listed_sum(sums_text: str, archive: str) -> str | None:
    """The checksum that a sha256sums.txt lists for one file (None if the file is not in it)."""
    for line in sums_text.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].lstrip("*") == archive:
            return parts[0].lower()
    return None


def problems(actual: str, listed: str | None, pinned: str) -> list[str]:
    out = []
    if listed is None:
        out.append("the release's sha256sums.txt does not list the archive")
    elif actual != listed:
        out.append(f"the archive has SHA-256 {actual}, the release's sha256sums.txt lists {listed}")
    if actual != pinned:
        out.append(f"the archive has SHA-256 {actual}, this script pins {pinned}")
    return out


def unpack(archive: Path, dest: Path, name: str) -> None:
    """Unpack into dest/name. An archive with an entry outside that directory, or a link, is refused."""
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        for m in members:
            parts = Path(m.name).parts
            if not parts or parts[0] != name or ".." in parts or m.name.startswith("/") or not (m.isfile() or m.isdir()):
                raise ValueError(f"unexpected entry in the archive: {m.name!r}")
        try:
            tar.extractall(dest, members=members, filter="data")
        except TypeError:                                     # a Python older than the `filter` argument
            tar.extractall(dest, members=members)


def download(url: str, to: Path) -> None:
    if not url.startswith("https://github.com/prometheus/prometheus/releases/download/"):
        raise ValueError(f"not the official release page: {url}")
    with urllib.request.urlopen(url, timeout=120) as response, open(to, "wb") as f:
        shutil.copyfileobj(response, f)


def install(archive: Path, sums_text: str, dest: Path, *, name: str = NAME, pinned: str = SHA256) -> dict:
    """Check a downloaded archive and unpack it. On a wrong checksum the archive is deleted and
    ValueError is raised. Returns what was installed."""
    actual, size = sha256_of(archive), archive.stat().st_size
    wrong = problems(actual, listed_sum(sums_text, archive.name), pinned)
    if wrong:
        archive.unlink()
        raise ValueError("checksum mismatch, the download was deleted: " + "; ".join(wrong))
    unpack(archive, dest, name)
    record = {"version": VERSION if name == NAME else name, "file": archive.name, "bytes": size, "sha256": actual,
              "source": RELEASE if name == NAME else "test"}
    (dest / name / RECORD).write_text("".join(f"{k}: {v}\n" for k, v in record.items()))
    return record


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dest", type=Path, required=True, help="a directory of your own; the release is unpacked into DEST/" + NAME)
    args = ap.parse_args()
    target = args.dest / NAME
    if (target / RECORD).exists():
        print(f"already there: {target}\n{(target / RECORD).read_text()}", end="")
        return 0
    args.dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.dest, prefix=".fetch-") as tmp:      # removed whatever happens
        archive = Path(tmp) / ARCHIVE
        download(f"{RELEASE}/{ARCHIVE}", archive)
        download(f"{RELEASE}/sha256sums.txt", Path(tmp) / "sha256sums.txt")
        try:
            record = install(archive, (Path(tmp) / "sha256sums.txt").read_text(), args.dest)
        except ValueError as e:
            print(f"REFUSED: {e}", file=sys.stderr)
            return 1
    print(f"Prometheus {record['version']}: {record['file']}, {record['bytes']} bytes, SHA-256 {record['sha256']}\n"
          f"matches the release's sha256sums.txt and the pinned value. Unpacked to {target} (prometheus, promtool).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

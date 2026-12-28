"""One large file from the web, whole or not at all: it continues where it stopped, and its SHA-256 decides whether it is kept."""
from __future__ import annotations

import hashlib
import http.client
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

CHUNK = 4 << 20
TRIES = 6                 # attempts in a row that bring nothing new
PART = ".part"
Report = Callable[[int, int, str], None]   # bytes done, bytes in all, "check" (what is already here) or "load"


class DownloadError(Exception):
    """Why the file is not there, in one sentence for the person who asked for it."""


def _open(url: str, start: int):
    head = {"User-Agent": "aether"}
    if start:
        head["Range"] = f"bytes={start}-"
    return urllib.request.urlopen(urllib.request.Request(url, headers=head), timeout=60)


def _hash_part(part: Path, size: int, report: Report) -> tuple["hashlib._Hash", int]:
    digest, done = hashlib.sha256(), 0
    if part.is_file():
        if part.stat().st_size > size:
            part.unlink()
            return digest, 0
        with part.open("rb") as f:
            while block := f.read(CHUNK):
                digest.update(block)
                done += len(block)
                report(done, size, "check")
    return digest, done


def fetch(url: str, dest: Path, size: int, sha256: str, report: Report = lambda *_: None, wait: Callable[[float], None] = time.sleep) -> Path:
    """`url` as `dest`, `size` bytes with the digest `sha256`. An unfinished file stays beside it as `dest`.part and is continued."""
    part = dest.with_name(dest.name + PART)
    dest.parent.mkdir(parents=True, exist_ok=True)
    digest, done = _hash_part(part, size, report)
    failed = 0
    while done < size:
        before, why = done, ""
        try:
            with _open(url, done) as r:
                if done and r.status != 206:   # the server sends the whole file again
                    digest, done = hashlib.sha256(), 0
                    before = 0
                with part.open("ab" if done else "wb") as f:
                    while done < size and (block := r.read(min(CHUNK, size - done))):
                        f.write(block)
                        digest.update(block)
                        done += len(block)
                        report(done, size, "load")
        except urllib.error.HTTPError as e:
            why = f"the server answered {e.code}"
            if e.code in (401, 403, 404, 410):
                raise DownloadError(f"{dest.name} cannot be downloaded: {why}") from e
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError) as e:
            why = str(getattr(e, "reason", "") or e) or type(e).__name__
        except OSError as e:
            raise DownloadError(f"{dest.name} cannot be written: {e.strerror or e}") from e
        if done < size:
            failed = 0 if done > before else failed + 1
            if failed >= TRIES:
                raise DownloadError(f"the download stopped ({why or 'the connection was closed'}); start again to continue where it stopped")
            wait(min(30.0, 2.0 ** failed))
    if digest.hexdigest() != sha256:
        part.unlink(missing_ok=True)
        raise DownloadError(f"{dest.name} arrived damaged and was deleted: its SHA-256 is not the published one; start again to download it anew")
    os.replace(part, dest)
    return dest

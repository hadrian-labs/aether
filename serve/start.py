"""`aether start`: from a fresh installation to a running model, one question at a time.

The PC is checked with `aether doctor`, the models come from data/models.json, a chosen one is downloaded and `aether serve` runs it
with the settings listed there."""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from collections import Counter
from pathlib import Path

from . import library
from .download import DownloadError, PART, fetch
from .engine.modelfile import cache_root

ROOT = Path(__file__).resolve().parents[1]
GB = 1000 ** 3
SPARE = 2 * GB            # disk space that stays free beside a download
HUB = "https://huggingface.co"
NVIDIA = "https://developer.download.nvidia.com/compute/cuda/redist/libcublas"
CUBLAS = {   # by system: NVIDIA's archive of cuBLAS 13, the folder in it and the two files Aether loads
    ("nt", "amd64"): {"path": "windows-x86_64/libcublas-windows-x86_64-13.5.1.27-archive.zip", "bytes": 391055517,
                      "sha256": "c946e1c825e05895747a95ed4fee18030b08052c09783b9b7b19818fd2e31f58",
                      "folder": "/bin/x64/", "files": ("cublas64_13.dll", "cublasLt64_13.dll")},
    ("posix", "x86_64"): {"path": "linux-x86_64/libcublas-linux-x86_64-13.5.1.27-archive.tar.xz", "bytes": 813601980,
                          "sha256": "35a898360520d6101ffcaf36c0d04496b54d4fc2afb82f7fce44218c54513808",
                          "folder": "/lib/", "files": ("libcublas.so.13", "libcublasLt.so.13")},
}
CUBLAS_LICENSE = "https://docs.nvidia.com/cuda/eula/"


class Stop(Exception):
    """The guide ends here, with this message."""


def say(text: str = "") -> None:
    print(f"  {text}" if text else "", flush=True)


def ask(question: str, default: str, yes: bool) -> str:
    if yes:
        return default
    try:
        return input(f"  {question} ").strip() or default
    except EOFError:
        raise Stop("nobody is here to answer: name a model (aether start NAME) and add --yes") from None


def agree(question: str, yes: bool) -> bool:
    while True:
        a = ask(f"{question} [Y/n]", "y", yes).lower()
        if a in ("y", "yes", "n", "no"):
            return a[0] == "y"
        say("Please type y or n.")


def gb(n: float) -> str:
    return f"{n / GB:.1f} GB"


def progress(clock=time.monotonic):
    """One line that updates itself: how much is here, how fast, how long still."""
    t0, first, shown = clock(), None, 0.0

    def report(done: int, size: int, what: str) -> None:
        nonlocal first, shown, t0
        now = clock()
        if what == "load" and first is None:
            first, t0 = done, now
        if done < size and now - shown < 0.5:
            return
        shown = now
        line = f"{gb(done)} of {gb(size)}  {100 * done // max(size, 1):3d}%"
        if what == "check":
            line = "Checking what is already here: " + line
        elif now - t0 > 2 and done > (first or 0):
            rate = (done - (first or 0)) / (now - t0)
            left = (size - done) / rate
            line += f"  {rate / 1e6:.0f} MB/s  " + (f"about {left / 60:.0f} min left" if left >= 90 else f"{left:.0f} s left")
        print("\r  " + line.ljust(76), end="\n" if done >= size and what == "load" else "", flush=True)
    return report


def catalogue() -> list[dict]:
    return json.loads((ROOT / "data" / "models.json").read_text(encoding="utf-8"))


def examine(engine: str, folder: Path) -> dict:
    """The report of `aether doctor --json` (docs/configuration/doctor-json.md)."""
    near = folder
    while not near.is_dir() and near != near.parent:
        near = near.parent
    r = subprocess.run([engine, "doctor", "--json", "--models-dir", str(near)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    try:
        return json.loads(r.stdout)
    except ValueError:
        raise Stop("this PC could not be checked: " + (r.stderr.strip()[-400:] or "aether doctor gave no answer")) from None


def problems(report: dict) -> list[dict]:
    return [c for c in report.get("checks") or [] if c.get("status") == "fail" and c.get("id") != "port"]


def unpack(archive: Path, folder: str, files: tuple[str, ...], home: Path) -> None:
    """The members `folder` + each of `files` of a zip or tar archive, as plain files in `home`."""
    with (zipfile.ZipFile(archive) if archive.suffix == ".zip" else tarfile.open(archive)) as box:
        names = box.namelist() if isinstance(box, zipfile.ZipFile) else box.getnames()
        for name in files:
            inside = next((n for n in names if n.endswith(folder + name)), None)
            src = None if inside is None else box.open(inside) if isinstance(box, zipfile.ZipFile) else box.extractfile(inside)
            if src is None:
                raise Stop(f"NVIDIA's archive has no {name}")
            with src, (home / name).open("wb") as out:
                shutil.copyfileobj(src, out, 1 << 20)


def get_cublas(engine: str, yes: bool) -> bool:
    """NVIDIA's two cuBLAS files beside the program, from NVIDIA. False: not wanted, or not offered for this system."""
    c = CUBLAS.get((os.name, platform.machine().lower()))
    if c is None:
        return False
    archive = Path(engine).resolve().parent / c["path"].rpartition("/")[2]
    say("One NVIDIA library is missing (cuBLAS). Aether can fetch it from NVIDIA:")
    say(f"    {archive.name}, {c['bytes'] / 1e6:.0f} MB, from developer.download.nvidia.com")
    say(f"    NVIDIA's licence applies: {CUBLAS_LICENSE}")
    if not agree("Accept it and download?", yes):
        return False
    fetch(f"{NVIDIA}/{c['path']}", archive, c["bytes"], c["sha256"], progress())
    unpack(archive, c["folder"], c["files"], archive.parent)
    archive.unlink()
    return True


def check_pc(engine: str, folder: Path, yes: bool) -> dict:
    report = examine(engine, folder)
    if [c["id"] for c in problems(report)] == ["cublas"] and get_cublas(engine, yes):   # a download only where Aether can run
        report = examine(engine, folder)
    bad = problems(report)
    if bad:
        say("Aether cannot run here yet:")
        for c in bad:
            say("  - " + str(c["message"]))
        raise Stop("fix this, then run `aether start` again")
    return report


def settled(engine: str, folder: Path, models: list[dict], report: dict) -> dict:
    """The report once no more memory comes free: an Aether that ended a moment ago can hold it for some seconds. Read again only
    while a model is short of memory that this PC has."""
    def ram(r: dict, key: str) -> int:
        return (r.get("ram") or {}).get(key) or 0
    for turn in range(30):
        have, total = ram(report, "available_mib"), ram(report, "total_mib")
        if not have or not any(have < m["free_ram_gb"] * 1024 <= total for m in models):
            break
        time.sleep(1)
        report = examine(engine, folder)
        if ram(report, "available_mib") - have < 256:
            break
        if turn == 0:
            say("Memory is still coming free, one moment.")
    return report


def judge(m: dict, report: dict, here: bool) -> tuple[bool, str]:
    """Whether `m` can run on this PC as listed, and the reason when it cannot."""
    cards = [g.get("vram_mib") or 0 for g in report.get("gpus") or []]
    fitting = sum(1 for v in cards if v * 1.048576 / 1000 >= m["card_gb"])   # MiB to GB; a 16 GB card reports a little more
    if fitting < m["cards"]:
        return False, f"needs {'a card' if m['cards'] == 1 else str(m['cards']) + ' cards'} with {m['card_gb']} GB"
    ram = (report.get("ram") or {}).get("available_mib") or 0
    if m["free_ram_gb"] and ram and ram / 1024 < m["free_ram_gb"]:
        return False, f"needs {m['free_ram_gb']} GB of free memory, {ram / 1024:.0f} GB are free now"
    free = (report.get("disk") or {}).get("free_bytes")
    if not here and free is not None and free < m["bytes"] + SPARE:
        return False, f"needs {gb(m['bytes'] + SPARE)} of disk space, {gb(free)} are free"
    return True, ""


def find_local(m: dict, folders: list[Path]) -> Path | None:
    for d in folders:
        p = d / m["file"]
        if p.is_file() and p.stat().st_size == m["bytes"]:
            return p
    return None


def show_pc(report: dict) -> None:
    say("Your PC")
    cards = Counter(f"{g['name']}, {(g.get('vram_mib') or 0) / 1024:.0f} GB" for g in report.get("gpus") or [])
    for i, (card, n) in enumerate(cards.items()):
        say(f"  {'' if i else 'Card':<8}{f'{n} x ' if n > 1 else ''}{card}")
    ram, disk = report.get("ram") or {}, report.get("disk") or {}
    if ram.get("total_mib"):
        say(f"  Memory  {ram['total_mib'] / 1024:.0f} GB, {(ram.get('available_mib') or 0) / 1024:.0f} GB free")
    if disk.get("free_bytes") is not None:
        say(f"  Disk    {gb(disk['free_bytes'])} free for models")
    say()


def choose(models: list[dict], report: dict, folders: list[Path], last: str, wanted: str, yes: bool) -> tuple[dict, Path | None]:
    rows = [(m, p := find_local(m, folders), *judge(m, report, p is not None)) for m in models]
    if wanted:
        row = next((r for r in rows if wanted.lower() in (r[0]["id"].lower(), r[0]["repo"].lower())), None)
        if row is None:
            raise Stop(f"there is no model '{wanted}': " + ", ".join(m["id"] for m in models))
        if not row[2]:
            raise Stop(f"{row[0]['name']} {row[3]}")
        return row[0], row[1]
    able = [i for i, r in enumerate(rows) if r[2]]
    if not able:
        for m, _, _, why in rows:
            say(f"  - {m['name']}: {why}")
        raise Stop("none of the models fits this PC as it is now")
    best = next((i for i in able if rows[i][0]["id"] == last and rows[i][1]), None)
    if best is None:
        best = next((i for i in able if rows[i][1]), able[0])
    say("Choose a model")
    for i, (m, path, ok, why) in enumerate(rows):
        state = why if not ok else "on this PC" if path else f"{gb(m['bytes'])} download"
        speed = f", about {m['tokens_per_second']} tokens a second on an RTX 5060 Ti" if ok and m["tokens_per_second"] else ""
        say(f"  {i + 1}  {m['name']:<20} {state}")
        if ok:
            say(f"     {'':<20} {m['about']}{speed}")
    say()
    while True:
        a = ask(f"Number, or q to quit [{best + 1}]:", str(best + 1), yes)
        if a.lower() in ("q", "quit"):
            raise Stop("nothing was started")
        if a.isascii() and a.isdigit() and 1 <= int(a) <= len(rows):
            m, path, ok, why = rows[int(a) - 1]
            if ok:
                return m, path
            say(f"{m['name']} {why}.")
        else:
            say(f"Please type a number from 1 to {len(rows)}.")


def download(m: dict, folder: Path, yes: bool) -> Path:
    dest = folder / m["file"]
    part = dest.with_name(dest.name + PART)
    say()
    say(m["name"])
    say(f"  File     {m['file']}, {gb(m['bytes'])}" + (f" ({gb(part.stat().st_size)} already here)" if part.is_file() else ""))
    say(f"  From     {HUB}/{m['repo']}")
    say(f"  To       {folder}")
    say(f"  Licence  {m['license']}")
    if not agree("Download it?", yes):
        raise Stop("nothing was downloaded")
    try:
        fetch(f"{HUB}/{m['repo']}/resolve/{m['revision']}/{m['file']}", dest, m["bytes"], m["sha256"], progress())
    except KeyboardInterrupt:
        print()
        raise Stop("paused. Run `aether start` again to continue where it stopped") from None
    say("Complete, and its SHA-256 is the published one.")
    return dest


def cards_for(m: dict) -> str:
    """The `--gpu` list for `m`: the cards with the fastest links first, as the console picks them."""
    ranked = library.rank_gpus(library.detect_hardware()["gpus"])
    return ",".join(str(g["index"]) for g in ranked[:m["cards"]]) or "0"


def state_path() -> Path:
    return cache_root() / "start.json"


def read_state() -> dict:
    try:
        s = json.loads(state_path().read_text(encoding="utf-8"))
        return s if isinstance(s, dict) else {}
    except (OSError, ValueError):
        return {}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="aether start", allow_abbrev=False, description="Checks this PC, helps to choose and download a model, and starts it.")
    ap.add_argument("--engine-bin", required=True, help=argparse.SUPPRESS)
    ap.add_argument("--models-dir", help="the folder for the models (default: the one used last, else 'models' beside Aether)")
    ap.add_argument("model", nargs="?", default="", help="take this model without asking which: a name from --list, or its Hugging Face page (owner/name)")
    ap.add_argument("--list", action="store_true", help="list the models and end")
    ap.add_argument("--yes", action="store_true", help="agree to every question, licences and downloads included")
    ap.add_argument("--no-serve", action="store_true", help="end when the model is on this PC")
    a, server_args = ap.parse_known_args(argv)
    models = catalogue()
    if a.list:
        for m in models:
            print(f"{m['id']:<18}{gb(m['bytes']):>9}  {m['name']}: {m['about']}")
        return 0
    state = read_state()
    folder = Path(a.models_dir or state.get("folder") or ROOT.parent / "models").expanduser().resolve()
    try:
        print()
        say("Aether")
        say()
        report = settled(a.engine_bin, folder, models, check_pc(a.engine_bin, folder, a.yes))
        show_pc(report)
        folders = [folder] + [Path(d) for d in library.load_library_state()["folders"]]
        m, path = choose(models, report, folders, str(state.get("model") or ""), a.model, a.yes)
        if path is None:
            path = download(m, folder, a.yes)
        library.add_folder(str(path.parent))
        state_path().parent.mkdir(parents=True, exist_ok=True)
        state_path().write_text(json.dumps({"folder": str(folder), "model": m["id"]}, indent=2), encoding="utf-8")
        if a.no_serve:
            return 0
        say()
        say(f"Starting {m['name']}. The console opens in your browser; Ctrl+C here stops Aether.")
        say("Next time: aether start")
        print(flush=True)
        return subprocess.call([a.engine_bin, "serve", str(path), "--open", "--gpu", cards_for(m), *m["args"], *server_args])
    except (Stop, DownloadError) as e:
        say(str(e)[:1].upper() + str(e)[1:] + ("" if str(e).endswith((".", "?")) else "."))
        return 1
    except KeyboardInterrupt:
        print()
        return 130


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

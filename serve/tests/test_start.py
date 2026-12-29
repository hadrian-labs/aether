"""`aether start`: the download that continues and checks itself, and which models the guide offers on which PC."""
from __future__ import annotations

import hashlib
import io
import json
import tarfile
import tempfile
import threading
import unittest
import zipfile
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from serve import start
from serve.download import DownloadError, fetch

BODY = bytes(range(256)) * 40000   # 10 MB
SHA = hashlib.sha256(BODY).hexdigest()


class Files(BaseHTTPRequestHandler):
    cut, ranges, seen = 0, True, []   # `cut`: this many answers end after 3 MB

    def do_GET(self):
        start_at = int((self.headers.get("Range") or "bytes=0-").split("=")[1].split("-")[0]) if Files.ranges else 0
        Files.seen.append(start_at)
        if self.path == "/gone":
            self.send_error(404)
            return
        body = BODY[start_at:]
        self.send_response(206 if start_at else 200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if Files.cut > 0:
            Files.cut -= 1
            body = body[:3 << 20]
        self.wfile.write(body)

    def log_message(self, *_):
        pass


class Download(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), Files)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.srv.server_port}/file"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dest = Path(self.tmp.name) / "models" / "m.aether"
        self.part = self.dest.with_name("m.aether.part")
        Files.cut, Files.ranges, Files.seen = 0, True, []

    def tearDown(self):
        self.tmp.cleanup()

    def get(self, sha=SHA, url=None):
        return fetch(url or self.url, self.dest, len(BODY), sha, wait=lambda _: None)

    def test_whole(self):
        self.assertEqual(self.get().read_bytes(), BODY)
        self.assertFalse(self.part.exists())

    def test_a_broken_connection_continues(self):
        Files.cut = 2
        self.assertEqual(self.get().read_bytes(), BODY)
        self.assertEqual(Files.seen, [0, 3 << 20, 6 << 20])

    def test_an_earlier_start_continues(self):
        self.dest.parent.mkdir()
        self.part.write_bytes(BODY[:5000000])
        self.assertEqual(self.get().read_bytes(), BODY)
        self.assertEqual(Files.seen, [5000000])

    def test_a_server_without_ranges_starts_over(self):
        Files.ranges = False
        self.dest.parent.mkdir()
        self.part.write_bytes(BODY[:5000000])
        self.assertEqual(self.get().read_bytes(), BODY)

    def test_damage_is_not_kept(self):
        with self.assertRaisesRegex(DownloadError, "damaged"):
            self.get(sha="0" * 64)
        self.assertFalse(self.dest.exists() or self.part.exists())

    def test_a_damaged_start_is_found(self):
        self.dest.parent.mkdir()
        self.part.write_bytes(b"x" * 5000000)
        with self.assertRaisesRegex(DownloadError, "damaged"):
            self.get()
        self.assertFalse(self.dest.exists())

    def test_a_missing_file_says_so_once(self):
        with self.assertRaisesRegex(DownloadError, "404"):
            self.get(url=self.url.replace("/file", "/gone"))
        self.assertEqual(len(Files.seen), 1)

    def test_no_server_gives_up_and_keeps_the_part(self):
        self.dest.parent.mkdir()
        self.part.write_bytes(BODY[:100])
        with self.assertRaisesRegex(DownloadError, "start again to continue"):
            self.get(url="http://127.0.0.1:9/file")
        self.assertEqual(self.part.stat().st_size, 100)


def pc(cards=1, vram=16311, ram_gb=80, free=500):
    return {"gpus": [{"index": i, "name": "RTX", "vram_mib": vram} for i in range(cards)], "ram": {"total_mib": 98304, "available_mib": ram_gb * 1024},
            "disk": {"free_bytes": free * start.GB}, "checks": []}


class Guide(unittest.TestCase):
    def setUp(self):
        self.models = start.catalogue()
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def pick(self, report, answers=(), last="", wanted="", yes=False):
        out = io.StringIO()
        with redirect_stdout(out), mock.patch("builtins.input", side_effect=list(answers)):
            m, path = start.choose(self.models, report, [self.dir], last, wanted, yes)
        return m["id"], path, out.getvalue()

    def test_the_list_is_complete(self):
        self.assertEqual(len({m["id"] for m in self.models}), len(self.models))
        for m in self.models:
            self.assertRegex(m["sha256"], r"^[0-9a-f]{64}$")
            self.assertRegex(m["revision"], r"^[0-9a-f]{40}$")
            self.assertTrue(m["file"].endswith(".aether") and m["bytes"] > start.GB and m["license"])

    def test_enter_takes_the_first_that_fits(self):
        self.assertEqual(self.pick(pc(), [""])[0], "nemochonk")
        self.assertEqual(self.pick(pc(ram_gb=30), [""])[0], "qwen4")
        self.assertEqual(self.pick(pc(free=25), [""])[0], "muse")

    def test_one_that_does_not_fit_is_refused_with_its_reason(self):
        who, _, out = self.pick(pc(ram_gb=30), ["1", "9", "x", "3"])
        self.assertEqual(who, "muse")
        self.assertIn("needs 47 GB of free memory, 30 GB are free now", out)

    def test_no_model_fits_a_small_card(self):
        with self.assertRaisesRegex(start.Stop, "none of the models"), redirect_stdout(io.StringIO()):
            start.choose(self.models, pc(vram=8188), [self.dir], "", "", False)

    def test_what_is_here_comes_first_and_needs_no_disk(self):
        m = next(x for x in self.models if x["id"] == "inkling")
        with (self.dir / m["file"]).open("wb") as f, mock.patch.dict(m, bytes=7):
            f.write(b"1234567")
            f.flush()
            who, path, _ = self.pick(pc(free=1), [""])
        self.assertEqual((who, path), ("inkling", self.dir / m["file"]))

    def test_a_named_model_is_not_asked_about(self):
        self.assertEqual(self.pick(pc(), wanted="qwen4")[0], "qwen4")
        for m in self.models:   # the name of its Hugging Face page, as that page's button fills it in
            self.assertEqual(self.pick(pc(cards=2), wanted=m["repo"])[0], m["id"])
        self.assertEqual(self.pick(pc(), wanted="hadrianlabs/muse-glimmer-1.5-30b-aether")[0], "muse")
        with self.assertRaisesRegex(start.Stop, "no model 'x'"):
            self.pick(pc(), wanted="x")

    def test_memory_that_comes_free_is_waited_for(self):
        def after(first, *later):
            with redirect_stdout(io.StringIO()), mock.patch.object(start.time, "sleep"), mock.patch.object(start, "examine", side_effect=[pc(ram_gb=g) for g in later]) as ex:
                r = start.settled("e", self.dir, self.models, pc(ram_gb=first))
            return r["ram"]["available_mib"] // 1024, ex.call_count
        self.assertEqual(after(80), (80, 0))                 # enough: no second look
        self.assertEqual(after(10, 30, 60), (60, 2))         # until every model fits
        self.assertEqual(after(10, 30, 30), (30, 2))         # or no more comes
        self.assertEqual(after(10, 10), (10, 1))
        small = pc(ram_gb=10)
        small["ram"]["total_mib"] = 32768                    # a model this PC can never hold: no wait
        with mock.patch.object(start, "examine") as ex:
            self.assertIs(start.settled("e", self.dir, self.models, small), small)
        ex.assert_not_called()

    def test_nobody_there(self):
        with self.assertRaisesRegex(start.Stop, "nobody is here"), redirect_stdout(io.StringIO()), mock.patch("builtins.input", side_effect=EOFError):
            start.choose(self.models, pc(), [self.dir], "", "", False)

    def test_a_no_downloads_nothing(self):
        with self.assertRaisesRegex(start.Stop, "nothing was downloaded"), redirect_stdout(io.StringIO()), mock.patch("builtins.input", return_value="n"), \
                mock.patch.object(start, "fetch") as f:
            start.download(self.models[0], self.dir, False)
        f.assert_not_called()

    def test_problems_stop_the_guide_with_their_fix(self):
        report = {**pc(), "checks": [{"id": "gpu", "status": "fail", "message": "no Blackwell card"}, {"id": "port", "status": "fail", "message": "in use"}]}
        out = io.StringIO()
        with mock.patch.object(start, "examine", return_value=report), self.assertRaises(start.Stop), redirect_stdout(out):
            start.check_pc("aether", self.dir, True)
        self.assertIn("no Blackwell card", out.getvalue())
        self.assertNotIn("in use", out.getvalue())

    def test_nvidias_library_is_offered_only_where_the_rest_is_fine(self):
        lib, card = ({"id": i, "status": "fail", "message": i} for i in ("cublas", "gpu"))
        for found, offered in (([lib], 1), ([card, lib], 0), ([card], 0)):
            with mock.patch.object(start, "examine", return_value={**pc(), "checks": found}), mock.patch.object(start, "get_cublas", return_value=False) as get, \
                    self.assertRaises(start.Stop), redirect_stdout(io.StringIO()):
                start.check_pc("aether", self.dir, True)
            self.assertEqual(get.call_count, offered)

    def test_both_kinds_of_archive(self):
        z, t = self.dir / "a.zip", self.dir / "a.tar.xz"
        with zipfile.ZipFile(z, "w") as box:
            box.writestr("lib/bin/x64/one.dll", b"one")
        with tarfile.open(t, "w:xz") as box:
            real = tarfile.TarInfo("lib/lib/two.so.13.5")
            real.size = 3
            box.addfile(real, io.BytesIO(b"two"))
            link = tarfile.TarInfo("lib/lib/two.so.13")
            link.type, link.linkname = tarfile.SYMTYPE, "two.so.13.5"
            box.addfile(link)
        start.unpack(z, "/bin/x64/", ("one.dll",), self.dir)
        start.unpack(t, "/lib/", ("two.so.13",), self.dir)
        self.assertEqual(((self.dir / "one.dll").read_bytes(), (self.dir / "two.so.13").read_bytes()), (b"one", b"two"))

    def test_the_command_that_serves(self):
        m = next(x for x in self.models if x["id"] == "muse")
        calls = []
        with mock.patch.object(start, "examine", return_value=pc()), mock.patch.object(start, "find_local", return_value=self.dir / m["file"]), \
                mock.patch.object(start, "cards_for", return_value="0"), mock.patch.object(start, "state_path", return_value=self.dir / "s.json"), \
                mock.patch.object(start.library, "add_folder"), mock.patch.object(start.library, "load_library_state", return_value={"folders": []}), \
                mock.patch.object(start.subprocess, "call", side_effect=lambda c: calls.append(c) or 0), redirect_stdout(io.StringIO()):
            self.assertEqual(start.main(["--engine-bin", "aether", "muse", "--port", "8090"]), 0)
        self.assertEqual(calls[0][:6], ["aether", "serve", str(self.dir / m["file"]), "--open", "--gpu", "0"])
        self.assertEqual(calls[0][-2:], ["--port", "8090"])
        self.assertEqual(json.loads((self.dir / "s.json").read_text())["model"], "muse")


if __name__ == "__main__":
    unittest.main()

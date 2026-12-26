"""The console's model library: a server without a model, who may use it, and loading a picked file."""
from __future__ import annotations

import http.client
import json
import os
import tempfile
import unittest
from email.message import Message
from pathlib import Path
from unittest import mock

from serve import library
from serve.engine.errors import ModelBusy
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.router import Router
from serve.security import local_client
from serve.service import Service
from serve.startup import FAILED, Registry, Shared
from serve.util.text import ByteTokenizer

TEMPLATE = Path(__file__).resolve().parents[1] / "chat_template.jinja"
PACK = {"name": "Pick", "drafters": ["dflash2"], "engram_gib": 0.0}


def service(name: str, path: str | None = None) -> Service:
    tok = ByteTokenizer()
    svc = Service(MockEngine(tok, "Hello."), tok, ChatTemplate.from_file(TEMPLATE), model_name=name)
    if path:
        svc.engine.model_path = path
    return svc


class LocalClientTest(unittest.TestCase):
    """A page's plain read has no Origin, so the browser's Sec-Fetch-Site decides."""

    def case(self, want, peer=("127.0.0.1", 5000), **headers):
        m = Message()
        m["Host"] = "127.0.0.1:8080"
        for k, v in headers.items():
            m[k.replace("_", "-")] = v
        self.assertEqual(local_client(peer, m), want, (peer, headers))

    def test_this_machine_and_the_own_page(self):
        self.case(True)
        self.case(True, Sec_Fetch_Site="same-origin")
        self.case(True, Origin="http://127.0.0.1:8080", Sec_Fetch_Site="same-origin")

    def test_everyone_else(self):
        self.case(False, Sec_Fetch_Site="cross-site")
        self.case(False, Sec_Fetch_Site="same-site")
        self.case(False, Origin="https://elsewhere.example")
        self.case(False, Origin="http://127.0.0.1:9999", Sec_Fetch_Site="same-site")
        self.case(False, peer=("192.168.1.9", 5000))
        self.case(False, X_Forwarded_For="1.2.3.4")


class EngineWordsTest(unittest.TestCase):
    def test_settings_of_the_page_become_engine_options(self):
        words, own = library.options_to_engine_words(
            {"gpu": "0,1", "gpu_mode": "peer", "kv": "int8", "max_context": 32768, "drafter": "dflash2", "spec": 12,
             "vram_reserve_mib": 256, "peer_reserve_mib": 512, "vision": "dynamic"}, PACK)
        self.assertEqual(words, ["--kv", "int8", "--max-context", "32768", "--drafter", "dflash2", "--spec", "12",
                                 "--vram-reserve-mib", "256", "--peer-reserve-mib", "512"])
        self.assertEqual(own, {"gpu": "0,1", "gpu_mode": "peer", "vision": "dynamic", "alias": "Pick"})

    def test_drafts_off_and_no_drafter_in_the_file(self):
        self.assertEqual(library.options_to_engine_words({"drafter": "off", "spec": 12}, PACK)[0], ["--spec", "0"])
        words, _ = library.options_to_engine_words({"drafter": "mtp", "peer_reserve_mib": 512}, PACK)
        self.assertEqual(words, [])


class LibraryServerTest(unittest.TestCase):
    """The routes over a router that starts without a model."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve()
        self.pack = self.dir / "Pick.aether"
        self.pack.write_bytes(b"not a real pack")
        patch = mock.patch.object(library, "library_state_path", lambda: self.dir / "state" / "library.json")
        patch.start()
        self.addCleanup(patch.stop)
        library.load_library_state([str(self.dir)])
        self.registry = Registry([])
        self.registry.finish()
        self.router = Router([], shared=Shared(None), registry=self.registry)
        self.httpd = serve(self.router, port=0)
        self.port = self.httpd.server_address[1]
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def ask(self, method, path, body=None, **headers):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        self.addCleanup(c.close)
        head = {k.replace("_", "-"): v for k, v in headers.items()}
        if body is not None:
            head = {"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{self.port}", **head}
        c.request(method, path, None if body is None else json.dumps(body), head)
        r = c.getresponse()
        data = r.read()
        return r.status, json.loads(data) if "json" in (r.getheader("Content-Type") or "") else data

    def test_without_a_model_the_server_is_up(self):
        status, body = self.ask("GET", "/health")
        self.assertEqual((status, body["status"], body["model"], body["loaded"]), (200, "idle", None, False))
        self.assertEqual(self.ask("GET", "/v1/models")[1]["data"], [])
        status, body = self.ask("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 503)
        self.assertIn("Models page", body["error"]["message"])

    def test_only_this_machine_reads_the_library(self):
        with mock.patch.object(library, "scan_library", return_value={"folders": [str(self.dir)], "models": []}):
            status, body = self.ask("GET", "/api/library")
            self.assertEqual((status, body["folders"], body["active_model"]), (200, [str(self.dir)], None))
            self.assertEqual(self.ask("GET", "/api/library", Sec_Fetch_Site="cross-site")[0], 403)

    def test_loading_needs_a_file_of_an_allowed_folder(self):
        picked = []
        self.router.library_loader = lambda path, opts: picked.append((path, opts)) or {"status": "loading"}
        with tempfile.TemporaryDirectory() as other:
            outside = Path(other).resolve() / "Other.aether"
            outside.write_bytes(b"x")
            self.assertEqual(self.ask("POST", "/api/library/load", {"path": str(outside)})[0], 403)
        self.assertEqual(self.ask("POST", "/api/library/load", {"path": str(self.dir / "Gone.aether")})[0], 404)
        self.assertEqual(self.ask("POST", "/api/library/load", {"path": str(self.dir / "library.json")})[0], 403)
        self.assertEqual(self.ask("POST", "/api/library/load", {"path": str(self.pack)}, Origin="https://elsewhere.example")[0], 403)
        self.assertEqual(picked, [])
        self.assertEqual(self.ask("POST", "/api/library/load", {"path": str(self.pack), "options": {"max_context": 8192}})[0], 202)
        self.assertEqual(picked[0][0], os.path.realpath(self.pack))
        self.assertEqual(picked[0][1]["max_context"], 8192)

    def test_a_picked_model_answers_and_a_second_pick_of_it_takes_its_place(self):
        first, other, again = service("Pick", str(self.pack)), service("Other"), service("Pick", str(self.pack))
        self.router.replace_service(first)
        self.assertFalse(self.router.idle)
        status, body = self.ask("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual((status, body["model"]), (200, "Pick"))
        self.router.replace_service(other)
        self.router.replace_service(again)
        self.assertEqual([s.model for s in self.router.services], ["Pick", "Other"])
        self.assertEqual([m["id"] for m in self.ask("GET", "/v1/models")[1]["data"]], ["Pick", "Other"])
        self.assertIs(self.router.services[0], again)
        self.assertIs(self.router.front, again)

    def test_a_model_that_failed_at_the_start_answers_once_it_is_picked(self):
        reg = self.router.registry = Registry([("Pick", "Pick.aether")])
        reg.failed(0, "no such card")
        reg.finish()
        self.router.replace_service(service("Pick", str(self.pack)))
        self.assertEqual([(s.name, s.file, s.error) for s in reg.slots], [("Pick", "Pick.aether", None)])
        self.assertNotEqual(reg.slots[0].state, FAILED)
        body = {"model": "Pick", "messages": [{"role": "user", "content": "hi"}]}
        self.assertEqual(self.ask("POST", "/v1/chat/completions", body)[0], 200)

    def test_a_model_is_not_taken_from_under_an_answer(self):
        self.router.replace_service(service("Pick", str(self.pack)))
        self.router.paused = True
        with self.assertRaises(ModelBusy):
            self.router.replace_service(service("Other"))
        self.router.paused = False
        self.assertEqual([s.model for s in self.router.services], ["Pick"])

    def test_a_pause_without_a_model_ends_with_a_wake(self):
        self.router.pause()
        self.assertEqual(self.router.sleep_control(wake=True), "awake")
        self.router.replace_service(service("Pick"))
        self.assertEqual([s.model for s in self.router.services], ["Pick"])


class PathsTest(unittest.TestCase):
    @unittest.skipUnless(os.name == "nt", "Windows paths")
    def test_a_network_path_is_refused_however_its_slashes_lean(self):
        for path in ("\\\\host\\share", "//host/share", "/\\host\\share", "\\/host/share", "\\??\\C:\\x", "\\\\?\\C:\\x"):
            with self.assertRaises(ValueError, msg=path):
                library.resolved(path)

    @unittest.skipUnless(os.name == "nt", "Windows paths")
    def test_a_mapped_drive_keeps_its_letter(self):
        real = os.path.realpath

        def mapped(p, **k):
            return "\\\\nas\\share" + str(p)[2:] if str(p).upper().startswith("Q:") else real(p, **k)
        with mock.patch("os.path.realpath", mapped):
            self.assertEqual(library.resolved("Q:\\models"), "Q:\\models")
            self.assertTrue(library.path_in_allowed_folders("Q:\\models\\a.aether", ["Q:\\models"]))
            self.assertFalse(library.path_in_allowed_folders("Q:\\other\\a.aether", ["Q:\\models"]))

    @unittest.skipUnless(os.name == "nt", "PowerShell quoting")
    def test_a_folder_with_an_apostrophe_stays_one_word(self):
        self.assertEqual(library._quote_cli("Bob\u2019s 'x'"), "'Bob\u2019\u2019s ''x'''")

    def test_the_cards_are_numbered_as_the_engine_counts_them(self):
        class Card:
            def __init__(self, i):
                self.i = i

            def ok(self):
                return True

            def read(self):
                return {"mem_total": 16 << 30, "mem_used": 0}

            def name(self):
                return f"card {self.i}"

        class Lib:
            @staticmethod
            def nvmlDeviceGetCount_v2(p):
                p._obj.value = 3
                return 0
        with mock.patch.object(library, "_load_nvml", lambda: Lib), mock.patch.object(library, "_Nvml", Card), \
                mock.patch.object(library, "_card_rates", lambda nv, r: {}):
            for visible, want in (("2,0", [(0, "card 2"), (1, "card 0")]), ("GPU-abc", [])):
                with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": visible}):
                    self.assertEqual([(g["index"], g["name"]) for g in library.detect_hardware()["gpus"]], want)


if __name__ == "__main__":
    unittest.main()

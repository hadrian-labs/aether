"""The console's model library: folders of .aether files, what fits on this machine, and loading one of them."""
from __future__ import annotations

import os

from serve import library as model_library
from serve.engine import suspend
from serve.security import local_client

LIBRARY_ROUTES = {
    "/api/library/folders": "model library folders can be changed",
    "/api/library/pick-folder": "the native folder picker can be opened",
    "/api/library/load": "a model can be loaded from the library",
    "/api/library/estimate": "VRAM fit can be estimated",
}


def library_routes(router, shared):
    """The mixin over make_handler's router and shared."""
    class LibraryRoutes:
        """The Handler methods behind /api/library."""

        def _is_loopback(self) -> bool:
            """True when the request came directly from a local loopback client or this server's own localhost page."""
            return local_client(self.client_address, self.headers)

        def _library_mut_allowed(self, *, strict_loopback: bool = False) -> bool:
            if strict_loopback:
                if not self._is_loopback():
                    self._json(403, {"error": {"type": "forbidden",
                                               "message": "native folder picker is only available from this machine (localhost)"}})
                    return False
                return True
            if not self._is_loopback() and not shared.api_key:
                self._json(403, {"error": {"type": "forbidden",
                                           "message": "accessing or modifying the model library from another machine requires --api-key"}})
                return False
            return True

        def _library_snapshot(self) -> dict:
            data = model_library.scan_library(
                host=getattr(shared, "bind_host", "127.0.0.1"),
                port=getattr(shared, "bind_port", 8080),
            )
            cur = router.shown() if router.services else None
            active_path = getattr(cur.engine, "model_path", None) if cur is not None else None
            if active_path:
                try:
                    active_path = os.path.realpath(active_path)
                except OSError:
                    pass
            return {
                **data,
                "is_loopback": self._is_loopback(),
                "active_model": cur.model if cur is not None else None,
                "active_path": active_path,
                "active_loaded": cur.loaded() if cur is not None else False,
                "active_loading": bool(cur.loading) if cur is not None else False,
                "active_asleep": bool(getattr(cur.engine, "asleep", False)) if cur is not None else False,
                **suspend.facts(),
                "engine_available": bool(getattr(shared, "engine_bin", None) or getattr(shared, "mock_engine", False)),
                "mock_engine": bool(getattr(shared, "mock_engine", False)),
            }

        def _library_post(self, path: str, req: dict) -> None:
            """POST to one of LIBRARY_ROUTES; a ValueError is the caller's 400."""
            if path == "/api/library/folders":
                if not self._library_mut_allowed():
                    return
                action = str(req.get("action") or "").strip().lower()
                folder = req.get("path")
                if action == "add":
                    model_library.add_folder(folder, include_resolved_in_error=self._is_loopback())
                elif action == "remove":
                    target = model_library._norm_dir(folder)
                    tkey = model_library._path_key(target)
                    model_library.remove_folder(folder)
                    shared.library_dirs = [d for d in getattr(shared, "library_dirs", [])
                                           if model_library._path_key(d) != tkey]
                    shared.initial_model_dirs = [d for d in getattr(shared, "initial_model_dirs", [])
                                                 if model_library._path_key(d) != tkey]
                else:
                    raise ValueError("action: expected 'add' or 'remove'")
                self._json(200, self._library_snapshot())
                return
            if path == "/api/library/pick-folder":
                if not self._library_mut_allowed(strict_loopback=True):
                    return
                try:
                    chosen = model_library.pick_folder_native()
                except RuntimeError as e:
                    if str(e) == "picker_open":
                        self._json(409, {"error": {"type": "conflict",
                                                   "message": "folder picker dialog is already open (check your desktop taskbar)"}})
                        return
                    self._json(501, {"error": {"type": "unsupported",
                                               "message": f"native folder picker unavailable ({e}); paste a folder path instead"}})
                    return
                except Exception as e:
                    self._json(501, {"error": {"type": "unsupported",
                                               "message": f"native folder picker unavailable ({e}); paste a folder path instead"}})
                    return
                if chosen:
                    model_library.add_folder(chosen)
                self._json(200, {"cancelled": chosen is None, "folder": chosen, "library": self._library_snapshot()})
                return
            if path == "/api/library/estimate":
                if not self._library_mut_allowed():
                    return
                raw_path = req.get("path")
                if not isinstance(raw_path, str) or not raw_path.strip():
                    raise ValueError("path: required")
                state = model_library.load_library_state()
                allowed = list(dict.fromkeys(state.get("folders", [])))
                if not raw_path.lower().endswith(".aether") or not model_library.path_in_allowed_folders(raw_path, allowed):
                    self._json(403, {"error": {"type": "forbidden", "message": "model path must be a .aether file inside an allowed library folder"}})
                    return
                real_path = model_library.resolved(raw_path)
                if not real_path.lower().endswith(".aether"):
                    self._json(403, {"error": {"type": "forbidden", "message": "resolved model path must end with .aether"}})
                    return
                if not os.path.isfile(real_path):
                    self._json(404, {"error": {"message": "model file not found"}})
                    return
                opts = model_library.validate_load_options(req.get("options"))
                pack = model_library.inspect_pack(real_path)
                hw = model_library.detect_hardware()
                fit = model_library.estimate_fit(
                    pack, hw, opts,
                    host=getattr(shared, "bind_host", "127.0.0.1"),
                    port=getattr(shared, "bind_port", 8080),
                )
                self._json(200, {"fit": fit})
                return
            if path == "/api/library/load":
                if not self._library_mut_allowed():
                    return
                if router.library_loader is None:
                    self._json(501, {"error": {"message": "dynamic library loading is not enabled on this server"}})
                    return
                raw_path = req.get("path")
                if not isinstance(raw_path, str) or not raw_path.strip():
                    raise ValueError("path: required")
                state = model_library.load_library_state()
                allowed = list(dict.fromkeys(state.get("folders", [])))
                if not raw_path.lower().endswith(".aether") or not model_library.path_in_allowed_folders(raw_path, allowed):
                    self._json(403, {"error": {"type": "forbidden", "message": "model path must be a .aether file inside an allowed library folder"}})
                    return
                real_path = model_library.resolved(raw_path)
                if not real_path.lower().endswith(".aether"):
                    self._json(403, {"error": {"type": "forbidden", "message": "resolved model path must end with .aether"}})
                    return
                if not os.path.isfile(real_path):
                    self._json(404, {"error": {"message": "model file not found"}})
                    return
                opts = model_library.validate_load_options(req.get("options"))
                res = router.library_loader(real_path, opts)
                self._json(202, res)
                return

    return LibraryRoutes

"""Launcher tests use temporary files and mock the Docker engine."""

import contextlib
import hashlib
from http.client import RemoteDisconnected
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

from scripts import run_local_demo as demo


class LocalDemoTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.nyc = self.root / "nyc"
        self.nasa = self.root / "nasa"
        self.olist = self.root / "olist"
        for path in (self.nyc, self.nasa, self.olist):
            path.mkdir()
        metadata = b'{"synthetic":true}'
        self.pin = hashlib.sha256(metadata).hexdigest()
        for model in (self.nyc, self.nasa):
            (model / "metadata.json").write_bytes(metadata)
            (model / "model.joblib").write_bytes(b"not a model")
        for name in demo.OLIST_FILES:
            (self.olist / name).touch()
        self.archive = self.root / "archive.zip"
        self.archive.touch()
        for name in (*demo.NASA_SOURCES, "portfolio_olist_api.py"):
            (self.root / name).touch()
        vite = self.root / "frontend/node_modules/vite/bin/vite.js"
        vite.parent.mkdir(parents=True)
        vite.touch()
        self.config = demo.Config(
            self.root, self.olist, Path(os.path.abspath(sys.executable)), self.nyc, self.pin,
            self.archive, self.nasa, self.pin,
        )
        self.images = {"nyc": "sha256:" + "a" * 64, "nasa": "sha256:" + "b" * 64}

    def session(self):
        return demo.Session(self.config, "docker", "node", self.images)

    def test_env_overrides_and_defaults(self):
        env = {
            "OLIST_DATA_DIR": str(self.olist), "OLIST_PYTHON": sys.executable,
            "NYC311_MODEL_DIR": str(self.nyc), "NYC311_METADATA_SHA256": self.pin,
            "NASA_ARCHIVE": str(self.archive), "NASA_MODEL_DIR": str(self.nasa),
            "NASA_METADATA_SHA256": self.pin,
        }
        self.assertEqual(demo.Config.from_env(self.root, env), self.config)
        self.assertEqual(demo.Config.from_env(self.root, {}).nyc_pin, "")

    def test_independent_pin_required(self):
        demo.check_bundle(self.nyc, self.pin.upper(), "PIN")
        for bad in ("", "not-a-hash", "0" * 64):
            with self.subTest(bad=bad), self.assertRaises(demo.DemoError):
                demo.check_bundle(self.nyc, bad, "PIN")
        (self.nyc / "metadata.json").write_bytes(b"changed")
        with self.assertRaisesRegex(demo.DemoError, "does not match"):
            demo.check_bundle(self.nyc, self.pin, "PIN")

    def test_missing_file_blocks_preflight_before_docker(self):
        (self.olist / demo.OLIST_FILES[0]).unlink()
        with patch.object(demo, "command") as command:
            with self.assertRaisesRegex(demo.DemoError, "Missing required"):
                demo.preflight(self.config)
            command.assert_not_called()

    def test_occupied_port_not_taken_over(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            sock.listen()
            port = sock.getsockname()[1]
            with patch.object(demo, "PORTS", {"occupied": port}):
                with self.assertRaisesRegex(demo.DemoError, "occupied"):
                    demo.ensure_ports_free()
            self.assertEqual(sock.getsockname()[1], port)

    def test_preflight_only_inspects_and_imports(self):
        def command(args, **kwargs):
            if args[1] == "info":
                value = "linux"
            elif args[1:3] == ["image", "inspect"]:
                value = self.images["nyc" if args[-1] == demo.IMAGES["nyc"] else "nasa"]
            elif args[-1] == "--version":
                value = "v24.0.0"
            else:
                self.assertEqual(args[1:3], ["-B", "-c"])
                value = ""
            return subprocess.CompletedProcess(args, 0, value, "")
        with patch.object(demo, "command", side_effect=command), \
                patch.object(demo, "ensure_ports_free"), \
                patch.object(demo.shutil, "which", side_effect=lambda name: name):
            self.assertEqual(demo.preflight(self.config), ("docker", "node", self.images))
        self.assertFalse((self.root / "local_data").exists())

    def test_mounts_only_required_files_and_loopback(self):
        for study in self.images:
            args = demo.docker_args(self.config, study, self.images[study])
            self.assertIn(f"127.0.0.1:{demo.PORTS[study]}:8000", args)
            self.assertEqual(args[-1], self.images[study])
            mounts = [args[i + 1] for i, arg in enumerate(args) if arg == "--mount"]
            self.assertTrue(all(m.endswith(",readonly") for m in mounts))
            self.assertNotIn(f"type=bind,source={self.root},target=/app,readonly", mounts)
            self.assertNotIn(str(self.olist), " ".join(args))
        with self.assertRaises(demo.DemoError):
            demo.mount(Path("bad,path"), "/app")

    def test_start_order_and_proxy_checks(self):
        session = self.session()
        events = []
        with patch.object(session, "start_container", side_effect=lambda name: events.append(name)), \
                patch.object(session, "start_process", side_effect=lambda name, *a: events.append(name)), \
                patch.object(demo, "await_http", side_effect=lambda url, *a: events.append(url)), \
                contextlib.redirect_stdout(io.StringIO()):
            session.start(15)
        self.assertEqual(events[:3], ["nyc", "nasa", "olist"])
        self.assertLess(events.index("http://127.0.0.1:18082/ready"), events.index("frontend"))
        self.assertEqual(events[-3:], [f"http://127.0.0.1:5173/api/{s}/ready" for s in ("nyc", "nasa", "olist")])
        self.assertTrue(session.logs.is_dir())

    def test_failed_start_never_starts_frontend(self):
        session = self.session()
        with patch.object(session, "start_container"), \
                patch.object(session, "start_process") as start, \
                patch.object(demo, "await_http", side_effect=demo.DemoError("not ready")), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(demo.DemoError, "not ready"):
                session.start(15)
        self.assertEqual([c.args[0] for c in start.call_args_list], ["olist"])

    def test_failed_container_run_registered_for_cleanup(self):
        session = self.session()
        with patch.object(demo, "command", side_effect=demo.DemoError("run failed")):
            with self.assertRaises(demo.DemoError):
                session.start_container("nyc")
        self.assertIn(session.id, session.containers["nyc"])

    def test_only_owned_container_id_removed(self):
        session = self.session()
        session.logs.mkdir(parents=True)
        session.containers = {"nyc": "owned-name"}
        record = {"Id": "abc", "Config": {"Labels": {demo.LABEL: session.id}},
                  "State": {"Running": True}}

        def command(args, **kwargs):
            if args[1:3] == ["container", "inspect"]:
                return subprocess.CompletedProcess(args, 0, json.dumps([record]), "")
            return subprocess.CompletedProcess(args, 0, "log", "")
        with patch.object(demo, "command", side_effect=command) as run:
            self.assertTrue(session.cleanup())
        self.assertIn(["docker", "container", "rm", "--force", "abc"], [c.args[0] for c in run.call_args_list])

    def test_foreign_container_never_removed(self):
        session = self.session()
        session.logs.mkdir(parents=True)
        session.containers = {"nyc": "foreign-name"}
        record = {"Id": "other", "Config": {"Labels": {demo.LABEL: "another-session"}},
                  "State": {"Running": True}}
        response = subprocess.CompletedProcess([], 0, json.dumps([record]), "")
        with patch.object(demo, "command", return_value=response) as run, \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertFalse(session.cleanup())
        self.assertTrue(all(c.args[0][1:3] == ["container", "inspect"] for c in run.call_args_list))

    def test_main_cleans_partial_start_and_dry_run(self):
        with patch.object(demo, "preflight", return_value=("docker", "node", self.images)), \
                patch.object(demo, "Session") as session, \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(demo.main(["--check"]), 0)
            session.assert_not_called()
            session.return_value.start.side_effect = demo.DemoError("failed")
            self.assertEqual(demo.main([]), 1)
            session.return_value.cleanup.assert_called_once()

    def test_readiness_503_is_not_retried(self):
        reason = HTTPError("http://127.0.0.1:1/ready", 503, "unavailable", {}, None)
        with patch.object(demo.HTTP, "open", side_effect=reason) as opener:
            with self.assertRaisesRegex(demo.DemoError, "HTTP 503"):
                demo.await_http(reason.url, demo.ready, lambda: None, 10)
            opener.assert_called_once()

    def test_readiness_timeout_is_not_retried(self):
        with patch.object(demo.HTTP, "open", side_effect=TimeoutError) as opener:
            with self.assertRaisesRegex(demo.DemoError, "timed out"):
                demo.await_http("http://127.0.0.1:1/ready", demo.ready, lambda: None, 10)
            opener.assert_called_once()

    def test_startup_disconnect_and_refusal_retry_until_ready(self):
        for error in (RemoteDisconnected("Remote end closed connection without response"),
                      ConnectionResetError("reset"), URLError(ConnectionRefusedError("refused")),
                      URLError(ConnectionAbortedError("aborted"))):
            with self.subTest(error=error), patch.object(demo.HTTP, "open") as opener, \
                    patch.object(demo.time, "sleep"):
                response = opener.return_value
                response.__enter__.return_value.status = 200
                response.__enter__.return_value.read.return_value = b'{"status":"ready"}'
                opener.side_effect = [error, response]
                demo.await_http("http://127.0.0.1:1/ready", demo.ready, lambda: None, 10)
                self.assertEqual(opener.call_count, 2)

    def test_disconnects_still_respect_deadline(self):
        with patch.object(demo.HTTP, "open", side_effect=RemoteDisconnected("closed")), \
                patch.object(demo.time, "sleep"), \
                patch.object(demo.time, "monotonic", side_effect=[0, 0, 0, 2]):
            with self.assertRaisesRegex(demo.DemoError, "timed out.*last startup error"):
                demo.await_http("http://127.0.0.1:1/ready", demo.ready, lambda: None, 1)

    def test_process_exit_stops_startup_retries(self):
        with patch.object(demo.HTTP, "open", side_effect=RemoteDisconnected("closed")) as opener, \
                patch.object(demo.time, "sleep"):
            alive = Mock(side_effect=[None, demo.DemoError("container exited")])
            with self.assertRaisesRegex(demo.DemoError, "container exited"):
                demo.await_http("http://127.0.0.1:1/ready", demo.ready, alive, 10)
            opener.assert_called_once()

    def test_disconnect_after_headers_not_retried(self):
        with patch.object(demo.HTTP, "open") as opener:
            response = opener.return_value.__enter__.return_value
            response.status = 200
            response.read.side_effect = ConnectionResetError("truncated")
            with self.assertRaisesRegex(demo.DemoError, "interrupted readiness response"):
                demo.await_http("http://127.0.0.1:1/ready", demo.ready, lambda: None, 10)
            opener.assert_called_once()

    def test_ready_rejects_invalid_response(self):
        with patch.object(demo.HTTP, "open") as opener:
            response = opener.return_value.__enter__.return_value
            response.status = 200
            response.read.return_value = b'{"status":"not_ready"}'
            with self.assertRaisesRegex(demo.DemoError, "Unexpected"):
                demo.await_http("http://127.0.0.1:1/ready", demo.ready, lambda: None, 1)

    def test_real_http_readiness_after_early_disconnect(self):
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from threading import Thread

        class Handler(BaseHTTPRequestHandler):
            requests = 0

            def do_GET(self):
                type(self).requests += 1
                if self.requests == 1:
                    self.close_connection = True
                    return
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"status":"ready"}')

            def log_message(self, *args):
                pass

        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            worker = Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                demo.await_http(f"http://127.0.0.1:{server.server_port}/ready",
                                demo.ready, lambda: None, 5)
                self.assertEqual(Handler.requests, 2)
            finally:
                server.shutdown()
                worker.join(timeout=5)

    def test_real_owned_native_process_stops(self):
        session = self.session()
        session.logs.mkdir(parents=True)
        session.start_process("child", [sys.executable, "-c", "import time; time.sleep(90)"],
                              self.root, os.environ.copy())
        self.addCleanup(lambda: demo.stop_process(session.processes["child"])
                        if session.processes["child"].poll() is None else None)
        self.assertTrue(session.cleanup())
        self.assertIsNotNone(session.processes["child"].poll())


if __name__ == "__main__":
    unittest.main()

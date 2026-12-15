"""Run the local research interface without changing any training environment."""

import argparse
from contextlib import suppress
from dataclasses import dataclass
import hashlib
from http.client import HTTPException, RemoteDisconnected
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import build_opener, ProxyHandler
import uuid

ROOT = Path(__file__).resolve().parents[1]
PORTS = {"nyc": 18081, "olist": 18082, "nasa": 18083, "frontend": 5173}
NASA_SOURCES = (
    "nasa_cmapss.py", "nasa_features.py", "nasa_benchmark.py",
    "nasa_model.py", "portfolio_nasa.py", "portfolio_nasa_api.py",
)
OLIST_FILES = (
    "olist_customers_dataset.csv", "olist_orders_dataset.csv",
    "olist_order_items_dataset.csv",
)
LABEL = "applied-ml.local-demo.session"
IMAGES = {"nyc": "nyc311-development-api:local", "nasa": "nasa-rul-lookup:local"}
HTTP = build_opener(ProxyHandler({}))


class DemoError(RuntimeError):
    pass


@dataclass(frozen=True)
class Config:
    root: Path
    olist_data: Path
    olist_python: Path
    nyc_model: Path
    nyc_pin: str
    nasa_archive: Path
    nasa_model: Path
    nasa_pin: str

    @classmethod
    def from_env(cls, root=ROOT, env=None):
        env = os.environ if env is None else env
        root = root.resolve()
        sibling = root.parent
        main_data = sibling / "applied_ml_starter" / "local_data"
        venv = sibling / "test-client-compatibility" / ".venv-experiments"
        python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

        def path(key, default):
            return Path(env.get(key, default)).expanduser().resolve()

        return cls(
            root, path("OLIST_DATA_DIR", main_data / "olist_raw"),
            Path(os.path.abspath(Path(env.get("OLIST_PYTHON", python)).expanduser())),
            path("NYC311_MODEL_DIR", main_data / "nyc311_dev_model_v1"),
            env.get("NYC311_METADATA_SHA256", ""),
            path("NASA_ARCHIVE", Path.home() / "Downloads" / "CMAPSSData.zip"),
            path("NASA_MODEL_DIR", sibling / "nasa-remaining-life" / "local_data/nasa_models/v1"),
            env.get("NASA_METADATA_SHA256", ""),
        )


def require_file(path):
    if not path.is_file():
        raise DemoError(f"Missing required file: {path}")


def check_bundle(directory, pin, name):
    if not re.fullmatch(r"[0-9a-fA-F]{64}", pin):
        raise DemoError(f"Set {name} to the independently retained metadata SHA-256.")
    metadata = directory / "metadata.json"
    require_file(metadata)
    require_file(directory / "model.joblib")
    if hashlib.sha256(metadata.read_bytes()).hexdigest() != pin.lower():
        raise DemoError(f"{name} does not match the selected metadata file.")


def mount(source, target):
    # Docker parses --mount as a CSV record. Reject ambiguous path syntax.
    if any(c in str(source) for c in (",", '"', "\n", "\r")):
        raise DemoError("Docker mount paths must not contain commas, quotes or newlines.")
    return ["--mount", f"type=bind,source={source},target={target},readonly"]


def ensure_ports_free():
    for name, port in PORTS.items():
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            # On Windows, request exclusive binding instead of reusing an existing listener.
            if os.name == "nt":
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            try:
                sock.bind(("127.0.0.1", port))
            except OSError as exc:
                raise DemoError(f"{name} port {port} is occupied. Stop the previous service yourself.") from exc


def command(args, *, timeout=30, check=True, cwd=None):
    try:
        result = subprocess.run(
            [str(a) for a in args], cwd=cwd, capture_output=True,
            text=True, encoding="utf-8", errors="replace", timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise DemoError(f"Could not run {Path(str(args[0])).name}: {exc}") from exc
    if check and result.returncode:
        detail = (result.stderr or result.stdout).strip()
        raise DemoError(f"{Path(str(args[0])).name} failed: {detail[-1200:]}")
    return result


def preflight(config):
    for name in OLIST_FILES:
        require_file(config.olist_data / name)
    require_file(config.olist_python)
    require_file(config.nasa_archive)
    check_bundle(config.nyc_model, config.nyc_pin, "NYC311_METADATA_SHA256")
    check_bundle(config.nasa_model, config.nasa_pin, "NASA_METADATA_SHA256")
    for name in NASA_SOURCES:
        require_file(config.root / name)
    require_file(config.root / "portfolio_olist_api.py")
    require_file(config.root / "frontend/node_modules/vite/bin/vite.js")
    for source in (config.nyc_model, config.nasa_model, config.nasa_archive,
                   *(config.root / name for name in NASA_SOURCES)):
        mount(source, "/check")
    ensure_ports_free()
    docker, node = shutil.which("docker"), shutil.which("node")
    if not docker or not node:
        raise DemoError("Docker and Node.js must be available on PATH.")
    if command([docker, "info", "--format", "{{.OSType}}"]).stdout.strip() != "linux":
        raise DemoError("Docker must be running in Linux container mode.")
    # Resolve tags once so the launch uses the same inspected image IDs.
    images = {}
    for study, tag in IMAGES.items():
        result = command([docker, "image", "inspect", "--format", "{{.Id}}", tag])
        image = result.stdout.strip()
        if not re.fullmatch(r"sha256:[a-f0-9]{64}", image):
            raise DemoError(f"Unexpected image ID for {tag}")
        images[study] = image
    command([config.olist_python, "-B", "-c", "import fastapi, uvicorn, numpy, sklearn, threadpoolctl"])
    version = command([node, "--version"]).stdout.strip()
    match = re.fullmatch(r"v(\d+)\.(\d+)\.(\d+)", version)
    if not match or (int(match[1]), int(match[2])) < (22, 12):
        raise DemoError("Install Node.js 22.12 or later (Node 24 is used in CI).")
    return docker, node, images


def docker_args(config, study, image):
    args = ["--platform", "linux/amd64", "--pull", "never",
            "--publish", f"127.0.0.1:{PORTS[study]}:8000",
            "--env", "PYTHONDONTWRITEBYTECODE=1"]
    if study == "nyc":
        args += mount(config.nyc_model, "/models/nyc311_dev_model_v1")
        args += ["--env", "NYC311_MODEL_DIR=/models/nyc311_dev_model_v1",
                 "--env", "NYC311_METADATA_SHA256=" + config.nyc_pin.lower()]
    elif study == "nasa":
        # Mount only the sources required by the service, not the repository or
        # the other local datasets, databases, credentials and experiment output.
        for name in NASA_SOURCES:
            args += mount(config.root / name, "/app/" + name)
        args += mount(config.nasa_archive, "/data/CMAPSSData.zip")
        args += mount(config.nasa_model, "/models/v1")
        args += ["--env", "NASA_ARCHIVE=/data/CMAPSSData.zip",
                 "--env", "NASA_MODEL_DIR=/models/v1",
                 "--env", "NASA_METADATA_SHA256=" + config.nasa_pin.lower()]
    else:
        raise DemoError("Unknown container service.")
    return args + [image]


def await_http(url, validate, alive, timeout):
    deadline = time.monotonic() + timeout
    last_error = None
    transient = (ConnectionRefusedError, ConnectionResetError,
                 ConnectionAbortedError, BrokenPipeError, RemoteDisconnected)
    while True:
        alive()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            detail = f" (last startup error: {last_error})" if last_error else ""
            raise DemoError(f"Readiness timed out: {url}{detail}")
        try:
            # Docker Desktop can accept a connection before the service inside
            # the container is listening, then close or reset it without HTTP.
            response = HTTP.open(url, timeout=remaining)
        except HTTPError as exc:
            # An HTTP response from an API is not a startup transport failure.
            raise DemoError(f"{url} returned HTTP {exc.code}. See the service logs.") from exc
        except URLError as exc:
            if not isinstance(exc.reason, transient):
                raise DemoError(f"Readiness request failed: {url}: {exc.reason}") from exc
            last_error = str(exc.reason)
        except transient as exc:
            last_error = str(exc)
        except (TimeoutError, socket.timeout) as exc:
            raise DemoError(f"Readiness timed out: {url}") from exc
        except (OSError, HTTPException) as exc:
            raise DemoError(f"Readiness request failed: {url}: {exc}") from exc
        else:
            # Once HTTP headers arrive, a truncated body, invalid response or
            # failed validation must not cause an expensive repeated load.
            try:
                with response as reply:
                    body = reply.read(2_000_000)
                    valid = reply.status == 200 and validate(body)
            except (OSError, HTTPException, ValueError, TypeError) as exc:
                raise DemoError(f"Invalid or interrupted readiness response: {url}: {exc}") from exc
            alive()
            if not valid:
                raise DemoError(f"Unexpected readiness response: {url}")
            return
        time.sleep(min(0.25, max(0, deadline - time.monotonic())))


def ready(body):
    value = json.loads(body)
    return isinstance(value, dict) and value.get("status") == "ready"


def options(body):
    value = json.loads(body)
    return isinstance(value, dict) and all(
        isinstance(value.get(key), list) and bool(value[key])
        for key in ("complaint_type", "borough", "channel")
    )


def catalog(body):
    value = json.loads(body)
    return isinstance(value, dict) and set(value.get("subsets", {})) == {
        "FD001", "FD002", "FD003", "FD004"
    }


class Session:
    def __init__(self, config, docker, node, images):
        self.config = config
        self.docker = docker
        self.node = node
        self.images = images
        self.id = uuid.uuid4().hex
        self.logs = config.root / "local_data" / "demo_runs" / self.id
        self.processes = {}
        self.containers = {}

    def start_process(self, name, args, cwd, env):
        flags = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
                 if os.name == "nt" else {"start_new_session": True})
        with (self.logs / f"{name}.log").open("wb") as log:
            self.processes[name] = subprocess.Popen(
                [str(a) for a in args], cwd=cwd, env=env,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                **flags,
            )

    def start_container(self, study):
        name = f"applied-ml-demo-{study}-{self.id}"
        # Register before Docker is called, including the interrupted-start case.
        self.containers[study] = name
        command([self.docker, "run", "--detach", "--name", name,
                 "--label", f"{LABEL}={self.id}",
                 *docker_args(self.config, study, self.images[study])], timeout=60)

    def inspect(self, name):
        result = command([self.docker, "container", "inspect", name], check=False)
        if result.returncode:
            if "no such" in result.stderr.lower():
                return None
            raise DemoError(f"Could not inspect container {name}: {result.stderr.strip()}")
        data = json.loads(result.stdout)[0]
        if (data["Config"].get("Labels") or {}).get(LABEL) != self.id:
            raise DemoError(f"Container ownership mismatch: {name}")
        return data

    def alive(self):
        for name, process in self.processes.items():
            if process.poll() is not None:
                raise DemoError(f"{name} exited with code {process.returncode}.")
        for study, name in self.containers.items():
            data = self.inspect(name)
            if data is None or not data["State"]["Running"]:
                raise DemoError(f"{study} container exited or is missing.")

    def start(self, timeout):
        self.logs.mkdir(parents=True, exist_ok=False)
        print(f"Service logs: {self.logs}", flush=True)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
        self.start_container("nyc")
        self.start_container("nasa")
        self.start_process("olist", [
            self.config.olist_python, "-B", "-m", "uvicorn", "portfolio_olist_api:app",
            "--host", "127.0.0.1", "--port", str(PORTS["olist"]),
        ], self.config.root, dict(env, OLIST_DATA_DIR=str(self.config.olist_data)))
        for study in ("nyc", "nasa", "olist"):
            print(f"{study}: waiting for readiness", flush=True)
            base = f"http://127.0.0.1:{PORTS[study]}"
            await_http(base + "/ready", ready, self.alive, timeout)
            if study == "nyc":
                await_http(base + "/options", options, self.alive, timeout)
            if study == "nasa":
                await_http(base + "/catalog", catalog, self.alive, timeout)
            print(f"{study}: READY", flush=True)
        frontend = self.config.root / "frontend"
        self.start_process("frontend", [
            self.node, frontend / "node_modules/vite/bin/vite.js",
            "--host", "127.0.0.1", "--strictPort",
        ], frontend, env)
        address = f"http://127.0.0.1:{PORTS['frontend']}"
        print("frontend: waiting for readiness", flush=True)
        await_http(address, lambda body: b"<html" in body.lower(), self.alive, timeout)
        for study in ("nyc", "nasa", "olist"):
            await_http(f"{address}/api/{study}/ready", ready, self.alive, timeout)
        print(f"LOCAL_DEMO_READY | {address} | Press Ctrl+C to stop.", flush=True)

    def cleanup(self):
        errors = []
        for name, process in reversed(list(self.processes.items())):
            try:
                stop_process(process)
            except (OSError, subprocess.TimeoutExpired) as exc:
                errors.append(f"{name}: {exc}")
        for study, name in reversed(list(self.containers.items())):
            try:
                if self.inspect(name) is None:
                    continue
                result = command([self.docker, "logs", name], check=False)
                (self.logs / f"{study}.log").write_text(
                    result.stdout + result.stderr, encoding="utf-8")
            except (DemoError, OSError, ValueError, KeyError, IndexError) as exc:
                errors.append(f"{study} logs/inspection: {exc}")
            try:
                # Recheck ownership immediately before removing anything.
                data = self.inspect(name)
                if data is not None:
                    command([self.docker, "container", "rm", "--force", data["Id"]])
            except (DemoError, OSError, ValueError, KeyError, IndexError) as exc:
                errors.append(f"{study} cleanup: {exc}")
        if errors:
            print("Cleanup incomplete: " + "; ".join(errors), file=sys.stderr)
        return not errors


def stop_process(process):
    if os.name == "nt":
        if process.poll() is None:
            with suppress(OSError):
                process.send_signal(signal.CTRL_BREAK_EVENT)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(timeout=5)
    elif process.poll() is None:
        # The child is the leader of its own process group.
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check prerequisites without starting services.")
    parser.add_argument("--timeout", type=float, default=180, help="Seconds allowed for each readiness request.")
    args = parser.parse_args(argv)
    if not 1 <= args.timeout <= 900:
        parser.error("--timeout must be between 1 and 900 seconds")
    session = None
    result = 0
    try:
        config = Config.from_env()
        docker, node, images = preflight(config)
        print("LOCAL_DEMO_PREFLIGHT_PASS", flush=True)
        if args.check:
            return 0
        session = Session(config, docker, node, images)
        session.start(args.timeout)
        while True:
            time.sleep(5)
            session.alive()
    except KeyboardInterrupt:
        print("\nStopping local demo.", flush=True)
    except (DemoError, OSError, ValueError, KeyError, IndexError) as exc:
        print(f"LOCAL_DEMO_FAILED: {exc}", file=sys.stderr)
        result = 1
    finally:
        if session and not session.cleanup():
            result = 1
    if session and not result:
        print("LOCAL_DEMO_STOPPED", flush=True)
    return result


if __name__ == "__main__":
    raise SystemExit(main())

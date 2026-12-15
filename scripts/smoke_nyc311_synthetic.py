"""Exercise the local NYC API with a disposable, entirely synthetic classifier."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4

ROOT = Path(__file__).resolve().parent.parent
FIELDS = ("complaint_type", "borough", "channel", "hour", "weekday", "month")
VALID = {"created_date": "2026-12-14T12:30", "complaint_type": "Synthetic A",
         "borough": "Synthetic B", "channel": "Synthetic C"}
UNKNOWN = {"created_date": "2026-12-14T12:30"}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fixture(destination):
    """Run in the same runtime as the API, using only invented records."""
    import joblib
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder

    destination = Path(destination)
    destination.mkdir(exist_ok=False)
    rows, y = [], []
    for i in range(40):
        positive = i % 2
        rows.append(["Synthetic A" if positive else "Synthetic D",
                     "Synthetic B", "Synthetic C", "12", "0", "12"])
        y.append(positive)
    model = make_pipeline(OneHotEncoder(handle_unknown="ignore"),
                          LogisticRegression(max_iter=500, random_state=42))
    model.fit(np.array(rows, dtype=object), y)
    joblib.dump(model, destination / "model.joblib")
    model_sha256 = sha(destination / "model.joblib")
    metadata = dict(status="NYC311_DEVELOPMENT_MODEL_SAVED",
                    model_name="request_time_features", feature_order=list(FIELDS),
                    threshold=.4, model_sha256=model_sha256)
    (destination / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    cases = []
    for request, categories in [(VALID, ["Synthetic A", "Synthetic B", "Synthetic C"]),
                                (UNKNOWN, ["UNKNOWN"] * 3),
                                (dict(VALID, complaint_type="Synthetic D"),
                                 ["Synthetic D", "Synthetic B", "Synthetic C"])]:
        features = categories + ["12", "0", "12"]
        p = float(model.predict_proba(np.array([features], dtype=object))[0, 1])
        cases.append(dict(request=request, features=dict(zip(FIELDS, features)),
                          probability=round(p, 6), predicted=p >= .4))
    (destination / "expected.json").write_text(json.dumps(
        dict(metadata_sha256=sha(destination / "metadata.json"), model_sha256=model_sha256,
             cases=cases)), encoding="utf-8")


def http(base, route, body=None):
    req = Request(base + route, data=None if body is None else json.dumps(body).encode(),
                  headers={"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=3) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        with error:
            return error.code, json.load(error)


def health(base):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        try:
            status, response = http(base, "/health")
            if status == 200:
                require(response == {"status": "ok", "service": "nyc311-development-api"},
                        "Unexpected health response")
                return
        except (URLError, OSError):
            pass
        time.sleep(.25)
    raise RuntimeError("API health endpoint did not start")


def valid_checks(base, expected):
    health(base)
    status, ready = http(base, "/ready")
    require(status == 200 and ready == dict(status="ready",
            model_sha256=expected["model_sha256"], threshold=.4), "Unexpected readiness")
    for case in expected["cases"]:
        status, result = http(base, "/predict", case["request"])
        require(status == 200 and result["status"] == "NYC311_DEVELOPMENT_PREDICTION",
                "Prediction failed")
        require(result["features_used"] == case["features"], "Feature mismatch")
        require(result["probability_over_72h"] == case["probability"], "Probability mismatch")
        require(result["predicted_over_72h"] is case["predicted"], "Decision mismatch")
        require(result["model_sha256"] == expected["model_sha256"], "Model checksum mismatch")
        require(result["threshold"] == .4 and "historical completed-case" in result["warning"],
                "Threshold or scope warning missing")
    for request in ({}, dict(VALID, created_date="2026-12-14"),
                    dict(VALID, created_date="2026-03-08T02:30"),
                    dict(VALID, created_date="2026-11-01T01:30"),
                    dict(VALID, created_date="2026-12-14T12:30Z"),
                    dict(VALID, hour=12), dict(VALID, complaint_type="x" * 201)):
        status, _ = http(base, "/predict", request)
        require(status == 422, "Invalid request was accepted")


def unavailable_checks(base):
    health(base)
    for route, body in (("/ready", None), ("/predict", VALID)):
        status, result = http(base, route, body)
        require(status == 503 and result == {"detail": "Model is unavailable or incompatible"},
                "Expected generic model unavailable error")


def docker(*args):
    return subprocess.check_output(["docker", *map(str, args)], text=True, timeout=120).strip()


def remove(name):
    subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, timeout=30, check=True)


def docker_fixture(image, destination):
    name = "nyc311-synthetic-fixture-" + uuid4().hex
    docker("create", "--name", name, "--network", "none",
           "--mount", f"type=bind,source={Path(__file__).resolve()},target=/fixture.py,readonly",
           "--entrypoint", "python", image, "-B", "/fixture.py", "--fixture", "/tmp/fixture")
    try:
        docker("start", "-a", name)
        destination.mkdir()
        docker("cp", name + ":/tmp/fixture/.", destination)
    finally:
        remove(name)


@contextmanager
def docker_server(image, directory, pin):
    name = "nyc311-synthetic-api-" + uuid4().hex
    docker("run", "-d", "--name", name, "--publish", "127.0.0.1::8000",
           "--mount", f"type=bind,source={directory.resolve()},target=/models/fixture,readonly",
           "--env", "NYC311_MODEL_DIR=/models/fixture",
           "--env", f"NYC311_METADATA_SHA256={pin}", image)
    try:
        address = docker("port", name, "8000/tcp")
        require(address.startswith("127.0.0.1:"), "Unexpected Docker port mapping")
        yield "http://" + address
    except Exception:
        print(docker("logs", name), file=sys.stderr)
        raise
    finally:
        remove(name)


@contextmanager
def native_server(directory, pin):
    """Exercise the same HTTP contract without Docker when reviewing the harness."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = dict(os.environ, NYC311_MODEL_DIR=str(directory),
               NYC311_METADATA_SHA256=pin, PYTHONDONTWRITEBYTECODE="1")
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen([sys.executable, "-B", "-m", "uvicorn", "nyc311_api:app",
                                    "--host", "127.0.0.1", "--port", str(port)],
                                   cwd=ROOT, env=env, stdout=log, stderr=log)
        try:
            yield f"http://127.0.0.1:{port}"
        except Exception:
            log.seek(0)
            print(log.read().decode(errors="replace"), file=sys.stderr)
            raise
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)


def exercise(image=None):
    with tempfile.TemporaryDirectory(prefix="nyc311_synthetic_") as temp:
        root = Path(temp)
        good = root / "fixture"
        if image:
            docker_fixture(image, good)
        else:
            fixture(good)
        expected = json.loads((good / "expected.json").read_bytes())
        pin = expected["metadata_sha256"]
        require(sha(good / "metadata.json") == pin, "Fixture metadata changed")
        require(sha(good / "model.joblib") == expected["model_sha256"], "Fixture model changed")
        bad = root / "corrupt"
        shutil.copytree(good, bad)
        with (bad / "model.joblib").open("ab") as stream:
            stream.write(b"synthetic corruption")
        missing = root / "missing"
        missing.mkdir()

        def server(directory, digest):
            return docker_server(image, directory, digest) if image else native_server(directory, digest)

        with server(good, pin) as base:
            valid_checks(base, expected)
        print("VALID_PREDICTIONS_AND_INVALID_INPUTS_PASS")
        wrong_pin = "0" * 64 if pin != "0" * 64 else "1" * 64
        for name, directory, digest in [("WRONG_PIN", good, wrong_pin),
                                         ("CORRUPT_MODEL", bad, pin),
                                         ("MISSING_MODEL", missing, pin)]:
            with server(directory, digest) as base:
                unavailable_checks(base)
            print(name + "_BLOCKED")
        with server(good, pin) as base:
            valid_checks(base, expected)
        print("RESTORED_MODEL_PASS")
    print("NYC311_SYNTHETIC_" + ("DOCKER" if image else "NATIVE") + "_PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fixture", type=Path)
    group.add_argument("--docker", metavar="IMAGE")
    group.add_argument("--native", action="store_true")
    args = parser.parse_args()
    if args.fixture:
        fixture(args.fixture)
    else:
        exercise(args.docker)

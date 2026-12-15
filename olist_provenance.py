"""Record the Olist training sources and selected runtime versions at run start."""
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import sqlite3
import subprocess


SOURCES = (
    "train_olist_mlflow_v2.py", "olist_provenance.py", "audit_olist.py",
    "train_olist_baseline.py", "evaluate_olist_windows.py",
    "evaluate_olist_alert_budgets.py", "compare_olist_cart_features.py",
    "compare_olist_promise_features.py", "ml_common/__init__.py",
    "ml_common/integrity.py", "ml_common/metrics.py", "ml_common/classification.py",
)
PACKAGES = ("mlflow", "mlflow-skinny", "numpy", "scipy", "scikit-learn",
            "joblib", "threadpoolctl", "pandas", "sqlalchemy")


def digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def git_state(root):
    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, timeout=10, check=True
        ).stdout.strip()

    try:
        revision = git("rev-parse", "--verify", "HEAD").decode("ascii")
        if git("rev-parse", "--show-prefix"):
            return None, "unknown"
        tracked = git("ls-files", "--", *SOURCES).decode("ascii").splitlines()
        if set(tracked) != set(SOURCES):
            return revision, "modified"
        changed = git("status", "--porcelain=v1", "--", *SOURCES)
        return revision, "modified" if changed else "clean"
    except (OSError, subprocess.SubprocessError):
        return None, "unknown"


def runtime():
    packages = {}
    for name in PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python": platform.python_version(), "implementation": platform.python_implementation(),
        "system": platform.system(), "machine": platform.machine(),
        "sqlite": sqlite3.sqlite_version, "packages": packages,
    }


def capture(root=None):
    root = Path(__file__).resolve().parent if root is None else Path(root)
    files = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
             for name in SOURCES}
    revision, state = git_state(root)
    environment = runtime()
    return {
        "schema": 1, "git_head": revision, "training_sources_state": state,
        "file_sha256": files, "source_sha256": digest(files),
        "runtime": environment, "runtime_sha256": digest(environment),
    }

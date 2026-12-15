"""Check the NASA MLflow persistence contract using invented aggregate evidence."""

import tempfile
from pathlib import Path
import sys
import subprocess

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import nasa_tracking as tracking


def require(condition, label):
    if not condition:
        raise RuntimeError(label)


def synthetic_report():
    point = dict(mae=2., rmse=3., over20=.1, double=4.)
    interval = dict(coverage=.8, below=.1, above=.1, width=5., score=6.)
    subset = dict(baseline=point, model=point,
                  intervals=dict(base=interval, raw=interval, wide=interval))
    return dict(schema="nasa-tracking-evidence-v1",
                evidence_scope="synthetic integration fixture only",
                verification=dict(source_sha256="0" * 64, metadata_sha256="1" * 64,
                                  model_sha256="2" * 64, prediction_sha256="3" * 64,
                                  endpoints=4),
                endpoint_archive_sha256="4" * 64, split_sha256="5" * 64,
                evaluation_sha256="6" * 64,
                scores=dict(headline=dict(baseline=point, model=point, diff=0.,
                                          ci=[-1., 1.]),
                            sets=dict.fromkeys(tracking.COUNTS, subset)))


def trial(directory):
    report = synthetic_report()
    run_id = tracking.record(directory, report)
    require(tracking.verify(directory, report) == run_id, "Run verification failed")
    print("SYNTHETIC_TRACKING_MATCH")
    try:
        tracking.record(directory, report)
    except FileExistsError:
        print("DUPLICATE_DIRECTORY_BLOCKED")
    else:
        raise RuntimeError("Duplicate import accepted")

    client = tracking.client_for(directory)
    client.log_metric(run_id, "model_mae", 999.0, step=1)
    try:
        tracking.verify(directory, report)
    except ValueError as error:
        require("metrics mismatch" in str(error), "Unexpected verification failure")
        print("ALTERED_METRIC_BLOCKED")
    else:
        raise RuntimeError("Altered metrics accepted")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        trial(Path(sys.argv[2]))
    elif len(sys.argv) == 1:
        # The child exits before cleanup, releasing SQLite handles on Windows.
        with tempfile.TemporaryDirectory(prefix="nasa_tracking_ci_") as temp:
            subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).resolve()),
                            "--child", str(Path(temp) / "tracking")], check=True, timeout=120)
        require(not Path(temp).exists(), "Temporary tracking directory remains")
        print("NASA_SYNTHETIC_TRACKING_PASS")
    else:
        raise SystemExit("Run without arguments")

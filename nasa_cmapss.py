"""Read the four training subsets from the frozen NASA C-MAPSS archive."""

import argparse
import hashlib
import io
import math
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

ARCHIVE_SHA256 = "74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f"
ENGINE_COUNTS = {"FD001": 100, "FD002": 260, "FD003": 100, "FD004": 249}


@dataclass(frozen=True)
class Engine:
    subset: str
    unit: int
    # Each cycle contains three operating settings followed by 21 sensors.
    readings: tuple[tuple[float, ...], ...]

    def history(self, cycle: int, width: int = 20):
        """Return a complete window ending at the requested one-based cycle."""
        if type(cycle) is not int or type(width) is not int:
            raise ValueError("Cycle and width must be integers")
        if not 1 <= width <= cycle <= len(self.readings):
            raise ValueError("Window outside available history")
        return self.readings[cycle - width:cycle]


def parse_training(lines, subset: str) -> tuple[Engine, ...]:
    """Validate a complete sequence of engines without sorting or filling gaps."""
    if subset not in ENGINE_COUNTS:
        raise ValueError("Unknown C-MAPSS subset")
    engines = []
    rows = []
    unit = 0
    for number, line in enumerate(lines, 1):
        fields = line.split()
        where = f"{subset} line {number}"
        if len(fields) != 26:
            raise ValueError(f"{where}: expected 26 fields")
        try:
            current, cycle = map(int, fields[:2])
            values = tuple(map(float, fields[2:]))
        except ValueError as error:
            raise ValueError(f"{where}: invalid numeric field") from error
        if not all(map(math.isfinite, values)):
            raise ValueError(f"{where}: nonfinite reading")
        if current != unit:
            if current != unit + 1:
                raise ValueError(f"{where}: unexpected engine ID")
            if rows:
                engines.append(Engine(subset, unit, tuple(rows)))
            unit, rows = current, []
        if unit == 0 or cycle != len(rows) + 1:
            raise ValueError(f"{where}: invalid engine or cycle sequence")
        rows.append(values)
    if not rows:
        raise ValueError(f"{subset}: empty training file")
    engines.append(Engine(subset, unit, tuple(rows)))
    return tuple(engines)


def load_training(path: Path):
    """Check the exact archive bytes before opening any training member."""
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("C-MAPSS archive SHA-256 mismatch")
    with ZipFile(io.BytesIO(data)) as archive:
        for subset, count in ENGINE_COUNTS.items():
            with archive.open(f"train_{subset}.txt") as source:
                engines = parse_training(source, subset)
            if len(engines) != count:
                raise ValueError(f"{subset}: unexpected engine count")
            yield subset, engines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    for name, group in load_training(args.archive):
        lengths = [len(engine.readings) for engine in group]
        print(name, "engines", len(group), "rows", sum(lengths),
              "cycles", min(lengths), "to", max(lengths))
    print("NASA_TRAINING_AUDIT_PASS")

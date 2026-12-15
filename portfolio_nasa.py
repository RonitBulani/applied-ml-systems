"""Local lookup of simulated NASA test engines using the verified saved models."""

from functools import lru_cache
import io
from pathlib import Path
from zipfile import ZipFile

from nasa_benchmark import COUNTS
from nasa_cmapss import ARCHIVE_SHA256, Engine, parse_training
from nasa_model import digest, load_bundle, predict_rows, prediction_response


class NasaLookup:
    def __init__(self, bundle, engines):
        self.bundle = bundle
        self.engines = engines

    @classmethod
    def load(cls, archive, directory, pin):
        raw = Path(archive).read_bytes()
        if digest(raw) != ARCHIVE_SHA256:
            raise ValueError("NASA source checksum mismatch")
        engines = {}
        with ZipFile(io.BytesIO(raw)) as source:
            for key, count in COUNTS.items():
                with source.open(f"test_{key}.txt") as member:
                    rows = parse_training(member, key)
                if len(rows) != count:
                    raise ValueError("Unexpected engine count")
                engines[key] = {row.unit: row for row in rows}
        return cls(load_bundle(directory, pin), engines)

    def predict(self, subset, unit, cycle=None):
        if subset not in self.engines or unit not in self.engines[subset]:
            raise KeyError("Simulated test engine not found")
        engine = self.engines[subset][unit]
        end = len(engine.readings)
        age = end if cycle is None else cycle
        if type(age) is not int or not 1 <= age <= end:
            raise ValueError("Cycle is outside the available observed history")
        # The original batch predictor expects consecutive IDs beginning at one.
        # Create a one-engine prefix and restore the requested identifier in the result.
        prefix = Engine(subset, 1, engine.readings[:age])
        row, = predict_rows(self.bundle[subset], subset, [prefix])
        row[1] = unit
        result = prediction_response(row)
        result["available_cycles"] = end
        return result

    def catalog(self):
        return {"subsets": {subset: [
            {"unit": unit, "available_cycles": len(engine.readings)}
            for unit, engine in sorted(engines.items())
        ] for subset, engines in self.engines.items()}}

    def example(self):
        return {"subset": "FD001", "unit": 1, "cycle": None}


@lru_cache(maxsize=1)
def load_lookup(archive, directory, pin):
    return NasaLookup.load(archive, directory, pin)

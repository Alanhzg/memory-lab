"""Reproduce the first new-event check with the unchanged November policy."""
import json
from pathlib import Path

from evaluation.december import validate
from experiments.personal import DATA, run
from memory_lab.telemetry.files import digest, read_rows

NEW = Path("data/december")


def verify():
    policy = json.loads(Path("configs/december-policy.json").read_bytes())
    for name, checksum in policy.items():
        if digest(Path(name)) != checksum:
            raise ValueError(f"Baseline changed: {name}")
    if validate(NEW) != json.loads(Path("configs/december-data.json").read_bytes()):
        raise ValueError("December data changed")
    def topics(folder):
        return {r["topic"] for r in read_rows(folder / "records.jsonl")}
    if topics(NEW) & topics(DATA):
        raise ValueError("Overlapping topics")


if __name__ == "__main__":
    verify()
    run(reports=Path("reports/december"), data=NEW, title="十二月新场景",
        command="experiments.december")

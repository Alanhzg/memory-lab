import json
from pathlib import Path

import pytest

from evaluation.december import validate
from experiments.december import NEW
from experiments.personal import DATA
from memory_lab.telemetry.files import read_rows, write_rows


def test_split_and_references():
    assert validate(NEW) == json.loads(Path("configs/december-data.json").read_bytes())
    prior = {r["topic"] for r in read_rows(DATA / "records.jsonl")}
    assert prior.isdisjoint(r["topic"] for r in read_rows(NEW / "records.jsonl"))


def test_reject_future_evidence(tmp_path):
    write_rows(tmp_path / "tasks.jsonl", [dict(task_id="x", at="2026-12-01")])
    write_rows(tmp_path / "records.jsonl", [dict(id="a", text="晚到", at="2026-12-02")])
    write_rows(tmp_path / "gold.jsonl", [dict(task_id="x", sources=["a"], expected=["晚到"], candidate=None)])
    with pytest.raises(ValueError, match="Future"):
        validate(tmp_path)

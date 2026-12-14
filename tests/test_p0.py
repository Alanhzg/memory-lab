import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from evaluation.scoring import score_task
from experiments.replay import replay
from memory_lab.memory.store import ingest
from memory_lab.retrieval.rank import retrieve
from memory_lab.telemetry.files import read_rows

FIXTURES = Path(__file__).resolve().parents[1] / "data" / "fixtures"
RECORDS = read_rows(FIXTURES / "records.jsonl")
TASK = read_rows(FIXTURES / "tasks.jsonl")[0]


@pytest.fixture
def db():
    with closing(sqlite3.connect(":memory:")) as connection:
        ingest(connection, reversed(RECORDS))
        yield connection


def test_persistent_identity(tmp_path):
    path = tmp_path / "store.sqlite"
    with closing(sqlite3.connect(path)) as conn:
        assert ingest(conn, RECORDS) == 5
    with closing(sqlite3.connect(path)) as conn:
        assert ingest(conn, RECORDS) == 5
        assert ingest(conn, [dict(RECORDS[0], user="other"), dict(RECORDS[0], version=2)]) == 7


def test_boundaries_and_order(db):
    ingest(db, [dict(RECORDS[-1], id="extra", project="乙", user="u1")])
    trace, snippets = retrieve(db, dict(TASK, query_terms=TASK["query_terms"] + ["风险"] * 5), 10)
    assert [(c["id"], c["score"]) for c in trace["candidates"]] == [
        ("r01", 3), ("r02", 3), ("r04", 2), ("r03", 1)]
    assert trace["stored_ids"] == ["r01", "r02", "r03", "r04"]
    assert snippets[0] == ("r01", 1, RECORDS[0]["text"])
    assert retrieve(db, dict(TASK, user="u2"), 10)[0]["selected_ids"] == ["r05"]


@pytest.mark.parametrize("terms", [[], [""], ["不存在"]])
def test_no_match(db, terms):
    trace, snippets = retrieve(db, dict(TASK, query_terms=terms), 2)
    assert trace["candidates"] == trace["selected_ids"] == snippets == []


def test_denominator_and_attribution(db):
    trace, _ = retrieve(db, dict(TASK, query_terms=["验收"]), 2)
    assert score_task(trace, {"empty": []})[0]["coverage"] is None
    metrics, misses = score_task(trace, {
        "one": ["r01", "r02"], "skip": [], "two": ["unknown"],
        "three": ["r03"], "four": ["r03", "r04"]})
    assert metrics["coverage"] == 1 / 4
    assert [m["reason"] for m in misses] == ["not_stored", "not_recalled", "truncated"]


@pytest.mark.parametrize("k,covered", [(2, 2), (4, 4)])
def test_repeat_replay(tmp_path, k, covered):
    paths = [replay(FIXTURES, k, tmp_path) for _ in range(2)]
    assert paths[0] != paths[1]
    snapshots = []
    for path in paths:
        manifest = json.loads((path / "manifest.json").read_bytes())
        assert manifest["record_count"] == 5
        trace, = read_rows(path / "trace.jsonl")
        assert trace.pop("run_id") == path.name
        assert trace.pop("ranking_ns") >= 0
        assert trace["selected_ids"] == ["r01", "r02", "r04", "r03"][:k]
        assert "text" not in json.dumps(trace)
        metrics = json.loads((path / "metrics.json").read_bytes())
        assert metrics["mean_coverage"] == covered / 4
        failures = read_rows(path / "failures.jsonl")
        assert len(failures) == 4 - covered
        snapshots.append((trace, metrics, failures, manifest["source_sha256"]))
    assert snapshots[0] == snapshots[1]

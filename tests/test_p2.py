import sqlite3
from contextlib import closing

import pytest

from experiments.p2 import prepare
from memory_lab.memory.store import ingest, revoke
from memory_lab.retrieval.budget import select, validate

POOL = (("x", 1, "甲"), ("y", 1, "甲"), ("z", 1, "乙"))
LABELS = {r:dict(fields=[t], group=t) for r, _, t in POOL}


@pytest.mark.parametrize("strategy,expected", [
    ("fixed", ["x","y"]), ("dedup", ["x","z"]), ("gap", ["x","z"])])
def test_shared_pool(strategy, expected):
    assert select(POOL, LABELS, strategy, 2, 17, len) == (expected, 17)
    assert select(POOL, LABELS, strategy, 2, 16, len) == (["x"], 8)
    assert select(POOL, LABELS, strategy, 2, 7, len) == ([], 0)


def test_labels_outside_pool_rejected():
    with pytest.raises(ValueError):
        validate(POOL[:1], LABELS, ["甲"])
    with pytest.raises(ValueError):
        validate(POOL, LABELS, ["甲"])


def test_exact_duplicates_with_different_model_groups():
    split = {**LABELS, "y":dict(fields=["甲"], group="another")}
    assert select(POOL, split, "dedup", 2, 17, len)[0] == ["x","z"]


def test_permissions_before_annotation():
    class Fake:
        def label(self, task, pool, config):
            assert pool == [("x", 2, "甲")]
            return {"x": LABELS["x"]}
    with closing(sqlite3.connect(":memory:")) as db:
        task = dict(user="u", project="p", task_id="t", query_terms=["甲"], fields=["甲"])
        row = dict(user="u", project="p", id="x", version=1, text="甲")
        ingest(db, [row, dict(row,version=2), dict(row,user="v",id="h"),
                    dict(row,project="q",id="w"), dict(row,id="s")])
        revoke(db, task, "s")
        assert len(prepare(db, Fake(), {}, [task])) == 1

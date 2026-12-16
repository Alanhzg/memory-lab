from contextlib import closing
import sqlite3

import pytest

from evaluation.layered import score_trace
from memory_lab.memory.store import revoke
from memory_lab.memory.layers import transition
from memory_lab.retrieval.budget import select
from memory_lab.retrieval.layered import load_events, views


@pytest.fixture
def db():
    with closing(sqlite3.connect(":memory:")) as con:
        load_events(con, [
            dict(user="a", project="p", item="通知", id="old", version=1, state="confirmed", text="先前。"),
            dict(user="a", project="p", item="通知", id="live", version=1, state="confirmed",
                 text="本周通知。到场请注意「请走南门」。"),
            dict(user="a", project="p", item="通知", id="maybe", version=1, state="proposed", text="改北门？"),
            dict(user="b", project="p", item="通知", id="other", version=1, state="confirmed", text="私人记录。"),
        ])
        yield con


SCOPE = dict(user="a", project="p")


def test_current_only(db):
    pool = views(db, SCOPE, 0)
    assert set(pool) == {"L0-live","L1-live","L2-live"}
    assert pool["L2-live"]["text"] == "本周通知。"
    assert all(e["revision"] == 2 for e in pool.values())
    assert set(views(db, SCOPE, 168)) == {"L0-live","L1-live"}
    revoke(db, SCOPE, "live")
    assert not views(db, SCOPE, 1)


def test_cancel_invalidates_card_and_raw(db):
    transition(db, SCOPE, "通知", "cancelled", "live", 1, base=2)
    assert not views(db, SCOPE, 1)


def test_quote_needs_literal_and_raw(db):
    pool = views(db, SCOPE, 1)
    gold = dict(quote="原话", answers={"原话":dict(ids=["live"], contains="请走南门")})
    assert score_trace({"selected_ids":["L0-live"]}, pool, gold)["quote_hit"]
    pool["L2-live"]["text"] = "请走南门"
    assert not score_trace({"selected_ids":["L2-live"]}, pool, gold)["quote_hit"]
    gold["answers"]["原话"]["contains"] = "北门"
    assert not score_trace({"selected_ids":["L0-live"]}, pool, gold)["quote_hit"]


def test_layer_priority_and_stop():
    pool = [("a",1,"短"), ("b",1,"摘要信息"), ("c",1,"补充"), ("d",1,"原文")]
    layers = dict(a="L0", b="L2", c="L1", d="L0")
    labels = {key:dict(group=key, fields=[field]) for key,field in zip(layers, "甲甲乙丙")}
    ids, used = select(pool, labels, "gap", 4, 100, len, layers=layers)
    assert ids == ["b","c","d"]
    assert used == len("[b@v1] 摘要信息\n[c@v1] 补充\n[d@v1] 原文")
    assert select(pool, labels, "gap", 4, 8, len, layers=layers)[0] == ["a"]

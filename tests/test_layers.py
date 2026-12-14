import sqlite3
from contextlib import closing

import pytest

from memory_lab.memory.layers import publish, resolve, revisions, transition
from memory_lab.memory.store import ingest, revoke
from memory_lab.retrieval.rank import retrieve

SCOPE = dict(user="one", project="alpha", task_id="check", query_terms=["验收"])
SOURCE = dict(SCOPE, id="a", version=1, text="周五验收")


@pytest.fixture
def db():
    with closing(sqlite3.connect(":memory:")) as conn:
        ingest(conn, [SOURCE])
        transition(conn, SCOPE, "date", "proposed", "a", 1)
        yield conn


def confirm(db):
    transition(db, SCOPE, "date", "confirmed", "a", 1)
    publish(db, SCOPE, "summary", "date", "周五", 100)


def test_proposal_confirmation_cancellation(db):
    with pytest.raises(ValueError):
        publish(db, SCOPE, "summary", "date", "周五", 100)
    confirm(db)
    assert resolve(db, SCOPE, "summary", 99)["evidence"]["revision"] == 1
    assert resolve(db, SCOPE, "summary", 100) is None
    transition(db, SCOPE, "date", "cancelled", "a", 1)
    assert resolve(db, SCOPE, "summary", 99) is None
    assert [r["state"] for r in revisions(db, SCOPE, "date", history=True)] == [
        "cancelled", "confirmed"]


def test_revocation_and_scope(db):
    confirm(db)
    for scope in [dict(SCOPE, user="two"), dict(SCOPE, project="other")]:
        assert resolve(db, scope, "summary", 1) is None
        with pytest.raises(ValueError):
            transition(db, scope, "date", "confirmed", "a", 1)
    revoke(db, SCOPE, "a")
    assert not revisions(db, SCOPE, "date", history=True)
    assert not retrieve(db, SCOPE, 4)[1]
    assert resolve(db, SCOPE, "summary", 1) is None


def test_source_replacement(db):
    confirm(db)
    ingest(db, [dict(SOURCE, version=2, text="周日验收")])
    assert not revisions(db, SCOPE, "date")
    assert revisions(db, SCOPE, "date", history=True)[0]["text"] == "周五验收"
    assert resolve(db, SCOPE, "summary", 1) is None
    assert retrieve(db, SCOPE, 4)[1] == [("a", 2, "周日验收")]
    with pytest.raises(ValueError):
        transition(db, SCOPE, "date", "confirmed", "a", 1)
    transition(db, SCOPE, "date", "confirmed", "a", 2)
    assert revisions(db, SCOPE, "date")[0]["version"] == 2

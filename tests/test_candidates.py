import sqlite3
from contextlib import closing

import pytest

from memory_lab.memory.layers import entries, pending, publish, revisions, transition
from memory_lab.memory.store import ingest, revoke


def test_proposal_does_not_replace_appointment():
    with closing(sqlite3.connect(":memory:")) as db:
        scope = dict(user="林", project="生活")
        ingest(db, [dict(scope, id=str(i), text=text, version=1)
                    for i, text in enumerate(["六点", "七点？", "定七点", "八点？", "不改", "取书"])])
        def change(state, rid, base):
            return transition(db, scope, "聚餐", state, str(rid), 1, base=base, now=10)
        def card():
            return {c["item"]: c["summary"] for c in entries(db, scope, "今天", 11)}
        change("confirmed", 0, 0)
        transition(db, scope, "取书", "confirmed", "5", 1)
        publish(db, scope, "今天", "取书", "取书", 100)
        publish(db, scope, "今天", "聚餐", "六点", 100)
        change("proposed", 1, 1)
        assert card()["聚餐"] == "六点"
        assert pending(db, scope, "聚餐", 11)["text"] == "七点？"
        assert pending(db, scope, "聚餐", 82) is None
        assert revisions(db, scope, "聚餐")[0]["text"] == "六点"
        assert change("confirmed", 2, 1) == 2
        assert card() == {"取书": "取书"}
        with pytest.raises(ValueError, match="Stale"):
            change("confirmed", 0, 1)
        change("proposed", 3, 2)
        change("rejected", 4, 2)
        assert pending(db, scope, "聚餐", 11) is None
        assert revisions(db, scope, "聚餐")[0]["text"] == "定七点"
        change("proposed", 3, 2)
        revoke(db, scope, "3")
        assert pending(db, scope, "聚餐", 11) is None
        revoke(db, scope, "5")
        assert not card()

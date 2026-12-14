"""Independent local example for inspecting the L1 and L2 read paths."""
import sqlite3
from contextlib import closing

from memory_lab.memory.layers import pending, publish, resolve, revisions, transition
from memory_lab.memory.store import ingest, revoke


def walkthrough():
    scope = {"user": "demo", "project": "示例"}
    events = []
    with closing(sqlite3.connect(":memory:")) as db:
        ingest(db, [dict(scope, id="proposal", version=1, text="建议周五验收"),
                    dict(scope, id="meeting", version=1, text="确认周五验收"),
                    dict(scope, id="notice", version=1, text="取消验收")])

        def observe(label, clock):
            current = revisions(db, scope, "date")
            history = revisions(db, scope, "date", history=True)
            card = resolve(db, scope, "brief", clock)
            fallback = "待确认" if pending(db, scope, "date", clock) else "不可见"
            events.append((label, current[0]["state"] if current else fallback,
                           "、".join(str(r["revision"]) for r in history) or "不可见",
                           card["evidence"]["source"] if card else "不可用"))

        transition(db, scope, "date", "proposed", "proposal", 1)
        observe("提出周五验收", 1)
        transition(db, scope, "date", "confirmed", "meeting", 1)
        publish(db, scope, "brief", "date", "周五验收", 3)
        observe("确认并生成卡片", 2)
        observe("到达过期时刻", 3)
        publish(db, scope, "brief", "date", "周五验收", 10)
        observe("重新生成卡片", 4)
        transition(db, scope, "date", "cancelled", "notice", 1)
        observe("取消验收", 5)
        for rid in ("proposal", "meeting", "notice"):
            revoke(db, scope, rid)
        observe("撤销全部来源权限", 6)
    return events

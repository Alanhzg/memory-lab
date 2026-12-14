import json
import sqlite3
from collections import Counter
from contextlib import closing

from experiments.personal import DATA, run, simulate
from memory_lab.telemetry.files import read_rows


def test_month(tmp_path):
    records = read_rows(DATA / "records.jsonl")
    tasks = read_rows(DATA / "tasks.jsonl")
    assert len(set(r["id"] for r in records)) == len(records) == 544
    assert Counter(r["channel"] for r in records) == {
        "聊天":300, "语音":80, "日历":40, "会议":20, "闲聊":100, "授权设置":4}
    assert len(set(t["task_id"] for t in tasks)) == 60
    assert len(set(t["at"][:10] for t in tasks)) == 30
    out = run(tmp_path / "runs", tmp_path / "reports")
    trace = read_rows(out / "trace.jsonl")
    assert len(trace) == 60
    assert all("answer" not in r and "timeline" not in r for r in trace)
    metrics = json.loads((out / "metrics.json").read_bytes())
    assert sum(v[1] for v in metrics["groups"].values()) == 60
    assert metrics["passed"] + len(read_rows(out / "failures.jsonl")) == 60
    assert metrics["proposal_overwrites"] == 0
    assert metrics["reminder_delivery"] is None
    page = (tmp_path / "reports/personal.html").read_text(encoding="utf8")
    assert page.startswith("\ufeff<!doctype html>")
    assert page.count("<tr><td>11-") == len(tasks)
    assert "聚餐已经改了吗？" in page.split("<script>")[0]
    payload, _ = json.JSONDecoder().raw_decode(page.split("const data=", 1)[1])
    times = {r["id"]: r["at"] for r in records}
    for t, c in zip(trace, payload["cases"], strict=True):
        assert t["sources"] == c["actual_sources"]
        assert t["status"] == c["actual_status"]
        assert all(times[rid] <= c["at"] for rid in c["sources"]+t["sources"]+t["candidate_ids"])
        assert all(r["at"] <= c["at"] for r in c["timeline"])
        if c["category"] == "权限":
            assert not any((t["cards"], t["sources"], t["candidate_ids"], c["timeline"]))


def test_temporal_replay_and_revocation():
    def event(i, text, channel="聊天"):
        return dict(id=str(i), topic="跑步", at=f"2026-10-0{i}T10:00:00+08:00",
                    author="同事", channel=channel, text=text)
    rows = [event(1,"定在早上八点"), event(2,"能改到九点吗？"),
            event(3,"确认改到九点"), event(4,"撤权","授权设置")]
    tasks = [dict(task_id=str(i), query="跑步几点？", at=r["at"]) for i,r in enumerate(rows)]
    with closing(sqlite3.connect(":memory:")) as db:
        _, results = simulate(db, rows[::-1], tasks)
    assert [r["sources"] for r in results] == [["1"], ["1"], ["3"], []]
    assert results[1]["candidate_ids"] == ["2"]
    assert "九点" not in results[0]["answer"]
    assert results[-1]["status"] == "missing"
    assert not results[-1]["timeline"]

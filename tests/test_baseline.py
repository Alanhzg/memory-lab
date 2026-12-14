from html.parser import HTMLParser

import pytest

from evaluation.scoring import score_task
from experiments.baseline import CONFIG, DATA, LOCK, baseline, load, verify
from memory_lab.adapters.context import Characters, assemble
from memory_lab.telemetry.files import read_rows


class ReviewPage(HTMLParser):
    def __init__(self):
        super().__init__()
        self.cards = []
        self.rows = 0

    def handle_starttag(self, tag, attrs):
        if tag == "details":
            self.cards.append(dict(attrs)["class"])
        if tag == "tr" and self.cards:
            self.rows += 1


def test_frozen_baseline(tmp_path):
    output = tmp_path / "reports"
    run = baseline(tmp_path / "runs", output)
    manifest = load(run / "manifest.json")
    tasks = read_rows(DATA / "tasks.jsonl")
    traces = read_rows(run / "trace.jsonl")
    metrics = load(run / "metrics.json")
    records = read_rows(DATA / "records.jsonl")
    assert len({t["project"] for t in tasks}) == len(traces) == len(tasks) == 30
    assert len({r["id"] for r in records}) == len(records) == manifest["record_count"]
    assert manifest["model_calls"]["query"] == 0
    assert manifest["config"] == load(CONFIG)
    for task, trace, result in zip(tasks, traces, metrics["tasks"], strict=True):
        assert task["task_id"] == trace["task_id"] == result["task_id"]
        scoped = {r["id"] for r in records if r["project"] == task["project"]
                  and r["user"] == task["user"]}
        assert len(scoped) >= 3 and scoped == set(trace["stored_ids"])
        assert set().union(*result["fields"].values()) <= scoped
        assert set(trace["context_ids"]) <= scoped
        assert trace["context_size"] <= manifest["config"]["budget"]
        assert trace["sent_ids"] == []
        assert trace["used_ids"] is trace["cited_ids"] is trace["model_latency_ms"] is None
        assert "text" not in trace and "query" not in trace
    page = ReviewPage()
    page.feed((output / "baseline.html").read_text(encoding="utf8"))
    assert len(page.cards) == 30
    assert page.cards.count("miss") == sum(t["coverage"] < 1 for t in metrics["tasks"])
    assert page.rows == 30 + len(records)
    lines = (output / "baseline.md").read_text(encoding="utf8").splitlines()
    assert [line.split("|")[1] for line in lines if line.startswith("|B")] == [
        t["task_id"] for t in tasks]
    with pytest.raises(ValueError):
        verify(run, {**load(LOCK), "gold.jsonl": "changed"})


def test_context_budget():
    trace = dict(task_id="x", stored_ids=["a"], selected_ids=["a"], candidates=[{"id":"a"}])
    config = dict(load(CONFIG), budget=7)
    assert assemble(trace, [("a", 1, "证")], {}, config, Characters()) == ""
    assert score_task(trace, {"field": ["a"]})[1][0]["reason"] == "budget"
    config["budget"] = 8
    assert assemble(trace, [("a", 1, "证")], {}, config, Characters()) == "[a@v1] 证"


def test_replaceable_adapters():
    class FakeModel:
        name = "fake"

        def answer(self, prompt, query, context, seed):
            assert prompt and query == "question" and context == "[a@v1] hi" and seed == 0
            return dict(used_ids=["a"], cited_ids=[], calls=2)

    class Words:
        name = "words"
        unit = "words"

        def count(self, text):
            return len(text.split())

    trace = {}
    config = dict(load(CONFIG), tokenizer="words", unit="words", budget=2, model="fake")
    assemble(trace, [("a", 1, "hi")], {"query":"question"}, config, Words(), FakeModel())
    assert trace["context_size"] == 2
    assert trace["sent_ids"] == trace["used_ids"] == ["a"]
    assert trace["cited_ids"] == [] and trace["calls"] == 2
    with pytest.raises(ValueError):
        assemble({}, [], {}, config, Characters())

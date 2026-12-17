import json
from contextlib import contextmanager
import sqlite3
from contextlib import closing
from hashlib import sha256

import pytest

from experiments.audit import check_memory, check_pool, inspect_choice, stream, render
from memory_lab.adapters.local import Local
from memory_lab.memory.layers import transition
from memory_lab.memory.store import ingest, revoke, authorized
from memory_lab.retrieval.budget import select
from memory_lab.retrieval.layered import annotate
from memory_lab.telemetry.events import Recorder, protected, span
from memory_lab.telemetry.files import read_rows


def test_error_preserves_request_without_body(tmp_path, monkeypatch):
    api = Local(0, "fake")
    monkeypatch.setattr(api, "post", lambda *a:dict(content="秘密", tokens_evaluated=3,
                                                   tokens_predicted=1, stop_type="limit"))
    with pytest.raises(json.JSONDecodeError), Recorder(tmp_path):
        with span("annotation", task_id="t"):
            api.label(dict(query="秘密", fields=["地点"]), [("1",1,"秘密")],
                      dict(prompt="秘密",seed=1))
    path = tmp_path/"events.jsonl"
    assert "秘密" not in path.read_text("utf8")
    rows = read_rows(path)
    response = next(r for r in rows if r["operation"] == "model.response")
    assert response["data"]["stop"] == "limit"
    assert response["task_id"] == "t" and response["parent_span_id"]
    assert rows[-1]["status"] == "error"
    assert any(r["operation"] == "model.parse.end" and r["status"] == "error" for r in rows)
    assert protected("秘密")["text"] is None


def test_unknown_model_id(tmp_path):
    class Fake:
        def label(self, *args):
            return {"404":dict(group="1",fields=[])}
    with pytest.raises(ValueError), Recorder(tmp_path):
        annotate(Fake(), [("L0-a",1,"原文")], dict(fields=["地点"]), {})
    assert "annotation.invalid_ids" in [e["operation"] for e in read_rows(tmp_path/"events.jsonl")]


def test_rollback_and_revocation(tmp_path):
    scope = dict(user="a",project="p")
    with Recorder(tmp_path), closing(sqlite3.connect(":memory:")) as db:
        ingest(db, [dict(scope,id="x",version=1,text="机密")])
        with pytest.raises(ValueError):
            transition(db, scope, "事项", "confirmed", "x", 1, base=3)
        revoke(db,scope,"x")
        assert not authorized(db,scope)
    rows = read_rows(tmp_path/"events.jsonl")
    assert not any(r["operation"] == "memory.commit" for r in rows)
    assert any(r["data"].get("reason") == "stale_base" for r in rows)
    assert any(r["data"].get("denied") == [["x",1,"revoked"]] for r in rows)


def test_no_gain_and_label_miss(tmp_path):
    labels = {"a":dict(fields=[],group="1")}
    with Recorder(tmp_path, capture=True) as recorder:
        assert select([("a",1,"地铁站")],labels,"gap",1,100,len,fields=["地点"]) == ([],0)
    rows = stream(tmp_path,recorder.trace_id)
    step, context = [e["data"] for e in rows[1:-1]]
    result = inspect_choice({"a":{}}, labels, [step], context,
                            dict(strategy="gap",budget=100,missing=["地点"],support={"地点":["a"]},selected=[]))
    assert result["misses"][0]["reasons"] == {"a":"no_gain"}
    assert not result["issues"]
    assert context["used_ids"] is None and context["sent_ids"] == []
    with pytest.raises(ValueError):
        stream(tmp_path,"other")


def test_version_and_authorization_faults():
    row = dict(id="x",source="a",version=1,revision=1,body=protected("a"))
    assert check_pool([row],[dict(row,revision=2)],[],{})
    events = {"store.authorize":[dict(data=dict(allowed=[["a",1]]))],
              "memory.resolve":[dict(data=dict(revisions=[dict(row,reason="available",state="confirmed")]))]}
    assert not check_memory(events,{"x":row})
    assert len(check_memory(events,{"x":dict(row,revision=2),"y":dict(row,source="b")})) == 2


def test_context_truncation():
    pool = {"a":dict(version=1,body=dict(text="第一句。第二句。"))}
    context = dict(selected=["a"],tokens=12,body=dict(sha256=sha256(b"cut").hexdigest()))
    result = inspect_choice(pool,{},[dict(candidates=[dict(id="a",reason="selected")])],context,
                            dict(strategy="fixed",budget=10,selected=["a"],missing=[]))
    assert set(result["issues"]) == {"上下文超过预算","上下文与入选原文不一致"}


def test_html_escapes_text(tmp_path):
    task = dict(task_id="t",query="<script>",issues=[],choices=[dict(strategy="gap",budget=1,
                issues=[],misses=[],context=dict(tokens=0),rounds=[])],memory={},candidates={},
                refs=[],prompt=None,response=None,labels=[])
    html = render([task],tmp_path)
    assert "<script>" not in html and "&lt;script&gt;" in html


@pytest.mark.parametrize("capture",[False,True])
def test_offline_audit_pipeline(tmp_path, monkeypatch, capture):
    from experiments import layered, compare_layers
    from experiments.audit import audit
    from pathlib import Path

    @contextmanager
    def offline(name):
        api = Local(0,name)
        def fake(path,body):
            if path == "/tokenize":
                return dict(tokens=list(body["content"]))
            labels = {i:dict(fields=[],group=i) for i in body["json_schema"]["required"]}
            return dict(content=json.dumps(labels), tokens_evaluated=10,tokens_predicted=4)
        api.post = fake
        yield api,"fake-digest"

    monkeypatch.setattr(layered,"CONFIG",layered.CONFIG.resolve())
    for module in (layered,compare_layers):
        monkeypatch.setattr(module,"offline_model",offline)
        monkeypatch.setattr(module,"DATA",module.DATA.resolve())
    monkeypatch.chdir(tmp_path)
    source = layered.freeze(capture=capture)
    folder = compare_layers.compare(source,capture=capture,publish=False,stress=True)
    tasks = audit(folder)
    assert all(not t["issues"] and all(not c["issues"] for c in t["choices"]) for t in tasks)
    assert all(bool(t["prompt"]) == capture for t in tasks)
    sample = read_rows(layered.DATA/"records.jsonl")[0]["text"]
    assert (sample in (source/"events.jsonl").read_text("utf8")) == capture
    assert (folder/"audit.html").read_bytes().startswith(bytes.fromhex("efbbbf"))
    assert not Path("reports").exists()

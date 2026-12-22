import sqlite3
from contextlib import closing

import pytest

from evaluation.longmemeval import TYPES, sample, split_row, retrieval, evaluate
from experiments.longmemeval import rank, fact_labels


def test_blind_sample():
    rows = [dict(question_type=t,question_id=f"{t}-{i}") for t in TYPES for i in range(9)]
    rows.append(dict(question_type=TYPES[0],question_id="x_abs"))
    selected = sample(rows)
    assert len(selected)==30 and selected==sample(rows[::-1])
    assert all(not r["question_id"].endswith("_abs") for r in selected)
    assert all(sum(r["question_type"]==t for r in selected)==5 for t in TYPES)


def test_runtime_never_sees_evidence_labels():
    row = dict(question_id="Q",question="Which kitten?",question_type="multi-session",
               question_date="May",answer="secret",answer_session_ids=["answer_raw"],
               haystack_dates=["March","April"],haystack_session_ids=["raw","answer_raw"],
               haystack_sessions=[[dict(role="user",content="dog")],
                                  [dict(role="user",content="kitten",has_answer=True)]])
    task,gold = split_row(row,"D01")
    assert all(value not in str(task) for value in ("answer","raw","secret","multi-session"))
    assert gold["sessions"]==["s001"] and gold["turns"]==["s001.0000"]
    with closing(sqlite3.connect(":memory:")) as db:
        for key in ("D01","D02"):
            rankings,pool = rank(db,dict(task,task_id=key))
            assert [r["ids"] for r in rankings]==[["s001"],["s001"]]
            assert pool[0][0]=="s001.0000"


def test_duplicate_distractors_keep_distinct_positions():
    row=dict(question_id="q",question_type="multi-session",question_date="today",question="What?",
             haystack_dates=["1","2","3"],haystack_sessions=[[],[],[]],
             haystack_session_ids=["raw","raw","answer"],answer_session_ids=["answer"])
    task,gold=split_row(row,"D01")
    assert [s["id"] for s in task["sessions"]]==["s000","s001","s002"]
    assert gold["sessions"]==["s002"]
    with pytest.raises(ValueError):
        split_row(dict(row,answer_session_ids=["raw"]),"D01")


def test_session_metrics():
    got = retrieval(["noise","hit"],["hit","other"],5)
    assert got["any"] and not got["all"] and got["ndcg"]==0.5
    assert not retrieval([],["hit"],5)["any"]
    with pytest.raises(ValueError):
        retrieval(["a","a"],["a"],1)


def test_message_is_not_session():
    gold = [dict(task_id="q",category="t",sessions=["s"],turns=["s.2"])]
    trace = dict(task_id="q",stage="message",method="fixed",budget=256,tokens=100,
                 ids=["s.1"],pool=["s.1","s.2"])
    scores,metrics = evaluate([trace],gold)
    assert scores[0]["missing"]==["s.2"] and not scores[0]["absent_from_pool"]
    assert metrics[0]["any"]==0
    gold[0]["turns"]=[]
    assert evaluate([trace],gold)[1][0]["n"]==0


def test_multiple_evidence_groups():
    labels,fields=fact_labels([("a",1,"a"),("b",1,"b"),("c",1,"c")],[["1","2"],["2"]])
    assert labels["b"]["fields"]==fields and labels["c"]["fields"]==[]
    assert labels["a"]["group"]!=labels["b"]["group"]

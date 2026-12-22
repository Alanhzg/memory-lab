"""Evaluation boundary for LongMemEval_S. Only this module opens the labelled release."""
import json
from collections import defaultdict
from hashlib import sha256
from math import log2

from memory_lab.telemetry.files import digest, write_json, write_rows

SHA = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"
TYPES = ("single-session-user", "single-session-assistant", "single-session-preference",
         "temporal-reasoning", "knowledge-update", "multi-session")
SEED = 17


def sample(rows, n=5):
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        qid = row["question_id"]
        if qid in seen:
            raise ValueError("Duplicate question")
        seen.add(qid)
        if not qid.endswith("_abs"):
            groups[row["question_type"]].append(row)
    if set(groups) != set(TYPES) or any(len(g)<n for g in groups.values()):
        raise ValueError("Invalid strata")
    def key(row):
        return sha256(f"{SEED}:{row['question_id']}".encode()).digest()
    return [r for t in TYPES for r in sorted(groups[t],key=key)[:n]]


def split_row(row, alias):
    sessions, wanted, turns = [], [], []
    ids = row["haystack_session_ids"]
    # Distractor IDs may repeat. Preserve each occurrence under its positional alias.
    if any(ids.count(s) != 1 for s in row["answer_session_ids"]):
        raise ValueError("Invalid session anchors")
    for i,(source,date,history) in enumerate(zip(ids,row["haystack_dates"],row["haystack_sessions"],strict=True)):
        sid = f"s{i:03}"
        if source in row["answer_session_ids"]:
            wanted.append(sid)
        clean = []
        for j,msg in enumerate(history):
            tid = f"{sid}.{j:04}"
            if msg.get("has_answer") is True:
                turns.append(tid)
            clean.append(dict(id=tid,role=msg["role"],content=msg["content"]))
        sessions.append(dict(id=sid,date=date,messages=clean))
    if not wanted:
        raise ValueError("No evidence sessions")
    task = dict(task_id=alias,query=row["question"],date=row["question_date"],sessions=sessions)
    gold = dict(task_id=alias, question_id=row["question_id"], category=row["question_type"],
                sessions=wanted, turns=turns)
    return task,gold


def prepare(path,out):
    if digest(path) != SHA:
        raise ValueError("LongMemEval_S checksum mismatch")
    rows = json.loads(path.read_bytes())
    if len(rows) != 500:
        raise ValueError("Incomplete release")
    selected = sample(rows)
    pairs = [split_row(row, f"D{i:02}") for i,row in enumerate(selected,1)]
    write_json(out/"split.json", [dict(task_id=g["task_id"],question_id=g["question_id"],
                                      category=g["category"]) for _,g in pairs])
    write_rows(out/"gold.jsonl",[g for _,g in pairs])
    return [t for t,_ in pairs]


def retrieval(ids, wanted, k):
    # Match the release's eval_utils.py discount (the first two ranks have equal weight).
    if not wanted or len(set(ids)) != len(ids):
        raise ValueError("Invalid ranking or gold")
    relevant = set(wanted)
    hits = relevant.intersection(ids[:k])
    def weight(rank):
        return 1 / log2(max(2,rank))
    score = sum(weight(i) for i,v in enumerate(ids[:k],1) if v in relevant)
    best = sum(weight(i) for i in range(1,min(k,len(relevant))+1))
    return dict(any=bool(hits),all=hits==relevant,ndcg=score/best,
                missing=sorted(relevant-hits))


def evaluate(traces, gold):
    answers = {g["task_id"]:g for g in gold}
    results = []
    for row in traces:
        g = answers[row["task_id"]]
        if row["stage"] == "session":
            for k in (1,5,10):
                results.append(dict(task_id=g["task_id"],category=g["category"],method=row["method"],
                                    k=k,**retrieval(row["ids"],g["sessions"],k)))
        else:
            ids = row["ids"]
            selected = set(ids)
            # Session provenance alone does not prove an answer-bearing turn survived.
            marked = set(g["turns"])
            results.append(dict(task_id=g["task_id"],category=g["category"],method=row["method"],
                                budget=row["budget"],tokens=row["tokens"],
                                any=bool(marked & selected) if marked else None,
                                all=marked <= selected if marked else None,
                                missing=sorted(marked-selected),
                                absent_from_pool=sorted(marked-set(row["pool"]))))
    groups = defaultdict(list)
    for r in results:
        groups[r["method"],r.get("budget",r.get("k"))].append(r)
    metrics = []
    for (method,limit),group in groups.items():
        if sorted(r["task_id"] for r in group)!=sorted(answers):
            raise ValueError("Incomplete or duplicated results")
        valid = [r for r in group if r["all"] is not None]
        metric = dict(method=method,limit=limit,n=len(valid),any=sum(r["any"] for r in valid),
                      all=sum(r["all"] for r in valid))
        if "ndcg" in group[0]:
            metric["ndcg"] = sum(r["ndcg"] for r in valid)/len(valid)
        else:
            metric["mean_tokens"] = sum(r["tokens"] for r in group)/len(group)
        metrics.append(metric)
    return results,metrics

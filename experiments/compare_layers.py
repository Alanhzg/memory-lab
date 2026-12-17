"""Stage two compares read-only pools under independent evidence budgets."""
from memory_lab.telemetry.events import Recorder, emit, span
import argparse
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns
from uuid import uuid4

from evaluation.layered import evaluate, report
from experiments.layered import DATA
from memory_lab.adapters.local import offline_model
from memory_lab.retrieval.budget import select, validate
from memory_lab.retrieval.layered import load_events, ranked, views
from memory_lab.telemetry.files import digest, read_rows, source_digest, write_json, write_rows


def compare(folder, *, stress=False, capture=False, publish=True):
    meta = json.loads((folder/"manifest.json").read_bytes())
    if meta["status"] != "ready" or digest(folder/"labels.jsonl") != meta["labels_sha256"]:
        raise ValueError("Incomplete or changed labels")
    for name, value in meta["data_sha256"].items():
        if digest(DATA/name) != value:
            raise ValueError("Input differs from annotation run")
    out = Path("runs") / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid4().hex[:8])
    out.mkdir(parents=True)
    print(out, flush=True)
    if stress:
        meta["config"]["budgets"] = [64, 128]
    meta["stress"] = stress
    meta.update(run_id=out.name, annotation_run=meta["run_id"], annotation_code=meta["source_sha256"],
                source_sha256=source_digest(), status="started", shared_calls=meta["model_calls"],
                model_calls=dict(write=0, query=0, background=0, retries=0))
    recorder = Recorder(out, capture=capture, trace_id=meta.get("trace_id"))
    meta.update(trace_id=recorder.trace_id, capture_synthetic=capture)
    write_json(out/"manifest.json", meta)
    config = meta["config"]
    tasks = read_rows(DATA/"tasks.jsonl")
    annotations = read_rows(folder/"labels.jsonl")
    traces, pools = [], {}
    with recorder, closing(sqlite3.connect(out/"memory.sqlite")) as db, offline_model(config.get("tokenizer", config["model"])) as (api, sha):
        if sha != meta.get("tokenizer_digest", meta["model_digest"]):
            raise ValueError("Tokenizer model differs")
        emit("comparison.input", annotation_run=meta["annotation_run"],
             labels_sha256=meta["labels_sha256"], tokenizer_digest=sha, model_digest=meta["model_digest"])
        load_events(db, read_rows(DATA/"records.jsonl"))
        db.execute("PRAGMA query_only=ON")
        for task, row in zip(tasks, annotations, strict=True):
            tid = task["task_id"]
            if row["task_id"] != tid:
                raise ValueError("Task order mismatch")
            with span("retrieval", task_id=tid):
                evidence = pools[tid] = views(db, task, now=1)
                pool = tuple(ranked(evidence, task))
                emit("annotation.loaded", labels=row["labels"])
            layers = {key:v["layer"] for key,v in evidence.items()}
            validate(pool, row["labels"], task["fields"])
            for budget in config["budgets"]:
                for strategy in config["strategies"]:
                    start = perf_counter_ns()
                    with span("selection", task_id=tid, strategy=strategy, budget=budget, k=config["top_k"]):
                        ids, used = select(pool, row["labels"], strategy, config["top_k"], budget,
                                           api.count, layers=layers, fields=task["fields"])
                    ns = perf_counter_ns()-start
                    context = "\n".join(f"[{key}@v{evidence[key]['version']}] {evidence[key]['text']}"
                                        for key in ids)
                    if used > budget or api.count(context) != used:
                        raise ValueError("Context budget mismatch")
                    traces.append(dict(run_id=out.name, task_id=tid, strategy=strategy, budget=budget,
                                       candidates=[key for key,_,_ in pool], selected_ids=ids,
                                       tokens=used, selection_ns=ns, layers=[layers[k] for k in ids],
                                       source_ids=[evidence[k]["source"] for k in ids],
                                       revisions=[evidence[k]["revision"] for k in ids]))
        write_rows(out/"trace.jsonl", traces)
        metrics, details, gold_hash = evaluate(traces, pools, DATA/"gold.jsonl")
    write_json(out/"metrics.json", metrics)
    write_rows(out/"failures.jsonl", [r for r in details if r["missing"]])
    meta["data_sha256"]["gold.jsonl"] = gold_hash
    meta["status"] = "complete"
    write_json(out/"manifest.json", meta)
    page = report(out, tasks, metrics, details, pools)
    (out/"report.md").write_text(page, encoding="utf8")
    filename = "layered-stress.md" if stress else "layered.md"
    if publish:
        Path("reports", filename).write_text(page, encoding="utf8")
    print(len(traces), "traces")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("annotations", type=Path)
    parser.add_argument("--stress", action="store_true")
    parser.add_argument("--capture-synthetic", action="store_true")
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()
    compare(args.annotations, stress=args.stress, capture=args.capture_synthetic, publish=not args.local_only)

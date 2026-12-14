import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from platform import python_version
from uuid import uuid4

from evaluation.scoring import evaluate
from memory_lab.memory.store import ingest
from memory_lab.retrieval.rank import retrieve
from memory_lab.telemetry.files import digest, read_rows, source_digest, write_json, write_rows


def replay(fixtures, top_k, runs=Path("runs")):
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    output = runs / run_id
    output.mkdir(parents=True)
    records = fixtures / "records.jsonl"
    tasks = fixtures / "tasks.jsonl"
    traces = []
    with closing(sqlite3.connect(output / "memory.sqlite")) as db:
        count = ingest(db, read_rows(records))
        for task in read_rows(tasks):
            trace, snippets = retrieve(db, task, top_k)
            traces.append({"run_id": run_id, **trace})
            print(task["task_id"])
            for rid, version, text in snippets:
                print(f"[{rid}@v{version}] {text}")
    write_rows(output / "trace.jsonl", traces)
    metrics, failures, gold_hash = evaluate(traces, fixtures / "gold.jsonl")
    write_json(output / "manifest.json", {
        "run_id": run_id, "python": python_version(), "source_sha256": source_digest(),
        "data_sha256": {records.name: digest(records), tasks.name: digest(tasks),
                        "gold.jsonl": gold_hash},
        "config": {"top_k": top_k, "strategy": "distinct_terms_v1", "seed": 0,
                   "mode": "offline", "model": None},
        "model_calls": {"write": 0, "query": 0, "background": 0, "retries": 0},
        "record_count": count,
    })
    write_json(output / "metrics.json", metrics)
    write_rows(output / "failures.jsonl", failures)
    print(output, metrics)
    return output

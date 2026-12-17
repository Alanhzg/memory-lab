from memory_lab.telemetry.events import Recorder, emit, protected, span
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from platform import python_version
from uuid import uuid4

from evaluation.scoring import evaluate
from memory_lab.adapters.context import Characters, assemble
from memory_lab.memory.store import ingest
from memory_lab.retrieval.rank import retrieve
from memory_lab.telemetry.files import digest, read_rows, source_digest, write_json, write_rows


def replay(fixtures, top_k, runs=Path("runs"), *, config=None, tokenizer=None, model=None):
    if config and (config["top_k"] != top_k or config["strategy"] != "distinct_terms_v1"):
        raise ValueError("Unsupported ranking configuration")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    output = runs / run_id
    output.mkdir(parents=True)
    records = fixtures / "records.jsonl"
    tasks = fixtures / "tasks.jsonl"
    traces = []
    with Recorder(output):
        with closing(sqlite3.connect(output / "memory.sqlite")) as db:
            count = ingest(db, read_rows(records))
            for task in read_rows(tasks):
                with span("retrieval", task_id=task["task_id"], query=protected(task.get("query",""))):
                    trace, snippets = retrieve(db, task, top_k)
                    if config:
                        assemble(trace, snippets, task, config, tokenizer or Characters(), model)
                    emit("retrieval.result", result=trace)
                    traces.append({"run_id": run_id, **trace})
                if not config:
                    print(task["task_id"])
                    for rid, version, text in snippets:
                        print(f"[{rid}@v{version}] {text}")
        write_rows(output / "trace.jsonl", traces)
        metrics, failures, gold_hash = evaluate(traces, fixtures / "gold.jsonl")
        emit("evaluation.replay", metrics=metrics, failures=failures)
    write_json(output / "manifest.json", {
        "run_id": run_id, "python": python_version(), "source_sha256": source_digest(),
        "data_sha256": {records.name: digest(records), tasks.name: digest(tasks),
                        "gold.jsonl": gold_hash},
        "config": config or {"top_k": top_k, "strategy": "distinct_terms_v1", "seed": 0,
                   "mode": "offline", "model": None},
        "model_calls": {"write": 0, "query": sum(t.get("calls", 0) for t in traces),
                        "background": 0, "retries": sum(max(0, t.get("calls", 0)-1) for t in traces)},
        "record_count": count,
    })
    write_json(output / "metrics.json", metrics)
    write_rows(output / "failures.jsonl", failures)
    print(output, "mean_coverage", metrics["mean_coverage"])
    return output

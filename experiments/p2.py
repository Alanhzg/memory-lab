"""Development smoke test only. No gold is visible to any selector."""
from memory_lab.telemetry.events import Recorder, emit, span
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from time import perf_counter_ns
from uuid import uuid4

from evaluation.scoring import evaluate
from memory_lab.adapters.local import offline_model
from memory_lab.memory.store import ingest
from memory_lab.retrieval.budget import select, validate
from memory_lab.retrieval.rank import retrieve
from memory_lab.telemetry.files import digest, read_rows, source_digest, write_json, write_rows

DATA = Path("data/p2-dev")
CONFIG = Path("configs/p2-dev.json")


def prepare(db, model, config, tasks):
    pools = []
    for task in tasks:
        with span("annotation", task_id=task["task_id"]):
            base, pool = retrieve(db, task, len_records(db))
            annotations = model.label(task, pool, config)
            validate(pool, annotations, task["fields"])
            emit("annotation.loaded", labels=annotations)
            pools.append((base, tuple(pool), annotations))
    return pools


def len_records(db):
    return max(1, db.execute("select count(*) from evidence").fetchone()[0])


def run():
    config = json.loads(CONFIG.read_bytes())
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    out = Path("runs") / run_id
    out.mkdir(parents=True)
    print(out, flush=True)
    traces, failures, metrics = [], [], []
    manifest = dict(run_id=run_id, source_sha256=source_digest(), config=config, status="started",
                    data_sha256={n:digest(DATA/n) for n in ("records.jsonl","tasks.jsonl")})
    write_json(out/"manifest.json", manifest)
    with Recorder(out), closing(sqlite3.connect(out/"memory.sqlite")) as db, offline_model(config["model"]) as (model, sha):
        manifest["model_digest"] = sha
        ingest(db, read_rows(DATA/"records.jsonl"))
        try:
            pools = prepare(db, model, config, read_rows(DATA/"tasks.jsonl"))
        except Exception as exc:
            manifest.update(status="failed", error=type(exc).__name__)
            raise
        finally:
            manifest.update(model_calls=dict(write=0, query=model.calls, retries=0, background=0),
                            label_usage=model.usage)
            write_json(out/"manifest.json", manifest)
        write_rows(out/"labels.jsonl", [dict(task_id=t["task_id"], labels=l) for t,_,l in pools])
        count = lru_cache(maxsize=2048)(model.count)
        for budget in config["budgets"]:
            for strategy in config["strategies"]:
                group = []
                for base, pool, labels in pools:
                    start = perf_counter_ns()
                    with span("selection", task_id=base["task_id"], strategy=strategy, budget=budget):
                        ids, used = select(pool, labels, strategy, config["top_k"], budget, count)
                        group.append({**base, "run_id":run_id, "strategy":strategy, "budget":budget,
                                      "selected_ids":ids, "context_ids":ids, "tokens":used,
                                      "selection_ns":perf_counter_ns()-start})
                traces.extend(group)
        write_rows(out/"trace.jsonl", traces)
        for budget in config["budgets"]:
            for strategy in config["strategies"]:
                key = dict(strategy=strategy, budget=budget)
                group = [t for t in traces if t["budget"] == budget and t["strategy"] == strategy]
                scores, misses, gold_hash = evaluate(group, DATA/"gold.jsonl")
                emit("evaluation.dev", **key, scores=scores, failures=misses)
                metrics.append({**key, **scores})
                failures.extend({**key, **f} for f in misses)
    manifest["data_sha256"]["gold.jsonl"] = gold_hash
    manifest["status"] = "complete"
    write_json(out/"manifest.json", manifest)
    write_json(out/"metrics.json", metrics)
    write_rows(out/"failures.jsonl", failures)
    print(len(traces), "traces", model.calls, "local calls")
    return out


if __name__ == "__main__":
    run()

"""Stage one freezes authorized evidence and automatic labels, without reading answers."""
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns
from uuid import uuid4

from memory_lab.adapters.local import offline_model
from memory_lab.retrieval.layered import load_events, views, ranked, annotate
from memory_lab.telemetry.files import digest, read_rows, source_digest, write_json, write_rows

DATA = Path("data/layered")
CONFIG = Path("configs/layered.json")


def freeze():
    out = Path("runs") / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid4().hex[:8])
    out.mkdir(parents=True)
    print(out, flush=True)
    config = json.loads(CONFIG.read_bytes())
    meta = dict(run_id=out.name, config=config, status="started", source_sha256=source_digest(),
                data_sha256={p:digest(DATA/p) for p in ("records.jsonl","tasks.jsonl")})
    write_json(out/"manifest.json", meta)
    labels = []
    with closing(sqlite3.connect(out/"memory.sqlite")) as db, offline_model(config["model"]) as (api, sha):
        meta["model_digest"] = sha
        load_events(db, read_rows(DATA/"records.jsonl"))
        try:
            for task in read_rows(DATA/"tasks.jsonl"):
                start = perf_counter_ns()
                pool = ranked(views(db, task, now=1), task)
                read_ns = perf_counter_ns()-start
                start = perf_counter_ns()
                predictions = annotate(api, pool, task, config)
                labels.append(dict(task_id=task["task_id"], labels=predictions,
                                   read_ns=read_ns, label_ns=perf_counter_ns()-start))
                write_rows(out/"labels.jsonl", labels)
                print(task["task_id"], len(pool), flush=True)
            meta["status"] = "ready"
            meta["labels_sha256"] = digest(out/"labels.jsonl")
        except Exception as exc:
            meta.update(status="failed", error=type(exc).__name__)
            raise
        finally:
            meta.update(model_calls=dict(write=0, query=api.calls, background=0, retries=0),
                        label_usage=api.usage)
            write_json(out/"manifest.json", meta)
    return out


if __name__ == "__main__":
    freeze()

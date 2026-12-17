"""Stage one freezes authorized evidence and automatic labels, without reading answers."""
import argparse
from memory_lab.telemetry.events import Recorder, emit, protected, span
import json
import sqlite3
from contextlib import closing, nullcontext
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns
from uuid import uuid4

from memory_lab.adapters.local import offline_model, model_files
from memory_lab.adapters.vllm import Vllm
from memory_lab.retrieval.layered import load_events, views, ranked, annotate
from memory_lab.telemetry.files import digest, read_rows, source_digest, write_json, write_rows

DATA = Path("data/layered")
CONFIG = Path("configs/layered.json")


def freeze(*, capture=False, server=None, model=None, local_model=None):
    if local_model and (server or model):
        raise ValueError("Choose local or server annotation")
    if bool(server) != bool(model):
        raise ValueError("Specify both server and model")
    out = Path("runs") / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid4().hex[:8])
    out.mkdir(parents=True)
    print(out, flush=True)
    config = json.loads(CONFIG.read_bytes())
    meta = dict(run_id=out.name, config=config, status="started", source_sha256=source_digest(),
                data_sha256={p:digest(DATA/p) for p in ("records.jsonl","tasks.jsonl")})
    if server:
        tokenizer = config["model"]
        config.update(model=model, tokenizer=tokenizer, backend="vllm-completions")
        meta["tokenizer_digest"] = model_files(tokenizer)[1]
        provider = nullcontext((Vllm(server, model), None))
    else:
        if local_model:
            tokenizer = config["model"]
            config.update(model=local_model, tokenizer=tokenizer, backend="llama.cpp")
            meta["tokenizer_digest"] = model_files(tokenizer)[1]
        provider = offline_model(config["model"])
    labels = []
    recorder = Recorder(out, capture=capture)
    meta.update(trace_id=recorder.trace_id, capture_synthetic=capture)
    write_json(out/"manifest.json", meta)
    with recorder, closing(sqlite3.connect(out/"memory.sqlite")) as db, provider as (api, sha):
        meta["model_digest"] = sha
        meta["runtime"] = getattr(api,"runtime",None)
        print(meta["runtime"], flush=True)
        emit("model.ready", model=config["model"], digest=sha, context_limit=None if server else 4096, reasoning=None if server else False)
        load_events(db, read_rows(DATA/"records.jsonl"))
        try:
            for task in read_rows(DATA/"tasks.jsonl"):
                with span("annotation", task_id=task["task_id"], query=protected(task["query"]),
                          fields=task["fields"], scope=protected(task["user"]+"/"+task["project"])):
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture-synthetic", action="store_true")
    parser.add_argument("--server", help="Opt in to sending synthetic candidates to an HTTP server")
    parser.add_argument("--model")
    parser.add_argument("--local-model", help="Ollama tag for local annotation only")
    args = parser.parse_args()
    freeze(capture=args.capture_synthetic, server=args.server, model=args.model, local_model=args.local_model)

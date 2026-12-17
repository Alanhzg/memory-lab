"""Post-hoc feasibility checks only. Never supplies labels to retrieval."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from memory_lab.adapters.local import offline_model
from memory_lab.telemetry.files import digest, read_rows, source_digest, write_json, write_rows


def verify(folder):
    meta = json.loads((folder/"manifest.json").read_bytes())
    tasks = json.loads((folder/"audit.json").read_bytes())
    scores = {}
    for event in read_rows(folder/"events.jsonl"):
        if event["operation"] == "evaluation.result":
            answers = event["data"]["support"]
            if scores.setdefault(event["task_id"], answers) != answers:
                raise ValueError("Inconsistent evidence across budgets")
    out = Path("runs")/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-")+uuid4().hex[:8])
    out.mkdir(parents=True)
    results = []
    config = meta["config"]
    with offline_model(config.get("tokenizer", config["model"])) as (api, sha):
        if sha != meta.get("tokenizer_digest", meta["model_digest"]):
            raise ValueError("Different tokenizer")
        for task in tasks:
            pool = task["candidates"]
            support = scores[task["task_id"]]
            if task["issues"] or any(c["issues"] for c in task["choices"]):
                raise ValueError("Resolve audit warnings before checking feasibility")
            def line(key):
                row = pool[key]
                text = row["body"]["text"]
                if text is None:
                    raise ValueError("Requires synthetic capture")
                return f"[{key}@v{row['version']}] {text}"
            costs = {key:api.count(line(key)) for key in pool}
            # A witness of feasibility, not a claim of global optimality.
            selected = list(dict.fromkeys(min(keys, key=costs.get) for keys in support.values() if keys))
            tokens = api.count("\n".join(map(line,selected)))
            row = dict(task_id=task["task_id"], selected=selected, tokens=tokens,
                       supported=[field for field, keys in support.items() if set(keys) & set(selected)],
                       required=len(support), costs=costs)
            results.append(row)
            print(row["task_id"], selected, tokens, row["supported"])
        calls = api.tokenizer_calls
    write_json(out/"manifest.json",dict(run_id=out.name, parent=folder.name, tokenizer_digest=sha,
               source_sha256=source_digest(), config=meta["config"], tokenizer_calls=calls,
               model_calls=dict(write=0,query=0,background=0,retries=0),
               data_sha256={p:digest(folder/p) for p in ("events.jsonl","audit.json")}))
    write_rows(out/"trace.jsonl",results)
    failures = [r for r in results if len(r["supported"]) != r["required"]]
    write_rows(out/"failures.jsonl",failures)
    write_json(out/"metrics.json", {b:sum(r not in failures and r["tokens"] <= b for r in results)
                                   for b in meta["config"]["budgets"]})
    print(out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    verify(parser.parse_args().folder)

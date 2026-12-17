"""Offline chronological P1 replay. Only the evaluator has access to labels."""
from memory_lab.telemetry.events import Recorder, emit, protected, span
import json
import sqlite3
from html import escape
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from platform import python_version
from time import perf_counter_ns
from uuid import uuid4

from evaluation.personal import evaluate_personal
from memory_lab.memory.personal import Diary
from memory_lab.telemetry.files import digest, read_rows, source_digest, write_json, write_rows

DATA = Path("data/personal")


def simulate(db, records, tasks):
    diary = Diary(db)
    events = sorted(records + tasks, key=lambda e: (e["at"], "query" in e))
    writes, results = [], []
    for event in events:
        if "query" not in event:
            with span("diary.write", source=event["id"], at=event["at"], body=protected(event["text"])):
                writes.append(diary.apply(event))
                emit("diary.written", result=writes[-1])
            continue
        start = perf_counter_ns()
        with span("diary.ask", task_id=event["task_id"], at=event["at"], query=protected(event["query"])):
            result = diary.ask(event)
            emit("diary.answer", answer=protected(result["answer"]), mode="rules",
                 outcome=result["status"], sources=result["sources"], cards=result["cards"],
                 proposals=result["candidate_ids"], states=result["states"])
        result["query_ns"] = perf_counter_ns() - start
        results.append(result)
    return writes, results


def run(runs=Path("runs"), reports=Path("reports/p15"), *, data=DATA,
        title="小林的十一月", command="experiments.personal"):
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    output = runs / run_id
    output.mkdir(parents=True)
    records = read_rows(data / "records.jsonl")
    tasks = read_rows(data / "tasks.jsonl")
    with Recorder(output):
        with closing(sqlite3.connect(output / "memory.sqlite")) as db:
            writes, results = simulate(db, records, tasks)
        trace = [dict(run_id=run_id, sent_ids=[], used_ids=None, cited_ids=None,
                      **{k:v for k,v in r.items() if k not in ("answer","timeline","matches")}) for r in results]
        write_rows(output / "trace.jsonl", trace)
        write_rows(output / "writes.jsonl", writes)
        metrics, failures, details, gold_hash = evaluate_personal(results, writes, data / "gold.jsonl")
        for detail in details:
            with span("evaluation", task_id=detail["task_id"]):
                emit("evaluation.personal", problems=detail["problems"], expected_sources=detail["sources"])
    hashes = {name: digest(data / name) for name in ("records.jsonl", "tasks.jsonl")}
    hashes["gold.jsonl"] = gold_hash
    manifest = dict(run_id=run_id, dataset=data.name, python=python_version(), source_sha256=source_digest(),
                    data_sha256=hashes, channels=Counter(r["channel"] for r in records),
                    config=dict(seed=0, policy="personal-rules-v2", model=None, prompt=None,
                                proposal_hours=72, card_hours=168, model_budget=0),
                    model_calls=dict(write=0, query=0, background=0, retries=0))
    write_json(output / "manifest.json", manifest)
    write_json(output / "metrics.json", metrics)
    write_rows(output / "failures.jsonl", failures)
    reports.mkdir(parents=True, exist_ok=True)
    cases = [{**task, **result, **label} for task, result, label in zip(tasks, results, details, strict=True)]
    # Keep actual evidence separate from the expected IDs.
    actions = {w["id"]:w["action"] for w in writes}
    for case, result in zip(cases, results, strict=True):
        case["actual_sources"] = result["sources"]
        case["actual_status"] = result["status"]
        if case["problems"]:
            if any(actions.get(ref) == "archive" for ref in case["sources"]):
                case["diagnosis"] = "写入时只保存了这条消息的原文，没有更新事项。"
            elif case["sources"] and not result["matches"]:
                case["diagnosis"] = "记录已写入，提问时没有匹配到对应的事项名称。"
    payload = dict(cases=cases, metrics=metrics, run=run_id, records=records)
    template = Path("experiments/review.html").read_text(encoding="utf8")
    template = template.replace("小林的十一月", escape(title))
    page = template.replace("__PAYLOAD__", json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c"))
    rows = []
    for c in cases:
        expected = "、".join(c["expected"]) + (f"（{c['proposal']}待确认）" if c["proposal"] else "")
        values = [c["at"][5:10], c["query"], expected, c["answer"], "、".join(c["problems"]) or "通过"]
        rows.append("<tr>" + "".join(f"<td>{escape(v)}</td>" for v in values) + "</tr>")
    page = page.replace("__STATIC_ROWS__", "".join(rows))
    (reports / "personal.html").write_text(page, encoding="utf-8-sig")
    md = [f"# {title} · 个人记忆验收", "", f"运行 `{run_id}`。规则检查通过 {metrics['passed']}/{len(tasks)}。"
          "逐题核对事项状态、来源、关键词和待确认提议。未测试自然语言生成或真实提醒投递。",
          "", f"在项目根目录执行 `uv run python -m {command}`。", "",
          "|日期|问题|预期要点|实际返回|检查|", "|---|---|---|---|---|"]
    for c in cases:
        expected = "、".join(c["expected"]) + (f"（{c['proposal']}待确认）" if c["proposal"] else "")
        md.append("|" + "|".join([c["at"][5:10], c["query"], expected, c["answer"].replace("\n","<br>"),
                                   "、".join(c["problems"]) or "通过"]) + "|")
    (reports / "personal.md").write_text("\n".join(md)+"\n", encoding="utf8")
    print(output, metrics, reports / "personal.html")
    return output


if __name__ == "__main__":
    run()

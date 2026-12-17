"""Offline inspection of layered events. Never imports a model or reads gold."""
import argparse
import json
from collections import defaultdict
from hashlib import sha256
from html import escape
from pathlib import Path

from memory_lab.telemetry.files import read_rows, write_json

NAMES = {"gap":"按缺口", "dedup":"去重", "fixed":"固定排序"}
REASONS = dict(no_gain="预测没有新增字段", duplicate_text="正文重复", duplicate_group="判为同组",
               budget="超过预算", selected="选入", lower_rank="其他材料优先",
               unvisited="尚未检查", top_k="条数已满")


def stream(folder, trace_id):
    events = read_rows(folder/"events.jsonl")
    for i, event in enumerate(events, 1):
        if (event["seq"] != i or event["run_id"] != folder.name
                or event["trace_id"] != trace_id or event["schema"] != 1):
            raise ValueError(f"运行标识或事件序号不一致 {folder.name} #{i}")
    if not events or events[-1]["operation"] != "run.end" or events[-1]["status"] != "ok":
        raise ValueError(f"运行未正常结束，请检查 {folder}/events.jsonl")
    return events


def check_pool(old, current, restored, labels):
    issues = []
    def index(pool):
        return {r["id"]:(r["version"], r["revision"], r["body"]["sha256"]) for r in pool}
    if index(old) != index(current):
        issues.append("两阶段候选版本或正文不一致")
    if labels != {r["id"]:dict(fields=r["fields"], group=r["group"]) for r in restored}:
        issues.append("规则输出与读取的标注不一致")
    return issues


def inspect_choice(pool, labels, rounds, context, score):
    issues = []
    ids = context["selected"]
    picked = [r["id"] for step in rounds for r in step["candidates"] if r["reason"] == "selected"]
    if ids != picked or ids != score["selected"] or not set(ids) <= pool.keys():
        issues.append("选择、上下文与评分编号不一致")
    if context["tokens"] > score["budget"]:
        issues.append("上下文超过预算")
    if all(k in pool and pool[k]["body"]["text"] is not None for k in ids):
        text = "\n".join(f"[{k}@v{pool[k]['version']}] {pool[k]['body']['text']}" for k in ids)
        if sha256(text.encode()).hexdigest() != context["body"]["sha256"]:
            issues.append("上下文与入选原文不一致")
    misses = []
    for field in score["missing"]:
        keys = score["support"][field]
        reasons = {}
        for k in keys:
            decisions = [r["reason"] for step in rounds for r in step["candidates"] if r["id"] == k]
            reasons[k] = decisions[-1] if decisions else "unvisited"
        if not keys:
            finding = "候选中没有符合评分条件的证据，需回查写入和权限"
        elif score["strategy"] == "gap" and not any(field in labels[k]["fields"] for k in keys):
            finding = "支持该项的材料均未标上该项"
        elif all(r == "budget" for r in reasons.values()):
            finding = "可用材料均超预算"
        elif field in context["predicted"]:
            finding = "策略认为已找到，评分未命中"
        else:
            finding = "有效材料未入选"
        misses.append(dict(field=field, finding=finding, reasons=reasons))
    return dict(strategy=score["strategy"], budget=score["budget"], issues=issues,
                misses=misses, context=context, rounds=rounds)


def check_memory(events, pool):
    """Compare current candidate anchors to decisions from the same retrieval span."""
    authorized = {(r,v) for e in events["store.authorize"] for r,v in e["data"]["allowed"]}
    current = {(r["source"],r["version"],r["revision"]) for e in events["memory.resolve"]
               for r in e["data"]["revisions"] if r["reason"] == "available" and r["state"] == "confirmed"}
    issues = []
    for k,c in pool.items():
        pair = c["source"],c["version"]
        if pair not in authorized:
            issues.append(f"{k} 不在授权清单中")
        elif (*pair,c["revision"]) not in current:
            issues.append(f"{k} 未绑定当前确认版本")
    return issues


def analyze(source, comparison):
    by_task = defaultdict(lambda: defaultdict(list))
    writes = defaultdict(list)
    scopes = {}
    for event in comparison:
        if event["operation"] in ("memory.transition.start", "memory.commit", "card.publish", "store.record"):
            info = event["data"]
            if "scope" in info:
                scopes[info["source"]] = info["scope"]["sha256"]
            writes[scopes.get(info["source"]),info["source"]].append(dict(event_id=event["event_id"],
                operation=event["operation"], **event["data"]))
    for event in source + comparison:
        if event["run_id"] == source[0]["run_id"] and event["component"] in ("store", "memory", "card"):
            continue
        if event["task_id"]:
            by_task[event["task_id"]][event["operation"]].append(event)
    tasks = []
    for tid, events in by_task.items():
        def data(op):
            return [e["data"] for e in events[op]]
        old, new = data("retrieval.rank")
        restored = data("annotation.restore")
        labels, = data("annotation.loaded")
        labels = labels["labels"]
        pool = {c["id"]:c for c in new["candidates"]}
        issues = check_pool(old["candidates"], new["candidates"], restored, labels)
        issues.extend(check_memory(events, pool))
        mapping, = data("annotation.map")
        response, = data("model.response")
        if response["truncated"] or response["limit"] or response["stop"] == "limit":
            issues.append("模型报告输入或输出截断")
        raw = json.loads(response["output"]["text"]) if response["output"]["text"] else None
        prompt = data("model.call.start")[0]["prompt"]["text"]
        records = None
        if prompt:
            payload = prompt.split("<|im_start|>user\n", 1)[1]
            records = json.JSONDecoder().raw_decode(payload)[0]["records"]
        for row in restored:
            short = row["input_id"]
            if records is not None and (short not in records or
                    sha256(records[short].encode()).hexdigest() != pool[row["id"]]["body"]["sha256"]):
                issues.append(f"{row['id']} 与请求中的材料不一致")
            if mapping["mapping"].get(row["id"]) != short or (raw is not None and
                    raw.get(short) != dict(fields=row["predicted"], group=row["group"])):
                issues.append(f"{row['id']} 编号还原或字段不一致")
        scores = {(r["strategy"],r["budget"]):r for r in data("evaluation.result")}
        choices = []
        for start in events["selection.start"]:
            key = start["data"]
            def children(op):
                return [e["data"] for e in events[op] if e["span_id"] == start["span_id"]]
            ctx, = children("selection.context")
            score = scores.pop((key["strategy"], key["budget"]))
            choices.append(inspect_choice(pool, labels, children("selection.round"), ctx, score))
        if scores or not choices:
            raise ValueError("选择与评分数量不匹配")
        support = score["support"]
        for row in restored:
            expected = {f for f,keys in support.items() if row["id"] in keys}
            row.update(missed=sorted(expected-set(row["fields"])),
                       extra=sorted(set(row["fields"])-expected))
        allowed = {r for e in data("store.authorize") for r,_ in e["allowed"]}
        scope = data("store.authorize")[0]["scope"]["sha256"]
        memory = dict(writes={r:writes[scope,r] for r in sorted(allowed)}, revisions=data("memory.resolve"),
                      cards=data("card.check"), excluded=data("store.excluded"))
        tasks.append(dict(memory=memory, task_id=tid, query=new["query"]["text"], issues=issues,
                          candidates=pool, labels=restored, choices=choices,
                          prompt=prompt, response=response, refs=[e["event_id"] for e in events["model.response"]]))
    return tasks


def render(tasks, folder):
    def show(value):
        return escape(str(value))
    def names(values):
        return show("、".join(values) or "无")
    def dump(obj):
        return "<pre>"+show(json.dumps(obj, ensure_ascii=False, indent=2))+"</pre>"
    page = ["""<!doctype html><html lang="zh"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>证据去向</title>
    <style>body{max-width:830px;margin:3em auto;padding:0 18px;font:16px/1.8 system-ui;color:#21333b}
    h1,h2{line-height:1.45}small{color:#536774}summary{cursor:pointer;padding:9px 0}
    details{border-top:1px solid #ddd}details details{margin-left:16px}b{color:#994420}
    pre,blockquote{background:#f3f6f6;padding:14px;white-space:pre-wrap;overflow-wrap:anywhere;margin:8px 0}
    section{margin-bottom:42px}pre{font-size:13px}</style><h1>哪些证据漏掉了？</h1>""",
            f"<small>{show(folder.name)} · 仅检查选材，未生成回答。先看最小预算下按缺口选择的结果。</small>"]
    for t in tasks:
        first = min((c for c in t["choices"] if c["strategy"] == "gap"), key=lambda c:c["budget"])
        page.append(f"<section><h2>{show(t['task_id'])}　{show(t['query'] or '正文未采集')}</h2>")
        warnings = set(t["issues"] + [i for c in t["choices"] for i in c["issues"]])
        if warnings:
            page.append("<b>需先核查日志　"+names(sorted(warnings))+"</b>")
        page.append(f"<p>{first['budget']} Token 预算，实际使用 {first['context']['tokens']}。"
                    f"遗漏 <b>{names([m['field'] for m in first['misses']])}</b></p>")
        for miss in first["misses"]:
            page.append(f"<p>{show(miss['field'])} · {show(miss['finding'])}</p>")
            for k,reason in miss["reasons"].items():
                row = next(r for r in t["labels"] if r["id"] == k)
                body = t["candidates"][k]["body"]["text"]
                page.append(f"<blockquote>{show(body or k)}<br><small>{show(k)} → 模型编号 {show(row['input_id'])}"
                            f" → 模型标为 {names(row['predicted'])} → 规则保留 {names(row['fields'])}"
                            f" → {show(REASONS[reason])}</small></blockquote>")
        page.append("<details><summary>逐轮查看所有策略与预算</summary>")
        for c in t["choices"]:
            page.append(f"<details><summary>{NAMES[c['strategy']]} · {c['budget']} Token · 遗漏 "
                        f"{names([m['field'] for m in c['misses']])}</summary>")
            for step in c["rounds"]:
                picks = [r["id"] for r in step["candidates"] if r["reason"] == "selected"]
                page.append(f"第 {step['step']} 轮　选入 {names(picks)}　预测还缺 {names(step['missing_after'])}<br>")
            page.append("<details><summary>查看候选、淘汰原因与完整上下文</summary>"+dump(c)+"</details></details>")
        page.append("</details><details><summary>查看写入、版本、卡片和候选排名</summary>"+
                    dump(t["memory"])+dump(t["candidates"])+"</details><details><summary>核对模型输入、原始返回与编号还原</summary>"+
                    dump({k:t[k] for k in ("refs","prompt","response","labels")})+"</details></section>")
    return "".join(page)+"</html>"


def audit(folder):
    meta = json.loads((folder/"manifest.json").read_bytes())
    source = folder.parent/meta["annotation_run"]
    if source.parent != folder.parent or meta["status"] != "complete":
        raise ValueError("需要已完成的分层对照目录")
    if not (source/"events.jsonl").is_file():
        raise ValueError("旧标注没有模型事件，请重新运行 experiments.layered")
    parents = stream(source, meta["trace_id"])
    children = stream(folder, meta["trace_id"])
    if parents[0]["data"]["capture_synthetic"] and not children[0]["data"]["capture_synthetic"]:
        raise ValueError("对照未开启合成正文采集，禁止复制上游正文")
    tasks = analyze(parents, children)
    write_json(folder/"audit.json", tasks)
    (folder/"audit.html").write_text(render(tasks, folder), encoding="utf-8-sig")
    print(folder/"audit.html", len(tasks), "tasks", sum(len(t["choices"]) for t in tasks), "choices")
    return tasks


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    audit(parser.parse_args().folder)

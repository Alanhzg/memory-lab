"""Run from the repository root with python -m experiments.baseline."""
import json
from collections import Counter
from html import escape
from pathlib import Path

from experiments.replay import replay
from experiments.lifecycle import walkthrough
from memory_lab.telemetry.files import digest, read_rows

DATA = Path("data/baseline")
CONFIG = Path("configs/baseline.json")
LOCK = Path("configs/baseline.lock.json")
LABEL = {"truncated": "Top-K 截断", "budget": "预算截断",
         "not_recalled": "未召回", "not_stored": "未入库或不可见"}


def load(path):
    return json.loads(path.read_bytes())


def verify(run, lock):
    manifest = load(run / "manifest.json")
    if lock != {**manifest["data_sha256"], CONFIG.name: digest(CONFIG)}:
        raise ValueError("Baseline inputs differ from the reviewed snapshot")


def render(run, reports):
    manifest = load(run / "manifest.json")
    config = manifest["config"]
    metrics = load(run / "metrics.json")
    failures = read_rows(run / "failures.jsonl")
    traces = read_rows(run / "trace.jsonl")
    tasks = {t["task_id"]: t for t in read_rows(DATA / "tasks.jsonl")}
    records = {r["id"]: r for r in read_rows(DATA / "records.jsonl")}
    counts = Counter(LABEL[f["reason"]] for f in failures)
    reasons = " · ".join(f"{k} {v}" for k, v in counts.items()) or "无遗漏"
    complete = sum(m["coverage"] == 1 for m in metrics["tasks"])
    missing = sum(not ids for m in metrics["tasks"] for ids in m["fields"].values())
    summary = (f'平均覆盖 {metrics["mean_coverage"]:.2%} · 完整覆盖 {complete}/{len(traces)} 题'
               f' · 缺少原始证据 {missing} 项')
    setup = (f'固定 Top-{config["top_k"]} · 证据预算 {config["budget"]} 字符（含引用）'
             f' · 种子 {config["seed"]} · 离线检索 · 模型生成、使用、引用和延迟未评测')
    md = ["# P1 跨周月报检索基线", "", summary, "", setup, "", f"按遗漏字段统计，{reasons}。",
          "", "逐题按有证据的字段计算覆盖率，再对各题取平均。无证据字段单列。"
          "同项目内按命中词数降序、ID 升序取前 K 条。30 个合成项目共享部分句式，不能外推实际效果。",
          "", f"运行目录 `runs/{run.name}/`。浏览器打开同目录下的 baseline.html 可逐条核查合成原文。",
          "", "```powershell", "uv sync --locked", "uv run pytest -q",
          "uv run python -m experiments.baseline", "```", "",
          "|任务|项目|覆盖|上下文 ID|遗漏或无证据|", "|---|---|---|---|---|"]
    cards, example = [], []
    for t, m in zip(traces, metrics["tasks"], strict=True):
        tid = t["task_id"]
        task = tasks[tid]
        misses = {f["field"]: LABEL[f["reason"]] for f in failures if f["task_id"] == tid}
        details, notes = [], []
        for field, ids in m["fields"].items():
            verdict = misses.get(field, "已覆盖" if ids else "无证据")
            details.append(f'{field} · {verdict}（{", ".join(ids) or "不计分"}）')
            if verdict != "已覆盖":
                notes.append(field + " " + verdict)
        fraction = f'{m["covered"]}/{m["required"]}'
        note = "，".join(notes) or "完整"
        md.append(f'|{tid}|{task["project"]}|{fraction}|{", ".join(t["context_ids"])}|{note}|')
        scores = {c["id"]: c["score"] for c in t["candidates"]}
        rows = []
        for rank, rid in enumerate([*scores, *sorted(set(t["stored_ids"]) - scores.keys())], 1):
            status = ("已装入" if rid in t["context_ids"] else "超预算" if rid in t["selected_ids"]
                      else "被截断" if rid in scores else "未召回")
            rows.append(f'<tr><td>{rank if rid in scores else "—"}</td><td>{escape(rid)}</td>'
                        f'<td>{scores.get(rid, 0)}</td><td>{status}</td>'
                        f'<td>{escape(records[rid]["text"])}</td></tr>')
        if misses and not example:
            example = ["", f"## {tid} 失败轨迹", "", "候选和得分依次为 " +
                       "、".join(f"{k}（{v}）" for k,v in scores.items()) + "。",
                       "", "装入上下文 " + "、".join(t["context_ids"]) + "。", "",
                       *["- " + d for d in details], "", "实际发送 0 条，使用与引用未知。"]
        kind = "miss" if misses else "ok"
        cards.append(f"""<details class="{kind}" {'open' if not cards else ''}>
<summary><b>{tid}　{escape(task['project'])}</b>　{fraction}　{escape(note)}</summary>
<section>{escape(task['query'])}<p>查询词　{escape(' · '.join(task['query_terms']))}</p>
<table><thead><tr><th>排名</th><th>ID</th><th>分</th><th>去向</th><th>合成原文</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table><p>{'<br>'.join(map(escape,details))}</p>
上下文 {t['context_size']} 字符 · 模型实收 0 条 · 使用和引用未知</section></details>""")
    reports.mkdir(exist_ok=True, parents=True)
    events = walkthrough()
    lifecycle = ["", "## 独立演示 · 事项与卡片（不计入 30 题）", "",
                 "|操作|当前状态|可读版本|卡片来源|", "|---|---|---|---|"]
    lifecycle.extend("|" + "|".join(row) + "|" for row in events)
    (reports / "baseline.md").write_text("\n".join(md + example + lifecycle) + "\n", encoding="utf8")
    steps = "".join("<tr><td>" + "</td><td>".join(row) + "</td></tr>" for row in events)
    page = f"""<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>P1 检索验收</title>
<style>body{{font:16px/1.75 system-ui;color:#193445;background:#f3f6f8;margin:auto;max-width:960px;padding:3vw}}
header{{background:#123849;color:white;padding:24px;border-radius:14px}}
h1{{font-size:clamp(21px,3vw,32px);margin:8px 0}}small{{color:#ace3da}}
details{{background:white;margin:10px 0;border-left:5px solid #138476;border-radius:6px}}
.miss{{border-color:#cc6517}}summary,section{{padding:14px;overflow:auto}}summary,label{{cursor:pointer}}
table{{width:100%;text-align:left;min-width:580px;border-collapse:collapse}}
td,th{{padding:6px;border-bottom:1px solid #dae2e7}}th{{background:#edf3f6}}
input:checked~.ok{{display:none}}input{{margin-top:24px}}</style>
<header><small>MEMORY LAB　/　P1　·　{run.name}</small><h1>跨周月报 · 证据覆盖</h1>
<strong>{summary}</strong><p>{reasons}</p>{setup}</header>
<section><b>L1 事项与 L2 卡片 · 独立演示，不计入检索指标</b>
<table><tr><th>操作</th><th>当前状态</th><th>可读版本</th><th>卡片来源</th></tr>{steps}</table></section>
<b>逐题核对</b>　有证据的字段按题计分，再取平均。橙色表示遗漏，绿色表示完整。<br>
<input type="checkbox" id="filter"><label for="filter"> 只看遗漏任务</label>　点击项目展开评分依据
{''.join(cards)}</html>"""
    (reports / "baseline.html").write_text(page, encoding="utf8")
    print(summary, reasons, reports / "baseline.html")


def baseline(runs=Path("runs"), reports=Path("reports")):
    config = load(CONFIG)
    run = replay(DATA, config["top_k"], runs, config=config)
    verify(run, load(LOCK))
    render(run, reports)
    return run


if __name__ == "__main__":
    baseline()

"""Independent source, literal evidence and quotation checks."""
from collections import defaultdict
from math import ceil
from statistics import mean

from memory_lab.telemetry.events import emit, span
from memory_lab.telemetry.files import digest, read_rows


def supports(field, expected, view, quote):
    return ((field != quote or view["layer"] == "L0")
            and view["source"] in expected["ids"] and expected["contains"] in view["text"])


def score_trace(trace, evidence, gold):
    misses = []
    for field, expected in gold["answers"].items():
        found = False
        for key in trace["selected_ids"]:
            view = evidence[key]
            if supports(field, expected, view, gold["quote"]):
                found = True
                break
        if not found:
            misses.append(field)
    total = len(gold["answers"])
    return dict(covered=total-len(misses), required=total, missing=misses,
                quote_hit=gold["quote"] not in misses, coverage=(total-len(misses))/total)


def evaluate(traces, pools, path):
    rows = read_rows(path)
    answers = {r["task_id"]:r for r in rows}
    if len(answers) != len(rows) or set(answers) != set(pools):
        raise ValueError("Gold and pools differ")
    groups = defaultdict(list)
    details = []
    for trace in traces:
        tid = trace["task_id"]
        detail = dict(trace, **score_trace(trace, pools[tid], answers[tid]))
        with span("evaluation", task_id=tid, strategy=trace["strategy"], budget=trace["budget"]):
            gold = answers[tid]
            support = {f:[k for k,v in pools[tid].items() if supports(f, e, v, gold["quote"])]
                       for f,e in gold["answers"].items()}
            emit("evaluation.result", support=support, missing=detail["missing"],
                 selected=trace["selected_ids"], strategy=trace["strategy"], budget=trace["budget"])
        details.append(detail)
        groups[trace["budget"], trace["strategy"]].append(detail)
    metrics = []
    for (budget, strategy), group in groups.items():
        if sorted(t["task_id"] for t in group) != sorted(answers):
            raise ValueError("Incomplete or repeated configuration")
        times = sorted(t["selection_ns"] for t in group)
        metrics.append(dict(budget=budget, strategy=strategy,
                            coverage=mean(t["coverage"] for t in group),
                            quote_hits=sum(t["quote_hit"] for t in group),
                            mean_tokens=mean(t["tokens"] for t in group),
                            selection_p95_ms=times[ceil(.95*len(times))-1]/1e6))
    return metrics, details, digest(path)


def report(out, tasks, metrics, details, pools):
    names = {"fixed":"固定", "dedup":"去重", "gap":"按缺口"}
    lines = ["# 分层检索试跑", "", f"运行 `{out.name}`，共 {len(tasks)} 个合成场景。每题检查四项，原话必须来自有效原文并逐字匹配。",
             "", "|预算|策略|平均找全比例|原话命中题数|平均 Token|选择耗时 P95（毫秒）|",
             "|---:|---|---:|---:|---:|---:|"]
    for m in metrics:
        lines.append(f"|{m['budget']}|{names[m['strategy']]}|{m['coverage']:.0%}|"
                     f"{m['quote_hits']}/{len(tasks)}|{m['mean_tokens']:.1f}|{m['selection_p95_ms']:.1f}|")
    lines += ["", "P95 仅含选择和本机分词请求，不含共享候选读取和字段判断。每组五次，P95 等于最大值。"
              "没有生成回答，原话命中只衡量证据是否选入。下表每格为命中项数及实际 Token。"]
    for task in tasks:
        lines += ["", "## "+task["project"], "", task["query"], "",
                  "|预算|固定|去重|按缺口|按缺口比去重多找到几项|按缺口仍缺|",
                  "|---:|---|---|---|---:|---|"]
        rows = [d for d in details if d["task_id"] == task["task_id"]]
        for b in sorted({d["budget"] for d in rows}):
            group = {r["strategy"]:r for r in rows if r["budget"] == b}
            cells = [f"{group[s]['covered']}/4 · {group[s]['tokens']}" for s in names]
            g = group["gap"]
            delta = g["covered"] - group["dedup"]["covered"]
            lines.append(f"|{b}|"+"|".join(cells)+f"|{delta:+d}|{'、'.join(g['missing']) or '无'}|")
        smallest = min(r["budget"] for r in rows)
        lines += ["", f"**在 {smallest} Token 下实际选了什么**", ""]
        for row in rows:
            if row["budget"] != smallest:
                continue
            lines.append(f"**{names[row['strategy']]}**　缺少的内容为{'、'.join(row['missing']) or '无'}。")
            lines.append("")
            for key in row["selected_ids"]:
                view = pools[task["task_id"]][key]
                lines.append(f"- {key}　{view['text']}")
            lines.append("")
    return "\n".join(lines).rstrip()+"\n"

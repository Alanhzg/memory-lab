"""Render a completed run without repeating local inference."""
import argparse
import json
from pathlib import Path

from memory_lab.telemetry.files import read_rows


def render(folder):
    manifest = json.loads((folder/"manifest.json").read_bytes())
    if manifest["status"] != "complete":
        raise ValueError("Incomplete run")
    traces = read_rows(folder/"trace.jsonl")
    scores = json.loads((folder/"metrics.json").read_bytes())
    lines = ["# P2 开发检查 · 同一份材料怎么选", "",
             f"运行 `{manifest['run_id']}`，模型 {manifest['config']['model']}。"
             "只统计选入上下文的证据，尚未生成回答。", "",
             "每格前半部分表示能支持几项要求，后半部分是实际使用的 Token 数，包含引用与换行。", ""]
    for tid in dict.fromkeys(t["task_id"] for t in traces):
        names = {"visit":"访校集合", "release":"导出功能发布"}
        lines += [f"## {names.get(tid, tid)}", "", "|预算|固定前 K 条|去重后取前 K 条|按缺口选择|",
                  "|---|---|---|---|"]
        for budget in manifest["config"]["budgets"]:
            cells = []
            for strategy in ("fixed","dedup","gap"):
                trace, = [t for t in traces if (t["budget"],t["strategy"],t["task_id"]) == (budget,strategy,tid)]
                metric, = [m for s in scores if (s["budget"],s["strategy"]) == (budget,strategy)
                           for m in s["tasks"] if m["task_id"] == tid]
                cells.append(f'{metric["covered"]}/{metric["required"]} · {trace["tokens"]}')
            lines.append(f"|{budget}|"+"|".join(cells)+"|")
        lines.append("")
    lines += ["仅使用两道开发题和 L0 原文。64、128 为短材料调试预算。"
              f"固定与去重策略最多取 {manifest['config']['top_k']} 条，按缺口选择可以多取，不能据此推断分层策略的收益。", "",
              "复现命令为 `uv run python -m experiments.p2`，"
              "然后执行 `uv run python -m evaluation.p2_report runs/<运行编号>`。"]
    target = Path("reports/p2-dev.md")
    target.write_text("\n".join(lines)+"\n", encoding="utf8")
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    render(parser.parse_args().folder)

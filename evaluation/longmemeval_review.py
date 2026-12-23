"""Offline review of a frozen LongMemEval pilot. No model calls."""
import argparse
from collections import Counter
from html import escape
import json
from pathlib import Path
from string import Template

from evaluation.longmemeval import SHA, sample, split_row
from evaluation.p22_audit import reviewed_losses
from memory_lab.telemetry.files import digest, read_rows, write_json

NAMES = {"single-session-user": "用户事实", "single-session-assistant": "助手说过的话",
         "single-session-preference": "用户偏好", "knowledge-update": "信息更新",
         "multi-session": "跨会话汇总", "temporal-reasoning": "时间推理"}
STRATEGIES = {"fixed": "固定排序", "dedup": "分组去重", "gap": "按缺口补证"}
REASONS = ("候选未找齐", "选材时遗漏", "已找齐")


def cell(value, total, highlight=False):
    # Five discrete ticks per category. The total uses a single continuous bar.
    cls = ' class="best"' if highlight else ""
    if total == 5:
        bar = "".join('<i class="on"></i>' if i < value else '<i></i>' for i in range(total))
    else:
        bar = f'<i><span style="width:{100*value/total:.2f}%"></span></i>'
    return (f'<td{cls}><div class="meter"><span class="ticks" aria-hidden="true">{bar}</span>'
            f'<span class="value">{value}<small>/{total}</small></span></div></td>')


def tables(by_type, strategies=STRATEGIES):
    rows, sessions = [], []
    totals = sum(by_type.values(), Counter())
    for category, counts in [*by_type.items(), ("全部题型", totals)]:
        n = counts["n"]
        best = max(counts[s] for s in strategies)
        label = escape(category)
        if counts is not totals:
            label = f'<a href="#questions" data-filter="{label}">{"助手回复" if category == "助手说过的话" else label}</a>'
        cells = cell(counts["pool"], n)
        cells += "".join(cell(counts[s], n, counts[s] == best and best > 0) for s in strategies)
        rows.append(f'<tr><th scope="row">{label}</th>{cells}</tr>')
        sessions.append(f'<tr><th scope="row">{escape(category)}</th>{cell(counts["session"], n)}</tr>')
    return "".join(rows[:-1]), rows[-1], "".join(sessions)


def render_case(task, gold, traces, scores, groups, reason, *, strategies=STRATEGIES,
                focus='gap', fallback=None):
    tid = escape(task["task_id"])
    category = NAMES[gold["category"]]
    pool = traces[focus]['pool']
    chosen = traces[focus]['ids']
    title = strategies[focus]
    body = {m["id"]: m["content"] for session in task["sessions"] for m in session["messages"]}

    offsets = {r['id']:r for r in traces[focus].get('offsets', [])}
    lost = set(scores[focus].get('lost_in_slice', []))

    def excerpt(mid):
        if mid in offsets:
            o = offsets[mid]
            lo, hi = o['start'], o['end']
            if lo != 0 or hi != len(body[mid]):
                return (f'<small>实际选入 · v{o["version"]} · [{lo}, {hi})</small><br>'
                        f'<span style="white-space:pre-wrap">{escape(body[mid][lo:hi])}</span>')
        text = " ".join(body[mid].split())
        return escape(text[:420]) + ("…" if len(text) > 420 else "")

    parts = [f'<details class="case" data-category="{category}" data-reason="{reason}">'
             f'<summary><span class="id">{tid}</span><span class="status s{REASONS.index(reason)}">{reason}</span>'
             f'<span class="query" lang="en">{escape(task["query"])}</span></summary><div class="inside">',
             f'<p>{category}　·　BM25 前五会话{"已找齐" if scores["bm25"]["all"] else "有遗漏"}</p>',
             f'<h3>标准证据在{title}中的去向</h3>']
    for mid in gold["turns"]:
        label = "不在前十条里" if mid not in pool else (
            f"候选 {pool.index(mid)+1} · " + ("已选入" if mid in chosen else "未选入"))
        if mid in lost:
            label += ' · 仅命中来源，片段缺少关键信息'
        parts.append(f'<blockquote><b>{label}</b>　<code>{escape(mid)}</code><br>{excerpt(mid)}</blockquote>')
    if set(gold["sessions"]) - {key.split(".")[0] for key in gold["turns"]}:
        parts.append('<p>部分标准会话没有标出具体消息，消息级评分只核对已标注的消息。</p>')
    parts.append('<table class="mini"><thead><tr><th>策略</th><th>结果</th><th>Token</th>'
                 '<th>入选候选序号</th></tr></thead><tbody>')
    for s, title in strategies.items():
        nums = "、".join(str(pool.index(k)+1) for k in traces[s]["ids"]) or "无"
        result = "找齐" if scores[s]["all"] else "遗漏"
        parts.append(f'<tr><th scope="row">{title}</th><td>{result}</td>'
                     f'<td>{traces[s]["tokens"]}</td><td>{nums}</td></tr>')
    parts.append('</tbody></table>')
    if fallback:
        reason_text = {'no_fit': '有新信息的消息放不下', 'no_gain': '没有新的事实可补',
                       'empty_labels': '没有可用的事实分组'}.get(fallback['reason'], '未获得可用标注')
        extra = '、'.join(str(pool.index(k)+1) for k in fallback['ids']) or '无'
        parts.append(f'<p>兜底原因：{reason_text}。按原排名补入的候选序号：{extra}。</p>')
    parts.append('<details class="more"><summary>查看候选原文和模型分组</summary>')
    signatures = Counter(tuple(sorted(set(group), key=int)) for group in groups)
    if not signatures:
        parts.append('<p>没有可用分组，兜底按固定排序选择。</p>' if focus == 'gap_safe' else
                     '<p>模型没有返回事实分组，按缺口策略未选入消息。</p>')
    for members, count in signatures.items():
        times = f"（相同集合共 {count} 次）" if count > 1 else ""
        parts.append(f'<p>同组候选　{escape("、".join(members))}{times}</p>')
    for i, mid in enumerate(pool, 1):
        marks = (" · 标准证据" if mid in gold["turns"] else "") + (f" · {strategies[focus]}选入" if mid in chosen else "")
        parts.append(f'<p><b>候选 {i}{marks}</b>　<code>{escape(mid)}</code><br>{excerpt(mid)}</p>')
    return "".join(parts) + '</details></div></details>'


def review(folder, path, budget=1024):
    meta = json.loads((folder/"manifest.json").read_bytes())
    if (digest(path) != SHA or meta["status"] != "complete" or digest(folder/"trace.jsonl") != meta["trace_sha256"]
            or digest(folder/"split.json") != meta["split_sha256"]):
        raise ValueError("Incomplete or changed run")
    pairs = [split_row(r, f"D{i:02}") for i, r in enumerate(sample(json.loads(path.read_bytes())), 1)]
    if [g for _, g in pairs] != read_rows(folder/"gold.jsonl"):
        raise ValueError("Evidence changed")
    traces = read_rows(folder/"trace.jsonl")
    scores = read_rows(folder/"scores.jsonl")
    losses = reviewed_losses(folder, meta, traces, [g for _, g in pairs])
    for score in scores:
        if 'budget' in score:
            lost = losses.get((score['task_id'], score['method'], score['budget']), set())
            if lost:
                score.update(all=False, lost_in_slice=sorted(lost),
                             missing=sorted(set(score['missing']) | lost))
    events = read_rows(folder/"events.jsonl")
    facts = {e["task_id"]: e["data"]["facts"] for e in events if e["operation"] == "model.facts"}
    config = meta['config']
    strategies = STRATEGIES.copy()
    focus = 'gap'
    fallbacks = {}
    if 'gap_safe' in config.get('strategies', []):
        focus = 'gap_safe'
        strategies[focus] = '补证＋兜底'
        spans = {e['span_id'] for e in events if e['operation'] == 'selection.start'
                 and e['data']['strategy'] == focus and e['data']['budget'] == budget}
        for event in events:
            if event['span_id'] not in spans:
                continue
            if event['operation'] == 'selection.fallback':
                fallbacks[event['task_id']] = dict(reason=event['data']['reason'], ids=[])
            elif event['operation'] == 'selection.backfill':
                fallbacks[event['task_id']]['ids'] = event['data']['ids']
    by_type, misses = {}, Counter()
    items = []
    for task, gold in pairs:
        tid = task["task_id"]
        picked = {r["method"]:r for r in traces if r["task_id"] == tid and r.get("budget") == budget}
        checks = {r["method"]:r for r in scores if r["task_id"] == tid and
                  (r.get("budget") == budget or r.get("k") == 5)}
        detail = checks[focus]
        reason = ("候选未找齐" if detail["absent_from_pool"] else
                  "选材时遗漏" if detail["missing"] else "已找齐")
        misses[reason] += 1
        group = by_type.setdefault(NAMES[gold["category"]], Counter())
        groups = facts.get(tid, [])
        group.update(dict(n=1, session=checks["bm25"]["all"], pool=not detail["absent_from_pool"],
                          repeat=int(len(groups) != len({frozenset(c) for c in groups})),
                          **{s: checks[s]["all"] for s in strategies}))
        html = render_case(task, gold, picked, checks, groups, reason, strategies=strategies,
                           focus=focus, fallback=fallbacks.get(tid))
        items.append((not detail['missing'], tid, html))
    rows, total, sessions = tables(by_type, strategies)
    totals = sum(by_type.values(), Counter())
    template = Template(Path(__file__).with_suffix(".html").read_text("utf8"))
    passage = meta.get('passages')
    route = '消息从全量历史独立检索。'
    if passage:
        order = '精排取前十' if passage['reorder'] else '保留原顺序'
        mode = '复核后的片段' if passage['excerpt'] else '整条消息'
        route = f"双路交替取 {passage['depth']} 条，{order}，按{mode}统计。"
    page = template.substitute(
        criterion=('前十按来源计，选材按片段复核结果计；遗漏包含截断导致的信息丢失。'
                   if losses else '每类 5 题，只有全部标注消息都入选才算找齐。'),
        display_note=('选中的截短片段按实际范围展示；其余为原消息预览，最多 420 字符。'
                      if losses else '原文节选最多显示 420 个字符。'),
        model=escape(meta["config"]["model"]), run=escape(folder.name), budget=budget,
        n=len(pairs), gap=totals[focus], pool=totals['pool'], session=totals['session'],
        focus=strategies[focus], columns=len(strategies),
        headings=''.join(f'<th scope="col">{name}</th>' for name in strategies.values()),
        ranking={'hybrid': '消息排名同时考虑消息、会话和相邻对话，未先过滤会话。',
                 'dense': '按 BGE-small-en-v1.5 消息向量的余弦相似度排序。',
                 'bm25_dense': '融合消息 BM25 与 BGE-small-en-v1.5 向量排名。',
                 'hybrid_interleave': '原混合和 BGE-small-en-v1.5 两路轮流选取未重复消息。',
                 'hybrid_dense': '融合原混合召回与 BGE-small-en-v1.5 向量排名。',
                 'bm25_dense_layers': '融合 BM25、BGE-small-en-v1.5 与抽取式摘要及主题排名。',
                 'session': '保留直搜前四条，从前十会话二次检索，交替补入候选。',
                 'session_guarded': '保留直搜前四条，从前十会话二次检索，按相关性决定是否替换。'
                 }.get(config.get('recall'), route),
        lost=misses["选材时遗漏"], absent=misses["候选未找齐"], rows=rows, total=total, sessions=sessions,
        categories="".join(f'<option>{escape(name)}</option>' for name in by_type),
        reasons="".join(f'<option>{name}</option>' for name in REASONS),
        items="".join(item for _, _, item in sorted(items)))
    write_json(folder/"diagnosis.json", dict(budget=budget, focus=focus, by_type=by_type, breakdown=misses))
    (folder/"review.html").write_text(page, encoding="utf-8-sig")
    print(folder/"review.html", misses)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("path", type=Path)
    parser.add_argument("--budget", type=int, default=1024, choices=[256,512,1024,2048])
    args = parser.parse_args()
    review(args.folder, args.path, args.budget)

from collections import Counter

from evaluation.longmemeval_review import render_case, tables


def test_compare_only_selected_strategies_and_keep_ties():
    rows, total, sessions = tables({
        "用户事实": Counter(n=5, pool=5, session=5, fixed=3, dedup=3, gap=1),
        "时间推理": Counter(n=5, pool=4, session=3, fixed=1, dedup=2, gap=3),
    })
    assert rows.count('class="best"') == 3
    assert total.count('class="best"') == 1
    assert '5<small>/10' in total and '8<small>/10' in sessions


def test_case_escapes_content_and_handles_empty_groups():
    task = dict(task_id="a", query="<script>", sessions=[
        dict(messages=[dict(id="m",content="<b>test")])])
    gold = dict(category="multi-session", turns=["m"], sessions=["m"])
    traces = {s:dict(pool=["m"], ids=[], tokens=0) for s in ("fixed","dedup","gap")}
    scores = {s:dict(all=False) for s in (*traces,"bm25")}
    html = render_case(task,gold,traces,scores,[],"选材时遗漏")
    assert "<script>" not in html and "&lt;b&gt;test" in html
    assert "模型没有返回事实分组" in html and "候选 1 · 未选入" in html

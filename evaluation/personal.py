"""Score outputs only after the final snapshot is complete."""
from collections import Counter

from memory_lab.telemetry.files import read_rows, digest


def evaluate_personal(results, writes, path):
    gold = read_rows(path)
    if [g["task_id"] for g in gold] != [r["task_id"] for r in results]:
        raise ValueError("Task order or IDs differ")
    if len(set(g["task_id"] for g in gold)) != len(gold):
        raise ValueError("Duplicate task")
    details, failures = [], []
    groups = {}
    for g, r in zip(gold, results, strict=True):
        problems = []
        if r["status"] != g["status"]:
            problems.append("事项状态错误")
        if sorted(r["sources"]) != sorted(g["sources"]):
            problems.append("来源缺失或版本不符")
        if g["sources"] and r["missing_count"]:
            problems.append("额外返回无关的缺失提示")
        if r["candidate_ids"] != ([g["candidate"]] if g["candidate"] else []):
            problems.append("提议处理不符")
        if g["sources"] and not all(word in r["answer"] for word in g["expected"]):
            problems.append("缺少关键信息")
        if g["proposal"] and g["proposal"] not in r["answer"]:
            problems.append("未说明待确认内容")
        if g["status"] == "missing" and (r["timeline"] or r["cards"] or r["sources"]):
            problems.append("撤权后仍可见")
        category = g["category"]
        counts = groups.setdefault(category, [0, 0])
        counts[1] += 1
        counts[0] += int(not problems)
        if problems:
            failures.append(dict(task_id=g["task_id"], reasons=problems))
        details.append(dict(g, problems=problems))
    todo = {i for g in gold if g["category"] == "待办" for i in g["sources"]}
    found = {w["id"] for w in writes if w["action"] == "todo"}
    metrics = dict(groups=groups, passed=len(gold)-len(failures), total=len(gold),
                   checks=Counter(p for f in failures for p in f["reasons"]),
                   todo=dict(correct=len(found & todo), extracted=len(found), labeled=len(todo)),
                   proposal_overwrites=sum(w["before"] != w["after"] for w in writes
                                           if w["action"] == "proposed"),
                   reminder_delivery=None, model_accuracy=None)
    return metrics, failures, details, digest(path)

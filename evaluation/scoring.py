from statistics import mean

from memory_lab.telemetry.files import digest, read_rows


def score_task(trace, fields):
    stored = set(trace["stored_ids"])
    recalled = {c["id"] for c in trace["candidates"]}
    selected = set(trace.get("context_ids", trace["selected_ids"]))
    failures = []
    required = 0
    for field, ids in fields.items():
        if not ids:
            continue
        required += 1
        if selected.intersection(ids):
            continue
        if set(trace["selected_ids"]).intersection(ids):
            reason = "budget"
        elif recalled.intersection(ids):
            reason = "truncated"
        elif stored.intersection(ids):
            reason = "not_recalled"
        else:
            reason = "not_stored"
        failures.append({"task_id": trace["task_id"], "field": field,
                         "acceptable_ids": ids, "reason": reason})
    covered = required - len(failures)
    return {"task_id": trace["task_id"], "covered": covered, "required": required,
            "fields": fields, "coverage": covered / required if required else None}, failures


def evaluate(traces, gold_path):
    gold = read_rows(gold_path)
    answers = {row["task_id"]: row["acceptable_evidence"] for row in gold}
    if len(answers) != len(gold) or sorted(answers) != sorted(t["task_id"] for t in traces):
        raise ValueError("Expected one gold row per unique task")
    results, failures = [], []
    for trace in traces:
        result, missing = score_task(trace, answers[trace["task_id"]])
        results.append(result)
        failures.extend(missing)
    ratios = [r["coverage"] for r in results if r["coverage"] is not None]
    return {"tasks": results, "mean_coverage": mean(ratios) if ratios else None}, failures, digest(gold_path)

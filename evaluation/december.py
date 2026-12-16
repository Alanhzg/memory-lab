"""Check evaluation references before sealing the synthetic event split."""
from memory_lab.telemetry.files import read_rows, digest


def validate(data):
    tasks = read_rows(data / "tasks.jsonl")
    rows = read_rows(data / "records.jsonl")
    by_id = {r["id"]: r for r in rows}
    gold = read_rows(data / "gold.jsonl")
    if len(by_id) != len(rows) or len(set(t["task_id"] for t in tasks)) != len(tasks):
        raise ValueError("Duplicate IDs")
    for task, g in zip(tasks, gold, strict=True):
        if task["task_id"] != g["task_id"]:
            raise ValueError("Task order mismatch")
        refs = [by_id[k] for k in g["sources"]]
        if refs and any(not any(w in r["text"] for r in refs) for w in g["expected"]):
            raise ValueError("Unsupported answer " + task["task_id"])
        if g["candidate"]:
            proposal = by_id[g["candidate"]]
            if g["proposal"] not in proposal["text"]:
                raise ValueError("Unsupported proposal")
            refs.append(proposal)
        if any(r["at"] > task["at"] for r in refs):
            raise ValueError("Future reference")
    return {p.name: digest(p) for p in data.glob("*.jsonl")}

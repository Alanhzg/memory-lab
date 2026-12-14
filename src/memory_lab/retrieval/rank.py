from time import perf_counter_ns

from memory_lab.memory.store import authorized


def retrieve(db, task, top_k):
    if top_k < 1:
        raise ValueError("top_k must be positive")
    rows = authorized(db, task)
    start = perf_counter_ns()
    terms = set(task["query_terms"]) - {""}
    candidates = []
    for record_id, version, text in rows:
        score = sum(term in text for term in terms)
        if score:
            candidates.append({"id": record_id, "version": version, "score": score})
    candidates.sort(key=lambda c: (-c["score"], c["id"], -c["version"]))
    elapsed = perf_counter_ns() - start
    selected = candidates[:top_k]
    trace = {
        "task_id": task["task_id"],
        "stored_ids": sorted({row[0] for row in rows}),
        "candidates": candidates,
        "selected_ids": [c["id"] for c in selected],
        "ranking_ns": elapsed,
        "usage": "not_evaluated",
    }
    texts = {(rid, version): text for rid, version, text in rows}
    snippets = [(c["id"], c["version"], texts[c["id"], c["version"]]) for c in selected]
    return trace, snippets

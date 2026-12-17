"""Read current authorized card, item and source views for a shared pool."""
from memory_lab.telemetry.events import emit, protected, span
from memory_lab.memory.layers import entries, revisions, publish, transition
from memory_lab.memory.store import ingest


def load_events(db, records):
    ingest(db, records)
    for row in records:
        scope = {k:row[k] for k in ("user", "project")}
        emit("memory.input", source=row["id"], version=row["version"],
             origin=protected(row.get("from", "")), body=protected(row["text"]), policy="fixture")
        transition(db, scope, row["item"], row["state"], row["id"], row["version"])
        if row["state"] == "confirmed":
            summary = row["text"].partition("。")[0] + "。"
            publish(db, scope, "digest", row["item"], summary, expires=168)


def views(db, task, now):
    """Every view has its own ID and an anchor back to the current L0 version."""
    cards = {e["item"]:e for e in entries(db, task, "digest", now)}
    names = db.execute("""SELECT DISTINCT item FROM revisions
        WHERE user=:user AND project=:project ORDER BY item""", task)
    result = {}
    for (name,) in names:
        current = revisions(db, task, name)
        if not current or current[0]["state"] != "confirmed":
            emit("view.exclude", item=protected(name), reason=current[0]["state"] if current else "unavailable")
            continue
        item = current[0]
        raw = item["text"]
        layers = {"L0":raw, "L1":raw.partition("「")[0].rstrip("，")}
        if name in cards and cards[name]["evidence"]["revision"] == item["revision"]:
            layers["L2"] = cards[name]["summary"]
        for layer, text in layers.items():
            if not text:
                continue
            key = layer + "-" + item["source"]
            result[key] = dict(source=item["source"], version=item["version"], layer=layer,
                               revision=item["revision"], text=text)
    return result


def ranked(views, task):
    def order(key):
        entry = views[key]
        score = sum(term in entry["text"] for term in set(task["query_terms"]))
        return -score, -int(entry["layer"][1]), key
    keys = sorted(views, key=order)
    emit("retrieval.rank", query=protected(task.get("query", "")), fields=task.get("fields"),
         terms=protected(" | ".join(task["query_terms"])),
         candidates=[dict(id=k, rank=i, score=-order(k)[0], body=protected(views[k]["text"]),
                          **{a:b for a,b in views[k].items() if a != "text"})
                     for i,k in enumerate(keys, 1)])
    return [(k, views[k]["version"], views[k]["text"]) for k in keys]


def annotate(api, pool, task, config):
    # Identical content shares a prediction. Keep view IDs separate for scoring.
    unique = {}
    for key, version, text in pool:
        unique.setdefault(text, (key, version, text))
    compact = [(str(i), v, text) for i, (_, v, text) in enumerate(unique.values(), 1)]
    mapping = {text:i for i, _, text in compact}
    emit("annotation.map", mapping={k:mapping[t] for k, _, t in pool})
    raw = api.label(task, compact, config)
    if not isinstance(raw, dict):
        emit("annotation.invalid_shape", kind=type(raw).__name__)
        raise ValueError("Expected object")
    if set(raw) != set(mapping.values()):
        emit("annotation.invalid_ids", expected=list(mapping.values()), actual=protected(str(list(raw))))
        raise ValueError("Unexpected model identifiers")
    predictions = {key:raw[str(i)] for i,(key, _, _) in enumerate(unique.values(), 1)}
    from memory_lab.retrieval.budget import validate
    with span("annotation.validate"):
        validate(list(unique.values()), predictions, task["fields"])
    result = {}
    for key, _, text in pool:
        prediction = predictions[unique[text][0]]
        allowed = [f for f in prediction["fields"]
                   if "原话" not in f or (key.startswith("L0-") and "「" in text)]
        result[key] = dict(fields=allowed, group=prediction["group"])
        emit("annotation.restore", id=key, input_id=mapping[text], predicted=prediction["fields"],
             fields=allowed, group=prediction["group"], removed_by_quote_rule=[
                 f for f in prediction["fields"] if f not in allowed])
    return result

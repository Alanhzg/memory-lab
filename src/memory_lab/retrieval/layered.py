"""Read current authorized card, item and source views for a shared pool."""
from memory_lab.memory.layers import entries, revisions, publish, transition
from memory_lab.memory.store import ingest


def load_events(db, records):
    ingest(db, records)
    for row in records:
        scope = {k:row[k] for k in ("user", "project")}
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
    return [(k, views[k]["version"], views[k]["text"]) for k in sorted(views, key=order)]


def annotate(api, pool, task, config):
    # Identical content shares a prediction. Keep view IDs separate for scoring.
    unique = {}
    for key, version, text in pool:
        unique.setdefault(text, (key, version, text))
    compact = [(str(i), v, text) for i, (_, v, text) in enumerate(unique.values(), 1)]
    raw = api.label(task, compact, config)
    predictions = {key:raw[str(i)] for i,(key, _, _) in enumerate(unique.values(), 1)}
    from memory_lab.retrieval.budget import validate
    validate(list(unique.values()), predictions, task["fields"])
    result = {}
    for key, _, text in pool:
        prediction = predictions[unique[text][0]]
        allowed = [f for f in prediction["fields"]
                   if "原话" not in f or (key.startswith("L0-") and "「" in text)]
        result[key] = dict(fields=allowed, group=prediction["group"])
    return result

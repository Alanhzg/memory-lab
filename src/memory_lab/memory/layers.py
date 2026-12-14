"""L1 append-only item revisions and L2 cards pinned to one confirmed revision."""
from memory_lab.memory.store import authorized


def revisions(db, scope, item, *, history=False):
    rows = db.execute("""
        SELECT revision,state,source,version FROM revisions
        WHERE user=:user AND project=:project AND item=:item
        ORDER BY revision DESC
    """, {**scope, "item": item}).fetchall()
    sources = {(rid, v): text for rid, v, text in authorized(db, {**scope, "history": history})}
    # Never fall back to a previous fact when the latest revision loses access.
    return [dict(revision=n, state=s, source=r, version=v, text=sources[r, v])
            for n, s, r, v in (rows if history else rows[:1]) if (r, v) in sources]


def pending(db, scope, item, now):
    row = db.execute("""SELECT base,source,version,expires FROM proposals
        WHERE user=:user AND project=:project AND item=:item AND expires>:now""",
                     {**scope, "item": item, "now": now}).fetchone()
    if row:
        base, rid, version, expires = row
        for r, v, text in authorized(db, {**scope, "history": False}):
            if (r, v) == (rid, version):
                return dict(base=base, source=r, version=v, text=text, expires=expires)


def transition(db, scope, item, state, source, version, *, base=None, now=0, ttl=72):
    with db:
        db.execute("BEGIN IMMEDIATE")
        return _write(db, scope, item, state, source, version, base, now, ttl)


def _write(db, scope, item, state, source, version, base, now, ttl):
    if (source, version) not in {(r, v) for r, v, _ in authorized(db, {**scope, "history": False})}:
        raise ValueError("Unavailable source version")
    params = {**scope, "item": item, "state": state, "source": source, "version": version}
    last = db.execute("""SELECT revision,state FROM revisions
        WHERE user=:user AND project=:project AND item=:item
        ORDER BY revision DESC LIMIT 1""", params).fetchone()
    revision, previous = last or (0, None)
    if base is not None and base != revision:
        raise ValueError("Stale base revision")
    if state in ("cancelled", "completed") and previous != "confirmed":
        raise ValueError("No active item")
    if state == "proposed":
        db.execute("""INSERT OR REPLACE INTO proposals VALUES
            (:user,:project,:item,:base,:source,:version,:expires)""",
                   {**params, "base": revision, "expires": now + ttl})
        return revision
    db.execute("DELETE FROM proposals WHERE user=:user AND project=:project AND item=:item", params)
    if state == "rejected":
        return revision
    db.execute("""INSERT INTO revisions VALUES
        (:user,:project,:item,:revision,:state,:source,:version)""",
               {**params, "revision": revision + 1})
    return revision + 1


def publish(db, scope, name, item, summary, expires):
    current = revisions(db, scope, item)
    if not current or current[0]["state"] != "confirmed":
        raise ValueError("Card requires confirmed evidence")
    with db:
        db.execute("""INSERT OR REPLACE INTO card_entries VALUES
            (:user,:project,:name,:item,:revision,:summary,:expires)""",
                   {**scope, "name": name, "item": item, "revision": current[0]["revision"],
                    "summary": summary, "expires": expires})


def entries(db, scope, name, now, *, items=None):
    rows = db.execute("""SELECT item,revision,summary FROM card_entries
        WHERE user=:user AND project=:project AND name=:name AND expires>:now ORDER BY item""",
                     {**scope, "name": name, "now": now})
    for item, revision, summary in rows:
        if items is not None and item not in items:
            continue
        current = revisions(db, scope, item)
        if current and current[0]["revision"] == revision and current[0]["state"] == "confirmed":
            yield {"item": item, "summary": summary, "evidence": current[0]}


def resolve(db, scope, name, now):
    return next(entries(db, scope, name, now), None)

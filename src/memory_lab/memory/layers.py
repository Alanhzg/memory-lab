"""L1 append-only item revisions and L2 cards pinned to one confirmed revision."""
from memory_lab.telemetry.events import emit, protected, span
from memory_lab.memory.store import authorized


def revisions(db, scope, item, *, history=False):
    rows = db.execute("""
        SELECT revision,state,source,version FROM revisions
        WHERE user=:user AND project=:project AND item=:item
        ORDER BY revision DESC
    """, {**scope, "item": item}).fetchall()
    sources = {(rid, v): text for rid, v, text in authorized(db, {**scope, "history": history})}
    emit("memory.resolve", item=protected(item), history=history,
         revisions=[dict(revision=n, state=s, source=r, version=v,
                         reason="superseded" if i and not history else
                         "available" if (r,v) in sources else "unauthorized")
                    for i,(n,s,r,v) in enumerate(rows)])
    # Never fall back to a previous fact when the latest revision loses access.
    return [dict(revision=n, state=s, source=r, version=v, text=sources[r, v])
            for n, s, r, v in (rows if history else rows[:1]) if (r, v) in sources]


def pending(db, scope, item, now):
    row = db.execute("""SELECT base,source,version,expires FROM proposals
        WHERE user=:user AND project=:project AND item=:item""",
                     {**scope, "item": item, "now": now}).fetchone()
    if row:
        base, rid, version, expires = row
        if expires <= now:
            emit("proposal.expired", source=rid, expires=expires, now=now)
            return
        for r, v, text in authorized(db, {**scope, "history": False}):
            if (r, v) == (rid, version):
                emit("proposal.visible", source=rid, expires=expires, base=base)
                return dict(base=base, source=r, version=v, text=text, expires=expires)


def transition(db, scope, item, state, source, version, *, base=None, now=0, ttl=72):
    with span("memory.transition", source=source, version=version, state=state,
              scope=protected(scope["user"]+"/"+scope["project"]), item=protected(item),
              base=base, now=now, ttl=ttl):
        with db:
            db.execute("BEGIN IMMEDIATE")
            result = _write(db, scope, item, state, source, version, base, now, ttl)
        emit("memory.commit", revision=result, state=state, source=source)
        return result


def _write(db, scope, item, state, source, version, base, now, ttl):
    if (source, version) not in {(r, v) for r, v, _ in authorized(db, {**scope, "history": False})}:
        emit("memory.reject", reason="unavailable_source")
        raise ValueError("Unavailable source version")
    params = {**scope, "item": item, "state": state, "source": source, "version": version}
    last = db.execute("""SELECT revision,state FROM revisions
        WHERE user=:user AND project=:project AND item=:item
        ORDER BY revision DESC LIMIT 1""", params).fetchone()
    revision, previous = last or (0, None)
    emit("memory.before", revision=revision, state=previous)
    if base is not None and base != revision:
        emit("memory.reject", reason="stale_base")
        raise ValueError("Stale base revision")
    if state in ("cancelled", "completed") and previous != "confirmed":
        emit("memory.reject", reason="inactive")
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
    emit("card.publish", revision=current[0]["revision"], source=current[0]["source"],
         expires=expires, summary=protected(summary), name=name)


def entries(db, scope, name, now, *, items=None):
    rows = db.execute("""SELECT item,revision,summary,expires FROM card_entries
        WHERE user=:user AND project=:project AND name=:name ORDER BY item""",
                     {**scope, "name": name, "now": now})
    for item, revision, summary, expires in rows:
        if items is not None and item not in items:
            continue
        if expires <= now:
            emit("card.exclude", reason="expired", item=protected(item), expires=expires, now=now)
            continue
        current = revisions(db, scope, item)
        visible = bool(current and current[0]["revision"] == revision and current[0]["state"] == "confirmed")
        emit("card.check", item=protected(item), revision=revision, visible=visible, expires=expires,
             current=current[0]["revision"] if current else None)
        if visible:
            yield {"item": item, "summary": summary, "evidence": current[0]}


def resolve(db, scope, name, now):
    return next(entries(db, scope, name, now), None)

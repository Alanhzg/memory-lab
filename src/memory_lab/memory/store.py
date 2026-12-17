from memory_lab.telemetry.events import emit, protected, recording
import sqlite3


def ingest(db: sqlite3.Connection, records):
    before = db.total_changes
    if recording():
        records = list(records)
    with db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS evidence (
                user TEXT NOT NULL, id TEXT NOT NULL, version INTEGER NOT NULL,
                project TEXT NOT NULL, text TEXT NOT NULL,
                PRIMARY KEY (user, id, version)
            )
        """)
        db.execute("""CREATE TABLE IF NOT EXISTS revoked (
            user TEXT, project TEXT, id TEXT, PRIMARY KEY(user,project,id))""")
        db.execute("""CREATE TABLE IF NOT EXISTS revisions (
            user TEXT, project TEXT, item TEXT, revision INTEGER,
            state TEXT CHECK(state IN ('confirmed','cancelled','completed')),
            source TEXT, version INTEGER, PRIMARY KEY(user,project,item,revision))""")
        db.execute("""CREATE TABLE IF NOT EXISTS proposals (
            user TEXT, project TEXT, item TEXT, base INTEGER, source TEXT, version INTEGER,
            expires INTEGER, PRIMARY KEY(user,project,item))""")
        db.execute("""CREATE TABLE IF NOT EXISTS card_entries (
            user TEXT, project TEXT, name TEXT, item TEXT, revision INTEGER,
            summary TEXT, expires INTEGER, PRIMARY KEY(user,project,name,item))""")
        db.executemany("""
            INSERT INTO evidence VALUES (:user, :id, :version, :project, :text)
            ON CONFLICT(user, id, version) DO NOTHING
        """, records)
    total = db.execute("SELECT COUNT(*) FROM evidence").fetchone()[0]
    if recording():
        for row in records:
            stored = db.execute("SELECT project,text FROM evidence WHERE user=:user AND id=:id AND version=:version",
                                row).fetchone()
            emit("store.record", source=row["id"], version=row["version"],
                 scope=protected(row["user"]+"/"+row["project"]), body=protected(row["text"]),
                 persisted=stored == (row["project"], row["text"]))
    emit("store.ingest", total=total, inserted=db.total_changes-before)
    return total


def authorized(db, task):
    rows = db.execute("""
        SELECT id, version, text FROM evidence e
        WHERE user = :user AND project = :project
        AND NOT EXISTS (SELECT 1 FROM revoked r WHERE r.user=e.user
                        AND r.project=e.project AND r.id=e.id)
        AND (:history OR version=(SELECT MAX(version) FROM evidence v
                                  WHERE v.user=e.user AND v.id=e.id))
        ORDER BY id, version DESC
    """, {**task, "history": task.get("history") is True}).fetchall()
    if recording():
        denied = db.execute("""
            SELECT e.id,e.version,CASE WHEN r.id IS NOT NULL THEN 'revoked' ELSE 'old_version' END
            FROM evidence e LEFT JOIN revoked r ON r.user=e.user AND r.project=e.project AND r.id=e.id
            WHERE e.user=:user AND e.project=:project AND (r.id IS NOT NULL OR
            (NOT :history AND e.version < (SELECT MAX(version) FROM evidence v
                                          WHERE v.user=e.user AND v.id=e.id)))
        """, {**task, "history":task.get("history") is True}).fetchall()
        emit("store.excluded", denied=denied)
    emit("store.authorize", scope=protected(task["user"]+"/"+task["project"]),
         history=task.get("history") is True, allowed=[[r,v] for r,v,_ in rows])
    return rows


def revoke(db, scope, rid):
    with db:
        db.execute("INSERT OR IGNORE INTO revoked VALUES (:user,:project,:rid)",
                   {**scope, "rid": rid})
    emit("store.revoke", source=rid)

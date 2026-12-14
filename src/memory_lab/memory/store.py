import sqlite3


def ingest(db: sqlite3.Connection, records):
    with db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS evidence (
                user TEXT NOT NULL, id TEXT NOT NULL, version INTEGER NOT NULL,
                project TEXT NOT NULL, text TEXT NOT NULL,
                PRIMARY KEY (user, id, version)
            )
        """)
        db.executemany("""
            INSERT INTO evidence VALUES (:user, :id, :version, :project, :text)
            ON CONFLICT(user, id, version) DO NOTHING
        """, records)
    return db.execute("SELECT COUNT(*) FROM evidence").fetchone()[0]


def authorized(db, task):
    return db.execute("""
        SELECT id, version, text FROM evidence
        WHERE user = :user AND project = :project
        ORDER BY id, version DESC
    """, task).fetchall()

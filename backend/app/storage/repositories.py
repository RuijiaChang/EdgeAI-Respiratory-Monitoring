from __future__ import annotations

import json

from app.storage.db import connect


def init_db() -> None:
    with connect() as con:
        con.execute("CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, kind TEXT, payload TEXT)")


def append_event(kind: str, payload: dict) -> None:
    init_db()
    with connect() as con:
        con.execute("INSERT INTO events(kind, payload) VALUES (?, ?)", (kind, json.dumps(payload)))


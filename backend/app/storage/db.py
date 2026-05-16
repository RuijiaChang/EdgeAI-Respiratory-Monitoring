from __future__ import annotations

import sqlite3
from contextlib import contextmanager

from app.core.config import settings


@contextmanager
def connect():
    settings.db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(settings.db_path)
    try:
        yield con
        con.commit()
    finally:
        con.close()


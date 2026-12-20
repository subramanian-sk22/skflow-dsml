"""Optional SQLite experiment metadata. No training examples are stored."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path


def location(memory: bool | str | Path) -> Path:
    return (
        Path.home() / ".skflow" / "experiments.sqlite3"
        if memory is True
        else Path(memory)
    )


def experiments(memory: bool | str | Path = True) -> list[dict]:
    path = location(memory)
    if not path.is_file():
        return []
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        return [
            json.loads(r[0]) for r in db.execute("SELECT payload FROM runs ORDER BY id")
        ]


def record(memory, entry):
    path = location(memory)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS runs "
            "(id INTEGER PRIMARY KEY, payload TEXT NOT NULL)"
        )
        db.execute(
            "INSERT INTO runs(payload) VALUES (?)",
            (json.dumps(entry, allow_nan=False),),
        )


def remember(model, memory, seconds):
    info = model.run_info
    entry = info["history"][-1]
    params = {
        r["pipeline"]: r["params"] for r in info["plan"] if r["decision"] == "search"
    }
    record(
        memory,
        dict(
            entry,
            seconds=seconds,
            validation=float(info["leaderboard"][0]["cv"]),
            params=params,
            skipped=info["budget"]["skipped"],
        ),
    )

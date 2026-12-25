"""Resumable experiment records: one JSON object per line, keyed, so a killed run picks up where it stopped."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any


class JsonlStore:
    """Append-only JSONL file with a set of keys already written."""

    def __init__(self, path: str | Path, key_fields: tuple[str, ...]):
        self.path = Path(path)
        self.key_fields = key_fields
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.done: set[tuple[Any, ...]] = set()
        for rec in self:
            self.done.add(self.key(rec))

    def key(self, rec: dict[str, Any]) -> tuple[Any, ...]:
        return tuple(rec.get(k) for k in self.key_fields)

    def __contains__(self, rec: dict[str, Any]) -> bool:
        return self.key(rec) in self.done

    def append(self, rec: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=_jsonable) + "\n")
        self.done.add(self.key(rec))

    def __iter__(self) -> Iterator[dict[str, Any]]:
        if not self.path.exists():
            return
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                yield json.loads(line)


def _jsonable(o: Any) -> Any:
    if hasattr(o, "item"):
        return o.item()
    if hasattr(o, "tolist"):
        return o.tolist()
    return str(o)


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              timeout=5).stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def write_run_meta(run_dir: str | Path, config: dict[str, Any], extra: dict[str, Any] | None = None) -> Path:
    """Record what produced a run: config, git commit, python, platform, time."""
    p = Path(run_dir) / "run_meta.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    meta = {"config": config, "git_commit": git_commit(), "python": sys.version.split()[0],
            "platform": platform.platform(), "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"), **(extra or {})}
    p.write_text(json.dumps(meta, indent=2, default=_jsonable), encoding="utf-8")
    return p

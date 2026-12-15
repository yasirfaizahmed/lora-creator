"""Tiny persistent run state so every stage is resumable and idempotent."""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

STAGES = ("prepare", "caption", "audit", "train", "fetch", "eval", "report")


class RunState:
    def __init__(self, run_dir: Path):
        self.path = Path(run_dir) / "state.json"
        self.data: dict[str, Any] = {"stages": {}, "remote": {}}
        if self.path.exists():
            self.data = json.loads(self.path.read_text())
            self.data.setdefault("stages", {})
            self.data.setdefault("remote", {})

    # ---- stage bookkeeping ---------------------------------------------
    def done(self, stage: str) -> bool:
        return self.data["stages"].get(stage, {}).get("status") == "done"

    def mark(self, stage: str, status: str, **details: Any) -> None:
        entry = self.data["stages"].setdefault(stage, {})
        entry.update(details)
        entry["status"] = status
        entry["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        self.save()

    def invalidate_from(self, stage: str) -> None:
        """Mark `stage` and every later stage as not done (e.g. after re-captioning)."""
        idx = STAGES.index(stage)
        for s in STAGES[idx:]:
            if s in self.data["stages"]:
                self.data["stages"][s]["status"] = "stale"
        self.save()

    def stage(self, stage: str) -> dict:
        return self.data["stages"].get(stage, {})

    # ---- remote job handles (modal call id, fal request id, ...) ----------
    @property
    def remote(self) -> dict:
        return self.data["remote"]

    def set_remote(self, **kv: Any) -> None:
        self.data["remote"].update(kv)
        self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".state.", suffix=".json")
        with os.fdopen(fd, "w") as f:
            json.dump(self.data, f, indent=2)
        os.replace(tmp, self.path)

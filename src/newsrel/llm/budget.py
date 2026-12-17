"""Spend ledger. Fail closed: ensure() raises before a call that would exceed a cap."""

from __future__ import annotations

import json
import os
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from newsrel.models import Usage


class BudgetExceeded(Exception):  # noqa: N818 (public name, see docs/design.md)
    pass


class BudgetLedger:
    """Append-only JSONL, one line per billed call. Safe across threads (one lock).

    The cap is enforced against this file, so it is per file: in Lambda each execution
    environment has its own ``/tmp`` ledger (see docs/design.md)."""

    def __init__(self, path: Path, *, total_cap_usd: float) -> None:
        self.path = path
        self.total_cap_usd = total_cap_usd
        self._lock = threading.Lock()
        self._seen: set[str] = set()
        for row in self._rows():
            self._seen.add(str(row.get("request_key", "")))

    def _rows(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        rows: list[dict[str, Any]] = []
        with self.path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rows.append(json.loads(line))
        return rows

    def spent_usd(self, step: str | None = None) -> float:
        with self._lock:
            rows = self._rows()
        return sum(float(r["cost_usd"]) for r in rows if step is None or r.get("step") == step)

    def ensure(self, *, step: str, projected_usd: float, step_cap_usd: float) -> None:
        total = self.spent_usd()
        if total + projected_usd > self.total_cap_usd:
            raise BudgetExceeded(
                f"total cap: spent ${total:.4f} + projected ${projected_usd:.4f} "
                f"> ${self.total_cap_usd:.2f}"
            )
        in_step = self.spent_usd(step)
        if in_step + projected_usd > step_cap_usd:
            raise BudgetExceeded(
                f"step {step!r} cap: spent ${in_step:.4f} + projected ${projected_usd:.4f} "
                f"> ${step_cap_usd:.2f}"
            )

    def record(
        self,
        *,
        step: str,
        model: str,
        usage: Usage,
        cost_usd: float,
        request_key: str,
        idempotent: bool = False,
    ) -> None:
        """Append one row per billed call. A request_key already in the ledger is logged again
        with ``"repeat": true`` (it was billed again), unless ``idempotent``: record/replay
        responses served from a recording were not billed, so a known key is skipped."""
        with self._lock:
            repeat = request_key in self._seen
            if repeat and idempotent:
                return
            self._seen.add(request_key)
            row: dict[str, Any] = {
                "ts": datetime.now(UTC).isoformat(timespec="seconds"),
                "step": step,
                "model": model,
                "usage": usage.model_dump(),
                "cost_usd": round(cost_usd, 8),
                "request_key": request_key,
            }
            if repeat:
                row["repeat"] = True
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, sort_keys=True) + "\n")
                fh.flush()
                os.fsync(fh.fileno())

    def summary(self) -> dict[str, Any]:
        rows = self._rows()
        by_step: dict[str, float] = {}
        for r in rows:
            by_step[r["step"]] = by_step.get(r["step"], 0.0) + float(r["cost_usd"])
        spent = sum(by_step.values())
        return {
            "calls": len(rows),
            "repeat_calls": sum(1 for r in rows if r.get("repeat")),
            "spent_usd": round(spent, 6),
            "total_cap_usd": self.total_cap_usd,
            "remaining_usd": round(self.total_cap_usd - spent, 6),
            "by_step": {k: round(v, 6) for k, v in sorted(by_step.items())},
        }

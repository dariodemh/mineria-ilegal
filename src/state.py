"""Atomic JSON checkpoint manager so long downloads/runs resume cleanly."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import STATE_FILE


def load_state(state_path: Path = STATE_FILE) -> dict[str, Any]:
    if not state_path.exists():
        return {"zones": {}, "benchmark_passed": False, "updated_at": None}
    return json.loads(state_path.read_text(encoding="utf-8"))


def save_state(state: dict[str, Any], state_path: Path = STATE_FILE) -> None:
    state["updated_at"] = datetime.now(timezone.utc).isoformat()
    tmp = state_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(state_path)


def mark_step_done(
    zone_id: str,
    step_name: str,
    payload: dict[str, Any] | None = None,
    state_path: Path = STATE_FILE,
) -> dict[str, Any]:
    state = load_state(state_path)
    z = state.setdefault("zones", {}).setdefault(zone_id, {"steps": {}})
    z["steps"][step_name] = {
        "done": True,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "payload": payload or {},
    }
    save_state(state, state_path)
    return state


def is_step_done(zone_id: str, step_name: str, state_path: Path = STATE_FILE) -> bool:
    state = load_state(state_path)
    return bool(state.get("zones", {}).get(zone_id, {}).get("steps", {}).get(step_name, {}).get("done"))

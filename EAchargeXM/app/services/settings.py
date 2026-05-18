"""Tiny JSON-backed settings store.

The only thing here is the AMap key. User-saved value overrides the
``AMAP_KEY`` env var (which is loaded from ``.env`` at startup). No
masking, no test endpoint, no audit log — this is a defense demo.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path


_LOCK = threading.RLock()
_PATH = Path("runs") / ".settings.json"


def _load() -> dict:
    if not _PATH.exists():
        return {}
    try:
        return json.loads(_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save(data: dict) -> None:
    _PATH.parent.mkdir(parents=True, exist_ok=True)
    _PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                     encoding="utf-8")


def get_user_amap_key() -> str:
    with _LOCK:
        return (_load().get("amap_key") or "").strip()


def set_user_amap_key(key: str) -> None:
    with _LOCK:
        data = _load()
        key = (key or "").strip()
        if key:
            data["amap_key"] = key
        else:
            data.pop("amap_key", None)
        _save(data)


def get_effective_amap_key() -> str:
    """User override beats env."""
    return get_user_amap_key() or os.getenv("AMAP_KEY", "").strip()

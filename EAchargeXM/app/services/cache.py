"""Data cache — keyed by (city, center, side_km).

Skip the two slow / API-bound stages (POI collection + OD matrix) when
a previous run already gathered the same study area. We only cache
``raw/`` and ``processed/`` because those depend purely on geography,
not on the economic / queueing parameters the user might tune. The
``standardized/`` step is cheap and depends on per-run costs, so it
always re-runs.

Cache key
---------
The directory key is built from the city + center coords + side length,
hashed to keep names short and filesystem-safe.

Bundled caches
--------------
``examples/cache/<key>/`` ships pre-computed data for two scenarios:

- Jilin City 20×20 km (thesis baseline)
- Changchun 人民广场 5×5 km (quick-test preset)

so evaluators can demo both without burning AMap quota on every run.
"""

from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path
from typing import Optional

from core.config import RunConfig


CACHE_ROOT = Path("examples") / "cache"
CACHED_SUBDIRS = ["raw", "processed"]   # what we copy in/out


def cache_key(city_name: str, center_location: str, side_km: float) -> str:
    """Build a short, filesystem-safe key for a study area."""
    raw = f"{city_name.strip()}|{center_location.strip()}|{side_km:.2f}"
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]
    safe_city = "".join(c for c in city_name if c.isalnum())[:12] or "run"
    return f"{safe_city}_{int(side_km)}km_{digest}"


def cache_dir_for(cfg: RunConfig) -> Path:
    return CACHE_ROOT / cache_key(cfg.city_name, cfg.center_location, cfg.study_area_side_km)


def is_cached(cfg: RunConfig) -> bool:
    """Cache hit when both raw + processed dirs are non-empty."""
    cd = cache_dir_for(cfg)
    for sub in CACHED_SUBDIRS:
        sd = cd / sub
        if not sd.is_dir() or not any(sd.iterdir()):
            return False
    return True


def restore_to_run(cfg: RunConfig) -> bool:
    """Copy the cached raw/ + processed/ into the run's output dir.

    Returns True if anything was copied.
    """
    if not is_cached(cfg):
        return False
    cd = cache_dir_for(cfg)
    cfg.ensure_dirs()
    for sub in CACHED_SUBDIRS:
        src = cd / sub
        dst = Path(cfg.output_root) / sub
        dst.mkdir(parents=True, exist_ok=True)
        for f in src.iterdir():
            if f.is_file():
                shutil.copy2(f, dst / f.name)
    return True


def save_from_run(cfg: RunConfig) -> bool:
    """Persist a run's raw/ + processed/ into the cache.

    Returns True on success. Idempotent.
    """
    cd = cache_dir_for(cfg)
    cd.mkdir(parents=True, exist_ok=True)
    copied = False
    for sub in CACHED_SUBDIRS:
        src = Path(cfg.output_root) / sub
        if not src.is_dir():
            continue
        dst = cd / sub
        dst.mkdir(parents=True, exist_ok=True)
        for f in src.iterdir():
            if f.is_file():
                shutil.copy2(f, dst / f.name)
                copied = True
    return copied

"""Configuration loading.

`config.yaml` (user copy, git-ignored) overrides `config.example.yaml` (committed defaults).
No secret is ever read from YAML: keys would come from environment variables.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge `override` into a copy of `base`."""
    out = deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load defaults from config.example.yaml, then apply config.yaml (or `path`) on top."""
    with open(ROOT / "config.example.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    user_path = Path(path) if path else ROOT / "config.yaml"
    if user_path.exists():
        with open(user_path, encoding="utf-8") as f:
            cfg = _deep_merge(cfg, yaml.safe_load(f) or {})
    return cfg

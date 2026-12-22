"""Runtime settings and classification thresholds."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    host: str = "0.0.0.0"
    port: int = 8700
    model_name: str = "gpt2"
    device: str = "cuda"
    max_tokens: int = 64  # default limit for prompt plus generated tokens
    max_tokens_cap: int = 96  # the largest limit a request may ask for
    push_top_k: int = 5
    lens_top_k: int = 10
    run_cache_size: int = 8
    cache_dir: Path = ROOT / ".cache"
    thresholds_path: Path = ROOT / "config" / "thresholds.toml"
    concepts_path: Path = ROOT / "data" / "concepts.json"
    library_dir: Path = ROOT / "library"
    frontend_dir: Path = ROOT / "frontend" / "dist"

    @classmethod
    def from_env(cls, **overrides) -> "Settings":
        """Read LENS_<FIELD> environment variables; explicit overrides win."""
        values = {}
        for f in fields(cls):
            raw = os.environ.get(f"LENS_{f.name.upper()}")
            if raw is not None:
                values[f.name] = type(f.default)(raw)
        values.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**values)


def load_thresholds(path: Path) -> dict:
    with open(path, "rb") as fh:
        return tomllib.load(fh)

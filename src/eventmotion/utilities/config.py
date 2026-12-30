"""Configuration loading, hashing and provenance helpers."""

from __future__ import annotations

import copy
import hashlib
import json
import platform
import subprocess
from importlib import metadata
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[3]


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping, raising ``ValueError`` when it is not a mapping."""
    cfg = yaml.safe_load(Path(path).read_text())
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    return cfg


def merged(base: dict[str, Any], override: dict[str, Any] | None) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``; unknown keys are rejected."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if k not in out:
            raise KeyError(f"unknown configuration key {k!r}")
        out[k] = merged(out[k], v) if isinstance(v, dict) and isinstance(out[k], dict) else v
    return out


def config_hash(cfg: dict[str, Any]) -> str:
    """SHA-256 of the canonical JSON serialisation."""
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=float).encode()).hexdigest()


def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file, read in 1 MiB blocks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def environment_info() -> dict[str, Any]:
    """Software and hardware description recorded with every frozen result."""
    pk = ["numpy", "scipy", "pandas", "numba", "opencv-python-headless", "matplotlib", "PyYAML"]
    ver = {}
    for p in pk:
        try:
            ver[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            ver[p] = "not installed"
    cpu = platform.processor()
    try:
        cpu = next(
            ln.split(":")[1].strip() for ln in open("/proc/cpuinfo") if ln.startswith("model name")
        )
    except (OSError, StopIteration):
        pass
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    return {"python": platform.python_version(), "platform": platform.platform(), "cpu": cpu,
            "packages": ver, "code_commit": commit}

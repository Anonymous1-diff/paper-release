#!/usr/bin/env python3
from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]


def repo_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(repo_path(path), "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise TypeError(f"Expected mapping in {path}, got {type(data)!r}")
    return data


def ensure_dir(path: str | Path) -> Path:
    out = repo_path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def ensure_parent(path: str | Path) -> Path:
    out = repo_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def env_with_repo(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    if extra:
        env.update({k: str(v) for k, v in extra.items()})
    return env


def run_python(script: str | Path, args: list[str], env: dict[str, str] | None = None) -> None:
    script_path = repo_path(script)
    cmd = [sys.executable, str(script_path), *[str(x) for x in args]]
    print("[run]", " ".join(shlex.quote(part) for part in cmd))
    subprocess.run(cmd, cwd=REPO_ROOT, env=env_with_repo(env), check=True)


def print_header(title: str) -> None:
    print(f"== {title} ==")

#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipelines.runtime import load_yaml, print_header, run_python


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MEAD preprocess wrapper")
    parser.add_argument("--config-file", default="run_configs/mead.yaml")
    parser.add_argument("--raw-root")
    parser.add_argument("--out-root")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    cfg = load_yaml(args.config_file)
    preprocess = cfg["preprocess"]
    print_header("MEAD Preprocess")
    run_python(
        preprocess["script"],
        [
            "--raw-root",
            args.raw_root or preprocess["raw_root"],
            "--out-root",
            args.out_root or preprocess["out_root"],
            "--actors",
            preprocess["actors"],
            "--levels",
            preprocess["levels"],
            "--clips-per-actor-level",
            str(preprocess.get("clips_per_actor_level", 120)),
            "--workers",
            str(preprocess.get("workers", 8)),
        ],
    )


if __name__ == "__main__":
    main()

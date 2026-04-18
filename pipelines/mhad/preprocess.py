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
    parser = argparse.ArgumentParser(description="MHAD preprocess wrapper")
    parser.add_argument("--config-file", default="run_configs/mhad.yaml")
    parser.add_argument("--dataset-root")
    parser.add_argument("--out-dir")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    cfg = load_yaml(args.config_file)
    preprocess = cfg["preprocess"]
    dataset_root = args.dataset_root or preprocess["dataset_root"]
    out_dir = args.out_dir or preprocess["out_dir"]
    print_header("MHAD Preprocess")
    run_python(
        preprocess["script"],
        [
            "--dataset-root",
            dataset_root,
            "--out-dir",
            out_dir,
            "--mode",
            preprocess.get("mode", "frames"),
        ],
    )


if __name__ == "__main__":
    main()

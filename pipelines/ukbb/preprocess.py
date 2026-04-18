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
    parser = argparse.ArgumentParser(description="UKBB preprocess wrapper")
    parser.add_argument("step", choices=["image-cache", "split", "seg-cache"])
    parser.add_argument("--config-file", default="run_configs/ukbb.yaml")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    cfg = load_yaml(args.config_file)
    preprocess = cfg["preprocess"]

    if args.step == "image-cache":
        print_header("UKBB Image Cache")
        run_python(
            preprocess["image_cache_script"],
            [
                "--mr-root",
                preprocess["mr_root"],
                "--ecg-root",
                preprocess["ecg_root"],
                "--cache-dir",
                preprocess["transform_cache_dir"],
            ],
        )
        return

    if args.step == "split":
        print_header("UKBB Train/Val/Test Split")
        run_python(
            preprocess["split_script"],
            [
                "--cache-dir",
                preprocess["transform_cache_dir"],
                "--out-json",
                preprocess["split_json"],
                "--seed",
                str(preprocess.get("split_seed", 42)),
            ],
        )
        return

    print_header("UKBB Segmentation Cache")
    run_python(
        preprocess["seg_cache_script"],
        [
            "--match-root",
            preprocess["matched_seg_root"],
            "--cache-dir",
            preprocess["seg_cache_dir"],
        ],
    )


if __name__ == "__main__":
    main()

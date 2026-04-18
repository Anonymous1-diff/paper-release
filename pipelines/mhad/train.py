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
    parser = argparse.ArgumentParser(description="MHAD training wrapper")
    parser.add_argument("stage", choices=["stage1", "stage2"])
    parser.add_argument("--config-file", default="run_configs/mhad.yaml")
    parser.add_argument("--restore-from", default="")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    cfg = load_yaml(args.config_file)

    if args.stage == "stage1":
        stage = cfg["train"]["stage1"]
        print_header("MHAD Stage1")
        run_python(
            stage["script"],
            [
                "--config",
                stage["config"],
                "--frames-dir",
                stage["frames_dir"],
                "--out-dir",
                stage["out_dir"],
                "--gpu",
                str(stage.get("gpu", 0)),
            ],
        )
        return

    stage = cfg["train"]["stage2"]
    cmd = [
        "--config",
        stage["config"],
        "--frames-dir",
        stage["frames_dir"],
        "--ae-checkpoint",
        stage["ae_checkpoint"],
        "--out-dir",
        stage["out_dir"],
        "--gpu",
        str(stage.get("gpu", 0)),
        "--batch-size",
        str(stage.get("batch_size", 6)),
        "--final-step",
        str(stage.get("final_step", 86400)),
    ]
    if args.restore_from:
        cmd.extend(["--restore-from", args.restore_from])
    elif stage.get("restore_from"):
        cmd.extend(["--restore-from", stage["restore_from"]])
    print_header("MHAD Stage2")
    run_python(stage["script"], cmd)


if __name__ == "__main__":
    main()

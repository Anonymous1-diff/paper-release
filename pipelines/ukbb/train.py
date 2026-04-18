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
    parser = argparse.ArgumentParser(description="UKBB training wrapper")
    parser.add_argument("stage", choices=["stage1", "stage2"])
    parser.add_argument("--config-file", default="run_configs/ukbb.yaml")
    parser.add_argument("--restore-from", default="")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    cfg = load_yaml(args.config_file)
    train = cfg["train"]

    if args.stage == "stage1":
        stage = train["stage1"]
        print_header("UKBB Stage1")
        run_python(
            stage["script"],
            [
                "--config",
                stage["config"],
                "--log_dir",
                stage["out_dir"],
                "--gpu",
                str(stage.get("gpu", 0)),
                "--split-json",
                stage["split_json"],
                "--seg-cache-root",
                stage["seg_cache_root"],
            ],
        env={
                "UKBB_NNUNET_MODEL_FOLDER": stage["nnunet_model_folder"],
                "UKBB_TRANSFORM_CACHE": stage["transform_cache_dir"],
                "UKBB_SEG_CACHE_DIR": stage["seg_cache_root"],
            },
        )
        return

    stage = train["stage2"]
    cmd = [
        "--gpu",
        str(stage.get("gpu", 0)),
        "--snapshot-dir",
        stage["snapshot_dir"],
        "--img-dir",
        stage["img_dir"],
        "--save_NII_dir",
        stage["save_nii_dir"],
        "--restore-from",
        args.restore_from or stage.get("restore_from", ""),
        "--num-workers",
        str(stage.get("num_workers", 4)),
        "--batch-size",
        str(stage.get("batch_size", 4)),
    ]
    print_header("UKBB Stage2")
    run_python(
        stage["script"],
        cmd,
        env={
            "UKBB_FLOW_CKPT_PATH": stage["flow_ckpt_path"],
            "UKBB_CACHE_ROOT": stage["cache_root"],
            "UKBB_SPLIT_JSON": stage["split_json"],
            "UKBB_SOFT_DTW_MASK_DIR": stage["soft_dtw_mask_dir"],
            "UKBB_SOFT_DTW_TRANSFORM_CACHE": stage["transform_cache_dir"],
            "UKBB_NNUNET_MODEL_FOLDER": stage["nnunet_model_folder"],
            "UKBB_ECG_ENCODER": stage["stmem_encoder_path"],
            "UKBB_WANDB_ENABLE": "0",
        },
    )


if __name__ == "__main__":
    main()

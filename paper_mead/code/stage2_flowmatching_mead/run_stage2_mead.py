#!/usr/bin/env python3
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
os.chdir(REPO_ROOT)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import paper_mhad.train_stage2_flowmatching_dtw_repro as base
from paper_mead.code.stage2_original_diffusion_mead.mead_stage2_dataset_original import MEADStage2Original

# Use protocol-aligned MEAD loader (MUG text space + direct resize + drop unmapped emotions).
base.MHAD = MEADStage2Original


def _set_or_add_arg(argv, key, value):
    if key in argv:
        i = argv.index(key)
        if i + 1 < len(argv):
            argv[i + 1] = value
        else:
            argv.append(value)
    else:
        argv.extend([key, value])


def _ensure_aligned_defaults():
    argv = sys.argv[1:]

    # Force MUG config for MEAD stage2 alignment.
    _set_or_add_arg(argv, "--config", "shared_reference/base_configs/mug128.yaml")

    # Keep paper-aligned training horizon if caller did not set it.
    if "--final-step" not in argv:
        argv.extend(["--final-step", "86400"])

    # Keep flow-matching ODE setting stable.
    if "--train-ode-steps" not in argv:
        argv.extend(["--train-ode-steps", "4"])

    sys.argv = [sys.argv[0]] + argv
    print("[run_stage2_mead] protocol-aligned wrapper active")
    print("[run_stage2_mead] argv:", " ".join(sys.argv[1:]))


if __name__ == "__main__":
    _ensure_aligned_defaults()
    base.main()

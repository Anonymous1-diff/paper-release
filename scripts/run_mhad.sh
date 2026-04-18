#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python pipelines/mhad/preprocess.py
python pipelines/mhad/train.py stage1
python pipelines/mhad/train.py stage2
python pipelines/mhad/infer.py

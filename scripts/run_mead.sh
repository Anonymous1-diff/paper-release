#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python pipelines/mead/preprocess.py
python pipelines/mead/train.py stage1
python pipelines/mead/train.py stage2
python pipelines/mead/infer.py

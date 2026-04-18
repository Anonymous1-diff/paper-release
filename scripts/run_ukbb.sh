#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python pipelines/ukbb/preprocess.py image-cache
python pipelines/ukbb/preprocess.py split
python pipelines/ukbb/preprocess.py seg-cache
python pipelines/ukbb/train.py stage1
python pipelines/ukbb/train.py stage2
python pipelines/ukbb/infer.py

# neurips2026-paper-release

Anonymous release for the exact paper mainline kept for `MHAD`, `MEAD`, and `UKBB`.

This repository keeps only:

- preprocessing
- training
- inference

It does not include metric aggregation, paper table scripts, sweeps, or private experiment outputs.

## What Is Actually Included

The user-facing scripts under `pipelines/` are launch wrappers. The real paper code is included in this repo:

- `paper_mhad/train_stage1_regionmm_repro.py`
- `paper_mhad/train_stage2_flowmatching_dtw_repro.py`
- `paper_mhad/flow_matching_dtw_model.py`
- `paper_mead/code/stage1_regionmm_mead_baseline/run_stage1_mead.py`
- `paper_mead/code/stage2_flowmatching_mead/run_stage2_mead.py`
- `paper_ukbb/train_stage1_ukbb.py`
- `paper_ukbb/train_stage2_ukbb.py`
- `paper_ukbb/models/stage2_flow_diffusion_model.py`
- `paper_ukbb/datasets_ukbb.py`
- `stage1_core/modules/flow_autoenc.py`
- `ecg_encoder/models/`

If you are looking for the actual flow-matching / RegionMM / UKBB stage2 model code, it is in those directories, not in the thin wrappers.

`release_manifest.yaml` records the public-entry to real-script mapping for all three datasets.

## Repository Layout

- `pipelines/`
  - stable public entrypoints for preprocess, train, and infer
- `run_configs/`
  - dataset-level run configuration you should edit first
- `preprocessing/`
  - MHAD and UKBB preprocessing code used before training
- `paper_mhad/`
  - MHAD stage1 + stage2 code used in the paper
- `paper_mead/`
  - MEAD stage1 + stage2 code used in the paper
- `paper_ukbb/`
  - UKBB stage1 + stage2 code used in the paper
- `stage1_core/`
  - shared stage1 modules reused by the paper entry scripts
- `stage2_core/`
  - shared stage2 modules reused by the paper entry scripts
- `shared_reference/`
  - shared base config and model dependencies reused by MHAD and MEAD
- `ecg_encoder/`
  - ECG encoder dependency used by UKBB stage2

## Recommended Environment

Use Python `3.10` or `3.11`. The upstream medical-imaging dependencies are much more stable there than on Python `3.13`.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install pyyaml numpy scipy pillow imageio imageio-ffmpeg opencv-python nibabel matplotlib tqdm einops einops-exts transformers timm torch torchvision torchaudio requests scikit-image flow-vis rotary-embedding-torch voxelmorph nnunetv2 wandb
```

## First Step

Edit these three files before running anything:

- `run_configs/mhad.yaml`
- `run_configs/mead.yaml`
- `run_configs/ukbb.yaml`

Every dataset config controls:

- where raw data lives
- where preprocessed data is written
- where stage1 outputs are written
- where stage2 outputs are written
- which checkpoints are used for inference

## Dataset Pipelines

### MHAD

Paper chain:

1. preprocess cropped frame folders
2. train stage1 RegionMM
3. train stage2 flow matching
4. run stage2 inference

Commands:

```bash
python pipelines/mhad/preprocess.py
python pipelines/mhad/train.py stage1
python pipelines/mhad/train.py stage2
python pipelines/mhad/infer.py
```

Important paths in `run_configs/mhad.yaml`:

- `preprocess.dataset_root`
- `preprocess.out_dir`
- `train.stage1.out_dir`
- `train.stage2.ae_checkpoint`
- `train.stage2.out_dir`
- `infer.stage2_checkpoint`

Outputs:

- stage1 checkpoint: `outputs/mhad/stage1_regionmm/snapshots/RegionMM.pth`
- stage2 checkpoint: `outputs/mhad/stage2_flowmatching/snapshots/...`
- inference GIFs: `outputs/mhad/infer/`

### MEAD

Paper chain:

1. build balanced `mix123` frame folders
2. train stage1 RegionMM
3. train stage2 flow matching
4. run stage2 inference

Commands:

```bash
python pipelines/mead/preprocess.py
python pipelines/mead/train.py stage1
python pipelines/mead/train.py stage2
python pipelines/mead/infer.py
```

Important paths in `run_configs/mead.yaml`:

- `preprocess.raw_root`
- `preprocess.out_root`
- `train.stage1.out_dir`
- `train.stage2.frames_dir`
- `train.stage2.ae_checkpoint`
- `infer.stage2_checkpoint`

Outputs:

- stage1 checkpoint: `outputs/mead/stage1_regionmm_mix123/snapshots/RegionMM.pth`
- stage2 checkpoint: `outputs/mead/stage2_flowmatching/snapshots/...`
- inference GIFs: `outputs/mead/infer/`

### UKBB

Paper chain:

1. build MR cache + transform metadata
2. build train/val/test split
3. build matched segmentation cache
4. train stage1 RegionMM-style teacher flow model
5. train stage2 flow-matching model
6. run stage2 inference

Commands:

```bash
python pipelines/ukbb/preprocess.py image-cache
python pipelines/ukbb/preprocess.py split
python pipelines/ukbb/preprocess.py seg-cache
python pipelines/ukbb/train.py stage1
python pipelines/ukbb/train.py stage2
python pipelines/ukbb/infer.py
```

Important paths in `run_configs/ukbb.yaml`:

- `preprocess.mr_root`
- `preprocess.ecg_root`
- `preprocess.transform_cache_dir`
- `preprocess.split_json`
- `preprocess.matched_seg_root`
- `train.stage1.nnunet_model_folder`
- `train.stage2.flow_ckpt_path`
- `train.stage2.stmem_encoder_path`
- `infer.flow_ckpt_path`
- `infer.stage2_checkpoint`
- `infer.stmem_encoder_path`

Outputs:

- image cache: `data/ukbb/cache_transform/`
- split json: `dataset/NII/mr_ecg_split.json`
- matched seg cache: `data/ukbb/matched_seg_cache/`
- stage1 checkpoint: `outputs/ukbb/stage1_regionmm/...`
- stage2 checkpoint: `outputs/ukbb/stage2_flowmatching/snapshots/...`
- inference NIfTI outputs: `outputs/ukbb/infer/`

## One-Command Runs

If you want the full pipeline entry for each dataset, use:

```bash
bash scripts/run_mhad.sh
bash scripts/run_mead.sh
bash scripts/run_ukbb.sh
```

These call the same public wrappers listed above in paper order.

## Expected Inference Results

- MHAD: side-by-side GIFs with reference, ground truth, and prediction
- MEAD: side-by-side GIFs with reference, ground truth, and prediction
- UKBB: per-case `gt.nii.gz`, `teacher_pred.nii.gz`, and `student_pred.nii.gz`

## Notes

- Some pretrained weights are intentionally not included. You must fill in the checkpoint paths in the config files before running training continuation or inference.
- `pipelines/` is intentionally small; the actual model code is in `paper_mhad/`, `paper_mead/`, `paper_ukbb/`, `stage1_core/`, `stage2_core/`, `shared_reference/`, and `ecg_encoder/`.
- This repo is designed as an anonymous release. Keep your own checkpoints and raw data outside version control.

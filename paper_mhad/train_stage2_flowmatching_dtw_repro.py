#!/usr/bin/env python3
import argparse
import imageio
import inspect
import math
import os
import os.path as osp
import random
import sys
import timeit

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from PIL import Image
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils import data

os.environ["TOKENIZERS_PARALLELISM"] = "false"

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REF_ROOT = os.path.join(REPO_ROOT, "shared_reference")
sys.path = [REF_ROOT, REPO_ROOT] + [p for p in sys.path if p not in (REF_ROOT, REPO_ROOT)]

from misc import Logger, grid2fig, conf2fig  # noqa: E402
from stage2_core.datasets_mhad import MHAD  # noqa: E402
from paper_mhad.flow_matching_dtw_model import FlowMatchingDTW  # noqa: E402

BATCH_SIZE = 6
MAX_EPOCH = 1200
EPOCH_MILESTONES = [800, 1000]
NUM_EXAMPLES_PER_EPOCH = 431
BASE_NUM_STEPS_PER_EPOCH = math.ceil(NUM_EXAMPLES_PER_EPOCH / float(BATCH_SIZE))
DEFAULT_FINAL_STEP = BASE_NUM_STEPS_PER_EPOCH * MAX_EPOCH  # 86400 at batch_size=6

SAVE_VID_EVERY = 1000
SAMPLE_VID_EVERY = 2000
UPDATE_MODEL_EVERY = 3000
SAVE_MODEL_EVERY = BASE_NUM_STEPS_PER_EPOCH * (MAX_EPOCH // 3)


def get_arguments():
    parser = argparse.ArgumentParser(description="Stage2 Flow-Matching+DTW reproduction (MHAD)")
    parser.add_argument("--frames-dir", default="Dataset/UTD-MHAD/frames_lfdm_crop")
    parser.add_argument("--config", default="shared_reference/base_configs/mhad128.yaml")
    parser.add_argument(
        "--ae-checkpoint",
        default="paper_mhad/outputs/stage1_regionmm_lfdm_crop/snapshots/RegionMM_0100_S043100.pth",
    )
    parser.add_argument("--out-dir", default="paper_mhad/outputs/stage2_flowmatching_dtw_repro")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--print-freq", type=int, default=10)
    parser.add_argument("--save-img-freq", type=int, default=100)
    parser.add_argument("--save-vid-freq", type=int, default=SAVE_VID_EVERY)
    parser.add_argument("--sample-vid-freq", type=int, default=SAMPLE_VID_EVERY)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--input-size", type=int, default=128)
    parser.add_argument("--n-frames", type=int, default=40)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--restore-from", default="")
    parser.add_argument("--set-start", action="store_true")
    parser.add_argument("--start-step", type=int, default=0)
    parser.add_argument("--final-step", type=int, default=DEFAULT_FINAL_STEP)
    parser.add_argument("--save-pred-every", type=int, default=SAVE_MODEL_EVERY)
    parser.add_argument("--update-pred-every", type=int, default=UPDATE_MODEL_EVERY)

    parser.add_argument("--only-use-flow", dest="only_use_flow", action="store_true")
    parser.add_argument("--with-rec-loss", dest="only_use_flow", action="store_false")
    parser.set_defaults(only_use_flow=True)
    parser.add_argument("--null-cond-prob", type=float, default=0.1)
    parser.add_argument("--use-residual-flow", action="store_true", default=False)

    parser.add_argument("--phi-embed-dim", type=int, default=128)
    parser.add_argument("--phi-identity-prob", type=float, default=0.3)
    parser.add_argument("--phi-noise-scale", type=float, default=0.2)
    parser.add_argument("--ref-fea-ch", type=int, default=256)

    parser.add_argument("--soft-dtw-enable", action="store_true")
    parser.add_argument("--soft-dtw-weight", type=float, default=0.01)
    parser.add_argument("--soft-dtw-gamma", type=float, default=0.1)
    parser.add_argument("--soft-dtw-window", type=int, default=6)
    parser.add_argument("--soft-dtw-warmup-steps", type=int, default=2000)
    parser.add_argument("--soft-dtw-every", type=int, default=5,
                        help="Apply soft-DTW phase loss every N steps after warmup. 1 means every step.")
    parser.add_argument("--soft-dtw-use-roi", action="store_true")
    parser.add_argument("--soft-dtw-lower-face-only", action="store_true",
                        help="Restrict soft-DTW NCC curve to lower-face mask only.")
    parser.add_argument("--soft-dtw-roi-topk", type=float, default=0.2)
    parser.add_argument("--soft-dtw-downsample", type=int, default=2)

    parser.add_argument("--sample-ode-steps", type=int, default=20)
    parser.add_argument("--train-ode-steps", type=int, default=4)

    # Generic cross-dataset robust supervision knobs
    parser.add_argument("--conf-floor", type=float, default=0.05)
    parser.add_argument("--uncertainty-beta", type=float, default=1.0)
    parser.add_argument("--uncertainty-min-weight", type=float, default=0.2)
    parser.add_argument("--supervision-weight", type=float, default=0.25)
    parser.add_argument("--roi-loss-weight", type=float, default=2.0)
    parser.add_argument("--roi-topk", type=float, default=0.2)
    parser.add_argument("--clamp-pred-conf", action="store_true",
                        help="Clamp predicted occlusion/conf to [0,1] before using generator forward_with_flow.")
    parser.add_argument("--delta-mag-weight", type=float, default=0.0,
                        help="Extra weight for residual-flow magnitude matching to avoid under-motion.")
    parser.add_argument("--flow-temporal-match-weight", type=float, default=0.0,
                        help="Match temporal derivative of predicted residual flow to teacher residual flow.")
    parser.add_argument("--flow-spatial-tv-weight", type=float, default=0.0,
                        help="Spatial TV penalty on predicted residual flow to suppress jitter.")
    parser.add_argument("--conf-temporal-tv-weight", type=float, default=0.0,
                        help="Temporal TV penalty on predicted conf/occlusion.")
    parser.add_argument("--flow-temporal-accel-weight", type=float, default=0.0,
                        help="Second-order temporal derivative matching for residual flow (anti-jitter).")
    parser.add_argument("--flow-temporal-filter-alpha", type=float, default=0.0,
                        help="EMA smoothing alpha for predicted flow over time; 0 disables.")
    parser.add_argument("--conf-temporal-filter-alpha", type=float, default=0.0,
                        help="EMA smoothing alpha for predicted conf over time; 0 disables.")
    parser.add_argument("--bg-static-weight", type=float, default=0.0,
                        help="Weight for suppressing residual flow in low-motion background regions.")
    parser.add_argument("--bg-temporal-weight", type=float, default=0.0,
                        help="Weight for background temporal consistency (reduce flicker/noise).")
    parser.add_argument("--bg-lowmotion-ratio", type=float, default=0.7,
                        help="Fraction of lowest-motion pixels treated as background at each frame.")
    parser.add_argument("--bg-conf-min", type=float, default=0.2,
                        help="Minimum teacher confidence used in background mask weighting.")
    parser.add_argument("--conf-overflow-weight", type=float, default=0.0,
                        help="Penalty weight for predicted raw conf values outside [0,1] before clamp.")
    parser.add_argument("--flow-mag-ratio-upper", type=float, default=0.0,
                        help="Upper bound for sample/teacher residual-flow magnitude ratio; 0 disables.")
    parser.add_argument("--flow-mag-ratio-weight", type=float, default=0.0,
                        help="Hinge penalty weight when flow magnitude ratio exceeds upper bound.")
    parser.add_argument("--flow-dt-ratio-upper", type=float, default=0.0,
                        help="Upper bound for sample/teacher temporal-flow-change ratio; 0 disables.")
    parser.add_argument("--flow-dt-ratio-weight", type=float, default=0.0,
                        help="Hinge penalty weight when temporal-flow-change ratio exceeds upper bound.")
    parser.add_argument("--hf-delta-mag-weight", type=float, default=0.0,
                        help="Extra weighted delta-magnitude supervision for high-frequency moving regions.")
    parser.add_argument("--hf-delta-mag-topk", type=float, default=0.1,
                        help="Top-k ratio of textured+moving positions used by hf delta-mag weighting.")
    parser.add_argument("--hf-delta-mag-boost", type=float, default=2.0,
                        help="Additional multiplicative weight on selected hf regions.")
    parser.add_argument("--id-bypass-strength", type=float, default=0.0,
                        help="Blend reference texture back into low-motion facial regions.")
    parser.add_argument("--id-bypass-motion-topk", type=float, default=0.18,
                        help="Top-k motion ratio treated as active facial motion and excluded from identity bypass.")
    parser.add_argument("--id-bypass-face-radius-x", type=float, default=0.34)
    parser.add_argument("--id-bypass-face-radius-y", type=float, default=0.44)
    parser.add_argument("--id-bypass-face-center-y", type=float, default=0.52)
    parser.add_argument("--id-bypass-lower-face-relax", type=float, default=1.0,
                        help="Relax identity bypass strength only in lower-face region; <1 allows larger mouth/jaw motion.")
    parser.add_argument("--id-bypass-lower-face-start-y", type=float, default=0.58,
                        help="Normalized y start for lower-face relax mask.")
    parser.add_argument("--id-bypass-lower-face-softness", type=float, default=0.08,
                        help="Soft transition width for lower-face relax mask.")
    parser.add_argument("--bg-bypass-strength", type=float, default=0.0,
                        help="Blend reference image into background region to suppress noise.")
    parser.add_argument("--hf-delta-lower-face-only", action="store_true",
                        help="Restrict high-frequency delta-mag recover to lower-face region only.")
    parser.add_argument("--adaptive-fusion-strength", type=float, default=0.0,
                        help="Extra lower-face adaptive relax driven by motion and detail energy.")
    parser.add_argument("--adaptive-fusion-motion-power", type=float, default=1.0,
                        help="Power used on motion term in adaptive lower-face fusion.")
    parser.add_argument("--adaptive-fusion-detail-power", type=float, default=1.0,
                        help="Power used on detail-energy term in adaptive lower-face fusion.")
    parser.add_argument("--detail-bank-strength", type=float, default=0.0,
                        help="Inject lower-face high-frequency reference detail after bypass fusion.")
    parser.add_argument("--detail-bank-kernel", type=int, default=5,
                        help="Blur kernel size used to extract reference high-frequency detail bank.")
    parser.add_argument("--detail-bank-motion-gate", type=float, default=0.5,
                        help="Minimum motion gate used when applying lower-face detail bank.")
    parser.add_argument("--render-bg-source-weight", type=float, default=0.0,
                        help="Source-image background blend strength in integrated EAT-style render refine.")
    parser.add_argument("--render-bg-temporal-weight", type=float, default=0.0,
                        help="Temporal background smoothing weight in integrated EAT-style render refine.")
    parser.add_argument("--render-eye-sharpen", type=float, default=0.0,
                        help="Eye-region sharpen strength in integrated EAT-style render refine.")
    parser.add_argument("--source-anchor-strength", type=float, default=0.0,
                        help="Fuse source-face anchor statistics back into the original text condition.")
    parser.add_argument("--source-anchor-dropout", type=float, default=0.0,
                        help="Batch-wise dropout on source-anchor condition during training.")
    parser.add_argument("--audio-temporal-strength", type=float, default=0.0,
                        help="Strength of time-varying audio feature injection into cond_spatial.")
    parser.add_argument("--audio-feature-dim", type=int, default=28,
                        help="Feature channels per frame for EAT-style audio driving.")

    return parser.parse_args()


def sample_img(rec_img_batch, idx=0, mean=(0.0, 0.0, 0.0)):
    rec_img = rec_img_batch[idx].permute(1, 2, 0).data.cpu().numpy().copy()
    rec_img += np.array(mean) / 255.0
    rec_img = np.clip(rec_img, 0, 1)
    rec_img *= 255
    return np.array(rec_img, np.uint8)


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / max(1, self.count)


def main():
    args = get_arguments()
    os.chdir(REPO_ROOT)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    cudnn.enabled = True
    cudnn.benchmark = True
    setup_seed(args.seed)

    # Keep training schedule/sample budget aligned when batch size changes.
    num_steps_per_epoch = math.ceil(NUM_EXAMPLES_PER_EPOCH / float(args.batch_size))
    if args.final_step == DEFAULT_FINAL_STEP and args.batch_size != BATCH_SIZE:
        aligned_final_step = num_steps_per_epoch * MAX_EPOCH
        print(
            f"[schedule] batch_size={args.batch_size} detected; "
            f"auto-adjust final_step {args.final_step} -> {aligned_final_step}"
        )
        args.final_step = aligned_final_step
    if args.save_pred_every == SAVE_MODEL_EVERY and args.batch_size != BATCH_SIZE:
        aligned_save_every = num_steps_per_epoch * (MAX_EPOCH // 3)
        print(
            f"[schedule] batch_size={args.batch_size} detected; "
            f"auto-adjust save_pred_every {args.save_pred_every} -> {aligned_save_every}"
        )
        args.save_pred_every = aligned_save_every

    snapshot_dir = os.path.join(args.out_dir, "snapshots")
    imgshot_dir = os.path.join(args.out_dir, "imgshots")
    vidshot_dir = os.path.join(args.out_dir, "vidshots")
    sample_dir = os.path.join(args.out_dir, "sample")
    os.makedirs(snapshot_dir, exist_ok=True)
    os.makedirs(imgshot_dir, exist_ok=True)
    os.makedirs(vidshot_dir, exist_ok=True)
    os.makedirs(sample_dir, exist_ok=True)

    log_path = os.path.join(snapshot_dir, f"B{args.batch_size:04d}E{MAX_EPOCH:04d}.log")
    sys.stdout = Logger(log_path, sys.stdout)

    print("=== Stage2 Flow-Matching+DTW Repro ===")
    print(f"repo_root: {REPO_ROOT}")
    print(f"frames_dir: {args.frames_dir}")
    print(f"config: {args.config}")
    print(f"ae_checkpoint: {args.ae_checkpoint}")
    print(f"restore_from: {args.restore_from if args.restore_from else None}")
    print(f"out_dir: {args.out_dir}")
    print(f"batch_size: {args.batch_size}")
    print(f"n_frames: {args.n_frames}")
    print(f"num_steps_per_epoch: {num_steps_per_epoch}")
    print(f"final_step: {args.final_step}")
    print(f"paper_aligned_final_step(single-gpu): {DEFAULT_FINAL_STEP}")
    print(f"soft_dtw_enable: {args.soft_dtw_enable}")
    print(f"soft_dtw_weight: {args.soft_dtw_weight}")
    print(f"soft_dtw_every: {args.soft_dtw_every}")
    print(f"soft_dtw_lower_face_only: {args.soft_dtw_lower_face_only}")
    print(f"only_use_flow: {args.only_use_flow}")
    print(f"train_ode_steps: {args.train_ode_steps}")
    print(f"conf_floor: {args.conf_floor}")
    print(f"uncertainty_beta: {args.uncertainty_beta}")
    print(f"uncertainty_min_weight: {args.uncertainty_min_weight}")
    print(f"supervision_weight: {args.supervision_weight}")
    print(f"roi_loss_weight: {args.roi_loss_weight}")
    print(f"roi_topk: {args.roi_topk}")
    print(f"clamp_pred_conf: {args.clamp_pred_conf}")
    print(f"delta_mag_weight: {args.delta_mag_weight}")
    print(f"flow_temporal_match_weight: {args.flow_temporal_match_weight}")
    print(f"flow_spatial_tv_weight: {args.flow_spatial_tv_weight}")
    print(f"conf_temporal_tv_weight: {args.conf_temporal_tv_weight}")
    print(f"flow_temporal_accel_weight: {args.flow_temporal_accel_weight}")
    print(f"flow_temporal_filter_alpha: {args.flow_temporal_filter_alpha}")
    print(f"conf_temporal_filter_alpha: {args.conf_temporal_filter_alpha}")
    print(f"bg_static_weight: {args.bg_static_weight}")
    print(f"bg_temporal_weight: {args.bg_temporal_weight}")
    print(f"bg_lowmotion_ratio: {args.bg_lowmotion_ratio}")
    print(f"bg_conf_min: {args.bg_conf_min}")
    print(f"conf_overflow_weight: {args.conf_overflow_weight}")
    print(f"flow_mag_ratio_upper: {args.flow_mag_ratio_upper}")
    print(f"flow_mag_ratio_weight: {args.flow_mag_ratio_weight}")
    print(f"flow_dt_ratio_upper: {args.flow_dt_ratio_upper}")
    print(f"flow_dt_ratio_weight: {args.flow_dt_ratio_weight}")
    print(f"hf_delta_mag_weight: {args.hf_delta_mag_weight}")
    print(f"hf_delta_mag_topk: {args.hf_delta_mag_topk}")
    print(f"hf_delta_mag_boost: {args.hf_delta_mag_boost}")
    print(f"id_bypass_strength: {args.id_bypass_strength}")
    print(f"id_bypass_motion_topk: {args.id_bypass_motion_topk}")
    print(f"id_bypass_face_radius_x: {args.id_bypass_face_radius_x}")
    print(f"id_bypass_face_radius_y: {args.id_bypass_face_radius_y}")
    print(f"id_bypass_face_center_y: {args.id_bypass_face_center_y}")
    print(f"id_bypass_lower_face_relax: {args.id_bypass_lower_face_relax}")
    print(f"id_bypass_lower_face_start_y: {args.id_bypass_lower_face_start_y}")
    print(f"id_bypass_lower_face_softness: {args.id_bypass_lower_face_softness}")
    print(f"bg_bypass_strength: {args.bg_bypass_strength}")
    print(f"hf_delta_lower_face_only: {args.hf_delta_lower_face_only}")
    print(f"adaptive_fusion_strength: {args.adaptive_fusion_strength}")
    print(f"adaptive_fusion_motion_power: {args.adaptive_fusion_motion_power}")
    print(f"adaptive_fusion_detail_power: {args.adaptive_fusion_detail_power}")
    print(f"detail_bank_strength: {args.detail_bank_strength}")
    print(f"detail_bank_kernel: {args.detail_bank_kernel}")
    print(f"detail_bank_motion_gate: {args.detail_bank_motion_gate}")
    print(f"source_anchor_strength: {args.source_anchor_strength}")
    print(f"source_anchor_dropout: {args.source_anchor_dropout}")
    print(f"audio_temporal_strength: {args.audio_temporal_strength}")
    print(f"audio_feature_dim: {args.audio_feature_dim}")

    if not os.path.isfile(args.ae_checkpoint):
        raise FileNotFoundError(f"AE checkpoint not found: {args.ae_checkpoint}")

    model_kwargs = dict(
        lr=args.learning_rate,
        is_train=True,
        img_size=args.input_size // 4,
        num_frames=args.n_frames,
        only_use_flow=args.only_use_flow,
        use_residual_flow=args.use_residual_flow,
        null_cond_prob=args.null_cond_prob,
        config_pth=args.config,
        pretrained_pth=args.ae_checkpoint,
        phi_embed_dim=args.phi_embed_dim,
        phi_identity_prob=args.phi_identity_prob,
        phi_noise_scale=args.phi_noise_scale,
        ref_fea_channels=args.ref_fea_ch,
        soft_dtw_enable=args.soft_dtw_enable,
        soft_dtw_weight=args.soft_dtw_weight,
        soft_dtw_gamma=args.soft_dtw_gamma,
        soft_dtw_window=args.soft_dtw_window,
        soft_dtw_warmup_steps=args.soft_dtw_warmup_steps,
        soft_dtw_every=args.soft_dtw_every,
        soft_dtw_use_roi=args.soft_dtw_use_roi,
        soft_dtw_lower_face_only=args.soft_dtw_lower_face_only,
        soft_dtw_roi_topk=args.soft_dtw_roi_topk,
        soft_dtw_downsample=args.soft_dtw_downsample,
        train_ode_steps=args.train_ode_steps,
        conf_floor=args.conf_floor,
        uncertainty_beta=args.uncertainty_beta,
        uncertainty_min_weight=args.uncertainty_min_weight,
        supervision_weight=args.supervision_weight,
        roi_loss_weight=args.roi_loss_weight,
        roi_topk=args.roi_topk,
        clamp_pred_conf=args.clamp_pred_conf,
        delta_mag_weight=args.delta_mag_weight,
        flow_temporal_match_weight=args.flow_temporal_match_weight,
        flow_spatial_tv_weight=args.flow_spatial_tv_weight,
        conf_temporal_tv_weight=args.conf_temporal_tv_weight,
        flow_temporal_accel_weight=args.flow_temporal_accel_weight,
        flow_temporal_filter_alpha=args.flow_temporal_filter_alpha,
        conf_temporal_filter_alpha=args.conf_temporal_filter_alpha,
        bg_static_weight=args.bg_static_weight,
        bg_temporal_weight=args.bg_temporal_weight,
        bg_lowmotion_ratio=args.bg_lowmotion_ratio,
        bg_conf_min=args.bg_conf_min,
        conf_overflow_weight=args.conf_overflow_weight,
        flow_mag_ratio_upper=args.flow_mag_ratio_upper,
        flow_mag_ratio_weight=args.flow_mag_ratio_weight,
        flow_dt_ratio_upper=args.flow_dt_ratio_upper,
        flow_dt_ratio_weight=args.flow_dt_ratio_weight,
        hf_delta_mag_weight=args.hf_delta_mag_weight,
        hf_delta_mag_topk=args.hf_delta_mag_topk,
        hf_delta_mag_boost=args.hf_delta_mag_boost,
        id_bypass_strength=args.id_bypass_strength,
        id_bypass_motion_topk=args.id_bypass_motion_topk,
        id_bypass_face_radius_x=args.id_bypass_face_radius_x,
        id_bypass_face_radius_y=args.id_bypass_face_radius_y,
        id_bypass_face_center_y=args.id_bypass_face_center_y,
        id_bypass_lower_face_relax=args.id_bypass_lower_face_relax,
        id_bypass_lower_face_start_y=args.id_bypass_lower_face_start_y,
        id_bypass_lower_face_softness=args.id_bypass_lower_face_softness,
        bg_bypass_strength=args.bg_bypass_strength,
        hf_delta_lower_face_only=args.hf_delta_lower_face_only,
        adaptive_fusion_strength=args.adaptive_fusion_strength,
        adaptive_fusion_motion_power=args.adaptive_fusion_motion_power,
        adaptive_fusion_detail_power=args.adaptive_fusion_detail_power,
        detail_bank_strength=args.detail_bank_strength,
        detail_bank_kernel=args.detail_bank_kernel,
        detail_bank_motion_gate=args.detail_bank_motion_gate,
        render_bg_source_weight=args.render_bg_source_weight,
        render_bg_temporal_weight=args.render_bg_temporal_weight,
        render_eye_sharpen=args.render_eye_sharpen,
        source_anchor_strength=args.source_anchor_strength,
        source_anchor_dropout=args.source_anchor_dropout,
        audio_temporal_strength=args.audio_temporal_strength,
        audio_feature_dim=args.audio_feature_dim,
    )
    sig = inspect.signature(FlowMatchingDTW.__init__)
    accepted = set(sig.parameters.keys())
    filtered = {k: v for k, v in model_kwargs.items() if k in accepted}
    dropped = sorted([k for k in model_kwargs.keys() if k not in accepted])
    if dropped:
        print(f"[warn] dropped unsupported FlowMatchingDTW kwargs: {dropped}")
    model = FlowMatchingDTW(**filtered).cuda()

    optimizer_state_loaded = False
    if args.restore_from:
        if not os.path.isfile(args.restore_from):
            raise FileNotFoundError(f"restore checkpoint not found: {args.restore_from}")
        print(f"=> loading checkpoint {args.restore_from}")
        checkpoint = torch.load(args.restore_from, map_location="cpu")

        if "example" in checkpoint and args.set_start:
            args.start_step = int(math.ceil(checkpoint["example"] / args.batch_size))
            print(f"=> set_start enabled, start_step={args.start_step}")

        if "flowmatch" in checkpoint:
            model.flowmatch.load_state_dict(checkpoint["flowmatch"])
        elif "unet" in checkpoint:
            model.unet.load_state_dict(checkpoint["unet"])
        else:
            raise RuntimeError("checkpoint missing flowmatch/unet weights")

        if "aux_state" in checkpoint:
            model.load_aux_state_dict(checkpoint["aux_state"])

        if "optimizer_diff" in checkpoint:
            try:
                model.optimizer_diff.load_state_dict(checkpoint["optimizer_diff"])
                optimizer_state_loaded = True
            except ValueError as exc:
                print(f"=> warning: optimizer state load skipped due to param-group mismatch: {exc}")
        print("=> checkpoint loaded")
    else:
        print("NO checkpoint found! start from scratch")

    setup_seed(args.seed)
    dataset_kwargs = dict(
        data_dir=args.frames_dir,
        image_size=args.input_size,
        num_frames=args.n_frames,
        color_jitter=True,
        split_train_test=True,
        sampling="random",
        mean=(0.0, 0.0, 0.0),
    )
    if "return_audio_features" in inspect.signature(MHAD.__init__).parameters:
        dataset_kwargs["return_audio_features"] = args.audio_temporal_strength > 0.0
        dataset_kwargs["audio_feature_dim"] = args.audio_feature_dim
    trainloader = data.DataLoader(
        MHAD(
            **dataset_kwargs,
        ),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    losses_rec = AverageMeter()
    losses_warp = AverageMeter()
    losses_phase = AverageMeter()
    losses_sup = AverageMeter()
    losses_smooth = AverageMeter()
    losses_bg_flow = AverageMeter()
    losses_bg_temp = AverageMeter()
    bg_weights_mean = AverageMeter()
    weights_mean = AverageMeter()
    delta_mag_ratio = AverageMeter()
    delta_t_ratio = AverageMeter()

    cnt = 0
    actual_step = args.start_step
    start_epoch = int(math.ceil((args.start_step * args.batch_size) / NUM_EXAMPLES_PER_EPOCH))
    scheduler_last_epoch = start_epoch - 1 if optimizer_state_loaded else -1
    if scheduler_last_epoch >= 0:
        for group in model.optimizer_diff.param_groups:
            group.setdefault("initial_lr", group["lr"])
    scheduler = MultiStepLR(model.optimizer_diff, EPOCH_MILESTONES, gamma=0.1, last_epoch=scheduler_last_epoch)
    print(f"epoch {start_epoch}, lr={model.optimizer_diff.param_groups[0]['lr']:.7f}")

    while actual_step < args.final_step:
        iter_end = timeit.default_timer()
        for _, batch in enumerate(trainloader):
            actual_step = int(args.start_step + cnt)
            data_time.update(timeit.default_timer() - iter_end)

            audio_feats = None
            if len(batch) == 4:
                real_vids, ref_texts, real_names, audio_feats = batch
            else:
                real_vids, ref_texts, real_names = batch
            ref_imgs = real_vids[:, :, 0, :, :].clone().detach()
            bs = real_vids.size(0)

            model.set_train_input(ref_img=ref_imgs, real_vid=real_vids, ref_text=ref_texts, train_audio_feat=audio_feats)
            model.optimize_parameters()

            batch_time.update(timeit.default_timer() - iter_end)
            iter_end = timeit.default_timer()

            losses.update(float(model.loss), bs)
            losses_rec.update(float(model.rec_loss), bs)
            losses_warp.update(float(model.rec_warp_loss), bs)
            losses_phase.update(float(model.phase_loss), bs)
            losses_sup.update(float(model.flow_sup_loss), bs)
            losses_smooth.update(float(model.flow_smooth_loss), bs)
            losses_bg_flow.update(float(model.bg_flow_loss), bs)
            losses_bg_temp.update(float(model.bg_temporal_loss), bs)
            bg_weights_mean.update(float(model.bg_weight_mean), bs)
            weights_mean.update(float(model.weight_mean), bs)
            delta_mag_ratio.update(float(model.delta_mag_ratio), bs)
            delta_t_ratio.update(float(model.delta_t_ratio), bs)

            if actual_step % args.print_freq == 0:
                print(
                    f"iter:[{cnt}]{actual_step}/{args.final_step}\t"
                    f"loss {losses.val:.7f} ({losses.avg:.7f})\t"
                    f"loss_rec {losses_rec.val:.4f} ({losses_rec.avg:.4f})\t"
                    f"loss_warp {losses_warp.val:.4f} ({losses_warp.avg:.4f})\t"
                    f"sup {losses_sup.val:.4f} ({losses_sup.avg:.4f})\t"
                    f"smooth {losses_smooth.val:.4f} ({losses_smooth.avg:.4f})\t"
                    f"bgF {losses_bg_flow.val:.4f} ({losses_bg_flow.avg:.4f})\t"
                    f"bgT {losses_bg_temp.val:.4f} ({losses_bg_temp.avg:.4f})\t"
                    f"magR {delta_mag_ratio.val:.3f} ({delta_mag_ratio.avg:.3f})\t"
                    f"dTR {delta_t_ratio.val:.3f} ({delta_t_ratio.avg:.3f})\t"
                    f"w_mean {weights_mean.val:.4f} ({weights_mean.avg:.4f})\t"
                    f"bg_w {bg_weights_mean.val:.4f} ({bg_weights_mean.avg:.4f})\t"
                    f"phase {losses_phase.val:.6f} ({losses_phase.avg:.6f})"
                )

            if actual_step % args.save_img_freq == 0:
                msz = ref_imgs.shape[-1]
                mid = args.n_frames // 2
                new_im = Image.new("RGB", (msz * 5, msz * 2))
                new_im.paste(Image.fromarray(sample_img(ref_imgs), "RGB"), (0, 0))
                new_im.paste(Image.fromarray(sample_img(real_vids[:, :, mid, :, :]), "RGB"), (0, msz))
                new_im.paste(Image.fromarray(sample_img(model.real_out_vid[:, :, mid, :, :]), "RGB"), (msz, 0))
                new_im.paste(Image.fromarray(sample_img(model.real_warped_vid[:, :, mid, :, :]), "RGB"), (msz, msz))
                new_im.paste(Image.fromarray(sample_img(model.fake_out_vid[:, :, mid, :, :]), "RGB"), (msz * 2, 0))
                new_im.paste(Image.fromarray(sample_img(model.fake_warped_vid[:, :, mid, :, :]), "RGB"), (msz * 2, msz))
                new_im.paste(
                    Image.fromarray(
                        grid2fig(model.real_vid_grid[0, :, mid].permute((1, 2, 0)).data.cpu().numpy(), grid_size=32, img_size=msz),
                        "RGB",
                    ),
                    (msz * 3, 0),
                )
                new_im.paste(
                    Image.fromarray(
                        grid2fig(model.fake_vid_grid[0, :, mid].permute((1, 2, 0)).data.cpu().numpy(), grid_size=32, img_size=msz),
                        "RGB",
                    ),
                    (msz * 3, msz),
                )
                new_im.paste(Image.fromarray(conf2fig(model.real_vid_conf[0, :, mid]), "L"), (msz * 4, 0))
                new_im.paste(Image.fromarray(conf2fig(model.fake_vid_conf[0, :, mid]), "L"), (msz * 4, msz))
                name = f"B{args.batch_size:04d}_S{actual_step:06d}_{real_names[0]}.png"
                new_im.save(os.path.join(imgshot_dir, name))

            if actual_step % args.save_vid_freq == 0 and cnt != 0:
                nf = real_vids.size(2)
                msz = ref_imgs.shape[-1]
                frames = []
                for t in range(nf):
                    canvas = Image.new("RGB", (msz * 5, msz * 2))
                    canvas.paste(Image.fromarray(sample_img(ref_imgs), "RGB"), (0, 0))
                    canvas.paste(Image.fromarray(sample_img(real_vids[:, :, t, :, :]), "RGB"), (0, msz))
                    canvas.paste(Image.fromarray(sample_img(model.real_out_vid[:, :, t, :, :]), "RGB"), (msz, 0))
                    canvas.paste(Image.fromarray(sample_img(model.real_warped_vid[:, :, t, :, :]), "RGB"), (msz, msz))
                    canvas.paste(Image.fromarray(sample_img(model.fake_out_vid[:, :, t, :, :]), "RGB"), (msz * 2, 0))
                    canvas.paste(Image.fromarray(sample_img(model.fake_warped_vid[:, :, t, :, :]), "RGB"), (msz * 2, msz))
                    canvas.paste(
                        Image.fromarray(
                            grid2fig(model.real_vid_grid[0, :, t].permute((1, 2, 0)).data.cpu().numpy(), grid_size=32, img_size=msz),
                            "RGB",
                        ),
                        (msz * 3, 0),
                    )
                    canvas.paste(
                        Image.fromarray(
                            grid2fig(model.fake_vid_grid[0, :, t].permute((1, 2, 0)).data.cpu().numpy(), grid_size=32, img_size=msz),
                            "RGB",
                        ),
                        (msz * 3, msz),
                    )
                    canvas.paste(Image.fromarray(conf2fig(model.real_vid_conf[0, :, t]), "L"), (msz * 4, 0))
                    canvas.paste(Image.fromarray(conf2fig(model.fake_vid_conf[0, :, t]), "L"), (msz * 4, msz))
                    frames.append(np.array(canvas))
                name = f"B{args.batch_size:04d}_S{actual_step:06d}_{real_names[0]}.gif"
                imageio.mimsave(os.path.join(vidshot_dir, name), frames)

            if actual_step % args.sample_vid_freq == 0 and cnt != 0:
                sample_audio = None if audio_feats is None else audio_feats[0].unsqueeze(dim=0)
                model.set_sample_input(
                    sample_img=ref_imgs[0].unsqueeze(dim=0),
                    sample_text=[ref_texts[0]],
                    sample_audio_feat=sample_audio,
                )
                model.sample_one_video(cond_scale=1.0, steps=args.sample_ode_steps)

                nf = real_vids.size(2)
                msz = ref_imgs.shape[-1]
                frames = []
                for t in range(nf):
                    canvas = Image.new("RGB", (msz * 5, msz * 2))
                    canvas.paste(Image.fromarray(sample_img(ref_imgs), "RGB"), (0, 0))
                    canvas.paste(Image.fromarray(sample_img(real_vids[:, :, t, :, :]), "RGB"), (0, msz))
                    canvas.paste(Image.fromarray(sample_img(model.real_out_vid[:, :, t, :, :]), "RGB"), (msz, 0))
                    canvas.paste(Image.fromarray(sample_img(model.real_warped_vid[:, :, t, :, :]), "RGB"), (msz, msz))
                    canvas.paste(Image.fromarray(sample_img(model.sample_out_vid[:, :, t, :, :]), "RGB"), (msz * 2, 0))
                    canvas.paste(Image.fromarray(sample_img(model.sample_warped_vid[:, :, t, :, :]), "RGB"), (msz * 2, msz))
                    canvas.paste(
                        Image.fromarray(
                            grid2fig(model.real_vid_grid[0, :, t].permute((1, 2, 0)).data.cpu().numpy(), grid_size=32, img_size=msz),
                            "RGB",
                        ),
                        (msz * 3, 0),
                    )
                    canvas.paste(
                        Image.fromarray(
                            grid2fig(model.sample_vid_grid[0, :, t].permute((1, 2, 0)).data.cpu().numpy(), grid_size=32, img_size=msz),
                            "RGB",
                        ),
                        (msz * 3, msz),
                    )
                    canvas.paste(Image.fromarray(conf2fig(model.real_vid_conf[0, :, t]), "L"), (msz * 4, 0))
                    canvas.paste(Image.fromarray(conf2fig(model.sample_vid_conf[0, :, t]), "L"), (msz * 4, msz))
                    frames.append(np.array(canvas))

                name = f"B{args.batch_size:04d}_S{actual_step:06d}_{real_names[0]}.gif"
                imageio.mimsave(os.path.join(sample_dir, name), frames)

            if actual_step % args.save_pred_every == 0 and cnt != 0:
                torch.save(
                    {
                        "example": actual_step * args.batch_size,
                        "flowmatch": model.flowmatch.state_dict(),
                        "aux_state": model.aux_state_dict(),
                        "unet": model.unet.state_dict(),
                        "optimizer_diff": model.optimizer_diff.state_dict(),
                    },
                    osp.join(snapshot_dir, f"flowmatch_{args.batch_size:04d}_S{actual_step:06d}.pth"),
                )

            if actual_step % args.update_pred_every == 0 and cnt != 0:
                torch.save(
                    {
                        "example": actual_step * args.batch_size,
                        "flowmatch": model.flowmatch.state_dict(),
                        "aux_state": model.aux_state_dict(),
                        "unet": model.unet.state_dict(),
                        "optimizer_diff": model.optimizer_diff.state_dict(),
                    },
                    osp.join(snapshot_dir, "flowmatch_latest.pth"),
                )

            if actual_step >= args.final_step:
                break

            cnt += 1

        scheduler.step()

    print("Training done.")


if __name__ == "__main__":
    main()

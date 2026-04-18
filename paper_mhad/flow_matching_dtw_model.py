#!/usr/bin/env python3
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from stage1_core.modules.generator import Generator
from stage1_core.modules.bg_motion_predictor import BGMotionPredictor
from stage1_core.modules.region_predictor import RegionPredictor
from stage2_core.modules.NII_flow_matching import Unet3D, FlowMatchingModel
from stage2_core.modules.text import tokenize, bert_embed, BERT_MODEL_DIM


class TemporalFlowRefiner(nn.Module):
    def __init__(self, in_channels=10, hidden=128):
        super().__init__()
        g1 = 8 if (hidden // 2) % 8 == 0 else 4
        g2 = 8 if hidden % 8 == 0 else 4
        self.encoder = nn.Sequential(
            nn.Conv3d(in_channels, hidden // 2, 3, padding=1),
            nn.GroupNorm(g1, hidden // 2),
            nn.SiLU(),
            nn.Conv3d(hidden // 2, hidden, 3, padding=1),
            nn.GroupNorm(g2, hidden),
            nn.SiLU(),
        )
        self.temporal = nn.GRU(hidden, hidden, num_layers=2, batch_first=True)
        self.fuse = nn.Sequential(
            nn.Conv3d(hidden, hidden, 3, padding=1),
            nn.GroupNorm(g2, hidden),
            nn.SiLU(),
            nn.Conv3d(hidden, 3, 3, padding=1),
        )

    def forward(self, x):
        h = self.encoder(x)
        b, c, t, hh, ww = h.shape
        seq = h.mean(dim=(-1, -2)).permute(0, 2, 1)
        seq, _ = self.temporal(seq)
        seq = seq.permute(0, 2, 1).unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, hh, ww)
        return self.fuse(h + seq)


class RGBResidualRefiner(nn.Module):
    def __init__(self, in_channels=13, hidden=96):
        super().__init__()
        g1 = 8 if hidden % 8 == 0 else 4
        self.net = nn.Sequential(
            nn.Conv3d(in_channels, hidden, 3, padding=1),
            nn.GroupNorm(g1, hidden),
            nn.SiLU(),
            nn.Conv3d(hidden, hidden, 3, padding=1),
            nn.GroupNorm(g1, hidden),
            nn.SiLU(),
            nn.Conv3d(hidden, 3, 3, padding=1),
        )

    def forward(self, x):
        return self.net(x)


class AudioDriveResidualHead(nn.Module):
    def __init__(self, in_channels, hidden):
        super().__init__()
        g1 = 8 if hidden % 8 == 0 else 4
        hidden2 = max(hidden // 2, 32)
        g2 = 8 if hidden2 % 8 == 0 else 4
        self.net = nn.Sequential(
            nn.Conv3d(in_channels, hidden, 1),
            nn.GroupNorm(g1, hidden),
            nn.SiLU(),
            nn.Conv3d(hidden, hidden2, 3, padding=1),
            nn.GroupNorm(g2, hidden2),
            nn.SiLU(),
            nn.Conv3d(hidden2, 3, 3, padding=1),
        )

    def forward(self, x):
        return self.net(x)


class FlowMatchingDTW(nn.Module):
    """MHAD Stage2: flow-matching + optional image-space Soft-DTW phase loss."""

    def _flowmatch_core(self):
        return self.flowmatch.module if hasattr(self.flowmatch, "module") else self.flowmatch

    def __init__(
        self,
        img_size=32,
        num_frames=40,
        lr=2e-4,
        adam_betas=(0.9, 0.99),
        is_train=True,
        only_use_flow=True,
        use_residual_flow=False,
        null_cond_prob=0.1,
        config_pth="",
        pretrained_pth="",
        # flow matching
        phi_embed_dim=128,
        phi_identity_prob=0.3,
        phi_noise_scale=0.2,
        dim_mults=(1, 2, 4, 8),
        ref_fea_channels=256,
        # dtw
        soft_dtw_enable=False,
        soft_dtw_weight=0.01,
        soft_dtw_gamma=0.1,
        soft_dtw_window=6,
        soft_dtw_warmup_steps=2000,
        soft_dtw_every=1,
        soft_dtw_use_roi=True,
        soft_dtw_roi_topk=0.2,
        soft_dtw_downsample=2,
        train_ode_steps=4,
        conf_floor=0.05,
        uncertainty_beta=1.0,
        uncertainty_min_weight=0.2,
        supervision_weight=0.25,
        roi_loss_weight=2.0,
        roi_topk=0.2,
        clamp_pred_conf=False,
        delta_mag_weight=0.0,
        flow_temporal_match_weight=0.0,
        flow_spatial_tv_weight=0.0,
        conf_temporal_tv_weight=0.0,
        flow_temporal_accel_weight=0.0,
        flow_temporal_filter_alpha=0.0,
        conf_temporal_filter_alpha=0.0,
        # background stabilization (reduce static-background flicker/noise)
        bg_static_weight=0.0,
        bg_temporal_weight=0.0,
        bg_lowmotion_ratio=0.7,
        bg_conf_min=0.2,
        conf_overflow_weight=0.0,
        flow_mag_ratio_upper=0.0,
        flow_mag_ratio_weight=0.0,
        flow_dt_ratio_upper=0.0,
        flow_dt_ratio_weight=0.0,
        hf_delta_mag_weight=0.0,
        hf_delta_mag_topk=0.1,
        hf_delta_mag_boost=2.0,
        id_bypass_strength=0.0,
        id_bypass_motion_topk=0.18,
        id_bypass_face_radius_x=0.34,
        id_bypass_face_radius_y=0.44,
        id_bypass_face_center_y=0.52,
        id_bypass_lower_face_relax=1.0,
        id_bypass_lower_face_start_y=0.58,
        id_bypass_lower_face_softness=0.08,
        bg_bypass_strength=0.0,
        hf_delta_lower_face_only=False,
        adaptive_fusion_strength=0.0,
        adaptive_fusion_motion_power=1.0,
        adaptive_fusion_detail_power=1.0,
        detail_bank_strength=0.0,
        detail_bank_kernel=5,
        detail_bank_motion_gate=0.5,
        eye_guard_weight=0.0,
        eye_guard_lower_y=0.20,
        eye_guard_upper_y=0.48,
        eye_guard_half_width=0.14,
        eye_guard_softness=0.04,
        mouth_anchor_weight=0.0,
        mouth_anchor_lower_y=0.58,
        mouth_anchor_upper_y=0.86,
        mouth_anchor_half_width=0.18,
        mouth_anchor_softness=0.05,
        mouth_center_drift_weight=0.0,
        ref_motion_hinge_weight=0.0,
        ref_motion_topk=0.25,
        ref_motion_lower_face_only=False,
        dyn_gate_strength=0.0,
        dyn_gate_detail_power=1.0,
        dyn_gate_motion_power=1.0,
        dyn_gate_conf_power=1.0,
        dyn_gate_eye_mouth_boost=0.0,
        seq_refine_strength=0.0,
        seq_refine_hidden=128,
        mfd_refine_strength=0.0,
        mfd_refine_hidden=128,
        rgb_refine_strength=0.0,
        rgb_refine_hidden=96,
        audio_temporal_strength=0.0,
        audio_feature_dim=28,
        source_anchor_strength=0.0,
        source_anchor_dropout=0.0,
        teacher_drive_blend_strength=0.0,
        audio_drive_residual_strength=0.0,
        audio_drive_takeover_strength=0.0,
        audio_drive_zero_base=False,
        audio_drive_takeover_face_only=True,
        audio_drive_sign=1.0,
        audio_drive_primary_strength=0.0,
        audio_drive_fm_refine_strength=0.35,
        audio_drive_sup_weight=0.0,
        device="cuda",
    ):
        super().__init__()
        self.device = device if isinstance(device, torch.device) else torch.device(device)
        self.use_residual_flow = use_residual_flow
        self.only_use_flow = only_use_flow
        self.null_cond_prob = null_cond_prob

        self.soft_dtw_enable = soft_dtw_enable
        self.soft_dtw_weight = soft_dtw_weight
        self.soft_dtw_gamma = soft_dtw_gamma
        self.soft_dtw_window = soft_dtw_window
        self.soft_dtw_warmup_steps = soft_dtw_warmup_steps
        self.soft_dtw_every = max(1, int(soft_dtw_every))
        self.soft_dtw_use_roi = soft_dtw_use_roi
        self.soft_dtw_roi_topk = soft_dtw_roi_topk
        self.soft_dtw_downsample = soft_dtw_downsample
        self.global_step = 0
        self.train_ode_steps = max(1, int(train_ode_steps))

        # Generic trust-weighted supervision for cross-dataset robustness.
        self.conf_floor = float(conf_floor)
        self.uncertainty_beta = float(uncertainty_beta)
        self.uncertainty_min_weight = float(uncertainty_min_weight)
        self.supervision_weight = float(supervision_weight)
        self.roi_loss_weight = float(roi_loss_weight)
        self.roi_topk = float(roi_topk)
        self.clamp_pred_conf = bool(clamp_pred_conf)
        self.delta_mag_weight = float(delta_mag_weight)
        self.flow_temporal_match_weight = float(flow_temporal_match_weight)
        self.flow_spatial_tv_weight = float(flow_spatial_tv_weight)
        self.conf_temporal_tv_weight = float(conf_temporal_tv_weight)
        self.flow_temporal_accel_weight = float(flow_temporal_accel_weight)
        self.flow_temporal_filter_alpha = float(flow_temporal_filter_alpha)
        self.conf_temporal_filter_alpha = float(conf_temporal_filter_alpha)
        self.bg_static_weight = float(bg_static_weight)
        self.bg_temporal_weight = float(bg_temporal_weight)
        self.bg_lowmotion_ratio = float(bg_lowmotion_ratio)
        self.bg_conf_min = float(bg_conf_min)
        self.conf_overflow_weight = float(conf_overflow_weight)
        self.flow_mag_ratio_upper = float(flow_mag_ratio_upper)
        self.flow_mag_ratio_weight = float(flow_mag_ratio_weight)
        self.flow_dt_ratio_upper = float(flow_dt_ratio_upper)
        self.flow_dt_ratio_weight = float(flow_dt_ratio_weight)
        self.hf_delta_mag_weight = float(hf_delta_mag_weight)
        self.hf_delta_mag_topk = float(hf_delta_mag_topk)
        self.hf_delta_mag_boost = float(hf_delta_mag_boost)
        self.id_bypass_strength = float(id_bypass_strength)
        self.id_bypass_motion_topk = float(id_bypass_motion_topk)
        self.id_bypass_face_radius_x = float(id_bypass_face_radius_x)
        self.id_bypass_face_radius_y = float(id_bypass_face_radius_y)
        self.id_bypass_face_center_y = float(id_bypass_face_center_y)
        self.id_bypass_lower_face_relax = float(id_bypass_lower_face_relax)
        self.id_bypass_lower_face_start_y = float(id_bypass_lower_face_start_y)
        self.id_bypass_lower_face_softness = float(id_bypass_lower_face_softness)
        self.bg_bypass_strength = float(bg_bypass_strength)
        self.hf_delta_lower_face_only = bool(hf_delta_lower_face_only)
        self.adaptive_fusion_strength = float(adaptive_fusion_strength)
        self.adaptive_fusion_motion_power = float(adaptive_fusion_motion_power)
        self.adaptive_fusion_detail_power = float(adaptive_fusion_detail_power)
        self.detail_bank_strength = float(detail_bank_strength)
        self.detail_bank_kernel = int(detail_bank_kernel)
        self.detail_bank_motion_gate = float(detail_bank_motion_gate)
        self.eye_guard_weight = float(eye_guard_weight)
        self.eye_guard_lower_y = float(eye_guard_lower_y)
        self.eye_guard_upper_y = float(eye_guard_upper_y)
        self.eye_guard_half_width = float(eye_guard_half_width)
        self.eye_guard_softness = float(eye_guard_softness)
        self.mouth_anchor_weight = float(mouth_anchor_weight)
        self.mouth_anchor_lower_y = float(mouth_anchor_lower_y)
        self.mouth_anchor_upper_y = float(mouth_anchor_upper_y)
        self.mouth_anchor_half_width = float(mouth_anchor_half_width)
        self.mouth_anchor_softness = float(mouth_anchor_softness)
        self.mouth_center_drift_weight = float(mouth_center_drift_weight)
        self.ref_motion_hinge_weight = float(ref_motion_hinge_weight)
        self.ref_motion_topk = float(ref_motion_topk)
        self.ref_motion_lower_face_only = bool(ref_motion_lower_face_only)
        self.dyn_gate_strength = float(dyn_gate_strength)
        self.dyn_gate_detail_power = float(dyn_gate_detail_power)
        self.dyn_gate_motion_power = float(dyn_gate_motion_power)
        self.dyn_gate_conf_power = float(dyn_gate_conf_power)
        self.dyn_gate_eye_mouth_boost = float(dyn_gate_eye_mouth_boost)
        self.seq_refine_strength = float(seq_refine_strength)
        self.mfd_refine_strength = float(mfd_refine_strength)
        self.rgb_refine_strength = float(rgb_refine_strength)
        self.audio_temporal_strength = float(audio_temporal_strength)
        self.audio_feature_dim = int(audio_feature_dim)
        self.source_anchor_strength = float(source_anchor_strength)
        self.source_anchor_dropout = float(source_anchor_dropout)
        self.teacher_drive_blend_strength = float(teacher_drive_blend_strength)
        self.audio_drive_residual_strength = float(audio_drive_residual_strength)
        self.audio_drive_takeover_strength = float(audio_drive_takeover_strength)
        self.audio_drive_zero_base = bool(audio_drive_zero_base)
        self.audio_drive_takeover_face_only = bool(audio_drive_takeover_face_only)
        self.audio_drive_sign = float(audio_drive_sign)
        self.audio_drive_primary_strength = float(audio_drive_primary_strength)
        self.audio_drive_fm_refine_strength = float(audio_drive_fm_refine_strength)
        self.audio_drive_sup_weight = float(audio_drive_sup_weight)

        checkpoint = torch.load(pretrained_pth, map_location="cpu") if pretrained_pth else None
        with open(config_pth) as f:
            config = yaml.safe_load(f)

        self.generator = Generator(
            num_regions=config["model_params"]["num_regions"],
            num_channels=config["model_params"]["num_channels"],
            revert_axis_swap=config["model_params"]["revert_axis_swap"],
            **config["model_params"]["generator_params"],
        ).to(self.device)
        self.region_predictor = RegionPredictor(
            num_regions=config["model_params"]["num_regions"],
            num_channels=config["model_params"]["num_channels"],
            estimate_affine=config["model_params"]["estimate_affine"],
            **config["model_params"]["region_predictor_params"],
        ).to(self.device)
        self.bg_predictor = BGMotionPredictor(
            num_channels=config["model_params"]["num_channels"],
            **config["model_params"]["bg_predictor_params"],
        ).to(self.device)

        if checkpoint is not None:
            self.generator.load_state_dict(checkpoint["generator"])
            self.region_predictor.load_state_dict(checkpoint["region_predictor"])
            self.bg_predictor.load_state_dict(checkpoint["bg_predictor"])

        self.generator.eval()
        self.region_predictor.eval()
        self.bg_predictor.eval()
        self.set_requires_grad([self.generator, self.region_predictor, self.bg_predictor], False)

        # x_target channels for MHAD stage2 = flow(2) + conf(1)
        self.flow_channels = 3
        cond_dim = BERT_MODEL_DIM + phi_embed_dim
        self.unet = Unet3D(
            dim=64,
            cond_dim=cond_dim,
            channels=self.flow_channels + ref_fea_channels + 1,
            out_grid_dim=self.flow_channels,
            dim_mults=dim_mults,
            use_bert_text_cond=False,
            learn_null_cond=False,
            use_final_activation=False,
        )
        self.flowmatch = FlowMatchingModel(
            self.unet,
            image_size=img_size,
            num_frames=num_frames,
            channels=self.flow_channels,
            phi_embed_dim=phi_embed_dim,
            phi_identity_prob=phi_identity_prob,
            phi_noise_scale=phi_noise_scale,
        ).to(self.device)
        self.flowmatch.seq_refiner = TemporalFlowRefiner(in_channels=10, hidden=seq_refine_hidden).to(self.device)
        self.flowmatch.mfd_refiner = TemporalFlowRefiner(in_channels=10, hidden=mfd_refine_hidden).to(self.device)
        self.flowmatch.rgb_refiner = RGBResidualRefiner(in_channels=13, hidden=rgb_refine_hidden).to(self.device)
        self.flowmatch.register_buffer("seq_refine_strength_buf", torch.tensor(float(seq_refine_strength), dtype=torch.float32))
        self.flowmatch.register_buffer("mfd_refine_strength_buf", torch.tensor(float(mfd_refine_strength), dtype=torch.float32))
        self.flowmatch.register_buffer("rgb_refine_strength_buf", torch.tensor(float(rgb_refine_strength), dtype=torch.float32))
        self.audio_temporal_proj = nn.Sequential(
            nn.Linear(self.audio_feature_dim, ref_fea_channels),
            nn.SiLU(),
            nn.Linear(ref_fea_channels, ref_fea_channels),
        ).to(self.device)
        self.audio_temporal_norm = nn.LayerNorm(ref_fea_channels).to(self.device)
        nn.init.zeros_(self.audio_temporal_proj[-1].weight)
        nn.init.zeros_(self.audio_temporal_proj[-1].bias)
        self.audio_drive_head = AudioDriveResidualHead(
            in_channels=ref_fea_channels * 2,
            hidden=max(ref_fea_channels // 2, 64),
        ).to(self.device)
        self.source_anchor_fuser = nn.Sequential(
            nn.Linear(ref_fea_channels * 3, BERT_MODEL_DIM),
            nn.SiLU(),
            nn.Linear(BERT_MODEL_DIM, BERT_MODEL_DIM),
        ).to(self.device)
        self.source_anchor_norm = nn.LayerNorm(BERT_MODEL_DIM).to(self.device)
        nn.init.zeros_(self.source_anchor_fuser[-1].weight)
        nn.init.zeros_(self.source_anchor_fuser[-1].bias)

        self.ref_img = None
        self.real_vid = None
        self.ref_text = None
        self.ref_phi = None
        self.train_audio_feat = None

        self.real_out_vid = None
        self.real_warped_vid = None
        self.real_vid_grid = None
        self.real_vid_conf = None

        self.fake_out_vid = None
        self.fake_warped_vid = None
        self.fake_vid_grid = None
        self.fake_vid_conf = None
        self.fake_vid_grid_raw = None
        self.fake_vid_conf_raw = None

        self.sample_img = None
        self.sample_text = None
        self.sample_audio_feat = None
        self.sample_out_vid = None
        self.sample_warped_vid = None
        self.sample_vid_grid = None
        self.sample_vid_conf = None

        self.loss = torch.tensor(0.0, device=self.device)
        self.rec_loss = torch.tensor(0.0, device=self.device)
        self.rec_warp_loss = torch.tensor(0.0, device=self.device)
        self.phase_loss = torch.tensor(0.0, device=self.device)
        self.flow_sup_loss = torch.tensor(0.0, device=self.device)
        self.flow_smooth_loss = torch.tensor(0.0, device=self.device)
        self.bg_flow_loss = torch.tensor(0.0, device=self.device)
        self.bg_temporal_loss = torch.tensor(0.0, device=self.device)
        self.bg_weight_mean = torch.tensor(0.0, device=self.device)
        self.weight_mean = torch.tensor(0.0, device=self.device)
        self.real_delta_mag = torch.tensor(0.0, device=self.device)
        self.fake_delta_mag = torch.tensor(0.0, device=self.device)
        self.delta_mag_ratio = torch.tensor(0.0, device=self.device)
        self.real_delta_t = torch.tensor(0.0, device=self.device)
        self.fake_delta_t = torch.tensor(0.0, device=self.device)
        self.delta_t_ratio = torch.tensor(0.0, device=self.device)
        self.hf_delta_mag_loss = torch.tensor(0.0, device=self.device)
        self.total_loss = torch.tensor(0.0, device=self.device)

        self.is_train = is_train
        if self.is_train:
            self.unet.train()
            self.flowmatch.train()
            params = (
                list(self.flowmatch.parameters())
                + list(self.audio_temporal_proj.parameters())
                + list(self.audio_temporal_norm.parameters())
                + list(self.audio_drive_head.parameters())
                + list(self.source_anchor_fuser.parameters())
                + list(self.source_anchor_norm.parameters())
            )
            self.optimizer_diff = torch.optim.Adam(params, lr=lr, betas=adam_betas)

    @staticmethod
    def set_requires_grad(nets, requires_grad=False):
        if not isinstance(nets, list):
            nets = [nets]
        for net in nets:
            if net is not None:
                for param in net.parameters():
                    param.requires_grad = requires_grad

    def _downsample(self, x, factor=2):
        if factor <= 1:
            return x
        return F.avg_pool2d(x, kernel_size=factor, stride=factor)

    def _compute_roi_mask(self, ref, vid, topk=None):
        # ref: (B,1,H,W), vid: (B,1,T,H,W)
        diff = (vid - ref[:, :, None]).abs().mean(dim=2)
        diff_ds = self._downsample(diff, self.soft_dtw_downsample)
        b, _, h, w = diff_ds.shape
        topk = self.soft_dtw_roi_topk if topk is None else topk
        k = max(1, int(h * w * topk))
        flat = diff_ds.view(b, -1)
        thresh, _ = torch.kthvalue(flat, max(1, flat.size(1) - k + 1), dim=1)
        thresh = thresh.view(b, 1, 1, 1)
        mask = (diff_ds >= thresh).float()
        if self.soft_dtw_downsample > 1:
            mask = F.interpolate(mask, size=diff.shape[-2:], mode="nearest")
        return mask

    def _compute_teacher_uncertainty(self, grid, conf):
        # grid: (B,2,T,H,W), conf: (B,1,T,H,W)
        b, _, t, h, w = grid.shape
        if t <= 1:
            return torch.zeros((b, 1, t, h, w), device=grid.device, dtype=grid.dtype)

        dgrid = (grid[:, :, 1:] - grid[:, :, :-1]).abs().mean(dim=1, keepdim=True)
        dconf = (conf[:, :, 1:] - conf[:, :, :-1]).abs()
        u = dgrid + dconf
        u = torch.cat((u, u[:, :, -1:]), dim=2)

        # Per-sample normalization keeps behavior stable across datasets.
        u = u / (u.mean(dim=(2, 3, 4), keepdim=True) + 1e-6)
        return u

    def _highfreq_motion_mask(self, real_vid, real_mag, topk=None):
        # Focus extra motion supervision on textured + moving regions (e.g., mouth / glasses).
        topk = self.hf_delta_mag_topk if topk is None else topk
        gray = real_vid.mean(dim=1, keepdim=True)
        h, w = real_mag.shape[-2], real_mag.shape[-1]
        gray = self._resize_video_spatial(gray, h, w)
        gx = (gray[..., 1:] - gray[..., :-1]).abs()
        gx = F.pad(gx, (0, 1, 0, 0))
        gy = (gray[..., 1:, :] - gray[..., :-1, :]).abs()
        gy = F.pad(gy, (0, 0, 0, 1))
        grad = (gx + gy).mean(dim=1, keepdim=True)
        score = grad * real_mag.detach()
        b = score.size(0)
        flat = score.view(b, -1)
        k = max(1, int(flat.size(1) * float(topk)))
        kth_idx = max(1, flat.size(1) - k + 1)
        thresh, _ = torch.kthvalue(flat, kth_idx, dim=1)
        return (score >= thresh.view(b, 1, 1, 1, 1)).float()

    @staticmethod
    def _weighted_l1(pred, target, weight):
        if weight.size(1) == 1 and pred.size(1) != 1:
            weight = weight.expand(-1, pred.size(1), -1, -1, -1)
        num = (weight * (pred - target).abs()).sum()
        den = weight.sum() + 1e-6
        return num / den

    @staticmethod
    def _flow_spatial_tv(flow):
        # flow: (B,2,T,H,W)
        if flow.size(-1) <= 1 and flow.size(-2) <= 1:
            return flow.new_tensor(0.0)
        loss = flow.new_tensor(0.0)
        if flow.size(-1) > 1:
            loss = loss + (flow[..., 1:] - flow[..., :-1]).abs().mean()
        if flow.size(-2) > 1:
            loss = loss + (flow[..., 1:, :] - flow[..., :-1, :]).abs().mean()
        return loss

    @staticmethod
    def _temporal_ema(x, alpha):
        # x: (B,C,T,H,W), alpha in [0,1).
        if alpha <= 0.0 or x.size(2) <= 1:
            return x
        frames = [x[:, :, 0:1]]
        a = float(alpha)
        for t in range(1, x.size(2)):
            frames.append(a * frames[-1] + (1.0 - a) * x[:, :, t:t+1])
        return torch.cat(frames, dim=2)

    @staticmethod
    def _resize_video_spatial(x, out_h, out_w):
        # x: (B,C,T,H,W) -> (B,C,T,out_h,out_w)
        if x.size(-2) == out_h and x.size(-1) == out_w:
            return x
        b, c, t, h, w = x.shape
        xr = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        xr = F.interpolate(xr, size=(out_h, out_w), mode="bilinear", align_corners=False)
        return xr.reshape(b, t, c, out_h, out_w).permute(0, 2, 1, 3, 4)

    @staticmethod
    def _low_motion_bg_mask(delta_mag, bg_ratio=0.7):
        # delta_mag: (B,1,T,H,W), lower motion => background
        b, _, t, h, w = delta_mag.shape
        flat = delta_mag.view(b, t, -1)
        ratio = min(max(float(bg_ratio), 0.05), 0.95)
        k = max(1, int(flat.size(-1) * ratio))
        thr = torch.kthvalue(flat, k, dim=-1).values[:, :, None, None]
        mask = (delta_mag[:, 0] <= thr).float()  # (B,T,H,W)
        return mask.unsqueeze(1)  # (B,1,T,H,W)

    def _ncc_curve(self, ref, vid, mask=None, eps=1e-6):
        # ref: (B,1,H,W), vid: (B,1,T,H,W)
        if ref.dim() == 4:
            ref = ref.unsqueeze(2)
        if vid.dim() == 4:
            vid = vid.unsqueeze(2)
        b, _, t, _, _ = vid.shape
        ref = ref.expand(-1, -1, t, -1, -1)
        if mask is None:
            mask = torch.ones_like(ref)
        else:
            mask = mask[:, :, None].expand_as(ref)

        ref_m = (ref * mask).sum(dim=(3, 4)) / (mask.sum(dim=(3, 4)) + eps)
        vid_m = (vid * mask).sum(dim=(3, 4)) / (mask.sum(dim=(3, 4)) + eps)
        ref_c = ref - ref_m[:, :, :, None, None]
        vid_c = vid - vid_m[:, :, :, None, None]
        num = (ref_c * vid_c * mask).sum(dim=(3, 4))
        ref_var = (ref_c * ref_c * mask).sum(dim=(3, 4))
        vid_var = (vid_c * vid_c * mask).sum(dim=(3, 4))
        denom = torch.sqrt(ref_var * vid_var + eps)
        ncc = num / (denom + eps)
        return ncc.squeeze(1)

    def _soft_dtw(self, x, y, gamma=0.1, window=0):
        # x, y: (B,T)
        b, t = x.shape
        inf = torch.tensor(1e9, device=x.device, dtype=x.dtype)
        r = torch.full((b, t + 1, t + 1), inf, device=x.device, dtype=x.dtype)
        r[:, 0, 0] = 0
        d = (x[:, :, None] - y[:, None, :]) ** 2
        for i in range(1, t + 1):
            j_start, j_end = 1, t + 1
            if window and window > 0:
                j_start = max(1, i - window)
                j_end = min(t + 1, i + window + 1)
            for j in range(j_start, j_end):
                r0 = r[:, i - 1, j]
                r1 = r[:, i, j - 1]
                r2 = r[:, i - 1, j - 1]
                s = torch.stack((r0, r1, r2), dim=-1)
                softmin = -gamma * torch.logsumexp(-s / gamma, dim=-1)
                r[:, i, j] = d[:, i - 1, j - 1] + softmin
        return r[:, -1, -1]

    @torch.no_grad()
    def _encode_text(self, texts):
        try:
            token_ids = tokenize(texts)
            return bert_embed(token_ids)
        except Exception as exc:
            raise RuntimeError(f"BERT text encoding failed on Dawn: {exc}") from exc

    def _weighted_gap(self, fea, weight):
        if weight.dim() == 3:
            weight = weight.unsqueeze(1)
        weight = weight.to(device=fea.device, dtype=fea.dtype)
        num = (fea * weight).sum(dim=(2, 3))
        den = weight.sum(dim=(2, 3)).clamp_min(1e-6)
        return num / den

    def _compute_source_anchor_delta(self, ref_img, ref_img_fea):
        if self.source_anchor_strength <= 0.0:
            return torch.zeros((ref_img_fea.size(0), BERT_MODEL_DIM), device=ref_img_fea.device, dtype=ref_img_fea.dtype)
        b, _, h_f, w_f = ref_img_fea.shape
        global_pool = ref_img_fea.mean(dim=(2, 3))
        face_mask = self._soft_face_mask(b, h_f, w_f, ref_img_fea.device, ref_img_fea.dtype)
        face_pool = self._weighted_gap(ref_img_fea, face_mask)
        detail_map, _ = self._detail_energy_map(ref_img)
        detail_map = F.interpolate(detail_map, size=(h_f, w_f), mode="bilinear", align_corners=False)
        detail_pool = self._weighted_gap(ref_img_fea, detail_map * face_mask)
        anchor_stats = torch.cat((global_pool, face_pool, detail_pool), dim=1)
        anchor_delta = self.source_anchor_fuser(anchor_stats)
        anchor_delta = self.source_anchor_norm(anchor_delta)
        if self.training and self.source_anchor_dropout > 0.0:
            keep = 1.0 - torch.rand((b, 1), device=anchor_delta.device, dtype=anchor_delta.dtype)
            keep = (keep >= self.source_anchor_dropout).to(anchor_delta.dtype)
            anchor_delta = anchor_delta * keep
        return anchor_delta

    def _compose_cond_vec(self, texts, ref_img, ref_img_fea, target_device, target_dtype):
        text_vec = self._encode_text(texts).to(target_device, dtype=target_dtype)
        if self.source_anchor_strength <= 0.0:
            return text_vec
        anchor_delta = self._compute_source_anchor_delta(ref_img, ref_img_fea).to(target_device, dtype=target_dtype)
        return text_vec + self.source_anchor_strength * anchor_delta

    def _prepare_cond_spatial(self, fea, target_t, target_h=None, target_w=None):
        if fea.dim() == 4:
            fea = fea.unsqueeze(2).repeat(1, 1, target_t, 1, 1)
        if fea.dim() != 5:
            raise RuntimeError(f"unexpected cond_spatial dim: {fea.dim()}")
        if target_h is not None and target_w is not None:
            if fea.size(2) != target_t or fea.size(3) != target_h or fea.size(4) != target_w:
                fea = F.interpolate(fea, size=(target_t, target_h, target_w), mode="trilinear", align_corners=True)
        return fea

    def _align_drive_tensor(self, x, target_t, target_h, target_w):
        if x is None:
            return None
        if x.size(2) != target_t or x.size(3) != target_h or x.size(4) != target_w:
            x = F.interpolate(x, size=(target_t, target_h, target_w), mode="trilinear", align_corners=True)
        return x

    def _apply_teacher_drive_blend(self, flow_grid, conf_map):
        strength = float(getattr(self, "teacher_drive_blend_strength", 0.0))
        drive_grid = getattr(self, "sample_drive_grid", None)
        drive_conf = getattr(self, "sample_drive_conf", None)
        if strength <= 0.0 or drive_grid is None or drive_conf is None:
            return flow_grid, conf_map
        drive_grid = drive_grid.to(device=flow_grid.device, dtype=flow_grid.dtype)
        drive_conf = drive_conf.to(device=conf_map.device, dtype=conf_map.dtype)
        drive_grid = self._align_drive_tensor(drive_grid, flow_grid.size(2), flow_grid.size(3), flow_grid.size(4))
        drive_conf = self._align_drive_tensor(drive_conf, conf_map.size(2), conf_map.size(3), conf_map.size(4))
        strength = max(0.0, min(1.0, strength))
        flow_grid = (1.0 - strength) * flow_grid + strength * drive_grid
        conf_map = ((1.0 - strength) * conf_map + strength * drive_conf).clamp(0.0, 1.0)
        return flow_grid, conf_map

    def _fuse_audio_cond_spatial(self, cond_spatial, audio_feat):
        if self.audio_temporal_strength <= 0.0 or audio_feat is None:
            return cond_spatial
        if audio_feat.dim() != 3:
            raise RuntimeError(f"unexpected audio feat dim: {audio_feat.dim()}")
        b, t, fdim = audio_feat.shape
        if fdim != self.audio_feature_dim:
            raise RuntimeError(f"unexpected audio feat channels: {fdim} vs {self.audio_feature_dim}")
        audio_feat = audio_feat.to(device=cond_spatial.device, dtype=cond_spatial.dtype)
        audio_proj = self.audio_temporal_proj(audio_feat.reshape(b * t, fdim))
        audio_proj = self.audio_temporal_norm(audio_proj)
        audio_proj = audio_proj.view(b, t, -1).permute(0, 2, 1).unsqueeze(-1).unsqueeze(-1)
        if audio_proj.size(2) != cond_spatial.size(2):
            audio_proj = F.interpolate(
                audio_proj,
                size=(cond_spatial.size(2), 1, 1),
                mode="trilinear",
                align_corners=False,
            )
        return cond_spatial + self.audio_temporal_strength * audio_proj.expand(
            -1, -1, -1, cond_spatial.size(3), cond_spatial.size(4)
        )

    def _build_audio_drive_residual(self, cond_spatial, audio_feat, target_t, target_h, target_w):
        if self.audio_drive_residual_strength <= 0.0 or audio_feat is None:
            return None
        if audio_feat.dim() != 3:
            raise RuntimeError(f"unexpected audio feat dim: {audio_feat.dim()}")
        b, t, fdim = audio_feat.shape
        if fdim != self.audio_feature_dim:
            raise RuntimeError(f"unexpected audio feat channels: {fdim} vs {self.audio_feature_dim}")
        drive = audio_feat.to(device=cond_spatial.device, dtype=cond_spatial.dtype)
        drive = self.audio_temporal_proj(drive.reshape(b * t, fdim))
        drive = self.audio_temporal_norm(drive)
        drive = drive.view(b, t, -1).permute(0, 2, 1).unsqueeze(-1).unsqueeze(-1)
        if drive.size(2) != target_t:
            drive = F.interpolate(
                drive,
                size=(target_t, 1, 1),
                mode="trilinear",
                align_corners=False,
            )
        drive = drive.expand(-1, -1, -1, target_h, target_w)
        base = cond_spatial
        if self.audio_drive_zero_base:
            base = torch.zeros(
                (cond_spatial.size(0), cond_spatial.size(1), target_t, target_h, target_w),
                device=cond_spatial.device,
                dtype=cond_spatial.dtype,
            )
        elif base.size(2) != target_t or base.size(3) != target_h or base.size(4) != target_w:
            base = F.interpolate(base, size=(target_t, target_h, target_w), mode="trilinear", align_corners=False)
        fused = torch.cat([base, drive], dim=1)
        residual = self.audio_drive_head(fused)
        face_mask = self._soft_face_mask(b, target_h, target_w, cond_spatial.device, cond_spatial.dtype)
        face_mask = face_mask.unsqueeze(2).repeat(1, 1, target_t, 1, 1)
        residual[:, :2] = residual[:, :2] * face_mask
        residual[:, 2:3] = residual[:, 2:3] * face_mask
        return self.audio_drive_residual_strength * self.audio_drive_sign * residual

    def _build_audio_drive_pack(self, drive_residual):
        if drive_residual is None:
            return None
        if self.use_residual_flow:
            drive_flow_pack = drive_residual[:, :2]
        else:
            id_grid = self._identity_grid(
                b=drive_residual.size(0),
                t=drive_residual.size(2),
                h=drive_residual.size(3),
                w=drive_residual.size(4),
                device=drive_residual.device,
                dtype=drive_residual.dtype,
            )
            drive_flow_pack = id_grid + drive_residual[:, :2]
        drive_conf_pack = torch.tanh(drive_residual[:, 2:3])
        return torch.cat([drive_flow_pack, drive_conf_pack], dim=1)

    def _apply_audio_drive_takeover(self, pred_pack, drive_residual):
        # Aggressive mode: driving branch can directly dominate predicted flow/conf pack.
        strength = float(getattr(self, "audio_drive_takeover_strength", 0.0))
        if strength <= 0.0 or drive_residual is None:
            return pred_pack
        strength = max(0.0, min(1.0, strength))
        id_grid = self._identity_grid(
            b=pred_pack.size(0),
            t=pred_pack.size(2),
            h=pred_pack.size(3),
            w=pred_pack.size(4),
            device=pred_pack.device,
            dtype=pred_pack.dtype,
        )
        drive_flow = id_grid + drive_residual[:, :2]
        drive_conf_pack = torch.tanh(drive_residual[:, 2:3])
        out = pred_pack.clone()
        if self.audio_drive_takeover_face_only:
            b, _, t, h, w = out.shape
            face = self._soft_face_mask(b, h, w, out.device, out.dtype)
            lower = self._lower_face_mask(b, h, w, out.device, out.dtype)
            mouth = self._mouth_roi_mask(b, h, w, out.device, out.dtype)
            local = (0.55 * face + 0.70 * lower + 1.00 * mouth).clamp(0.0, 1.0)
            local = local.unsqueeze(2).repeat(1, 1, t, 1, 1)
            local = local * strength
            out[:, :2] = (1.0 - local) * out[:, :2] + local * drive_flow
            out[:, 2:3] = (1.0 - local) * out[:, 2:3] + local * drive_conf_pack
            return out
        out[:, :2] = (1.0 - strength) * out[:, :2] + strength * drive_flow
        out[:, 2:3] = (1.0 - strength) * out[:, 2:3] + strength * drive_conf_pack
        return out

    def takeover_state_dict(self):
        return {
            "audio_temporal_proj": self.audio_temporal_proj.state_dict(),
            "audio_temporal_norm": self.audio_temporal_norm.state_dict(),
            "audio_drive_head": self.audio_drive_head.state_dict(),
            "source_anchor_fuser": self.source_anchor_fuser.state_dict(),
            "source_anchor_norm": self.source_anchor_norm.state_dict(),
        }

    def load_takeover_state_dict(self, state_dict, strict=False):
        if not state_dict:
            return {}
        result = {}
        mapping = {
            "audio_temporal_proj": self.audio_temporal_proj,
            "audio_temporal_norm": self.audio_temporal_norm,
            "audio_drive_head": self.audio_drive_head,
            "source_anchor_fuser": self.source_anchor_fuser,
            "source_anchor_norm": self.source_anchor_norm,
        }
        for key, module in mapping.items():
            if key in state_dict:
                result[key] = module.load_state_dict(state_dict[key], strict=strict)
        return result

    def _build_refine_cond(self, flow_grid, conf_map, ref_img):
        b, _, t, h, w = flow_grid.shape
        id_grid = self._identity_grid(b, t, h, w, flow_grid.device, flow_grid.dtype)
        delta = flow_grid - id_grid
        delta_mag = torch.sqrt(delta[:, 0:1].pow(2) + delta[:, 1:2].pow(2) + 1e-6)
        d_flow = torch.zeros_like(delta_mag)
        d_conf = torch.zeros_like(conf_map)
        if t > 1:
            d_flow[:, :, 1:] = (delta[:, :, 1:] - delta[:, :, :-1]).abs().mean(dim=1, keepdim=True)
            d_conf[:, :, 1:] = (conf_map[:, :, 1:] - conf_map[:, :, :-1]).abs()
        ref_gray = ref_img.mean(dim=1, keepdim=True)
        ref_gray = F.interpolate(ref_gray, size=(h, w), mode="bilinear", align_corners=False)
        ref_gray = ref_gray.unsqueeze(2).repeat(1, 1, t, 1, 1)
        detail_map, _ = self._detail_energy_map(ref_img)
        detail_map = F.interpolate(detail_map, size=(h, w), mode="bilinear", align_corners=False)
        detail_map = detail_map.unsqueeze(2).repeat(1, 1, t, 1, 1)
        eye_mask = self._expand_video_mask(self._eye_roi_mask(b, h, w, flow_grid.device, flow_grid.dtype), t)
        mouth_mask = self._expand_video_mask(self._mouth_roi_mask(b, h, w, flow_grid.device, flow_grid.dtype), t)
        return torch.cat([delta_mag, d_flow, d_conf, ref_gray, detail_map, eye_mask, mouth_mask], dim=1)

    def _apply_bigstruct_flow_refiner(self, flow_grid, conf_map, ref_img):
        flowmatch = self._flowmatch_core()
        cond = self._build_refine_cond(flow_grid, conf_map, ref_img)
        pack = torch.cat([flow_grid, conf_map * 2.0 - 1.0], dim=1)
        seq_strength = float(flowmatch.seq_refine_strength_buf.item())
        mfd_strength = float(flowmatch.mfd_refine_strength_buf.item())
        if seq_strength > 0.0:
            seq_delta = flowmatch.seq_refiner(torch.cat([pack, cond], dim=1))
            pack = pack + seq_strength * seq_delta
        if mfd_strength > 0.0:
            mfd_delta = flowmatch.mfd_refiner(torch.cat([pack, cond], dim=1))
            pack = pack + mfd_strength * mfd_delta
        flow_grid = pack[:, :2]
        conf_map = ((pack[:, 2:3] + 1.0) * 0.5).clamp(0.0, 1.0)
        return flow_grid, conf_map

    def _apply_rgb_residual_refiner(self, pred_vid, warped_vid, ref_img, conf_vid):
        flowmatch = self._flowmatch_core()
        rgb_strength = float(flowmatch.rgb_refine_strength_buf.item())
        if rgb_strength <= 0.0:
            return pred_vid
        b, _, t, h, w = pred_vid.shape
        ref_rep = ref_img.unsqueeze(2).repeat(1, 1, t, 1, 1)
        conf_up = self._resize_video_spatial(conf_vid, h, w)
        detail_map, _ = self._detail_energy_map(ref_img)
        detail_map = F.interpolate(detail_map, size=(h, w), mode="bilinear", align_corners=False)
        detail_map = detail_map.unsqueeze(2).repeat(1, 1, t, 1, 1)
        eye_mask = self._expand_video_mask(self._eye_roi_mask(b, h, w, pred_vid.device, pred_vid.dtype), t)
        mouth_mask = self._expand_video_mask(self._mouth_roi_mask(b, h, w, pred_vid.device, pred_vid.dtype), t)
        refine_in = torch.cat([pred_vid, warped_vid, ref_rep, conf_up, detail_map, eye_mask, mouth_mask], dim=1)
        residual = flowmatch.rgb_refiner(refine_in)
        return (pred_vid + rgb_strength * residual).clamp(0.0, 1.0)

    def _identity_grid(self, b, t, h, w, device, dtype):
        h_range = torch.linspace(-1, 1, h, device=device, dtype=dtype)
        w_range = torch.linspace(-1, 1, w, device=device, dtype=dtype)
        grid = torch.stack(torch.meshgrid(h_range, w_range), -1).repeat(b, 1, 1, 1).flip(3).float()
        return grid.permute(0, 3, 1, 2).unsqueeze(2).repeat(1, 1, t, 1, 1)

    def _soft_face_mask(self, b, h, w, device, dtype):
        yy = torch.linspace(0.0, 1.0, h, device=device, dtype=dtype).view(1, 1, h, 1)
        xx = torch.linspace(0.0, 1.0, w, device=device, dtype=dtype).view(1, 1, 1, w)
        cx = 0.5
        cy = self.id_bypass_face_center_y
        rx = max(self.id_bypass_face_radius_x, 1e-3)
        ry = max(self.id_bypass_face_radius_y, 1e-3)
        ellipse = ((xx - cx) / rx).pow(2) + ((yy - cy) / ry).pow(2)
        mask = (1.0 - ellipse).clamp(0.0, 1.0)
        return mask.repeat(b, 1, 1, 1)

    def _motion_mask_from_grid(self, flow_grid, topk=None):
        topk = self.id_bypass_motion_topk if topk is None else topk
        b, _, t, h, w = flow_grid.shape
        id_grid = self._identity_grid(b, t, h, w, flow_grid.device, flow_grid.dtype)
        delta = flow_grid - id_grid
        mag = torch.sqrt(delta[:, 0:1].pow(2) + delta[:, 1:2].pow(2) + 1e-6)
        score = mag.mean(dim=2)
        flat = score.view(b, -1)
        k = max(1, int(flat.size(1) * float(topk)))
        kth_idx = max(1, flat.size(1) - k + 1)
        thresh, _ = torch.kthvalue(flat, kth_idx, dim=1)
        return (score >= thresh.view(b, 1, 1, 1)).float()

    def _lower_face_mask(self, b, h, w, device, dtype):
        yy = torch.linspace(0.0, 1.0, h, device=device, dtype=dtype).view(1, 1, h, 1)
        start_y = self.id_bypass_lower_face_start_y
        softness = max(self.id_bypass_lower_face_softness, 1e-3)
        mask = torch.sigmoid((yy - start_y) / softness)
        return mask.repeat(b, 1, 1, w)

    def _soft_box_mask(self, b, h, w, device, dtype, center_x, lower_y, upper_y, half_width, softness):
        yy = torch.linspace(0.0, 1.0, h, device=device, dtype=dtype).view(1, 1, h, 1)
        xx = torch.linspace(0.0, 1.0, w, device=device, dtype=dtype).view(1, 1, 1, w)
        softness = max(float(softness), 1e-3)
        half_width = max(float(half_width), 1e-3)
        x_gate = torch.sigmoid((xx - (center_x - half_width)) / softness) * torch.sigmoid((((center_x + half_width) - xx) / softness))
        y_gate = torch.sigmoid((yy - lower_y) / softness) * torch.sigmoid((upper_y - yy) / softness)
        return (x_gate * y_gate).repeat(b, 1, 1, 1)

    def _eye_roi_mask(self, b, h, w, device, dtype):
        left = self._soft_box_mask(
            b, h, w, device, dtype,
            center_x=0.34,
            lower_y=self.eye_guard_lower_y,
            upper_y=self.eye_guard_upper_y,
            half_width=self.eye_guard_half_width,
            softness=self.eye_guard_softness,
        )
        right = self._soft_box_mask(
            b, h, w, device, dtype,
            center_x=0.66,
            lower_y=self.eye_guard_lower_y,
            upper_y=self.eye_guard_upper_y,
            half_width=self.eye_guard_half_width,
            softness=self.eye_guard_softness,
        )
        return (left + right).clamp(0.0, 1.0)

    def _mouth_roi_mask(self, b, h, w, device, dtype):
        return self._soft_box_mask(
            b, h, w, device, dtype,
            center_x=0.50,
            lower_y=self.mouth_anchor_lower_y,
            upper_y=self.mouth_anchor_upper_y,
            half_width=self.mouth_anchor_half_width,
            softness=self.mouth_anchor_softness,
        )

    @staticmethod
    def _expand_video_mask(mask, t):
        return mask.unsqueeze(2).repeat(1, 1, t, 1, 1)

    def _mouth_motion_center_x(self, delta, mouth_mask):
        # delta: (B,2,T,H,W), mouth_mask: (B,1,T,H,W)
        b, _, _, h, w = delta.shape
        mag = torch.sqrt(delta[:, 0:1].pow(2) + delta[:, 1:2].pow(2) + 1e-6)
        weight = (mag * mouth_mask).sum(dim=2)
        xx = torch.linspace(0.0, 1.0, w, device=delta.device, dtype=delta.dtype).view(1, 1, 1, w)
        numer = (weight * xx).sum(dim=(2, 3))
        denom = weight.sum(dim=(2, 3)) + 1e-6
        return numer / denom

    def _ref_motion_hinge_mask(self, real_ref_diff):
        b, _, t, h, w = real_ref_diff.shape
        if self.ref_motion_lower_face_only:
            base = self._lower_face_mask(b, h, w, real_ref_diff.device, real_ref_diff.dtype).unsqueeze(2)
        else:
            base = torch.ones((b, 1, 1, h, w), device=real_ref_diff.device, dtype=real_ref_diff.dtype)
        score = real_ref_diff * base
        if self.ref_motion_topk <= 0.0 or self.ref_motion_topk >= 1.0:
            return base.expand(-1, -1, t, -1, -1)
        flat_score = score.reshape(b, -1)
        flat_base = base.expand(-1, -1, t, -1, -1).reshape(b, -1)
        out = []
        for i in range(b):
            valid = flat_base[i] > 0
            vals = flat_score[i][valid]
            if vals.numel() == 0:
                out.append(flat_base[i].view(1, t, h, w))
                continue
            k = max(1, int(vals.numel() * self.ref_motion_topk))
            thresh = torch.topk(vals, k=k, largest=True).values.min()
            mask_i = ((flat_score[i] >= thresh) & valid).to(real_ref_diff.dtype)
            out.append(mask_i.view(1, t, h, w))
        return torch.stack(out, dim=0)

    @staticmethod
    def _blur_image(x, kernel_size=5):
        k = max(3, int(kernel_size))
        if (k % 2) == 0:
            k += 1
        pad = k // 2
        return F.avg_pool2d(x, kernel_size=k, stride=1, padding=pad)

    def _detail_energy_map(self, ref_img):
        ref_blur = self._blur_image(ref_img, kernel_size=self.detail_bank_kernel)
        ref_hf = ref_img - ref_blur
        detail = ref_hf.abs().mean(dim=1, keepdim=True)
        detail = detail / (detail.mean(dim=(2, 3), keepdim=True) + 1e-6)
        return detail.clamp(0.0, 2.0), ref_hf

    def _adaptive_lower_face_relax(self, lower_face, motion_mask, conf_up, ref_img):
        if self.adaptive_fusion_strength <= 0.0:
            return torch.ones_like(lower_face)
        detail_map, _ = self._detail_energy_map(ref_img)
        detail_term = detail_map.pow(max(self.adaptive_fusion_detail_power, 1e-3))
        motion_term = motion_mask.clamp(0.0, 1.0).pow(max(self.adaptive_fusion_motion_power, 1e-3))
        adaptive = self.adaptive_fusion_strength * lower_face * conf_up * (0.35 + 0.65 * motion_term) * detail_term
        return (1.0 - adaptive.clamp(0.0, 0.85))

    def _apply_detail_bank(self, pred_img, ref_img, lower_face, motion_mask, conf_up):
        if self.detail_bank_strength <= 0.0:
            return pred_img
        detail_map, ref_hf = self._detail_energy_map(ref_img)
        motion_gate = self.detail_bank_motion_gate + (1.0 - self.detail_bank_motion_gate) * motion_mask.clamp(0.0, 1.0)
        bank_gate = (lower_face * conf_up * detail_map * motion_gate).clamp(0.0, 1.5)
        return (pred_img + self.detail_bank_strength * bank_gate * ref_hf).clamp(0.0, 1.0)

    def _apply_identity_bypass(self, pred_img, ref_img, flow_grid, conf_map):
        if self.id_bypass_strength <= 0.0 and self.bg_bypass_strength <= 0.0:
            return pred_img
        b, _, h_img, w_img = pred_img.shape
        face_mask = self._soft_face_mask(b, h_img, w_img, pred_img.device, pred_img.dtype)
        motion_mask = self._motion_mask_from_grid(flow_grid)
        motion_mask = F.interpolate(motion_mask, size=(h_img, w_img), mode="bilinear", align_corners=False)
        static_face = face_mask * (1.0 - motion_mask)
        lower_face = self._lower_face_mask(b, h_img, w_img, pred_img.device, pred_img.dtype) * face_mask
        if conf_map is None:
            conf_up = torch.ones((b, 1, h_img, w_img), device=pred_img.device, dtype=pred_img.dtype)
        else:
            conf_up = F.interpolate(conf_map, size=(h_img, w_img), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
        relax = 1.0 - (1.0 - self.id_bypass_lower_face_relax) * lower_face
        adaptive_relax = self._adaptive_lower_face_relax(lower_face, motion_mask, conf_up, ref_img)
        static_face = static_face * relax * adaptive_relax
        id_blend = self.id_bypass_strength * static_face * conf_up
        bg_blend = self.bg_bypass_strength * (1.0 - face_mask)
        total_blend = (id_blend + bg_blend).clamp(0.0, 0.95)
        fused = pred_img * (1.0 - total_blend) + ref_img * total_blend
        fused = self._apply_detail_bank(fused, ref_img, lower_face, motion_mask, conf_up)
        return fused

    def _apply_dynamic_detail_motion_gate(self, flow_grid, conf_map, ref_img):
        if self.dyn_gate_strength <= 0.0:
            return flow_grid, None
        b, _, t, h, w = flow_grid.shape
        id_grid = self._identity_grid(b, t, h, w, flow_grid.device, flow_grid.dtype)
        delta = flow_grid - id_grid
        mag = torch.sqrt(delta[:, 0:1].pow(2) + delta[:, 1:2].pow(2) + 1e-6)
        motion_term = mag / (mag.mean(dim=(2, 3, 4), keepdim=True) + 1e-6)
        motion_term = motion_term.clamp(0.0, 3.0).pow(max(self.dyn_gate_motion_power, 1e-3))

        detail_map, _ = self._detail_energy_map(ref_img)
        detail_map = F.interpolate(detail_map, size=(h, w), mode="bilinear", align_corners=False)
        detail_term = detail_map.unsqueeze(2).repeat(1, 1, t, 1, 1)
        detail_term = detail_term.clamp(0.0, 3.0).pow(max(self.dyn_gate_detail_power, 1e-3))

        face_mask = self._soft_face_mask(b, h, w, flow_grid.device, flow_grid.dtype).unsqueeze(2)
        eye_mask = self._expand_video_mask(
            self._eye_roi_mask(b, h, w, flow_grid.device, flow_grid.dtype), t
        )
        mouth_mask = self._expand_video_mask(
            self._mouth_roi_mask(b, h, w, flow_grid.device, flow_grid.dtype), t
        )
        roi_boost = 1.0 + self.dyn_gate_eye_mouth_boost * (0.6 * eye_mask + 1.0 * mouth_mask).clamp(0.0, 1.0)

        if conf_map is None:
            conf_term = torch.ones((b, 1, t, h, w), device=flow_grid.device, dtype=flow_grid.dtype)
        else:
            conf_term = conf_map.clamp(0.0, 1.0).pow(max(self.dyn_gate_conf_power, 1e-3))

        gate = (face_mask * detail_term * motion_term * conf_term * roi_boost).clamp(0.0, 4.0)
        gate = gate / (gate.mean(dim=(2, 3, 4), keepdim=True) + 1e-6)
        gated_delta = delta * (1.0 + self.dyn_gate_strength * gate)
        return id_grid + gated_delta, gate

    def _should_conf_debug(self, tag, x):
        # Print frequently at the beginning, then periodically, or when it looks broken.
        if self.global_step < 50:
            return True
        if (self.global_step % 500) == 0:
            return True
        if x is None:
            return False
        with torch.no_grad():
            x = x.detach()
            finite = torch.isfinite(x)
            if finite.sum().item() == 0:
                return True
            xf = x[finite]
            mn = float(xf.min().item())
            mx = float(xf.max().item())
            # Conf/occlusion should be in [0,1]. Anything outside or saturated is suspicious.
            if mn < -0.05 or mx > 1.05:
                return True
            if tag.endswith("conf") or "conf" in tag or "occ" in tag or tag.endswith("weight"):
                frac_low = float((xf < self.conf_floor).float().mean().item())
                frac_hi = float((xf > 0.99).float().mean().item())
                if frac_low > 0.8 or frac_hi > 0.8:
                    return True
        return False

    def _conf_debug(self, tag, x):
        if x is None:
            return
        with torch.no_grad():
            x = x.detach()
            finite = torch.isfinite(x)
            n = x.numel()
            n_bad = int(n - finite.sum().item())
            if finite.sum().item() == 0:
                print(f"[confdbg] step={self.global_step} {tag}: ALL_NONFINITE shape={tuple(x.shape)} bad={n_bad}/{n}")
                return
            xf = x[finite].float()
            mn = float(xf.min().item())
            mx = float(xf.max().item())
            mean = float(xf.mean().item())
            std = float(xf.std(unbiased=False).item())
            frac_floor = float((xf < self.conf_floor).float().mean().item())
            frac_hi = float((xf > 0.99).float().mean().item())
            # 10-bin histogram in [0,1] for quick shape diagnostics.
            h = torch.histc(xf.clamp(0.0, 1.0), bins=10, min=0.0, max=1.0)
            h = (h / (h.sum() + 1e-6)).cpu().tolist()
            h = [round(v, 4) for v in h]
            print(
                f"[confdbg] step={self.global_step} {tag}: shape={tuple(x.shape)} "
                f"min={mn:.4f} max={mx:.4f} mean={mean:.4f} std={std:.4f} "
                f"bad={n_bad}/{n} <floor({self.conf_floor})={frac_floor:.3f} >0.99={frac_hi:.3f} hist10={h}"
            )

    def _build_teacher_targets(self):
        b, _, nf, _, _ = self.real_vid.size()
        real_grid_list = []
        real_conf_list = []
        real_out_img_list = []
        real_warped_img_list = []

        with torch.no_grad():
            source_region_params = self.region_predictor(self.ref_img)
            for idx in range(nf):
                driving_region_params = self.region_predictor(self.real_vid[:, :, idx, :, :])
                bg_params = self.bg_predictor(self.ref_img, self.real_vid[:, :, idx, :, :])
                generated = self.generator(
                    self.ref_img,
                    source_region_params=source_region_params,
                    driving_region_params=driving_region_params,
                    bg_params=bg_params,
                )
                generated.update({
                    "source_region_params": source_region_params,
                    "driving_region_params": driving_region_params,
                })
                real_grid_list.append(generated["optical_flow"].permute(0, 3, 1, 2))
                real_conf_list.append(generated["occlusion_map"])
                real_out_img_list.append(generated["prediction"])
                real_warped_img_list.append(generated["deformed"])

        self.real_vid_grid = torch.stack(real_grid_list, dim=2)
        self.real_vid_conf = torch.stack(real_conf_list, dim=2)
        self.real_out_vid = torch.stack(real_out_img_list, dim=2)
        self.real_warped_vid = torch.stack(real_warped_img_list, dim=2)
        self.ref_img_fea = generated["bottle_neck_feat"].clone().detach()

        if self.ref_img_fea.size(1) != (self.unet.channels - self.flow_channels - 1):
            raise RuntimeError(
                f"ref feature channels mismatch: got {self.ref_img_fea.size(1)}, "
                f"expected {self.unet.channels - self.flow_channels - 1}. "
                "Set --ref-fea-ch in training script accordingly."
            )

    def forward(self):
        self._build_teacher_targets()
        if self._should_conf_debug("teacher_conf", self.real_vid_conf):
            self._conf_debug("teacher_conf", self.real_vid_conf)

        id_grid = None
        flow_target = self.real_vid_grid
        if self.use_residual_flow:
            id_grid = self._identity_grid(
                b=self.real_vid_grid.size(0),
                t=self.real_vid_grid.size(2),
                h=self.real_vid_grid.size(3),
                w=self.real_vid_grid.size(4),
                device=self.real_vid_grid.device,
                dtype=self.real_vid_grid.dtype,
            )
            flow_target = flow_target - id_grid

        x_target = torch.cat((flow_target, self.real_vid_conf * 2 - 1), dim=1)
        phi = self.ref_phi
        if phi is not None:
            phi = phi.to(x_target.device, dtype=x_target.dtype)
        cond_vec = self._compose_cond_vec(
            self.ref_text,
            self.ref_img,
            self.ref_img_fea,
            x_target.device,
            x_target.dtype,
        )

        # For visualization / auxiliary losses we need an actual flow sequence x0 estimate.
        # Use ODE integration output instead of raw velocity prediction.
        cond_spatial = self._prepare_cond_spatial(
            self.ref_img_fea,
            target_t=x_target.size(2),
            target_h=x_target.size(3),
            target_w=x_target.size(4),
        )
        cond_spatial = self._fuse_audio_cond_spatial(cond_spatial, self.train_audio_feat)

        self.loss = self.flowmatch(x_target, cond_spatial, cond_vec, phi=phi, return_v_pred=False)

        ode_pack = self._flowmatch_core().integrate_ode(
            cond_spatial=cond_spatial,
            cond_ecg=cond_vec,
            steps=self.train_ode_steps,
            phi=phi,
            enable_grad=self.soft_dtw_enable,
        )
        drive_residual = self._build_audio_drive_residual(
            cond_spatial,
            self.train_audio_feat,
            ode_pack.size(2),
            ode_pack.size(3),
            ode_pack.size(4),
        )
        drive_pack = self._build_audio_drive_pack(drive_residual)
        pred_pack = ode_pack
        primary = max(0.0, min(1.0, self.audio_drive_primary_strength))
        if drive_pack is not None and primary > 0.0:
            fm_refine = max(0.0, self.audio_drive_fm_refine_strength)
            refined_from_drive = drive_pack + fm_refine * (ode_pack - drive_pack)
            pred_pack = (1.0 - primary) * ode_pack + primary * refined_from_drive
        elif drive_residual is not None:
            pred_pack = pred_pack + drive_residual
        # Ensure takeover can still act in primary-drive mode.
        pred_pack = self._apply_audio_drive_takeover(pred_pack, drive_residual)

        pred_flow = pred_pack[:, :2]
        if self.use_residual_flow:
            if id_grid is None:
                raise RuntimeError("id_grid is None while use_residual_flow=True")
            pred_flow = pred_flow + id_grid
        self.fake_vid_grid_raw = pred_flow
        self.fake_vid_conf_raw = (pred_pack[:, 2:3] + 1) * 0.5
        self.fake_vid_grid = self._temporal_ema(self.fake_vid_grid_raw, self.flow_temporal_filter_alpha)
        self.fake_vid_conf = self._temporal_ema(self.fake_vid_conf_raw, self.conf_temporal_filter_alpha)
        if self.clamp_pred_conf:
            self.fake_vid_conf = self.fake_vid_conf.clamp(0.0, 1.0)
        self.fake_vid_grid, self.fake_vid_conf = self._apply_bigstruct_flow_refiner(
            self.fake_vid_grid,
            self.fake_vid_conf,
            self.ref_img,
        )
        self.fake_vid_grid, self.dynamic_gate_map = self._apply_dynamic_detail_motion_gate(
            self.fake_vid_grid,
            self.fake_vid_conf,
            self.ref_img,
        )
        if self._should_conf_debug("pred_conf", self.fake_vid_conf):
            self._conf_debug("pred_conf", self.fake_vid_conf)

        fake_out_img_list = []
        fake_warped_img_list = []
        nf = self.real_vid.size(2)
        with torch.set_grad_enabled(self.soft_dtw_enable):
            for idx in range(nf):
                fake_grid = self.fake_vid_grid[:, :, idx, :, :].permute(0, 2, 3, 1)
                fake_conf = self.fake_vid_conf[:, :, idx, :, :]
                if self.clamp_pred_conf:
                    fake_conf = fake_conf.clamp(0.0, 1.0)
                generated = self.generator.forward_with_flow(
                    source_image=self.ref_img,
                    optical_flow=fake_grid,
                    occlusion_map=fake_conf,
                )
                pred_img = self._apply_identity_bypass(
                    generated["prediction"],
                    self.ref_img,
                    self.fake_vid_grid[:, :, idx:idx+1, :, :],
                    fake_conf,
                )
                fake_out_img_list.append(pred_img)
                fake_warped_img_list.append(generated["deformed"])

        self.fake_out_vid = torch.stack(fake_out_img_list, dim=2)
        self.fake_warped_vid = torch.stack(fake_warped_img_list, dim=2)
        self.fake_out_vid = self._apply_rgb_residual_refiner(
            self.fake_out_vid,
            self.fake_warped_vid,
            self.ref_img,
            self.fake_vid_conf,
        )
        self.rec_loss = nn.L1Loss()(self.real_vid, self.fake_out_vid)
        self.rec_warp_loss = nn.L1Loss()(self.real_vid, self.fake_warped_vid)

        teacher_uncertainty = self._compute_teacher_uncertainty(self.real_vid_grid, self.real_vid_conf)
        trust_weight = torch.exp(-self.uncertainty_beta * teacher_uncertainty)
        trust_weight = trust_weight.clamp(min=self.uncertainty_min_weight, max=1.0)
        conf_weight = self.real_vid_conf.clamp(min=self.conf_floor, max=1.0)
        self.train_weight = conf_weight * trust_weight
        if self._should_conf_debug("train_weight", self.train_weight):
            self._conf_debug("train_weight", self.train_weight)

        if self.roi_loss_weight > 1.0:
            roi = self._compute_roi_mask(self.real_vid[:, 0:1, 0], self.real_vid[:, 0:1], topk=self.roi_topk)
            # Align ROI mask with flow/conf supervision resolution (usually 32x32).
            roi = F.interpolate(roi, size=self.train_weight.shape[-2:], mode="nearest")
            roi = roi[:, :, None]
            self.train_weight = self.train_weight * (1.0 + (self.roi_loss_weight - 1.0) * roi)

        self.weight_mean = self.train_weight.mean()
        self.flow_sup_loss = self._weighted_l1(self.fake_vid_grid, self.real_vid_grid, self.train_weight)
        self.flow_sup_loss = self.flow_sup_loss + self._weighted_l1(self.fake_vid_conf, self.real_vid_conf, self.train_weight)
        self.audio_drive_sup_loss = torch.tensor(0.0, device=self.flow_sup_loss.device)
        if self.audio_drive_sup_weight > 0.0 and drive_pack is not None:
            self.audio_drive_sup_loss = (
                F.l1_loss(drive_pack[:, :2], x_target[:, :2]) +
                F.l1_loss(drive_pack[:, 2:3], x_target[:, 2:3])
            )

        if self.delta_mag_weight > 0.0:
            if id_grid is None:
                id_grid = self._identity_grid(
                    b=self.real_vid_grid.size(0),
                    t=self.real_vid_grid.size(2),
                    h=self.real_vid_grid.size(3),
                    w=self.real_vid_grid.size(4),
                    device=self.real_vid_grid.device,
                    dtype=self.real_vid_grid.dtype,
                )
            real_delta = self.real_vid_grid - id_grid
            fake_delta = self.fake_vid_grid - id_grid
            real_mag = torch.sqrt(real_delta[:, 0:1].pow(2) + real_delta[:, 1:2].pow(2) + 1e-6)
            fake_mag = torch.sqrt(fake_delta[:, 0:1].pow(2) + fake_delta[:, 1:2].pow(2) + 1e-6)
            self.flow_sup_loss = self.flow_sup_loss + self.delta_mag_weight * self._weighted_l1(fake_mag, real_mag, self.train_weight)
        else:
            if id_grid is None:
                id_grid = self._identity_grid(
                    b=self.real_vid_grid.size(0),
                    t=self.real_vid_grid.size(2),
                    h=self.real_vid_grid.size(3),
                    w=self.real_vid_grid.size(4),
                    device=self.real_vid_grid.device,
                    dtype=self.real_vid_grid.dtype,
                )
            real_delta = self.real_vid_grid - id_grid
            fake_delta = self.fake_vid_grid - id_grid
            real_mag = torch.sqrt(real_delta[:, 0:1].pow(2) + real_delta[:, 1:2].pow(2) + 1e-6)
            fake_mag = torch.sqrt(fake_delta[:, 0:1].pow(2) + fake_delta[:, 1:2].pow(2) + 1e-6)

        self.hf_delta_mag_loss = torch.tensor(0.0, device=self.flow_sup_loss.device)
        if self.hf_delta_mag_weight > 0.0:
            hf_mask = self._highfreq_motion_mask(self.real_vid, real_mag, topk=self.hf_delta_mag_topk)
            if self.hf_delta_lower_face_only:
                lower_face = self._lower_face_mask(
                    b=real_mag.size(0),
                    h=real_mag.size(3),
                    w=real_mag.size(4),
                    device=real_mag.device,
                    dtype=real_mag.dtype,
                ).unsqueeze(2)
                hf_mask = hf_mask * lower_face
            hf_weight = self.train_weight * (1.0 + self.hf_delta_mag_boost * hf_mask)
            self.hf_delta_mag_loss = self._weighted_l1(fake_mag, real_mag, hf_weight)

        # Diagnostics for motion amplitude and temporal dynamics.
        self.real_delta_mag = real_mag.mean().detach()
        self.fake_delta_mag = fake_mag.mean().detach()
        self.delta_mag_ratio = (self.fake_delta_mag / (self.real_delta_mag + 1e-6)).detach()
        if real_delta.size(2) > 1:
            real_dt = (real_delta[:, :, 1:] - real_delta[:, :, :-1]).abs().mean()
            fake_dt = (fake_delta[:, :, 1:] - fake_delta[:, :, :-1]).abs().mean()
            self.real_delta_t = real_dt.detach()
            self.fake_delta_t = fake_dt.detach()
            self.delta_t_ratio = (self.fake_delta_t / (self.real_delta_t + 1e-6)).detach()
        else:
            self.real_delta_t = torch.tensor(0.0, device=self.real_delta_mag.device)
            self.fake_delta_t = torch.tensor(0.0, device=self.real_delta_mag.device)
            self.delta_t_ratio = torch.tensor(0.0, device=self.real_delta_mag.device)

        self.conf_overflow_loss = torch.tensor(0.0, device=self.flow_sup_loss.device)
        if self.conf_overflow_weight > 0.0:
            conf_raw = self.fake_vid_conf_raw
            overflow = F.relu(-conf_raw) + F.relu(conf_raw - 1.0)
            self.conf_overflow_loss = overflow.mean()

        self.flow_ratio_loss = torch.tensor(0.0, device=self.flow_sup_loss.device)
        if self.flow_mag_ratio_weight > 0.0 and self.flow_mag_ratio_upper > 0.0:
            real_mag_mean = real_mag.mean().detach()
            fake_mag_mean = fake_mag.mean()
            mag_ratio = fake_mag_mean / (real_mag_mean + 1e-6)
            self.flow_ratio_loss = self.flow_ratio_loss + self.flow_mag_ratio_weight * F.relu(mag_ratio - self.flow_mag_ratio_upper).pow(2)
        if self.flow_dt_ratio_weight > 0.0 and self.flow_dt_ratio_upper > 0.0 and real_delta.size(2) > 1:
            real_dt_mean = (real_delta[:, :, 1:] - real_delta[:, :, :-1]).abs().mean().detach()
            fake_dt_mean = (fake_delta[:, :, 1:] - fake_delta[:, :, :-1]).abs().mean()
            dt_ratio = fake_dt_mean / (real_dt_mean + 1e-6)
            self.flow_ratio_loss = self.flow_ratio_loss + self.flow_dt_ratio_weight * F.relu(dt_ratio - self.flow_dt_ratio_upper).pow(2)

        self.flow_smooth_loss = torch.tensor(0.0, device=self.flow_sup_loss.device)
        if self.flow_temporal_match_weight > 0.0 and real_delta.size(2) > 1:
            d_real = real_delta[:, :, 1:] - real_delta[:, :, :-1]
            d_fake = fake_delta[:, :, 1:] - fake_delta[:, :, :-1]
            w_t = self.train_weight[:, :, 1:]
            self.flow_smooth_loss = self.flow_smooth_loss + self.flow_temporal_match_weight * self._weighted_l1(d_fake, d_real, w_t)
            if self.flow_temporal_accel_weight > 0.0 and d_real.size(2) > 1:
                a_real = d_real[:, :, 1:] - d_real[:, :, :-1]
                a_fake = d_fake[:, :, 1:] - d_fake[:, :, :-1]
                w_a = self.train_weight[:, :, 2:]
                self.flow_smooth_loss = self.flow_smooth_loss + self.flow_temporal_accel_weight * self._weighted_l1(a_fake, a_real, w_a)
        if self.flow_spatial_tv_weight > 0.0:
            self.flow_smooth_loss = self.flow_smooth_loss + self.flow_spatial_tv_weight * self._flow_spatial_tv(fake_delta)
        if self.conf_temporal_tv_weight > 0.0 and self.fake_vid_conf.size(2) > 1:
            d_conf_t = (self.fake_vid_conf[:, :, 1:] - self.fake_vid_conf[:, :, :-1]).abs().mean()
            self.flow_smooth_loss = self.flow_smooth_loss + self.conf_temporal_tv_weight * d_conf_t

        # Background stabilization: constrain low-motion regions to avoid noisy flicker.
        self.bg_flow_loss = torch.tensor(0.0, device=self.flow_sup_loss.device)
        self.bg_temporal_loss = torch.tensor(0.0, device=self.flow_sup_loss.device)
        self.bg_weight_mean = torch.tensor(0.0, device=self.flow_sup_loss.device)
        if self.bg_static_weight > 0.0 or self.bg_temporal_weight > 0.0:
            bg_mask = self._low_motion_bg_mask(real_mag.detach(), bg_ratio=self.bg_lowmotion_ratio)
            bg_conf = self.real_vid_conf.clamp(min=self.bg_conf_min, max=1.0)
            bg_weight = bg_mask * bg_conf * trust_weight
            self.bg_weight_mean = bg_weight.mean().detach()

            # static background should have near-zero residual flow
            self.bg_flow_loss = self._weighted_l1(fake_delta, torch.zeros_like(fake_delta), bg_weight)

            # temporal background flicker matching (fake dI_t should follow real dI_t in bg)
            if self.fake_out_vid.size(2) > 1:
                h_f, w_f = bg_weight.shape[-2], bg_weight.shape[-1]
                fake_gray = self._resize_video_spatial(self.fake_out_vid[:, 0:1], h_f, w_f)
                real_gray = self._resize_video_spatial(self.real_vid[:, 0:1], h_f, w_f)
                d_fake = fake_gray[:, :, 1:] - fake_gray[:, :, :-1]
                d_real = real_gray[:, :, 1:] - real_gray[:, :, :-1]
                w_t = bg_weight[:, :, 1:]
                self.bg_temporal_loss = self._weighted_l1(d_fake, d_real, w_t)

        self.eye_guard_loss = torch.tensor(0.0, device=self.flow_sup_loss.device)
        if self.eye_guard_weight > 0.0:
            eye_mask_img = self._eye_roi_mask(
                b=self.real_vid.size(0),
                h=self.real_vid.size(3),
                w=self.real_vid.size(4),
                device=self.real_vid.device,
                dtype=self.real_vid.dtype,
            )
            eye_mask_flow = F.interpolate(
                eye_mask_img,
                size=self.train_weight.shape[-2:],
                mode="bilinear",
                align_corners=False,
            ).clamp(0.0, 1.0).unsqueeze(2)
            eye_mask_vid = self._expand_video_mask(eye_mask_img, self.real_vid.size(2))
            self.eye_guard_loss = self.eye_guard_loss + self._weighted_l1(self.fake_vid_grid, self.real_vid_grid, self.train_weight * eye_mask_flow)
            self.eye_guard_loss = self.eye_guard_loss + self._weighted_l1(self.fake_vid_conf, self.real_vid_conf, self.train_weight * eye_mask_flow)
            eye_norm = eye_mask_vid.mean() + 1e-6
            self.eye_guard_loss = self.eye_guard_loss + (((self.fake_out_vid - self.real_vid).abs() * eye_mask_vid).mean() / eye_norm)

        self.mouth_anchor_loss = torch.tensor(0.0, device=self.flow_sup_loss.device)
        self.mouth_center_drift_loss = torch.tensor(0.0, device=self.flow_sup_loss.device)
        self.ref_motion_hinge_loss = torch.tensor(0.0, device=self.flow_sup_loss.device)
        if self.mouth_anchor_weight > 0.0 or self.mouth_center_drift_weight > 0.0:
            mouth_mask_img = self._mouth_roi_mask(
                b=self.real_vid.size(0),
                h=self.real_vid.size(3),
                w=self.real_vid.size(4),
                device=self.real_vid.device,
                dtype=self.real_vid.dtype,
            )
            mouth_mask_flow = F.interpolate(
                mouth_mask_img,
                size=self.train_weight.shape[-2:],
                mode="bilinear",
                align_corners=False,
            ).clamp(0.0, 1.0).unsqueeze(2)
            mouth_mask_vid = self._expand_video_mask(mouth_mask_img, self.real_vid.size(2))
            if self.mouth_anchor_weight > 0.0:
                self.mouth_anchor_loss = self.mouth_anchor_loss + self._weighted_l1(self.fake_vid_grid, self.real_vid_grid, self.train_weight * mouth_mask_flow)
                self.mouth_anchor_loss = self.mouth_anchor_loss + self._weighted_l1(self.fake_vid_conf, self.real_vid_conf, self.train_weight * mouth_mask_flow)
                mouth_norm = mouth_mask_vid.mean() + 1e-6
                self.mouth_anchor_loss = self.mouth_anchor_loss + (((self.fake_out_vid - self.real_vid).abs() * mouth_mask_vid).mean() / mouth_norm)
            if self.mouth_center_drift_weight > 0.0:
                mouth_center_fake = self._mouth_motion_center_x(fake_delta, mouth_mask_flow)
                mouth_center_real = self._mouth_motion_center_x(real_delta, mouth_mask_flow)
                self.mouth_center_drift_loss = F.l1_loss(mouth_center_fake, mouth_center_real)

        if self.ref_motion_hinge_weight > 0.0:
            ref_vid = self.ref_img.unsqueeze(2)
            real_ref_diff = (self.real_vid - ref_vid).abs().mean(dim=1, keepdim=True)
            fake_ref_diff = (self.fake_out_vid - ref_vid).abs().mean(dim=1, keepdim=True)
            motion_mask = self._ref_motion_hinge_mask(real_ref_diff)
            hinge = F.relu(real_ref_diff - fake_ref_diff)
            denom = motion_mask.sum() + 1e-6
            self.ref_motion_hinge_loss = (hinge * motion_mask).sum() / denom

        if self.soft_dtw_enable:
            ref = self.real_vid[:, 0:1, 0]
            real_gray = self.real_vid[:, 0:1]
            fake_gray = self.fake_out_vid[:, 0:1]
            if self.soft_dtw_use_roi:
                roi = self._compute_roi_mask(ref, real_gray)
            else:
                roi = None
            v_gt = self._ncc_curve(ref, real_gray, mask=roi)
            v_pd = self._ncc_curve(ref, fake_gray, mask=roi)
            self.phase_loss = self._soft_dtw(v_pd, v_gt, gamma=self.soft_dtw_gamma, window=self.soft_dtw_window).mean()
        else:
            self.phase_loss = torch.tensor(0.0, device=self.loss.device)

        self.total_loss = self.loss + self.supervision_weight * self.flow_sup_loss
        self.total_loss = self.total_loss + self.flow_smooth_loss
        self.total_loss = self.total_loss + self.conf_overflow_weight * self.conf_overflow_loss
        self.total_loss = self.total_loss + self.flow_ratio_loss
        self.total_loss = self.total_loss + self.hf_delta_mag_weight * self.hf_delta_mag_loss
        self.total_loss = self.total_loss + self.bg_static_weight * self.bg_flow_loss
        self.total_loss = self.total_loss + self.bg_temporal_weight * self.bg_temporal_loss
        self.total_loss = self.total_loss + self.eye_guard_weight * self.eye_guard_loss
        self.total_loss = self.total_loss + self.mouth_anchor_weight * self.mouth_anchor_loss
        self.total_loss = self.total_loss + self.mouth_center_drift_weight * self.mouth_center_drift_loss
        self.total_loss = self.total_loss + self.ref_motion_hinge_weight * self.ref_motion_hinge_loss
        self.total_loss = self.total_loss + self.audio_drive_sup_weight * self.audio_drive_sup_loss
        if not self.only_use_flow:
            self.total_loss = self.total_loss + self.rec_loss + self.rec_warp_loss
        if self.soft_dtw_enable and self.global_step >= self.soft_dtw_warmup_steps and (self.global_step % self.soft_dtw_every == 0):
            self.total_loss = self.total_loss + self.soft_dtw_weight * self.phase_loss

    def optimize_parameters(self):
        self.forward()
        self.optimizer_diff.zero_grad()
        self.total_loss.backward()
        self.optimizer_diff.step()
        self.global_step += 1

    @torch.no_grad()
    def sample_one_video(self, cond_scale=1.0, steps=20):
        # cond_scale is kept for interface compatibility (unused in flow-matching integrate_ode).
        self.sample_img_fea = self.generator.compute_fea(self.sample_img)
        cond_vec = self._compose_cond_vec(
            self.sample_text,
            self.sample_img,
            self.sample_img_fea,
            self.sample_img_fea.device,
            self.sample_img_fea.dtype,
        )

        cond_spatial = self._prepare_cond_spatial(
            self.sample_img_fea,
            target_t=self._flowmatch_core().num_frames,
        )
        cond_spatial = self._fuse_audio_cond_spatial(cond_spatial, self.sample_audio_feat)

        ode_pack = self._flowmatch_core().integrate_ode(
            cond_spatial=cond_spatial,
            cond_ecg=cond_vec,
            steps=steps,
            enable_grad=False,
        )
        drive_residual = self._build_audio_drive_residual(
            cond_spatial,
            self.sample_audio_feat,
            ode_pack.size(2),
            ode_pack.size(3),
            ode_pack.size(4),
        )
        drive_pack = self._build_audio_drive_pack(drive_residual)
        pred = ode_pack
        primary = max(0.0, min(1.0, self.audio_drive_primary_strength))
        if drive_pack is not None and primary > 0.0:
            fm_refine = max(0.0, self.audio_drive_fm_refine_strength)
            refined_from_drive = drive_pack + fm_refine * (ode_pack - drive_pack)
            pred = (1.0 - primary) * ode_pack + primary * refined_from_drive
        elif drive_residual is not None:
            pred = pred + drive_residual
        # Mirror training path: takeover should also work when primary-drive is enabled.
        pred = self._apply_audio_drive_takeover(pred, drive_residual)

        sample_flow = pred[:, :2]
        if self.use_residual_flow:
            id_grid = self._identity_grid(
                b=sample_flow.size(0),
                t=sample_flow.size(2),
                h=sample_flow.size(3),
                w=sample_flow.size(4),
                device=sample_flow.device,
                dtype=sample_flow.dtype,
            )
            sample_flow = sample_flow + id_grid
        self.sample_vid_grid = self._temporal_ema(sample_flow, self.flow_temporal_filter_alpha)
        self.sample_vid_conf = self._temporal_ema((pred[:, 2:3] + 1) * 0.5, self.conf_temporal_filter_alpha)
        self.sample_vid_grid, self.sample_vid_conf = self._apply_teacher_drive_blend(self.sample_vid_grid, self.sample_vid_conf)
        if self.clamp_pred_conf:
            self.sample_vid_conf = self.sample_vid_conf.clamp(0.0, 1.0)
        self.sample_vid_grid, self.sample_vid_conf = self._apply_bigstruct_flow_refiner(
            self.sample_vid_grid,
            self.sample_vid_conf,
            self.sample_img,
        )
        self.sample_vid_grid, self.sample_dynamic_gate_map = self._apply_dynamic_detail_motion_gate(
            self.sample_vid_grid,
            self.sample_vid_conf,
            self.sample_img,
        )
        if self._should_conf_debug("sample_conf", self.sample_vid_conf):
            self._conf_debug("sample_conf", self.sample_vid_conf)

        nf = self.sample_vid_grid.size(2)
        sample_out_img_list = []
        sample_warped_img_list = []
        for idx in range(nf):
            sample_grid = self.sample_vid_grid[:, :, idx, :, :].permute(0, 2, 3, 1)
            sample_conf = self.sample_vid_conf[:, :, idx, :, :]
            if self.clamp_pred_conf:
                sample_conf = sample_conf.clamp(0.0, 1.0)
            generated = self.generator.forward_with_flow(
                source_image=self.sample_img,
                optical_flow=sample_grid,
                occlusion_map=sample_conf,
            )
            pred_img = self._apply_identity_bypass(
                generated["prediction"],
                self.sample_img,
                self.sample_vid_grid[:, :, idx:idx+1, :, :],
                sample_conf,
            )
            sample_out_img_list.append(pred_img)
            sample_warped_img_list.append(generated["deformed"])

        self.sample_out_vid = torch.stack(sample_out_img_list, dim=2)
        self.sample_warped_vid = torch.stack(sample_warped_img_list, dim=2)
        self.sample_out_vid = self._apply_rgb_residual_refiner(
            self.sample_out_vid,
            self.sample_warped_vid,
            self.sample_img,
            self.sample_vid_conf,
        )

    def set_train_input(self, ref_img, real_vid, ref_text, ref_phi=None, train_audio_feat=None):
        self.ref_img = ref_img.to(self.device)
        self.real_vid = real_vid.to(self.device)
        self.ref_text = list(ref_text)
        self.train_audio_feat = None if train_audio_feat is None else train_audio_feat.to(self.device)
        if ref_phi is None:
            self.ref_phi = None
        else:
            if not torch.is_tensor(ref_phi):
                ref_phi = torch.as_tensor(ref_phi)
            self.ref_phi = ref_phi.to(self.device)

    def set_sample_input(self, sample_img, sample_text, sample_audio_feat=None, sample_drive_grid=None, sample_drive_conf=None):
        self.sample_img = sample_img.to(self.device)
        self.sample_text = list(sample_text)
        self.sample_audio_feat = None if sample_audio_feat is None else sample_audio_feat.to(self.device)
        self.sample_drive_grid = None if sample_drive_grid is None else sample_drive_grid.to(self.device)
        self.sample_drive_conf = None if sample_drive_conf is None else sample_drive_conf.to(self.device)

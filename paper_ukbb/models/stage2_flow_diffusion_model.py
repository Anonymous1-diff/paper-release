# use diffusion model to generate pseudo ground truth flow volume based on RegionMM
# 3D noise to 3D flow
# flow size: 2*32*32*40
# some codes based on https://github.com/lucidrains/video-diffusion-pytorch

import os
import json
from glob import glob
import torch
import torch.nn as nn
import torch.nn.functional as F
from stage1_core.modules.generator import Generator
from stage1_core.modules.bg_motion_predictor import BGMotionPredictor
from stage1_core.modules.region_predictor import RegionPredictor

# from stage2_core.modules.video_flow_diffusion import Unet3D, GaussianDiffusion
# from stage2_core.modules.NII_flow_diffusion import Unet3D, GaussianDiffusion
from stage2_core.modules.NII_flow_matching import Unet3D, FlowMatchingModel
import yaml
from stage1_core.modules.voxelmorph_adapter import VxmAdapter3D, RefFeat3DFromVXMEncoder
# from stage1_core.modules.util import load_pairwise_flow_from_regionmm
from stage1_core.modules.voxelmorph_adapter import VxmAdapter3D, load_pairwise_flow_strict, StrictLoadError
from ecg_encoder.models import encoder

import numpy as np
import nibabel as nib
import scipy.ndimage as ndi

def pack_flow3d_to_channels(flow_b3dhw, conf_b1dhw=None):
    """
    flow_b3dhw: (B, 3, D, H, W)  # (dx,dy,dz) or 任一顺序，但要始终如一
    conf_b1dhw: (B, 1, D, H, W)  # 没有就用 1
    -> (B, 4*D, H, W)  # [dx(d0), dy(d0), dz(d0), conf(d0), dx(d1), ...]
    """
    B, C3, D, H, W = flow_b3dhw.shape
    assert C3 == 3
    if conf_b1dhw is None:
        conf_b1dhw = torch.ones(B, 1, D, H, W, device=flow_b3dhw.device, dtype=flow_b3dhw.dtype)

    chunks = []
    # 这里我按 [dx, dy, dz, conf] 顺序来（你要用别的顺序可以一致地改 pack & unpack）
    dx, dy, dz = flow_b3dhw[:, 0], flow_b3dhw[:, 1], flow_b3dhw[:, 2]   # (B,D,H,W)×3
    cf = conf_b1dhw[:, 0]                                              # (B,D,H,W)

    for d in range(D):
        piece = torch.stack([dx[:, d], dy[:, d], dz[:, d], cf[:, d]], dim=1)  # (B,4,H,W)
        chunks.append(piece)
    return torch.cat(chunks, dim=1)  # (B, 4*D, H, W)

@torch.no_grad()
def build_flow_sequence_targets(pairwise_flow_net, ref_vol, real_vid_Tzhw):
    """
    ref_vol:        (B, D, H, W)           # 参考帧（一般取 T=0）
    real_vid_Tzhw:  (B, D, T, H, W)        # 全序列（GT）

    return:
        x_target:   (B, 4*Df, T, Hf, Wf)   # 教师的低分辨率流（每切片 [ux,uy,uz,conf] 打包到通道；Df 是 flow 的深度尺度）
        moved_seq:  (B, 1, T, D, H, W)     # 用教师流把 ref warp 到各帧得到的全分辨率序列（可选监控）
    """
    B, D, T, H, W = real_vid_Tzhw.shape
    flow_pack_list, moved_list = [], []

    for t in range(T):
        trg_vol = real_vid_Tzhw[:, :, t, :, :]                 # (B, D, H, W)

        # ✅ 一定用 ref → trg 的方向
        moved, flow_lr = pairwise_flow_net(ref_vol, trg_vol)   # moved:(B,1,D,H,W), flow_lr:(B,3,Df,Hf,Wf)

        # 置信度先用全 1（如要可换成基于残差/相关性的估计）
        conf = torch.ones_like(flow_lr[:, :1, ...])            # (B,1,Df,Hf,Wf)

        # 拼成 (B,4,Df,Hf,Wf)
        flow_pack = torch.cat([flow_lr, conf], dim=1)          # (B,4,Df,Hf,Wf)

        # 👉 取 Df，而不是用 D
        Df = flow_lr.size(2)
        Hf, Wf = flow_lr.size(-2), flow_lr.size(-1)

        # (B,4,Df,Hf,Wf) → (B,Df,4,Hf,Wf) → (B,4*Df,Hf,Wf)
        flow_pack = flow_pack.permute(0, 2, 1, 3, 4).contiguous().view(B, 4 * Df, Hf, Wf)

        flow_pack_list.append(flow_pack)                       # 低分辨率 supervision
        moved_list.append(moved)                                # 全分辨率监控（可选参与 photometric loss）

    x_target = torch.stack(flow_pack_list, dim=2)               # (B, 4*Df, T, Hf, Wf)
    moved_seq = torch.stack(moved_list,     dim=2)              # (B, 1, T, D, H, W)
    return x_target, moved_seq                              # (B,240,H,W)

class FlowDiffusion(nn.Module):
    def __init__(self, img_size=128, num_frames=11, sampling_timesteps=250,
                 null_cond_prob=0.1, ddim_sampling_eta=1., timesteps=1000,
                 dim_mults=(1, 2, 4, 8),
                 lr=1e-4, adam_betas=(0.9, 0.99), is_train=True,
                 only_use_flow=True,
                 use_residual_flow=False,
                 learn_null_cond=False,
                 use_deconv=True,
                 padding_mode="zeros",
                 pretrained_pth="",
                 config_pth="",
                 flow_ckpt_path="",
                 soft_dtw_enable=False,
                 soft_dtw_weight=0.1,
                 soft_dtw_gamma=0.1,
                 soft_dtw_steps=8,
                 soft_dtw_batch=1,
                 soft_dtw_window=0,
                 soft_dtw_mask_dir="",
                 soft_dtw_transform_cache="",
                 soft_dtw_image=False,
                 soft_dtw_roi_topk=0.15,
                 seg_net=None,
                 nnunet_patch_size=None,
                 save_phase_nii=False,
                 phase_nii_dir=""):
        super(FlowDiffusion, self).__init__()
        self.use_residual_flow = use_residual_flow
        self.only_use_flow = only_use_flow

        if pretrained_pth != "":
            checkpoint = torch.load(pretrained_pth)
        with open(config_pth) as f:
            config = yaml.safe_load(f)

        self.img_size = img_size
        self.num_frames = num_frames
        self.sampling_timesteps = sampling_timesteps
        self.ddim_sampling_eta = ddim_sampling_eta
        self.timesteps = timesteps
        self.loss_type = 'l2'   # 或按你的传参
        self.null_cond_prob = null_cond_prob
        self.dim_mults = dim_mults
        self.learn_null_cond = learn_null_cond
        self.use_deconv = use_deconv
        self.padding_mode = padding_mode
        self.soft_dtw_enable = soft_dtw_enable
        self.soft_dtw_weight = soft_dtw_weight
        self.soft_dtw_gamma = soft_dtw_gamma
        self.soft_dtw_steps = soft_dtw_steps
        self.soft_dtw_batch = soft_dtw_batch
        self.soft_dtw_window = soft_dtw_window
        self.soft_dtw_mask_dir = soft_dtw_mask_dir
        self.soft_dtw_transform_cache = soft_dtw_transform_cache
        self.soft_dtw_image = soft_dtw_image
        self.soft_dtw_roi_topk = soft_dtw_roi_topk
        self._rv_mask_cache = {}
        self._rv_gt_seq_cache = {}
        self._lv_roi_cache = {}
        self.save_phase_nii = bool(save_phase_nii)
        self.phase_nii_dir = phase_nii_dir
        self._saved_phase_nii = False
        self._phase_mask_missing_logged = False
        self.seg_net = seg_net.eval() if seg_net is not None else None
        if self.seg_net is not None:
            for p in self.seg_net.parameters():
                p.requires_grad = False
        if nnunet_patch_size is None:
            self.nnunet_patch_size = (16, 256, 256)
        else:
            self.nnunet_patch_size = tuple(int(x) for x in nnunet_patch_size)
        if self.save_phase_nii and self.phase_nii_dir:
            os.makedirs(self.phase_nii_dir, exist_ok=True)


        self.ref_img = None
        self.ref_img_fea = None
        self.real_vid = None
        self.real_out_vid = None
        self.real_warped_vid = None
        self.real_vid_grid = None
        self.real_vid_conf = None

        self.fake_out_vid = None
        self.fake_warped_vid = None
        self.fake_vid_grid = None
        self.fake_vid_conf = None

        self.sample_out_vid = None
        self.sample_warped_vid = None
        self.sample_vid_grid = None
        self.sample_vid_conf = None


        self.pairwise_flow_net = VxmAdapter3D(
        inshape=(8,128,128),
        nb_unet_features=[[16, 32, 32, 32], [32, 32, 32, 32, 32, 16, 16]],  # 可按需要调
        int_steps=7,
        int_downsize=2,
        bidir=False
        ).cuda()

        ckpt_path = flow_ckpt_path
        try:
            load_pairwise_flow_strict(ckpt_path, self.pairwise_flow_net)
        except StrictLoadError as e:
        # 直接报错，别“兜底用随机初始化”
            raise SystemExit(str(e))

        # self.ref_encoder = TinyRefEncoder2D(out_ch=256).cuda()
        self.ref3d_from_vxm = RefFeat3DFromVXMEncoder(
            vxm_adapter   = self.pairwise_flow_net,  # 传入整套 VXM adapter（含 .model.unet_model）
            out_ch_3d     = 8,                       # 每个Z切片最终通道
            layer_idx     = 2,                       # 取 encoder 第3层（0/1/2）
        ).cuda()
        ###### EKG ENCODER ######
        # config_path='/ecg_encoder/run_configs/downstream/st_mem.yaml'
        config_path='./ecg_encoder/run_configs/downstream/st_mem.yaml'

        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
            config['encoder_path'] = os.environ.get("UKBB_ECG_ENCODER", config.get("encoder_path", "models/ukbb/st_mem_encoder.pth"))
        model_name = config['model_name']
        if model_name in encoder.__dict__:
            model = encoder.__dict__[model_name](**config['model'])
        else:
            raise ValueError(f'Unsupported model name: {model_name}')

        if config['mode'] != "scratch":
            checkpoint = torch.load(config['encoder_path'], map_location='cpu')
            print(f"Load pre-trained checkpoint from: {config['encoder_path']}")
            checkpoint_model = checkpoint['model']
            state_dict = model.state_dict()
            for k in ['head.weight', 'head.bias']:
                if k in checkpoint_model and checkpoint_model[k].shape != state_dict[k].shape:
                    print(f"Remove key {k} from pre-trained checkpoint")
                    del checkpoint_model[k]
            msg = model.load_state_dict(checkpoint_model, strict=False)
            print(msg)
            assert set(msg.missing_keys) == {'head.weight', 'head.bias'}
        
        if config['mode'] == "linprobe":
            for _, p in model.named_parameters():
                p.requires_grad = False
            for _, p in model.head.named_parameters():
                p.requires_grad = True
                
        self.encode_ekg = model
        self.encode_ekg.eval()
        self.encode_ekg.cuda()                 # ★ 必须：把编码器放到 GPU
        for p in self.encode_ekg.parameters(): # 可选：冻结
            p.requires_grad = False
        self._infer_setup_done = False  # 首次 sample 时完成 device/dtype 对齐
        print("ST_MEM Encoder loaded and frozen successfully.")



        # ---- 用一个 dummy 过一遍拿形状 ----
        B, D, T, H, W = 1, 8, 11, img_size, img_size
        with torch.no_grad():
            Dv, Hv, Wv = self.pairwise_flow_net.inshape   # ← 关键：用 VXM 的 inshape
            B, T = 1, self.num_frames

            dummy_ref = torch.zeros(B, Dv, Hv, Wv, device='cuda')
            dummy_vid = torch.zeros(B, Dv, T,  Hv, Wv, device='cuda')

            x_target_dummy, _ = build_flow_sequence_targets(self.pairwise_flow_net, dummy_ref, dummy_vid)
            _, Cx, T_, Hf, Wf = x_target_dummy.shape
            assert Cx % 4 == 0
            Df = Cx // 4

            ref_feat3d = self.ref3d_from_vxm(dummy_ref)                          # (B,Cref,D?,H?,W?)
            ref_fea    = F.interpolate(ref_feat3d, size=(T_, Hf, Wf), mode='trilinear', align_corners=True)
            Cref = ref_fea.size(1)


        # in_ch  = (4 * Df) + Cref
        # out_ch =  4 * Df
        in_ch  = (4 * Df) + Cref + 1   # <--- 加上 tau_img 通道
        out_ch =  4 * Df               # 网络输出的 flow pack 通道数
        # ---- 现在正式建 UNet / Diffusion ----
        self.phi_embed_dim = 128
        self.cond_dim = 768 + self.phi_embed_dim
        self.unet = Unet3D(
            dim=64,
            cond_dim=self.cond_dim,
            channels=in_ch,
            out_grid_dim=out_ch,
            dim_mults=self.dim_mults,
            use_bert_text_cond=False,
            learn_null_cond=self.learn_null_cond,
            use_final_activation=False,
            use_deconv=self.use_deconv,
            padding_mode=self.padding_mode
        )

        self.flowmatch = FlowMatchingModel(
            self.unet,
            image_size=Hf,
            num_frames=T_,
            channels=out_ch,
            phi_embed_dim=self.phi_embed_dim,
        )

        # training
        self.is_train = is_train
        if self.is_train:
            self.unet.train()
            # self.diffusion.train()
            self.flowmatch.train()
            self.lr = lr
            self.loss = torch.tensor(0.0).cuda()
            self.rec_loss = torch.tensor(0.0).cuda()
            self.rec_warp_loss = torch.tensor(0.0).cuda()
            self.optimizer_diff = torch.optim.Adam(self.flowmatch.parameters(),
                                                   lr=lr, betas=adam_betas)

    def _make_linear_phi(self, num_frames, device, dtype):
        # Linear phase for baseline: phi(t) = t in [0, 1]
        return torch.linspace(0.0, 1.0, steps=num_frames, device=device, dtype=dtype)

    def _resample_time(self, vid_bctHW, phi_t):
        """
        Resample a (B, C, T, H, W) tensor along time using phi in [0,1].
        Uses manual linear interpolation to support non-uniform phi.
        """
        B, C, T, H, W = vid_bctHW.shape
        if phi_t.dim() == 1:
            phi = phi_t.unsqueeze(0).expand(B, -1)  # (B, T)
        else:
            phi = phi_t
        pos = phi * (T - 1)
        t0 = torch.floor(pos).long().clamp(0, T - 1)
        t1 = (t0 + 1).clamp(0, T - 1)
        w1 = (pos - t0.float()).view(B, 1, T, 1, 1)
        w0 = 1.0 - w1

        idx0 = t0.view(B, 1, T, 1, 1).expand(B, C, T, H, W)
        idx1 = t1.view(B, 1, T, 1, 1).expand(B, C, T, H, W)
        v0 = torch.gather(vid_bctHW, 2, idx0)
        v1 = torch.gather(vid_bctHW, 2, idx1)
        return w0 * v0 + w1 * v1

    def _soft_dtw(self, x, y, gamma=0.1):
        """
        x, y: (B, T)
        return: (B,) soft-DTW distance
        """
        B, T = x.shape
        x = x.float()
        y = y.float()
        D = (x[:, :, None] - y[:, None, :]) ** 2
        inf = 1e6
        R = torch.full((B, T + 1, T + 1), inf, device=x.device, dtype=torch.float32)
        R[:, 0, 0] = 0.0
        for i in range(1, T + 1):
            for j in range(1, T + 1):
                r0 = -R[:, i - 1, j - 1] / float(gamma)
                r1 = -R[:, i - 1, j] / float(gamma)
                r2 = -R[:, i, j - 1] / float(gamma)
                rmax = torch.max(torch.stack([r0, r1, r2], dim=-1), dim=-1).values
                rsum = torch.exp(r0 - rmax) + torch.exp(r1 - rmax) + torch.exp(r2 - rmax)
                softmin = -float(gamma) * (torch.log(rsum) + rmax)
                R[:, i, j] = D[:, i - 1, j - 1] + softmin
        return R[:, T, T]

    def _normalize_curve(self, v, eps=1e-6):
        v_min = v.min(dim=1, keepdim=True).values
        v_max = v.max(dim=1, keepdim=True).values
        return (v - v_min) / (v_max - v_min + eps)

    def _compute_motion_roi_mask(self, video_dthw, topk=0.15):
        """
        video_dthw: (D,T,H,W) float tensor
        Return ROI mask (D,H,W) in [0,1] based on motion energy.
        """
        with torch.no_grad():
            mean_vol = video_dthw.mean(dim=1)  # (D,H,W)
            energy = (video_dthw - mean_vol.unsqueeze(1)).abs().mean(dim=1)  # (D,H,W)
            flat = energy.flatten()
            k = max(1, int(flat.numel() * float(topk)))
            thresh = torch.topk(flat, k, largest=True).values.min()
            mask = (energy >= thresh).float()
        return mask

    def _ncc_curve(self, video_dthw, ref_dhw, roi_mask_dhw, eps=1e-6):
        """
        Compute NCC similarity curve between ref and each frame inside ROI.
        video_dthw: (D,T,H,W)
        ref_dhw: (D,H,W)
        roi_mask_dhw: (D,H,W) in {0,1}
        Return: (T,) curve
        """
        D, T, H, W = video_dthw.shape
        x = video_dthw.permute(1, 0, 2, 3).contiguous().view(T, -1)  # (T, N)
        r = ref_dhw.contiguous().view(-1)  # (N,)
        m = roi_mask_dhw.contiguous().view(-1)  # (N,)
        denom = m.sum().clamp_min(eps)
        r_mean = (r * m).sum() / denom
        r_center = r - r_mean
        r_var = (r_center.pow(2) * m).sum() / denom
        r_std = torch.sqrt(r_var + eps)
        x_mean = (x * m).sum(dim=1) / denom
        x_center = x - x_mean.unsqueeze(1)
        x_var = (x_center.pow(2) * m).sum(dim=1) / denom
        x_std = torch.sqrt(x_var + eps)
        num = (x_center * r_center * m).sum(dim=1) / denom
        ncc = num / (x_std * r_std + eps)
        return ncc

    def _compute_lv_roi_mask(self, name, video_dthw, target_shape, margin_ratio=0.1, min_margin=2):
        """
        Build ROI from nnUNet LV (class 1) in original space, then project to preproc space.
        Returns (roi_mask_dhw, lv_mask_dhw) in preprocessed space, or (None, None) if unavailable.
        """
        if self.seg_net is None:
            return None, None
        cache_dir = (self.soft_dtw_transform_cache or "").strip()
        if not cache_dir:
            return None, None

        stem = os.path.basename(str(name))
        for suffix in (".nii.gz", ".nii", ".pt", ".npy"):
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                break
        pid = stem.split("_")[1] if stem.startswith("MR_") and "_" in stem else stem
        if pid in self._lv_roi_cache:
            roi_mask_dhw, lv_mask_dhw = self._lv_roi_cache[pid]
            return roi_mask_dhw.to(video_dthw.device), lv_mask_dhw.to(video_dthw.device)

        tfm_path = os.path.join(cache_dir, f"{stem}.json")
        if not os.path.exists(tfm_path):
            return None, None
        with open(tfm_path, "r") as f:
            tfm_json = json.load(f)

        D, T, H, W = target_shape
        patch_D, patch_H, patch_W = self.nnunet_patch_size
        div_z, div_x, div_y = 1, 1, 1
        if hasattr(self.seg_net, "encoder") and hasattr(self.seg_net.encoder, "strides"):
            strides = self.seg_net.encoder.strides
            for s in strides:
                if len(s) >= 3:
                    div_z *= int(s[0])
                    div_x *= int(s[1])
                    div_y *= int(s[2])
        device = next(self.seg_net.parameters()).device

        frame = video_dthw[:, 0]  # (D,H,W)
        frame_orig = self._restore_single_frame(frame, tfm_json)  # (X,Y,Z)
        frame_zyx = frame_orig.permute(2, 0, 1).unsqueeze(0).unsqueeze(0).contiguous()
        _, _, Z0, X0, Y0 = frame_zyx.shape

        def _round_up(val, mult):
            return int((val + mult - 1) // mult * mult)

        target_Z = _round_up(max(Z0, patch_D), max(1, div_z))
        target_X = _round_up(max(X0, patch_H), max(1, div_x))
        target_Y = _round_up(max(Y0, patch_W), max(1, div_y))
        pad_D = max(0, target_Z - Z0)
        pad_H = max(0, target_X - X0)
        pad_W = max(0, target_Y - Y0)
        frame_padded = F.pad(frame_zyx, (0, pad_W, 0, pad_H, 0, pad_D), mode="constant", value=0.0)

        with torch.no_grad():
            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                logits = self.seg_net(frame_padded.to(device))
        logits = logits[..., :Z0, :X0, :Y0]
        label = torch.argmax(logits, dim=1).squeeze(0)  # (Z0,X0,Y0)
        label_np = label.detach().cpu().numpy().astype(np.int16)
        lv_bin = (label_np == 1)
        if not lv_bin.any():
            return None, None
        labels, nlab = ndi.label(lv_bin)
        if nlab == 0:
            return None, None
        sizes = ndi.sum(lv_bin, labels, index=range(1, nlab + 1))
        best_label = 1 + int(np.argmax(sizes))
        lv_keep = (labels == best_label)

        # bbox in (Z,X,Y)
        zz, xx, yy = np.where(lv_keep)
        z0, z1 = int(zz.min()), int(zz.max())
        x0, x1 = int(xx.min()), int(xx.max())
        y0, y1 = int(yy.min()), int(yy.max())
        dz = max(min_margin, int((z1 - z0 + 1) * margin_ratio))
        dx = max(min_margin, int((x1 - x0 + 1) * margin_ratio))
        dy = max(min_margin, int((y1 - y0 + 1) * margin_ratio))
        z0 = max(0, z0 - dz); z1 = min(Z0 - 1, z1 + dz)
        x0 = max(0, x0 - dx); x1 = min(X0 - 1, x1 + dx)
        y0 = max(0, y0 - dy); y1 = min(Y0 - 1, y1 + dy)

        roi_mask_zyx = torch.zeros((Z0, X0, Y0), dtype=torch.float32, device=device)
        roi_mask_zyx[z0:z1 + 1, x0:x1 + 1, y0:y1 + 1] = 1.0

        lv_mask_zyx = torch.from_numpy(lv_keep.astype(np.float32)).to(device)
        roi_mask_dhw = self._project_mask_to_preproc(roi_mask_zyx, tfm_json, (D, H, W)).to(video_dthw.device)
        lv_mask_dhw = self._project_mask_to_preproc(lv_mask_zyx, tfm_json, (D, H, W)).to(video_dthw.device)

        self._lv_roi_cache[pid] = (roi_mask_dhw.detach().cpu(), lv_mask_dhw.detach().cpu())
        return roi_mask_dhw, lv_mask_dhw

    def _save_phase_nii_image(self, gt_seq_dthw, pred_seq_dthw, roi_mask_dhw, name, lv_mask_dhw=None):
        if not self.save_phase_nii or self._saved_phase_nii or not self.phase_nii_dir:
            return
        stem = os.path.basename(str(name))
        for suffix in (".nii.gz", ".nii", ".pt", ".npy"):
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                break
        pid = stem.split("_")[1] if stem.startswith("MR_") and "_" in stem else stem
        os.makedirs(self.phase_nii_dir, exist_ok=True)
        # (D,T,H,W) -> (H,W,D,T)
        gt_4d = gt_seq_dthw.permute(2, 3, 0, 1).contiguous().detach().float().cpu().numpy()
        pred_4d = pred_seq_dthw.permute(2, 3, 0, 1).contiguous().detach().float().cpu().numpy()
        roi_3d = roi_mask_dhw.permute(1, 2, 0).contiguous().detach().float().cpu().numpy()
        gt_path = os.path.join(self.phase_nii_dir, f"{pid}_gt_roi.nii.gz")
        pred_path = os.path.join(self.phase_nii_dir, f"{pid}_pred_roi.nii.gz")
        roi_path = os.path.join(self.phase_nii_dir, f"{pid}_roi_mask.nii.gz")
        nib.save(nib.Nifti1Image(gt_4d, np.eye(4)), gt_path)
        nib.save(nib.Nifti1Image(pred_4d, np.eye(4)), pred_path)
        nib.save(nib.Nifti1Image(roi_3d, np.eye(4)), roi_path)
        if lv_mask_dhw is not None:
            lv_3d = lv_mask_dhw.permute(1, 2, 0).contiguous().detach().float().cpu().numpy()
            lv_path = os.path.join(self.phase_nii_dir, f"{pid}_lv_mask.nii.gz")
            nib.save(nib.Nifti1Image(lv_3d, np.eye(4)), lv_path)
        self._saved_phase_nii = True

    def _unpack_flow_pack(self, flow_pack_bcthw):
        """
        flow_pack_bcthw: (B, 4*Df, T, Hf, Wf)
        return flow (B,3,Df,T,Hf,Wf), conf (B,1,Df,T,Hf,Wf)
        """
        B, C, T, Hf, Wf = flow_pack_bcthw.shape
        Df = C // 4
        pack = flow_pack_bcthw.view(B, Df, 4, T, Hf, Wf).permute(0, 2, 1, 3, 4, 5).contiguous()
        flow = pack[:, 0:3]
        conf = pack[:, 3:4]
        return flow, conf

    def _make_grid(self, D, H, W, device, dtype):
        z = torch.linspace(-1.0, 1.0, D, device=device, dtype=dtype)
        y = torch.linspace(-1.0, 1.0, H, device=device, dtype=dtype)
        x = torch.linspace(-1.0, 1.0, W, device=device, dtype=dtype)
        zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")
        grid = torch.stack([xx, yy, zz], dim=-1)  # (D,H,W,3)
        return grid.unsqueeze(0)  # (1,D,H,W,3)

    def _warp_mask(self, mask_ref, flow):
        """
        mask_ref: (B,1,D,H,W), flow: (B,3,D,H,W) in voxel units (dx,dy,dz)
        return: (B,1,D,H,W)
        """
        B, _, D, H, W = mask_ref.shape
        grid = self._make_grid(D, H, W, mask_ref.device, mask_ref.dtype)
        norm = torch.zeros_like(flow)
        if W > 1:
            norm[:, 0] = flow[:, 0] * 2.0 / (W - 1)
        if H > 1:
            norm[:, 1] = flow[:, 1] * 2.0 / (H - 1)
        if D > 1:
            norm[:, 2] = flow[:, 2] * 2.0 / (D - 1)
        grid = grid + norm.permute(0, 2, 3, 4, 1)
        return F.grid_sample(mask_ref, grid, mode="bilinear", padding_mode="border", align_corners=True)

    def _warp_volume(self, vol_ref, flow):
        """
        vol_ref: (B,1,D,H,W), flow: (B,3,D,H,W) in voxel units
        return: (B,1,D,H,W)
        """
        return self._warp_mask(vol_ref, flow)

    def _save_phase_nii(self, rv_gt_dthw, rv_pred_dthw, name):
        if not self.save_phase_nii or self._saved_phase_nii or not self.phase_nii_dir:
            return
        stem = os.path.basename(str(name))
        for suffix in (".nii.gz", ".nii", ".pt", ".npy"):
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                break
        pid = stem.split("_")[1] if stem.startswith("MR_") and "_" in stem else stem
        # rv_*: (T,Z,X,Y) -> (X,Y,Z,T)
        gt_4d = rv_gt_dthw.permute(2, 3, 1, 0).contiguous().detach().float().cpu().numpy()
        pred_4d = rv_pred_dthw.permute(2, 3, 1, 0).contiguous().detach().float().cpu().numpy()
        gt_path = os.path.join(self.phase_nii_dir, f"{pid}_rv_gt_phase.nii.gz")
        pred_path = os.path.join(self.phase_nii_dir, f"{pid}_rv_pred_phase.nii.gz")
        nib.save(nib.Nifti1Image(gt_4d, np.eye(4)), gt_path)
        nib.save(nib.Nifti1Image(pred_4d, np.eye(4)), pred_path)
        self._saved_phase_nii = True

    @staticmethod
    def _restore_single_frame(pre_frame: torch.Tensor, tfm_json: dict) -> torch.Tensor:
        """
        pre_frame: (Zp, H1, W1) in preprocessed space.
        return: (orig_X, orig_Y, orig_Z) in original NIfTI space.
        """
        orig_X, orig_Y = tfm_json["orig_XY_shape"]
        orig_Z = int(tfm_json["orig_Z"])
        pre_Z = int(tfm_json["pre_Z"])
        z_kept = tfm_json.get("z_kept_indices", list(range(pre_Z)))

        Zp, H1, W1 = pre_frame.shape
        if Zp > pre_Z:
            raise RuntimeError(f"Zp={Zp} > pre_Z={pre_Z}, transform mismatch.")

        z_kept_used = z_kept[:Zp]
        ten = pre_frame.unsqueeze(1)
        ten = F.interpolate(ten, size=(orig_X, orig_Y), mode="bilinear", align_corners=False)
        ten = ten.squeeze(1)

        back = torch.zeros((orig_Z, orig_X, orig_Y), dtype=ten.dtype, device=ten.device)
        for i, orig_idx in enumerate(z_kept_used):
            orig_idx = int(orig_idx)
            if 0 <= orig_idx < orig_Z:
                back[orig_idx] = ten[i]
        return back.permute(1, 2, 0)  # (orig_X,orig_Y,orig_Z)

    @staticmethod
    def _project_mask_to_preproc(orig_mask_zyx: torch.Tensor, tfm_json: dict, out_shape):
        """
        orig_mask_zyx: (orig_Z, orig_X, orig_Y) label mask
        out_shape: (D, H, W) in preprocessed space
        return: (D, H, W)
        """
        D, H, W = out_shape
        pre_Z = int(tfm_json["pre_Z"])
        z_kept = tfm_json.get("z_kept_indices", list(range(pre_Z)))
        z_kept_used = z_kept[:D]

        slices = []
        for orig_idx in z_kept_used:
            orig_idx = int(orig_idx)
            if 0 <= orig_idx < orig_mask_zyx.shape[0]:
                slices.append(orig_mask_zyx[orig_idx])
            else:
                slices.append(torch.zeros_like(orig_mask_zyx[0]))
        ten = torch.stack(slices, dim=0)  # (D, orig_X, orig_Y)
        ten = ten.unsqueeze(1)
        ten = F.interpolate(ten, size=(H, W), mode="bilinear", align_corners=False)
        return ten.squeeze(1)

    def _load_rv_mask_sequence_from_cache(self, name, target_shape):
        """
        Load RV mask (class=2) in training space.
        target_shape: (D, T, H, W)
        return: (D,T,H,W) float tensor
        """
        D, T, H, W = target_shape
        stem = os.path.basename(str(name))
        for suffix in (".nii.gz", ".nii", ".pt", ".npy"):
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                break
        pid = stem.split("_")[1] if stem.startswith("MR_") and "_" in stem else stem

        cache_key = f"{pid}_{D}_{T}_{H}_{W}"
        if cache_key in self._rv_mask_cache:
            return self._rv_mask_cache[cache_key].to(self.ref_img.device)

        pred_dir = (self.soft_dtw_mask_dir or "").strip()
        cache_dir = (self.soft_dtw_transform_cache or "").strip()
        if not pred_dir or not cache_dir:
            raise RuntimeError("soft_dtw requires mask dir and transform cache.")

        tfm_json = None
        exact = os.path.join(cache_dir, f"{stem}.json")
        if os.path.exists(exact):
            tfm_json = exact
        else:
            matches = [p for p in os.listdir(cache_dir) if p.startswith(stem) and p.endswith(".json")]
            matches.sort()
            tfm_json = os.path.join(cache_dir, matches[0]) if matches else None
        if tfm_json is None:
            raise RuntimeError(f"missing transform json for {stem}")

        pred_path = os.path.join(pred_dir, f"{pid}_label_sa_pseudo.nii.gz")
        if not os.path.exists(pred_path):
            cand = glob(os.path.join(pred_dir, f"{pid}_label_sa_pseudo*.nii.gz"))
            cand.sort()
            pred_path = cand[0] if cand else pred_path
        if not os.path.exists(pred_path):
            return None

        pre_img = nib.load(pred_path)
        pre_vol = pre_img.get_fdata().astype(np.float32)
        if pre_vol.ndim == 3:
            pre_vol = pre_vol[..., None]

        with open(tfm_json, "r") as f:
            info = json.load(f)
        z_kept_indices = info.get("z_kept_indices")

        vol = np.transpose(pre_vol, (2, 3, 0, 1))  # (Z,T,X,Y)
        ten = torch.from_numpy(vol).float()
        z_pre, t_pre, x_pre, y_pre = ten.shape

        ten = ten.reshape(z_pre * t_pre, 1, x_pre, y_pre)
        ten = F.interpolate(ten, size=(H, W), mode="bilinear", align_corners=False)
        ten = ten.reshape(z_pre, t_pre, H, W)

        if t_pre != T:
            ten = ten.unsqueeze(1)
            ten = F.interpolate(ten, size=(T, H, W), mode="trilinear", align_corners=False)
            ten = ten.squeeze(1)

        if z_kept_indices is not None and len(z_kept_indices) >= D:
            use_z = [int(z) for z in z_kept_indices[:D] if 0 <= int(z) < ten.shape[0]]
            if len(use_z) < D:
                use_z = list(range(min(D, ten.shape[0])))
        else:
            use_z = list(range(min(D, ten.shape[0])))
        ten = ten[use_z]
        if ten.shape[0] < D:
            pad = D - ten.shape[0]
            ten = F.pad(ten, (0, 0, 0, 0, 0, 0, 0, pad))

        rv = (ten == 2).float()
        self._rv_mask_cache[cache_key] = rv.cpu()
        return rv.to(self.ref_img.device)

    def _nnunet_rv_mask_sequence_from_video(self, name, video_dthw, target_shape, use_grad):
        """
        Run nnUNet on each frame (original space).
        video_dthw: (D, T, H, W) in preprocessed space.
        return: rv_seq (T, Z0, X0, Y0) float tensor
        """
        if self.seg_net is None:
            return None
        cache_dir = (self.soft_dtw_transform_cache or "").strip()
        if not cache_dir:
            raise RuntimeError("soft_dtw (nnUNet) requires transform cache.")

        stem = os.path.basename(str(name))
        for suffix in (".nii.gz", ".nii", ".pt", ".npy"):
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                break
        pid = stem.split("_")[1] if stem.startswith("MR_") and "_" in stem else stem

        if not use_grad and pid in self._rv_gt_seq_cache:
            return self._rv_gt_seq_cache[pid].to(video_dthw.device)

        tfm_path = os.path.join(cache_dir, f"{stem}.json")
        if not os.path.exists(tfm_path):
            return None
        with open(tfm_path, "r") as f:
            tfm_json = json.load(f)

        D, T, H, W = target_shape
        patch_D, patch_H, patch_W = self.nnunet_patch_size
        div_z, div_x, div_y = 1, 1, 1
        if self.seg_net is not None and hasattr(self.seg_net, "encoder") and hasattr(self.seg_net.encoder, "strides"):
            strides = self.seg_net.encoder.strides
            for s in strides:
                if len(s) >= 3:
                    div_z *= int(s[0])
                    div_x *= int(s[1])
                    div_y *= int(s[2])
        device = next(self.seg_net.parameters()).device
        rv_seq = []
        prev_rv_centroid = None

        for t in range(T):
            frame = video_dthw[:, t]  # (D,H,W)
            frame_orig = self._restore_single_frame(frame, tfm_json)  # (X,Y,Z)
            frame_zyx = frame_orig.permute(2, 0, 1).unsqueeze(0).unsqueeze(0).contiguous()
            _, _, Z0, X0, Y0 = frame_zyx.shape
            def _round_up(val, mult):
                return int((val + mult - 1) // mult * mult)

            target_Z = _round_up(max(Z0, patch_D), max(1, div_z))
            target_X = _round_up(max(X0, patch_H), max(1, div_x))
            target_Y = _round_up(max(Y0, patch_W), max(1, div_y))

            pad_D = max(0, target_Z - Z0)
            pad_H = max(0, target_X - X0)
            pad_W = max(0, target_Y - Y0)
            frame_padded = F.pad(frame_zyx, (0, pad_W, 0, pad_H, 0, pad_D), mode="constant", value=0.0)

            if use_grad:
                with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                    logits = self.seg_net(frame_padded.to(device))
            else:
                with torch.no_grad():
                    with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                        logits = self.seg_net(frame_padded.to(device))
            logits = logits[..., :Z0, :X0, :Y0]
            if use_grad:
                prob = torch.softmax(logits, dim=1).squeeze(0)  # (C,Z0,X0,Y0)
                rv_mask_zyx = prob[2]  # RV soft mask
                # light smoothing to reduce speckle without hard threshold
                rv_mask_zyx = rv_mask_zyx.unsqueeze(0).unsqueeze(0)
                rv_mask_zyx = F.avg_pool3d(rv_mask_zyx, kernel_size=3, stride=1, padding=1)
                rv_mask_zyx = rv_mask_zyx.squeeze(0).squeeze(0)
            else:
                label = torch.argmax(logits, dim=1).squeeze(0)  # (Z0,X0,Y0)
                label_np = label.detach().cpu().numpy().astype(np.int16)
                clean_np = np.zeros_like(label_np, dtype=np.int16)
                for cls_id in (1, 2, 3):
                    mask = (label_np == cls_id)
                    if not mask.any():
                        continue
                    labels, nlab = ndi.label(mask)
                    if nlab == 0:
                        continue
                    sizes = ndi.sum(mask, labels, index=range(1, nlab + 1))
                    if cls_id == 2 and prev_rv_centroid is not None:
                        centroids = ndi.center_of_mass(mask, labels, index=range(1, nlab + 1))
                        best_label = None
                        best_dist = None
                        for idx, c in enumerate(centroids, start=1):
                            if c is None:
                                continue
                            dist = sum((c[d] - prev_rv_centroid[d]) ** 2 for d in range(3))
                            if best_dist is None or dist < best_dist:
                                best_dist = dist
                                best_label = idx
                        if best_label is None:
                            best_label = 1 + int(np.argmax(sizes))
                    else:
                        best_label = 1 + int(np.argmax(sizes))
                    clean_np[labels == best_label] = cls_id
                rv_bin = (clean_np == 2)
                if rv_bin.any():
                    prev_rv_centroid = ndi.center_of_mass(rv_bin)
                rv_mask_zyx = torch.from_numpy((clean_np == 2).astype(np.float32)).to(frame.device)
            rv_seq.append(rv_mask_zyx)

        rv_seq = torch.stack(rv_seq, dim=0)  # (T,Z0,X0,Y0)
        if not use_grad:
            self._rv_gt_seq_cache[pid] = rv_seq.detach().cpu()
        return rv_seq

    def _load_rv_mask_sequence(self, name, real_vid, target_shape):
        if self.seg_net is not None:
            return self._nnunet_rv_mask_sequence_from_video(name, real_vid, target_shape, use_grad=False)
        return self._load_rv_mask_sequence_from_cache(name, target_shape)

    def forward(self):
        """
        直接用 set_train_input() 事先塞进来的:
        self.ref_img: (B, D, H, W)
        self.real_vid: (B, D, T, H, W)
        self.ref_text / self.ref_ecg: 文本或 ECG 条件
        """
        assert self.ref_img is not None and self.real_vid is not None
        mr = self.real_vid.float()          # (B, D, T, H, W)
        B, D, T, H, W = mr.shape

        # 参考体（第 0 帧）
        ref_vol = mr[:, :, 0]               # (B, D, H, W)
        real_vid_Tzhw = mr                  # (B, D, T, H, W)

        # 1) 伪 GT：用第一阶段配准网络得到每帧 3D flow（并打包成 (B, 4*D, T, H, W)）
        x_target, moved_seq = build_flow_sequence_targets(self.pairwise_flow_net, ref_vol, real_vid_Tzhw)
        _, _, _, Hf, Wf = x_target.shape

        ref_feat3d = self.ref3d_from_vxm(ref_vol)                        # (B, Cref, Dz, Hz, Wz)
        ref_fea    = F.interpolate(ref_feat3d, size=(T, Hf, Wf), mode='trilinear', align_corners=True)  # (B, Cref, T, Hf, Wf)

        # NOTE: Phi conditioning is handled inside FlowMatchingModel (random phi + target resampling).


        ekg_dev = next(self.encode_ekg.parameters()).device
        cond_ecg = self.ref_text   # 或者 self.ref_ecg
        cond_ecg = cond_ecg.to(ekg_dev, dtype=torch.float32, non_blocking=True)   # ★ 输入上同一设备
        with torch.no_grad():
            # 3) 文本/ECG 条件（按你实际用哪个）
            cond = self.encode_ekg(cond_ecg)            # -> (B, ekg_dim)
        cond = cond.to(mr.device, dtype=mr.dtype)       # ★ 再搬回和 MR 一样的设备 / 精度
        
        # 4) 扩散损失
        if self.soft_dtw_enable:
            loss, v_pred = self.flowmatch(x_target, ref_fea, cond, return_v_pred=True)
        else:
            loss = self.flowmatch(x_target, ref_fea, cond)
            v_pred = None
        self.loss = loss
        self.phase_loss = torch.tensor(0.0, device=loss.device, dtype=loss.dtype)

        if self.soft_dtw_enable:
            b_use = max(1, min(B, int(self.soft_dtw_batch)))
            v_pred = v_pred[:b_use] if v_pred is not None else v_pred
            if not hasattr(self, "real_names"):
                raise RuntimeError("soft_dtw requires real_names in set_train_input().")
            valid_indices = list(range(min(b_use, B)))
            valid_names = list(self.real_names[:b_use])

            if v_pred is not None and valid_indices:
                v_pred = v_pred[valid_indices]
            flow_pred, _ = self._unpack_flow_pack(v_pred)  # (b_eff,3,Df,T,Hf,Wf)

            Bf, _, Df, Tf, Hf, Wf = flow_pred.shape
            flow_pred = flow_pred.permute(0, 3, 1, 2, 4, 5).contiguous()  # (b_use,T,3,Df,Hf,Wf)
            flow_pred = flow_pred.view(Bf * Tf, 3, Df, Hf, Wf)

            scale_x = (W - 1) / max(Wf - 1, 1)
            scale_y = (H - 1) / max(Hf - 1, 1)
            scale_z = (D - 1) / max(Df - 1, 1)
            flow_pred[:, 0] = flow_pred[:, 0] * scale_x
            flow_pred[:, 1] = flow_pred[:, 1] * scale_y
            flow_pred[:, 2] = flow_pred[:, 2] * scale_z

            flow_pred = F.interpolate(flow_pred, size=(D, H, W), mode="trilinear", align_corners=True)
            ref_vol = ref_vol[valid_indices].unsqueeze(1)  # (b_eff,1,D,H,W)
            ref_vol_rep = ref_vol.repeat(1, T, 1, 1, 1).view(Bf * Tf, 1, D, H, W)
            pred_vol = self._warp_volume(ref_vol_rep, flow_pred).view(Bf, Tf, D, H, W)

            if self.soft_dtw_image:
                v_gt_list = []
                v_pred_list = []
                for i, name in enumerate(valid_names):
                    gt_seq = real_vid_Tzhw[valid_indices[i]]  # (D,T,H,W)
                    pred_seq = pred_vol[i].permute(1, 0, 2, 3)  # (D,T,H,W)
                    roi_mask, lv_mask = self._compute_lv_roi_mask(
                        name, gt_seq, (D, T, H, W)
                    )
                    if roi_mask is None:
                        roi_mask = self._compute_motion_roi_mask(
                            gt_seq, topk=self.soft_dtw_roi_topk
                        ).to(gt_seq.device)
                    ref_dhw = gt_seq[:, 0]
                    v_gt_list.append(self._ncc_curve(gt_seq, ref_dhw, roi_mask))
                    v_pred_list.append(self._ncc_curve(pred_seq, ref_dhw, roi_mask))
                v_gt = torch.stack(v_gt_list, dim=0).to(loss.device)
                v_pred = torch.stack(v_pred_list, dim=0).to(loss.device)
                roi_mask0, lv_mask0 = self._compute_lv_roi_mask(
                    valid_names[0], real_vid_Tzhw[valid_indices[0]], (D, T, H, W)
                )
                if roi_mask0 is None:
                    roi_mask0 = self._compute_motion_roi_mask(
                        real_vid_Tzhw[valid_indices[0]], topk=self.soft_dtw_roi_topk
                    ).to(real_vid_Tzhw.device)
                self._save_phase_nii_image(
                    real_vid_Tzhw[valid_indices[0]],
                    pred_vol[0].permute(1, 0, 2, 3),
                    roi_mask0,
                    valid_names[0],
                    lv_mask_dhw=lv_mask0,
                )
            else:
                rv_gt_list = []
                rv_pred_list = []
                for i, name in enumerate(valid_names):
                    gt_seq = self._nnunet_rv_mask_sequence_from_video(
                        name, real_vid_Tzhw[valid_indices[i]], (D, T, H, W), use_grad=False
                    )
                    pred_seq = self._nnunet_rv_mask_sequence_from_video(
                        name, pred_vol[i].permute(1, 0, 2, 3), (D, T, H, W), use_grad=True
                    )
                    if gt_seq is None or pred_seq is None:
                        continue
                    rv_gt_list.append(gt_seq)
                    rv_pred_list.append(pred_seq)

                if not rv_gt_list:
                    self.phase_loss = torch.tensor(0.0, device=loss.device, dtype=loss.dtype)
                    if not self._phase_mask_missing_logged:
                        print("[WARN] Soft-DTW skipped: no valid RV masks in batch (check transform cache/nnUNet).")
                        self._phase_mask_missing_logged = True
                    self.total_loss = self.loss
                    self.real_flow_packed = x_target.detach()
                    self.moved_seq = moved_seq.detach() if isinstance(moved_seq, torch.Tensor) else None
                    return self.total_loss

                v_gt = torch.stack([seq.sum(dim=(1, 2, 3)) for seq in rv_gt_list], dim=0)
                v_pred = torch.stack([seq.sum(dim=(1, 2, 3)) for seq in rv_pred_list], dim=0)
                v_gt = v_gt.to(loss.device)
                v_pred = v_pred.to(loss.device)
            if self.soft_dtw_window and v_gt.shape[1] > self.soft_dtw_window:
                Tfull = v_gt.shape[1]
                w = int(self.soft_dtw_window)
                idx = []
                t_min = torch.argmin(v_gt, dim=1)
                for b in range(v_gt.shape[0]):
                    start = int(t_min[b].item()) - w // 2
                    start = max(0, min(start, Tfull - w))
                    idx.append(torch.arange(start, start + w, device=v_gt.device))
                idx = torch.stack(idx, dim=0)
                v_gt = torch.gather(v_gt, 1, idx)
                v_pred = torch.gather(v_pred, 1, idx)
            v_pred = self._normalize_curve(v_pred)
            v_gt = self._normalize_curve(v_gt)
            self.phase_loss = self._soft_dtw(v_pred, v_gt, gamma=self.soft_dtw_gamma).mean()
            if not self.soft_dtw_image:
                self._save_phase_nii(rv_gt_list[0], rv_pred_list[0], valid_names[0])

        self.total_loss = self.loss + self.soft_dtw_weight * self.phase_loss
        self.real_flow_packed = x_target.detach()
        self.moved_seq = moved_seq.detach() if isinstance(moved_seq, torch.Tensor) else None
        return self.total_loss

    def optimize_parameters(self):
        self.forward()
        self.optimizer_diff.zero_grad()
        if self.only_use_flow:
            self.total_loss.backward()
        else:
            (self.total_loss + self.rec_loss + self.rec_warp_loss).backward()
        self.optimizer_diff.step()

    def apply_phi_to_flow_pack(self, flow_pack_bcthw, phi_t):
        """
        Apply phi to a student-predicted flow pack (B, C, T, H, W).
        This is intended for Stage3/RL to reparameterize the student timeline.
        """
        return self._resample_time(flow_pack_bcthw, phi_t)


    def sample_one_video(self, cond_scale):
        self.sample_img_fea = self.generator.compute_fea(self.sample_img)
        # if cond_scale = 1.0, not using unconditional model
        pred = self.diffusion.sample(self.sample_img_fea, cond=self.sample_text,
                                     batch_size=1, cond_scale=cond_scale)
        if self.use_residual_flow:
            b, _, nf, h, w = pred[:, :2, :, :, :].size()
            identity_grid = self.get_grid(b, nf, h, w, normalize=True).cuda()
            self.sample_vid_grid = pred[:, :2, :, :, :] + identity_grid
        else:
            self.sample_vid_grid = pred[:, :2, :, :, :]
        self.sample_vid_conf = (pred[:, 2, :, :, :].unsqueeze(dim=1) + 1) * 0.5
        nf = self.sample_vid_grid.size(2)
        with torch.no_grad():
            sample_out_img_list = []
            sample_warped_img_list = []
            for idx in range(nf):
                sample_grid = self.sample_vid_grid[:, :, idx, :, :].permute(0, 2, 3, 1)
                sample_conf = self.sample_vid_conf[:, :, idx, :, :]
                # predict fake out image and fake warped image
                generated = self.generator.forward_with_flow(source_image=self.sample_img,
                                                             optical_flow=sample_grid,
                                                             occlusion_map=sample_conf)
                sample_out_img_list.append(generated["prediction"])
                sample_warped_img_list.append(generated["deformed"])
        self.sample_out_vid = torch.stack(sample_out_img_list, dim=2)
        self.sample_warped_vid = torch.stack(sample_warped_img_list, dim=2)

    def set_train_input(self, ref_img, real_vid, ref_text, real_names=None):
        self.ref_img  = ref_img.cuda(non_blocking=True)   # (B, D, H, W)
        self.real_vid = real_vid.cuda(non_blocking=True)  # (B, D, T, H, W)
        self.ref_text = ref_text
        self.real_names = real_names

    def set_seg_net(self, seg_net, nnunet_patch_size=None):
        self.seg_net = seg_net.eval() if seg_net is not None else None
        if self.seg_net is not None:
            for p in self.seg_net.parameters():
                p.requires_grad = False
        if nnunet_patch_size is None:
            self.nnunet_patch_size = (16, 256, 256)
        else:
            self.nnunet_patch_size = tuple(int(x) for x in nnunet_patch_size)

    def set_sample_input(self, sample_img, sample_text):
        self.sample_img = sample_img.cuda()
        self.sample_text = sample_text

    def print_learning_rate(self):
        lr = self.optimizer_diff.param_groups[0]['lr']
        assert lr > 0
        print('lr= %.7f' % lr)

    def get_grid(self, b, nf, H, W, normalize=True):
        if normalize:
            h_range = torch.linspace(-1, 1, H)
            w_range = torch.linspace(-1, 1, W)
        else:
            h_range = torch.arange(0, H)
            w_range = torch.arange(0, W)
        grid = torch.stack(torch.meshgrid([h_range, w_range]), -1).repeat(b, 1, 1, 1).flip(3).float()  # flip h,w to x,y
        return grid.permute(0, 3, 1, 2).unsqueeze(dim=2).repeat(1, 1, nf, 1, 1)

    def set_requires_grad(self, nets, requires_grad=False):
        """Set requies_grad=Fasle for all the networks to avoid unnecessary computations
        Parameters:
            nets (network list)   -- a list of networks
            requires_grad (bool)  -- whether the networks require gradients or not
        """
        if not isinstance(nets, list):
            nets = [nets]
        for net in nets:
            if net is not None:
                for param in net.parameters():
                    param.requires_grad = requires_grad



    # 下面函数为了推理
    def _unpack_flow_conf(self, pred, Df):
        """
        pred: (B, 4*Df, T, Hf, Wf)
        return:
        flow: (B, T, 3, Df, Hf, Wf)   # (dx, dy, dz)
        conf: (B, T, 1, Df, Hf, Wf)
        """
        B, C, T, Hf, Wf = pred.shape
        assert C == 4 * Df, f"expect 4*Df channels, got {C}"
        x = pred.view(B, Df, 4, T, Hf, Wf)                  # (B,Df,4,T,Hf,Wf)
        x = x.permute(0, 3, 2, 1, 4, 5).contiguous()        # (B,T,4,Df,Hf,Wf)
        flow = x[:, :, :3]                                  # (B,T,3,Df,Hf,Wf)
        conf = x[:, :, 3:]                                  # (B,T,1,Df,Hf,Wf)
        return flow, conf

    def _resize_3d(self, x, size_zhw, mode='trilinear'):
        # x: (B, C, D, H, W)
        return F.interpolate(x, size=size_zhw, mode=mode, align_corners=True)

    def _up_or_downsample_flow(self, flow_btcdhw, target_zhw):
        """
        flow_btcdhw: (B,T,3,Df,Hf,Wf), 位移单位=体素
        target_zhw:  (D,H,W)
        返回: (B,T,3,D,H,W)，并做幅值缩放（dx,dy,dz 分别乘 (W,DIMx 比例), (H 比例), (D 比例)）
        """
        B,T,_,Df,Hf,Wf = flow_btcdhw.shape
        flow = flow_btcdhw.view(B*T, 3, Df, Hf, Wf)
        flow = self._resize_3d(flow, target_zhw)
        Dz, Hz, Wz = float(Df), float(Hf), float(Wf)
        Dz_t, Hz_t, Wz_t = map(float, target_zhw)
        # 注意通道顺序：dx 对应 W，dy 对应 H，dz 对应 D
        scale = flow.new_tensor([Wz_t/Wz, Hz_t/Hz, Dz_t/Dz]).view(1,3,1,1,1)
        flow = flow * scale
        return flow.view(B, T, 3, *target_zhw)

    def _up_or_downsample_mask(self, mask_bt1dhw, target_zhw):
        # (B,T,1,Df,Hf,Wf) -> (B,T,1,D,H,W)
        B,T,_,Df,Hf,Wf = mask_bt1dhw.shape
        m = mask_bt1dhw.view(B*T, 1, Df, Hf, Wf)
        m = self._resize_3d(m, target_zhw)
        return m.view(B, T, 1, *target_zhw).clamp_(0, 1)


    # 这个函数可以正常跑，不要删除，留着保底
    # @torch.no_grad()
    # def preview_and_save_nii(self, ref_vol, real_vid, ref_text, out_dir, cond_scale=1.0):
    #     """
    #     ref_vol:   (B, D, H, W)
    #     real_vid:  (B, D, T, H, W)
    #     ref_text:  (B, ...)  ECG / cond
    #     out_dir:   str
    #     保存:
    #         gt.nii.gz
    #         teacher_pred.nii.gz
    #         student_pred.nii.gz  (扩散生成)
    #     同时打印 teacher vs student 的 flow 强度
    #     """
    #     import os, numpy as np, nibabel as nib
    #     os.makedirs(out_dir, exist_ok=True)

    #     # ---- 1) 只看 batch 第一个样本 ----
    #     ref_vol  = ref_vol[:1].float().contiguous()    # (1,D,H,W)
    #     real_vid = real_vid[:1].float().contiguous()   # (1,D,T,H,W)

    #     B, D, T, H, W = real_vid.shape
    #     device = next(self.parameters()).device
    #     ref_vol  = ref_vol.to(device)
    #     real_vid = real_vid.to(device)

    #     # ---- 2) ECG -> cond 向量 (1, cond_dim) ----
    #     ekg_dev  = next(self.encode_ekg.parameters()).device
    #     cond_ecg = ref_text[:1].to(ekg_dev, dtype=torch.float32, non_blocking=True)
    #     cond     = self.encode_ekg(cond_ecg).to(device, dtype=ref_vol.dtype)

    #     # ---- 3) Teacher flow 打一遍，拿到 x_target_teacher 等，和 forward() 一致 ----
    #     # ref_vol:       (1,D,H,W)          作为参考帧
    #     # real_vid:      (1,D,T,H,W)        全序列
    #     x_target_teacher, moved_seq_teacher = build_flow_sequence_targets(
    #         self.pairwise_flow_net,
    #         ref_vol,
    #         real_vid
    #     )
    #     # x_target_teacher:   (1, 4*Df, T, Hf, Wf)
    #     # moved_seq_teacher:  (1, 1, T, D, H, W)  teacher直接warp出来的全分辨率序列

    #     _, chan_teacher, T_teacher, Hf, Wf = x_target_teacher.shape
    #     assert T_teacher == T, "teacher T != real_vid T, weird"
    #     assert chan_teacher % 4 == 0
    #     Df = chan_teacher // 4

    #     # teacher flow 大小统计（低分辨率）
    #     flow_teacher_lr, _ = self._unpack_flow_conf(x_target_teacher, Df)  # (1,T,3,Df,Hf,Wf)
    #     flow_teacher_mag = flow_teacher_lr.abs().mean().item()
    #     flow_teacher_max = flow_teacher_lr.abs().max().item()

    #     # ---- 4) 参考特征 ref_feat3d -> ref_fea (跟训练时 forward 一样) ----
    #     ref_feat3d = self.ref3d_from_vxm(ref_vol)  # (1, Cref, Dz, Hz, Wz)

    #     # 训练时我们这样做过：
    #     # ref_fea = F.interpolate(ref_feat3d, size=(T, Hf, Wf), mode='trilinear', align_corners=True)
    #     ref_fea = F.interpolate(
    #         ref_feat3d,
    #         size=(T, Hf, Wf),
    #         mode='trilinear',
    #         align_corners=True
    #     )  # (1, Cref, T, Hf, Wf)

    #     # # ---- 5) 让扩散模型 sample flow_pack_pred (student) ----
    #     # flow_pack_pred = self.diffusion.sample(
    #     #     fea        = ref_fea,        # 注意：传的是 ref_fea，而不是 ref_feat3d
    #     #     cond       = cond,
    #     #     cond_scale = cond_scale,
    #     #     batch_size = 32               # 我们只生成这1个样本
    #     # )
    #     # ---- 5) flow matching 推理
    #     flow_pack_pred = self.flowmatch.integrate_ode(cond_spatial=ref_fea, cond_ecg=cond, steps=20)

    #     # flow_pack_pred: (1, 4*Df, T, Hf, Wf)  期望同 shape as x_target_teacher
    #     assert flow_pack_pred.shape[2:] == (T, Hf, Wf), \
    #         f"student pred shape {flow_pack_pred.shape} mismatch vs (T,Hf,Wf)=({T},{Hf},{Wf})"

    #     # ---- 6) 拆 student flow，丢掉 conf ----
    #     C_pred = flow_pack_pred.shape[1]
    #     assert C_pred == 4 * Df, f"student channels {C_pred} != 4*Df={4*Df}"
    #     flow_student_lr, _ = self._unpack_flow_conf(flow_pack_pred, Df)  # (1,T,3,Df,Hf,Wf)

    #     flow_student_mag = flow_student_lr.abs().mean().item()
    #     flow_student_max = flow_student_lr.abs().max().item()

    #     print(f"[preview debug] teacher flow mean|={flow_teacher_mag:.4e}, max|={flow_teacher_max:.4e}")
    #     print(f"[preview debug] student flow mean|={flow_student_mag:.4e}, max|={flow_student_max:.4e}")

    #     # ---- 7) 上采样到 full-res，并warp两种序列 (teacher & student)，都存 ----
    #     transformer = self.pairwise_flow_net.model.transformer   # SpatialTransformer(inshape=(D,H,W))
    #     ref_ch1     = ref_vol.unsqueeze(1)                       # (1,1,D,H,W)

    #     # warp helper
    #     def warp_seq(flow_btcdhw):
    #         """
    #         flow_btcdhw: (1,T,3,Df,Hf,Wf) low-res vox disp
    #         return: (1,D,T,H,W) 序列（full res）
    #         """
    #         # a) resize flow to full-res grid
    #         flow_full = self._up_or_downsample_flow(flow_btcdhw, (D, H, W))   # -> (1,T,3,D,H,W)

    #         moved_list = []
    #         for t in range(T):
    #             flow_t = flow_full[:, t]                    # (1,3,D,H,W)
    #             moved_t = transformer(ref_ch1, flow_t)      # (1,1,D,H,W)
    #             moved_list.append(moved_t)

    #         moved_stack = torch.stack(moved_list, dim=2)    # (1,1,T,D,H,W)
    #         seq = moved_stack[:,0]                          # (1,T,D,H,W)
    #         seq = seq.permute(0,2,1,3,4)                    # (1,D,T,H,W)
    #         return seq

    #     teacher_seq = warp_seq(flow_teacher_lr)             # (1,D,T,H,W)
    #     student_seq = warp_seq(flow_student_lr)             # (1,D,T,H,W)

    #     # ---- 8) GT reshape 成 (H,W,D,T) 以写 nii
    #     gt_seq  = real_vid[0]                               # (D,T,H,W)
    #     gt_nii  = gt_seq.permute(2,3,0,1).detach().cpu().numpy()        # (H,W,D,T)

    #     teacher_nii = teacher_seq[0].permute(2,3,0,1).detach().cpu().numpy() # (H,W,D,T)
    #     student_nii = student_seq[0].permute(2,3,0,1).detach().cpu().numpy() # (H,W,D,T)

    #     affine = np.eye(4, dtype=np.float32)

    #     gt_path      = os.path.join(out_dir, "gt.nii.gz")
    #     teacher_path = os.path.join(out_dir, "teacher_pred.nii.gz")
    #     student_path = os.path.join(out_dir, "student_pred.nii.gz")

    #     nib.save(nib.Nifti1Image(gt_nii,      affine), gt_path)
    #     nib.save(nib.Nifti1Image(teacher_nii, affine), teacher_path)
    #     nib.save(nib.Nifti1Image(student_nii, affine), student_path)

    #     print(f"[preview_and_save_nii] wrote:\n  {gt_path}\n  {teacher_path}\n  {student_path}")

    #     return gt_path, teacher_path, student_path


    @torch.no_grad()
    def preview_and_save_nii(self, ref_vol, real_vid, ref_text, out_dir, cond_scale=1.0, name=None):
        """
        ref_vol:   (B, D, H, W)
        real_vid:  (B, D, T, H, W)
        ref_text:  (B, 12, L)  # 原始 ECG 波形 (按你 dataset 的约定)
        out_dir:   str

        我们会保存:
        gt.nii.gz                -> GT心脏序列 (H,W,D,T)
        teacher_pred.nii.gz      -> teacher warp出来的序列 (H,W,D,T)
        student_pred.nii.gz      -> flow matching生成的序列 (H,W,D,T)
        student_flow.nii.gz      -> student 预测的位移场 (H,W,D,T,3)  full-res
        ecg.pt                   -> 原始ECG张量 (12, L)
        rv_gt_phase.nii.gz       -> GT RV mask (for DTW)
        rv_pred_phase.nii.gz     -> Pred RV mask (for DTW)
        """
        import os, numpy as np, nibabel as nib, torch.nn.functional as F
        os.makedirs(out_dir, exist_ok=True)

        # ---- 1) 只看 batch 的第一个样本 ----
        ref_vol   = ref_vol[:1].float().contiguous()    # (1,D,H,W)
        real_vid  = real_vid[:1].float().contiguous()   # (1,D,T,H,W)
        raw_ecg   = ref_text[:1].detach().cpu().clone() # (1,12,L) 保存用

        B, D, T, H, W = real_vid.shape
        device = next(self.parameters()).device
        ref_vol  = ref_vol.to(device)
        real_vid = real_vid.to(device)

        # ---- 2) ECG -> cond 向量，用到 encode_ekg ----
        ekg_dev  = next(self.encode_ekg.parameters()).device
        cond_ecg = ref_text[:1].to(ekg_dev, dtype=torch.float32, non_blocking=True)      # (1,12,L)
        cond     = self.encode_ekg(cond_ecg).to(device, dtype=ref_vol.dtype)             # (1,E)

        # ---- 3) Teacher flow 作为监督标签，同训练里的 build_flow_sequence_targets ----
        x_target_teacher, moved_seq_teacher = build_flow_sequence_targets(
            self.pairwise_flow_net,
            ref_vol,      # (1,D,H,W)
            real_vid      # (1,D,T,H,W)
        )
        # x_target_teacher:   (1, 4*Df, T, Hf, Wf)
        # moved_seq_teacher:  (1, 1, T, D, H, W)

        _, chan_teacher, T_teacher, Hf, Wf = x_target_teacher.shape
        assert T_teacher == T, "teacher T != real_vid T"
        assert chan_teacher % 4 == 0
        Df = chan_teacher // 4

        # 低分辨率 teacher flow
        flow_teacher_lr, _ = self._unpack_flow_conf(x_target_teacher, Df)  # (1,T,3,Df,Hf,Wf)
        flow_teacher_mag = flow_teacher_lr.abs().mean().item()
        flow_teacher_max = flow_teacher_lr.abs().max().item()

        # ---- 4) 条件特征 ref_feat3d -> ref_fea (跟训练 forward 一样) ----
        ref_feat3d = self.ref3d_from_vxm(ref_vol)  # (1, Cref, Dz, Hz, Wz)

        ref_fea = F.interpolate(
            ref_feat3d,
            size=(T, Hf, Wf),
            mode='trilinear',
            align_corners=True
        )  # (1, Cref, T, Hf, Wf)

        # ---- 5) student 预测 flow-pack （flow matching采样/推理）----
        flow_pack_pred = self.flowmatch.integrate_ode(
            cond_spatial = ref_fea,   # (1,Cref,T,Hf,Wf) 会在内部align
            cond_ecg     = cond,      # (1,E)
            steps        = 20
        )
        # flow_pack_pred: (1, 4*Df, T, Hf, Wf)

        assert flow_pack_pred.shape[2:] == (T, Hf, Wf), \
            f"student pred shape {flow_pack_pred.shape} mismatch vs (T,Hf,Wf)=({T},{Hf},{Wf})"
        C_pred = flow_pack_pred.shape[1]
        assert C_pred == 4 * Df, f"student channels {C_pred} != 4*Df={4*Df}"

        # 学生流 (低分辨率)
        flow_student_lr, _ = self._unpack_flow_conf(flow_pack_pred, Df)  # (1,T,3,Df,Hf,Wf)

        flow_student_mag = flow_student_lr.abs().mean().item()
        flow_student_max = flow_student_lr.abs().max().item()

        print(f"[preview debug] teacher flow mean|={flow_teacher_mag:.4e}, max|={flow_teacher_max:.4e}")
        print(f"[preview debug] student flow mean|={flow_student_mag:.4e}, max|={flow_student_max:.4e}")

        # ---- 6) 定义一个小warp工具：上采样flow -> warp ref_vol，得到动态MRI序列 ----
        transformer = self.pairwise_flow_net.model.transformer   # SpatialTransformer(inshape=(D,H,W))
        ref_ch1     = ref_vol.unsqueeze(1)                       # (1,1,D,H,W)

        def warp_seq_get_video_and_flow(flow_lr_bt3dhw):
            """
            flow_lr_bt3dhw: (1,T,3,Df,Hf,Wf) low-res voxel disp from (ref_vol -> frame_t)
            返回:
            seq_fullres: (1,D,T,H,W)  # warp出来的视频
            flow_full:   (1,T,3,D,H,W) full-res 位移
            """
            # (1,T,3,D,H,W)
            flow_full = self._up_or_downsample_flow(flow_lr_bt3dhw, (D, H, W))

            moved_list = []
            for tt in range(T):
                flow_t = flow_full[:, tt]               # (1,3,D,H,W)
                moved_t = transformer(ref_ch1, flow_t)  # (1,1,D,H,W)
                moved_list.append(moved_t)

            moved_stack = torch.stack(moved_list, dim=2)  # (1,1,T,D,H,W)
            seq = moved_stack[:,0]                        # (1,T,D,H,W)
            seq = seq.permute(0,2,1,3,4)                 # (1,D,T,H,W)

            return seq, flow_full  # (1,D,T,H,W), (1,T,3,D,H,W)

        teacher_seq, teacher_flow_full = warp_seq_get_video_and_flow(flow_teacher_lr)
        student_seq, student_flow_full = warp_seq_get_video_and_flow(flow_student_lr)

        # ---- 7) 重新排轴写 NIfTI ----
        # MRI 序列我们用 (H,W,D,T)
        def to_nii_axes(vol_1d):  # (1,D,T,H,W) -> (H,W,D,T) numpy
            return vol_1d[0].permute(2,3,0,1).detach().cpu().numpy()

        gt_seq  = real_vid                                  # (1,D,T,H,W)
        gt_nii        = to_nii_axes(gt_seq)
        teacher_nii   = to_nii_axes(teacher_seq)
        student_nii   = to_nii_axes(student_seq)

        # flow 要多一维通道, 我们存成 (H,W,D,T,3)
        # 输入 student_flow_full: (1,T,3,D,H,W)
        # 目标:                      (H,W,D,T,3)
        flow_full = student_flow_full[0]                    # (T,3,D,H,W)
        flow_full = flow_full.permute(3,4,2,0,1).contiguous()  # (H,W,D,T,3)
        flow_nii  = flow_full.detach().cpu().numpy()

        affine = np.eye(4, dtype=np.float32)

        gt_path        = os.path.join(out_dir, "gt.nii.gz")
        teacher_path   = os.path.join(out_dir, "teacher_pred.nii.gz")
        student_path   = os.path.join(out_dir, "student_pred.nii.gz")
        flow_path      = os.path.join(out_dir, "student_flow.nii.gz")
        ecg_path       = os.path.join(out_dir, "ecg.pt")
        rv_gt_path     = os.path.join(out_dir, "rv_gt_phase.nii.gz")
        rv_pred_path   = os.path.join(out_dir, "rv_pred_phase.nii.gz")

        nib.save(nib.Nifti1Image(gt_nii,        affine), gt_path)
        nib.save(nib.Nifti1Image(teacher_nii,   affine), teacher_path)
        nib.save(nib.Nifti1Image(student_nii,   affine), student_path)
        nib.save(nib.Nifti1Image(flow_nii,      affine), flow_path)

        # ECG: 保存原始波形 (12,L) 方便之后直接画心电图gif
        torch.save(raw_ecg.squeeze(0), ecg_path)

        if name is not None and self.seg_net is not None:
            try:
                rv_gt_seq = self._nnunet_rv_mask_sequence_from_video(name, real_vid[0], (D, T, H, W), use_grad=False)
                rv_pred_seq = self._nnunet_rv_mask_sequence_from_video(name, student_seq[0].permute(1, 0, 2, 3), (D, T, H, W), use_grad=False)
                if rv_gt_seq is not None and rv_pred_seq is not None:
                    rv_gt_4d = rv_gt_seq.permute(2, 3, 1, 0).contiguous().float().cpu().numpy()
                    rv_pred_4d = rv_pred_seq.permute(2, 3, 1, 0).contiguous().float().cpu().numpy()
                    nib.save(nib.Nifti1Image(rv_gt_4d, affine), rv_gt_path)
                    nib.save(nib.Nifti1Image(rv_pred_4d, affine), rv_pred_path)
            except Exception as e:
                print(f"[preview_and_save_nii] skip RV phase save: {e}")
            try:
                roi_mask, lv_mask = self._compute_lv_roi_mask(name, real_vid[0], (D, T, H, W))
                if roi_mask is not None:
                    roi_3d = roi_mask.permute(1, 2, 0).contiguous().float().cpu().numpy()
                    roi_path = os.path.join(out_dir, "roi_mask.nii.gz")
                    nib.save(nib.Nifti1Image(roi_3d, affine), roi_path)
                if lv_mask is not None:
                    lv_3d = lv_mask.permute(1, 2, 0).contiguous().float().cpu().numpy()
                    lv_path = os.path.join(out_dir, "lv_mask.nii.gz")
                    nib.save(nib.Nifti1Image(lv_3d, affine), lv_path)
            except Exception as e:
                print(f"[preview_and_save_nii] skip ROI/LV save: {e}")

        print(f"[preview_and_save_nii] wrote:\n"
            f"  {gt_path}\n"
            f"  {teacher_path}\n"
            f"  {student_path}\n"
            f"  {flow_path}\n"
            f"  {ecg_path}\n"
            f"  {rv_gt_path}\n"
            f"  {rv_pred_path}")

        return gt_path, teacher_path, student_path, flow_path, ecg_path, rv_gt_path, rv_pred_path        

    # 这个函数是用来测试的        
    @torch.no_grad()
    def preview_teacher_flow_nii(self, ref_vol, x_target, real_vid, out_dir):
        """
        用 teacher 给的 flow (x_target) warp ref_vol 看能不能动。

        ref_vol:  (B, D, H, W)
        x_target: (B, 4*Df, T, Hf, Wf)    # build_flow_sequence_targets 输出的 x_target
        real_vid: (B, D, T, H, W)         # GT 全序列
        out_dir:  保存目录 (pred.nii.gz / gt.nii.gz)
        """
        import os, numpy as np, nibabel as nib
        os.makedirs(out_dir, exist_ok=True)

        # ---- 只拿 batch 里第一个样本，防止太大 ----
        ref_vol  = ref_vol[:1].float().contiguous()     # (1,D,H,W)
        x_target = x_target[:1].float().contiguous()    # (1,4*Df,T,Hf,Wf)
        real_vid = real_vid[:1].float().contiguous()    # (1,D,T,H,W)

        device = next(self.parameters()).device
        ref_vol  = ref_vol.to(device)
        x_target = x_target.to(device)
        real_vid = real_vid.to(device)

        # shapes
        # real_vid: (1, D, T, H, W)
        _, D, T, H, W = real_vid.shape

        # =====================================================
        # 1. 拆 teacher flow 出来
        # =====================================================
        C = x_target.shape[1]          # should be 4 * Df
        assert C % 4 == 0, f"expect 4*Df channels, got {C}"
        Df = C // 4

        # 你的 _unpack_flow_conf: pred -> (flow, conf)
        # flow_btcdhw: (1, T, 3, Df, Hf, Wf)
        flow_btcdhw, _ = self._unpack_flow_conf(x_target, Df)

        # =====================================================
        # 2. 把 flow 上采样到 full-res (D,H,W) 并做尺度修正
        #    返回形状: (1, T, 3, D, H, W)
        # =====================================================
        flow_btcdhw = self._up_or_downsample_flow(flow_btcdhw, (D, H, W))

        # Debug: 看一下 flow 大小是不是合理(不是全 0)
        flow_absmean = flow_btcdhw.abs().mean().item()
        flow_absmax  = flow_btcdhw.abs().max().item()
        print(f"[teacher preview debug] upsampled flow |mean|={flow_absmean:.4e}, "
            f"max={flow_absmax:.4e}, fullres_shape={tuple(flow_btcdhw.shape)}")

        # =====================================================
        # 3. 用 SpatialTransformer 把 ref_vol warp 成每一帧
        # =====================================================
        transformer = self.pairwise_flow_net.model.transformer  # expects (B,1,D,H,W) and (B,3,D,H,W)
        ref_ch1 = ref_vol.unsqueeze(1)                           # (1,1,D,H,W)

        moved_list = []
        for t in range(T):
            flow_t = flow_btcdhw[:, t]          # (1,3,D,H,W) 选第 t 帧的流
            moved_t = transformer(ref_ch1, flow_t)   # (1,1,D,H,W)
            moved_list.append(moved_t)

        # moved_list 里有 T 个 (1,1,D,H,W)
        moved_seq = torch.stack(moved_list, dim=2)  # (1,1,T,D,H,W)

        # 现在我们想把它变成 (1,D,T,H,W) 跟 real_vid 对齐
        moved_seq = moved_seq[:, 0]                 # (1,T,D,H,W)
        moved_seq = moved_seq.permute(0, 2, 1, 3, 4)  # (1,D,T,H,W)

        # GT 也是 (1,D,T,H,W)
        gt_seq = real_vid                            # already (1,D,T,H,W)

        # =====================================================
        # 4. 存成 NIfTI: 我们用 (H,W,D,T) 排布方便 ITK-SNAP 当作 4D 时间序列看
        # =====================================================
        pred_nii = moved_seq[0].permute(2, 3, 0, 1).detach().cpu().numpy()  # (H,W,D,T)
        gt_nii   = gt_seq[0].permute(2, 3, 0, 1).detach().cpu().numpy()     # (H,W,D,T)

        affine = np.eye(4, dtype=np.float32)

        pred_path = os.path.join(out_dir, "teacher_pred.nii.gz")
        gt_path   = os.path.join(out_dir, "gt.nii.gz")

        assert pred_nii.shape == gt_nii.shape, \
            f"shape mismatch pred {pred_nii.shape} vs gt {gt_nii.shape}"

        nib.save(nib.Nifti1Image(pred_nii, affine), pred_path)
        nib.save(nib.Nifti1Image(gt_nii,   affine), gt_path)

        print(f"[Teacher Preview] saved {pred_path}  and  {gt_path}")
        return pred_path



    @torch.no_grad()
    def infer_one(self, mr_video, ecg_signal):
        """
        mr_video: (1, D, T, H, W) float32 cuda  真实GT序列 (只用来拿 ref_vol 以及做 metric 对比)
        ecg_signal: (1, 12, L) float32 cuda      ECG 条件

        returns:
            gt_seq        (1, D, T, H, W)
            teacher_seq   (1, D, T, H, W)
            student_seq   (1, D, T, H, W)
        """
        device = next(self.parameters()).device
        mr_video = mr_video.to(device).float().contiguous()
        ecg_signal = ecg_signal.to(device).float().contiguous()

        B, D, T, H, W = mr_video.shape
        assert B == 1, "infer_one目前只做batch=1方便处理"

        # 参考帧 (第0帧)
        ref_vol = mr_video[:, :, 0]     # (1, D, H, W)

        # ECG -> cond 向量
        ekg_dev = next(self.encode_ekg.parameters()).device
        cond_ecg = ecg_signal.to(ekg_dev, non_blocking=True)
        cond = self.encode_ekg(cond_ecg).to(device, dtype=mr_video.dtype)  # (1,E)

        # teacher flow supervision
        x_target_teacher, _ = build_flow_sequence_targets(
            self.pairwise_flow_net,
            ref_vol,
            mr_video
        )  # (1,4*Df,T,Hf,Wf)

        _, chan_teacher, T_teacher, Hf, Wf = x_target_teacher.shape
        assert T_teacher == T
        assert chan_teacher % 4 == 0
        Df = chan_teacher // 4

        # ref feature
        ref_feat3d = self.ref3d_from_vxm(ref_vol)  # (1,Cref,Dz,Hz,Wz)
        ref_fea = F.interpolate(
            ref_feat3d,
            size=(T, Hf, Wf),
            mode='trilinear',
            align_corners=True
        )  # (1,Cref,T,Hf,Wf)

        # student (flow-matching) 推理: predict flow pack
        flow_pack_student = self.flowmatch.integrate_ode(
            cond_spatial=ref_fea,
            cond_ecg=cond,
            steps=20
        )  # (1,4*Df,T,Hf,Wf)

        # helper to warp low-res flow pack -> full-res MRI sequence
        def flowpack_to_seq(flow_pack):
            # unpack (get flow only, ignore conf)
            flow_btcdhw, _ = self._unpack_flow_conf(flow_pack, Df)  # (1,T,3,Df,Hf,Wf)

            # upsample to fullres (D,H,W)
            flow_full = self._up_or_downsample_flow(flow_btcdhw, (D,H,W))  # (1,T,3,D,H,W)

            transformer = self.pairwise_flow_net.model.transformer
            ref_ch1 = ref_vol.unsqueeze(1)  # (1,1,D,H,W)

            moved_list = []
            for t in range(T):
                f_t = flow_full[:, t]                     # (1,3,D,H,W)
                moved_t = transformer(ref_ch1, f_t)       # (1,1,D,H,W)
                moved_list.append(moved_t)

            moved_stack = torch.stack(moved_list, dim=2)  # (1,1,T,D,H,W)
            seq = moved_stack[:,0]                        # (1,T,D,H,W)
            seq = seq.permute(0,2,1,3,4)                  # (1,D,T,H,W)
            return seq

        teacher_seq = flowpack_to_seq(x_target_teacher)      # (1,D,T,H,W)
        student_seq = flowpack_to_seq(flow_pack_student)     # (1,D,T,H,W)
        gt_seq      = mr_video                               # (1,D,T,H,W)

        return gt_seq, teacher_seq, student_seq







if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "2"
    bs = 5
    img_size = 64
    num_frames = 40
    ref_text = ["play basketball"] * bs
    ref_img = torch.rand((bs, 3, img_size, img_size), dtype=torch.float32)
    real_vid = torch.rand((bs, 3, num_frames, img_size, img_size), dtype=torch.float32)
    model = FlowDiffusion(use_residual_flow=False,
                          sampling_timesteps=10,
                          img_size=16,
                          config_pth="paper_configs/mug128.yaml",
                          pretrained_pth="")
    model.cuda()
    # model.train()
    # model.set_train_input(ref_img=ref_img, real_vid=real_vid, ref_text=ref_text)
    # model.optimize_parameters()
    model.eval()
    model.set_sample_input(sample_img=ref_img, sample_text=ref_text)
    model.sample_one_video(cond_scale=1.0)

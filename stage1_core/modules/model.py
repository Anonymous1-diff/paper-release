"""
Copyright Snap Inc. 2021. This sample code is made available by Snap Inc. for informational purposes only.
No license, whether implied or otherwise, is granted in or to such code (including any rights to copy, modify,
publish, distribute and/or commercialize such code), unless you have entered into a separate agreement for such rights.
Such code is provided as-is, without warranty of any kind, express or implied, including any warranties of merchantability,
title, fitness for a particular purpose, non-infringement, or that such code is free of defects, errors or viruses.
In no event will Snap Inc. be liable for any damages or losses of any kind arising from the sample code or your use thereof.
"""

from torch import nn
import torch
import torch.nn.functional as F
from stage1_core.modules.util import AntiAliasInterpolation2d, make_coordinate_grid
from torchvision import models
import numpy as np
from torch.autograd import grad
import os
os.environ['NEURITE_BACKEND'] = 'pytorch'
os.environ['VXM_BACKEND'] = 'pytorch'
from stage1_core.modules.voxelmorph_adapter import VxmAdapter3D
import scipy.ndimage as ndi
from voxelmorph.torch import losses as vxm_losses

# def tv_l2_flow_3d(flow_bdhw3):
#     """
#     flow: (B, D, H, W, 3)  —— 计算三维 L2 TV (total variation)
#     返回值：标量，表示整体光滑约束
#     """
#     fx = flow_bdhw3[..., 0]  # x 位移分量
#     fy = flow_bdhw3[..., 1]  # y 位移分量
#     fz = flow_bdhw3[..., 2]  # z 位移分量

#     # 在 D,H,W 三个方向计算差分
#     dz_fx = fx[:, 1:, :, :] - fx[:, :-1, :, :]
#     dy_fx = fx[:, :, 1:, :] - fx[:, :, :-1, :]
#     dx_fx = fx[:, :, :, 1:] - fx[:, :, :, :-1]

#     dz_fy = fy[:, 1:, :, :] - fy[:, :-1, :, :]
#     dy_fy = fy[:, :, 1:, :] - fy[:, :, :-1, :]
#     dx_fy = fy[:, :, :, 1:] - fy[:, :, :, :-1]

#     dz_fz = fz[:, 1:, :, :] - fz[:, :-1, :, :]
#     dy_fz = fz[:, :, 1:, :] - fz[:, :, :-1, :]
#     dx_fz = fz[:, :, :, 1:] - fz[:, :, :, :-1]

#     # L2 平方差求平均
#     tv = (
#         dz_fx.pow(2).mean() + dy_fx.pow(2).mean() + dx_fx.pow(2).mean() +
#         dz_fy.pow(2).mean() + dy_fy.pow(2).mean() + dx_fy.pow(2).mean() +
#         dz_fz.pow(2).mean() + dy_fz.pow(2).mean() + dx_fz.pow(2).mean()
#     ) / 3.0  # 平均化可选，不加也行
#     return tv

def tv_charbonnier_3d(flow_bdhw3, eps=1e-6):
    ux, uy, uz = flow_bdhw3[...,0], flow_bdhw3[...,1], flow_bdhw3[...,2]
    def g(v):
        dx = v[:,1:,:,:] - v[:,:-1,:,:]
        dy = v[:,:,1:,:] - v[:,:,:-1,:]
        dz = v[:,:,:,1:] - v[:,:,:,:-1]
        return torch.sqrt(dx*dx + eps).mean() + torch.sqrt(dy*dy + eps).mean() + torch.sqrt(dz*dz + eps).mean()
    return (g(ux)+g(uy)+g(uz))/3.0

def divergence_penalty_3d(flow_bdhw3):
    """
    flow: (B, D, H, W, 3)
    惩罚 ∂fx/∂x + ∂fy/∂y + ∂fz/∂z 的偏离零程度
    """
    fx = flow_bdhw3[..., 0]
    fy = flow_bdhw3[..., 1]
    fz = flow_bdhw3[..., 2]

    dx = fx[:, :, :, 1:] - fx[:, :, :, :-1]
    dy = fy[:, :, 1:, :] - fy[:, :, :-1, :]
    dz = fz[:, 1:, :, :] - fz[:, :-1, :, :]

    # 为对齐尺寸，填充到相同大小
    dx = F.pad(dx, (0,1,0,0,0,0))  # pad W
    dy = F.pad(dy, (0,0,0,1,0,0))  # pad H
    dz = F.pad(dz, (0,0,0,0,0,1))  # pad D

    div = dx + dy + dz
    return (div ** 2).mean()

def pyr_l1(pred, tgt, scales=(1, 0.5, 0.25)):
    w = 1.0
    loss = 0.0
    for s in scales:
        if s != 1:
            pred_s = F.interpolate(pred, scale_factor=(1, s, s), mode='trilinear', align_corners=False)
            tgt_s  = F.interpolate(tgt,  scale_factor=(1, s, s), mode='trilinear', align_corners=False)
        else:
            pred_s, tgt_s = pred, tgt
        loss = loss + w * (pred_s - tgt_s).abs().mean()
        w *= 0.5
    return loss


def ensure_5d(t):
    # 允许传 (B,D,H,W) 或 (B,1,D,H,W)
    if t.dim() == 4:      # (B,D,H,W)
        return t.unsqueeze(1)
    elif t.dim() == 5:    # (B,1,D,H,W)
        return t
    else:
        raise ValueError(f"expect 4D or 5D, got {t.shape}")

def pyr_l1_3d(pred, tgt, scales=(1.0, 0.5, 0.25, 0.125)):
    """
    pred,tgt: (B,1,D,H,W) 或 (B,D,H,W)
    只下采样 H,W；D 不动
    """
    pred_5d = ensure_5d(pred)
    tgt_5d  = ensure_5d(tgt)

    loss = 0.0
    for s in scales:
        if s == 1.0:
            p = pred_5d
            t = tgt_5d
        else:
            p = F.interpolate(pred_5d, scale_factor=(1, s, s),
                              mode='trilinear', align_corners=False,
                              recompute_scale_factor=True)
            t = F.interpolate(tgt_5d,  scale_factor=(1, s, s),
                              mode='trilinear', align_corners=False,
                              recompute_scale_factor=True)
        loss = loss + (p - t).abs().mean()
    return loss / len(scales)


def lncc3d(x, y, win=(5,5,5), eps=1e-5):
    # x,y: (B,1,D,H,W) in [0,1] 或标准化都可；返回: 1 - LNCC (可做loss)
    B, C, D, H, W = x.shape
    kD,kH,kW = win
    pad = (kW//2, kW//2, kH//2, kH//2, kD//2, kD//2)
    filt = torch.ones((1,1,kD,kH,kW), device=x.device, dtype=x.dtype)

    def _conv(z):
        return F.conv3d(F.pad(z, pad, mode='replicate'), filt, stride=1)

    N = kD*kH*kW
    sum_x  = _conv(x);   sum_y  = _conv(y)
    sum_x2 = _conv(x*x); sum_y2 = _conv(y*y)
    sum_xy = _conv(x*y)

    ux  = sum_x / N;  uy  = sum_y / N
    vx  = sum_x2 - N*ux*ux
    vy  = sum_y2 - N*uy*uy
    vxy = sum_xy - N*ux*uy

    lncc = (vxy * vxy) / (vx * vy + eps)
    lncc = lncc.clamp(min=0.0)
    return 1.0 - lncc.mean()   # 作为loss
@torch.no_grad()
def soft_fg_mask(vol_5d, pct=0.6):
    # vol_5d: (B,1,D,H,W) in [0,1]
    B,_,D,H,W = vol_5d.shape
    flat = vol_5d.view(B, -1)
    thr = torch.quantile(flat, q=pct, dim=1, keepdim=True)  # 每个样本自己的阈值
    thr = thr.view(B,1,1,1,1)
    mask = (vol_5d > thr).float()
    # 高斯平滑一下边界（也可以用 3D avgpool 代替）
    mask = F.avg_pool3d(mask, kernel_size=3, stride=1, padding=1)
    return mask.clamp(0,1)
class Vgg19(torch.nn.Module):
    """
    Vgg19 network for perceptual loss.
    """

    def __init__(self, requires_grad=False):
        super(Vgg19, self).__init__()
        vgg_pretrained_features = models.vgg19(pretrained=True).features
        self.slice1 = torch.nn.Sequential()
        self.slice2 = torch.nn.Sequential()
        self.slice3 = torch.nn.Sequential()
        self.slice4 = torch.nn.Sequential()
        self.slice5 = torch.nn.Sequential()
        for x in range(2):
            self.slice1.add_module(str(x), vgg_pretrained_features[x])
        for x in range(2, 7):
            self.slice2.add_module(str(x), vgg_pretrained_features[x])
        for x in range(7, 12):
            self.slice3.add_module(str(x), vgg_pretrained_features[x])
        for x in range(12, 21):
            self.slice4.add_module(str(x), vgg_pretrained_features[x])
        for x in range(21, 30):
            self.slice5.add_module(str(x), vgg_pretrained_features[x])

        self.mean = torch.nn.Parameter(data=torch.Tensor(np.array([0.485, 0.456, 0.406]).reshape((1, 3, 1, 1))),
                                       requires_grad=False)
        self.std = torch.nn.Parameter(data=torch.Tensor(np.array([0.229, 0.224, 0.225]).reshape((1, 3, 1, 1))),
                                      requires_grad=False)

        if not requires_grad:
            for param in self.parameters():
                param.requires_grad = False

    def forward(self, x):
        x = (x - self.mean) / self.std
        h_relu1 = self.slice1(x)
        h_relu2 = self.slice2(h_relu1)
        h_relu3 = self.slice3(h_relu2)
        h_relu4 = self.slice4(h_relu3)
        h_relu5 = self.slice5(h_relu4)
        out = [h_relu1, h_relu2, h_relu3, h_relu4, h_relu5]
        return out


class ImagePyramide(torch.nn.Module):
    """
    Create image pyramide for computing pyramide perceptual loss.
    """

    def __init__(self, scales, num_channels):
        super(ImagePyramide, self).__init__()
        downs = {}
        for scale in scales:
            downs[str(scale).replace('.', '-')] = AntiAliasInterpolation2d(num_channels, scale)
        self.downs = nn.ModuleDict(downs)

    def forward(self, x):
        out_dict = {}
        for scale, down_module in self.downs.items():
            out_dict['prediction_' + str(scale).replace('-', '.')] = down_module(x)
        return out_dict


class Transform:
    """
    Random tps transformation for equivariance constraints.
    """

    def __init__(self, bs, **kwargs):
        noise = torch.normal(mean=0, std=kwargs['sigma_affine'] * torch.ones([bs, 2, 3]))
        self.theta = noise + torch.eye(2, 3).view(1, 2, 3)
        self.bs = bs

        if ('sigma_tps' in kwargs) and ('points_tps' in kwargs):
            self.tps = True
            self.control_points = make_coordinate_grid((kwargs['points_tps'], kwargs['points_tps']),
                                                       type=self.theta.type())
            self.control_points = self.control_points.unsqueeze(0)
            self.control_params = torch.normal(mean=0,
                                               std=kwargs['sigma_tps'] * torch.ones([bs, 1, kwargs['points_tps'] ** 2]))
        else:
            self.tps = False

    def transform_frame(self, frame):
        grid = make_coordinate_grid(frame.shape[2:], type=frame.type()).unsqueeze(0)
        grid = grid.view(1, frame.shape[2] * frame.shape[3], 2)
        grid = self.warp_coordinates(grid).view(self.bs, frame.shape[2], frame.shape[3], 2)
        return F.grid_sample(frame, grid, padding_mode="reflection")

    def warp_coordinates(self, coordinates):
        theta = self.theta.type(coordinates.type())
        theta = theta.unsqueeze(1)
        transformed = torch.matmul(theta[:, :, :, :2], coordinates.unsqueeze(-1)) + theta[:, :, :, 2:]
        transformed = transformed.squeeze(-1)

        if self.tps:
            control_points = self.control_points.type(coordinates.type())
            control_params = self.control_params.type(coordinates.type())
            distances = coordinates.view(coordinates.shape[0], -1, 1, 2) - control_points.view(1, 1, -1, 2)
            distances = torch.abs(distances).sum(-1)

            # TODO this part may have bugs
            result = distances ** 2
            result = result * torch.log(distances + 1e-6)
            result = result * control_params
            result = result.sum(dim=2).view(self.bs, coordinates.shape[1], 1)
            transformed = transformed + result

        return transformed

    def jacobian(self, coordinates):
        new_coordinates = self.warp_coordinates(coordinates)
        grad_x = grad(new_coordinates[..., 0].sum(), coordinates, create_graph=True)
        grad_y = grad(new_coordinates[..., 1].sum(), coordinates, create_graph=True)
        jacobian = torch.cat([grad_x[0].unsqueeze(-2), grad_y[0].unsqueeze(-2)], dim=-2)
        return jacobian


def detach_kp(kp):
    return {key: value.detach() for key, value in kp.items()}




import torch
import torch.nn.functional as F
import nibabel as nib
import json
from pathlib import Path
import torch.nn as nn
import numpy as np


class NII_ReconstructionModel(nn.Module):
    """
    3D registration model with:
    - intensity-based NCC/MSE loss
    - + segmentation-based teacher loss (nnUNet on original-space MR + GT seg)
    """

    def __init__(self,
                 region_predictor,
                 bg_predictor,
                 generator,
                 train_params,
                 seg_net,          # ★ 冻结好的 nnUNet 网络
                 cache_dir,        # ★ transform json 所在目录
                 orig_seg_dir,     # ★ 原始 seg NIfTI 目录
                 pairwise_flow_net=None,
                 mode='reg3d',
                 nnunet_patch_size=None
                 ):
        super().__init__()

        self.region_predictor = region_predictor
        self.bg_predictor = bg_predictor
        self.generator = generator
        self.pairwise_flow_net = pairwise_flow_net
        self.mode = mode
        self.train_params = train_params

        self.scales = train_params['scales']
        self.pyramid = ImagePyramide(self.scales, generator.num_channels)
        if torch.cuda.is_available():
            self.pyramid = self.pyramid.cuda()

        self.loss_weights = train_params.get('loss_weights', {})
        if sum(self.loss_weights.get('perceptual', [0])) != 0:
            self.vgg = Vgg19()
            if torch.cuda.is_available():
                self.vgg = self.vgg.cuda()

        # ====== nnUNet & 路径相关 ======
        self.seg_net = seg_net.eval()
        for p in self.seg_net.parameters():
            p.requires_grad = False

        self.cache_dir = Path(cache_dir)
        self.orig_seg_dir = Path(orig_seg_dir)
        # 这个是UKBB的分割种类
        self.num_classes = 4

        # nnUNet patch size，如果没传就用你之前的安全兜底
        if nnunet_patch_size is None:
            self.nnunet_patch_size = (64, 256, 256)
        else:
            # 确保是 (D, H, W)
            assert len(nnunet_patch_size) == 3
            self.nnunet_patch_size = tuple(int(x) for x in nnunet_patch_size)


    # ------------------------------------------------------------
    # loss weight
    # ------------------------------------------------------------
    def _w(self, key, default=0.0):
        v = self.loss_weights.get(key, default)
        try:
            return float(v)
        except Exception:
            return default

    # ------------------------------------------------------------
    # 单帧逆变换: (Zp,H1,W1) -> (X,Y,Z)
    # ------------------------------------------------------------
    @staticmethod
    def restore_single_frame(pre_frame: torch.Tensor, tfm_json: dict) -> torch.Tensor:
        """
        pre_frame: (Zp, H1, W1)  —— 预处理空间的一帧 (和 dataloader 输出同分辨率，Zp 可能被截断，比如 8)
        tfm_json:  对应 MR_xxx.json 里的 dict

        return: (orig_X, orig_Y, orig_Z) —— 原始 NIfTI 空间的一帧
        """
        # ----- 1) 读几何信息 -----
        orig_X, orig_Y = tfm_json["orig_XY_shape"]   # 比如 [150, 208]
        orig_Z = int(tfm_json["orig_Z"])             # 比如 11

        pre_Z = int(tfm_json["pre_Z"])               # 预处理时的 Z（比如 11）
        z_kept = tfm_json.get("z_kept_indices", list(range(pre_Z)))

        Zp, H1, W1 = pre_frame.shape  # 当前实际的 Zp，可能 < pre_Z（截断）

        # 允许 Zp <= pre_Z，只要不要超过就行
        assert Zp <= pre_Z, f"Zp={Zp} > pre_Z={pre_Z}，和 transform 记录不符"

        # 只用前 Zp 个 z_kept 索引
        z_kept_used = z_kept[:Zp]

        # ----- 2) 先把 XY 插值回 orig_X, orig_Y -----
        ten = pre_frame.unsqueeze(1)  # (Zp,1,H1,W1)
        ten = F.interpolate(
            ten,
            size=(orig_X, orig_Y),
            mode='bilinear',
            align_corners=False
        )  # (Zp,1,orig_X,orig_Y)
        ten = ten.squeeze(1)         # (Zp,orig_X,orig_Y)

        # ----- 3) 把 Z 映射回 orig_Z -----
        # 先创建全 0 的 (orig_Z, orig_X, orig_Y)
        back = torch.zeros(
            (orig_Z, orig_X, orig_Y),
            dtype=ten.dtype,
            device=ten.device
        )  # (orig_Z,orig_X,orig_Y)

        for i, orig_idx in enumerate(z_kept_used):
            orig_idx = int(orig_idx)
            if 0 <= orig_idx < orig_Z:
                back[orig_idx] = ten[i]

        # ----- 4) 转成 (X,Y,Z)：和原始 NIfTI 的 (X,Y,Z,T) 中前三维对应 -----
        vol_out = back.permute(1, 2, 0)  # (orig_X,orig_Y,orig_Z)
        return vol_out
    # ------------------------------------------------------------
    # 多类别 Dice loss（忽略背景 0，平均 LV/RV/Myo）
    # ------------------------------------------------------------
    @staticmethod
    def multiclass_dice_loss(pred_labels: torch.Tensor,
                             gt_labels: torch.Tensor,
                             num_classes: int = 4,
                             eps: float = 1e-5) -> torch.Tensor:
        """
        pred_labels, gt_labels: (D,H,W) = (Z,X,Y) or (X,Y,Z) 不重要，只要同 shape
        类别约定: 0=背景, 1=LV, 2=RV, 3=Myo
        返回: 1 - mean Dice(1,2,3)
        """
        assert pred_labels.shape == gt_labels.shape

        pred_flat = pred_labels.view(-1)
        gt_flat = gt_labels.view(-1)

        dices = []
        for c in range(1, num_classes):  # 忽略 0
            p = (pred_flat == c)
            g = (gt_flat == c)
            inter = (p & g).sum().float()
            denom = p.sum().float() + g.sum().float()
            if denom == 0:
                # 该类在 pred 和 gt 都不存在，略过
                continue
            dices.append((2.0 * inter + eps) / (denom + eps))

        if len(dices) == 0:
            return torch.tensor(0.0, device=pred_labels.device)

        mean_dice = torch.stack(dices).mean()
        return 1.0 - mean_dice
    # ------------------------------------------------------------
    # 多类别 Dice loss（one-hot 版本）
    # pred_onehot, gt_onehot: (B, C, D, H, W)
    # ------------------------------------------------------------
    def dice_loss_onehot(self,
                         pred_onehot: torch.Tensor,
                         gt_onehot: torch.Tensor,
                         eps: float = 1e-6,
                         ignore_background: bool = True) -> torch.Tensor:
        """
        pred_onehot, gt_onehot: (B, C, D, H, W)
        C 维是 one-hot，0 为背景，其它为前景类别
        """
        assert pred_onehot.shape == gt_onehot.shape, \
            f"shape mismatch in dice_loss_onehot: pred={pred_onehot.shape}, gt={gt_onehot.shape}"

        B, C, D, H, W = gt_onehot.shape

        # 展平空间维
        pred_flat = pred_onehot.reshape(B, C, -1)
        gt_flat   = gt_onehot.reshape(B, C, -1)

        inter    = (pred_flat * gt_flat).sum(-1)     # (B, C)
        pred_sum = pred_flat.sum(-1)                 # (B, C)
        gt_sum   = gt_flat.sum(-1)                   # (B, C)

        dice = (2 * inter + eps) / (pred_sum + gt_sum + eps)  # (B, C)

        if ignore_background and C > 1:
            dice = dice[:, 1:]   # 丢掉背景类，只看 1..C-1

        # 返回 1 - mean dice
        return 1.0 - dice.mean()
    # ------------------------------------------------------------
    # 3. forward
    # ------------------------------------------------------------
    def forward(self, x):
        """
        x:
        - x['source'], x['driving']: (B, Z, H, W)  —— 预处理域 3D 帧（Z=truncate_z=8）
        - x['name']: list[str] 或 tuple[str]，元素是 MR_*_*.pt 这样的 cache 文件名
        需要模型里已经有：
        - self.pairwise_flow_net
        - self.seg_net       : 冻结好的 nnUNet（network）
        - self.cache_dir     : Path，存 MR_xxx.json（transform）
        - self.num_classes   : 4
        - self.truncate_z    : 8（或 None）
        - self.nnunet_patch_size: 如 (16,256,256)
        """

        if self.mode != 'reg3d':
            raise NotImplementedError(f"mode={self.mode} 目前只实现 'reg3d'")

        src = x['source']   # (B,Z,H,W)
        drv = x['driving']  # (B,Z,H,W)
        names = x['name']   # list[str] / tuple[str] / str

        # DataLoader 默认把字符串收成 list，这里统一成 list[str]
        if isinstance(names, str):
            names = [names] * src.shape[0]

        B, Z, H, W = src.shape
        device = src.device

        # =====================================================
        # (1) 原有配准分支：Voxelmorph + intensity loss + TV
        # =====================================================
        moved, flow = self.pairwise_flow_net(src, drv)
        # moved: (B,1,Df,Hf,Wf) 或 (B,1,Z,H,W)
        # flow : (B,3,Df,Hf,Wf)

        generated = {
            'prediction': moved,
            'deformed':   moved,
            'flow_vox':   flow,
        }
        loss_values = {}

        # -------- intensity loss (NCC / MSE) --------
        w_rec = self._w('reconstruction', 1.0)
        use_ncc = True
        tgt = drv.unsqueeze(1)  # (B,1,Z,H,W)

        if use_ncc:
            photo = vxm_losses.NCC().loss(tgt, moved)   # 已经是 loss = 1 - NCC
        else:
            photo = F.mse_loss(moved, tgt)

        loss_values['reconstruction'] = w_rec * photo

        # -------- flow smoothness (TV) --------
        w_smooth = self._w('tv_flow', 0.01)
        if w_smooth > 0:
            smooth = vxm_losses.Grad(penalty='l2').loss(flow)
            loss_values['tv_flow'] = w_smooth * smooth

        # =======================================================
        # (2) nnUNet teacher segmentation consistency loss
        #    teacher = nnUNet(drv_orig), student = nnUNet(moved_orig)
        #    且 Dice 只在各类别的最大连通域上计算
        # =======================================================
        w_teacher = self._w('seg_teacher', 0.0)
        seg_teacher_losses = []

        if w_teacher > 0 and hasattr(self, 'seg_net') and (self.seg_net is not None):
            # patch_D, patch_H, patch_W = self.nnunet_patch_size  # e.g. (16, 256, 256)
            patch_D, patch_H, patch_W = 16,256,256  # e.g. (16, 256, 256)
            for b in range(B):
                fname = names[b]  # e.g. "MR_1000195_20209_2_0_CINE_SAX_4D_xxx.pt"
                stem = Path(fname).stem   # "MR_1000195_20209_2_0_CINE_SAX_4D_xxx"
                tfm_path = self.cache_dir / f"{stem}.json"
                if not tfm_path.exists():
                    continue

                with open(tfm_path, 'r') as f:
                    tfm_json = json.load(f)

                # ------------- (2.a) 还原 moved[b] & drv[b] 到原始几何 -------------
                # 不要 detach，让梯度能回到 moved / flow 上
                pre_frame_pred = moved[b, 0]   # (Zp,H1,W1)
                pre_frame_drv  = drv[b]        # (Zp,H1,W1)

                # 还原到原始 CMR 几何：(orig_X,orig_Y,orig_Z)
                pred_orig = self.restore_single_frame(pre_frame_pred, tfm_json)
                drv_orig  = self.restore_single_frame(pre_frame_drv,  tfm_json)

                # ------------- (2.b) 构造 3D 体积喂 nnUNet -------------
                # 转成 (1,1,Z,X,Y) 顺序
                pred_zyx = pred_orig.permute(2, 0, 1).unsqueeze(0).unsqueeze(0).contiguous()
                drv_zyx  = drv_orig.permute(2, 0, 1).unsqueeze(0).unsqueeze(0).contiguous()
                # shape: (1,1,Z0,X0,Y0)
                _, _, Z0, X0, Y0 = pred_zyx.shape

                # 统一 padding 到 nnUNet 的 patch 尺寸
                pad_D = max(0, patch_D - Z0)
                pad_H = max(0, patch_H - X0)
                pad_W = max(0, patch_W - Y0)

                pred_padded = F.pad(
                    pred_zyx,
                    (0, pad_W, 0, pad_H, 0, pad_D),
                    mode='constant',
                    value=0.0
                )  # (1,1,Dp,Hp,Wp)
                drv_padded = F.pad(
                    drv_zyx,
                    (0, pad_W, 0, pad_H, 0, pad_D),
                    mode='constant',
                    value=0.0
                )

                # ------------- (2.c) nnUNet 推理：student & teacher -------------
                # student 分支：需要梯度
                logits_pred = self.seg_net(pred_padded)          # (1,C,Dp,Hp,Wp)

                # teacher 分支：不需要梯度，no_grad + detach 减内存
                with torch.no_grad():
                    logits_drv = self.seg_net(drv_padded)        # (1,C,Dp,Hp,Wp)

                # 裁回真实区域
                logits_pred = logits_pred[..., :Z0, :X0, :Y0]    # (1,C,Z0,X0,Y0)
                logits_drv  = logits_drv[...,  :Z0, :X0, :Y0]    # (1,C,Z0,X0,Y0)

                num_classes = self.num_classes  # 4
                prob_pred = torch.softmax(logits_pred, dim=1)    # (1,C,Z0,X0,Y0)

                # teacher logits -> hard label
                teacher_label = torch.argmax(logits_drv, dim=1).squeeze(0)   # (Z0,X0,Y0)
                teacher_np = teacher_label.cpu().numpy().astype(np.int16)

                # ------------- (2.d) 最大连通域过滤（每个类别只留一个） -------------
                clean_np = np.zeros_like(teacher_np, dtype=np.int16)

                for cls_id in (1, 2, 3):   # LV / RV / Myo
                    mask = (teacher_np == cls_id)
                    if not mask.any():
                        continue

                    labels, nlab = ndi.label(mask)
                    if nlab == 0:
                        continue

                    # 每个连通域体素数
                    sizes = ndi.sum(mask, labels, index=range(1, nlab + 1))
                    best_label = 1 + int(np.argmax(sizes))
                    clean_np[labels == best_label] = cls_id

                teacher_clean = torch.from_numpy(clean_np).to(device).long()  # (Z0,X0,Y0)

                # 若一个类别的最大连通域 size 特别小，你可以考虑进一步门控，这里先不加门槛

                # ------------- (2.e) one-hot teacher，和 prob_pred 对齐 -------------
                teacher_oh = F.one_hot(
                    teacher_clean.unsqueeze(0),  # (1,Z0,X0,Y0)
                    num_classes=num_classes
                ).permute(0, 4, 1, 2, 3).float()  # (1,C,Z0,X0,Y0)

                # 用 soft 概率做 Dice，ignore_background=True 只惩罚 1/2/3 类
                seg_loss_b = self.dice_loss_onehot(
                    prob_pred,
                    teacher_oh,
                    ignore_background=True
                )
                seg_teacher_losses.append(seg_loss_b)

            if len(seg_teacher_losses) > 0:
                seg_teacher_loss = torch.stack(seg_teacher_losses).mean()
                loss_values['seg_teacher'] = w_teacher * seg_teacher_loss

        # =======================================================
        return loss_values, generated


# 这个类是纯图像监督的
# class NII_ReconstructionModel(nn.Module):
#     """
#     Merge all updates into single model for better multi-gpu usage
#     """
    
#     def __init__(self, region_predictor, bg_predictor, generator, train_params, 
#                  pairwise_flow_net=None, mode='reg'):  # mode: 'reg' or 'region'
#         super(NII_ReconstructionModel, self).__init__()   # ← 必须先初始化父类！
#         self.region_predictor = region_predictor
#         self.bg_predictor = bg_predictor
#         self.generator = generator
#         self.pairwise_flow_net = pairwise_flow_net
#         self.mode = mode
#         self.train_params = train_params
#         self.scales = train_params['scales']
#         self.pyramid = ImagePyramide(self.scales, generator.num_channels)
#         if torch.cuda.is_available():
#             self.pyramid = self.pyramid.cuda()

#         # self.loss_weights = train_params['loss_weights']
#         self.loss_weights = train_params.get('loss_weights', {})
#         if sum(self.loss_weights['perceptual']) != 0:
#             self.vgg = Vgg19()
#             if torch.cuda.is_available():
#                 self.vgg = self.vgg.cuda()
#     def _w(self, key, default=0.0):
#         v = self.loss_weights.get(key, default)
#         try:
#             # 纯数值或可转字符串 -> float
#             return float(v)
#         except Exception:
#             return default
        

#     def forward(self, x):
#      if self.mode == 'reg3d':
#         # --- Voxelmorph 原范式 ---
#         moved, flow = self.pairwise_flow_net(x['source'], x['driving'])
#         # moved: (B,1,D,H,W), flow: (B,3,D,H,W)

#         generated = {
#             'prediction': moved,   # 就是官方里的 y_moved
#             'deformed':   moved,   # 你原来也这么用，保持一致
#             'flow_vox':   flow,    # 体素位移，给平滑损失
#         }

#         loss_values = {}

#         # photometric：NCC 或 MSE（二选一），用官方定义
#         w_rec = self._w('reconstruction', 1.0)
#         use_ncc = True
#         tgt = x['driving'].unsqueeze(1)   # (B,1,D,H,W)
#         if use_ncc:
#             # 官方 NCC 返回的是“相似度（越大越好）”，所以 photo = 1 - NCC
#             ncc = vxm_losses.NCC().loss(tgt, moved)   # 这是 “loss=1-NCC”
#             photo = ncc
#         else:
#             photo = torch.nn.functional.mse_loss(moved, tgt)
#         loss_values['reconstruction'] = w_rec * photo


#         return loss_values, generated



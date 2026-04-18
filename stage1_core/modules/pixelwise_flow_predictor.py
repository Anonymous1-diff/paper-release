"""
Copyright Snap Inc. 2021. This sample code is made available by Snap Inc. for informational purposes only.
No license, whether implied or otherwise, is granted in or to such code (including any rights to copy, modify,
publish, distribute and/or commercialize such code), unless you have entered into a separate agreement for such rights.
Such code is provided as-is, without warranty of any kind, express or implied, including any warranties of merchantability,
title, fitness for a particular purpose, non-infringement, or that such code is free of defects, errors or viruses.
In no event will Snap Inc. be liable for any damages or losses of any kind arising from the sample code or your use thereof.
"""

from torch import nn
import torch.nn.functional as F
import torch
from stage1_core.modules.util import Hourglass, AntiAliasInterpolation2d, make_coordinate_grid, region2gaussian
from stage1_core.modules.util import to_homogeneous, from_homogeneous

def _center_crop_3d(x, D, H, W):
    """
    把 x (B,C,d,h,w) 在深度/高/宽三个维度做中心裁剪到 (D,H,W)。
    若尺寸已相等，则直接返回 x。
    """
    _, _, d, h, w = x.size()
    if (d, h, w) == (D, H, W):
        return x
    sd = max((d - D) // 2, 0)
    sh = max((h - H) // 2, 0)
    sw = max((w - W) // 2, 0)
    return x[:, :, sd:sd + D, sh:sh + H, sw:sw + W]

class PixelwiseFlowPredictor(nn.Module):
    """
    Module that predicts a pixelwise flow from sparse motion representation given by
    source_region_params and driving_region_params
    """

    def __init__(self, block_expansion, num_blocks, max_features, num_regions, num_channels,
                 estimate_occlusion_map=False, scale_factor=1, region_var=0.01,
                 use_covar_heatmap=False, use_deformed_source=True, revert_axis_swap=False):
        super(PixelwiseFlowPredictor, self).__init__()
        self.hourglass = Hourglass(block_expansion=block_expansion,
                                   in_features=(num_regions + 1) * (num_channels * use_deformed_source + 1),
                                   max_features=max_features, num_blocks=num_blocks)

        self.mask = nn.Conv2d(self.hourglass.out_filters, num_regions + 1, kernel_size=(7, 7), padding=(3, 3))

        if estimate_occlusion_map:
            self.occlusion = nn.Conv2d(self.hourglass.out_filters, 1, kernel_size=(7, 7), padding=(3, 3))
        else:
            self.occlusion = None

        self.num_regions = num_regions
        self.scale_factor = scale_factor
        self.region_var = region_var
        self.use_covar_heatmap = use_covar_heatmap
        self.use_deformed_source = use_deformed_source
        self.revert_axis_swap = revert_axis_swap

        if self.scale_factor != 1:
            self.down = AntiAliasInterpolation2d(num_channels, self.scale_factor)

    def create_heatmap_representations(self, source_image, driving_region_params, source_region_params):
        """
        Eq 6. in the paper H_k(z)
        """
        spatial_size = source_image.shape[2:]
        covar = self.region_var if not self.use_covar_heatmap else driving_region_params['covar']
        gaussian_driving = region2gaussian(driving_region_params['shift'], covar=covar, spatial_size=spatial_size)
        covar = self.region_var if not self.use_covar_heatmap else source_region_params['covar']
        gaussian_source = region2gaussian(source_region_params['shift'], covar=covar, spatial_size=spatial_size)

        heatmap = gaussian_driving - gaussian_source

        # adding background feature
        zeros = torch.zeros(heatmap.shape[0], 1, spatial_size[0], spatial_size[1])
        heatmap = torch.cat([zeros.type(heatmap.type()), heatmap], dim=1)
        heatmap = heatmap.unsqueeze(2)
        return heatmap

    def create_sparse_motions(self, source_image, driving_region_params, source_region_params, bg_params=None):
        bs, _, h, w = source_image.shape
        identity_grid = make_coordinate_grid((h, w), type=source_region_params['shift'].type())
        identity_grid = identity_grid.view(1, 1, h, w, 2)
        coordinate_grid = identity_grid - driving_region_params['shift'].view(bs, self.num_regions, 1, 1, 2)
        if 'affine' in driving_region_params:
            affine = torch.matmul(source_region_params['affine'], torch.inverse(driving_region_params['affine']))
            if self.revert_axis_swap:
                affine = affine * torch.sign(affine[:, :, 0:1, 0:1])
            affine = affine.unsqueeze(-3).unsqueeze(-3)
            affine = affine.repeat(1, 1, h, w, 1, 1)
            coordinate_grid = torch.matmul(affine, coordinate_grid.unsqueeze(-1))
            coordinate_grid = coordinate_grid.squeeze(-1)

        driving_to_source = coordinate_grid + source_region_params['shift'].view(bs, self.num_regions, 1, 1, 2)

        # adding background feature
        if bg_params is None:
            bg_grid = identity_grid.repeat(bs, 1, 1, 1, 1)
        else:
            bg_grid = identity_grid.repeat(bs, 1, 1, 1, 1)
            bg_grid = to_homogeneous(bg_grid)
            bg_grid = torch.matmul(bg_params.view(bs, 1, 1, 1, 3, 3), bg_grid.unsqueeze(-1)).squeeze(-1)
            bg_grid = from_homogeneous(bg_grid)

        sparse_motions = torch.cat([bg_grid, driving_to_source], dim=1)

        return sparse_motions

    def create_deformed_source_image(self, source_image, sparse_motions):
        bs, _, h, w = source_image.shape
        source_repeat = source_image.unsqueeze(1).unsqueeze(1).repeat(1, self.num_regions + 1, 1, 1, 1, 1)
        source_repeat = source_repeat.view(bs * (self.num_regions + 1), -1, h, w)
        sparse_motions = sparse_motions.view((bs * (self.num_regions + 1), h, w, -1))
        sparse_deformed = F.grid_sample(source_repeat, sparse_motions)
        sparse_deformed = sparse_deformed.view((bs, self.num_regions + 1, -1, h, w))
        return sparse_deformed

    def forward(self, source_image, driving_region_params, source_region_params, bg_params=None):
        if self.scale_factor != 1:
            source_image = self.down(source_image)

        bs, _, h, w = source_image.shape

        out_dict = dict()
        heatmap_representation = self.create_heatmap_representations(source_image, driving_region_params,
                                                                     source_region_params)
        sparse_motion = self.create_sparse_motions(source_image, driving_region_params,
                                                   source_region_params, bg_params=bg_params)
        deformed_source = self.create_deformed_source_image(source_image, sparse_motion)
        if self.use_deformed_source:
            predictor_input = torch.cat([heatmap_representation, deformed_source], dim=2)
        else:
            predictor_input = heatmap_representation
        predictor_input = predictor_input.view(bs, -1, h, w)

        prediction = self.hourglass(predictor_input)

        mask = self.mask(prediction)
        mask = F.softmax(mask, dim=1)
        mask = mask.unsqueeze(2)
        sparse_motion = sparse_motion.permute(0, 1, 4, 2, 3)
        deformation = (sparse_motion * mask).sum(dim=1)
        deformation = deformation.permute(0, 2, 3, 1)

        out_dict['optical_flow'] = deformation

        if self.occlusion:
            occlusion_map = torch.sigmoid(self.occlusion(prediction))
            out_dict['occlusion_map'] = occlusion_map

        return out_dict

def make_identity_grid(B, H, W, device, dtype=torch.float32, align_corners=False):
    """
    生成 F.grid_sample 需要的 [-1,1] 归一化坐标网格 (B,H,W,2)，xy 顺序。
    align_corners 与 grid_sample 的设置保持一致。
    """
    if align_corners:
        xs = torch.linspace(-1, 1, W, device=device, dtype=dtype)
        ys = torch.linspace(-1, 1, H, device=device, dtype=dtype)
    else:
        # 与 align_corners=False 对齐的采样中心（同 torch.linspace(-1+1/W, 1-1/W, W) 直观理解）
        xs = torch.linspace(-1 + 1/W, 1 - 1/W, W, device=device, dtype=dtype)
        ys = torch.linspace(-1 + 1/H, 1 - 1/H, H, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing='ij')   # (H,W)
    grid = torch.stack([xx, yy], dim=-1)            # (H,W,2)
    grid = grid.unsqueeze(0).expand(B, -1, -1, -1)  # (B,H,W,2)
    return grid

class ConvBlock(nn.Module):
    def __init__(self, c_in, c_out, k=3, s=1, p=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(c_in, c_out, k, s, p),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, k, 1, p),
            nn.ReLU(inplace=True),
        )
        # Kaiming 初始化更稳
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.conv(x)



# 专门算MR 光流

class PairwiseFlowNet(nn.Module):
    """
    输入:  source, driving 形状 (B, C=Z, H, W)  —— 把 Z 当多通道
    输出:  grid 形状 (B, H, W, 2)，可直接给 F.grid_sample 使用（完整采样网格，非“位移”）
    训练建议：L1/Charbonnier/SSIM(predicted=warp(source, grid), target=driving) + TV(flow/disp) 等。
    """
    def __init__(self, in_channels, base=64, max_disp_ratio=0.25, align_corners=False):
        """
        max_disp_ratio: 初始允许的最大位移占图宽/高的比例（例如 0.25 即 1/4 画幅）
        align_corners: 需与你的 grid_sample 设置一致
        """
        super().__init__()
        ch = base
        self.align_corners = align_corners

        # Encoder
        self.enc1 = ConvBlock(in_channels*2, ch, k=3, s=1, p=1)     # (B, ch, H, W)
        self.enc2 = ConvBlock(ch, ch*2, k=3, s=2, p=1)              # (B, 2ch, H/2, W/2)
        self.enc3 = ConvBlock(ch*2, ch*4, k=3, s=2, p=1)            # (B, 4ch, H/4, W/4)

        # Bottleneck
        self.mid  = ConvBlock(ch*4, ch*4, k=3, s=1, p=1)

        # Decoder + skip
        self.up3  = nn.ConvTranspose2d(ch*4, ch*2, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(ch*2 + ch*2, ch*2, k=3, s=1, p=1)

        self.up2  = nn.ConvTranspose2d(ch*2, ch, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(ch + ch, ch, k=3, s=1, p=1)

        # Head：输出“归一化位移” disp_norm（-1~1），然后与 identity 相加形成完整 grid
        self.head = nn.Sequential(
            nn.Conv2d(ch, 2, kernel_size=3, stride=1, padding=1),
            nn.Tanh(),   # 输出范围 [-1, 1]
        )
        nn.init.zeros_(self.head[0].weight)  # 从零流开始 → 初期稳定
        if self.head[0].bias is not None:
            nn.init.zeros_(self.head[0].bias)

        # 可学习的位移缩放（xy 分量各一个标量系数）
        # 初始 = max_disp_ratio，网络可自动调大/调小
        self.disp_scale = nn.Parameter(torch.tensor([max_disp_ratio, max_disp_ratio], dtype=torch.float32))

    def forward(self, src, drv):
        """
        返回完整采样网格 (B,H,W,2)，xy 顺序，范围约 [-1,1]（identity+残差，已 clamp）
        """
        B, C, H, W = src.shape
        x = torch.cat([src, drv], dim=1)  # (B, 2C, H, W)

        # Encoder
        d1 = self.enc1(x)            # (B, ch, H, W)
        d2 = self.enc2(d1)           # (B, 2ch, H/2, W/2)
        d3 = self.enc3(d2)           # (B, 4ch, H/4, W/4)

        # Bottleneck
        m  = self.mid(d3)            # (B, 4ch, H/4, W/4)

        # Decoder + skip
        u3 = self.up3(m)             # (B, 2ch, H/2, W/2)
        c3 = torch.cat([u3, d2], dim=1)
        f3 = self.dec3(c3)           # (B, 2ch, H/2, W/2)

        u2 = self.up2(f3)            # (B, ch, H, W)
        c2 = torch.cat([u2, d1], dim=1)
        f2 = self.dec2(c2)           # (B, ch, H, W)

        # 归一化“位移” (-1~1)，再按 learnable scale 缩放
        disp_norm = self.head(f2)    # (B, 2, H, W) ；[-1,1]
        # 广播到 (B,2,H,W)
        scale = self.disp_scale.view(1, 2, 1, 1)          # (1,2,1,1)
        disp = (disp_norm * scale)                        # (B,2,H,W)

        # 拼成 grid = identity + disp，并 clamp 到 [-1,1]
        grid = make_identity_grid(B, H, W, device=src.device, dtype=src.dtype,
                                  align_corners=self.align_corners)   # (B,H,W,2)
        disp_xy = disp.permute(0, 2, 3, 1)                              # (B,H,W,2)
        grid = (grid + disp_xy).clamp(-1, 1)

        return grid



class FlowWrapper(nn.Module):
    """
    把任意 pairwise flow / registration 网络的输出统一成 (B,H,W,2) 且在 [-1,1]
    """
    def __init__(self, net, expects_pixflow=True):
        super().__init__()
        self.net = net
        self.expects_pixflow = expects_pixflow  # True: 输出像素位移；False: 已是[-1,1]网格

    def forward(self, src, drv):
        """
        src, drv: (B, C, H, W)
        return: flow_grid (B, H, W, 2) in [-1, 1]
        """
        flow = self.net(src, drv)  # 例如返回 (B,2,H,W) 或 (B,H,W,2)
        if flow.dim() == 4 and flow.shape[1] == 2:   # (B,2,H,W) -> (B,H,W,2)
            flow = flow.permute(0, 2, 3, 1)

        if self.expects_pixflow:
            B, H, W, _ = flow.shape
            # 像素位移 -> 归一化位移（注意 x 除以 W-1，y 除以 H-1）
            flow_norm = torch.empty_like(flow)
            flow_norm[..., 0] = flow[..., 0] / max(W - 1, 1)
            flow_norm[..., 1] = flow[..., 1] / max(H - 1, 1)
            # 转成 grid：grid = identity + norm_flow
            xs = torch.linspace(-1, 1, W, device=flow.device)
            ys = torch.linspace(-1, 1, H, device=flow.device)
            yy, xx = torch.meshgrid(ys, xs, indexing='ij')  # (H,W)
            grid = torch.stack([xx, yy], dim=-1).unsqueeze(0).expand(B, -1, -1, -1)
            flow = grid + flow_norm                             # (B,H,W,2) in [-1,1]
        # 否则：假设 self.net 已经输出 [-1,1] 的 grid
        return flow
    



class PairwiseFlowNet3D(nn.Module):
    """
    输入:  src_5d, drv_5d 形状 (B, 1, D, H, W) 的 3D 体
    输出:  体素位移 (B, D, H, W, 3)，顺序为 (dx, dy, dz)，单位=像素/体素。
          后续用 FlowWrapper3D(expects_pixflow=True) 将其换算为 grid_sample 的标准化坐标。
    设计要点:
      - 仅在 H/W 下采样（stride=(1,2,2)），D 不变，避免跨切片信息混淆。
      - head 零初始化 + tanh*max_disp_vox，初始位移≈0，训练更稳。
    """

    def __init__(self, in_channels: int = 1, base: int = 32,
                 max_disp_vox=(2.0, 2.0, 1.0)):
        """
        max_disp_vox: 三个方向的最大位移（体素单位）。可按你的数据尺度调：
          例如 (dx, dy, dz) = (2, 2, 1) 表示最多 2 个像素的平面位移、1 个切片的纵深位移。
        """
        super().__init__()
        ch = base
        self.max_disp_vox = max_disp_vox

        # Encoder
        self.enc1 = nn.Sequential(
            nn.Conv3d(in_channels * 2, ch, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv3d(ch, ch, 3, padding=1), nn.ReLU(inplace=True)
        )  # (B, ch, D, H, W)

        self.enc2 = nn.Sequential(
            nn.Conv3d(ch, ch * 2, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)), nn.ReLU(inplace=True),
            nn.Conv3d(ch * 2, ch * 2, 3, padding=1), nn.ReLU(inplace=True)
        )  # (B, 2ch, D, H/2, W/2)

        self.enc3 = nn.Sequential(
            nn.Conv3d(ch * 2, ch * 4, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)), nn.ReLU(inplace=True),
            nn.Conv3d(ch * 4, ch * 4, 3, padding=1), nn.ReLU(inplace=True)
        )  # (B, 4ch, D, H/4, W/4)

        # Bottleneck
        self.mid = nn.Sequential(
            nn.Conv3d(ch * 4, ch * 4, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv3d(ch * 4, ch * 4, 3, padding=1), nn.ReLU(inplace=True)
        )

        # Decoder
        self.up3 = nn.ConvTranspose3d(ch * 4, ch * 2, kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.dec3 = nn.Sequential(
            nn.Conv3d(ch * 4, ch * 2, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv3d(ch * 2, ch * 2, 3, padding=1), nn.ReLU(inplace=True)
        )

        self.up2 = nn.ConvTranspose3d(ch * 2, ch, kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.dec2 = nn.Sequential(
            nn.Conv3d(ch * 2, ch, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv3d(ch, ch, 3, padding=1), nn.ReLU(inplace=True)
        )

        # Flow head：输出 (dx, dy, dz) 体素位移
        self.head = nn.Conv3d(ch, 3, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, src_5d, drv_5d):
        x  = torch.cat([src_5d, drv_5d], dim=1)
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        m  = self.mid(e3)

        u3 = self.up3(m)
        e2c = _center_crop_3d(e2, u3.size(2), u3.size(3), u3.size(4))
        d3 = self.dec3(torch.cat([u3, e2c], dim=1))

        u2 = self.up2(d3)
        e1c = _center_crop_3d(e1, u2.size(2), u2.size(3), u2.size(4))
        d2 = self.dec2(torch.cat([u2, e1c], dim=1))

        flow_chwd = self.head(d2)                  # (B,3,D,H,W)

        # ✅ 无原地：tanh 后用广播缩放
        flow_chwd = torch.tanh(flow_chwd)
        scales = torch.tensor(self.max_disp_vox, dtype=flow_chwd.dtype, device=flow_chwd.device)\
                     .view(1, 3, 1, 1, 1)
        flow_chwd = flow_chwd * scales             # (B,3,D,H,W)

        flow_dhw3 = flow_chwd.permute(0, 2, 3, 4, 1).contiguous()  # (B,D,H,W,3)
        return flow_dhw3
    

class FlowWrapper3D(nn.Module):
    """
    把 (B,Z,H,W) 的体图像 → (B,1,D,H,W) 喂给 raw_flow_net，
    并把其输出的位移场(像素/体素)转换为 grid_sample 需要的 [-1,1] 规范化 3D 网格。
    """
    def __init__(self, raw_flow_net, expects_pixflow=True, align_corners=False, clamp_to_unit=False):
        super().__init__()
        self.raw = raw_flow_net
        self.expects_pixflow = expects_pixflow
        self.align_corners = align_corners
        self.clamp_to_unit = clamp_to_unit

    @staticmethod
    def _pix2norm(dx, size, align_corners):
        # 把像素/体素位移 Δ 转 [-1,1] 的尺度
        if align_corners:
            # 对应 grid_sample 的 align_corners=True
            # step = 2/(size-1) → Δ * step
            denom = (size - 1) / 2.0 + 1e-8
        else:
            # 对应 align_corners=False（推荐）
            # step ≈ 2/size → Δ * (2/size)
            denom = size / 2.0 + 1e-8
        return dx / denom

    def forward(self, src_bzhw, drv_bzhw):
        """
        输入:  src_bzhw, drv_bzhw: (B, Z, H, W)  单通道体
        输出:  norm_grid3d: (B, D=Z, H, W, 3)  (x,y,z) normalized to [-1,1]
        """
        assert src_bzhw.dim() == 4 and drv_bzhw.dim() == 4, "expect (B,Z,H,W)"
        B, D, H, W = src_bzhw.shape

        # → (B,1,D,H,W)
        src_5d = src_bzhw.unsqueeze(1).contiguous()
        drv_5d = drv_bzhw.unsqueeze(1).contiguous()

        # raw_flow_net 输出：可以是位移(δx,δy,δz) 或已归一化网格
        out = self.raw(src_5d, drv_5d)  # 你写的 PairwiseFlowNet3D 返回 (B,D,H,W,3) 的位移（假设如此）

        if self.expects_pixflow:
            # 位移(像素/体素) → 归一化
            # out[...,0/1/2] 分别是 x,y,z 方向位移
            dx = self._pix2norm(out[..., 0], W, self.align_corners)
            dy = self._pix2norm(out[..., 1], H, self.align_corners)
            dz = self._pix2norm(out[..., 2], D, self.align_corners)
            flow_norm = torch.stack([dx, dy, dz], dim=-1)  # (B,D,H,W,3)

            # identity grid（与 align_corners 对齐）
            if self.align_corners:
                xs = torch.linspace(-1, 1, W, device=out.device)
                ys = torch.linspace(-1, 1, H, device=out.device)
                zs = torch.linspace(-1, 1, D, device=out.device)
            else:
                # align_corners=False 的 grid 更像采样在 cell 中心，linspace 仍然可用
                xs = torch.linspace(-1 + 1/W, 1 - 1/W, W, device=out.device)
                ys = torch.linspace(-1 + 1/H, 1 - 1/H, H, device=out.device)
                zs = torch.linspace(-1 + 1/D, 1 - 1/D, D, device=out.device)

            zz, yy, xx = torch.meshgrid(zs, ys, xs, indexing='ij')  # (D,H,W)
            id_grid = torch.stack([xx, yy, zz], dim=-1).unsqueeze(0).repeat(B,1,1,1,1)  # (B,D,H,W,3)

            norm_grid = id_grid + flow_norm

            if self.clamp_to_unit:
                norm_grid = norm_grid.clamp(-1, 1)

            return norm_grid, flow_norm
        else:
            # raw 已经给了标准化网格（少见），直接返回
            # return out
            # return norm_grid, flow_norm
            return out, None
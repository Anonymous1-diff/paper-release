"""
Copyright Snap Inc. 2021. This sample code is made available by Snap Inc. for informational purposes only.
No license, whether implied or otherwise, is granted in or to such code (including any rights to copy, modify,
publish, distribute and/or commercialize such code), unless you have entered into a separate agreement for such rights.
Such code is provided as-is, without warranty of any kind, express or implied, including any warranties of merchantability,
title, fitness for a particular purpose, non-infringement, or that such code is free of defects, errors or viruses.
In no event will Snap Inc. be liable for any damages or losses of any kind arising from the sample code or your use thereof.
"""

import torch
from torch import nn
import torch.nn.functional as F
from stage1_core.modules.util import ResBlock2d, SameBlock2d, UpBlock2d, DownBlock2d
from stage1_core.modules.pixelwise_flow_predictor import PixelwiseFlowPredictor, PairwiseFlowNet

class NII_Generator(nn.Module):
    def __init__(self,
                 num_channels, num_regions,
                 block_expansion, max_features,
                 num_down_blocks, num_bottleneck_blocks,
                 pixelwise_flow_predictor_params=None,   # 可选，默认 None
                 skips=False, revert_axis_swap=True,
                 intensity_residual=True,
                 use_internal_flow=False):               # 新增：是否走老的内部flow
        super(NII_Generator, self).__init__()

        self.use_internal_flow = use_internal_flow
        self.num_channels = num_channels
        self.skips = skips
        self.intensity_residual = intensity_residual
        # self.use_intensity_residual_3d = True   # 想先关就改成 False
        self.use_intensity_residual_3d = False   # 先关，和 demo 对齐

        if self.use_intensity_residual_3d:
            # 超轻：1x1x1 conv -> Tanh，只调整亮度/对比，不改结构
            self.intensity_head_3d = nn.Sequential(
                nn.Conv3d(1, 1, kernel_size=1, bias=True),
                nn.Tanh()
            )
            # 小心初始化（输出初期≈0）
            for m in self.intensity_head_3d.modules():
                if isinstance(m, nn.Conv3d):
                    nn.init.zeros_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

        # 仅当明确要求用老路子时才启用内部flow
        if self.use_internal_flow and (pixelwise_flow_predictor_params is not None):
            self.pixelwise_flow_predictor = PixelwiseFlowPredictor(
                num_regions=num_regions, num_channels=num_channels,
                revert_axis_swap=revert_axis_swap,
                **pixelwise_flow_predictor_params
            )
        else:
            self.pixelwise_flow_predictor = None

        self.first = SameBlock2d(num_channels, block_expansion, kernel_size=(7, 7), padding=(3, 3))

        down_blocks = []
        for i in range(num_down_blocks):
            in_features = min(max_features, block_expansion * (2 ** i))
            out_features = min(max_features, block_expansion * (2 ** (i + 1)))
            down_blocks.append(DownBlock2d(in_features, out_features, kernel_size=(3, 3), padding=(1, 1)))
        self.down_blocks = nn.ModuleList(down_blocks)

        up_blocks = []
        for i in range(num_down_blocks):
            in_features = min(max_features, block_expansion * (2 ** (num_down_blocks - i)))
            out_features = min(max_features, block_expansion * (2 ** (num_down_blocks - i - 1)))
            up_blocks.append(UpBlock2d(in_features, out_features, kernel_size=(3, 3), padding=(1, 1)))
        self.up_blocks = nn.ModuleList(up_blocks)

        in_features = min(max_features, block_expansion * (2 ** num_down_blocks))
        self.bottleneck = nn.Sequential(*[ResBlock2d(in_features, kernel_size=(3, 3), padding=(1, 1))
                                          for _ in range(num_bottleneck_blocks)])

        self.final = nn.Conv2d(block_expansion, num_channels, kernel_size=(7, 7), padding=(3, 3))
        self.dec_out_channels = block_expansion  # 解码最后的通道数
        if self.intensity_residual:
            self.intensity_head = nn.Sequential(
                nn.Conv2d(self.dec_out_channels, self.dec_out_channels, 3, 1, 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.dec_out_channels, num_channels, 3, 1, 1)
            )
    # @staticmethod
    # def deform_input(inp, optical_flow):
    #     # inp: (B, C, H, W);  optical_flow: (B, H, W, 2) in [-1,1]
    #     _, h_old, w_old, _ = optical_flow.shape
    #     _, _, h, w = inp.shape
    #     if h_old != h or w_old != w:
    #         flow = optical_flow.permute(0, 3, 1, 2)           # (B,2,H,W)
    #         flow = F.interpolate(flow, size=(h, w), mode='bilinear', align_corners=False)
    #         optical_flow = flow.permute(0, 2, 3, 1)
    #     return F.grid_sample(inp, optical_flow, align_corners=False)

    def apply_optical(self, input_previous=None, input_skip=None, motion_params=None):
        if motion_params is None:
            return input_previous if input_previous is not None else input_skip

        deformation = motion_params.get('optical_flow', None)      # (B,H,W,2)
        occlusion_map = motion_params.get('occlusion_map', None)   # (B,1,h,w) 或 None
        assert deformation is not None, "motion_params 缺少 optical_flow"

        out = self.deform_input(input_skip, deformation)

        if occlusion_map is not None:
            if out.shape[2:] != occlusion_map.shape[2:]:
                occlusion_map = F.interpolate(occlusion_map, size=out.shape[2:], mode='bilinear', align_corners=False)
            out = out * occlusion_map + (input_previous if input_previous is not None else 0) * (1 - occlusion_map)
        return out

    def forward(self,
                source_image,
                optical_flow=None,                    # 新：外部直接给形变场 → 推荐
                occlusion_map=None,                   # 新：可选
                driving_region_params=None,           # 兼容旧接口
                source_region_params=None,
                bg_params=None):
        """
        推荐：只传 (source_image, optical_flow[, occlusion_map])
        兼容：不给 optical_flow，且 self.pixelwise_flow_predictor 不为 None，则按老路子用 region_params 估计 flow。
        """
        out = self.first(source_image)
        skips = [out]
        for blk in self.down_blocks:
            out = blk(out)
            skips.append(out)

        output_dict = {"bottle_neck_feat": out}

        # 决定用哪条路径拿到 flow
        motion_params = None
        if optical_flow is not None:
            # 外部 flow: (B,2,H,W) 或 (B,H,W,2) 都兼容
            if optical_flow.dim() == 4 and optical_flow.shape[1] == 2:
                deformation = optical_flow.permute(0, 2, 3, 1)   # (B,H,W,2)
            else:
                deformation = optical_flow                        # 假设已是 (B,H,W,2)
            motion_params = {"optical_flow": deformation}
            if occlusion_map is not None:
                motion_params["occlusion_map"] = occlusion_map
            output_dict["deformed"] = self.deform_input(source_image, deformation)
            output_dict["optical_flow"] = deformation
        elif self.pixelwise_flow_predictor is not None:
            # 旧路线：内部预测 flow（不推荐 MR 配准用）
            mp = self.pixelwise_flow_predictor(source_image=source_image,
                                               driving_region_params=driving_region_params,
                                               source_region_params=source_region_params,
                                               bg_params=bg_params)
            motion_params = {"optical_flow": mp["optical_flow"]}
            if 'occlusion_map' in mp:
                motion_params['occlusion_map'] = mp['occlusion_map']
            output_dict["deformed"] = self.deform_input(source_image, mp['optical_flow'])
            output_dict["optical_flow"] = mp['optical_flow']
            if 'occlusion_map' in mp:
                output_dict['occlusion_map'] = mp['occlusion_map']
        else:
            # 既没外部flow也没内部预测器 → 不做形变
            output_dict["deformed"] = source_image

        # 主干解码（warp 后）
        out_warped = self.apply_optical(input_previous=None, input_skip=out, motion_params=motion_params)
        out = self.bottleneck(out_warped)

        for i, up in enumerate(self.up_blocks):
            if self.skips:
                out = self.apply_optical(input_skip=skips[-(i + 1)], input_previous=out, motion_params=motion_params)
            out = up(out)
        if self.skips:
            out = self.apply_optical(input_skip=skips[0], input_previous=out, motion_params=motion_params)

        #被调用了两次
        out_logits = self.final(out)

        if self.intensity_residual:
            inten_res = self.intensity_head(out)      # <<< 这里改：用 out（解码末端特征）
            out_logits = out_logits + inten_res

        out = torch.sigmoid(out_logits)

        if self.skips:
            out = self.apply_optical(input_skip=source_image, input_previous=out, motion_params=motion_params)

        output_dict["prediction"] = out
        return output_dict

    # def forward_with_flow(self, source_image, optical_flow, occlusion_map=None):
    #     # 简洁包装：就是 forward 的“外部flow”路径
    #     return self.forward(source_image, optical_flow=optical_flow, occlusion_map=occlusion_map)
    
    # 3D 形变，和 FlowWrapper3D 对齐：align_corners=False
    # ---------------------------------------------------
    def deform_input_3d(self, vol_5d, flow3d):
        """
        vol_5d:   (B, 1, D, H, W), 取值已在 [0,1]
        flow3d:   (B, D, H, W, 3), 为 grid_sample 的标准化坐标网格（x,y,z ∈ [-1,1]）
        return:   (B, 1, D, H, W)
        """
        # 保证内存布局安全
        vol_5d  = vol_5d.contiguous()
        flow3d  = flow3d.contiguous()

        # 注意：align_corners=False 必须与 FlowWrapper3D 中的构造一致
        return F.grid_sample(
            vol_5d, flow3d,
            mode='bilinear',
            padding_mode='border',
            align_corners=False
        )
    
    # 3D 前向：warp + （可选）很小的强度残差，再 clamp 到 [0,1]
    # ---------------------------------------------------
    @torch.cuda.amp.autocast(enabled=False)   # 避免半精度里 tanh/clamp 引起数值怪异
    def forward_with_flow_3d(self, source_volume, optical_flow_3d, occlusion_map=None):
        """
        source_volume:   (B, 1, D, H, W)  —— 已经是单通道体（和你当前调用一致）
        optical_flow_3d: (B, D, H, W, 3)  —— FlowWrapper3D 输出的标准化坐标网格
        """
        out = {}

        # 1) 先做 3D 形变
        deformed = self.deform_input_3d(source_volume, optical_flow_3d)   # (B,1,D,H,W)
        out['deformed'] = deformed

        # 2) （可选）极轻的强度残差，系数很小，稳定训练
        if getattr(self, 'use_intensity_residual_3d', False) and hasattr(self, 'intensity_head_3d'):
            # 预测一个[-1,1]的小残差，控制幅度，例如 0.1
            res = 0.1 * self.intensity_head_3d(deformed)   # (B,1,D,H,W)
            pred = deformed + res
            # MR 数据通常已在 [0,1]，直接 clamp 即可（别再 sigmoid）
            pred = torch.clamp(pred, 0.0, 1.0)
        else:
            pred = deformed  # 关闭残差时，直接用 warp 结果

        out['prediction'] = pred
        # 如果后续要加 3D TV 或 DIV，这里不需要额外修改，都是用 flow 做正则
        return out
    
class Generator(nn.Module):
    """
    Generator that given source image and region parameters try to transform image according to movement trajectories
    induced by region parameters. Generator follows Johnson architecture.
    """

    def __init__(self, num_channels, num_regions, block_expansion, max_features, num_down_blocks,
                 num_bottleneck_blocks, pixelwise_flow_predictor_params=None, skips=False, revert_axis_swap=True):
        super(Generator, self).__init__()

        if pixelwise_flow_predictor_params is not None:
            self.pixelwise_flow_predictor = PixelwiseFlowPredictor(num_regions=num_regions, num_channels=num_channels,
                                                                   revert_axis_swap=revert_axis_swap,
                                                                   **pixelwise_flow_predictor_params)
        else:
            self.pixelwise_flow_predictor = None

        self.first = SameBlock2d(num_channels, block_expansion, kernel_size=(7, 7), padding=(3, 3))

        down_blocks = []
        for i in range(num_down_blocks):
            in_features = min(max_features, block_expansion * (2 ** i))
            out_features = min(max_features, block_expansion * (2 ** (i + 1)))
            down_blocks.append(DownBlock2d(in_features, out_features, kernel_size=(3, 3), padding=(1, 1)))
        self.down_blocks = nn.ModuleList(down_blocks)

        up_blocks = []
        for i in range(num_down_blocks):
            in_features = min(max_features, block_expansion * (2 ** (num_down_blocks - i)))
            out_features = min(max_features, block_expansion * (2 ** (num_down_blocks - i - 1)))
            up_blocks.append(UpBlock2d(in_features, out_features, kernel_size=(3, 3), padding=(1, 1)))
        self.up_blocks = nn.ModuleList(up_blocks)

        self.bottleneck = torch.nn.Sequential()
        in_features = min(max_features, block_expansion * (2 ** num_down_blocks))
        for i in range(num_bottleneck_blocks):
            self.bottleneck.add_module('r' + str(i), ResBlock2d(in_features, kernel_size=(3, 3), padding=(1, 1)))

        self.final = nn.Conv2d(block_expansion, num_channels, kernel_size=(7, 7), padding=(3, 3))
        self.num_channels = num_channels
        self.skips = skips

    @staticmethod
    def deform_input(inp, optical_flow):
        _, h_old, w_old, _ = optical_flow.shape
        _, _, h, w = inp.shape
        if h_old != h or w_old != w:
            optical_flow = optical_flow.permute(0, 3, 1, 2)
            optical_flow = F.interpolate(optical_flow, size=(h, w), mode='bilinear')
            optical_flow = optical_flow.permute(0, 2, 3, 1)
        return F.grid_sample(inp, optical_flow, mode='bilinear',
                     padding_mode='border', align_corners=False)
        # return F.grid_sample(inp, optical_flow)

    def apply_optical(self, input_previous=None, input_skip=None, motion_params=None):
        if motion_params is not None:
            if 'occlusion_map' in motion_params:
                occlusion_map = motion_params['occlusion_map']
            else:
                occlusion_map = None
            deformation = motion_params['optical_flow']
            input_skip = self.deform_input(input_skip, deformation)

            if occlusion_map is not None:
                if input_skip.shape[2] != occlusion_map.shape[2] or input_skip.shape[3] != occlusion_map.shape[3]:
                    occlusion_map = F.interpolate(occlusion_map, size=input_skip.shape[2:], mode='bilinear')
                if input_previous is not None:
                    input_skip = input_skip * occlusion_map + input_previous * (1 - occlusion_map)
                else:
                    input_skip = input_skip * occlusion_map
            out = input_skip
        else:
            out = input_previous if input_previous is not None else input_skip
        return out

    def forward(self, source_image, driving_region_params, source_region_params, bg_params=None):
        out = self.first(source_image)
        skips = [out]
        for i in range(len(self.down_blocks)):
            out = self.down_blocks[i](out)
            skips.append(out)

        output_dict = {}
        output_dict["bottle_neck_feat"] = out
        if self.pixelwise_flow_predictor is not None:
            motion_params = self.pixelwise_flow_predictor(source_image=source_image,
                                                          driving_region_params=driving_region_params,
                                                          source_region_params=source_region_params,
                                                          bg_params=bg_params)
            output_dict["deformed"] = self.deform_input(source_image, motion_params['optical_flow'])
            output_dict["optical_flow"] = motion_params['optical_flow']
            if 'occlusion_map' in motion_params:
                output_dict['occlusion_map'] = motion_params['occlusion_map']
        else:
            motion_params = None

        out = self.apply_optical(input_previous=None, input_skip=out, motion_params=motion_params)

        out = self.bottleneck(out)
        for i in range(len(self.up_blocks)):
            if self.skips:
                out = self.apply_optical(input_skip=skips[-(i + 1)], input_previous=out, motion_params=motion_params)
            out = self.up_blocks[i](out)
        if self.skips:
            out = self.apply_optical(input_skip=skips[0], input_previous=out, motion_params=motion_params)
        out = self.final(out)
        out = torch.sigmoid(out)

        if self.skips:
            out = self.apply_optical(input_skip=source_image, input_previous=out, motion_params=motion_params)

        output_dict["prediction"] = out

        return output_dict

    def compute_fea(self, source_image):
        out = self.first(source_image)
        for i in range(len(self.down_blocks)):
            out = self.down_blocks[i](out)
        return out

    def forward_with_flow(self, source_image, optical_flow, occlusion_map):
        out = self.first(source_image)
        skips = [out]
        for i in range(len(self.down_blocks)):
            out = self.down_blocks[i](out)
            skips.append(out)

        output_dict = {}
        motion_params = {}
        motion_params["optical_flow"] = optical_flow
        motion_params["occlusion_map"] = occlusion_map
        output_dict["deformed"] = self.deform_input(source_image, motion_params['optical_flow'])

        out = self.apply_optical(input_previous=None, input_skip=out, motion_params=motion_params)

        out = self.bottleneck(out)
        for i in range(len(self.up_blocks)):
            if self.skips:
                out = self.apply_optical(input_skip=skips[-(i + 1)], input_previous=out, motion_params=motion_params)
            out = self.up_blocks[i](out)
        if self.skips:
            out = self.apply_optical(input_skip=skips[0], input_previous=out, motion_params=motion_params)
        out = self.final(out)
        out = torch.sigmoid(out)

        if self.skips:
            out = self.apply_optical(input_skip=source_image, input_previous=out, motion_params=motion_params)

        output_dict["prediction"] = out

        return output_dict

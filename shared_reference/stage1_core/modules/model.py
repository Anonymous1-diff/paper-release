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


class ReconstructionModel(torch.nn.Module):
    """
    Merge all updates into single model for better multi-gpu usage
    """

    def __init__(self, region_predictor, bg_predictor, generator, train_params):
        super(ReconstructionModel, self).__init__()
        self.region_predictor = region_predictor
        self.bg_predictor = bg_predictor
        self.generator = generator
        self.train_params = train_params
        self.scales = train_params['scales']
        self.pyramid = ImagePyramide(self.scales, generator.num_channels)
        if torch.cuda.is_available():
            self.pyramid = self.pyramid.cuda()

        self.loss_weights = train_params['loss_weights']

        # Additional structural losses for hard-motion regions (default disabled).
        self.motion_roi_weight = float(train_params.get('motion_roi_weight', 0.0))
        self.motion_roi_topk = float(train_params.get('motion_roi_topk', 0.2))
        self.motion_roi_dilate = int(train_params.get('motion_roi_dilate', 3))

        self.edge_loss_weight = float(train_params.get('edge_loss_weight', 0.0))
        self.edge_use_motion_mask = bool(train_params.get('edge_use_motion_mask', True))

        # Face-specific local supervision copied in spirit from portrait-animation
        # papers: keep the training target focused on the decisive mouth / eye regions.
        self.face_roi_l1_weight = float(train_params.get('face_roi_l1_weight', 0.0))
        self.mouth_roi_l1_weight = float(train_params.get('mouth_roi_l1_weight', 0.0))
        self.eye_roi_l1_weight = float(train_params.get('eye_roi_l1_weight', 0.0))
        self.mouth_roi_edge_weight = float(train_params.get('mouth_roi_edge_weight', 0.0))
        self.eye_roi_edge_weight = float(train_params.get('eye_roi_edge_weight', 0.0))
        self.mouth_roi_perceptual_weight = float(train_params.get('mouth_roi_perceptual_weight', 0.0))
        self.eye_roi_perceptual_weight = float(train_params.get('eye_roi_perceptual_weight', 0.0))

        self.occ_limb_keep_weight = float(train_params.get('occ_limb_keep_weight', 0.0))
        self.occ_limb_min = float(train_params.get('occ_limb_min', 0.35))
        self.occ_sparse_weight = float(train_params.get('occ_sparse_weight', 0.0))

        if sum(self.loss_weights['perceptual']) != 0:
            self.vgg = Vgg19()
            if torch.cuda.is_available():
                self.vgg = self.vgg.cuda()

    @staticmethod
    def _masked_mean(value, mask):
        if mask is None:
            return value.mean()
        if mask.shape[-2:] != value.shape[-2:]:
            mask = F.interpolate(mask, size=value.shape[-2:], mode='nearest')
        mask = mask.expand_as(value)
        return (value * mask).sum() / (mask.sum() + 1e-6)

    def _motion_mask(self, source, driving, out_hw=None):
        motion = torch.abs(driving - source).mean(dim=1, keepdim=True)
        b, _, h, w = motion.shape
        topk = min(max(self.motion_roi_topk, 0.0), 1.0)

        if topk > 0.0 and topk < 1.0:
            flat = motion.view(b, -1)
            k = max(1, int(flat.shape[1] * topk))
            topk_vals = torch.topk(flat, k, dim=1, largest=True, sorted=False).values
            thr = topk_vals.min(dim=1, keepdim=True).values.view(b, 1, 1, 1)
            mask = (motion >= thr).float()
        else:
            mask = torch.ones_like(motion)

        if self.motion_roi_dilate > 1:
            kernel = self.motion_roi_dilate
            if kernel % 2 == 0:
                kernel += 1
            mask = F.max_pool2d(mask, kernel_size=kernel, stride=1, padding=kernel // 2)

        if out_hw is not None and (h, w) != out_hw:
            mask = F.interpolate(mask, size=out_hw, mode='nearest')
        return mask

    @staticmethod
    def _edge_map(x):
        gray = x.mean(dim=1, keepdim=True)
        sobel_x = torch.tensor([[1.0, 0.0, -1.0],
                                [2.0, 0.0, -2.0],
                                [1.0, 0.0, -1.0]], dtype=gray.dtype, device=gray.device).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[1.0, 2.0, 1.0],
                                [0.0, 0.0, 0.0],
                                [-1.0, -2.0, -1.0]], dtype=gray.dtype, device=gray.device).view(1, 1, 3, 3)
        gx = F.conv2d(gray, sobel_x, padding=1)
        gy = F.conv2d(gray, sobel_y, padding=1)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)

    @staticmethod
    def _box_mask(x, y0, y1, x0, x1):
        b, _, h, w = x.shape
        mask = torch.zeros((b, 1, h, w), dtype=x.dtype, device=x.device)
        ys = max(0, min(h - 1, int(round(y0 * h))))
        ye = max(ys + 1, min(h, int(round(y1 * h))))
        xs = max(0, min(w - 1, int(round(x0 * w))))
        xe = max(xs + 1, min(w, int(round(x1 * w))))
        mask[:, :, ys:ye, xs:xe] = 1.0
        return mask

    def _face_local_masks(self, x):
        face = self._box_mask(x, 0.12, 0.94, 0.10, 0.90)
        mouth = self._box_mask(x, 0.58, 0.88, 0.24, 0.76)
        eye_left = self._box_mask(x, 0.18, 0.44, 0.16, 0.44)
        eye_right = self._box_mask(x, 0.18, 0.44, 0.56, 0.84)
        eye = torch.clamp(eye_left + eye_right, 0.0, 1.0)
        return {"face": face, "mouth": mouth, "eye": eye}

    def forward(self, x):
        source_region_params = self.region_predictor(x['source'])
        driving_region_params = self.region_predictor(x['driving'])

        bg_params = self.bg_predictor(x['source'], x['driving'])
        generated = self.generator(x['source'], source_region_params=source_region_params,
                                   driving_region_params=driving_region_params, bg_params=bg_params)
        generated.update({'source_region_params': source_region_params, 'driving_region_params': driving_region_params})

        loss_values = {}

        pyramide_real = self.pyramid(x['driving'])
        pyramide_generated = self.pyramid(generated['prediction'])

        if sum(self.loss_weights['perceptual']) != 0:
            value_total = 0
            for scale in self.scales:
                x_vgg = self.vgg(pyramide_generated['prediction_' + str(scale)])
                y_vgg = self.vgg(pyramide_real['prediction_' + str(scale)])

                for i, weight in enumerate(self.loss_weights['perceptual']):
                    value = torch.abs(x_vgg[i] - y_vgg[i].detach()).mean()
                    value_total += self.loss_weights['perceptual'][i] * value
            loss_values['perceptual'] = value_total

        motion_mask = None
        if (self.motion_roi_weight > 0.0) or self.edge_use_motion_mask or (self.occ_limb_keep_weight > 0.0):
            motion_mask = self._motion_mask(x['source'], x['driving'])

        local_masks = None
        if (
            self.face_roi_l1_weight > 0.0
            or self.mouth_roi_l1_weight > 0.0
            or self.eye_roi_l1_weight > 0.0
            or self.mouth_roi_edge_weight > 0.0
            or self.eye_roi_edge_weight > 0.0
            or self.mouth_roi_perceptual_weight > 0.0
            or self.eye_roi_perceptual_weight > 0.0
        ):
            local_masks = self._face_local_masks(x['driving'])

        if self.motion_roi_weight > 0.0:
            motion_l1 = torch.abs(generated['prediction'] - x['driving'])
            loss_values['motion_roi_l1'] = self.motion_roi_weight * self._masked_mean(motion_l1, motion_mask)

        if local_masks is not None:
            recon_l1 = torch.abs(generated['prediction'] - x['driving'])
            if self.face_roi_l1_weight > 0.0:
                loss_values['face_roi_l1'] = self.face_roi_l1_weight * self._masked_mean(recon_l1, local_masks['face'])
            if self.mouth_roi_l1_weight > 0.0:
                loss_values['mouth_roi_l1'] = self.mouth_roi_l1_weight * self._masked_mean(recon_l1, local_masks['mouth'])
            if self.eye_roi_l1_weight > 0.0:
                loss_values['eye_roi_l1'] = self.eye_roi_l1_weight * self._masked_mean(recon_l1, local_masks['eye'])

        if self.edge_loss_weight > 0.0:
            pred_edge = self._edge_map(generated['prediction'])
            gt_edge = self._edge_map(x['driving'])
            edge_l1 = torch.abs(pred_edge - gt_edge)
            edge_mask = motion_mask if self.edge_use_motion_mask else None
            loss_values['edge'] = self.edge_loss_weight * self._masked_mean(edge_l1, edge_mask)

        if local_masks is not None and (self.mouth_roi_edge_weight > 0.0 or self.eye_roi_edge_weight > 0.0):
            pred_edge = self._edge_map(generated['prediction'])
            gt_edge = self._edge_map(x['driving'])
            edge_l1 = torch.abs(pred_edge - gt_edge)
            if self.mouth_roi_edge_weight > 0.0:
                loss_values['mouth_roi_edge'] = self.mouth_roi_edge_weight * self._masked_mean(edge_l1, local_masks['mouth'])
            if self.eye_roi_edge_weight > 0.0:
                loss_values['eye_roi_edge'] = self.eye_roi_edge_weight * self._masked_mean(edge_l1, local_masks['eye'])

        if local_masks is not None and (self.mouth_roi_perceptual_weight > 0.0 or self.eye_roi_perceptual_weight > 0.0):
            pred_vgg = self.vgg(generated['prediction'])
            gt_vgg = self.vgg(x['driving'])
            mouth_total = 0
            eye_total = 0
            for feat_pred, feat_gt in zip(pred_vgg, gt_vgg):
                if self.mouth_roi_perceptual_weight > 0.0:
                    mouth_total += self._masked_mean(torch.abs(feat_pred - feat_gt.detach()), local_masks['mouth'])
                if self.eye_roi_perceptual_weight > 0.0:
                    eye_total += self._masked_mean(torch.abs(feat_pred - feat_gt.detach()), local_masks['eye'])
            if self.mouth_roi_perceptual_weight > 0.0:
                loss_values['mouth_roi_perceptual'] = self.mouth_roi_perceptual_weight * mouth_total
            if self.eye_roi_perceptual_weight > 0.0:
                loss_values['eye_roi_perceptual'] = self.eye_roi_perceptual_weight * eye_total

        if 'occlusion_map' in generated:
            occlusion = generated['occlusion_map']
            if self.occ_sparse_weight > 0.0:
                loss_values['occ_sparse'] = self.occ_sparse_weight * occlusion.mean()
            if self.occ_limb_keep_weight > 0.0:
                occ_motion_mask = self._motion_mask(x['source'], x['driving'], out_hw=occlusion.shape[-2:])
                keep_penalty = F.relu(self.occ_limb_min - occlusion)
                loss_values['occ_limb_keep'] = self.occ_limb_keep_weight * self._masked_mean(keep_penalty, occ_motion_mask)

        if (self.loss_weights['equivariance_shift'] + self.loss_weights['equivariance_affine']) != 0:
            transform = Transform(x['driving'].shape[0], **self.train_params['transform_params'])
            transformed_frame = transform.transform_frame(x['driving'])
            transformed_region_params = self.region_predictor(transformed_frame)

            generated['transformed_frame'] = transformed_frame
            generated['transformed_region_params'] = transformed_region_params

            if self.loss_weights['equivariance_shift'] != 0:
                value = torch.abs(driving_region_params['shift'] -
                                  transform.warp_coordinates(transformed_region_params['shift'])).mean()
                loss_values['equivariance_shift'] = self.loss_weights['equivariance_shift'] * value

            if self.loss_weights['equivariance_affine'] != 0:
                affine_transformed = torch.matmul(transform.jacobian(transformed_region_params['shift']),
                                                  transformed_region_params['affine'])

                normed_driving = torch.inverse(driving_region_params['affine'])
                normed_transformed = affine_transformed
                value = torch.matmul(normed_driving, normed_transformed)
                eye = torch.eye(2).view(1, 1, 2, 2).type(value.type())

                if self.generator.pixelwise_flow_predictor.revert_axis_swap:
                    value = value * torch.sign(value[:, :, 0:1, 0:1])

                value = torch.abs(eye - value).mean()
                loss_values['equivariance_affine'] = self.loss_weights['equivariance_affine'] * value

        return loss_values, generated

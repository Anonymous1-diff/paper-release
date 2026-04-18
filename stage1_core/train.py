# train stage1 reconstruction model
# this code is based on RegionMM (MRAA): https://github.com/snap-research/articulated-animation
import os.path
import torch
from torch.utils.data import DataLoader
# from stage1_core.modules.model import ReconstructionModel
from stage1_core.modules.model import NII_ReconstructionModel
from torch.optim.lr_scheduler import MultiStepLR
from stage1_core.sync_batchnorm import DataParallelWithCallback
from stage1_core.frames_dataset import DatasetRepeater
import timeit
from stage1_core.modules.util import Visualizer
import imageio
import math
import nibabel as nib
import numpy as np
import time, contextlib, torch
from stage1_core.modules.pixelwise_flow_predictor import PairwiseFlowNet, FlowWrapper, PairwiseFlowNet3D, FlowWrapper3D
from stage1_core.modules.voxelmorph_adapter import VxmAdapter3D
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor


import scipy.ndimage as ndi
from pathlib import Path
import json
import torch.nn.functional as F

@contextlib.contextmanager
def cuda_timer(tag: str):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    yield
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) * 1000
    print(f"[TIMER] {tag}: {dt:.2f} ms")


def _tensor_to_hwc(vol_t: torch.Tensor) -> np.ndarray:
    """
    把各种形状的张量规整成 (H, W, C) 的 numpy 数组，C=Z（切片数）。
    允许输入形状： (C,H,W), (1,C,H,W), (B,C,H,W), (B,1,D,H,W), (B,D,H,W), (H,W) 等。
    """
    t = vol_t.detach().float().cpu()
    # 去掉 batch 维（若存在）
    if t.dim() >= 4 and t.shape[0] == 1:
        t = t.squeeze(0)             # (C,H,W) 或 (1,D,H,W) -> (C,H,W) / (D,H,W)
    elif t.dim() >= 5 and t.shape[0] > 1:
        # 已经在外面按 index 取了样本的话一般不会进来；这里兜底继续 squeeze
        t = t[0]

    # 统一成 3 维：(C,H,W)
    if t.dim() == 4 and t.shape[0] == 1:
        t = t.squeeze(0)             # (1,D,H,W) -> (D,H,W)
    if t.dim() == 2:
        t = t.unsqueeze(0)           # (H,W) -> (1,H,W)

    if t.dim() != 3:
        raise ValueError(f"Expected 3D tensor (C,H,W) after squeeze, got shape {tuple(t.shape)}")

    # (C,H,W) -> (H,W,C)
    arr = t.numpy()
    arr = np.transpose(arr, (1, 2, 0))
    return arr


def save_seg_debug_triplet(
    out_dir: str,
    x: dict,
    generated: dict,
    cache_dir: str,
    orig_seg_dir: str,   # 现在不再用到，但先保留参数避免改 train()
    seg_net: torch.nn.Module,
    index: int = 0,
):
    """
    在 out_dir 里额外存四张：
      {pid}_orig_moved_frame.nii.gz
      {pid}_orig_driving_frame.nii.gz
      {pid}_nnunet_moved_clean.nii.gz
      {pid}_nnunet_driving_clean.nii.gz

    不再依赖原始 GT seg，只看 nnUNet 对 moved/driving 的输出。
    只对 batch 中第 index 个样本做一次 debug。
    """
    device_seg = next(seg_net.parameters()).device

    # ---------- 取名字 & transform json ----------
    names = x['name']
    if isinstance(names, str):
        names = [names] * x['source'].shape[0]

    if index < 0 or index >= len(names):
        print(f"[DEBUG] index {index} out of range, skip seg debug.")
        return

    fname = names[index]        # "MR_1000195_20209_2_0_CINE_SAX_4D_xxx.pt"
    stem = Path(fname).stem     # "MR_1000195_20209_2_0_CINE_SAX_4D_xxx"

    tfm_path = Path(cache_dir) / f"{stem}.json"
    if not tfm_path.exists():
        print(f"[DEBUG] no transform json for {stem}, skip seg debug.")
        return

    with open(tfm_path, 'r') as f:
        tfm_json = json.load(f)

    pid = tfm_json.get("pid", None)
    if pid is None:
        rest = stem[3:]  # 去掉 "MR_"
        pid = rest.split("_", 1)[0]

    # ---------- (1) 把 moved[index] & driving[index] 逆回原始几何 ----------
    moved = generated['prediction']         # (B,1,Z,H,W) 或 (B,1,D,H,W)
    pre_moved = moved[index, 0].detach().cpu()   # (Zp,H1,W1)

    drv = x['driving']                     # (B,Z,H,W)
    pre_drv = drv[index].detach().cpu()    # (Zp,H1,W1)

    # 用 model.py 里的静态函数恢复到 (orig_X,orig_Y,orig_Z)
    orig_moved = NII_ReconstructionModel.restore_single_frame(pre_moved, tfm_json)
    orig_drv   = NII_ReconstructionModel.restore_single_frame(pre_drv,   tfm_json)
    # 形状都是 (orig_X,orig_Y,orig_Z)

    # ---------- 小 helper：在原始几何上跑一次 nnUNet + 最大连通域去噪 ----------
    def _seg_and_clean(vol_xyz: torch.Tensor):
        """
        vol_xyz: (X,Y,Z) torch.float / torch.Tensor (CPU)
        返回: clean_label (Z,X,Y) torch.ShortTensor
        """
        vol_zyx = vol_xyz.permute(2, 0, 1).unsqueeze(0).unsqueeze(0).contiguous()
        # (1,1,Z0,X0,Y0)
        _, _, Z0, X0, Y0 = vol_zyx.shape

        # 和 forward 里保持尽量一致的 patch。你也可以手动改成和 nnUNet 一样的 patch_size
        patch_D, patch_H, patch_W = 16, 256, 256
        pad_D = max(0, patch_D - Z0)
        pad_H = max(0, patch_H - X0)
        pad_W = max(0, patch_W - Y0)

        vol_padded = F.pad(
            vol_zyx.to(device_seg),
            (0, pad_W, 0, pad_H, 0, pad_D),
            mode='constant',
            value=0.0
        )

        seg_net.eval()
        with torch.no_grad():
            logits = seg_net(vol_padded)             # (1,C,Dp,Hp,Wp)

        pred_full = torch.argmax(logits, dim=1)      # (1,Dp,Hp,Wp)
        pred_full = pred_full[..., :Z0, :X0, :Y0]    # (1,Z0,X0,Y0)
        pred_label = pred_full.squeeze(0).cpu().short()  # (Z0,X0,Y0)

        # ------- 最大连通域清理，每类只保留一个最大连通域 -------
        pred_np = pred_label.numpy().astype(np.int16)         # (Z,X,Y)
        clean_np = np.zeros_like(pred_np, dtype=np.int16)     # 全背景

        for cls_id in (1, 2, 3):   # LV/RV/Myo
            mask = (pred_np == cls_id)
            if not mask.any():
                continue

            labels, nlab = ndi.label(mask)
            if nlab == 0:
                continue

            sizes = ndi.sum(mask, labels, index=range(1, nlab + 1))
            best_label = 1 + int(np.argmax(sizes))
            clean_np[labels == best_label] = cls_id

        clean_label = torch.from_numpy(clean_np).short()      # (Z,X,Y)
        return clean_label

    # 对 moved 和 driving 都跑一遍
    moved_clean = _seg_and_clean(orig_moved)
    drv_clean   = _seg_and_clean(orig_drv)

    # ---------- (2) 真正写 NIfTI ----------
    os.makedirs(out_dir, exist_ok=True)

    orig_moved_arr = orig_moved.detach().cpu().numpy().astype(np.float32)               # (X0,Y0,Z0)
    orig_drv_arr   = orig_drv.detach().cpu().numpy().astype(np.float32)                 # (X0,Y0,Z0)
    moved_arr      = moved_clean.permute(1, 2, 0).numpy().astype(np.int16)              # (X0,Y0,Z0)
    drv_arr        = drv_clean.permute(1, 2, 0).numpy().astype(np.int16)                # (X0,Y0,Z0)

    nib.save(nib.Nifti1Image(orig_moved_arr, np.eye(4)), os.path.join(out_dir, f"{pid}_orig_moved_frame.nii.gz"))
    nib.save(nib.Nifti1Image(orig_drv_arr,   np.eye(4)), os.path.join(out_dir, f"{pid}_orig_driving_frame.nii.gz"))
    nib.save(nib.Nifti1Image(moved_arr,      np.eye(4)), os.path.join(out_dir, f"{pid}_nnunet_moved_clean.nii.gz"))
    nib.save(nib.Nifti1Image(drv_arr,        np.eye(4)), os.path.join(out_dir, f"{pid}_nnunet_driving_clean.nii.gz"))

    print(f"[DEBUG] seg debug saved (clean) for pid={pid} → {out_dir}")
    
# def save_nii_triplet(save_root, batch_size, step, x, generated, index=0, prefix="RegionMM"):
#     """
#     每个保存周期创建一个文件夹：
#       {prefix}_Bxxxx_Sxxxxxx/
#         ├── source.nii.gz
#         ├── driving.nii.gz
#         └── prediction.nii.gz
#     """
#     os.makedirs(save_root, exist_ok=True)
#     folder_name = f"{prefix}_B{batch_size:04d}_S{step:06d}"
#     out_dir = os.path.join(save_root, folder_name)
#     os.makedirs(out_dir, exist_ok=True)

#     # 取出单个样本
#     src = x['source'][index]          # 可能是 (Z,H,W)
#     drv = x['driving'][index]         # 可能是 (Z,H,W)
#     pred = generated['prediction'][index]  # 可能是 (1,D,H,W) / (D,H,W) / (C,H,W)

#     # 统一成 (H,W,C)
#     src_hwc  = _tensor_to_hwc(src)
#     drv_hwc  = _tensor_to_hwc(drv)
#     pred_hwc = _tensor_to_hwc(pred)

#     # 存 NIfTI（这里用单位仿射，若你有真实的 affine 可替换 np.eye(4)）
#     nib.save(nib.Nifti1Image(src_hwc,  np.eye(4)), os.path.join(out_dir, "source.nii.gz"))
#     nib.save(nib.Nifti1Image(drv_hwc,  np.eye(4)), os.path.join(out_dir, "driving.nii.gz"))
#     nib.save(nib.Nifti1Image(pred_hwc, np.eye(4)), os.path.join(out_dir, "prediction.nii.gz"))

#     print(f"[NII Saved] → {out_dir} | src{tuple(src_hwc.shape)} drv{tuple(drv_hwc.shape)} pred{tuple(pred_hwc.shape)}")
def save_nii_triplet(
    save_root,
    batch_size,
    step,
    x,
    generated,
    index=0,
    prefix="RegionMM",
    cache_dir=None,
    orig_seg_dir=None,   # 依然保留，方便直接用你原来的 train 调用
    seg_net=None,
):
    """
    每个保存周期创建一个文件夹：
      {prefix}_Bxxxx_Sxxxxxx/
        ├── source.nii.gz
        ├── driving.nii.gz
        ├── prediction.nii.gz
        ├── (可选) {pid}_orig_moved_frame.nii.gz
        ├── (可选) {pid}_orig_driving_frame.nii.gz
        ├── (可选) {pid}_nnunet_moved_clean.nii.gz
        └── (可选) {pid}_nnunet_driving_clean.nii.gz
    """
    os.makedirs(save_root, exist_ok=True)
    folder_name = f"{prefix}_B{batch_size:04d}_S{step:06d}"
    out_dir = os.path.join(save_root, folder_name)
    os.makedirs(out_dir, exist_ok=True)

    # 取出单个样本
    src = x['source'][index]                # (Z,H,W)
    drv = x['driving'][index]               # (Z,H,W)
    pred = generated['prediction'][index]   # (1,D,H,W) / (D,H,W) / (C,H,W)

    # 统一成 (H,W,C)
    src_hwc  = _tensor_to_hwc(src)
    drv_hwc  = _tensor_to_hwc(drv)
    pred_hwc = _tensor_to_hwc(pred)

    nib.save(nib.Nifti1Image(src_hwc,  np.eye(4)), os.path.join(out_dir, "source.nii.gz"))
    nib.save(nib.Nifti1Image(drv_hwc,  np.eye(4)), os.path.join(out_dir, "driving.nii.gz"))
    nib.save(nib.Nifti1Image(pred_hwc, np.eye(4)), os.path.join(out_dir, "prediction.nii.gz"))

    print(f"[NII Saved] → {out_dir} | src{tuple(src_hwc.shape)} drv{tuple(drv_hwc.shape)} pred{tuple(pred_hwc.shape)}")

    # ===== 新增：可选地保存 nnUNet consistency 的四张 debug NIfTI =====

    save_seg_debug_triplet(
        out_dir=out_dir,
        x=x,
        generated=generated,
        cache_dir=cache_dir,
        orig_seg_dir=orig_seg_dir,   # 虽然现在没用到，但先传着
        seg_net=seg_net,
        index=index,
    )


class AverageMeter(object):
    """Computes and stores the average and current value"""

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
        self.avg = self.sum / self.count


# def train(config, generator, region_predictor, bg_predictor, checkpoint, log_dir, dataset, device_ids):
#     # 保存函数
#     def _sd(net):
#         return net.module.state_dict() if hasattr(net, 'module') else net.state_dict()


#     train_params = config['train_params']

#     # 假设你的体尺寸是 (Z=11, H=128, W=128)
#     inshape = (8,   # D/Z
#             config['dataset_params']['image_size'],  # H
#             config['dataset_params']['image_size'])   # W

#     pairwise_flow_net = VxmAdapter3D(
#         inshape=inshape,
#         nb_unet_features=[[16, 32, 32, 32], [32, 32, 32, 32, 32, 16, 16]],  # 可按需要调
#         int_steps=7,
#         int_downsize=2,
#         bidir=False
#     ).cuda()

#     model = NII_ReconstructionModel(
#         region_predictor=None, bg_predictor=None,
#         generator=generator,           # 这时 generator 其实用不太到（reg3d 分支不走它）
#         train_params=config['train_params'],
#         pairwise_flow_net=pairwise_flow_net,
#         mode='reg3d'
#     )
#     visualizer = Visualizer(**config['visualizer_params'])

#     params = [{'params': generator.parameters(), 'lr': train_params['lr']}]
#     if model.mode == 'reg3d' and (model.pairwise_flow_net is not None):
#         params.append({'params': model.pairwise_flow_net.parameters(), 'lr': train_params['lr']})
#     optimizer = torch.optim.Adam(params, betas=(0.5, 0.999))


#     start_epoch = 0
#     start_step = 0
#     if checkpoint is not None:
#         ckpt = torch.load(checkpoint, map_location='cpu')
#         if config.get("set_start", False):
#             start_step = int(math.ceil(ckpt.get('example', 0) / train_params['batch_size']))
#             start_epoch = ckpt.get('epoch', 0)
#         generator.load_state_dict(ckpt['generator'])
#         if region_predictor is not None and 'region_predictor' in ckpt:
#             region_predictor.load_state_dict(ckpt['region_predictor'])
#         if bg_predictor is not None and 'bg_predictor' in ckpt:
#             bg_predictor.load_state_dict(ckpt['bg_predictor'])
#         if 'optimizer' in ckpt:
#             try:
#                 optimizer.load_state_dict(ckpt['optimizer'])
#             except:
#                 optimizer.load_state_dict(ckpt['optimizer'].state_dict())
#     scheduler = MultiStepLR(optimizer, train_params['epoch_milestones'], gamma=0.1, last_epoch=start_epoch - 1)
#     if 'num_repeats' in train_params or train_params['num_repeats'] != 1:
#         dataset = DatasetRepeater(dataset, train_params['num_repeats'])

#     dataloader = DataLoader(
#         dataset,
#         batch_size = config['train_params']['batch_size'],
#         shuffle = True,
#         num_workers = config['train_params'].get('dataloader_workers', 8),
#         drop_last = True,
#         pin_memory = True,
#         persistent_workers = True,
#         prefetch_factor = 4
#     )

#     if torch.cuda.is_available():
#         if ('use_sync_bn' in train_params) and train_params['use_sync_bn']:
#             model = DataParallelWithCallback(model, device_ids=device_ids)
#         else:
#             model = torch.nn.DataParallel(model, device_ids=device_ids)

#     # rewritten by nhm
#     batch_time = AverageMeter()
#     data_time = AverageMeter()
#     # 新的 loss meters
#     meters = {
#         'total': AverageMeter(),
#         'reconstruction': AverageMeter(),
#         'tv_flow': AverageMeter(),
#         'div_flow': AverageMeter(),
#         'z_consistency': AverageMeter(),
#         'cycle': AverageMeter(),
#     }

#     cnt = 0
#     epoch_cnt = start_epoch
#     actual_step = start_step
#     final_step = config["num_step_per_epoch"] * train_params["max_epochs"]

#     while actual_step < final_step:
#         iter_end = timeit.default_timer()

#         for i_iter, x in enumerate(dataloader):
#             # with cuda_timer("H2D/cast"):
#             #     pass
#             actual_step = int(start_step + cnt)
#             data_time.update(timeit.default_timer() - iter_end)
#             optimizer.zero_grad()
#             # with cuda_timer("forward"):
#             losses, generated = model(x)
#             # loss_values = [val.mean() for val in losses.values()]
#             # loss = sum(loss_values)
#             loss = sum(v.mean() for v in losses.values())

#             # with cuda_timer("backward"):
#             loss.backward()

#             # with cuda_timer("optimizer.step"):
#             optimizer.step()

#             batch_time.update(timeit.default_timer() - iter_end)
#             iter_end = timeit.default_timer()

#             bs = x['source'].size(0)
#             # total_losses.update(loss, bs)
#             # 更新 meters
#             meters['total'].update(loss, bs)
#             # 对于可选损失，若存在则更新
#             for k in ['reconstruction', 'tv_flow', 'div_flow', 'z_consistency', 'cycle']:
#                 if k in losses:
#                     meters[k].update(losses[k].detach().mean().item(), bs)

#             # losses_perc.update(loss_values[0], bs)
#             # losses_equiv_shift.update(loss_values[1], bs)
#             # losses_equiv_affine.update(loss_values[2], bs)
#             zero = torch.tensor(0., device=x['source'].device)
#             # losses_perc.update(        losses.get('perceptual',         zero).mean(), bs)
#             # losses_equiv_shift.update( losses.get('equivariance_shift', zero).mean(), bs)
#             # losses_equiv_affine.update(losses.get('equivariance_affine',zero).mean(), bs)


#             # 打印
#             if actual_step % train_params["print_freq"] == 0:
#                 print(
#                     'iter: [{0}]{1}/{2}\t'
#                     'loss {loss_val:.4f} ({loss_avg:.4f})\t'
#                     'L1 {l1_val:.4f} ({l1_avg:.4f})\t'
#                     'TV {tv_val:.4e} ({tv_avg:.4e})\t'
#                     'DIV {div_val:.4e} ({div_avg:.4e})\t'
#                     'ZC {zc_val:.4f} ({zc_avg:.4f})\t'
#                     'CYC {cyc_val:.4f} ({cyc_avg:.4f})'
#                     .format(
#                         cnt, actual_step, final_step,
#                         loss_val = meters['total'].val, loss_avg = meters['total'].avg,
#                         l1_val   = meters['reconstruction'].val, l1_avg   = meters['reconstruction'].avg,
#                         tv_val   = meters['tv_flow'].val,        tv_avg   = meters['tv_flow'].avg,
#                         div_val  = meters['div_flow'].val,       div_avg  = meters['div_flow'].avg,
#                         zc_val   = meters['z_consistency'].val,  zc_avg   = meters['z_consistency'].avg,
#                         cyc_val  = meters['cycle'].val,          cyc_avg  = meters['cycle'].avg,
#                     )
#                 )
#                 p = generated['prediction']
#                 d = x['driving']
#                 print(f"pred min/max: {p.min().item():.3f}/{p.max().item():.3f}, drv min/max: {d.min().item():.3f}/{d.max().item():.3f}")


#             if actual_step % train_params["save_img_freq"] == 0:
#                 p = generated['prediction']
#                 print("pred shape:", tuple(p.shape))

#                 save_nii_triplet(
#                     save_root = config["imgshots"],
#                     batch_size = train_params["batch_size"],
#                     step = actual_step,
#                     x = x,
#                     generated = generated,
#                     index = 0,            # 保存第 0 个样本
#                     prefix = "MYNII"
#                 )
#             # if actual_step % train_params["print_freq"] == 0 and 'optical_flow_3d' in generated:
#             #     print(f"flow3d |mean|={generated['optical_flow_3d'].abs().mean().item():.5f}")
#             if actual_step % train_params["print_freq"] == 0 and 'flow_norm' in generated:
#                 print(f"disp |mean|={generated['flow_norm'].abs().mean().item():.5f}")

#             if actual_step % config["save_ckpt_freq"] == 0 and cnt != 0:
#                 print('taking snapshot...')
#                 torch.save({'example': actual_step * train_params["batch_size"],
#                             'epoch': epoch_cnt,
#                             'generator': generator.state_dict(),
#                             'bg_predictor': bg_predictor.state_dict(),
#                             'region_predictor': region_predictor.state_dict(),
#                             'optimizer': optimizer.state_dict()},
#                            os.path.join(config["snapshots"],
#                                         'my_NII_flow_' + format(train_params["batch_size"], "04d") +
#                                         '_S' + format(actual_step, "06d") + '.pth'))

#             if actual_step % train_params["update_ckpt_freq"] == 0 and cnt != 0:
#                 torch.save({
#                     'example': actual_step * train_params["batch_size"],
#                     'epoch': epoch_cnt,
#                     'pairwise_flow_net': _sd(pairwise_flow_net),   # ★ 保存 state_dict，而不是模块对象
#                     'generator': generator.state_dict(),
#                     'bg_predictor': bg_predictor.state_dict(),
#                     'region_predictor': region_predictor.state_dict(),
#                     'optimizer': optimizer.state_dict(),
#                 }, os.path.join(config["snapshots"], 'my_flow_model.pth'))

#             if actual_step >= final_step:
#                 break

#             cnt += 1

#         scheduler.step()
#         epoch_cnt += 1
#         # print lr
#         print("epoch %d, lr= %.7f" % (epoch_cnt, optimizer.param_groups[0]["lr"]))

#     print('save the final model...')

#     snap = {
#     'example': actual_step * train_params["batch_size"],
#     'epoch': epoch_cnt,
#     'generator': generator.state_dict(),
#     'optimizer': optimizer.state_dict(),
#     }
#     if bg_predictor is not None:
#         snap['bg_predictor'] = bg_predictor.state_dict()
#     if region_predictor is not None:
#         snap['region_predictor'] = region_predictor.state_dict()

#     torch.save(snap, os.path.join(config["snapshots"], 
#                                   f'RegionMM_{train_params["batch_size"]:04d}_S{actual_step:06d}.pth'))
#     # torch.save({'example': actual_step * train_params["batch_size"],
#     #             'epoch': epoch_cnt,
#     #             'generator': generator.state_dict(),
#     #             'bg_predictor': bg_predictor.state_dict(),
#     #             'region_predictor': region_predictor.state_dict(),
#     #             'optimizer': optimizer.state_dict()},
#     #            os.path.join(config["snapshots"],
#     #                         'RegionMM_' + format(train_params["batch_size"], "04d") +
#     #                         '_S' + format(actual_step, "06d") + '.pth'))


def train(config, generator, region_predictor, bg_predictor, checkpoint, log_dir, dataset, device_ids):
    # 保存函数
    def _sd(net):
        return net.module.state_dict() if hasattr(net, 'module') else net.state_dict()

    train_params = config['train_params']

    # --------- model / optimizer setup (原样保留) ---------
    inshape = (
        8,  # D/Z
        config['dataset_params']['image_size'],  # H
        config['dataset_params']['image_size']   # W
    )

    pairwise_flow_net = VxmAdapter3D(
        inshape=inshape,
        nb_unet_features=[[16, 32, 32, 32], [32, 32, 32, 32, 32, 16, 16]],
        int_steps=7,
        int_downsize=2,
        bidir=False
    ).cuda()

    MODEL_FOLDER = os.environ.get("UKBB_NNUNET_MODEL_FOLDER", "models/ukbb/nnunet_fold0")

    # 创建 predictor
    predictor = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=False,   # 随你
        device=torch.device("cuda"),
        verbose=False
    )


    # ⭐ 必须手动指定 fold_0
    predictor.initialize_from_trained_model_folder(
        MODEL_FOLDER,
        use_folds=(0,),                     # ★ 必须指定 fold_0
        checkpoint_name="checkpoint_best.pth"
    )
    # 梯度禁了
    seg_net = predictor.network
    seg_net.eval()
    for p in seg_net.parameters():
        p.requires_grad = False
    print("Loaded nnUNet successfully:", seg_net.__class__.__name__) 
    # 这里把patch大小读出来
    nnunet_patch_size = tuple(predictor.configuration_manager.patch_size)
    print("nnUNet patch_size:", nnunet_patch_size)

    cache_dir = os.environ.get("UKBB_TRANSFORM_CACHE", "data/ukbb/cache_transform")
    orig_seg_dir = os.environ.get("UKBB_SEG_CACHE_DIR", "data/ukbb/matched_seg/seg")

    model = NII_ReconstructionModel(
        region_predictor=None,
        bg_predictor=None,
        generator=generator,
        train_params=config['train_params'],
        seg_net=seg_net,
        cache_dir=cache_dir,
        orig_seg_dir=orig_seg_dir,
        pairwise_flow_net=pairwise_flow_net,
        mode='reg3d',
        nnunet_patch_size=nnunet_patch_size,   # ★ 新增
    ).cuda()


    # model = NII_ReconstructionModel(
    #     region_predictor=None,
    #     bg_predictor=None,
    #     generator=generator,
    #     train_params=config['train_params'],
    #     pairwise_flow_net=pairwise_flow_net,
    #     mode='reg3d'
    # )

    visualizer = Visualizer(**config['visualizer_params'])

    params = [{'params': generator.parameters(), 'lr': train_params['lr']}]
    if model.mode == 'reg3d' and (model.pairwise_flow_net is not None):
        params.append({'params': model.pairwise_flow_net.parameters(), 'lr': train_params['lr']})
    optimizer = torch.optim.Adam(params, betas=(0.5, 0.999))

    start_epoch = 0
    start_step = 0
    if checkpoint is not None:
        ckpt = torch.load(checkpoint, map_location='cpu')
        if config.get("set_start", False):
            start_step = int(math.ceil(ckpt.get('example', 0) / train_params['batch_size']))
            start_epoch = ckpt.get('epoch', 0)
        generator.load_state_dict(ckpt['generator'])
        if region_predictor is not None and 'region_predictor' in ckpt:
            region_predictor.load_state_dict(ckpt['region_predictor'])
        if bg_predictor is not None and 'bg_predictor' in ckpt:
            bg_predictor.load_state_dict(ckpt['bg_predictor'])
        if 'optimizer' in ckpt:
            try:
                optimizer.load_state_dict(ckpt['optimizer'])
            except:
                optimizer.load_state_dict(ckpt['optimizer'].state_dict())

    scheduler = MultiStepLR(
        optimizer,
        train_params['epoch_milestones'],
        gamma=0.1,
        last_epoch=start_epoch - 1
    )

    if 'num_repeats' in train_params or train_params['num_repeats'] != 1:
        dataset = DatasetRepeater(dataset, train_params['num_repeats'])

    dataloader = DataLoader(
        dataset,
        batch_size=train_params['batch_size'],
        shuffle=True,
        num_workers=train_params.get('dataloader_workers', 8),
        drop_last=True,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4
    )

    if torch.cuda.is_available():
        if ('use_sync_bn' in train_params) and train_params['use_sync_bn']:
            model = DataParallelWithCallback(model, device_ids=device_ids)
        else:
            model = torch.nn.DataParallel(model, device_ids=device_ids)

    # --------- meters (加 timing 统计) ---------
    batch_time = AverageMeter()  # 每 iter 实际 wall-clock (秒/iter)
    data_time  = AverageMeter()  # 数据加载耗时
    meters = {
        'total': AverageMeter(),
        'reconstruction': AverageMeter(),
        'seg_teacher': AverageMeter(),
        'tv_flow': AverageMeter(),
        'div_flow': AverageMeter(),
        'z_consistency': AverageMeter(),
        'cycle': AverageMeter(),
    }

    cnt = 0
    epoch_cnt = start_epoch
    actual_step = start_step
    final_step = config["num_step_per_epoch"] * train_params["max_epochs"]

    # 我们自己加的全局训练时间累计（只算这次 run）
    total_train_seconds = 0.0

    # 用你本来用的 timeit.default_timer() 当高精计时器
    iter_end = timeit.default_timer()

    while actual_step < final_step:

        for i_iter, x in enumerate(dataloader):
            # 这个 iter 开始的时间戳（上一次iter结束的时间）
            iter_start = iter_end

            actual_step = int(start_step + cnt)

            # ----------------- timing: data load -----------------
            now = timeit.default_timer()
            data_time.update(now - iter_end)  # 上一轮结束 -> 现在（基本就是取batch这段）
            # forward/backward/step 现在开始计时
            # -----------------------------------------------------

            optimizer.zero_grad()

            # forward
            losses, generated = model(x)
            loss = sum(v.mean() for v in losses.values())

            # backward
            loss.backward()
            optimizer.step()

            # 本 iter 彻底结束，记录当前时间
            iter_end = timeit.default_timer()

            # 这一个 iter 的 wall time
            iter_duration = iter_end - iter_start  # 秒
            batch_time.update(iter_duration)

            # 全局累计
            total_train_seconds += iter_duration

            # --------- metrics update ---------
            bs = x['source'].size(0)
            meters['total'].update(loss, bs)
            for k in ['reconstruction', 'seg_teacher','tv_flow', 'div_flow', 'z_consistency', 'cycle']:
                if k in losses:
                    meters[k].update(losses[k].detach().mean().item(), bs)

            # --------- logging / printing ---------
            if actual_step % train_params["print_freq"] == 0:
                print(
                    'iter: [{0}]{1}/{2}\t'
                    'iter_time {iter_t:.3f}s (avg {iter_avg:.3f}s)\t'
                    'loss {loss_val:.4f} ({loss_avg:.4f})\t'
                    'REC {l1_val:.4f} ({l1_avg:.4f})\t'
                    'SEG {seg_val:.4f} ({seg_avg:.4f})\t'
                    'TV {tv_val:.4e} ({tv_avg:.4e})\t'
                    'DIV {div_val:.4e} ({div_avg:.4e})\t'
                    'ZC {zc_val:.4f} ({zc_avg:.4f})\t'
                    'CYC {cyc_val:.4f} ({cyc_avg:.4f})'
                    .format(
                        cnt, actual_step, final_step,
                        iter_t=batch_time.val,
                        iter_avg=batch_time.avg,
                        loss_val=meters['total'].val, loss_avg=meters['total'].avg,
                        l1_val=meters['reconstruction'].val,     l1_avg=meters['reconstruction'].avg,
                        seg_val=meters['seg_teacher'].val,          seg_avg=meters['seg_teacher'].avg,
                        tv_val=meters['tv_flow'].val,            tv_avg=meters['tv_flow'].avg,
                        div_val=meters['div_flow'].val,          div_avg=meters['div_flow'].avg,
                        zc_val=meters['z_consistency'].val,      zc_avg=meters['z_consistency'].avg,
                        cyc_val=meters['cycle'].val,             cyc_avg=meters['cycle'].avg,
                    )
                )
                p = generated['prediction']
                d = x['driving']
                print(
                    f"pred min/max: {p.min().item():.3f}/{p.max().item():.3f}, "
                    f"drv min/max: {d.min().item():.3f}/{d.max().item():.3f}"
                )

            # if actual_step % train_params["save_img_freq"] == 0:
            #     p = generated['prediction']
            #     print("pred shape:", tuple(p.shape))
            #     save_nii_triplet(
            #         save_root = config["imgshots"],
            #         batch_size = train_params["batch_size"],
            #         step = actual_step,
            #         x = x,
            #         generated = generated,
            #         index = 0,
            #         prefix = "MYNII"
            #     )

            if actual_step % train_params["save_img_freq"] == 0:
                p = generated['prediction']
                print("pred shape:", tuple(p.shape))

                save_nii_triplet(
                    save_root = config["imgshots"],
                    batch_size = train_params["batch_size"],
                    step = actual_step,
                    x = x,
                    generated = generated,
                    index = 0,
                    prefix = "MYNII",
                    cache_dir = cache_dir,
                    orig_seg_dir = orig_seg_dir,
                    seg_net = seg_net,
                )

            if actual_step % train_params["print_freq"] == 0 and 'flow_norm' in generated:
                print(f"disp |mean|={generated['flow_norm'].abs().mean().item():.5f}")

            # ---------- checkpoint stuff (原样) ----------
            if actual_step % config["save_ckpt_freq"] == 0 and cnt != 0:
                print('taking snapshot...')
                torch.save({
                    'example': actual_step * train_params["batch_size"],
                    'epoch': epoch_cnt,
                    'generator': generator.state_dict(),
                    'bg_predictor': bg_predictor.state_dict(),
                    'region_predictor': region_predictor.state_dict(),
                    'optimizer': optimizer.state_dict()},
                    os.path.join(
                        config["snapshots"],
                        'my_NII_flow_' +
                        format(train_params["batch_size"], "04d") +
                        '_S' + format(actual_step, "06d") + '.pth'
                    )
                )

            if actual_step % train_params["update_ckpt_freq"] == 0 and cnt != 0:
                torch.save({
                    'example': actual_step * train_params["batch_size"],
                    'epoch': epoch_cnt,
                    'pairwise_flow_net': _sd(pairwise_flow_net),
                    'generator': generator.state_dict(),
                    'bg_predictor': bg_predictor.state_dict(),
                    'region_predictor': region_predictor.state_dict(),
                    'optimizer': optimizer.state_dict(),
                }, os.path.join(config["snapshots"], 'my_flow_model.pth'))

            # 终止条件
            if actual_step >= final_step:
                break

            cnt += 1  # 迭代计数+1

        scheduler.step()
        epoch_cnt += 1
        print("epoch %d, lr= %.7f" % (epoch_cnt, optimizer.param_groups[0]["lr"]))

    # ----------------- 训练结束后做时间汇总 -----------------
    # 1) 我们真实跑了 cnt 个 iter，真实花了 total_train_seconds 秒
    total_hours_this_run = total_train_seconds / 3600.0

    # 2) 我们计划的 full training 总 iter = final_step
    #    用测得的平均 iter 耗时 batch_time.avg 去外推完整总耗时
    est_full_seconds = batch_time.avg * final_step
    est_full_hours   = est_full_seconds / 3600.0

    # 3) 如果你是多卡并行训练 (len(device_ids) > 1)，
    #    论文里通常想给“单卡等效小时”，可以额外算：
    num_gpus_used = len(device_ids) if device_ids is not None else 1
    single_gpu_equiv_hours = est_full_hours * num_gpus_used

    print("===================================")
    print(f"[TIME] steps_seen_this_run: {cnt} / {final_step}")
    print(f"[TIME] avg_iter_time_sec:   {batch_time.avg:.4f} s/iter")
    print(f"[TIME] wall_time_this_run:  {total_hours_this_run:.2f} hours (with {num_gpus_used} GPU(s))")
    print(f"[TIME] projected_full_run:  {est_full_hours:.2f} hours wall-clock (with {num_gpus_used} GPU(s))")
    print(f"[TIME] single_gpu_equiv:    {single_gpu_equiv_hours:.2f} GPU-hours @1xGPU")
    print("===================================")

    # 你可以把 single_gpu_equiv_hours 这个数字抄到表格 cost_time 这一列

    print('save the final model...')

    snap = {
        'example': actual_step * train_params["batch_size"],
        'epoch': epoch_cnt,
        'generator': generator.state_dict(),
        'optimizer': optimizer.state_dict(),
    }
    if bg_predictor is not None:
        snap['bg_predictor'] = bg_predictor.state_dict()
    if region_predictor is not None:
        snap['region_predictor'] = region_predictor.state_dict()

    torch.save(snap, os.path.join(config["snapshots"], 
                                  f'RegionMM_{train_params["batch_size"]:04d}_S{actual_step:06d}.pth'))

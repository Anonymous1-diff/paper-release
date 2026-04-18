import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse
import json
from pathlib import Path
import imageio
import torch
from torch.utils import data
import numpy as np
import torch.backends.cudnn as cudnn
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import os.path as osp
import timeit
import math
from PIL import Image
from misc import Logger, grid2fig, conf2fig
from stage2_core.datasets_mhad import MHAD
from paper_ukbb.datasets_ukbb import MRECGFromSingleCache
import sys
import random
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
# from stage2_core.modules.video_flow_diffusion_model import FlowDiffusion
from paper_ukbb.models.stage2_flow_diffusion_model import FlowDiffusion
from torch.optim.lr_scheduler import MultiStepLR
from datetime import datetime
import wandb


def _env(name, default):
    return os.environ.get(name, default)


start = timeit.default_timer()

# ------------------------ Config (edit here) ------------------------
CFG = {
    "BATCH_SIZE": 4,
    "MAX_EPOCH": 1200,
    "EPOCH_MILESTONES": [800, 1000],
    "ROOT_DIR": "./outputs/results/nii_flow_matching_train_phi",
    "DATA_DIR": "./dataset/MHAD/crop_image",
    "GPU": "1",
    "POSTFIX": "-phi",  # sl: step-lr, rmm:regionmm
    "INPUT_SIZE": 128,
    "N_FRAMES": 11,
    "LEARNING_RATE": 2e-4,
    "RANDOM_SEED": 42,
    "MEAN": (0.0, 0.0, 0.0),
    "RESTORE_FROM": "",
    "SAVE_VID_EVERY": 1000,
    "SAMPLE_VID_EVERY": 2000,
    "UPDATE_MODEL_EVERY": 3000,
    "NUM_EXAMPLES_PER_EPOCH": 431,
    "CONFIG_PTH": "./paper_configs/mhad128.yaml",
    # optional stage1 auto-encoder checkpoint (not used here)
    "AE_RESTORE_FROM": "",
    # Stage1 flow checkpoint (teacher flow for Stage2) 主要是改这个
    "FLOW_CKPT_PATH": _env("UKBB_FLOW_CKPT_PATH", "outputs/ukbb/stage1_regionmm/snapshots/RegionMM.pth"),
    # MR/ECG cache + split
    "CACHE_ROOT": _env("UKBB_CACHE_ROOT", "data/ukbb/cache_transform"),
    "SPLIT_JSON": _env("UKBB_SPLIT_JSON", "dataset/NII/mr_ecg_split.json"),
    # DataLoader defaults
    "NUM_WORKERS": 8,
    "Z_MODE": "first_k",
    "Z_K": 8,
    "ENFORCE_SAME_PID_ONLY": True,
    "ALLOW_MISSING": False,
    # Soft-DTW phase alignment (Scheme A)
    "SOFT_DTW_ENABLE": True,
    "SOFT_DTW_WEIGHT": 0.01,
    "SOFT_DTW_GAMMA": 0.1,
    "SOFT_DTW_STEPS": 4,
    "SOFT_DTW_BATCH": 1,
    "SOFT_DTW_WINDOW": 6,
    "SOFT_DTW_WARMUP_STEPS": 2000,
    "SOFT_DTW_EVERY": 5,
    "SOFT_DTW_IMAGE": True,
    "SOFT_DTW_ROI_TOPK": 0.15,
    "SOFT_DTW_MASK_DIR": _env("UKBB_SOFT_DTW_MASK_DIR", "data/ukbb/matched_seg/seg"),
    "SOFT_DTW_TRANSFORM_CACHE": _env("UKBB_SOFT_DTW_TRANSFORM_CACHE", "data/ukbb/cache_transform"),
    "SOFT_DTW_REQUIRE_SEG": False,
    "SOFT_DTW_USE_NNUNET": True,
    "NNUNET_MODEL_FOLDER": _env("UKBB_NNUNET_MODEL_FOLDER", "models/ukbb/nnunet_fold0"),
    "NNUNET_FOLD": 0,
    "NNUNET_CKPT_NAME": "checkpoint_best.pth",
    "SAVE_PHASE_NII": False,
    "PHASE_NII_DIR": "./outputs/debug/phase_loss_nii",
    "WANDB_ENABLE": _env("UKBB_WANDB_ENABLE", "0") == "1",
    "WANDB_PROJECT": "DTW",
    "WANDB_GROUP": "DTW",
    # Output
    "SAVE_NII_DIR": "./outputs/results/nii_flow_matching_train",
}

POSTFIX = CFG["POSTFIX"]
JOINT = "joint" in POSTFIX or "-j" in POSTFIX
FRAME_SAMPLING = "random" if "random" in POSTFIX else "uniform"
ONLY_USE_FLOW = "onlyflow" in POSTFIX or "-of" in POSTFIX
NULL_COND_PROB = 0.1 if JOINT else 0.0
SPLIT_TRAIN_TEST = "train" in POSTFIX or "-tr" in POSTFIX
USE_RESIDUAL_FLOW = "-rf" in POSTFIX
MEAN = CFG["MEAN"]

SNAPSHOT_DIR = os.path.join(CFG["ROOT_DIR"], "snapshots"+POSTFIX)
IMGSHOT_DIR = os.path.join(CFG["ROOT_DIR"], "imgshots"+POSTFIX)
VIDSHOT_DIR = os.path.join(CFG["ROOT_DIR"], "vidshots"+POSTFIX)
SAMPLE_DIR = os.path.join(CFG["ROOT_DIR"], "sample"+POSTFIX)

NUM_STEPS_PER_EPOCH = math.ceil(CFG["NUM_EXAMPLES_PER_EPOCH"] / float(CFG["BATCH_SIZE"]))
MAX_ITER = max(CFG["NUM_EXAMPLES_PER_EPOCH"] * CFG["MAX_EPOCH"] + 1,
               NUM_STEPS_PER_EPOCH * CFG["BATCH_SIZE"] * CFG["MAX_EPOCH"] + 1)
SAVE_MODEL_EVERY = NUM_STEPS_PER_EPOCH * (CFG["MAX_EPOCH"] // 3)
# -------------------------------------------------------------------


def get_arguments():
    """Parse all the arguments provided from the CLI.

    Returns:
      A list of parsed arguments.
    """
    parser = argparse.ArgumentParser(description="Flow Diffusion")
    parser.add_argument("--fine-tune", default=False)
    parser.add_argument("--set-start", default=False)
    parser.add_argument("--start-step", default=0, type=int)
    parser.add_argument("--img-dir", type=str, default=IMGSHOT_DIR,
                        help="Where to save images of the model.")
    parser.add_argument("--num-workers", default=CFG["NUM_WORKERS"])
    parser.add_argument("--final-step", type=int, default=int(NUM_STEPS_PER_EPOCH * CFG["MAX_EPOCH"]),
                        help="Number of training steps.")
    parser.add_argument("--gpu", default=CFG["GPU"],
                        help="choose gpu device.")
    parser.add_argument('--print-freq', '-p', default=10, type=int,
                        metavar='N', help='print frequency')
    parser.add_argument('--save-img-freq', default=500, type=int,
                        metavar='N', help='save image frequency')
    parser.add_argument('--save-vid-freq', default=CFG["SAVE_VID_EVERY"], type=int)
    parser.add_argument('--sample-vid-freq', default=CFG["SAMPLE_VID_EVERY"], type=int)
    parser.add_argument("--batch-size", type=int, default=CFG["BATCH_SIZE"],
                        help="Number of images sent to the network in one step.")
    parser.add_argument("--input-size", type=str, default=CFG["INPUT_SIZE"],
                        help="Comma-separated string with height and width of images.")
    parser.add_argument("--n-frames", default=CFG["N_FRAMES"])
    parser.add_argument("--learning-rate", type=float, default=CFG["LEARNING_RATE"],
                        help="Base learning rate for training with polynomial decay.")
    parser.add_argument("--random-seed", type=int, default=CFG["RANDOM_SEED"],
                        help="Random seed to have reproducible results.")
    parser.add_argument("--restore-from", default=CFG["RESTORE_FROM"])
    parser.add_argument("--save-pred-every", type=int, default=SAVE_MODEL_EVERY,
                        help="Save checkpoint every often.")
    parser.add_argument("--update-pred-every", type=int, default=CFG["UPDATE_MODEL_EVERY"])
    parser.add_argument("--snapshot-dir", type=str, default=SNAPSHOT_DIR,
                        help="Where to save snapshots of the model.")
    parser.add_argument("--fp16", default=False)
    parser.add_argument("--save_NII_dir", default=CFG["SAVE_NII_DIR"])
    parser.add_argument("--soft-dtw-enable", action="store_true", default=CFG["SOFT_DTW_ENABLE"],
                        help="Enable Soft-DTW phase loss using warped RV mask.")
    parser.add_argument("--soft-dtw-weight", type=float, default=CFG["SOFT_DTW_WEIGHT"],
                        help="Weight for Soft-DTW phase loss.")
    parser.add_argument("--soft-dtw-gamma", type=float, default=CFG["SOFT_DTW_GAMMA"],
                        help="Soft-DTW gamma (smoothness).")
    parser.add_argument("--soft-dtw-steps", type=int, default=CFG["SOFT_DTW_STEPS"],
                        help="ODE steps for flow prediction in Soft-DTW.")
    parser.add_argument("--soft-dtw-batch", type=int, default=CFG["SOFT_DTW_BATCH"],
                        help="Batch size used for Soft-DTW loss (subset of batch).")
    parser.add_argument("--soft-dtw-window", type=int, default=CFG["SOFT_DTW_WINDOW"],
                        help="Window size around ES for Soft-DTW (0 means full sequence).")
    parser.add_argument("--soft-dtw-image", action="store_true", default=CFG["SOFT_DTW_IMAGE"],
                        help="Use image-space Soft-DTW (motion ROI) instead of segmentation masks.")
    parser.add_argument("--soft-dtw-roi-topk", type=float, default=CFG["SOFT_DTW_ROI_TOPK"],
                        help="Top-k ratio for motion-energy ROI mask.")
    parser.add_argument("--soft-dtw-warmup-steps", type=int, default=CFG["SOFT_DTW_WARMUP_STEPS"],
                        help="Number of steps before enabling Soft-DTW.")
    parser.add_argument("--soft-dtw-every", type=int, default=CFG["SOFT_DTW_EVERY"],
                        help="Compute Soft-DTW every N steps (0 means always).")
    parser.add_argument("--soft-dtw-mask-dir", type=str, default=CFG["SOFT_DTW_MASK_DIR"],
                        help="Seg cache dir for RV mask.")
    parser.add_argument("--soft-dtw-transform-cache", type=str, default=CFG["SOFT_DTW_TRANSFORM_CACHE"],
                        help="Transform cache for mapping masks to training space.")
    parser.add_argument("--soft-dtw-require-seg", action="store_true", default=CFG["SOFT_DTW_REQUIRE_SEG"],
                        help="Filter dataset to only pids with seg cache (required for Soft-DTW).")
    parser.add_argument("--soft-dtw-use-nnunet", action="store_true", default=CFG["SOFT_DTW_USE_NNUNET"],
                        help="Use nnUNet inference + max CC to build RV masks for Soft-DTW.")
    parser.add_argument("--nnunet-model-folder", type=str, default=CFG["NNUNET_MODEL_FOLDER"],
                        help="nnUNet trained model folder for teacher inference.")
    parser.add_argument("--nnunet-fold", type=int, default=CFG["NNUNET_FOLD"],
                        help="nnUNet fold index to load.")
    parser.add_argument("--nnunet-ckpt-name", type=str, default=CFG["NNUNET_CKPT_NAME"],
                        help="nnUNet checkpoint name to load.")
    parser.add_argument("--save-phase-nii", action="store_true", default=CFG["SAVE_PHASE_NII"],
                        help="Save RV GT/pred masks used in phase loss as NIfTI.")
    parser.add_argument("--phase-nii-dir", type=str, default=CFG["PHASE_NII_DIR"],
                        help="Output dir for phase loss debug NIfTI.")
    parser.add_argument("--wandb", action="store_true", default=CFG["WANDB_ENABLE"],
                        help="Enable Weights & Biases logging.")
    parser.add_argument("--wandb-project", type=str, default=CFG["WANDB_PROJECT"],
                        help="W&B project name.")
    parser.add_argument("--wandb-group", type=str, default=CFG["WANDB_GROUP"],
                        help="W&B group name.")
    parser.add_argument("--wandb-name", type=str, default="",
                        help="W&B run name (optional).")

    
    return parser.parse_args()


args = get_arguments()


def sample_img(rec_img_batch, idx=0):
    rec_img = rec_img_batch[idx].permute(1, 2, 0).data.cpu().numpy().copy()
    rec_img += np.array(MEAN)/255.0
    rec_img[rec_img < 0] = 0
    rec_img[rec_img > 1] = 1
    rec_img *= 255
    return np.array(rec_img, np.uint8)




def load_split_pids(split_json_path, split_key="train"):
    """
    读 mr_ecg_split.json，拿指定 split (train/val/test) 里出现过的 pid 列表
    返回一个 set[str]，比如 {"1461465", "9203312", ...}
    """
    split_json_path = Path(split_json_path)
    with open(split_json_path, "r") as f:
        split = json.load(f)

    file_list = split[split_key]  # e.g. list of MR_*.pt full paths

    pids = set()
    for fullpath in file_list:
        name = Path(fullpath).name        # "MR_1461465_foo.pt"
        assert name.startswith("MR_"), f"unexpected file name {name}"
        rest = name[len("MR_"):]          # "1461465_foo.pt"
        pid  = rest.split("_", 1)[0]      # "1461465"
        pids.add(pid)

    return sorted(pids)




def main():
    """Create the model and start the training."""

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    cudnn.enabled = True
    cudnn.benchmark = True
    setup_seed(args.random_seed)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    print(f"[device] main={device}")

    os.makedirs(args.snapshot_dir, exist_ok=True)
    os.makedirs(args.img_dir, exist_ok=True)
    os.makedirs(VIDSHOT_DIR, exist_ok=True)
    os.makedirs(SAMPLE_DIR, exist_ok=True)

    log_path = os.path.join(
        args.snapshot_dir,
        "B" + format(args.batch_size, "04d") + "E" + format(CFG["MAX_EPOCH"], "04d") + ".log"
    )
    sys.stdout = Logger(log_path, sys.stdout)

    print(CFG["ROOT_DIR"])
    print("update saved model every:", args.update_pred_every)
    print("save model every:", args.save_pred_every)
    print("save video every:", args.save_vid_freq)
    print("sample video every:", args.sample_vid_freq)
    print(POSTFIX)
    print("RESTORE_FROM", args.restore_from)
    print("num examples per epoch:", CFG["NUM_EXAMPLES_PER_EPOCH"])
    print("max epoch:", CFG["MAX_EPOCH"])
    print("image size, num frames:", args.input_size, args.n_frames)
    print("epoch milestones:", CFG["EPOCH_MILESTONES"])
    print("split train test:", SPLIT_TRAIN_TEST)
    print("frame sampling:", FRAME_SAMPLING)
    print("only use flow loss:", ONLY_USE_FLOW)
    print("null_cond_prob:", NULL_COND_PROB)
    print("use residual flow:", USE_RESIDUAL_FLOW)
    print("soft_dtw_enable:", args.soft_dtw_enable, "soft_dtw_weight:", args.soft_dtw_weight,
          "soft_dtw_gamma:", args.soft_dtw_gamma, "soft_dtw_steps:", args.soft_dtw_steps,
          "soft_dtw_batch:", args.soft_dtw_batch, "soft_dtw_window:", args.soft_dtw_window,
          "soft_dtw_warmup_steps:", args.soft_dtw_warmup_steps, "soft_dtw_every:", args.soft_dtw_every,
          "soft_dtw_image:", args.soft_dtw_image, "soft_dtw_roi_topk:", args.soft_dtw_roi_topk)
    print("soft_dtw_require_seg:", args.soft_dtw_require_seg)
    print("soft_dtw_use_nnunet:", args.soft_dtw_use_nnunet)
    if args.save_phase_nii:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.phase_nii_dir = os.path.join(args.phase_nii_dir, ts)
    print("save_phase_nii:", args.save_phase_nii, "phase_nii_dir:", args.phase_nii_dir)

    model = FlowDiffusion(lr=args.learning_rate,
                          is_train=True,
                        #   img_size=INPUT_SIZE//4,
                          img_size=args.input_size,
                          num_frames=args.n_frames,
                          null_cond_prob=NULL_COND_PROB,
                          sampling_timesteps=1000,
                          only_use_flow=ONLY_USE_FLOW,
                          use_residual_flow=USE_RESIDUAL_FLOW,
                          config_pth=CFG["CONFIG_PTH"],
                          pretrained_pth=CFG["AE_RESTORE_FROM"],
                          flow_ckpt_path=CFG["FLOW_CKPT_PATH"],
                          soft_dtw_enable=args.soft_dtw_enable,
                          soft_dtw_weight=args.soft_dtw_weight,
                          soft_dtw_gamma=args.soft_dtw_gamma,
                          soft_dtw_steps=args.soft_dtw_steps,
                          soft_dtw_batch=args.soft_dtw_batch,
                          soft_dtw_window=args.soft_dtw_window,
                          soft_dtw_mask_dir=args.soft_dtw_mask_dir,
                          soft_dtw_transform_cache=args.soft_dtw_transform_cache,
                          soft_dtw_image=args.soft_dtw_image,
                          soft_dtw_roi_topk=args.soft_dtw_roi_topk,
                          save_phase_nii=args.save_phase_nii,
                          phase_nii_dir=args.phase_nii_dir)
    model.to(device)

    if args.soft_dtw_enable and args.soft_dtw_use_nnunet:
        nnunet_device = device
        predictor = nnUNetPredictor(
            tile_step_size=0.5,
            use_gaussian=True,
            use_mirroring=False,
            perform_everything_on_device=(nnunet_device.type == "cuda"),
            device=nnunet_device,
        )
        predictor.initialize_from_trained_model_folder(
            args.nnunet_model_folder,
            (args.nnunet_fold,),
            checkpoint_name=args.nnunet_ckpt_name,
        )
        seg_net = predictor.network.to(nnunet_device)
        nnunet_patch_size = tuple(predictor.configuration_manager.patch_size)
        model.set_seg_net(seg_net, nnunet_patch_size)
        print("Loaded nnUNet successfully:", seg_net.__class__.__name__)
        print("nnUNet patch_size:", nnunet_patch_size)
        print(f"[device] seg_net={next(seg_net.parameters()).device}")

    # Not set model to be train mode! Because pretrained flow autoenc need to be eval

    if args.fine_tune:
        pass
    elif args.restore_from:
        if os.path.isfile(args.restore_from):
            print("=> loading checkpoint '{}'".format(args.restore_from))
            checkpoint = torch.load(args.restore_from)
            if args.set_start:
                args.start_step = int(math.ceil(checkpoint['example'] / args.batch_size))
            model_ckpt = model.flowmatch.state_dict()
            for name, _ in model_ckpt.items():
                model_ckpt[name].copy_(checkpoint['diffusion'][name])
            model.flowmatch.load_state_dict(model_ckpt)
            print("=> loaded checkpoint '{}'".format(args.restore_from))
            if "optimizer_diff" in list(checkpoint.keys()):
                model.optimizer_diff.load_state_dict(checkpoint['optimizer_diff'])
        else:
            print("=> no checkpoint found at '{}'".format(args.restore_from))
    else:
        print("NO checkpoint found!")

    setup_seed(args.random_seed)
    # trainloader = data.DataLoader(MHAD(data_dir=data_dir,
    #                                    image_size=INPUT_SIZE,
    #                                    num_frames=N_FRAMES,
    #                                    color_jitter=True,
    #                                    split_train_test=True,
    #                                    sampling=frame_sampling,
    #                                    mean=MEAN),
    #                               batch_size=args.batch_size,
    #                               shuffle=True, num_workers=args.num_workers,
    #                               pin_memory=True)

    # 1. 读 train/val pid 列表
    train_pids = load_split_pids(CFG["SPLIT_JSON"], split_key="train")
    val_pids   = load_split_pids(CFG["SPLIT_JSON"], split_key="val")

    # 2. 构建 Dataset
    train_set = MRECGFromSingleCache(
        cache_dir=CFG["CACHE_ROOT"],
        z_mode=CFG["Z_MODE"],     # 可按你现在用的z裁剪策略，比如只取前8层
        z_k=CFG["Z_K"],
        enforce_same_pid_only=CFG["ENFORCE_SAME_PID_ONLY"],   # 还是只保留 MR+ECG都存在的
        allow_missing=CFG["ALLOW_MISSING"],
        split_pids=train_pids,       # ★ 只取训练 pid
        seg_cache_dir=args.soft_dtw_mask_dir if (args.soft_dtw_require_seg and not args.soft_dtw_use_nnunet) else None
    )

    val_set = MRECGFromSingleCache(
        cache_dir=CFG["CACHE_ROOT"],
        z_mode=CFG["Z_MODE"],
        z_k=CFG["Z_K"],
        enforce_same_pid_only=CFG["ENFORCE_SAME_PID_ONLY"],
        allow_missing=CFG["ALLOW_MISSING"],
        split_pids=val_pids,          # ★ 只取验证 pid
        seg_cache_dir=args.soft_dtw_mask_dir if (args.soft_dtw_require_seg and not args.soft_dtw_use_nnunet) else None
    )




    trainloader = data.DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                             num_workers=args.num_workers, pin_memory=True)

    batch_time = AverageMeter()
    data_time = AverageMeter()

    losses = AverageMeter()
    losses_rec = AverageMeter()
    losses_warp = AverageMeter()

    cnt = 0
    actual_step = args.start_step
    start_epoch = int(math.ceil((args.start_step * args.batch_size)/CFG["NUM_EXAMPLES_PER_EPOCH"]))
    epoch_cnt = start_epoch

    scheduler = MultiStepLR(model.optimizer_diff, CFG["EPOCH_MILESTONES"], gamma=0.1, last_epoch=start_epoch - 1)
    print("epoch %d, lr= %.7f" % (epoch_cnt, model.optimizer_diff.param_groups[0]["lr"]))
    run_tag = datetime.now().strftime("%Y%m%d_%H%M")   # 如 20251022_0800
    run_dir = os.path.join(args.save_NII_dir, run_tag)
    os.makedirs(run_dir, exist_ok=True)
    print(f"[NII run dir] {run_dir}")

    if args.wandb:
        run_name = args.wandb_name or f"stage2_dtw_{run_tag}"
        wandb.init(
            project=args.wandb_project,
            group=args.wandb_group,
            name=run_name,
            config=vars(args),
        )
    while actual_step < args.final_step:
        iter_end = timeit.default_timer()

        for i_iter, batch in enumerate(trainloader):
            # actual_step = int(args.start_step + cnt)
            # data_time.update(timeit.default_timer() - iter_end)
            iter_start = timeit.default_timer()   # 🔹 开始计时
            actual_step = int(args.start_step + cnt)
            data_time.update(timeit.default_timer() - iter_end)

            real_vids, ref_texts, real_names = batch
            # use first frame of each video as reference frame
            ref_imgs = real_vids[:, :, 0, :, :].clone().detach()
            bs = real_vids.size(0)

            model.set_train_input(ref_img=ref_imgs, real_vid=real_vids, ref_text=ref_texts, real_names=real_names)
            # Warmup & sparsify Soft-DTW
            if args.soft_dtw_enable:
                if actual_step < args.soft_dtw_warmup_steps:
                    model.soft_dtw_weight = 0.0
                else:
                    if args.soft_dtw_every > 0 and (actual_step % args.soft_dtw_every) != 0:
                        model.soft_dtw_weight = 0.0
                    else:
                        model.soft_dtw_weight = args.soft_dtw_weight
            model.optimize_parameters()

            batch_time.update(timeit.default_timer() - iter_end)
            iter_end = timeit.default_timer()


            # 🔹 打印每次 iteration 的耗时（单位：秒）
            iter_duration = timeit.default_timer() - iter_start
            # print(f"[Timing] Iter {actual_step}: {iter_duration:.3f} s")


            losses.update(model.loss, bs)
            losses_rec.update(model.rec_loss, bs)
            losses_warp.update(model.rec_warp_loss, bs)
            phase_loss_val = getattr(model, "phase_loss", None)
            if args.wandb:
                log_data = {
                    "loss": float(model.loss),
                    "loss_rec": float(model.rec_loss),
                    "loss_warp": float(model.rec_warp_loss),
                    "lr": float(model.optimizer_diff.param_groups[0]["lr"]),
                }
                if phase_loss_val is not None:
                    log_data["phase"] = float(phase_loss_val)
                wandb.log(log_data, step=actual_step)

            if actual_step % args.print_freq == 0:
                phase_str = ""
                if phase_loss_val is not None:
                    phase_str = f"\tphase {float(phase_loss_val):.6f}"
                print('iter: [{0}]{1}/{2}\t'
                      'loss {loss.val:.7f} ({loss.avg:.7f})\t'
                      'loss_rec {loss_rec.val:.4f} ({loss_rec.avg:.4f})\t'
                      'loss_warp {loss_warp.val:.4f} ({loss_warp.avg:.4f}){phase}'
                    .format(
                    cnt, actual_step, args.final_step,
                    batch_time=batch_time,
                    data_time=data_time,
                    loss=losses,
                    loss_rec=losses_rec,
                    loss_warp=losses_warp,
                    phase=phase_str,
                ))


            if actual_step % args.save_img_freq == 0 and cnt != 0:
                # try:
                    # 当前步的子目录，如 000500 / 001000 ...
                step_dir = os.path.join(run_dir, f"{actual_step:06d}")
                os.makedirs(step_dir, exist_ok=True)

                # 用当前 batch 的第一个样本做预览
                _ = model.preview_and_save_nii(
                    ref_vol   = ref_imgs,     # (B,D,H,W)
                    real_vid  = real_vids,    # (B,D,T,H,W)
                    ref_text  = ref_texts,    # ECG 张量
                    out_dir   = step_dir,     # 目标目录
                    cond_scale=1.0,
                    name=real_names[0] if isinstance(real_names, (list, tuple)) else real_names
                )
                print(f"[NII saved @ step {actual_step}] {step_dir}/pred.nii.gz  and  {step_dir}/gt.nii.gz")
                # except Exception as e:
                #     print(f"[NII save error @ step {actual_step}] {e}")
            # # null_cond_mask = np.array(model.diffusion.denoise_fn.null_cond_mask.data.cpu().numpy(),
            # #                           dtype=np.uint8)
            # null_cond_mask = None
            # ncm = getattr(model.diffusion.denoise_fn, 'null_cond_mask', None)
            # if ncm is not None:
            #     null_cond_mask = ncm.detach().to('cpu', non_blocking=True).numpy().astype(np.uint8)


            
            # if actual_step % args.save_img_freq == 0:
            #     msk_size = ref_imgs.shape[-1]
            #     save_src_img = sample_img(ref_imgs)
            #     save_tar_img = sample_img(real_vids[:, :, N_FRAMES//2, :, :])
            #     save_real_out_img = sample_img(model.real_out_vid[:, :, N_FRAMES//2, :, :])
            #     save_real_warp_img = sample_img(model.real_warped_vid[:, :, N_FRAMES//2, :, :])
            #     save_fake_out_img = sample_img(model.fake_out_vid[:, :, N_FRAMES//2, :, :])
            #     save_fake_warp_img = sample_img(model.fake_warped_vid[:, :, N_FRAMES//2, :, :])
            #     save_real_grid = grid2fig(model.real_vid_grid[0, :, N_FRAMES//2].permute((1, 2, 0)).data.cpu().numpy(),
            #                               grid_size=32, img_size=msk_size)
            #     save_fake_grid = grid2fig(model.fake_vid_grid[0, :, N_FRAMES//2].permute((1, 2, 0)).data.cpu().numpy(),
            #                               grid_size=32, img_size=msk_size)
            #     save_real_conf = conf2fig(model.real_vid_conf[0, :, N_FRAMES//2])
            #     save_fake_conf = conf2fig(model.fake_vid_conf[0, :, N_FRAMES//2])
            #     new_im = Image.new('RGB', (msk_size * 5, msk_size * 2))
            #     new_im.paste(Image.fromarray(save_src_img, 'RGB'), (0, 0))
            #     new_im.paste(Image.fromarray(save_tar_img, 'RGB'), (0, msk_size))
            #     new_im.paste(Image.fromarray(save_real_out_img, 'RGB'), (msk_size, 0))
            #     new_im.paste(Image.fromarray(save_real_warp_img, 'RGB'), (msk_size, msk_size))
            #     new_im.paste(Image.fromarray(save_fake_out_img, 'RGB'), (msk_size * 2, 0))
            #     new_im.paste(Image.fromarray(save_fake_warp_img, 'RGB'), (msk_size * 2, msk_size))
            #     new_im.paste(Image.fromarray(save_real_grid, 'RGB'), (msk_size * 3, 0))
            #     new_im.paste(Image.fromarray(save_fake_grid, 'RGB'), (msk_size * 3, msk_size))
            #     new_im.paste(Image.fromarray(save_real_conf, 'L'), (msk_size * 4, 0))
            #     new_im.paste(Image.fromarray(save_fake_conf, 'L'), (msk_size * 4, msk_size))
            #     new_im_name = 'B' + format(args.batch_size, "04d") + '_S' + format(actual_step, "06d") \
            #                   + '_' + real_names[0] + "_%d.png" % (null_cond_mask[0])
            #     new_im_file = os.path.join(args.img_dir, new_im_name)
            #     new_im.save(new_im_file)

            # if actual_step % args.save_vid_freq == 0 and cnt != 0:
            #     print("saving video...")
            #     num_frames = real_vids.size(2)
            #     msk_size = ref_imgs.shape[-1]
            #     new_im_arr_list = []
            #     save_src_img = sample_img(ref_imgs)
            #     for nf in range(num_frames):
            #         save_tar_img = sample_img(real_vids[:, :, nf, :, :])
            #         save_real_out_img = sample_img(model.real_out_vid[:, :, nf, :, :])
            #         save_real_warp_img = sample_img(model.real_warped_vid[:, :, nf, :, :])
            #         save_fake_out_img = sample_img(model.fake_out_vid[:, :, nf, :, :])
            #         save_fake_warp_img = sample_img(model.fake_warped_vid[:, :, nf, :, :])
            #         save_real_grid = grid2fig(
            #             model.real_vid_grid[0, :, nf].permute((1, 2, 0)).data.cpu().numpy(),
            #             grid_size=32, img_size=msk_size)
            #         save_fake_grid = grid2fig(
            #             model.fake_vid_grid[0, :, nf].permute((1, 2, 0)).data.cpu().numpy(),
            #             grid_size=32, img_size=msk_size)
            #         save_real_conf = conf2fig(model.real_vid_conf[0, :, nf])
            #         save_fake_conf = conf2fig(model.fake_vid_conf[0, :, nf])
            #         new_im = Image.new('RGB', (msk_size * 5, msk_size * 2))
            #         new_im.paste(Image.fromarray(save_src_img, 'RGB'), (0, 0))
            #         new_im.paste(Image.fromarray(save_tar_img, 'RGB'), (0, msk_size))
            #         new_im.paste(Image.fromarray(save_real_out_img, 'RGB'), (msk_size, 0))
            #         new_im.paste(Image.fromarray(save_real_warp_img, 'RGB'), (msk_size, msk_size))
            #         new_im.paste(Image.fromarray(save_fake_out_img, 'RGB'), (msk_size * 2, 0))
            #         new_im.paste(Image.fromarray(save_fake_warp_img, 'RGB'), (msk_size * 2, msk_size))
            #         new_im.paste(Image.fromarray(save_real_grid, 'RGB'), (msk_size * 3, 0))
            #         new_im.paste(Image.fromarray(save_fake_grid, 'RGB'), (msk_size * 3, msk_size))
            #         new_im.paste(Image.fromarray(save_real_conf, 'L'), (msk_size * 4, 0))
            #         new_im.paste(Image.fromarray(save_fake_conf, 'L'), (msk_size * 4, msk_size))
            #         new_im_arr = np.array(new_im)
            #         new_im_arr_list.append(new_im_arr)
            #     new_vid_name = 'B' + format(args.batch_size, "04d") + '_S' + format(actual_step, "06d") \
            #                     + '_' + real_names[0] + "_%d.gif" % (null_cond_mask[0])
            #     new_vid_file = os.path.join(VIDSHOT_DIR, new_vid_name)
            #     imageio.mimsave(new_vid_file, new_im_arr_list)

            # # sampling
            # if actual_step % args.sample_vid_freq == 0 and cnt != 0:
            #     print("sampling video...")
            #     model.set_sample_input(sample_img=ref_imgs[0].unsqueeze(dim=0),
            #                            sample_text=[ref_texts[0]])
            #     model.sample_one_video(cond_scale=1.0)
            #     num_frames = real_vids.size(2)
            #     msk_size = ref_imgs.shape[-1]
            #     new_im_arr_list = []
            #     save_src_img = sample_img(ref_imgs)
            #     for nf in range(num_frames):
            #         save_tar_img = sample_img(real_vids[:, :, nf, :, :])
            #         save_real_out_img = sample_img(model.real_out_vid[:, :, nf, :, :])
            #         save_real_warp_img = sample_img(model.real_warped_vid[:, :, nf, :, :])
            #         save_sample_out_img = sample_img(model.sample_out_vid[:, :, nf, :, :])
            #         save_sample_warp_img = sample_img(model.sample_warped_vid[:, :, nf, :, :])
            #         save_real_grid = grid2fig(
            #             model.real_vid_grid[0, :, nf].permute((1, 2, 0)).data.cpu().numpy(),
            #             grid_size=32, img_size=msk_size)
            #         save_fake_grid = grid2fig(
            #             model.sample_vid_grid[0, :, nf].permute((1, 2, 0)).data.cpu().numpy(),
            #             grid_size=32, img_size=msk_size)
            #         save_real_conf = conf2fig(model.real_vid_conf[0, :, nf])
            #         save_fake_conf = conf2fig(model.fake_vid_conf[0, :, nf])
            #         new_im = Image.new('RGB', (msk_size * 5, msk_size * 2))
            #         new_im.paste(Image.fromarray(save_src_img, 'RGB'), (0, 0))
            #         new_im.paste(Image.fromarray(save_tar_img, 'RGB'), (0, msk_size))
            #         new_im.paste(Image.fromarray(save_real_out_img, 'RGB'), (msk_size, 0))
            #         new_im.paste(Image.fromarray(save_real_warp_img, 'RGB'), (msk_size, msk_size))
            #         new_im.paste(Image.fromarray(save_sample_out_img, 'RGB'), (msk_size * 2, 0))
            #         new_im.paste(Image.fromarray(save_sample_warp_img, 'RGB'), (msk_size * 2, msk_size))
            #         new_im.paste(Image.fromarray(save_real_grid, 'RGB'), (msk_size * 3, 0))
            #         new_im.paste(Image.fromarray(save_fake_grid, 'RGB'), (msk_size * 3, msk_size))
            #         new_im.paste(Image.fromarray(save_real_conf, 'L'), (msk_size * 4, 0))
            #         new_im.paste(Image.fromarray(save_fake_conf, 'L'), (msk_size * 4, msk_size))
            #         new_im_arr = np.array(new_im)
            #         new_im_arr_list.append(new_im_arr)
            #     new_vid_name = 'B' + format(args.batch_size, "04d") + '_S' + format(actual_step, "06d") \
            #                     + '_' + real_names[0] + ".gif"
            #     new_vid_file = os.path.join(SAMPLE_DIR, new_vid_name)
            #     imageio.mimsave(new_vid_file, new_im_arr_list)

            # save model at i-th step
            if actual_step % args.save_pred_every == 0 and cnt != 0:
                print('taking snapshot ...')
                torch.save({'example': actual_step * args.batch_size,
                            'flowmatch': model.flowmatch.state_dict(),
                            'optimizer_diff': model.optimizer_diff.state_dict()},
                           osp.join(args.snapshot_dir,
                                    'flowdiff_' + format(args.batch_size, "04d") + '_S' + format(actual_step, "06d") + '.pth'))

            # update saved model
            if actual_step % args.update_pred_every == 0 and cnt != 0:
                print('updating saved snapshot ...')
                torch.save({'example': actual_step * args.batch_size,
                            'flowmatch': model.flowmatch.state_dict(),
                            'optimizer_diff': model.optimizer_diff.state_dict()},
                           osp.join(args.snapshot_dir, 'flowdiff.pth'))

            if actual_step >= args.final_step:
                break

            cnt += 1

        scheduler.step()
        epoch_cnt += 1
        print("epoch %d, lr= %.7f" % (epoch_cnt, model.optimizer_diff.param_groups[0]["lr"]))

    print('save the final model ...')
    torch.save({'example': actual_step * args.batch_size,
                'flowmatch': model.flowmatch.state_dict(),
                'optimizer_diff': model.optimizer_diff.state_dict()},
               osp.join(args.snapshot_dir,
                        'flowdiff_' + format(args.batch_size, "04d") + '_S' + format(actual_step, "06d") + '.pth'))
    end = timeit.default_timer()
    print(end - start, 'seconds')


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


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


if __name__ == '__main__':
    main()

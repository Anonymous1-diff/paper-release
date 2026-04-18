# UKBB stage1 training entry
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import os
import sys
import math
import yaml
from argparse import ArgumentParser
from shutil import copy
import json

from paper_ukbb.stage1_dataset import MRPairDatasetFromZTHWCache,MRPairDatasetFromList, MRPairWithSegDatasetFromList
from stage1_core.modules.generator import NII_Generator
from stage1_core.modules.bg_motion_predictor import BGMotionPredictor
from stage1_core.modules.region_predictor import RegionPredictor
from stage1_core.modules.avd_network import AVDNetwork

import torch
import torch.backends.cudnn as cudnn
import numpy as np
import random

from stage1_core.train import train


class Logger(object):
    def __init__(self, filename='default.log', stream=sys.stdout):
        self.terminal = stream
        self.log = open(filename, 'w')

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        pass


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


if __name__ == "__main__":
    cudnn.enabled = True
    cudnn.benchmark = True

    if sys.version_info[0] < 3:
        raise Exception("You must use Python 3 or higher. Recommended version is Python 3.7")

    parser = ArgumentParser()
    parser.add_argument("--postfix", default="")
    parser.add_argument("--random-seed", default=1234)
    parser.add_argument("--set-start", default=False)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--config",
                        default="paper_configs/Nii.yaml",
                        help="path to config")
    parser.add_argument("--mode", default="train", choices=["train"])
    parser.add_argument("--log_dir",
                        default='./seg_adn_image_NIIMM/log',
                        help="path to log into")
    # parser.add_argument("--checkpoint", # use the pretrained Taichi model provided by Snap
    #                     default="./RegionMM/taichi256.pth",
    parser.add_argument("--checkpoint", # use the pretrained Taichi model provided by Snap
                        default=None,    
                        help="path to checkpoint to restore")
    parser.add_argument("--device_ids", default="0", type=lambda x: list(map(int, x.split(','))),
                        help="Names of the devices comma separated.")
    parser.add_argument("--split-json", default="dataset/NII/mr_ecg_split.json")
    parser.add_argument("--seg-cache-root", default="data/ukbb/matched_seg/seg")
    parser.add_argument("--verbose", dest="verbose", default=False, help="Print model architecture")
    parser.set_defaults(verbose=False)

    opt = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = opt.gpu
    setup_seed(opt.random_seed)

    with open(opt.config) as f:
        config = yaml.safe_load(f)

    log_dir = os.path.join(opt.log_dir, os.path.basename(opt.config).split('.')[0]+opt.postfix)
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    if not os.path.exists(os.path.join(log_dir, os.path.basename(opt.config))):
        copy(opt.config, log_dir)

    # the directory to save checkpoints
    config["snapshots"] = os.path.join(log_dir, 'snapshots'+opt.postfix)
    os.makedirs(config["snapshots"], exist_ok=True)
    # the directory to save images of training results
    config["imgshots"] = os.path.join(log_dir, 'imgshots'+opt.postfix)
    os.makedirs(config["imgshots"], exist_ok=True)
    config["set_start"] = opt.set_start
    log_txt = os.path.join(log_dir,
                           "B"+format(config['train_params']['batch_size'], "04d")+
                           "E"+format(config['train_params']['max_epochs'], "04d")+".log")
    sys.stdout = Logger(log_txt, sys.stdout)

    print("postfix:", opt.postfix)
    print("checkpoint:", opt.checkpoint)
    print("batch size:", config['train_params']['batch_size'])

    # generator = Generator(num_regions=config['model_params']['num_regions'],
    #                       num_channels=config['model_params']['num_channels'],
    #                       revert_axis_swap=config['model_params']['revert_axis_swap'],
    #                       **config['model_params']['generator_params'])
    # generator = NII_Generator(num_regions=config['model_params']['num_regions'],
    #                       num_channels=config['model_params']['num_channels'],
    #                       revert_axis_swap=config['model_params']['revert_axis_swap'],
    #                       **config['model_params']['generator_params'])
    # === 构造 Generator：关闭内部flow预测，打开强度残差 ===
    generator = NII_Generator(
        num_regions   = config['model_params']['num_regions'],
        num_channels  = config['model_params']['num_channels'],
        revert_axis_swap = config['model_params']['revert_axis_swap'],
        # use_internal_flow = False,                  # ★ 关键：不用内部flow
        # intensity_residual = True,                  # 建议开
        **config['model_params']['generator_params']
    ).cuda()

    if torch.cuda.is_available():
        generator.to(opt.device_ids[0])
    if opt.verbose:
        print(generator)

    region_predictor = RegionPredictor(num_regions=config['model_params']['num_regions'],
                                       num_channels=config['model_params']['num_channels'],
                                       estimate_affine=config['model_params']['estimate_affine'],
                                       **config['model_params']['region_predictor_params'])

    if torch.cuda.is_available():
        region_predictor.to(opt.device_ids[0])

    if opt.verbose:
        print(region_predictor)

    bg_predictor = BGMotionPredictor(num_channels=config['model_params']['num_channels'],
                                     **config['model_params']['bg_predictor_params'])
    if torch.cuda.is_available():
        bg_predictor.to(opt.device_ids[0])
    if opt.verbose:
        print(bg_predictor)

    avd_network = AVDNetwork(num_regions=config['model_params']['num_regions'],
                             **config['model_params']['avd_network_params'])
    if torch.cuda.is_available():
        avd_network.to(opt.device_ids[0])
    if opt.verbose:
        print(avd_network)


    # dataset = MRPairDatasetFromZTHWCache(
    #     cache_dir="./NIIcache",
    #     channels=11,
    #     num_frames=11,
    #     truncate_z=8,   # 👈 截成偶数层，比如10
    # )



    # train_set = MRPairDatasetFromZTHWCache(
    #     cache_dir="./NIIcache",
    #     channels=11,
    #     num_frames=11,
    #     truncate_z=8,   # 👈 截成偶数层，比如10
    # )

    with open(opt.split_json, "r") as f:
        split = json.load(f)

    # # 不拿seg
    # train_set = MRPairDatasetFromList(split["train"], truncate_z=8, num_frames=11)
    # val_set   = MRPairDatasetFromList(split["val"],   truncate_z=8, num_frames=11)
    # test_set  = MRPairDatasetFromList(split["test"],  truncate_z=8, num_frames=11)

    seg_cache_root = opt.seg_cache_root

    train_set = MRPairWithSegDatasetFromList(
        split["train"],
        seg_cache_root=seg_cache_root,
        truncate_z=8,
        num_frames=11
    )
    
    val_set   = MRPairWithSegDatasetFromList(
        split["val"],
        seg_cache_root=seg_cache_root,
        truncate_z=8,
        num_frames=11
    )
    test_set  = MRPairWithSegDatasetFromList(
        split["test"],
        seg_cache_root=seg_cache_root,
        truncate_z=8,
        num_frames=11
    )
    print(len(train_set), len(val_set), len(test_set))

    config["num_example_per_epoch"] = config['train_params']['num_repeats'] * len(train_set)
    config["num_step_per_epoch"] = math.ceil(config["num_example_per_epoch"]/float(config['train_params']['batch_size']))
    config["save_ckpt_freq"] = config["num_step_per_epoch"] * (config['train_params']['max_epochs'] // 10)
    # config["save_ckpt_freq"]  =1
    # save 10 checkpoints in total
    print("save ckpt freq:", config["save_ckpt_freq"])

    print("Training...")
    train(config, generator, region_predictor, bg_predictor, opt.checkpoint, log_dir, train_set, opt.device_ids)

# ------------------------------------------------------------------------------
# Author: Xiao Guo (guoxia11@msu.edu)
# CVPR2023: Hierarchical Fine-Grained Image Forgery Detection and Localization
# ------------------------------------------------------------------------------

import math
import os
import argparse

_gpu_parser = argparse.ArgumentParser(add_help=False)
_gpu_parser.add_argument('--gpus', type=str, default='0,1,2,3,4,5,6')
_gpu_args, _ = _gpu_parser.parse_known_args()
os.environ['CUDA_VISIBLE_DEVICES'] = _gpu_args.gpus

from utils.utils import *
from utils.custom_loss import IsolatingLossFunction, load_center_radius
from IMD_dataloader import train_dataset_loader_init, infer_dataset_loader_init, eval_dataset_loader_init
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from models.seg_hrnet import get_seg_model
from models.seg_hrnet_config import get_cfg_defaults
from models.NLCDetection_base import NLCDetection
from sklearn import metrics
from sklearn.metrics import roc_auc_score

import os
import sys
import json
import time
import torch
torch.multiprocessing.set_sharing_strategy('file_system')
import torch.nn as nn
import argparse
import subprocess
import numpy as np

device = torch.device('cuda:0')
device_ids = [0]


def config(args):
    '''Set up input configurations.'''
    args.crop_size = [args.crop_size, args.crop_size]
    global device_ids
    device_ids = list(range(len(args.gpus.split(','))))
    print(f'GPUs: {args.gpus} -> DataParallel over {len(device_ids)} device(s).')

    args.save_dir = os.path.join('runs', args.exp_name or f'lr_{args.learning_rate}_{args.loss_type}')
    FENet_dir, SegNet_dir = os.path.join(args.save_dir, 'HRNet'), os.path.join(args.save_dir, 'NLCDetection')

    old_cfg = os.path.join(args.save_dir, 'config.json')
    if os.path.isfile(old_cfg):
        with open(old_cfg) as f:
            old_backbone = json.load(f).get('backbone', 'w18_small_v2')
        if old_backbone != args.backbone:
            sys.exit(f'{args.save_dir} was trained with --backbone {old_backbone}, not {args.backbone}. '
                     f'Use another --exp_name.')

    print(f'Backbone: HRNet {args.backbone}.')
    FENet  = get_seg_model(get_cfg_defaults(args.backbone)).to(device)
    SegNet = NLCDetection(args).to(device)
    FENet  = nn.DataParallel(FENet, device_ids=device_ids)
    SegNet = nn.DataParallel(SegNet, device_ids=device_ids)

    make_folder(args.save_dir)
    make_folder(FENet_dir)
    make_folder(SegNet_dir)
    writer = SummaryWriter(os.path.join(args.save_dir, 'tb_logs'))
    return args, writer, FENet, SegNet, FENet_dir, SegNet_dir


class Tee:
    def __init__(self, path, stream):
        self.file, self.stream = open(path, 'a', buffering=1), stream

    def write(self, data):
        self.stream.write(data)
        self.file.write(data)

    def flush(self):
        self.stream.flush()
        self.file.flush()


def save_run_config(args):
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
        dirty = bool(subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no'], text=True).strip())
    except Exception:
        commit, dirty = 'unknown', None
    cfg = dict(vars(args), git_commit=commit, git_dirty=dirty, command=' '.join(sys.argv),
               hrnet_cfg=get_cfg_defaults(args.backbone))
    with open(os.path.join(args.save_dir, 'config.json'), 'w') as f:
        json.dump(cfg, f, indent=2, default=str)


def save_weight(FENet, SegNet, FENet_dir, SegNet_dir, optimizer, iter_num):
    torch.save({'model': FENet.state_dict(), 'optimizer': optimizer.state_dict()},
               os.path.join(FENet_dir, f'{iter_num}.pth'))
    torch.save({'model': SegNet.state_dict(), 'optimizer': optimizer.state_dict()},
               os.path.join(SegNet_dir, f'{iter_num}.pth'))


def restore_weight(FENet, SegNet, optimizer, FENet_dir, SegNet_dir):
    last_iter = findLastCheckpoint(save_dir=SegNet_dir)
    if last_iter == 0:
        return 0
    FENet  = restore_weight_helper(FENet,  FENet_dir,  last_iter)
    SegNet = restore_weight_helper(SegNet, SegNet_dir, last_iter)
    state = torch.load(os.path.join(SegNet_dir, f'{last_iter}.pth'), map_location='cuda:0')
    optimizer.load_state_dict(state['optimizer'])
    print(f'Resumed from iteration {last_iter}.')
    return last_iter


def validation(args, FENet, SegNet, writer, iter_num):
    val_data_loader = infer_dataset_loader_init(args, shuffle=False, bs=args.val_bs)
    mask_GT_lst, mask_pred_lst, mask_scr_lst = [], [], []

    FENet.eval()
    SegNet.eval()
    with torch.no_grad():
        for step, val_data in enumerate(tqdm(val_data_loader, desc='val')):
            if args.debug_mode and step % 50 != 0:
                continue
            image, masks, cls0, cls1, cls2, cls3, img_names = val_data
            image, mask1 = image.to(device), masks[0].to(device)
            output = FENet(image)
            _, _, _, _, mask_binary, _, _, _, _ = SegNet(output, image)
            pred_mask = (mask_binary > 0.5).float()

            if step == 0:
                viz_log(args, mask1, pred_mask, image, iter_num, step, mode='val')

            mask_GT_lst.extend(mask1.cpu().numpy().reshape(-1)[::args.val_pixel_stride])
            mask_pred_lst.extend(pred_mask.cpu().numpy().reshape(-1)[::args.val_pixel_stride])
            mask_scr_lst.extend(mask_binary.cpu().numpy().reshape(-1)[::args.val_pixel_stride])
    FENet.train()
    SegNet.train()

    auc = roc_auc_score(mask_GT_lst, mask_scr_lst) if len(set(mask_GT_lst)) > 1 else float('nan')
    f1 = metrics.f1_score(mask_GT_lst, mask_pred_lst, average='macro')
    print(f'[val @ {iter_num}] pixel AUC: {auc:.4f}, macro F1: {f1:.4f}')
    writer.add_scalar('Val/pixel_AUC', auc, iter_num)
    writer.add_scalar('Val/macro_F1', f1, iter_num)
    with open(os.path.join(args.save_dir, 'val_log.csv'), 'a') as f:
        f.write(f'{iter_num},heldout,{auc:.6f},{f1:.6f}\n')
    return auc, f1


TEST_SETS = {'columbia': 0, 'coverage': 1, 'casia': 2, 'nist16': 3, 'imd2020': 4}


def benco_validation(args, FENet, SegNet, writer, iter_num):
    import copy
    import torch.nn.functional as F
    from utils.benco_metric import benco_f1, benco_auc
    bargs = copy.copy(args)
    bargs.benco_gt = True
    FENet.eval()
    SegNet.eval()
    results = {}
    with torch.no_grad():
        for name in args.val_sets:
            loader, _ = eval_dataset_loader_init(bargs, TEST_SETS[name])
            f1s, aucs = [], []
            for step, (image, mask, cls, image_names) in enumerate(tqdm(loader, desc=name + '@benco')):
                image = image.to(device)
                gt = mask[0].reshape(mask.shape[-2:]).float().to(device)
                if args.benco_mode == 'resize':
                    h, w = args.crop_size
                    x = F.interpolate(image, size=(h, w), mode='bilinear', align_corners=False)
                    _, _, _, _, mask_binary, _, _, _, _ = SegNet(FENet(x), x)
                    prob = mask_binary[0]
                    gt = F.interpolate(gt[None, None], size=(h, w), mode='nearest')[0, 0]
                else:
                    raise ValueError('--benco_mode full needs the whole-image decoder (branch train-recipe-w18-mvss-native512)')
                if gt.sum() == 0:
                    continue
                f1s.append(benco_f1(prob, gt))
                aucs.append(benco_auc(prob, gt))
                if args.debug_mode and step == 4:
                    break
            auc_m, f1_m = float(np.mean(aucs)), float(np.mean(f1s))
            results[name + '@benco'] = (auc_m, f1_m)
            print(f'[{name}@benco @ {iter_num}] AUC: {auc_m:.4f}, F1: {f1_m:.4f} ({len(aucs)} images, {args.benco_mode})')
            writer.add_scalar(f'Val/{name}_benco_AUC', auc_m, iter_num)
            writer.add_scalar(f'Val/{name}_benco_F1', f1_m, iter_num)
            with open(os.path.join(args.save_dir, 'val_log.csv'), 'a') as f:
                f.write(f'{iter_num},{name}@benco,{auc_m:.6f},{f1_m:.6f}\n')
    return results


def pick_checkpoint(args, SegNet_dir):
    if args.ckpt_iter == 'last':
        return findLastCheckpoint(save_dir=SegNet_dir)
    return int(args.ckpt_iter)


def evaluate_checkpoint(args, FENet, SegNet, writer, FENet_dir, SegNet_dir):
    it = pick_checkpoint(args, SegNet_dir)
    for net, sub_dir in ((FENet, FENet_dir), (SegNet, SegNet_dir)):
        state = torch.load(os.path.join(sub_dir, f'{it}.pth'), map_location='cuda:0')['model']
        net.load_state_dict(state, strict=True)
    print(f'Evaluating checkpoint {it} (--ckpt_iter {args.ckpt_iter}) on {args.val_sets}.')
    args.save_dir = os.path.join(args.save_dir, 'eval')
    make_folder(args.save_dir)
    results = benco_validation(args, FENet, SegNet, writer, it)
    aucs, f1s = [v[0] for v in results.values()], [v[1] for v in results.values()]
    print(f'[average @ {it}] AUC: {np.mean(aucs):.4f}, F1: {np.mean(f1s):.4f} ({len(results)} test sets)')


def main(args):
    args, writer, FENet, SegNet, FENet_dir, SegNet_dir = config(args)
    sys.stdout = Tee(os.path.join(args.save_dir, 'train.log'), sys.stdout)
    sys.stderr = Tee(os.path.join(args.save_dir, 'train.log'), sys.stderr)
    if args.eval_only:
        evaluate_checkpoint(args, FENet, SegNet, writer, FENet_dir, SegNet_dir)
        return

    train_data_loader = train_dataset_loader_init(args)
    iters_per_epoch = len(train_data_loader)
    if args.val_every_epochs > 0:
        args.val_step = iters_per_epoch * args.val_every_epochs
    if args.val_step <= 0:
        args.val_step = iters_per_epoch // args.val_per_epoch
    save_run_config(args)
    print(f'Training images: {len(train_data_loader.dataset)}, iterations per epoch: {iters_per_epoch}, '
          f'validate + save every {args.val_step} iterations.')

    params = list(FENet.parameters()) + list(SegNet.parameters())
    if args.optimizer == 'sgd':
        optimizer = torch.optim.SGD(params, lr=args.learning_rate, momentum=args.momentum,
                                    weight_decay=args.weight_decay)
    elif args.optimizer == 'adamw':
        optimizer = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.Adam(params, lr=args.learning_rate)
    lr_scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=args.step_factor, min_lr=1e-08,
                                     patience=args.patience)
    start_iter = restore_weight(FENet, SegNet, optimizer, FENet_dir, SegNet_dir)
    if args.lr_step_iters > 0 and args.lr_schedule:
        raise ValueError('use either --lr_step_iters (fixed step decay) or --lr_schedule (plateau), not both')

    BCE_loss = nn.BCELoss(reduction='none').to(device)
    LOSS_MAP = None
    if args.loss_type == 'dm':
        center, radius = load_center_radius(args, FENet, SegNet, train_data_loader,
                                            center_radius_dir=os.path.join(args.save_dir, 'center'))
        LOSS_MAP = IsolatingLossFunction(center, radius).to(device)

    total_iters = args.num_epochs * iters_per_epoch
    if args.cosine_lr and args.poly_lr > 0:
        raise ValueError('use either --cosine_lr or --poly_lr, not both')
    iter_num = start_iter
    FENet.train()
    SegNet.train()
    while iter_num < total_iters:
        epoch = iter_num // iters_per_epoch
        seg_total, seg_correct = 0, 0
        map_loss_sum, mani_lss_sum, natu_lss_sum, binary_map_loss_sum = [0]*4
        loss_1_sum, loss_2_sum, loss_3_sum, loss_4_sum = [0]*4

        for step, train_data in enumerate(train_data_loader):
            image, masks, cls0, cls1, cls2, cls3 = train_data
            mask1, mask2, mask3, mask4 = masks
            image = image.to(device)
            mask1, mask1_balance = class_weight(mask1.to(device), 1)
            mask2, mask2_balance = class_weight(mask2.to(device), 1)
            mask3, mask3_balance = class_weight(mask3.to(device), 1)
            mask4, mask4_balance = class_weight(mask4.to(device), 1)

            # model
            output = FENet(image)
            mask1_fea, mask_32, mask_64, mask_128, mask_binary, out0, out1, out2, out3 = SegNet(output, image)

            loss_binary_map = torch.mean(BCE_loss(mask_binary, mask1.to(torch.float)) * mask1_balance)
            loss_mask_128   = torch.mean(BCE_loss(mask_128, mask2.to(torch.float)) * mask2_balance)
            loss_mask_64    = torch.mean(BCE_loss(mask_64, mask3.to(torch.float)) * mask3_balance)
            loss_mask_32    = torch.mean(BCE_loss(mask_32, mask4.to(torch.float)) * mask4_balance)
            loss = loss_binary_map + loss_mask_128 + loss_mask_64 + loss_mask_32
            loss_manip = loss_nat = torch.tensor(0.0, device=device)
            if LOSS_MAP is not None:
                loss_dm, loss_manip, loss_nat = LOSS_MAP(mask1_fea, mask1)
                loss = loss + loss_dm

            loss_1, loss_2, loss_3, loss_4 = loss_binary_map, loss_mask_128, loss_mask_64, loss_mask_32
            loss_total = composite_obj(args, loss, loss_1, loss_2, loss_3, loss_4, loss_binary_map)

            if args.poly_lr > 0:
                lr_now = args.learning_rate * (1 - iter_num / total_iters) ** args.poly_lr
                for group in optimizer.param_groups:
                    group['lr'] = lr_now
                if iter_num % len(train_data_loader) == 0:
                    print(f'Learning rate {lr_now:.3g} at iteration {iter_num}.')
            if args.cosine_lr:
                ep = iter_num / len(train_data_loader)
                if ep < args.warmup_epochs:
                    lr_now = args.learning_rate * ep / args.warmup_epochs
                else:
                    lr_now = args.min_lr + (args.learning_rate - args.min_lr) * 0.5 * (1. + math.cos(
                        math.pi * (ep - args.warmup_epochs) / (args.num_epochs - args.warmup_epochs)))
                for group in optimizer.param_groups:
                    group['lr'] = lr_now
                if iter_num % len(train_data_loader) == 0:
                    print(f'Learning rate {lr_now:.3g} at iteration {iter_num} (epoch {ep:.1f}).')
            if args.lr_step_iters > 0:
                lr_now = args.learning_rate * args.lr_decay ** (iter_num // args.lr_step_iters)
                for group in optimizer.param_groups:
                    if group['lr'] != lr_now:
                        group['lr'] = lr_now
                        if iter_num % args.lr_step_iters == 0:
                            print(f'Learning rate set to {lr_now:.3g} at iteration {iter_num}.')
            optimizer.zero_grad()
            loss_total.backward()
            optimizer.step()
            iter_num += 1

            pred_mask1 = (mask_binary > 0.5).float()
            seg_correct += (pred_mask1 == mask1).sum().item()
            seg_total   += mask1.numel()
            map_loss_sum += loss.item()
            mani_lss_sum += loss_manip.item()
            natu_lss_sum += loss_nat.item()
            binary_map_loss_sum += loss_binary_map.item()
            loss_1_sum += loss_1.item()
            loss_2_sum += loss_2.item()
            loss_3_sum += loss_3.item()
            loss_4_sum += loss_4.item()

            if iter_num % args.dis_step == 0:
                train_log_dump(args, seg_correct, seg_total, map_loss_sum, mani_lss_sum,
                               natu_lss_sum, binary_map_loss_sum, loss_1_sum, loss_2_sum,
                               loss_3_sum, loss_4_sum, epoch, step, writer, iter_num, lr_scheduler)
                if args.lr_schedule:
                    lr_scheduler.step(composite_obj_step(args, loss_4_sum, map_loss_sum))
                seg_total, seg_correct = 0, 0
                loss_1_sum, loss_2_sum, loss_3_sum, loss_4_sum = [0]*4
                map_loss_sum, mani_lss_sum, natu_lss_sum, binary_map_loss_sum = [0]*4
                viz_log(args, mask1, pred_mask1, image, iter_num, step, mode='train')
                viz_logs_scale(args, iter_num, mask_128, mask_64, mask_32, mask2, mask3, mask4)

            if iter_num % args.val_step == 0 or iter_num == total_iters:
                print(f'...saving iteration {iter_num}.')
                save_weight(FENet, SegNet, FENet_dir, SegNet_dir, optimizer, iter_num)
                if args.heldout_val:
                    validation(args, FENet, SegNet, writer, iter_num)

            if args.debug_mode and step == args.debug_steps - 1:
                print('Debug mode: stopping after a short run.')
                save_weight(FENet, SegNet, FENet_dir, SegNet_dir, optimizer, iter_num)
                if args.heldout_val:
                    validation(args, FENet, SegNet, writer, iter_num)
                return

            if iter_num >= total_iters:
                break

    print(f'Finished {iter_num} iterations ({iter_num / iters_per_epoch:.2f} epochs).')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', type=str, default='0,1,2,3,4,5,6',
                        help='comma-separated GPU indices, e.g. "0,1,2,3,4,5,6,7" or "3".')
    parser.add_argument('-lr', '--learning_rate', type=float, default=1e-4)
    parser.add_argument('--num_epochs', type=int, default=200)
    parser.add_argument('--train_bs', type=int, default=28, help='batch size in the training.')
    parser.add_argument('--val_bs', type=int, default=16, help='batch size in the validation.')
    parser.add_argument('--crop_size', type=int, default=256)
    parser.add_argument('--backbone', type=str, default='w18_small_v2_base', choices=['w18_small_v2', 'w18_small_v2_base'],
                        help='HRNet feature extractor (models/seg_hrnet_config.py)')
    parser.add_argument('--loss_type', type=str, default='bce', choices=['bce', 'dm'],
                        help='loss function types')
    parser.add_argument('--ablation', type=str, default='local', choices=['base', 'fg', 'local', 'full'])
    parser.add_argument('--train_sources', nargs='+', default=['casia2'])
    parser.add_argument('--data_root', type=str, default='./data_train', help='training data root (CASIA2/{Tp,Gt}).')
    parser.add_argument('--exp_name', type=str, default='baseline_mvss', help='run folder name under runs/.')

    parser.add_argument('--dis_step', type=int, default=50, help='print/log every N iterations.')
    parser.add_argument('--val_per_epoch', type=int, default=2, help='save + validate N times per epoch.')
    parser.add_argument('--val_step', type=int, default=0,
                        help='save + validate every N iterations; 0 = derive from --val_per_epoch.')
    parser.add_argument('--heldout_val', action='store_true',
                        help='also score the held-out training images at each validation.')
    parser.add_argument('--num_workers', type=int, default=24, help='data-loading processes for training.')
    parser.add_argument('--test_num_workers', type=int, default=4, help='data-loading processes for test sets.')
    parser.add_argument('--val_pixel_stride', type=int, default=1000, help='pixel subsampling in validation.')
    parser.add_argument('--val_sets', nargs='*', default=sorted(TEST_SETS, key=TEST_SETS.get), choices=sorted(TEST_SETS),
                        help='test sets scored by --eval_only.')
    parser.add_argument('--test_data_dir', type=str, default='./data',
                        help='root of the full test sets (see README / TRAINING_PLAN.md).')

    parser.add_argument('--lr_schedule', action='store_true', help='enable ReduceLROnPlateau.')
    parser.add_argument('--patience', type=int, default=65)
    parser.add_argument('--step_factor', type=float, default=0.95)
    parser.add_argument('--lr_step_iters', type=int, default=0,
                        help='fixed step decay: multiply lr by --lr_decay every N iterations; 0 = off.')
    parser.add_argument('--lr_decay', type=float, default=0.5, help='factor for --lr_step_iters.')
    parser.add_argument('--optimizer', type=str, default='adamw', choices=['adam', 'sgd', 'adamw'],
                        help='adam (HiFi default), sgd (CAT-Net: with --momentum / --weight_decay) or '
                             'adamw (IMDL-BenCo: with --weight_decay 0.05).')
    parser.add_argument('--momentum', type=float, default=0.9, help='--optimizer sgd momentum.')
    parser.add_argument('--weight_decay', type=float, default=0.05, help='--optimizer sgd / adamw weight decay.')
    parser.add_argument('--poly_lr', type=float, default=0,
                        help='CAT-Net poly lr decay power (0.9); 0 = off.')
    parser.add_argument('--cosine_lr', action='store_true', default=True,
                        help='IMDL-BenCo lr schedule: linear warmup, then half-cycle cosine to --min_lr.')
    parser.add_argument('--warmup_epochs', type=float, default=2, help='--cosine_lr warmup epochs.')
    parser.add_argument('--min_lr', type=float, default=1e-6, help='--cosine_lr final lr.')
    parser.add_argument('--images_per_source', type=int, default=5123,
                        help='images per source per epoch, each at most once (0 = 90000, the HiFi default).')
    parser.add_argument('--val_every_epochs', type=int, default=4,
                        help='validate + save every N epochs (overrides --val_step / --val_per_epoch).')
    parser.add_argument('--benco_mode', type=str, default='resize', choices=['resize', 'full'],
                        help='IMDL-BenCo preprocessing: resize to crop_size, or the whole image.')
    parser.add_argument('--per_source', type=int, default=0,
                        help='balanced sampling: N random samples per training source per epoch.')
    parser.add_argument('--aug', action='store_true', default=True,
                        help='IMDL-BenCo training augmentation (utils/iml_aug.py) on list-entry sources.')
    parser.add_argument('--channel_attention', action='store_true',
                        help='mask head: add PSCC channel attention on shared theta/phi (SCCM).')

    parser.add_argument('--eval_only', action='store_true',
                        help='no training: score checkpoint --ckpt_iter of the run on --val_sets (IMDL-BenCo metric).')
    parser.add_argument('--ckpt_iter', type=str, default='last',
                        help="--eval_only checkpoint: a number or 'last'.")
    parser.add_argument('--debug_mode', action='store_true')
    parser.add_argument('--debug_steps', type=int, default=100)
    args = parser.parse_args()
    main(args)

# ------------------------------------------------------------------------------
# Copyright (c) Microsoft
# Licensed under the MIT License.
# The script is adopted from Ke Sun (sunk@mail.ustc.edu.cn)
# ------------------------------------------------------------------------------

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

from yacs.config import CfgNode as CN

# high_resoluton_net related params for segmentation
HRNET = CN()
HRNET.PRETRAINED_LAYERS = ['*']
HRNET.STEM_INPLANES = 64
HRNET.FINAL_CONV_KERNEL = 1
HRNET.PRETRAINED = 'models/hrnet_w18_small_v2.pth'

HRNET.STAGE1 = CN()
HRNET.STAGE1.NUM_MODULES = 1
HRNET.STAGE1.NUM_BRANCHES = 1
HRNET.STAGE1.NUM_BLOCKS = [2]
HRNET.STAGE1.NUM_CHANNELS = [64]
HRNET.STAGE1.BLOCK = 'BOTTLENECK'
HRNET.STAGE1.FUSE_METHOD = 'SUM'

HRNET.STAGE2 = CN()
HRNET.STAGE2.NUM_MODULES = 1
HRNET.STAGE2.NUM_BRANCHES = 4
HRNET.STAGE2.NUM_BLOCKS = [2, 2, 2, 2]
HRNET.STAGE2.NUM_CHANNELS = [18, 36, 72, 144]
HRNET.STAGE2.BLOCK = 'BASIC'
HRNET.STAGE2.FUSE_METHOD = 'SUM'

HRNET.STAGE3 = CN()
HRNET.STAGE3.NUM_MODULES = 1
HRNET.STAGE3.NUM_BRANCHES = 4
HRNET.STAGE3.NUM_BLOCKS = [2, 2, 2, 2]
HRNET.STAGE3.NUM_CHANNELS = [18, 36, 72, 144]
HRNET.STAGE3.BLOCK = 'BASIC'
HRNET.STAGE3.FUSE_METHOD = 'SUM'

HRNET.STAGE4 = CN()
HRNET.STAGE4.NUM_MODULES = 1
HRNET.STAGE4.NUM_BRANCHES = 4
HRNET.STAGE4.NUM_BLOCKS = [2, 2, 2, 2]
HRNET.STAGE4.NUM_CHANNELS = [18, 36, 72, 144]
HRNET.STAGE4.BLOCK = 'BASIC'
HRNET.STAGE4.FUSE_METHOD = 'SUM'

HRNET.FREQ_STEM = True
HRNET_BASE = HRNET.clone()
HRNET_BASE.FREQ_STEM = False

BACKBONES = {'w18_small_v2': HRNET, 'w18_small_v2_base': HRNET_BASE}


def get_cfg_defaults(backbone='w18_small_v2'):
  """Get a yacs CfgNode object with default values for my_project.

  backbone: 'w18_small_v2' (default, the released HiFi-Net) or 'w18_small_v2_base'
  (our baseline architecture, no frequency stem).
  """
  if backbone not in BACKBONES:
    raise ValueError('unknown backbone {!r}; choose from {}'.format(backbone, sorted(BACKBONES)))
  # Return a clone so that the defaults will not be altered
  # This is for the "local variable" use pattern
  return BACKBONES[backbone].clone()
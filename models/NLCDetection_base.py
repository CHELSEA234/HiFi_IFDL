## Localization module of our baseline architecture (train.py, backbone w18_small_v2_base).

import torch
import torch.nn as nn
from models.NLCDetection_loc import NLCDetection as NLCDetectionLoc


def _keep_output(module, inputs, output):
    ## Stored on the module itself, so each nn.DataParallel replica keeps its own copy.
    module._side_feat = output


class SideMaskHead(nn.Module):
    '''Same layers as the end of loc-api's NonLocalMask: conv 3x3 -> 18, ReLU, conv 3x3 -> 1, sigmoid.'''
    def __init__(self, in_channels=64):
        super(SideMaskHead, self).__init__()
        self.conv_1 = nn.Conv2d(in_channels, 18, kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU()
        self.conv_2 = nn.Conv2d(18, 1, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        return torch.sigmoid(self.conv_2(self.relu(self.conv_1(x)))).squeeze(dim=1)


class NLCDetection(nn.Module):
    def __init__(self, args=None):
        super(NLCDetection, self).__init__()
        self.det = NLCDetectionLoc()
        fpn = self.det.FPN_LOC
        ## index 2 = the ReLU of each FPN level, before its nn.Upsample:
        ## fpn4 -> 32 px, fpn3 -> 64 px, fpn2 -> 128 px (fpn1, 256 px, feeds det's own mask head).
        for m in (fpn.fpn4[2], fpn.fpn3[2], fpn.fpn2[2]):
            m.register_forward_hook(_keep_output)
        self.side_32 = SideMaskHead()
        self.side_64 = SideMaskHead()
        self.side_128 = SideMaskHead()

    def forward(self, feat, img):
        mask, mask_binary, cls_4, cls_3, cls_2, cls_1 = self.det(feat, img)
        fpn = self.det.FPN_LOC
        f32, f64, f128 = fpn.fpn4[2]._side_feat, fpn.fpn3[2]._side_feat, fpn.fpn2[2]._side_feat
        return (mask, self.side_32(f32), self.side_64(f64), self.side_128(f128), mask_binary,
                cls_4, cls_3, cls_2, cls_1)

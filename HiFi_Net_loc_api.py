# ------------------------------------------------------------------------------
# Author: Xiao Guo (guoxia11@msu.edu)
# CVPR2023: Hierarchical Fine-Grained Image Forgery Detection and Localization
# API for manipulation localization (Columbia, Coverage, CASIA, NIST16, IMD2020).
# Same model, weights and pre-processing as HiFi_Net_loc.py, one image at a time.
# ------------------------------------------------------------------------------
from models.seg_hrnet import get_seg_model
from models.seg_hrnet_config import get_cfg_defaults
from models.NLCDetection_loc import NLCDetection
from PIL import Image

import os
import torch
import imageio
import argparse
import numpy as np

ITERATION = 225000

def load_state_dict(model, weight_path, device):
    '''load a checkpoint saved from nn.DataParallel; fail if a key or shape does not match.'''
    if not os.path.isfile(weight_path):
        raise FileNotFoundError(f'missing checkpoint {weight_path}')
    state_dict = torch.load(weight_path, map_location=device)['model']
    state_dict = {k[len('module.'):] if k.startswith('module.') else k: v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)
    print(f'weight-loading succeeds: {weight_path}')
    return model


def rgba2rgb(rgba, background=(255, 255, 255)):
    '''RGBA to RGB on a white background (as utils/load_edata.py).'''
    rgb = np.zeros(rgba.shape[:2] + (3,), dtype='float32')
    a = np.asarray(rgba[:, :, 3], dtype='float32') / 255.0
    for ch in range(3):
        rgb[:, :, ch] = rgba[:, :, ch] * a + (1.0 - a) * background[ch]
    return np.asarray(rgb, dtype='uint8')


class HiFi_Net_Loc():
    '''
        FENet is the multi-branch feature extractor (HRNet).
        SegNet is the localization module.
    '''
    def __init__(self, weights_dir='weights'):
        self.device = torch.device('cuda:0')
        iteration = ITERATION

        self.FENet  = get_seg_model(get_cfg_defaults()).to(self.device)
        self.SegNet = NLCDetection().to(self.device)
        self.FENet  = load_state_dict(self.FENet,  f'{weights_dir}/HRNet/{iteration}.pth', self.device)
        self.SegNet = load_state_dict(self.SegNet, f'{weights_dir}/NLCDetection/{iteration}.pth', self.device)
        self.FENet.eval()
        self.SegNet.eval()

    def _transform_image(self, image_name, max_pixels=None):
        '''
            same as utils/load_edata.py: full resolution, values in [0, 1].
            max_pixels: images with H*W >= max_pixels are resized to 1000x1000
                        (the NIST16 rule in utils/load_edata.py uses 1000*1000).
        '''
        image = imageio.imread(image_name)
        if len(image.shape) == 2:
            image = imageio.imread(image_name, as_gray=False, pilmode="RGB")
        if image.shape[-1] == 4:
            image = rgba2rgb(image)
        if max_pixels is not None and image.shape[0] * image.shape[1] >= max_pixels:
            image = np.asarray(Image.fromarray(image).resize((1000, 1000), resample=Image.BICUBIC))
        image = torch.from_numpy(image.astype(np.float32) / 255).permute(2, 0, 1)
        return torch.unsqueeze(image, 0)

    def predict(self, image_name, max_pixels=None):
        """
            Para: image_name is string type variable for the image name.
            Return (both 256x256, as scored by HiFi_Net_loc.py):
                binary_mask: forgery mask, 1 = manipulated pixel.
                score: per-pixel forgery probability.
        """
        with torch.no_grad():
            img_input = self._transform_image(image_name, max_pixels)
            img_input = img_input.to(self.device)
            output = self.FENet(img_input)
            mask1_fea, mask_binary, out0, out1, out2, out3 = self.SegNet(output, img_input)
            score = mask_binary.squeeze(dim=1)              # (1, 256, 256), after sigmoid.
            threshold = 0.5
            score = score[0].cpu().numpy()
            binary_mask = (score > threshold).astype(np.float32)
        return binary_mask, score

    def localize(self, image_name, max_pixels=None):
        """
            Para: image_name is string type variable for the image name.
            Return:
                binary_mask: forgery mask (256x256).
        """
        binary_mask, _ = self.predict(image_name, max_pixels)
        return binary_mask


def inference(img_path):
    HiFi = HiFi_Net_Loc()   # initialize

    ## localization
    binary_mask = HiFi.localize(img_path)
    binary_mask = Image.fromarray((binary_mask*255.).astype(np.uint8))
    binary_mask.save('pred_mask.png')

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--img_path', type=str, default='data_dir/columbia/4cam_splc/canong3_canonxt_sub_01.tif')
    args = parser.parse_args()
    inference(args.img_path)

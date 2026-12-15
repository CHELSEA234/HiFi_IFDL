# ------------------------------------------------------------------------------
# Author: Xiao Guo (guoxia11@msu.edu)
# CVPR2023: Hierarchical Fine-Grained Image Forgery Detection and Localization
# ------------------------------------------------------------------------------
from os.path import isfile, join
from PIL import Image
from torchvision import transforms
import numpy as np
import abc
import cv2
import torch.utils.data as data
import torch.nn.functional as F
import random
random.seed(1234567890)
from random import randrange
import torch.nn as nn
import torch
import imageio
import time
import math
import torch
import os

## Training data for localization.

DATA_ROOT = './data_train/'
SOURCES = {
    'authentic':  ('authentic.txt',       'authentic',            True),
    'splice':     ('splice_randmask.txt', 'splice_randmask/fake', False),
    'inpainting': ('Inpainting.txt',      'Inpainting/fake',      False),
    'copymove':   ('copy_move.txt',       'CopyMove',             False),
}
DEFAULT_SOURCES = list(SOURCES)
HOLD_OUT = 900

CAT_ROOT = DATA_ROOT                     # set by set_data_root (--data_root)
CAT_LIST_DIR = join(os.path.dirname(os.path.abspath(__file__)), '..', 'data_lists', 'catnet')
CAT_SOURCES = {
    'fr_fake':   ('FR_train_list.txt',        'FR_valid_list.txt',        'FantasticReality/FantasticReality_v1/dataset/ColorFakeImages', 'npz',  5),
    'fr_auth':   ('FR_auth_train_list.txt',   'FR_auth_valid_list.txt',   'FantasticReality/FantasticReality_v1/dataset/ColorRealImages', None,   0),
    'compraise': ('compRAISE_train.txt',      'compRAISE_valid.txt',      'compRAISE/compRAISE',                                          None,   0),
    'sp_coco':   ('sp_COCO_train_list.txt',   'sp_COCO_valid_list.txt',   'tampCOCO/tampCOCO',                                            'col2', 5),
    'cm_coco':   ('cm_COCO_train_list.txt',   'cm_COCO_valid_list.txt',   'tampCOCO/tampCOCO',                                            'col2', 7),
    'bcm_coco':  ('bcm_COCO_train_list.txt',  'bcm_COCO_valid_list.txt',  'tampCOCO/tampCOCO',                                            'col2', 7),
    'bcmc_coco': ('bcmc_COCO_train_list.txt', 'bcmc_COCO_valid_list.txt', 'tampCOCO/tampCOCO',                                            'col2', 7),
}
CATNET_SOURCES = list(CAT_SOURCES)


def cat_retrieve(name, train, num):
    '''(image path, mask path or None, cls) entries of one CAT-Net source, repeated / cut to num.'''
    train_list, valid_list, folder, mask_kind, cls = CAT_SOURCES[name]
    root = join(CAT_ROOT, folder)
    with open(join(CAT_LIST_DIR, train_list if train else valid_list)) as f:
        lines = [l.strip() for l in f if l.strip()]
    entries = []
    for line in lines:
        cols = line.split(',')
        if mask_kind is None:
            mask = None
        elif mask_kind == 'npz':
            mask = join(CAT_ROOT, 'FantasticReality/FantasticReality_v1/dataset/SegmentationFake',
                        cols[0].replace('.jpg', '.npz'))
        else:
            mask = join(root, cols[1])
        entries.append((join(root, cols[0]), mask, cls))
    return _repeat(entries, num)

CASIA2_ROOT = join(DATA_ROOT, 'CASIA2')   # set by set_data_root (--data_root)
MVSS_SOURCES = ['casia2']


def _casia_id(name):
    return name.rsplit('.', 1)[0].replace('_gt', '').split('_')[-1]


BENCO_TAMPCOCO = join(DATA_ROOT, 'tampCOCO', 'tampCOCO')
BENCO_FR = join(DATA_ROOT, 'FantasticReality', 'FantasticReality_v1', 'dataset')
BENCO_IMD = join(DATA_ROOT, 'IMD2020')
BENCO_SOURCES = ['benco_casia2', 'benco_fr', 'benco_imd2020',
                 'benco_sp_coco', 'benco_cm_coco', 'benco_bcm_coco', 'benco_bcmc_coco']
_IMG_EXT = ('.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp')


def benco_retrieve(name):
    '''(image path, mask path, cls) entries of one IMDL-BenCo Protocol-CAT dataset, each image once.'''
    if name == 'benco_casia2':
        gt = {_casia_id(n): n for n in os.listdir(join(CASIA2_ROOT, 'Gt'))}
        tps = sorted(n for n in os.listdir(join(CASIA2_ROOT, 'Tp')) if n.lower().endswith(_IMG_EXT))
        return [(join(CASIA2_ROOT, 'Tp', n), join(CASIA2_ROOT, 'Gt', gt[_casia_id(n)]),
                 5 if n.startswith('Tp_D_') else 7) for n in tps]
    if name == 'benco_fr':
        fakes = sorted(n for n in os.listdir(join(BENCO_FR, 'ColorFakeImages')) if n.lower().endswith(_IMG_EXT))
        return [(join(BENCO_FR, 'ColorFakeImages', n),
                 join(BENCO_FR, 'SegmentationFake', n.rsplit('.', 1)[0] + '.npz'), 5) for n in fakes]
    if name == 'benco_imd2020':
        with open(join(BENCO_IMD, 'fake.txt')) as f:
            names = sorted(l.strip() for l in f if l.strip())
        mask = lambda n: n.replace('.jpg', '_mask.png') if '.jpg' in n else n.replace('.png', '_mask.png')
        out = [(join(BENCO_IMD, 'fake_img', n), join(BENCO_IMD, 'mask', mask(n)), 5) for n in names]
        ## IMDL-BenCo asserts image and mask sizes are equal; the local copy has one pair that differs
        ## (00030_fake.jpg: 404x281 image, 404x256 mask): such pairs are left out.
        return [e for e in out if Image.open(e[0]).size == Image.open(e[1]).size]
    kind = name.split('_')[1]                     # sp / cm / bcm / bcmc
    with open(join(BENCO_TAMPCOCO, f'{kind}_COCO_list.txt')) as f:
        rows = [l.strip().split(',')[:2] for l in f if l.strip()]
    return [(join(BENCO_TAMPCOCO, a), join(BENCO_TAMPCOCO, b), 5 if kind == 'sp' else 7) for a, b in rows]


def casia2_retrieve(train, num):
    '''(image path, mask path, cls) entries of every CASIA v2 tampered image (5,123), repeated / cut to num.'''
    if not train:
        return []
    tp = {_casia_id(n): n for n in os.listdir(join(CASIA2_ROOT, 'Tp'))}
    gt = {_casia_id(n): n for n in os.listdir(join(CASIA2_ROOT, 'Gt'))}
    entries = []
    for k in sorted(tp):
        name = tp[k]
        entries.append((join(CASIA2_ROOT, 'Tp', name), join(CASIA2_ROOT, 'Gt', gt[k]),
                        5 if name.startswith('Tp_D_') else 7))
    return _repeat(entries, num)


def set_data_root(root):
    '''Point every training source at root (--data_root), in the layout described at DATA_ROOT.'''
    global CAT_ROOT, CASIA2_ROOT, BENCO_TAMPCOCO, BENCO_FR, BENCO_IMD
    CAT_ROOT = root
    CASIA2_ROOT = join(root, 'CASIA2')
    BENCO_TAMPCOCO = join(root, 'tampCOCO', 'tampCOCO')
    BENCO_FR = join(root, 'FantasticReality', 'FantasticReality_v1', 'dataset')
    BENCO_IMD = join(root, 'IMD2020')


def _repeat(entries, num):
    if num is None:                      # held-out validation: each image once
        return entries
    if len(entries) < num:
        entries = entries * ((num // len(entries)) + 2)
    return entries[-num:]

class BaseData(data.Dataset):
    '''
        The dataset used for the IFDL dataset.
    '''
    def __init__(self, args):
        super(BaseData, self).__init__()
        self.crop_size = args.crop_size
        self.sources = getattr(args, 'train_sources', None) or DEFAULT_SOURCES
        self.aug = None
        if getattr(args, 'aug', False) and getattr(self, 'is_train', False):
            from utils.iml_aug import get_train_aug
            self.aug = get_train_aug()
        self.file_path = getattr(args, 'data_root', None) or DATA_ROOT
        self.file_path_fake = self.file_path
        set_data_root(self.file_path)

        # Real and Fake images.
        self.image_names = []
        self.image_class = self._img_list_retrieve()
        for idx, _ in enumerate(self.image_class):
            self.image_names += _

    def __getitem__(self, index):
        res = self.get_item(index)
        return res

    def __len__(self):
        return len(self.image_names)

    @abc.abstractmethod
    def _img_list_retrieve():
        pass

    def _resize_func(self, input_img):
        '''resize the input image into the crop size.'''
        input_img = Image.fromarray(input_img)
        input_img = input_img.resize(self.crop_size, resample=Image.BICUBIC)
        input_img = np.asarray(input_img)
        return input_img

    def get_image(self, image_name, aug_index=None):
        '''transform the image.'''
        image = imageio.imread(image_name)
        if image.ndim == 2:                      # grayscale (some CAT-Net source images)
            image = np.stack([image] * 3, axis=-1)
        if image.shape[-1] == 4:
            image = self.rgba2rgb(image)
        image = self._resize_func(image)
        image = image.astype(np.float32) / 255.
        image = torch.from_numpy(image)
        return image.permute(2, 0, 1)

    def rgba2rgb(self, rgba, background=(255, 255, 255)):
        '''
            turn rgba to rgb.
        '''
        row, col, ch = rgba.shape
        rgb = np.zeros((row, col, 3), dtype='float32')
        r, g, b, a = rgba[:, :, 0], rgba[:, :, 1], rgba[:, :, 2], rgba[:, :, 3]
        a = np.asarray(a, dtype='float32') / 255.0

        R, G, B = background
        rgb[:, :, 0] = r * a + (1.0 - a) * R
        rgb[:, :, 1] = g * a + (1.0 - a) * G
        rgb[:, :, 2] = b * a + (1.0 - a) * B

        return np.asarray(rgb, dtype='uint8')

    def generate_4masks(self, mask):
        '''generate 4 masks at different scale.'''
        crop_height, crop_width = self.crop_size
        ma_height, ma_width = mask.shape[:2]
        mask_pil = Image.fromarray(mask)

        if ma_height != crop_height or ma_width != crop_width:
            mask_pil = mask_pil.resize(self.crop_size, resample=Image.BICUBIC)

        (width2, height2) = (mask_pil.width // 2, mask_pil.height // 2)
        (width3, height3) = (mask_pil.width // 4, mask_pil.height // 4)
        (width4, height4) = (mask_pil.width // 8, mask_pil.height // 8)

        mask2 = mask_pil.resize((width2, height2))
        mask3 = mask_pil.resize((width3, height3))
        mask4 = mask_pil.resize((width4, height4))

        mask = np.asarray(mask_pil)
        mask = mask.astype(np.float32) / 255
        mask[mask > 0.5] = 1
        mask[mask <= 0.5] = 0

        mask2 = np.asarray(mask2).astype(np.float32) / 255
        mask2[mask2 > 0.5] = 1
        mask2[mask2 <= 0.5] = 0

        mask3 = np.asarray(mask3).astype(np.float32) / 255
        mask3[mask3 > 0.5] = 1
        mask3[mask3 <= 0.5] = 0

        mask4 = np.asarray(mask4).astype(np.float32) / 255
        mask4[mask4 > 0.5] = 1
        mask4[mask4 <= 0.5] = 0

        mask = torch.from_numpy(mask)
        mask2 = torch.from_numpy(mask2)
        mask3 = torch.from_numpy(mask3)
        mask4 = torch.from_numpy(mask4)

        # print(mask.size(), mask2.size(), mask3.size(), mask4.size())

        return mask, mask2, mask3, mask4

    def get_mask(self, image_name, cls, aug_index=None):
        '''given the cls, we return the mask.'''
        # authentic
        if cls in [0,1,2,3,4]:
            mask = self.load_mask('', real=True, aug_index=aug_index)
            return_res = [0,0,0,0]
        
        # splice
        elif cls == 5:
            if '.jpg' in image_name:
                mask_name = image_name.replace('fake', 'mask').replace('.jpg', '.png')
            else:
                mask_name = image_name.replace('fake', 'mask').replace('.tif', '.png')
            mask = self.load_mask(mask_name, aug_index=aug_index)
            return_res = [1,1,1,cls - 4]
        
        # inpainting
        elif cls == 6:
            mask_name = image_name.replace('/fake/', '/mask/').replace('.jpg', '.png')
            mask = self.load_mask(mask_name, aug_index=aug_index)
            return_res = [1,1,1,cls - 4]

        # copy-move
        elif cls == 7:
            mask_name = image_name.replace('.png', '_mask.png')
            mask_name = mask_name.replace('CopyMove', 'CopyMove_mask')
            mask = self.load_mask(mask_name, aug_index=aug_index)
            return_res = [1,1,1,cls - 4]

        # faceshifter
        elif cls == 8:  
            image_id  = image_name.split('/')[-1].split('.')[0]
            mask_name = image_name.replace(image_id, f'mask/{image_id}_mask')
            mask = self.load_mask(mask_name, aug_index=aug_index)
            return_res = [1,2,2,cls - 4]

        # STGAN
        elif cls == 9: 
            image_id  = image_name.split('/')[-1].split('.')[0]
            mask_name = image_name.replace('fake', 'mask').replace(image_id, f'{image_id}_label')
            mask = self.load_mask(mask_name, aug_index=aug_index)
            return_res = [1,2,2,cls - 4]

        ## they are star2, hisd, stylegan2, stylegan3, ddpm, ddim, latent, guided
        elif cls in [10,11,12,13,14,15,16,17]:  
            mask = self.load_mask('', real=False, full_syn=True, aug_index=aug_index)
            if cls in [10,11]:
                return_res = [2,3,3,cls-4]
            elif cls in [12,13]:
                return_res = [2,3,4,cls-4]
            elif cls in [14,15]:
                return_res = [2,4,5,cls-4]
            elif cls in [16,17]:
                return_res = [2,4,6,cls-4]
        else:
            print(cls, index)
            raise Exception('class is not defined!')

        return mask, return_res

    def load_mask(self, mask_name, real=False, full_syn=False, gray=True, aug_index=None):
        '''binarize the mask, given the mask_name.'''
        if real:
            mask = np.zeros(self.crop_size)
        else:
            if not full_syn:
                mask = imageio.imread(mask_name) if not gray else np.asarray(Image.open(mask_name).convert('RGB').convert('L'))
                mask = mask.astype(np.float32)
            else:
                mask = np.ones(self.crop_size)

        mask = self.generate_4masks(mask)
        return mask


    @staticmethod
    def _raw_rgb_uint8(image_name):
        '''HxWx3 uint8, raw pixel order (no EXIF rotation; the CASIA v2 masks follow the raw pixels).'''
        image = np.asarray(Image.open(image_name))
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)
        if image.shape[-1] == 4:
            image = BaseData.rgba2rgb(None, image)
        return np.ascontiguousarray(image[:, :, :3]).astype(np.uint8)

    def get_cat_item(self, entry):
        '''image, 4 masks and HiFi labels of a CAT-Net source entry (image, mask path or None, cls).'''
        image_name, mask_name, cls = entry
        if self.aug is not None:
            image = self._raw_rgb_uint8(image_name)
            if mask_name is None:
                mask = np.zeros(image.shape[:2], dtype=np.uint8)
            elif mask_name.endswith('.npz'):
                mask = ((np.load(mask_name)['arr_0'].squeeze() > 0) * 255).astype(np.uint8)
            else:
                mask = ((np.asarray(Image.open(mask_name).convert('L')) > 0) * 255).astype(np.uint8)
            out = self.aug(image=image, mask=mask)
            image = torch.from_numpy(self._resize_func(out['image']).astype(np.float32) / 255.).permute(2, 0, 1)
            masks = self.generate_4masks(out['mask'].astype(np.float32))
            return image, masks, ([0, 0, 0, 0] if mask_name is None else [1, 1, 1, cls - 4])
        image = self.get_image(image_name)
        if mask_name is None:
            return image, self.load_mask('', real=True), [0, 0, 0, 0]
        if mask_name.endswith('.npz'):
            mask = np.load(mask_name)['arr_0'].squeeze()
        else:
            mask = np.asarray(Image.open(mask_name).convert('L'))
        mask = (mask > 0).astype(np.float32) * 255
        return image, self.generate_4masks(mask), [1, 1, 1, cls - 4]

    def _source_lists(self, train):
        '''one image list per source; CAT-Net sources use their own train / valid lists.'''
        lists = []
        num = self.val_num if (train and not getattr(self, 'per_source', 0)) else None
        for name in self.sources:
            if name in BENCO_SOURCES:                
                lists.append(_repeat(benco_retrieve(name), num) if train else [])
            elif name in CAT_SOURCES:
                lists.append(cat_retrieve(name, train, num))
            elif name == 'casia2':
                lists.append(casia2_retrieve(train, num))
            else:
                lists.append(self.img_retrieve(*SOURCES[name]))
        return lists

    def get_cls(self, image_name):
        '''return the forgery/authentic cls given the image_name.'''
        if '/authentic/' in image_name:
            return_cls = 0
        elif '/REAL/LSUN/' in image_name:
            return_cls = 0
        elif '/afhq_v2/' in image_name:
            return_cls = 1
        elif '/CelebAHQ/' in image_name:
            return_cls = 2
        elif '/FFHQ/' in image_name:
            return_cls = 3
        elif '/Youtube' in image_name:
            return_cls = 4
        elif '/splice' in image_name:
            return_cls = 5
        elif '/Inpainting' in image_name:
            return_cls = 6
        elif '/CopyMove' in image_name:
            return_cls = 7
        elif '/FaShifter' in image_name:
            return_cls = 8
        elif '/STGAN' in image_name:
            return_cls = 9
        elif '/Star2' in image_name:
            return_cls = 10
        elif '/HiSD' in image_name:
            return_cls = 11
        elif '/STYL2' in image_name:
            return_cls = 12
        elif '/STYL3' in image_name:
            return_cls = 13
        elif '/DDPM_' in image_name:
            return_cls = 14
        elif '/DDIM_' in image_name:
            return_cls = 15
        elif '/D_latent' in image_name:
            return_cls = 16
        elif '/GLIDE/' in image_name:
            return_cls = 17
        else:
            print(image_name)
            raise ValueError 
        return return_cls

class TrainData(BaseData):
    '''
        The dataset used for the IFDL dataset.
    '''
    def __init__(self, args):
        self.is_train = True
        self.val_num  = getattr(args, 'images_per_source', 0) or 90000
        self.per_source = getattr(args, 'per_source', 0)
        super(TrainData, self).__init__(args)
        self.full_lists = self.image_class

    def __len__(self):
        if self.per_source:
            return self.per_source * len(self.full_lists)
        return len(self.image_names)

    def img_retrieve(self, file_text, file_folder, real=True):
        '''
            Parameters:
                file_text: str, text file for images.
                file_folder: str, images folder.
            Returns:
                the image list.
        '''
        result_list = []
        val_num   = self.val_num * 3 if file_text in ["Youtube", "FaShifter"] else self.val_num
        data_path = self.file_path if real else self.file_path_fake

        data_text = join(data_path, file_text)
        data_path = join(data_path, file_folder)

        file_handler = open(data_text)
        contents = file_handler.readlines()
        contents_lst = contents[:-HOLD_OUT][:val_num]

        for content in contents_lst:
            if '.npy' not in content and 'mask' not in content:
                img_name = content.strip()
                img_name = join(data_path, img_name)
                result_list.append(img_name)
        file_handler.close()

        ## only truncate the val_num images. 
        if len(result_list) < val_num:
            mul_factor  = (val_num//len(result_list)) + 2
            result_list = result_list * mul_factor
        result_list = result_list[-val_num:]
        return result_list

    def get_item(self, index):
        '''
            given the index, this function returns the image with the forgery mask
            this function calls get_image, get_mask for the image and mask torch tensor.
        '''
        if self.per_source:
            image_name = random.choice(self.full_lists[index // self.per_source])
        else:
            image_name = self.image_names[index]
        if isinstance(image_name, tuple):         # CAT-Net source entry
            image, mask, return_res = self.get_cat_item(image_name)
            return image, mask, return_res[0], return_res[1], return_res[2], return_res[3]
        cls = self.get_cls(image_name)

        # image and mask
        aug_index = randrange(0, 8)
        image = self.get_image(image_name, aug_index)
        mask, return_res = self.get_mask(image_name, cls, aug_index)

        return image, mask, return_res[0], return_res[1], return_res[2], return_res[3]

    def _img_list_retrieve(self):
        '''Returns image list for different authentic and forgery image.'''
        return self._source_lists(train=True)

class ValData(BaseData):
    '''
        The dataset used for the IFDL dataset.
    '''
    def __init__(self, args):
        self.is_train  = False
        self.val_num   = HOLD_OUT
        super(ValData, self).__init__(args)

    def img_retrieve(self, file_text, file_folder, real=True):
        '''
            Parameters:
                file_text: str, text file for images.
                file_folder: str, images folder.
            Returns:
                the image list.
        '''
        result_list = []
        val_num   = self.val_num * 3 if file_text in ["Youtube", "FaShifter"] else self.val_num
        data_path = self.file_path if real else self.file_path_fake

        data_text = join(data_path, file_text)
        data_path = join(data_path, file_folder)

        file_handler = open(data_text)
        contents = file_handler.readlines()
        for content in contents[-HOLD_OUT:]:
            if '.npy' not in content and 'mask' not in content:
                img_name = content.strip()
                img_name = join(data_path, img_name)
                result_list.append(img_name)
        file_handler.close()

        ## only truncate the val_num images. 
        if len(result_list) < val_num:
            mul_factor  = (val_num//len(result_list)) + 2
            result_list = result_list * mul_factor
        result_list = result_list[-val_num:]
        return result_list
    
    def get_item(self, index):
        '''
            given the index, this function returns the image with the forgery mask
            this function calls get_image, get_mask for the image and mask torch tensor.
        '''
        image_name = self.image_names[index]
        if isinstance(image_name, tuple):         # CAT-Net source entry
            image, mask, return_res = self.get_cat_item(image_name)
            return image, mask, return_res[0], return_res[1], return_res[2], return_res[3], image_name[0]
        cls = self.get_cls(image_name)

        # image
        image = self.get_image(image_name)
        mask, return_res = self.get_mask(image_name, cls)

        return image, mask, return_res[0], return_res[1], return_res[2], return_res[3], image_name

    def _img_list_retrieve(self):
        '''Returns image list for different authentic and forgery image.'''
        return self._source_lists(train=False)

# HiFi_IFDL

This is the source code for our CVPR $2023$ paper: "*Hierarchical Fine-Grained Image Forgery Detection and Localization*." [[Arxiv]](https://arxiv.org/pdf/2303.17111.pdf)

Authors: [Xiao Guo](https://scholar.google.com/citations?user=Gkc-lAEAAAAJ&hl=en), [Xiaohong Liu](https://jhc.sjtu.edu.cn/~xiaohongliu/), [Zhiyuan Ren](https://scholar.google.com/citations?user=Z1ltuXEAAAAJ&hl=en), [Steven Grosz](https://scholar.google.com/citations?user=I1wOjTYUyYAC&hl=en), [Iacopo Masi](https://iacopomasi.github.io/), [Xiaoming Liu](http://cvlab.cse.msu.edu/)

![drawing](https://github.com/CHELSEA234/HiFi_IFDL/blob/main/figures/overview_4.png)

### Updates

- [Sep 2024] 👏 The International Journal of Computer Vision (**IJCV**) has accepted the extended version of HiFi-Net
- [Aug 2024] HiFi-Net has been integrated into the DeepFake-o-meter v2.0 platform, a user-friendly public detection tool designed by the **University at Buffalo**. [[DeepFake-o-meter v2.0]](https://zinc.cse.buffalo.edu/ubmdfl/deep-o-meter/home_login) [[ArXiv]](https://arxiv.org/pdf/2404.13146)
- [Jul. 2024] 👏 **ECCV2024** "Deepfake Explainer" paper [[ArXiv]](https://arxiv.org/pdf/2402.00126) reports HiFi-Net's deepfake detection performance, and the source code is released [[link]](./deepfake_application).
- [Sep 2023] The first version of the dataset can be acquired via this link: [Dataset Link](https://drive.google.com/drive/folders/1fwBEmW30-e0ECpCNNG3nRU6I9OqJfMAn?usp=sharing)
- **This GitHub repository will be kept updated; please stay tuned~**

### 1. Image Manipulation Localization (_e.g._, Columbia, Coverage, CASIA, NIST16 and IMD2020)

#### 1.1 **Quick Start** 

- Create your environment by running
  ```
  conda env create -f environment.yml
  ```

  or manually install `pytorch 1.11.0` and `torchvision 0.12.0` in `python 3.7.16`.
- Go to [localization_weights_link](https://drive.google.com/drive/folders/1cxCoE2hjcDj4lLrJmGEbskzPRJfoDIMJ?usp=sharing) to download the weights, and then put them in `weights`.
- Quick usage of the localization model (same weights, pre-processing and outputs as `HiFi_Net_loc.py`):

```python
  from HiFi_Net_loc_api import HiFi_Net_Loc
  from PIL import Image
  import numpy as np

  HiFi = HiFi_Net_Loc()   # initialize; loads weights/*/225000.pth
  img_path = 'data_dir/columbia/4cam_splc/canong3_canonxt_sub_01.tif'

  ## localization
  binary_mask = HiFi.localize(img_path)                 # 256x256, as scored by HiFi_Net_loc.py
  binary_mask = Image.fromarray((binary_mask*255.).astype(np.uint8))
  binary_mask.save('pred_mask.png')
```

#### 1.2 **Inference**

- To apply the pre-trained model to images in `./data_dir` and obtain results in `./viz_eval`, run
  ```
  bash HiFi_Net_loc.sh
  ```
- Download the $5$ datasets via [link](https://drive.google.com/file/d/1RYXTg0Q82KEvkeOtaaR5AZ0FBx5219SY/view?usp=sharing) and unzip it in the repo root with `tar -xvf data.tar.gz` (this creates `./data`). Then, change `'./data_dir'` to `'./data'` in this [line](./utils/load_edata.py#L19) and run `bash HiFi_Net_loc.sh`. 
- More quantitative and qualitative results can be found at: [csv](https://drive.google.com/drive/folders/12iS0ILb6ndXtdWjonByrgnejzuAvwCqp?usp=sharing) and [qualitative results](https://drive.google.com/drive/folders/1iZp6ciOHSbGq4EsC_AYl7zVK24gBtrd1?usp=sharing).

#### 1.3 **Training**

- To try our training script, put CASIA v2 ([corrected ground truth](https://github.com/SunnyHaze/CASIA2.0-Corrected-Groundtruth)) in `./data_train/CASIA2/{Tp,Gt}` and the test sets (e.g., Columbia, Coverage, CASIA v1, NIST16 and IMD2020) in `./data`, then run
  ```
  bash train.sh
  ```
- The script trains for 200 epochs, then scores the last checkpoint on the test sets with the [IMDL-BenCo](https://github.com/scu-zjz/IMDLBenCo) metric (`runs/baseline_mvss/eval/val_log.csv`). Set `CKPT` in the script to score another checkpoint.

### 2. General IFDL (including GAN- and diffusion-generated images)

- This reproduces detection and localization results on the HiFi-IFDL dataset (Tab. 2).
- Go to [HiFi_IFDL_weights_link](https://drive.google.com/drive/folders/1v07aJ2hKmSmboceVwOhPvjebFMJFHyhm?usp=sharing) to download the weights, and then put them in `weights`. 
- Quick usage of HiFi_Net:

```python
  from HiFi_Net import HiFi_Net 
  from PIL import Image
  import numpy as np

  HiFi = HiFi_Net()   # initialize
  img_path = 'asset/sample_1.jpg'

  ## detection
  res3, prob3 = HiFi.detect(img_path)
  # print(res3, prob3) 1 1.0
  HiFi.detect(img_path, verbose=True)

  ## localization
  binary_mask = HiFi.localize(img_path)
  binary_mask = Image.fromarray((binary_mask*255.).astype(np.uint8))
  binary_mask.save('pred_mask.png')
```

### 3. Source Code Structure

A quick view of the code structure:

```bash
./HiFi_IFDL
    ├── HiFi_Net_loc.py (manipulation loc code)
    ├── HiFi_Net_loc.sh (manipulation loc bash inference)
    ├── HiFi_Net.py (General IFDL API for user-input images)
    ├── HiFi_Net_loc_api.py (manipulation loc API for user-input images)
    ├── IMD_dataloader.py 
    ├── train.py 
    ├── train.sh 
    ├── models 
    │      ├── NLCDetection_pconv.py (partial convolution, localization, and classification modules)
    │      ├── NLCDetection_loc.py (loc. module, used by HiFi_Net_loc.py and HiFi_Net_loc_api.py)
    │      ├── NLCDetection_api.py (general IFDL module, used by HiFi_Net.py)
    │      ├── NLCDetection_base.py (baseline architecture, used by train.py)
    │      ├── seg_hrnet.py (feature extractor based on HRNet)
    │      ├── LaPlacianMs.py (Laplacian filter on the feature map)
    │      ├── GaussianSmoothing.py (self-made smoothing functions)
    │      └── ...   
    ├── utils 
    │      ├── custom_loss.py (localization loss class and the real pixel center initialization)
    │      ├── utils.py
    │      ├── benco_metric.py (IMDL-BenCo pixel F1 and AUC)
    │      ├── iml_aug.py (training augmentation)
    │      ├── load_data.py (loads training and validation datasets)
    │      └── load_edata.py (loads inference datasets)
    ├── deepfake_application (deepfake detection)
    ├── asset (sample images with their ground truth and predictions)
    ├── weights (put the pre-trained weights here)
    ├── center (the pre-computed `.pth` file for the HiFi-IFDL dataset)
    └── center_loc (the pre-computed `.pth` file for the localization task, Tab. 3 in the paper)
```

### 4. Reference

If you would like to use our work, please cite:

```Bibtex
@inproceedings{hifi_net,
  author = { Xiao Guo and Xiaohong Liu and Zhiyuan Ren and Steven Grosz and Iacopo Masi and Xiaoming Liu },
  title = { Hierarchical Fine-Grained Image Forgery Detection and Localization },
  booktitle = { CVPR },
  year = { 2023 },
}

@inproceedings{ hifi_net_plus,
  author = { Xiao Guo and Xiaohong Liu and Iacopo Masi and Xiaoming Liu },
  title = { Language-guided Hierarchical Fine-grained Image Forgery Detection and Localization },
  booktitle = { IJCV },
  year = { 2024 },
}
```

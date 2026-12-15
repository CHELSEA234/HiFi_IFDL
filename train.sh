#!/bin/bash
## Train our baseline architecture 
## under IMDL-BenCo Protocol-MVSS, then evaluate it on the five test sets with the IMDL-BenCo metric.
##
##   Training data: CASIA v2, all 5,123 tampered images, in ./data_train/CASIA2/{Tp,Gt}.

source ~/.bashrc
conda activate HiFi_Net

GPUS=0,1,2,3,4,5,6
CKPT=last          # checkpoint to evaluate: last or a number

## 1. training
python train.py --gpus $GPUS

## 2. evaluation on the five test sets
python train.py --gpus $GPUS --eval_only --ckpt_iter $CKPT

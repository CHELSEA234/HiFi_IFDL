"""
IMDL-BenCo pixel-level metrics (https://github.com/scu-zjz/IMDLBenCo, CC BY 4.0), per image, as their
test.py / train.py use them: PixelF1(threshold=0.5, mode="origin") from IMDLBenCo/evaluation/F1.py and
PixelAUC(mode="origin") from IMDLBenCo/evaluation/AUC.py (Cal_AUC copied). Forged class only, no flipping;
the dataset score is the mean over the (tampered) test images.
pred: HxW forgery probabilities; gt: HxW 0/1 (both torch tensors, same size).
"""
import torch


def benco_f1(pred, gt, threshold=0.5):
    pred = (pred > threshold).float()
    gt = gt.float()
    TP = torch.sum(pred * gt)
    FP = torch.sum(pred * (1 - gt))
    FN = torch.sum((1 - pred) * gt)
    precision = TP / (TP + FP + 1e-8)
    recall = TP / (TP + FN + 1e-8)
    return float(2 * precision * recall / (precision + recall + 1e-8))


def benco_auc(pred, gt):
    y_true = gt.float().flatten()
    y_scores = pred.float().flatten()
    if torch.sum(y_true) == 0:
        return 0.0
    desc_score_indices = torch.argsort(y_scores, descending=True)
    y_true_sorted = y_true[desc_score_indices]
    n_pos = torch.sum(y_true_sorted).item()
    n_neg = len(y_true_sorted) - n_pos
    tps = torch.cumsum(y_true_sorted, dim=0)
    fps = torch.cumsum(1 - y_true_sorted, dim=0)
    tpr = tps / n_pos
    fpr = fps / n_neg
    return float(torch.trapz(tpr, fpr))

"""
评估指标（修复 numpy 溢出 + Betti0 优化）。
"""
import numpy as np
import torch
import cv2
from sklearn.metrics import roc_auc_score, confusion_matrix
from scipy.ndimage import label
from skimage.morphology import skeletonize
from utils.skeleton import get_width_stratified_masks, detect_endpoints


def compute_confusion_matrix(pred_bin, target, fov_mask=None):
    if fov_mask is not None:
        pred_bin = pred_bin[fov_mask > 0]
        target = target[fov_mask > 0]
    else:
        pred_bin = pred_bin.flatten()
        target = target.flatten()
    tn, fp, fn, tp = confusion_matrix(target, pred_bin, labels=[0, 1]).ravel()
    return {"TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn)}


def compute_metrics_from_cm(cm, smooth=1e-6):
    tp, fp, tn, fn = cm["TP"], cm["FP"], cm["TN"], cm["FN"]
    acc = (tp + tn) / (tp + tn + fp + fn + smooth)
    sen = tp / (tp + fn + smooth)
    spe = tn / (tn + fp + smooth)
    pre = tp / (tp + fp + smooth)
    f1 = 2 * pre * sen / (pre + sen + smooth)
    iou = tp / (tp + fp + fn + smooth)
    dice = 2 * tp / (2 * tp + fp + fn + smooth)
    return {"Accuracy": acc, "Sensitivity": sen, "Specificity": spe,
            "Precision": pre, "F1": f1, "IoU": iou, "Dice": dice}


def width_stratified_metrics(pred_bin, target, thin_thr=3, medium_thr=7,
                             fov_mask=None):
    masks = get_width_stratified_masks(target, thin_thr, medium_thr)
    results = {}
    for level, level_mask in masks.items():
        if level_mask.sum() == 0:
            results[level] = {"Sensitivity": 0.0, "Dice": 0.0, "count": 0}
            continue
        if fov_mask is not None:
            eval_mask = (level_mask > 0) & (fov_mask > 0)
        else:
            eval_mask = level_mask > 0
        p = pred_bin[eval_mask]
        t = target[eval_mask]
        tp = int(((p == 1) & (t == 1)).sum())
        fn = int(((p == 0) & (t == 1)).sum())
        fp = int(((p == 1) & (t == 0)).sum())
        sen = tp / (tp + fn + 1e-6)
        dice = 2 * tp / (2 * tp + fp + fn + 1e-6)
        results[level] = {"Sensitivity": sen, "Dice": dice,
                          "count": int(level_mask.sum())}
    return results


# ==================== Betti0（含优化）====================
def betti0_error(pred_bin, target, fov_mask=None,
                 apply_closing=False, closing_kernel=3):
    """
    连通分量数量差异（Betti_0 误差）。

    参数:
        fov_mask: 若提供，只评估 FOV 内
        apply_closing: 是否先做形态学闭运算（推荐 True 用于 DRIVE）
        closing_kernel: 闭运算核大小
    """
    if fov_mask is not None:
        pred_bin = pred_bin * fov_mask
        target = target * fov_mask

    if apply_closing:
        kernel = np.ones((closing_kernel, closing_kernel), np.uint8)
        pred_bin = cv2.morphologyEx(pred_bin.astype(np.uint8),
                                     cv2.MORPH_CLOSE, kernel)
        target = cv2.morphologyEx(target.astype(np.uint8),
                                   cv2.MORPH_CLOSE, kernel)

    _, n_pred = label(pred_bin)
    _, n_target = label(target)
    return int(abs(int(n_pred) - int(n_target)))


def betti0_relative_error(pred_bin, target, fov_mask=None,
                          apply_closing=True, closing_kernel=3):
    """
    相对 Betti0 误差：|N_pred - N_target| / N_target
    跨数据集可比。
    """
    if fov_mask is not None:
        pred_bin = pred_bin * fov_mask
        target = target * fov_mask

    if apply_closing:
        kernel = np.ones((closing_kernel, closing_kernel), np.uint8)
        pred_bin = cv2.morphologyEx(pred_bin.astype(np.uint8),
                                     cv2.MORPH_CLOSE, kernel)
        target = cv2.morphologyEx(target.astype(np.uint8),
                                   cv2.MORPH_CLOSE, kernel)

    _, n_pred = label(pred_bin)
    _, n_target = label(target)
    return float(abs(int(n_pred) - int(n_target))) / max(int(n_target), 1)


def endpoint_count_diff(pred_bin, target):
    """端点数量差异（修复 uint8 溢出）。"""
    skel_pred = skeletonize(pred_bin > 0).astype(np.uint8)
    skel_target = skeletonize(target > 0).astype(np.uint8)
    ep_pred = int(detect_endpoints(skel_pred).sum())
    ep_target = int(detect_endpoints(skel_target).sum())
    return abs(ep_pred - ep_target)


def compute_auc(prob_map, target, fov_mask=None):
    if fov_mask is not None:
        p = prob_map[fov_mask > 0].flatten()
        t = target[fov_mask > 0].flatten()
    else:
        p = prob_map.flatten()
        t = target.flatten()
    # NaN 保护
    if not np.all(np.isfinite(p)):
        return 0.0
    if len(np.unique(t)) < 2:
        return 0.0
    try:
        return roc_auc_score(t, p)
    except Exception:
        return 0.0
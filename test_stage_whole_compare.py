"""
test_stage_whole_compare.py — 整图级多模型对比 + 预测结果保存 + clDice & 混淆矩阵评估

功能：
  - 整图级多模型对比（滑窗推理）
  - 输出 clDice 指标及其差值
  - 保存 prob.npy / overlay (纯黑背景) 到 results/predictions
  - 计算像素级混淆矩阵 (TP, FP, TN, FN) 并保存为 JSON
  - 绘制并保存混淆矩阵图片到 results/confusion_matrices
"""
import sys, argparse, random, re, json
import yaml
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from pathlib import Path
import matplotlib.pyplot as plt  # 需要 pip install matplotlib

from models.topomtd import TopoMTDFramework
from losses.cldice_loss import clDiceLoss
from utils.metrics import (compute_confusion_matrix, compute_metrics_from_cm,
                           width_stratified_metrics, betti0_error,
                           endpoint_count_diff, compute_auc)

PATCH_SIZE = 512
STRIDE = 128

DATASET_STRATIFIED_THRESHOLDS = {
    "DRIVE":     (2, 4),
    "STARE":     (3, 5),
    "CHASE_DB1": (3, 6),
    "HRF":       (3, 7),
}
DEFAULT_THRESHOLDS = (3, 7)

DEFAULT_CKPTS = [
    "checkpoints/student_best.pth",
    "checkpoints/student_multiscale.pth",
    "checkpoints/student_vtdl_v3.pth",
    "checkpoints/final_model_v57_seed42.pth",
    "checkpoints/final_model_v57_seed123.pth",
    "checkpoints/final_model_v57_seed456.pth",
    "checkpoints/final_model.pth",
    "checkpoints/final_model_v63.pth",
    "checkpoints/final_model_v65_seed42.pth",
    "checkpoints/final_model_v65_seed123.pth",
    "checkpoints/final_model_v65_seed456.pth",
    ]
DEFAULT_LABELS = ["baseline", "multiscale", "vtdl",
                  "v57_seed42", "v57_seed123", "v57_seed456", "final_model", "v63", "v65_seed42", "v65_seed123", "v65_seed456"]

DEFAULT_HRF_FULL = True


def get_project_root():
    return Path(__file__).resolve().parent


# ==================== 预处理 ====================
def apply_clahe(bgr_img, clip_limit=2.0, tile_grid=(8, 8)):
    lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def apply_gamma(bgr_img, gamma=0.5):
    inv_gamma = 1.0 / gamma
    table = np.array([
        ((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)
    ]).astype("uint8")
    return cv2.LUT(bgr_img, table)


# ==================== 保存预测 ====================
def save_prediction_visuals(save_dir, img_stem, img_rgb, prob, pred_bin, gt_bin, fov):
    save_dir.mkdir(parents=True, exist_ok=True)

    prob_u8 = np.clip(prob * 255, 0, 255).astype(np.uint8)
    cv2.imwrite(str(save_dir / f"{img_stem}_prob.png"), prob_u8)

    pred_u8 = (pred_bin * 255).astype(np.uint8)
    cv2.imwrite(str(save_dir / f"{img_stem}_pred.png"), pred_u8)

    gt_u8 = (gt_bin * 255).astype(np.uint8)
    cv2.imwrite(str(save_dir / f"{img_stem}_gt.png"), gt_u8)

    # ★ 纯黑背景，不叠加原图
    overlay = np.zeros_like(img_rgb)
    pred_b = pred_bin.astype(bool)
    gt_b = gt_bin.astype(bool)
    both = pred_b & gt_b
    pred_only = pred_b & ~gt_b
    gt_only = ~pred_b & gt_b

    fov_b = fov.astype(bool)
    both = both & fov_b
    pred_only = pred_only & fov_b
    gt_only = gt_only & fov_b

    overlay[gt_only] = [0, 255, 0]    # 绿 = FN (漏检)
    overlay[pred_only] = [255, 0, 0]  # 红 = FP (误检)
    overlay[both] = [255, 255, 0]     # 黄 = TP (命中)

    cv2.imwrite(str(save_dir / f"{img_stem}_overlay.png"),
                cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    np.save(str(save_dir / f"{img_stem}_prob.npy"), prob.astype(np.float32))


# ==================== 文件匹配 ====================
def _list_files(directory, extensions):
    if not directory or not directory.exists():
        return []
    exts = {e.lower() for e in extensions}
    return sorted(f for f in directory.iterdir()
                  if f.is_file() and f.suffix.lower() in exts)


def find_mask(img_stem, mask_files, match_mode):
    if match_mode == "stem":
        for f in mask_files:
            if f.stem == img_stem:
                return f
        return None
    if match_mode == "stem_prefix":
        for f in mask_files:
            if f.stem == img_stem:
                return f
            if f.stem.startswith(img_stem + ".") or f.stem.startswith(img_stem + "_"):
                return f
        return None
    if match_mode == "digit_id":
        img_digits = re.findall(r"\d+", img_stem)
        if not img_digits:
            return None
        img_id = img_digits[0]
        for f in mask_files:
            f_digits = re.findall(r"\d+", f.stem)
            if f_digits and f_digits[0] == img_id:
                return f
        return None
    return None


def find_fov(img_stem, fov_files, fov_mode):
    if fov_mode == "auto" or not fov_files:
        return None
    if fov_mode == "same_stem":
        for f in fov_files:
            if f.stem == img_stem:
                return f
        return None
    if fov_mode == "stem_suffix_mask":
        target_stem = f"{img_stem}_mask"
        for f in fov_files:
            if f.stem == target_stem:
                return f
        return None
    return None


# ==================== 收集原图 ====================
def collect_test_images(dataset_name, ds_cfg, project_root):
    root = project_root / ds_cfg["root"]
    items = []
    for src in ds_cfg["sources"]:
        if src.get("pool") != "test":
            continue
        img_dir = root / src["img_dir"]
        mask_dir = root / src["mask_dir"]
        fov_dir = root / src["fov_dir"] if src.get("fov_dir") else None

        img_files = _list_files(img_dir, ds_cfg["img_ext"])
        mask_files = _list_files(mask_dir, ds_cfg["mask_ext"])
        fov_files = _list_files(fov_dir, ds_cfg.get("fov_ext", [])) if fov_dir else []

        for img_path in img_files:
            mask_path = find_mask(img_path.stem, mask_files, ds_cfg["match_mode"])
            if mask_path is None:
                continue
            fov_path = find_fov(img_path.stem, fov_files, ds_cfg["fov_mode"])
            items.append((img_path, mask_path, fov_path))
    return items


def collect_split_test_images(dataset_name, ds_cfg, project_root):
    root = project_root / ds_cfg["root"]
    src = ds_cfg["sources"][0]
    img_dir = root / src["img_dir"]
    mask_dir = root / src["mask_dir"]
    fov_dir = root / src["fov_dir"] if src.get("fov_dir") else None

    img_files = _list_files(img_dir, ds_cfg["img_ext"])
    mask_files = _list_files(mask_dir, ds_cfg["mask_ext"])
    fov_files = _list_files(fov_dir, ds_cfg.get("fov_ext", [])) if fov_dir else []

    all_items = []
    for img_path in img_files:
        mask_path = find_mask(img_path.stem, mask_files, ds_cfg["match_mode"])
        if mask_path is None:
            continue
        fov_path = find_fov(img_path.stem, fov_files, ds_cfg["fov_mode"])
        all_items.append((img_path, mask_path, fov_path))

    split_cfg = ds_cfg.get("split", {})
    method = split_cfg.get("method", "ratio")
    seed = split_cfg.get("seed", 42)
    rng = random.Random(seed)

    if method == "ratio":
        val_ratio = split_cfg.get("val_ratio", 0.1)
        test_ratio = split_cfg.get("test_ratio", 0.3)
        rng.shuffle(all_items)
        n = len(all_items)
        n_val = max(1, int(round(n * val_ratio)))
        n_test = max(1, int(round(n * test_ratio)))
        test_subset = all_items[n_val:n_val + n_test]
    elif method == "official":
        sorted_items = sorted(all_items, key=lambda x: x[0].name)
        tc = split_cfg["train_count"]
        ec = split_cfg["test_count"]
        test_subset = sorted_items[tc:tc + ec]
    elif method == "stratified":
        groups = {}
        for it in all_items:
            name = it[0].stem.lower()
            if "_dr" in name:
                key = "dr"
            elif "_g" in name:
                key = "g"
            else:
                key = "h"
            groups.setdefault(key, []).append(it)
        tp = split_cfg["test_per_class"]
        test_subset = []
        for key, group in groups.items():
            rng.shuffle(group)
            test_subset.extend(group[:tp])
    else:
        return []

    return test_subset


def collect_all_images(dataset_name, ds_cfg, project_root):
    """评估全部原图（不按 split 过滤）。仅用于 held-out target domain。"""
    root = project_root / ds_cfg["root"]
    src = ds_cfg["sources"][0]
    img_dir = root / src["img_dir"]
    mask_dir = root / src["mask_dir"]
    fov_dir = root / src["fov_dir"] if src.get("fov_dir") else None

    img_files = _list_files(img_dir, ds_cfg["img_ext"])
    mask_files = _list_files(mask_dir, ds_cfg["mask_ext"])
    fov_files = _list_files(fov_dir, ds_cfg.get("fov_ext", [])) if fov_dir else []

    items = []
    for img_path in img_files:
        mask_path = find_mask(img_path.stem, mask_files, ds_cfg["match_mode"])
        if mask_path is None:
            continue
        fov_path = find_fov(img_path.stem, fov_files, ds_cfg["fov_mode"])
        items.append((img_path, mask_path, fov_path))
    return items


def collect_items(dataset_name, ds_cfg, project_root, eval_all=False):
    """统一入口：根据 eval_all 决定用哪套收集逻辑。"""
    if dataset_name == "DRIVE":
        return collect_test_images(dataset_name, ds_cfg, project_root)
    if eval_all:
        return collect_all_images(dataset_name, ds_cfg, project_root)
    return collect_split_test_images(dataset_name, ds_cfg, project_root)


# ==================== 滑窗推理 ====================
@torch.no_grad()
def sliding_window_predict(model, img_tensor, device, use_tta=True):
    C, H, W = img_tensor.shape

    def positions(total):
        if total <= PATCH_SIZE:
            return [0]
        pos = list(range(0, total - PATCH_SIZE + 1, STRIDE))
        if pos[-1] + PATCH_SIZE < total:
            pos.append(total - PATCH_SIZE)
        return pos

    y_pos = positions(H)
    x_pos = positions(W)

    prob_sum = np.zeros((H, W), dtype=np.float32)
    count = np.zeros((H, W), dtype=np.float32)

    def _forward(x_batch):
        out = model.forward_student(x_batch)
        logits = out[0] if isinstance(out, (tuple, list)) else out
        return torch.sigmoid(logits)

    for y in y_pos:
        for x in x_pos:
            patch = img_tensor[:, y:y + PATCH_SIZE, x:x + PATCH_SIZE]
            ph, pw = patch.shape[1], patch.shape[2]

            if ph < PATCH_SIZE or pw < PATCH_SIZE:
                pad_patch = torch.zeros(3, PATCH_SIZE, PATCH_SIZE,
                                        device=patch.device)
                pad_patch[:, :ph, :pw] = patch
                patch_in = pad_patch
            else:
                patch_in = patch

            patch_in = patch_in.unsqueeze(0)

            if use_tta:
                p = _forward(patch_in)
                p_h = torch.flip(_forward(torch.flip(patch_in, dims=[3])),
                                 dims=[3])
                p_v = torch.flip(_forward(torch.flip(patch_in, dims=[2])),
                                 dims=[2])
                p = (p + p_h + p_v) / 3.0
            else:
                p = _forward(patch_in)

            p = p[0, 0, :ph, :pw].cpu().numpy()
            prob_sum[y:y + ph, x:x + pw] += p
            count[y:y + ph, x:x + pw] += 1

    prob = prob_sum / (count + 1e-6)
    return prob


@torch.no_grad()
def compute_cldice_metric(prob, gt_bin, device):
    """
    计算 clDice 指标，复用 losses.cldice_loss 中的 clDiceLoss
    """
    prob_t = torch.from_numpy(prob).float().unsqueeze(0).unsqueeze(0).to(device)
    gt_t = torch.from_numpy(gt_bin).float().unsqueeze(0).unsqueeze(0).to(device)

    # 将概率转回 logits
    prob_t = torch.clamp(prob_t, 1e-6, 1.0 - 1e-6)
    pred_logits = torch.logit(prob_t)

    # 实例化 Loss 并计算 (Loss = 1 - clDice)
    cldice_loss_fn = clDiceLoss().to(device)
    loss = cldice_loss_fn(pred_logits, gt_t)

    # 返回 clDice 指标
    return 1.0 - loss.item()


# ==================== 整图评估 ====================
@torch.no_grad()
def evaluate_dataset_whole(model, dataset_name, ds_cfg, project_root,
                            cfg, device, label="", verbose=False,
                            save_dir=None, eval_all=False):
    items = collect_items(dataset_name, ds_cfg, project_root, eval_all=eval_all)

    if not items:
        print(f"  [警告] {dataset_name} 无 test 图")
        return None

    tag = " (eval_all)" if eval_all and dataset_name != "DRIVE" else ""
    print(f"\n  [{label}] {dataset_name}: {len(items)} 张整图{tag}")

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        print(f"  保存预测 → {save_dir}")

    model.eval()
    all_metrics = []
    pre_cfg = cfg["preprocess"]

    # 初始化混淆矩阵累加器
    total_tp, total_fp, total_tn, total_fn = 0, 0, 0, 0

    for idx, (img_path, mask_path, fov_path) in enumerate(
            tqdm(items, desc=f"{label}/{dataset_name}", leave=False)):
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue

        img_bgr = apply_clahe(img_bgr,
                              clip_limit=pre_cfg["clahe_clip"],
                              tile_grid=tuple(pre_cfg["clahe_grid"]))
        img_bgr = apply_gamma(img_bgr, gamma=pre_cfg["gamma"])
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        gt = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if gt is None:
            continue
        if gt.shape[:2] != img_rgb.shape[:2]:
            gt = cv2.resize(gt, (img_rgb.shape[1], img_rgb.shape[0]),
                            interpolation=cv2.INTER_NEAREST)
        gt_bin = (gt > 127).astype(np.uint8)

        if fov_path is not None:
            fov = cv2.imread(str(fov_path), cv2.IMREAD_GRAYSCALE)
            if fov is None or fov.shape[:2] != img_rgb.shape[:2]:
                fov = np.full(img_rgb.shape[:2], 255, dtype=np.uint8)
            else:
                fov = (fov > 127).astype(np.uint8)
        else:
            fov = np.ones(img_rgb.shape[:2], dtype=np.uint8)

        img_tensor = torch.from_numpy(
            img_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
        ).to(device)

        prob = sliding_window_predict(model, img_tensor, device,
                                       use_tta=cfg["eval"]["use_tta"])
        pred_bin = (prob > cfg["eval"]["threshold"]).astype(np.uint8)

        if save_dir is not None:
            save_prediction_visuals(save_dir, img_path.stem,
                                    img_rgb, prob, pred_bin, gt_bin, fov)

        # 累加混淆矩阵数值（只在 FOV 内计算）
        fov_bool = fov.astype(bool)
        p = pred_bin.astype(bool) & fov_bool
        g = gt_bin.astype(bool) & fov_bool
        tp = int(np.sum(p & g))
        fp = int(np.sum(p & ~g))
        fn = int(np.sum(~p & g))
        tn = int(np.sum(~p & ~g))

        total_tp += tp
        total_fp += fp
        total_tn += tn
        total_fn += fn

        cm = compute_confusion_matrix(pred_bin, gt_bin, fov)
        m = compute_metrics_from_cm(cm)
        m["AUC"] = compute_auc(prob, gt_bin, fov)
        m["Betti0"] = betti0_error(pred_bin, gt_bin)
        m["EndpointDiff"] = endpoint_count_diff(pred_bin, gt_bin)

        # 计算 clDice
        m["clDice"] = compute_cldice_metric(prob, gt_bin, device)

        thin_thr, med_thr = DATASET_STRATIFIED_THRESHOLDS.get(
            dataset_name, DEFAULT_THRESHOLDS)
        layer = width_stratified_metrics(pred_bin, gt_bin,
                                          thin_thr=thin_thr,
                                          medium_thr=med_thr,
                                          fov_mask=fov)
        for k, v in layer.items():
            m[f"{k}_Sensitivity"] = v["Sensitivity"]
            m[f"{k}_Dice"] = v["Dice"]

        all_metrics.append(m)

        if verbose and (idx < 3 or idx == len(items) - 1):
            print(f"      [{img_path.name}] Dice={m['Dice']:.4f} "
                  f"thin_Sens={m.get('thin_Sensitivity', 0):.4f} "
                  f"clDice={m['clDice']:.4f}")

    if not all_metrics:
        return None

    result = {k: float(np.mean([m[k] for m in all_metrics]))
              for k in all_metrics[0]}
    result["_n_images"] = len(all_metrics)

    # 将混淆矩阵元素放入返回结果
    result["TP"] = total_tp
    result["FP"] = total_fp
    result["TN"] = total_tn
    result["FN"] = total_fn

    return result


# ==================== 加载模型 ====================
def build_and_load_model(ckpt_path, cfg, device):
    model_cfg = cfg.get("model", {})
    n_teachers = len(cfg.get("source_domains",
                             ["DRIVE", "STARE", "CHASE_DB1"]))
    model = TopoMTDFramework(
        num_teachers=n_teachers,
        use_sse=model_cfg.get("use_sse", True),
        use_cfe=model_cfg.get("use_cfe", True),
        use_mamba=model_cfg.get("use_mamba", False),
        base_ch=model_cfg.get("base_ch", 64),
        d_state=model_cfg.get("d_state", 16),
        d_conv=model_cfg.get("d_conv", 4),
        mamba_expand=model_cfg.get("mamba_expand", 2),
        use_multiscale=model_cfg.get("use_multiscale", True)).to(device)

    state = torch.load(str(ckpt_path), map_location=device)
    has_prefix = any(k.startswith("student.") for k in state.keys())

    if not has_prefix:
        new_state = {}
        for k, v in state.items():
            new_state[f"student.{k}"] = v
            for t_idx in range(n_teachers):
                new_state[f"teachers.{t_idx}.{k}"] = v
        missing, unexpected = model.load_state_dict(new_state, strict=False)
        print(f"    加载: student 单独 ({len(state)} keys), "
              f"missing={len(missing)}, unexpected={len(unexpected)}")
    else:
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"    加载: 完整 framework ({len(state)} keys), "
              f"missing={len(missing)}, unexpected={len(unexpected)}")

    model.eval()
    return model


# ==================== 检查已有 prob.npy 是否完整 ====================
def has_complete_probs(save_root, label, ds_name, n_expected):
    """save_root/<label>/<ds_name>/ 下 _prob.npy 数量是否 >= n_expected。"""
    if save_root is None:
        return False
    d = save_root / label / ds_name
    if not d.is_dir():
        return False
    n = len(list(d.glob("*_prob.npy")))
    return n >= n_expected


# ==================== 混淆矩阵绘制 ====================
def save_cm_image(tn, fp, fn, tp, save_path, title):
    """
    绘制 2x2 混淆矩阵并保存为图片
    行表示真实标签 (True)，列表示预测标签 (Predicted)
    """
    # 构建矩阵: 左上 TN, 右上 FP, 左下 FN, 右下 TP
    cm = np.array([[tn, fp],
                   [fn, tp]])

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    # 设置坐标轴标签
    classes = ['Background', 'Vessel']
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=classes, yticklabels=classes,
           title=title,
           ylabel='True label',
           xlabel='Predicted label')

    # 旋转 x 轴标签
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # 在方格中写入数值
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            # 使用格式化输出，防止数字过长
            text = f"{cm[i, j]:,}"
            ax.text(j, i, text,
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=12)

    fig.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


# ==================== Main ====================
def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--ckpts", nargs="+", default=DEFAULT_CKPTS,
                        help="多个 checkpoint 路径")
    parser.add_argument("--labels", nargs="+", default=DEFAULT_LABELS,
                        help="与 ckpts 一一对应")
    parser.add_argument("--datasets", nargs="+", default=["HRF"])
    parser.add_argument("--no-tta", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--no-save", action="store_true",
                        help="不保存预测结果（只算指标，加速）")
    parser.add_argument("--save_dir", type=str,
                        default="results/predictions",
                        help="预测保存根目录")
    parser.add_argument("--hrf_full",
                        action=argparse.BooleanOptionalAction,
                        default=DEFAULT_HRF_FULL,
                        help="HRF 使用全部原图（默认开启；--no-hrf_full 退回 config split）")
    parser.add_argument("--eval_all", action="store_true",
                        help="所有非 DRIVE 数据集都用全部原图")
    parser.add_argument("--skip-existing", action="store_true",
                        help="已有完整 prob.npy 的模型自动跳过（按 label × dataset 判断）")
    args = parser.parse_args()

    project_root = get_project_root()
    cfg = yaml.safe_load(open(project_root / "configs" / "config.yaml",
                              encoding="utf-8"))
    if args.no_tta:
        cfg["eval"]["use_tta"] = False

    device = torch.device(cfg["train"]["device"]
                          if torch.cuda.is_available() else "cpu")

    labels = args.labels
    if labels is None:
        labels = [Path(p).stem for p in args.ckpts]
    assert len(labels) == len(args.ckpts), \
        f"labels 数量 {len(labels)} != ckpts 数量 {len(args.ckpts)}"

    save_root = project_root / args.save_dir if not args.no_save else None

    print("=" * 80)
    print(">>> 整图级多模型对比 + 预测保存 <<<")
    print(f"设备:       {device}")
    print(f"TTA:        {'ON' if cfg['eval']['use_tta'] else 'OFF'}")
    print(f"数据集:     {args.datasets}")
    print(f"Patch:      {PATCH_SIZE}×{PATCH_SIZE}, stride={STRIDE}")
    print(f"预处理:     CLAHE(clip={cfg['preprocess']['clahe_clip']}) "
          f"+ Gamma({cfg['preprocess']['gamma']})")
    print(f"HRF 全量:   {args.hrf_full}")
    print(f"eval_all:   {args.eval_all}")
    print(f"skip_existing: {args.skip_existing}")
    print(f"对比模型:   {len(args.ckpts)} 个")
    for lbl, ck in zip(labels, args.ckpts):
        print(f"  [{lbl:<25s}] ← {ck}")
    if save_root is not None:
        print(f"预测保存根: {save_root}")
    else:
        print("预测保存:   OFF（--no-save）")
    print("=" * 80)

    all_results = {}
    skipped_labels = []

    for label, ckpt_rel in zip(labels, args.ckpts):
        ckpt_path = project_root / ckpt_rel
        if not ckpt_path.exists():
            print(f"\n✗ 跳过 {label}：checkpoint 不存在 {ckpt_path}")
            continue

        if args.skip_existing and save_root is not None:
            all_complete = True
            for ds_name in args.datasets:
                if ds_name not in cfg["datasets"]:
                    continue
                ds_cfg = cfg["datasets"][ds_name]
                ds_eval_all = args.eval_all or (ds_name == "HRF" and args.hrf_full)
                items = collect_items(ds_name, ds_cfg, project_root,
                                      eval_all=ds_eval_all)
                n_expected = len(items)
                if not has_complete_probs(save_root, label, ds_name, n_expected):
                    all_complete = False
                    break

            if all_complete:
                print(f"\n⏭ 跳过 {label}：已有完整 prob.npy")
                skipped_labels.append(label)
                continue

        print(f"\n{'#'*80}")
        print(f"# 模型: {label}")
        print(f"# Checkpoint: {ckpt_rel}")
        print(f"{'#'*80}")

        model = build_and_load_model(ckpt_path, cfg, device)

        results = {}
        for ds_name in args.datasets:
            if ds_name not in cfg["datasets"]:
                print(f"  [跳过] {ds_name} 不在 config")
                continue

            ds_eval_all = args.eval_all or (ds_name == "HRF" and args.hrf_full)

            ds_save_dir = None
            if save_root is not None:
                ds_save_dir = save_root / label / ds_name

            r = evaluate_dataset_whole(
                model, ds_name, cfg["datasets"][ds_name],
                project_root, cfg, device, label=label,
                verbose=args.verbose, save_dir=ds_save_dir,
                eval_all=ds_eval_all)
            if r is not None:
                results[ds_name] = r

        all_results[label] = results

        del model
        torch.cuda.empty_cache()

    # ==================== 终端汇总对比 ====================
    print("\n" + "=" * 80)
    print("汇总对比（整图级）")
    if skipped_labels:
        print(f"⚠ 跳过的模型（不进汇总）: {skipped_labels}")
    print("=" * 80)

    for ds_name in args.datasets:
        entries = []
        for label in labels:
            if label in all_results and ds_name in all_results[label]:
                entries.append((label, all_results[label][ds_name]))

        if not entries:
            continue

        n_imgs = entries[0][1].get("_n_images", "?")
        print(f"\n[数据集: {ds_name}]  (n={n_imgs})")
        print(f"{'模型':<28} {'Dice':>8} {'AUC':>8} {'IoU':>8} "
              f"{'thin_S':>8} {'thin_D':>8} {'med_S':>8} {'thick_S':>8} "
              f"{'clDice':>8} {'Betti0':>9} {'Endpt':>8}")
        print("-" * 150)

        baseline_label, baseline_r = entries[0]
        print(f"{baseline_label:<28} "
              f"{baseline_r['Dice']:>8.4f} "
              f"{baseline_r['AUC']:>8.4f} "
              f"{baseline_r['IoU']:>8.4f} "
              f"{baseline_r.get('thin_Sensitivity', 0):>8.4f} "
              f"{baseline_r.get('thin_Dice', 0):>8.4f} "
              f"{baseline_r.get('medium_Sensitivity', 0):>8.4f} "
              f"{baseline_r.get('thick_Sensitivity', 0):>8.4f} "
              f"{baseline_r.get('clDice', 0):>8.4f} "
              f"{baseline_r['Betti0']:>9.2f} "
              f"{baseline_r.get('EndpointDiff', 0):>8.2f}")

        for label, r in entries[1:]:
            d_dice = r['Dice'] - baseline_r['Dice']
            d_thin_s = r.get('thin_Sensitivity', 0) - baseline_r.get('thin_Sensitivity', 0)
            d_thin_d = r.get('thin_Dice', 0) - baseline_r.get('thin_Dice', 0)
            d_thick = r.get('thick_Sensitivity', 0) - baseline_r.get('thick_Sensitivity', 0)
            d_betti = r['Betti0'] - baseline_r['Betti0']
            d_endpt = r.get('EndpointDiff', 0) - baseline_r.get('EndpointDiff', 0)
            d_cldice = r.get('clDice', 0) - baseline_r.get('clDice', 0)

            print(f"{label:<28} "
                  f"{r['Dice']:>8.4f} "
                  f"{r['AUC']:>8.4f} "
                  f"{r['IoU']:>8.4f} "
                  f"{r.get('thin_Sensitivity', 0):>8.4f} "
                  f"{r.get('thin_Dice', 0):>8.4f} "
                  f"{r.get('medium_Sensitivity', 0):>8.4f} "
                  f"{r.get('thick_Sensitivity', 0):>8.4f} "
                  f"{r.get('clDice', 0):>8.4f} "
                  f"{r['Betti0']:>9.2f} "
                  f"{r.get('EndpointDiff', 0):>8.2f}")
            print(f"{'  Δ vs ' + baseline_label:<28} "
                  f"{d_dice:>+8.4f} "
                  f"{'':>8} "
                  f"{'':>8} "
                  f"{d_thin_s:>+8.4f} "
                  f"{d_thin_d:>+8.4f} "
                  f"{'':>8} "
                  f"{d_thick:>+8.4f} "
                  f"{d_cldice:>+8.4f} "
                  f"{d_betti:>+9.2f} "
                  f"{d_endpt:>+8.2f}")

    # ==================== 保存文本汇总 ====================
    out_dir = project_root / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "summary_whole_compare.txt"

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("整图级多模型对比评估\n")
        f.write(f"TTA: {cfg['eval']['use_tta']}\n")
        f.write(f"hrf_full: {args.hrf_full}\n")
        f.write(f"eval_all: {args.eval_all}\n")
        f.write(f"skip_existing: {args.skip_existing}\n")
        f.write(f"Patch: {PATCH_SIZE}×{PATCH_SIZE}, stride={STRIDE}\n")
        f.write(f"数据集: {args.datasets}\n\n")
        if skipped_labels:
            f.write(f"跳过的模型（不进汇总）: {skipped_labels}\n\n")
        f.write("模型:\n")
        for lbl, ck in zip(labels, args.ckpts):
            f.write(f"  {lbl}: {ck}\n")
        f.write("\n")

        for ds_name in args.datasets:
            entries = [(lbl, all_results[lbl][ds_name])
                       for lbl in labels
                       if lbl in all_results and ds_name in all_results[lbl]]
            if not entries:
                continue

            n_imgs = entries[0][1].get("_n_images", "?")
            f.write(f"\n{'='*70}\n[数据集: {ds_name}]  (n={n_imgs})\n{'='*70}\n")
            for label, r in entries:
                f.write(f"\n[{label}] ({r.get('_n_images', '?')} 张图)\n")
                for k, v in r.items():
                    if k.startswith("_"):
                        continue
                    if isinstance(v, float):
                        f.write(f"  {k}: {v:.6f}\n")
                    elif isinstance(v, int):
                        f.write(f"  {k}: {v}\n")

    print(f"\n结果已保存: {out_path}")

    # ==================== 保存混淆矩阵 JSON ====================
    cm_data = {}
    for ds_name in args.datasets:
        cm_data[ds_name] = {}
        for label in labels:
            if label in all_results and ds_name in all_results[label]:
                r = all_results[label][ds_name]
                cm_data[ds_name][label] = {
                    "TP": r.get("TP", 0),
                    "FP": r.get("FP", 0),
                    "TN": r.get("TN", 0),
                    "FN": r.get("FN", 0)
                }

    cm_out_path = out_dir / "confusion_matrix.json"
    with open(cm_out_path, "w", encoding="utf-8") as f:
        json.dump(cm_data, f, indent=2, ensure_ascii=False)
    print(f"混淆矩阵已保存: {cm_out_path}")

    # ==================== 保存混淆矩阵图片 ====================
    cm_img_dir = out_dir / "confusion_matrices"
    cm_img_dir.mkdir(parents=True, exist_ok=True)

    print(f"正在生成混淆矩阵图片至: {cm_img_dir}")
    for ds_name, models_data in cm_data.items():
        for label, data in models_data.items():
            img_path = cm_img_dir / f"cm_{ds_name}_{label}.png"
            title = f"Confusion Matrix: {label} ({ds_name})"
            save_cm_image(
                tn=data["TN"], fp=data["FP"],
                fn=data["FN"], tp=data["TP"],
                save_path=img_path, title=title
            )
    print(f"混淆矩阵图片保存完成！")

    if save_root is not None:
        print(f"\n预测结果已保存到: {save_root}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        print(f"\n评估异常: {type(e).__name__}: {e}")
        traceback.print_exc()
        sys.exit(1)
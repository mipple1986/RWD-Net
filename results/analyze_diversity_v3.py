
import sys, argparse, random, re, json
import yaml
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from pathlib import Path
from scipy.ndimage import label
from skimage.morphology import skeletonize

from models.topomtd import TopoMTDFramework
from utils.metrics import (compute_confusion_matrix, compute_metrics_from_cm,
                           width_stratified_metrics, betti0_error,
                           betti0_relative_error, compute_auc)


PATCH_SIZE = 512
STRIDE = 128
DATASET_STRATIFIED_THRESHOLDS = {
    "DRIVE":     (2, 4),
    "STARE":     (3, 5),
    "CHASE_DB1": (3, 6),
    "HRF":       (3, 7),
}
DEFAULT_THRESHOLDS = (3, 7)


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
            if f.stem.startswith(img_stem + ".") or \
               f.stem.startswith(img_stem + "_"):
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


def collect_test_images(dataset_name, ds_cfg, project_root):
    """DRIVE: pool=test 的 source"""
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
        fov_files = _list_files(fov_dir, ds_cfg.get("fov_ext", [])) \
            if fov_dir else []
        for img_path in img_files:
            mask_path = find_mask(img_path.stem, mask_files,
                                   ds_cfg["match_mode"])
            if mask_path is None:
                continue
            fov_path = find_fov(img_path.stem, fov_files,
                                 ds_cfg["fov_mode"])
            items.append((img_path, mask_path, fov_path))
    return items


def collect_split_test_images(dataset_name, ds_cfg, project_root):
    """STARE/CHASE: 复现 split test subset"""
    root = project_root / ds_cfg["root"]
    src = ds_cfg["sources"][0]
    img_dir = root / src["img_dir"]
    mask_dir = root / src["mask_dir"]
    fov_dir = root / src["fov_dir"] if src.get("fov_dir") else None
    img_files = _list_files(img_dir, ds_cfg["img_ext"])
    mask_files = _list_files(mask_dir, ds_cfg["mask_ext"])
    fov_files = _list_files(fov_dir, ds_cfg.get("fov_ext", [])) \
        if fov_dir else []

    all_items = []
    for img_path in img_files:
        mask_path = find_mask(img_path.stem, mask_files,
                               ds_cfg["match_mode"])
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
        return all_items[n_val:n_val + n_test]
    elif method == "official":
        sorted_items = sorted(all_items, key=lambda x: x[0].name)
        tc = split_cfg["train_count"]
        ec = split_cfg["test_count"]
        return sorted_items[tc:tc + ec]
    return []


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
                pad = torch.zeros(3, PATCH_SIZE, PATCH_SIZE,
                                   device=patch.device)
                pad[:, :ph, :pw] = patch
                patch_in = pad
            else:
                patch_in = patch
            patch_in = patch_in.unsqueeze(0)

            if use_tta:
                p = _forward(patch_in)
                p_h = torch.flip(
                    _forward(torch.flip(patch_in, dims=[3])), dims=[3])
                p_v = torch.flip(
                    _forward(torch.flip(patch_in, dims=[2])), dims=[2])
                p = (p + p_h + p_v) / 3.0
            else:
                p = _forward(patch_in)

            p = p[0, 0, :ph, :pw].cpu().numpy()
            prob_sum[y:y + ph, x:x + pw] += p
            count[y:y + ph, x:x + pw] += 1

    return prob_sum / (count + 1e-6)


# ==================== 指标计算 ====================
def compute_cldice(pred_bin, target, fov=None):
    """中心线 Dice。"""
    if fov is not None:
        pred_bin = pred_bin * fov
        target = target * fov
    skel_pred = skeletonize(pred_bin > 0).astype(np.uint8)
    skel_target = skeletonize(target > 0).astype(np.uint8)
    tprec = (skel_pred * target).sum() / (skel_pred.sum() + 1e-6)
    tsens = (skel_target * pred_bin).sum() / (skel_target.sum() + 1e-6)
    return float(2 * tprec * tsens / (tprec + tsens + 1e-6))


def compute_boundary_f1(pred_bin, target, tol=2, fov=None):
    """边界 F1（在边界 ±tol 像素内匹配）。"""
    if fov is not None:
        pred_bin = pred_bin * fov
        target = target * fov
    kernel = np.ones((3, 3), np.uint8)
    b_pred = cv2.dilate(pred_bin.astype(np.uint8), kernel, 1) - \
             cv2.erode(pred_bin.astype(np.uint8), kernel, 1)
    b_target = cv2.dilate(target.astype(np.uint8), kernel, 1) - \
               cv2.erode(target.astype(np.uint8), kernel, 1)
    kernel_tol = np.ones((tol * 2 + 1, tol * 2 + 1), np.uint8)
    b_pred_dil = cv2.dilate(b_pred, kernel_tol, 1)
    b_target_dil = cv2.dilate(b_target, kernel_tol, 1)
    tp = ((b_pred > 0) & (b_target_dil > 0)).sum()
    fp = ((b_pred > 0) & (b_target_dil == 0)).sum()
    fn = ((b_target > 0) & (b_pred_dil == 0)).sum()
    prec = tp / (tp + fp + 1e-6)
    rec = tp / (tp + fn + 1e-6)
    return float(2 * prec * rec / (prec + rec + 1e-6))


def compute_over_seg(pred_bin, target, fov=None):
    """过分割率：预测血管面积 / GT 血管面积。"""
    if fov is not None:
        pred_bin = pred_bin * fov
        target = target * fov
    p_area = pred_bin.sum()
    t_area = target.sum()
    return float((p_area + 1e-6) / (t_area + 1e-6))


# ==================== 模型加载 ====================
def load_student(ckpt_path, cfg, device):
    model_cfg = cfg.get("model", {})
    model = TopoMTDFramework(
        num_teachers=3,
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
        new_state = {f"student.{k}": v for k, v in state.items()}
        model.load_state_dict(new_state, strict=False)
    else:
        model.load_state_dict(state, strict=False)
    model.eval()
    return model


# ==================== 单数据集评估 ====================
@torch.no_grad()
def evaluate_on_dataset(model, items, dataset_name, cfg, device,
                         use_tta=True):
    """在单个数据集上评估，返回每张图的指标 list。"""
    model.eval()
    pre_cfg = cfg["preprocess"]
    thin_thr, med_thr = DATASET_STRATIFIED_THRESHOLDS.get(
        dataset_name, DEFAULT_THRESHOLDS)

    results = []
    for img_path, mask_path, fov_path in tqdm(
            items, desc=f"    {dataset_name}", leave=False):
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
            img_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0).to(device)
        prob = sliding_window_predict(model, img_tensor, device,
                                       use_tta=use_tta)
        pred_bin = (prob > cfg["eval"]["threshold"]).astype(np.uint8)

        # 计算指标
        cm = compute_confusion_matrix(pred_bin, gt_bin, fov)
        m = compute_metrics_from_cm(cm)
        m["Dice"] = m["Dice"]
        m["clDice"] = compute_cldice(pred_bin, gt_bin, fov)
        m["B_F1"] = compute_boundary_f1(pred_bin, gt_bin, tol=2, fov=fov)
        m["over_seg"] = compute_over_seg(pred_bin, gt_bin, fov)

        # 细血管 Dice
        layer = width_stratified_metrics(pred_bin, gt_bin,
                                          thin_thr=thin_thr,
                                          medium_thr=med_thr,
                                          fov_mask=fov)
        m["thin_Dice"] = layer["thin"]["Dice"]

        results.append({
            "name": img_path.name,
            "prob": prob,
            "pred_bin": pred_bin,
            "gt_bin": gt_bin,
            "fov": fov,
            "metrics": m,
        })
    return results


# ==================== 相关系数 ====================
def compute_avg_corr(target_results, all_results_by_spec, spec_name):
    """计算当前 spec 与其他所有 spec 的预测相关系数平均。"""
    my_results = all_results_by_spec[spec_name]
    corrs = []
    for other_name, other_results in all_results_by_spec.items():
        if other_name == spec_name:
            continue
        # 逐图算相关系数
        per_img_corrs = []
        for r1, r2 in zip(my_results, other_results):
            p1 = r1["prob"].flatten()
            p2 = r2["prob"].flatten()
            fov = r1["fov"].flatten()
            mask = fov > 0
            p1 = p1[mask]
            p2 = p2[mask]
            if p1.std() < 1e-6 or p2.std() < 1e-6:
                continue
            per_img_corrs.append(np.corrcoef(p1, p2)[0, 1])
        if per_img_corrs:
            corrs.append(np.mean(per_img_corrs))
    return float(np.mean(corrs)) if corrs else 0.0


# ==================== 互补性度量 (替换失效的 avg_corr) ====================
def _fg_pearson(p1, p2, gt_bin, fov):
    """只在【前景像素(GT血管交FOV)】上算 Pearson，去掉背景稀释。"""
    m = (gt_bin > 0) & (fov > 0)
    a, b = p1[m], p2[m]
    if a.size < 8 or a.std() < 1e-6 or b.std() < 1e-6:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _qstatistic(pred1, pred2, gt_bin, fov):
    """Yule Q：衡量两模型是否'犯不同的错'。Q<0 表示错误负相关即互补。"""
    m = fov > 0
    g = gt_bin[m]
    c1 = (pred1[m] == g)
    c2 = (pred2[m] == g)
    n11 = float((c1 & c2).sum())
    n00 = float((~c1 & ~c2).sum())
    n10 = float((c1 & ~c2).sum())
    n01 = float((~c1 & c2).sum())
    num = n11 * n00 - n01 * n10
    den = n11 * n00 + n01 * n10 + 1e-9
    return float(num / den)


def _err_overlap(pred1, pred2, gt_bin, fov):
    """两模型错误区域(预测!=GT)的 IoU。越低表示错误越不重叠即越互补。"""
    m = fov > 0
    e1 = (pred1[m] != gt_bin[m])
    e2 = (pred2[m] != gt_bin[m])
    inter = float((e1 & e2).sum())
    union = float((e1 | e2).sum()) + 1e-9
    return float(inter / union)


def compute_pairwise_diversity(all_preds, ds_ref):
    """对所有 spec 两两计算 (前景 Pearson / Yule Q / 错误重叠 IoU)，
    返回 spec 列表 + 三张 N*N 矩阵(dict-of-dict)。这次真正落盘可出热力图。"""
    specs = list(all_preds.keys())
    ref_items = {s: all_preds[s][ds_ref] for s in specs}
    fg_corr = {s: {} for s in specs}
    qstat = {s: {} for s in specs}
    err_ov = {s: {} for s in specs}
    for si in specs:
        for sj in specs:
            if si == sj:
                fg_corr[si][sj] = 1.0
                qstat[si][sj] = 1.0
                err_ov[si][sj] = 1.0
                continue
            fgs, qs, eos = [], [], []
            for r1, r2 in zip(ref_items[si], ref_items[sj]):
                fg = _fg_pearson(r1["prob"], r2["prob"], r1["gt_bin"], r1["fov"])
                if fg is None:
                    continue
                fgs.append(fg)
                qs.append(_qstatistic(r1["pred_bin"], r2["pred_bin"],
                                      r1["gt_bin"], r1["fov"]))
                eos.append(_err_overlap(r1["pred_bin"], r2["pred_bin"],
                                        r1["gt_bin"], r1["fov"]))
            fg_corr[si][sj] = float(np.mean(fgs)) if fgs else 1.0
            qstat[si][sj] = float(np.mean(qs)) if qs else 1.0
            err_ov[si][sj] = float(np.mean(eos)) if eos else 1.0
    return specs, fg_corr, qstat, err_ov


def compute_complementarity(specs, fg_corr, qstat, err_ov):
    """把 前景相关 / Q / 错误重叠 三个方向 min-max 反转后合成 [0,1] 互补性
    得分(1=最互补)。三个指标都是越低越互补，统一反转再按 0.4/0.3/0.3 加权。"""
    def _norm_inv(mat):
        vals = [mat[a][b] for a in specs for b in specs if a != b]
        lo, hi = (min(vals), max(vals)) if vals else (0.0, 1.0)
        rng = (hi - lo) or 1e-9
        out = {a: {} for a in specs}
        for a in specs:
            for b in specs:
                if a == b:
                    out[a][b] = 0.0
                else:
                    out[a][b] = 1.0 - (mat[a][b] - lo) / rng
        return out
    inv_fg = _norm_inv(fg_corr)
    inv_q = _norm_inv(qstat)
    inv_eo = _norm_inv(err_ov)
    comp = {}
    for s in specs:
        others = [o for o in specs if o != s]
        if not others:
            comp[s] = 0.0
            continue
        comp[s] = float(np.mean([
            0.4 * inv_fg[s][o] + 0.3 * inv_q[s][o] + 0.3 * inv_eo[s][o]
            for o in others
        ]))
    return comp


def assign_roles_quadrant(summary):
    """按能力象限各取其一做教师: region(mixed_dice) /
    connectivity(clDice) / topology(thin_dice)。baseline 仅 Reference only;
    over_seg/std/dice 超标只打 need_retrain, 不淘汰(避免误杀 clce/vtdl)。"""
    roles = {}
    eligible = [s for s in summary if s != "baseline"]

    def _argmax(key):
        pool = eligible if eligible else list(summary)
        return max(pool, key=lambda s: summary[s][key]) if pool else None

    region_win = _argmax("mixed_dice")
    conn_win = _argmax("cldice")
    topo_win = _argmax("thin_dice")

    quad_of = {}
    for q, w in (("region", region_win), ("connectivity", conn_win),
                 ("topology", topo_win)):
        if w is not None:
            quad_of.setdefault(w, []).append(q)

    qnames = {"region": "Region teacher",
              "connectivity": "Connectivity teacher",
              "topology": "Topology teacher"}

    for spec, s in summary.items():
        need_retrain = bool(
            s["mixed_std"] > 0.03 or s["over_seg"] > 1.15
            or s["mixed_dice"] < 0.77
        )
        if spec == "baseline":
            role, to_b = "Reference only", False
        elif spec in quad_of:
            role = " + ".join(qnames[q] for q in quad_of[spec])
            to_b = True
        else:
            role = "Redundant (no quadrant lead)"
            to_b = False
        roles[spec] = {
            "role": role,
            "to_stage_b": to_b,
            "need_retrain": need_retrain,
            "quadrant": quad_of.get(spec, []),
        }

    seen, ordered = set(), []
    for s in [region_win, conn_win, topo_win]:
        if s and s not in seen:
            seen.add(s)
            ordered.append(s)
    return roles, ordered


# ==================== Main ====================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--specs", nargs="+", default=None,
                        help="指定要分析的 spec，默认全部")
    parser.add_argument("--datasets", nargs="+",
                        default=["DRIVE", "STARE", "CHASE_DB1"],
                        help="测试数据集")
    parser.add_argument("--no-tta", action="store_true")
    args = parser.parse_args()

    project_root = get_project_root()
    cfg = yaml.safe_load(open(project_root / "configs" / "config.yaml",
                              encoding="utf-8"))
    if args.no_tta:
        cfg["eval"]["use_tta"] = False
    device = torch.device(cfg["train"]["device"]
                          if torch.cuda.is_available() else "cpu")
    checkpoint_dir = project_root / "checkpoints"

    # 自动发现
    if args.specs is None:
        specs = []
        for f in sorted(checkpoint_dir.glob("student_*_weights.json")):
            name = f.stem.replace("student_", "").replace("_weights", "")
            specs.append(name)
    else:
        specs = args.specs

    if not specs:
        print("未找到任何 student checkpoint")
        sys.exit(1)

    print("=" * 70)
    print(">>> analyze_diversity_v2.py <<<")
    print(f"数据集:     {args.datasets}")
    print(f"专精:       {specs}")
    print(f"设备:       {device}")
    print(f"TTA:        {'ON' if cfg['eval']['use_tta'] else 'OFF'}")
    print("=" * 70)

    # 预加载所有数据集的 items
    dataset_items = {}
    for ds_name in args.datasets:
        ds_cfg = cfg["datasets"][ds_name]
        if ds_name == "DRIVE":
            items = collect_test_images(ds_name, ds_cfg, project_root)
        else:
            items = collect_split_test_images(ds_name, ds_cfg, project_root)
        dataset_items[ds_name] = items
        print(f"  {ds_name}: {len(items)} 张 test 图")

    # ============ 逐个模型推理 ============
    # all_preds[spec][ds] = results list
    all_preds = {}
    for spec in specs:
        ckpt_path = checkpoint_dir / f"student_{spec}.pth"
        if not ckpt_path.exists():
            print(f"[跳过] {ckpt_path} 不存在")
            continue

        print(f"\n[{spec}] 加载: {ckpt_path.name}")
        model = load_student(ckpt_path, cfg, device)
        all_preds[spec] = {}
        for ds_name in args.datasets:
            results = evaluate_on_dataset(
                model, dataset_items[ds_name], ds_name, cfg, device,
                use_tta=cfg["eval"]["use_tta"])
            all_preds[spec][ds_name] = results
            avg_dice = np.mean([r["metrics"]["Dice"] for r in results])
            print(f"    {ds_name}: {len(results)} 张, Dice={avg_dice:.4f}")
        del model
        torch.cuda.empty_cache()

    # ============ 计算综合指标 ============
    print("\n" + "=" * 70)
    print("综合指标计算")
    print("=" * 70)

    summary = {}
    for spec in all_preds:
        # 每个数据集的 Dice 列表
        dice_per_ds = []
        thin_dice_per_ds = []
        cldice_per_ds = []
        bf1_per_ds = []
        over_seg_per_ds = []

        for ds_name in args.datasets:
            results = all_preds[spec][ds_name]
            if not results:
                continue
            dice = np.mean([r["metrics"]["Dice"] for r in results])
            thin_dice = np.mean([r["metrics"]["thin_Dice"] for r in results])
            cldice = np.mean([r["metrics"]["clDice"] for r in results])
            bf1 = np.mean([r["metrics"]["B_F1"] for r in results])
            over_seg = np.mean([r["metrics"]["over_seg"] for r in results])
            dice_per_ds.append(dice)
            thin_dice_per_ds.append(thin_dice)
            cldice_per_ds.append(cldice)
            bf1_per_ds.append(bf1)
            over_seg_per_ds.append(over_seg)

        summary[spec] = {
            "mixed_dice": float(np.mean(dice_per_ds)) if dice_per_ds else 0.0,
            "mixed_std": float(np.std(dice_per_ds)) if dice_per_ds else 0.0,
            "thin_dice": float(np.mean(thin_dice_per_ds)) if thin_dice_per_ds else 0.0,
            "cldice": float(np.mean(cldice_per_ds)) if cldice_per_ds else 0.0,
            "b_f1": float(np.mean(bf1_per_ds)) if bf1_per_ds else 0.0,
            "over_seg": float(np.mean(over_seg_per_ds)) if over_seg_per_ds else 0.0,
        }

    # ============ 计算两两互补性矩阵 (前景相关 / Yule Q / 错误重叠) ============
    # 替换失效的 avg_corr: 原来在 FOV 全像素(含背景)算 Pearson, 背景占
    # 85-90% 把所有教师推到 0.97-0.98 饱和带, 测不出互补。改为:
    #   1) 前景像素 Pearson(去背景稀释) 2) Yule Q(<0=犯不同的错=互补)
    #   3) 错误区域 IoU(越低越互补)  并把三张真正的 N*N 矩阵落盘。
    ds_ref = args.datasets[0]
    print("\n计算两两互补性矩阵（前景 Pearson / Yule Q / 错误重叠 IoU）...")
    all_specs, fg_corr, qstat, err_ov = compute_pairwise_diversity(
        all_preds, ds_ref)
    comp = compute_complementarity(all_specs, fg_corr, qstat, err_ov)

    out_dir = project_root / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    def _save_matrix(mat, fname):
        with open(out_dir / fname, "w", encoding="utf-8") as f:
            f.write("," + ",".join(all_specs) + "\n")
            for si in all_specs:
                row = [f"{mat[si][sj]:.4f}" for sj in all_specs]
                f.write(si + "," + ",".join(row) + "\n")

    _save_matrix(fg_corr, "fg_corr_matrix.csv")
    _save_matrix(qstat, "qstat_matrix.csv")
    _save_matrix(err_ov, "err_overlap_matrix.csv")
    print("  互补性矩阵已落盘: results/fg_corr_matrix.csv, "
          "qstat_matrix.csv, err_overlap_matrix.csv")

    n_sp = len(all_specs)
    for spec in summary:
        oth = [o for o in all_specs if o != spec]
        if oth:
            summary[spec]["fg_corr"] = float(
                np.mean([fg_corr[spec][o] for o in oth]))
            summary[spec]["mean_q"] = float(
                np.mean([qstat[spec][o] for o in oth]))
            summary[spec]["err_overlap"] = float(
                np.mean([err_ov[spec][o] for o in oth]))
        else:
            summary[spec]["fg_corr"] = 1.0
            summary[spec]["mean_q"] = 1.0
            summary[spec]["err_overlap"] = 1.0
        summary[spec]["complementarity"] = comp.get(spec, 0.0)

    # ============ 计算 Marginal gain (专长象限领先 + 互补性, 非噪声排名) ============
    # 旧公式 dice_gain*(1-avg_corr)*5 + dice*0.05 里 diversity 项被淹没、
    # 常数项 dice*0.05 又拉平, 排序退化成按 Dice 排, 是噪声不是互补性。
    # 新公式: 该 spec 在其最强象限相对全场次优的归一化领先幅度 + 互补性。
    def _quad_lead(spec):
        best = 0.0
        for k in ("mixed_dice", "cldice", "thin_dice"):
            vals = sorted((s[k] for s in summary.values()), reverse=True)
            if len(vals) >= 2:
                rng = (vals[0] - vals[-1]) or 1e-9
                if summary[spec][k] == vals[0]:
                    best = max(best, (vals[0] - vals[1]) / rng)
        return best

    for spec, s in summary.items():
        s["quad_lead"] = _quad_lead(spec)
        s["marginal_gain"] = float(
            s["quad_lead"] + 0.5 * s.get("complementarity", 0.0))

    # ============ 推荐角色 (按能力象限各取其一) ============
    # 原 if 链先淘汰后判角色, vtdl 被 over_seg/std 误杀、thin 象限落空,
    # 且没有 clDice(连通)象限槽位 -> clce 无处安放。改为象限 argmax。
    roles, selected = assign_roles_quadrant(summary)

    # ============ 输出表格 ============
    print("\n" + "=" * 132)
    print("综合指标对比（按 Marginal gain = 专长领先 + 互补性 排序）")
    print("=" * 132)
    header = (f"{'Loss':<16} {'Mix-Dice':>8} {'std':>6} "
              f"{'thin_Dice':>9} {'clDice':>7} {'B-F1':>6} "
              f"{'over_seg':>8} {'fgCorr':>7} {'mean_Q':>7} {'errOv':>6} "
              f"{'Comp':>6} {'Gain':>7} {'Role':<34} {'Retrain':>7} {'ToB':>4}")
    print(header)
    print("-" * 132)

    sorted_specs = sorted(summary.keys(),
                          key=lambda x: -summary[x]["marginal_gain"])
    for spec in sorted_specs:
        s = summary[spec]
        r = roles[spec]
        to_b = "Y" if r["to_stage_b"] else "N"
        rt = "Y" if r.get("need_retrain") else "-"
        print(f"{spec:<16} {s['mixed_dice']:>8.4f} {s['mixed_std']:>6.4f} "
              f"{s['thin_dice']:>9.4f} {s['cldice']:>7.4f} "
              f"{s['b_f1']:>6.4f} {s['over_seg']:>8.4f} "
              f"{s.get('fg_corr', 0):>7.4f} {s.get('mean_q', 0):>7.4f} "
              f"{s.get('err_overlap', 0):>6.3f} "
              f"{s.get('complementarity', 0):>6.3f} "
              f"{s['marginal_gain']:>+7.4f} {r['role']:<34} "
              f"{rt:>7} {to_b:>4}")

    print("\n" + "=" * 70)
    print(f"推荐 Stage-B 教师: {selected}")
    for spec in selected:
        if roles[spec].get("need_retrain"):
            print(f"  注意 {spec} 需要重训(over_seg/std/dice 超标), "
                  f"但保留其象限专长")
    print("=" * 70)

    # ============ 保存结果 ============
    out_path = out_dir / "diversity_v2.csv"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("Loss,Mixed-test Dice,Mixed-test std,thin_Dice,clDice,"
                "B-F1,over_seg,fg_corr,mean_Q,err_overlap,complementarity,"
                "Marginal gain,Role,Need retrain,To Stage-B\n")
        for spec in sorted_specs:
            s = summary[spec]
            r = roles[spec]
            to_b = "Y" if r["to_stage_b"] else "N"
            rt = "Y" if r.get("need_retrain") else "N"
            f.write(f"{spec},{s['mixed_dice']:.4f},{s['mixed_std']:.4f},"
                    f"{s['thin_dice']:.4f},{s['cldice']:.4f},"
                    f"{s['b_f1']:.4f},{s['over_seg']:.4f},"
                    f"{s.get('fg_corr', 0):.4f},{s.get('mean_q', 0):.4f},"
                    f"{s.get('err_overlap', 0):.4f},"
                    f"{s.get('complementarity', 0):.4f},"
                    f"{s['marginal_gain']:+.4f},"
                    f"{r['role']},{rt},{to_b}\n")
    print(f"\n结果已保存: {out_path}")

    # 保存 JSON
    json_path = out_dir / "diversity_v2.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "roles": roles,
                   "recommended": selected}, f, indent=2,
                  ensure_ascii=False)
    print(f"完整数据已保存: {json_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        print(f"\n异常: {type(e).__name__}: {e}")
        traceback.print_exc()
        sys.exit(1)
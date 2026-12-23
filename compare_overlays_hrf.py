"""
compare_overlays_hrf.py — HRF 多模型 × 多 min_size overlay 对比图

颜色策略（与 test_stage_whole_compare.py 一致）：
  黄 [255,255,0] = TP（预测有 + GT 有，命中）
  红 [255,0,0]   = FP（预测有 + GT 无，误检）
  绿 [0,255,0]   = FN（预测无 + GT 有，漏检）

两种分组视图（--group_by both 默认两个都生成）：
  by_model：    每张图一个模型，列 = Original | GT | ms0 | ms5 | ... | ms100
  by_min_size： 每张图一个 min_size，列 = Original | GT | baseline | ... | seed456

输出：
  <out_root>/compare_<group>/by_model/<label>/<stem>_compare.png
  <out_root>/compare_<group>/by_min_size/ms<N>/<stem>_compare.png
  <out_root>/overlays/<label>/ms<N>/<stem>_overlay.png   （--save_individual 时）
  <out_root>/index_<group>.txt

性能优化：
  - prob.npy 只加载一次
  - 每个 (label, stem) 的连通分量标记只做一次，多 min_size 复用

用法：
  # 默认：HRF 45 张，6 模型全参与，min_sizes = 0 5 10 20 50 100
  python compare_overlays_hrf.py \
    --pred_root results/predictions \
    --labels baseline multiscale vtdl seed42 seed123 seed456

  # 只跑 ms20 / ms50，只出 by_min_size 视图
  python compare_overlays_hrf.py \
    --pred_root results/predictions \
    --groups "baseline,multiscale,vtdl,seed42,seed123,seed456" \
    --min_sizes 20 50 --group_by min_size

  # 兼容旧用法：单 min_size
  python compare_overlays_hrf.py \
    --pred_root results/predictions \
    --labels baseline seed456 --min_size 20

  # 退回 15 张
  python compare_overlays_hrf.py \
    --pred_root results/_archive_15img/paper_figures --no-hrf_full
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import cv2
import yaml
from scipy import ndimage as ndi

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import test_stage_whole_compare as tsw


DEFAULT_MIN_SIZES = [0, 5, 10, 20, 50, 100]
DEFAULT_LABELS = ["baseline", "multiscale", "vtdl",
                  "v57_seed42", "v57_seed123", "v57_seed456", "final_model", "v63", "v65_seed42", "v65_seed123", "v65_seed456"]


# ================================================================
# 后处理：预计算 + 快速过滤（多 min_size 复用）
# ================================================================
def prepare_binary(prob, threshold):
    """返回 (pred_bin, labeled, sizes)，后续多 min_size 复用。"""
    pred_bin = (prob > threshold).astype(np.uint8)
    if pred_bin.sum() == 0:
        return pred_bin, None, None
    structure = np.ones((3, 3), dtype=np.int32)
    labeled, n = ndi.label(pred_bin, structure=structure)
    if n == 0:
        return pred_bin, None, None
    sizes = ndi.sum(pred_bin, labeled, index=range(1, n + 1))
    return pred_bin, labeled, sizes


def filter_by_min_size(pred_bin, labeled, sizes, min_size):
    if min_size <= 1 or labeled is None:
        return pred_bin
    keep = np.zeros(len(sizes) + 1, dtype=bool)
    keep[1:] = sizes >= min_size
    return keep[labeled].astype(np.uint8)


# ================================================================
# 数据加载（支持 eval_all）
# ================================================================
def load_all(dataset_name, ds_cfg, pre_cfg, eval_all=False):
    if dataset_name == "DRIVE":
        items = tsw.collect_test_images(dataset_name, ds_cfg, PROJECT_ROOT)
    elif eval_all:
        items = tsw.collect_all_images(dataset_name, ds_cfg, PROJECT_ROOT)
    else:
        items = tsw.collect_split_test_images(dataset_name, ds_cfg,
                                              PROJECT_ROOT)

    data = {}
    for img_path, mask_path, fov_path in items:
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        img_bgr = tsw.apply_clahe(img_bgr,
                                  clip_limit=pre_cfg["clahe_clip"],
                                  tile_grid=tuple(pre_cfg["clahe_grid"]))
        img_bgr = tsw.apply_gamma(img_bgr, gamma=pre_cfg["gamma"])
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

        data[img_path.stem] = (img_rgb, gt_bin, fov)
    return data


# ================================================================
# overlay
# ================================================================
def draw_overlay(img_rgb, pred, gt, fov):
    if pred.shape != img_rgb.shape[:2]:
        pred = cv2.resize(pred, (img_rgb.shape[1], img_rgb.shape[0]),
                          interpolation=cv2.INTER_NEAREST)
    if gt.shape != img_rgb.shape[:2]:
        gt = cv2.resize(gt, (img_rgb.shape[1], img_rgb.shape[0]),
                        interpolation=cv2.INTER_NEAREST)
    if fov.shape != img_rgb.shape[:2]:
        fov = cv2.resize(fov, (img_rgb.shape[1], img_rgb.shape[0]),
                         interpolation=cv2.INTER_NEAREST)

    # overlay = img_rgb.copy()
    overlay = np.zeros_like(img_rgb)
    pred_b = pred.astype(bool)
    gt_b = gt.astype(bool)
    fov_b = fov.astype(bool)

    both = pred_b & gt_b & fov_b
    pred_only = pred_b & ~gt_b & fov_b
    gt_only = ~pred_b & gt_b & fov_b

    overlay[gt_only] = [0, 255, 0]
    overlay[pred_only] = [255, 0, 0]
    overlay[both] = [255, 255, 0]
    return overlay


def save_rgb(path, rgb):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def add_title_bar(img_rgb, title, bar_h=32, font_scale=None):
    h, w = img_rgb.shape[:2]
    if font_scale is None:
        font_scale = max(0.4, min(0.9, w / 1200.0))
    bar = np.full((bar_h, w, 3), 255, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1 if font_scale < 0.7 else 2
    (tw, th), _ = cv2.getTextSize(title, font, font_scale, thickness)
    x = max(0, (w - tw) // 2)
    y = (bar_h + th) // 2
    cv2.putText(bar, title, (x, y), font, font_scale,
                (0, 0, 0), thickness, cv2.LINE_AA)
    return np.vstack([bar, img_rgb])


def resize_keep_ratio(img_rgb, target_w):
    h, w = img_rgb.shape[:2]
    if w == target_w:
        return img_rgb
    scale = target_w / float(w)
    new_h = int(round(h * scale))
    return cv2.resize(img_rgb, (target_w, new_h),
                      interpolation=cv2.INTER_AREA)


def make_compare_panel(panels, target_w=None, gap=6):
    processed = []
    for title, rgb in panels:
        if target_w is not None and target_w > 0:
            rgb = resize_keep_ratio(rgb, target_w)
        rgb = add_title_bar(rgb, title)
        processed.append(rgb)

    max_h = max(p.shape[0] for p in processed)
    aligned = []
    for p in processed:
        if p.shape[0] < max_h:
            pad = np.full((max_h - p.shape[0], p.shape[1], 3), 255,
                          dtype=np.uint8)
            p = np.vstack([p, pad])
        aligned.append(p)

    if gap > 0:
        gap_col = np.full((max_h, gap, 3), 255, dtype=np.uint8)
        parts = []
        for i, p in enumerate(aligned):
            if i > 0:
                parts.append(gap_col)
            parts.append(p)
        return np.hstack(parts)
    return np.hstack(aligned)


# ================================================================
# 自动发现 label
# ================================================================
def discover_labels(pred_root, dataset):
    root = PROJECT_ROOT / pred_root
    if not root.exists():
        print(f"✗ pred_root 不存在: {root}")
        return []
    found = []
    for d in sorted(root.iterdir()):
        if d.is_dir() and (d / dataset).is_dir():
            n = len(list((d / dataset).glob("*_prob.npy")))
            if n > 0:
                found.append((d.name, n))
    if not found:
        print(f"✗ {root} 下没有 <label>/{dataset}/*_prob.npy")
        return []
    print(f"自动发现 {len(found)} 个 label（{dataset}）：")
    for name, n in found:
        print(f"  {name:<20} {n} 个 _prob.npy")
    return [name for name, _ in found]


# ================================================================
# 处理一个 group
# ================================================================
def run_one_group(group_name, labels, prob_by_label, data, common,
                  args, out_root):
    group_root = out_root / f"compare_{group_name}"
    by_model_root = group_root / "by_model"
    by_min_size_root = group_root / "by_min_size"

    group_labels_str = " | ".join(labels)
    print(f"\n[组: {group_name}] 模型 = {group_labels_str}")

    group_common = set(common)
    for label in labels:
        group_common &= set(prob_by_label[label].keys())
    group_common = sorted(group_common)
    print(f"  组内公共 stem: {len(group_common)} 张")
    print(f"  min_sizes = {args.min_sizes}")
    print(f"  group_by  = {args.group_by}")

    if not group_common:
        print(f"  ✗ 组 {group_name} 无公共 stem，跳过")
        return None

    index_lines = []
    index_lines.append("=" * 100)
    index_lines.append(f"HRF overlay 对比 — 组: {group_name}")
    index_lines.append(f"min_sizes={args.min_sizes}, "
                       f"threshold={args.threshold}, "
                       f"n_images={len(group_common)}")
    index_lines.append(f"颜色: 黄=TP(命中)  红=FP(误检)  绿=FN(漏检)")
    index_lines.append(f"模型顺序: {group_labels_str}")
    index_lines.append("=" * 100)

    target_w = args.panel_width if args.panel_width > 0 else None

    for i, stem in enumerate(group_common, 1):
        img_rgb, gt_bin, fov = data[stem]
        gt_rgb = np.dstack([gt_bin * 255] * 3).astype(np.uint8)

        # ★ 预计算每个 label 的二值图（多 min_size 复用）
        prepared = {}
        for label in labels:
            prob = np.load(prob_by_label[label][stem])
            pred_bin, labeled, sizes = prepare_binary(prob, args.threshold)
            prepared[label] = (pred_bin, labeled, sizes)

        # ★ 生成所有 (label, min_size) 的 overlay
        overlays = {}
        for label in labels:
            pred_bin, labeled, sizes = prepared[label]
            for ms in args.min_sizes:
                pred = filter_by_min_size(pred_bin, labeled, sizes, ms)
                overlays[(label, ms)] = draw_overlay(img_rgb, pred,
                                                       gt_bin, fov)

        # 保存单独 overlay（可选，默认关）
        if args.save_individual:
            for label in labels:
                for ms in args.min_sizes:
                    save_rgb(
                        out_root / "overlays" / label / f"ms{ms}"
                        / f"{stem}_overlay.png",
                        overlays[(label, ms)])

        # -------- by_model：每模型一张，列 = min_size --------
        if args.group_by in ("model", "both"):
            for label in labels:
                panels = [("Original", img_rgb), ("GT", gt_rgb)]
                for ms in args.min_sizes:
                    panels.append((f"ms{ms}", overlays[(label, ms)]))
                panel = make_compare_panel(panels, target_w=target_w)
                save_rgb(by_model_root / label / f"{stem}_compare.png",
                         panel)

        # -------- by_min_size：每 min_size 一张，列 = 模型 --------
        if args.group_by in ("min_size", "both"):
            for ms in args.min_sizes:
                panels = [("Original", img_rgb), ("GT", gt_rgb)]
                for label in labels:
                    panels.append((label, overlays[(label, ms)]))
                panel = make_compare_panel(panels, target_w=target_w)
                save_rgb(by_min_size_root / f"ms{ms}"
                         / f"{stem}_compare.png", panel)

        print(f"  [{i}/{len(group_common)}] {stem}  done")

        del overlays, prepared

    # 保存 index
    idx_path = out_root / f"index_{group_name}.txt"
    idx_path.write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    return idx_path


# ================================================================
# main
# ================================================================
def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--pred_root", type=str, default="results/predictions")
    parser.add_argument("--labels", nargs="+", default=None,
                        help="模型列表；默认 None = 6 模型全用")
    parser.add_argument("--groups", nargs="+", default=None,
                        help='分组，组内逗号分隔，如 "a,b,c" "a,d,e"')
    parser.add_argument("--all", action="store_true",
                        help="自动发现 pred_root 下所有 label")
    parser.add_argument("--dataset", type=str, default="HRF")
    # ★ 多 min_size + 兼容单值
    parser.add_argument("--min_size", type=int, default=None,
                        help="单 min_size（兼容旧用法）")
    parser.add_argument("--min_sizes", nargs="+", type=int, default=None,
                        help=f"多 min_size；默认 {DEFAULT_MIN_SIZES}")
    # ★ 视图
    parser.add_argument("--group_by", type=str, default="both",
                        choices=["model", "min_size", "both"],
                        help="model=每模型一张(列=min_size)；"
                             "min_size=每min_size一张(列=模型)；both=两者都出")
    # ★ 是否额外保存单独 overlay（6×6×45 ≈ 1620 张，磁盘大）
    parser.add_argument("--save_individual", action="store_true",
                        help="额外保存每个 (label, min_size) 的单独 overlay")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--out_dir", type=str, default=None,
                        help="默认 <pred_root>/compare")
    parser.add_argument("--panel_width", type=int, default=400,
                        help="拼接图里每列缩放宽度；0=原尺寸（文件极大）")
    parser.add_argument("--only_stems", nargs="+", default=None)
    # ★ HRF 默认 45 张
    parser.add_argument("--hrf_full",
                        action=argparse.BooleanOptionalAction,
                        default=True,
                        help="HRF 使用全部 45 张 GT；--no-hrf_full 退回 15 张")
    parser.add_argument("--eval_all", action="store_true",
                        help="所有非 DRIVE 数据集都用全部原图")
    args = parser.parse_args()

    # -------- 决定 min_sizes --------
    if args.min_sizes is not None and args.min_size is not None:
        print("✗ --min_size 和 --min_sizes 不能同时指定")
        sys.exit(1)
    if args.min_sizes is not None:
        min_sizes = sorted(set(args.min_sizes))
    elif args.min_size is not None:
        min_sizes = [args.min_size]
    else:
        min_sizes = list(DEFAULT_MIN_SIZES)
    args.min_sizes = min_sizes

    # -------- 决定 groups --------
    if args.groups:
        groups = [g.split(",") for g in args.groups]
        mode = "groups"
    elif args.all:
        found = discover_labels(args.pred_root, args.dataset)
        if not found:
            sys.exit(1)
        groups = [found]
        mode = "all"
    elif args.labels:
        groups = [args.labels]
        mode = "labels"
    else:
        # 默认：6 模型全参与
        root = PROJECT_ROOT / args.pred_root
        available = []
        if root.exists():
            for lbl in DEFAULT_LABELS:
                d = root / lbl / args.dataset
                if d.is_dir() and list(d.glob("*_prob.npy")):
                    available.append(lbl)
        if not available:
            available = discover_labels(args.pred_root, args.dataset)
        if not available:
            sys.exit(1)
        groups = [available]
        mode = "default"

    all_labels = []
    for g in groups:
        for lbl in g:
            if lbl not in all_labels:
                all_labels.append(lbl)

    print("=" * 90)
    print(">>> compare_overlays_hrf (多模型 × 多 min_size) <<<")
    print(f"pred_root      = {args.pred_root}")
    print(f"dataset        = {args.dataset}")
    print(f"mode           = {mode}")
    print(f"labels         = {all_labels}")
    print(f"min_sizes      = {args.min_sizes}")
    print(f"group_by       = {args.group_by}")
    print(f"panel_width    = {args.panel_width}")
    print(f"save_individual= {args.save_individual}")
    print(f"hrf_full       = {args.hrf_full}")
    print("=" * 90)

    # -------- 加载 prob --------
    prob_by_label = {}
    for label in all_labels:
        pred_dir = PROJECT_ROOT / args.pred_root / label / args.dataset
        if not pred_dir.exists():
            print(f"✗ {label}: 目录不存在 {pred_dir}")
            sys.exit(1)
        files = sorted(pred_dir.glob("*_prob.npy"))
        if not files:
            print(f"✗ {label}: 没有 *_prob.npy")
            sys.exit(1)
        prob_by_label[label] = {f.stem[:-5]: f for f in files}
        print(f"  [{label}] {len(files)} 张 prob")

    # -------- 加载 GT/FOV --------
    cfg = yaml.safe_load(open(PROJECT_ROOT / "configs" / "config.yaml",
                              encoding="utf-8"))
    if args.dataset not in cfg["datasets"]:
        print(f"✗ {args.dataset} 不在 config")
        sys.exit(1)
    pre_cfg = cfg["preprocess"]

    ds_eval_all = args.eval_all or (args.dataset == "HRF" and args.hrf_full)
    print(f"\n加载 {args.dataset} 原图/GT/FOV ...")
    print(f"  hrf_full={args.hrf_full}  eval_all={args.eval_all}  "
          f"→ ds_eval_all={ds_eval_all}")
    data = load_all(args.dataset, cfg["datasets"][args.dataset],
                    pre_cfg, eval_all=ds_eval_all)
    print(f"  {len(data)} 张")

    # -------- 公共 stem --------
    common = set(prob_by_label[all_labels[0]].keys())
    for label in all_labels[1:]:
        common &= set(prob_by_label[label].keys())
    common &= set(data.keys())
    common = sorted(common)
    if args.only_stems:
        common = [s for s in common if s in set(args.only_stems)]
    if not common:
        print("✗ 没有公共 stem")
        sys.exit(1)
    print(f"  公共 stem: {len(common)} 张")

    # -------- out_root --------
    out_root = (PROJECT_ROOT / args.out_dir if args.out_dir is not None
                else PROJECT_ROOT / args.pred_root / "compare")
    out_root.mkdir(parents=True, exist_ok=True)

    # -------- 逐组处理 --------
    for gi, labels in enumerate(groups, 1):
        group_name = "+".join(labels)
        if len(group_name) > 60:
            group_name = f"group{gi}"
        run_one_group(group_name, labels, prob_by_label, data, common,
                      args, out_root)

    # -------- 完成 --------
    print(f"\n完成。输出根目录: {out_root}")
    if args.group_by in ("model", "both"):
        print(f"  by_model:     <out_root>/compare_<group>/by_model/<label>/<stem>_compare.png")
        print(f"                列 = Original | GT | ms0 | ms5 | ... | ms100")
    if args.group_by in ("min_size", "both"):
        print(f"  by_min_size:  <out_root>/compare_<group>/by_min_size/ms<N>/<stem>_compare.png")
        print(f"                列 = Original | GT | baseline | ... | seed456")
    if args.save_individual:
        print(f"  单独 overlay: <out_root>/overlays/<label>/ms<N>/<stem>_overlay.png")
    print(f"  index:        <out_root>/index_<group>.txt")
    print(f"\n颜色说明：黄=TP(命中) 红=FP(误检) 绿=FN(漏检)")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        print(f"\n异常: {type(e).__name__}: {e}")
        traceback.print_exc()
        sys.exit(1)
"""
预处理脚本（v5）：
- 训练集：多尺度切块 512/384/256 + 11 种设备差异模拟增强
- 验证集：单尺度 512，stride=256
- 测试集：单尺度 512，stride=128（更密集，提升评估稳定性）

v5 改动：
  - assign_splits 支持显式 pool="val"（用于 DRIVE 的
    training / validating / testing 三目录结构）
"""
import os
import sys
import re
import random
import cv2
import numpy as np
import yaml
from tqdm import tqdm
from pathlib import Path

# 将项目根目录加入 sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.device_aug import DEVICE_VARIANTS


def get_project_root():
    return Path(__file__).resolve().parent.parent


def resolve_path(path_str, project_root):
    if path_str is None:
        return None
    p = Path(path_str)
    return p if p.is_absolute() else (project_root / p).resolve()


def load_config(project_root):
    # 兼容 config.yaml 在 configs/ 或项目根
    cfg_in_configs = project_root / "configs" / "config.yaml"
    cfg_in_root = project_root / "config.yaml"
    cfg_path = cfg_in_configs if cfg_in_configs.exists() else cfg_in_root
    with open(cfg_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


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


def _list_files(directory, extensions):
    if not directory or not directory.exists():
        return []
    exts = {e.lower() for e in extensions}
    return sorted(
        f for f in directory.iterdir()
        if f.is_file() and f.suffix.lower() in exts
    )


def find_mask(img_stem, mask_files, match_mode):
    if match_mode == "stem":
        for f in mask_files:
            if f.stem == img_stem:
                return f
        return None
    if match_mode == "stem_prefix":
        candidates = []
        for f in mask_files:
            if f.stem == img_stem:
                candidates.append((0, f))
            elif f.stem.startswith(img_stem + "."):
                candidates.append((1, f))
            elif f.stem.startswith(img_stem + "_"):
                candidates.append((1, f))
            elif f.stem.startswith(img_stem):
                candidates.append((2, f))
        if not candidates:
            return None
        candidates.sort(key=lambda x: (x[0], len(x[1].stem)))
        return candidates[0][1]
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
    raise ValueError(f"未知的 match_mode: {match_mode}")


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
    raise ValueError(f"未知的 fov_mode: {fov_mode}")


def collect_items(ds_cfg, project_root):
    root = resolve_path(ds_cfg["root"], project_root)
    items = []
    for src in ds_cfg["sources"]:
        img_dir = root / src["img_dir"]
        mask_dir = root / src["mask_dir"]
        fov_dir = root / src["fov_dir"] if src.get("fov_dir") else None
        img_files = _list_files(img_dir, ds_cfg["img_ext"])
        mask_files = _list_files(mask_dir, ds_cfg["mask_ext"])
        fov_files = _list_files(fov_dir, ds_cfg.get("fov_ext", [])) if fov_dir else []
        for img_path in img_files:
            mask_path = find_mask(img_path.stem, mask_files,
                                  ds_cfg["match_mode"])
            if mask_path is None:
                continue
            fov_path = find_fov(img_path.stem, fov_files, ds_cfg["fov_mode"])
            items.append({
                "img": img_path,
                "mask": mask_path,
                "fov": fov_path,
                "pool": src.get("pool", "all"),
            })
    return items


def assign_splits(items, ds_cfg):
    """
    支持四种划分逻辑（按优先级）：
      1. 显式 pool="val"（DRIVE：training/validating/testing 三目录）
      2. val_count（旧版 DRIVE，从 train_pool 切固定数量）
      3. split.method = ratio / official / stratified
    """
    seed = ds_cfg.get("seed", 42)
    rng = random.Random(seed)
    train_pool = [it for it in items if it["pool"] == "train"]
    val_pool = [it for it in items if it["pool"] == "val"]
    test_pool = [it for it in items if it["pool"] == "test"]
    all_pool = [it for it in items if it["pool"] == "all"]

    # ───────── 分支 1：显式 pool="val" ─────────
    if val_pool:
        for it in train_pool:
            it["split"] = "train"
        for it in val_pool:
            it["split"] = "val"
        for it in test_pool:
            it["split"] = "test"
        # all_pool 若存在（一般不会有），全归 train
        for it in all_pool:
            it["split"] = "train"
        return items

    # ───────── 分支 2：val_count ─────────
    val_count = ds_cfg.get("val_count")
    if val_count is not None:
        pool = train_pool if train_pool else all_pool
        if not pool and test_pool:
            pool = test_pool
            test_pool = []
        if not pool:
            return items
        rng.shuffle(pool)
        if test_pool:
            for i, it in enumerate(pool):
                it["split"] = "val" if i < val_count else "train"
            for it in test_pool:
                it["split"] = "test"
        else:
            n = len(pool)
            test_count = max(1, int(round(n * 0.3)))
            for i, it in enumerate(pool):
                if i < val_count:
                    it["split"] = "val"
                elif i < val_count + test_count:
                    it["split"] = "test"
                else:
                    it["split"] = "train"
        return items

    # ───────── 分支 3：split.method ─────────
    split_cfg = ds_cfg.get("split", {})
    method = split_cfg.get("method", "ratio")

    if method == "ratio":
        val_ratio = split_cfg.get("val_ratio", 0.1)
        test_ratio = split_cfg.get("test_ratio", 0.3)
        rng.shuffle(all_pool)
        n = len(all_pool)
        n_val = max(1, int(round(n * val_ratio)))
        n_test = max(1, int(round(n * test_ratio)))
        for i, it in enumerate(all_pool):
            if i < n_val:
                it["split"] = "val"
            elif i < n_val + n_test:
                it["split"] = "test"
            else:
                it["split"] = "train"
        return items

    if method == "official":
        all_pool_sorted = sorted(all_pool, key=lambda x: x["img"].name)
        tc = split_cfg["train_count"]
        ec = split_cfg["test_count"]
        vc = split_cfg.get("val_count", 0)
        train_subset = all_pool_sorted[:tc]
        test_subset = all_pool_sorted[tc:tc + ec]
        rng.shuffle(train_subset)
        for i, it in enumerate(train_subset):
            it["split"] = "val" if i < vc else "train"
        for it in test_subset:
            it["split"] = "test"
        return items

    if method == "stratified":
        groups = {}
        for it in all_pool:
            name = it["img"].stem.lower()
            if "_dr" in name:
                key = "dr"
            elif "_g" in name:
                key = "g"
            else:
                key = "h"
            groups.setdefault(key, []).append(it)
        tp = split_cfg["test_per_class"]
        vp = split_cfg["val_per_class"]
        for key, group in groups.items():
            rng.shuffle(group)
            for i, it in enumerate(group):
                if i < tp:
                    it["split"] = "test"
                elif i < tp + vp:
                    it["split"] = "val"
                else:
                    it["split"] = "train"
        return items

    raise ValueError(f"未知的 split method: {method}")


def extract_patches_multiscale(img, mask, fov, patch_sizes, stride_ratio,
                               target_size, min_vessel_ratio):
    H, W = img.shape[:2]
    patches = []
    for ps in patch_sizes:
        stride = max(1, int(ps * stride_ratio))
        y_positions = list(range(0, H - ps + 1, stride))
        x_positions = list(range(0, W - ps + 1, stride))
        if not y_positions:
            y_positions = [0]
        if not x_positions:
            x_positions = [0]
        if y_positions[-1] + ps < H:
            y_positions.append(H - ps)
        if x_positions[-1] + ps < W:
            x_positions.append(W - ps)
        for y in y_positions:
            for x in x_positions:
                img_p = img[y:y + ps, x:x + ps]
                mask_p = mask[y:y + ps, x:x + ps]
                fov_p = fov[y:y + ps, x:x + ps]
                if img_p.shape[0] != ps or img_p.shape[1] != ps:
                    continue
                if mask_p.sum() / (ps * ps) < min_vessel_ratio:
                    continue
                if ps != target_size:
                    img_p = cv2.resize(img_p, (target_size, target_size),
                                       interpolation=cv2.INTER_LINEAR)
                    mask_p = cv2.resize(mask_p, (target_size, target_size),
                                        interpolation=cv2.INTER_NEAREST)
                    fov_p = cv2.resize(fov_p, (target_size, target_size),
                                       interpolation=cv2.INTER_NEAREST)
                patches.append((img_p, mask_p, fov_p))
    return patches


def extract_patches_single(img, mask, fov, patch_size, stride,
                           min_vessel_ratio):
    H, W = img.shape[:2]
    patches = []
    y_positions = list(range(0, H - patch_size + 1, stride))
    x_positions = list(range(0, W - patch_size + 1, stride))
    if not y_positions:
        y_positions = [0]
    if not x_positions:
        x_positions = [0]
    if y_positions[-1] + patch_size < H:
        y_positions.append(H - patch_size)
    if x_positions[-1] + patch_size < W:
        x_positions.append(W - patch_size)
    for y in y_positions:
        for x in x_positions:
            img_p = img[y:y + patch_size, x:x + patch_size]
            mask_p = mask[y:y + patch_size, x:x + patch_size]
            fov_p = fov[y:y + patch_size, x:x + patch_size]
            if img_p.shape[0] != patch_size or img_p.shape[1] != patch_size:
                continue
            if mask_p.sum() / (patch_size * patch_size) < min_vessel_ratio:
                continue
            patches.append((img_p, mask_p, fov_p))
    return patches


def preprocess_dataset(dataset_name, cfg, output_root, project_root):
    ds_cfg = cfg["datasets"][dataset_name]
    pre_cfg = cfg["preprocess"]
    offline_cfg = pre_cfg.get("offline_aug", {})
    offline_enabled = offline_cfg.get("enabled", False)
    offline_datasets = offline_cfg.get("apply_to", [])
    variant_names = offline_cfg.get("variants", ["orig"])
    do_offline_aug = offline_enabled and (dataset_name in offline_datasets)

    for v in variant_names:
        if v not in DEVICE_VARIANTS:
            raise ValueError(f"未知的 variant: {v}")

    print(f"\n[{dataset_name}]")
    items = collect_items(ds_cfg, project_root)
    if not items:
        print(f"  未匹配到任何图像")
        return
    assign_splits(items, ds_cfg)

    split_counts = {"train": 0, "val": 0, "test": 0}
    for it in items:
        split_counts[it["split"]] += 1
    print(f"  图像划分: train={split_counts['train']}, "
          f"val={split_counts['val']}, test={split_counts['test']}")
    print(f"  设备模拟增强: {'启用' if do_offline_aug else '禁用'}"
          f"{' (' + str(len(variant_names)) + ' 变体)' if do_offline_aug else ''}")

    for split in ["train", "val", "test"]:
        for sub in ["images", "masks", "fov"]:
            (output_root / dataset_name / split / sub).mkdir(
                parents=True, exist_ok=True)

    stride_map = {
        "train": None,
        "val":   pre_cfg.get("val_stride", 256),
        "test":  pre_cfg.get("test_stride", 128),
    }

    patch_id = 0
    for it in tqdm(items, desc=f"处理 {dataset_name}"):
        img = cv2.imread(str(it["img"]))
        mask = cv2.imread(str(it["mask"]), cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            continue
        if mask.shape[:2] != img.shape[:2]:
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]),
                              interpolation=cv2.INTER_NEAREST)
        if it["fov"] is not None:
            fov = cv2.imread(str(it["fov"]), cv2.IMREAD_GRAYSCALE)
            if fov is not None and fov.shape[:2] != img.shape[:2]:
                fov = cv2.resize(fov, (img.shape[1], img.shape[0]),
                                 interpolation=cv2.INTER_NEAREST)
            if fov is None:
                fov = np.full(mask.shape, 255, dtype=np.uint8)
        else:
            fov = np.full(mask.shape, 255, dtype=np.uint8)

        img = apply_clahe(img, pre_cfg["clahe_clip"],
                          tuple(pre_cfg["clahe_grid"]))
        img = apply_gamma(img, pre_cfg["gamma"])
        mask_bin = (mask > 127).astype(np.uint8)
        fov_bin = (fov > 127).astype(np.uint8)

        split = it["split"]
        if split == "train":
            patches = extract_patches_multiscale(
                img, mask_bin, fov_bin,
                patch_sizes=pre_cfg.get("patch_sizes", [512]),
                stride_ratio=pre_cfg.get("stride_ratio", 0.5),
                target_size=pre_cfg["patch_size"],
                min_vessel_ratio=pre_cfg.get("min_vessel_ratio", 0.001),
            )
        else:
            patches = extract_patches_single(
                img, mask_bin, fov_bin,
                patch_size=pre_cfg["patch_size"],
                stride=stride_map[split],
                min_vessel_ratio=pre_cfg.get("min_vessel_ratio", 0.001),
            )

        out_img = output_root / dataset_name / split / "images"
        out_mask = output_root / dataset_name / split / "masks"
        out_fov = output_root / dataset_name / split / "fov"

        for img_p, mask_p, fov_p in patches:
            if do_offline_aug and split == "train":
                for vname in variant_names:
                    aug_fn = DEVICE_VARIANTS[vname]
                    img_aug, mask_aug, fov_aug = aug_fn(
                        img_p.copy(), mask_p.copy(), fov_p.copy())
                    fname = (f"{dataset_name}_{it['img'].stem}_"
                             f"{patch_id:06d}_{vname}.png")
                    cv2.imwrite(str(out_img / fname), img_aug)
                    cv2.imwrite(str(out_mask / fname), mask_aug * 255)
                    cv2.imwrite(str(out_fov / fname), fov_aug * 255)
            else:
                fname = f"{dataset_name}_{it['img'].stem}_{patch_id:06d}.png"
                cv2.imwrite(str(out_img / fname), img_p)
                cv2.imwrite(str(out_mask / fname), mask_p * 255)
                cv2.imwrite(str(out_fov / fname), fov_p * 255)
            patch_id += 1

    print(f"[{dataset_name}] 生成 {patch_id} 个块")


if __name__ == "__main__":
    project_root = get_project_root()
    cfg = load_config(project_root)
    output_root = project_root / "data" / "processed"
    output_root.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(f"项目根目录: {project_root}")
    print(f"输出目录:   {output_root}")
    print("=" * 70)

    for ds_name in cfg["datasets"]:
        preprocess_dataset(ds_name, cfg, output_root, project_root)

    print(f"\n{'='*70}")
    print("预处理完成")
    print(f"{'='*70}")
    for ds_name in cfg["datasets"]:
        print(f"\n[{ds_name}]")
        for split in ["train", "val", "test"]:
            n = len(list((output_root / ds_name / split / "images").glob("*.png")))
            print(f"  {split:5s}: {n} 块")
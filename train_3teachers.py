"""
train_3teachers.py — 训练 3 个互补教师（v2）

改进：
  1. 从 Stage A 学生初始化
  2. 每轮验证 + Top-3 候选保存
  3. 完整历史 JSON
"""
import os, sys, math, random, traceback, json
import argparse
import yaml
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from pathlib import Path

from datasets.dataset import (RetinalPatchDataset, get_train_transforms,
                              get_val_transforms)
from models.topomtd import TopoMTDFramework
from losses.specialized_loss import SpecializedLoss
from utils.metrics import (compute_confusion_matrix, compute_metrics_from_cm,
                           width_stratified_metrics, betti0_error,
                           betti0_relative_error, compute_auc)

PATCH_SIZE = 512
LOSS_CLAMP = 3.0
POS_WEIGHT = 1.5
NUM_WORKERS = 12
GRAD_CLIP_MAX_NORM = 1.0


THREE_TEACHERS = {
    "T1_precision": {
        "domains": ["DRIVE", "STARE", "CHASE_DB1"],
        "spec_loss": "baseline",
        "description": "全局精度",
    },
    "T2_recall": {
        "domains": ["DRIVE", "CHASE_DB1"],
        "spec_loss": "focal_tversky",
        "description": "高召回细血管",
    },
    "T3_topology": {
        "domains": ["STARE", "CHASE_DB1"],
        "spec_loss": "cbdice",
        "description": "拓扑连通性",
    },
}


def get_project_root():
    return Path(__file__).resolve().parent


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision('high')


def safe_loss_val(loss):
    try:
        v = loss.item()
        return v if math.isfinite(v) else 0.0
    except Exception:
        return 0.0


def safe_collate(batch):
    images, masks, fovs = [], [], []
    for b in batch:
        img, mask, fov = b["image"], b["mask"], b["fov"]
        if not isinstance(img, torch.Tensor):
            img = torch.as_tensor(img, dtype=torch.float32)
        if not isinstance(mask, torch.Tensor):
            mask = torch.as_tensor(mask, dtype=torch.float32)
        if not isinstance(fov, torch.Tensor):
            fov = torch.as_tensor(fov, dtype=torch.float32)
        if mask.dim() == 2: mask = mask.unsqueeze(0)
        if fov.dim() == 2: fov = fov.unsqueeze(0)
        images.append(img.contiguous())
        masks.append(mask.contiguous())
        fovs.append(fov.contiguous())
    return {
        "image": torch.stack(images, dim=0),
        "mask": torch.stack(masks, dim=0),
        "fov": torch.stack(fovs, dim=0),
        "dataset_id": torch.tensor([int(b["dataset_id"]) for b in batch],
                                   dtype=torch.long),
        "dataset_name": [b["dataset_name"] for b in batch]}


def make_loader(ds, batch_size, shuffle=False, num_workers=None,
                drop_last=False, persistent=False):
    if num_workers is None:
        num_workers = NUM_WORKERS
    kwargs = dict(
        dataset=ds, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, pin_memory=True, drop_last=drop_last,
        collate_fn=safe_collate)
    if num_workers > 0 and persistent:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 4
    return DataLoader(**kwargs)


def clamp_loss(loss):
    return torch.nan_to_num(loss, nan=0.0, posinf=LOSS_CLAMP, neginf=0.0)


@torch.no_grad()
def validate(model, val_loader, device, cfg):
    if val_loader is None:
        return {"Dice": 0.0}
    model.eval()
    all_metrics = []
    for batch in val_loader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        fovs = batch["fov"].to(device, non_blocking=True)
        logits_full = model.forward_student(images)
        logits_main = logits_full[0] if isinstance(logits_full, (tuple, list)) \
            else logits_full
        probs = torch.sigmoid(logits_main)
        pred_bin = (probs > cfg["eval"]["threshold"]).float()
        p = pred_bin[0, 0].cpu().numpy().astype(np.uint8)
        t = masks[0, 0].cpu().numpy().astype(np.uint8)
        f = fovs[0, 0].cpu().numpy().astype(np.uint8)
        pr = probs[0, 0].cpu().numpy()
        cm = compute_confusion_matrix(p, t, f)
        m = compute_metrics_from_cm(cm)
        m["AUC"] = compute_auc(pr, t, f)
        m["Betti0_rel"] = betti0_relative_error(p, t, fov_mask=f,
                                                 apply_closing=True)
        layer = width_stratified_metrics(
            p, t, cfg["eval"]["thin_threshold"],
            cfg["eval"]["medium_threshold"], f)
        for k, v in layer.items():
            m[f"{k}_Sensitivity"] = v["Sensitivity"]
            m[f"{k}_Dice"] = v["Dice"]
        all_metrics.append(m)
    result = {k: float(np.mean([m[k] for m in all_metrics]))
              for k in all_metrics[0]}
    return result


def train_one_epoch(model, loader, optimizer, criterion, device,
                     epoch, warmup_epochs):
    model.train()
    total_loss = 0.0
    loss_info_sum = {}
    n_batches = 0
    pbar = tqdm(loader, desc=f"  Epoch {epoch}")
    for batch in pbar:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        optimizer.zero_grad()
        logits_full = model.forward_student(images)
        loss, info = criterion(logits_full, masks, epoch=epoch)
        loss = clamp_loss(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(model.parameters()) + list(criterion.parameters()),
            max_norm=GRAD_CLIP_MAX_NORM)
        optimizer.step()
        lv = safe_loss_val(loss)
        total_loss += lv
        n_batches += 1
        for k, v in info.items():
            loss_info_sum.setdefault(k, []).append(v)
        pbar.set_postfix({"loss": f"{lv:.4f}"})
    avg_loss = total_loss / max(n_batches, 1)
    avg_info = {k: float(np.mean(v)) for k, v in loss_info_sum.items()}
    return avg_loss, avg_info


def train_one_teacher(teacher_name, teacher_cfg, cfg, args,
                       project_root, device):
    print("\n" + "=" * 70)
    print(f">>> 教师: {teacher_name} ({teacher_cfg['description']})")
    print(f"    数据域: {teacher_cfg['domains']}")
    print(f"    专精损失: {teacher_cfg['spec_loss']}")
    print("=" * 70)

    set_seed(cfg["train"]["seed"])

    processed_root = str(project_root / "data" / "processed")
    checkpoint_dir = project_root / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    save_dir = checkpoint_dir / f"teacher_{teacher_name}_candidates"
    save_dir.mkdir(parents=True, exist_ok=True)
    best_path = checkpoint_dir / f"teacher_{teacher_name}.pth"
    weights_path = checkpoint_dir / f"teacher_{teacher_name}_history.json"

    ds_names = list(cfg["datasets"].keys())
    ds_id_map = {name: i for i, name in enumerate(ds_names)}

    source_ds = RetinalPatchDataset(
        processed_root, teacher_cfg["domains"], split="train",
        transform=get_train_transforms(),
        dataset_id_map=ds_id_map)
    val_ds = RetinalPatchDataset(
        processed_root, teacher_cfg["domains"], split="val",
        transform=get_val_transforms(),
        dataset_id_map=ds_id_map)

    train_loader = make_loader(source_ds, batch_size=args.batch_size,
                               shuffle=True, drop_last=True, persistent=True)
    val_loader = make_loader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    print(f"  训练集: {len(source_ds)} 块")
    print(f"  验证集: {len(val_ds)} 块")

    model_cfg = cfg["model"]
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

    # ★ 从 Stage A 学生初始化
    student_ckpt = checkpoint_dir / "student_best.pth"
    if student_ckpt.exists():
        print(f"  [初始化] 加载 Stage A 学生: {student_ckpt.name}")
        state = torch.load(str(student_ckpt), map_location=device)
        model.student.load_state_dict(state, strict=False)
        for t in model.teachers:
            t.load_state_dict(state, strict=False)
        print(f"  [初始化] 3 个教师已从学生权重初始化")
    else:
        print(f"  [警告] 找不到 student_best.pth，从零开始训练")

    criterion = SpecializedLoss(
        spec_type=teacher_cfg["spec_loss"],
        pos_weight=POS_WEIGHT,
        warmup_epochs=args.warmup_epochs,
        weight_min=0.05,
        weight_max=10.0).to(device)

    params = list(model.parameters()) + list(criterion.parameters())
    optimizer = optim.Adam(params, lr=args.lr,
                           weight_decay=cfg["train"]["weight_decay"])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs)

    top_k = args.top_k
    candidates = []

    best_dice = 0.0
    best_epoch = 0
    patience_counter = 0
    patience = 20
    history = []

    for epoch in range(1, args.epochs + 1):
        avg_loss, avg_info = train_one_epoch(
            model, train_loader, optimizer, criterion, device,
            epoch, args.warmup_epochs)
        scheduler.step()

        weight_str = " | ".join([f"{k.replace('w_','')}={v:.3f}"
                                  for k, v in avg_info.items()
                                  if k.startswith("w_")])
        print(f"  Epoch {epoch} | Loss: {avg_loss:.4f} | "
              f"LR: {scheduler.get_last_lr()[0]:.2e}")
        if weight_str:
            print(f"    权重: {weight_str}")

        metrics = validate(model, val_loader, device, cfg)
        print(f"    验证: Dice={metrics['Dice']:.4f} | "
              f"thin_S={metrics.get('thin_Sensitivity', 0):.4f} | "
              f"Betti0_rel={metrics.get('Betti0_rel', 0):.4f} | "
              f"AUC={metrics.get('AUC', 0):.4f}")

        record = {
            "epoch": epoch, "loss": avg_loss,
            "lr": scheduler.get_last_lr()[0],
            "dice": metrics["Dice"],
            "thin_sens": metrics.get("thin_Sensitivity", 0),
            "thick_sens": metrics.get("thick_Sensitivity", 0),
            "betti0_rel": metrics.get("Betti0_rel", 0),
            "auc": metrics.get("AUC", 0),
        }
        for k, v in avg_info.items():
            record[k] = v
        history.append(record)

        # Top-K 保存
        current_state = {k: v.clone().cpu()
                         for k, v in model.student.state_dict().items()}
        candidates.append((metrics["Dice"], epoch, current_state))
        candidates.sort(key=lambda x: -x[0])
        if len(candidates) > top_k:
            candidates = candidates[:top_k]
        for rank, (dice, ep, state) in enumerate(candidates):
            save_path = save_dir / f"rank{rank+1}_epoch{ep}_dice{dice:.4f}.pth"
            if not save_path.exists():
                torch.save(state, str(save_path))

        if metrics["Dice"] > best_dice:
            best_dice = metrics["Dice"]
            best_epoch = epoch
            patience_counter = 0
            torch.save(model.student.state_dict(), str(best_path))
            print(f"    ✓ 新最佳 Dice={best_dice:.4f} (epoch {epoch})")
        else:
            patience_counter += 1
            print(f"    [早停] {patience_counter}/{patience}")
            if patience_counter >= patience:
                print(f"    [早停] Epoch {epoch} 结束 (最佳在 epoch {best_epoch})")
                break

    with open(weights_path, "w", encoding="utf-8") as f:
        json.dump({
            "teacher_name": teacher_name,
            "domains": teacher_cfg["domains"],
            "spec_loss": teacher_cfg["spec_loss"],
            "best_dice": best_dice,
            "best_epoch": best_epoch,
            "top_k_candidates": [
                {"rank": i+1, "dice": d, "epoch": e}
                for i, (d, e, _) in enumerate(candidates)
            ],
            "history": history,
        }, f, indent=2)

    print(f"\n  完成: {teacher_name} | Best Dice: {best_dice:.4f} (epoch {best_epoch})")
    print(f"  Top-{top_k} 候选:")
    for i, (d, e, _) in enumerate(candidates):
        print(f"    rank{i+1}: Dice={d:.4f} @ epoch {e}")
    print(f"  最佳权重: {best_path}")

    del model, criterion, optimizer, scheduler
    torch.cuda.empty_cache()

    return best_dice, best_epoch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--teachers", nargs="+", default=None)
    args = parser.parse_args()

    project_root = get_project_root()
    cfg = yaml.safe_load(open(project_root / "configs" / "config.yaml",
                              encoding="utf-8"))
    device = torch.device(cfg["train"]["device"]
                          if torch.cuda.is_available() else "cpu")

    if args.teachers:
        teachers_to_train = {k: v for k, v in THREE_TEACHERS.items()
                              if k in args.teachers}
    else:
        teachers_to_train = THREE_TEACHERS

    print("=" * 70)
    print(">>> train_3teachers.py v2 <<<")
    print(f"设备: {device}")
    print(f"教师列表: {list(teachers_to_train.keys())}")
    print(f"Epochs: {args.epochs} | LR: {args.lr} | BS: {args.batch_size}")
    print(f"Top-K: {args.top_k} | Warmup: {args.warmup_epochs}")
    print("=" * 70)

    results = {}
    for i, (name, tcfg) in enumerate(teachers_to_train.items()):
        print(f"\n{'#'*70}")
        print(f"# [{i+1}/{len(teachers_to_train)}] {name}")
        print(f"{'#'*70}")
        try:
            best_dice, best_epoch = train_one_teacher(
                name, tcfg, cfg, args, project_root, device)
            results[name] = {"best_dice": best_dice, "best_epoch": best_epoch}
        except Exception as e:
            print(f"!!! {name} 异常: {e}")
            import traceback
            traceback.print_exc()
            results[name] = None

    print("\n" + "=" * 70)
    print("全部完成 - 汇总")
    print("=" * 70)
    print(f"{'教师':<25} {'最佳 Dice':>12} {'最佳 Epoch':>12}")
    print("-" * 70)
    for name, r in results.items():
        if r is not None:
            print(f"{name:<25} {r['best_dice']:>12.4f} "
                  f"{r['best_epoch']:>12d}")
        else:
            print(f"{name:<25} {'失败':>12}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n异常: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
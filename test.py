"""
测试脚本：在 test split 上评估，含测试时增强（TTA）。
"""
import os
import yaml
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from pathlib import Path

from datasets.dataset import RetinalPatchDataset, get_val_transforms
from models.topomtd import TopoMTDFramework
from models.lora_mamba import inject_lora_to_mamba
from utils.metrics import (compute_confusion_matrix, compute_metrics_from_cm,
                           width_stratified_metrics, betti0_error,
                           endpoint_count_diff, compute_auc)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

PATCH_SIZE = 512


def get_project_root():
    return Path(__file__).resolve().parent


def extract_main(logits):
    return logits[0] if isinstance(logits, (tuple, list)) else logits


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
        if img.shape[-2:] != (PATCH_SIZE, PATCH_SIZE):
            img = F.interpolate(img.unsqueeze(0).float(),
                                size=(PATCH_SIZE, PATCH_SIZE),
                                mode="bilinear", align_corners=False).squeeze(0)
        if mask.shape[-2:] != (PATCH_SIZE, PATCH_SIZE):
            mask = F.interpolate(mask.unsqueeze(0).float(),
                                 size=(PATCH_SIZE, PATCH_SIZE),
                                 mode="nearest").squeeze(0)
        if fov.shape[-2:] != (PATCH_SIZE, PATCH_SIZE):
            fov = F.interpolate(fov.unsqueeze(0).float(),
                                size=(PATCH_SIZE, PATCH_SIZE),
                                mode="nearest").squeeze(0)
        if mask.dim() == 2: mask = mask.unsqueeze(0)
        if fov.dim() == 2: fov = fov.unsqueeze(0)
        images.append(img.clone().detach().contiguous())
        masks.append(mask.clone().detach().contiguous())
        fovs.append(fov.clone().detach().contiguous())
    return {
        "image": torch.stack(images, dim=0),
        "mask": torch.stack(masks, dim=0),
        "fov": torch.stack(fovs, dim=0),
        "dataset_id": torch.tensor([int(b["dataset_id"]) for b in batch],
                                   dtype=torch.long),
        "dataset_name": [b["dataset_name"] for b in batch]}


@torch.no_grad()
def predict_with_tta(model, images):
    """
    测试时增强：原图 + 水平翻转 + 垂直翻转，概率平均。
    """
    probs = []
    # 原图
    logits = extract_main(model.forward_student(images))
    probs.append(torch.sigmoid(logits))
    # 水平翻转
    images_h = torch.flip(images, [3])
    logits_h = extract_main(model.forward_student(images_h))
    probs.append(torch.flip(torch.sigmoid(logits_h), [3]))
    # 垂直翻转
    images_v = torch.flip(images, [2])
    logits_v = extract_main(model.forward_student(images_v))
    probs.append(torch.flip(torch.sigmoid(logits_v), [2]))
    return torch.stack(probs, dim=0).mean(dim=0)


def plot_confusion_matrix(cm, save_path, title="Confusion Matrix"):
    matrix = np.array([[cm["TN"], cm["FP"]], [cm["FN"], cm["TP"]]])
    plt.figure(figsize=(5, 4))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Pred BG", "Pred Vessel"],
                yticklabels=["True BG", "True Vessel"])
    plt.title(title)
    plt.ylabel("Ground Truth")
    plt.xlabel("Prediction")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


@torch.no_grad()
def evaluate_dataset(model, dataset_name, processed_root, cfg, device,
                     use_tta=True):
    ds = RetinalPatchDataset(
        processed_root, [dataset_name], split="test",
        transform=get_val_transforms(),
    )
    if len(ds) == 0:
        print(f"[{dataset_name}] 测试集为空，跳过")
        return None, None, None
    loader = torch.utils.data.DataLoader(
        ds, batch_size=1, shuffle=False, num_workers=0,
        collate_fn=safe_collate,
    )
    total_cm = {"TP": 0, "FP": 0, "TN": 0, "FN": 0}
    all_metrics = []
    all_betti = []
    all_endpoint = []
    layer_metrics = {"thin": [], "medium": [], "thick": []}
    for batch in tqdm(loader, desc=f"评估 {dataset_name}"):
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        fovs = batch["fov"].to(device)
        if use_tta:
            probs = predict_with_tta(model, images)
        else:
            logits = extract_main(model.forward_student(images))
            probs = torch.sigmoid(logits)
        pred_bin = (probs > cfg["eval"]["threshold"]).float()
        p = pred_bin[0, 0].cpu().numpy().astype(np.uint8)
        t = masks[0, 0].cpu().numpy().astype(np.uint8)
        f = fovs[0, 0].cpu().numpy().astype(np.uint8)
        pr = probs[0, 0].cpu().numpy()
        cm = compute_confusion_matrix(p, t, f)
        for k in total_cm:
            total_cm[k] += cm[k]
        m = compute_metrics_from_cm(cm)
        m["AUC"] = compute_auc(pr, t, f)
        all_metrics.append(m)
        all_betti.append(betti0_error(p, t))
        all_endpoint.append(endpoint_count_diff(p, t))
        layer = width_stratified_metrics(
            p, t, cfg["eval"]["thin_threshold"],
            cfg["eval"]["medium_threshold"], f)
        for k in layer_metrics:
            layer_metrics[k].append(layer[k])
    final_metrics = compute_metrics_from_cm(total_cm)
    final_metrics["AUC"] = float(np.mean([m["AUC"] for m in all_metrics]))
    final_metrics["Betti0"] = float(np.mean(all_betti))
    final_metrics["EndpointDiff"] = float(np.mean(all_endpoint))
    print(f"\n{'='*60}")
    print(f"数据集: {dataset_name}  (TTA={'ON' if use_tta else 'OFF'})")
    print(f"{'='*60}")
    print(f"混淆矩阵: TP={total_cm['TP']}, FP={total_cm['FP']}, "
          f"TN={total_cm['TN']}, FN={total_cm['FN']}")
    print(f"Dice: {final_metrics['Dice']:.4f} | "
          f"IoU: {final_metrics['IoU']:.4f} | "
          f"AUC: {final_metrics['AUC']:.4f}")
    print(f"Sensitivity: {final_metrics['Sensitivity']:.4f} | "
          f"Specificity: {final_metrics['Specificity']:.4f} | "
          f"F1: {final_metrics['F1']:.4f}")
    print(f"Betti0误差: {final_metrics['Betti0']:.2f} | "
          f"端点数量差异: {final_metrics['EndpointDiff']:.2f}")
    print(f"\n分层血管指标:")
    for level in ["thin", "medium", "thick"]:
        s = np.mean([m["Sensitivity"] for m in layer_metrics[level]])
        d = np.mean([m["Dice"] for m in layer_metrics[level]])
        print(f"  {level:8s} - Sensitivity: {s:.4f} | Dice: {d:.4f}")
    return final_metrics, total_cm, layer_metrics


def main():
    project_root = get_project_root()
    cfg = yaml.safe_load(open(project_root / "configs" / "config.yaml",
                              encoding="utf-8"))
    device = torch.device(cfg["train"]["device"]
                          if torch.cuda.is_available() else "cpu")
    processed_root = str(project_root / "data" / "processed")
    checkpoint_dir = project_root / "checkpoints"
    results_dir = project_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    model_cfg = cfg.get("model", {})
    lora_cfg = model_cfg.get("lora", {})
    source_domains = cfg.get("source_domains", ["DRIVE", "STARE", "CHASE_DB1"])
    print("=" * 70)
    print(">>> test.py v28 (含 TTA) <<<")
    print(f"项目根目录: {project_root}")
    print(f"结果目录:   {results_dir}")
    print(f"设备:       {device}")
    print(f"LoRA:       {lora_cfg.get('enabled')} rank={lora_cfg.get('rank')}")
    print("=" * 70)
    # 构建模型（教师数量=源域数）
    model = TopoMTDFramework(num_teachers=len(source_domains),
                             use_sse=model_cfg.get("use_sse", True),
                             use_cfe=model_cfg.get("use_cfe", True),
                             use_mamba=model_cfg.get("use_mamba", False),
                             base_ch=model_cfg.get("base_ch", 64),
                             d_state=model_cfg.get("d_state", 16),
                             d_conv=model_cfg.get("d_conv", 4),
                             mamba_expand=model_cfg.get("mamba_expand", 2),
                             use_multiscale=model_cfg.get("use_multiscale", True)
                             ).to(device)
    if lora_cfg.get("enabled", False):
        lora_rank = lora_cfg.get("rank", 32)
        lora_alpha = lora_cfg.get("alpha", None)
        model.student = inject_lora_to_mamba(
            model.student, rank=lora_rank, alpha=lora_alpha, verbose=False)
        for t_idx in range(model.num_teachers):
            model.teachers[t_idx] = inject_lora_to_mamba(
                model.teachers[t_idx], rank=lora_rank, alpha=lora_alpha,
                verbose=False)
    ckpt_path = checkpoint_dir / "best_model.pth"
    if ckpt_path.exists():
        model.load_state_dict(torch.load(str(ckpt_path), map_location=device))
        print(f"加载模型: {ckpt_path}")
    else:
        print(f"警告: 未找到 {ckpt_path}")
    model.eval()
    all_results = {}
    for ds_name in cfg["datasets"].keys():
        metrics, cm, layer = evaluate_dataset(
            model, ds_name, processed_root, cfg, device, use_tta=True)
        if metrics is None:
            continue
        plot_confusion_matrix(
            cm, str(results_dir / f"cm_{ds_name}.png"),
            title=f"Confusion Matrix - {ds_name}")
        all_results[ds_name] = {
            "metrics": metrics, "cm": cm, "layer": layer}
    print(f"\n{'='*70}")
    print("汇总结果（含 TTA）")
    print(f"{'='*70}")
    header = (f"{'数据集':12s} {'Dice':>8s} {'AUC':>8s} "
              f"{'细血管Sens':>12s} {'Betti0':>8s} {'端点差异':>10s}")
    print(header)
    print("-" * len(header))
    for ds_name, r in all_results.items():
        m = r["metrics"]
        thin_s = np.mean([x["Sensitivity"] for x in r["layer"]["thin"]])
        print(f"{ds_name:12s} {m['Dice']:>8.4f} {m['AUC']:>8.4f} "
              f"{thin_s:>12.4f} {m['Betti0']:>8.2f} "
              f"{m['EndpointDiff']:>10.2f}")
    summary_path = results_dir / "summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("数据集\tDice\tAUC\t细血管Sens\tBetti0\t端点差异\n")
        for ds_name, r in all_results.items():
            m = r["metrics"]
            thin_s = np.mean([x["Sensitivity"] for x in r["layer"]["thin"]])
            f.write(f"{ds_name}\t{m['Dice']:.4f}\t{m['AUC']:.4f}\t"
                    f"{thin_s:.4f}\t{m['Betti0']:.2f}\t"
                    f"{m['EndpointDiff']:.2f}\n")
    print(f"\n结果已保存: {summary_path}")


if __name__ == "__main__":
    main()
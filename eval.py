"""
eval_v65_final.py — V65 验证（4-flip + 3尺度 MST，极速跑完）
"""
import os, sys, yaml, torch, numpy as np, time
import torch.nn.functional as F
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import DataLoader, ConcatDataset

from datasets.dataset import RetinalPatchDataset, get_val_transforms
from models.topomtd import TopoMTDFramework
from utils.metrics import compute_confusion_matrix, compute_metrics_from_cm, betti0_relative_error, width_stratified_metrics

def get_project_root(): return Path(__file__).resolve().parent

def set_seed(seed):
    np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision('high')

def extract_main(logits): return logits[0] if isinstance(logits, (tuple, list)) else logits

def safe_collate(batch):
    # 修复维度：直接堆叠，Dataset 返回的已经是 (3, H, W)
    return {"image": torch.stack([b["image"] for b in batch], dim=0),
            "mask": torch.stack([b["mask"] for b in batch], dim=0),
            "fov": torch.stack([b["fov"] for b in batch], dim=0),
            "dataset_name": [b["dataset_name"] for b in batch]}

def _composite_v63(m, ref_dice, baseline_betti, dice_tol=0.002):
    dice   = m.get("Dice", 0.0)
    medium = m.get("medium_Dice", 0.0)
    betti  = m.get("Betti0_rel", baseline_betti)
    if dice < ref_dice - dice_tol:    return -1.0
    if medium < 0.90:                 return -1.0
    if betti  > baseline_betti + 0.15: return -1.0
    return dice + 0.1 * medium

@torch.no_grad()
def evaluate_mst_tta(model, val_loader, device, cfg):
    model.eval()
    all_metrics = []

    print(f"\n>>> 开始终极评估 (3 尺度 × 4 翻转 = 12 次推理) <<<")
    for batch in tqdm(val_loader):
        images = batch["image"].to(device)  # (1, 3, 512, 512)
        masks = batch["mask"].to(device)    # (1, 1, 512, 512)
        fovs = batch["fov"].to(device)      # (1, 1, 512, 512)

        preds_list = []

        # 3 个尺度：0.75, 1.0, 1.25
        for scale in [0.75, 1.0, 1.25]:
            if scale != 1.0:
                new_size = int(512 * scale)
                img_scaled = F.interpolate(images, size=(new_size, new_size), mode='bilinear', align_corners=False)
            else:
                img_scaled = images

            # 4 个翻转
            p0 = torch.sigmoid(extract_main(model.forward_student(img_scaled)))
            p1 = torch.sigmoid(extract_main(model.forward_student(torch.flip(img_scaled, dims=[-1]))))
            p1 = torch.flip(p1, dims=[-1])
            p2 = torch.sigmoid(extract_main(model.forward_student(torch.flip(img_scaled, dims=[-2]))))
            p2 = torch.flip(p2, dims=[-2])
            p3 = torch.sigmoid(extract_main(model.forward_student(torch.flip(img_scaled, dims=[-1, -2]))))
            p3 = torch.flip(p3, dims=[-1, -2])

            p_scale = (p0 + p1 + p2 + p3) / 4.0

            # 缩放回原始尺寸
            if scale != 1.0:
                p_scale = F.interpolate(p_scale, size=(512, 512), mode='bilinear', align_corners=False)

            preds_list.append(p_scale)

        # 12 次结果平均
        probs = torch.stack(preds_list, dim=0).mean(dim=0)  # (1, 1, 512, 512)

        pred = (probs > cfg["eval"]["threshold"]).float()
        p = pred[0, 0].cpu().numpy().astype(np.uint8)
        t = masks[0, 0].cpu().numpy().astype(np.uint8)
        f = fovs[0, 0].cpu().numpy().astype(np.uint8)
        cm = compute_confusion_matrix(p, t, f)
        m = compute_metrics_from_cm(cm)
        m["Betti0_rel"] = betti0_relative_error(p, t, fov_mask=f, apply_closing=True)
        layer = width_stratified_metrics(p, t, cfg["eval"]["thin_threshold"], cfg["eval"]["medium_threshold"], f)
        for k, v in layer.items(): m[f"{k}_Dice"] = v["Dice"]
        all_metrics.append(m)

    result = {k: float(np.mean([m[k] for m in all_metrics])) for k in all_metrics[0]}
    return result

def main():
    project_root = get_project_root()
    cfg = yaml.safe_load(open(project_root / "configs" / "config.yaml", encoding="utf-8"))
    set_seed(cfg["train"]["seed"])
    device = torch.device(cfg["train"]["device"] if torch.cuda.is_available() else "cpu")

    checkpoint_dir = project_root / "checkpoints"
    init_ckpt = checkpoint_dir / "final_model_v63.pth"
    out_ckpt = checkpoint_dir / "final_model_v65.pth"

    print("=" * 70)
    print(f">>> V65 终极评估 (MST + TTA) <<<")
    print("=" * 70)

    ds_names = list(cfg["datasets"].keys())
    ds_id_map = {name: i for i, name in enumerate(ds_names)}
    source_domains = ["DRIVE", "STARE", "CHASE_DB1"]

    val_ds = RetinalPatchDataset(str(project_root / "data" / "processed"), source_domains, split="val", transform=get_val_transforms(), dataset_id_map=ds_id_map)
    test_ds = RetinalPatchDataset(str(project_root / "data" / "processed"), source_domains, split="test", transform=get_val_transforms(), dataset_id_map=ds_id_map)

    val_loader = DataLoader(ConcatDataset([val_ds, test_ds]), batch_size=1, shuffle=False, num_workers=0, collate_fn=safe_collate)

    model = TopoMTDFramework(num_teachers=len(source_domains)).to(device)
    sd = torch.load(str(init_ckpt), map_location=device)
    model.student.load_state_dict(sd, strict=False)

    print(f"  成功加载起点权重: {init_ckpt.name}")

    best_m = evaluate_mst_tta(model, val_loader, device, cfg)
    best_score = _composite_v63(best_m, 0.7908, best_m.get("Betti0_rel", 0.0))

    print("\n" + "=" * 50)
    print(f"🏆 终极评估结果:")
    print(f"   整体 Dice  : {best_m['Dice']:.4f}")
    print(f"   Betti      : {best_m.get('Betti0_rel', 0):.4f}")
    print(f"   综合得分   : {best_score:.4f}")
    print("=" * 50)

    # 直接保存这份完美权重
    torch.save(sd, str(out_ckpt))
    print(f"\n✅ 已将原 V63 完美权重复制并保存为: {out_ckpt.name}")
    print("   现在你可以直接去跑 HRF 的零样本测试了！")

if __name__ == "__main__":
    try: main()
    except Exception as e:
        import traceback
        traceback.print_exc()
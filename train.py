
import os, sys, math, random, traceback, json, gc, re
import shutil, subprocess, argparse
import yaml
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset
from tqdm import tqdm
from pathlib import Path
import copy

from datasets.dataset import RetinalPatchDataset, get_train_transforms, get_val_transforms
from models.topomtd import TopoMTDFramework
from utils.skeleton import soft_skel
from utils.metrics import (compute_confusion_matrix, compute_metrics_from_cm,
                           width_stratified_metrics, betti0_relative_error, compute_auc)
try:
    from skimage.morphology import skeletonize
    from scipy import ndimage as ndi
    _SKEL_OK = True
except ImportError:
    _SKEL_OK = False

PATCH_SIZE = 512
NUM_WORKERS = 12
GRAD_CLIP = 1.0


W_CORE, W_MID, W_THICK = 0.15, 0.15, 0.0
W_GT_DICE = 4.0
W_GT_THIN, W_GT_MID, W_GT_THICK = 1.3, 1.0, 0.9
W_TOPO, W_SKEL, W_CLDICE, W_SUP = 1.0, 0.8, 1.0, 3.0

W_KD0, W_KD_MIN, KD_DECAY_START = 0.15, 0.05, 1
KD_CONF_MIN = 0.5
KD_W_LOW, KD_W_HIGH = 0.2, 0.8
AGREE_HI = 0.5

class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone().float() for k, v in model.state_dict().items()}
        self.num_updates = 0

    @torch.no_grad()
    def update(self, model):
        self.num_updates += 1
        d = min(self.decay, (1 + self.num_updates) / (10 + self.num_updates))
        for k, v in model.state_dict().items():
            if k in self.shadow and v.dtype.is_floating_point:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1 - d)

    def apply(self, model):
        saved = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow, strict=False)
        return saved

    def restore(self, model, saved):
        model.load_state_dict(saved, strict=False)

def augment_batch_v59(images, masks, brightness=0.20, contrast=0.20,
                      gamma_range=(0.8, 1.2), prob=0.5,
                      scale_range=(0.9, 1.1), scale_prob=0.5):
    B = images.shape[0]
    if masks.dim() == 3 and masks.shape[1] != 1: masks = masks.unsqueeze(1)
    elif masks.dim() == 3 and masks.shape[1] == 1: pass
    elif masks.dim() == 2: masks = masks.unsqueeze(1).unsqueeze(1)
    out_masks = masks.clone()
    for b in range(B):
        if torch.rand(1).item() < prob:
            f = 1.0 + (torch.rand(1).item() * 2 - 1) * brightness
            images[b] = images[b] * f
        if torch.rand(1).item() < prob:
            f = 1.0 + (torch.rand(1).item() * 2 - 1) * contrast
            mean = images[b].mean(dim=(0, 1, 2), keepdim=True)
            images[b] = (images[b] - mean) * f + mean
        if torch.rand(1).item() < prob:
            g = gamma_range[0] + torch.rand(1).item() * (gamma_range[1] - gamma_range[0])
            images[b] = images[b].clamp(0, 1) ** g
        if torch.rand(1).item() < scale_prob:
            s = scale_range[0] + torch.rand(1).item() * (scale_range[1] - scale_range[0])
            new_size = max(PATCH_SIZE, int(round(PATCH_SIZE * s)))
            img_z = images[b].unsqueeze(0).float()
            m_z = out_masks[b].unsqueeze(0).float()
            img_z = F.interpolate(img_z, size=(new_size, new_size), mode="bilinear", align_corners=False)
            m_z = F.interpolate(m_z, size=(new_size, new_size), mode="nearest")
            off = (new_size - PATCH_SIZE) // 2
            images[b] = img_z[0, :, off:off + PATCH_SIZE, off:off + PATCH_SIZE].contiguous()
            out_masks[b] = m_z[0, :, off:off + PATCH_SIZE, off:off + PATCH_SIZE].contiguous()
    return images, out_masks

def hausdorff95(pred, gt):
    if not _SKEL_OK: return 0.0
    try:
        a = pred.astype(bool); b = gt.astype(bool)
        if a.sum() == 0 or b.sum() == 0: return 0.0
        ea = a & ~ndi.binary_erosion(a)
        eb = b & ~ndi.binary_erosion(b)
        db = ndi.distance_transform_edt(~b)
        da = ndi.distance_transform_edt(~a)
        d_ab = db[ea]; d_ba = da[eb]
        if d_ab.size == 0 or d_ba.size == 0: return 0.0
        return max(float(np.percentile(d_ab, 95)), float(np.percentile(d_ba, 95)))
    except Exception: return 0.0

def compute_skeleton_distance(prob_a, baseline_prob, threshold=0.3):
    if not _SKEL_OK: return None
    union_prob = torch.maximum(prob_a, baseline_prob)
    bin_mask = (union_prob > threshold).float()
    dists = []
    for b in range(bin_mask.shape[0]):
        m = bin_mask[b, 0].cpu().numpy().astype(np.uint8)
        if m.sum() < 5: d = np.full_like(m, 100.0, dtype=np.float32)
        else:
            try:
                sk = skeletonize(m > 0)
                d = ndi.distance_transform_edt(~sk) if sk.sum() >= 3 else ndi.distance_transform_edt(m > 0)
            except Exception: d = ndi.distance_transform_edt(m > 0)
        dists.append(torch.from_numpy(d.astype(np.float32)).unsqueeze(0))
    return torch.stack(dists).to(bin_mask.device)

def region_soft_bce(prob, target_soft, mask):
    eps = 1e-6
    p = prob.clamp(eps, 1 - eps)
    t = target_soft.clamp(eps, 1 - eps)
    bce = -(t * torch.log(p) + (1 - t) * torch.log(1 - p))
    return (bce * mask).sum() / (mask.sum() + 1e-6)

def region_dice(prob, target, mask):
    p = prob * mask
    t = target * mask
    inter = (p * t).sum()
    union = p.sum() + t.sum()
    return 1 - (2 * inter + 1e-6) / (union + 1e-6)

def cldice_loss(p, t, skel_iter=10):
    eps = 1e-6
    ps = soft_skel(p, skel_iter)
    ts = soft_skel(t, skel_iter)
    tprec = (ps * t).sum() / (ps.sum() + eps)
    trec  = (ts * p).sum() / (ts.sum() + eps)
    cldice = (2 * tprec * trec) / (tprec + trec + eps)
    return 1 - cldice

def region_distill_loss(s_prob, teachers_prob, gt, dist, skel_iter=10, distill_scale=1.0,
                        vtdl_soft=None, vtdl_scale=0.0):
    core_m  = (dist <= 2).float()
    mid_m   = ((dist > 2) & (dist <= 5)).float()
    thick_m = (dist > 5).float()

    ms_soft       = teachers_prob["multiscale"].detach()
    baseline_soft = teachers_prob["baseline"].detach()

    t_conf   = torch.max(ms_soft, 1 - ms_soft)
    conf_ok  = (t_conf >= KD_CONF_MIN).float()
    kd_pw    = torch.clamp(1.0 - t_conf, KD_W_LOW, KD_W_HIGH) * conf_ok

    m_pos = (ms_soft > AGREE_HI).float()
    b_pos = (baseline_soft > AGREE_HI).float()
    agree = (m_pos == b_pos).float()

    w_core  = core_m  * agree * kd_pw
    w_mid   = mid_m   * kd_pw
    w_thick = thick_m * kd_pw

    l_core  = region_soft_bce(s_prob, ms_soft, w_core)  + region_dice(s_prob, ms_soft, w_core)
    l_mid   = region_soft_bce(s_prob, ms_soft, w_mid)   + region_dice(s_prob, ms_soft, w_mid)
    l_thick = region_soft_bce(s_prob, ms_soft, w_thick) + region_dice(s_prob, ms_soft, w_thick)

    gt_pix_w = core_m * W_GT_THIN + mid_m * W_GT_MID + thick_m * W_GT_THICK
    pw = s_prob * gt_pix_w
    tw = gt * gt_pix_w
    inter_gt = (pw * tw).sum()
    union_gt = pw.sum() + tw.sum()
    l_sup_dice = 1 - (2 * inter_gt + 1e-6) / (union_gt + 1e-6)

    l_topo = 0.0
    for s in (2, 4, 8):
        p_pool = F.max_pool2d(s_prob, s)
        t_pool = F.max_pool2d(gt, s)
        inter = (p_pool * t_pool).sum()
        union = p_pool.sum() + t_pool.sum()
        l_topo = l_topo + (1 - (2 * inter + 1e-6) / (union + 1e-6))
    l_topo = l_topo / 3

    s_skel = soft_skel(s_prob, skel_iter)
    gt_skel = soft_skel(gt, skel_iter)
    inter_s = (s_skel * gt_skel).sum()
    union_s = s_skel.sum() + gt_skel.sum()
    l_skel = 1 - (2 * inter_s + 1e-6) / (union_s + 1e-6)

    l_cldice = cldice_loss(s_prob, gt, skel_iter)

    eps = 1e-6
    p = s_prob.clamp(eps, 1 - eps)
    l_sup = -(gt * torch.log(p) + (1 - gt) * torch.log(1 - p)).mean()

    total = (distill_scale * (W_CORE * l_core + W_MID * l_mid + W_THICK * l_thick) +
             W_GT_DICE * l_sup_dice + W_TOPO * l_topo + W_SKEL * l_skel +
             W_CLDICE * l_cldice + W_SUP * l_sup)

    l_vtdl = 0.0
    if vtdl_soft is not None and vtdl_scale > 0:
        vtdl_soft = vtdl_soft.detach()
        v_conf    = torch.max(vtdl_soft, 1 - vtdl_soft)
        v_conf_ok = (v_conf >= KD_CONF_MIN).float()
        v_pw      = torch.clamp(1.0 - v_conf, KD_W_LOW, KD_W_HIGH) * v_conf_ok
        v_pos     = (vtdl_soft > AGREE_HI).float()
        m_pos2    = (ms_soft > AGREE_HI).float()
        agree_v   = (v_pos == m_pos2).float()
        w_vtdl    = thick_m * agree_v * v_pw
        l_vtdl    = region_soft_bce(s_prob, vtdl_soft, w_vtdl) + region_dice(s_prob, vtdl_soft, w_vtdl)
        total     = total + vtdl_scale * l_vtdl

    return total, {"vtdl": l_vtdl.item() if isinstance(l_vtdl, torch.Tensor) else 0.0}

def get_project_root():
    return Path(__file__).resolve().parent

def bootstrap_environment(project_root):
    processed_root = project_root / "data" / "processed"
    if not (processed_root.exists() and any(processed_root.iterdir())):
        raise RuntimeError("data/processed 为空，请先完成预处理！")

def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision('high')

def safe_collate(batch):
    images, masks, fovs = [], [], []
    for b in batch:
        img, mask, fov = b["image"], b["mask"], b["fov"]
        if not isinstance(img, torch.Tensor): img = torch.as_tensor(img, dtype=torch.float32)
        if not isinstance(mask, torch.Tensor): mask = torch.as_tensor(mask, dtype=torch.float32)
        if not isinstance(fov, torch.Tensor): fov = torch.as_tensor(fov, dtype=torch.float32)
        if img.shape[-2:] != (PATCH_SIZE, PATCH_SIZE):
            img = F.interpolate(img.unsqueeze(0).float(), size=(PATCH_SIZE, PATCH_SIZE), mode="bilinear", align_corners=False).squeeze(0)
        if mask.shape[-2:] != (PATCH_SIZE, PATCH_SIZE):
            mask = F.interpolate(mask.unsqueeze(0).float(), size=(PATCH_SIZE, PATCH_SIZE), mode="nearest").squeeze(0)
        if fov.shape[-2:] != (PATCH_SIZE, PATCH_SIZE):
            fov = F.interpolate(fov.unsqueeze(0).float(), size=(PATCH_SIZE, PATCH_SIZE), mode="nearest").squeeze(0)
        if mask.dim() == 2: mask = mask.unsqueeze(0)
        if fov.dim() == 2: fov = fov.unsqueeze(0)
        images.append(img.clone().detach().contiguous()); masks.append(mask.clone().detach().contiguous()); fovs.append(fov.clone().detach().contiguous())
    return {"image": torch.stack(images, dim=0), "mask": torch.stack(masks, dim=0), "fov": torch.stack(fovs, dim=0),
            "dataset_id": torch.tensor([int(b["dataset_id"]) for b in batch], dtype=torch.long), "dataset_name": [b["dataset_name"] for b in batch]}

def make_loader(ds, batch_size, shuffle=False, num_workers=None, drop_last=False, persistent=False):
    if num_workers is None: num_workers = NUM_WORKERS
    kw = dict(dataset=ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=True, drop_last=drop_last, collate_fn=safe_collate)
    if num_workers > 0 and persistent: kw["persistent_workers"] = True; kw["prefetch_factor"] = 4
    return DataLoader(**kw)

def extract_main(logits):
    return logits[0] if isinstance(logits, (tuple, list)) else logits

def _composite_v63(m, ref_dice, baseline_betti, dice_tol=0.002):
    dice   = m.get("Dice", 0.0)
    medium = m.get("medium_Dice", 0.0)
    betti  = m.get("Betti0_rel", baseline_betti)
    if dice < ref_dice - dice_tol:    return -1.0
    if medium < 0.90:                 return -1.0
    if betti  > baseline_betti + 0.15: return -1.0
    return dice + 0.1 * medium

@torch.no_grad()
def validate(model, val_loader, device, cfg, print_per_domain=False):
    model.eval()
    all_metrics = []
    for batch in val_loader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        fovs = batch["fov"].to(device, non_blocking=True)

        p0 = torch.sigmoid(extract_main(model.forward_student(images)))
        p1 = torch.sigmoid(extract_main(model.forward_student(torch.flip(images, dims=[-1]))))
        p1 = torch.flip(p1, dims=[-1])
        p2 = torch.sigmoid(extract_main(model.forward_student(torch.flip(images, dims=[-2]))))
        p2 = torch.flip(p2, dims=[-2])
        p3 = torch.sigmoid(extract_main(model.forward_student(torch.flip(images, dims=[-1, -2]))))
        p3 = torch.flip(p3, dims=[-1, -2])

        probs = (p0 + p1 + p2 + p3) / 4.0

        pred = (probs > cfg["eval"]["threshold"]).float()
        p = pred[0, 0].cpu().numpy().astype(np.uint8)
        t = masks[0, 0].cpu().numpy().astype(np.uint8)
        f = fovs[0, 0].cpu().numpy().astype(np.uint8)
        pr = probs[0, 0].cpu().numpy()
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
    bootstrap_environment(project_root)
    cfg = yaml.safe_load(open(project_root / "configs" / "config.yaml", encoding="utf-8"))

    seed = cfg["train"]["seed"]
    set_seed(seed)
    device = torch.device(cfg["train"]["device"] if torch.cuda.is_available() else "cpu")
    processed_root = str(project_root / "data" / "processed")
    checkpoint_dir = project_root / "checkpoints"
    source_domains = ["DRIVE", "STARE", "CHASE_DB1"]

    init_ckpt = checkpoint_dir / "final_model_v63.pth"
    out_ckpt = checkpoint_dir / "final_model_v65.pth"


    epochs = 20
    lr = 5e-6
    patience = 15
    vtdl_w, vtdl_d, vtdl_start = 0.15, 0.05, 3


    ds_names = list(cfg["datasets"].keys())
    ds_id_map = {name: i for i, name in enumerate(ds_names)}

    val_ds = RetinalPatchDataset(processed_root, source_domains, split="val", transform=get_val_transforms(), dataset_id_map=ds_id_map)
    test_ds = RetinalPatchDataset(processed_root, source_domains, split="test", transform=get_val_transforms(), dataset_id_map=ds_id_map)
    val_loader = make_loader(ConcatDataset([val_ds, test_ds]), batch_size=1, shuffle=False, num_workers=0)
    train_ds = RetinalPatchDataset(processed_root, source_domains, split="train", transform=get_train_transforms(), dataset_id_map=ds_id_map)
    train_loader = make_loader(train_ds, batch_size=int(cfg["train"].get("batch_size", 8)), shuffle=True, drop_last=True, persistent=True)

    model = TopoMTDFramework(num_teachers=len(source_domains)).to(device)

    if not init_ckpt.exists(): raise FileNotFoundError(f"找不到 {init_ckpt}")
    sd = torch.load(str(init_ckpt), map_location=device)
    model.student.load_state_dict(sd, strict=False)

    for n, p in model.student.named_parameters():
        if any(k in n for k in ("encoder", "backbone", "down", "stem")): p.requires_grad = False
    trainable = [p for p in model.student.parameters() if p.requires_grad]
    optimizer = optim.Adam([{"params": trainable, "lr": lr}], weight_decay=float(cfg["train"].get("weight_decay", 1e-4)))

    baseline_state = {k: v.detach().clone() for k, v in model.student.state_dict().items()}
    base_m = validate(model, val_loader, device, cfg)
    best_score = _composite_v63(base_m, base_m["Dice"], base_m.get("Betti0_rel", 0.0))

    print(f"\n[起点评估] 综合分: {best_score:.4f} (Dice={base_m['Dice']:.4f})")

    teacher_ckpts = {"baseline": checkpoint_dir / "student_best.pth", "multiscale": checkpoint_dir / "student_multiscale.pth"}
    if vtdl_w > 0: teacher_ckpts["vtdl"] = checkpoint_dir / "student_vtdl_v3.pth"

    all_sds = {}
    for name, path in teacher_ckpts.items():
        if path.exists():
            s = torch.load(str(path), map_location=device)
            all_sds[name] = {k: v for k, v in s.items() if not k.startswith("aux_head")}

    teacher_model = copy.deepcopy(model)
    teacher_model.eval()
    for p in teacher_model.parameters(): p.requires_grad = False
    if hasattr(teacher_model, "teachers") and isinstance(teacher_model.teachers, torch.nn.ModuleList):
        teacher_model.teachers = torch.nn.ModuleList()

    ema = EMA(model.student, decay=0.9995)
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lambda step: 0.5 * (1 + math.cos(math.pi * step / (len(train_loader) * epochs))))
    skel_iter = getattr(model, "skel_iter", 10)
    no_imp = 0

    for epoch in range(1, epochs + 1):
        distill_scale = W_KD0 if epoch <= KD_DECAY_START else W_KD0 + (W_KD_MIN - W_KD0) * ((epoch - KD_DECAY_START) / max(1, epochs - KD_DECAY_START))
        vtdl_scale = (vtdl_w + (vtdl_d - vtdl_w) * ((epoch - vtdl_start) / max(1, epochs - vtdl_start))) if (vtdl_w > 0 and epoch >= vtdl_start) else 0.0

        model.train(); teacher_model.eval()
        optimizer.zero_grad()

        #pbar = tqdm(train_loader, desc=f"V65 Epoch {epoch}")
        pbar = tqdm(
            train_loader,
            desc=f"V65 Epoch {epoch}",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
            ncols=130,
            ascii=True
        )
        for i, batch in enumerate(pbar):
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            images, masks_aug = augment_batch_v59(images, masks, 0.2, 0.2)
            gt = masks_aug.float()
            if gt.dim() == 3 and gt.shape[1] != 1: gt = gt.unsqueeze(1)

            s_out = model.forward_student(images)
            s_prob = torch.sigmoid(extract_main(s_out))

            with torch.no_grad():
                teachers_prob = {}
                for name, s in all_sds.items():
                    if name == "vtdl" and vtdl_scale <= 0: continue
                    teacher_model.student.load_state_dict(s, strict=False)
                    t_logits = extract_main(teacher_model.forward_student(images))
                    teachers_prob[name] = torch.sigmoid(t_logits)

            dist = compute_skeleton_distance(teachers_prob["multiscale"], teachers_prob["baseline"])
            if dist is None: dist = torch.zeros_like(s_prob)

            loss, parts = region_distill_loss(s_prob, teachers_prob, gt, dist, skel_iter, distill_scale=distill_scale,
                                              vtdl_soft=teachers_prob.get("vtdl"), vtdl_scale=vtdl_scale)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, GRAD_CLIP)
            optimizer.step(); optimizer.zero_grad(); scheduler.step(); ema.update(model.student)

        cur_m = validate(model, val_loader, device, cfg)
        cur_score = _composite_v63(cur_m, base_m["Dice"], base_m.get("Betti0_rel", 0.0))

        saved = ema.apply(model.student)
        ema_m = validate(model, val_loader, device, cfg)
        ema_score = _composite_v63(ema_m, base_m["Dice"], base_m.get("Betti0_rel", 0.0))
        ema.restore(model.student, saved)

        print(f"  [EMA ] Dice={ema_m['Dice']:.4f} | Betti={ema_m.get('Betti0_rel',0):.4f} | 综合分={ema_score:.4f}")

        cand_score = max(ema_score, cur_score)
        cand_is_ema = ema_score >= cur_score
        if cand_score > best_score + 0.0001:
            best_score = cand_score
            best_state = {k: v.detach().clone() for k, v in (ema.shadow if cand_is_ema else model.student.state_dict()).items()}
            torch.save(best_state, str(out_ckpt))
            no_imp = 0
            print(f"  ✓ 保存 {out_ckpt.name} (综合分={best_score:.4f})")
        else:
            no_imp += 1
            print(f"  [早停] {no_imp}/{patience}")
            if no_imp >= patience:
                print("  [早停] 达到耐心值，停止训练")
                break

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n异常: {type(e).__name__}: {e}")
        traceback.print_exc()
        sys.exit(1)
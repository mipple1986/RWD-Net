"""
analyze_hrf_subgroups.py — 从已保存的 prob.npy 中分析 HRF 不同疾病亚组的性能

用法：
  python analyze_hrf_subgroups.py
"""
import os
import cv2
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from tqdm import tqdm

# 导入你的指标计算工具
from utils.metrics import (compute_confusion_matrix, compute_metrics_from_cm,
                           width_stratified_metrics, betti0_error, endpoint_count_diff)
from losses.cldice_loss import clDiceLoss

# ================= 配置区域 =================
PROJECT_ROOT = Path("/tmp/pycharm_project_398e13c7")
SAVE_ROOT = PROJECT_ROOT / "results/predictions"
# HRF 的分层阈值 (与 test_stage_whole_compare.py 保持一致)
THIN_THR = 3.0
MED_THR = 7.0

MODELS = [
    "baseline", "multiscale", "vtdl",
    "seed42", "seed123", "seed456", "v57_seed42", "v57_seed123", "v57_seed456", "final_model", "v63", "v65_seed42", "v65_seed123", "v65_seed456"
]


@torch.no_grad()
def compute_cldice_metric(prob, gt_bin, device="cpu"):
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


def get_disease_group(filename):
    """根据 HRF 文件名识别疾病类型"""
    name = filename.lower()
    if "_h" in name:
        return "Healthy (H)"
    elif "_dr" in name:
        return "Diabetic Retinopathy (DR)"
    elif "_g" in name:
        return "Glaucoma (G)"
    else:
        return "Unknown"


def main():
    print(f"开始从 {SAVE_ROOT} 提取并分析 HRF 亚组数据...\n")

    records = []
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for model in MODELS:
        model_dir = SAVE_ROOT / model / "HRF"
        if not model_dir.exists():
            print(f"⚠ 找不到模型 {model} 的预测目录: {model_dir}")
            continue

        prob_files = list(model_dir.glob("*_prob.npy"))
        print(f"处理模型 [{model}]，发现 {len(prob_files)} 张预测图...")

        for prob_path in tqdm(prob_files, leave=False):
            stem = prob_path.stem.replace("_prob", "")
            disease = get_disease_group(stem)

            if disease == "Unknown":
                continue

            # 1. 加载预测概率图与 GT
            prob = np.load(prob_path)
            pred_bin = (prob > 0.5).astype(np.uint8)

            # 脚本保存了 gt.png，直接读取以确保分辨率对齐
            gt_path = model_dir / f"{stem}_gt.png"
            if not gt_path.exists():
                continue

            gt_bin = (cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)

            # 默认整图为 FOV
            fov = np.ones_like(gt_bin, dtype=np.uint8)

            # 2. 计算指标
            # 基础指标
            cm = compute_confusion_matrix(pred_bin, gt_bin, fov)
            m = compute_metrics_from_cm(cm)
            dice = m['Dice']

            # 拓扑指标
            betti0 = betti0_error(pred_bin, gt_bin)
            endpt = endpoint_count_diff(pred_bin, gt_bin)

            # 分层指标
            layer = width_stratified_metrics(pred_bin, gt_bin, thin_thr=THIN_THR, medium_thr=MED_THR, fov_mask=fov)
            thin_s = layer.get('thin', {}).get('Sensitivity', 0.0)
            thick_s = layer.get('thick', {}).get('Sensitivity', 0.0)

            # ★ 计算 clDice 指标
            cldice = compute_cldice_metric(prob, gt_bin, device=device)

            records.append({
                "Model": model,
                "Disease": disease,
                "Dice": dice,
                "Thin_Sens": thin_s,
                "Thick_Sens": thick_s,
                "clDice": cldice,           # ★ 记录 clDice
                "Betti0": betti0,
                "Endpoint": endpt
            })

    if not records:
        print("未找到有效数据，请检查路径。")
        return

    # 3. 统计与汇总
    df = pd.DataFrame(records)

    # 计算每个模型在每个疾病组下的平均值
    summary = df.groupby(["Model", "Disease"]).mean().reset_index()

    # 整理表头顺序
    disease_order = ["Healthy (H)", "Diabetic Retinopathy (DR)", "Glaucoma (G)"]
    summary['Disease'] = pd.Categorical(summary['Disease'], categories=disease_order, ordered=True)
    summary = summary.sort_values(["Model", "Disease"])

    # 4. 输出 Markdown 表格
    print("\n" + "=" * 115)
    print("HRF 病理亚组分析结果 (Markdown 格式)")
    print("=" * 115 + "\n")

    # ★ 表头加入 clDice
    print("| Method | Disease Group | Dice | thin_Sens | thick_Sens | clDice | Betti0 | Endpoint |")
    print("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")

    for model in MODELS:
        if model not in summary["Model"].values:
            continue

        model_df = summary[summary["Model"] == model]

        for _, row in model_df.iterrows():
            # 突出显示 Ours (seed / v65)
            m_name = f"**{model} (Ours)**" if "seed" in model or "v65" in model else model
            # ★ 数据行加入 clDice
            print(
                f"| {m_name} | {row['Disease']} | {row['Dice']:.4f} | {row['Thin_Sens']:.4f} | {row['Thick_Sens']:.4f} | {row['clDice']:.4f} | {row['Betti0']:.2f} | {row['Endpoint']:.2f} |")

        # 在每个模型之间加一条分隔线便于阅读
        print("| | | | | | | | |")


if __name__ == "__main__":
    main()
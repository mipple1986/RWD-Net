"""
软骨架化、端点检测、距离变换、细血管掩膜生成。
用于DECL损失和分层评估指标。
"""
import torch
import torch.nn.functional as F
import numpy as np
from scipy.ndimage import distance_transform_edt, label, convolve
from skimage.morphology import skeletonize  # 转发导出，供 metrics.py 使用


# ==================== 可微软形态学操作 ====================

def soft_erode(img):
    """可微软腐蚀"""
    if len(img.shape) == 4:
        p1 = -F.max_pool2d(-img, (3, 1), (1, 1), (1, 0))
        p2 = -F.max_pool2d(-img, (1, 3), (1, 1), (0, 1))
        return torch.min(p1, p2)
    elif len(img.shape) == 5:
        p1 = -F.max_pool3d(-img, (3, 1, 1), (1, 1, 1), (1, 0, 0))
        p2 = -F.max_pool3d(-img, (1, 3, 1), (1, 1, 1), (0, 1, 0))
        p3 = -F.max_pool3d(-img, (1, 1, 3), (1, 1, 1), (0, 0, 1))
        return torch.min(torch.min(p1, p2), p3)


def soft_dilate(img):
    """可微软膨胀"""
    if len(img.shape) == 4:
        return F.max_pool2d(img, (3, 3), (1, 1), (1, 1))
    elif len(img.shape) == 5:
        return F.max_pool3d(img, (3, 3, 3), (1, 1, 1), (1, 1, 1))


def soft_open(img):
    """可微软开运算"""
    return soft_dilate(soft_erode(img))


def soft_skel(img, iter_=10):
    """
    可微软骨架化。
    通过迭代 min/max 池化近似形态学腐蚀和膨胀。
    """
    img1 = soft_open(img)
    skel = F.relu(img - img1)
    for _ in range(iter_):
        img = soft_erode(img)
        img1 = soft_open(img)
        delta = F.relu(img - img1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


# ==================== 端点检测 ====================

def compute_endpoint_map(skeleton):
    """
    从骨架图计算端点概率图。
    端点定义：骨架中只有一个邻居的像素。
    使用可微近似：endpoint = relu(skel - erode(skel))
    """
    endpoint = F.relu(skeleton - soft_erode(skeleton))
    return endpoint


def detect_endpoints(binary_skeleton):
    """
    检测骨架端点（numpy版，用于评估）。
    输入: (H, W) numpy uint8
    输出: (H, W) numpy uint8
    """
    kernel = np.array([[1, 1, 1], [1, 10, 1], [1, 1, 1]], dtype=np.uint8)
    neighbor_count = convolve(binary_skeleton.astype(np.uint8), kernel,
                              mode="constant", cval=0)
    endpoints = ((neighbor_count == 11) & (binary_skeleton == 1)).astype(np.uint8)
    return endpoints


# ==================== 端点加权中心（数值稳定版） ====================

def compute_endpoint_weighted_center(endpoint_map, min_weight=1.0):
    """
    计算端点概率图的加权中心坐标。
    当 total_weight < min_weight 时，返回图像中心，避免除以接近0的数。
    """
    B, C, H, W = endpoint_map.shape
    device = endpoint_map.device

    y_coords = torch.arange(H, device=device, dtype=torch.float32)
    x_coords = torch.arange(W, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(y_coords, x_coords, indexing="ij")
    yy = yy.unsqueeze(0).unsqueeze(0)
    xx = xx.unsqueeze(0).unsqueeze(0)

    total_weight = endpoint_map.sum(dim=(2, 3))  # (B, 1)

    # 安全分母
    safe_weight = torch.clamp(total_weight, min=min_weight)

    center_y = (endpoint_map * yy).sum(dim=(2, 3)) / safe_weight
    center_x = (endpoint_map * xx).sum(dim=(2, 3)) / safe_weight

    # total_weight 太小时返回图像中心
    valid = (total_weight >= min_weight).float()
    center_y = center_y * valid + (H / 2.0) * (1 - valid)
    center_x = center_x * valid + (W / 2.0) * (1 - valid)

    return torch.cat([center_y, center_x], dim=1)  # (B, 2)


# ==================== 血管宽度分析 ====================

def compute_vessel_width(mask):
    """
    用距离变换估算每个血管像素的半宽。
    输入: (H, W) 二值mask
    输出: (H, W) 半宽图
    """
    return distance_transform_edt(mask)


def get_thin_vessel_mask(mask, threshold=3):
    """
    生成细血管掩膜（半宽 < threshold）。
    """
    width = compute_vessel_width(mask)
    thin_mask = ((width > 0) & (width < threshold)).astype(np.uint8)
    return thin_mask


def get_width_stratified_masks(mask, thin_thr=3, medium_thr=7):
    """
    返回细、中、粗三层血管掩膜。
    """
    width = compute_vessel_width(mask)
    thin = ((width > 0) & (width < thin_thr)).astype(np.uint8)
    medium = ((width >= thin_thr) & (width < medium_thr)).astype(np.uint8)
    thick = (width >= medium_thr).astype(np.uint8)
    return {"thin": thin, "medium": medium, "thick": thick}


def count_connected_components(binary_mask):
    """连通分量计数（Betti_0）"""
    _, n = label(binary_mask)
    return n
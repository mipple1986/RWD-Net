"""
Persistent Homology Topology Loss.
使用 Vietoris-Rips 过滤和 Wasserstein 距离。
需要: pip install gudhi persim
"""
import torch
import torch.nn as nn
import numpy as np

try:
    from gudhi import RipsComplex
    from persim import wasserstein
    GUDHI_AVAILABLE = True
except ImportError:
    GUDHI_AVAILABLE = False
    print("[警告] gudhi/persim 未安装，PersistentHomologyLoss 将返回 0。")


class PersistentHomologyLoss(nn.Module):
    def __init__(self, max_edge_length=10.0, max_dimension=1):
        super().__init__()
        self.max_edge_length = max_edge_length
        self.max_dimension = max_dimension

    def _compute_persistence(self, binary_mask):
        if not GUDHI_AVAILABLE:
            return None
        coords = np.argwhere(binary_mask > 0).astype(np.float64)
        if len(coords) < 2:
            return None
        rips = RipsComplex(points=coords, max_edge_length=self.max_edge_length)
        simplex_tree = rips.create_simplex_tree(max_dimension=self.max_dimension)
        persistence = simplex_tree.persistence()
        diagrams = {0: [], 1: []}
        for dim, (birth, death) in persistence:
            if death < np.inf:
                diagrams.setdefault(dim, []).append([birth, death])
        return diagrams

    def forward(self, pred_prob, target):
        if not GUDHI_AVAILABLE:
            return torch.tensor(0.0, device=pred_prob.device)
        B = pred_prob.shape[0]
        total_loss = 0.0
        count = 0
        for b in range(B):
            pred_np = (pred_prob[b, 0] > 0.5).cpu().numpy().astype(np.uint8)
            gt_np = (target[b, 0] > 0.5).cpu().numpy().astype(np.uint8)
            pd_gt = self._compute_persistence(gt_np)
            pd_pred = self._compute_persistence(pred_np)
            if pd_gt is None or pd_pred is None:
                continue
            for dim in [0, 1]:
                d_gt = np.array(pd_gt.get(dim, []))
                d_pred = np.array(pd_pred.get(dim, []))
                if len(d_gt) == 0 or len(d_pred) == 0:
                    continue
                try:
                    w_dist = wasserstein(d_gt, d_pred)
                    total_loss += w_dist
                    count += 1
                except Exception:
                    continue
        if count == 0:
            return torch.tensor(0.0, device=pred_prob.device)
        return torch.tensor(total_loss / count, device=pred_prob.device, dtype=torch.float32)
"""
CAPE: Connectivity-Aware Path Enforcement Loss (v2 数值稳定版).
"""
import torch
import torch.nn as nn
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


class CAPELoss(nn.Module):
    def __init__(self, num_pairs=16, smooth=1e-6, max_nodes=2000,
                 max_dist=50.0, max_pair_loss=10.0):
        super().__init__()
        self.num_pairs = num_pairs
        self.smooth = smooth
        self.max_nodes = max_nodes
        self.max_dist = max_dist
        self.max_pair_loss = max_pair_loss

    def _build_graph_fast(self, binary_mask):
        coords = np.argwhere(binary_mask > 0)
        n = len(coords)
        if n < 2:
            return None, None
        if n > self.max_nodes:
            idx = np.random.RandomState(42).choice(n, self.max_nodes, replace=False)
            coords = coords[idx]
            n = self.max_nodes
        tree = cKDTree(coords)
        pairs = tree.query_pairs(r=np.sqrt(2) + 1e-6, output_type='ndarray')
        if len(pairs) == 0:
            return None, coords
        rows, cols = pairs[:, 0], pairs[:, 1]
        dists = np.linalg.norm(coords[rows] - coords[cols], axis=1)
        all_rows = np.concatenate([rows, cols])
        all_cols = np.concatenate([cols, rows])
        all_dists = np.concatenate([dists, dists])
        graph = csr_matrix((all_dists, (all_rows, all_cols)), shape=(n, n))
        return graph, coords

    def forward(self, pred_prob, target):
        B = pred_prob.shape[0]
        total_loss = 0.0
        count = 0
        for b in range(B):
            pred_np = (pred_prob[b, 0] > 0.5).cpu().numpy().astype(np.uint8)
            gt_np = (target[b, 0] > 0.5).cpu().numpy().astype(np.uint8)
            gt_graph, gt_coords = self._build_graph_fast(gt_np)
            pred_graph, pred_coords = self._build_graph_fast(pred_np)
            if gt_graph is None or pred_graph is None:
                continue
            n_gt = len(gt_coords)
            n_pairs = min(self.num_pairs, n_gt * (n_gt - 1) // 2)
            if n_pairs == 0:
                continue
            rng = np.random.RandomState(42)
            pairs = []
            for _ in range(n_pairs):
                i, j = rng.choice(n_gt, size=2, replace=False)
                pairs.append((i, j))
            gt_dist = dijkstra(gt_graph, directed=False)
            pred_dist = dijkstra(pred_graph, directed=False)
            pair_loss = 0.0
            valid_pairs = 0
            for i, j in pairs:
                gt_d = gt_dist[i, j]
                if not np.isfinite(gt_d) or gt_d > self.max_dist:
                    continue
                if i < pred_dist.shape[0] and j < pred_dist.shape[1]:
                    pred_d = pred_dist[i, j]
                else:
                    pred_d = self.max_dist
                if not np.isfinite(pred_d):
                    pred_d = self.max_dist
                pred_d = min(pred_d, self.max_dist)
                denom = max(gt_d, 1.0)
                pair_l = abs(gt_d - pred_d) / (denom + self.smooth)
                pair_l = min(pair_l, self.max_pair_loss)
                pair_loss += pair_l
                valid_pairs += 1
            if valid_pairs > 0:
                total_loss += pair_loss / valid_pairs
                count += 1
        if count == 0:
            return torch.tensor(0.0, device=pred_prob.device)
        val = total_loss / count
        if not np.isfinite(val):
            return torch.tensor(0.0, device=pred_prob.device)
        return torch.tensor(min(float(val), self.max_pair_loss),
                            device=pred_prob.device, dtype=torch.float32)
import torch
import torch.nn as nn
import torch.nn.functional as F
from losses.decl_loss import DECLLoss
from losses.vtdl_loss import VTDLLoss
from losses.cape_loss import CAPELoss
from losses.context_loss import ContextLoss
from losses.persistent_homology_loss import PersistentHomologyLoss


class CombinedLoss(nn.Module):
    def __init__(self, dataset_weights, alpha=0.90, thin_vessel_threshold=3,
                 cape_weight=0.05, closs_weight=0.05, ph_weight=0.1,
                 use_cape=True, use_closs=True, use_ph=True, aux_weight=0.1,
                 vtdl_weight=0.5, dice_weight=0.5, bce_weight=1.0):
        super().__init__()
        self.dataset_weights = dataset_weights
        self.decl = DECLLoss(alpha=alpha, iter_=10,
                             thin_vessel_only=True,
                             thin_threshold=thin_vessel_threshold)
        self.vtdl = VTDLLoss(smooth=1e-6, thin_weight=3.0)
        self.use_cape = use_cape
        self.use_closs = use_closs
        self.use_ph = use_ph
        self.cape = CAPELoss(num_pairs=16, max_nodes=2000,
                             max_dist=50.0, max_pair_loss=10.0) if use_cape else None
        self.closs = ContextLoss() if use_closs else None
        self.ph_loss = PersistentHomologyLoss() if use_ph else None
        self.cape_weight = cape_weight
        self.closs_weight = closs_weight
        self.ph_weight = ph_weight
        self.aux_weight = aux_weight
        self.vtdl_weight = vtdl_weight
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight

    def set_alpha(self, alpha):
        self.decl.alpha = alpha

    def _safe_val(self, v, max_val=5.0):
        if isinstance(v, torch.Tensor):
            v = v.detach().float().mean().item()
        if not torch.isfinite(torch.tensor(v)):
            return 0.0
        return min(max(float(v), 0.0), max_val)

    def forward(self, pred, target, dataset_ids=None, skeleton_masks=None,
                decl_alpha_override=None, decl_ramp_weight=None,
                use_topo=True):
        if isinstance(pred, (tuple, list)):
            pred_main = pred[0]
            pred_aux = pred[1:]
        else:
            pred_main = pred
            pred_aux = []
        if dataset_ids is None:
            dataset_ids = torch.zeros(pred_main.shape[0], dtype=torch.long,
                                      device=pred_main.device)

        total_loss = 0.0
        total_w = 0.0
        loss_dict = {"main": 0.0, "l_d": 0.0, "l_c": 0.0, "topo": 0.0,
                     "bce": 0.0, "dice": 0.0, "vtdl": 0.0,
                     "cape": 0.0, "closs": 0.0, "ph": 0.0, "aux": 0.0}

        for i in range(pred_main.shape[0]):
            ds_id = dataset_ids[i].item()
            w = self.dataset_weights.get(ds_id, 1.0)
            skel_mask = skeleton_masks[i:i+1] if skeleton_masks is not None else None

            # BCE 项
            bce_i = F.binary_cross_entropy_with_logits(
                pred_main[i:i+1], target[i:i+1])
            loss_dict["bce"] += w * self._safe_val(bce_i)

            # 软 Dice 项（全局像素级）
            prob_i = torch.sigmoid(pred_main[i:i+1])
            inter = (prob_i * target[i:i+1]).sum()
            union = prob_i.sum() + target[i:i+1].sum()
            dice_loss_i = 1 - (2 * inter + 1e-6) / (union + 1e-6)
            loss_dict["dice"] += w * self._safe_val(dice_loss_i)

            # VTDL 项（细血管加权 Dice）
            vtdl_i = self.vtdl(pred_main[i:i+1], target[i:i+1])
            loss_dict["vtdl"] += w * self._safe_val(vtdl_i)

            # 拓扑项
            if use_topo:
                topo_i, dict_i = self.decl(pred_main[i:i+1], target[i:i+1],
                                            skel_mask,
                                            alpha_override=decl_alpha_override)
                if decl_ramp_weight is not None:
                    topo_i = topo_i * decl_ramp_weight
                topo_i = torch.clamp(topo_i, max=3.0)
                loss_dict["main"] += w * dict_i["main"]
                loss_dict["l_d"] += w * dict_i["l_d"]
                loss_dict["l_c"] += w * dict_i["l_c"]
                loss_dict["topo"] += w * self._safe_val(topo_i)
            else:
                topo_i = torch.tensor(0.0, device=pred_main.device)

            # 组合
            combined_i = (self.bce_weight * bce_i
                          + self.dice_weight * dice_loss_i
                          + self.vtdl_weight * vtdl_i
                          + topo_i)

            # 可选损失项
            if self.use_cape and use_topo:
                cape_i = self.cape(prob_i, target[i:i+1])
                combined_i = combined_i + self.cape_weight * torch.clamp(cape_i, max=3.0)
                loss_dict["cape"] += w * self._safe_val(cape_i)
            if self.use_closs and use_topo:
                closs_i = self.closs(pred_main[i:i+1], target[i:i+1])
                combined_i = combined_i + self.closs_weight * torch.clamp(closs_i, max=3.0)
                loss_dict["closs"] += w * self._safe_val(closs_i)
            if self.use_ph and use_topo:
                ph_i = self.ph_loss(prob_i, target[i:i+1])
                combined_i = combined_i + self.ph_weight * torch.clamp(ph_i, max=3.0)
                loss_dict["ph"] += w * self._safe_val(ph_i)
            for aux_pred in pred_aux:
                aux_loss = F.binary_cross_entropy_with_logits(
                    aux_pred[i:i+1], target[i:i+1])
                combined_i = combined_i + self.aux_weight * aux_loss
                loss_dict["aux"] += w * self._safe_val(aux_loss)

            combined_i = torch.clamp(combined_i, max=3.0)
            total_loss += w * combined_i
            total_w += w

        total_loss = total_loss / (total_w + 1e-6)
        for k in loss_dict:
            loss_dict[k] /= (total_w + 1e-6)
        return total_loss, loss_dict
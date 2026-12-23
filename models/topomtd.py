"""
TopoMTD framework: 3 source-domain teachers (HRF 不建教师)。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.unet_backbone import UNetASCF
from utils.skeleton import soft_skel


class TopoMTDFramework(nn.Module):
    def __init__(self, num_teachers, in_ch=3, out_ch=1, base_ch=64,
                 use_sse=True, use_cfe=True, use_mamba=True,
                 d_state=16, d_conv=4, mamba_expand=2, skel_iter=10,
                 use_multiscale=True):
        super().__init__()
        self.num_teachers = num_teachers
        self.skel_iter = skel_iter
        self.teachers = nn.ModuleList([
            UNetASCF(in_ch, out_ch, base_ch,
                     use_sse=use_sse, use_cfe=True,
                     use_mamba=use_mamba,
                     d_state=d_state, d_conv=d_conv,
                     mamba_expand=mamba_expand,
                     use_multiscale=False)
            for _ in range(num_teachers)
        ])
        self.student = UNetASCF(in_ch, out_ch, base_ch,
                                use_sse=use_sse, use_cfe=use_cfe,
                                use_mamba=use_mamba,
                                d_state=d_state, d_conv=d_conv,
                                mamba_expand=mamba_expand,
                                use_multiscale=use_multiscale)

    def forward_student(self, x):
        return self.student(x)

    def forward_teacher(self, x, teacher_idx):
        out = self.teachers[teacher_idx](x)
        return out[0] if isinstance(out, (tuple, list)) else out

    @torch.no_grad()
    def build_reliability_map(self, teacher_logits, temperature=2.0):
        prob = torch.sigmoid(teacher_logits / temperature)
        confidence = torch.abs(prob - 0.5) * 2
        skel = soft_skel(prob, self.skel_iter)
        skel_region = (skel > 0.1).float()
        confidence = confidence + 0.3 * skel_region
        confidence = torch.clamp(confidence, 0, 1)
        return confidence, prob

    def dual_branch_distillation(self, student_logits, teacher_logits_list,
                                  temperature=2.0):
        teacher_stack = torch.stack(teacher_logits_list, dim=0)
        reliability_maps = []
        teacher_probs = []
        for t_idx in range(self.num_teachers):
            rel, prob = self.build_reliability_map(teacher_stack[t_idx], temperature)
            reliability_maps.append(rel)
            teacher_probs.append(prob)
        reliability_avg = torch.stack(reliability_maps, dim=0).mean(dim=0)
        teacher_prob_avg = torch.stack(teacher_probs, dim=0).mean(dim=0)
        student_prob = torch.sigmoid(student_logits / temperature)
        loss_prob = F.mse_loss(student_prob * reliability_avg,
                               teacher_prob_avg * reliability_avg) * (temperature ** 2)
        student_skel = soft_skel(student_prob, self.skel_iter)
        teacher_skel_avg = soft_skel(teacher_prob_avg, self.skel_iter)
        smooth = 1e-6
        tprec = (torch.sum(student_skel * teacher_skel_avg) + smooth) / \
                (torch.sum(student_skel) + smooth)
        tsens = (torch.sum(teacher_skel_avg * student_skel) + smooth) / \
                (torch.sum(teacher_skel_avg) + smooth)
        cl_dice = 2.0 * tprec * tsens / (tprec + tsens + smooth)
        loss_skel = 1.0 - cl_dice
        return loss_prob, loss_skel, reliability_avg
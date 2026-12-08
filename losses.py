# -*- coding: utf-8 -*-
"""
物理引导复合损失函数模块 (losses.py)

包含四项协同约束：
1. L_huber:      五种氧化物丰度的平滑 Huber 回归损失（兼顾 L2 收敛速度与离群点鲁棒性）；
2. L_dielectric: 介电损耗物理自洽损失 —— 约束隐式分支预测的 tan(δ) 既贴合辐射传输参考值，
                 又与反演出的 FeO + TiO2 遵循 Lunar Sourcebook 经验物理方程：
                 log10(tan δ) ≈ 0.038 * (FeO + TiO2) - 2.74；
3. L_closure:    地球化学闭合边界损失 —— 惩罚五种主要氧化物质量百分比总和越出硅酸盐月岩物理上下界
                 （或超过 100 wt%）的非物理预测；
4. L_corr:       矿物协方差结构损失 —— 保持批次内氧化物间（如 Al2O3 与 FeO 负相关）的地球化学共变结构。
"""

from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class PhysicsGuidedOxideLoss(nn.Module):
    """面向 PG-TDFNet 的物理引导多目标复合损失函数"""

    def __init__(
        self,
        huber_delta: float = 1.0,
        lambda_dielectric: float = 0.25,
        lambda_closure: float = 0.20,
        lambda_corr: float = 0.10,
        oxide_sum_bounds: Tuple[float, float] = (38.0, 62.0),
    ):
        super().__init__()
        self.huber_delta = huber_delta
        self.lambda_dielectric = lambda_dielectric
        self.lambda_closure = lambda_closure
        self.lambda_corr = lambda_corr
        self.sum_min, self.sum_max = oxide_sum_bounds

    @staticmethod
    def _corrcoef_matrix(x: torch.Tensor) -> torch.Tensor:
        """计算特征维度的皮尔逊相关系数矩阵 [D, D]（数值稳定版，兼容 FP16 AMP）"""
        x_fp32 = x.float()
        x_centered = x_fp32 - x_fp32.mean(dim=0, keepdim=True)
        cov = torch.matmul(x_centered.T, x_centered) / max(x_fp32.size(0) - 1, 1)
        std = torch.sqrt(torch.clamp(torch.diag(cov), min=1e-6))
        corr = cov / (std.unsqueeze(1) * std.unsqueeze(0) + 1e-6)
        return corr

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        y_oxides: torch.Tensor,
        y_tandelta: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        计算总损失及各子项标量日志。
        y_oxides 列顺序约定为: [Al2O3, FeO, TiO2, CaO, MgO]
        """
        pred_ox = outputs["oxides_pred"].float()
        target_ox = y_oxides.float()

        # 1. 主回归损失：Huber Loss
        loss_huber = F.huber_loss(pred_ox, target_ox, delta=self.huber_delta)

        # 2. 介电损耗物理自洽损失（仅当模型输出 tan_delta_pred 时生效）
        loss_dielectric = torch.tensor(0.0, device=pred_ox.device)
        if "tan_delta_pred" in outputs:
            td_pred = torch.clamp(outputs["tan_delta_pred"].float(), min=1e-4, max=0.2)
            log_td_pred = torch.log10(td_pred)

            # 由模型自身预测的 FeO (列1) 与 TiO2 (列2) 推导理论对数损耗正切
            feo_pred = pred_ox[:, 1:2]
            tio2_pred = pred_ox[:, 2:3]
            log_td_from_oxides = torch.clamp(0.038 * (feo_pred + tio2_pred) - 2.74, min=-3.5, max=-1.0)

            # 自洽约束：辅助分支预测的介电损耗必须与输出氧化物预测自洽
            loss_self_consist = F.mse_loss(log_td_pred, log_td_from_oxides)

            if y_tandelta is not None:
                log_td_true = torch.log10(torch.clamp(y_tandelta.float(), min=1e-4, max=0.2))
                loss_td_sup = F.mse_loss(log_td_pred, log_td_true)
                loss_dielectric = 0.5 * loss_self_consist + 0.5 * loss_td_sup
            else:
                loss_dielectric = loss_self_consist

        # 3. 地球化学丰度总和闭合边界惩罚
        oxide_sum = pred_ox.sum(dim=-1)
        under_penalty = F.relu(self.sum_min - oxide_sum)
        over_penalty = F.relu(oxide_sum - self.sum_max)
        # 严格禁止五种氧化物之和超过 100 wt% 或出现负值
        neg_penalty = F.relu(-pred_ox).sum(dim=-1)
        loss_closure = torch.mean(under_penalty ** 2 + over_penalty ** 2 + 5.0 * neg_penalty)

        # 4. 跨氧化物矿物学协方差相关性结构约束（当 Batch >= 16 时计算）
        loss_corr = torch.tensor(0.0, device=pred_ox.device)
        if pred_ox.size(0) >= 16:
            corr_pred = self._corrcoef_matrix(pred_ox)
            corr_true = self._corrcoef_matrix(target_ox)
            loss_corr = F.mse_loss(corr_pred, corr_true)

        total_loss = (
            loss_huber
            + self.lambda_dielectric * loss_dielectric
            + self.lambda_closure * loss_closure
            + self.lambda_corr * loss_corr
        )

        metrics = {
            "loss_total": float(total_loss.detach().cpu().item()),
            "loss_huber": float(loss_huber.detach().cpu().item()),
            "loss_dielectric": float(loss_dielectric.detach().cpu().item()),
            "loss_closure": float(loss_closure.detach().cpu().item()),
            "loss_corr": float(loss_corr.detach().cpu().item()),
        }
        return total_loss, metrics

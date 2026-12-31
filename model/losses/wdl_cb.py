from __future__ import annotations

from typing import Dict, Optional, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.config import NN3UConfig


class WDLCentiboardLoss(nn.Module):
    def __init__(self, cfg: NN3UConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.wdl_lambda = float(cfg.loss.wdl_lambda)
        self.eval_power = float(cfg.loss.eval_power)
        self.use_huber = bool(cfg.loss.use_huber)
        self.huber_delta = float(cfg.loss.huber_delta)
        self.label_smoothing = float(cfg.loss.label_smoothing)
        self.bce_weight = float(cfg.loss.bce_weight)
        self.cb_anchor_weight = float(cfg.loss.cb_anchor_weight)
        self.cb_max_scale = float(cfg.loss.cb_max_scale)
        self.eval_temperature = float(cfg.loss.eval_temperature)

        k_vals = [float(g.k_scale) for g in cfg.grids]
        raw_gw = cfg.loss.grid_loss_weights
        if len(raw_gw) == 3:
            gw_vals = [float(raw_gw[g.grid_id]) for g in cfg.grids]
        else:
            gw_vals = [float(raw_gw[g.head_idx]) for g in cfg.grids]

        self.register_buffer("k_scales", torch.tensor(k_vals, dtype=torch.float32), persistent=False)
        self.register_buffer("grid_weights", torch.tensor(gw_vals, dtype=torch.float32), persistent=False)

    def forward(
        self,
        pred_cb: torch.Tensor,
        target_cb: torch.Tensor,
        target_wdl: torch.Tensor,
        grid_ids: torch.Tensor,
        frozen_heads: Optional[Set[int]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        k = self.k_scales.to(pred_cb.device).index_select(0, grid_ids)
        inv_scale = (4.0 / self.eval_temperature) / k

        pred_logit = pred_cb * inv_scale
        target_logit = target_cb * inv_scale

        pred_prob = torch.sigmoid(pred_logit)
        eval_prob = torch.sigmoid(target_logit)

        wdl_t = target_wdl
        if self.label_smoothing > 0.0:
            wdl_t = wdl_t * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing

        blended_target = self.wdl_lambda * wdl_t + (1.0 - self.wdl_lambda) * eval_prob

        if self.use_huber:
            per_sample = F.huber_loss(pred_prob, blended_target, reduction="none", delta=self.huber_delta)
        else:
            per_sample = torch.abs(pred_prob - blended_target).pow(self.eval_power)

        # KL term keeps tail gradients alive where sigmoid saturates
        if self.bce_weight > 0.0:
            bt_clamped = blended_target.clamp(1e-6, 1.0 - 1e-6)
            bce = F.binary_cross_entropy_with_logits(pred_logit, blended_target, reduction="none")
            ent = -(bt_clamped * torch.log(bt_clamped) + (1.0 - bt_clamped) * torch.log(1.0 - bt_clamped))
            per_sample = per_sample + self.bce_weight * (bce - ent).clamp_min(0.0)

        # asinh anchor keeps raw centiboard scale consistent without exploding on mate scores
        if self.cb_anchor_weight > 0.0:
            cb_unit = k * 0.25
            pred_c = torch.asinh(pred_cb / cb_unit)
            targ_c = torch.asinh(target_cb / cb_unit)
            cb_anchor = F.smooth_l1_loss(pred_c, targ_c, reduction="none", beta=0.25)
            per_sample = per_sample + self.cb_anchor_weight * cb_anchor

        if self.cb_max_scale > 0.0:
            cap = k * self.cb_max_scale
            excess = F.relu(torch.abs(pred_cb) - cap) / k
            per_sample = per_sample + 0.05 * (excess * excess)

        gw = self.grid_weights.to(pred_cb.device).index_select(0, grid_ids)
        if frozen_heads:
            active_mask = torch.ones_like(gw)
            for h in frozen_heads:
                active_mask = active_mask * (grid_ids != h).to(gw.dtype)
            if active_mask.sum() > 0:
                gw = gw * active_mask

        weighted = per_sample * gw
        total_loss = weighted.sum() / gw.sum().clamp_min(1e-8)

        with torch.no_grad():
            cb_mae = float(torch.abs(pred_cb - target_cb).mean().item())
            cb_abs = float(torch.abs(pred_cb).mean().item())
            metrics: Dict[str, float] = {
                "loss": float(total_loss.detach().item()),
                "mae_prob": float(torch.abs(pred_prob - blended_target).mean().item()),
                "cb_mae": cb_mae,
                "cb_abs": cb_abs,
            }
            for g in self.cfg.grids:
                mask = grid_ids == g.head_idx
                if mask.any():
                    metrics[f"loss_{g.name}"] = float(per_sample[mask].mean().item())
        return total_loss, metrics

# -*- coding: utf-8 -*-
"""Aqua-PEWM 主体网络：物理感知时空 Transformer + 3 头 ZOH 泄漏核 + 化学平衡层。

对应《Aqua_PEWM_技术方案.md》§4–§5：
- 骨干：4 层 Pre-LN 多头时空 Transformer，原生调用 PyTorch SDPA 叠加多头物理偏置 B_aqua
- 预测头：3 个独立随机种子防坍塌头，每头含 4 通道独立时间常数 τ_c 的精确 ZOH 泄漏核与 OU 方差核
- 物理化学层：平滑非负边界 + Benson-Krause DO_sat + Emerson-Whitfield NH3 化学平衡与不确定性传递
- 过程辅助头：输出 [P_photo, R_resp, R_bio, R_excr, R_miner, R_nit] 供物理残差与可解释归因
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import AquaWorldModelConfig
from .encoder import WaterStateEncoder
from .physics_bias import AquaticTransportAttentionBias
from .physics_eq import (
    TW_CENTER,
    TW_SCALE,
    compute_do_sat,
    core_norm_std_to_phys_var,
    denormalize_core_state,
    propagate_nh3_ensemble_and_delta,
)
from .temporal_align import MultiScaleAggregator


class _SpatioTemporalBlock(nn.Module):
    """支持 (B, H_attn, S, S) 多头加性偏置的 Pre-LN Transformer 块。"""

    def __init__(self, cfg: AquaWorldModelConfig):
        super().__init__()
        d = cfg.d_model
        self.n_heads = cfg.n_attn_heads
        self.head_dim = d // cfg.n_attn_heads
        assert d % cfg.n_attn_heads == 0

        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out_proj = nn.Linear(d, d)
        self.attn_dropout = cfg.dropout
        self.resid_drop = nn.Dropout(cfg.dropout)

        self.ln2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, cfg.ff_mult * d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.ff_mult * d, d),
        )

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        """x: (B, S, d); attn_bias: (B, H_attn, S, S)。"""
        B, S, d = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, S, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)                             # 各 (B, S, H, dh)
        q = q.transpose(1, 2)                                   # (B, H, S, dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        a = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_bias,
            dropout_p=self.attn_dropout if self.training else 0.0,
        )
        a = a.transpose(1, 2).contiguous().view(B, S, d)
        x = x + self.resid_drop(self.out_proj(a))
        x = x + self.resid_drop(self.ffn(self.ln2(x)))
        return x


class _AquaZOHHead(nn.Module):
    """单预测头：输出 4 通道变化率与驱动噪声对数方差，经多变量精确 ZOH 连续时间核积分。"""

    def __init__(self, cfg: AquaWorldModelConfig, agg: MultiScaleAggregator, seed: int):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        C = cfg.core_dim
        self.C = C

        g = torch.Generator().manual_seed(seed)                 # 独立种子初始化（防坍塌措施 1）
        # 分离均值变化率支路与随机方差支路：保障阶段二 sigma_only_phase2 仅校准方差、
        # 严格零扰动阶段一已锁定的均值与动作响应通路
        self.mean_net = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, C),                               # rate_0..3
        )
        self.var_net = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, C),                               # logvar_0..3
        )
        # 4 个核心水质变量的独立可学习时间常数 τ_c (小时)
        init_log_tau = torch.tensor(
            [math.log(t) for t in cfg.init_tau_hours], dtype=torch.float32
        )
        self.log_tau = nn.Parameter(init_log_tau)

        self.register_buffer("fut_end_t_h", agg.future_end_times_h())
        self.register_buffer("fut_dt_h", agg.future_dt_h())

        with torch.no_grad():
            for net in (self.mean_net, self.var_net):
                for m in net:
                    if isinstance(m, nn.Linear):
                        nn.init.normal_(m.weight, std=0.02, generator=g)
                        nn.init.normal_(m.bias, std=0.01, generator=g)
            # 合理初始化驱动噪声对数方差，避免初始 ±2σ 过度偏宽
            self.var_net[-1].bias.fill_(-3.5)

    def _zoh_kernels(self) -> tuple[torch.Tensor, torch.Tensor]:
        """构建精确 ZOH 状态积分核 K (C, Lf, Lf) 与 OU 方差积分核 V (C, Lf, Lf)。"""
        # 限制 τ ∈ [0.3 h, 240 h] 保障数值稳健
        tau = self.log_tau.clamp(math.log(0.3), math.log(240.0)).exp()  # (C,)
        t_end = self.fut_end_t_h                                         # (Lf,)
        dt_k = self.fut_dt_h                                             # (Lf,)

        delta_t = t_end.unsqueeze(1) - t_end.unsqueeze(0)                # (Lf, Lf) = t_l - t_k
        keep = (delta_t >= -1e-6).float().unsqueeze(0)                   # (1, Lf, Lf)
        delta_pos = delta_t.clamp_min(0.0).unsqueeze(0)                  # (1, Lf, Lf)

        tau_c = tau.view(-1, 1, 1)                                       # (C, 1, 1)
        dt_row = dt_k.view(1, 1, -1)                                     # (1, 1, Lf)

        # K[c, l, k] = exp(-(t_l - t_k)/tau_c) * tau_c * (1 - exp(-dt_k/tau_c))
        step_gain = tau_c * (1.0 - torch.exp(-dt_row / tau_c))
        K = torch.exp(-delta_pos / tau_c) * step_gain * keep

        # V[c, l, k] = exp(-2*(t_l - t_k)/tau_c) * (tau_c / 2) * (1 - exp(-2*dt_k/tau_c))
        var_gain = 0.5 * tau_c * (1.0 - torch.exp(-2.0 * dt_row / tau_c))
        V = torch.exp(-2.0 * delta_pos / tau_c) * var_gain * keep
        return K, V

    def forward(self, fut_tokens: torch.Tensor, y_last: torch.Tensor,
                detach_var_input: bool = False):
        """fut_tokens: (B, Lf, N, d); y_last: (B, N, C) 归一化锚点。

        detach_var_input=True 时阻断方差支路向共享骨干与时间常数 τ 回传梯度，
        确保阶段二 NLL 校准严格零扰动均值预测与动作增益。
        返回 (mean_norm, varcum_norm, raw_logvar)：均为 (B, Lf, N, C)。
        """
        rate = self.mean_net(fut_tokens)                        # (B, Lf, N, C)
        var_in = fut_tokens.detach() if detach_var_input else fut_tokens
        logvar = self.var_net(var_in).clamp(-8.0, 2.0)          # 限幅防数值爆炸

        if self.cfg.use_zoh_leaky:
            K, V = self._zoh_kernels()
            if detach_var_input:
                V = V.detach()
            delta_y = torch.einsum("clk,bknc->blnc", K, rate)
            varcum = torch.einsum("clk,bknc->blnc", V, logvar.exp()).clamp_min(1e-8)
            mean = y_last.unsqueeze(1) + delta_y
        else:
            # 消融 A4：无 ZOH 泄漏核，直接残差预测
            mean = y_last.unsqueeze(1) + rate
            varcum = logvar.exp().clamp_min(1e-8)
        return mean, varcum, logvar


class AquaPEWM(nn.Module):
    """水产养殖物理感知具身世界模型（Aquaculture Physics-aware Embodied World Model）。"""

    def __init__(self, cfg: AquaWorldModelConfig = AquaWorldModelConfig()):
        super().__init__()
        self.cfg = cfg
        self.agg = MultiScaleAggregator(cfg)

        self.encoder = WaterStateEncoder(cfg)
        self.phys_bias = AquaticTransportAttentionBias(cfg, self.agg)
        self.blocks = nn.ModuleList([_SpatioTemporalBlock(cfg) for _ in range(cfg.n_layers)])

        self.heads = nn.ModuleList([
            _AquaZOHHead(cfg, self.agg, seed=s)
            for s in cfg.head_seeds[: cfg.n_pred_heads]
        ])

        # 过程速率辅助头：[P_photo, R_resp, R_bio, R_excr, R_miner, R_nit] (>= 0)
        # 按各物理过程真实量纲 [1.0, 1.0, 0.5, 0.1, 0.05, 0.1] 缩放并保守初始化，
        # 避免初期输出 ~0.7 mg-N/L/h（高出真实氨氮速率 10 倍）劫持骨干梯度
        if cfg.use_proc_aux_head:
            self.proc_head = nn.Sequential(
                nn.LayerNorm(cfg.d_model),
                nn.Linear(cfg.d_model, cfg.d_model // 2),
                nn.GELU(),
                nn.Linear(cfg.d_model // 2, cfg.proc_dim),
            )
            with torch.no_grad():
                nn.init.normal_(self.proc_head[-1].weight, std=0.02)
                self.proc_head[-1].bias.fill_(-1.5)
            self.register_buffer(
                "proc_scales",
                torch.tensor([1.0, 1.0, 0.5, 0.1, 0.05, 0.1], dtype=torch.float32),
            )
        else:
            self.proc_head = None

        # 消融 A3（use_physics_layer=False）时的黑箱 NH3 独立预测头
        if not cfg.use_physics_layer:
            self.blackbox_nh3_head = nn.Sequential(
                nn.LayerNorm(cfg.d_model),
                nn.Linear(cfg.d_model, cfg.d_model // 2),
                nn.GELU(),
                nn.Linear(cfg.d_model // 2, 2),                # (nh3_log_mean, nh3_logvar)
            )
        else:
            self.blackbox_nh3_head = None

        # 注册时间坐标缓冲与 NH3 残差协方差相关系数缓冲 [rho_tan_ph, rho_tan_tw, rho_ph_tw]
        self.register_buffer("hist_t_h", self.agg.hist_mid_t_h)
        self.register_buffer("hist_dt_h", self.agg.hist_dt_h)
        self.register_buffer("fut_t_h", self.agg.fut_mid_t_h)
        self.register_buffer("fut_dt_h", self.agg.fut_dt_h)
        self.register_buffer("nh3_res_corr", torch.zeros(3, dtype=torch.float32))

        # 记录各节点最浅与最深索引，用于动态热分层温差 ΔT_vert 计算
        depths = cfg.topology.depths_m
        self._surf_idx = int(min(range(len(depths)), key=lambda i: depths[i]))
        self._bot_idx = int(max(range(len(depths)), key=lambda i: depths[i]))

    def forward(
        self,
        hist_wq: torch.Tensor,
        hist_wq_mask: torch.Tensor,
        hist_bio: torch.Tensor,
        hist_env: torch.Tensor,
        hist_act: torch.Tensor,
        fut_bio: torch.Tensor,
        fut_env: torch.Tensor,
        fut_act: torch.Tensor,
        species_id: Optional[torch.Tensor] = None,
        salinity_ppt: Optional[torch.Tensor] = None,
        p_atm_kpa: Optional[torch.Tensor] = None,
        detach_var_input: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """端到端动作条件 72h 水质推演。

        输入张量形状（B=批大小, Lh=25, Lf=88/60, N=空间节点数）：
        - hist_wq:      (B, Lh, N, 14)   核心+辅助水质
        - hist_wq_mask: (B, Lh, N, 11)   逐通道传感器有效性掩码
        - hist_bio:     (B, Lh, N, 8)    历史生物量状态
        - hist_env:     (B, Lh, N, 14)   历史气象与周期编码
        - hist_act:     (B, Lh, N, 5)    历史设备控制动作
        - fut_bio:      (B, Lf, N, 8)    未来生物量状态
        - fut_env:      (B, Lf, N, 14)   未来带不确定性天气预报
        - fut_act:      (B, Lf, N, 5)    未来候选控制动作
        - species_id:   (B,) 或 (B, N)   品种整型索引（默认 0）
        """
        B, Lh, N, _ = hist_wq.shape
        Lf = fut_act.shape[1]
        device = hist_wq.device

        if species_id is None:
            species_id = torch.zeros(B, dtype=torch.long, device=device)

        # 1. 四类语义 Token 编码与节点内跨模态融合
        h_hist, h_fut, enc_aux = self.encoder(
            hist_wq, hist_wq_mask, hist_bio, hist_env, hist_act,
            fut_bio, fut_env, fut_act, species_id,
            self.hist_t_h, self.hist_dt_h, self.fut_t_h, self.fut_dt_h,
        )

        # 2. 动态热分层物理先验状态提取（表底层最新温差 & 增氧/泵平均混合强度）
        tw_last = hist_wq[:, -1, :, 3] * TW_SCALE + TW_CENTER          # (B, N) °C
        dT_vert = (tw_last[:, self._surf_idx] - tw_last[:, self._bot_idx]).clamp_min(0.0)
        u_mix = (fut_act[..., 0] + fut_act[..., 3]).mean(dim=(1, 2))   # (B,)
        attn_bias = self.phys_bias(B, dT_vert=dT_vert, u_mix=u_mix)    # (B, H_attn, S, S)

        # 3. 物理感知时空 Transformer 推演
        x = torch.cat([
            h_hist.reshape(B, Lh * N, -1),
            h_fut.reshape(B, Lf * N, -1),
        ], dim=1)
        for blk in self.blocks:
            x = blk(x, attn_bias)
        fut_tokens = x[:, Lh * N:].reshape(B, Lf, N, -1)

        # 4. 三头 ZOH 连续时间泄漏积分（锚定 t=0 最新核心观测 [DO, TAN, pH, Tw]）
        y_last = hist_wq[:, -1, :, : self.cfg.core_dim]                # (B, N, 4)
        head_means_l, head_varcums_l, head_logvars_l = [], [], []
        for head in self.heads:
            m_h, vc_h, lv_h = head(fut_tokens, y_last, detach_var_input=detach_var_input)
            head_means_l.append(m_h)
            head_varcums_l.append(vc_h)
            head_logvars_l.append(lv_h)

        hm = torch.stack(head_means_l, dim=0)                          # (H, B, Lf, N, 4)
        hv = torch.stack(head_varcums_l, dim=0)                        # (H, B, Lf, N, 4)
        hl = torch.stack(head_logvars_l, dim=0)                        # (H, B, Lf, N, 4)

        mean_norm = hm.mean(dim=0)                                     # (B, Lf, N, 4)
        aleatoric_norm = hv.mean(dim=0)                                # (B, Lf, N, 4)
        epistemic_norm = hm.var(dim=0, unbiased=False)                 # (B, Lf, N, 4)
        sigma2_norm = epistemic_norm + aleatoric_norm

        # 5. 物理空间反归一化与硬化学平衡层
        enforce = self.cfg.use_physics_layer
        head_do, head_tan, head_ph, head_tw = denormalize_core_state(hm, enforce_bounds=enforce)
        do_mean = head_do.mean(dim=0)
        tan_mean = head_tan.mean(dim=0)
        ph_mean = head_ph.mean(dim=0)
        tw_mean = head_tw.mean(dim=0)

        # 物理空间两类不确定性（与 denormalize_core_state(enforce_bounds=enforce) 严格链式 Jacobian 一致）
        var_do_a, var_tan_a, var_ph_a, var_tw_a = core_norm_std_to_phys_var(
            mean_norm, aleatoric_norm, enforce_bounds=enforce
        )
        do_epi_var = head_do.var(dim=0, unbiased=False)
        tan_epi_var = head_tan.var(dim=0, unbiased=False)
        ph_epi_var = head_ph.var(dim=0, unbiased=False)
        tw_epi_var = head_tw.var(dim=0, unbiased=False)

        # 盐度与气压（优先取入参，否则从 hist_wq 通道 10 读取盐度）
        if salinity_ppt is None:
            sal = (hist_wq[:, -1:, :, 10] * 35.0).clamp(0.0, 45.0)     # (B, 1, N)
        else:
            sal = salinity_ppt
        if p_atm_kpa is None:
            # hist_env/fut_env 通道 1 为归一化气压：(P - 101.325) / 2.0
            p_atm = (fut_env[..., 1] * 2.0 + 101.325).clamp(90.0, 108.0)
        else:
            p_atm = p_atm_kpa

        do_sat = compute_do_sat(tw_mean, sal, p_atm)

        if self.cfg.use_physics_layer:
            nh3_mean, nh3_epi_var, nh3_alea_var, head_nh3 = propagate_nh3_ensemble_and_delta(
                head_tan, head_ph, head_tw, var_tan_a, var_ph_a, var_tw_a, sal,
                corr_tan_ph=self.nh3_res_corr[0],
                corr_tan_tw=self.nh3_res_corr[1],
                corr_ph_tw=self.nh3_res_corr[2],
            )
        else:
            # 消融 A3：黑箱独立预测 NH3
            bb = self.blackbox_nh3_head(fut_tokens)
            nh3_mean = 0.02 * torch.expm1(F.softplus(bb[..., 0]).clamp_max(4.0))
            nh3_alea_var = bb[..., 1].clamp(-12.0, 0.0).exp()
            nh3_epi_var = torch.zeros_like(nh3_alea_var)
            head_nh3 = nh3_mean.unsqueeze(0).expand(self.cfg.n_pred_heads, -1, -1, -1)

        out: Dict[str, torch.Tensor] = {
            # 归一化空间（供监督/NLL/反事实损失直接计算）
            "head_means": hm,
            "head_varcum": hv,
            "head_logvars": hl,
            "mean": mean_norm,
            "epistemic": epistemic_norm,
            "aleatoric": aleatoric_norm,
            "sigma2": sigma2_norm,
            # 物理空间预测均值
            "do_mean": do_mean,
            "tan_mean": tan_mean,
            "ph_mean": ph_mean,
            "tw_mean": tw_mean,
            "do_sat": do_sat,
            # 物理空间总标准差与认知标准差
            "do_std": (do_epi_var + var_do_a).clamp_min(1e-8).sqrt(),
            "do_epi_std": do_epi_var.clamp_min(1e-8).sqrt(),
            "tan_std": (tan_epi_var + var_tan_a).clamp_min(1e-8).sqrt(),
            "ph_std": (ph_epi_var + var_ph_a).clamp_min(1e-8).sqrt(),
            "tw_std": (tw_epi_var + var_tw_a).clamp_min(1e-8).sqrt(),
            # 非离子氨 NH3-N (mg-N/L)
            "nh3_mean": nh3_mean,
            "nh3_epi_var": nh3_epi_var,
            "nh3_alea_var": nh3_alea_var,
            "nh3_std": (nh3_epi_var + nh3_alea_var).clamp_min(1e-12).sqrt(),
            "head_nh3": head_nh3,
            # 编码器辅助信息
            "fut_act_feat": enc_aux["fut_act_feat"],
        }

        if self.proc_head is not None:
            # 按物理量纲缩放的非负过程速率 (mg/(L*h))
            out["proc_rates"] = F.softplus(self.proc_head(fut_tokens)) * self.proc_scales.view(1, 1, 1, -1)

        return out

    # ---- 模型规模与残差相关性配置 ----
    def set_nh3_residual_correlations(self, rho_tan_ph: float, rho_tan_tw: float, rho_ph_tw: float) -> None:
        """Set empirical off-diagonal residual correlations for full-covariance Delta NH3 propagation."""
        vals = torch.tensor(
            [
                max(-0.95, min(0.95, float(rho_tan_ph))),
                max(-0.95, min(0.95, float(rho_tan_tw))),
                max(-0.95, min(0.95, float(rho_ph_tw))),
            ],
            dtype=self.nh3_res_corr.dtype,
            device=self.nh3_res_corr.device,
        )
        self.nh3_res_corr.copy_(vals)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def size_mb(self) -> float:
        return self.param_count() * 4 / 1e6

    def learned_taus_hours(self) -> list[list[float]]:
        return [
            [round(float(t), 2) for t in h.log_tau.exp().detach().cpu()]
            for h in self.heads
        ]

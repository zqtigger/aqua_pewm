# -*- coding: utf-8 -*-
"""Aqua-PEWM 训练损失函数：两阶段防坍塌 + 反事实动作分叉 + 质量平衡残差 + 条件单调性。

对应《Aqua_PEWM_技术方案.md》§6：
- 阶段一：Bootstrap 三头加权 MSE（锁定均值动态与动作增益，关闭方差逃逸阀）
- 阶段二：Bootstrap 三头高斯 NLL（默认 detach 均值，精准校准随机不确定性而不冲毁均值电平）
- 反事实配对响应损失 L_resp + 绝对电平锚定损失 L_anchor（消除昼夜漂移主导）
- DO & TAN 水体质量平衡残差 L_physics（含可选过程速率监督）
- 带物理前提掩码的条件单调性正则 L_mono（未过饱和增氧、洁净水换水、滞后窗口投喂）
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from .physics_eq import compute_do_sat, inverse_normalize_core_state

# 默认 4 核心通道权重 [DO, TAN, pH, T_w]
DEFAULT_CHANNEL_WEIGHTS = (1.5, 1.2, 0.8, 0.8)


def _prepare_weights(
    target: torch.Tensor,
    channel_weights: Tuple[float, ...] = DEFAULT_CHANNEL_WEIGHTS,
    time_decay: bool = True,
) -> torch.Tensor:
    """构造 (1, Lf, 1, C) 的通道 × 时间联合权重（近端略高、全时域归一化均值=1）。"""
    _, Lf, _, C = target.shape
    cw = torch.tensor(channel_weights[:C], device=target.device, dtype=target.dtype)
    cw = cw / cw.mean()
    if time_decay:
        tw = torch.linspace(1.2, 0.8, Lf, device=target.device, dtype=target.dtype)
    else:
        tw = torch.ones(Lf, device=target.device, dtype=target.dtype)
    return tw.view(1, Lf, 1, 1) * cw.view(1, 1, 1, C)


def bootstrap_head_mse(
    out: Dict[str, torch.Tensor],
    target: torch.Tensor,
    boot_weights: torch.Tensor,
    channel_weights: Tuple[float, ...] = DEFAULT_CHANNEL_WEIGHTS,
) -> Tuple[list[torch.Tensor], torch.Tensor]:
    """阶段一：各头固定 Poisson(1) Bootstrap 子集上的加权 MSE。"""
    hm = out["head_means"]                              # (H, B, Lf, N, C)
    H = hm.shape[0]
    wt = _prepare_weights(target, channel_weights)
    losses = []
    for h in range(H):
        w = boot_weights[h].to(target.device).view(-1, 1, 1, 1)
        e2 = ((hm[h] - target) ** 2) * wt
        denom = w.sum().clamp_min(1.0) * target[0].numel()
        losses.append((e2 * w).sum() / denom)
    return losses, torch.stack(losses).sum()


def bootstrap_head_nll(
    out: Dict[str, torch.Tensor],
    target: torch.Tensor,
    boot_weights: torch.Tensor,
    detach_mean: bool = True,
    channel_weights: Tuple[float, ...] = DEFAULT_CHANNEL_WEIGHTS,
) -> Tuple[list[torch.Tensor], torch.Tensor]:
    """阶段二：各头固定 Bootstrap 子集上的累积方差高斯 NLL。

    detach_mean=True（sigma_only_phase2）：防止 1/σ² 放大的梯度冲毁阶段一锁定的均值电平。
    """
    hm = out["head_means"].detach() if detach_mean else out["head_means"]
    hv = out["head_varcum"].clamp_min(1e-8)             # (H, B, Lf, N, C)
    H = hm.shape[0]
    wt = _prepare_weights(target, channel_weights, time_decay=False)
    losses = []
    for h in range(H):
        w = boot_weights[h].to(target.device).view(-1, 1, 1, 1)
        nll = 0.5 * (hv[h].log() + ((target - hm[h]) ** 2) / hv[h]) * wt
        denom = w.sum().clamp_min(1.0) * target[0].numel()
        losses.append((nll * w).sum() / denom)
    return losses, torch.stack(losses).sum()


def diversity_loss(out: Dict[str, torch.Tensor], var_cap: float = 0.05) -> torch.Tensor:
    """带截断上界的头间输出方差多样性鼓励项，防止三头坍塌且避免分布内过度撑开。"""
    epi = out["epistemic"].mean()
    return -torch.minimum(epi, torch.tensor(var_cap, device=epi.device, dtype=epi.dtype))


def counterfactual_action_loss(
    out_plus: Dict[str, torch.Tensor],
    out_minus: Dict[str, torch.Tensor],
    y_plus: torch.Tensor,
    y_minus: torch.Tensor,
    w_anchor: float = 0.5,
    channel_weights: Tuple[float, ...] = DEFAULT_CHANNEL_WEIGHTS,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """反事实动作分叉响应差损失 L_resp 与绝对电平锚定损失 L_anchor。"""
    wt = _prepare_weights(y_plus, channel_weights, time_decay=False)
    pred_diff = out_plus["mean"] - out_minus["mean"]
    true_diff = y_plus - y_minus
    l_resp = (((pred_diff - true_diff) ** 2) * wt).mean()
    l_anchor = (
        (((out_plus["mean"] - y_plus) ** 2) * wt).mean()
        + (((out_minus["mean"] - y_minus) ** 2) * wt).mean()
    ) * 0.5
    return l_resp, w_anchor * l_anchor


def aquatic_mass_balance_residual(
    out: Dict[str, torch.Tensor],
    hist_wq: torch.Tensor,
    fut_env: torch.Tensor,
    fut_act: torch.Tensor,
    fut_dt_h: torch.Tensor,
    phys: Dict[str, torch.Tensor],
    true_proc_rates: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """水体 DO 与 TAN 质量平衡残差损失（结合物理传质/换水/图输运与过程辅助头）。

    phys 字典需包含：
    - flow_matrix: (N, N) q_{j->i} (h^-1)
    - is_aerated:  (N,)
    - is_surface:  (N,)
    - kla_aer_max: float 或 (N,) 满功率增氧传质系数 (h^-1)
    - kla_wind:    float 自然风力复氧系数 (h^-1 per m/s)
    - q_exch_max:  float 最大换水率 (h^-1)
    - do_src:      float 补水水源 DO (mg/L)
    - tan_src:     float 补水水源 TAN (mg-N/L)
    """
    device = hist_wq.device
    dt = fut_dt_h.to(device).view(1, -1, 1)             # (1, Lf, 1)

    # 起点物理状态 (t = 0) —— 严格使用精确逆归一化解码真实观测状态
    do_0, tan_0, _, tw_0 = inverse_normalize_core_state(hist_wq[:, -1:, :, :4])
    do_pred = out["do_mean"]                            # (B, Lf, N)
    tan_pred = out["tan_mean"]
    tw_pred = out["tw_mean"]

    do_prev = torch.cat([do_0, do_pred[:, :-1]], dim=1)
    tan_prev = torch.cat([tan_0, tan_pred[:, :-1]], dim=1)
    tw_prev = torch.cat([tw_0, tw_pred[:, :-1]], dim=1)

    ddo_bin = do_pred - do_prev                         # 有限体积积分形式 ΔDO (mg/L)
    dtan_bin = tan_pred - tan_prev                      # 有限体积积分形式 ΔTAN (mg-N/L)

    # 解析物理项：水气传氧 + 换水 + 图内水体输运（采用梯形中点状态降低粗粒度 3h 离散误差）
    do_mid = 0.5 * (do_prev + do_pred)
    tan_mid = 0.5 * (tan_prev + tan_pred)
    tw_mid = 0.5 * (tw_prev + tw_pred)

    sal = (hist_wq[:, -1:, :, 10] * 35.0).clamp(0.0, 45.0)
    p_atm = (fut_env[..., 1] * 2.0 + 101.325).clamp(90.0, 108.0)
    wind = (fut_env[..., 3] * 5.0 + 2.0).clamp_min(0.0)
    do_sat = compute_do_sat(tw_mid, sal, p_atm)

    is_aer = phys["is_aerated"].to(device).view(1, 1, -1)
    is_surf = phys["is_surface"].to(device).view(1, 1, -1)
    u_aer = fut_act[..., 0]
    u_exch = fut_act[..., 2]
    u_pump = fut_act[..., 3]

    # 温度修正系数 1.024^(T - 20)
    theta_t = torch.pow(1.024, (tw_mid - 20.0).clamp(-15.0, 20.0))
    kla = (
        is_surf * phys["kla_wind"] * wind
        + is_aer * phys["kla_aer_max"] * u_aer
    ) * theta_t
    j_aer = kla * (do_sat - do_mid)

    # 换水通量
    q_exch = u_exch * phys["q_exch_max"]
    j_exch_do = q_exch * (phys["do_src"] - do_mid)
    j_exch_tan = q_exch * (phys["tan_src"] - tan_mid)

    # 图内水平/垂向水体输运通量：Σ_j q_{j->i} * (X_j - X_i)
    Q = phys["flow_matrix"].to(device)                  # (N, N), Q[i, j] = q_{j->i}
    mix_scale = 0.5 + 0.5 * (u_aer + u_pump).mean(dim=-1, keepdim=True)  # (B, Lf, 1)
    q_sum = Q.sum(dim=1).view(1, 1, -1)
    j_mix_do = mix_scale * (torch.einsum("ij,blj->bli", Q, do_mid) - q_sum * do_mid)
    j_mix_tan = mix_scale * (torch.einsum("ij,blj->bli", Q, tan_mid) - q_sum * tan_mid)

    # 生物/化学过程项（由过程辅助头给出）
    if "proc_rates" in out:
        pr = out["proc_rates"]                          # (B, Lf, N, 6)
        p_photo, r_resp, r_bio = pr[..., 0], pr[..., 1], pr[..., 2]
        r_excr, r_miner, r_nit = pr[..., 3], pr[..., 4], pr[..., 5]
    else:
        zeros = torch.zeros_like(do_pred)
        p_photo = r_resp = r_bio = r_excr = r_miner = r_nit = zeros

    rhs_do_bin = (j_aer + p_photo - r_resp - r_bio + j_exch_do + j_mix_do) * dt
    rhs_tan_bin = (r_excr + r_miner - r_nit + j_exch_tan + j_mix_tan) * dt

    # 有限体积守恒残差（SmoothL1 稳健防异常步梯度爆炸；避免 1/dt^2 放大 10min 噪声 36 倍）
    res_do = F.smooth_l1_loss(ddo_bin / 2.0, rhs_do_bin / 2.0, beta=0.5)
    res_tan = F.smooth_l1_loss(dtan_bin / 0.25, rhs_tan_bin / 0.25, beta=0.5)
    loss_bal = res_do + res_tan

    # 若数字孪生预训练阶段提供真值过程速率，叠加稳健过程分解监督提升可辨识性
    if (true_proc_rates is not None) and ("proc_rates" in out):
        scales = torch.tensor([1.0, 1.0, 0.5, 0.1, 0.05, 0.1], device=device).view(1, 1, 1, 6)
        loss_proc = F.smooth_l1_loss(out["proc_rates"] / scales, true_proc_rates / scales, beta=0.5)
        return loss_bal + 0.5 * loss_proc
    return loss_bal


def conditional_monotonicity_loss(
    model,
    hist_wq: torch.Tensor,
    hist_wq_mask: torch.Tensor,
    hist_bio: torch.Tensor,
    hist_env: torch.Tensor,
    hist_act: torch.Tensor,
    fut_bio: torch.Tensor,
    fut_env: torch.Tensor,
    fut_act: torch.Tensor,
    species_id: torch.Tensor,
    fut_end_t_h: torch.Tensor,
    tan_src: float = 0.05,
    delta: float = 0.25,
) -> torch.Tensor:
    """带物理适用前提掩码的条件单调性正则 L_mono（技术方案 §6.1.4）。

    1. 增氧 -> DO：仅在未过饱和 (DO_sat - DO > 0.5 mg/L) 时约束增氧不降 DO；
    2. 换水 -> TAN：仅在池水 TAN > 进水 TAN + 0.05 时约束换水不升 TAN；
    3. 投喂 -> 滞后耗氧与产氨：仅在扰动后 [1h, 8h] 滞后窗口且摄食活跃度 > 0.3 时生效。
    """
    device = hist_wq.device
    base_args = (hist_wq, hist_wq_mask, hist_bio, hist_env, hist_act, fut_bio, fut_env)

    # 1. 增氧扰动（覆盖前 6h 敏感期）
    a_aer_p, a_aer_m = fut_act.clone(), fut_act.clone()
    a_aer_p[..., 0] = (a_aer_p[..., 0] + delta).clamp(0.0, 1.0)
    a_aer_m[..., 0] = (a_aer_m[..., 0] - delta).clamp(0.0, 1.0)
    out_ap = model(*base_args, a_aer_p, species_id=species_id)
    out_am = model(*base_args, a_aer_m, species_id=species_id)
    # 适用前提：未过饱和水体
    m_aer = ((out_am["do_sat"] - out_am["do_mean"]).detach() > 0.5).float()
    viol_aer = (m_aer * F.relu(out_am["do_mean"] - out_ap["do_mean"])).sum() / m_aer.sum().clamp_min(1.0)

    # 2. 换水扰动
    a_ex_p, a_ex_m = fut_act.clone(), fut_act.clone()
    a_ex_p[..., 2] = (a_ex_p[..., 2] + delta).clamp(0.0, 1.0)
    a_ex_m[..., 2] = (a_ex_m[..., 2] - delta).clamp(0.0, 1.0)
    out_ep = model(*base_args, a_ex_p, species_id=species_id)
    out_em = model(*base_args, a_ex_m, species_id=species_id)
    m_ex = (out_em["tan_mean"].detach() > (tan_src + 0.05)).float()
    viol_ex = (m_ex * F.relu(out_ep["tan_mean"] - out_em["tan_mean"])).sum() / m_ex.sum().clamp_min(1.0)

    # 3. 投喂扰动（仅在前 2h 施加脉冲投喂，检查 1h~8h 滞后窗口）
    t_h = fut_end_t_h.to(device)
    pulse_mask = (t_h <= 2.0).float().view(1, -1, 1)
    lag_mask = ((t_h >= 1.0) & (t_h <= 8.0)).float().view(1, -1, 1)
    active_bio = (fut_bio[..., 4] > 0.3).float() * (fut_bio[..., 7] > 0.5).float()
    m_feed = lag_mask * active_bio

    a_fd_p, a_fd_m = fut_act.clone(), fut_act.clone()
    a_fd_p[..., 1] = (a_fd_p[..., 1] + delta * pulse_mask).clamp(0.0, 1.0)
    a_fd_m[..., 1] = (a_fd_m[..., 1] - delta * pulse_mask).clamp(0.0, 1.0)
    out_fp = model(*base_args, a_fd_p, species_id=species_id)
    out_fm = model(*base_args, a_fd_m, species_id=species_id)
    viol_fd_do = (m_feed * F.relu(out_fp["do_mean"] - out_fm["do_mean"])).sum() / m_feed.sum().clamp_min(1.0)
    viol_fd_tan = (m_feed * F.relu(out_fm["tan_mean"] - out_fp["tan_mean"])).sum() / m_feed.sum().clamp_min(1.0)

    return viol_aer + viol_ex + viol_fd_do + viol_fd_tan

# -*- coding: utf-8 -*-
"""水产养殖核心物理化学方程与可微变换模块。

严格保证计量基准一致：
- DO, DO_sat: mg/L
- TAN, NH3-N: 统一按氮元素质量浓度 mg-N/L 计量（换算为 NH3 分子质量需 * 17.031 / 14.007）
- T_w: 摄氏度 (°C), T_K = T_w + 273.15
- Salinity S: ppt (g/kg), 大气压 P_atm: kPa
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

# ---- 核心四变量归一化常数（与技术方案 §3.1 严格一致）----
DO_CENTER, DO_SCALE = 6.0, 4.0
TAN_LOG_SCALE = 0.5
PH_CENTER, PH_SCALE = 7.8, 1.0
TW_CENTER, TW_SCALE = 25.0, 10.0

NH3_N_TO_MOL = 17.031 / 14.007        # mg-N/L -> mg NH3/L 换算系数


def normalize_core_state(do: torch.Tensor, tan: torch.Tensor,
                         ph: torch.Tensor, tw: torch.Tensor) -> torch.Tensor:
    """将物理量 [DO, TAN, pH, T_w] 编码为归一化张量 (..., 4)。"""
    do_n = (do - DO_CENTER) / DO_SCALE
    tan_n = torch.log1p(tan.clamp_min(0.0) / TAN_LOG_SCALE)
    ph_n = (ph - PH_CENTER) / PH_SCALE
    tw_n = (tw - TW_CENTER) / TW_SCALE
    return torch.stack([do_n, tan_n, ph_n, tw_n], dim=-1)


def inverse_normalize_core_state(core_norm: torch.Tensor) -> Tuple[torch.Tensor, ...]:
    """Exact analytic inverse of `normalize_core_state` for decoding ground-truth labels
    and observed physical states (DO, TAN, pH, T_w) WITHOUT any softplus/sigmoid distortion.

    Strictly use this function (never `denormalize_core_state(..., enforce_bounds=True)`)
    whenever decoding ground-truth targets `y_true`, history observations, or persistence/
    climatology reference labels.
    """
    do = core_norm[..., 0] * DO_SCALE + DO_CENTER
    tan = TAN_LOG_SCALE * torch.expm1(core_norm[..., 1])
    ph = core_norm[..., 2] * PH_SCALE + PH_CENTER
    tw = core_norm[..., 3] * TW_SCALE + TW_CENTER
    return do, tan, ph, tw


def denormalize_core_state(core_norm: torch.Tensor,
                           enforce_bounds: bool = True) -> Tuple[torch.Tensor, ...]:
    """Map normalized model PREDICTIONS (..., 4) into physical units (DO, TAN, pH, T_w).

    When enforce_bounds=True, applies smooth differentiable physical domain bounds
    (softplus non-negativity for DO/TAN, sigmoid pH range (4, 11), and Tw clamp [0, 45]).
    Do NOT call this with enforce_bounds=True on ground-truth labels; use
    `inverse_normalize_core_state` instead.
    """
    do_raw = core_norm[..., 0] * DO_SCALE + DO_CENTER
    tan_log_raw = core_norm[..., 1]
    ph_raw = core_norm[..., 2] * PH_SCALE + PH_CENTER
    tw = core_norm[..., 3] * TW_SCALE + TW_CENTER

    if enforce_bounds:
        do = F.softplus(do_raw, beta=5.0)
        # 限制 log 指数避免训练初期溢出：TAN <= 50 mg-N/L（极端养殖上限）
        tan_log_safe = F.softplus(tan_log_raw, beta=5.0).clamp_max(math.log1p(50.0 / TAN_LOG_SCALE))
        tan = TAN_LOG_SCALE * torch.expm1(tan_log_safe)
        ph = 4.0 + 7.0 * torch.sigmoid((ph_raw - 7.5) / 1.5)
        tw = tw.clamp(0.0, 45.0)
    else:
        do = do_raw
        tan = TAN_LOG_SCALE * torch.expm1(tan_log_raw.clamp(-0.99, 5.0))
        ph = ph_raw
    return do, tan, ph, tw


def core_norm_std_to_phys_var(
    core_mean_norm: torch.Tensor,
    core_var_norm: torch.Tensor,
    enforce_bounds: bool = True,
) -> Tuple[torch.Tensor, ...]:
    """Exact first-order Delta-method mapping of normalized variance (..., 4) to physical
    variance (DO, TAN, pH, T_w) using the full analytic chain-rule Jacobian of
    `denormalize_core_state(..., enforce_bounds=enforce_bounds)`."""
    do_raw = core_mean_norm[..., 0] * DO_SCALE + DO_CENTER
    tan_u_raw = core_mean_norm[..., 1]
    ph_raw = core_mean_norm[..., 2] * PH_SCALE + PH_CENTER
    tw_raw = core_mean_norm[..., 3] * TW_SCALE + TW_CENTER

    if enforce_bounds:
        # DO = softplus(do_raw, beta=5.0) => dDO/du0 = DO_SCALE * sigmoid(5.0 * do_raw)
        d_do = DO_SCALE * torch.sigmoid(5.0 * do_raw)

        # TAN = 0.5 * expm1(clamp_max(softplus(u1, beta=5.0), u_max))
        u_max = math.log1p(50.0 / TAN_LOG_SCALE)
        sp_tan = F.softplus(tan_u_raw, beta=5.0)
        tan_log_safe = sp_tan.clamp_max(u_max)
        in_tan = (sp_tan < u_max).to(core_mean_norm.dtype)
        d_tan = TAN_LOG_SCALE * torch.exp(tan_log_safe) * torch.sigmoid(5.0 * tan_u_raw) * in_tan

        # pH = 4.0 + 7.0 * sigmoid((ph_raw - 7.5) / 1.5)
        s_ph = torch.sigmoid((ph_raw - 7.5) / 1.5)
        d_ph = PH_SCALE * (7.0 / 1.5) * s_ph * (1.0 - s_ph)

        # Tw = clamp(tw_raw, 0.0, 45.0)
        in_tw = ((tw_raw > 0.0) & (tw_raw < 45.0)).to(core_mean_norm.dtype)
        d_tw = TW_SCALE * in_tw
    else:
        d_do = torch.full_like(do_raw, DO_SCALE)
        in_tan = ((tan_u_raw > -0.99) & (tan_u_raw < 5.0)).to(core_mean_norm.dtype)
        d_tan = TAN_LOG_SCALE * torch.exp(tan_u_raw.clamp(-0.99, 5.0)) * in_tan
        d_ph = torch.full_like(ph_raw, PH_SCALE)
        d_tw = torch.full_like(tw_raw, TW_SCALE)

    var_do = core_var_norm[..., 0] * (d_do ** 2)
    var_tan = core_var_norm[..., 1] * (d_tan ** 2)
    var_ph = core_var_norm[..., 2] * (d_ph ** 2)
    var_tw = core_var_norm[..., 3] * (d_tw ** 2)
    return var_do, var_tan, var_ph, var_tw


def compute_do_sat(t_w: torch.Tensor,
                   salinity: torch.Tensor | float = 0.0,
                   p_atm_kpa: torch.Tensor | float = 101.325) -> torch.Tensor:
    """Benson & Krause (1984) 精确可微溶解氧饱和浓度 DO_sat (mg/L)。"""
    tk = (t_w.clamp(0.0, 45.0) + 273.15)
    inv_tk = 1.0 / tk
    ln_do0 = (
        -139.34411
        + 1.575701e5 * inv_tk
        - 6.642308e7 * (inv_tk ** 2)
        + 1.243800e10 * (inv_tk ** 3)
        - 8.621949e11 * (inv_tk ** 4)
    )
    sal = torch.as_tensor(salinity, dtype=t_w.dtype, device=t_w.device).clamp_min(0.0)
    sal_corr = sal * (0.017674 - 10.754 * inv_tk + 2140.7 * (inv_tk ** 2))
    p_ratio = torch.as_tensor(p_atm_kpa, dtype=t_w.dtype, device=t_w.device) / 101.325
    return torch.exp(ln_do0 - sal_corr) * p_ratio


def compute_pka_ammonia(t_w: torch.Tensor,
                        salinity: torch.Tensor | float = 0.0) -> torch.Tensor:
    """Emerson et al. (1975) freshwater pKa with US EPA (1989) Eq. 5 ionic strength
    and Spotte & Adams (1983) temperature-dependent ionic-strength correction."""
    tc = t_w.clamp(0.0, 45.0)
    tk = tc + 273.15
    sal = torch.as_tensor(salinity, dtype=t_w.dtype, device=t_w.device).clamp(0.0, 45.0)
    ionic_strength = (19.9273 * sal) / (1000.0 - 1.005109 * sal)
    return 0.09018 + 2729.92 / tk + (0.1552 - 0.0003142 * tc) * ionic_strength


def compute_nh3_fraction(t_w: torch.Tensor,
                         ph: torch.Tensor,
                         salinity: torch.Tensor | float = 0.0) -> torch.Tensor:
    """非离子氨占比 f_NH3 = 1 / (1 + 10^(pKa - pH)) ∈ (0, 1)。"""
    pka = compute_pka_ammonia(t_w, salinity)
    # 使用 sigmoid 避免 10^x 数值溢出：1 / (1 + exp(ln(10)*(pKa - pH)))
    return torch.sigmoid(math.log(10.0) * (ph - pka))


def compute_nh3_from_tan(tan: torch.Tensor,
                         t_w: torch.Tensor,
                         ph: torch.Tensor,
                         salinity: torch.Tensor | float = 0.0) -> torch.Tensor:
    """根据化学平衡精确计算非离子氨 NH3-N (mg-N/L)。"""
    return tan.clamp_min(0.0) * compute_nh3_fraction(t_w, ph, salinity)


def propagate_nh3_ensemble_and_delta(
    head_tan: torch.Tensor,
    head_ph: torch.Tensor,
    head_tw: torch.Tensor,
    var_tan_alea: torch.Tensor,
    var_ph_alea: torch.Tensor,
    var_tw_alea: torch.Tensor,
    salinity: torch.Tensor | float = 0.0,
    corr_tan_ph: float | torch.Tensor = 0.0,
    corr_tan_tw: float | torch.Tensor = 0.0,
    corr_ph_tw: float | torch.Tensor = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute chemically consistent NH3-N mean and epistemic/aleatoric variance.

    Uses ensemble propagation for epistemic variance and full-covariance
    first-order Delta propagation (J^T Sigma_alea J) for aleatoric variance:
        sigma^2_alea(NH3) = sum_i J_i^2 v_i + 2 sum_{i<j} rho_{ij} J_i J_j sqrt(v_i v_j)
    where J = [dNH3/dTAN, dNH3/dpH, dNH3/dTw].

    Args:
        head_*: (H, B, Lf, N) ensemble member physical predictions
        var_*_alea: (B, Lf, N) physical-space marginal aleatoric variances
        salinity: salinity in ppt
        corr_tan_ph, corr_tan_tw, corr_ph_tw: off-diagonal residual correlations in [-0.99, 0.99]
    Returns:
        (nh3_mean, nh3_epi_var, nh3_alea_var, head_nh3)
    """
    head_nh3 = compute_nh3_from_tan(head_tan, head_tw, head_ph, salinity)
    nh3_mean = head_nh3.mean(dim=0)
    nh3_epi_var = head_nh3.var(dim=0, unbiased=False)

    # Full-covariance first-order Delta propagation:
    # NH3 = TAN * f, with f = 1 / (1 + 10^(pKa - pH))
    # pKa = 0.09018 + 2729.92 / T_K + (0.1552 - 0.0003142 * T_c) * I_s
    # -dpKa/dTw = 2729.92 / T_K^2 + 0.0003142 * I_s
    tan_m = head_tan.mean(dim=0).clamp_min(0.0)
    ph_m = head_ph.mean(dim=0)
    tw_m = head_tw.mean(dim=0)
    f = compute_nh3_fraction(tw_m, ph_m, salinity)
    df_factor = math.log(10.0) * f * (1.0 - f)
    tk = tw_m.clamp(0.0, 45.0) + 273.15
    sal = torch.as_tensor(salinity, dtype=tw_m.dtype, device=tw_m.device).clamp(0.0, 45.0)
    ionic_strength = (19.9273 * sal) / (1000.0 - 1.005109 * sal)

    d_tan = f
    d_ph = tan_m * df_factor
    d_tw = tan_m * df_factor * (2729.92 / (tk ** 2) + 0.0003142 * ionic_strength)

    s_tan = var_tan_alea.clamp_min(1e-12).sqrt()
    s_ph = var_ph_alea.clamp_min(1e-12).sqrt()
    s_tw = var_tw_alea.clamp_min(1e-12).sqrt()

    diag_var = (
        (d_tan ** 2) * var_tan_alea
        + (d_ph ** 2) * var_ph_alea
        + (d_tw ** 2) * var_tw_alea
    )
    cov_terms = (
        2.0 * corr_tan_ph * (d_tan * s_tan) * (d_ph * s_ph)
        + 2.0 * corr_tan_tw * (d_tan * s_tan) * (d_tw * s_tw)
        + 2.0 * corr_ph_tw * (d_ph * s_ph) * (d_tw * s_tw)
    )
    nh3_alea_var = (diag_var + cov_terms).clamp_min(1e-12)
    return nh3_mean, nh3_epi_var, nh3_alea_var, head_nh3


def compute_action_features(
    act_raw: torch.Tensor,
    bin_dt_h: torch.Tensor,
    init_feed_traces: Optional[torch.Tensor] = None,
    feed_taus_h: Tuple[float, float, float] = (2.0, 6.0, 18.0),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """将 5 维原始动作扩展为 10 维物理动态动作特征（兼容非均匀多尺度时间步）。

    act_raw:  (B, L, N, 5) -> [u_aer, u_feed, u_exch, u_pump, u_drain]
    bin_dt_h: (L,) 每个时间片的物理时长（小时）
    init_feed_traces: 可选 (B, N, 3)，由历史窗口末端承接至未来窗口初值。

    返回:
    - act_feat: (B, L, N, 10)
    - last_feed_traces: (B, N, 3) 本序列末端的 3 尺度投喂滞后记忆
    """
    B, L, N, _ = act_raw.shape
    dt = bin_dt_h.to(device=act_raw.device, dtype=act_raw.dtype)

    u_aer = act_raw[..., 0]
    u_feed = act_raw[..., 1]
    u_exch = act_raw[..., 2]

    # 1. 累计增氧与累计换水（按真实时长积分）
    dt_view = dt.view(1, L, 1)
    u_aer_cum = (u_aer * dt_view).cumsum(dim=1) / 6.0
    u_exch_cum = (u_exch * dt_view).cumsum(dim=1)

    # 2. 三尺度精确一阶指数滤波投喂滞后迹（2h SDA / 6h TAN 排泄 / 18h 矿化）
    if init_feed_traces is None:
        state = torch.zeros(B, N, len(feed_taus_h), device=act_raw.device, dtype=act_raw.dtype)
    else:
        state = init_feed_traces.to(device=act_raw.device, dtype=act_raw.dtype)

    taus = torch.tensor(feed_taus_h, device=act_raw.device, dtype=act_raw.dtype).view(1, 1, -1)
    traces = []
    for l in range(L):
        decay = torch.exp(-dt[l] / taus)                 # (1, 1, 3)
        state = decay * state + (1.0 - decay) * u_feed[:, l, :, None]
        traces.append(state)
    feed_traces = torch.stack(traces, dim=1)             # (B, L, N, 3)

    act_feat = torch.cat([
        act_raw,
        u_aer_cum.unsqueeze(-1),
        u_exch_cum.unsqueeze(-1),
        feed_traces,
    ], dim=-1)
    return act_feat, state

# -*- coding: utf-8 -*-
"""Comprehensive statistical, probabilistic, and OOD evaluation metrics for Aqua-PEWM v3.

Implements:
1. Time-duration-weighted 72 h RMSE alongside bin-averaged RMSE;
2. Strictly proper scoring rules: Gaussian NLL, closed-form Gaussian CRPS,
   95% Winkler/Interval Score (IS95), horizon-stratified coverage, and calibration curves (ECE);
3. Empirical residual correlation estimation & full-covariance Delta-method NH3 audit;
4. Multi-scenario OOD detection AUROC & AUPRC (fixing single-head N/A epistemic ratio);
5. Moving-Block Bootstrap paired tests, episode-level CIs, and Holm-Bonferroni correction;
6. Simulation Persistence & Diurnal-Climatology reference baselines.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .physics_eq import (
    compute_nh3_from_tan,
    core_norm_std_to_phys_var,
    denormalize_core_state,
    inverse_normalize_core_state,
    propagate_nh3_ensemble_and_delta,
)
from .temporal_align import MultiScaleAggregator

SQRT_2 = math.sqrt(2.0)
SQRT_2PI = math.sqrt(2.0 * math.pi)
INV_SQRT_PI = 1.0 / math.sqrt(math.pi)
Z_95 = 1.959963984540054


def _norm_cdf(z: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(z / SQRT_2))


def _norm_pdf(z: torch.Tensor) -> torch.Tensor:
    return torch.exp(-0.5 * z * z) / SQRT_2PI


def gaussian_nll(mean: torch.Tensor, std: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Elementwise Gaussian negative log-likelihood."""
    s = std.clamp_min(1e-6)
    return 0.5 * (math.log(2.0 * math.pi) + 2.0 * torch.log(s) + ((target - mean) / s) ** 2)


def gaussian_crps(mean: torch.Tensor, std: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Closed-form Gaussian Continuous Ranked Probability Score (Gneiting & Raftery, 2007)."""
    s = std.clamp_min(1e-6)
    z = (target - mean) / s
    return s * (z * (2.0 * _norm_cdf(z) - 1.0) + 2.0 * _norm_pdf(z) - INV_SQRT_PI)


def interval_score(
    mean: torch.Tensor, std: torch.Tensor, target: torch.Tensor, alpha: float = 0.05
) -> torch.Tensor:
    """Winkler / Interval Score at nominal coverage (1 - alpha), default 95% (z=1.96)."""
    s = std.clamp_min(1e-6)
    z = Z_95 if abs(alpha - 0.05) < 1e-6 else float(math.sqrt(2.0) * torch.erfinv(torch.tensor(1.0 - alpha)).item())
    lo = mean - z * s
    hi = mean + z * s
    return (hi - lo) + (2.0 / alpha) * torch.relu(lo - target) + (2.0 / alpha) * torch.relu(target - hi)


def calibration_curve_stats(
    mean: torch.Tensor,
    std: torch.Tensor,
    target: torch.Tensor,
    levels: Sequence[float] = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95),
) -> Dict[str, object]:
    """Compute central predictive interval empirical coverage across nominal levels & ECE."""
    s = std.clamp_min(1e-6)
    abs_z = ((target - mean) / s).abs()
    nom_list: List[float] = []
    emp_list: List[float] = []
    for p in levels:
        z_p = float(math.sqrt(2.0) * torch.erfinv(torch.tensor(float(p))).item())
        emp = float((abs_z <= z_p).float().mean().item())
        nom_list.append(float(p))
        emp_list.append(emp)
    ece = float(np.mean([abs(e - n) for n, e in zip(nom_list, emp_list)]))
    return {"nominal": nom_list, "empirical": emp_list, "ece": ece}


def compute_auroc_auprc(scores_id: np.ndarray, scores_ood: np.ndarray) -> Tuple[float, float]:
    """Exact rank-based AUROC and average-precision AUPRC (1 = OOD, 0 = ID)."""
    s_id = np.asarray(scores_id, dtype=np.float64).ravel()
    s_ood = np.asarray(scores_ood, dtype=np.float64).ravel()
    if len(s_id) == 0 or len(s_ood) == 0:
        return float("nan"), float("nan")
    scores = np.concatenate([s_id, s_ood])
    labels = np.concatenate([np.zeros(len(s_id), dtype=np.int32), np.ones(len(s_ood), dtype=np.int32)])
    if float(np.std(scores)) < 1e-12:
        return 0.5, float(labels.mean())

    # Tie-aware Mann-Whitney U for AUROC
    order = np.argsort(scores, kind="mergesort")
    s_sorted = scores[order]
    l_sorted = labels[order]
    n = len(scores)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    n_pos = int(labels.sum())
    n_neg = n - n_pos
    sum_pos_ranks = float(ranks[l_sorted == 1].sum())
    auroc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)

    # Descending order for AUPRC (average precision)
    desc = np.argsort(-scores, kind="mergesort")
    l_desc = labels[desc]
    tp = np.cumsum(l_desc)
    prec = tp / np.arange(1, n + 1, dtype=np.float64)
    auprc = float((prec * l_desc).sum() / max(n_pos, 1))
    return float(auroc), float(auprc)


def duration_weighted_rmse(pred: torch.Tensor, target: torch.Tensor, dt_h: torch.Tensor) -> float:
    """Time-duration-weighted RMSE across non-uniform horizon bins: sqrt(sum(dt * e^2) / sum(dt))."""
    w = dt_h.to(device=pred.device, dtype=pred.dtype).view(1, -1, 1)
    se = (pred - target) ** 2
    # Mean over batch and nodes, weighted mean over horizon bins
    se_l = se.mean(dim=(0, 2))                                    # (Lf,)
    w_1d = w.view(-1)
    return float(((se_l * w_1d).sum() / w_1d.sum().clamp_min(1e-8)).sqrt().item())


def compute_proper_scoring_bundle(
    out: Dict[str, torch.Tensor],
    y_true: torch.Tensor,
    agg: MultiScaleAggregator,
    device: torch.device,
) -> Dict[str, object]:
    """Compute duration-weighted RMSE, NLL, CRPS, IS95, horizon coverage, and calibration curve."""
    t_h = agg.fut_end_t_h.to(device)
    dt_h = agg.fut_dt_h.to(device)
    do_t, tan_t, ph_t, tw_t = inverse_normalize_core_state(y_true)

    # Duration-weighted 72h RMSE
    dw_do = duration_weighted_rmse(out["do_mean"], do_t, dt_h)
    dw_tan = duration_weighted_rmse(out["tan_mean"], tan_t, dt_h)
    dw_ph = duration_weighted_rmse(out["ph_mean"], ph_t, dt_h)
    dw_tw = duration_weighted_rmse(out["tw_mean"], tw_t, dt_h)

    # Physical DO strictly proper scoring rules
    do_m = out["do_mean"]
    do_s = out["do_std"].clamp_min(1e-4)
    do_nll = float(gaussian_nll(do_m, do_s, do_t).mean().item())
    do_crps = float(gaussian_crps(do_m, do_s, do_t).mean().item())
    do_is95 = float(interval_score(do_m, do_s, do_t, alpha=0.05).mean().item())

    # Normalized 4-var strictly proper scoring rules
    norm_m = out["mean"]
    norm_s = out["sigma2"].clamp_min(1e-8).sqrt()
    norm_nll = float(gaussian_nll(norm_m, norm_s, y_true).mean().item())
    norm_crps = float(gaussian_crps(norm_m, norm_s, y_true).mean().item())
    norm_is95 = float(interval_score(norm_m, norm_s, y_true, alpha=0.05).mean().item())

    # Horizon-stratified coverage (both ±1.96σ nominal 95% and ±2σ nominal 95.4%) & MPIW
    m6 = t_h <= 6.0
    m24 = (t_h > 6.0) & (t_h <= 24.0)
    m72 = t_h > 24.0

    def _cov_slice(mask, z_thr=Z_95):
        c_do = float(((do_m[:, mask] - do_t[:, mask]).abs() <= z_thr * do_s[:, mask]).float().mean().item()) * 100.0
        c_4v = float(((norm_m[:, mask] - y_true[:, mask]).abs() <= z_thr * norm_s[:, mask]).float().mean().item()) * 100.0
        w_do = float((2.0 * z_thr * do_s[:, mask]).mean().item())
        return c_do, c_4v, w_do

    do_cov95_6, cov95_6, do_mpiw95_6 = _cov_slice(m6)
    do_cov95_24, cov95_24, do_mpiw95_24 = _cov_slice(m24)
    do_cov95_72, cov95_72, do_mpiw95_72 = _cov_slice(m72)
    do_cov95_all = float(((do_m - do_t).abs() <= Z_95 * do_s).float().mean().item()) * 100.0
    cov95_all = float(((norm_m - y_true).abs() <= Z_95 * norm_s).float().mean().item()) * 100.0
    do_mpiw95_all = float((2.0 * Z_95 * do_s).mean().item())

    cal_do = calibration_curve_stats(do_m, do_s, do_t)
    cal_4v = calibration_curve_stats(norm_m, norm_s, y_true)

    return {
        "rmse_do_72h_dw": dw_do,
        "rmse_tan_72h_dw": dw_tan,
        "rmse_ph_72h_dw": dw_ph,
        "rmse_tw_72h_dw": dw_tw,
        "do_nll": do_nll,
        "do_crps": do_crps,
        "do_is95": do_is95,
        "norm_nll": norm_nll,
        "norm_crps": norm_crps,
        "norm_is95": norm_is95,
        "do_cov95_0_6h": do_cov95_6,
        "do_cov95_6_24h": do_cov95_24,
        "do_cov95_24_72h": do_cov95_72,
        "do_cov95_all": do_cov95_all,
        "cov95_0_6h": cov95_6,
        "cov95_6_24h": cov95_24,
        "cov95_24_72h": cov95_72,
        "cov95_all": cov95_all,
        "do_mpiw95_0_6h": do_mpiw95_6,
        "do_mpiw95_6_24h": do_mpiw95_24,
        "do_mpiw95_24_72h": do_mpiw95_72,
        "do_mpiw95_all": do_mpiw95_all,
        "do_ece": cal_do["ece"],
        "norm_ece": cal_4v["ece"],
        "cal_curve_do": cal_do,
        "cal_curve_4v": cal_4v,
    }


@torch.no_grad()
def audit_nh3_full_covariance_delta(
    model: torch.nn.Module,
    val_cal: Dict[str, torch.Tensor],
    te: Dict[str, torch.Tensor],
    agg: MultiScaleAggregator,
    device: torch.device,
) -> Dict[str, float]:
    """Estimate empirical (TAN, pH, Tw) residual correlations and split-conformal 97.5% upper-tail
    calibration strictly on a held-out chronological validation split `val_cal`, then evaluate on `te`:
      1. Diagonal Delta (rho=0, default in SafeAquaMPPI), uncalibrated (kappa=1.96) & val-calibrated;
      2. Global full-covariance Delta, uncalibrated (kappa=1.96) & val-calibrated;
      3. Horizon-stratified (0-6h / 6-24h / 24-72h) full-covariance Delta;
      4. Legacy-vs-exact Jacobian sensitivity on DO CRPS / IS95 and NH3 std / UCB exceedance.
    """
    model.eval()
    t_h = agg.fut_end_t_h.to(device)
    horiz_masks = [
        ("0_6h", t_h <= 6.0),
        ("6_24h", (t_h > 6.0) & (t_h <= 24.0)),
        ("24_72h", t_h > 24.0),
    ]

    # 1. Held-out validation/calibration predictions
    sp_v = torch.zeros(val_cal["hwq"].shape[0], dtype=torch.long, device=device)
    out_v = model(
        val_cal["hwq"], val_cal["hmk"], val_cal["hbio"], val_cal["henv"], val_cal["hact"],
        val_cal["fbio"], val_cal["fenv"], val_cal["fact"], species_id=sp_v,
    )
    _, tan_vt, ph_vt, tw_vt = inverse_normalize_core_state(val_cal["y"])
    sal_v = (val_cal["hwq"][:, -1:, :, 10] * 35.0).clamp(0.0, 45.0)
    nh3_vt = compute_nh3_from_tan(tan_vt, tw_vt, ph_vt, sal_v)

    def _corr_triple(et, ep, ew):
        R = np.corrcoef(np.vstack([et, ep, ew]))
        return (
            float(np.clip(np.nan_to_num(R[0, 1], nan=0.0), -0.95, 0.95)),
            float(np.clip(np.nan_to_num(R[0, 2], nan=0.0), -0.95, 0.95)),
            float(np.clip(np.nan_to_num(R[1, 2], nan=0.0), -0.95, 0.95)),
        )

    e_tan_v = (out_v["tan_mean"] - tan_vt).detach().cpu().numpy()
    e_ph_v = (out_v["ph_mean"] - ph_vt).detach().cpu().numpy()
    e_tw_v = (out_v["tw_mean"] - tw_vt).detach().cpu().numpy()
    rho_tp, rho_tt, rho_pt = _corr_triple(e_tan_v.ravel(), e_ph_v.ravel(), e_tw_v.ravel())

    # Horizon-stratified correlations on val_cal
    h_corrs = {}
    for hname, hmask in horiz_masks:
        hm_np = hmask.detach().cpu().numpy()
        h_corrs[hname] = _corr_triple(
            e_tan_v[:, hm_np].ravel(), e_ph_v[:, hm_np].ravel(), e_tw_v[:, hm_np].ravel()
        )

    # Compute validation standardized upper residuals for split-conformal 97.5% quantile calibration
    _, hv_tan, hv_ph, hv_tw = denormalize_core_state(out_v["head_means"], enforce_bounds=True)
    _, vv_tan, vv_ph, vv_tw = core_norm_std_to_phys_var(out_v["mean"], out_v["aleatoric"], enforce_bounds=True)
    mv_d, ev_d, av_d, _ = propagate_nh3_ensemble_and_delta(hv_tan, hv_ph, hv_tw, vv_tan, vv_ph, vv_tw, sal_v, 0.0, 0.0, 0.0)
    mv_f, ev_f, av_f, _ = propagate_nh3_ensemble_and_delta(hv_tan, hv_ph, hv_tw, vv_tan, vv_ph, vv_tw, sal_v, rho_tp, rho_tt, rho_pt)
    sv_diag = (ev_d + av_d).clamp_min(1e-12).sqrt()
    sv_full = (ev_f + av_f).clamp_min(1e-12).sqrt()

    z_val_diag = ((nh3_vt - mv_d) / sv_diag).detach().cpu().numpy().ravel()
    z_val_full = ((nh3_vt - mv_f) / sv_full).detach().cpu().numpy().ravel()
    # Finite-sample split-conformal 97.5% quantile (target 2.5% upper exceedance)
    n_v = len(z_val_diag)
    q_lvl = min(1.0, math.ceil(0.975 * (n_v + 1)) / max(n_v, 1))
    q_diag_cal = float(np.quantile(z_val_diag, q_lvl))
    q_full_cal = float(np.quantile(z_val_full, q_lvl))

    # 2. Evaluate on held-out test set `te`
    sp_te = torch.zeros(te["hwq"].shape[0], dtype=torch.long, device=device)
    out_te = model(
        te["hwq"], te["hmk"], te["hbio"], te["henv"], te["hact"],
        te["fbio"], te["fenv"], te["fact"], species_id=sp_te,
    )
    do_te_t, tan_te_t, ph_te_t, tw_te_t = inverse_normalize_core_state(te["y"])
    sal = (te["hwq"][:, -1:, :, 10] * 35.0).clamp(0.0, 45.0)
    nh3_true = compute_nh3_from_tan(tan_te_t, tw_te_t, ph_te_t, sal)

    h_do, h_tan, h_ph, h_tw = denormalize_core_state(out_te["head_means"], enforce_bounds=True)
    v_do_ex, v_tan, v_ph, v_tw = core_norm_std_to_phys_var(out_te["mean"], out_te["aleatoric"], enforce_bounds=True)

    # Exact Jacobian: Diagonal vs Global Full-Cov vs Horizon-Stratified Full-Cov
    m_d, epi_d, alea_d, _ = propagate_nh3_ensemble_and_delta(h_tan, h_ph, h_tw, v_tan, v_ph, v_tw, sal, 0.0, 0.0, 0.0)
    m_f, epi_f, alea_f, _ = propagate_nh3_ensemble_and_delta(h_tan, h_ph, h_tw, v_tan, v_ph, v_tw, sal, rho_tp, rho_tt, rho_pt)

    alea_h = torch.zeros_like(alea_f)
    for hname, hmask in horiz_masks:
        r1, r2, r3 = h_corrs[hname]
        _, _, ah_slice, _ = propagate_nh3_ensemble_and_delta(
            h_tan[:, :, hmask], h_ph[:, :, hmask], h_tw[:, :, hmask],
            v_tan[:, hmask], v_ph[:, hmask], v_tw[:, hmask], sal, r1, r2, r3,
        )
        alea_h[:, hmask] = ah_slice

    std_diag = (epi_d + alea_d).clamp_min(1e-12).sqrt()
    std_full = (epi_f + alea_f).clamp_min(1e-12).sqrt()
    std_hstrat = (epi_f + alea_h).clamp_min(1e-12).sqrt()

    # Legacy (pre-v4 approximate Jacobian) sensitivity check on exact same checkpoint
    tan_u_leg = torch.nn.functional.softplus(out_te["mean"][..., 1], beta=5.0).clamp_max(4.6)
    v_do_leg = out_te["aleatoric"][..., 0] * 16.0
    v_tan_leg = out_te["aleatoric"][..., 1] * ((0.5 * torch.exp(tan_u_leg)) ** 2)
    v_ph_leg = out_te["aleatoric"][..., 2] * 1.0
    v_tw_leg = out_te["aleatoric"][..., 3] * 100.0
    _, _, alea_leg_d, _ = propagate_nh3_ensemble_and_delta(h_tan, h_ph, h_tw, v_tan_leg, v_ph_leg, v_tw_leg, sal, 0.0, 0.0, 0.0)
    std_leg_diag = (epi_d + alea_leg_d).clamp_min(1e-12).sqrt()
    do_epi = h_do.var(dim=0, unbiased=False)
    do_std_ex = (do_epi + v_do_ex).clamp_min(1e-8).sqrt()
    do_std_leg = (do_epi + v_do_leg).clamp_min(1e-8).sqrt()

    return {
        "val_n_windows": float(val_cal["hwq"].shape[0]),
        "rho_tan_ph": rho_tp,
        "rho_tan_tw": rho_tt,
        "rho_ph_tw": rho_pt,
        "rho_tan_ph_0_6h": h_corrs["0_6h"][0],
        "rho_tan_ph_6_24h": h_corrs["6_24h"][0],
        "rho_tan_ph_24_72h": h_corrs["24_72h"][0],
        "q975_diag_val": q_diag_cal,
        "q975_full_val": q_full_cal,
        "nh3_std_diag_mean": float(std_diag.mean().item()),
        "nh3_std_full_mean": float(std_full.mean().item()),
        "nh3_std_hstrat_mean": float(std_hstrat.mean().item()),
        "nh3_std_legacy_diag_mean": float(std_leg_diag.mean().item()),
        "nh3_std_signed_shift_pct": float(((std_full - std_diag) / std_diag.clamp_min(1e-9)).mean().item() * 100.0),
        "nh3_ucb95_exceed_diag_pct": float((nh3_true > (m_d + Z_95 * std_diag)).float().mean().item() * 100.0),
        "nh3_ucb95_exceed_full_pct": float((nh3_true > (m_f + Z_95 * std_full)).float().mean().item() * 100.0),
        "nh3_ucb95_exceed_hstrat_pct": float((nh3_true > (m_f + Z_95 * std_hstrat)).float().mean().item() * 100.0),
        "nh3_ucb95_exceed_diag_cal_pct": float((nh3_true > (m_d + q_diag_cal * std_diag)).float().mean().item() * 100.0),
        "nh3_ucb95_exceed_full_cal_pct": float((nh3_true > (m_f + q_full_cal * std_full)).float().mean().item() * 100.0),
        "nh3_ucb95_exceed_legacy_diag_pct": float((nh3_true > (m_d + Z_95 * std_leg_diag)).float().mean().item() * 100.0),
        "nh3_crps_diag": float(gaussian_crps(m_d, std_diag, nh3_true).mean().item()),
        "nh3_crps_full": float(gaussian_crps(m_f, std_full, nh3_true).mean().item()),
        "do_crps_exact_jac": float(gaussian_crps(out_te["do_mean"], do_std_ex, do_te_t).mean().item()),
        "do_crps_legacy_jac": float(gaussian_crps(out_te["do_mean"], do_std_leg, do_te_t).mean().item()),
        "do_is95_exact_jac": float(interval_score(out_te["do_mean"], do_std_ex, do_te_t).mean().item()),
        "do_is95_legacy_jac": float(interval_score(out_te["do_mean"], do_std_leg, do_te_t).mean().item()),
    }


@torch.no_grad()
def evaluate_multiscenario_ood(
    model: torch.nn.Module,
    te_id: Dict[str, torch.Tensor],
    device: torch.device,
    te_cross_plant: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, Optional[float]]:
    """Multi-scenario OOD detection evaluation (AUROC, AUPRC, and epistemic variance ratios).

    For single-head models where epistemic variance is identically zero (<=1e-9),
    returns None (reported as N/A in tables) rather than a trivial 1.00x placeholder.
    """
    model.eval()
    hwq, hmk, hbio, henv, hact = te_id["hwq"], te_id["hmk"], te_id["hbio"], te_id["henv"], te_id["hact"]
    fbio, fenv, fact = te_id["fbio"], te_id["fenv"], te_id["fact"]
    B = hwq.shape[0]
    sp = torch.zeros(B, dtype=torch.long, device=device)

    out_id = model(hwq, hmk, hbio, henv, hact, fbio, fenv, fact, species_id=sp)
    epi_id_s = out_id["epistemic"].mean(dim=(1, 2, 3)).detach().cpu().numpy()
    epi_id_mean = float(epi_id_s.mean())

    if epi_id_mean <= 1e-9:
        return {
            "ood_epi_ratio": None,
            "ood_auroc_act_sat": None,
            "ood_auprc_act_sat": None,
            "ood_prev_act_sat": None,
            "ood_auroc_sensor_corrupt": None,
            "ood_auprc_sensor_corrupt": None,
            "ood_prev_sensor_corrupt": None,
            "ood_auroc_cross_plant": None,
            "ood_auprc_cross_plant": None,
            "ood_prev_cross_plant": None,
            "ood_auroc_combined": None,
            "ood_auprc_combined": None,
            "ood_prev_combined": None,
        }

    # Regime 1: Full-channel actuator saturation (all actuators pinned to 1.0)
    out_act = model(hwq, hmk, hbio, henv, hact, fbio, fenv, torch.ones_like(fact), species_id=sp)
    epi_act_s = out_act["epistemic"].mean(dim=(1, 2, 3)).detach().cpu().numpy()
    ratio_act = float(epi_act_s.mean() / epi_id_mean)
    auroc_act, auprc_act = compute_auroc_auprc(epi_id_s, epi_act_s)

    # Regime 2: Severe sensor drift + dropout (60% aux dropout + -2.5 mg/L DO bias + +1.2 pH bias)
    rng_g = torch.Generator(device=device).manual_seed(777)
    hwq_c = hwq.clone()
    hmk_c = hmk.clone()
    drop_m = (torch.rand(hmk_c[:, :, :, 6:11].shape, generator=rng_g, device=device) > 0.6).float()
    hmk_c[:, :, :, 6:11] = hmk_c[:, :, :, 6:11] * drop_m
    hwq_c[:, :, :, 0] = hwq_c[:, :, :, 0] - (2.5 / 4.0)
    hwq_c[:, :, :, 2] = hwq_c[:, :, :, 2] + 1.2
    hwq_c[:, :, :, 6:11] = hwq_c[:, :, :, 6:11] * drop_m
    out_cor = model(hwq_c, hmk_c, hbio, henv, hact, fbio, fenv, fact, species_id=sp)
    epi_cor_s = out_cor["epistemic"].mean(dim=(1, 2, 3)).detach().cpu().numpy()
    auroc_cor, auprc_cor = compute_auroc_auprc(epi_id_s, epi_cor_s)

    # Regime 3: Cross-plant / algal-crash trajectories (if provided)
    ood_all_scores = [epi_act_s, epi_cor_s]
    if te_cross_plant is not None and te_cross_plant["hwq"].shape[0] > 0:
        B2 = te_cross_plant["hwq"].shape[0]
        sp2 = torch.zeros(B2, dtype=torch.long, device=device)
        out_cp = model(
            te_cross_plant["hwq"], te_cross_plant["hmk"], te_cross_plant["hbio"],
            te_cross_plant["henv"], te_cross_plant["hact"], te_cross_plant["fbio"],
            te_cross_plant["fenv"], te_cross_plant["fact"], species_id=sp2,
        )
        epi_cp_s = out_cp["epistemic"].mean(dim=(1, 2, 3)).detach().cpu().numpy()
        auroc_cp, auprc_cp = compute_auroc_auprc(epi_id_s, epi_cp_s)
        ood_all_scores.append(epi_cp_s)
    else:
        auroc_cp, auprc_cp = None, None

    ood_comb = np.concatenate(ood_all_scores)
    auroc_comb, auprc_comb = compute_auroc_auprc(epi_id_s, ood_comb)
    n_id = len(epi_id_s)
    prev_act = float(len(epi_act_s) / (n_id + len(epi_act_s)))
    prev_cor = float(len(epi_cor_s) / (n_id + len(epi_cor_s)))
    prev_cp = float(len(ood_all_scores[2]) / (n_id + len(ood_all_scores[2]))) if auroc_cp is not None else None
    prev_comb = float(len(ood_comb) / (n_id + len(ood_comb)))
    return {
        "ood_epi_ratio": ratio_act,
        "ood_auroc_act_sat": auroc_act,
        "ood_auprc_act_sat": auprc_act,
        "ood_prev_act_sat": prev_act,
        "ood_auroc_sensor_corrupt": auroc_cor,
        "ood_auprc_sensor_corrupt": auprc_cor,
        "ood_prev_sensor_corrupt": prev_cor,
        "ood_auroc_cross_plant": auroc_cp,
        "ood_auprc_cross_plant": auprc_cp,
        "ood_prev_cross_plant": prev_cp,
        "ood_auroc_combined": auroc_comb,
        "ood_auprc_combined": auprc_comb,
        "ood_prev_combined": prev_comb,
    }


def eval_simulation_reference_baselines(
    tr: Dict[str, torch.Tensor],
    te: Dict[str, torch.Tensor],
    agg: MultiScaleAggregator,
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    """Evaluate Persistence and Diurnal-Climatology reference baselines on held-out simulation test windows."""
    t_h = agg.fut_end_t_h.to(device)
    dt_h = agg.fut_dt_h.to(device)
    m6 = t_h <= 6.0
    m24 = (t_h > 6.0) & (t_h <= 24.0)
    m72 = t_h > 24.0

    do_t, tan_t, ph_t, tw_t = inverse_normalize_core_state(te["y"])

    # 1. Persistence: hold last observed state y_last constant over 72 h
    y_last = te["hwq"][:, -1:, :, :4].expand_as(te["y"])
    do_p, tan_p, ph_p, tw_p = inverse_normalize_core_state(y_last)

    def _summarize(do_hat, tan_hat, ph_hat, tw_hat) -> Dict[str, float]:
        return {
            "rmse_do_0_6h": float(((do_hat[:, m6] - do_t[:, m6]) ** 2).mean().sqrt().item()),
            "rmse_do_6_24h": float(((do_hat[:, m24] - do_t[:, m24]) ** 2).mean().sqrt().item()),
            "rmse_do_24_72h": float(((do_hat[:, m72] - do_t[:, m72]) ** 2).mean().sqrt().item()),
            "rmse_do_72h": float(((do_hat - do_t) ** 2).mean().sqrt().item()),
            "rmse_do_72h_dw": duration_weighted_rmse(do_hat, do_t, dt_h),
            "rmse_tan_72h": float(((tan_hat - tan_t) ** 2).mean().sqrt().item()),
            "rmse_tan_72h_dw": duration_weighted_rmse(tan_hat, tan_t, dt_h),
            "rmse_ph_72h": float(((ph_hat - ph_t) ** 2).mean().sqrt().item()),
            "rmse_ph_72h_dw": duration_weighted_rmse(ph_hat, ph_t, dt_h),
            "rmse_tw_72h": float(((tw_hat - tw_t) ** 2).mean().sqrt().item()),
            "rmse_tw_72h_dw": duration_weighted_rmse(tw_hat, tw_t, dt_h),
        }

    res_pers = _summarize(do_p, tan_p, ph_p, tw_p)

    # 2. Diurnal-Climatology: fit 24-hour periodic bin mean per node on training future labels
    # fut_env[..., 8:10] = [sin(2pi*hod/24), cos(2pi*hod/24)]
    def _env_to_hour_bin(fenv: torch.Tensor) -> torch.Tensor:
        ang = torch.atan2(fenv[..., 8], fenv[..., 9])
        hod = (ang / (2.0 * math.pi)) % 1.0
        return (hod * 24.0).long().clamp(0, 23)

    tr_do, tr_tan, tr_ph, tr_tw = inverse_normalize_core_state(tr["y"])
    tr_hb = _env_to_hour_bin(tr["fenv"])                             # (B_tr, Lf, N)
    N = tr["y"].shape[2]
    clim = {}
    for k, arr in (("do", tr_do), ("tan", tr_tan), ("ph", tr_ph), ("tw", tr_tw)):
        table = torch.zeros(24, N, device=device)
        global_m = arr.mean(dim=(0, 1))
        for h in range(24):
            mask_h = tr_hb == h
            for n in range(N):
                vals = arr[:, :, n][mask_h[:, :, n]]
                table[h, n] = vals.mean() if vals.numel() > 0 else global_m[n]
        clim[k] = table

    te_hb = _env_to_hour_bin(te["fenv"])                             # (B_te, Lf, N)
    node_idx = torch.arange(N, device=device).view(1, 1, N).expand_as(te_hb)
    do_c = clim["do"][te_hb, node_idx]
    tan_c = clim["tan"][te_hb, node_idx]
    ph_c = clim["ph"][te_hb, node_idx]
    tw_c = clim["tw"][te_hb, node_idx]
    res_clim = _summarize(do_c, tan_c, ph_c, tw_c)

    return {"Persistence": res_pers, "Diurnal-Climatology": res_clim}


def moving_block_bootstrap_paired_test(
    err_a: np.ndarray,
    err_b: np.ndarray,
    block_len: int = 24,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Circular/moving-block paired bootstrap for serially correlated overlapping test windows.

    Tests H0: E[err_a - err_b] = 0 using contiguous blocks of length `block_len`
    (e.g., >= 24 h horizon length). Negative mean_diff means model A has lower error than B.
    """
    a = np.asarray(err_a, dtype=np.float64).ravel()
    b = np.asarray(err_b, dtype=np.float64).ravel()
    d = a - b
    n = len(d)
    L = max(1, min(int(block_len), n))
    rng = np.random.default_rng(seed)

    # Number of contiguous blocks needed to cover n samples
    n_blocks = int(math.ceil(n / L))
    n_starts = max(1, n - L + 1)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        starts = rng.integers(0, n_starts, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + L) for s in starts])[:n]
        boot_means[k] = float(d[idx].mean())

    obs_diff = float(d.mean())
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    # Centered bootstrap distribution for two-sided p-value under H0
    centered = boot_means - float(boot_means.mean())
    p_two = float((np.abs(centered) >= abs(obs_diff)).mean())
    # Floor at 1/(n_boot+1) for conservative finite-sample reporting
    p_two = max(p_two, 1.0 / (n_boot + 1))
    return {
        "mean_diff": obs_diff,
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
        "p_two_sided": p_two,
        "block_len": L,
    }


def holm_bonferroni_adjust(p_map: Dict[str, float]) -> Dict[str, float]:
    """Step-down Holm-Bonferroni multiple-comparison adjustment."""
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: Dict[str, float] = {}
    running_max = 0.0
    for i, (k, p) in enumerate(items):
        val = min(1.0, max(running_max, p * (m - i)))
        running_max = val
        adj[k] = float(val)
    return adj


def episode_bootstrap_ci(
    ep_values: Sequence[float], n_boot: int = 2000, seed: int = 42
) -> Dict[str, float]:
    """Bootstrap 95% confidence interval across independent non-overlapping episodes."""
    arr = np.asarray(ep_values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(arr)
    boots = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[k] = float(arr[idx].mean())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if n > 1 else 0.0,
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "n_episodes": n,
    }

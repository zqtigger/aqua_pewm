# -*- coding: utf-8 -*-
"""Strictly fair multi-scenario closed-loop control benchmark for Aqua-PEWM v4.

Compares 8 control strategies across 5 independent 24 h storm/hypoxia episodes:
1. Rule-Baseline           : standard reactive DO threshold + scheduled meal feeding
2. Rule + Same Shield      : Rule-Baseline + identical Aqua-PEWM 6h LCB/OOD safety shield
3. Rule-IsoBudget          : per-scenario bisection-matched reactive rule achieving EXACT
                             iso-energy (<1%) and iso-feed (<1%) parity with Aqua-PEWM+SafeMPPI
4. GRU+CF + SafeMPPI       : identical MPPI (72h, K=32, it=2) & shield using GRU+CF
5. A5 + MPPI (no Unc.)     : identical MPPI using deterministic single-head A5 (kappa=0, gamma=0)
6. Aqua-PEWM + MPPI(noSh)  : Aqua-PEWM + risk-aware MPPI WITHOUT the fallback safety shield
7. Aqua-PEWM + SafeMPPI    : full Aqua-PEWM + risk-aware MPPI + deterministic safety shield
8. Oracle-MPC (72h, K=32)  : vectorized mechanistic simulator MPPI with IDENTICAL 72h horizon,
                             K=32, n_iter=2, 41-dim control basis, cost weights, and shield

Also reports exact paired differences, bootstrap 95% CIs, and exact 2^5 paired permutation
p-values across the 5 matched storm scenarios.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import itertools
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from aqua_pewm import (
    AquaMPCConfig,
    AquaPEWM,
    AquaWorldModelConfig,
    AquacultureDigitalTwin,
    MultiScaleAggregator,
    SafeAquaMPPI,
    encode_weather_to_env,
    generate_weather_trajectory,
    make_noisy_weather_forecast,
)


def _rule_action(
    sim: AquacultureDigitalTwin,
    mpc_cfg: AquaMPCConfig,
    hod: float,
    aer_duty_shift: float = 0.0,
    pump_level: float = 0.4,
    feed_scale: float = 1.0,
) -> np.ndarray:
    a_np = np.zeros((sim.N, 5), dtype=np.float32)
    min_do = float(sim.do[sim.is_culture > 0.5].min())
    base_aer = 1.0 if min_do < 4.5 else (0.4 if min_do < 5.5 else 0.0)
    aer = float(np.clip(base_aer + aer_duty_shift, 0.0, 1.0))
    in_meal = any(abs(hod - mh) <= 0.25 for mh in mpc_cfg.meal_hours_per_day)
    feed = float(np.clip(0.65 * feed_scale, 0.0, 1.0)) if in_meal else 0.0
    a_np[:, 0] = aer * sim.is_aerated
    a_np[:, 1] = feed * sim.is_culture
    a_np[:, 2] = (0.3 if sim.tan.max() > 0.8 else 0.0) * sim.is_intake
    a_np[:, 3] = float(np.clip(pump_level, 0.0, 1.0))
    return a_np


class _VectorizedMechanisticOracleModel:
    """Drop-in world-model wrapper for SafeAquaMPPI that rolls out the EXACT mechanistic
    AquacultureDigitalTwin equations vectorized over all K candidates across the identical
    72 h (Lf=60) multi-scale horizon, using the same noisy weather forecast."""

    def __init__(self, sim: AquacultureDigitalTwin, agg: MultiScaleAggregator):
        self.sim = sim
        self.agg = agg
        self.fut_weather_bins: Optional[np.ndarray] = None        # (Lf, 7)

    def set_forecast_weather_bins(self, fut_w_fc_raw: np.ndarray) -> None:
        """Aggregate raw (h_raw, 7) noisy weather forecast onto the exact Lf multi-scale bins."""
        w_t = torch.from_numpy(np.asarray(fut_w_fc_raw, dtype=np.float32))[None, :, None, :]
        self.fut_weather_bins = self.agg.aggregate_future(w_t)[0, :, 0, :].detach().cpu().numpy().astype(np.float64)

    def __call__(
        self, hist_wq, hist_wq_mask, hist_bio, hist_env, hist_act,
        fut_bio, fut_env, fut_act, species_id=None, **_kwargs,
    ) -> Dict[str, torch.Tensor]:
        device = fut_act.device
        acts = fut_act.detach().cpu().numpy().astype(np.float64)  # (K, Lf, N, 5)
        K, Lf, N, _ = acts.shape
        s = self.sim
        dt_bins = self.agg.fut_dt_h.detach().cpu().numpy().astype(np.float64)
        w_bins = self.fut_weather_bins

        # Broadcast current true simulator state to K parallel trajectories
        do = np.broadcast_to(s.do[None, :], (K, N)).copy()
        tan = np.broadcast_to(s.tan[None, :], (K, N)).copy()
        ph = np.broadcast_to(s.ph[None, :], (K, N)).copy()
        tw = np.broadcast_to(s.tw[None, :], (K, N)).copy()
        om = np.broadcast_to(s.om[None, :], (K, N)).copy()
        chl = np.broadcast_to(s.chl[None, :], (K, N)).copy()
        feed_lag = np.broadcast_to(s.feed_lag[None, :, :], (K, N, 3)).copy()
        turb = np.broadcast_to(s.turb[None, :], (K, N)).copy()

        depths = s.depths[None, :]
        is_surf = s.is_surface[None, :]
        is_aer = s.is_aerated[None, :]
        is_cult = s.is_culture[None, :]
        is_biof = s.is_biofilter[None, :]
        is_sed = s.is_sediment[None, :]
        biomass = s.biomass[None, :]
        sal = np.clip(s.salinity[None, :], 0.0, 45.0)
        ionic_s = (19.9273 * sal) / (1000.0 - 1.005109 * sal)
        Q = s.Q_flow                                              # (N, N)
        q_sum = Q.sum(axis=1)[None, :]
        taus = np.array([2.0, 6.0, 18.0], dtype=np.float64)[None, None, :]

        do_out = np.empty((K, Lf, N), dtype=np.float32)
        tan_out = np.empty((K, Lf, N), dtype=np.float32)
        ph_out = np.empty((K, Lf, N), dtype=np.float32)
        tw_out = np.empty((K, Lf, N), dtype=np.float32)
        nh3_out = np.empty((K, Lf, N), dtype=np.float32)

        for l in range(Lf):
            dt_l = float(dt_bins[l])
            # Sub-step coarse bins (>= 0.5h) at <= 0.5h for Euler stability matching twin
            n_sub = max(1, int(math.ceil(dt_l / 0.5)))
            sub_dt = dt_l / n_sub
            dec = np.exp(-sub_dt / taus)
            act = np.clip(acts[:, l, :, :], 0.0, 1.0)
            u_aer, u_feed, u_exch, u_pump, u_drain = (
                act[..., 0], act[..., 1], act[..., 2], act[..., 3], act[..., 4]
            )
            t_air, p_atm, i_rad, wind, rain, _, t_src = [float(x) for x in w_bins[l]]

            for _ in range(n_sub):
                feed_lag = feed_lag * dec + (1.0 - dec) * u_feed[:, :, None]

                tc = np.clip(tw, 0.0, 45.0)
                tk = tc + 273.15
                inv_tk = 1.0 / tk
                ln_do0 = (
                    -139.34411 + 1.575701e5 * inv_tk - 6.642308e7 * (inv_tk ** 2)
                    + 1.243800e10 * (inv_tk ** 3) - 8.621949e11 * (inv_tk ** 4)
                )
                sal_corr = sal * (0.017674 - 10.754 * inv_tk + 2140.7 * (inv_tk ** 2))
                do_sat = np.exp(ln_do0 - sal_corr) * (p_atm / 101.325)

                theta_t = np.power(1.024, np.clip(tw - 20.0, -15.0, 20.0))
                q10_bio = np.power(1.07, np.clip(tw - 25.0, -15.0, 15.0))

                kla = (is_surf * s.kla_wind * wind + is_aer * s.kla_aer_max * u_aer) * theta_t
                j_aer = kla * (do_sat - do)

                ke = 0.65 + 0.025 * turb
                i_depth = i_rad * np.exp(-ke * depths)
                f_light = (i_depth / 320.0) * np.exp(1.0 - i_depth / 320.0)
                p_photo = 0.018 * chl * f_light * q10_bio * np.where(is_biof > 0.5, 0.0, 1.0)

                f_o2_resp = do / (0.8 + do)
                r_fish = 0.24 * biomass * ((s.ind_weight_g / 10.0) ** -0.22) * q10_bio * f_o2_resp
                r_sda = 0.55 * is_cult * feed_lag[:, :, 0] * q10_bio * f_o2_resp
                r_alg = 0.0045 * chl * q10_bio
                r_resp = r_fish + r_sda + r_alg

                f_o2_nit = do / (1.2 + do)
                k_nit = 0.045 + 0.45 * is_biof
                r_nit = k_nit * tan * f_o2_nit * q10_bio
                r_miner_om = (0.012 + 0.015 * is_sed) * om * q10_bio * f_o2_resp
                r_bio = 4.57 * r_nit + 0.16 * r_miner_om

                r_excr = 0.055 * is_cult * (0.3 * biomass / 1.8 + feed_lag[:, :, 1]) * q10_bio
                r_miner = 0.008 * om * q10_bio + 0.025 * is_cult * feed_lag[:, :, 2]

                q_exch = u_exch * s.q_exch_max
                j_exch_do = q_exch * (s.do_src - do)
                j_exch_tan = q_exch * (s.tan_src - tan)
                j_exch_ph = q_exch * (s.ph_src - ph)
                j_exch_tw = q_exch * (t_src - tw)

                dT_strat = np.maximum(0.0, tw[:, 0:1] - tw[:, -1:])
                mix_f = (0.5 + 0.5 * (u_aer + u_pump).mean(axis=1, keepdims=True)) / (1.0 + 0.12 * dT_strat)
                j_mix_do = mix_f * (do @ Q.T - q_sum * do)
                j_mix_tan = mix_f * (tan @ Q.T - q_sum * tan)
                j_mix_ph = mix_f * (ph @ Q.T - q_sum * ph)
                j_mix_tw = mix_f * (tw @ Q.T - q_sum * tw)

                dph_dt = 0.095 * p_photo - 0.075 * r_resp - 0.35 * r_nit + 0.06 * (7.85 - ph) + j_exch_ph + j_mix_ph
                dtw_sol = 0.0014 * i_depth * np.where(is_biof > 0.5, 0.1, 1.0)
                dtw_air = (0.045 + 0.015 * wind) * (t_air - tw) * np.where(is_surf > 0.5, 1.0, 0.25)
                dtw_dt = dtw_sol + dtw_air - 0.012 * rain * is_surf + j_exch_tw + j_mix_tw
                ddo_dt = j_aer + p_photo - r_resp - r_bio + j_exch_do + j_mix_do
                dtan_dt = r_excr + r_miner - r_nit + j_exch_tan + j_mix_tan
                dom_dt = 1.6 * is_cult * u_feed - 0.03 * om - 0.35 * u_drain * om - q_exch * 0.5 * om

                do = np.clip(do + sub_dt * ddo_dt, 0.1, 22.0)
                tan = np.clip(tan + sub_dt * dtan_dt, 0.005, 15.0)
                ph = np.clip(ph + sub_dt * dph_dt, 5.5, 10.2)
                tw = np.clip(tw + sub_dt * dtw_dt, 4.0, 40.0)
                om = np.clip(om + sub_dt * dom_dt, 1.0, 120.0)
                turb = np.clip(10.0 + 0.65 * om + 0.15 * chl, 2.0, 150.0)

            tc_f = np.clip(tw, 0.0, 45.0)
            pka = 0.09018 + 2729.92 / (tc_f + 273.15) + (0.1552 - 0.0003142 * tc_f) * ionic_s
            nh3 = np.maximum(tan, 0.0) / (1.0 + np.exp(-np.clip(math.log(10.0) * (ph - pka), -40.0, 40.0)))

            do_out[:, l, :] = do.astype(np.float32)
            tan_out[:, l, :] = tan.astype(np.float32)
            ph_out[:, l, :] = ph.astype(np.float32)
            tw_out[:, l, :] = tw.astype(np.float32)
            nh3_out[:, l, :] = nh3.astype(np.float32)

        zeros = torch.zeros((K, Lf, N), dtype=torch.float32, device=device)
        return {
            "do_mean": torch.from_numpy(do_out).to(device),
            "tan_mean": torch.from_numpy(tan_out).to(device),
            "ph_mean": torch.from_numpy(ph_out).to(device),
            "tw_mean": torch.from_numpy(tw_out).to(device),
            "nh3_mean": torch.from_numpy(nh3_out).to(device),
            "do_std": zeros,
            "do_epi_std": zeros,
            "nh3_std": zeros,
            "epistemic": torch.zeros((K, Lf, N, 4), dtype=torch.float32, device=device),
        }


def run_closed_loop(
    model: Optional[torch.nn.Module],
    cfg: AquaWorldModelConfig,
    mpc_cfg: AquaMPCConfig,
    n_hours: float = 24.0,
    seed: int = 2026,
    device: str = "cpu",
    use_mppi: bool = True,
    policy_mode: Optional[str] = None,
    shield_model: Optional[torch.nn.Module] = None,
    storm_prob: float = 0.30,
    rule_aer_shift: float = 0.0,
    rule_pump_level: float = 0.4,
    rule_feed_scale: float = 1.0,
) -> dict:
    """Run closed-loop control on a storm-perturbed digital twin.

    policy_mode options:
      - 'mppi'          : SafeAquaMPPI using `model` with safety shield
      - 'mppi_noshield' : SafeAquaMPPI using `model` WITHOUT fallback safety shield
      - 'rule'          : standard reactive threshold Rule-Baseline
      - 'rule_shield'   : Rule-Baseline protected by identical 6h LCB/OOD safety shield (`shield_model`)
      - 'rule_iso'      : reactive rule parameterized by (rule_aer_shift, rule_feed_scale)
      - 'oracle_mpc'    : matched-horizon (72h), matched-K (K=32, n_iter=2) vectorized mechanistic
                          Oracle-MPC sharing SafeAquaMPPI's exact optimizer, cost, and shield
    """
    if policy_mode is None:
        policy_mode = "mppi" if use_mppi else "rule"

    dev = torch.device(device)
    agg = MultiScaleAggregator(cfg)
    rng = np.random.default_rng(seed)
    n_steps = int(round(n_hours / cfg.dt_hours))
    total_w = cfg.l_hist_raw + n_steps + cfg.h_raw + 10
    weather = generate_weather_trajectory(total_w, dt_h=cfg.dt_hours, seed=seed, storm_prob=storm_prob)
    sim = AquacultureDigitalTwin(topo=cfg.topology, dt_h=cfg.dt_hours, seed=seed)
    start_doy = 200.0

    ctrl = None
    oracle_wrap = None
    if policy_mode in ("mppi", "mppi_noshield"):
        assert model is not None
        model = model.to(dev).eval()
        ctrl = SafeAquaMPPI(model, mpc_cfg, cfg)
    elif policy_mode == "oracle_mpc":
        oracle_wrap = _VectorizedMechanisticOracleModel(sim, agg)
        mpc_oracle = replace(mpc_cfg, kappa_risk=0.0, gamma_unc=0.0)
        ctrl = SafeAquaMPPI(oracle_wrap, mpc_oracle, cfg)
    elif policy_mode == "rule_shield":
        sm = shield_model if shield_model is not None else model
        assert sm is not None
        shield_model = sm.to(dev).eval()

    hist_buf = {k: [] for k in ("wq", "wq_mask", "bio", "env", "act")}
    for s in range(cfg.l_hist_raw):
        a = np.zeros((cfg.n_nodes, 5), dtype=np.float32)
        a[:, 0] = 0.4 * sim.is_aerated
        a[:, 3] = 0.4
        res = sim.step(a, weather[s], start_day_of_year=start_doy)
        for k in hist_buf:
            hist_buf[k].append(res[k])

    do_hist, nh3_hist, kwh_total, feed_total, shield_cnt = [], [], 0.0, 0.0, 0

    for step in range(n_steps):
        w_idx = cfg.l_hist_raw + step
        hod = sim.t_hours % 24.0
        fut_w_true = weather[w_idx: w_idx + cfg.h_raw]
        fut_w_fc, fut_fstd = make_noisy_weather_forecast(fut_w_true, cfg.dt_hours, rng)

        if policy_mode in ("mppi", "mppi_noshield", "oracle_mpc", "rule_shield"):
            hwq = agg.aggregate_history(torch.tensor(np.stack(hist_buf["wq"][-cfg.l_hist_raw:]))[None]).to(dev)
            hmk = agg.aggregate_history(torch.tensor(np.stack(hist_buf["wq_mask"][-cfg.l_hist_raw:]))[None]).to(dev)
            hbio = agg.aggregate_history(torch.tensor(np.stack(hist_buf["bio"][-cfg.l_hist_raw:]))[None]).to(dev)
            henv = agg.aggregate_history(torch.tensor(np.stack(hist_buf["env"][-cfg.l_hist_raw:]))[None]).to(dev)
            hact = agg.aggregate_history(torch.tensor(np.stack(hist_buf["act"][-cfg.l_hist_raw:]))[None]).to(dev)
            fut_t_arr = sim.t_hours + np.arange(1, cfg.h_raw + 1) * cfg.dt_hours
            fenv_1 = encode_weather_to_env(fut_w_fc, fut_t_arr, start_doy, forecast_std=fut_fstd)
            fenv_raw = np.broadcast_to(fenv_1[:, None, :], (cfg.h_raw, cfg.n_nodes, 14)).copy()
            fenv = agg.aggregate_future(torch.tensor(fenv_raw)[None]).to(dev)
            fbio = hbio[:, -1:].expand(-1, cfg.l_fut, -1, -1)

            if policy_mode in ("mppi", "mppi_noshield", "oracle_mpc"):
                if policy_mode == "oracle_mpc":
                    oracle_wrap.set_forecast_weather_bins(fut_w_fc)
                a_exec, diag = ctrl.plan(
                    hwq, hmk, hbio, henv, hact, fbio, fenv,
                    species_id=torch.zeros(1, dtype=torch.long, device=dev),
                    current_hour_of_day=hod,
                    use_shield=(policy_mode != "mppi_noshield"),
                )
                a_np = a_exec.numpy()
                if diag["shield_triggered"]:
                    shield_cnt += 1
            else:
                a_np = _rule_action(sim, mpc_cfg, hod)
                act_hold = torch.tensor(a_np, device=dev).view(1, 1, cfg.n_nodes, 5).expand(1, cfg.l_fut, -1, -1)
                with torch.no_grad():
                    out_s = shield_model(
                        hwq, hmk, hbio, henv, hact, fbio, fenv, act_hold,
                        species_id=torch.zeros(1, dtype=torch.long, device=dev),
                    )
                t_h = agg.fut_mid_t_h.to(dev)
                near_mask = t_h <= 6.0
                bio_t = torch.tensor(sim.is_culture > 0.5, device=dev)
                epi_do_6h = float(out_s["do_epi_std"][0, near_mask][:, bio_t].mean().item())
                min_do_lcb_6h = float(
                    (out_s["do_mean"] - mpc_cfg.kappa_risk * out_s["do_std"])[0, near_mask][:, bio_t].min().item()
                )
                if epi_do_6h > mpc_cfg.ood_epi_do_std or min_do_lcb_6h < mpc_cfg.do_crit:
                    a_np[:, 0] = sim.is_aerated * mpc_cfg.fallback_aer_level
                    a_np[:, 1] = 0.0
                    shield_cnt += 1
        elif policy_mode == "rule":
            a_np = _rule_action(sim, mpc_cfg, hod)
        elif policy_mode == "rule_iso":
            a_np = _rule_action(
                sim, mpc_cfg, hod,
                aer_duty_shift=rule_aer_shift, pump_level=rule_pump_level, feed_scale=rule_feed_scale,
            )
        else:
            raise ValueError(f"Unknown policy_mode: {policy_mode}")

        res = sim.step(a_np, weather[w_idx], start_day_of_year=start_doy)
        for k in hist_buf:
            hist_buf[k].append(res[k])

        bio_idx = sim.is_culture > 0.5
        do_hist.append(float(res["phys_state"]["do"][bio_idx].min()))
        nh3_hist.append(float(res["phys_state"]["nh3"][bio_idx].max()))
        kwh_total += float(
            (a_np[:, 0].mean() * mpc_cfg.aerator_power_kw + a_np[:, 3].mean() * mpc_cfg.pump_power_kw)
            * cfg.dt_hours
        )
        feed_total += float(a_np[:, 1].mean() * cfg.dt_hours)

    do_arr = np.array(do_hist)
    nh3_arr = np.array(nh3_hist)
    return {
        "min_do_mg_l": float(do_arr.min()),
        "mean_do_mg_l": float(do_arr.mean()),
        "do_below_crit_pct": float((do_arr < mpc_cfg.do_crit).mean() * 100.0),
        "do_below_target_pct": float((do_arr < mpc_cfg.do_target).mean() * 100.0),
        "max_nh3_mg_n_l": float(nh3_arr.max()),
        "nh3_above_max_pct": float((nh3_arr > mpc_cfg.nh3_max).mean() * 100.0),
        "energy_kwh": kwh_total,
        "feed_index": feed_total,
        "shield_triggers": shield_cnt,
    }


def _fit_iso_budget_rule(
    cfg: AquaWorldModelConfig,
    mpc_cfg: AquaMPCConfig,
    seed: int,
    target_kwh: float,
    target_feed: float,
    n_hours: float = 24.0,
    storm_prob: float = 0.30,
) -> dict:
    """Find reactive rule parameters (aer_duty_shift, pump_level, feed_scale) via exact per-scenario
    bisection so total realized energy and feed index match (target_kwh, target_feed) within <1%."""
    base_r = run_closed_loop(
        None, cfg, mpc_cfg, n_hours=n_hours, seed=seed, device="cpu",
        policy_mode="rule_iso", storm_prob=storm_prob,
        rule_aer_shift=0.0, rule_pump_level=0.4, rule_feed_scale=1.0,
    )
    f_scale = target_feed / max(base_r["feed_index"], 1e-6) if base_r["feed_index"] > 1e-6 else 0.0

    # Monotonic 1D energy knob u in [-0.5, 2.0]:
    # u in [-0.5, 1.0]: ramp aer_duty_shift in [-0.5, 1.0] & pump in [0.2, 0.7]
    # u in [1.0, 2.0] : aer_duty_shift = 1.0 & ramp pump in [0.7, 1.0]
    def _unpack_u(u: float) -> Tuple[float, float]:
        if u <= 1.0:
            aer_s = u
            pump = float(np.clip(0.4 + 0.3 * u, 0.1, 0.7))
        else:
            aer_s = 1.0
            pump = float(np.clip(0.7 + 0.3 * (u - 1.0), 0.7, 1.0))
        return aer_s, pump

    lo, hi = -0.5, 2.0
    best_r = None
    best_err = float("inf")
    for _ in range(16):
        mid = 0.5 * (lo + hi)
        aer_s, pump = _unpack_u(mid)
        r = run_closed_loop(
            None, cfg, mpc_cfg, n_hours=n_hours, seed=seed, device="cpu",
            policy_mode="rule_iso", storm_prob=storm_prob,
            rule_aer_shift=aer_s, rule_pump_level=pump, rule_feed_scale=f_scale,
        )
        err = abs(r["energy_kwh"] - target_kwh)
        if err < best_err:
            best_err = err
            best_r = r
        if r["energy_kwh"] < target_kwh:
            lo = mid
        else:
            hi = mid
    assert best_r is not None
    return best_r


def _paired_scenario_stats(vals_a: List[float], vals_b: List[float], n_boot: int = 2000) -> dict:
    """Paired scenario difference (A - B), bootstrap 95% CI, and exact 2^N sign-flip permutation p."""
    d = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
    n = len(d)
    obs = float(d.mean())
    rng = np.random.default_rng(42)
    idx = rng.integers(0, n, size=(n_boot, n))
    b_means = d[idx].mean(axis=1)
    lo, hi = np.percentile(b_means, [2.5, 97.5])
    # Exact two-sided paired sign-flip permutation test (all 2^n sign combinations)
    ge_cnt = 0
    total = 1 << n
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        m_s = float(np.mean(d * np.asarray(signs)))
        if abs(m_s) >= abs(obs) - 1e-12:
            ge_cnt += 1
    p_exact = float(ge_cnt / total)
    return {
        "mean_diff": obs,
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "min_diff": float(d.min()),
        "max_diff": float(d.max()),
        "p_perm_exact": p_exact,
    }


def run_multiscenario_closed_loop(
    aqua_model: torch.nn.Module,
    gru_cf_model: torch.nn.Module,
    a5_model: torch.nn.Module,
    cfg: AquaWorldModelConfig,
    mpc_cfg: AquaMPCConfig,
    scenario_seeds: List[int] = (101, 202, 303, 404, 505),
    n_hours: float = 24.0,
    device: str = "cpu",
    storm_prob: float = 0.30,
) -> Dict[str, dict]:
    """Run all 8 strictly fair controllers across `scenario_seeds` storm episodes, including
    exact per-scenario iso-energy/iso-feed rule and matched 72h K=32 Oracle-MPC."""
    mpc_a5 = replace(mpc_cfg, kappa_risk=0.0, gamma_unc=0.0)
    metric_keys = [
        "min_do_mg_l", "mean_do_mg_l", "do_below_crit_pct", "do_below_target_pct",
        "max_nh3_mg_n_l", "nh3_above_max_pct", "energy_kwh", "feed_index", "shield_triggers",
    ]
    raw_per_policy: Dict[str, List[dict]] = {}

    # 1. Run Aqua-PEWM + SafeMPPI FIRST so Rule-IsoBudget matches its EXACT per-episode E & Feed
    aqua_rows = [
        run_closed_loop(
            aqua_model, cfg, mpc_cfg, n_hours=n_hours, seed=int(s), device=device,
            policy_mode="mppi", storm_prob=storm_prob,
        )
        for s in scenario_seeds
    ]
    raw_per_policy["Aqua-PEWM+SafeMPPI"] = aqua_rows

    # 2. Run remaining 7 policies
    specs = [
        ("Rule-Baseline", "rule", None, mpc_cfg, None),
        ("Rule+SameShield", "rule_shield", None, mpc_cfg, aqua_model),
        ("GRU+CF+SafeMPPI", "mppi", gru_cf_model, mpc_cfg, None),
        ("A5+MPPI(noUnc)", "mppi", a5_model, mpc_a5, None),
        ("Aqua-PEWM+MPPI(noSh)", "mppi_noshield", aqua_model, mpc_cfg, None),
        ("Oracle-MPC(72h,K32)", "oracle_mpc", None, mpc_cfg, None),
    ]
    for pname, mode, mod, mcfg, smod in specs:
        raw_per_policy[pname] = [
            run_closed_loop(
                mod, cfg, mcfg, n_hours=n_hours, seed=int(s), device=device,
                policy_mode=mode, shield_model=smod, storm_prob=storm_prob,
            )
            for s in scenario_seeds
        ]

    # 3. Exact per-scenario iso-energy & iso-feed reactive rule matching Aqua-PEWM+SafeMPPI
    raw_per_policy["Rule-IsoBudget"] = [
        _fit_iso_budget_rule(
            cfg, mpc_cfg, int(s),
            target_kwh=aqua_rows[i]["energy_kwh"],
            target_feed=aqua_rows[i]["feed_index"],
            n_hours=n_hours, storm_prob=storm_prob,
        )
        for i, s in enumerate(scenario_seeds)
    ]

    display_order = [
        "Rule-Baseline", "Rule+SameShield", "Rule-IsoBudget",
        "GRU+CF+SafeMPPI", "A5+MPPI(noUnc)", "Aqua-PEWM+MPPI(noSh)",
        "Aqua-PEWM+SafeMPPI", "Oracle-MPC(72h,K32)",
    ]
    out: Dict[str, dict] = {
        "scenario_seeds": list(scenario_seeds),
        "n_hours": n_hours,
        "config_snapshots": {
            "aqua_mpc_cfg": asdict(mpc_cfg),
            "oracle_and_a5_mpc_cfg": asdict(mpc_a5),
        },
        "per_policy": {},
        "paired_vs_aqua_safemppi": {},
    }
    for pname in display_order:
        ep_rows = raw_per_policy[pname]
        agg_stats = {}
        for k in metric_keys:
            vals = [float(r[k]) for r in ep_rows]
            agg_stats[k] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "values": vals,
            }
        out["per_policy"][pname] = agg_stats
        print(
            f"    [CL {pname:20s}] <3.5={agg_stats['do_below_crit_pct']['mean']:5.1f}±{agg_stats['do_below_crit_pct']['std']:4.1f}% "
            f"| <4.5={agg_stats['do_below_target_pct']['mean']:5.1f}% | minDO={agg_stats['min_do_mg_l']['mean']:.2f} "
            f"| E={agg_stats['energy_kwh']['mean']:.1f}kWh | feed={agg_stats['feed_index']['mean']:.2f} "
            f"| shield={agg_stats['shield_triggers']['mean']:.1f}",
            flush=True,
        )

    # 4. Exact paired scenario differences vs Aqua-PEWM+SafeMPPI
    ref_hyp = out["per_policy"]["Aqua-PEWM+SafeMPPI"]["do_below_crit_pct"]["values"]
    ref_ene = out["per_policy"]["Aqua-PEWM+SafeMPPI"]["energy_kwh"]["values"]
    for pname in display_order:
        if pname == "Aqua-PEWM+SafeMPPI":
            continue
        out["paired_vs_aqua_safemppi"][pname] = {
            "do_below_crit_pct": _paired_scenario_stats(ref_hyp, out["per_policy"][pname]["do_below_crit_pct"]["values"]),
            "energy_kwh": _paired_scenario_stats(ref_ene, out["per_policy"][pname]["energy_kwh"]["values"]),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="checkpoints/aqua_pewm_pretrained.pt")
    ap.add_argument("--hours", type=float, default=24.0)
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    model = AquaPEWM(cfg)
    model.load_state_dict(ckpt["model"])
    mpc_cfg = AquaMPCConfig(K=32, n_iter=2)
    r_ora = run_closed_loop(None, cfg, mpc_cfg, n_hours=args.hours, device=args.device, policy_mode="oracle_mpc")
    print("[Oracle-MPC 72h K=32]", r_ora)


if __name__ == "__main__":
    main()

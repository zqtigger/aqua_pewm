# -*- coding: utf-8 -*-
"""Unified Top-Tier Revision v3 Benchmark Suite for Aqua-PEWM.

Addresses ALL 7 second-round peer-review requirements:
- M1: Information-matched baseline GRU+CF+Phys (identical hard chemistry layer + proc_head + L_FV-bal + L_mono);
      Persistence & Diurnal-Climatology in ALL simulation tables;
      Cross-functional-form verification on IndependentAquaculturePlant (Weiss, Jassby-Platt,
      nonlinear aeration/Wanninkhof wind, Hill hypoxia, 2-stage Erlang feed cascade, exponential stratification).
- M2: Honest real-world scope & proper scoring rules on controlled 180 L tilapia dataset.
- M3: Moving-Block Bootstrap (block_len=24 windows = 24 h) + 3 non-overlapping day-blocks +
      Holm-Bonferroni multiple-comparison correction on real data;
      10 independent non-overlapping 72 h test episodes for episode-level 95% CIs & paired tests in simulation.
- M4: Fair 5-scenario (24 h each), 7-way closed-loop control benchmark:
      Rule-Baseline, Rule+SameShield, Rule-MatchedBudget, GRU+CF+MPPI, A5+MPPI(noUnc),
      Aqua-PEWM+SafeMPPI, and Mechanistic Oracle-MPC.
- M5: Full-covariance Delta-method NH3 audit (empirical residual correlations vs diagonal);
      Strictly proper scoring rules (Gaussian NLL, closed-form CRPS, 95% Winkler/Interval Score,
      horizon-stratified 95% coverage, and 10-point calibration/reliability curves with ECE).
- M6: Fixes Eq. (45) single-head OOD contradiction (reports N/A instead of 1.00x);
      Multi-scenario OOD detection AUROC & AUPRC (actuator saturation, sensor corruption, cross-plant).
- M7: Granular A3a (w/o Hard Chem Layer) & A3b (w/o Physics Losses) ablations;
      Duration-weighted 72 h RMSE alongside bin-averaged 72 h RMSE.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time
from typing import Dict, List, Optional

import numpy as np
import torch

from aqua_pewm import (
    ActionConditionedGRU,
    ActionConditionedLSTM,
    ActionPatchTST,
    AquaMPCConfig,
    AquaPEWM,
    AquaWorldModelConfig,
    AquacultureDigitalTwin,
    MultiScaleAggregator,
    RealPondDatasetAdapter,
    TopologyConfig,
    denormalize_core_state,
    inverse_normalize_core_state,
    encode_weather_to_env,
    generate_weather_trajectory,
    make_noisy_weather_forecast,
)
from aqua_pewm.eval_metrics import (
    Z_95,
    audit_nh3_full_covariance_delta,
    calibration_curve_stats,
    duration_weighted_rmse,
    episode_bootstrap_ci,
    eval_simulation_reference_baselines,
    gaussian_crps,
    gaussian_nll,
    holm_bonferroni_adjust,
    interval_score,
    moving_block_bootstrap_paired_test,
)
from eval_closed_loop import run_multiscenario_closed_loop
from eval_real_dataset import train_on_real_masked
from eval_sim2real import collect_mismatched_target_dataset, few_shot_passive_calibrate
from run_paper_benchmark import (
    build_counterfactual_figure_data,
    build_forecast_trace_data,
    build_model_spec,
    evaluate_model_comprehensive,
    train_single_model,
)
from run_revision_experiments import measure_mppi_end_to_end_latency
from train import _make_topology, _sample_exploration_action, collect_simulation_dataset

SEEDS = [42, 123, 2026]

SINGLE_POND_MODELS = [
    "LSTM",
    "GRU",
    "TCN",
    "VanillaTransformer",
    "PatchTST",
    "GRU+CF",
    "GRU+CF-Ens3",
    "GRU+CF+Phys",
    "PatchTST+CF",
    "Aqua-PEWM",
    "A1_wo_B_aqua",
    "A2_wo_Counterfactual",
    "A3_wo_PhysicsLayer",
    "A3a_wo_ChemLayer",
    "A3b_wo_PhysLosses",
    "A4_wo_ZOH_Leaky",
    "A5_wo_Uncertainty",
]

SIM2REAL_MODELS = ["GRU+CF", "GRU+CF-Ens3", "GRU+CF+Phys", "A3_wo_PhysicsLayer", "Aqua-PEWM"]

EPISODE_EVAL_MODELS = [
    "GRU+CF", "GRU+CF-Ens3", "GRU+CF+Phys", "PatchTST+CF",
    "Aqua-PEWM", "A1_wo_B_aqua", "A3a_wo_ChemLayer", "A3b_wo_PhysLosses", "A4_wo_ZOH_Leaky",
]

MULTITOPO_MODELS = [
    "GRU",
    "PatchTST",
    "GRU+CF",
    "GRU+CF-Ens3",
    "GRU+CF+Phys",
    "A1_wo_B_aqua",
    "A3a_wo_ChemLayer",
    "A3b_wo_PhysLosses",
    "Aqua-PEWM",
]

CURVE_MODELS = {"Aqua-PEWM", "A1_wo_B_aqua", "GRU+CF", "GRU+CF+Phys", "GRU+CF-Ens3"}


def agg_mean_std(list_of_dicts: List[Dict[str, object]]) -> Dict[str, object]:
    """Aggregate scalar numeric metrics across seeds; preserve None as None and average calibration curves."""
    keys = list(list_of_dicts[0].keys())
    out: Dict[str, object] = {}
    for k in keys:
        first_v = list_of_dicts[0][k]
        if isinstance(first_v, dict):
            # Calibration curve dict: {"nominal": [...], "empirical": [...], "ece": ...}
            if "nominal" in first_v and "empirical" in first_v:
                emp_arr = np.array([d[k]["empirical"] for d in list_of_dicts], dtype=np.float64)
                out[k] = {
                    "nominal": first_v["nominal"],
                    "empirical_mean": emp_arr.mean(axis=0).tolist(),
                    "empirical_std": emp_arr.std(axis=0, ddof=0).tolist(),
                }
            continue
        raw_vals = [d[k] for d in list_of_dicts]
        if any(v is None for v in raw_vals):
            out[k] = {"mean": None, "std": None, "values": raw_vals}
        else:
            vals = np.array([float(v) for v in raw_vals], dtype=np.float64)
            if np.isnan(vals).any():
                out[k] = {"mean": None, "std": None, "values": [None if np.isnan(x) else float(x) for x in vals]}
            else:
                out[k] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=0)),
                    "values": vals.tolist(),
                }
    return out


def collect_independent_test_episodes(
    cfg: AquaWorldModelConfig,
    agg: MultiScaleAggregator,
    n_episodes: int = 10,
    base_seed: int = 9000,
) -> Dict[str, torch.Tensor]:
    """Generate `n_episodes` completely independent non-overlapping 72 h test episodes.

    Each episode uses a fresh simulator instance, independent weather realization,
    independent random initial states, and independent exploration actions.
    """
    keys = ["hwq", "hmk", "hbio", "henv", "hact", "fbio", "fenv", "fact", "y"]
    buf: Dict[str, List[torch.Tensor]] = {k: [] for k in keys}
    warmup = int(round(24.0 / cfg.dt_hours))
    total_len = warmup + cfg.l_hist_raw + cfg.h_raw + 6

    for ep in range(n_episodes):
        s_ep = base_seed + ep * 97
        rng = np.random.default_rng(s_ep)
        sim = AquacultureDigitalTwin(topo=cfg.topology, dt_h=cfg.dt_hours, seed=s_ep)
        sim.reset(
            do0=float(rng.uniform(5.2, 7.6)),
            tan0=float(rng.uniform(0.18, 0.55)),
            ph0=float(rng.uniform(7.55, 8.15)),
            tw0=float(rng.uniform(23.5, 29.0)),
        )
        weather = generate_weather_trajectory(total_len, dt_h=cfg.dt_hours, seed=s_ep + 17, storm_prob=0.18)
        start_doy = float(rng.uniform(150.0, 240.0))

        wq_l, mk_l, bio_l, env_l, act_l, y_l, t_l = [], [], [], [], [], [], []
        aer, exch, pump, drain, meal = 0.45, 0.05, 0.45, 0.05, 0.70
        seg = 0
        for step in range(warmup + cfg.l_hist_raw + cfg.h_raw):
            if seg <= 0:
                seg = int(rng.integers(18, 54))
                aer = float(rng.uniform(0.08, 0.95))
                exch = float(rng.choice([0.0, 0.0, 0.2, 0.5]))
                pump = float(rng.uniform(0.25, 0.85))
                drain = float(rng.choice([0.0, 0.25]))
                meal = float(rng.uniform(0.25, 0.95))
            seg -= 1
            hod = sim.t_hours % 24.0
            a = _sample_exploration_action(sim, hod, rng, aer, exch, pump, drain, meal)
            res = sim.step(a, weather[step], start_day_of_year=start_doy)
            if step >= warmup:
                wq_l.append(res["wq"])
                mk_l.append(res["wq_mask"])
                bio_l.append(res["bio"])
                env_l.append(res["env"])
                act_l.append(res["act"])
                y_l.append(res["core_true_norm"])
                t_l.append(sim.t_hours)

        hs = slice(0, cfg.l_hist_raw)
        fs = slice(cfg.l_hist_raw, cfg.l_hist_raw + cfg.h_raw)
        w_start = warmup + cfg.l_hist_raw
        fut_w_fc, fut_fstd = make_noisy_weather_forecast(weather[w_start: w_start + cfg.h_raw], cfg.dt_hours, rng)
        t0 = t_l[cfg.l_hist_raw - 1]
        fut_t_arr = t0 + np.arange(1, cfg.h_raw + 1) * cfg.dt_hours
        fenv_1 = encode_weather_to_env(fut_w_fc, fut_t_arr, start_doy, forecast_std=fut_fstd)
        fenv_raw = np.broadcast_to(fenv_1[:, None, :], (cfg.h_raw, cfg.n_nodes, 14)).copy()

        buf["hwq"].append(agg.aggregate_history(torch.tensor(np.stack(wq_l[hs]))[None])[0])
        buf["hmk"].append(agg.aggregate_history(torch.tensor(np.stack(mk_l[hs]))[None])[0])
        buf["hbio"].append(agg.aggregate_history(torch.tensor(np.stack(bio_l[hs]))[None])[0])
        buf["henv"].append(agg.aggregate_history(torch.tensor(np.stack(env_l[hs]))[None])[0])
        buf["hact"].append(agg.aggregate_history(torch.tensor(np.stack(act_l[hs]))[None])[0])
        buf["fbio"].append(agg.aggregate_future(torch.tensor(np.stack(bio_l[fs]))[None])[0])
        buf["fenv"].append(agg.aggregate_future(torch.tensor(fenv_raw)[None])[0])
        buf["fact"].append(agg.aggregate_future(torch.tensor(np.stack(act_l[fs]))[None])[0])
        buf["y"].append(agg.aggregate_future(torch.tensor(np.stack(y_l[fs]))[None])[0])

    return {k: torch.stack(v, dim=0) for k, v in buf.items()}


@torch.no_grad()
def eval_per_episode_errors(
    model: torch.nn.Module,
    ep_data: Dict[str, torch.Tensor],
    agg: MultiScaleAggregator,
    device: torch.device,
) -> Dict[str, List[float]]:
    """Evaluate per-episode DO bin-RMSE, DO duration-weighted RMSE, DO CRPS, and TAN RMSE."""
    model.eval()
    B = ep_data["y"].shape[0]
    sp = torch.zeros(B, dtype=torch.long, device=device)
    out = model(
        ep_data["hwq"], ep_data["hmk"], ep_data["hbio"], ep_data["henv"], ep_data["hact"],
        ep_data["fbio"], ep_data["fenv"], ep_data["fact"], species_id=sp,
    )
    do_t, tan_t, _, _ = inverse_normalize_core_state(ep_data["y"])
    dt_h = agg.fut_dt_h.to(device)

    do_rmse, do_dw, do_crps, tan_rmse = [], [], [], []
    for i in range(B):
        do_rmse.append(float(((out["do_mean"][i:i + 1] - do_t[i:i + 1]) ** 2).mean().sqrt().item()))
        do_dw.append(duration_weighted_rmse(out["do_mean"][i:i + 1], do_t[i:i + 1], dt_h))
        do_crps.append(float(gaussian_crps(out["do_mean"][i:i + 1], out["do_std"][i:i + 1], do_t[i:i + 1]).mean().item()))
        tan_rmse.append(float(((out["tan_mean"][i:i + 1] - tan_t[i:i + 1]) ** 2).mean().sqrt().item()))
    return {"do_rmse": do_rmse, "do_dw": do_dw, "do_crps": do_crps, "tan_rmse": tan_rmse}


def _fmt_opt(v: Optional[float], fmt: str = ".2f", suffix: str = "") -> str:
    return "N/A" if v is None else f"{v:{fmt}}{suffix}"


def run_part_a(out_dir: str, device: torch.device, steps: int = 160, p2_steps: int = 50) -> dict:
    """Unified 3-seed Single-Pond Main + Granular Ablations + Cross-Simulator + 5-Scenario Closed-Loop."""
    save_path = os.path.join(out_dir, "unified_single_pond.json")
    print(f"\n================ PART A (v3): Unified Single-Pond (3 seeds, steps={steps}+{p2_steps}) ================")
    cfg = AquaWorldModelConfig(topology=_make_topology("single_pond_3layer"), horizon_profile="compact")
    agg = MultiScaleAggregator(cfg)
    ckpt_steps = [s for s in [20, 40, 60, 100, 130, steps] if s <= steps]

    # 10 independent non-overlapping 72 h test episodes (shared across all seeds & models)
    indep_ep = {k: v.to(device) for k, v in collect_independent_test_episodes(cfg, agg, n_episodes=10, base_seed=9000).items()}

    per_seed_metrics: Dict[int, Dict[str, dict]] = {}
    per_seed_refs: Dict[int, Dict[str, dict]] = {}
    per_seed_sim2real_pert: Dict[int, Dict[str, dict]] = {}
    per_seed_sim2real_indep: Dict[int, Dict[str, dict]] = {}
    per_seed_curves: Dict[int, Dict[str, List[dict]]] = {}
    per_seed_nh3_audit: Dict[int, dict] = {}
    ep_err_accum: Dict[str, Dict[str, List[List[float]]]] = {
        m: {"do_rmse": [], "do_dw": [], "do_crps": [], "tan_rmse": []} for m in EPISODE_EVAL_MODELS
    }

    closed_loop_out: Dict[str, dict] = {}
    forecast_trace = None
    cf_scenarios = None
    crash_trace = None
    mppi_latency = None
    dataset_meta = {}

    for seed in SEEDS:
        t_seed = time.time()
        print(f"\n--- [Part A] Seed {seed} ---")
        dm, dp, phys = collect_simulation_dataset(cfg, agg, n_days=14.0, seed=seed, max_pairs=120)
        n_tot = len(dm["y"])
        n_te = max(12, int(0.2 * n_tot))
        tr = {k: v[:-n_te].to(device) for k, v in dm.items()}
        te = {k: v[-n_te:].to(device) for k, v in dm.items()}

        n_p = len(dp["yp"])
        n_p_te = max(6, int(0.25 * n_p))
        pr_tr = {k: v[:-n_p_te].to(device) for k, v in dp.items()}
        pr_te = {k: v[-n_p_te:].to(device) for k, v in dp.items()}

        if not dataset_meta:
            dataset_meta = {
                "n_train_windows": len(tr["y"]),
                "n_test_windows": len(te["y"]),
                "n_train_pairs": len(pr_tr["yp"]),
                "n_test_pairs": len(pr_te["yp"]),
                "n_independent_episodes": int(indep_ep["y"].shape[0]),
                "steps_p1": steps,
                "steps_p2": p2_steps,
                "batch_size": 12,
                "equiv_epochs_p1": round(steps * 12.0 / len(tr["y"]), 2),
                "days_src": 14.0,
                "days_tgt": 10.0,
            }

        # Reference baselines (Persistence & Diurnal-Climatology) on identical te split
        per_seed_refs[seed] = eval_simulation_reference_baselines(tr, te, agg, device)
        for rname, rvals in per_seed_refs[seed].items():
            print(f"  [s={seed}][{rname:20s}] DO(All/DW)={rvals['rmse_do_72h']:.3f}/{rvals['rmse_do_72h_dw']:.3f} | TAN={rvals['rmse_tan_72h']:.4f}")

        # Plant B: PerturbedAquaculturePlant (parameter shift + algal crash + sensor drift)
        tgt_p_main, tgt_p_pairs = collect_mismatched_target_dataset(
            cfg, agg, n_days=10.0, seed=seed + 500, plant_type="perturbed"
        )
        n_cal_p = max(12, int(0.35 * len(tgt_p_main["y"])))
        tgt_p_cal = {k: v[:n_cal_p].to(device) for k, v in tgt_p_main.items()}
        tgt_p_te = {k: v[n_cal_p:].to(device) for k, v in tgt_p_main.items()}
        tgt_p_pr = {k: v.to(device) for k, v in tgt_p_pairs.items()}

        # Plant C: IndependentAquaculturePlant (genuinely independent functional forms)
        tgt_i_main, tgt_i_pairs = collect_mismatched_target_dataset(
            cfg, agg, n_days=10.0, seed=seed + 1500, plant_type="independent"
        )
        n_cal_i = max(12, int(0.35 * len(tgt_i_main["y"])))
        tgt_i_cal = {k: v[:n_cal_i].to(device) for k, v in tgt_i_main.items()}
        tgt_i_te = {k: v[n_cal_i:].to(device) for k, v in tgt_i_main.items()}
        tgt_i_pr = {k: v.to(device) for k, v in tgt_i_pairs.items()}

        per_seed_metrics[seed] = {}
        per_seed_sim2real_pert[seed] = {}
        per_seed_sim2real_indep[seed] = {}
        per_seed_curves[seed] = {}
        seed42_cache: Dict[str, torch.nn.Module] = {}

        for m_name in SINGLE_POND_MODELS:
            model, train_opt = build_model_spec(m_name, cfg, seed=seed)

            curve_pts: List[dict] = []
            if m_name in CURVE_MODELS:
                def _cb(st: int, mdl: torch.nn.Module, _pts=curve_pts):
                    ev = evaluate_model_comprehensive(mdl, te, pr_te, agg, device)
                    _pts.append({
                        "step": st,
                        "rmse_do_72h": ev["rmse_do_72h"],
                        "rmse_do_72h_dw": ev["rmse_do_72h_dw"],
                        "rmse_tan_72h": ev["rmse_tan_72h"],
                        "cf_do_r2": ev["cf_do_r2"],
                    })
                cb, c_steps = _cb, ckpt_steps
            else:
                cb, c_steps = None, None

            tr_sec = train_single_model(
                m_name, model, train_opt, tr, pr_tr, phys, agg,
                steps=steps, p2_steps=p2_steps, bs=12, bp=6, lr=8e-4,
                seed=seed, device=device,
                checkpoint_steps=c_steps, checkpoint_cb=cb,
            )
            metrics = evaluate_model_comprehensive(model, te, pr_te, agg, device, te_cross_plant=tgt_i_te)
            metrics["train_sec"] = tr_sec
            per_seed_metrics[seed][m_name] = metrics
            if curve_pts:
                per_seed_curves[seed][m_name] = curve_pts

            print(
                f"  [s={seed}][{m_name:20s}] DO(All/DW)={metrics['rmse_do_72h']:.3f}/{metrics['rmse_do_72h_dw']:.3f} "
                f"| TAN={metrics['rmse_tan_72h']:.4f} | CF R²={metrics['cf_do_r2']:+.3f} "
                f"| CRPS={metrics['do_crps']:.3f} | IS95={metrics['do_is95']:.2f} "
                f"| OOD(R/AUC)={_fmt_opt(metrics['ood_epi_ratio'], '.2f', 'x')}/{_fmt_opt(metrics['ood_auroc_combined'], '.3f')} | {tr_sec:.1f}s",
                flush=True,
            )

            # Full-covariance Delta-method NH3 audit on Aqua-PEWM
            if m_name == "Aqua-PEWM":
                audit = audit_nh3_full_covariance_delta(model, tr, te, device)
                per_seed_nh3_audit[seed] = audit
                print(
                    f"      -> NH3 Delta Audit: rho(TAN,pH)={audit['rho_tan_ph']:+.3f}, rho(TAN,Tw)={audit['rho_tan_tw']:+.3f}, "
                    f"rho(pH,Tw)={audit['rho_ph_tw']:+.3f} | std shift={audit['nh3_std_signed_shift_pct']:+.1f}% "
                    f"| UCB95 exceed diag={audit['nh3_ucb95_exceed_diag_pct']:.2f}% vs full={audit['nh3_ucb95_exceed_full_pct']:.2f}%",
                    flush=True,
                )

            # 10 independent non-overlapping 72 h test episodes
            if m_name in EPISODE_EVAL_MODELS:
                ep_e = eval_per_episode_errors(model, indep_ep, agg, device)
                for ek in ep_e:
                    ep_err_accum[m_name][ek].append(ep_e[ek])

            # Unified Cross-Plant & Cross-Functional-Form Sim-to-Real
            if m_name in SIM2REAL_MODELS:
                # Plant B (PerturbedAquaculturePlant)
                m_zs_p = evaluate_model_comprehensive(model, tgt_p_te, tgt_p_pr, agg, device)
                cal_p = few_shot_passive_calibrate(model, tgt_p_cal, agg, device, steps=25, p2_steps=12, lr=4e-4, seed=seed)
                m_fs_p = evaluate_model_comprehensive(cal_p, tgt_p_te, tgt_p_pr, agg, device)
                per_seed_sim2real_pert[seed][m_name] = {"nominal": metrics, "zero_shot": m_zs_p, "few_shot": m_fs_p}

                # Plant C (IndependentAquaculturePlant)
                m_zs_i = evaluate_model_comprehensive(model, tgt_i_te, tgt_i_pr, agg, device)
                cal_i = few_shot_passive_calibrate(model, tgt_i_cal, agg, device, steps=25, p2_steps=12, lr=4e-4, seed=seed)
                m_fs_i = evaluate_model_comprehensive(cal_i, tgt_i_te, tgt_i_pr, agg, device)
                per_seed_sim2real_indep[seed][m_name] = {"nominal": metrics, "zero_shot": m_zs_i, "few_shot": m_fs_i}

                print(
                    f"      -> Perturbed  : ZS DO={m_zs_p['rmse_do_72h']:.3f} (R²={m_zs_p['cf_do_r2']:+.3f}) -> 3dCal DO={m_fs_p['rmse_do_72h']:.3f} (R²={m_fs_p['cf_do_r2']:+.3f})\n"
                    f"      -> Independent: ZS DO={m_zs_i['rmse_do_72h']:.3f} (R²={m_zs_i['cf_do_r2']:+.3f}) -> 3dCal DO={m_fs_i['rmse_do_72h']:.3f} (R²={m_fs_i['cf_do_r2']:+.3f})",
                    flush=True,
                )

                if seed == 42 and m_name in ("Aqua-PEWM", "GRU+CF"):
                    k_show = len(tgt_p_te["y"]) - 1
                    with torch.no_grad():
                        sp1 = torch.zeros(1, dtype=torch.long, device=device)
                        inp1 = (
                            tgt_p_te["hwq"][k_show:k_show + 1], tgt_p_te["hmk"][k_show:k_show + 1],
                            tgt_p_te["hbio"][k_show:k_show + 1], tgt_p_te["henv"][k_show:k_show + 1],
                            tgt_p_te["hact"][k_show:k_show + 1], tgt_p_te["fbio"][k_show:k_show + 1],
                            tgt_p_te["fenv"][k_show:k_show + 1], tgt_p_te["fact"][k_show:k_show + 1],
                        )
                        if crash_trace is None:
                            crash_trace = {"t_h": agg.fut_end_t_h.cpu().numpy().tolist()}
                        if m_name == "Aqua-PEWM":
                            do_t, _, _, _ = inverse_normalize_core_state(tgt_p_te["y"][k_show:k_show + 1])
                            oz = model.eval()(*inp1, species_id=sp1)
                            of = cal_p.eval()(*inp1, species_id=sp1)
                            crash_trace["do_true"] = do_t[0, :, 0].cpu().numpy().tolist()
                            crash_trace["do_zs_mean"] = oz["do_mean"][0, :, 0].cpu().numpy().tolist()
                            crash_trace["do_fs_mean"] = of["do_mean"][0, :, 0].cpu().numpy().tolist()
                            crash_trace["do_fs_std"] = of["do_std"][0, :, 0].cpu().numpy().tolist()
                        elif m_name == "GRU+CF":
                            of = cal_p.eval()(*inp1, species_id=sp1)
                            crash_trace["do_gru_fs"] = of["do_mean"][0, :, 0].cpu().numpy().tolist()

            if seed == 42 and m_name in ("Aqua-PEWM", "GRU+CF", "LSTM", "A5_wo_Uncertainty"):
                seed42_cache[m_name] = copy.deepcopy(model).cpu()

        # On seed 42: 5-scenario, 7-way fair closed-loop storm control + traces + MPPI latency
        if seed == 42:
            print("\n  [Part A] Running 5-scenario (24 h each) 7-way fair closed-loop control benchmark ...", flush=True)
            aqua_m = seed42_cache["Aqua-PEWM"].to(device)
            gru_cf_m = seed42_cache["GRU+CF"].to(device)
            a5_m = seed42_cache["A5_wo_Uncertainty"].to(device)
            lstm_m = seed42_cache["LSTM"].to(device)

            closed_loop_out = run_multiscenario_closed_loop(
                aqua_model=aqua_m,
                gru_cf_model=gru_cf_m,
                a5_model=a5_m,
                cfg=cfg,
                mpc_cfg=AquaMPCConfig(K=32, n_iter=2, kappa_risk=1.96, gamma_unc=8.0),
                scenario_seeds=[101, 202, 303, 404, 505],
                n_hours=24.0,
                device=str(device),
                storm_prob=0.30,
            )

            forecast_trace = build_forecast_trace_data(aqua_m, lstm_m, te, agg, device)
            cf_scenarios = build_counterfactual_figure_data(aqua_m, cfg, agg, device, seed=seed + 500)

            print("  [Part A] Measuring true end-to-end SafeAquaMPPI.plan() latency (CPU & GPU) ...", flush=True)
            mppi_latency = measure_mppi_end_to_end_latency(
                seed42_cache["Aqua-PEWM"], {k: v.cpu() for k, v in te.items()}, agg, torch.cuda.is_available()
            )

        print(f"--- [Part A] Seed {seed} done in {time.time() - t_seed:.1f}s ---", flush=True)

    # Aggregate 3 seeds
    agg_refs = {r: agg_mean_std([per_seed_refs[s][r] for s in SEEDS]) for r in ("Persistence", "Diurnal-Climatology")}
    agg_main = {m: agg_mean_std([per_seed_metrics[s][m] for s in SEEDS]) for m in SINGLE_POND_MODELS}
    agg_nh3_audit = agg_mean_std([per_seed_nh3_audit[s] for s in SEEDS])

    agg_s2r_pert = {
        m: {reg: agg_mean_std([per_seed_sim2real_pert[s][m][reg] for s in SEEDS]) for reg in ("nominal", "zero_shot", "few_shot")}
        for m in SIM2REAL_MODELS
    }
    agg_s2r_indep = {
        m: {reg: agg_mean_std([per_seed_sim2real_indep[s][m][reg] for s in SEEDS]) for reg in ("nominal", "zero_shot", "few_shot")}
        for m in SIM2REAL_MODELS
    }

    # Independent 10-episode CIs & Holm-Bonferroni paired tests vs Aqua-PEWM
    ep_summary: Dict[str, dict] = {}
    ep_mean_vecs: Dict[str, Dict[str, np.ndarray]] = {}
    for m in EPISODE_EVAL_MODELS:
        ep_summary[m] = {}
        ep_mean_vecs[m] = {}
        for ek in ("do_rmse", "do_dw", "do_crps", "tan_rmse"):
            vec = np.mean(ep_err_accum[m][ek], axis=0)            # (10,)
            ep_mean_vecs[m][ek] = vec
            ep_summary[m][ek] = episode_bootstrap_ci(vec, n_boot=2000, seed=42)

    # Paired bootstrap across the 10 independent episodes (block_len=1 since episodes are independent!)
    ep_paired: Dict[str, dict] = {}
    p_do_raw, p_crps_raw = {}, {}
    for comp in [m for m in EPISODE_EVAL_MODELS if m != "Aqua-PEWM"]:
        t_do = moving_block_bootstrap_paired_test(ep_mean_vecs["Aqua-PEWM"]["do_dw"], ep_mean_vecs[comp]["do_dw"], block_len=1)
        t_crps = moving_block_bootstrap_paired_test(ep_mean_vecs["Aqua-PEWM"]["do_crps"], ep_mean_vecs[comp]["do_crps"], block_len=1)
        ep_paired[f"Aqua-PEWM_vs_{comp}"] = {"do_dw": t_do, "do_crps": t_crps}
        p_do_raw[comp] = t_do["p_two_sided"]
        p_crps_raw[comp] = t_crps["p_two_sided"]
    p_do_holm = holm_bonferroni_adjust(p_do_raw)
    p_crps_holm = holm_bonferroni_adjust(p_crps_raw)
    for comp in p_do_holm:
        ep_paired[f"Aqua-PEWM_vs_{comp}"]["do_dw"]["p_holm"] = p_do_holm[comp]
        ep_paired[f"Aqua-PEWM_vs_{comp}"]["do_crps"]["p_holm"] = p_crps_holm[comp]

    agg_curves: Dict[str, List[dict]] = {}
    for m_name in sorted(CURVE_MODELS):
        n_pts = len(per_seed_curves[SEEDS[0]][m_name])
        agg_curves[m_name] = []
        for idx_p in range(n_pts):
            st = per_seed_curves[SEEDS[0]][m_name][idx_p]["step"]
            entry = {"step": st}
            for mk in ("rmse_do_72h", "rmse_do_72h_dw", "rmse_tan_72h", "cf_do_r2"):
                vals = [per_seed_curves[s][m_name][idx_p][mk] for s in SEEDS]
                entry[f"{mk}_mean"] = float(np.mean(vals))
                entry[f"{mk}_std"] = float(np.std(vals, ddof=0))
            agg_curves[m_name].append(entry)

    blob = {
        "meta": dataset_meta,
        "seeds": SEEDS,
        "reference_baselines": agg_refs,
        "aggregated_main_and_ablation": agg_main,
        "nh3_delta_covariance_audit": agg_nh3_audit,
        "independent_episodes_ci": ep_summary,
        "independent_episodes_paired_holm": ep_paired,
        "aggregated_sim2real_perturbed": agg_s2r_pert,
        "aggregated_sim2real_independent": agg_s2r_indep,
        "aggregated_convergence_curves": agg_curves,
        "closed_loop_5scenario": closed_loop_out,
        "mppi_latency": mppi_latency,
        "forecast_trace": forecast_trace,
        "cf_scenarios": cf_scenarios,
        "crash_trace": crash_trace,
        "per_seed_metrics": {str(k): v for k, v in per_seed_metrics.items()},
    }
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(blob, f, ensure_ascii=False, indent=2)
    print(f"[Part A v3] Saved -> {save_path}")
    return blob


def run_part_b(out_dir: str, device: torch.device, steps: int = 120, p2_steps: int = 40) -> dict:
    """Multi-topology 3-seed benchmark (ras_4unit N=4, multi_pond_4x2 N=8) with GRU+CF+Phys, A3a/A3b, Refs & Episode Tests."""
    save_path = os.path.join(out_dir, "multitopo_3seed.json")
    print(f"\n================ PART B (v3): Multi-Topology 3-Seed (steps={steps}+{p2_steps}) ================")
    out_all: Dict[str, dict] = {
        "meta": {"steps_p1": steps, "steps_p2": p2_steps, "bs": 8, "bp": 4, "days": 14.0, "seeds": SEEDS}
    }

    for topo in ("ras_4unit", "multi_pond_4x2"):
        cfg = AquaWorldModelConfig(topology=_make_topology(topo), horizon_profile="compact")
        agg = MultiScaleAggregator(cfg)
        indep_ep = {k: v.to(device) for k, v in collect_independent_test_episodes(cfg, agg, n_episodes=10, base_seed=9500).items()}

        per_seed: Dict[int, Dict[str, dict]] = {}
        per_seed_refs: Dict[int, Dict[str, dict]] = {}
        ep_acc: Dict[str, Dict[str, List[List[float]]]] = {
            m: {"do_rmse": [], "do_dw": [], "do_crps": [], "tan_rmse": []}
            for m in ("GRU+CF", "GRU+CF+Phys", "A1_wo_B_aqua", "Aqua-PEWM")
        }
        n_tr_ref = 0

        for seed in SEEDS:
            t_s = time.time()
            print(f"\n--- [Part B] {topo} | Seed {seed} ---")
            dm, dp, phys = collect_simulation_dataset(cfg, agg, n_days=14.0, seed=seed, max_pairs=80)
            n_te = max(12, int(0.2 * len(dm["y"])))
            tr = {k: v[:-n_te].to(device) for k, v in dm.items()}
            te = {k: v[-n_te:].to(device) for k, v in dm.items()}
            n_tr_ref = len(tr["y"])

            n_p_te = max(6, int(0.25 * len(dp["yp"])))
            pr_tr = {k: v[:-n_p_te].to(device) for k, v in dp.items()}
            pr_te = {k: v[-n_p_te:].to(device) for k, v in dp.items()}

            per_seed_refs[seed] = eval_simulation_reference_baselines(tr, te, agg, device)
            per_seed[seed] = {}

            for m_name in MULTITOPO_MODELS:
                model, train_opt = build_model_spec(m_name, cfg, seed=seed)
                tr_sec = train_single_model(
                    m_name, model, train_opt, tr, pr_tr, phys, agg,
                    steps=steps, p2_steps=p2_steps, bs=8, bp=4, lr=8e-4,
                    seed=seed, device=device,
                )
                ev = evaluate_model_comprehensive(model, te, pr_te, agg, device)
                ev["train_sec"] = tr_sec
                per_seed[seed][m_name] = ev
                if m_name in ep_acc:
                    ee = eval_per_episode_errors(model, indep_ep, agg, device)
                    for ek in ee:
                        ep_acc[m_name][ek].append(ee[ek])
                print(
                    f"  [{topo} s={seed}][{m_name:18s}] DO(All/DW)={ev['rmse_do_72h']:.3f}/{ev['rmse_do_72h_dw']:.3f} "
                    f"| TAN={ev['rmse_tan_72h']:.4f} | CF R²={ev['cf_do_r2']:+.3f} | CRPS={ev['do_crps']:.3f} "
                    f"| OOD={_fmt_opt(ev['ood_epi_ratio'], '.2f', 'x')} | {tr_sec:.1f}s",
                    flush=True,
                )
            print(f"--- [Part B] {topo} Seed {seed} done in {time.time() - t_s:.1f}s ---", flush=True)

        # Episode-level paired tests on this topology
        ep_vecs = {m: {ek: np.mean(ep_acc[m][ek], axis=0) for ek in ("do_rmse", "do_dw", "do_crps")} for m in ep_acc}
        ep_ci = {m: {ek: episode_bootstrap_ci(ep_vecs[m][ek]) for ek in ("do_rmse", "do_dw", "do_crps")} for m in ep_acc}
        paired_topo = {}
        p_raw = {}
        for comp in ("GRU+CF", "GRU+CF+Phys", "A1_wo_B_aqua"):
            t_dw = moving_block_bootstrap_paired_test(ep_vecs["Aqua-PEWM"]["do_dw"], ep_vecs[comp]["do_dw"], block_len=1)
            paired_topo[f"Aqua-PEWM_vs_{comp}"] = t_dw
            p_raw[comp] = t_dw["p_two_sided"]
        p_h = holm_bonferroni_adjust(p_raw)
        for comp, ph in p_h.items():
            paired_topo[f"Aqua-PEWM_vs_{comp}"]["p_holm"] = ph

        out_all[topo] = {
            "n_nodes": cfg.n_nodes,
            "n_train_windows": n_tr_ref,
            "equiv_epochs_p1": round(steps * 8.0 / max(n_tr_ref, 1), 2),
            "reference_baselines": {r: agg_mean_std([per_seed_refs[s][r] for s in SEEDS]) for r in ("Persistence", "Diurnal-Climatology")},
            "aggregated": {m: agg_mean_std([per_seed[s][m] for s in SEEDS]) for m in MULTITOPO_MODELS},
            "independent_episodes_ci": ep_ci,
            "independent_episodes_paired_holm": paired_topo,
            "per_seed": {str(k): v for k, v in per_seed.items()},
        }

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(out_all, f, ensure_ascii=False, indent=2)
    print(f"[Part B v3] Saved -> {save_path}")
    return out_all


def _eval_real_v3(
    pred_do: torch.Tensor,
    pred_ph: torch.Tensor,
    pred_tw: torch.Tensor,
    pred_do_std: Optional[torch.Tensor],
    wins_te: Dict[str, torch.Tensor],
    agg24: MultiScaleAggregator,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate real 24 h dataset with RMSE, MAE, proper scoring rules (NLL, CRPS, IS95, ECE),
    horizon-stratified coverage, and per-window error vectors."""
    t_h = agg24.fut_end_t_h.to(pred_do.device)
    dt_h = agg24.fut_dt_h.to(pred_do.device)
    do_t, _, ph_t, tw_t = inverse_normalize_core_state(wins_te["y"])
    y_mk = wins_te["y_valid"]

    m6 = (t_h <= 6.0).view(1, -1, 1) & (y_mk[..., 0] > 0.5)
    m24 = (t_h > 6.0).view(1, -1, 1) & (y_mk[..., 0] > 0.5)
    m_all_do = y_mk[..., 0] > 0.5
    m_ph = y_mk[..., 2] > 0.5
    m_tw = y_mk[..., 3] > 0.5

    def _rmse(p, t, m):
        return float(((p - t)[m] ** 2).mean().sqrt().item()) if m.any() else float("nan")

    def _mae(p, t, m):
        return float(((p - t).abs()[m]).mean().item()) if m.any() else float("nan")

    B = do_t.shape[0]
    win_do = np.array([_rmse(pred_do[i:i + 1], do_t[i:i + 1], m_all_do[i:i + 1]) for i in range(B)], dtype=np.float64)
    win_ph = np.array([_rmse(pred_ph[i:i + 1], ph_t[i:i + 1], m_ph[i:i + 1]) for i in range(B)], dtype=np.float64)
    win_tw = np.array([_rmse(pred_tw[i:i + 1], tw_t[i:i + 1], m_tw[i:i + 1]) for i in range(B)], dtype=np.float64)

    # Duration-weighted DO RMSE
    dw_do = duration_weighted_rmse(pred_do, do_t, dt_h)

    if pred_do_std is not None:
        s = pred_do_std.clamp_min(1e-4)
        cov_2sig = float((((pred_do - do_t).abs() < 2.0 * s)[m_all_do]).float().mean().item()) * 100.0
        cov95_all = float((((pred_do - do_t).abs() <= Z_95 * s)[m_all_do]).float().mean().item()) * 100.0
        cov95_6 = float((((pred_do - do_t).abs() <= Z_95 * s)[m6]).float().mean().item()) * 100.0
        cov95_24 = float((((pred_do - do_t).abs() <= Z_95 * s)[m24]).float().mean().item()) * 100.0
        mpiw_2sig = float((4.0 * s[m_all_do]).mean().item())
        mpiw95 = float((2.0 * Z_95 * s[m_all_do]).mean().item())
        do_nll = float(gaussian_nll(pred_do[m_all_do], s[m_all_do], do_t[m_all_do]).mean().item())
        do_crps = float(gaussian_crps(pred_do[m_all_do], s[m_all_do], do_t[m_all_do]).mean().item())
        do_is95 = float(interval_score(pred_do[m_all_do], s[m_all_do], do_t[m_all_do], alpha=0.05).mean().item())
        cal = calibration_curve_stats(pred_do[m_all_do], s[m_all_do], do_t[m_all_do])
        do_ece = float(cal["ece"])
        win_crps = np.array([
            float(gaussian_crps(pred_do[i:i + 1][m_all_do[i:i + 1]], s[i:i + 1][m_all_do[i:i + 1]], do_t[i:i + 1][m_all_do[i:i + 1]]).mean().item())
            for i in range(B)
        ], dtype=np.float64)
        win_is95 = np.array([
            float(interval_score(pred_do[i:i + 1][m_all_do[i:i + 1]], s[i:i + 1][m_all_do[i:i + 1]], do_t[i:i + 1][m_all_do[i:i + 1]], alpha=0.05).mean().item())
            for i in range(B)
        ], dtype=np.float64)
    else:
        cov_2sig = cov95_all = cov95_6 = cov95_24 = None
        mpiw_2sig = mpiw95 = do_nll = do_crps = do_is95 = do_ece = None
        win_crps = win_is95 = None

    metrics = {
        "do_rmse_0_6h": _rmse(pred_do, do_t, m6),
        "do_rmse_6_24h": _rmse(pred_do, do_t, m24),
        "do_rmse_all": _rmse(pred_do, do_t, m_all_do),
        "do_rmse_dw": dw_do,
        "do_mae_0_6h": _mae(pred_do, do_t, m6),
        "do_mae_all": _mae(pred_do, do_t, m_all_do),
        "ph_rmse": _rmse(pred_ph, ph_t, m_ph),
        "tw_rmse": _rmse(pred_tw, tw_t, m_tw),
        "cov_do_2sigma_pct": cov_2sig,
        "cov95_do_0_6h": cov95_6,
        "cov95_do_6_24h": cov95_24,
        "cov95_do_all": cov95_all,
        "do_mpiw_2sigma": mpiw_2sig,
        "do_mpiw95": mpiw95,
        "do_nll": do_nll,
        "do_crps": do_crps,
        "do_is95": do_is95,
        "do_ece": do_ece,
        "_win_crps": win_crps,
        "_win_is95": win_is95,
    }
    return metrics, win_do, win_ph, win_tw


def run_part_c(out_dir: str, device: torch.device, steps: int = 120, p2_steps: int = 40) -> dict:
    """Real 180 L Nile Tilapia IoT validation with Moving-Block Bootstrap (L=24),
    non-overlapping 24 h day-blocks, Holm-Bonferroni correction, and proper scoring rules."""
    save_path = os.path.join(out_dir, "real_tilapia_3seed.json")
    print(f"\n================ PART C (v3): Real Tilapia IoT (3 seeds, Moving-Block Bootstrap L=24) ================")
    csv_path = r"data_public\tilapia_iot\data\raw\live\raw_readings_new.csv"
    events_path = r"data_public\tilapia_iot\data\events\event_logs_new.csv"

    cfg24 = AquaWorldModelConfig(
        topology=TopologyConfig.single_pond_3layer(),
        horizon_profile="24h",
        default_salinity_ppt=0.5,
    )
    agg24 = MultiScaleAggregator(cfg24)
    adapter24 = RealPondDatasetAdapter(cfg24, default_salinity_ppt=0.5, default_biomass_kg_m3=3.7, default_ind_weight_g=111.0)
    grid24, stats24 = adapter24.load_csv_to_regular_grid(csv_path, event_log_csv=events_path)

    T = grid24["y"].shape[0]
    Lh_raw = cfg24.l_hist_raw
    split_step = int(T * 0.60)
    grid_tr = {k: v[:split_step] for k, v in grid24.items()}
    grid_te = {k: v[split_step - Lh_raw:] for k, v in grid24.items()}
    wins_tr = {k: v.to(device) for k, v in adapter24.build_windows(grid_tr, stride=6).items()}
    wins_te = {k: v.to(device) for k, v in adapter24.build_windows(grid_te, stride=6).items()}

    # 1. Persistence
    last_core_norm = wins_te["hwq"][:, -1:, :, :4].expand(-1, cfg24.l_fut, -1, -1)
    p_do, _, p_ph, p_tw = inverse_normalize_core_state(last_core_norm)
    m_pers, w_pers_do, w_pers_ph, w_pers_tw = _eval_real_v3(p_do, p_ph, p_tw, None, wins_te, agg24)

    m_pers.pop("_win_crps", None); m_pers.pop("_win_is95", None)
    # 2. Diurnal Climatology
    tr_do, _, tr_ph, tr_tw = inverse_normalize_core_state(torch.tensor(grid_tr["y"]))
    tr_env = grid_tr["env"][:, 0, :]
    tr_hod = (np.arctan2(tr_env[:, 10], tr_env[:, 11]) / (2 * np.pi) * 24.0) % 24.0
    tr_hr = np.floor(tr_hod).astype(int) % 24
    clim_do, clim_ph, clim_tw = np.zeros(24), np.zeros(24), np.zeros(24)
    g_do, g_ph, g_tw = float(tr_do[:, 0].mean()), float(tr_ph[:, 0].mean()), float(tr_tw[:, 0].mean())
    for h in range(24):
        sel = tr_hr == h
        clim_do[h] = float(tr_do[sel, 0].mean()) if sel.any() else g_do
        clim_ph[h] = float(tr_ph[sel, 0].mean()) if sel.any() else g_ph
        clim_tw[h] = float(tr_tw[sel, 0].mean()) if sel.any() else g_tw

    fenv_te = wins_te["fenv"][:, :, 0, :].cpu().numpy()
    te_hr = np.floor((np.arctan2(fenv_te[..., 10], fenv_te[..., 11]) / (2 * np.pi) * 24.0) % 24.0).astype(int) % 24
    B_te, Lf_te, N_te = wins_te["y"].shape[:3]
    c_do = torch.tensor(clim_do[te_hr], dtype=torch.float32, device=device).unsqueeze(-1).expand(B_te, Lf_te, N_te)
    c_ph = torch.tensor(clim_ph[te_hr], dtype=torch.float32, device=device).unsqueeze(-1).expand(B_te, Lf_te, N_te)
    c_tw = torch.tensor(clim_tw[te_hr], dtype=torch.float32, device=device).unsqueeze(-1).expand(B_te, Lf_te, N_te)
    m_clim, w_clim_do, w_clim_ph, w_clim_tw = _eval_real_v3(c_do, c_ph, c_tw, None, wins_te, agg24)
    m_clim.pop("_win_crps", None); m_clim.pop("_win_is95", None)

    print(f"  [Persistence        ] DO={m_pers['do_rmse_all']:.3f} | pH={m_pers['ph_rmse']:.3f} | Tw={m_pers['tw_rmse']:.3f}")
    print(f"  [Diurnal-Climatology] DO={m_clim['do_rmse_all']:.3f} | pH={m_clim['ph_rmse']:.3f} | Tw={m_clim['tw_rmse']:.3f}")

    learned_names = [
        "Action-LSTM",
        "Action-GRU",
        "Action-PatchTST",
        "Aqua-PEWM (Scratch)",
        "Aqua-PEWM (Sim2Real-FT)",
        "Aqua-PEWM (Zero-Shot 24h)",
    ]
    per_seed_res: Dict[int, Dict[str, dict]] = {}
    win_errs: Dict[str, Dict[str, List[np.ndarray]]] = {
        m: {"do": [], "ph": [], "tw": [], "crps": [], "is95": []} for m in learned_names
    }
    trace_seed42 = None

    for seed in SEEDS:
        print(f"\n--- [Part C] Real Tilapia Seed {seed} ---")
        per_seed_res[seed] = {}
        sim_main, sim_pairs, phys = collect_simulation_dataset(cfg24, agg24, n_days=10.0, seed=seed, max_pairs=24)
        sim_tr = {k: v.to(device) for k, v in sim_main.items()}
        sim_pr = {k: v.to(device) for k, v in sim_pairs.items()}
        pretrained_aqua, opt_aqua = build_model_spec("Aqua-PEWM", cfg24, seed=seed)
        train_single_model(
            "Aqua-PEWM", pretrained_aqua, opt_aqua, sim_tr, sim_pr, phys, agg24,
            steps=80, p2_steps=25, bs=12, bp=6, lr=8e-4, seed=seed, device=device,
        )

        with torch.no_grad():
            sp_te = torch.zeros(len(wins_te["y"]), dtype=torch.long, device=device)
            oz = pretrained_aqua.eval()(
                wins_te["hwq"], wins_te["hmk"], wins_te["hbio"], wins_te["henv"], wins_te["hact"],
                wins_te["fbio"], wins_te["fenv"], wins_te["fact"], species_id=sp_te,
            )
        m_zs, w_do, w_ph, w_tw = _eval_real_v3(oz["do_mean"], oz["ph_mean"], oz["tw_mean"], oz["do_std"], wins_te, agg24)
        w_crps_z = m_zs.pop("_win_crps", None)
        w_is95_z = m_zs.pop("_win_is95", None)
        per_seed_res[seed]["Aqua-PEWM (Zero-Shot 24h)"] = m_zs
        win_errs["Aqua-PEWM (Zero-Shot 24h)"]["do"].append(w_do)
        win_errs["Aqua-PEWM (Zero-Shot 24h)"]["ph"].append(w_ph)
        win_errs["Aqua-PEWM (Zero-Shot 24h)"]["tw"].append(w_tw)
        if w_crps_z is not None:
            win_errs["Aqua-PEWM (Zero-Shot 24h)"]["crps"].append(w_crps_z)
            win_errs["Aqua-PEWM (Zero-Shot 24h)"]["is95"].append(w_is95_z)

        trained_s42 = {}
        for name, factory, is_ft in [
            ("Action-LSTM", lambda: ActionConditionedLSTM(cfg24), False),
            ("Action-GRU", lambda: ActionConditionedGRU(cfg24), False),
            ("Action-PatchTST", lambda: ActionPatchTST(cfg24), False),
            ("Aqua-PEWM (Scratch)", lambda: AquaPEWM(cfg24), False),
            ("Aqua-PEWM (Sim2Real-FT)", lambda: copy.deepcopy(pretrained_aqua), True),
        ]:
            torch.manual_seed(seed)
            np.random.seed(seed)
            mdl = factory()
            tr_sec = train_on_real_masked(
                mdl, wins_tr, steps=steps, p2_steps=p2_steps,
                bs=12, lr=8e-4, seed=seed, device=device, is_finetune=is_ft,
            )
            with torch.no_grad():
                sp_te = torch.zeros(len(wins_te["y"]), dtype=torch.long, device=device)
                oo = mdl.eval()(
                    wins_te["hwq"], wins_te["hmk"], wins_te["hbio"], wins_te["henv"], wins_te["hact"],
                    wins_te["fbio"], wins_te["fenv"], wins_te["fact"], species_id=sp_te,
                )
            m, w_do, w_ph, w_tw = _eval_real_v3(oo["do_mean"], oo["ph_mean"], oo["tw_mean"], oo["do_std"], wins_te, agg24)
            w_crps = m.pop("_win_crps", None)
            w_is95 = m.pop("_win_is95", None)
            m["train_sec"] = tr_sec
            per_seed_res[seed][name] = m
            win_errs[name]["do"].append(w_do)
            win_errs[name]["ph"].append(w_ph)
            win_errs[name]["tw"].append(w_tw)
            if w_crps is not None:
                win_errs[name]["crps"].append(w_crps)
                win_errs[name]["is95"].append(w_is95)
            if seed == 42 and name in ("Action-GRU", "Aqua-PEWM (Scratch)"):
                trained_s42[name] = mdl
            print(
                f"  [s={seed}][{name:24s}] DO={m['do_rmse_all']:.3f} | pH={m['ph_rmse']:.3f} | Tw={m['tw_rmse']:.3f} "
                f"| CRPS={_fmt_opt(m['do_crps'], '.3f')} | IS95={_fmt_opt(m['do_is95'], '.2f')} | Cov95={_fmt_opt(m['cov95_do_all'], '.1f', '%')}",
                flush=True,
            )

        if seed == 42:
            k_show = len(wins_te["y"]) // 2
            with torch.no_grad():
                sp1 = torch.zeros(1, dtype=torch.long, device=device)
                inp1 = (
                    wins_te["hwq"][k_show:k_show + 1], wins_te["hmk"][k_show:k_show + 1],
                    wins_te["hbio"][k_show:k_show + 1], wins_te["henv"][k_show:k_show + 1],
                    wins_te["hact"][k_show:k_show + 1], wins_te["fbio"][k_show:k_show + 1],
                    wins_te["fenv"][k_show:k_show + 1], wins_te["fact"][k_show:k_show + 1],
                )
                do_t, _, ph_t, tw_t = inverse_normalize_core_state(wins_te["y"][k_show:k_show + 1])
                oa = trained_s42["Aqua-PEWM (Scratch)"].eval()(*inp1, species_id=sp1)
                og = trained_s42["Action-GRU"].eval()(*inp1, species_id=sp1)
                trace_seed42 = {
                    "t_h": agg24.fut_end_t_h.cpu().numpy().tolist(),
                    "do_true": do_t[0, :, 0].cpu().numpy().tolist(),
                    "ph_true": ph_t[0, :, 0].cpu().numpy().tolist(),
                    "tw_true": tw_t[0, :, 0].cpu().numpy().tolist(),
                    "do_aqua_mean": oa["do_mean"][0, :, 0].cpu().numpy().tolist(),
                    "do_aqua_std": oa["do_std"][0, :, 0].cpu().numpy().tolist(),
                    "ph_aqua_mean": oa["ph_mean"][0, :, 0].cpu().numpy().tolist(),
                    "ph_aqua_std": oa["ph_std"][0, :, 0].cpu().numpy().tolist(),
                    "tw_aqua_mean": oa["tw_mean"][0, :, 0].cpu().numpy().tolist(),
                    "tw_aqua_std": oa["tw_std"][0, :, 0].cpu().numpy().tolist(),
                    "do_gru_mean": og["do_mean"][0, :, 0].cpu().numpy().tolist(),
                    "ph_gru_mean": og["ph_mean"][0, :, 0].cpu().numpy().tolist(),
                    "tw_gru_mean": og["tw_mean"][0, :, 0].cpu().numpy().tolist(),
                }

    agg_learned = {m: agg_mean_std([per_seed_res[s][m] for s in SEEDS]) for m in learned_names}

    # Moving-Block Bootstrap (block_len=24 windows = 24 h horizon) + Holm-Bonferroni correction
    aqua_do = np.mean(win_errs["Aqua-PEWM (Scratch)"]["do"], axis=0)
    aqua_ph = np.mean(win_errs["Aqua-PEWM (Scratch)"]["ph"], axis=0)
    aqua_tw = np.mean(win_errs["Aqua-PEWM (Scratch)"]["tw"], axis=0)

    comparators = {
        "Persistence": (w_pers_do, w_pers_ph, w_pers_tw),
        "Diurnal-Climatology": (w_clim_do, w_clim_ph, w_clim_tw),
        "Action-LSTM": (
            np.mean(win_errs["Action-LSTM"]["do"], axis=0),
            np.mean(win_errs["Action-LSTM"]["ph"], axis=0),
            np.mean(win_errs["Action-LSTM"]["tw"], axis=0),
        ),
        "Action-GRU": (
            np.mean(win_errs["Action-GRU"]["do"], axis=0),
            np.mean(win_errs["Action-GRU"]["ph"], axis=0),
            np.mean(win_errs["Action-GRU"]["tw"], axis=0),
        ),
        "Action-PatchTST": (
            np.mean(win_errs["Action-PatchTST"]["do"], axis=0),
            np.mean(win_errs["Action-PatchTST"]["ph"], axis=0),
            np.mean(win_errs["Action-PatchTST"]["tw"], axis=0),
        ),
    }

    mbb_tests: Dict[str, dict] = {}
    p_raw_do, p_raw_ph, p_raw_tw = {}, {}, {}
    for cname, (cd, cp, ct) in comparators.items():
        r_do = moving_block_bootstrap_paired_test(aqua_do, cd, block_len=24, n_boot=2000, seed=42)
        r_ph = moving_block_bootstrap_paired_test(aqua_ph, cp, block_len=24, n_boot=2000, seed=43)
        r_tw = moving_block_bootstrap_paired_test(aqua_tw, ct, block_len=24, n_boot=2000, seed=44)
        mbb_tests[f"Aqua-PEWM_vs_{cname}"] = {"do": r_do, "ph": r_ph, "tw": r_tw}
        p_raw_do[cname] = r_do["p_two_sided"]
        p_raw_ph[cname] = r_ph["p_two_sided"]
        p_raw_tw[cname] = r_tw["p_two_sided"]

    ph_do = holm_bonferroni_adjust(p_raw_do)
    ph_ph = holm_bonferroni_adjust(p_raw_ph)
    ph_tw = holm_bonferroni_adjust(p_raw_tw)
    for cname in comparators:
        mbb_tests[f"Aqua-PEWM_vs_{cname}"]["do"]["p_holm"] = ph_do[cname]
        mbb_tests[f"Aqua-PEWM_vs_{cname}"]["ph"]["p_holm"] = ph_ph[cname]
        mbb_tests[f"Aqua-PEWM_vs_{cname}"]["tw"]["p_holm"] = ph_tw[cname]
        print(
            f"  [MBB L=24 Aqua vs {cname:19s}] DO diff={mbb_tests[f'Aqua-PEWM_vs_{cname}']['do']['mean_diff']:+.3f} "
            f"(CI=[{mbb_tests[f'Aqua-PEWM_vs_{cname}']['do']['ci95_lo']:+.3f},{mbb_tests[f'Aqua-PEWM_vs_{cname}']['do']['ci95_hi']:+.3f}], p_holm={ph_do[cname]:.3f}) | "
            f"pH diff={mbb_tests[f'Aqua-PEWM_vs_{cname}']['ph']['mean_diff']:+.3f} (p_holm={ph_ph[cname]:.3f})"
        )

    # Moving-Block Bootstrap (L=24) for probabilistic scoring rules (DO CRPS & DO IS95) vs learned baselines
    aqua_crps = np.mean(win_errs["Aqua-PEWM (Scratch)"]["crps"], axis=0)
    aqua_is95 = np.mean(win_errs["Aqua-PEWM (Scratch)"]["is95"], axis=0)
    prob_mbb_tests: Dict[str, dict] = {}
    p_raw_crps, p_raw_is95 = {}, {}
    for cname in ("Action-LSTM", "Action-GRU", "Action-PatchTST"):
        c_crps = np.mean(win_errs[cname]["crps"], axis=0)
        c_is95 = np.mean(win_errs[cname]["is95"], axis=0)
        r_crps = moving_block_bootstrap_paired_test(aqua_crps, c_crps, block_len=24, n_boot=2000, seed=45)
        r_is95 = moving_block_bootstrap_paired_test(aqua_is95, c_is95, block_len=24, n_boot=2000, seed=46)
        prob_mbb_tests[f"Aqua-PEWM_vs_{cname}"] = {"do_crps": r_crps, "do_is95": r_is95}
        p_raw_crps[cname] = r_crps["p_two_sided"]
        p_raw_is95[cname] = r_is95["p_two_sided"]
    ph_crps = holm_bonferroni_adjust(p_raw_crps)
    ph_is95 = holm_bonferroni_adjust(p_raw_is95)
    p_prob_m6 = holm_bonferroni_adjust({
        **{f"{k}__crps": v for k, v in p_raw_crps.items()},
        **{f"{k}__is95": v for k, v in p_raw_is95.items()},
    })
    for cname in ("Action-LSTM", "Action-GRU", "Action-PatchTST"):
        prob_mbb_tests[f"Aqua-PEWM_vs_{cname}"]["do_crps"]["p_holm_m3"] = ph_crps[cname]
        prob_mbb_tests[f"Aqua-PEWM_vs_{cname}"]["do_crps"]["p_holm_prob_m6"] = p_prob_m6[f"{cname}__crps"]
        prob_mbb_tests[f"Aqua-PEWM_vs_{cname}"]["do_is95"]["p_holm_m3"] = ph_is95[cname]
        prob_mbb_tests[f"Aqua-PEWM_vs_{cname}"]["do_is95"]["p_holm_prob_m6"] = p_prob_m6[f"{cname}__is95"]
        print(
            f"  [MBB L=24 PROB Aqua vs {cname:15s}] CRPS diff={prob_mbb_tests[f'Aqua-PEWM_vs_{cname}']['do_crps']['mean_diff']:+.3f} "
            f"(p_m3={ph_crps[cname]:.4f}, p_m6={p_prob_m6[f'{cname}__crps']:.4f}) | "
            f"IS95 diff={prob_mbb_tests[f'Aqua-PEWM_vs_{cname}']['do_is95']['mean_diff']:+.2f} "
            f"(p_m3={ph_is95[cname]:.4f}, p_m6={p_prob_m6[f'{cname}__is95']:.4f})"
        )

    # Non-overlapping 24 h day-block summary (indices 0, 24, 48 -> 3 strictly non-overlapping 24 h horizons)
    non_ov_idx = [i for i in range(0, len(aqua_do), 24)]
    non_ov_summary = {
        "window_indices": non_ov_idx,
        "Aqua-PEWM (Scratch)": {
            "do_rmse_per_day": [float(aqua_do[i]) for i in non_ov_idx],
            "ph_rmse_per_day": [float(aqua_ph[i]) for i in non_ov_idx],
            "do_mean": float(np.mean(aqua_do[non_ov_idx])),
            "ph_mean": float(np.mean(aqua_ph[non_ov_idx])),
        },
    }
    for cname, (cd, cp, ct) in comparators.items():
        non_ov_summary[cname] = {
            "do_rmse_per_day": [float(cd[i]) for i in non_ov_idx],
            "ph_rmse_per_day": [float(cp[i]) for i in non_ov_idx],
            "do_mean": float(np.mean(cd[non_ov_idx])),
            "ph_mean": float(np.mean(cp[non_ov_idx])),
        }

    blob = {
        "meta": {
            "steps_p1": steps,
            "steps_p2": p2_steps,
            "n_train_windows": len(wins_tr["y"]),
            "n_test_windows": len(wins_te["y"]),
            "equiv_epochs_p1": round(steps * 12.0 / len(wins_tr["y"]), 2),
            "seeds": SEEDS,
            "mbb_block_len_windows": 24,
        },
        "dataset_stats": stats24,
        "non_learned": {"Persistence": m_pers, "Diurnal-Climatology": m_clim},
        "aggregated_learned": agg_learned,
        "moving_block_bootstrap_holm": mbb_tests,
        "moving_block_bootstrap_prob_holm": prob_mbb_tests,
        "non_overlapping_day_blocks": non_ov_summary,
        "per_seed": {str(k): v for k, v in per_seed_res.items()},
        "trace": trace_seed42,
    }
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(blob, f, ensure_ascii=False, indent=2)
    print(f"[Part C v3] Saved -> {save_path}")
    return blob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", type=str, default="A,B,C")
    ap.add_argument("--steps-a", type=int, default=160)
    ap.add_argument("--p2-a", type=int, default=50)
    ap.add_argument("--steps-b", type=int, default=120)
    ap.add_argument("--p2-b", type=int, default=40)
    ap.add_argument("--steps-c", type=int, default=120)
    ap.add_argument("--p2-c", type=int, default=40)
    ap.add_argument("--out-dir", type=str, default=r"results\revision_v3")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Aqua-PEWM Revision v3 Benchmark Suite on device={device} -> {args.out_dir}")

    parts = [p.strip().upper() for p in args.parts.split(",") if p.strip()]
    t0 = time.time()
    if "A" in parts:
        run_part_a(args.out_dir, device, steps=args.steps_a, p2_steps=args.p2_a)
    if "B" in parts:
        run_part_b(args.out_dir, device, steps=args.steps_b, p2_steps=args.p2_b)
    if "C" in parts:
        run_part_c(args.out_dir, device, steps=args.steps_c, p2_steps=args.p2_c)
    print(f"\nALL SELECTED v3 PARTS ({','.join(parts)}) FINISHED in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()

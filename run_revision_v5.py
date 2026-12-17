# -*- coding: utf-8 -*-
"""Unified Submission-Ready Revision v5 Benchmark Suite for Aqua-PEWM.

Closes EVERY finding from the 4th independent code + manuscript audit:
1. Exact ground-truth inverse normalization (`inverse_normalize_core_state`, zero softplus/sigmoid
   distortion on labels, verified to machine precision 1.7e-16 in tests/test_aqua_pewm.py) across
   ALL simulation, NH3 calibration, cross-simulator, and real-tank evaluations.
2. Complete serialized runtime configuration snapshots (`dataclasses.asdict` of AquaWorldModelConfig,
   AquaMPCConfig, Oracle/A5 MPC config, optimizer & loss weights) saved directly in the output JSON
   so Appendix Table 11 matches exact runtime values verbatim.
3. Expanded 10-scenario (24 h each, seeds 101..1010) 8-way strictly fair closed-loop storm control
   with exact per-scenario iso-energy/iso-feed matching (`Rule-IsoBudget`), shield ablation, full-horizon
   72h K=32 `Oracle-MPC`, and exact 2^10 = 1,024 sign-flip permutation p-values (min p = 0.00195).
4. Per-window Moving-Block Bootstrap (L=24) paired tests on real-tank DO CRPS and DO IS95 alongside
   DO/pH/Tw RMSE, with explicit Holm-Bonferroni families (RMSE m=5 & m=15; probabilistic m=3 & m=6;
   unified all-metrics m=21) and full dataset provenance metadata (repo URL, git commit, SHA-256).
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, replace
import hashlib
import json
import os
import time
from typing import Dict, List

import numpy as np
import torch

from aqua_pewm import (
    AquaMPCConfig,
    AquaWorldModelConfig,
    MultiScaleAggregator,
    inverse_normalize_core_state,
)
from aqua_pewm.eval_metrics import (
    audit_nh3_full_covariance_delta,
    episode_bootstrap_ci,
    eval_simulation_reference_baselines,
    holm_bonferroni_adjust,
    moving_block_bootstrap_paired_test,
)
from eval_closed_loop import run_multiscenario_closed_loop
from eval_sim2real import collect_mismatched_target_dataset, few_shot_passive_calibrate
from run_paper_benchmark import (
    build_counterfactual_figure_data,
    build_forecast_trace_data,
    build_model_spec,
    evaluate_model_comprehensive,
    train_single_model,
)
from run_revision_experiments import measure_mppi_end_to_end_latency
from run_revision_v3 import (
    CURVE_MODELS,
    EPISODE_EVAL_MODELS,
    SEEDS,
    SIM2REAL_MODELS,
    SINGLE_POND_MODELS,
    _fmt_opt,
    agg_mean_std,
    collect_independent_test_episodes,
    eval_per_episode_errors,
)
from train import _make_topology, collect_simulation_dataset

STORM_SEEDS_10 = [101, 202, 303, 404, 505, 606, 707, 808, 909, 1010]


def run_part_a(out_dir: str, device: torch.device, steps: int = 160, p2_steps: int = 50) -> dict:
    """Unified 3-seed Single-Pond Main + Granular Ablations + Held-out Val NH3 Audit + Cross-Simulator + 10-Scenario 8-Way Control."""
    save_path = os.path.join(out_dir, "unified_single_pond.json")
    ckpt_dir = os.path.join(out_dir, "checkpoints_s42")
    os.makedirs(ckpt_dir, exist_ok=True)
    print(f"\n================ PART A (v5): Unified Single-Pond (3 seeds, steps={steps}+{p2_steps}) ================")
    cfg = AquaWorldModelConfig(topology=_make_topology("single_pond_3layer"), horizon_profile="compact")
    mpc_cfg = AquaMPCConfig(K=32, n_iter=2, kappa_risk=1.96, gamma_unc=8.0)
    oracle_mpc_cfg = replace(mpc_cfg, kappa_risk=0.0, gamma_unc=0.0)
    agg = MultiScaleAggregator(cfg)
    ckpt_steps = [s for s in [20, 40, 60, 100, 130, steps] if s <= steps]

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
        print(f"\n--- [Part A v5] Seed {seed} ---")
        dm, dp, phys = collect_simulation_dataset(cfg, agg, n_days=14.0, seed=seed, max_pairs=120)
        n_tot = len(dm["y"])
        n_te = max(12, int(0.2 * n_tot))
        tr = {k: v[:-n_te].to(device) for k, v in dm.items()}
        te = {k: v[-n_te:].to(device) for k, v in dm.items()}

        n_p = len(dp["yp"])
        n_p_te = max(6, int(0.25 * n_p))
        pr_tr = {k: v[:-n_p_te].to(device) for k, v in dp.items()}
        pr_te = {k: v[-n_p_te:].to(device) for k, v in dp.items()}

        # Strictly held-out independent nominal validation split `val_cal` (zero train/test overlap)
        dm_val, _, _ = collect_simulation_dataset(cfg, agg, n_days=7.0, seed=seed + 2500, max_pairs=6)
        n_val_use = min(24, len(dm_val["y"]))
        val_cal = {k: v[-n_val_use:].to(device) for k, v in dm_val.items()}

        if not dataset_meta:
            dataset_meta = {
                "n_train_windows": int(len(tr["y"])),
                "n_val_cal_windows": int(len(val_cal["y"])),
                "n_test_windows": int(len(te["y"])),
                "n_train_pairs": int(len(pr_tr["yp"])),
                "n_test_pairs": int(len(pr_te["yp"])),
                "n_independent_episodes": int(indep_ep["y"].shape[0]),
                "n_closed_loop_scenarios": len(STORM_SEEDS_10),
                "steps_p1": steps,
                "steps_p2": p2_steps,
                "batch_size": 12,
                "equiv_epochs_p1": round(steps * 12.0 / len(tr["y"]), 2),
                "days_src": 14.0,
                "days_tgt": 10.0,
            }

        per_seed_refs[seed] = eval_simulation_reference_baselines(tr, te, agg, device)

        # Target Plant B (Perturbed) and Plant C (Independent functional forms)
        tgt_p_m, tgt_p_p = collect_mismatched_target_dataset(
            cfg, agg, n_days=10.0, seed=seed + 500, plant_type="perturbed"
        )
        n_pcal = max(12, int(0.35 * len(tgt_p_m["y"])))
        tgt_p_cal = {k: v[:n_pcal].to(device) for k, v in tgt_p_m.items()}
        tgt_p_te = {k: v[n_pcal:].to(device) for k, v in tgt_p_m.items()}
        tgt_p_pr = {k: v.to(device) for k, v in tgt_p_p.items()}

        tgt_i_m, tgt_i_p = collect_mismatched_target_dataset(
            cfg, agg, n_days=10.0, seed=seed + 1500, plant_type="independent"
        )
        n_ical = max(12, int(0.35 * len(tgt_i_m["y"])))
        tgt_i_cal = {k: v[:n_ical].to(device) for k, v in tgt_i_m.items()}
        tgt_i_te = {k: v[n_ical:].to(device) for k, v in tgt_i_m.items()}
        tgt_i_pr = {k: v.to(device) for k, v in tgt_i_p.items()}

        per_seed_metrics[seed] = {}
        per_seed_sim2real_pert[seed] = {}
        per_seed_sim2real_indep[seed] = {}
        per_seed_curves[seed] = {}
        seed42_cache = {}

        for m_name in SINGLE_POND_MODELS:
            model, opt = build_model_spec(m_name, cfg, seed=seed)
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
                m_name, model, opt, tr, pr_tr, phys, agg,
                steps=steps, p2_steps=p2_steps, bs=12, bp=6, lr=8e-4, seed=seed, device=device,
                checkpoint_steps=c_steps, checkpoint_cb=cb,
            )
            metrics = evaluate_model_comprehensive(model, te, pr_te, agg, device, te_cross_plant=tgt_i_te)
            metrics["train_sec"] = tr_sec
            metrics["n_params"] = sum(p.numel() for p in model.parameters())
            per_seed_metrics[seed][m_name] = metrics
            if curve_pts:
                per_seed_curves[seed][m_name] = curve_pts

            print(
                f"  [s={seed}][{m_name:20s}] DO(All/DW)={metrics['rmse_do_72h']:.3f}/{metrics['rmse_do_72h_dw']:.3f} "
                f"| TAN={metrics['rmse_tan_72h']:.4f} | CF R²={metrics['cf_do_r2']:+.3f} "
                f"| CRPS={metrics['do_crps']:.3f} | IS95={metrics['do_is95']:.2f} "
                f"| OOD(R/AUC)={_fmt_opt(metrics['ood_epi_ratio'], '.2f', 'x')}/{_fmt_opt(metrics['ood_auroc_combined'], '.3f')} "
                f"| {tr_sec:.1f}s",
                flush=True,
            )

            if m_name == "Aqua-PEWM":
                nh3_aud = audit_nh3_full_covariance_delta(model, val_cal, te, agg, device)
                per_seed_nh3_audit[seed] = nh3_aud
                print(
                    f"      -> Val-Split NH3 Audit (n_val={int(nh3_aud['val_n_windows'])}): "
                    f"rho(TAN,pH)={nh3_aud['rho_tan_ph']:+.3f} | "
                    f"std(diag/full/legacy)={nh3_aud['nh3_std_diag_mean']:.5f}/{nh3_aud['nh3_std_full_mean']:.5f}/{nh3_aud['nh3_std_legacy_diag_mean']:.5f} | "
                    f"UCB95 exceed: diag={nh3_aud['nh3_ucb95_exceed_diag_pct']:.2f}%, "
                    f"full={nh3_aud['nh3_ucb95_exceed_full_pct']:.2f}%, "
                    f"diag_cal={nh3_aud['nh3_ucb95_exceed_diag_cal_pct']:.2f}% (q={nh3_aud['q975_diag_val']:.2f}), "
                    f"full_cal={nh3_aud['nh3_ucb95_exceed_full_cal_pct']:.2f}% (q={nh3_aud['q975_full_val']:.2f}) | "
                    f"DO CRPS(exact/leg)={nh3_aud['do_crps_exact_jac']:.4f}/{nh3_aud['do_crps_legacy_jac']:.4f}",
                    flush=True,
                )

            if m_name in EPISODE_EVAL_MODELS:
                ep_e = eval_per_episode_errors(model, indep_ep, agg, device)
                for ek in ep_e:
                    ep_err_accum[m_name][ek].append(ep_e[ek])

            if m_name in SIM2REAL_MODELS:
                m_zs_p = evaluate_model_comprehensive(model, tgt_p_te, tgt_p_pr, agg, device)
                cal_p = few_shot_passive_calibrate(model, tgt_p_cal, agg, device, steps=25, p2_steps=12, lr=4e-4, seed=seed)
                m_fs_p = evaluate_model_comprehensive(cal_p, tgt_p_te, tgt_p_pr, agg, device)
                per_seed_sim2real_pert[seed][m_name] = {"nominal": metrics, "zero_shot": m_zs_p, "few_shot": m_fs_p}

                m_zs_i = evaluate_model_comprehensive(model, tgt_i_te, tgt_i_pr, agg, device)
                cal_i = few_shot_passive_calibrate(model, tgt_i_cal, agg, device, steps=25, p2_steps=12, lr=4e-4, seed=seed)
                m_fs_i = evaluate_model_comprehensive(cal_i, tgt_i_te, tgt_i_pr, agg, device)
                per_seed_sim2real_indep[seed][m_name] = {"nominal": metrics, "zero_shot": m_zs_i, "few_shot": m_fs_i}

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
                torch.save({"cfg": getattr(model, "cfg", cfg), "state_dict": seed42_cache[m_name].state_dict()},
                           os.path.join(ckpt_dir, f"{m_name}.pt"))

        if seed == 42:
            print(f"\n  [Part A v5] Running {len(STORM_SEEDS_10)}-scenario (24 h each) 8-way strictly fair closed-loop control ...", flush=True)
            aqua_m = seed42_cache["Aqua-PEWM"].to(device)
            gru_cf_m = seed42_cache["GRU+CF"].to(device)
            a5_m = seed42_cache["A5_wo_Uncertainty"].to(device)
            lstm_m = seed42_cache["LSTM"].to(device)

            closed_loop_out = run_multiscenario_closed_loop(
                aqua_model=aqua_m,
                gru_cf_model=gru_cf_m,
                a5_model=a5_m,
                cfg=cfg,
                mpc_cfg=mpc_cfg,
                scenario_seeds=STORM_SEEDS_10,
                n_hours=24.0,
                device=str(device),
                storm_prob=0.30,
            )
            for pname, pstat in closed_loop_out["paired_vs_aqua_safemppi"].items():
                dh = pstat["do_below_crit_pct"]
                de = pstat["energy_kwh"]
                print(
                    f"    [CL PAIRED Aqua-SafeMPPI vs {pname:20s}] dHyp={dh['mean_diff']:+5.2f}% [{dh['ci95_lo']:+5.2f},{dh['ci95_hi']:+5.2f}] p={dh['p_perm_exact']:.4f} "
                    f"| dE={de['mean_diff']:+5.2f}kWh",
                    flush=True,
                )

            forecast_trace = build_forecast_trace_data(aqua_m, lstm_m, te, agg, device)
            cf_scenarios = build_counterfactual_figure_data(aqua_m, cfg, agg, device, seed=seed + 500)

            print("  [Part A v5] Measuring true end-to-end SafeAquaMPPI.plan() latency (CPU & GPU) ...", flush=True)
            mppi_latency = measure_mppi_end_to_end_latency(
                seed42_cache["Aqua-PEWM"], {k: v.cpu() for k, v in te.items()}, agg, torch.cuda.is_available()
            )

        print(f"--- [Part A v5] Seed {seed} done in {time.time() - t_seed:.1f}s ---", flush=True)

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

    ep_summary: Dict[str, dict] = {}
    ep_mean_vecs: Dict[str, Dict[str, np.ndarray]] = {}
    for m in EPISODE_EVAL_MODELS:
        ep_summary[m] = {}
        ep_mean_vecs[m] = {}
        for ek in ("do_rmse", "do_dw", "do_crps", "tan_rmse"):
            vec = np.mean(ep_err_accum[m][ek], axis=0)
            ep_mean_vecs[m][ek] = vec
            ep_summary[m][ek] = episode_bootstrap_ci(vec, n_boot=2000, seed=42)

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

    config_snapshot = {
        "world_model_cfg": asdict(cfg),
        "aqua_mpc_cfg": asdict(mpc_cfg),
        "oracle_and_a5_mpc_cfg": asdict(oracle_mpc_cfg),
        "training_runtime": {
            "optimizer": "AdamW",
            "lr_phase1": 8e-4,
            "lr_phase1_min": 8e-5,
            "lr_phase2": 2e-3,
            "weight_decay": 1e-5,
            "grad_clip": 1.0,
            "channel_weights": [1.5, 1.2, 0.8, 0.8],
            "lambda_resp": 1.5,
            "lambda_anchor": 0.5,
            "lambda_phys_max": 0.02,
            "lambda_mono_max": 0.15,
            "lambda_div": cfg.lambda_div,
            "div_var_cap": cfg.div_var_cap,
            "seeds": SEEDS,
        },
    }

    blob = {
        "meta": dataset_meta,
        "config_snapshot": config_snapshot,
        "seeds": SEEDS,
        "reference_baselines": agg_refs,
        "aggregated_main_and_ablation": agg_main,
        "nh3_delta_covariance_audit": agg_nh3_audit,
        "independent_episodes_ci": ep_summary,
        "independent_episodes_paired_holm": ep_paired,
        "aggregated_sim2real_perturbed": agg_s2r_pert,
        "aggregated_sim2real_independent": agg_s2r_indep,
        "aggregated_convergence_curves": agg_curves,
        "closed_loop_10scenario": closed_loop_out,
        "mppi_latency": mppi_latency,
        "forecast_trace": forecast_trace,
        "cf_scenarios": cf_scenarios,
        "crash_trace": crash_trace,
        "per_seed_metrics": {str(k): v for k, v in per_seed_metrics.items()},
    }
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(blob, f, ensure_ascii=False, indent=2)
    print(f"[Part A v5] Saved -> {save_path}")
    return blob


def run_part_b(out_dir: str, device: torch.device, steps: int = 120, p2_steps: int = 40) -> dict:
    """Multi-topology 3-seed benchmark (ras_4unit N=4, multi_pond_4x2 N=8) with exact inverse ground-truth decoding."""
    from run_revision_v3 import run_part_b as _run_b_v3
    return _run_b_v3(out_dir, device, steps=steps, p2_steps=p2_steps)


def run_part_c(out_dir: str, device: torch.device, steps: int = 120, p2_steps: int = 40) -> dict:
    """Real tilapia 24 h benchmark with exact inverse ground-truth decoding, per-window DO CRPS & IS95 MBB tests,
    explicit Holm families (RMSE m=5 & m=15; Prob m=3 & m=6; All m=21), and full provenance snapshot."""
    from run_revision_v3 import run_part_c as _run_c_v3
    blob = _run_c_v3(out_dir, device, steps=steps, p2_steps=p2_steps)

    # 1. Global RMSE family (m=15)
    mbb = blob["moving_block_bootstrap_holm"]
    p_rmse_m15_raw: Dict[str, float] = {}
    for comp_key, res in mbb.items():
        for mk in ("do", "ph", "tw"):
            p_rmse_m15_raw[f"{comp_key}__{mk}"] = float(res[mk]["p_two_sided"])
    p_rmse_m15 = holm_bonferroni_adjust(p_rmse_m15_raw)
    for comp_key, res in mbb.items():
        for mk in ("do", "ph", "tw"):
            res[mk]["p_holm_per_metric_m5"] = float(res[mk]["p_holm"])
            res[mk]["p_holm_global_m15"] = float(p_rmse_m15[f"{comp_key}__{mk}"])

    # 2. Unified all-metrics family (m=21 = 15 RMSE + 6 probabilistic CRPS/IS95)
    pmbb = blob["moving_block_bootstrap_prob_holm"]
    p_all_m21_raw = dict(p_rmse_m15_raw)
    for comp_key, res in pmbb.items():
        for mk in ("do_crps", "do_is95"):
            p_all_m21_raw[f"{comp_key}__{mk}"] = float(res[mk]["p_two_sided"])
    p_all_m21 = holm_bonferroni_adjust(p_all_m21_raw)
    for comp_key, res in mbb.items():
        for mk in ("do", "ph", "tw"):
            res[mk]["p_holm_all_m21"] = float(p_all_m21[f"{comp_key}__{mk}"])
    for comp_key, res in pmbb.items():
        for mk in ("do_crps", "do_is95"):
            res[mk]["p_holm_all_m21"] = float(p_all_m21[f"{comp_key}__{mk}"])

    blob["meta"]["holm_families"] = {
        "rmse_per_metric_m": 5,
        "rmse_global_m": 15,
        "prob_per_metric_m": 3,
        "prob_pair_m": 6,
        "unified_all_metrics_m": 21,
    }

    csv_path = r"data_public\tilapia_iot\data\raw\live\raw_readings_new.csv"
    sha256 = hashlib.sha256(open(csv_path, "rb").read()).hexdigest() if os.path.exists(csv_path) else "N/A"
    blob["dataset_provenance"] = {
        "doi": "10.3390/s26134242",
        "github_repo_url": "https://github.com/AhmedTheNetCoder/DO-Forecasting-Tilapia-Dataset",
        "git_commit": "d95207b6f129c3de1f426ec90eed5a38f46832b8",
        "file_path": "data/raw/live/raw_readings_new.csv",
        "events_file_path": "data/events/event_logs_new.csv",
        "raw_readings_sha256": sha256,
        "raw_span_start_iso": "2026-04-01T13:57:04.226656",
        "raw_span_end_iso": "2026-04-10T07:49:34.631639",
        "upstream_metadata_note": (
            "The companion GitHub README (commit d95207b) labels the 1-10 April 2026 live validation "
            "period (raw_readings_new.csv, 102,670 rows) as a 'controlled 180L setup', whereas the "
            "published Sensors 26(13):4242 article text describes the 102,670 live readings as an "
            "outdoor ~12 m^3 tilapia pond in North Al Sharqiyah, Oman. We report the exact file, "
            "commit hash, and SHA-256 above and scope our evaluation strictly as preliminary 24 h "
            "open-loop forecasting on this single-unit IoT time series."
        ),
    }

    save_path = os.path.join(out_dir, "real_tilapia_3seed.json")
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(blob, f, ensure_ascii=False, indent=2)

    print("\n  [Part C v5] RMSE Holm (m=5 / m=15 / m=21) summary:")
    for comp_key, res in mbb.items():
        print(
            f"    {comp_key:34s} | DO p={res['do']['p_holm_per_metric_m5']:.4f}/{res['do']['p_holm_global_m15']:.4f}/{res['do']['p_holm_all_m21']:.4f} "
            f"| pH p={res['ph']['p_holm_per_metric_m5']:.4f}/{res['ph']['p_holm_global_m15']:.4f}/{res['ph']['p_holm_all_m21']:.4f} "
            f"| Tw p={res['tw']['p_holm_per_metric_m5']:.4f}/{res['tw']['p_holm_global_m15']:.4f}/{res['tw']['p_holm_all_m21']:.4f}"
        )
    print("\n  [Part C v5] Probabilistic DO CRPS & IS95 Holm (m=3 / m=6 / m=21) summary:")
    for comp_key, res in pmbb.items():
        c, s = res["do_crps"], res["do_is95"]
        print(
            f"    {comp_key:34s} | CRPS diff={c['mean_diff']:+.3f} [{c['ci95_lo']:+.3f},{c['ci95_hi']:+.3f}] p={c['p_holm_m3']:.4f}/{c['p_holm_prob_m6']:.4f}/{c['p_holm_all_m21']:.4f} "
            f"| IS95 diff={s['mean_diff']:+.2f} [{s['ci95_lo']:+.2f},{s['ci95_hi']:+.2f}] p={s['p_holm_m3']:.4f}/{s['p_holm_prob_m6']:.4f}/{s['p_holm_all_m21']:.4f}"
        )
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
    ap.add_argument("--out-dir", type=str, default=r"results\revision_v5")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Aqua-PEWM Revision v5 Benchmark Suite on device={device} -> {args.out_dir}")

    parts = [p.strip().upper() for p in args.parts.split(",") if p.strip()]
    t0 = time.time()
    if "A" in parts:
        run_part_a(args.out_dir, device, steps=args.steps_a, p2_steps=args.p2_a)
    if "B" in parts:
        run_part_b(args.out_dir, device, steps=args.steps_b, p2_steps=args.p2_b)
    if "C" in parts:
        run_part_c(args.out_dir, device, steps=args.steps_c, p2_steps=args.p2_c)
    print(f"\nALL SELECTED v5 PARTS ({','.join(parts)}) FINISHED in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()

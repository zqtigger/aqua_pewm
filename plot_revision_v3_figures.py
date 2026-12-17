# -*- coding: utf-8 -*-
"""Generate high-legibility publication-grade figures (fig2..fig9) from results/revision_v3/."""
from __future__ import annotations

import json
import os
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 260
plt.rcParams["font.size"] = 10.0
plt.rcParams["axes.titlesize"] = 11.2
plt.rcParams["axes.labelsize"] = 10.2
plt.rcParams["xtick.labelsize"] = 9.0
plt.rcParams["ytick.labelsize"] = 9.2
plt.rcParams["legend.fontsize"] = 8.6
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False


def make_fig2_horizon_cf(sp: dict, out_path: str) -> None:
    agg = sp["aggregated_main_and_ablation"]
    refs = sp["reference_baselines"]
    order = [
        "Persistence", "Diurnal-Climatology", "LSTM", "GRU", "TCN",
        "PatchTST", "GRU+CF", "GRU+CF-Ens3", "GRU+CF+Phys", "PatchTST+CF", "Aqua-PEWM",
    ]
    labels = {
        "Persistence": "Persist.", "Diurnal-Climatology": "Diurnal\nClim.",
        "LSTM": "LSTM", "GRU": "GRU", "TCN": "TCN", "PatchTST": "PatchTST",
        "GRU+CF": "GRU\n+CF", "GRU+CF-Ens3": "GRU+CF\nEns-3",
        "GRU+CF+Phys": "GRU+CF\n+Phys", "PatchTST+CF": "PatchTST\n+CF",
        "Aqua-PEWM": "Aqua-PEWM\n(Ours)",
    }

    def _get(m, k):
        src = refs if m in refs else agg
        return src[m][k]["mean"], src[m][k]["std"]

    x = np.arange(len(order))
    w = 0.25
    v6, s6 = zip(*[_get(m, "rmse_do_0_6h") for m in order])
    v24, s24 = zip(*[_get(m, "rmse_do_6_24h") for m in order])
    v72, s72 = zip(*[_get(m, "rmse_do_24_72h") for m in order])

    learned_cf = ["LSTM", "GRU", "TCN", "PatchTST", "GRU+CF", "GRU+CF-Ens3", "GRU+CF+Phys", "PatchTST+CF", "Aqua-PEWM"]
    xc = np.arange(len(learned_cf))
    cf_m = [agg[m]["cf_do_rmse"]["mean"] for m in learned_cf]
    cf_s = [agg[m]["cf_do_rmse"]["std"] for m in learned_cf]
    r2_m = [agg[m]["cf_do_r2"]["mean"] for m in learned_cf]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.0), gridspec_kw={"width_ratios": [1.35, 1.0]})

    ax1.bar(x - w, v6, w, yerr=s6, capsize=2.2, label="0–6 h (10 min)", color="#2E86AB", error_kw={"lw": 0.9})
    ax1.bar(x, v24, w, yerr=s24, capsize=2.2, label="6–24 h (1 h)", color="#F6AE2D", error_kw={"lw": 0.9})
    ax1.bar(x + w, v72, w, yerr=s72, capsize=2.2, label="24–72 h (3 h)", color="#E84855", error_kw={"lw": 0.9})
    ax1.set_xticks(x)
    ax1.set_xticklabels([labels[m] for m in order], fontsize=8.5)
    ax1.set_ylabel("Dissolved Oxygen RMSE (mg/L) ↓")
    ax1.set_title("(a) Multi-Horizon 72 h DO Error (3-Seed Mean ± Std)")
    ax1.grid(axis="y", ls="--", alpha=0.35)
    ax1.legend(loc="upper right")

    cols = [
        "#1B4332" if m == "Aqua-PEWM" else ("#0F766E" if "+Phys" in m else ("#2A9D8F" if "+CF" in m else "#6C757D"))
        for m in learned_cf
    ]
    bars = ax2.bar(xc, cf_m, yerr=cf_s, capsize=2.5, color=cols, alpha=0.92, error_kw={"lw": 0.9})
    for bar, r2, sd in zip(bars, r2_m, cf_s):
        ax2.annotate(
            f"{bar.get_height():.2f}\n({r2:+.2f})",
            (bar.get_x() + bar.get_width() / 2, bar.get_height() + sd),
            ha="center", va="bottom", fontsize=7.6, xytext=(0, 2), textcoords="offset points",
        )
    ax2.set_xticks(xc)
    ax2.set_xticklabels([labels[m] for m in learned_cf], fontsize=8.5)
    ax2.set_ylim(0, max(c + s for c, s in zip(cf_m, cf_s)) * 1.30)
    ax2.set_ylabel("Held-Out Counterfactual ΔDO RMSE (mg/L) ↓")
    ax2.set_title("(b) Counterfactual ΔDO Error & R² (3-Seed Mean ± Std)")
    ax2.grid(axis="y", ls="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=260, bbox_inches="tight")
    plt.close(fig)


def make_fig3_ablation_convergence(sp: dict, out_path: str) -> None:
    agg = sp["aggregated_main_and_ablation"]
    curves = sp["aggregated_convergence_curves"]

    abl_order = [
        "Aqua-PEWM", "A1_wo_B_aqua", "A2_wo_Counterfactual",
        "A3a_wo_ChemLayer", "A3b_wo_PhysLosses", "A4_wo_ZOH_Leaky", "A5_wo_Uncertainty",
    ]
    abl_lbl = [
        "Full\nAqua-PEWM", "A1\n-B_aqua", "A2\n-CF",
        "A3a\n-Chem", "A3b\n-PhysLoss", "A4\n-ZOH", "A5\n-Unc(1H)",
    ]
    x = np.arange(len(abl_order))
    bar_cols = ["#1B4332", "#457B9D", "#E84855", "#F4A261", "#E9C46A", "#9B5DE5", "#6C757D"]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.0))

    # (a) Duration-weighted vs bin-averaged DO RMSE
    ax = axes[0, 0]
    m_bin = [agg[m]["rmse_do_72h"]["mean"] for m in abl_order]
    s_bin = [agg[m]["rmse_do_72h"]["std"] for m in abl_order]
    m_dw = [agg[m]["rmse_do_72h_dw"]["mean"] for m in abl_order]
    s_dw = [agg[m]["rmse_do_72h_dw"]["std"] for m in abl_order]
    w = 0.36
    b1 = ax.bar(x - w / 2, m_bin, w, yerr=s_bin, capsize=2.5, color="#2E86AB", alpha=0.9, label="Bin-Avg 72 h RMSE")
    b2 = ax.bar(x + w / 2, m_dw, w, yerr=s_dw, capsize=2.5, color="#1B4332", alpha=0.9, label="Duration-Weighted RMSE")
    for b, mu, sd in zip(b2, m_dw, s_dw):
        ax.annotate(f"{mu:.3f}", (b.get_x() + b.get_width() / 2, mu + sd),
                    ha="center", va="bottom", fontsize=7.6, xytext=(0, 2), textcoords="offset points")
    ax.set_xticks(x); ax.set_xticklabels(abl_lbl, fontsize=8.5)
    ax.set_ylim(0, max(m + s for m, s in zip(m_dw, s_dw)) * 1.24)
    ax.set_ylabel("72 h DO RMSE (mg/L) ↓")
    ax.set_title("(a) Granular Ablation: Bin-Averaged vs. Duration-Weighted DO Error")
    ax.grid(axis="y", ls="--", alpha=0.35); ax.legend(loc="upper right")

    # (b) Counterfactual ΔDO R²
    ax = axes[0, 1]
    m_r2 = [agg[m]["cf_do_r2"]["mean"] for m in abl_order]
    s_r2 = [agg[m]["cf_do_r2"]["std"] for m in abl_order]
    bars = ax.bar(x, m_r2, yerr=s_r2, capsize=3, color=bar_cols, alpha=0.92)
    ax.axhline(0.0, color="k", lw=0.9)
    for b, mu, sd in zip(bars, m_r2, s_r2):
        y_pos = mu + sd if mu >= 0 else mu - sd
        va = "bottom" if mu >= 0 else "top"
        dy = 2 if mu >= 0 else -3
        ax.annotate(f"{mu:+.2f}", (b.get_x() + b.get_width() / 2, y_pos),
                    ha="center", va=va, fontsize=8.2, xytext=(0, dy), textcoords="offset points")
    ax.set_xticks(x); ax.set_xticklabels(abl_lbl, fontsize=8.5)
    ax.set_ylim(min(min(m_r2) - 0.25, -0.35), 1.18)
    ax.set_ylabel("Counterfactual ΔDO R² ↑")
    ax.set_title("(b) Granular Ablation: Counterfactual Action Response R²")
    ax.grid(axis="y", ls="--", alpha=0.35)

    # (c) & (d) Convergence curves
    style_map = {
        "Aqua-PEWM": ("#1B4332", "-", "o", "Aqua-PEWM (Full)"),
        "A1_wo_B_aqua": ("#E84855", "--", "s", "A1: w/o B_aqua"),
        "GRU+CF+Phys": ("#0F766E", "-.", "P", "GRU+CF+Phys"),
        "GRU+CF": ("#457B9D", ":", "^", "GRU+CF"),
        "GRU+CF-Ens3": ("#F4A261", (0, (3, 1, 1, 1)), "d", "GRU+CF-Ens3"),
    }
    for ax, mk, yl, title in [
        (axes[1, 0], "rmse_do_72h_dw", "Duration-Weighted 72 h DO RMSE (mg/L) ↓", "(c) Convergence: Duration-Weighted DO RMSE"),
        (axes[1, 1], "rmse_tan_72h", "72 h TAN RMSE (mg-N/L) ↓", "(d) Convergence: 72 h TAN RMSE"),
    ]:
        for m_key, (col, ls, mrk, lbl) in style_map.items():
            if m_key not in curves:
                continue
            pts = curves[m_key]
            st = np.array([p["step"] for p in pts])
            mu = np.array([p[f"{mk}_mean"] for p in pts])
            sd = np.array([p[f"{mk}_std"] for p in pts])
            ax.plot(st, mu, color=col, ls=ls, marker=mrk, lw=2.1, ms=5.5, label=lbl)
            ax.fill_between(st, mu - sd, mu + sd, color=col, alpha=0.13)
        ax.set_xlabel("Phase-1 Optimizer Updates (160 updates = 20 epochs)")
        ax.set_ylabel(yl)
        ax.set_title(title)
        ax.grid(True, ls="--", alpha=0.35)
        ax.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=260, bbox_inches="tight")
    plt.close(fig)


def make_fig4_calibration_ood(sp: dict, out_path: str) -> None:
    """NEW Fig. 4: (a) Predictive Calibration Reliability Curves + CRPS/ECE; (b) Multi-Scenario OOD AUROC."""
    agg = sp["aggregated_main_and_ablation"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.0))

    # (a) Calibration / reliability curve on DO
    ax1.plot([0, 1], [0, 1], "k--", lw=1.4, label="Ideal Calibration (ECE=0)")
    cal_models = [
        ("Aqua-PEWM", "#1B4332", "-", "o", "Aqua-PEWM"),
        ("GRU+CF+Phys", "#0F766E", "--", "P", "GRU+CF+Phys"),
        ("GRU+CF", "#457B9D", ":", "^", "GRU+CF"),
        ("GRU+CF-Ens3", "#F4A261", "-.", "d", "GRU+CF-Ens3"),
        ("PatchTST+CF", "#E84855", (0, (3, 1, 1, 1)), "s", "PatchTST+CF"),
    ]
    for m, col, ls, mk, lbl in cal_models:
        if m not in agg or "cal_curve_do" not in agg[m]:
            continue
        cc = agg[m]["cal_curve_do"]
        nom = np.asarray(cc["nominal"])
        emp = np.asarray(cc["empirical_mean"])
        sd = np.asarray(cc["empirical_std"])
        ece = agg[m]["do_ece"]["mean"]
        crps = agg[m]["do_crps"]["mean"]
        ax1.plot(nom, emp, color=col, ls=ls, marker=mk, lw=2.1, ms=5.5,
                 label=f"{lbl} (ECE={ece:.3f}, CRPS={crps:.3f})")
        ax1.fill_between(nom, np.clip(emp - sd, 0, 1), np.clip(emp + sd, 0, 1), color=col, alpha=0.12)
    ax1.set_xlim(0.05, 1.0); ax1.set_ylim(0.05, 1.03)
    ax1.set_xlabel("Nominal Central Coverage Level (1 − α)")
    ax1.set_ylabel("Empirical DO Coverage Frequency")
    ax1.set_title("(a) Predictive Calibration Curves & Proper Scoring (DO)")
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.3)

    # (b) Multi-scenario OOD detection AUROC for epistemic-capable models
    ood_models = ["GRU+CF-Ens3", "A1_wo_B_aqua", "A3a_wo_ChemLayer", "A3b_wo_PhysLosses", "Aqua-PEWM"]
    ood_lbls = ["GRU+CF\nEns-3", "A1\n-B_aqua", "A3a\n-Chem", "A3b\n-PhysLoss", "Aqua-PEWM\n(Full)"]
    regimes = [
        ("ood_auroc_act_sat", "Actuator Saturation", "#2E86AB"),
        ("ood_auroc_sensor_corrupt", "Sensor Drift+Drop", "#F6AE2D"),
        ("ood_auroc_cross_plant", "Cross-Plant (Indep.)", "#E84855"),
        ("ood_auroc_combined", "Combined All-OOD", "#1B4332"),
    ]
    x = np.arange(len(ood_models))
    w = 0.19
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    for off, (rk, rlbl, col) in zip(offsets, regimes):
        mus = [agg[m][rk]["mean"] if agg[m][rk]["mean"] is not None else 0.5 for m in ood_models]
        sds = [agg[m][rk]["std"] if agg[m][rk]["std"] is not None else 0.0 for m in ood_models]
        bars = ax2.bar(x + off, mus, w, yerr=sds, capsize=2.0, color=col, alpha=0.92, label=rlbl, error_kw={"lw": 0.8})
        if rk == "ood_auroc_combined":
            for b, mu, sd in zip(bars, mus, sds):
                ax2.annotate(f"{mu:.2f}", (b.get_x() + b.get_width() / 2, mu + sd),
                             ha="center", va="bottom", fontsize=7.8, fontweight="bold", xytext=(0, 2), textcoords="offset points")
    ax2.axhline(0.5, color="k", ls=":", lw=1.0, label="Random (AUROC=0.5)")
    ax2.set_xticks(x); ax2.set_xticklabels(ood_lbls, fontsize=8.8)
    ax2.set_ylim(0.35, 1.12)
    ax2.set_ylabel("OOD Detection AUROC ↑")
    ax2.set_title("(b) Multi-Scenario Epistemic OOD Detection AUROC")
    ax2.grid(axis="y", ls="--", alpha=0.35)
    ax2.legend(loc="lower right", ncol=2, fontsize=8.0)

    fig.tight_layout()
    fig.savefig(out_path, dpi=260, bbox_inches="tight")
    plt.close(fig)


def make_fig5_72h_forecast(trace: dict, out_path: str) -> None:
    t = np.asarray(trace["t_h"])
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 7.4), sharex=True)
    panels = [
        (axes[0, 0], "do", "Dissolved Oxygen (mg/L)", "(a) Dissolved Oxygen (DO)", 3.5, "Critical DO (3.5)"),
        (axes[0, 1], "tan", "TAN (mg-N/L)", "(b) Total Ammonia Nitrogen (TAN)", None, None),
        (axes[1, 0], "ph", "pH", "(c) Water pH", None, None),
        (axes[1, 1], "nh3", "NH3-N (mg-N/L)", "(d) Equilibrium Un-ionized Ammonia (NH3-N)", 0.04, "Toxicity Limit (0.04)"),
    ]
    for ax, key, yl, title, thresh, tlbl in panels:
        ax.plot(t, trace[f"{key}_true"], "k-", lw=2.2, label="Ground Truth", zorder=5)
        mu = np.asarray(trace[f"{key}_aqua_mean"])
        sd = np.asarray(trace[f"{key}_aqua_std"])
        ax.plot(t, mu, color="#1B4332", ls="--", lw=2.0, label="Aqua-PEWM Mean", zorder=4)
        ax.fill_between(t, np.maximum(0.0, mu - 1.96 * sd), mu + 1.96 * sd, color="#2A9D8F", alpha=0.22, label="±1.96σ Margin")
        for hi, h_arr in enumerate(trace[f"{key}_heads"]):
            ax.plot(t, h_arr, color="#2A9D8F", alpha=0.38, lw=0.9, label="3 Ensemble Heads" if hi == 0 else None)
        if f"{key}_lstm_mean" in trace:
            ax.plot(t, trace[f"{key}_lstm_mean"], color="#E84855", ls=":", lw=1.7, label="Action-LSTM")
        if thresh is not None:
            ax.axhline(thresh, color="#D90429", ls="-.", lw=1.1, alpha=0.85, label=tlbl)
        ax.axvline(6.0, color="gray", ls="--", lw=0.8, alpha=0.6)
        ax.axvline(24.0, color="gray", ls="--", lw=0.8, alpha=0.6)
        ax.set_ylabel(yl); ax.set_title(title)
        ax.grid(True, ls="--", alpha=0.3); ax.legend(fontsize=8.0, loc="best", ncol=2)
    axes[1, 0].set_xlabel("Forecast Horizon (hours)")
    axes[1, 1].set_xlabel("Forecast Horizon (hours)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=260, bbox_inches="tight")
    plt.close(fig)


def make_fig6_counterfactual(cf_data: dict, out_path: str) -> None:
    t = np.asarray(cf_data["t_h"])
    scens = cf_data["scenarios"]
    colors = ["#6C757D", "#2E86AB", "#2A9D8F", "#E84855"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))
    for sc, col in zip(scens, colors):
        ax1.plot(t, sc["do_true"], color=col, lw=2.2, label=f"{sc['name']} (Twin)")
        ax1.plot(t, sc["do_pred"], color=col, lw=1.8, ls="--")
        ax2.plot(t, sc["tan_true"], color=col, lw=2.2, label=f"{sc['name']} (Twin)")
        ax2.plot(t, sc["tan_pred"], color=col, lw=1.8, ls="--")
    ax1.plot([], [], "k-", lw=2.0, label="Solid: Digital Twin")
    ax1.plot([], [], "k--", lw=1.8, label="Dashed: Aqua-PEWM")
    ax1.set_xlabel("Forecast Horizon (hours)"); ax1.set_ylabel("Surface DO (mg/L)")
    ax1.set_title("(a) Counterfactual 72 h Dissolved Oxygen Divergence")
    ax1.grid(True, ls="--", alpha=0.3); ax1.legend(fontsize=8.2, ncol=2)

    ax2.set_xlabel("Forecast Horizon (hours)"); ax2.set_ylabel("Surface TAN (mg-N/L)")
    ax2.set_title("(b) Counterfactual 72 h Total Ammonia Nitrogen Divergence")
    ax2.grid(True, ls="--", alpha=0.3); ax2.legend(fontsize=8.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=260, bbox_inches="tight")
    plt.close(fig)


def make_fig7_multitopo(mt: dict, out_path: str) -> None:
    topos = ["ras_4unit", "multi_pond_4x2"]
    titles = {
        "ras_4unit": "RAS 4-Unit Recirculating Loop (N = 4)",
        "multi_pond_4x2": "Multi-Pond 4×2 Hydraulic Network (N = 8)",
    }
    lbl_map = {
        "GRU": "GRU", "PatchTST": "PatchTST", "GRU+CF": "GRU\n+CF",
        "GRU+CF-Ens3": "GRU+CF\nEns-3", "GRU+CF+Phys": "GRU+CF\n+Phys",
        "A1_wo_B_aqua": "A1\n-B_aqua", "A3a_wo_ChemLayer": "A3a\n-Chem",
        "A3b_wo_PhysLosses": "A3b\n-PhysL", "Aqua-PEWM": "Aqua-\nPEWM",
    }
    models_ord = ["GRU", "PatchTST", "GRU+CF", "GRU+CF-Ens3", "GRU+CF+Phys", "A1_wo_B_aqua", "A3a_wo_ChemLayer", "A3b_wo_PhysLosses", "Aqua-PEWM"]
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.2))
    for ri, topo in enumerate(topos):
        agg_m = mt[topo]["aggregated"]
        models = [m for m in models_ord if m in agg_m]
        x = np.arange(len(models))
        cols = [
            "#1B4332" if m == "Aqua-PEWM" else ("#0F766E" if "+Phys" in m else ("#2A9D8F" if "+CF" in m else ("#E84855" if m.startswith("A") else "#6C757D")))
            for m in models
        ]
        for ci, (mk, yl, fmt) in enumerate([
            ("rmse_do_72h_dw", "Duration-Wt 72 h DO RMSE (mg/L) ↓", "{:.2f}"),
            ("do_crps", "72 h DO CRPS (mg/L) ↓", "{:.2f}"),
            ("cf_do_r2", "Counterfactual ΔDO R² ↑", "{:+.2f}"),
        ]):
            ax = axes[ri, ci]
            mus = [agg_m[m][mk]["mean"] for m in models]
            sds = [agg_m[m][mk]["std"] for m in models]
            bars = ax.bar(x, mus, yerr=sds, capsize=2.2, color=cols, alpha=0.92, error_kw={"lw": 0.9})
            if mk == "cf_do_r2":
                ax.axhline(0.0, color="k", lw=0.8)
            for b, mu, sd in zip(bars, mus, sds):
                y_pos = mu + sd if mu >= 0 else mu - sd
                va = "bottom" if mu >= 0 else "top"
                dy = 2 if mu >= 0 else -3
                ax.annotate(fmt.format(mu), (b.get_x() + b.get_width() / 2, y_pos),
                            ha="center", va=va, fontsize=7.5, xytext=(0, dy), textcoords="offset points")
            ax.set_xticks(x)
            ax.set_xticklabels([lbl_map[m] for m in models], fontsize=7.8)
            ax.set_ylabel(yl)
            if ci == 1:
                ax.set_title(titles[topo], fontweight="bold", fontsize=11.2)
            if mk == "cf_do_r2":
                ax.set_ylim(min(min(mus) - 0.25, -0.35), 1.20)
            else:
                ax.set_ylim(0, max(m + s for m, s in zip(mus, sds)) * 1.25)
            ax.grid(axis="y", ls="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=260, bbox_inches="tight")
    plt.close(fig)


def make_fig8_cross_sim_and_control(sp: dict, out_path: str) -> None:
    """Fig. 8: (a) Cross-Plant (Perturbed + Independent) Transfer; (b) 5-Scenario 7-Way Closed-Loop Control."""
    s2r_p = sp["aggregated_sim2real_perturbed"]
    s2r_i = sp["aggregated_sim2real_independent"]
    cl = sp["closed_loop_5scenario"]["per_policy"]

    models = ["GRU+CF", "GRU+CF-Ens3", "GRU+CF+Phys", "A3_wo_PhysicsLayer", "Aqua-PEWM"]
    disp = {"GRU+CF": "GRU+CF", "GRU+CF-Ens3": "GRU+CF\nEns-3", "GRU+CF+Phys": "GRU+CF\n+Phys",
            "A3_wo_PhysicsLayer": "A3\n-Phys", "Aqua-PEWM": "Aqua-PEWM\n(Ours)"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2), gridspec_kw={"width_ratios": [1.15, 1.05]})

    x = np.arange(len(models))
    w = 0.19
    series = [
        (-1.5 * w, s2r_p, "zero_shot", "Plant B (Perturbed) ZS", "#E84855"),
        (-0.5 * w, s2r_p, "few_shot", "Plant B + 3d Cal.", "#F4A261"),
        (+0.5 * w, s2r_i, "zero_shot", "Plant C (Independent) ZS", "#457B9D"),
        (+1.5 * w, s2r_i, "few_shot", "Plant C + 3d Cal.", "#1B4332"),
    ]
    for off, src, reg, lbl, col in series:
        mus = [src[m][reg]["rmse_do_72h_dw"]["mean"] for m in models]
        sds = [src[m][reg]["rmse_do_72h_dw"]["std"] for m in models]
        bars = ax1.bar(x + off, mus, w, yerr=sds, capsize=2.0, label=lbl, color=col, alpha=0.92, error_kw={"lw": 0.8})
        for b, mu, sd in zip(bars, mus, sds):
            if "Cal" in lbl:
                ax1.annotate(f"{mu:.2f}", (b.get_x() + b.get_width() / 2, mu + sd),
                             ha="center", va="bottom", fontsize=7.4, xytext=(0, 2), textcoords="offset points")
    ax1.set_xticks(x); ax1.set_xticklabels([disp[m] for m in models], fontsize=8.8)
    ax1.set_ylabel("Duration-Weighted 72 h DO RMSE (mg/L) ↓")
    ax1.set_title("(a) Cross-Plant & Cross-Functional-Form Transfer (3-Seed)")
    ax1.grid(axis="y", ls="--", alpha=0.35)
    ax1.legend(loc="upper right", ncol=2, fontsize=8.0)

    # (b) 5-Scenario 7-Way Closed-Loop Control comparison
    pols = [
        ("Rule-Baseline", "Rule\nBaseline", "#6C757D"),
        ("Rule+SameShield", "Rule+\nShield", "#ADB5BD"),
        ("Rule-MatchedBudget", "Rule\nMatched", "#8D99AE"),
        ("GRU+CF+MPPI", "GRU+CF\n+MPPI", "#457B9D"),
        ("A5+MPPI(noUnc)", "A5+MPPI\n(no Unc)", "#F4A261"),
        ("Aqua-PEWM+SafeMPPI", "Aqua-PEWM\n+SafeMPPI", "#1B4332"),
        ("Oracle-MPC", "Oracle\nMPC", "#7209B7"),
    ]
    xp = np.arange(len(pols))
    hyp_m = [cl[p[0]]["do_below_crit_pct"]["mean"] for p in pols]
    hyp_s = [cl[p[0]]["do_below_crit_pct"]["std"] for p in pols]
    ene_m = [cl[p[0]]["energy_kwh"]["mean"] for p in pols]
    p_cols = [p[2] for p in pols]

    bars2 = ax2.bar(xp, hyp_m, yerr=hyp_s, capsize=2.8, color=p_cols, alpha=0.92, error_kw={"lw": 1.0})
    for b, mu, sd, en in zip(bars2, hyp_m, hyp_s, ene_m):
        ax2.annotate(f"{mu:.1f}%\n({en:.0f}kWh)", (b.get_x() + b.get_width() / 2, mu + sd),
                     ha="center", va="bottom", fontsize=7.6, xytext=(0, 2), textcoords="offset points")
    ax2.set_xticks(xp); ax2.set_xticklabels([p[1] for p in pols], fontsize=8.3)
    ax2.set_ylim(0, max(h + s for h, s in zip(hyp_m, hyp_s)) * 1.28 + 3.0)
    ax2.set_ylabel("Critical Hypoxia Exposure (% Time DO < 3.5 mg/L) ↓")
    ax2.set_title("(b) 5-Scenario 24 h Storm Control (Mean ± Std & Energy)")
    ax2.grid(axis="y", ls="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=260, bbox_inches="tight")
    plt.close(fig)


def make_fig9_real_tilapia(real_blob: dict, out_path: str) -> None:
    non_l = real_blob["non_learned"]
    agg_l = real_blob["aggregated_learned"]
    tr = real_blob["trace"]
    t = np.asarray(tr["t_h"])

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 7.6))

    # (a) 24h DO & pH RMSE across all baselines
    ax = axes[0, 0]
    m_order = ["Persistence", "Diurnal-Climatology", "Action-LSTM", "Action-GRU", "Action-PatchTST", "Aqua-PEWM (Scratch)", "Aqua-PEWM (Sim2Real-FT)"]
    short = ["Persist.", "Diurnal\nClim.", "LSTM", "GRU", "PatchTST", "Aqua-PEWM\n(Scratch)", "Aqua-PEWM\n(FT)"]
    x = np.arange(len(m_order))
    w = 0.36
    do_m, do_s, ph_m, ph_s = [], [], [], []
    for m in m_order:
        if m in non_l:
            do_m.append(non_l[m]["do_rmse_all"]); do_s.append(0.0)
            ph_m.append(non_l[m]["ph_rmse"]); ph_s.append(0.0)
        else:
            do_m.append(agg_l[m]["do_rmse_all"]["mean"]); do_s.append(agg_l[m]["do_rmse_all"]["std"])
            ph_m.append(agg_l[m]["ph_rmse"]["mean"]); ph_s.append(agg_l[m]["ph_rmse"]["std"])
    ax.bar(x - w / 2, do_m, w, yerr=do_s, capsize=2.2, color="#2E86AB", label="DO RMSE (mg/L)")
    ax.bar(x + w / 2, ph_m, w, yerr=ph_s, capsize=2.2, color="#E84855", label="pH RMSE")
    ax.set_xticks(x); ax.set_xticklabels(short, fontsize=8.0)
    ax.set_ylim(0, max(do_m) * 1.25)
    ax.set_ylabel("Held-Out 24 h RMSE ↓")
    ax.set_title("(a) Nile Tilapia IoT Telemetry (3-Seed Mean ± Std)")
    ax.grid(axis="y", ls="--", alpha=0.35); ax.legend(loc="upper right", ncol=2)

    for ax, key, yl, title in [
        (axes[0, 1], "do", "Dissolved Oxygen (mg/L)", "(b) Real 24 h DO Trajectory & ±1.96σ Margin"),
        (axes[1, 0], "ph", "Water pH", "(c) Real 24 h pH Trajectory & ±1.96σ Margin"),
        (axes[1, 1], "tw", "Water Temperature (°C)", "(d) Real 24 h Water Temperature Trajectory"),
    ]:
        ax.plot(t, tr[f"{key}_true"], "k-", lw=2.2, label="Observed Sensor")
        mu = np.asarray(tr[f"{key}_aqua_mean"])
        sd = np.asarray(tr[f"{key}_aqua_std"])
        ax.plot(t, mu, color="#1B4332", ls="--", lw=2.0, label="Aqua-PEWM (Scratch)")
        ax.fill_between(t, mu - 1.96 * sd, mu + 1.96 * sd, color="#2A9D8F", alpha=0.22, label="±1.96σ Margin")
        ax.plot(t, tr[f"{key}_gru_mean"], color="#E84855", ls=":", lw=1.7, label="Action-GRU")
        ax.set_xlabel("Forecast Horizon (hours)"); ax.set_ylabel(yl); ax.set_title(title)
        ax.grid(True, ls="--", alpha=0.3); ax.legend(fontsize=8.2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=260, bbox_inches="tight")
    plt.close(fig)


def main():
    in_dir = r"results\revision_v3"
    out_dir = r"paper\figures"
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(in_dir, "unified_single_pond.json"), "r", encoding="utf-8") as f:
        sp = json.load(f)
    with open(os.path.join(in_dir, "multitopo_3seed.json"), "r", encoding="utf-8") as f:
        mt = json.load(f)
    with open(os.path.join(in_dir, "real_tilapia_3seed.json"), "r", encoding="utf-8") as f:
        rl = json.load(f)

    make_fig2_horizon_cf(sp, os.path.join(out_dir, "fig2_horizon_cf_comparison.png"))
    make_fig3_ablation_convergence(sp, os.path.join(out_dir, "fig3_ablation_convergence.png"))
    make_fig4_calibration_ood(sp, os.path.join(out_dir, "fig4_calibration_ood.png"))
    make_fig5_72h_forecast(sp["forecast_trace"], os.path.join(out_dir, "fig5_72h_forecast_uncertainty.png"))
    make_fig6_counterfactual(sp["cf_scenarios"], os.path.join(out_dir, "fig6_counterfactual_scenarios.png"))
    make_fig7_multitopo(mt, os.path.join(out_dir, "fig7_multitopo_3seed.png"))
    make_fig8_cross_sim_and_control(sp, os.path.join(out_dir, "fig8_cross_simulator_control.png"))
    make_fig9_real_tilapia(rl, os.path.join(out_dir, "fig9_real_tilapia_validation.png"))
    print("Generated all 8 data figures (fig2..fig9) in paper\\figures\\!")


if __name__ == "__main__":
    main()

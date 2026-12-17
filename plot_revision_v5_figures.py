# -*- coding: utf-8 -*-
"""Generate high-legibility publication-grade figures (fig2..fig9) from results/revision_v5/."""
from __future__ import annotations

import json
import os
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_revision_v3_figures import (
    make_fig2_horizon_cf,
    make_fig3_ablation_convergence,
    make_fig4_calibration_ood,
    make_fig5_72h_forecast,
    make_fig6_counterfactual,
    make_fig7_multitopo,
    make_fig9_real_tilapia,
)

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 260
plt.rcParams["font.size"] = 10.0
plt.rcParams["axes.titlesize"] = 11.2
plt.rcParams["axes.labelsize"] = 10.2
plt.rcParams["xtick.labelsize"] = 8.8
plt.rcParams["ytick.labelsize"] = 9.2
plt.rcParams["legend.fontsize"] = 8.4
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False


def make_fig8_v5(sp: dict, out_path: str) -> None:
    """Fig. 8 (v5): (a) Cross-Simulator (Plant B + Plant C) Transfer;
    (b) Strictly Fair 10-Scenario 8-Way Storm Control (incl. exact Rule-IsoBudget & matched 72h K=32 Oracle-MPC)."""
    s2r_p = sp["aggregated_sim2real_perturbed"]
    s2r_i = sp["aggregated_sim2real_independent"]
    cl = sp["closed_loop_10scenario"]["per_policy"]

    models = ["GRU+CF", "GRU+CF-Ens3", "GRU+CF+Phys", "A3_wo_PhysicsLayer", "Aqua-PEWM"]
    disp = {
        "GRU+CF": "GRU+CF", "GRU+CF-Ens3": "GRU+CF\nEns-3", "GRU+CF+Phys": "GRU+CF\n+Phys",
        "A3_wo_PhysicsLayer": "A3\n-Phys", "Aqua-PEWM": "Aqua-PEWM\n(Ours)",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.3), gridspec_kw={"width_ratios": [1.05, 1.25]})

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
    ax1.set_xticks(x); ax1.set_xticklabels([disp[m] for m in models], fontsize=8.6)
    ax1.set_ylabel("Duration-Weighted 72 h DO RMSE (mg/L) ↓")
    ax1.set_title("(a) Cross-Simulator Transfer: Plant B & Plant C (3-Seed)")
    ax1.grid(axis="y", ls="--", alpha=0.35)
    ax1.legend(loc="upper right", ncol=2, fontsize=7.9)

    pols = [
        ("Rule-Baseline", "Rule\nBase", "#6C757D"),
        ("Rule+SameShield", "Rule+\nShield", "#ADB5BD"),
        ("Rule-IsoBudget", "Rule\nIsoBudg.", "#8D99AE"),
        ("GRU+CF+SafeMPPI", "GRU+CF\n+MPPI", "#457B9D"),
        ("A5+MPPI(noUnc)", "A5\n+MPPI", "#F4A261"),
        ("Aqua-PEWM+MPPI(noSh)", "Aqua\nnoSh", "#2A9D8F"),
        ("Aqua-PEWM+SafeMPPI", "Aqua+\nSafeMPPI", "#1B4332"),
        ("Oracle-MPC(72h,K32)", "Oracle\n72h,K32", "#7209B7"),
    ]
    xp = np.arange(len(pols))
    hyp_m = [cl[p[0]]["do_below_crit_pct"]["mean"] for p in pols]
    hyp_s = [cl[p[0]]["do_below_crit_pct"]["std"] for p in pols]
    ene_m = [cl[p[0]]["energy_kwh"]["mean"] for p in pols]
    p_cols = [p[2] for p in pols]

    bars2 = ax2.bar(xp, hyp_m, yerr=hyp_s, capsize=2.5, color=p_cols, alpha=0.92, error_kw={"lw": 0.95})
    for b, mu, sd, en in zip(bars2, hyp_m, hyp_s, ene_m):
        ax2.annotate(f"{mu:.1f}%\n({en:.0f}kWh)", (b.get_x() + b.get_width() / 2, mu + sd),
                     ha="center", va="bottom", fontsize=7.2, xytext=(0, 2), textcoords="offset points")
    ax2.set_xticks(xp); ax2.set_xticklabels([p[1] for p in pols], fontsize=8.0)
    ax2.set_ylim(0, max(h + s for h, s in zip(hyp_m, hyp_s)) * 1.28 + 3.0)
    ax2.set_ylabel("Critical Hypoxia (% Time DO < 3.5 mg/L) ↓")
    ax2.set_title("(b) 10-Scenario 24 h Storm Control (Iso-Budget & 72h Oracle)")
    ax2.grid(axis="y", ls="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=260, bbox_inches="tight")
    plt.close(fig)


def main():
    in_dir = r"results\revision_v5"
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
    make_fig8_v5(sp, os.path.join(out_dir, "fig8_cross_simulator_control.png"))
    make_fig9_real_tilapia(rl, os.path.join(out_dir, "fig9_real_tilapia_validation.png"))
    print("Generated all 8 v5 data figures (fig2..fig9) in paper\\figures\\!")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Generate high-legibility publication-grade Fig. 1 architecture diagram for Aqua-PEWM (v3)."""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def draw_box(
    ax, x, y, w, h, title="", lines=None,
    fc="#F8FAFC", ec="#334155", lw=1.6,
    title_fc=None, title_color="#FFFFFF",
    title_size=10.0, body_size=8.5,
    radius=0.09, zorder=2, header_h=0.44,
):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder,
    )
    ax.add_patch(box)

    if title and title_fc:
        hdr = FancyBboxPatch(
            (x, y + h - header_h), w, header_h,
            boxstyle=f"round,pad=0.02,rounding_size={radius}",
            facecolor=title_fc, edgecolor=ec, linewidth=lw, zorder=zorder + 1,
        )
        ax.add_patch(hdr)
        ax.text(
            x + w / 2.0, y + h - header_h / 2.0, title,
            ha="center", va="center", fontsize=title_size,
            fontweight="bold", color=title_color, zorder=zorder + 2,
        )
        body_top, body_bot = y + h - header_h - 0.09, y + 0.09
    else:
        body_top, body_bot = y + h - 0.09, y + 0.09

    if lines:
        n = len(lines)
        cy = (body_top + body_bot) / 2.0
        step = min(0.30, (body_top - body_bot) / max(n, 1))
        start_y = cy + (n - 1) * step / 2.0
        for idx, line in enumerate(lines):
            ax.text(
                x + w / 2.0, start_y - idx * step, line,
                ha="center", va="center", fontsize=body_size,
                color="#1E293B", zorder=zorder + 2,
            )


def draw_subbox(
    ax, x, y, w, h, title, lines,
    fc="#FFFFFF", ec="#64748B", title_color="#0F172A",
    lw=1.2, title_size=8.9, body_size=8.0, zorder=3,
):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.015,rounding_size=0.07",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder,
    )
    ax.add_patch(box)
    if lines:
        total_lines = 1 + len(lines)
        step = min(0.27, (h - 0.14) / total_lines)
        top_y = y + h / 2.0 + (total_lines - 1) * step / 2.0
        ax.text(
            x + w / 2.0, top_y, title,
            ha="center", va="center", fontsize=title_size,
            fontweight="bold", color=title_color, zorder=zorder + 1,
        )
        for i, ln in enumerate(lines):
            ax.text(
                x + w / 2.0, top_y - (i + 1) * step, ln,
                ha="center", va="center", fontsize=body_size,
                color="#1E293B", zorder=zorder + 1,
            )
    else:
        ax.text(
            x + w / 2.0, y + h / 2.0, title,
            ha="center", va="center", fontsize=title_size,
            fontweight="bold", color=title_color, zorder=zorder + 1,
        )


def draw_arrow(ax, x0, y0, x1, y1, color="#334155", lw=1.9, ls="-", zorder=5):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=6.5,head_width=3.8",
        color=color, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(arr)


def draw_badge(ax, x, y, text, fc="#E2E8F0", ec="#475569", fg="#0F172A", size=7.8):
    ax.text(
        x, y, text,
        ha="center", va="center", fontsize=size,
        fontfamily="DejaVu Sans", fontweight="bold", color=fg,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=fc, edgecolor=ec, lw=1.0),
        zorder=6,
    )


def main():
    plt.rcParams["font.family"] = "DejaVu Sans"

    fig, ax = plt.subplots(figsize=(15.4, 9.0), dpi=300)
    ax.set_xlim(0.0, 15.4)
    ax.set_ylim(0.0, 9.0)
    ax.axis("off")

    NAVY, BLUE, TEAL = "#1E3A5F", "#1D4ED8", "#0F766E"
    AMBER, CRIMSON, INDIGO = "#B45309", "#B91C1C", "#3730A3"
    EMERALD, SLATE = "#065F46", "#334155"

    # Title Banner
    ax.text(
        7.7, 8.68,
        "Aqua-PEWM: Physics-Aware Action-Conditioned World Model & Risk-Aware Control Loop",
        ha="center", va="center", fontsize=14.2, fontweight="bold", color="#0F172A",
    )
    ax.text(
        7.7, 8.32,
        "Reference Spec (single_pond_3layer: N=3, L_hist=25, L_fut=60/88, d=128, L=4, H=3)   |   828,822 Params (3.32 MB / 3.16 MiB FP32)",
        ha="center", va="center", fontsize=9.8, color="#475569",
    )

    # 3 generous columns with 0.72 inter-column gaps so badges sit cleanly inside the gap
    # 0.22 + 4.48 + 0.72 + 4.48 + 0.72 + 4.56 = 15.18
    W1, W2, W3 = 4.48, 4.48, 4.56
    G = 0.72
    X1 = 0.22
    X2 = X1 + W1 + G
    X3 = X2 + W2 + G

    # =========================================================================
    # ROW 1 (y = 4.62 .. 8.00)
    # =========================================================================
    R1_Y, R1_H = 4.62, 3.38

    draw_box(ax, X1, R1_Y, W1, R1_H, title="1. Multi-Scale Aligned Inputs", fc="#F8FAFC", ec=SLATE, title_fc=NAVY)
    draw_subbox(
        ax, X1 + 0.14, 6.42, W1 - 0.28, 1.00,
        title="24 h History (L_hist = 25 bins)",
        lines=["WQ (14d) + Mask M_wq (11d) + BIO (8d)", "ENV (14d) + ACT_hist (5d) [9×2h, 4×1h, 12×10m]"],
        fc="#EFF6FF", ec="#3B82F6", title_color="#1E40AF",
    )
    draw_subbox(
        ax, X1 + 0.14, 5.30, W1 - 0.28, 1.00,
        title="72 h Future Query (L_fut = 60 / 88)",
        lines=["Learnable Query + Noisy Weather (Ẽ, σ_E)", "Candidate Controls A_fut (5d) + BIO_fut (8d)"],
        fc="#F0FDF4", ec="#16A34A", title_color="#166534",
    )
    draw_subbox(
        ax, X1 + 0.14, 4.74, W1 - 0.28, 0.44,
        title="Action Aug (5d→10d): Cum. Aer/Exch + 2/6/18h Lags",
        lines=[], fc="#FEF3C7", ec="#D97706", title_color="#92400E", title_size=7.9,
    )

    draw_box(ax, X2, R1_Y, W2, R1_H, title="2. WaterStateEncoder (237k)", fc="#EFF6FF", ec=BLUE, title_fc=BLUE)
    draw_subbox(
        ax, X2 + 0.14, 6.46, W2 - 0.28, 0.96,
        title="4 Parallel Modality MLPs → d = 128",
        lines=["WQ (25→128)  |  BIO+Sp (24→128)", "ENV (14→128)  |  ACT (10→128)"],
        fc="#FFFFFF", ec="#2563EB", title_color="#1D4ED8",
    )
    draw_subbox(
        ax, X2 + 0.14, 5.48, W2 - 0.28, 0.86,
        title="4-Token Cross-Modal MHSA + FFN",
        lines=["Reshaped (B·L·N, 4, 128) — no 4× seq blowup", "Pre-LN 4-Head Attention (132.5k params)"],
        fc="#DBEAFE", ec="#1D4ED8", title_color="#1E3A8A",
    )
    draw_subbox(
        ax, X2 + 0.14, 4.74, W2 - 0.28, 0.62,
        title="Gated Pooling + Spatial-Time PE",
        lines=["h = Σ_m α_m z'_m + Node Emb + PE(t, Δt)"],
        fc="#FFFFFF", ec="#2563EB", title_color="#1E40AF",
    )

    draw_box(ax, X3, R1_Y, W3, R1_H, title="3. Physics-Biased Backbone (530k)", fc="#F0FDFA", ec=TEAL, title_fc=TEAL)
    draw_subbox(
        ax, X3 + 0.14, 6.42, W3 - 0.28, 1.00,
        title="4 × Pre-LN SDPA Transformer Blocks",
        lines=["Attn = softmax(QKᵀ/√d_h + B_aqua + M) V", "d = 128, H_attn = 8, FFN = 256, S = (Lh+Lf)·N"],
        fc="#FFFFFF", ec="#0F766E", title_color="#115E59",
    )
    draw_subbox(
        ax, X3 + 0.14, 4.74, W3 - 0.28, 1.56,
        title="AquaticTransportBias B_aqua (43 p)",
        lines=[
            "G⁽¹⁾: Vertical Mix γ_mix(ū_mix, ΔT_vert) + Settling",
            "G⁽²⁾: Directed Hydraulic Advection (RAS/Multi)",
            "G⁽³⁾: O₂ Aerator/Surface ↔ Respiration",
            "G⁽⁴⁾: TAN ↔ Biofilter + −β_m log(1+|Δt|/6h)",
        ],
        fc="#CCFBF1", ec="#0D9488", title_color="#134E4A",
    )

    draw_arrow(ax, X1 + W1 + 0.04, 6.22, X2 - 0.04, 6.22, color=SLATE)
    draw_badge(ax, (X1 + W1 + X2) / 2, 6.66, "4 Modal\nStreams", fc="#F1F5F9", ec=SLATE, size=7.6)
    draw_arrow(ax, X2 + W2 + 0.04, 6.22, X3 - 0.04, 6.22, color=BLUE)
    draw_badge(ax, (X2 + W2 + X3) / 2, 6.66, "(B, S,\n128)", fc="#DBEAFE", ec=BLUE, fg="#1E3A8A", size=7.6)

    # =========================================================================
    # ROW 2 (y = 0.28 .. 3.74)
    # =========================================================================
    R2_Y, R2_H = 0.28, 3.46

    draw_box(ax, X3, R2_Y, W3, R2_H, title="4. 3-Head ZOH + Hard Chem (62k)", fc="#FFFBEB", ec=AMBER, title_fc=AMBER)
    draw_subbox(
        ax, X3 + 0.14, 2.26, W3 - 0.28, 0.92,
        title="Decoupled 2-Phase ZOH Heads (H = 3)",
        lines=[
            "Phase 1 mean_net: ŷ⁽ʰ⁾ = y₀ + Σ K(τ)r⁽ʰ⁾ (+ Proc)",
            "Phase 2 var_net (sg): σ² = Σ V(τ)ν⁽ʰ⁾ (0 drift)",
        ],
        fc="#FFFFFF", ec="#D97706", title_color="#92400E",
    )
    draw_subbox(
        ax, X3 + 0.14, 0.42, W3 - 0.28, 1.72,
        title="Hard Physical-Chemical Layer (0 p)",
        lines=[
            "Smooth Bounds: DO ≥ 0, TAN ≥ 0, pH ∈ (4, 11)",
            "Benson–Krause DO_sat | Emerson–EPA–Spotte pKa",
            "Exact NH₃-N = TAN / (1 + 10^(pKa−pH)) (0 err)",
            "Epistemic σ²_epi + Full-Cov Delta JᵀΣJ (NH₃)",
        ],
        fc="#FEE2E2", ec=CRIMSON, title_color="#7F1D1D",
    )

    draw_box(ax, X2, R2_Y, W2, R2_H, title="5. Risk-Aware SafeAquaMPPI", fc="#EEF2FF", ec=INDIGO, title_fc=INDIGO)
    draw_subbox(
        ax, X2 + 0.14, 1.72, W2 - 0.28, 1.46,
        title="Low-Rank Receding-Horizon MPPI",
        lines=[
            "32 Control Knots + 9 Meals, AR(1) Noise (β=0.7)",
            "Gaussian Risk Margin (κ=1.96): DO_lcb, NH₃_ucb",
            "Cost: Hypoxia + NH₃ + pH + TOU + Feed + σ²_epi",
            "ESS-Bisection Temp (ESS=16) → Optimal a₀*",
        ],
        fc="#FFFFFF", ec="#4338CA", title_color="#312E81",
    )
    draw_subbox(
        ax, X2 + 0.14, 0.42, W2 - 0.28, 1.18,
        title="Deterministic Safety Shield",
        lines=[
            "Check 6 h Epistemic OOD std & min DO_lcb",
            "Fallback: Full Aeration + Suspend Feeding",
            "20 min Min Dwell + First-Step Slew-Rate Cap",
        ],
        fc="#FFF1F2", ec="#BE123C", title_color="#9F1239",
    )

    draw_box(ax, X1, R2_Y, W1, R2_H, title="6. Simulated & Real IoT Plants", fc="#ECFDF5", ec=EMERALD, title_fc=EMERALD)
    draw_subbox(
        ax, X1 + 0.14, 2.00, W1 - 0.28, 1.18,
        title="Multi-Topology & Cross-Simulator",
        lines=[
            "Single (N=3) | RAS (N=4) | Multi-Pond (N=8)",
            "Plant B: Perturbed + Algal Crash + Sensor Drift",
            "Plant C: Independent Functional-Form Plant",
        ],
        fc="#FFFFFF", ec="#047857", title_color="#065F46",
    )
    draw_subbox(
        ax, X1 + 0.14, 0.42, W1 - 0.28, 1.46,
        title="Closed-Loop & Real Open-Loop Eval",
        lines=[
            "Execute Safe a₀ → 10 min Dynamics & Telemetry",
            "Rolling 24 h History + 3-Day Passive Calib.",
            "Preliminary 24 h Open-Loop: Tilapia IoT Telemetry",
            "(Sensors 2026; 0% TAN observed, Masked Loss)",
        ],
        fc="#D1FAE5", ec="#059669", title_color="#064E3B",
    )

    # Inter-row & bottom arrows
    y_gap = (R1_Y + R2_Y + R2_H) / 2.0
    x_right_mid = X3 + W3 / 2.0
    draw_arrow(ax, x_right_mid, R1_Y - 0.04, x_right_mid, R2_Y + R2_H + 0.04, color=TEAL)
    draw_badge(ax, x_right_mid + 1.18, y_gap, "Future Tokens\n(B, Lf, N, 128)", fc="#CCFBF1", ec=TEAL, fg="#115E59", size=7.8)

    draw_arrow(ax, X3 - 0.04, 2.00, X2 + W2 + 0.04, 2.00, color=CRIMSON)
    draw_badge(ax, (X2 + W2 + X3) / 2, 2.46, "72 h\n(μ, σ)", fc="#FEE2E2", ec=CRIMSON, fg="#7F1D1D", size=7.8)

    draw_arrow(ax, X2 - 0.04, 2.00, X1 + W1 + 0.04, 2.00, color="#BE123C")
    draw_badge(ax, (X1 + W1 + X2) / 2, 2.44, "Safe\na₀", fc="#FFF1F2", ec="#BE123C", fg="#9F1239", size=7.8)

    x_left_fb = X1 + 1.30
    draw_arrow(ax, x_left_fb, R2_Y + R2_H + 0.04, x_left_fb, R1_Y - 0.04, color=EMERALD)
    draw_badge(ax, x_left_fb, y_gap, "Rolling 24 h Telemetry", fc="#D1FAE5", ec=EMERALD, fg="#064E3B", size=7.8)

    x_q_start = X2 + 1.40
    x_q_end = X1 + 3.45
    ax.plot(
        [x_q_start, x_q_start, x_q_end, x_q_end],
        [R2_Y + R2_H + 0.04, y_gap, y_gap, R1_Y - 0.14],
        color=INDIGO, lw=1.7, ls="--", zorder=4,
    )
    draw_arrow(ax, x_q_end, y_gap + 0.04, x_q_end, R1_Y - 0.04, color=INDIGO, lw=1.7, ls="--")
    draw_badge(
        ax, (x_q_start + x_q_end) / 2.0, y_gap,
        "K-Candidate Rollout Queries A_fut",
        fc="#E0E7FF", ec=INDIGO, fg="#312E81", size=7.8,
    )

    out_path = Path(__file__).resolve().parent / "figures" / "fig1_architecture.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()

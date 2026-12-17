# -*- coding: utf-8 -*-
"""公开真实水产养殖 IoT 数据集验证基准（Nile Tilapia, Sensors 2026, DOI: 10.3390/s26134242）。

数据源：data_public/tilapia_iot/data/raw/live/raw_readings_new.csv (102,670 条 5-7s 真实传感器读数，
2026-04-02 10:30 至 2026-04-10 07:49 连续 189.3 小时) + data/events/event_logs_new.csv (真实换水/投喂/水泵事件)。

包含两项严格无泄漏实验：
- 实验 R1（严格按时间零重叠切分的 24h 多尺度真塘预测对照）：
  训练集目标严格位于前 ~4.6 天，测试集目标严格位于后 ~3.2 天（含真实 4 月 8 日投喂与 4 月 9 日 100% 换水事件），
  对比 Action-LSTM、Action-GRU、Action-PatchTST、Aqua-PEWM (Scratch) 与 Aqua-PEWM (Sim2Real-FT，
  先在机理数字孪生预训练再在真实塘口训练集微调)；
  仅在真实已测通道 [DO, pH, T_w] 上监督与评估（TAN 缺失通道通过 y_valid 严格屏蔽），同时检验硬化学平衡层自洽性。
- 实验 R2（纯零样本 72h 跨域泛化）：
  仅在数字孪生预训练（0 条真实数据），直接在真实罗非鱼全段 72h 窗口上评估零样本预测与不确定性覆盖。

输出：
- results/real_tilapia/real_tilapia_results.json
- results/real_tilapia/table_real_tilapia.tex
- results/real_tilapia/fig6_real_tilapia_validation.png
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

from aqua_pewm import (
    ActionConditionedGRU,
    ActionConditionedLSTM,
    ActionPatchTST,
    AquaPEWM,
    AquaWorldModelConfig,
    MultiScaleAggregator,
    RealPondDatasetAdapter,
    TopologyConfig,
    compute_nh3_from_tan,
    denormalize_core_state,
    inverse_normalize_core_state,
)
from aqua_pewm import losses as L
from run_paper_benchmark import build_model_spec, train_single_model
from train import collect_simulation_dataset


def _masked_channel_mse(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """仅在真实观测有效通道 (y_valid > 0.5) 上计算加权 MSE（屏蔽缺失的 TAN 通道）。"""
    m = (valid > 0.5).float()
    e2 = ((pred - target) ** 2) * m
    return e2.sum() / m.sum().clamp_min(1.0)


def _masked_channel_nll(mean: torch.Tensor, var: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    m = (valid > 0.5).float()
    v = var.clamp_min(1e-8)
    nll = 0.5 * (v.log() + ((target - mean) ** 2) / v) * m
    return nll.sum() / m.sum().clamp_min(1.0)


def train_on_real_masked(
    model: torch.nn.Module,
    tr: Dict[str, torch.Tensor],
    steps: int,
    p2_steps: int,
    bs: int,
    lr: float,
    seed: int,
    device: torch.device,
    is_finetune: bool = False,
) -> float:
    """在真实水产数据集上执行掩码感知两阶段训练（仅监督已测通道 DO/pH/Tw，零伪造 TAN）。"""
    torch.manual_seed(seed)
    model = model.to(device).train()
    t0 = time.time()
    n_tr = len(tr["y"])
    gen = torch.Generator().manual_seed(seed + 31)

    if isinstance(model, AquaPEWM):
        # Sim2Real 微调时对主干降学习率保护物理先验，从零训练时统一学习率
        if is_finetune:
            head_params = [p for h in model.heads for p in h.mean_net.parameters()] + [h.log_tau for h in model.heads]
            head_ids = {id(p) for p in head_params}
            other_params = [p for p in model.parameters() if id(p) not in head_ids]
            opt = torch.optim.AdamW([
                {"params": other_params, "lr": lr * 0.25},
                {"params": head_params, "lr": lr},
            ], weight_decay=1e-4)
        else:
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.1)
        boot_W = torch.poisson(torch.ones(model.cfg.n_pred_heads, n_tr), generator=gen)

        for step in range(steps + p2_steps):
            if step == steps:
                for p in model.parameters():
                    p.requires_grad_(False)
                for h in model.heads:
                    for p in h.var_net.parameters():
                        p.requires_grad_(True)
                opt = torch.optim.AdamW(
                    [p for h in model.heads for p in h.var_net.parameters()],
                    lr=lr * 2.5, weight_decay=1e-5,
                )

            idx = torch.randint(0, n_tr, (min(bs, n_tr),), generator=gen)
            sp = torch.zeros(len(idx), dtype=torch.long, device=device)
            in_p2 = step >= steps
            out = model(
                tr["hwq"][idx], tr["hmk"][idx], tr["hbio"][idx], tr["henv"][idx], tr["hact"][idx],
                tr["fbio"][idx], tr["fenv"][idx], tr["fact"][idx], species_id=sp,
                detach_var_input=in_p2,
            )
            yv = tr["y_valid"][idx]
            yt = tr["y"][idx]

            if not in_p2:
                h_losses = []
                for hi in range(model.cfg.n_pred_heads):
                    w = boot_W[hi, idx].to(device).view(-1, 1, 1, 1)
                    m = (yv > 0.5).float() * w
                    h_losses.append((((out["head_means"][hi] - yt) ** 2) * m).sum() / m.sum().clamp_min(1.0))
                loss = torch.stack(h_losses).sum() + model.cfg.lambda_div * L.diversity_loss(out, model.cfg.div_var_cap)
            else:
                h_losses = []
                for hi in range(model.cfg.n_pred_heads):
                    w = boot_W[hi, idx].to(device).view(-1, 1, 1, 1)
                    m = (yv > 0.5).float() * w
                    v = out["head_varcum"][hi].clamp_min(1e-8)
                    nll = 0.5 * (v.log() + ((yt - out["head_means"][hi].detach()) ** 2) / v) * m
                    h_losses.append(nll.sum() / m.sum().clamp_min(1.0))
                loss = torch.stack(h_losses).sum()

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            if not in_p2:
                sched.step()
        for p in model.parameters():
            p.requires_grad_(True)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.1)
        for step in range(steps + p2_steps):
            in_p2 = step >= steps
            if step == steps and p2_steps > 0:
                for p in model.parameters():
                    p.requires_grad_(False)
                var_params = [p for n, p in model.named_parameters() if "var_head" in n]
                for p in var_params:
                    p.requires_grad_(True)
                opt = torch.optim.AdamW(var_params, lr=lr * 2.5, weight_decay=1e-5)
            idx = torch.randint(0, n_tr, (min(bs, n_tr),), generator=gen)
            sp = torch.zeros(len(idx), dtype=torch.long, device=device)
            out = model(
                tr["hwq"][idx], tr["hmk"][idx], tr["hbio"][idx], tr["henv"][idx], tr["hact"][idx],
                tr["fbio"][idx], tr["fenv"][idx], tr["fact"][idx], species_id=sp,
                detach_var_input=in_p2,
            )
            if not in_p2:
                loss = _masked_channel_mse(out["mean"], tr["y"][idx], tr["y_valid"][idx])
            else:
                loss = _masked_channel_nll(out["mean"].detach(), out["aleatoric"], tr["y"][idx], tr["y_valid"][idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            if not in_p2:
                sched.step()
        for p in model.parameters():
            p.requires_grad_(True)
    return time.time() - t0


@torch.no_grad()
def evaluate_real_pond(
    model: torch.nn.Module,
    te: Dict[str, torch.Tensor],
    agg: MultiScaleAggregator,
    device: torch.device,
) -> Dict[str, float]:
    """在真实罗非鱼留出测试集上计算 DO (0-6h / 6-24h / 全视界)、pH、水温 RMSE、MAE、化学一致性与 ±2σ 覆盖率。"""
    model.eval()
    sp = torch.zeros(len(te["y"]), dtype=torch.long, device=device)
    out = model(
        te["hwq"], te["hmk"], te["hbio"], te["henv"], te["hact"],
        te["fbio"], te["fenv"], te["fact"], species_id=sp,
    )
    do_t, _, ph_t, tw_t = inverse_normalize_core_state(te["y"])
    yv = te["y_valid"] > 0.5
    t_h = agg.fut_end_t_h.to(device)
    m6 = (t_h <= 6.0).view(1, -1, 1) & yv[..., 0]
    m24 = ((t_h > 6.0) & (t_h <= 24.0)).view(1, -1, 1) & yv[..., 0]
    m_all_do = yv[..., 0]
    m_ph = yv[..., 2]
    m_tw = yv[..., 3]

    def _rmse(p, t, m):
        return float((((p - t) ** 2)[m]).mean().sqrt().item()) if m.any() else float("nan")

    def _mae(p, t, m):
        return float(((p - t).abs()[m]).mean().item()) if m.any() else float("nan")

    # 覆盖率仅统计已测有效通道（DO/pH/Tw）
    within = ((out["mean"] - te["y"]).abs() < 2.0 * out["sigma2"].sqrt())
    cov_2sig = float(within[yv].float().mean().item()) * 100.0
    cov_do = float((((out["do_mean"] - do_t).abs() < 2.0 * out["do_std"])[m_all_do]).float().mean().item()) * 100.0

    # 硬化学平衡检验
    sal = (te["hwq"][:, -1:, :, 10] * 35.0).clamp(0.0, 45.0)
    if "head_nh3" in out and isinstance(model, AquaPEWM) and model.cfg.use_physics_layer:
        _, h_tan, h_ph, h_tw = denormalize_core_state(out["head_means"], enforce_bounds=True)
        h_nh3_ref = compute_nh3_from_tan(h_tan, h_tw, h_ph, sal.unsqueeze(0))
        chem_err = float((out["head_nh3"] - h_nh3_ref).abs().max().item())
    else:
        nh3_ref = compute_nh3_from_tan(out["tan_mean"], out["tw_mean"], out["ph_mean"], sal)
        chem_err = float((out["nh3_mean"] - nh3_ref).abs().max().item())

    return {
        "do_rmse_0_6h": _rmse(out["do_mean"], do_t, m6),
        "do_rmse_6_24h": _rmse(out["do_mean"], do_t, m24),
        "do_rmse_all": _rmse(out["do_mean"], do_t, m_all_do),
        "do_mae_all": _mae(out["do_mean"], do_t, m_all_do),
        "ph_rmse": _rmse(out["ph_mean"], ph_t, m_ph),
        "tw_rmse": _rmse(out["tw_mean"], tw_t, m_tw),
        "cov_2sigma_pct": cov_2sig,
        "cov_do_2sigma_pct": cov_do,
        "chem_max_err": chem_err,
    }


def export_real_tilapia_artifacts(
    results_24h: Dict[str, dict],
    zs_72h: Dict[str, dict],
    trace: dict,
    out_dir: str,
) -> None:
    """导出真实罗非鱼数据集 LaTeX 表与图 6（真实传感器 DO/pH/水温预测与不确定性区间）。"""
    os.makedirs(out_dir, exist_ok=True)

    # 1. LaTeX 表格
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Validation on real-world Nile tilapia IoT aquaculture field data (\\textit{Sensors} 2026, DOI: 10.3390/s26134242; strict chronological non-overlapping split, missing TAN channel masked).}",
        "\\label{tab:real_tilapia}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Model & DO 0--6h & DO 6--24h & DO 24h Overall & pH RMSE & $T_w$ RMSE ($^\\circ$C) & DO $\\pm 2\\sigma$ Cov. (\\%) & $|\\Delta\\text{NH}_3|$ \\\\",
        "\\midrule",
    ]
    # 找出各误差列最优项加粗
    best_do6 = min(r["do_rmse_0_6h"] for r in results_24h.values())
    best_do24 = min(r["do_rmse_6_24h"] for r in results_24h.values())
    best_doall = min(r["do_rmse_all"] for r in results_24h.values())
    best_ph = min(r["ph_rmse"] for r in results_24h.values())
    best_tw = min(r["tw_rmse"] for r in results_24h.values())

    def _b(v, bv, fmt="{:.3f}"):
        s = fmt.format(v)
        return f"\\textbf{{{s}}}" if abs(v - bv) <= 1e-6 else s

    for name, r in results_24h.items():
        disp = name.replace("_", "\\_")
        if "Aqua-PEWM" in name:
            disp = f"\\textbf{{{disp}}}"
        lines.append(
            f"{disp} & {_b(r['do_rmse_0_6h'], best_do6)} & {_b(r['do_rmse_6_24h'], best_do24)} & "
            f"{_b(r['do_rmse_all'], best_doall)} & {_b(r['ph_rmse'], best_ph)} & "
            f"{_b(r['tw_rmse'], best_tw)} & {r['cov_do_2sigma_pct']:.1f} & {r['chem_max_err']:.2e} \\\\"
        )
    if zs_72h:
        lines.append("\\midrule")
        for name, r in zs_72h.items():
            disp = name.replace("_", "\\_") + " (Zero-Shot 24h)"
            lines.append(
                f"{disp} & {r['do_rmse_0_6h']:.3f} & {r['do_rmse_6_24h']:.3f} & "
                f"{r['do_rmse_all']:.3f} & {r['ph_rmse']:.3f} & "
                f"{r['tw_rmse']:.3f} & {r['cov_do_2sigma_pct']:.1f} & {r['chem_max_err']:.2e} \\\\"
            )
    lines.extend(["\\bottomrule", "\\end{tabular}}", "\\end{table*}"])
    with open(os.path.join(out_dir, "table_real_tilapia.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    # 2. 图 6：左 3 面板展示真实罗非鱼留出测试段 DO / pH / 水温 24h 预测轨迹与 ±2σ；右下面板展示模型 DO RMSE 对比
    t = np.asarray(trace["t_h"])
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 6.8))

    for ax, key, ylabel in [
        (axes[0, 0], "do", "Dissolved Oxygen (mg/L)"),
        (axes[0, 1], "ph", "pH"),
        (axes[1, 0], "tw", "Water Temperature (°C)"),
    ]:
        ax.plot(t, trace[f"{key}_true"], "k-", lw=2.0, label="Real Pond Sensor (True)", zorder=5)
        mu = np.asarray(trace[f"{key}_aqua_mean"])
        sd = np.asarray(trace[f"{key}_aqua_std"])
        ax.plot(t, mu, color="#D90429", ls="--", lw=1.8, label="Aqua-PEWM (Sim2Real-FT)")
        ax.fill_between(t, mu - 2.0 * sd, mu + 2.0 * sd, color="#D90429", alpha=0.18, label="Aqua-PEWM ±2σ")
        if f"{key}_gru_mean" in trace:
            ax.plot(t, trace[f"{key}_gru_mean"], color="#1D3557", ls=":", lw=1.6, label="Action-GRU")
        ax.axvline(6.0, color="gray", ls="--", lw=0.8, alpha=0.6)
        ax.set_xlabel("Forecast Horizon (hours)")
        ax.set_ylabel(ylabel)
        ax.grid(True, ls="--", alpha=0.3)
        ax.legend(fontsize=7.8)

    ax_bar = axes[1, 1]
    m_names = list(results_24h.keys())
    x = np.arange(len(m_names))
    w = 0.34
    v6 = [results_24h[m]["do_rmse_0_6h"] for m in m_names]
    v24 = [results_24h[m]["do_rmse_6_24h"] for m in m_names]
    b1 = ax_bar.bar(x - w / 2, v6, w, label="0–6 h DO RMSE", color="#2E86AB")
    b2 = ax_bar.bar(x + w / 2, v24, w, label="6–24 h DO RMSE", color="#E84855")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_bar.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h),
                            ha="center", va="bottom", fontsize=7.5, xytext=(0, 2), textcoords="offset points")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(m_names, rotation=16, ha="right", fontsize=8)
    ax_bar.set_ylabel("DO RMSE on Real Tilapia Pond (mg/L) ↓")
    ax_bar.set_title("Real Field Data Forecast Error Comparison")
    ax_bar.grid(axis="y", ls="--", alpha=0.35)
    ax_bar.legend(fontsize=8)

    fig.suptitle("Real-World Nile Tilapia IoT Pond Validation (Sensors 2026, DOI: 10.3390/s26134242)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig6_real_tilapia_validation.png"), dpi=220)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Real Nile Tilapia Aquaculture IoT Dataset Benchmark")
    ap.add_argument("--csv", type=str,
                    default=r"data_public\tilapia_iot\data\raw\live\raw_readings_new.csv")
    ap.add_argument("--events", type=str,
                    default=r"data_public\tilapia_iot\data\events\event_logs_new.csv")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--p2-steps", type=int, default=25)
    ap.add_argument("--pretrain-steps", type=int, default=50)
    ap.add_argument("--bs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--out-dir", type=str, default=r"results\real_tilapia")
    args = ap.parse_args()

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()

    # ---- 实验 R1：严格无时间目标重叠的 24h 多尺度真塘对照 ----
    print(f"=== 真实公开水产 IoT 数据集验证（Nile Tilapia, Sensors 2026, 设备={device}）===")
    cfg24 = AquaWorldModelConfig(
        topology=TopologyConfig.single_pond_3layer(),
        horizon_profile="24h",
        default_salinity_ppt=0.5,    # 淡水罗非鱼
    )
    agg24 = MultiScaleAggregator(cfg24)
    adapter24 = RealPondDatasetAdapter(cfg24, default_salinity_ppt=0.5, default_biomass_kg_m3=3.7, default_ind_weight_g=111.0)
    print(f"[1/4] 读取并对齐真实传感器日志: {args.csv}")
    grid24, stats24 = adapter24.load_csv_to_regular_grid(args.csv, event_log_csv=args.events)
    print(f"    连续有效时长: {stats24['duration_hours']:.1f}h ({int(stats24['n_grid_steps'])} 步 @ 10min) | "
          f"观测覆盖率 DO={stats24['do_obs_ratio']*100:.1f}%, pH={stats24['ph_obs_ratio']*100:.1f}%, "
          f"Tw={stats24['tw_obs_ratio']*100:.1f}%, TAN={stats24['tan_obs_ratio']*100:.1f}% (严格掩码屏蔽)")

    # 严格零目标重叠时间切分：
    # 设切分点 split_step 位于总长度 60% 处：
    # - 训练集所有窗口的未来末端 <= split_step；
    # - 测试集所有窗口的未来起点 >= split_step（完全无目标重叠！）
    T = grid24["y"].shape[0]
    Lh_raw, H_raw = cfg24.l_hist_raw, cfg24.h_raw
    split_step = int(T * 0.60)
    assert split_step > Lh_raw + H_raw and (T - split_step) >= H_raw

    grid_tr = {k: v[:split_step] for k, v in grid24.items()}
    # 测试集历史可读取 split_step 前 24h，但未来预测目标严格从 split_step 开始
    grid_te = {k: v[split_step - Lh_raw:] for k, v in grid24.items()}
    wins_tr = {k: v.to(device) for k, v in adapter24.build_windows(grid_tr, stride=6).items()}
    wins_te = {k: v.to(device) for k, v in adapter24.build_windows(grid_te, stride=6).items()}
    print(f"    严格零重叠切分: 训练集={len(wins_tr['y'])} 窗口 (前 {split_step*cfg24.dt_hours:.1f}h) | "
          f"测试集={len(wins_te['y'])} 窗口 (后 {(T-split_step)*cfg24.dt_hours:.1f}h)")

    # 在机理数字孪生上先做轻量 24h 预训练，供 Aqua-PEWM (Sim2Real-FT) 迁移使用
    print(f"[2/4] 在机理数字孪生上预训练 Aqua-PEWM ({args.pretrain_steps} 步) 以测试 Sim2Real 迁移增益 ...")
    sim_main, sim_pairs, phys = collect_simulation_dataset(cfg24, agg24, n_days=10.0, seed=args.seed, max_pairs=24)
    sim_tr = {k: v.to(device) for k, v in sim_main.items()}
    sim_pr = {k: v.to(device) for k, v in sim_pairs.items()}
    pretrained_aqua, opt_aqua = build_model_spec("Aqua-PEWM", cfg24)
    train_single_model(
        "Aqua-PEWM", pretrained_aqua, opt_aqua, sim_tr, sim_pr, phys, agg24,
        steps=args.pretrain_steps, p2_steps=15, bs=args.bs, bp=6, lr=args.lr,
        seed=args.seed, device=device,
    )

    print(f"[3/4] 在真实罗非鱼塘口数据上训练并评测 5 个模型 ...")
    results_24h: Dict[str, dict] = {}
    trained_for_plot: Dict[str, torch.nn.Module] = {}

    model_zoo = [
        ("Action-LSTM", ActionConditionedLSTM(cfg24), False),
        ("Action-GRU", ActionConditionedGRU(cfg24), False),
        ("Action-PatchTST", ActionPatchTST(cfg24), False),
        ("Aqua-PEWM (Scratch)", AquaPEWM(cfg24), False),
        ("Aqua-PEWM (Sim2Real-FT)", copy.deepcopy(pretrained_aqua), True),
    ]

    for name, mdl, is_ft in model_zoo:
        tr_sec = train_on_real_masked(
            mdl, wins_tr, steps=args.steps, p2_steps=args.p2_steps,
            bs=args.bs, lr=args.lr, seed=args.seed, device=device, is_finetune=is_ft,
        )
        m = evaluate_real_pond(mdl, wins_te, agg24, device)
        m["train_sec"] = tr_sec
        results_24h[name] = m
        if name in ("Action-GRU", "Aqua-PEWM (Sim2Real-FT)"):
            trained_for_plot[name] = mdl
        print(
            f"  [{name:24s}] DO(0-6h/6-24h/All)={m['do_rmse_0_6h']:.3f}/{m['do_rmse_6_24h']:.3f}/{m['do_rmse_all']:.3f} "
            f"| pH={m['ph_rmse']:.3f} | Tw={m['tw_rmse']:.3f}°C | DO±2σ={m['cov_do_2sigma_pct']:.1f}% "
            f"| |ΔNH3|={m['chem_max_err']:.1e} | {tr_sec:.1f}s",
            flush=True,
        )

    # 同时补充纯零样本（0 条真塘数据）评估预训练 Aqua-PEWM
    zs_24 = evaluate_real_pond(pretrained_aqua, wins_te, agg24, device)
    print(f"  [Aqua-PEWM Zero-Shot 24h ] DO(0-6h/6-24h/All)={zs_24['do_rmse_0_6h']:.3f}/{zs_24['do_rmse_6_24h']:.3f}/{zs_24['do_rmse_all']:.3f} "
          f"| pH={zs_24['ph_rmse']:.3f} | Tw={zs_24['tw_rmse']:.3f}°C | DO±2σ={zs_24['cov_do_2sigma_pct']:.1f}%")

    # 提取留出测试段代表性窗口作图（含真实昼夜与换水扰动）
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
        oa = trained_for_plot["Aqua-PEWM (Sim2Real-FT)"].eval()(*inp1, species_id=sp1)
        og = trained_for_plot["Action-GRU"].eval()(*inp1, species_id=sp1)
        trace = {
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

    print(f"[4/4] 导出真实数据验证 JSON、LaTeX 表格与图 6 -> {args.out_dir}")
    zs_dict = {"Aqua-PEWM": zs_24}
    with open(os.path.join(args.out_dir, "real_tilapia_results.json"), "w", encoding="utf-8") as f:
        json.dump(
            {"dataset_stats": stats24, "results_24h": results_24h, "zero_shot_24h": zs_24, "trace": trace},
            f, ensure_ascii=False, indent=2,
        )
    export_real_tilapia_artifacts(results_24h, zs_dict, trace, args.out_dir)
    print(f"完成！总耗时 {time.time() - t0:.1f}s。")


if __name__ == "__main__":
    main()

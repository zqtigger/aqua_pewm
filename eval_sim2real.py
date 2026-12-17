# -*- coding: utf-8 -*-
"""Plant-Model Mismatch (Sim-to-Real) 鲁棒性与少样本被动微调基准脚本（攻克论文漏洞 3）。

实验设计：
1. 源域预训练：在标称数字孪生（Plant A）上预训练 GRU+CF、A3_wo_PhysicsLayer 与 Aqua-PEWM；
2. 零样本跨域评测（Zero-Shot Sim-to-Real）：直接迁移至结构失配目标塘口（Plant B，
   PerturbedAquaculturePlant：增氧效率 -30%、存塘生物量 +35%、底泥有机负荷 +40%、
   进水 TAN 3倍恶化、突发“倒藻”事件、探头附着漂移 + 25% 丢包、执行器一阶滞后）；
3. 真实塘口少样本在线校准（Few-Shot Passive Adaptation）：仅使用目标失配塘口前 3 天
   的**纯被动传感器数据**（无任何反事实分叉，模拟真实养殖场上线初期），冻结骨干微调预测头，
   检验 72h 预测误差修复能力与反事实动作响应保真度（不遗忘预训练因果动作规律）。

输出：
- results/sim2real_<topology>/sim2real_results.json
- results/sim2real_<topology>/table_sim2real.tex
- results/sim2real_<topology>/fig5_sim2real_transfer.png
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
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

from aqua_pewm import (
    AquaPEWM,
    AquaWorldModelConfig,
    IndependentAquaculturePlant,
    MultiScaleAggregator,
    PerturbedAquaculturePlant,
    compute_nh3_from_tan,
    denormalize_core_state,
    inverse_normalize_core_state,
    encode_weather_to_env,
    generate_weather_trajectory,
    make_noisy_weather_forecast,
)
from aqua_pewm import losses as L
from run_paper_benchmark import (
    build_model_spec,
    evaluate_model_comprehensive,
    train_single_model,
)
from train import (
    _fork_rollout,
    _make_topology,
    _sample_exploration_action,
    collect_simulation_dataset,
)


def collect_mismatched_target_dataset(
    cfg: AquaWorldModelConfig,
    agg: MultiScaleAggregator,
    n_days: float = 10.0,
    seed: int = 2026,
    window_stride: int = 12,
    pair_every: int = 60,
    max_pairs: int = 18,
    plant_type: str = "perturbed",
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """在失配目标塘口上采集目标域数据与评测反事实集。

    plant_type:
      - 'perturbed'  : PerturbedAquaculturePlant (parameter shift + algal crash + drift)
      - 'independent': IndependentAquaculturePlant (genuinely different functional forms)
    """
    rng = np.random.default_rng(seed)
    steps_per_day = int(round(24.0 / cfg.dt_hours))
    warmup_steps = steps_per_day * 2
    n_collect = int(round(n_days * steps_per_day))
    total_steps = warmup_steps + n_collect + cfg.h_raw + 10

    weather = generate_weather_trajectory(total_steps, dt_h=cfg.dt_hours, seed=seed + 50, storm_prob=0.18)
    if plant_type == "independent":
        sim = IndependentAquaculturePlant(
            topo=cfg.topology,
            dt_h=cfg.dt_hours,
            seed=seed,
            actuator_lag_alpha=0.65,
        )
        drop_p = 0.15
    else:
        # 目标塘口在接入热身阶段即已处于“倒藻后高有机负荷 + 增氧衰减 -30% + 生物量 +35%”的
        # 严重失配真实工况，使 3 天少样本校准集与后续留出测试集处于同一目标域分布
        crash_hour = 24.0
        sim = PerturbedAquaculturePlant(
            topo=cfg.topology,
            dt_h=cfg.dt_hours,
            seed=seed,
            kla_scale=0.70,
            biomass_scale=1.35,
            om_scale=1.40,
            tan_src_shift=0.12,
            algal_crash_hour=crash_hour,
            sensor_drift_max=-0.30,
            actuator_lag_alpha=0.65,
        )
        drop_p = 0.25
    start_doy = 210.0

    for s in range(warmup_steps):
        hod = sim.t_hours % 24.0
        a = _sample_exploration_action(sim, hod, rng, 0.50, 0.05, 0.5, 0.05, 0.65)
        sim.step(a, weather[s], start_day_of_year=start_doy, obs_dropout_prob=drop_p)

    wq_l, mask_l, bio_l, env_l, act_l, y_l, t_hist_l = [], [], [], [], [], [], []
    aer_lvl, exch_lvl, pump_lvl, drain_lvl, meal_sc = 0.50, 0.05, 0.5, 0.05, 0.65
    seg_left = 0
    pairs_raw: List[dict] = []

    for i in range(n_collect):
        w_idx = warmup_steps + i
        if seg_left <= 0:
            seg_left = int(rng.integers(18, 60))
            aer_lvl = float(rng.uniform(0.10, 0.95))
            exch_lvl = float(rng.choice([0.0, 0.0, 0.25, 0.6]))
            pump_lvl = float(rng.uniform(0.25, 0.9))
            drain_lvl = float(rng.choice([0.0, 0.3]))
            meal_sc = float(rng.uniform(0.25, 0.95))
        seg_left -= 1

        hod = sim.t_hours % 24.0
        a = _sample_exploration_action(sim, hod, rng, aer_lvl, exch_lvl, pump_lvl, drain_lvl, meal_sc)
        res = sim.step(a, weather[w_idx], start_day_of_year=start_doy, obs_dropout_prob=drop_p)
        wq_l.append(res["wq"])
        mask_l.append(res["wq_mask"])
        bio_l.append(res["bio"])
        env_l.append(res["env"])
        act_l.append(res["act"])
        y_l.append(res["core_true_norm"])
        t_hist_l.append(sim.t_hours)

        # 仅在后半段（评测期）生成目标域失配反事实分叉，用于测试动作因果泛化
        if (
            i >= max(cfg.l_hist_raw, int(n_collect * 0.45))
            and (i % pair_every == 0)
            and (len(pairs_raw) < max_pairs)
            and (w_idx + 1 + cfg.h_raw < total_steps)
        ):
            snap = sim.snapshot()
            fut_w_true = weather[w_idx + 1: w_idx + 1 + cfg.h_raw]
            fut_w_fc, fut_fstd = make_noisy_weather_forecast(fut_w_true, cfg.dt_hours, rng)
            fut_t_arr = sim.t_hours + np.arange(1, cfg.h_raw + 1) * cfg.dt_hours
            fenv_1 = encode_weather_to_env(fut_w_fc, fut_t_arr, start_doy, forecast_std=fut_fstd)
            fenv_raw = np.broadcast_to(fenv_1[:, None, :], (cfg.h_raw, cfg.n_nodes, 14)).copy()

            base_a = np.zeros((cfg.h_raw, cfg.n_nodes, 5), dtype=np.float32)
            for k in range(cfg.h_raw):
                khod = (sim.t_hours + (k + 1) * cfg.dt_hours) % 24.0
                base_a[k] = _sample_exploration_action(sim, khod, rng, 0.45, 0.05, 0.5, 0.05, 0.6)

            mode = len(pairs_raw) % 3
            a_p, a_m = base_a.copy(), base_a.copy()
            if mode == 0:
                a_p[:, :, 0] = np.clip(a_p[:, :, 0] + 0.40, 0.0, 1.0) * sim.is_aerated
                a_m[:, :, 0] = np.clip(a_m[:, :, 0] - 0.35, 0.0, 1.0) * sim.is_aerated
            elif mode == 1:
                a_p[:, :, 2] = np.clip(a_p[:, :, 2] + 0.55, 0.0, 1.0) * sim.is_intake
                a_m[:, :, 2] = 0.0
            else:
                a_p[:, :, 1] = np.clip(a_p[:, :, 1] * 1.6, 0.0, 1.0)
                a_m[:, :, 1] = 0.0

            yp_raw, bp_raw = _fork_rollout(sim, snap, a_p, fut_w_true, start_doy)
            ym_raw, _ = _fork_rollout(sim, snap, a_m, fut_w_true, start_doy)

            h_slice = slice(i + 1 - cfg.l_hist_raw, i + 1)
            pairs_raw.append({
                "hwq": agg.aggregate_history(torch.tensor(np.stack(wq_l[h_slice]))[None])[0],
                "hmk": agg.aggregate_history(torch.tensor(np.stack(mask_l[h_slice]))[None])[0],
                "hbio": agg.aggregate_history(torch.tensor(np.stack(bio_l[h_slice]))[None])[0],
                "henv": agg.aggregate_history(torch.tensor(np.stack(env_l[h_slice]))[None])[0],
                "hact": agg.aggregate_history(torch.tensor(np.stack(act_l[h_slice]))[None])[0],
                "fbio": agg.aggregate_future(torch.tensor(bp_raw)[None])[0],
                "fenv": agg.aggregate_future(torch.tensor(fenv_raw)[None])[0],
                "ap": agg.aggregate_future(torch.tensor(a_p)[None])[0],
                "am": agg.aggregate_future(torch.tensor(a_m)[None])[0],
                "yp": agg.aggregate_future(torch.tensor(yp_raw)[None])[0],
                "ym": agg.aggregate_future(torch.tensor(ym_raw)[None])[0],
            })

    wq_arr = np.stack(wq_l); mk_arr = np.stack(mask_l); bio_arr = np.stack(bio_l)
    env_arr = np.stack(env_l); act_arr = np.stack(act_l); y_arr = np.stack(y_l)

    win_keys = ["hwq", "hmk", "hbio", "henv", "hact", "fbio", "fenv", "fact", "y"]
    windows: Dict[str, List[torch.Tensor]] = {k: [] for k in win_keys}
    max_s = n_collect - cfg.l_hist_raw - cfg.h_raw
    for s in range(0, max_s, window_stride):
        hs = slice(s, s + cfg.l_hist_raw)
        fs = slice(s + cfg.l_hist_raw, s + cfg.l_hist_raw + cfg.h_raw)
        w_start = warmup_steps + s + cfg.l_hist_raw
        fut_w_true = weather[w_start: w_start + cfg.h_raw]
        fut_w_fc, fut_fstd = make_noisy_weather_forecast(fut_w_true, cfg.dt_hours, rng)
        t0 = t_hist_l[s + cfg.l_hist_raw - 1]
        fut_t_arr = t0 + np.arange(1, cfg.h_raw + 1) * cfg.dt_hours
        fenv_1 = encode_weather_to_env(fut_w_fc, fut_t_arr, start_doy, forecast_std=fut_fstd)
        fenv_raw = np.broadcast_to(fenv_1[:, None, :], (cfg.h_raw, cfg.n_nodes, 14)).copy()

        windows["hwq"].append(agg.aggregate_history(torch.tensor(wq_arr[hs])[None])[0])
        windows["hmk"].append(agg.aggregate_history(torch.tensor(mk_arr[hs])[None])[0])
        windows["hbio"].append(agg.aggregate_history(torch.tensor(bio_arr[hs])[None])[0])
        windows["henv"].append(agg.aggregate_history(torch.tensor(env_arr[hs])[None])[0])
        windows["hact"].append(agg.aggregate_history(torch.tensor(act_arr[hs])[None])[0])
        windows["fbio"].append(agg.aggregate_future(torch.tensor(bio_arr[fs])[None])[0])
        windows["fenv"].append(agg.aggregate_future(torch.tensor(fenv_raw)[None])[0])
        windows["fact"].append(agg.aggregate_future(torch.tensor(act_arr[fs])[None])[0])
        windows["y"].append(agg.aggregate_future(torch.tensor(y_arr[fs])[None])[0])

    data_tgt = {k: torch.stack(v, dim=0) for k, v in windows.items()}
    data_pairs = {k: torch.stack([p[k] for p in pairs_raw], dim=0) for k in pairs_raw[0].keys()}
    return data_tgt, data_pairs


def few_shot_passive_calibrate(
    model: torch.nn.Module,
    cal_data: Dict[str, torch.Tensor],
    agg: MultiScaleAggregator,
    device: torch.device,
    steps: int = 25,
    p2_steps: int = 12,
    lr: float = 4e-4,
    seed: int = 77,
) -> torch.nn.Module:
    """少样本纯被动在线校准（无任何反事实分叉，模拟真塘上线前 3 天被动数据微调）。

    策略：冻结主干时空 Transformer / 物理输运注意力（保护已学到的因果动作表征），
    仅微调轻量化输出头（Aqua-PEWM: heads.mean_net + log_tau -> heads.var_net；
    基线模型: 最终 head 层），同时对 Aqua-PEWM 叠加极轻权重 L2 锚定防灾难性遗忘。
    """
    m = copy.deepcopy(model).to(device).train()
    n_cal = len(cal_data["y"])
    gen = torch.Generator().manual_seed(seed)
    bs = min(8, n_cal)

    if isinstance(m, AquaPEWM):
        # 1. 冻结主干时空 Transformer 与物理输运偏置（保护拓扑先验与因果动力学结构），
        #    放开输入校准层 (wq_proj/act_proj) 与预测头均值支路/时间常数 τ，
        #    以同时吸收传感器漂移、-30% 增氧衰减与 +35% 生物量偏移
        for p in m.parameters():
            p.requires_grad_(False)
        adapt_params = []
        for mod in (m.encoder.wq_proj, m.encoder.act_proj):
            for p in mod.parameters():
                p.requires_grad_(True)
                adapt_params.append(p)
        for h in m.heads:
            for p in h.mean_net.parameters():
                p.requires_grad_(True)
                adapt_params.append(p)
            h.log_tau.requires_grad_(True)
            adapt_params.append(h.log_tau)
        if m.blackbox_nh3_head is not None:
            for p in m.blackbox_nh3_head.parameters():
                p.requires_grad_(True)
                adapt_params.append(p)

        # 保存预训练参数锚点（轻量 L2 锚定防少样本微调遗忘动作响应）
        init_anchor = [p.detach().clone() for p in adapt_params]
        opt = torch.optim.AdamW(adapt_params, lr=lr, weight_decay=1e-4)
        boot_W = torch.ones(m.cfg.n_pred_heads, n_cal)

        for _ in range(steps):
            idx = torch.randint(0, n_cal, (bs,), generator=gen)
            sp = torch.zeros(len(idx), dtype=torch.long, device=device)
            out = m(
                cal_data["hwq"][idx], cal_data["hmk"][idx], cal_data["hbio"][idx],
                cal_data["henv"][idx], cal_data["hact"][idx], cal_data["fbio"][idx],
                cal_data["fenv"][idx], cal_data["fact"][idx], species_id=sp,
            )
            _, loss = L.bootstrap_head_mse(out, cal_data["y"][idx], boot_W[:, idx])
            reg_anchor = sum(((p - p0) ** 2).mean() for p, p0 in zip(adapt_params, init_anchor))
            loss = loss + 0.05 * reg_anchor

            if not m.cfg.use_physics_layer:
                sal = (cal_data["hwq"][idx][:, -1:, :, 10] * 35.0).clamp(0.0, 45.0)
                _, tan_t, ph_t, tw_t = inverse_normalize_core_state(cal_data["y"][idx])
                nh3_t = compute_nh3_from_tan(tan_t, tw_t, ph_t, sal)
                loss = loss + F.mse_loss(torch.log1p(out["nh3_mean"] / 0.02), torch.log1p(nh3_t / 0.02))

            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(adapt_params, 1.0)
            opt.step()

        # 2. 阶段二：仅校准 var_net 适配目标塘口更大噪声与失配不确定性
        for p in m.parameters():
            p.requires_grad_(False)
        var_params = [p for h in m.heads for p in h.var_net.parameters()]
        for p in var_params:
            p.requires_grad_(True)
        opt2 = torch.optim.AdamW(var_params, lr=lr * 2.5, weight_decay=1e-5)
        for _ in range(p2_steps):
            idx = torch.randint(0, n_cal, (bs,), generator=gen)
            sp = torch.zeros(len(idx), dtype=torch.long, device=device)
            out = m(
                cal_data["hwq"][idx], cal_data["hmk"][idx], cal_data["hbio"][idx],
                cal_data["henv"][idx], cal_data["hact"][idx], cal_data["fbio"][idx],
                cal_data["fenv"][idx], cal_data["fact"][idx], species_id=sp,
                detach_var_input=True,
            )
            _, loss = L.bootstrap_head_nll(out, cal_data["y"][idx], boot_W[:, idx], detach_mean=True)
            opt2.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(var_params, 1.0)
            opt2.step()
    else:
        # 外部基线（如 GRU+CF / GRU+CF-Ens3）：公平冻结循环编码器，分阶段微调 mean_head 与 var_head
        for p in m.parameters():
            p.requires_grad_(False)
        mean_params = [p for n, p in m.named_parameters() if "mean_head" in n]
        var_params = [p for n, p in m.named_parameters() if "var_head" in n]
        for p in mean_params:
            p.requires_grad_(True)
        opt = torch.optim.AdamW(mean_params, lr=lr, weight_decay=1e-4)
        for _ in range(steps):
            idx = torch.randint(0, n_cal, (bs,), generator=gen)
            sp = torch.zeros(len(idx), dtype=torch.long, device=device)
            out = m(
                cal_data["hwq"][idx], cal_data["hmk"][idx], cal_data["hbio"][idx],
                cal_data["henv"][idx], cal_data["hact"][idx], cal_data["fbio"][idx],
                cal_data["fenv"][idx], cal_data["fact"][idx], species_id=sp,
            )
            wt = L._prepare_weights(cal_data["y"][idx])
            loss = (((out["mean"] - cal_data["y"][idx]) ** 2) * wt).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(mean_params, 1.0)
            opt.step()
        for p in mean_params:
            p.requires_grad_(False)
        for p in var_params:
            p.requires_grad_(True)
        opt2 = torch.optim.AdamW(var_params, lr=lr * 2.5, weight_decay=1e-5)
        for _ in range(p2_steps):
            idx = torch.randint(0, n_cal, (bs,), generator=gen)
            sp = torch.zeros(len(idx), dtype=torch.long, device=device)
            out = m(
                cal_data["hwq"][idx], cal_data["hmk"][idx], cal_data["hbio"][idx],
                cal_data["henv"][idx], cal_data["hact"][idx], cal_data["fbio"][idx],
                cal_data["fenv"][idx], cal_data["fact"][idx], species_id=sp,
                detach_var_input=True,
            )
            wt = L._prepare_weights(cal_data["y"][idx])
            v = out["aleatoric"].clamp_min(1e-8)
            loss = (0.5 * (v.log() + ((cal_data["y"][idx] - out["mean"].detach()) ** 2) / v) * wt).mean()
            opt2.zero_grad(); loss2 = loss; loss2.backward()
            torch.nn.utils.clip_grad_norm_(var_params, 1.0)
            opt2.step()

    for p in m.parameters():
        p.requires_grad_(True)
    return m.eval()


def export_sim2real_artifacts(results: dict, crash_trace: dict, out_dir: str) -> None:
    """导出 Sim-to-Real LaTeX 表格与图 5（零样本 vs 3 天少样本校准 + 倒藻突变轨迹）。"""
    os.makedirs(out_dir, exist_ok=True)

    # 1. LaTeX 表格
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Sim-to-Real robustness under severe plant-model mismatch ($-30\\%$ aeration, $+35\\%$ biomass, algal die-off crash, sensor drift/dropout) and 3-day passive few-shot online calibration.}",
        "\\label{tab:sim2real}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llccccccc}",
        "\\toprule",
        "Model & Regime & DO 0--6h & DO 72h & TAN 72h & $\\Delta$DO CF $R^2$ & Mono. (\\%) & $|\\Delta\\text{NH}_3|$ & Cov. (\\%) \\\\",
        "\\midrule",
    ]
    for m_name, stages in results.items():
        disp = m_name.replace("_", "\\_")
        for st_key, st_label in [
            ("nominal", "Nominal (Source)"),
            ("zero_shot", "Mismatch Zero-Shot"),
            ("few_shot", "Mismatch 3d Few-Shot"),
        ]:
            r = stages[st_key]
            lines.append(
                f"{disp} & {st_label} & {r['rmse_do_0_6h']:.3f} & {r['rmse_do_72h']:.3f} & "
                f"{r['rmse_tan_72h']:.4f} & {r['cf_do_r2']:+.3f} & {r['mono_avg_pct']:.1f} & "
                f"{r['chem_max_err']:.2e} & {r['cov_2sigma_pct']:.1f} \\\\"
            )
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.extend(["\\end{tabular}}", "\\end{table*}"])
    with open(os.path.join(out_dir, "table_sim2real.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    # 2. 图 5：左=零样本 vs 3天少样本校准 DO RMSE 柱状图；右=倒藻失配窗口轨迹对比
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.6), gridspec_kw={"width_ratios": [1.05, 1.25]})
    models = list(results.keys())
    x = np.arange(len(models))
    w = 0.25
    v_nom = [results[m]["nominal"]["rmse_do_72h"] for m in models]
    v_zs = [results[m]["zero_shot"]["rmse_do_72h"] for m in models]
    v_fs = [results[m]["few_shot"]["rmse_do_72h"] for m in models]

    b1 = ax1.bar(x - w, v_nom, w, label="Nominal Source", color="#457B9D")
    b2 = ax1.bar(x, v_zs, w, label="Mismatch Zero-Shot", color="#E84855")
    b3 = ax1.bar(x + w, v_fs, w, label="Mismatch + 3d Passive Cal.", color="#2A9D8F")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h),
                         ha="center", va="bottom", fontsize=7.5, xytext=(0, 2), textcoords="offset points")
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=12)
    ax1.set_ylabel("72 h Dissolved Oxygen RMSE (mg/L) ↓")
    ax1.set_ylim(0, max(v_nom + v_zs + v_fs) * 1.28)
    ax1.set_title("(a) Sim-to-Real Transfer & 3-Day Few-Shot Adaptation")
    ax1.grid(axis="y", ls="--", alpha=0.35)
    ax1.legend(fontsize=8, loc="upper right")

    t = np.asarray(crash_trace["t_h"])
    ax2.plot(t, crash_trace["do_true"], "k-", lw=2.1, label="Mismatched Plant (Algal Crash)")
    ax2.plot(t, crash_trace["do_zs_mean"], color="#E84855", ls=":", lw=1.7, label="Aqua-PEWM Zero-Shot")
    mu_fs = np.asarray(crash_trace["do_fs_mean"])
    sd_fs = np.asarray(crash_trace["do_fs_std"])
    ax2.plot(t, mu_fs, color="#1B4332", ls="--", lw=2.0, label="Aqua-PEWM 3d Calibrated")
    ax2.fill_between(t, np.maximum(0.0, mu_fs - 2 * sd_fs), mu_fs + 2 * sd_fs,
                     color="#2A9D8F", alpha=0.20, label="Calibrated ±2σ")
    if "do_gru_fs" in crash_trace:
        ax2.plot(t, crash_trace["do_gru_fs"], color="#457B9D", ls="-.", lw=1.4, label="GRU+CF 3d Calibrated")
    ax2.set_xlabel("Forecast Horizon (hours)")
    ax2.set_ylabel("Dissolved Oxygen (mg/L)")
    ax2.set_title("(b) 72 h Forecast Under Algal Die-Off & -30% Aeration Drift")
    ax2.grid(True, ls="--", alpha=0.3)
    ax2.legend(fontsize=7.8)

    fig.suptitle("Plant-Model Mismatch Robustness & Few-Shot Online Calibration (Sim-to-Real)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig5_sim2real_transfer.png"), dpi=220)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Plant-Model Mismatch & Few-Shot Calibration Benchmark")
    ap.add_argument("--topology", type=str, default="single_pond_3layer",
                    choices=["single_pond_3layer", "ras_4unit", "multi_pond_4x2"])
    ap.add_argument("--horizon-profile", type=str, default="compact", choices=["full", "compact"])
    ap.add_argument("--models", type=str, default="GRU+CF,A3_wo_PhysicsLayer,Aqua-PEWM")
    ap.add_argument("--src-days", type=float, default=14.0)
    ap.add_argument("--tgt-days", type=float, default=10.0)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--p2-steps", type=int, default=25)
    ap.add_argument("--cal-steps", type=int, default=25)
    ap.add_argument("--bs", type=int, default=12)
    ap.add_argument("--bp", type=int, default=6)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--out-dir", type=str, default="")
    args = ap.parse_args()

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    out_dir = args.out_dir or os.path.join("results", f"sim2real_{args.topology}")
    os.makedirs(out_dir, exist_ok=True)
    cfg = AquaWorldModelConfig(topology=_make_topology(args.topology), horizon_profile=args.horizon_profile)
    agg = MultiScaleAggregator(cfg)
    model_names = [m.strip() for m in args.models.split(",") if m.strip()]

    t0 = time.time()
    print(f"=== Sim-to-Real 结构失配与少样本在线校准基准 ({args.topology}, {device}) ===")
    print(f"[1/4] 采集标称源域数据 ({args.src_days:.1f} 天) ...")
    src_main, src_pairs, phys = collect_simulation_dataset(cfg, agg, n_days=args.src_days, seed=args.seed)
    n_s_te = max(12, int(0.2 * len(src_main["y"])))
    src_tr = {k: v[:-n_s_te].to(device) for k, v in src_main.items()}
    src_te = {k: v[-n_s_te:].to(device) for k, v in src_main.items()}
    n_sp_te = max(6, int(0.25 * len(src_pairs["yp"])))
    sp_tr = {k: v[:-n_sp_te].to(device) for k, v in src_pairs.items()}
    sp_te = {k: v[-n_sp_te:].to(device) for k, v in src_pairs.items()}

    print(f"[2/4] 采集结构失配目标域数据 ({args.tgt_days:.1f} 天: -30%增氧/+35%生物量/倒藻/探头漂移) ...")
    tgt_main, tgt_pairs = collect_mismatched_target_dataset(cfg, agg, n_days=args.tgt_days, seed=args.seed + 500)
    # 前 3 天（约前 35% 窗口）作为纯被动少样本校准集，后半段（含倒藻期）严格留出评测
    n_cal = max(12, int(0.35 * len(tgt_main["y"])))
    tgt_cal = {k: v[:n_cal].to(device) for k, v in tgt_main.items()}
    tgt_te = {k: v[n_cal:].to(device) for k, v in tgt_main.items()}
    tgt_pr_te = {k: v.to(device) for k, v in tgt_pairs.items()}
    print(f"    目标域: 3d校准窗口={len(tgt_cal['y'])}, 留出失配测试窗口={len(tgt_te['y'])}, 失配反事实测试={len(tgt_pr_te['yp'])}")

    print(f"[3/4] 源域预训练 -> 失配零样本评测 -> 3 天纯被动少样本校准 ...")
    results: Dict[str, dict] = {}
    crash_trace: dict = {"t_h": agg.fut_end_t_h.cpu().numpy().tolist()}
    k_show = len(tgt_te["y"]) - 1  # 选取倒藻发生后的末段高难度测试窗口作图

    for m_name in model_names:
        model, train_opt = build_model_spec(m_name, cfg, seed=args.seed)
        train_single_model(
            m_name, model, train_opt, src_tr, sp_tr, phys, agg,
            steps=args.steps, p2_steps=args.p2_steps, bs=args.bs, bp=args.bp,
            lr=args.lr, seed=args.seed, device=device,
        )
        m_nom = evaluate_model_comprehensive(model, src_te, sp_te, agg, device)
        m_zs = evaluate_model_comprehensive(model, tgt_te, tgt_pr_te, agg, device)

        # 少样本纯被动微调
        cal_model = few_shot_passive_calibrate(
            model, tgt_cal, agg, device, steps=args.cal_steps, p2_steps=12, lr=args.lr * 0.5, seed=args.seed
        )
        m_fs = evaluate_model_comprehensive(cal_model, tgt_te, tgt_pr_te, agg, device)

        results[m_name] = {"nominal": m_nom, "zero_shot": m_zs, "few_shot": m_fs}
        print(
            f"  [{m_name:18s}] 72h DO RMSE: Nom {m_nom['rmse_do_72h']:.3f} -> ZS {m_zs['rmse_do_72h']:.3f} -> 3dCal {m_fs['rmse_do_72h']:.3f} "
            f"| CF ΔDO R²: ZS {m_zs['cf_do_r2']:+.2f} -> 3dCal {m_fs['cf_do_r2']:+.2f} "
            f"| |ΔNH3|={m_fs['chem_max_err']:.1e}",
            flush=True,
        )

        # 记录倒藻测试窗口轨迹
        with torch.no_grad():
            sp1 = torch.zeros(1, dtype=torch.long, device=device)
            inp1 = (
                tgt_te["hwq"][k_show:k_show + 1], tgt_te["hmk"][k_show:k_show + 1],
                tgt_te["hbio"][k_show:k_show + 1], tgt_te["henv"][k_show:k_show + 1],
                tgt_te["hact"][k_show:k_show + 1], tgt_te["fbio"][k_show:k_show + 1],
                tgt_te["fenv"][k_show:k_show + 1], tgt_te["fact"][k_show:k_show + 1],
            )
            if m_name == "Aqua-PEWM":
                do_t, _, _, _ = inverse_normalize_core_state(tgt_te["y"][k_show:k_show + 1])
                oz = model.eval()(*inp1, species_id=sp1)
                of = cal_model.eval()(*inp1, species_id=sp1)
                crash_trace["do_true"] = do_t[0, :, 0].cpu().numpy().tolist()
                crash_trace["do_zs_mean"] = oz["do_mean"][0, :, 0].cpu().numpy().tolist()
                crash_trace["do_fs_mean"] = of["do_mean"][0, :, 0].cpu().numpy().tolist()
                crash_trace["do_fs_std"] = of["do_std"][0, :, 0].cpu().numpy().tolist()
            elif m_name == "GRU+CF":
                of = cal_model.eval()(*inp1, species_id=sp1)
                crash_trace["do_gru_fs"] = of["do_mean"][0, :, 0].cpu().numpy().tolist()

    print(f"[4/4] 导出 Sim-to-Real JSON、LaTeX 表格与图 5 -> {out_dir}")
    with open(os.path.join(out_dir, "sim2real_results.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": vars(args), "results": results, "crash_trace": crash_trace}, f, ensure_ascii=False, indent=2)
    export_sim2real_artifacts(results, crash_trace, out_dir)
    print(f"完成！总耗时 {time.time() - t0:.1f}s。")


if __name__ == "__main__":
    main()

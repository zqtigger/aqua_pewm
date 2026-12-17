# -*- coding: utf-8 -*-
"""Aqua-PEWM 训练与 Gate 0–2 物理门禁验收脚本。

核心两阶段防坍塌与反事实训练范式：
1. 在水体机理数字孪生中生成多工况、带持续动作激励的轨迹数据；
2. 未来天气采用无泄漏的时变误差天气预报生成器（绝不输入干净未来真值天气）；
3. 同一历史快照冻结随机扰动（Common Random Numbers），生成增氧/投喂/换水多类型反事实动作分叉对；
4. 两阶段训练：前 60% 步固定 Poisson(1) Bootstrap 三头 MSE 锁定均值与动作增益 ->
   后 40% 步 sigma_only_phase2 高斯 NLL 精准校准不确定性，防止 1/σ² 梯度冲毁均值；
5. 训练后自动执行 Gate 0（动作响应与化学平衡自洽性）、Gate 1（72h 分段精度与 ±2σ 覆盖率）、
   Gate 2（条件单调性方向一致率）。
"""
from __future__ import annotations

import argparse
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

from aqua_pewm import (
    AquaPEWM,
    AquaWorldModelConfig,
    AquacultureDigitalTwin,
    MultiScaleAggregator,
    TopologyConfig,
    compute_nh3_from_tan,
    encode_weather_to_env,
    generate_weather_trajectory,
    make_noisy_weather_forecast,
)
from aqua_pewm import losses as L


def _make_topology(name: str) -> TopologyConfig:
    if name == "single_pond_3layer":
        return TopologyConfig.single_pond_3layer()
    if name == "ras_4unit":
        return TopologyConfig.ras_4unit()
    if name == "multi_pond_4x2":
        return TopologyConfig.multi_pond_4x2()
    raise ValueError(f"Unknown topology: {name}")


def _sample_exploration_action(
    sim: AquacultureDigitalTwin,
    hour_of_day: float,
    rng: np.random.Generator,
    aer_level: float,
    exch_level: float,
    pump_level: float,
    drain_level: float,
    meal_scale: float,
) -> np.ndarray:
    """生成贴近真实养殖工况又覆盖充分激励的 5 维动作向量 (N, 5)。"""
    N = sim.N
    act = np.zeros((N, 5), dtype=np.float32)
    # 餐次脉冲投喂（07:00 / 12:00 / 17:30，每餐 30 min）
    in_meal = any(abs(hour_of_day - mh) <= 0.25 for mh in (7.0, 12.0, 17.5))
    u_feed = meal_scale if in_meal else 0.0

    act[:, 0] = np.clip(aer_level + rng.normal(0, 0.03), 0.0, 1.0) * sim.is_aerated
    act[:, 1] = np.clip(u_feed, 0.0, 1.0) * sim.is_culture
    act[:, 2] = np.clip(exch_level, 0.0, 1.0) * sim.is_intake
    act[:, 3] = np.clip(pump_level, 0.0, 1.0)
    act[:, 4] = np.clip(drain_level, 0.0, 1.0) * sim.is_sediment
    return act


def _fork_rollout(
    sim: AquacultureDigitalTwin,
    snap: dict,
    act_seq: np.ndarray,
    weather_seq: np.ndarray,
    start_day_of_year: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """从快照出发、冻结过程与测量噪声执行 h_raw 步动作序列，返回 (core_true_norm, bio_seq)。"""
    sim.restore(snap)
    old_frozen = sim.noise_frozen
    sim.noise_frozen = True
    ys, bios = [], []
    for k in range(len(act_seq)):
        res = sim.step(act_seq[k], weather_seq[k], start_day_of_year=start_day_of_year)
        ys.append(res["core_true_norm"])
        bios.append(res["bio"])
    sim.restore(snap)
    sim.noise_frozen = old_frozen
    return np.stack(ys, axis=0), np.stack(bios, axis=0)


def collect_simulation_dataset(
    cfg: AquaWorldModelConfig,
    agg: MultiScaleAggregator,
    n_days: float = 28.0,
    seed: int = 1,
    window_stride: int = 12,
    pair_every: int = 48,
    max_pairs: int = 120,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict]:
    """采集机理数字孪生训练数据与反事实分叉配对集。"""
    rng = np.random.default_rng(seed)
    steps_per_day = int(round(24.0 / cfg.dt_hours))
    warmup_steps = steps_per_day * 2
    total_steps = warmup_steps + int(round(n_days * steps_per_day)) + cfg.h_raw + 10

    weather = generate_weather_trajectory(total_steps, dt_h=cfg.dt_hours, seed=seed + 100)
    sim = AquacultureDigitalTwin(topo=cfg.topology, dt_h=cfg.dt_hours, seed=seed)
    start_doy = 180.0

    # 1. 热身 2 天消除初始瞬态
    for s in range(warmup_steps):
        hod = sim.t_hours % 24.0
        a = _sample_exploration_action(sim, hod, rng, 0.45, 0.04, 0.5, 0.05, 0.65)
        sim.step(a, weather[s], start_day_of_year=start_doy)

    # 2. 主采集轨迹（阶跃保持 + 多设备组合激励）
    n_collect = int(round(n_days * steps_per_day))
    wq_l, mask_l, bio_l, env_l, act_l, y_l, proc_l = [], [], [], [], [], [], []
    t_hist_l = []

    aer_lvl, exch_lvl, pump_lvl, drain_lvl, meal_sc = 0.45, 0.05, 0.5, 0.05, 0.65
    seg_left = 0
    pairs_raw: List[dict] = []

    for i in range(n_collect):
        w_idx = warmup_steps + i
        if seg_left <= 0:
            seg_left = int(rng.integers(18, 72))                  # 3h ~ 12h 持续电平段
            aer_lvl = float(rng.uniform(0.05, 0.95))
            exch_lvl = float(rng.choice([0.0, 0.0, 0.25, 0.6, 0.9]))
            pump_lvl = float(rng.uniform(0.2, 0.95))
            drain_lvl = float(rng.choice([0.0, 0.0, 0.3, 0.7]))
            meal_sc = float(rng.uniform(0.2, 1.0))
        seg_left -= 1

        hod = sim.t_hours % 24.0
        a = _sample_exploration_action(sim, hod, rng, aer_lvl, exch_lvl, pump_lvl, drain_lvl, meal_sc)
        res = sim.step(a, weather[w_idx], start_day_of_year=start_doy, obs_dropout_prob=0.1)

        wq_l.append(res["wq"])
        mask_l.append(res["wq_mask"])
        bio_l.append(res["bio"])
        env_l.append(res["env"])
        act_l.append(res["act"])
        y_l.append(res["core_true_norm"])
        proc_l.append(res["proc_rates_true"])
        t_hist_l.append(sim.t_hours)

        # 3. 构造反事实动作分叉对（每 pair_every 步分叉一次，覆盖增氧/换水/投喂三类干预）
        if (
            i >= cfg.l_hist_raw
            and (i % pair_every == 0)
            and (len(pairs_raw) < max_pairs)
            and (w_idx + 1 + cfg.h_raw < total_steps)
        ):
            snap = sim.snapshot()
            fut_w_true = weather[w_idx + 1: w_idx + 1 + cfg.h_raw]
            fut_w_fc, fut_fstd = make_noisy_weather_forecast(fut_w_true, cfg.dt_hours, rng)
            fut_t_arr = sim.t_hours + np.arange(1, cfg.h_raw + 1) * cfg.dt_hours
            fut_env_1 = encode_weather_to_env(fut_w_fc, fut_t_arr, start_doy, forecast_std=fut_fstd)
            fut_env_raw = np.broadcast_to(fut_env_1[:, None, :], (cfg.h_raw, cfg.n_nodes, 14)).copy()

            # 基准未来动作序列
            base_a = np.zeros((cfg.h_raw, cfg.n_nodes, 5), dtype=np.float32)
            for k in range(cfg.h_raw):
                khod = (sim.t_hours + (k + 1) * cfg.dt_hours) % 24.0
                base_a[k] = _sample_exploration_action(sim, khod, rng, 0.45, 0.05, 0.5, 0.05, 0.6)

            # 轮换三类反事实干预：0=增氧差，1=换水差，2=投喂差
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
                "fenv": agg.aggregate_future(torch.tensor(fut_env_raw)[None])[0],
                "ap": agg.aggregate_future(torch.tensor(a_p)[None])[0],
                "am": agg.aggregate_future(torch.tensor(a_m)[None])[0],
                "yp": agg.aggregate_future(torch.tensor(yp_raw)[None])[0],
                "ym": agg.aggregate_future(torch.tensor(ym_raw)[None])[0],
            })

    # 4. 滑窗构建主监督样本（未来天气全部通过 make_noisy_weather_forecast 注入预报误差）
    wq_arr = np.stack(wq_l, axis=0)
    mk_arr = np.stack(mask_l, axis=0)
    bio_arr = np.stack(bio_l, axis=0)
    env_arr = np.stack(env_l, axis=0)
    act_arr = np.stack(act_l, axis=0)
    y_arr = np.stack(y_l, axis=0)
    proc_arr = np.stack(proc_l, axis=0)

    win_keys = ["hwq", "hmk", "hbio", "henv", "hact", "fbio", "fenv", "fact", "y", "proc"]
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
        windows["proc"].append(agg.aggregate_future(torch.tensor(proc_arr[fs])[None])[0])

    data_main = {k: torch.stack(v, dim=0) for k, v in windows.items()}
    data_pairs = {k: torch.stack([p[k] for p in pairs_raw], dim=0) for k in pairs_raw[0].keys()}
    return data_main, data_pairs, sim.physics_params()


@torch.no_grad()
def run_gates_evaluation(
    model: AquaPEWM,
    val_data: Dict[str, torch.Tensor],
    agg: MultiScaleAggregator,
    device: torch.device,
) -> Dict[str, float]:
    """执行 Gate 0–Gate 2 工程验收指标计算。"""
    model.eval()
    hwq = val_data["hwq"].to(device)
    hmk = val_data["hmk"].to(device)
    hbio = val_data["hbio"].to(device)
    henv = val_data["henv"].to(device)
    hact = val_data["hact"].to(device)
    fbio = val_data["fbio"].to(device)
    fenv = val_data["fenv"].to(device)
    fact = val_data["fact"].to(device)
    y_true = val_data["y"].to(device)
    sp = torch.zeros(hwq.shape[0], dtype=torch.long, device=device)

    out = model(hwq, hmk, hbio, henv, hact, fbio, fenv, fact, species_id=sp)

    # Gate 0: 化学平衡自洽性检验（硬物理层最大绝对误差应严格为 0）
    sal = (hwq[:, -1:, :, 10] * 35.0).clamp(0.0, 45.0)
    nh3_check = compute_nh3_from_tan(out["tan_mean"], out["tw_mean"], out["ph_mean"], sal)
    # 注意：三头均值 NH3 与均值状态算出的 NH3 存在极小 Jensen 差，逐头检查应严格为 0
    head_do, head_tan, head_ph, head_tw = (
        torch.zeros_like(out["head_nh3"]),
        None, None, None,
    )
    from aqua_pewm.physics_eq import denormalize_core_state, inverse_normalize_core_state
    _, head_tan, head_ph, head_tw = denormalize_core_state(out["head_means"], enforce_bounds=model.cfg.use_physics_layer)
    head_nh3_exact = compute_nh3_from_tan(head_tan, head_tw, head_ph, sal.unsqueeze(0))
    chem_err = float((out["head_nh3"] - head_nh3_exact).abs().max().item())

    # Gate 1: 分段 0-6h / 6-24h / 24-72h DO RMSE（mg/L）与 ±2σ 覆盖率
    t_h = agg.fut_end_t_h.to(device)
    do_true, tan_true, ph_true, tw_true = inverse_normalize_core_state(y_true)
    m_6 = t_h <= 6.0
    m_24 = (t_h > 6.0) & (t_h <= 24.0)
    m_72 = t_h > 24.0

    rmse_do_6 = float(((out["do_mean"][:, m_6] - do_true[:, m_6]) ** 2).mean().sqrt().item())
    rmse_do_24 = float(((out["do_mean"][:, m_24] - do_true[:, m_24]) ** 2).mean().sqrt().item())
    rmse_do_72 = float(((out["do_mean"][:, m_72] - do_true[:, m_72]) ** 2).mean().sqrt().item())
    rmse_tan = float(((out["tan_mean"] - tan_true) ** 2).mean().sqrt().item())
    cov_2sig = float(((out["mean"] - y_true).abs() < 2.0 * out["sigma2"].sqrt()).float().mean().item())

    # Gate 2: 条件单调性方向一致率（未过饱和增氧 -> DO 升高；高 TAN 换水 -> TAN 降低）
    a_aer_p = fact.clone(); a_aer_p[..., 0] = (a_aer_p[..., 0] + 0.3).clamp(0.0, 1.0)
    out_ap = model(hwq, hmk, hbio, henv, hact, fbio, fenv, a_aer_p, species_id=sp)
    unsat = (out["do_sat"] - out["do_mean"]) > 0.5
    if unsat.any():
        mono_aer = float(((out_ap["do_mean"] - out["do_mean"])[unsat] >= -1e-4).float().mean().item())
    else:
        mono_aer = 1.0

    a_ex_p = fact.clone(); a_ex_p[..., 2] = (a_ex_p[..., 2] + 0.3).clamp(0.0, 1.0)
    out_ep = model(hwq, hmk, hbio, henv, hact, fbio, fenv, a_ex_p, species_id=sp)
    high_tan = out["tan_mean"] > 0.1
    if high_tan.any():
        mono_exch = float(((out_ep["tan_mean"] - out["tan_mean"])[high_tan] <= 1e-4).float().mean().item())
    else:
        mono_exch = 1.0

    # OOD 动作分布偏移检查
    a_ood = torch.ones_like(fact)
    sig_in = float(out["epistemic"].mean().item())
    sig_ood = float(model(hwq, hmk, hbio, henv, hact, fbio, fenv, a_ood, species_id=sp)["epistemic"].mean().item())

    return {
        "chem_max_err": chem_err,
        "rmse_do_0_6h": rmse_do_6,
        "rmse_do_6_24h": rmse_do_24,
        "rmse_do_24_72h": rmse_do_72,
        "rmse_tan_72h": rmse_tan,
        "cov_2sigma": cov_2sig,
        "mono_aer_rate": mono_aer,
        "mono_exch_rate": mono_exch,
        "epi_in": sig_in,
        "epi_ood": sig_ood,
    }


def main():
    ap = argparse.ArgumentParser(description="Train Aqua-PEWM on Mechanistic Aquaculture Digital Twin")
    ap.add_argument("--topology", type=str, default="single_pond_3layer",
                    choices=["single_pond_3layer", "ras_4unit", "multi_pond_4x2"])
    ap.add_argument("--horizon-profile", type=str, default="full", choices=["full", "compact"])
    ap.add_argument("--days", type=float, default=24.0, help="仿真采集天数")
    ap.add_argument("--steps", type=int, default=200, help="训练总步数")
    ap.add_argument("--bs", type=int, default=16, help="主监督批大小")
    ap.add_argument("--bp", type=int, default=8, help="反事实配对批大小")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--w-resp", type=float, default=1.5)
    ap.add_argument("--w-anchor", type=float, default=0.5)
    ap.add_argument("--w-phys", type=float, default=0.02)
    ap.add_argument("--w-mono", type=float, default=0.2)
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--ckpt", type=str, default="checkpoints/aqua_pewm_pretrained.pt")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )

    cfg = AquaWorldModelConfig(
        topology=_make_topology(args.topology),
        horizon_profile=args.horizon_profile,
    )
    agg = MultiScaleAggregator(cfg)

    t0 = time.time()
    print(f"[1/4] 采集水体数字孪生数据（拓扑={cfg.topology.name}, N={cfg.n_nodes}, {args.days:.1f}天）...")
    data_main, data_pairs, phys = collect_simulation_dataset(
        cfg, agg, n_days=args.days, seed=args.seed
    )
    n_total = data_main["y"].shape[0]
    n_val = max(12, int(0.15 * n_total))
    tr = {k: v[:-n_val].to(device) for k, v in data_main.items()}
    va = {k: v[-n_val:].to(device) for k, v in data_main.items()}
    pr = {k: v.to(device) for k, v in data_pairs.items()}
    print(f"    训练窗口 {len(tr['y'])} | 验证窗口 {len(va['y'])} | 反事实配对 {len(pr['yp'])} "
          f"| 耗时 {time.time() - t0:.1f}s")

    print("[2/4] 初始化 Aqua-PEWM ...")
    model = AquaPEWM(cfg).to(device)
    print(f"    参数量 {model.param_count()/1e4:.1f} 万 | FP32 体积 {model.size_mb():.2f} MB "
          f"| Token 数 {cfg.l_eff * cfg.n_nodes} (Lh={cfg.l_hist}, Lf={cfg.l_fut}, N={cfg.n_nodes}) | 设备 {device}")

    print("[3/4] 两阶段防坍塌训练（前 60% MSE 锁定均值与动作增益 -> 后 40% sigma_only NLL 校准方差）...")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    phase1 = int(args.steps * 0.6)
    gen = torch.Generator().manual_seed(args.seed + 7)
    boot_W = torch.poisson(torch.ones(cfg.n_pred_heads, len(tr["y"])))
    fut_dt_h = agg.future_dt_h(device)
    fut_end_t_h = agg.future_end_times_h(device)

    model.train()
    t_tr = time.time()
    for step in range(args.steps):
        if step == phase1:
            # 阶段二开始：冻结除各头 var_net 外的全部参数，严格锁定阶段一均值动态与动作增益
            for p in model.parameters():
                p.requires_grad_(False)
            for h in model.heads:
                for p in h.var_net.parameters():
                    p.requires_grad_(True)
            opt = torch.optim.AdamW(
                [p for h in model.heads for p in h.var_net.parameters()],
                lr=args.lr * 3.0, weight_decay=1e-5,
            )

        idx = torch.randint(0, len(tr["y"]), (min(args.bs, len(tr["y"])),), generator=gen)
        sp_b = torch.zeros(len(idx), dtype=torch.long, device=device)
        out = model(
            tr["hwq"][idx], tr["hmk"][idx], tr["hbio"][idx], tr["henv"][idx], tr["hact"][idx],
            tr["fbio"][idx], tr["fenv"][idx], tr["fact"][idx], species_id=sp_b,
            detach_var_input=(step >= phase1),
        )

        if step < phase1:
            _, l_sup = L.bootstrap_head_mse(out, tr["y"][idx], boot_W[:, idx])
            pi = torch.randint(0, len(pr["yp"]), (min(args.bp, len(pr["yp"])),), generator=gen)
            sp_p = torch.zeros(len(pi), dtype=torch.long, device=device)
            out_p = model(
                pr["hwq"][pi], pr["hmk"][pi], pr["hbio"][pi], pr["henv"][pi], pr["hact"][pi],
                pr["fbio"][pi], pr["fenv"][pi], pr["ap"][pi], species_id=sp_p,
            )
            out_m = model(
                pr["hwq"][pi], pr["hmk"][pi], pr["hbio"][pi], pr["henv"][pi], pr["hact"][pi],
                pr["fbio"][pi], pr["fenv"][pi], pr["am"][pi], species_id=sp_p,
            )
            l_resp, l_anc = L.counterfactual_action_loss(
                out_p, out_m, pr["yp"][pi], pr["ym"][pi], w_anchor=args.w_anchor
            )
            warm = min(1.0, (step + 1) / max(1.0, 0.35 * phase1))
            l_phys = L.aquatic_mass_balance_residual(
                out, tr["hwq"][idx], tr["fenv"][idx], tr["fact"][idx], fut_dt_h, phys,
                true_proc_rates=tr["proc"][idx],
            )
            l_div = L.diversity_loss(out, var_cap=cfg.div_var_cap)
            loss = l_sup + args.w_resp * l_resp + l_anc + (args.w_phys * warm) * l_phys + cfg.lambda_div * l_div
            if args.w_mono > 0 and step % 10 == 0:
                l_mono = L.conditional_monotonicity_loss(
                    model, tr["hwq"][idx[:4]], tr["hmk"][idx[:4]], tr["hbio"][idx[:4]],
                    tr["henv"][idx[:4]], tr["hact"][idx[:4]], tr["fbio"][idx[:4]],
                    tr["fenv"][idx[:4]], tr["fact"][idx[:4]], sp_b[:4], fut_end_t_h,
                )
                loss = loss + args.w_mono * l_mono
            else:
                l_mono = torch.zeros((), device=device)
        else:
            # 阶段二：sigma_only_phase2=True，仅校准累积随机方差，冻结均值避免电平漂移
            _, l_sup = L.bootstrap_head_nll(out, tr["y"][idx], boot_W[:, idx], detach_mean=True)
            l_resp = l_anc = l_phys = l_mono = torch.zeros((), device=device)
            loss = l_sup

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0
        )
        opt.step()

        if step % max(1, args.steps // 10) == 0 or step == args.steps - 1:
            phase_tag = "P1-MSE" if step < phase1 else "P2-NLL"
            print(
                f"    step {step:4d}/{args.steps} [{phase_tag}] | loss {float(loss.detach()):.4f} "
                f"| sup {float(l_sup.detach()):.4f} resp {float(l_resp.detach()):.4f} phys {float(l_phys.detach()):.4f} "
                f"| epi {float(out['epistemic'].detach().mean()):.5f} | {(time.time()-t_tr)/(step+1):.2f}s/step",
                flush=True,
            )

    os.makedirs(os.path.dirname(args.ckpt) or ".", exist_ok=True)
    torch.save({"model": model.state_dict(), "cfg": cfg}, args.ckpt)
    print(f"    模型已保存: {args.ckpt} | 训练总耗时 {time.time() - t_tr:.1f}s")

    print("[4/4] 执行 Gate 0–2 门禁验收 ...")
    metrics = run_gates_evaluation(model, va, agg, device)
    print(f"    Gate 0 化学平衡误差 max|ΔNH3| : {metrics['chem_max_err']:.2e} mg-N/L (硬物理层期望 0)")
    print(f"    Gate 1 DO RMSE (0-6h / 6-24h / 24-72h): "
          f"{metrics['rmse_do_0_6h']:.3f} / {metrics['rmse_do_6_24h']:.3f} / {metrics['rmse_do_24_72h']:.3f} mg/L")
    print(f"    Gate 1 TAN RMSE (72h)         : {metrics['rmse_tan_72h']:.4f} mg-N/L | ±2σ 覆盖率 {metrics['cov_2sigma']*100:.1f}%")
    print(f"    Gate 2 条件单调一致率 (增氧/换水): {metrics['mono_aer_rate']*100:.1f}% / {metrics['mono_exch_rate']*100:.1f}%")
    print(f"    OOD 认知方差 (分布内 -> 越界) : {metrics['epi_in']:.5f} -> {metrics['epi_ood']:.5f}")
    print(f"    学习后时间常数 τ (h) [DO,TAN,pH,Tw]: {model.learned_taus_hours()}")


if __name__ == "__main__":
    main()

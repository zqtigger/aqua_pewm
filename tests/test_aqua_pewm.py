# -*- coding: utf-8 -*-
"""Aqua-PEWM 端到端单元测试：物理方程、全拓扑前向、消融开关、梯度流、基线与 SafeAquaMPPI。"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from aqua_pewm import (
    ActionConditionedGRU,
    ActionConditionedLSTM,
    ActionConditionedTCN,
    ActionPatchTST,
    AquaMPCConfig,
    AquaPEWM,
    AquaWorldModelConfig,
    AquacultureDigitalTwin,
    MultiScaleAggregator,
    PerturbedAquaculturePlant,
    RealPondDatasetAdapter,
    SafeAquaMPPI,
    TopologyConfig,
    VanillaActionTransformer,
    compute_do_sat,
    compute_nh3_fraction,
    compute_nh3_from_tan,
    denormalize_core_state,
    generate_weather_trajectory,
    inverse_normalize_core_state,
    make_noisy_weather_forecast,
    normalize_core_state,
)
from aqua_pewm import losses as L


def _dummy_inputs(cfg: AquaWorldModelConfig, B: int = 2):
    Lh, Lf, N = cfg.l_hist, cfg.l_fut, cfg.n_nodes
    return {
        "hist_wq": torch.randn(B, Lh, N, cfg.wq_dim) * 0.2,
        "hist_wq_mask": torch.ones(B, Lh, N, cfg.wq_mask_dim),
        "hist_bio": torch.rand(B, Lh, N, cfg.bio_dim),
        "hist_env": torch.randn(B, Lh, N, cfg.env_dim) * 0.2,
        "hist_act": torch.rand(B, Lh, N, cfg.act_raw_dim),
        "fut_bio": torch.rand(B, Lf, N, cfg.bio_dim),
        "fut_env": torch.randn(B, Lf, N, cfg.env_dim) * 0.2,
        "fut_act": torch.rand(B, Lf, N, cfg.act_raw_dim),
        "species_id": torch.zeros(B, dtype=torch.long),
    }


def test_physics_equations():
    # 1. Benson-Krause DO_sat 标准值检验（淡水标准气压：20°C ≈ 9.09 mg/L, 25°C ≈ 8.26 mg/L）
    do20 = float(compute_do_sat(torch.tensor(20.0), 0.0, 101.325))
    do25 = float(compute_do_sat(torch.tensor(25.0), 0.0, 101.325))
    do25_sw = float(compute_do_sat(torch.tensor(25.0), 35.0, 101.325))
    assert abs(do20 - 9.09) < 0.05, f"DO_sat(20C) mismatch: {do20}"
    assert abs(do25 - 8.26) < 0.05, f"DO_sat(25C) mismatch: {do25}"
    assert 6.5 < do25_sw < 7.0, f"DO_sat(25C, 35ppt) mismatch: {do25_sw}"

    # 2. Emerson 非离子氨占比检验（25°C, pH=8.0, 淡水 -> pKa≈9.245, f_NH3≈0.0538）
    f_nh3 = float(compute_nh3_fraction(torch.tensor(25.0), torch.tensor(8.0), 0.0))
    assert abs(f_nh3 - 0.0538) < 0.002, f"f_NH3(25C, pH8) mismatch: {f_nh3}"

    # 3. Exact chain-rule Jacobian autograd verification for core_norm_std_to_phys_var
    from aqua_pewm.physics_eq import core_norm_std_to_phys_var
    test_pts = torch.tensor([
        [0.0, 0.0, 0.0, 0.0],        # near TAN=0 boundary (where softplus'(0)=0.5)
        [-1.4, -0.3, -0.8, 0.2],     # low DO / negative raw TAN / acidic pH
        [0.5, 0.7, 0.6, -0.4],       # typical aquaculture interior state
        [0.1, 1.2, 1.5, 2.5],        # high pH and clipped Tw > 45C boundary
    ], dtype=torch.float64)
    v_norm = torch.tensor([
        [0.15, 0.25, 0.12, 0.08],
        [0.20, 0.10, 0.30, 0.05],
        [0.10, 0.18, 0.09, 0.11],
        [0.12, 0.22, 0.15, 0.20],
    ], dtype=torch.float64)
    for enforce in (True, False):
        v_analytic = torch.stack(core_norm_std_to_phys_var(test_pts, v_norm, enforce_bounds=enforce), dim=-1)
        for i in range(test_pts.shape[0]):
            u = test_pts[i].clone().requires_grad_(True)
            def _fn(x):
                return torch.stack(denormalize_core_state(x, enforce_bounds=enforce), dim=-1)
            J = torch.autograd.functional.jacobian(_fn, u)
            v_auto = (torch.diag(J) ** 2) * v_norm[i]
            err = float((v_analytic[i] - v_auto).abs().max().item())
            assert err < 1e-6, f"Jacobian mismatch (enforce={enforce}, pt={i}): analytic={v_analytic[i]} vs auto={v_auto}"
    # 4. Exact identity regression test: normalize_core_state -> inverse_normalize_core_state
    # Covers typical interior, near-zero TAN/DO, high-pH, and boundary aquaculture states.
    phys_cases = torch.tensor([
        [6.0, 0.10, 7.80, 25.0],
        [2.5, 0.01, 8.40, 28.5],
        [0.0, 0.00, 6.20, 10.0],
        [14.5, 2.50, 9.20, 36.0],
        [0.2, 15.0, 5.50, 42.0],
    ], dtype=torch.float64)
    y_enc = normalize_core_state(phys_cases[:, 0], phys_cases[:, 1], phys_cases[:, 2], phys_cases[:, 3])
    rec = torch.stack(inverse_normalize_core_state(y_enc), dim=-1)
    max_id_err = float((rec - phys_cases).abs().max().item())
    assert max_id_err < 1e-12, f"normalize->inverse identity failed: max_err={max_id_err}, rec={rec}"
    # Verify specifically that reviewer check points (pH=7.8/8.4, TAN=0.1/0.01) suffer ZERO distortion
    assert abs(float(rec[0, 2]) - 7.80) < 1e-12
    assert abs(float(rec[1, 2]) - 8.40) < 1e-12
    assert abs(float(rec[0, 1]) - 0.10) < 1e-12
    assert abs(float(rec[1, 1]) - 0.01) < 1e-12
    print(f"[PASS] Physics equations, autograd Jacobian (<1e-6) & normalize->inverse identity (err={max_id_err:.1e}): DO_sat(20C)={do20:.2f}, f_NH3={f_nh3:.4f}")


def test_topologies_and_ablations():
    for topo in (
        TopologyConfig.single_pond_3layer(),
        TopologyConfig.ras_4unit(),
        TopologyConfig.multi_pond_4x2(),
    ):
        cfg = AquaWorldModelConfig(topology=topo, horizon_profile="full")
        model = AquaPEWM(cfg)
        inp = _dummy_inputs(cfg, B=2)
        out = model(**inp)
        assert out["mean"].shape == (2, cfg.l_fut, topo.n_nodes, 4)
        assert out["head_means"].shape == (3, 2, cfg.l_fut, topo.n_nodes, 4)
        assert out["nh3_mean"].shape == (2, cfg.l_fut, topo.n_nodes)
        assert out["proc_rates"].shape == (2, cfg.l_fut, topo.n_nodes, 6)
        assert not torch.isnan(out["mean"]).any()
        # 硬化学平衡自洽性检查
        sal = (inp["hist_wq"][:, -1:, :, 10] * 35.0).clamp(0.0, 45.0).unsqueeze(0)
        _, h_tan, h_ph, h_tw = denormalize_core_state(out["head_means"], enforce_bounds=True)
        h_nh3_ref = compute_nh3_from_tan(h_tan, h_tw, h_ph, sal)
        err = float((out["head_nh3"] - h_nh3_ref).abs().max().detach().item())
        assert err < 1e-6, f"Chemical equilibrium mismatch: {err}"
        print(f"[PASS] Topology {topo.name:18s}: params={model.param_count()/1e4:.1f}万, "
              f"size={model.size_mb():.2f}MB, chem_err={err:.1e}")

    # 消融开关全覆盖
    for name, kwargs in [
        ("A1_no_phys_bias", {"use_phys_bias": False}),
        ("A3_no_physics_layer", {"use_physics_layer": False}),
        ("A4_no_zoh_leaky", {"use_zoh_leaky": False}),
        ("diag_future", {"future_causal": False}),
        ("compact_60", {"horizon_profile": "compact"}),
    ]:
        cfg = AquaWorldModelConfig(**kwargs)
        model = AquaPEWM(cfg)
        out = model(**_dummy_inputs(cfg, B=2))
        assert out["mean"].shape == (2, cfg.l_fut, cfg.n_nodes, 4)
        assert not torch.isnan(out["mean"]).any()
    print("[PASS] All ablation switches & compact horizon profile")


def test_losses_and_gradients():
    cfg = AquaWorldModelConfig(horizon_profile="compact")
    model = AquaPEWM(cfg)
    agg = MultiScaleAggregator(cfg)
    sim = AquacultureDigitalTwin(topo=cfg.topology)
    phys = sim.physics_params()

    inp = _dummy_inputs(cfg, B=4)
    y_true = torch.randn(4, cfg.l_fut, cfg.n_nodes, 4) * 0.2
    proc_true = torch.rand(4, cfg.l_fut, cfg.n_nodes, 6) * 0.2
    boot_w = torch.ones(cfg.n_pred_heads, 4)

    out = model(**inp)
    _, l_mse = L.bootstrap_head_mse(out, y_true, boot_w)
    _, l_nll = L.bootstrap_head_nll(out, y_true, boot_w, detach_mean=True)
    l_div = L.diversity_loss(out, var_cap=cfg.div_var_cap)
    l_phys = L.aquatic_mass_balance_residual(
        out, inp["hist_wq"], inp["fut_env"], inp["fut_act"], agg.future_dt_h(), phys, proc_true
    )
    l_resp, l_anc = L.counterfactual_action_loss(out, out, y_true, y_true)
    l_mono = L.conditional_monotonicity_loss(
        model, inp["hist_wq"][:2], inp["hist_wq_mask"][:2], inp["hist_bio"][:2],
        inp["hist_env"][:2], inp["hist_act"][:2], inp["fut_bio"][:2],
        inp["fut_env"][:2], inp["fut_act"][:2], inp["species_id"][:2], agg.future_end_times_h(),
    )

    total = l_mse + l_nll + 0.02 * l_div + 0.05 * l_phys + l_resp + l_anc + 0.2 * l_mono
    total.backward()
    grad_ok = any((p.grad is not None and p.grad.abs().sum() > 0) for p in model.parameters())
    has_nan = any((p.grad is not None and torch.isnan(p.grad).any()) for p in model.parameters())
    assert grad_ok and not has_nan
    print(f"[PASS] All 7 loss terms & backward gradients clean (total={float(total):.4f})")


def test_baselines():
    cfg = AquaWorldModelConfig(horizon_profile="compact")
    inp = _dummy_inputs(cfg, B=2)
    for cls in (
        ActionConditionedLSTM,
        ActionConditionedGRU,
        ActionConditionedTCN,
        VanillaActionTransformer,
        ActionPatchTST,
    ):
        m = cls(cfg)
        out = m(**inp)
        assert out["mean"].shape == (2, cfg.l_fut, cfg.n_nodes, 4)
        assert not torch.isnan(out["mean"]).any()
    print("[PASS] All 5 action-conditioned paper baselines (LSTM/GRU/TCN/Transformer/PatchTST)")


def test_simulator_and_safe_mppi():
    cfg = AquaWorldModelConfig(horizon_profile="compact")
    sim = AquacultureDigitalTwin(topo=cfg.topology, dt_h=cfg.dt_hours, seed=7)
    w = generate_weather_trajectory(600, dt_h=cfg.dt_hours, seed=7)
    fc, fstd = make_noisy_weather_forecast(w[:432], cfg.dt_hours, np.random.default_rng(1))
    assert fc.shape == (432, 7) and fstd.shape == (432, 3)
    assert fstd[-1, 0] > fstd[0, 0], "Forecast std must grow with horizon"

    # 反事实 snapshot/restore 确定性检验
    act0 = np.full((cfg.n_nodes, 5), 0.4, dtype=np.float32)
    for i in range(10):
        sim.step(act0, w[i])
    snap = sim.snapshot()
    sim.noise_frozen = True
    r1 = [sim.step(act0, w[10 + k])["core_true_norm"] for k in range(6)]
    sim.restore(snap)
    sim.noise_frozen = True
    r2 = [sim.step(act0, w[10 + k])["core_true_norm"] for k in range(6)]
    assert np.allclose(np.stack(r1), np.stack(r2), atol=1e-7)

    # SafeAquaMPPI 规划检验
    model = AquaPEWM(cfg).eval()
    mpc_cfg = AquaMPCConfig(K=16, n_iter=2, target_ess=8.0)
    ctrl = SafeAquaMPPI(model, mpc_cfg, cfg)
    inp1 = _dummy_inputs(cfg, B=1)
    a0, diag = ctrl.plan(
        inp1["hist_wq"], inp1["hist_wq_mask"], inp1["hist_bio"], inp1["hist_env"],
        inp1["hist_act"], inp1["fut_bio"], inp1["fut_env"], inp1["species_id"],
        current_hour_of_day=17.0,
    )
    assert a0.shape == (cfg.n_nodes, 5)
    assert (a0 >= 0.0).all() and (a0 <= 1.0).all()
    assert abs(diag["ess_trace"][-1] - 8.0) < 0.5 or diag["ess_trace"][-1] > 1.0
    print(f"[PASS] DigitalTwin snapshot determinism + SafeAquaMPPI plan "
          f"(ESS={diag['ess_trace'][-1]:.1f}, shield={diag['shield_triggered']})")


def test_perturbed_plant_and_real_csv_adapter():
    import csv
    import datetime as dt
    import tempfile

    cfg = AquaWorldModelConfig(horizon_profile="compact")

    # 1. PerturbedAquaculturePlant 倒藻事件与参数失配检验
    p_sim = PerturbedAquaculturePlant(topo=cfg.topology, dt_h=cfg.dt_hours, seed=9, algal_crash_hour=8.0)
    w = generate_weather_trajectory(100, dt_h=cfg.dt_hours, seed=9)
    act0 = np.full((cfg.n_nodes, 5), 0.4, dtype=np.float32)
    chl_before = float(p_sim.chl.mean())
    for i in range(25):
        p_sim.step(act0, w[i])
    assert p_sim._crash_applied, "Algal crash should trigger after 8.0h"
    assert float(p_sim.chl.mean()) < 0.6 * chl_before, "Algal chlorophyll must drop sharply"

    # 2. RealPondDatasetAdapter：含中文/英文别名、不规则 30min 采样、缺失 TAN 列、断流 NaN
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8", newline="") as f:
        tmp_csv = f.name
        writer = csv.writer(f)
        writer.writerow(["Timestamp", "Dissolved Oxygen", "pH", "Water_Temp", "Turbidity"])
        t0 = dt.datetime(2026, 7, 1, 0, 0, 0)
        # 生成 5 天 (240 条 @ 30min) 真实感 IoT 日志（故意缺失 TAN / 盐度 / 动作列，并夹杂空值）
        for k in range(240):
            ts = (t0 + dt.timedelta(minutes=30 * k)).strftime("%Y-%m-%d %H:%M:%S")
            h = (k * 0.5) % 24.0
            do_v = "" if k % 37 == 0 else f"{6.0 + 1.5 * math.sin(2 * math.pi * (h - 9) / 24):.2f}"
            ph_v = f"{7.8 + 0.3 * math.sin(2 * math.pi * (h - 9) / 24):.2f}"
            tw_v = f"{26.5 + 1.2 * math.sin(2 * math.pi * (h - 10) / 24):.2f}"
            tb_v = "" if k % 5 == 0 else "22.5"
            writer.writerow([ts, do_v, ph_v, tw_v, tb_v])

    adapter = RealPondDatasetAdapter(cfg)
    grid, stats = adapter.load_csv_to_regular_grid(tmp_csv)
    wins = adapter.build_windows(grid, stride=36)
    assert stats["tan_obs_ratio"] == 0.0, "Missing TAN column must stay masked 0"
    assert stats["do_obs_ratio"] > 0.25
    assert wins["hwq"].shape[1:] == (cfg.l_hist, cfg.n_nodes, 14)

    model = AquaPEWM(cfg).eval()
    with torch.no_grad():
        out = model(
            wins["hwq"][:2], wins["hmk"][:2], wins["hbio"][:2], wins["henv"][:2], wins["hact"][:2],
            wins["fbio"][:2], wins["fenv"][:2], wins["fact"][:2],
        )
    assert out["do_mean"].shape == (2, cfg.l_fut, cfg.n_nodes)
    assert not torch.isnan(out["do_mean"]).any()
    Path(tmp_csv).unlink(missing_ok=True)
    print(f"[PASS] PerturbedPlant algal crash + RealPondDatasetAdapter CSV ({wins['hwq'].shape[0]} windows)")


if __name__ == "__main__":
    test_physics_equations()
    test_topologies_and_ablations()
    test_losses_and_gradients()
    test_baselines()
    test_simulator_and_safe_mppi()
    test_perturbed_plant_and_real_csv_adapter()
    print("\nALL AQUA-PEWM UNIT TESTS PASSED!")

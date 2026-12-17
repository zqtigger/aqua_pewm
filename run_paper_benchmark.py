# -*- coding: utf-8 -*-
"""Aqua-PEWM 一键批量对比与消融实验脚本（论文全套指标 + LaTeX 表格 + 高清插图）。

覆盖《Aqua_PEWM_技术方案.md》§10.2 全部 11 个模型：
- 5 个动作条件外部基线：LSTM / GRU / TCN / VanillaTransformer / PatchTST
- 完整 Aqua-PEWM
- 5 组消融变体：
  - A1_wo_B_aqua         : 移除四通道水体物理输运注意力偏置
  - A2_wo_Counterfactual : 移除反事实动作分叉响应与电平锚定损失
  - A3_wo_PhysicsLayer   : 移除硬化学平衡层（黑箱独立预测 NH3）与质量平衡/条件单调性正则
  - A4_wo_ZOH_Leaky      : 移除精确 ZOH 连续时间泄漏核
  - A5_wo_Uncertainty    : 单预测头确定性退化（无认知不确定性与 LCB/UCB 风险厌恶）

所有模型共享完全一致的数据切分、无泄漏带误差天气预报与留出反事实分叉测试集。
支持：
- `--quick` 极速冒烟验证模式（验证全流程、表格与插图生成）
- 完整论文模式（多随机种子聚合 + 闭环安全控制对照）
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from aqua_pewm import (
    ActionConditionedGRU,
    ActionConditionedGRUEnsemble,
    ActionConditionedLSTM,
    ActionConditionedTCN,
    ActionPatchTST,
    AquaMPCConfig,
    AquaPEWM,
    AquaWorldModelConfig,
    AquacultureDigitalTwin,
    MultiScaleAggregator,
    TopologyConfig,
    VanillaActionTransformer,
    compute_nh3_from_tan,
    denormalize_core_state,
    inverse_normalize_core_state,
    encode_weather_to_env,
    generate_weather_trajectory,
    make_noisy_weather_forecast,
)
from aqua_pewm import losses as L
from aqua_pewm.eval_metrics import (
    compute_proper_scoring_bundle,
    evaluate_multiscenario_ood,
)
from eval_closed_loop import run_closed_loop
from plot_paper_figures import generate_all_paper_artifacts
from train import _fork_rollout, _make_topology, _sample_exploration_action, collect_simulation_dataset


ALL_MODELS = [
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


def build_model_spec(name: str, base_cfg: AquaWorldModelConfig, seed: Optional[int] = None) -> Tuple[torch.nn.Module, dict]:
    """根据模型名构建网络实例与对应的训练配置字典（可选固定初始化随机种子以彻底消除顺序依赖）。"""
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
    topo = base_cfg.topology
    hp = base_cfg.horizon_profile

    if name == "LSTM":
        return ActionConditionedLSTM(base_cfg), {"kind": "baseline", "w_resp": 0.0, "w_anchor": 0.0}
    if name == "GRU":
        return ActionConditionedGRU(base_cfg), {"kind": "baseline", "w_resp": 0.0, "w_anchor": 0.0}
    if name == "TCN":
        return ActionConditionedTCN(base_cfg), {"kind": "baseline", "w_resp": 0.0, "w_anchor": 0.0}
    if name == "VanillaTransformer":
        return VanillaActionTransformer(base_cfg), {"kind": "baseline", "w_resp": 0.0, "w_anchor": 0.0}
    if name == "PatchTST":
        return ActionPatchTST(base_cfg), {"kind": "baseline", "w_resp": 0.0, "w_anchor": 0.0}
    if name == "GRU+CF":
        # 漏洞 2 公平基线：给最强 RNN 基线喂入与 Aqua-PEWM 完全相同的反事实分叉对与损失权重
        return ActionConditionedGRU(base_cfg), {"kind": "baseline", "w_resp": 1.5, "w_anchor": 0.5}
    if name == "GRU+CF-Ens3":
        # 带认知不确定性分支的公平 3-head 集成基线（用于 OOD 检测非平凡对照）
        return ActionConditionedGRUEnsemble(base_cfg, n_heads=3, hidden_dim=128), {
            "kind": "baseline_ens", "w_resp": 1.5, "w_anchor": 0.5, "w_phys": 0.0, "w_mono": 0.0,
        }
    if name == "GRU+CF+Phys":
        # 信息匹配物理约束基线：Action-GRU + CF + 相同硬化学层 + 过程辅助头 + 有限体积守恒 + 条件单调性
        return ActionConditionedGRU(base_cfg, use_proc_aux_head=True), {
            "kind": "baseline", "w_resp": 1.5, "w_anchor": 0.5, "w_phys": 0.02, "w_mono": 0.15,
        }
    if name == "PatchTST+CF":
        # 漏洞 2 公平基线：给最强 Transformer 基线喂入完全相同的反事实分叉对与损失权重
        return ActionPatchTST(base_cfg), {"kind": "baseline", "w_resp": 1.5, "w_anchor": 0.5}

    # Aqua-PEWM 及其 5 组消融变体
    kw = dict(topology=topo, horizon_profile=hp)
    train_opt = {
        "kind": "aqua",
        "w_resp": 1.5,
        "w_anchor": 0.5,
        "w_phys": 0.02,
        "w_mono": 0.15,
        "use_phase2_nll": True,
        "kappa_risk": 1.96,
        "gamma_unc": 8.0,
    }
    if name == "Aqua-PEWM":
        pass
    elif name == "A1_wo_B_aqua":
        kw["use_phys_bias"] = False
    elif name == "A2_wo_Counterfactual":
        train_opt["w_resp"] = 0.0
        train_opt["w_anchor"] = 0.0
    elif name == "A3_wo_PhysicsLayer":
        kw["use_physics_layer"] = False
        kw["use_proc_aux_head"] = False
        train_opt["w_phys"] = 0.0
        train_opt["w_mono"] = 0.0
    elif name == "A3a_wo_ChemLayer":
        # Granular ablation A3a: remove hard chemistry layer (black-box NH3 head), keep L_FV-bal & L_mono
        kw["use_physics_layer"] = False
        kw["use_proc_aux_head"] = True
    elif name == "A3b_wo_PhysLosses":
        # Granular ablation A3b: keep hard chemistry layer, remove L_FV-bal & L_mono
        kw["use_physics_layer"] = True
        kw["use_proc_aux_head"] = False
        train_opt["w_phys"] = 0.0
        train_opt["w_mono"] = 0.0
    elif name == "A4_wo_ZOH_Leaky":
        kw["use_zoh_leaky"] = False
    elif name == "A5_wo_Uncertainty":
        kw["n_pred_heads"] = 1
        kw["lambda_div"] = 0.0
        train_opt["use_phase2_nll"] = False
        train_opt["kappa_risk"] = 0.0
        train_opt["gamma_unc"] = 0.0
    else:
        raise ValueError(f"Unknown model name: {name}")

    cfg_m = AquaWorldModelConfig(**kw)
    return AquaPEWM(cfg_m), train_opt


def train_single_model(
    name: str,
    model: torch.nn.Module,
    train_opt: dict,
    tr: Dict[str, torch.Tensor],
    pr_tr: Dict[str, torch.Tensor],
    phys: dict,
    agg: MultiScaleAggregator,
    steps: int,
    p2_steps: int,
    bs: int,
    bp: int,
    lr: float,
    seed: int,
    device: torch.device,
    checkpoint_steps: Optional[List[int]] = None,
    checkpoint_cb=None,
) -> float:
    """在严格相同的阶段一均值优化步数预算（steps 次 mini-batch 更新）下训练单个模型。

    所有模型（含 A5 单头与外部基线）均获得完全一致的 `steps` 步阶段一均值训练；
    带不确定性估计的模型再额外追加 `p2_steps` 步严格冻结均值的阶段二方差校准，
    彻底消除此前 A5 比完整版多拿 35% 均值训练步数的不公平问题。
    """
    torch.manual_seed(seed)
    model = model.to(device).train()
    t0 = time.time()
    n_tr = len(tr["y"])
    gen = torch.Generator().manual_seed(seed + 101)
    fut_dt_h = agg.future_dt_h(device)
    fut_end_t_h = agg.future_end_times_h(device)
    ckpt_set = set(checkpoint_steps) if checkpoint_steps else set()

    if train_opt["kind"] in ("baseline", "baseline_ens"):
        is_ens = train_opt["kind"] == "baseline_ens"
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.1)
        boot_W_b = (
            torch.poisson(torch.ones(model.n_heads, n_tr), generator=gen)
            if is_ens
            else None
        )
        total_steps = steps + p2_steps
        for step in range(total_steps):
            in_p2 = step >= steps
            if step == steps and p2_steps > 0:
                # 严格隔离基线阶段二方差校准（冻结主干与 mean_head，仅训练 var_head，与 Aqua-PEWM 完全公平）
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
            wt = L._prepare_weights(tr["y"][idx])
            if not in_p2:
                if is_ens:
                    _, loss = L.bootstrap_head_mse(out, tr["y"][idx], boot_W_b[:, idx])
                else:
                    loss = (((out["mean"] - tr["y"][idx]) ** 2) * wt).mean()
                # 公平基线 (+CF)：与 Aqua-PEWM 使用完全相同的反事实分叉对与损失公式
                if train_opt.get("w_resp", 0.0) > 0.0 and len(pr_tr["yp"]) > 0:
                    pi = torch.randint(0, len(pr_tr["yp"]), (min(bp, len(pr_tr["yp"])),), generator=gen)
                    sp_p = torch.zeros(len(pi), dtype=torch.long, device=device)
                    out_p = model(
                        pr_tr["hwq"][pi], pr_tr["hmk"][pi], pr_tr["hbio"][pi], pr_tr["henv"][pi], pr_tr["hact"][pi],
                        pr_tr["fbio"][pi], pr_tr["fenv"][pi], pr_tr["ap"][pi], species_id=sp_p,
                    )
                    out_m = model(
                        pr_tr["hwq"][pi], pr_tr["hmk"][pi], pr_tr["hbio"][pi], pr_tr["henv"][pi], pr_tr["hact"][pi],
                        pr_tr["fbio"][pi], pr_tr["fenv"][pi], pr_tr["am"][pi], species_id=sp_p,
                    )
                    l_resp, l_anc = L.counterfactual_action_loss(
                        out_p, out_m, pr_tr["yp"][pi], pr_tr["ym"][pi], w_anchor=train_opt.get("w_anchor", 0.5)
                    )
                    loss = loss + train_opt["w_resp"] * l_resp + l_anc
                # 信息匹配物理约束基线（GRU+CF+Phys）：与 Aqua-PEWM 使用完全相同的物理守恒与条件单调性损失
                if train_opt.get("w_phys", 0.0) > 0.0:
                    warm = min(1.0, (step + 1) / max(1.0, 0.35 * steps))
                    l_phys = L.aquatic_mass_balance_residual(
                        out, tr["hwq"][idx], tr["fenv"][idx], tr["fact"][idx], fut_dt_h, phys,
                        true_proc_rates=tr["proc"][idx],
                    )
                    loss = loss + (train_opt["w_phys"] * warm) * l_phys
                if train_opt.get("w_mono", 0.0) > 0.0 and step % 10 == 0:
                    warm_m = min(1.0, (step + 1) / max(1.0, 0.25 * steps))
                    l_mono = L.conditional_monotonicity_loss(
                        model, tr["hwq"][idx[:4]], tr["hmk"][idx[:4]], tr["hbio"][idx[:4]],
                        tr["henv"][idx[:4]], tr["hact"][idx[:4]], tr["fbio"][idx[:4]],
                        tr["fenv"][idx[:4]], tr["fact"][idx[:4]], sp[:4], fut_end_t_h,
                    )
                    loss = loss + (train_opt["w_mono"] * warm_m) * l_mono
            else:
                if is_ens:
                    _, loss = L.bootstrap_head_nll(out, tr["y"][idx], boot_W_b[:, idx], detach_mean=True)
                else:
                    v = out["aleatoric"].clamp_min(1e-8)
                    loss = (0.5 * (v.log() + ((tr["y"][idx] - out["mean"].detach()) ** 2) / v) * wt).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            if not in_p2:
                sched.step()
                if (step + 1) in ckpt_set and checkpoint_cb is not None:
                    checkpoint_cb(step + 1, model)
                    model.train()
        for p in model.parameters():
            p.requires_grad_(True)
        return time.time() - t0

    # ---- Aqua-PEWM 及其消融变体 ----
    cfg_m: AquaWorldModelConfig = model.cfg
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    use_p2 = train_opt["use_phase2_nll"] and (p2_steps > 0)
    phase1 = steps
    total_steps = steps + (p2_steps if use_p2 else 0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(phase1, 1), eta_min=lr * 0.1)
    boot_W = (
        torch.poisson(torch.ones(cfg_m.n_pred_heads, n_tr), generator=gen)
        if cfg_m.n_pred_heads > 1
        else torch.ones(1, n_tr)
    )

    for step in range(total_steps):
        if use_p2 and step == phase1:
            # 阶段二：严格隔离 var_net，阶段一均值与动作响应零扰动保留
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
        sp_b = torch.zeros(len(idx), dtype=torch.long, device=device)
        in_p2 = use_p2 and (step >= phase1)
        out = model(
            tr["hwq"][idx], tr["hmk"][idx], tr["hbio"][idx], tr["henv"][idx], tr["hact"][idx],
            tr["fbio"][idx], tr["fenv"][idx], tr["fact"][idx], species_id=sp_b,
            detach_var_input=in_p2,
        )

        if not in_p2:
            _, l_sup = L.bootstrap_head_mse(out, tr["y"][idx], boot_W[:, idx])
            loss = l_sup

            # A3 消融（黑箱 NH3 头）：公平监督其直接拟合真值 NH3-N，避免无梯度退化
            if not cfg_m.use_physics_layer:
                sal = (tr["hwq"][idx][:, -1:, :, 10] * 35.0).clamp(0.0, 45.0)
                _, tan_t, ph_t, tw_t = inverse_normalize_core_state(tr["y"][idx])
                nh3_t = compute_nh3_from_tan(tan_t, tw_t, ph_t, sal)
                loss = loss + F.mse_loss(
                    torch.log1p(out["nh3_mean"] / 0.02),
                    torch.log1p(nh3_t / 0.02),
                )

            if train_opt["w_resp"] > 0.0 and len(pr_tr["yp"]) > 0:
                pi = torch.randint(0, len(pr_tr["yp"]), (min(bp, len(pr_tr["yp"])),), generator=gen)
                sp_p = torch.zeros(len(pi), dtype=torch.long, device=device)
                out_p = model(
                    pr_tr["hwq"][pi], pr_tr["hmk"][pi], pr_tr["hbio"][pi], pr_tr["henv"][pi], pr_tr["hact"][pi],
                    pr_tr["fbio"][pi], pr_tr["fenv"][pi], pr_tr["ap"][pi], species_id=sp_p,
                )
                out_m = model(
                    pr_tr["hwq"][pi], pr_tr["hmk"][pi], pr_tr["hbio"][pi], pr_tr["henv"][pi], pr_tr["hact"][pi],
                    pr_tr["fbio"][pi], pr_tr["fenv"][pi], pr_tr["am"][pi], species_id=sp_p,
                )
                l_resp, l_anc = L.counterfactual_action_loss(
                    out_p, out_m, pr_tr["yp"][pi], pr_tr["ym"][pi], w_anchor=train_opt["w_anchor"]
                )
                loss = loss + train_opt["w_resp"] * l_resp + l_anc

            # 物理质量平衡残差：前 35% 步线性预热，避免过程头未热身时干扰均值与动作增益学习
            if train_opt["w_phys"] > 0.0:
                warm = min(1.0, (step + 1) / max(1.0, 0.35 * phase1))
                l_phys = L.aquatic_mass_balance_residual(
                    out, tr["hwq"][idx], tr["fenv"][idx], tr["fact"][idx], fut_dt_h, phys,
                    true_proc_rates=tr["proc"][idx],
                )
                loss = loss + (train_opt["w_phys"] * warm) * l_phys

            if cfg_m.lambda_div > 0.0 and cfg_m.n_pred_heads > 1:
                loss = loss + cfg_m.lambda_div * L.diversity_loss(out, var_cap=cfg_m.div_var_cap)

            if train_opt["w_mono"] > 0.0 and step % 10 == 0:
                warm_m = min(1.0, (step + 1) / max(1.0, 0.25 * phase1))
                l_mono = L.conditional_monotonicity_loss(
                    model, tr["hwq"][idx[:4]], tr["hmk"][idx[:4]], tr["hbio"][idx[:4]],
                    tr["henv"][idx[:4]], tr["hact"][idx[:4]], tr["fbio"][idx[:4]],
                    tr["fenv"][idx[:4]], tr["fact"][idx[:4]], sp_b[:4], fut_end_t_h,
                )
                loss = loss + (train_opt["w_mono"] * warm_m) * l_mono
        else:
            _, loss = L.bootstrap_head_nll(out, tr["y"][idx], boot_W[:, idx], detach_mean=True)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        if not in_p2:
            sched.step()
            if (step + 1) in ckpt_set and checkpoint_cb is not None:
                checkpoint_cb(step + 1, model)
                model.train()

    # 恢复 requires_grad 便于后续任意分析
    for p in model.parameters():
        p.requires_grad_(True)
    return time.time() - t0


@torch.no_grad()
def evaluate_model_comprehensive(
    model: torch.nn.Module,
    te: Dict[str, torch.Tensor],
    pr_te: Dict[str, torch.Tensor],
    agg: MultiScaleAggregator,
    device: torch.device,
    te_cross_plant: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, object]:
    """在留出测试集与留出反事实分叉集上计算论文全维指标（含严格适当评分规则、时长加权 RMSE 与多场景 OOD AUROC）。"""
    model.eval()
    hwq, hmk, hbio, henv, hact = te["hwq"], te["hmk"], te["hbio"], te["henv"], te["hact"]
    fbio, fenv, fact, y_true = te["fbio"], te["fenv"], te["fact"], te["y"]
    sp = torch.zeros(hwq.shape[0], dtype=torch.long, device=device)

    out = model(hwq, hmk, hbio, henv, hact, fbio, fenv, fact, species_id=sp)

    # 1. 多尺度 72h 预测误差（物理量纲）
    t_h = agg.fut_end_t_h.to(device)
    do_t, tan_t, ph_t, tw_t = inverse_normalize_core_state(y_true)
    m6 = t_h <= 6.0
    m24 = (t_h > 6.0) & (t_h <= 24.0)
    m72 = t_h > 24.0

    rmse_do_6 = float(((out["do_mean"][:, m6] - do_t[:, m6]) ** 2).mean().sqrt().item())
    rmse_do_24 = float(((out["do_mean"][:, m24] - do_t[:, m24]) ** 2).mean().sqrt().item())
    rmse_do_72 = float(((out["do_mean"][:, m72] - do_t[:, m72]) ** 2).mean().sqrt().item())
    rmse_do_all = float(((out["do_mean"] - do_t) ** 2).mean().sqrt().item())
    rmse_tan = float(((out["tan_mean"] - tan_t) ** 2).mean().sqrt().item())
    rmse_ph = float(((out["ph_mean"] - ph_t) ** 2).mean().sqrt().item())
    rmse_tw = float(((out["tw_mean"] - tw_t) ** 2).mean().sqrt().item())

    # 2. 留出反事实动作响应精度（世界模型核心能力：ΔDO / ΔTAN 的 RMSE 与 R²）
    sp_p = torch.zeros(pr_te["yp"].shape[0], dtype=torch.long, device=device)
    op = model(
        pr_te["hwq"], pr_te["hmk"], pr_te["hbio"], pr_te["henv"], pr_te["hact"],
        pr_te["fbio"], pr_te["fenv"], pr_te["ap"], species_id=sp_p,
    )
    om = model(
        pr_te["hwq"], pr_te["hmk"], pr_te["hbio"], pr_te["henv"], pr_te["hact"],
        pr_te["fbio"], pr_te["fenv"], pr_te["am"], species_id=sp_p,
    )
    do_yp, tan_yp, _, _ = inverse_normalize_core_state(pr_te["yp"])
    do_ym, tan_ym, _, _ = inverse_normalize_core_state(pr_te["ym"])

    ddo_true = do_yp - do_ym
    ddo_pred = op["do_mean"] - om["do_mean"]
    dtan_true = tan_yp - tan_ym
    dtan_pred = op["tan_mean"] - om["tan_mean"]

    cf_do_rmse = float(((ddo_pred - ddo_true) ** 2).mean().sqrt().item())
    cf_tan_rmse = float(((dtan_pred - dtan_true) ** 2).mean().sqrt().item())
    cf_do_r2 = float(
        1.0 - ((ddo_pred - ddo_true) ** 2).sum().item()
        / (((ddo_true - ddo_true.mean()) ** 2).sum().item() + 1e-8)
    )
    cf_tan_r2 = float(
        1.0 - ((dtan_pred - dtan_true) ** 2).sum().item()
        / (((dtan_true - dtan_true.mean()) ** 2).sum().item() + 1e-8)
    )

    # 3. 化学平衡一致性误差 max|NH3 - TAN * f_NH3(Tw, pH, S)|
    sal = (hwq[:, -1:, :, 10] * 35.0).clamp(0.0, 45.0)
    if "head_nh3" in out and isinstance(model, AquaPEWM) and model.cfg.use_physics_layer:
        _, h_tan, h_ph, h_tw = denormalize_core_state(out["head_means"], enforce_bounds=True)
        h_nh3_ref = compute_nh3_from_tan(h_tan, h_tw, h_ph, sal.unsqueeze(0))
        chem_max_err = float((out["head_nh3"] - h_nh3_ref).abs().max().item())
    else:
        nh3_ref = compute_nh3_from_tan(out["tan_mean"], out["tw_mean"], out["ph_mean"], sal)
        chem_max_err = float((out["nh3_mean"] - nh3_ref).abs().max().item())

    # 4. 条件单调性方向一致率与违反幅度（未过饱和增氧 + 洁净水换水）
    a_ap = fact.clone(); a_ap[..., 0] = (a_ap[..., 0] + 0.3).clamp(0.0, 1.0)
    out_ap = model(hwq, hmk, hbio, henv, hact, fbio, fenv, a_ap, species_id=sp)
    if "do_sat" in out:
        unsat = (out["do_sat"] - out["do_mean"]) > 0.5
    else:
        unsat = out["do_mean"] < 7.0
    if unsat.any():
        diff_aer = (out_ap["do_mean"] - out["do_mean"])[unsat]
        mono_aer = float((diff_aer >= -1e-4).float().mean().item())
        mono_aer_viol = float(F.relu(-diff_aer).mean().item())
    else:
        mono_aer, mono_aer_viol = 1.0, 0.0

    a_ep = fact.clone(); a_ep[..., 2] = (a_ep[..., 2] + 0.3).clamp(0.0, 1.0)
    out_ep = model(hwq, hmk, hbio, henv, hact, fbio, fenv, a_ep, species_id=sp)
    high_tan = out["tan_mean"] > 0.1
    if high_tan.any():
        diff_exch = (out_ep["tan_mean"] - out["tan_mean"])[high_tan]
        mono_exch = float((diff_exch <= 1e-4).float().mean().item())
        mono_exch_viol = float(F.relu(diff_exch).mean().item())
    else:
        mono_exch, mono_exch_viol = 1.0, 0.0

    # 5. 不确定性校准、锐度（±2σ 平均区间宽度 MPIW）、严格适当评分规则与多场景 OOD 检测
    std_norm = out["sigma2"].sqrt()
    cov_2sig = float(((out["mean"] - y_true).abs() < 2.0 * std_norm).float().mean().item()) * 100.0
    norm_mpiw_2sig = float((4.0 * std_norm).mean().item())
    do_mpiw_2sig = float((4.0 * out["do_std"]).mean().item())
    proper = compute_proper_scoring_bundle(out, y_true, agg, device)
    ood_res = evaluate_multiscenario_ood(model, te, device, te_cross_plant=te_cross_plant)

    # 6. 模型规模与 K=64 MPPI 批量前向推理时延
    n_params = sum(p.numel() for p in model.parameters())
    t_lat = time.perf_counter()
    _ = model(
        hwq[:1].expand(64, -1, -1, -1), hmk[:1].expand(64, -1, -1, -1),
        hbio[:1].expand(64, -1, -1, -1), henv[:1].expand(64, -1, -1, -1),
        hact[:1].expand(64, -1, -1, -1), fbio[:1].expand(64, -1, -1, -1),
        fenv[:1].expand(64, -1, -1, -1), fact[:1].expand(64, -1, -1, -1),
        species_id=torch.zeros(64, dtype=torch.long, device=device),
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    lat_k64_ms = (time.perf_counter() - t_lat) * 1000.0

    res = {
        "rmse_do_0_6h": rmse_do_6,
        "rmse_do_6_24h": rmse_do_24,
        "rmse_do_24_72h": rmse_do_72,
        "rmse_do_72h": rmse_do_all,
        "rmse_tan_72h": rmse_tan,
        "rmse_ph_72h": rmse_ph,
        "rmse_tw_72h": rmse_tw,
        "cf_do_rmse": cf_do_rmse,
        "cf_tan_rmse": cf_tan_rmse,
        "cf_do_r2": cf_do_r2,
        "cf_tan_r2": cf_tan_r2,
        "chem_max_err": chem_max_err,
        "mono_aer_pct": mono_aer * 100.0,
        "mono_exch_pct": mono_exch * 100.0,
        "mono_avg_pct": 50.0 * (mono_aer + mono_exch),
        "mono_aer_viol_mae": mono_aer_viol,
        "mono_exch_viol_mae": mono_exch_viol,
        "cov_2sigma_pct": cov_2sig,
        "norm_mpiw_2sigma": norm_mpiw_2sig,
        "do_mpiw_2sigma": do_mpiw_2sig,
        "params_10k": n_params / 1e4,
        "size_mb": n_params * 4 / 1e6,
        "lat_k64_ms": lat_k64_ms,
    }
    res.update(proper)
    res.update(ood_res)
    return res


@torch.no_grad()
def build_counterfactual_figure_data(
    aqua_model: AquaPEWM,
    cfg: AquaWorldModelConfig,
    agg: MultiScaleAggregator,
    device: torch.device,
    seed: int = 999,
) -> dict:
    """在同一初始塘口状态下构造 4 种典型反事实养殖方案，用于论文图 3 绘制。"""
    aqua_model.eval()
    rng = np.random.default_rng(seed)
    sim = AquacultureDigitalTwin(topo=cfg.topology, dt_h=cfg.dt_hours, seed=seed)
    total_w = cfg.l_hist_raw + cfg.h_raw + 20
    weather = generate_weather_trajectory(total_w, dt_h=cfg.dt_hours, seed=seed + 5, storm_prob=0.15)
    start_doy = 195.0

    hist_buf = {k: [] for k in ("wq", "wq_mask", "bio", "env", "act")}
    for s in range(cfg.l_hist_raw):
        hod = sim.t_hours % 24.0
        a = _sample_exploration_action(sim, hod, rng, 0.35, 0.02, 0.4, 0.05, 0.7)
        res = sim.step(a, weather[s], start_day_of_year=start_doy)
        for k in hist_buf:
            hist_buf[k].append(res[k])

    snap = sim.snapshot()
    fut_w_true = weather[cfg.l_hist_raw: cfg.l_hist_raw + cfg.h_raw]
    fut_w_fc, fut_fstd = make_noisy_weather_forecast(fut_w_true, cfg.dt_hours, rng)
    fut_t_arr = sim.t_hours + np.arange(1, cfg.h_raw + 1) * cfg.dt_hours
    fenv_1 = encode_weather_to_env(fut_w_fc, fut_t_arr, start_doy, forecast_std=fut_fstd)
    fenv_raw = np.broadcast_to(fenv_1[:, None, :], (cfg.h_raw, cfg.n_nodes, 14)).copy()

    hwq = agg.aggregate_history(torch.tensor(np.stack(hist_buf["wq"]))[None]).to(device)
    hmk = agg.aggregate_history(torch.tensor(np.stack(hist_buf["wq_mask"]))[None]).to(device)
    hbio = agg.aggregate_history(torch.tensor(np.stack(hist_buf["bio"]))[None]).to(device)
    henv = agg.aggregate_history(torch.tensor(np.stack(hist_buf["env"]))[None]).to(device)
    hact = agg.aggregate_history(torch.tensor(np.stack(hist_buf["act"]))[None]).to(device)
    fenv = agg.aggregate_future(torch.tensor(fenv_raw)[None]).to(device)
    sp = torch.zeros(1, dtype=torch.long, device=device)

    scenario_specs = [
        ("A: Baseline Aer.", 0.25, 0.0, 0.75),
        ("B: Boost Aer.", 0.90, 0.0, 0.75),
        ("C: Aer. + Cut Feed", 0.90, 0.0, 0.15),
        ("D: Aer. + Water Exch.", 0.90, 0.55, 0.45),
    ]
    scenarios_out = []
    node_idx = 0
    for sc_name, aer_l, exch_l, feed_l in scenario_specs:
        act_seq = np.zeros((cfg.h_raw, cfg.n_nodes, 5), dtype=np.float32)
        for k in range(cfg.h_raw):
            khod = (sim.t_hours + (k + 1) * cfg.dt_hours) % 24.0
            act_seq[k] = _sample_exploration_action(sim, khod, rng, aer_l, exch_l, 0.5, 0.05, feed_l)
        y_raw, bio_raw = _fork_rollout(sim, snap, act_seq, fut_w_true, start_doy)
        y_agg = agg.aggregate_future(torch.tensor(y_raw)[None])
        do_t, tan_t, _, _ = inverse_normalize_core_state(y_agg)

        fbio = agg.aggregate_future(torch.tensor(bio_raw)[None]).to(device)
        fact = agg.aggregate_future(torch.tensor(act_seq)[None]).to(device)
        out = aqua_model(hwq, hmk, hbio, henv, hact, fbio, fenv, fact, species_id=sp)
        scenarios_out.append({
            "name": sc_name,
            "do_true": do_t[0, :, node_idx].cpu().numpy().tolist(),
            "do_pred": out["do_mean"][0, :, node_idx].cpu().numpy().tolist(),
            "tan_true": tan_t[0, :, node_idx].cpu().numpy().tolist(),
            "tan_pred": out["tan_mean"][0, :, node_idx].cpu().numpy().tolist(),
        })
    return {
        "t_h": agg.fut_end_t_h.cpu().numpy().tolist(),
        "scenarios": scenarios_out,
    }


@torch.no_grad()
def build_forecast_trace_data(
    aqua_model: AquaPEWM,
    lstm_model: Optional[torch.nn.Module],
    te: Dict[str, torch.Tensor],
    agg: MultiScaleAggregator,
    device: torch.device,
) -> dict:
    """提取留出测试集首样本的 72h 轨迹用于论文图 2 绘制。"""
    aqua_model.eval()
    k, n = 0, 0
    args = (
        te["hwq"][k:k + 1], te["hmk"][k:k + 1], te["hbio"][k:k + 1],
        te["henv"][k:k + 1], te["hact"][k:k + 1], te["fbio"][k:k + 1],
        te["fenv"][k:k + 1], te["fact"][k:k + 1],
    )
    sp = torch.zeros(1, dtype=torch.long, device=device)
    out_a = aqua_model(*args, species_id=sp)

    do_t, tan_t, ph_t, tw_t = inverse_normalize_core_state(te["y"][k:k + 1])
    sal = (te["hwq"][k:k + 1, -1:, :, 10] * 35.0).clamp(0.0, 45.0)
    nh3_t = compute_nh3_from_tan(tan_t, tw_t, ph_t, sal)

    h_do, h_tan, h_ph, _ = denormalize_core_state(out_a["head_means"], enforce_bounds=True)
    trace = {
        "t_h": agg.fut_end_t_h.cpu().numpy().tolist(),
        "do_true": do_t[0, :, n].cpu().numpy().tolist(),
        "tan_true": tan_t[0, :, n].cpu().numpy().tolist(),
        "ph_true": ph_t[0, :, n].cpu().numpy().tolist(),
        "nh3_true": nh3_t[0, :, n].cpu().numpy().tolist(),
        "do_aqua_mean": out_a["do_mean"][0, :, n].cpu().numpy().tolist(),
        "do_aqua_std": out_a["do_std"][0, :, n].cpu().numpy().tolist(),
        "tan_aqua_mean": out_a["tan_mean"][0, :, n].cpu().numpy().tolist(),
        "tan_aqua_std": out_a["tan_std"][0, :, n].cpu().numpy().tolist(),
        "ph_aqua_mean": out_a["ph_mean"][0, :, n].cpu().numpy().tolist(),
        "ph_aqua_std": out_a["ph_std"][0, :, n].cpu().numpy().tolist(),
        "nh3_aqua_mean": out_a["nh3_mean"][0, :, n].cpu().numpy().tolist(),
        "nh3_aqua_std": out_a["nh3_std"][0, :, n].cpu().numpy().tolist(),
        "do_heads": h_do[:, 0, :, n].cpu().numpy().tolist(),
        "tan_heads": h_tan[:, 0, :, n].cpu().numpy().tolist(),
        "ph_heads": h_ph[:, 0, :, n].cpu().numpy().tolist(),
        "nh3_heads": out_a["head_nh3"][:, 0, :, n].cpu().numpy().tolist(),
    }
    if lstm_model is not None:
        lstm_model.eval()
        out_l = lstm_model(*args, species_id=sp)
        trace["do_lstm_mean"] = out_l["do_mean"][0, :, n].cpu().numpy().tolist()
        trace["tan_lstm_mean"] = out_l["tan_mean"][0, :, n].cpu().numpy().tolist()
        trace["ph_lstm_mean"] = out_l["ph_mean"][0, :, n].cpu().numpy().tolist()
        trace["nh3_lstm_mean"] = out_l["nh3_mean"][0, :, n].cpu().numpy().tolist()
    return trace


def main():
    ap = argparse.ArgumentParser(description="One-Click Paper Benchmark & Ablation Runner for Aqua-PEWM")
    ap.add_argument("--topology", type=str, default="single_pond_3layer",
                    choices=["single_pond_3layer", "ras_4unit", "multi_pond_4x2"])
    ap.add_argument("--horizon-profile", type=str, default="full", choices=["full", "compact"])
    ap.add_argument("--models", type=str, default="all",
                    help="逗号分隔模型列表，或 'all' 运行全部 11 个模型")
    ap.add_argument("--days", type=float, default=30.0, help="数字孪生采集天数")
    ap.add_argument("--steps", type=int, default=160, help="所有模型完全一致的阶段一均值优化步数")
    ap.add_argument("--p2-steps", type=int, default=50, help="带不确定性头的阶段二 var_net 独立校准步数")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--bp", type=int, default=8)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--closed-loop-hours", type=float, default=0.0,
                    help=">0 时对 Aqua-PEWM / A5 / 规则基线运行闭环暴风雨安全控制对照")
    ap.add_argument("--out-dir", type=str, default="", help="输出目录（默认 results/benchmark_<topology>）")
    ap.add_argument("--quick", action="store_true",
                    help="极速冒烟档（compact 60 bins, 10 天, 20 步），用于快速验证脚本与图表生成")
    args = ap.parse_args()

    if args.quick:
        args.horizon_profile = "compact"
        args.days = 10.0
        args.steps = 20
        args.p2_steps = 10
        args.bs = 8
        args.bp = 4

    model_names = ALL_MODELS if args.models == "all" else [m.strip() for m in args.models.split(",") if m.strip()]
    out_dir = args.out_dir or os.path.join("results", f"benchmark_{args.topology}")
    os.makedirs(out_dir, exist_ok=True)

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    base_cfg = AquaWorldModelConfig(
        topology=_make_topology(args.topology),
        horizon_profile=args.horizon_profile,
    )
    agg = MultiScaleAggregator(base_cfg)

    print(f"=== Aqua-PEWM 论文批量对比实验 ===")
    print(f"拓扑={args.topology} | 视界={args.horizon_profile} (Lf={base_cfg.l_fut}) | 设备={device} | 输出={out_dir}")
    t0 = time.time()
    print(f"[1/3] 采集共享数字孪生数据集 ({args.days:.1f} 天) ...")
    data_main, data_pairs, phys = collect_simulation_dataset(
        base_cfg, agg, n_days=args.days, seed=args.seed,
        max_pairs=40 if args.quick else 120,
    )

    # 严格按时间顺序切分训练 / 测试集，防相邻窗口时间泄漏
    n_tot = len(data_main["y"])
    n_test = max(12, int(0.2 * n_tot))
    tr = {k: v[:-n_test].to(device) for k, v in data_main.items()}
    te = {k: v[-n_test:].to(device) for k, v in data_main.items()}

    n_p = len(data_pairs["yp"])
    n_p_te = max(6, int(0.25 * n_p))
    pr_tr = {k: v[:-n_p_te].to(device) for k, v in data_pairs.items()}
    pr_te = {k: v[-n_p_te:].to(device) for k, v in data_pairs.items()}
    print(f"    主集: train={len(tr['y'])}, test={len(te['y'])} | 反事实配对: train={len(pr_tr['yp'])}, test={len(pr_te['yp'])} | 耗时 {time.time()-t0:.1f}s")

    print(f"[2/3] 依次训练与评测 {len(model_names)} 个模型（steps={args.steps}）...")
    results: Dict[str, dict] = {}
    trained_cache: Dict[str, torch.nn.Module] = {}

    for m_name in model_names:
        model, train_opt = build_model_spec(m_name, base_cfg, seed=args.seed)
        tr_sec = train_single_model(
            m_name, model, train_opt, tr, pr_tr, phys, agg,
            steps=args.steps, p2_steps=args.p2_steps, bs=args.bs, bp=args.bp, lr=args.lr,
            seed=args.seed, device=device,
        )
        metrics = evaluate_model_comprehensive(model, te, pr_te, agg, device)
        metrics["train_sec"] = tr_sec

        # 可选闭环安全控制评测（对比规则基线、完整 Aqua-PEWM 与 A5 确定性消融）
        if args.closed_loop_hours > 0 and m_name in ("Aqua-PEWM", "A5_wo_Uncertainty"):
            mpc_cfg = AquaMPCConfig(
                K=32, n_iter=2,
                kappa_risk=train_opt["kappa_risk"],
                gamma_unc=train_opt["gamma_unc"],
            )
            cl = run_closed_loop(
                model, model.cfg, mpc_cfg, n_hours=args.closed_loop_hours,
                seed=args.seed + 777, device=str(device), use_mppi=True,
            )
            metrics.update({f"cl_{k}": v for k, v in cl.items()})

        results[m_name] = metrics
        if m_name in ("Aqua-PEWM", "LSTM"):
            trained_cache[m_name] = model.cpu()
        print(
            f"  [{m_name:20s}] DO(6/24/72h)={metrics['rmse_do_0_6h']:.3f}/{metrics['rmse_do_6_24h']:.3f}/{metrics['rmse_do_24_72h']:.3f} "
            f"| CF ΔDO={metrics['cf_do_rmse']:.3f} (R²={metrics['cf_do_r2']:+.2f}) "
            f"| Mono={metrics['mono_avg_pct']:.1f}% | |ΔNH3|={metrics['chem_max_err']:.1e} "
            f"| {tr_sec:.1f}s",
            flush=True,
        )

    # 规则基线闭环对照
    closed_loop_rule = None
    if args.closed_loop_hours > 0 and "Aqua-PEWM" in trained_cache:
        closed_loop_rule = run_closed_loop(
            trained_cache["Aqua-PEWM"], base_cfg, AquaMPCConfig(K=16, n_iter=1),
            n_hours=args.closed_loop_hours, seed=args.seed + 777, device="cpu", use_mppi=False,
        )
        print(f"  [Rule-Baseline CL    ] {closed_loop_rule}")

    print(f"[3/3] 导出 JSON / CSV / LaTeX 表格与 4 张高清论文插图 -> {out_dir}")
    forecast_trace = None
    cf_scenarios = None
    if "Aqua-PEWM" in trained_cache:
        aqua_m = trained_cache["Aqua-PEWM"].to(device)
        lstm_m = trained_cache["LSTM"].to(device) if "LSTM" in trained_cache else None
        forecast_trace = build_forecast_trace_data(aqua_m, lstm_m, te, agg, device)
        cf_scenarios = build_counterfactual_figure_data(aqua_m, base_cfg, agg, device, seed=args.seed + 500)

    # 保存 JSON
    blob = {
        "meta": vars(args),
        "metrics": results,
        "closed_loop_rule": closed_loop_rule,
        "forecast_trace": forecast_trace,
        "cf_scenarios": cf_scenarios,
    }
    with open(os.path.join(out_dir, "benchmark_results.json"), "w", encoding="utf-8") as f:
        json.dump(blob, f, ensure_ascii=False, indent=2)

    # 保存 CSV 汇总表
    csv_path = os.path.join(out_dir, "benchmark_summary.csv")
    all_keys = list(next(iter(results.values())).keys())
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["model"] + all_keys)
        for m_name, m_dict in results.items():
            writer.writerow([m_name] + [m_dict.get(k, "") for k in all_keys])

    # 生成 LaTeX 表格与 4 张论文图
    generate_all_paper_artifacts(results, out_dir, forecast_trace=forecast_trace, cf_scenarios=cf_scenarios)
    print(f"完成！总耗时 {time.time() - t0:.1f}s。所有图表与 LaTeX 表格已输出至: {out_dir}")


if __name__ == "__main__":
    main()

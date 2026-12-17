# -*- coding: utf-8 -*-
"""不确定性感知安全分组 MPPI 控制器（SafeAquaMPPI）。

对应《Aqua_PEWM_技术方案.md》§7，风险感知分组 MPPI 控制器核心机制：
- ESS 反馈二分自适应温度（保证最大单样本权重解析上界与跨尺度稳定性）
- 几何噪声退火 + AR(1) 时间相关色噪声采样
- 多时间尺度低秩控制节点展开矩阵 M_ctrl（增氧/水泵/换水/排污分段样条 + 餐次稀疏投喂槽）
- 非对称机会约束安全代价（DO_lcb 双层缺氧防线、NH3_ucb 红线、pH/温差冲击护栏、分时电价能耗）
- 执行层安全护栏（OOD 认知不确定性安全回退盾 + 首步变化率限幅 + 增氧最小驻留时间保护）
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch

from .config import AquaMPCConfig, AquaWorldModelConfig
from .model import AquaPEWM
from .temporal_align import MultiScaleAggregator


def _linear_interp_basis(t_eval: torch.Tensor, n_knots: int) -> torch.Tensor:
    """在非均匀时间轴 t_eval (Lf,) 上构造 n_knots 个分段线性插值基函数矩阵 (Lf, n_knots)。"""
    Lf = t_eval.numel()
    t_min, t_max = float(t_eval[0]), float(t_eval[-1])
    # 非均匀节点分布：前 24h 更密，后 48h 较疏（平方根映射自然贴合多尺度网格）
    u = torch.linspace(0.0, 1.0, n_knots) ** 1.4
    knots = t_min + u * (t_max - t_min)

    W = torch.zeros(Lf, n_knots, dtype=torch.float32)
    for l in range(Lf):
        tl = t_eval[l]
        idx = int(torch.searchsorted(knots, tl, right=True).item()) - 1
        idx = max(0, min(idx, n_knots - 2))
        t0, t1 = float(knots[idx]), float(knots[idx + 1])
        w = (float(tl) - t0) / max(t1 - t0, 1e-6)
        w = max(0.0, min(1.0, w))
        W[l, idx] = 1.0 - w
        W[l, idx + 1] = w
    return W


class SafeAquaMPPI:
    """面向 72h 水产安全控制的低秩风险感知 MPPI 控制器。"""

    def __init__(
        self,
        model: AquaPEWM,
        mpc_cfg: AquaMPCConfig = AquaMPCConfig(),
        wm_cfg: Optional[AquaWorldModelConfig] = None,
    ):
        self.model = model
        self.mcfg = mpc_cfg
        self.wcfg = wm_cfg if wm_cfg is not None else model.cfg
        self.agg = MultiScaleAggregator(self.wcfg)

        Lf = self.wcfg.l_fut
        t_mid = self.agg.fut_mid_t_h                                # (Lf,) 小时

        # 构造连续设备的时间基函数（增氧/水泵/换水/排污）
        self.W_aer = _linear_interp_basis(t_mid, mpc_cfg.n_aer_knots)
        self.W_pump = _linear_interp_basis(t_mid, mpc_cfg.n_pump_knots)
        self.W_exch = _linear_interp_basis(t_mid, mpc_cfg.n_exch_knots)
        self.W_drain = _linear_interp_basis(t_mid, mpc_cfg.n_drain_knots)

        # 空间通道映射掩码（仅对配置对应设备的节点施加动作）
        topo = self.wcfg.topology
        self.aer_node_mask = torch.tensor(topo.is_aerated, dtype=torch.float32)
        self.culture_node_mask = torch.tensor(topo.is_culture, dtype=torch.float32)
        self.intake_node_mask = torch.tensor(topo.is_intake, dtype=torch.float32)
        self.sediment_node_mask = torch.tensor(topo.is_sediment, dtype=torch.float32)
        self.all_node_mask = torch.ones(topo.n_nodes, dtype=torch.float32)

        # 控制参数段索引布局（不含按当日时刻动态生成的餐次向量）
        self.n_meals = 3 * len(mpc_cfg.meal_hours_per_day)          # 72h = 3 天餐次数
        self.seg_sizes = [
            mpc_cfg.n_aer_knots,
            self.n_meals,
            mpc_cfg.n_exch_knots,
            mpc_cfg.n_pump_knots,
            mpc_cfg.n_drain_knots,
        ]
        self.opt_dim = sum(self.seg_sizes)

        # 状态记忆（热启动 & 执行器最小驻留保护）
        self.theta_warm: Optional[torch.Tensor] = None
        self.last_exec_act: Optional[torch.Tensor] = None           # (N, 5)
        self.aer_dwell_counter: int = mpc_cfg.min_dwell_steps
        self.last_aer_on: bool = False

    def reset_state(self) -> None:
        self.theta_warm = None
        self.last_exec_act = None
        self.aer_dwell_counter = self.mcfg.min_dwell_steps
        self.last_aer_on = False

    def _build_meal_basis(self, current_hour_of_day: float, device: torch.device) -> torch.Tensor:
        """按当前时刻动态构造未来 72h 餐次投喂基函数 W_feed (Lf, n_meals)。"""
        t_start = (self.agg.fut_end_t_h - self.agg.fut_dt_h).to(device)
        t_end = self.agg.fut_end_t_h.to(device)
        Lf = self.wcfg.l_fut

        # 收集未来 72h 内按顺序出现的餐次起止时刻
        meal_starts = []
        for day in range(4):
            for mh in self.mcfg.meal_hours_per_day:
                rel = day * 24.0 + mh - current_hour_of_day
                if -self.mcfg.meal_duration_h < rel < self.wcfg.horizon_hours:
                    meal_starts.append(max(0.0, rel))
        meal_starts = meal_starts[: self.n_meals]
        while len(meal_starts) < self.n_meals:
            meal_starts.append(self.wcfg.horizon_hours + 10.0)      # 占位无效餐次

        W = torch.zeros(Lf, self.n_meals, device=device)
        dur = self.mcfg.meal_duration_h
        for mi, ms in enumerate(meal_starts):
            me = ms + dur
            overlap = (torch.minimum(t_end, torch.tensor(me, device=device))
                       - torch.maximum(t_start, torch.tensor(ms, device=device))).clamp_min(0.0)
            W[:, mi] = overlap / self.agg.fut_dt_h.to(device).clamp_min(1e-6)
        return W

    def _decode_thetas_to_actions(
        self,
        thetas: torch.Tensor,
        W_feed: torch.Tensor,
    ) -> torch.Tensor:
        """将低秩优化向量 thetas (K, opt_dim) 展开为完整动作张量 (K, Lf, N, 5)。"""
        device = thetas.device
        K = thetas.shape[0]
        Lf, N = self.wcfg.l_fut, self.wcfg.n_nodes
        th = thetas.clamp(0.0, 1.0)

        s0, s1, s2, s3, s4 = self.seg_sizes
        c0 = 0
        th_aer = th[:, c0: c0 + s0]; c0 += s0
        th_feed = th[:, c0: c0 + s1]; c0 += s1
        th_exch = th[:, c0: c0 + s2]; c0 += s2
        th_pump = th[:, c0: c0 + s3]; c0 += s3
        th_drain = th[:, c0: c0 + s4]

        u_aer_t = th_aer @ self.W_aer.to(device).T                  # (K, Lf)
        u_feed_t = th_feed @ W_feed.T
        u_exch_t = th_exch @ self.W_exch.to(device).T
        u_pump_t = th_pump @ self.W_pump.to(device).T
        u_drain_t = th_drain @ self.W_drain.to(device).T

        acts = torch.zeros(K, Lf, N, 5, device=device)
        acts[..., 0] = u_aer_t.unsqueeze(-1) * self.aer_node_mask.to(device).view(1, 1, N)
        acts[..., 1] = u_feed_t.unsqueeze(-1) * self.culture_node_mask.to(device).view(1, 1, N)
        acts[..., 2] = u_exch_t.unsqueeze(-1) * self.intake_node_mask.to(device).view(1, 1, N)
        acts[..., 3] = u_pump_t.unsqueeze(-1) * self.all_node_mask.to(device).view(1, 1, N)
        acts[..., 4] = u_drain_t.unsqueeze(-1) * self.sediment_node_mask.to(device).view(1, 1, N)
        return acts.clamp(0.0, 1.0)

    def _colored_noise(self, K: int, beta: float, device: torch.device) -> torch.Tensor:
        """对各控制通道独立生成沿节点轴时间相关的 AR(1) 色噪声 (K, opt_dim)。"""
        eps = torch.randn(K, self.opt_dim, device=device)
        out = eps.clone()
        c0 = 0
        for seg_len in self.seg_sizes:
            seg = out[:, c0: c0 + seg_len]
            for t in range(1, seg_len):
                seg[:, t] = beta * seg[:, t - 1] + (1.0 - beta) * seg[:, t]
            out[:, c0: c0 + seg_len] = seg
            c0 += seg_len
        return out

    @staticmethod
    def _ess_of_lambda(cost: torch.Tensor, lam: float) -> float:
        w = torch.softmax(-cost / lam, dim=0)
        return float(1.0 / (w * w).sum())

    def _solve_lambda_for_ess(
        self, cost: torch.Tensor, target_ess: float, c_std: float, steps: int = 30
    ) -> float:
        """二分求 λ 使 ESS(λ) ≈ target_ess。"""
        K = float(cost.numel())
        target = min(max(target_ess, 1.0), K)
        if c_std < 1e-12:
            return 1.0
        lo, hi = c_std * 1e-3, c_std * 1e3
        for _ in range(8):
            if self._ess_of_lambda(cost, lo) <= target:
                break
            lo *= 1e-2
        for _ in range(8):
            if self._ess_of_lambda(cost, hi) >= target:
                break
            hi *= 1e2
        for _ in range(steps):
            mid = math.sqrt(lo * hi)
            if self._ess_of_lambda(cost, mid) < target:
                lo = mid
            else:
                hi = mid
        return math.sqrt(lo * hi)

    def _evaluate_risk_cost(
        self,
        out: Dict[str, torch.Tensor],
        acts: torch.Tensor,
        a_ref: torch.Tensor,
        current_hour_of_day: float,
    ) -> torch.Tensor:
        """计算 K 条候选轨迹的风险敏感安全与经济综合代价 (K,)。"""
        mc = self.mcfg
        device = acts.device
        dt_h = self.agg.fut_dt_h.to(device).view(1, -1, 1)          # (1, Lf, 1)
        # 仅对含活体鱼虾的节点施加生物安全约束
        bio_mask = self.culture_node_mask.to(device).view(1, 1, -1)
        bio_denom = bio_mask.sum().clamp_min(1.0)

        # 1. 保守机会约束边界（LCB / UCB）
        do_lcb = out["do_mean"] - mc.kappa_risk * out["do_std"]
        nh3_ucb = out["nh3_mean"] + mc.kappa_risk * out["nh3_std"]
        ph_m = out["ph_mean"]
        tw_m = out["tw_mean"]

        # 时间权重：近 6h 安全最高优先级，远期平稳递减
        t_h = self.agg.fut_mid_t_h.to(device)
        w_t = torch.where(t_h <= 6.0, 2.0, torch.where(t_h <= 24.0, 1.2, 0.7)).view(1, -1, 1)
        w_t_dt = (w_t * dt_h) / (w_t * dt_h).sum()

        # 溶氧双层非对称安全防线
        do_soft_viol = torch.relu(mc.do_target - do_lcb) ** 2
        do_crit_viol = torch.relu(mc.do_crit - do_lcb) ** 2
        j_do = (
            mc.w_do_soft * (do_soft_viol * bio_mask * w_t_dt).sum(dim=(1, 2))
            + mc.w_do_crit * (do_crit_viol * bio_mask * w_t_dt).sum(dim=(1, 2))
        ) / bio_denom

        # 非离子氨红线（按相对阈值归一化平方惩罚）
        nh3_viol = (torch.relu(nh3_ucb - mc.nh3_max) / max(mc.nh3_max, 1e-4)) ** 2
        j_nh3 = mc.w_nh3 * (nh3_viol * bio_mask * w_t_dt).sum(dim=(1, 2)) / bio_denom

        # pH 越界与温差冲击护栏
        ph_viol = (torch.relu(mc.ph_min - ph_m) + torch.relu(ph_m - mc.ph_max)) ** 2
        j_ph = mc.w_ph * (ph_viol * bio_mask * w_t_dt).sum(dim=(1, 2)) / bio_denom

        dtw_rate = (tw_m[:, 1:] - tw_m[:, :-1]).abs() / dt_h[:, 1:].clamp_min(1e-3)
        tw_shock = torch.relu(dtw_rate - mc.max_temp_rate_c_per_h) ** 2
        j_tw = mc.w_temp_shock * (tw_shock * bio_mask).mean(dim=(1, 2))

        # 2. 分时电价能耗成本（夜间 23:00–07:00 谷电 0.55，日间峰电 1.15）
        hod = (current_hour_of_day + t_h) % 24.0
        tariff = torch.where((hod >= 23.0) | (hod < 7.0), 0.55, 1.15).view(1, -1)
        p_aer = acts[..., 0].mean(dim=-1) * mc.aerator_power_kw
        p_pump = acts[..., 3].mean(dim=-1) * mc.pump_power_kw
        kwh = ((p_aer + p_pump) * tariff * dt_h.squeeze(-1)).sum(dim=1)
        j_energy = mc.w_energy * (kwh / 72.0)

        # 3. 换水成本
        j_water = mc.w_water * (acts[..., 2].mean(dim=-1) * dt_h.squeeze(-1)).sum(dim=1) / 72.0

        # 4. 安全条件下的有效摄食生长激励（低溶氧时强行投喂不给正向激励）
        safe_feed_gate = torch.sigmoid(2.5 * (do_lcb - mc.do_target))
        eff_feed = (acts[..., 1] * safe_feed_gate * bio_mask * dt_h).sum(dim=(1, 2)) / (bio_denom * 6.0)
        j_feed = -mc.w_feed_reward * eff_feed

        # 5. 平滑性、信任域与认知不确定性风险厌恶
        j_smooth = mc.w_smooth * ((acts[:, 1:] - acts[:, :-1]) ** 2).mean(dim=(1, 2, 3))
        j_trust = mc.w_trust * ((acts - a_ref.view(1, 1, self.wcfg.n_nodes, 5)) ** 2).mean(dim=(1, 2, 3))
        j_unc = mc.gamma_unc * (out["epistemic"].mean(dim=-1) * w_t_dt).sum(dim=(1, 2))

        return j_do + j_nh3 + j_ph + j_tw + j_energy + j_water + j_feed + j_smooth + j_trust + j_unc

    @torch.no_grad()
    def plan(
        self,
        hist_wq: torch.Tensor,
        hist_wq_mask: torch.Tensor,
        hist_bio: torch.Tensor,
        hist_env: torch.Tensor,
        hist_act: torch.Tensor,
        fut_bio: torch.Tensor,
        fut_env: torch.Tensor,
        species_id: Optional[torch.Tensor] = None,
        current_hour_of_day: float = 6.0,
        a_ref: Optional[torch.Tensor] = None,
        use_shield: bool = True,
    ) -> Tuple[torch.Tensor, Dict]:
        """执行安全 MPPI 滚动优化，返回首步安全执行动作 (N, 5) 与详尽诊断信息。

        输入 batch 维度须为 1（当前单塘/单系统状态）。
        """
        mc = self.mcfg
        device = hist_wq.device
        K = mc.K
        N = self.wcfg.n_nodes

        if a_ref is None:
            a_ref = torch.tensor([0.5, 0.3, 0.05, 0.4, 0.05], device=device).view(1, 5).expand(N, 5)
        else:
            a_ref = a_ref.to(device)

        W_feed = self._build_meal_basis(current_hour_of_day, device)

        if self.theta_warm is None:
            # 以温和参考工况初始化低秩控制中心
            theta = torch.full((self.opt_dim,), 0.35, device=device)
        else:
            theta = self.theta_warm.to(device).clone()

        # 扩展上下文至 K 条候选样本，单次前向并行推演
        hwq_k = hist_wq.expand(K, -1, -1, -1)
        hmk_k = hist_wq_mask.expand(K, -1, -1, -1)
        hbio_k = hist_bio.expand(K, -1, -1, -1)
        henv_k = hist_env.expand(K, -1, -1, -1)
        hact_k = hist_act.expand(K, -1, -1, -1)
        fbio_k = fut_bio.expand(K, -1, -1, -1)
        fenv_k = fut_env.expand(K, -1, -1, -1)
        sp_k = None if species_id is None else species_id.expand(K, *species_id.shape[1:])

        cost_trace, ess_trace, lam_trace = [], [], []
        last_out = None

        for it in range(mc.n_iter):
            frac = it / max(mc.n_iter - 1, 1) if mc.n_iter > 1 else 1.0
            sigma = mc.noise_init * ((mc.noise_final / mc.noise_init) ** frac)
            noise = self._colored_noise(K, mc.colored_noise_beta, device)
            thetas = (theta.unsqueeze(0) + sigma * noise).clamp(0.0, 1.0)
            acts = self._decode_thetas_to_actions(thetas, W_feed)

            out = self.model(
                hwq_k, hmk_k, hbio_k, henv_k, hact_k, fbio_k, fenv_k, acts,
                species_id=sp_k,
            )
            last_out = out
            cost = self._evaluate_risk_cost(out, acts, a_ref, current_hour_of_day)

            c_std = float(cost.std().item())
            if mc.temp_mode == "ess":
                lam = self._solve_lambda_for_ess(cost, mc.target_ess, c_std, mc.ess_bisect_steps)
            elif mc.temp_mode == "alpha":
                lam = mc.temp_alpha * c_std
            else:
                lam = mc.temperature
            lam = max(lam, 1e-8)

            w = torch.softmax(-cost / lam, dim=0)
            theta = (w.unsqueeze(-1) * thetas).sum(dim=0).clamp(0.0, 1.0)

            w_d = w.detach().clamp_min(1e-12)
            cost_trace.append(float(cost.min().item()))
            ess_trace.append(float(1.0 / (w_d * w_d).sum().item()))
            lam_trace.append(lam)

        # 保存热启动
        self.theta_warm = theta.detach().cpu()

        # 对最终选定动作序列做单样本前向，校验安全护栏（Safety Shield）
        best_acts = self._decode_thetas_to_actions(theta.unsqueeze(0), W_feed)  # (1, Lf, N, 5)
        best_out = self.model(
            hist_wq, hist_wq_mask, hist_bio, hist_env, hist_act, fut_bio, fut_env, best_acts,
            species_id=species_id,
        )
        a0 = best_acts[0, 0].clone()                                # (N, 5)

        # 检查前 6h 安全与 OOD 认知不确定性
        t_h = self.agg.fut_mid_t_h.to(device)
        near_mask = t_h <= 6.0
        bio_idx = self.culture_node_mask.to(device) > 0.5
        epi_do_6h = float(best_out["do_epi_std"][0, near_mask][:, bio_idx].mean().item())
        min_do_lcb_6h = float(
            (best_out["do_mean"] - mc.kappa_risk * best_out["do_std"])[0, near_mask][:, bio_idx].min().item()
        )
        max_nh3_ucb_24h = float(
            (best_out["nh3_mean"] + mc.kappa_risk * best_out["nh3_std"])[0, t_h <= 24.0][:, bio_idx].max().item()
        )

        shield_triggered = False
        shield_reason = ""
        if use_shield:
            if epi_do_6h > mc.ood_epi_do_std:
                shield_triggered = True
                shield_reason = f"OOD_epistemic_DO({epi_do_6h:.2f}>{mc.ood_epi_do_std})"
            elif min_do_lcb_6h < mc.do_crit:
                shield_triggered = True
                shield_reason = f"DO_LCB_crit({min_do_lcb_6h:.2f}<{mc.do_crit})"

        if shield_triggered:
            a0[:, 0] = self.aer_node_mask.to(device) * mc.fallback_aer_level
            a0[:, 1] = 0.0                                          # 紧急状态暂停投喂

        # 执行层保护：首步斜率限幅 + 增氧最小启停驻留时间
        if self.last_exec_act is not None and not shield_triggered:
            prev = self.last_exec_act.to(device)
            a0[:, 0] = prev[:, 0] + (a0[:, 0] - prev[:, 0]).clamp(-mc.exec_du_cap, mc.exec_du_cap)
            aer_on = bool(a0[:, 0].mean().item() > 0.15)
            if aer_on != self.last_aer_on and self.aer_dwell_counter < mc.min_dwell_steps:
                a0[:, 0] = prev[:, 0]                               # 未达最小驻留时间，维持原启停态
                self.aer_dwell_counter += 1
            else:
                if aer_on != self.last_aer_on:
                    self.aer_dwell_counter = 1
                    self.last_aer_on = aer_on
                else:
                    self.aer_dwell_counter += 1
        else:
            self.last_aer_on = bool(a0[:, 0].mean().item() > 0.15)
            self.aer_dwell_counter = 1

        a0 = a0.clamp(0.0, 1.0)
        self.last_exec_act = a0.detach().cpu()

        diag = {
            "cost_trace": cost_trace,
            "ess_trace": ess_trace,
            "lambda_trace": lam_trace,
            "epi_do_6h": epi_do_6h,
            "min_do_lcb_6h": min_do_lcb_6h,
            "max_nh3_ucb_24h": max_nh3_ucb_24h,
            "shield_triggered": shield_triggered,
            "shield_reason": shield_reason,
            "planned_traj": best_out,
        }
        return a0.cpu(), diag

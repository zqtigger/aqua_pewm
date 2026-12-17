# -*- coding: utf-8 -*-
"""水体物理输运注意力偏置矩阵 B_aqua 与时空因果掩码。

对应《Aqua_PEWM_技术方案.md》§4.2–§4.3：
- 垂向混合（对称 + 动态热分层调制）与重力沉降（非对称：下层关注上层）
- 水平与循环水流平流偏置（沿有向水力图最短路径衰减）
- 溶解氧传质与耗氧耦合偏置（产氧/增氧节点 <-> 养殖/底泥耗氧节点）
- 氨氮转化与换水耦合偏置（养殖排泄/底泥矿化 <-> 生化滤池/换水口）
- 多头可学习非负通道权重 + 对数时间距离衰减 + 严格历史/未来因果掩码
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import AquaWorldModelConfig, TopologyConfig
from .temporal_align import MultiScaleAggregator


def _shortest_directed_hops(flow: torch.Tensor) -> torch.Tensor:
    """Floyd-Warshall 计算有向水力图上 j -> i 的最短跳数矩阵 dist[i, j]。"""
    N = flow.shape[0]
    inf = 1e6
    dist = torch.full((N, N), inf, dtype=torch.float32)
    for i in range(N):
        dist[i, i] = 0.0
        for j in range(N):
            if i != j and flow[i, j] > 0.0:
                dist[i, j] = 1.0
    for k in range(N):
        dist = torch.minimum(dist, dist[:, k:k + 1] + dist[k:k + 1, :])
    return dist


def build_aquatic_prior_matrices(
    topo: TopologyConfig,
    lambda_z: float = 1.0,
    lambda_settle: float = 1.2,
    eta_settle: float = 0.8,
    lambda_adv: float = 0.5,
    lambda_hyd: float = 0.6,
) -> dict[str, torch.Tensor]:
    """根据拓扑图构造水体物理先验空间矩阵，每个矩阵形状均为 (N, N)，行=Query，列=Key。"""
    N = topo.n_nodes
    depths = topo.depths_m
    ponds = topo.pond_ids
    flow = torch.tensor(topo.flow_rates, dtype=torch.float32)    # flow[i, j] = q_{j->i}
    dist_dir = _shortest_directed_hops(flow)                     # j -> i 有向跳数
    dist_undir = torch.minimum(dist_dir, dist_dir.T)             # 无向水力距离

    g_vert_sym = torch.zeros(N, N)
    g_vert_settle = torch.zeros(N, N)
    g_adv = torch.zeros(N, N)
    g_o2 = torch.zeros(N, N)
    g_tan = torch.zeros(N, N)

    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            # 1. 同池垂向混合与重力沉降
            if ponds[i] == ponds[j]:
                dz = abs(depths[i] - depths[j])
                g_vert_sym[i, j] = math.exp(-dz / lambda_z)
                if depths[i] > depths[j]:                        # 下层 i 受上层 j 沉降驱动
                    g_vert_settle[i, j] = eta_settle * math.exp(-dz / lambda_settle)

            # 2. 有向水流平流（下游 i 关注上游 j）
            if dist_dir[i, j] < 1e5:
                # 若直接相连用 log(1+q)，多跳取路径首步流量等效衰减
                q_eff = float(flow[i, j]) if dist_dir[i, j] == 1.0 else float(flow[i].max().item())
                g_adv[i, j] = math.log1p(max(q_eff, 0.1)) * math.exp(-lambda_adv * (float(dist_dir[i, j]) - 1.0))

            # 3. 溶解氧传质与耗氧耦合
            d_h = float(dist_undir[i, j]) if dist_undir[i, j] < 1e5 else 5.0
            decay_h = math.exp(-lambda_hyd * max(d_h - 1.0, 0.0))
            if topo.is_aerated[j] or topo.is_surface[j]:
                g_o2[i, j] += 1.0 * decay_h
            if topo.is_culture[j] or topo.is_sediment[j]:
                g_o2[i, j] += 0.5 * decay_h

            # 4. 氨氮转化与换水耦合
            is_n_source_j = bool(topo.is_culture[j] or topo.is_sediment[j])
            is_n_sink_j = bool(topo.is_biofilter[j] or topo.is_intake[j])
            is_n_sink_i = bool(topo.is_biofilter[i] or topo.is_culture[i])
            if is_n_source_j and is_n_sink_i:
                g_tan[i, j] += 0.8 * decay_h
            if is_n_sink_j and topo.is_culture[i]:
                g_tan[i, j] += 1.0 * decay_h

    # 归一化各矩阵至 [0, 1]，确保多头通道权重具备可比尺度
    def _norm(m: torch.Tensor) -> torch.Tensor:
        mx = m.max()
        return m / mx if mx > 1e-6 else m

    return {
        "vert_sym": _norm(g_vert_sym),
        "vert_settle": _norm(g_vert_settle),
        "adv": _norm(g_adv),
        "o2": _norm(g_o2),
        "tan": _norm(g_tan),
    }


class AquaticTransportAttentionBias(nn.Module):
    """将四通道水体物理先验 + 对数时间衰减 + 时空因果掩码合成多头加性偏置。"""

    def __init__(self, cfg: AquaWorldModelConfig, agg: MultiScaleAggregator):
        super().__init__()
        self.cfg = cfg
        N = cfg.n_nodes
        Lh, Lf = cfg.l_hist, cfg.l_fut
        T = Lh + Lf
        H_attn = cfg.n_attn_heads

        priors = build_aquatic_prior_matrices(cfg.topology)
        self.register_buffer("g_vert_sym", priors["vert_sym"])
        self.register_buffer("g_vert_settle", priors["vert_settle"])
        self.register_buffer("g_adv", priors["adv"])
        self.register_buffer("g_o2", priors["o2"])
        self.register_buffer("g_tan", priors["tan"])

        # ---- 时空因果掩码 (T*N, T*N) ----
        slice_mask = torch.full((T, T), float("-inf"))
        for s in range(Lh):
            slice_mask[s, : s + 1] = 0.0                         # 历史严格因果
        for l in range(Lf):
            slice_mask[Lh + l, :Lh] = 0.0                        # 未来可见全部历史
            if cfg.future_causal:
                slice_mask[Lh + l, Lh: Lh + l + 1] = 0.0         # 未来因果注意力（默认）
            else:
                slice_mask[Lh + l, Lh + l] = 0.0                 # 对角消融模式
        causal_mask = slice_mask.repeat_interleave(N, 0).repeat_interleave(N, 1)
        self.register_buffer("causal_mask", causal_mask)

        # ---- 成对对数时间距离 log(1 + |t_q - t_k| / tau_attn) ----
        t_all = agg.all_token_times_h()                          # (T,)
        t_tok = t_all.repeat_interleave(N)                       # (T*N,)
        dt_pair = (t_tok.unsqueeze(1) - t_tok.unsqueeze(0)).abs()
        log_dt = torch.log1p(dt_pair / 6.0)                      # 参考尺度 6h
        self.register_buffer("log_dt", log_dt)

        # ---- 多头可学习物理先验权重（softplus 保证非负，头间鲜明物理专精初始化）----
        # 通道顺序：[vert, adv, o2, tan]
        init_w = torch.full((H_attn, 4), -1.2)
        for m in range(H_attn):
            init_w[m, m % 4] = 1.2                               # 每两个头专精一类物理输运通道
        self.head_channel_logits = nn.Parameter(init_w)
        # 多头时间衰减系数（从快速响应头到长周期记忆头梯度初始化）
        init_beta = torch.linspace(-1.8, -0.2, H_attn)
        self.head_time_logits = nn.Parameter(init_beta)

        # ---- 动态热分层门控参数 γ_mix = sigmoid(a0 + a1*u_mix - a2*dT_vert) ----
        self.strat_a0 = nn.Parameter(torch.tensor(0.5))
        self.strat_a1 = nn.Parameter(torch.tensor(2.0))
        self.strat_a2 = nn.Parameter(torch.tensor(0.6))

    def forward(
        self,
        batch_size: int,
        dT_vert: Optional[torch.Tensor] = None,
        u_mix: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """返回 (B, H_attn, S, S) 的加性注意力偏置张量（可直接送入 PyTorch SDPA）。"""
        T = self.cfg.l_eff
        H_attn = self.cfg.n_attn_heads
        S = T * self.cfg.n_nodes

        # 1. 时间衰减偏置 (H_attn, S, S)
        betas = F.softplus(self.head_time_logits).view(H_attn, 1, 1)
        time_bias = -betas * self.log_dt.unsqueeze(0)

        if not self.cfg.use_phys_bias:
            # 消融 A1：仅保留因果掩码与时间衰减
            bias = time_bias.unsqueeze(0).expand(batch_size, -1, -1, -1)
            return torch.where(
                torch.isinf(self.causal_mask).view(1, 1, S, S),
                self.causal_mask.view(1, 1, S, S),
                bias,
            )

        # 2. 空间四通道物理偏置
        w = F.softplus(self.head_channel_logits)                 # (H_attn, 4)
        if self.cfg.use_dynamic_strat and (dT_vert is not None) and (u_mix is not None):
            # dT_vert, u_mix: (B,) 标量物理态
            gamma_mix = torch.sigmoid(
                self.strat_a0
                + F.softplus(self.strat_a1) * u_mix
                - F.softplus(self.strat_a2) * dT_vert.clamp_min(0.0)
            ).view(batch_size, 1, 1)                             # (B, 1, 1)
            g_vert = gamma_mix * self.g_vert_sym.unsqueeze(0) + self.g_vert_settle.unsqueeze(0)
            # (B, 4, N, N)
            g_stack = torch.stack([
                g_vert,
                self.g_adv.unsqueeze(0).expand(batch_size, -1, -1),
                self.g_o2.unsqueeze(0).expand(batch_size, -1, -1),
                self.g_tan.unsqueeze(0).expand(batch_size, -1, -1),
            ], dim=1)
            # (B, H_attn, N, N)
            spatial_node = torch.einsum("mc,bcij->bmij", w, g_stack)
            spatial_full = spatial_node.repeat(1, 1, T, T)       # (B, H_attn, S, S)
        else:
            g_vert = self.g_vert_sym + self.g_vert_settle
            g_stack = torch.stack([g_vert, self.g_adv, self.g_o2, self.g_tan], dim=0)  # (4, N, N)
            spatial_node = torch.einsum("mc,cij->mij", w, g_stack)                     # (H_attn, N, N)
            spatial_full = spatial_node.repeat(1, T, T).unsqueeze(0).expand(batch_size, -1, -1, -1)

        total = spatial_full + time_bias.unsqueeze(0)
        mask_4d = self.causal_mask.view(1, 1, S, S)
        return torch.where(torch.isinf(mask_4d), mask_4d, total)

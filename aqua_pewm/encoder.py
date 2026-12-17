# -*- coding: utf-8 -*-
"""WaterStateEncoder：四类语义 Token 编码与节点内跨类别自注意力融合器。

对应《Aqua_PEWM_技术方案.md》§3：
- 四类独立模态：水质 (WQ + 缺失掩码)、养殖生物 (BIO + 品种嵌入)、环境气象 (ENV)、控制动作 (ACT 含累计与多时滞投喂核)
- 节点内 4-Token 轻量跨类别自注意力 + 门控聚合 -> 统一时空节点 Token (B, L, N, d)
- 历史末端三尺度投喂滞后记忆无缝承接至未来查询窗口，保障跨越 t=0 的代谢动力学连续性
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import AquaWorldModelConfig
from .physics_eq import compute_action_features


class ContinuousTimeEncoding(nn.Module):
    """基于多频傅里叶特征的连续时间编码，原生兼容非均匀多尺度时间片 (t_mid, dt)。"""

    def __init__(self, d_model: int, n_freqs: int = 8):
        super().__init__()
        freqs = torch.logspace(-1.5, 1.0, n_freqs)   # 覆盖 0.1h ~ 72h 周期尺度
        self.register_buffer("freqs", freqs)
        in_dim = 2 * n_freqs + 2                     # sin/cos(t) + [t/72, log(1+dt)]
        self.proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, t_h: torch.Tensor, dt_h: torch.Tensor) -> torch.Tensor:
        """t_h, dt_h: (L,) 小时 -> 返回 (L, d_model)。"""
        ang = t_h.unsqueeze(-1) * self.freqs.unsqueeze(0) * (2.0 * math.pi / 24.0)
        feat = torch.cat([
            torch.sin(ang),
            torch.cos(ang),
            (t_h / 72.0).unsqueeze(-1),
            torch.log1p(dt_h).unsqueeze(-1),
        ], dim=-1)
        return self.proj(feat)


class WaterStateEncoder(nn.Module):
    """四类语义 Token 编码 + 节点内跨类别注意力融合器。"""

    def __init__(self, cfg: AquaWorldModelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        # 1. 四类模态独立编码器
        self.wq_proj = nn.Sequential(
            nn.Linear(cfg.wq_dim + cfg.wq_mask_dim, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.species_emb = nn.Embedding(cfg.n_species, cfg.d_species_emb)
        self.bio_proj = nn.Sequential(
            nn.Linear(cfg.bio_dim + cfg.d_species_emb, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.env_proj = nn.Sequential(
            nn.Linear(cfg.env_dim, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.act_proj = nn.Sequential(
            nn.Linear(cfg.act_in_dim, d),
            nn.GELU(),
            nn.Linear(d, d),
        )

        # 2. 模态类型嵌入、空间节点嵌入、未来水质查询基向量、连续时间编码
        self.mod_emb = nn.Parameter(torch.randn(4, d) * 0.02)
        self.node_emb = nn.Embedding(cfg.n_nodes, d)
        self.fut_wq_query = nn.Parameter(torch.randn(1, 1, cfg.n_nodes, d) * 0.02)
        self.time_enc = ContinuousTimeEncoding(d)

        # 3. 节点内 4-Token 跨类别自注意力层（仅在长度 4 上计算，开销极低）
        self.modal_ln1 = nn.LayerNorm(d)
        self.modal_attn = nn.MultiheadAttention(
            d, cfg.modal_attn_heads, dropout=cfg.dropout, batch_first=True
        )
        self.modal_ln2 = nn.LayerNorm(d)
        self.modal_ffn = nn.Sequential(
            nn.Linear(d, d * 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d * 2, d),
        )
        self.modal_drop = nn.Dropout(cfg.dropout)

        # 4. 门控聚合为统一节点 Token
        self.gate_net = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d // 2),
            nn.Tanh(),
            nn.Linear(d // 2, 1),
        )

    def _fuse_four_modalities(
        self,
        z_wq: torch.Tensor,
        z_bio: torch.Tensor,
        z_env: torch.Tensor,
        z_act: torch.Tensor,
        t_h: torch.Tensor,
        dt_h: torch.Tensor,
    ) -> torch.Tensor:
        """将 4 个 (B, L, N, d) 模态张量跨类别交互并融合为 (B, L, N, d)。"""
        B, L, N, d = z_wq.shape
        # (B, L, N, 4, d)
        tokens = torch.stack([
            z_wq + self.mod_emb[0],
            z_bio + self.mod_emb[1],
            z_env + self.mod_emb[2],
            z_act + self.mod_emb[3],
        ], dim=3)
        flat = tokens.reshape(B * L * N, 4, d)

        h = self.modal_ln1(flat)
        a, _ = self.modal_attn(h, h, h, need_weights=False)
        flat = flat + self.modal_drop(a)
        flat = flat + self.modal_drop(self.modal_ffn(self.modal_ln2(flat)))

        # 门控加权聚合 4 类 Token
        weights = F.softmax(self.gate_net(flat), dim=1)   # (B*L*N, 4, 1)
        pooled = (weights * flat).sum(dim=1).view(B, L, N, d)

        # 叠加空间节点嵌入与连续时间编码
        node_e = self.node_emb.weight.view(1, 1, N, d)
        time_e = self.time_enc(t_h, dt_h).view(1, L, 1, d)
        return pooled + node_e + time_e

    def _encode_bio(self, bio: torch.Tensor, species_id: torch.Tensor) -> torch.Tensor:
        """bio: (B, L, N, bio_dim); species_id: (B,) or (B, N) -> (B, L, N, d)。"""
        B, L, N, _ = bio.shape
        if species_id.dim() == 1:
            sp = self.species_emb(species_id).view(B, 1, 1, -1).expand(B, L, N, -1)
        else:
            sp = self.species_emb(species_id).view(B, 1, N, -1).expand(B, L, N, -1)
        return self.bio_proj(torch.cat([bio, sp], dim=-1))

    def forward(
        self,
        hist_wq: torch.Tensor,
        hist_wq_mask: torch.Tensor,
        hist_bio: torch.Tensor,
        hist_env: torch.Tensor,
        hist_act: torch.Tensor,
        fut_bio: torch.Tensor,
        fut_env: torch.Tensor,
        fut_act: torch.Tensor,
        species_id: torch.Tensor,
        hist_t_h: torch.Tensor,
        hist_dt_h: torch.Tensor,
        fut_t_h: torch.Tensor,
        fut_dt_h: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """编码历史与未来全序列，返回 (hist_tokens, fut_tokens, aux_info)。"""
        B, Lh, N, _ = hist_wq.shape
        Lf = fut_act.shape[1]

        # 1. 动作动态扩展：历史段提取三尺度投喂滞后记忆，无缝承接给未来段
        hist_act_feat, feed_mem = compute_action_features(hist_act, hist_dt_h, init_feed_traces=None)
        fut_act_feat, fut_feed_mem = compute_action_features(fut_act, fut_dt_h, init_feed_traces=feed_mem)

        # 2. 历史四类模态编码与融合
        z_wq_h = self.wq_proj(torch.cat([hist_wq, hist_wq_mask], dim=-1))
        z_bio_h = self._encode_bio(hist_bio, species_id)
        z_env_h = self.env_proj(hist_env)
        z_act_h = self.act_proj(hist_act_feat)
        h_hist = self._fuse_four_modalities(z_wq_h, z_bio_h, z_env_h, z_act_h, hist_t_h, hist_dt_h)

        # 3. 未来查询四类模态编码与融合（WQ 槽位采用可学习查询 + 连续时间特征）
        time_q = self.time_enc(fut_t_h, fut_dt_h).view(1, Lf, 1, -1)
        z_wq_f = self.fut_wq_query.expand(B, Lf, N, -1) + time_q
        z_bio_f = self._encode_bio(fut_bio, species_id)
        z_env_f = self.env_proj(fut_env)
        z_act_f = self.act_proj(fut_act_feat)
        h_fut = self._fuse_four_modalities(z_wq_f, z_bio_f, z_env_f, z_act_f, fut_t_h, fut_dt_h)

        aux = {
            "hist_act_feat": hist_act_feat,
            "fut_act_feat": fut_act_feat,
            "feed_mem_t0": feed_mem,
            "feed_mem_end": fut_feed_mem,
        }
        return h_hist, h_fut, aux

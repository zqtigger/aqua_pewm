# -*- coding: utf-8 -*-
"""论文公平对比基线模型（均接入历史状态 + 未来天气预报 + 未来控制动作）。

对应《Aqua_PEWM_技术方案.md》§10.2 实验矩阵：
- ActionConditionedLSTM
- ActionConditionedGRU
- ActionConditionedTCN
- VanillaActionTransformer（平坦拼接、无物理偏置、无 ZOH 泄漏核）
- ActionPatchTST（通道/节点分组分块 Transformer）
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import AquaWorldModelConfig
from .physics_eq import compute_do_sat, compute_nh3_from_tan, core_norm_std_to_phys_var, denormalize_core_state


def _flatten_hist_fut(
    hist_wq: torch.Tensor,
    hist_wq_mask: torch.Tensor,
    hist_bio: torch.Tensor,
    hist_env: torch.Tensor,
    hist_act: torch.Tensor,
    fut_bio: torch.Tensor,
    fut_env: torch.Tensor,
    fut_act: torch.Tensor,
):
    """将多源历史与未来外生/动作平坦拼接为基线标准张量：
    hist_flat: (B, Lh, N, F_h)
    fut_flat:  (B, Lf, N, F_f)
    """
    hist_flat = torch.cat([hist_wq, hist_wq_mask, hist_bio, hist_env, hist_act], dim=-1)
    fut_flat = torch.cat([fut_bio, fut_env, fut_act], dim=-1)
    return hist_flat, fut_flat


def _wrap_baseline_output(
    mean_norm: torch.Tensor,
    logvar_norm: torch.Tensor,
    hist_wq: torch.Tensor,
    fut_env: Optional[torch.Tensor] = None,
    proc_rates: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """统一基线输出字典格式，确保评估与控制器接口与 AquaPEWM 完全一致。"""
    var_norm = logvar_norm.clamp(-8.0, 2.0).exp()
    do_m, tan_m, ph_m, tw_m = denormalize_core_state(mean_norm, enforce_bounds=True)
    var_do_p, _, _, _ = core_norm_std_to_phys_var(mean_norm, var_norm, enforce_bounds=True)
    sal = (hist_wq[:, -1:, :, 10] * 35.0).clamp(0.0, 45.0)
    p_atm = (fut_env[..., 1] * 2.0 + 101.325).clamp(90.0, 108.0) if fut_env is not None else 101.325
    do_sat = compute_do_sat(tw_m, sal, p_atm)
    nh3_m = compute_nh3_from_tan(tan_m, tw_m, ph_m, sal)
    out = {
        "mean": mean_norm,
        "head_means": mean_norm.unsqueeze(0),
        "head_varcum": var_norm.unsqueeze(0),
        "sigma2": var_norm,
        "epistemic": torch.zeros_like(var_norm),
        "aleatoric": var_norm,
        "do_mean": do_m,
        "tan_mean": tan_m,
        "ph_mean": ph_m,
        "tw_mean": tw_m,
        "do_sat": do_sat,
        "nh3_mean": nh3_m,
        "do_std": var_do_p.clamp_min(1e-8).sqrt(),
        "do_epi_std": torch.zeros_like(do_m),
        "nh3_std": torch.full_like(nh3_m, 1e-4),
    }
    if proc_rates is not None:
        out["proc_rates"] = proc_rates
    return out


class _Seq2SeqRNNBaseline(nn.Module):
    """共享编码器-动作条件解码器框架（支持 LSTM/GRU 及可选物理过程辅助头，均值/方差输出头严格解耦）。"""

    def __init__(
        self,
        cfg: AquaWorldModelConfig,
        rnn_type: str = "lstm",
        hidden_dim: int = 192,
        n_layers: int = 2,
        use_proc_aux_head: bool = False,
    ):
        super().__init__()
        self.cfg = cfg
        N = cfg.n_nodes
        self.f_h = (cfg.wq_dim + cfg.wq_mask_dim + cfg.bio_dim + cfg.env_dim + cfg.act_raw_dim) * N
        self.f_f = (cfg.bio_dim + cfg.env_dim + cfg.act_raw_dim) * N
        rnn_cls = nn.LSTM if rnn_type == "lstm" else nn.GRU
        self.enc = rnn_cls(self.f_h, hidden_dim, num_layers=n_layers, batch_first=True, dropout=cfg.dropout)
        self.dec = rnn_cls(self.f_f, hidden_dim, num_layers=n_layers, batch_first=True, dropout=cfg.dropout)
        self.mean_head = nn.Linear(hidden_dim, N * cfg.core_dim)
        self.var_head = nn.Linear(hidden_dim, N * cfg.core_dim)
        self.use_proc_aux_head = use_proc_aux_head
        if use_proc_aux_head:
            self.proc_head = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Linear(hidden_dim // 2, N * cfg.proc_dim),
            )
            with torch.no_grad():
                nn.init.normal_(self.proc_head[-1].weight, std=0.02)
                self.proc_head[-1].bias.fill_(-1.5)
            self.register_buffer(
                "proc_scales",
                torch.tensor([1.0, 1.0, 0.5, 0.1, 0.05, 0.1], dtype=torch.float32),
            )
        else:
            self.proc_head = None

    def forward(
        self, hist_wq, hist_wq_mask, hist_bio, hist_env, hist_act,
        fut_bio, fut_env, fut_act, species_id=None, detach_var_input: bool = False, **_kwargs,
    ) -> Dict[str, torch.Tensor]:
        B, Lh, N, _ = hist_wq.shape
        Lf = fut_act.shape[1]
        C = self.cfg.core_dim
        hf, ff = _flatten_hist_fut(hist_wq, hist_wq_mask, hist_bio, hist_env, hist_act, fut_bio, fut_env, fut_act)
        _, state = self.enc(hf.reshape(B, Lh, -1))
        dec_out, _ = self.dec(ff.reshape(B, Lf, -1), state)
        mean_delta = self.mean_head(dec_out).view(B, Lf, N, C)
        logvar = self.var_head(dec_out.detach() if detach_var_input else dec_out).view(B, Lf, N, C)
        y_last = hist_wq[:, -1, :, :C].unsqueeze(1)
        proc_rates = None
        if self.proc_head is not None:
            proc_rates = F.softplus(self.proc_head(dec_out).view(B, Lf, N, self.cfg.proc_dim)) * self.proc_scales.view(1, 1, 1, -1)
        return _wrap_baseline_output(y_last + mean_delta, logvar, hist_wq, fut_env=fut_env, proc_rates=proc_rates)


class ActionConditionedLSTM(_Seq2SeqRNNBaseline):
    def __init__(self, cfg: AquaWorldModelConfig, hidden_dim: int = 192, n_layers: int = 2):
        super().__init__(cfg, rnn_type="lstm", hidden_dim=hidden_dim, n_layers=n_layers)


class ActionConditionedGRU(_Seq2SeqRNNBaseline):
    def __init__(
        self,
        cfg: AquaWorldModelConfig,
        hidden_dim: int = 192,
        n_layers: int = 2,
        use_proc_aux_head: bool = False,
    ):
        super().__init__(
            cfg, rnn_type="gru", hidden_dim=hidden_dim, n_layers=n_layers,
            use_proc_aux_head=use_proc_aux_head,
        )


class ActionConditionedGRUEnsemble(nn.Module):
    """Epistemic-capable 3-head Action-GRU deep ensemble baseline for non-trivial OOD comparison."""

    def __init__(self, cfg: AquaWorldModelConfig, n_heads: int = 3, hidden_dim: int = 128, n_layers: int = 2):
        super().__init__()
        self.cfg = cfg
        self.n_heads = n_heads
        self.members = nn.ModuleList([
            ActionConditionedGRU(cfg, hidden_dim=hidden_dim, n_layers=n_layers)
            for _ in range(n_heads)
        ])

    def forward(
        self, hist_wq, hist_wq_mask, hist_bio, hist_env, hist_act,
        fut_bio, fut_env, fut_act, species_id=None, detach_var_input: bool = False, **_kwargs,
    ) -> Dict[str, torch.Tensor]:
        outs = [
            m(hist_wq, hist_wq_mask, hist_bio, hist_env, hist_act, fut_bio, fut_env, fut_act,
              species_id=species_id, detach_var_input=detach_var_input)
            for m in self.members
        ]
        head_means = torch.stack([o["mean"] for o in outs], dim=0)        # (H, B, Lf, N, C)
        head_vars = torch.stack([o["aleatoric"] for o in outs], dim=0)    # (H, B, Lf, N, C)
        mean_norm = head_means.mean(dim=0)
        epistemic = head_means.var(dim=0, unbiased=False)
        aleatoric = head_vars.mean(dim=0)
        sigma2 = epistemic + aleatoric

        do_m, tan_m, ph_m, tw_m = denormalize_core_state(mean_norm, enforce_bounds=True)
        head_do, _, _, _ = denormalize_core_state(head_means, enforce_bounds=True)
        do_epi_p = head_do.var(dim=0, unbiased=False)
        var_do_a, _, _, _ = core_norm_std_to_phys_var(mean_norm, aleatoric, enforce_bounds=True)
        sal = (hist_wq[:, -1:, :, 10] * 35.0).clamp(0.0, 45.0)
        p_atm = (fut_env[..., 1] * 2.0 + 101.325).clamp(90.0, 108.0)
        do_sat = compute_do_sat(tw_m, sal, p_atm)
        nh3_m = compute_nh3_from_tan(tan_m, tw_m, ph_m, sal)
        return {
            "mean": mean_norm,
            "head_means": head_means,
            "head_varcum": head_vars,
            "sigma2": sigma2,
            "epistemic": epistemic,
            "aleatoric": aleatoric,
            "do_mean": do_m,
            "tan_mean": tan_m,
            "ph_mean": ph_m,
            "tw_mean": tw_m,
            "do_sat": do_sat,
            "nh3_mean": nh3_m,
            "do_std": (do_epi_p + var_do_a).clamp_min(1e-8).sqrt(),
            "do_epi_std": do_epi_p.clamp_min(1e-8).sqrt(),
            "nh3_std": torch.full_like(nh3_m, 1e-4),
        }


class ActionConditionedTCN(nn.Module):
    """空洞因果卷积网络（TCN）基线。"""

    def __init__(self, cfg: AquaWorldModelConfig, channels: int = 160):
        super().__init__()
        self.cfg = cfg
        N = cfg.n_nodes
        in_h = (cfg.wq_dim + cfg.wq_mask_dim + cfg.bio_dim + cfg.env_dim + cfg.act_raw_dim) * N
        in_f = (cfg.bio_dim + cfg.env_dim + cfg.act_raw_dim) * N
        self.proj_h = nn.Linear(in_h, channels)
        self.proj_f = nn.Linear(in_f, channels)
        self.convs = nn.ModuleList([
            nn.Conv1d(channels, channels, kernel_size=3, dilation=d)
            for d in (1, 2, 4, 8)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(channels) for _ in range(4)])
        self.mean_head = nn.Linear(channels, N * cfg.core_dim)
        self.var_head = nn.Linear(channels, N * cfg.core_dim)

    def forward(
        self, hist_wq, hist_wq_mask, hist_bio, hist_env, hist_act,
        fut_bio, fut_env, fut_act, species_id=None, detach_var_input: bool = False, **_kwargs,
    ) -> Dict[str, torch.Tensor]:
        B, Lh, N, _ = hist_wq.shape
        Lf = fut_act.shape[1]
        C = self.cfg.core_dim
        hf, ff = _flatten_hist_fut(hist_wq, hist_wq_mask, hist_bio, hist_env, hist_act, fut_bio, fut_env, fut_act)
        x = torch.cat([self.proj_h(hf.reshape(B, Lh, -1)), self.proj_f(ff.reshape(B, Lf, -1))], dim=1)
        for conv, ln in zip(self.convs, self.norms):
            pad = (conv.kernel_size[0] - 1) * conv.dilation[0]
            h = F.pad(x.transpose(1, 2), (pad, 0))
            h = F.gelu(conv(h)).transpose(1, 2)
            x = ln(x + h)
        xf = x[:, Lh:]
        mean_delta = self.mean_head(xf).view(B, Lf, N, C)
        logvar = self.var_head(xf.detach() if detach_var_input else xf).view(B, Lf, N, C)
        y_last = hist_wq[:, -1, :, :C].unsqueeze(1)
        return _wrap_baseline_output(y_last + mean_delta, logvar, hist_wq, fut_env=fut_env)


class VanillaActionTransformer(nn.Module):
    """标准平坦拼接 Transformer（无四类跨模态编码、无水体物理偏置、无 ZOH 泄漏核）。"""

    def __init__(self, cfg: AquaWorldModelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        N = cfg.n_nodes
        in_h = (cfg.wq_dim + cfg.wq_mask_dim + cfg.bio_dim + cfg.env_dim + cfg.act_raw_dim) * N
        in_f = (cfg.bio_dim + cfg.env_dim + cfg.act_raw_dim) * N
        self.proj_h = nn.Linear(in_h, d)
        self.proj_f = nn.Linear(in_f, d)
        self.pos_emb = nn.Embedding(cfg.l_eff, d)
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=cfg.n_attn_heads, dim_feedforward=d * cfg.ff_mult,
            dropout=cfg.dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.n_layers, enable_nested_tensor=False)
        self.mean_head = nn.Linear(d, N * cfg.core_dim)
        self.var_head = nn.Linear(d, N * cfg.core_dim)

    def forward(
        self, hist_wq, hist_wq_mask, hist_bio, hist_env, hist_act,
        fut_bio, fut_env, fut_act, species_id=None, detach_var_input: bool = False, **_kwargs,
    ) -> Dict[str, torch.Tensor]:
        B, Lh, N, _ = hist_wq.shape
        Lf = fut_act.shape[1]
        C = self.cfg.core_dim
        hf, ff = _flatten_hist_fut(hist_wq, hist_wq_mask, hist_bio, hist_env, hist_act, fut_bio, fut_env, fut_act)
        x = torch.cat([self.proj_h(hf.reshape(B, Lh, -1)), self.proj_f(ff.reshape(B, Lf, -1))], dim=1)
        pos = torch.arange(Lh + Lf, device=x.device)
        x = x + self.pos_emb(pos).unsqueeze(0)
        causal = torch.triu(torch.full((Lh + Lf, Lh + Lf), float("-inf"), device=x.device), diagonal=1)
        x = self.encoder(x, mask=causal)
        xf = x[:, Lh:]
        mean_delta = self.mean_head(xf).view(B, Lf, N, C)
        logvar = self.var_head(xf.detach() if detach_var_input else xf).view(B, Lf, N, C)
        y_last = hist_wq[:, -1, :, :C].unsqueeze(1)
        return _wrap_baseline_output(y_last + mean_delta, logvar, hist_wq, fut_env=fut_env)


class ActionPatchTST(nn.Module):
    """动作条件 PatchTST 基线：每节点独立沿时间轴分块（Patching）并用 Transformer 建模。"""

    def __init__(self, cfg: AquaWorldModelConfig, patch_len: int = 4, stride: int = 2):
        super().__init__()
        self.cfg = cfg
        self.patch_len = patch_len
        self.stride = stride
        d = cfg.d_model
        self.f_h = cfg.wq_dim + cfg.wq_mask_dim + cfg.bio_dim + cfg.env_dim + cfg.act_raw_dim
        self.f_f = cfg.bio_dim + cfg.env_dim + cfg.act_raw_dim

        self.patch_proj = nn.Linear(self.f_h * patch_len, d)
        self.fut_proj = nn.Linear(self.f_f, d)
        n_patches = max(1, (cfg.l_hist - patch_len) // stride + 1)
        self.n_patches = n_patches
        self.pos_emb = nn.Embedding(n_patches + cfg.l_fut, d)
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=cfg.n_attn_heads, dim_feedforward=d * cfg.ff_mult,
            dropout=cfg.dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.n_layers, enable_nested_tensor=False)
        self.mean_head = nn.Linear(d, cfg.core_dim)
        self.var_head = nn.Linear(d, cfg.core_dim)

    def forward(
        self, hist_wq, hist_wq_mask, hist_bio, hist_env, hist_act,
        fut_bio, fut_env, fut_act, species_id=None, detach_var_input: bool = False, **_kwargs,
    ) -> Dict[str, torch.Tensor]:
        B, Lh, N, _ = hist_wq.shape
        Lf = fut_act.shape[1]
        C = self.cfg.core_dim
        hf, ff = _flatten_hist_fut(hist_wq, hist_wq_mask, hist_bio, hist_env, hist_act, fut_bio, fut_env, fut_act)
        # 节点独立：合并 (B*N, L, F)
        hf_n = hf.permute(0, 2, 1, 3).reshape(B * N, Lh, self.f_h)
        ff_n = ff.permute(0, 2, 1, 3).reshape(B * N, Lf, self.f_f)

        patches = hf_n.unfold(dimension=1, size=self.patch_len, step=self.stride)  # (B*N, P, F_h, patch_len)
        P = patches.shape[1]
        p_tok = self.patch_proj(patches.reshape(B * N, P, -1))
        f_tok = self.fut_proj(ff_n)

        seq = torch.cat([p_tok, f_tok], dim=1)
        pos = torch.arange(P + Lf, device=seq.device)
        seq = seq + self.pos_emb(pos).unsqueeze(0)
        # 未来段保持因果
        S = P + Lf
        mask = torch.zeros((S, S), device=seq.device)
        mask[:P, P:] = float("-inf")
        mask[P:, P:] = torch.triu(torch.full((Lf, Lf), float("-inf"), device=seq.device), diagonal=1)
        out = self.encoder(seq, mask=mask)[:, P:]
        mean_delta = self.mean_head(out).view(B, N, Lf, C).permute(0, 2, 1, 3)
        logvar = self.var_head(out.detach() if detach_var_input else out).view(B, N, Lf, C).permute(0, 2, 1, 3)
        y_last = hist_wq[:, -1, :, :C].unsqueeze(1)
        return _wrap_baseline_output(y_last + mean_delta, logvar, hist_wq, fut_env=fut_env)

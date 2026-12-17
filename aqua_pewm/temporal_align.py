# -*- coding: utf-8 -*-
"""三段式多尺度时间网格与动作-天气-状态严格对齐算子。

对应《Aqua_PEWM_技术方案.md》§2：
- 历史 24h (144 原始步 @ 10 min) -> L_hist = 25 聚合步
- 未来 72h (432 原始步 @ 10 min) -> L_fut = 88 聚合步 (或 compact 档 60 步)
所有未来状态目标 Y、天气预报 E、控制动作 A 必须经同一聚合算子处理，确保严格时间对齐。
"""
from __future__ import annotations

from typing import List, Tuple
import torch

from .config import AquaWorldModelConfig


def _build_bounds(tiers: Tuple[Tuple[int, int], ...]) -> List[Tuple[int, int]]:
    bounds: List[Tuple[int, int]] = []
    t = 0
    for count, width in tiers:
        for _ in range(count):
            bounds.append((t, t + width))
            t += width
    return bounds


class MultiScaleAggregator:
    """历史与未来双侧多尺度时间聚合器。"""

    def __init__(self, cfg: AquaWorldModelConfig):
        self.cfg = cfg
        self.dt_h = cfg.dt_hours

        # ---- 历史时间网格（时间正序，末端对齐 t = 0.0 h）----
        self.hist_bounds = _build_bounds(cfg.hist_tiers)
        assert len(self.hist_bounds) == cfg.l_hist
        hist_raw = cfg.l_hist_raw
        self.hist_widths = torch.tensor(
            [e - s for s, e in self.hist_bounds], dtype=torch.float32
        )
        self.hist_dt_h = self.hist_widths * self.dt_h
        # 每个历史 bin 的结束时刻（小时，<= 0，最后一个 bin 结束于 0.0）
        self.hist_end_t_h = torch.tensor(
            [(e - hist_raw) * self.dt_h for _, e in self.hist_bounds], dtype=torch.float32
        )
        self.hist_mid_t_h = self.hist_end_t_h - 0.5 * self.hist_dt_h

        # ---- 未来时间网格（从 t = 0.0 h 开始，末端对齐 t = 72.0 h）----
        self.fut_bounds = _build_bounds(cfg.fut_tiers)
        assert len(self.fut_bounds) == cfg.l_fut
        self.fut_widths = torch.tensor(
            [e - s for s, e in self.fut_bounds], dtype=torch.float32
        )
        self.fut_dt_h = self.fut_widths * self.dt_h
        self.fut_end_t_h = torch.tensor(
            [e * self.dt_h for _, e in self.fut_bounds], dtype=torch.float32
        )
        self.fut_mid_t_h = self.fut_end_t_h - 0.5 * self.fut_dt_h

    @staticmethod
    def _agg_with_bounds(x: torch.Tensor, bounds: List[Tuple[int, int]],
                         mode: str = "mean") -> torch.Tensor:
        """沿时间维 dim=1 按 bounds 聚合，支持 (B, T, ...) 任意尾维。"""
        outs = []
        for s, e in bounds:
            seg = x[:, s:e]
            if mode == "mean":
                outs.append(seg.mean(dim=1))
            elif mode == "last":
                outs.append(seg[:, -1])
            elif mode == "max":
                outs.append(seg.amax(dim=1))
            else:
                raise ValueError(f"Unsupported aggregation mode: {mode}")
        return torch.stack(outs, dim=1)

    def aggregate_history(self, x_raw: torch.Tensor, mode: str = "mean") -> torch.Tensor:
        """(B, L_hist_raw, ...) -> (B, L_hist, ...)。"""
        assert x_raw.shape[1] == self.cfg.l_hist_raw, (
            f"Expected {self.cfg.l_hist_raw} raw history steps, got {x_raw.shape[1]}"
        )
        return self._agg_with_bounds(x_raw, self.hist_bounds, mode=mode)

    def aggregate_future(self, x_raw: torch.Tensor, mode: str = "mean") -> torch.Tensor:
        """(B, H_raw, ...) -> (B, L_fut, ...)。"""
        assert x_raw.shape[1] == self.cfg.h_raw, (
            f"Expected {self.cfg.h_raw} raw future steps, got {x_raw.shape[1]}"
        )
        return self._agg_with_bounds(x_raw, self.fut_bounds, mode=mode)

    def expand_future(self, x_agg: torch.Tensor) -> torch.Tensor:
        """(B, L_fut, ...) -> (B, H_raw, ...) 零阶阶梯展开（供仿真器逐步执行）。"""
        assert x_agg.shape[1] == self.cfg.l_fut
        outs = [
            x_agg[:, i:i + 1].expand(-1, e - s, *x_agg.shape[2:])
            for i, (s, e) in enumerate(self.fut_bounds)
        ]
        return torch.cat(outs, dim=1)

    def all_token_times_h(self, device=None) -> torch.Tensor:
        """返回拼接后的全部时间片中心时刻 (L_hist + L_fut,)（小时）。"""
        t_all = torch.cat([self.hist_mid_t_h, self.fut_mid_t_h], dim=0)
        return t_all.to(device) if device is not None else t_all

    def future_end_times_h(self, device=None) -> torch.Tensor:
        return self.fut_end_t_h.to(device) if device is not None else self.fut_end_t_h

    def future_dt_h(self, device=None) -> torch.Tensor:
        return self.fut_dt_h.to(device) if device is not None else self.fut_dt_h

    def history_dt_h(self, device=None) -> torch.Tensor:
        return self.hist_dt_h.to(device) if device is not None else self.hist_dt_h

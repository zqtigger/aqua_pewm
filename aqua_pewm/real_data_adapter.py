# -*- coding: utf-8 -*-
"""真实水产养殖 IoT 传感器 CSV 数据接入适配器（RealPondDatasetAdapter）。

对应论文漏洞 3（真实水产数据接入能力）：
- 兼容常见公开水产养殖数据集（Kaggle / Zenodo / Mendeley IoT Pond Datasets）与自有塘口导出 CSV；
- 自动识别中英文常见列名别名（DO / pH / Temp / TAN / NH3 / Turbidity / Salinity / Weather / Aerator）；
- 将任意不规则采样频率（1 min / 5 min / 15 min / 1 h）重采样对齐至 10 min 网格，
  对缺失传感器或断流区间严格生成逐通道 wq_mask=0（绝不伪造插值泄漏）；
- 一键构建符合 Aqua-PEWM 输入规范的 (hist_wq, hist_wq_mask, hist_bio, hist_env, hist_act, fut_*, y_true)
  滑动窗口张量，并支持直接加载预训练权重在真实数据上进行零样本评估或少样本微调。
"""
from __future__ import annotations

import csv
import datetime as dt
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .config import AquaWorldModelConfig
from .physics_eq import compute_do_sat, compute_nh3_from_tan
from .simulator import encode_weather_to_env
from .temporal_align import MultiScaleAggregator

# 常见公开数据集与国内塘口物联网导出的列名别名表（全部小写匹配）
COLUMN_ALIASES: Dict[str, Tuple[str, ...]] = {
    "timestamp": ("timestamp", "time", "datetime", "date", "created_at", "采集时间", "时间"),
    "do": ("do", "do_mg_l", "do_mgl", "do_mean", "dissolved_oxygen", "dissolved oxygen", "dissolved_oxygen_mg_l", "溶氧", "溶解氧"),
    "tan": ("tan", "ammonia", "total_ammonia", "ammonia_mg_l", "nh4", "氨氮", "总氨氮"),
    "ph": ("ph", "ph_value", "ph_mean", "酸碱度"),
    "tw": ("tw", "temp", "temp_c", "temp_mean", "temperature", "water_temp", "water_temperature", "水温", "温度"),
    "no2": ("no2", "nitrite", "亚硝酸盐"),
    "no3": ("no3", "nitrate", "硝酸盐"),
    "turb": ("turb", "turbidity", "ntu", "浊度"),
    "orp": ("orp", "orp_mv", "氧化还原电位"),
    "salinity": ("salinity", "sal", "salinity_ppt", "盐度"),
    "t_air": ("t_air", "air_temp", "ambient_temp", "气温"),
    "p_atm": ("p_atm", "pressure", "barometric_pressure", "气压"),
    "i_rad": ("i_rad", "solar", "irradiance", "radiation", "light", "光照", "辐射"),
    "wind": ("wind", "wind_speed", "风速"),
    "rain": ("rain", "rainfall", "precipitation", "降雨"),
    "u_aer": ("u_aer", "aerator", "aerator_on", "aeration", "aerator_power", "增氧", "增氧机"),
    "u_feed": ("u_feed", "feed", "feeding", "feed_rate", "投喂"),
    "u_exch": ("u_exch", "water_exchange", "water_change", "exchange", "换水"),
    "u_pump": ("u_pump", "pump", "pump_flow", "水泵"),
    "u_drain": ("u_drain", "drain", "sludge", "排污"),
}


def _parse_timestamp(raw: str) -> Optional[float]:
    """解析常见时间字符串或 Unix 秒级时间戳，返回 epoch 秒。"""
    s = raw.strip()
    if not s:
        return None
    try:
        val = float(s)
        if val > 1e12:
            val /= 1000.0
        return val
    except ValueError:
        pass
    fmts = (
        "%Y-%m-%d %H:%M:%S",
        "%Y/%m/%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y/%m/%d %H:%M",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M:%SZ",
    )
    for fmt in fmts:
        try:
            return dt.datetime.strptime(s, fmt).timestamp()
        except ValueError:
            continue
    try:
        return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _match_columns(header: List[str]) -> Dict[str, int]:
    """将 CSV 表头自动映射到标准物理通道名。"""
    lower = [h.strip().lower() for h in header]
    mapping: Dict[str, int] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for idx, col in enumerate(lower):
            if col in aliases:
                mapping[canonical] = idx
                break
    return mapping


class RealPondDatasetAdapter:
    """将真实水产 IoT CSV 日志转换为 Aqua-PEWM 标准化多尺度时空窗口张量。"""

    def __init__(
        self,
        cfg: AquaWorldModelConfig,
        default_salinity_ppt: float = 5.0,
        default_biomass_kg_m3: float = 1.5,
        default_ind_weight_g: float = 15.0,
        default_tan_fallback: float = 0.25,
    ):
        self.cfg = cfg
        self.agg = MultiScaleAggregator(cfg)
        self.default_salinity = default_salinity_ppt
        self.default_biomass = default_biomass_kg_m3
        self.default_weight = default_ind_weight_g
        self.default_tan = default_tan_fallback

    def load_csv_to_regular_grid(
        self,
        csv_path: str,
        max_ffill_steps: int = 6,
        event_log_csv: Optional[str] = None,
        longest_continuous_gap_min: float = 120.0,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
        """读取真实 CSV 并重采样至 10 min 等间隔网格，严格保留真实缺失掩码。

        支持：
        - longest_continuous_gap_min > 0 时自动截取无长断流的最长连续时间段；
        - event_log_csv: 可选外部运维事件日志（如 Sensors-2026 event_logs_new.csv），
          自动解析换水百分比、投喂与水泵启停事件并精确映射到动作通道。
        """
        with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            header = next(reader)
            col_map = _match_columns(header)
            if "timestamp" not in col_map:
                raise ValueError(f"CSV 缺少可识别的时间戳列，当前表头: {header}")
            if "do" not in col_map and "tw" not in col_map and "ph" not in col_map:
                raise ValueError(f"CSV 未匹配到任何核心水质列 (DO/pH/Temp)，当前表头: {header}")

            rows = []
            for r in reader:
                if len(r) <= col_map["timestamp"]:
                    continue
                ts = _parse_timestamp(r[col_map["timestamp"]])
                if ts is None:
                    continue
                parsed = {"ts": ts}
                for key, idx in col_map.items():
                    if key == "timestamp" or idx >= len(r):
                        continue
                    try:
                        v = float(r[idx])
                        # 过滤真实探头瞬时硬件错误（如 DO<=0.05 或 pH 超出 [3,12]）
                        if not math.isfinite(v):
                            v = np.nan
                        elif key == "do" and (v <= 0.05 or v > 25.0):
                            v = np.nan
                        elif key == "ph" and (v < 3.0 or v > 12.0):
                            v = np.nan
                        elif key == "tw" and (v < 0.0 or v > 45.0):
                            v = np.nan
                        parsed[key] = v
                    except ValueError:
                        parsed[key] = np.nan
                rows.append(parsed)

        if len(rows) < 20:
            raise ValueError(f"有效时间记录过少 ({len(rows)} 行)，至少需要覆盖历史+未来窗口")
        rows.sort(key=lambda d: d["ts"])

        # 若存在数小时以上的停机断流，自动选取最长连续采集段（防大段伪造填充）
        if longest_continuous_gap_min > 0:
            gap_sec = longest_continuous_gap_min * 60.0
            best_s, best_e = 0, len(rows)
            cur_s = 0
            for i in range(1, len(rows)):
                if rows[i]["ts"] - rows[i - 1]["ts"] > gap_sec:
                    if (rows[i - 1]["ts"] - rows[cur_s]["ts"]) > (rows[best_e - 1]["ts"] - rows[best_s]["ts"]) or best_e == len(rows):
                        best_s, best_e = cur_s, i
                    cur_s = i
            if best_e != len(rows):
                if (rows[-1]["ts"] - rows[cur_s]["ts"]) > (rows[best_e - 1]["ts"] - rows[best_s]["ts"]):
                    best_s, best_e = cur_s, len(rows)
                rows = rows[best_s:best_e]

        dt_sec = self.cfg.dt_minutes * 60.0
        t0 = rows[0]["ts"]
        t_end = rows[-1]["ts"]
        n_grid = int(math.floor((t_end - t0) / dt_sec)) + 1

        keys = [
            "do", "tan", "ph", "tw", "no2", "no3", "turb", "orp", "salinity",
            "t_air", "p_atm", "i_rad", "wind", "rain",
            "u_aer", "u_feed", "u_exch", "u_pump", "u_drain",
        ]
        # 高频原始读数按 10 min 桶取中位数抗脉冲毛刺，低频读数等价于原值
        buckets: Dict[str, List[List[float]]] = {k: [[] for _ in range(n_grid)] for k in keys}
        for r in rows:
            gi = int(round((r["ts"] - t0) / dt_sec))
            if 0 <= gi < n_grid:
                for k in keys:
                    if k in r and np.isfinite(r[k]):
                        buckets[k][gi].append(float(r[k]))

        raw_obs: Dict[str, np.ndarray] = {}
        raw_valid: Dict[str, np.ndarray] = {}
        for k in keys:
            arr = np.full(n_grid, np.nan, dtype=np.float64)
            valid = np.zeros(n_grid, dtype=np.float32)
            for gi, vals in enumerate(buckets[k]):
                if vals:
                    arr[gi] = float(np.median(vals))
                    valid[gi] = 1.0
            raw_obs[k] = arr
            raw_valid[k] = valid

        # 若提供外部操作事件日志（如 event_logs_new.csv），将真实换水/投喂/水泵操作映射至动作网格
        if event_log_csv is not None:
            import re
            with open(event_log_csv, "r", encoding="utf-8-sig", newline="") as ef:
                for er in csv.DictReader(ef):
                    ev_txt = (er.get("event") or "").lower()
                    st = _parse_timestamp(er.get("start_time") or er.get("timestamp_logged") or "")
                    et = _parse_timestamp(er.get("end_time") or er.get("start_time") or "")
                    if st is None:
                        continue
                    if et is None or et < st:
                        et = st + dt_sec
                    g0 = max(0, int(math.floor((st - t0) / dt_sec)))
                    g1 = min(n_grid - 1, int(math.ceil((et - t0) / dt_sec)))
                    if g1 < 0 or g0 >= n_grid:
                        continue
                    if "water change" in ev_txt:
                        m = re.search(r"(\d+)\s*%", ev_txt)
                        ratio = min(1.0, float(m.group(1)) / 100.0) if m else 0.5
                        raw_obs["u_exch"][g0:g1 + 1] = ratio
                    elif "feeding" in ev_txt:
                        raw_obs["u_feed"][g0:g1 + 1] = 0.7
                    elif "pump" in ev_txt:
                        val = 0.0 if "closed" in ev_txt else 1.0
                        raw_obs["u_pump"][g0:g1 + 1] = val
                        raw_obs["u_aer"][g0:g1 + 1] = val

        # 对核心/天气序列执行有限步前向填充（便于处理 30min/1h 采样率的公开数据集），
        # 但保留真实的 valid 掩码用于评估与模型 mask 输入
        def _bounded_ffill(arr: np.ndarray, fallback: float) -> Tuple[np.ndarray, np.ndarray]:
            out = arr.copy()
            filled_valid = np.isfinite(out).astype(np.float32)
            last_v = fallback
            gap = max_ffill_steps + 1
            for i in range(len(out)):
                if np.isfinite(out[i]):
                    last_v = float(out[i])
                    gap = 0
                elif gap < max_ffill_steps:
                    out[i] = last_v
                    gap += 1
                else:
                    out[i] = last_v
            return out, filled_valid

        do_g, do_v = _bounded_ffill(raw_obs["do"], 6.0)
        tan_g, tan_v = _bounded_ffill(raw_obs["tan"], self.default_tan)
        ph_g, ph_v = _bounded_ffill(raw_obs["ph"], 7.8)
        tw_g, tw_v = _bounded_ffill(raw_obs["tw"], 25.0)
        no2_g, no2_v = _bounded_ffill(raw_obs["no2"], 0.0)
        no3_g, no3_v = _bounded_ffill(raw_obs["no3"], 0.0)
        turb_g, turb_v = _bounded_ffill(raw_obs["turb"], 0.0)
        orp_g, orp_v = _bounded_ffill(raw_obs["orp"], 250.0)
        sal_g, sal_v = _bounded_ffill(raw_obs["salinity"], self.default_salinity)

        # 气象通道（缺失时基于时间昼夜周期给出物理默认先验）
        ts_grid = t0 + np.arange(n_grid) * dt_sec
        t_hours = np.array([dt.datetime.fromtimestamp(ts).hour + dt.datetime.fromtimestamp(ts).minute / 60.0 for ts in ts_grid])
        doy0 = float(dt.datetime.fromtimestamp(t0).timetuple().tm_yday)
        t_rel_h = np.arange(n_grid, dtype=np.float64) * self.cfg.dt_hours

        t_air_def = tw_g + 1.5 * np.sin(2.0 * np.pi * (t_hours - 9.0) / 24.0)
        t_air_g = np.where(np.isfinite(raw_obs["t_air"]), raw_obs["t_air"], t_air_def)
        p_atm_g = np.where(np.isfinite(raw_obs["p_atm"]), raw_obs["p_atm"], 101.325)
        sun_def = 600.0 * np.maximum(0.0, np.sin(np.pi * (t_hours - 6.0) / 12.0)) ** 1.3
        i_rad_g = np.where(np.isfinite(raw_obs["i_rad"]), raw_obs["i_rad"], sun_def)
        wind_g = np.where(np.isfinite(raw_obs["wind"]), raw_obs["wind"], 2.0)
        rain_g = np.where(np.isfinite(raw_obs["rain"]), raw_obs["rain"], 0.0)
        cloud_g = np.full(n_grid, 0.3)
        t_src_g = tw_g - 0.5
        weather_g = np.stack([t_air_g, p_atm_g, i_rad_g, wind_g, rain_g, cloud_g, t_src_g], axis=-1).astype(np.float32)

        # 计算派生量 DO_sat 与 NH3-N
        do_sat = compute_do_sat(torch.tensor(tw_g), torch.tensor(sal_g), torch.tensor(p_atm_g)).numpy()
        nh3_g = compute_nh3_from_tan(torch.tensor(tan_g), torch.tensor(tw_g), torch.tensor(ph_g), torch.tensor(sal_g)).numpy()

        N = self.cfg.n_nodes
        wq_1 = np.zeros((n_grid, 14), dtype=np.float32)
        wq_1[:, 0] = (do_g - 6.0) / 4.0
        wq_1[:, 1] = np.log1p(np.maximum(tan_g, 0.0) / 0.5)
        wq_1[:, 2] = (ph_g - 7.8) / 1.0
        wq_1[:, 3] = (tw_g - 25.0) / 10.0
        wq_1[:, 4] = np.log1p(np.maximum(nh3_g, 0.0) / 0.02)
        wq_1[:, 5] = (do_sat - do_g) / 4.0
        wq_1[:, 6] = np.log1p(np.maximum(no2_g, 0.0) / 0.2) * no2_v
        wq_1[:, 7] = np.log1p(np.maximum(no3_g, 0.0) / 10.0) * no3_v
        wq_1[:, 8] = np.log1p(np.maximum(turb_g, 0.0) / 20.0) * turb_v
        wq_1[:, 9] = ((orp_g - 250.0) / 150.0) * orp_v
        wq_1[:, 10] = (sal_g / 35.0) * np.maximum(sal_v, 1.0)     # 盐度始终保留标称值供化学平衡使用

        mask_1 = np.stack([
            do_v, tan_v, ph_v, tw_v,
            (tan_v * ph_v * tw_v), (do_v * tw_v),
            no2_v, no3_v, turb_v, orp_v, sal_v,
        ], axis=-1).astype(np.float32)
        wq_1[:, 11] = mask_1[:, 0:4].mean(axis=-1)
        wq_1[:, 12] = mask_1[:, 6:11].mean(axis=-1)

        env_1 = encode_weather_to_env(weather_g, t_rel_h, start_day_of_year=doy0)
        act_1 = np.stack([
            np.where(np.isfinite(raw_obs[k]), np.clip(raw_obs[k], 0.0, 1.0), 0.0)
            for k in ("u_aer", "u_feed", "u_exch", "u_pump", "u_drain")
        ], axis=-1).astype(np.float32)

        bio_1 = np.zeros((n_grid, 8), dtype=np.float32)
        bio_1[:, 0] = math.log1p(self.default_biomass / 5.0)
        bio_1[:, 1] = math.log1p(self.default_weight / 50.0)
        bio_1[:, 4] = 0.85
        bio_1[:, 5] = 0.40
        bio_1[:, 7] = 1.0

        # 广播至拓扑 N 节点（单点传感器塘口自动按全水体均质映射）
        grid = {
            "wq": np.broadcast_to(wq_1[:, None, :], (n_grid, N, 14)).copy(),
            "wq_mask": np.broadcast_to(mask_1[:, None, :], (n_grid, N, 11)).copy(),
            "bio": np.broadcast_to(bio_1[:, None, :], (n_grid, N, 8)).copy(),
            "env": np.broadcast_to(env_1[:, None, :], (n_grid, N, 14)).copy(),
            "act": np.broadcast_to(act_1[:, None, :], (n_grid, N, 5)).copy(),
            "y": np.broadcast_to(wq_1[:, None, 0:4], (n_grid, N, 4)).copy(),
            "y_valid": np.broadcast_to(mask_1[:, None, 0:4], (n_grid, N, 4)).copy(),
        }
        stats = {
            "n_raw_rows": float(len(rows)),
            "n_grid_steps": float(n_grid),
            "duration_hours": float(n_grid * self.cfg.dt_hours),
            "do_obs_ratio": float(raw_valid["do"].mean()),
            "tan_obs_ratio": float(raw_valid["tan"].mean()),
            "ph_obs_ratio": float(raw_valid["ph"].mean()),
            "tw_obs_ratio": float(raw_valid["tw"].mean()),
        }
        return grid, stats

    def build_windows(
        self,
        grid: Dict[str, np.ndarray],
        stride: int = 18,
    ) -> Dict[str, torch.Tensor]:
        """从规则 10 min 网格构建多尺度滑窗张量字典，直接输入 AquaPEWM。"""
        Lh_raw = self.cfg.l_hist_raw
        H_raw = self.cfg.h_raw
        T = grid["y"].shape[0]
        if T < Lh_raw + H_raw:
            raise ValueError(
                f"真实数据总时长 {T * self.cfg.dt_hours:.1f}h 不足 1 个完整窗口 "
                f"({(Lh_raw + H_raw) * self.cfg.dt_hours:.1f}h)"
            )

        out: Dict[str, List[torch.Tensor]] = {
            k: [] for k in ("hwq", "hmk", "hbio", "henv", "hact", "fbio", "fenv", "fact", "y", "y_valid")
        }
        for s in range(0, T - Lh_raw - H_raw + 1, stride):
            hs = slice(s, s + Lh_raw)
            fs = slice(s + Lh_raw, s + Lh_raw + H_raw)
            out["hwq"].append(self.agg.aggregate_history(torch.tensor(grid["wq"][hs])[None])[0])
            out["hmk"].append(self.agg.aggregate_history(torch.tensor(grid["wq_mask"][hs])[None])[0])
            out["hbio"].append(self.agg.aggregate_history(torch.tensor(grid["bio"][hs])[None])[0])
            out["henv"].append(self.agg.aggregate_history(torch.tensor(grid["env"][hs])[None])[0])
            out["hact"].append(self.agg.aggregate_history(torch.tensor(grid["act"][hs])[None])[0])
            out["fbio"].append(self.agg.aggregate_future(torch.tensor(grid["bio"][fs])[None])[0])
            out["fenv"].append(self.agg.aggregate_future(torch.tensor(grid["env"][fs])[None])[0])
            out["fact"].append(self.agg.aggregate_future(torch.tensor(grid["act"][fs])[None])[0])
            out["y"].append(self.agg.aggregate_future(torch.tensor(grid["y"][fs])[None])[0])
            out["y_valid"].append(self.agg.aggregate_future(torch.tensor(grid["y_valid"][fs])[None])[0])

        return {k: torch.stack(v, dim=0) for k, v in out.items()}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Load and inspect real aquaculture IoT CSV for Aqua-PEWM")
    ap.add_argument("--csv", type=str, required=True, help="真实水产传感器 CSV 文件路径")
    ap.add_argument("--horizon-profile", type=str, default="full", choices=["full", "compact"])
    args = ap.parse_args()

    cfg = AquaWorldModelConfig(horizon_profile=args.horizon_profile)
    adapter = RealPondDatasetAdapter(cfg)
    grid, stats = adapter.load_csv_to_regular_grid(args.csv)
    wins = adapter.build_windows(grid)
    print("真实数据接入成功:", stats)
    print("生成窗口张量形状:", {k: tuple(v.shape) for k, v in wins.items()})

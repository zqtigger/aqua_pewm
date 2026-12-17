# -*- coding: utf-8 -*-
"""水产养殖水体机理数字孪生仿真器（支持单塘三层、RAS 四单元与多塘网络）。

对应《Aqua_PEWM_技术方案.md》§8：
- 基础控制步长 10 min，内部 RK4/多子步积分保证高循环倍率 RAS 数值稳定
- 含不可观测隐状态（有机负荷 OM、藻类叶绿素 Chl、三尺度消化/排泄池、OU 过程扰动），
  形成真实养殖场景的部分可观测性
- 提供精确 snapshot() / restore() 与 noise_frozen 开关，支持 Common Random Numbers
  反事实动作分叉（Counterfactual Action-Fork）
- 内置无数据泄漏的时变误差天气预报生成器（预报误差随提前期递增并输出显式预报标准差）
"""
from __future__ import annotations

import copy
import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from .config import AquaWorldModelConfig, TopologyConfig
from .physics_eq import (
    compute_do_sat,
    compute_nh3_from_tan,
    normalize_core_state,
)


def generate_weather_trajectory(
    n_steps: int,
    dt_h: float = 1.0 / 6.0,
    seed: int = 42,
    start_day_of_year: float = 180.0,
    storm_prob: float = 0.08,
) -> np.ndarray:
    """生成真实感多日气象序列 (n_steps, 7)：
    [T_air(°C), P_atm(kPa), I_rad(W/m^2), wind(m/s), rain(mm/h), cloud(0-1), T_src(°C)]。
    """
    rng = np.random.default_rng(seed)
    t_h = np.arange(n_steps, dtype=np.float64) * dt_h
    hour = t_h % 24.0
    day = start_day_of_year + t_h / 24.0

    # 天气系统低频波动（气压槽/阴雨过程）
    cloud = np.zeros(n_steps)
    p_anom = np.zeros(n_steps)
    wind = np.zeros(n_steps)
    t_anom = np.zeros(n_steps)
    c_val, p_val, w_val, ta_val = 0.25, 0.0, 2.2, 0.0
    storm_left = 0

    for i in range(n_steps):
        if storm_left <= 0 and rng.random() < (storm_prob * dt_h / 24.0):
            storm_left = int(rng.integers(int(12 / dt_h), int(48 / dt_h)))
        in_storm = storm_left > 0
        if in_storm:
            storm_left -= 1

        c_target = 0.85 if in_storm else 0.25
        p_target = -1.2 if in_storm else 0.2
        w_target = 5.5 if in_storm else 2.2
        ta_target = -2.5 if in_storm else 0.5

        c_val = np.clip(0.97 * c_val + 0.03 * c_target + 0.04 * rng.standard_normal(), 0.0, 1.0)
        p_val = np.clip(0.98 * p_val + 0.02 * p_target + 0.08 * rng.standard_normal(), -2.5, 2.0)
        w_val = np.clip(0.95 * w_val + 0.05 * w_target + 0.35 * rng.standard_normal(), 0.2, 12.0)
        ta_val = np.clip(0.99 * ta_val + 0.01 * ta_target + 0.15 * rng.standard_normal(), -6.0, 6.0)

        cloud[i], p_anom[i], wind[i], t_anom[i] = c_val, p_val, w_val, ta_val

    # 季节基线 + 昼夜周期
    t_season = 24.0 + 6.0 * np.sin(2.0 * np.pi * (day - 105.0) / 365.0)
    t_diurnal = 4.2 * (1.0 - 0.55 * cloud) * np.sin(2.0 * np.pi * (hour - 9.0) / 24.0)
    t_air = t_season + t_diurnal + t_anom
    p_atm = 101.325 + p_anom

    # 太阳辐射（白天 6:00–18:00 有效，受云量衰减）
    sun_elev = np.maximum(0.0, np.sin(np.pi * (hour - 6.0) / 12.0))
    clear_sky = 880.0 * (sun_elev ** 1.3)
    i_rad = clear_sky * (1.0 - 0.72 * (cloud ** 1.5))

    # 降雨（仅高云量时触发）
    rain = np.where(cloud > 0.72, np.maximum(0.0, (cloud - 0.72) * 30.0 + rng.normal(0, 1.5, n_steps)), 0.0)
    # 进水水源温度（热惯性大于气温，略低于夏季池温）
    t_src = t_season - 1.2 + 0.6 * np.sin(2.0 * np.pi * (hour - 12.0) / 24.0)

    return np.stack([t_air, p_atm, i_rad, wind, rain, cloud, t_src], axis=-1).astype(np.float32)


def encode_weather_to_env(
    weather: np.ndarray,
    t_hours: np.ndarray,
    start_day_of_year: float = 180.0,
    forecast_std: Optional[np.ndarray] = None,
) -> np.ndarray:
    """将 7 维物理气象 + 预报不确定性 + 周期时间编码为 14 维 env 特征（技术方案 §3.1.3）。"""
    L = weather.shape[0]
    if forecast_std is None:
        f_std = np.zeros((L, 3), dtype=np.float32)
    else:
        f_std = forecast_std.astype(np.float32)

    t_air_n = (weather[:, 0] - 25.0) / 10.0
    p_atm_n = (weather[:, 1] - 101.325) / 2.0
    i_rad_n = weather[:, 2] / 500.0
    wind_n = (weather[:, 3] - 2.0) / 5.0
    rain_n = np.log1p(np.maximum(0.0, weather[:, 4])) / 3.0
    cloud_n = weather[:, 5]
    t_src_n = (weather[:, 6] - 25.0) / 10.0

    # 预报标准差归一化：[sigma_Tair/5, sigma_Irad/300, sigma_Rain/5]
    s_t = f_std[:, 0] / 5.0
    s_i = f_std[:, 1] / 300.0
    s_r = f_std[:, 2] / 5.0

    hour = t_hours % 24.0
    day = start_day_of_year + t_hours / 24.0
    sin_h = np.sin(2.0 * np.pi * hour / 24.0)
    cos_h = np.cos(2.0 * np.pi * hour / 24.0)
    sin_d = np.sin(2.0 * np.pi * day / 365.0)
    cos_d = np.cos(2.0 * np.pi * day / 365.0)

    return np.stack([
        t_air_n, p_atm_n, i_rad_n, wind_n, rain_n, cloud_n, t_src_n,
        s_t, s_i, s_r,
        sin_h, cos_h, sin_d, cos_d,
    ], axis=-1).astype(np.float32)


def make_noisy_weather_forecast(
    true_future_weather: np.ndarray,
    dt_h: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """根据真实未来天气叠加随提前期增长的 AR(1) 预报误差，杜绝未来天气数据泄漏。

    返回 (forecast_weather (H, 7), forecast_std (H, 3))，
    其中 forecast_std 为 [sigma_Tair(°C), sigma_Irad(W/m^2), sigma_Rain(mm/h)]。
    """
    H = true_future_weather.shape[0]
    h = (np.arange(1, H + 1, dtype=np.float64)) * dt_h
    scale = np.sqrt(h / 24.0)

    sig_t = 0.4 + 1.2 * scale
    sig_i = 25.0 + 95.0 * scale
    sig_r = 0.3 + 2.0 * scale
    sig_w = 0.3 + 0.9 * scale

    # 时间相关 AR(1) 预报偏差（真实气象预报误差具备持续数小时的自相关性）
    def _ar1(sig):
        e = np.zeros(H)
        z = 0.0
        rho = 0.94
        innov = math.sqrt(1.0 - rho * rho)
        for i in range(H):
            z = rho * z + innov * rng.standard_normal()
            e[i] = z * sig[i]
        return e

    fc = true_future_weather.copy()
    fc[:, 0] = fc[:, 0] + _ar1(sig_t)
    fc[:, 2] = np.clip(fc[:, 2] + _ar1(sig_i) * (fc[:, 2] > 5.0), 0.0, 1100.0)
    fc[:, 3] = np.clip(fc[:, 3] + _ar1(sig_w), 0.1, 15.0)
    fc[:, 4] = np.clip(fc[:, 4] + _ar1(sig_r) * (fc[:, 5] > 0.4), 0.0, 40.0)
    f_std = np.stack([sig_t, sig_i, sig_r], axis=-1).astype(np.float32)
    return fc.astype(np.float32), f_std


class AquacultureDigitalTwin:
    """水产养殖水体物理-生化-热力学耦合机理数字孪生。"""

    def __init__(
        self,
        topo: TopologyConfig = TopologyConfig.single_pond_3layer(),
        dt_h: float = 1.0 / 6.0,
        seed: int = 0,
        biomass_kg_m3: float = 1.8,        # 凡纳滨对虾高位池/精养池典型密度
        ind_weight_g: float = 12.0,
        salinity_ppt: float = 5.0,
        species_id: int = 0,
        sensor_noise: bool = True,
    ):
        self.topo = topo
        self.N = topo.n_nodes
        self.dt_h = dt_h
        self.substeps = 5                  # 2 min 子步保证高循环倍率稳定
        self.rng = np.random.default_rng(seed)
        self.sensor_noise = sensor_noise
        self.noise_frozen = False

        # 拓扑向量
        self.depths = np.array(topo.depths_m, dtype=np.float64)
        self.is_culture = np.array(topo.is_culture, dtype=np.float64)
        self.is_aerated = np.array(topo.is_aerated, dtype=np.float64)
        self.is_surface = np.array(topo.is_surface, dtype=np.float64)
        self.is_sediment = np.array(topo.is_sediment, dtype=np.float64)
        self.is_biofilter = np.array(topo.is_biofilter, dtype=np.float64)
        self.is_intake = np.array(topo.is_intake, dtype=np.float64)
        self.Q_flow = np.array(topo.flow_rates, dtype=np.float64)    # Q[i, j] = q_{j->i} (h^-1)

        # 养殖与机理常数
        self.species_id = species_id
        self.biomass = biomass_kg_m3 * self.is_culture               # (N,) kg/m^3
        self.ind_weight_g = ind_weight_g
        self.protein_frac = 0.40                                     # 40% 粗蛋白饲料
        self.max_feed_rate_g_m3_h = 8.0 * biomass_kg_m3              # 归一化 u_feed=1 对应的峰值投喂速率
        self.salinity = np.full(self.N, salinity_ppt, dtype=np.float64)
        self.age_days = 45.0

        # 传质与生化系数（与 losses.py 物理残差同源）
        self.kla_aer_max = 1.15                                      # 满开度增氧 kLa (h^-1)
        self.kla_wind = 0.035                                        # 风力表层复氧系数
        self.q_exch_max = 0.12                                       # 最大换水率 (h^-1)
        self.do_src = 7.5                                            # 补水源 DO (mg/L)
        self.tan_src = 0.04                                          # 补水源 TAN (mg-N/L)
        self.ph_src = 7.9

        self.reset()

    def reset(
        self,
        do0: float = 6.8,
        tan0: float = 0.35,
        ph0: float = 7.95,
        tw0: float = 26.5,
        t_hours0: float = 6.0,
    ) -> None:
        """初始化水体状态（含垂向微梯度与隐状态池）。"""
        grad = np.linspace(0.0, 1.0, self.N) if self.N > 1 else np.zeros(1)
        self.do = np.full(self.N, do0, dtype=np.float64) - 0.6 * grad * (1.0 - self.is_biofilter)
        self.tan = np.full(self.N, tan0, dtype=np.float64) + 0.05 * grad
        self.no2 = np.full(self.N, 0.08, dtype=np.float64)
        self.no3 = np.full(self.N, 4.5, dtype=np.float64)
        self.ph = np.full(self.N, ph0, dtype=np.float64) - 0.1 * grad
        self.tw = np.full(self.N, tw0, dtype=np.float64) - 0.5 * grad * (self.depths / max(self.depths.max(), 1.0))
        self.turb = np.full(self.N, 18.0, dtype=np.float64) + 6.0 * self.is_sediment
        self.orp = np.full(self.N, 260.0, dtype=np.float64)

        # 不可直接观测隐状态（有机负荷、藻类丰度、三尺度消化/矿化记忆、OU 噪声）
        self.om = np.full(self.N, 12.0, dtype=np.float64) + 8.0 * self.is_sediment
        self.chl = np.where(self.is_surface > 0.5, 45.0, 18.0) * (1.0 - self.is_biofilter)
        self.feed_lag = np.zeros((self.N, 3), dtype=np.float64)      # 2h / 6h / 18h
        self.cum_feed_24h = np.full(self.N, 25.0, dtype=np.float64) * self.is_culture
        self.ou_do = np.zeros(self.N, dtype=np.float64)
        self.ou_tan = np.zeros(self.N, dtype=np.float64)
        self.ou_tw = np.zeros(self.N, dtype=np.float64)
        self.t_hours = float(t_hours0)
        self.last_act = np.zeros((self.N, 5), dtype=np.float64)

    def snapshot(self) -> dict:
        """保存完整仿真器状态（含 RNG），用于零偏差反事实动作分叉。"""
        return copy.deepcopy({
            "do": self.do, "tan": self.tan, "no2": self.no2, "no3": self.no3,
            "ph": self.ph, "tw": self.tw, "turb": self.turb, "orp": self.orp,
            "om": self.om, "chl": self.chl, "feed_lag": self.feed_lag,
            "cum_feed_24h": self.cum_feed_24h,
            "ou_do": self.ou_do, "ou_tan": self.ou_tan, "ou_tw": self.ou_tw,
            "t_hours": self.t_hours, "last_act": self.last_act,
            "age_days": self.age_days, "rng_state": self.rng.bit_generator.state,
        })

    def restore(self, snap: dict) -> None:
        for k, v in snap.items():
            if k == "rng_state":
                self.rng.bit_generator.state = copy.deepcopy(v)
            else:
                setattr(self, k, copy.deepcopy(v))

    def physics_params(self) -> Dict[str, torch.Tensor | float]:
        """导出与 losses.aquatic_mass_balance_residual 完全对齐的机理参数字典。"""
        return {
            "flow_matrix": torch.tensor(self.Q_flow, dtype=torch.float32),
            "is_aerated": torch.tensor(self.is_aerated, dtype=torch.float32),
            "is_surface": torch.tensor(self.is_surface, dtype=torch.float32),
            "kla_aer_max": self.kla_aer_max,
            "kla_wind": self.kla_wind,
            "q_exch_max": self.q_exch_max,
            "do_src": self.do_src,
            "tan_src": self.tan_src,
        }

    def _do_sat_np(self, tw: np.ndarray, p_atm: float) -> np.ndarray:
        """纯 NumPy Benson & Krause (1984) 溶解氧饱和浓度（避免子步循环内频繁创建 torch.Tensor）。"""
        tk = np.clip(tw, 0.0, 45.0) + 273.15
        inv_tk = 1.0 / tk
        ln_do0 = (
            -139.34411
            + 1.575701e5 * inv_tk
            - 6.642308e7 * (inv_tk ** 2)
            + 1.243800e10 * (inv_tk ** 3)
            - 8.621949e11 * (inv_tk ** 4)
        )
        sal = np.maximum(self.salinity, 0.0)
        sal_corr = sal * (0.017674 - 10.754 * inv_tk + 2140.7 * (inv_tk ** 2))
        return np.exp(ln_do0 - sal_corr) * (p_atm / 101.325)

    def _nh3_np(self, tan: np.ndarray, tw: np.ndarray, ph: np.ndarray) -> np.ndarray:
        """Pure-NumPy Emerson (1975) + US EPA (1989) Eq. 5 + Spotte & Adams (1983) NH3-N (mg-N/L)."""
        tc = np.clip(tw, 0.0, 45.0)
        tk = tc + 273.15
        sal = np.clip(self.salinity, 0.0, 45.0)
        ionic_s = (19.9273 * sal) / (1000.0 - 1.005109 * sal)
        pka = 0.09018 + 2729.92 / tk + (0.1552 - 0.0003142 * tc) * ionic_s
        x = np.clip(math.log(10.0) * (ph - pka), -40.0, 40.0)
        f_nh3 = 1.0 / (1.0 + np.exp(-x))
        return np.maximum(tan, 0.0) * f_nh3

    def _compute_rates(self, act: np.ndarray, weather: np.ndarray) -> Dict[str, np.ndarray]:
        """计算当前瞬时全部物理与生化过程速率 (mg/(L*h) 或 °C/h)。"""
        t_air, p_atm, i_rad, wind, rain, _, t_src = [float(x) for x in weather]
        u_aer = np.clip(act[:, 0], 0.0, 1.0)
        u_feed = np.clip(act[:, 1], 0.0, 1.0)
        u_exch = np.clip(act[:, 2], 0.0, 1.0)
        u_pump = np.clip(act[:, 3], 0.0, 1.0)
        u_drain = np.clip(act[:, 4], 0.0, 1.0)

        do_sat = self._do_sat_np(self.tw, p_atm)
        theta_t = np.power(1.024, np.clip(self.tw - 20.0, -15.0, 20.0))
        q10_bio = np.power(1.07, np.clip(self.tw - 25.0, -15.0, 15.0))

        # 1. 增氧与大气复氧传质
        kla = (self.is_surface * self.kla_wind * wind + self.is_aerated * self.kla_aer_max * u_aer) * theta_t
        j_aer = kla * (do_sat - self.do)

        # 2. 光合作用产氧（Beer-Lambert 深度消光 + Steele 光抑制）
        ke = 0.65 + 0.025 * self.turb
        i_depth = i_rad * np.exp(-ke * self.depths)
        i_opt = 320.0
        f_light = (i_depth / i_opt) * np.exp(1.0 - i_depth / i_opt)
        p_photo = 0.018 * self.chl * f_light * q10_bio * np.where(self.is_biofilter > 0.5, 0.0, 1.0)

        # 3. 养殖生物呼吸 + 藻类呼吸 + 摄食后 SDA 滞后耗氧
        # 缺氧时鱼虾摄食与代谢略受抑（Michaelis-Menten）
        f_o2_resp = self.do / (0.8 + self.do)
        r_fish_base = 0.24 * self.biomass * ((self.ind_weight_g / 10.0) ** -0.22) * q10_bio * f_o2_resp
        r_sda = 0.55 * self.is_culture * self.feed_lag[:, 0] * q10_bio * f_o2_resp
        r_algae = 0.0045 * self.chl * q10_bio
        r_resp = r_fish_base + r_sda + r_algae

        # 4. 生物氧化耗氧：硝化耗氧 (4.57 mg O2 / mg TAN-N) + 有机物矿化/底泥耗氧
        f_o2_nit = self.do / (1.2 + self.do)
        k_nit_base = 0.045 + 0.45 * self.is_biofilter
        r_nit = k_nit_base * self.tan * f_o2_nit * q10_bio
        r_miner_om = (0.012 + 0.015 * self.is_sediment) * self.om * q10_bio * f_o2_resp
        r_bio = 4.57 * r_nit + 0.16 * r_miner_om

        # 5. TAN 排泄 + 残饵/底泥矿化释放
        # 投喂蛋白氮转化：6h 滞后为主，18h 为残饵矿化
        r_excr = 0.055 * self.is_culture * (0.3 * self.biomass / 1.8 + self.feed_lag[:, 1]) * q10_bio
        r_miner = 0.008 * self.om * q10_bio + 0.025 * self.is_culture * self.feed_lag[:, 2]

        # 6. 换水与图内水体输运通量
        q_exch = u_exch * self.q_exch_max
        j_exch_do = q_exch * (self.do_src - self.do)
        j_exch_tan = q_exch * (self.tan_src - self.tan)
        j_exch_ph = q_exch * (self.ph_src - self.ph)
        j_exch_tw = q_exch * (t_src - self.tw)

        # 图输运（受增氧/水泵混合增强 + 热分层轻微抑制）
        dT_strat = max(0.0, float(self.tw[0] - self.tw[-1]))
        mix_factor = (0.5 + 0.5 * float(np.mean(u_aer + u_pump))) / (1.0 + 0.12 * dT_strat)
        q_sum = self.Q_flow.sum(axis=1)
        j_mix_do = mix_factor * (self.Q_flow @ self.do - q_sum * self.do)
        j_mix_tan = mix_factor * (self.Q_flow @ self.tan - q_sum * self.tan)
        j_mix_ph = mix_factor * (self.Q_flow @ self.ph - q_sum * self.ph)
        j_mix_tw = mix_factor * (self.Q_flow @ self.tw - q_sum * self.tw)

        # 7. pH 碳酸盐缓冲动力学（光合耗 CO2 升 pH，呼吸/硝化产酸降 pH，向碱度平衡点 7.85 弛豫）
        dph_dt = (
            0.095 * p_photo
            - 0.075 * r_resp
            - 0.35 * r_nit
            + 0.06 * (7.85 - self.ph)
            + j_exch_ph + j_mix_ph
        )

        # 8. 水温热平衡（太阳短波加热 + 水气对流/蒸发换热 + 降雨降温 + 换水/混合）
        dtw_solar = 0.0014 * i_depth * np.where(self.is_biofilter > 0.5, 0.1, 1.0)
        dtw_air = (0.045 + 0.015 * wind) * (t_air - self.tw) * np.where(self.is_surface > 0.5, 1.0, 0.25)
        dtw_rain = -0.012 * rain * self.is_surface
        dtw_dt = dtw_solar + dtw_air + dtw_rain + j_exch_tw + j_mix_tw + self.ou_tw

        ddo_dt = j_aer + p_photo - r_resp - r_bio + j_exch_do + j_mix_do + self.ou_do
        dtan_dt = r_excr + r_miner - r_nit + j_exch_tan + j_mix_tan + self.ou_tan

        # 隐状态 OM 演化（投喂残饵/粪便增加，矿化与排污清除减少）
        dom_dt = (
            1.6 * self.is_culture * u_feed
            - 0.03 * self.om
            - 0.35 * u_drain * self.om
            - q_exch * 0.5 * self.om
        )

        return {
            "ddo_dt": ddo_dt,
            "dtan_dt": dtan_dt,
            "dph_dt": dph_dt,
            "dtw_dt": dtw_dt,
            "dom_dt": dom_dt,
            "proc_rates": np.stack([p_photo, r_resp, r_bio, r_excr, r_miner, r_nit], axis=-1),
            "do_sat": do_sat,
        }

    def step(
        self,
        act_raw: np.ndarray,
        weather_row: np.ndarray,
        start_day_of_year: float = 180.0,
        obs_dropout_prob: float = 0.0,
    ) -> Dict[str, np.ndarray]:
        """推进一个控制周期 (dt_h = 10 min)，返回归一化观测、真值与过程速率。"""
        act = np.asarray(act_raw, dtype=np.float64)
        if act.ndim == 1:
            act = np.broadcast_to(act[None, :], (self.N, 5)).copy()
        act = np.clip(act, 0.0, 1.0)
        self.last_act = act.copy()

        # 更新 OU 外生随机扰动（反事实分叉时冻结）
        if not self.noise_frozen:
            self.ou_do = 0.90 * self.ou_do + 0.045 * self.rng.standard_normal(self.N)
            self.ou_tan = 0.92 * self.ou_tan + 0.004 * self.rng.standard_normal(self.N)
            self.ou_tw = 0.95 * self.ou_tw + 0.015 * self.rng.standard_normal(self.N)

        # 子步积分
        sub_dt = self.dt_h / self.substeps
        taus = np.array([2.0, 6.0, 18.0], dtype=np.float64)
        decay_f = np.exp(-sub_dt / taus)
        proc_acc = np.zeros((self.N, 6), dtype=np.float64)

        for _ in range(self.substeps):
            # 更新生理投喂滞后池
            self.feed_lag = self.feed_lag * decay_f[None, :] + (1.0 - decay_f[None, :]) * act[:, 1:2]
            rates = self._compute_rates(act, weather_row)
            proc_acc += rates["proc_rates"] / self.substeps

            self.do = np.clip(self.do + sub_dt * rates["ddo_dt"], 0.1, 22.0)
            self.tan = np.clip(self.tan + sub_dt * rates["dtan_dt"], 0.005, 15.0)
            self.ph = np.clip(self.ph + sub_dt * rates["dph_dt"], 5.5, 10.2)
            self.tw = np.clip(self.tw + sub_dt * rates["dtw_dt"], 4.0, 40.0)
            self.om = np.clip(self.om + sub_dt * rates["dom_dt"], 1.0, 120.0)

            # 辅助水质伴随演化
            r_nit = rates["proc_rates"][:, 5]
            self.no2 = np.clip(self.no2 + sub_dt * (0.25 * r_nit - 0.18 * self.no2), 0.0, 5.0)
            self.no3 = np.clip(self.no3 + sub_dt * (0.75 * r_nit - 0.02 * self.no3), 0.1, 80.0)
            self.turb = np.clip(10.0 + 0.65 * self.om + 0.15 * self.chl, 2.0, 150.0)
            self.orp = np.clip(180.0 + 18.0 * self.do - 15.0 * self.tan, 50.0, 480.0)

        # 24h 滑动投喂累计
        decay_24 = math.exp(-self.dt_h / 24.0)
        feed_g_m3 = act[:, 1] * self.max_feed_rate_g_m3_h * self.dt_h
        self.cum_feed_24h = self.cum_feed_24h * decay_24 + feed_g_m3
        self.t_hours += self.dt_h
        self.age_days += self.dt_h / 24.0

        # 构造传感器测量（可叠加测量噪声与可选丢包掩码）
        if self.sensor_noise and (not self.noise_frozen):
            do_m = np.clip(self.do + self.rng.normal(0.0, 0.08, self.N), 0.05, 22.0)
            tan_m = np.clip(self.tan + self.rng.normal(0.0, 0.015, self.N), 0.001, 15.0)
            ph_m = np.clip(self.ph + self.rng.normal(0.0, 0.03, self.N), 5.0, 10.5)
            tw_m = np.clip(self.tw + self.rng.normal(0.0, 0.05, self.N), 2.0, 42.0)
        else:
            do_m, tan_m, ph_m, tw_m = self.do.copy(), self.tan.copy(), self.ph.copy(), self.tw.copy()

        p_atm = float(weather_row[1])
        do_sat_m = self._do_sat_np(tw_m, p_atm)
        nh3_m = self._nh3_np(tan_m, tw_m, ph_m)

        # 14 维归一化水质特征（纯 NumPy 加速）
        core_meas = np.stack([
            (do_m - 6.0) / 4.0,
            np.log1p(np.maximum(tan_m, 0.0) / 0.5),
            (ph_m - 7.8) / 1.0,
            (tw_m - 25.0) / 10.0,
        ], axis=-1).astype(np.float32)
        core_true = np.stack([
            (self.do - 6.0) / 4.0,
            np.log1p(np.maximum(self.tan, 0.0) / 0.5),
            (self.ph - 7.8) / 1.0,
            (self.tw - 25.0) / 10.0,
        ], axis=-1).astype(np.float32)

        mask = np.ones((self.N, 11), dtype=np.float32)
        if obs_dropout_prob > 0.0:
            # 模拟辅助水质（索引 6..10）或 TAN（索引 1）间歇缺失
            drop = (self.rng.random((self.N, 5)) < obs_dropout_prob).astype(np.float32)
            mask[:, 6:11] = 1.0 - drop

        wq = np.zeros((self.N, 14), dtype=np.float32)
        wq[:, 0:4] = core_meas
        wq[:, 4] = np.log1p(nh3_m / 0.02)
        wq[:, 5] = (do_sat_m - do_m) / 4.0
        wq[:, 6] = np.log1p(self.no2 / 0.2) * mask[:, 6]
        wq[:, 7] = np.log1p(self.no3 / 10.0) * mask[:, 7]
        wq[:, 8] = np.log1p(self.turb / 20.0) * mask[:, 8]
        wq[:, 9] = ((self.orp - 250.0) / 150.0) * mask[:, 9]
        wq[:, 10] = (self.salinity / 35.0) * mask[:, 10]
        wq[:, 11] = mask[:, 0:4].mean(axis=-1)
        wq[:, 12] = mask[:, 6:11].mean(axis=-1)
        wq[:, 13] = 0.0

        # 8 维养殖生物状态
        stocking_ind = np.where(self.is_culture > 0.5, self.biomass * 1000.0 / max(self.ind_weight_g, 1.0), 0.0)
        activity = np.clip(self.do / 5.0, 0.1, 1.0) * np.clip(1.0 - np.abs(self.tw - 27.0) / 15.0, 0.2, 1.0)
        bio = np.stack([
            np.log1p(self.biomass / 5.0),
            np.full(self.N, math.log1p(self.ind_weight_g / 50.0)),
            np.log1p(stocking_ind / 50.0),
            np.full(self.N, self.age_days / 180.0),
            activity,
            np.full(self.N, self.protein_frac),
            np.log1p(self.cum_feed_24h / 50.0),
            self.is_culture,
        ], axis=-1).astype(np.float32)

        # 14 维气象环境状态（广播至 N 节点）
        env_1 = encode_weather_to_env(
            weather_row[None, :], np.array([self.t_hours]), start_day_of_year=start_day_of_year
        )[0]
        env = np.broadcast_to(env_1[None, :], (self.N, 14)).copy()

        nh3_true = self._nh3_np(self.tan, self.tw, self.ph)

        return {
            "wq": wq,
            "wq_mask": mask,
            "bio": bio,
            "env": env,
            "act": act.astype(np.float32),
            "core_true_norm": core_true,
            "proc_rates_true": proc_acc.astype(np.float32),
            "phys_state": {
                "do": self.do.copy(),
                "tan": self.tan.copy(),
                "ph": self.ph.copy(),
                "tw": self.tw.copy(),
                "nh3": nh3_true,
            },
        }


class PerturbedAquaculturePlant(AquacultureDigitalTwin):
    """结构失配养殖水体仿真器（Sim-to-Real 代理环境，攻克论文漏洞 3）。

    在标准数字孪生基础上注入 4 类真实塘口必然存在的未建模结构失配：
    1. 关键机理参数大幅偏移：增氧效率衰减 (-30%)、实际生物量偏高 (+35%)、
       呼吸/底泥负荷增强 (+30%)、进水水质恶化 (TAN_src 3 倍升高)；
    2. 未建模生物突发事件（“倒藻”事件）：指定时刻藻类 Chl 骤降 60% 并释放大量有机负荷 OM；
    3. 传感器生物附着漂移与随机丢包：DO 传感器缓慢负向漂移 + 25% 通道随机缺失；
    4. 执行器一阶响应滞后：增氧与换水指令存在机械/管路惯性延迟。
    """

    def __init__(
        self,
        topo: TopologyConfig = TopologyConfig.single_pond_3layer(),
        dt_h: float = 1.0 / 6.0,
        seed: int = 1000,
        kla_scale: float = 0.70,          # 增氧叶轮结垢/电压下降导致传氧效率 -30%
        biomass_scale: float = 1.35,      # 实际存塘生物量比估算高 +35%
        om_scale: float = 1.40,           # 底层沉积有机负荷偏高 +40%
        tan_src_shift: float = 0.12,      # 补水源氨氮恶化（原 0.04 -> 0.12 mg-N/L）
        algal_crash_hour: Optional[float] = 72.0,  # 触发“倒藻”突发事件的仿真时刻
        sensor_drift_max: float = -0.30,  # 生物附着导致 DO 探头最大漂移 (mg/L)
        actuator_lag_alpha: float = 0.65, # 执行器一阶滞后系数 (1.0=无滞后)
        **kwargs,
    ):
        self.kla_scale = kla_scale
        self.biomass_scale = biomass_scale
        self.om_scale = om_scale
        self.algal_crash_hour = algal_crash_hour
        self.sensor_drift_max = sensor_drift_max
        self.actuator_lag_alpha = actuator_lag_alpha
        self._crash_applied = False
        self._drift_do = 0.0
        self._eff_act = None

        base_bio = kwargs.pop("biomass_kg_m3", 1.8)
        super().__init__(topo=topo, dt_h=dt_h, seed=seed, biomass_kg_m3=base_bio * biomass_scale, **kwargs)
        # 注入物理参数失配（注意：模型观测到的 bio 仍按标称值上报，制造真实生物量估计误差！）
        self.nominal_biomass_kg_m3 = base_bio
        self.kla_aer_max *= kla_scale
        self.tan_src = tan_src_shift
        self.om *= om_scale

    def reset(self, *args, **kwargs) -> None:
        super().reset(*args, **kwargs)
        self.om = self.om * getattr(self, "om_scale", 1.0)
        self._crash_applied = False
        self._drift_do = 0.0
        self._eff_act = np.zeros((self.N, 5), dtype=np.float64)

    def snapshot(self) -> dict:
        snap = super().snapshot()
        snap["_crash_applied"] = self._crash_applied
        snap["_drift_do"] = self._drift_do
        snap["_eff_act"] = self._eff_act.copy()
        return snap

    def restore(self, snap: dict) -> None:
        super().restore(snap)
        self._crash_applied = snap["_crash_applied"]
        self._drift_do = snap["_drift_do"]
        self._eff_act = snap["_eff_act"].copy()

    def step(
        self,
        act_raw: np.ndarray,
        weather_row: np.ndarray,
        start_day_of_year: float = 180.0,
        obs_dropout_prob: float = 0.25,
    ) -> Dict[str, np.ndarray]:
        act = np.asarray(act_raw, dtype=np.float64)
        if act.ndim == 1:
            act = np.broadcast_to(act[None, :], (self.N, 5)).copy()

        # 1. 执行器机械/水力一阶滞后
        if self._eff_act is None:
            self._eff_act = act.copy()
        self._eff_act = self.actuator_lag_alpha * act + (1.0 - self.actuator_lag_alpha) * self._eff_act

        # 2. 未建模“倒藻”突发事件：藻类骤降 60%，同时死藻转化为高耗氧有机负荷 OM
        if (
            self.algal_crash_hour is not None
            and (not self._crash_applied)
            and self.t_hours >= self.algal_crash_hour
        ):
            self.chl = self.chl * 0.40
            self.om = self.om + 22.0 * (1.0 - self.is_biofilter)
            self._crash_applied = True

        # 3. 推进底层失配物理状态（使用滞后后的真实执行动作）
        res = super().step(
            self._eff_act, weather_row,
            start_day_of_year=start_day_of_year,
            obs_dropout_prob=obs_dropout_prob,
        )

        # 4. 探头生物附着缓慢漂移（仅污染测量观测 wq，不改变真值 core_true_norm）
        if not self.noise_frozen:
            self._drift_do = max(self.sensor_drift_max, self._drift_do - 0.002 * self.dt_h)
            res["wq"][:, 0] = res["wq"][:, 0] + float(self._drift_do / 4.0)
        # 上报标称生物量而非真实偏移生物量（真实养殖户通常低估存塘量）
        nom_bio = self.nominal_biomass_kg_m3 * self.is_culture
        res["bio"][:, 0] = np.log1p(nom_bio / 5.0).astype(np.float32)
        # 记录指令动作而非内部隐滞后动作
        res["act"] = np.clip(act, 0.0, 1.0).astype(np.float32)
        return res


class IndependentAquaculturePlant:
    """Independent functional-form aquaculture simulator for cross-simulator verification.

    Unlike PerturbedAquaculturePlant (which perturbs parameters of AquacultureDigitalTwin),
    this plant implements genuinely different mathematical laws for every major process:
    1. Weiss (1970) DO solubility polynomial (instead of Benson & Krause 1984);
    2. Concave power-law paddlewheel aeration u_aer^0.82 + Wanninkhof wind transfer v^1.5;
    3. Jassby & Platt (1976) tanh photosynthesis with Chl self-shading & Gaussian thermal curve;
    4. Cooperative Hill-type hypoxia kinetics DO^2 / (K^2 + DO^2) + logistic benthic demand;
    5. Two-stage Erlang compartment cascades for feeding SDA/excretion/mineralization lags;
    6. Exponential Richardson stratification damping exp(-0.18 * dT+) & sublinear mixing;
    7. Nonlinear carbonate-buffer pH stiffness & Dalton evaporative thermal balance;
    8. First-order actuator inertia + heavy-tailed Student-t (df=5) process innovations.
    """

    def __init__(
        self,
        topo: TopologyConfig = TopologyConfig.single_pond_3layer(),
        dt_h: float = 1.0 / 6.0,
        substeps: int = 4,
        biomass_kg_m3: float = 2.0,
        ind_weight_g: float = 16.0,
        salinity_ppt: float = 14.0,
        seed: int = 3000,
        sensor_noise: bool = True,
        actuator_lag_alpha: float = 0.65,
    ):
        self.topo = topo
        self.N = topo.n_nodes
        self.dt_h = dt_h
        self.substeps = substeps
        self.rng = np.random.default_rng(seed)
        self.sensor_noise = sensor_noise
        self.noise_frozen = False
        self.actuator_lag_alpha = actuator_lag_alpha

        self.depths = np.array(topo.depths_m, dtype=np.float64)
        self.is_culture = np.array(topo.is_culture, dtype=np.float64)
        self.is_aerated = np.array(topo.is_aerated, dtype=np.float64)
        self.is_surface = np.array(topo.is_surface, dtype=np.float64)
        self.is_sediment = np.array(topo.is_sediment, dtype=np.float64)
        self.is_biofilter = np.array(topo.is_biofilter, dtype=np.float64)
        self.is_intake = np.array(topo.is_intake, dtype=np.float64)
        self.Q_flow = np.array(topo.flow_rates, dtype=np.float64)

        self.base_biomass_kg_m3 = biomass_kg_m3
        self.biomass = biomass_kg_m3 * self.is_culture
        self.ind_weight_g = ind_weight_g
        self.salinity = np.full(self.N, salinity_ppt, dtype=np.float64)
        self.protein_frac = 0.36
        self.max_feed_rate_g_m3_h = 8.0

        # Independent kinetic/transfer coefficients
        self.kla_aer_max = 0.92
        self.kla_wind_w = 0.011
        self.q_exch_max = 0.16
        self.do_src = 6.9
        self.tan_src = 0.06
        self.ph_src = 7.75
        self.alkalinity_eq_ph = 7.72

        self.reset()

    def reset(
        self,
        init_do: float = 6.3,
        init_tan: float = 0.30,
        init_ph: float = 7.75,
        init_tw: float = 26.5,
        init_chl: float = 52.0,
    ) -> None:
        N = self.N
        self.do = np.full(N, init_do, dtype=np.float64) - 0.30 * self.depths + self.rng.normal(0, 0.15, N)
        self.do = np.clip(self.do, 2.0, 12.0)
        self.tan = np.clip(np.full(N, init_tan, dtype=np.float64) + self.rng.normal(0, 0.04, N), 0.04, 3.0)
        self.no2 = np.full(N, 0.05, dtype=np.float64)
        self.no3 = np.full(N, 3.2, dtype=np.float64)
        self.ph = np.clip(np.full(N, init_ph, dtype=np.float64) - 0.04 * self.depths, 6.8, 8.8)
        self.tw = np.full(N, init_tw, dtype=np.float64) - 0.38 * self.depths
        self.turb = np.full(N, 26.0, dtype=np.float64)
        self.orp = np.full(N, 275.0, dtype=np.float64)
        self.om = np.full(N, 19.0, dtype=np.float64) * (1.0 + 0.35 * self.is_sediment)
        self.chl = np.full(N, init_chl, dtype=np.float64) * np.where(self.is_biofilter > 0.5, 0.05, 1.0)

        # Two-stage Erlang compartment states (stage 1 -> stage 2) for 3 metabolic pathways
        self.feed_s1 = np.zeros((N, 3), dtype=np.float64)
        self.feed_s2 = np.zeros((N, 3), dtype=np.float64)
        self.cum_feed_24h = np.zeros(N, dtype=np.float64)
        self.eff_act = np.zeros((N, 5), dtype=np.float64)

        self.ar_do = np.zeros(N, dtype=np.float64)
        self.ar_tan = np.zeros(N, dtype=np.float64)
        self.ar_tw = np.zeros(N, dtype=np.float64)
        self.t_hours = 0.0
        self.age_days = 45.0
        self.last_act = np.zeros((N, 5), dtype=np.float64)

    def snapshot(self) -> dict:
        return copy.deepcopy({
            "do": self.do, "tan": self.tan, "no2": self.no2, "no3": self.no3,
            "ph": self.ph, "tw": self.tw, "turb": self.turb, "orp": self.orp,
            "om": self.om, "chl": self.chl, "feed_s1": self.feed_s1, "feed_s2": self.feed_s2,
            "cum_feed_24h": self.cum_feed_24h, "eff_act": self.eff_act,
            "ar_do": self.ar_do, "ar_tan": self.ar_tan, "ar_tw": self.ar_tw,
            "t_hours": self.t_hours, "last_act": self.last_act, "age_days": self.age_days,
            "rng_state": self.rng.bit_generator.state,
        })

    def restore(self, snap: dict) -> None:
        for k, v in snap.items():
            if k == "rng_state":
                self.rng.bit_generator.state = copy.deepcopy(v)
            else:
                setattr(self, k, copy.deepcopy(v))

    def physics_params(self) -> Dict[str, torch.Tensor | float]:
        return {
            "flow_matrix": torch.tensor(self.Q_flow, dtype=torch.float32),
            "is_aerated": torch.tensor(self.is_aerated, dtype=torch.float32),
            "is_surface": torch.tensor(self.is_surface, dtype=torch.float32),
            "kla_aer_max": self.kla_aer_max,
            "kla_wind": self.kla_wind_w,
            "q_exch_max": self.q_exch_max,
            "do_src": self.do_src,
            "tan_src": self.tan_src,
        }

    def _do_sat_weiss(self, tw: np.ndarray, p_atm: float) -> np.ndarray:
        """Weiss (1970) empirical DO solubility polynomial (distinct from Benson & Krause 1984)."""
        tk100 = (np.clip(tw, 0.0, 45.0) + 273.15) / 100.0
        sal = np.maximum(self.salinity, 0.0)
        ln_ml = (
            -173.4292
            + 249.6339 / tk100
            + 143.3483 * np.log(tk100)
            - 21.8492 * tk100
            + sal * (-0.033096 + 0.014259 * tk100 - 0.0017000 * (tk100 ** 2))
        )
        return np.exp(ln_ml) * 1.42905 * (p_atm / 101.325)

    def _nh3_np(self, tan: np.ndarray, tw: np.ndarray, ph: np.ndarray) -> np.ndarray:
        tc = np.clip(tw, 0.0, 45.0)
        tk = tc + 273.15
        sal = np.clip(self.salinity, 0.0, 45.0)
        ionic_s = (19.9273 * sal) / (1000.0 - 1.005109 * sal)
        pka = 0.09018 + 2729.92 / tk + (0.1552 - 0.0003142 * tc) * ionic_s
        x = np.clip(math.log(10.0) * (ph - pka), -40.0, 40.0)
        return np.maximum(tan, 0.0) / (1.0 + np.exp(-x))

    def _compute_rates(self, act: np.ndarray, weather: np.ndarray) -> Dict[str, np.ndarray]:
        t_air, p_atm, i_rad, wind, rain, _, t_src = [float(x) for x in weather]
        u_aer = np.clip(act[:, 0], 0.0, 1.0)
        u_feed = np.clip(act[:, 1], 0.0, 1.0)
        u_exch = np.clip(act[:, 2], 0.0, 1.0)
        u_pump = np.clip(act[:, 3], 0.0, 1.0)
        u_drain = np.clip(act[:, 4], 0.0, 1.0)

        do_sat = self._do_sat_weiss(self.tw, p_atm)
        arrh = np.exp(0.0235 * np.clip(self.tw - 20.0, -15.0, 20.0))
        gauss_t = np.exp(-(((self.tw - 27.0) / 11.5) ** 2))
        bio_t = np.exp(0.064 * np.clip(self.tw - 25.0, -15.0, 15.0))

        # 1. Nonlinear concave paddlewheel aeration + Wanninkhof nonlinear wind gas transfer
        kla = (
            self.is_surface * self.kla_wind_w * (max(wind, 0.0) ** 1.5)
            + self.is_aerated * self.kla_aer_max * (np.maximum(u_aer, 1e-6) ** 0.82) * (u_aer > 1e-4)
        ) * arrh
        j_aer = kla * (do_sat - self.do)

        # 2. Jassby & Platt (1976) tanh photosynthesis with chlorophyll self-shading
        ke = 0.45 + 0.018 * self.turb + 0.014 * self.chl
        i_depth = i_rad * np.exp(-ke * self.depths)
        f_light = np.tanh(i_depth / 210.0)
        p_photo = 0.0175 * self.chl * f_light * gauss_t * np.where(self.is_biofilter > 0.5, 0.0, 1.0)

        # 3. Cooperative Hill-type hypoxia kinetics + 2-stage Erlang SDA respiration
        do2 = self.do ** 2
        hill_resp = do2 / (1.15 ** 2 + do2)
        hill_nit = do2 / (1.55 ** 2 + do2)
        r_fish = 0.23 * self.biomass * ((self.ind_weight_g / 10.0) ** -0.20) * bio_t * hill_resp
        r_sda = 0.62 * self.is_culture * self.feed_s2[:, 0] * bio_t * hill_resp
        r_alg = 0.0042 * self.chl * bio_t
        r_resp = r_fish + r_sda + r_alg

        # 4. Nitrification + logistic benthic sediment oxygen demand
        k_nit = 0.042 + 0.42 * self.is_biofilter
        r_nit = k_nit * self.tan * hill_nit * bio_t
        sed_demand = self.is_sediment * (0.28 / (1.0 + np.exp(-0.12 * (self.om - 18.0)))) * bio_t * hill_resp
        r_miner_om = (0.010 * self.om * bio_t * hill_resp) + sed_demand
        r_bio = 4.57 * r_nit + 0.15 * r_miner_om

        # 5. Erlang-delayed excretion & organic nitrogen mineralization
        r_excr = 0.052 * self.is_culture * (0.28 * self.biomass / 1.8 + 1.05 * self.feed_s2[:, 1]) * bio_t
        r_miner = 0.0075 * self.om * bio_t + 0.028 * self.is_culture * self.feed_s2[:, 2]

        # 6. Water exchange & exponential Richardson-damped sublinear graph mixing
        q_exch = u_exch * self.q_exch_max
        j_exch_do = q_exch * (self.do_src - self.do)
        j_exch_tan = q_exch * (self.tan_src - self.tan)
        j_exch_ph = q_exch * (self.ph_src - self.ph)
        j_exch_tw = q_exch * (t_src - self.tw)

        dT_strat = max(0.0, float(self.tw[0] - self.tw[-1]))
        mix_raw = max(0.0, float(np.mean(u_aer + u_pump)))
        mix_factor = (0.35 + 0.65 * (mix_raw ** 0.75)) * math.exp(-0.18 * dT_strat)
        q_sum = self.Q_flow.sum(axis=1)
        j_mix_do = mix_factor * (self.Q_flow @ self.do - q_sum * self.do)
        j_mix_tan = mix_factor * (self.Q_flow @ self.tan - q_sum * self.tan)
        j_mix_ph = mix_factor * (self.Q_flow @ self.ph - q_sum * self.ph)
        j_mix_tw = mix_factor * (self.Q_flow @ self.tw - q_sum * self.tw)

        # 7. Asymmetric carbonate-buffer pH stiffness
        buf_stiff = 0.07 + 0.05 * np.tanh(np.abs(self.ph - self.alkalinity_eq_ph))
        dph_dt = (
            0.088 * p_photo
            - 0.072 * r_resp
            - 0.33 * r_nit
            + buf_stiff * (self.alkalinity_eq_ph - self.ph)
            + j_exch_ph + j_mix_ph
        )

        # 8. Dalton evaporative + radiative thermal balance
        dtw_solar = 0.00135 * i_depth * np.where(self.is_biofilter > 0.5, 0.1, 1.0)
        dtw_air = (0.036 + 0.013 * (max(wind, 0.0) ** 1.15)) * (t_air - self.tw - 0.45) * np.where(self.is_surface > 0.5, 1.0, 0.25)
        dtw_rain = -0.015 * rain * self.is_surface
        dtw_dt = dtw_solar + dtw_air + dtw_rain + j_exch_tw + j_mix_tw + self.ar_tw

        ddo_dt = j_aer + p_photo - r_resp - r_bio + j_exch_do + j_mix_do + self.ar_do
        dtan_dt = r_excr + r_miner - r_nit + j_exch_tan + j_mix_tan + self.ar_tan
        dom_dt = 1.55 * self.is_culture * u_feed - 0.028 * self.om - 0.32 * u_drain * self.om - q_exch * 0.45 * self.om

        return {
            "ddo_dt": ddo_dt, "dtan_dt": dtan_dt, "dph_dt": dph_dt,
            "dtw_dt": dtw_dt, "dom_dt": dom_dt,
            "proc_rates": np.stack([p_photo, r_resp, r_bio, r_excr, r_miner, r_nit], axis=-1),
            "do_sat": do_sat,
        }

    def step(
        self,
        act_raw: np.ndarray,
        weather_row: np.ndarray,
        start_day_of_year: float = 180.0,
        obs_dropout_prob: float = 0.10,
    ) -> Dict[str, np.ndarray]:
        act = np.asarray(act_raw, dtype=np.float64)
        if act.ndim == 1:
            act = np.broadcast_to(act[None, :], (self.N, 5)).copy()
        act = np.clip(act, 0.0, 1.0)
        self.last_act = act.copy()
        self.eff_act = self.actuator_lag_alpha * act + (1.0 - self.actuator_lag_alpha) * self.eff_act

        if not self.noise_frozen:
            # Heavy-tailed Student-t (df=5) innovations scaled to unit std
            t_scale = math.sqrt(3.0 / 5.0)
            self.ar_do = 0.88 * self.ar_do + 0.050 * t_scale * self.rng.standard_t(5.0, self.N)
            self.ar_tan = 0.90 * self.ar_tan + 0.0045 * t_scale * self.rng.standard_t(5.0, self.N)
            self.ar_tw = 0.94 * self.ar_tw + 0.016 * t_scale * self.rng.standard_t(5.0, self.N)

        sub_dt = self.dt_h / self.substeps
        # Two-stage Erlang compartment rates (each stage tau_i/2 -> mean delay = tau_i, bell-shaped impulse)
        stage_taus = np.array([1.2, 3.2, 9.0], dtype=np.float64)
        dec = np.exp(-sub_dt / stage_taus)
        proc_acc = np.zeros((self.N, 6), dtype=np.float64)

        for _ in range(self.substeps):
            self.feed_s1 = self.feed_s1 * dec[None, :] + (1.0 - dec[None, :]) * self.eff_act[:, 1:2]
            self.feed_s2 = self.feed_s2 * dec[None, :] + (1.0 - dec[None, :]) * self.feed_s1
            rates = self._compute_rates(self.eff_act, weather_row)
            proc_acc += rates["proc_rates"] / self.substeps

            self.do = np.clip(self.do + sub_dt * rates["ddo_dt"], 0.1, 22.0)
            self.tan = np.clip(self.tan + sub_dt * rates["dtan_dt"], 0.005, 15.0)
            self.ph = np.clip(self.ph + sub_dt * rates["dph_dt"], 5.5, 10.2)
            self.tw = np.clip(self.tw + sub_dt * rates["dtw_dt"], 4.0, 40.0)
            self.om = np.clip(self.om + sub_dt * rates["dom_dt"], 1.0, 120.0)

            r_nit = rates["proc_rates"][:, 5]
            self.no2 = np.clip(self.no2 + sub_dt * (0.24 * r_nit - 0.17 * self.no2), 0.0, 5.0)
            self.no3 = np.clip(self.no3 + sub_dt * (0.76 * r_nit - 0.02 * self.no3), 0.1, 80.0)
            self.turb = np.clip(10.0 + 0.60 * self.om + 0.16 * self.chl, 2.0, 150.0)
            self.orp = np.clip(180.0 + 18.0 * self.do - 15.0 * self.tan, 50.0, 480.0)

        decay_24 = math.exp(-self.dt_h / 24.0)
        self.cum_feed_24h = self.cum_feed_24h * decay_24 + self.eff_act[:, 1] * self.max_feed_rate_g_m3_h * self.dt_h
        self.t_hours += self.dt_h
        self.age_days += self.dt_h / 24.0

        if self.sensor_noise and (not self.noise_frozen):
            do_m = np.clip(self.do + self.rng.normal(0.0, 0.09, self.N), 0.05, 22.0)
            tan_m = np.clip(self.tan + self.rng.normal(0.0, 0.016, self.N), 0.001, 15.0)
            ph_m = np.clip(self.ph + self.rng.normal(0.0, 0.035, self.N), 5.0, 10.5)
            tw_m = np.clip(self.tw + self.rng.normal(0.0, 0.055, self.N), 2.0, 42.0)
        else:
            do_m, tan_m, ph_m, tw_m = self.do.copy(), self.tan.copy(), self.ph.copy(), self.tw.copy()

        p_atm = float(weather_row[1])
        do_sat_m = self._do_sat_weiss(tw_m, p_atm)
        nh3_m = self._nh3_np(tan_m, tw_m, ph_m)

        core_meas = np.stack([
            (do_m - 6.0) / 4.0,
            np.log1p(np.maximum(tan_m, 0.0) / 0.5),
            (ph_m - 7.8) / 1.0,
            (tw_m - 25.0) / 10.0,
        ], axis=-1).astype(np.float32)
        core_true = np.stack([
            (self.do - 6.0) / 4.0,
            np.log1p(np.maximum(self.tan, 0.0) / 0.5),
            (self.ph - 7.8) / 1.0,
            (self.tw - 25.0) / 10.0,
        ], axis=-1).astype(np.float32)

        mask = np.ones((self.N, 11), dtype=np.float32)
        if obs_dropout_prob > 0.0:
            drop = (self.rng.random((self.N, 5)) < obs_dropout_prob).astype(np.float32)
            mask[:, 6:11] = 1.0 - drop

        wq = np.zeros((self.N, 14), dtype=np.float32)
        wq[:, 0:4] = core_meas
        wq[:, 4] = np.log1p(nh3_m / 0.02)
        wq[:, 5] = (do_sat_m - do_m) / 4.0
        wq[:, 6] = np.log1p(self.no2 / 0.2) * mask[:, 6]
        wq[:, 7] = np.log1p(self.no3 / 10.0) * mask[:, 7]
        wq[:, 8] = np.log1p(self.turb / 20.0) * mask[:, 8]
        wq[:, 9] = ((self.orp - 250.0) / 150.0) * mask[:, 9]
        wq[:, 10] = (self.salinity / 35.0) * mask[:, 10]
        wq[:, 11] = mask[:, 0:4].mean(axis=-1)
        wq[:, 12] = mask[:, 6:11].mean(axis=-1)
        wq[:, 13] = 0.0

        stocking_ind = np.where(self.is_culture > 0.5, self.biomass * 1000.0 / max(self.ind_weight_g, 1.0), 0.0)
        activity = np.clip(self.do / 5.0, 0.1, 1.0) * np.clip(1.0 - np.abs(self.tw - 27.0) / 15.0, 0.2, 1.0)
        bio = np.stack([
            np.log1p(self.biomass / 5.0),
            np.full(self.N, math.log1p(self.ind_weight_g / 50.0)),
            np.log1p(stocking_ind / 50.0),
            np.full(self.N, self.age_days / 180.0),
            activity,
            np.full(self.N, self.protein_frac),
            np.log1p(self.cum_feed_24h / 50.0),
            self.is_culture,
        ], axis=-1).astype(np.float32)

        env_1 = encode_weather_to_env(
            weather_row[None, :], np.array([self.t_hours]), start_day_of_year=start_day_of_year
        )[0]
        env = np.broadcast_to(env_1[None, :], (self.N, 14)).copy()
        nh3_true = self._nh3_np(self.tan, self.tw, self.ph)

        return {
            "wq": wq, "wq_mask": mask, "bio": bio, "env": env,
            "act": act.astype(np.float32),
            "core_true_norm": core_true,
            "proc_rates_true": proc_acc.astype(np.float32),
            "phys_state": {
                "do": self.do.copy(), "tan": self.tan.copy(),
                "ph": self.ph.copy(), "tw": self.tw.copy(), "nh3": nh3_true,
            },
        }



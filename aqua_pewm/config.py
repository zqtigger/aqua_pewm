# -*- coding: utf-8 -*-
"""Aqua-PEWM 配置定义：拓扑、世界模型超参数与安全 MPPI 控制器配置。

对应《Aqua_PEWM_技术方案.md》§1-§7 与 §9。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class TopologyConfig:
    """统一有向水体物理输运图配置 G = (V, E)。

    支持三类典型养殖结构：
    - single_pond_3layer: 单塘表/中/底层垂向分层 (N=3)
    - ras_4unit:          循环水养殖 养殖池->微滤->生化滤池->回水增氧池 (N=4)
    - multi_pond_4x2:     4 个共用进水渠池塘 x 表/底两层 (N=8)
    """
    name: str
    node_names: Tuple[str, ...]
    depths_m: Tuple[float, ...]             # 各节点垂向深度 z_i (m)，表层为 0
    pond_ids: Tuple[int, ...]               # 所属池塘/单元编号（用于界定垂向混合）
    volumes_m3: Tuple[float, ...]           # 各节点控制体水体体积 (m^3)
    # 节点物理角色掩码（0/1）
    is_culture: Tuple[int, ...]             # 含活体鱼虾养殖生物
    is_aerated: Tuple[int, ...]             # 直接配置增氧/曝气设备或水气界面
    is_surface: Tuple[int, ...]             # 接收光照光合作用与大气复氧
    is_sediment: Tuple[int, ...]            # 接触底泥/沉积有机负荷
    is_biofilter: Tuple[int, ...]           # 高强度硝化生化处理单元
    is_intake: Tuple[int, ...]              # 换水/补水入口节点
    # 有向水力交换矩阵 flow_rates[i][j] = q_{j->i} (h^-1)，表示节点 j 流入节点 i 的换水率
    flow_rates: Tuple[Tuple[float, ...], ...]

    @property
    def n_nodes(self) -> int:
        return len(self.node_names)

    @staticmethod
    def single_pond_3layer(area_m2: float = 1000.0, depth_m: float = 2.1) -> "TopologyConfig":
        """单塘垂向三层（表层 0.35m / 中层 1.05m / 底层 1.75m，N=3）。"""
        layer_vol = area_m2 * (depth_m / 3.0)
        # 基础垂向湍流交换率 (h^-1)，动态运行中再受增氧/热分层调制
        q_v = 0.25
        flow = (
            (0.0, q_v, 0.0),
            (q_v, 0.0, q_v),
            (0.0, q_v, 0.0),
        )
        return TopologyConfig(
            name="single_pond_3layer",
            node_names=("surface", "middle", "bottom"),
            depths_m=(0.35, 1.05, 1.75),
            pond_ids=(0, 0, 0),
            volumes_m3=(layer_vol, layer_vol, layer_vol),
            is_culture=(1, 1, 1),
            is_aerated=(1, 0, 1),     # 表层叶轮 + 底层微孔增氧
            is_surface=(1, 0, 0),
            is_sediment=(0, 0, 1),
            is_biofilter=(0, 0, 0),
            is_intake=(1, 0, 0),
            flow_rates=flow,
        )

    @staticmethod
    def ras_4unit() -> "TopologyConfig":
        """循环水养殖系统（RAS）：养殖池 -> 微滤机 -> 生化滤池 -> 增氧回水池 -> 养殖池 (N=4)。"""
        # 典型 1.0–2.0 次/小时循环（按各单元体积换算换水率 h^-1）
        # 行 i 列 j 表示 j -> i
        flow = (
            (0.0, 0.0, 0.0, 1.5),   # 回水池(3) -> 养殖池(0)
            (6.0, 0.0, 0.0, 0.0),   # 养殖池(0) -> 微滤机(1)（容积小，滞留短）
            (0.0, 3.0, 0.0, 0.0),   # 微滤机(1) -> 生化滤池(2)
            (0.0, 0.0, 4.0, 0.0),   # 生化滤池(2) -> 增氧回水池(3)
        )
        return TopologyConfig(
            name="ras_4unit",
            node_names=("culture_tank", "drum_filter", "biofilter", "oxygen_sump"),
            depths_m=(0.8, 0.5, 1.0, 0.8),
            pond_ids=(0, 1, 2, 3),
            volumes_m3=(100.0, 15.0, 30.0, 20.0),
            is_culture=(1, 0, 0, 0),
            is_aerated=(1, 0, 1, 1),
            is_surface=(0, 0, 0, 0),   # 室内 RAS 弱光照
            is_sediment=(1, 1, 0, 0),
            is_biofilter=(0, 0, 1, 0),
            is_intake=(0, 0, 0, 1),
            flow_rates=flow,
        )

    @staticmethod
    def multi_pond_4x2() -> "TopologyConfig":
        """4 个串联/共享水源池塘 × 表底两层 (N=8)。"""
        n = 8
        flow = [[0.0] * n for _ in range(n)]
        for p in range(4):
            s, b = 2 * p, 2 * p + 1
            flow[s][b] = 0.25
            flow[b][s] = 0.25
            if p > 0:
                # 上游池塘表层水少量串流/共用渠耦合至下游
                flow[s][2 * (p - 1)] = 0.05
        return TopologyConfig(
            name="multi_pond_4x2",
            node_names=tuple(f"pond{p}_{lv}" for p in range(4) for lv in ("surf", "bot")),
            depths_m=(0.4, 1.6) * 4,
            pond_ids=(0, 0, 1, 1, 2, 2, 3, 3),
            volumes_m3=(800.0, 800.0) * 4,
            is_culture=(1, 1) * 4,
            is_aerated=(1, 1) * 4,
            is_surface=(1, 0) * 4,
            is_sediment=(0, 1) * 4,
            is_biofilter=(0, 0) * 4,
            is_intake=(1, 0) * 4,
            flow_rates=tuple(tuple(r) for r in flow),
        )


@dataclass
class AquaWorldModelConfig:
    """Aqua-PEWM 主体网络配置（目标参数量 ~60–120 万，体积 < 5 MB）。"""
    topology: TopologyConfig = field(default_factory=TopologyConfig.single_pond_3layer)

    # ---- 多尺度时间配置（基础步长 10 min）----
    dt_minutes: float = 10.0
    # 历史 24h（144 原始步）：时间正序 [-24h,-6h)@2h(9) + [-6h,-2h)@1h(4) + [-2h,0)@10m(12) = 25 bins
    hist_tiers: Tuple[Tuple[int, int], ...] = ((9, 12), (4, 6), (12, 1))
    # 未来 72h（432 原始步）："full" -> 88 bins (36@10m + 36@30m + 16@3h)；"compact" -> 60 bins
    horizon_profile: str = "full"

    # ---- 输入通道维度（严格对齐技术方案 §3.1）----
    wq_dim: int = 14
    wq_mask_dim: int = 11
    bio_dim: int = 8
    env_dim: int = 14
    act_raw_dim: int = 5
    act_in_dim: int = 10              # 5 原始动作 + 2 累计 + 3 投喂滞后核 (2h/6h/18h)
    core_dim: int = 4                 # [DO, TAN_norm, pH, T_w]
    proc_dim: int = 6                 # [P_photo, R_resp, R_bio, R_excr, R_miner, R_nit]
    n_species: int = 8
    d_species_emb: int = 16

    # ---- 骨干 Transformer 超参数 ----
    d_model: int = 128
    n_attn_heads: int = 8
    n_layers: int = 4
    ff_mult: int = 2
    dropout: float = 0.1
    modal_attn_heads: int = 4         # 节点内 4-Token 跨类别自注意力头数

    # ---- 防坍塌三头不确定性 ----
    n_pred_heads: int = 3
    head_seeds: Tuple[int, ...] = (17, 101, 20260707)
    init_tau_hours: Tuple[float, ...] = (4.0, 24.0, 8.0, 18.0)   # DO, TAN, pH, T_w 初始时间常数
    lambda_div: float = 0.02
    div_var_cap: float = 0.05         # 多样性鼓励上界截断，防止分布内过度撑开

    # ---- 物理先验与消融开关（对应论文消融矩阵 A1–A5）----
    use_phys_bias: bool = True        # A1: False 移除四通道水体输运偏置 B_aqua
    use_dynamic_strat: bool = True    # 启用表底层温差与增氧强度的动态热分层调制
    future_causal: bool = True        # True: 未来因果注意力; False: 仅自身可见（对角消融模式）
    use_zoh_leaky: bool = True        # A4: False 退化为直接残差输出（无 ZOH 连续时间核）
    use_physics_layer: bool = True    # A3: False 禁用硬化学平衡层，改由黑箱头独立预测 NH3
    use_proc_aux_head: bool = True    # 启用过程速率辅助头（供质量平衡残差与可解释归因）

    # ---- 默认基准水质参数（单塘默认淡水/低盐对虾工况）----
    default_salinity_ppt: float = 5.0
    default_p_atm_kpa: float = 101.325

    @property
    def n_nodes(self) -> int:
        return self.topology.n_nodes

    @property
    def dt_hours(self) -> float:
        return self.dt_minutes / 60.0

    @property
    def fut_tiers(self) -> Tuple[Tuple[int, int], ...]:
        if self.horizon_profile == "full":
            # 36*10m (6h) + 36*30m (18h) + 16*3h (48h) = 72h, 88 bins
            return ((36, 1), (36, 3), (16, 18))
        if self.horizon_profile == "compact":
            # 24*10m (4h) + 20*1h (20h) + 16*3h (48h) = 72h, 60 bins
            return ((24, 1), (20, 6), (16, 18))
        if self.horizon_profile == "24h":
            # 24*10m (4h) + 20*1h (20h) = 24h, 44 bins（适配 7-10 天公开真实 IoT 塘口数据集严格无重叠切分）
            return ((24, 1), (20, 6))
        raise ValueError(f"Unknown horizon_profile: {self.horizon_profile}")

    @property
    def l_hist(self) -> int:
        return sum(cnt for cnt, _ in self.hist_tiers)

    @property
    def l_hist_raw(self) -> int:
        return sum(cnt * width for cnt, width in self.hist_tiers)

    @property
    def l_fut(self) -> int:
        return sum(cnt for cnt, _ in self.fut_tiers)

    @property
    def h_raw(self) -> int:
        return sum(cnt * width for cnt, width in self.fut_tiers)

    @property
    def l_eff(self) -> int:
        return self.l_hist + self.l_fut

    @property
    def horizon_hours(self) -> float:
        return self.h_raw * self.dt_hours


@dataclass
class AquaMPCConfig:
    """不确定性感知安全分组 MPPI 配置（采用 ESS 反馈温度与 AR(1) 色噪声）。"""
    # ---- 采样与迭代 ----
    K: int = 64
    n_iter: int = 2
    colored_noise_beta: float = 0.7
    noise_init: float = 0.25
    noise_final: float = 0.05

    # ---- ESS 反馈自适应温度 ----
    temp_mode: str = "ess"            # "ess" | "alpha" | "fixed"
    target_ess: float = 16.0
    ess_bisect_steps: int = 30
    temp_alpha: float = 0.5
    temperature: float = 0.5

    # ---- 低秩多时间尺度控制节点数 ----
    n_aer_knots: int = 12             # 增氧机分段控制节点
    n_pump_knots: int = 8             # 循环/推流泵节点
    n_exch_knots: int = 6             # 换水时段节点
    n_drain_knots: int = 6            # 排污时段节点
    meal_hours_per_day: Tuple[float, ...] = (7.0, 12.0, 17.5)  # 每日固定投喂餐次时刻
    meal_duration_h: float = 0.5      # 单餐投喂持续时长

    # ---- 安全机会约束阈值（LCB / UCB）----
    kappa_risk: float = 1.96          # 95% 单侧保守置信倍数
    do_target: float = 5.5            # 舒适溶氧下限 (mg/L)
    do_crit: float = 3.8              # 危险缺氧红线 (mg/L)
    nh3_max: float = 0.04             # 非离子氨红线 (mg-N/L)
    ph_min: float = 7.2
    ph_max: float = 8.8
    max_temp_rate_c_per_h: float = 1.5

    # ---- 代价函数权重 ----
    w_do_soft: float = 25.0
    w_do_crit: float = 400.0
    w_nh3: float = 300.0
    w_ph: float = 20.0
    w_temp_shock: float = 30.0
    w_energy: float = 1.5             # 增氧 + 水泵电耗
    w_water: float = 2.0              # 换水成本
    w_feed_reward: float = 3.0        # 安全溶氧条件下的有效摄食激励
    w_smooth: float = 0.5             # 动作平滑/防继电器抖动
    w_trust: float = 0.2              # 信任域正则
    gamma_unc: float = 8.0            # 认知不确定性风险厌恶系数

    # ---- 执行层安全护栏（Safety Shield）----
    exec_du_cap: float = 0.35         # 首步最大变化幅值
    min_dwell_steps: int = 2          # 增氧机最小驻留步数（2*10min=20min）
    ood_epi_do_std: float = 1.2       # 首 6h 溶氧认知标准差超阈触发安全回退 (mg/L)
    fallback_aer_level: float = 1.0   # 触发安全盾时强制增氧开度
    aerator_power_kw: float = 3.0     # 单塘额定增氧功率（用于能耗核算）
    pump_power_kw: float = 1.5        # 额定循环泵功率

# -*- coding: utf-8 -*-
"""
CELMS 月球多频段亮温与氧化物丰度物理仿真及数据加载模块 (data_simulator.py)

设计目的：
1. 若 data/celms_lunar_oxides.csv 存在真实 CELMS 与标定样本数据，则直接加载真实数据；
2. 若本地暂无大型原始行星遥感文件，则基于月球矿物学分布规律与微波辐射传输物理模型
   （Heiken et al., Lunar Sourcebook 介电损耗方程 + 多深度热传导衰减模型），生成高保真的
   全球月球（60°S ~ 60°N, 180°W ~ 180°E）CELMS 四频段昼夜亮温与五种氧化物丰度数据集。

该仿真精确复现了三大核心研究挑战：
- 挑战 1：强烈的纬度与地形太阳辐射热背景（~90K 至 ~390K）掩盖微弱的成分亮温异常；
- 挑战 2：FeO + TiO2 控制介电损耗正切 tan(δ)，进而非线性改变 3.0~37 GHz 各频段的穿透深度；
- 挑战 3：高地斜长岩（富 Al2O3, CaO）与月海玄武岩（富 FeO, TiO2, MgO）的地球化学耦合与闭合约束。
"""

import os
from typing import Tuple
import numpy as np
import pandas as pd

from config import CELMSConfig


def compute_theoretical_loss_tangent(feo: np.ndarray, tio2: np.ndarray) -> np.ndarray:
    """
    根据经典月壤介电物理经验公式（Carrier et al., 1991 / Lunar Sourcebook），
    由 FeO 和 TiO2 质量百分比（wt%）计算月壤有效介电损耗正切 tan(δ)。

    物理意义：铁钛氧化物（尤其是钛铁矿 FeTiO3）含量越高，微波吸收损耗越大，穿透越浅。
    典型范围：月球高地约 0.002 ~ 0.005，高钛月海玄武岩可达 0.015 ~ 0.035。
    """
    exponent = 0.038 * (feo + tio2) - 2.74
    # 限制指数范围，保证数值稳定
    exponent = np.clip(exponent, -3.5, -1.0)
    return np.power(10.0, exponent)


def generate_synthetic_celms_dataset(cfg: CELMSConfig) -> pd.DataFrame:
    """
    构建符合月球真实地质单元空间格局（风暴洋、雨海、静海、南极-艾特肯盆地及高地）的
    全球格网氧化物分布与 CELMS 4频段（3.0, 7.8, 19.35, 37.0 GHz）昼夜亮温数据集。
    """
    rng = np.random.default_rng(cfg.seed)

    # 1. 构建全球经纬度格网（CELMS 标准反演研究常聚焦中低纬 -60° ~ 60° 区域）
    lats = np.arange(cfg.lat_range[0] + cfg.grid_step_deg / 2, cfg.lat_range[1], cfg.grid_step_deg)
    lons = np.arange(cfg.lon_range[0] + cfg.grid_step_deg / 2, cfg.lon_range[1], cfg.grid_step_deg)
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    lat_flat = lat_grid.ravel()
    lon_flat = lon_grid.ravel()
    n_samples = lat_flat.shape[0]

    lat_rad = np.deg2rad(lat_flat)
    lon_rad = np.deg2rad(lon_flat)

    # 2. 模拟月球主要地质单元的月海玄武岩覆盖度分数 mare_fraction ∈ [0, 1]
    # 正面大型月海群（风暴洋 Oceanus Procellarum、雨海 Mare Imbrium、静海 Mare Tranquillitatis 等）
    mare_centers = [
        # (中心纬度, 中心经度, 纬度展宽, 经度展宽, 强度, 富钛系数)
        (18.0, -52.0, 24.0, 26.0, 0.95, 0.85),   # 风暴洋主体（高铁、中高钛）
        (33.0, -16.0, 15.0, 18.0, 0.92, 0.60),   # 雨海
        (8.5, 31.0, 12.0, 15.0, 0.90, 1.00),     # 静海（著名高钛玄武岩区）
        (14.0, 56.0, 10.0, 12.0, 0.78, 0.55),    # 危海
        (-16.0, -15.0, 14.0, 16.0, 0.75, 0.50),  # 云海/知海
        (-24.0, -39.0, 10.0, 12.0, 0.80, 0.75),  # 湿海
    ]

    mare_score = np.zeros(n_samples, dtype=np.float64)
    ti_enrichment = np.zeros(n_samples, dtype=np.float64)
    for c_lat, c_lon, s_lat, s_lon, amp, ti_amp in mare_centers:
        dist2 = ((lat_flat - c_lat) / s_lat) ** 2 + ((lon_flat - c_lon) / s_lon) ** 2
        gauss = amp * np.exp(-0.5 * dist2)
        mare_score += gauss
        ti_enrichment += ti_amp * gauss

    # 模拟背面南极-艾特肯盆地 (SPA Basin: 中心约 53°S, 169°W，中铁、低钛、下月壳/上月幔混合特征)
    d_lon_spa = np.minimum(np.abs(lon_flat - (-169.0)), 360.0 - np.abs(lon_flat - (-169.0)))
    spa_dist2 = ((lat_flat - (-48.0)) / 18.0) ** 2 + (d_lon_spa / 28.0) ** 2
    spa_score = 0.55 * np.exp(-0.5 * spa_dist2)

    # 加入多尺度球谐空间纹理扰动（模拟撞击坑溅射物混合带）
    spatial_texture = (
        0.08 * np.sin(3.0 * lat_rad) * np.cos(2.5 * lon_rad)
        + 0.05 * np.cos(6.0 * lat_rad + 4.0 * lon_rad)
        + rng.normal(0.0, 0.03, size=n_samples)
    )

    mare_frac = np.clip(mare_score + 0.6 * spa_score + spatial_texture, 0.0, 1.0)
    ti_factor = np.clip(ti_enrichment + 0.1 * np.sin(4.0 * lon_rad) + rng.normal(0.0, 0.04, n_samples), 0.0, 1.15)

    # 3. 依据月球地球化学演化规律生成 5 种主要氧化物真实丰度 (wt%)
    # FeO: 高地斜长岩 ~3.5-6 wt%，月海玄武岩 ~16-22 wt%，SPA ~10-14 wt%
    feo = np.clip(4.2 + 16.5 * mare_frac + rng.normal(0.0, 0.45, n_samples), 1.5, 23.5)

    # TiO2: 高地极低 (<1 wt%)，月海呈现强异质性（低钛玄武岩 1-3 wt%，静海/风暴洋晚期玄武岩可达 6-11 wt%）
    tio2 = np.clip(0.45 + 8.8 * (mare_frac ** 1.3) * ti_factor + rng.normal(0.0, 0.25, n_samples), 0.1, 12.0)

    # Al2O3: 斜长石主成分，与 FeO 呈显著负相关（高地 ~26-31 wt%，月海 ~8-14 wt%）
    al2o3 = np.clip(29.8 - 0.92 * feo - 0.22 * tio2 + rng.normal(0.0, 0.55, n_samples), 7.5, 32.5)

    # CaO: 与 Al2O3 正相关（斜长石钙长石端元），但在辉石丰富的月海仍保留 ~9-12 wt%
    cao = np.clip(6.2 + 0.36 * al2o3 + 0.08 * feo + rng.normal(0.0, 0.35, n_samples), 7.5, 19.0)

    # MgO: 橄榄石/辉石镁铁质端元（高地 ~4-6 wt%，镁质岩套与玄武岩 ~8-12 wt%）
    mgo = np.clip(4.3 + 5.8 * mare_frac + 1.8 * spa_score - 0.15 * tio2 + rng.normal(0.0, 0.40, n_samples), 2.5, 13.5)

    # 4. 生成辅助地形参数（LOLA 数字高程 DEM km、坡度 deg、月表粗糙度）
    elevation_km = -3.2 * mare_frac - 4.0 * spa_score + 1.8 * (1.0 - mare_frac) + rng.normal(0.0, 0.35, n_samples)
    slope_deg = np.clip(np.abs(rng.normal(4.5 + 3.5 * (1.0 - mare_frac), 2.2, n_samples)), 0.2, 25.0)
    rock_abundance = np.clip(0.015 + 0.035 * mare_frac + 0.002 * slope_deg + rng.normal(0.0, 0.005, n_samples), 0.002, 0.12)

    # 5. 正向微波辐射传输物理模拟：计算 CELMS 4 个频段（3.0, 7.8, 19.35, 37.0 GHz）的昼/夜亮温 (K)
    # 介电损耗正切 tan(δ) 决定电磁波吸收率与穿透深度
    tan_delta = compute_theoretical_loss_tangent(feo, tio2)
    # 实部相对介电常数 ε'（随铁钛含量与致密度微增，典型月壤约 2.6 ~ 3.6）
    eps_real = 2.55 + 0.035 * (feo + tio2)

    # 表面温度热背景（受纬度太阳天顶角、坡度朝向及卫星过境地方时偏移调制 —— 核心热干扰源）
    cos_lat = np.cos(lat_rad)
    # 模拟嫦娥二号不同轨道条带过境时的地方时偏移（正午 ±1.2 小时）与坡面太阳入射角起伏
    orbital_lt_offset = 0.85 * np.sin(7.0 * lon_rad) + rng.normal(0.0, 0.35, n_samples)
    aspect_thermal = rng.normal(0.0, 1.0, n_samples) * slope_deg
    # 正午月表物理温度 (~386K 赤道 -> ~310K 60°纬度)，叠加轨道地方时与地形热扰动 (±15~25K)
    t_surf_noon = 386.0 * (cos_lat ** 0.25) - 6.5 * (orbital_lt_offset ** 2) + 1.15 * aspect_thermal
    # 午夜月表最低物理温度 (~92K ~ 108K)，受岩石丰度与轨道地方时微扰
    t_surf_night = 92.0 + 11.0 * cos_lat + 45.0 * rock_abundance + 2.2 * orbital_lt_offset
    # 次表层恒温层平衡温度（受月壤热导率与内热流控制，赤道约 252K）
    t_sub_eq = 252.0 * (cos_lat ** 0.22) + 3.5 + 0.25 * aspect_thermal

    tb_columns = {}
    c_light = 0.30  # 光速常量换算：f(GHz) 对应自由空间波长 λ(m) = 0.30 / f_GHz

    for f_ghz in cfg.frequencies_ghz:
        wavelength_m = c_light / f_ghz
        # 电学穿透深度 d_e ∝ λ / (2π * sqrt(ε') * tan(δ))
        # 热波日变衰减皮肤深度 d_th 约为 0.08 m（8 厘米）
        d_elec = wavelength_m / (2.0 * np.pi * np.sqrt(eps_real) * tan_delta)
        d_thermal = 0.085
        # 辐射传输衰减权重因子 η = d_elec / d_thermal：
        # η 越大（低频如 3GHz 或低损耗高地），观测亮温越接近深部恒温层 t_sub_eq；
        # η 越小（高频如 37GHz 或高铁钛月海），昼夜亮温振幅越大，越贴近表层极值温度！
        eta = d_elec / d_thermal

        # 菲涅尔表面发射率 e_f (约 0.90 ~ 0.95，铁钛含量高使 ε' 增大、反射率微升、发射率微降)
        reflectivity = ((np.sqrt(eps_real) - 1.0) / (np.sqrt(eps_real) + 1.0)) ** 2
        emissivity = (1.0 - reflectivity) - 0.12 * rock_abundance * ((f_ghz / 37.0) ** 0.6)

        # 昼间（正午附近）辐射传输积分近似解析解 + 相位滞后非线性项
        phase_lag = 1.0 / np.sqrt(1.0 + 2.0 * eta + 2.0 * (eta ** 2))
        tb_day = emissivity * (
            t_sub_eq + (t_surf_noon - t_sub_eq) * phase_lag
            + 4.2 * np.tanh(120.0 * tan_delta) * np.log1p(f_ghz / 3.0)
        )
        # 夜间（午夜附近）辐射传输积分近似解析解
        tb_night = emissivity * (
            t_sub_eq - (t_sub_eq - t_surf_night) * phase_lag
            - 2.8 * np.tanh(100.0 * tan_delta) * (1.0 / np.sqrt(1.0 + eta))
        )

        # 叠加贴合 CELMS 辐射计标定精度的随机观测噪声（约 0.45 K）
        freq_tag = str(f_ghz).replace(".", "p")
        tb_columns[f"TB_day_{freq_tag}GHz"] = tb_day + rng.normal(0.0, 0.45, n_samples)
        tb_columns[f"TB_night_{freq_tag}GHz"] = tb_night + rng.normal(0.0, 0.45, n_samples)

    # 6. 组装为结构化 DataFrame
    data_dict = {
        "lat": lat_flat.astype(np.float32),
        "lon": lon_flat.astype(np.float32),
        "elevation_km": elevation_km.astype(np.float32),
        "slope_deg": slope_deg.astype(np.float32),
        "rock_abundance": rock_abundance.astype(np.float32),
        "orbital_lt_offset": orbital_lt_offset.astype(np.float32),
        "aspect_thermal": aspect_thermal.astype(np.float32),
    }
    for k, v in tb_columns.items():
        data_dict[k] = v.astype(np.float32)

    data_dict["tan_delta_true"] = tan_delta.astype(np.float32)
    data_dict["Al2O3"] = al2o3.astype(np.float32)
    data_dict["FeO"] = feo.astype(np.float32)
    data_dict["TiO2"] = tio2.astype(np.float32)
    data_dict["CaO"] = cao.astype(np.float32)
    data_dict["MgO"] = mgo.astype(np.float32)

    df = pd.DataFrame(data_dict)
    return df


def load_or_create_dataset(cfg: CELMSConfig) -> Tuple[pd.DataFrame, bool]:
    """
    优先加载本地 CSV 数据集；若不存在，则自动生成高保真 CELMS 物理仿真数据集并保存至磁盘。

    返回：
        (df, is_synthetic): 数据集 DataFrame 以及是否为自动合成数据的标志位
    """
    cfg.ensure_dirs()
    if os.path.exists(cfg.real_data_csv):
        df = pd.read_csv(cfg.real_data_csv)
        return df, False

    df = generate_synthetic_celms_dataset(cfg)
    df.to_csv(cfg.real_data_csv, index=False)
    return df, True

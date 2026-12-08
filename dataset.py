# -*- coding: utf-8 -*-
"""
物理衍生特征工程与 PyTorch 数据集封装模块 (dataset.py)

核心功能：
将原始 CELMS 4频段昼夜亮温与地理地形参数，转化为：
1. 频段级多深度特征张量 X_freq: 形状 [N, 4, D_freq]
   每个频段包含：[昼间亮温, 夜间亮温, 昼夜亮温差 ΔTB, 昼夜亮温比值, 与3.0GHz深层参考温差, 归一化频段指数 NBTDI]
2. 环境与热背景条件向量 X_env: 形状 [N, D_env]
   包含：[cos(纬度), sin(纬度), |纬度|/90, sin(经度), cos(经度), 高程, 坡度, 岩石丰度, 全频段平均热基线]
   用于输入模型的“热辐射背景解耦门控模块 (TBDM)”，显式剥离纬度与地形引起的非成分热效应。
"""

from typing import Dict, Tuple
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from config import CELMSConfig
from data_simulator import compute_theoretical_loss_tangent


class StandardScalerNP:
    """轻量级 NumPy 特征标准化器（支持多维张量按最后一维均值-方差归一化）"""

    def __init__(self):
        self.mean_: np.ndarray = None
        self.std_: np.ndarray = None

    def fit(self, x: np.ndarray) -> "StandardScalerNP":
        axes = tuple(range(x.ndim - 1))
        self.mean_ = np.mean(x, axis=axes, keepdims=True).astype(np.float32)
        self.std_ = np.std(x, axis=axes, keepdims=True).astype(np.float32)
        self.std_ = np.where(self.std_ < 1e-6, 1.0, self.std_)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean_) / self.std_).astype(np.float32)

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)


def build_physical_features(df: pd.DataFrame, cfg: CELMSConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    从原始数据表构造面向 PG-TDFNet 的物理先验特征张量。

    返回：
        x_freq: [N, 4, 7]  4个微波频段的多维亮温与跨深度物理特征
        x_env:  [N, 9]     热辐射背景与地理地形环境条件特征
        y_oxides: [N, 5]   目标五种氧化物真实丰度 (wt%)
        y_tandelta: [N, 1] 理论介电损耗正切参考值（用于辅助物理分支监督）
    """
    freq_tags = [str(f).replace(".", "p") for f in cfg.frequencies_ghz]
    tb_days = np.stack([df[f"TB_day_{tag}GHz"].values for tag in freq_tags], axis=1)     # [N, 4]
    tb_nights = np.stack([df[f"TB_night_{tag}GHz"].values for tag in freq_tags], axis=1) # [N, 4]

    # 1. 构造频段级物理敏感特征 (对介电损耗 tan δ 敏感，抑制纯太阳辐射偏移)
    delta_tb = tb_days - tb_nights                                      # 昼夜亮温振幅 ΔTB [N, 4]
    mean_tb = 0.5 * (tb_days + tb_nights)                               # 昼夜平均亮温 [N, 4]
    ratio_tb = tb_days / np.clip(tb_nights, 10.0, None)                 # 昼夜亮温比值 [N, 4]

    # 以最深穿透的 3.0 GHz 频段为深层基准，计算各频段相对于深层的热梯度与归一化亮温差指数 (NBTDI)
    tb_day_ref = tb_days[:, [0]]
    tb_night_ref = tb_nights[:, [0]]
    nbtdi_day = (tb_days - tb_day_ref) / np.clip(tb_days + tb_day_ref, 10.0, None)
    nbtdi_night = (tb_nights - tb_night_ref) / np.clip(tb_nights + tb_night_ref, 10.0, None)

    # 拼接每个频段的 7 个特征通道 -> 形状 [N, 4, 7]
    x_freq = np.stack(
        [tb_days, tb_nights, delta_tb, mean_tb, ratio_tb, nbtdi_day, nbtdi_night],
        axis=-1,
    ).astype(np.float32)

    # 2. 构造热辐射背景与地理地形环境条件向量 -> 形状 [N, 9]
    lat_rad = np.deg2rad(df["lat"].values)
    lon_rad = np.deg2rad(df["lon"].values)
    cos_lat = np.cos(lat_rad)
    sin_lat = np.sin(lat_rad)
    abs_lat_norm = np.abs(df["lat"].values) / 90.0
    sin_lon = np.sin(lon_rad)
    cos_lon = np.cos(lon_rad)

    elevation = df["elevation_km"].values if "elevation_km" in df.columns else np.zeros_like(cos_lat)
    slope = df["slope_deg"].values if "slope_deg" in df.columns else np.zeros_like(cos_lat)
    rock = df["rock_abundance"].values if "rock_abundance" in df.columns else np.zeros_like(cos_lat)
    lt_offset = df["orbital_lt_offset"].values if "orbital_lt_offset" in df.columns else np.zeros_like(cos_lat)
    aspect_th = df["aspect_thermal"].values if "aspect_thermal" in df.columns else np.zeros_like(cos_lat)
    thermal_baseline = np.mean(mean_tb, axis=1)  # 局部宏观热辐射基线温度

    x_env = np.stack(
        [cos_lat, sin_lat, abs_lat_norm, sin_lon, cos_lon, elevation, slope, rock, lt_offset, aspect_th, thermal_baseline],
        axis=-1,
    ).astype(np.float32)

    # 3. 提取氧化物目标标签与理论介电损耗正切标签
    y_oxides = df[cfg.oxide_names].values.astype(np.float32)
    if "tan_delta_true" in df.columns:
        y_tandelta = df[["tan_delta_true"]].values.astype(np.float32)
    else:
        td = compute_theoretical_loss_tangent(df["FeO"].values, df["TiO2"].values)
        y_tandelta = td[:, None].astype(np.float32)

    return x_freq, x_env, y_oxides, y_tandelta


class CELMSLunarDataset(Dataset):
    """CELMS 月球氧化物丰度反演 PyTorch 数据集"""

    def __init__(self, x_freq: np.ndarray, x_env: np.ndarray, y_oxides: np.ndarray, y_tandelta: np.ndarray):
        self.x_freq = torch.from_numpy(x_freq)
        self.x_env = torch.from_numpy(x_env)
        self.y_oxides = torch.from_numpy(y_oxides)
        self.y_tandelta = torch.from_numpy(y_tandelta)

    def __len__(self) -> int:
        return self.x_freq.shape[0]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "x_freq": self.x_freq[idx],
            "x_env": self.x_env[idx],
            "y_oxides": self.y_oxides[idx],
            "y_tandelta": self.y_tandelta[idx],
        }


def create_dataloaders(
    df: pd.DataFrame, cfg: CELMSConfig
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, StandardScalerNP], Dict[str, np.ndarray]]:
    """
    执行空间分层随机划分、特征标准化（仅在训练集上 fit 防止数据泄露）并构建 DataLoader。
    """
    x_freq, x_env, y_oxides, y_tandelta = build_physical_features(df, cfg)
    n_total = x_freq.shape[0]

    # 固定随机种子打乱索引并划分训练/验证/测试集
    rng = np.random.default_rng(cfg.seed)
    indices = rng.permutation(n_total)
    n_train = int(n_total * cfg.split_ratios[0])
    n_val = int(n_total * cfg.split_ratios[1])

    train_idx = indices[:n_train]
    val_idx = indices[n_train : n_train + n_val]
    test_idx = indices[n_train + n_val :]

    # 仅使用训练集统计量拟合标准化器
    freq_scaler = StandardScalerNP().fit(x_freq[train_idx])
    env_scaler = StandardScalerNP().fit(x_env[train_idx])

    x_freq_norm = freq_scaler.transform(x_freq)
    x_env_norm = env_scaler.transform(x_env)

    train_ds = CELMSLunarDataset(x_freq_norm[train_idx], x_env_norm[train_idx], y_oxides[train_idx], y_tandelta[train_idx])
    val_ds = CELMSLunarDataset(x_freq_norm[val_idx], x_env_norm[val_idx], y_oxides[val_idx], y_tandelta[val_idx])
    test_ds = CELMSLunarDataset(x_freq_norm[test_idx], x_env_norm[test_idx], y_oxides[test_idx], y_tandelta[test_idx])

    use_pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, pin_memory=use_pin)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size * 2, shuffle=False, pin_memory=use_pin)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size * 2, shuffle=False, pin_memory=use_pin)

    scalers = {"freq": freq_scaler, "env": env_scaler}
    split_info = {
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "x_freq_norm_all": x_freq_norm,
        "x_env_norm_all": x_env_norm,
        "y_oxides_all": y_oxides,
    }
    return train_loader, val_loader, test_loader, scalers, split_info

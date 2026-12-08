# -*- coding: utf-8 -*-
"""
全球月球氧化物丰度反演推理与科研可视化模块 (predict_and_visualize.py)

功能：
1. 使用训练好的 PG-TDFNet 对全球月球格网进行批量低显存推理；
2. 绘制全球五种主要氧化物（Al2O3, FeO, TiO2, CaO, MgO）反演丰度分布图（对标 2.png 科研制图风格）；
3. 绘制测试集反演散点拟合图及 PG-TDFNet 与基线 MLP 的误差对比柱状图。
"""

import os
from typing import Dict, List
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")  # 使用无头渲染后端，节省内存并兼容服务器/终端环境
import matplotlib.pyplot as plt

from config import CELMSConfig


def setup_chinese_font() -> None:
    """配置 Matplotlib 中文字体支持（优先适配 Windows 微软雅黑/黑体）"""
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


@torch.no_grad()
def predict_full_globe(
    model: torch.nn.Module,
    x_freq_norm: np.ndarray,
    x_env_norm: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> Dict[str, np.ndarray]:
    """
    对全球格网样本执行分批推理，严格控制显存峰值。
    """
    model.eval()
    n_samples = x_freq_norm.shape[0]
    preds_list = []
    td_list = []

    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        xf = torch.from_numpy(x_freq_norm[start:end]).to(device)
        xe = torch.from_numpy(x_env_norm[start:end]).to(device)
        out = model(xf, xe)
        preds_list.append(out["oxides_pred"].cpu().numpy())
        if "tan_delta_pred" in out:
            td_list.append(out["tan_delta_pred"].cpu().numpy())

    result = {"oxides_pred": np.concatenate(preds_list, axis=0)}
    if td_list:
        result["tan_delta_pred"] = np.concatenate(td_list, axis=0)
    return result


def plot_global_oxide_maps(
    df: pd.DataFrame,
    oxides_pred: np.ndarray,
    cfg: CELMSConfig,
    save_path: str,
) -> None:
    """
    绘制全球月球五种氧化物（参考值 vs PG-TDFNet 反演值 vs 绝对残差）空间分布图。
    """
    setup_chinese_font()
    lats = np.sort(df["lat"].unique())
    lons = np.sort(df["lon"].unique())
    n_lat, n_lon = len(lats), len(lons)

    # 若并非规则矩形格网（例如稀疏采样点表），则采用散点空间分布图绘制
    is_regular_grid = (len(df) == n_lat * n_lon)

    fig, axes = plt.subplots(len(cfg.oxide_names), 3, figsize=(16, 13), constrained_layout=True)
    fig.suptitle(
        "基于 CELMS 多频段亮温数据的全球月球表面氧化物丰度反演结果 (PG-TDFNet)",
        fontsize=15,
        fontweight="bold",
    )

    extent = [cfg.lon_range[0], cfg.lon_range[1], cfg.lat_range[0], cfg.lat_range[1]]

    for i, ox_name in enumerate(cfg.oxide_names):
        y_true = df[ox_name].values
        y_hat = oxides_pred[:, i]
        abs_err = np.abs(y_hat - y_true)

        vmin = float(np.percentile(y_true, 1))
        vmax = float(np.percentile(y_true, 99))
        err_max = float(np.percentile(abs_err, 98))

        if is_regular_grid:
            # 按 (lat, lon) 排序重塑为二维全球地图矩阵，origin='lower' 对应南纬在下、北纬在上
            sort_idx = np.lexsort((df["lon"].values, df["lat"].values))
            true_map = y_true[sort_idx].reshape(n_lat, n_lon)
            pred_map = y_hat[sort_idx].reshape(n_lat, n_lon)
            err_map = abs_err[sort_idx].reshape(n_lat, n_lon)

            im0 = axes[i, 0].imshow(true_map, extent=extent, origin="lower", cmap="jet", vmin=vmin, vmax=vmax, aspect="auto")
            im1 = axes[i, 1].imshow(pred_map, extent=extent, origin="lower", cmap="jet", vmin=vmin, vmax=vmax, aspect="auto")
            im2 = axes[i, 2].imshow(err_map, extent=extent, origin="lower", cmap="magma", vmin=0.0, vmax=err_max, aspect="auto")
        else:
            im0 = axes[i, 0].scatter(df["lon"], df["lat"], c=y_true, s=4, cmap="jet", vmin=vmin, vmax=vmax)
            im1 = axes[i, 1].scatter(df["lon"], df["lat"], c=y_hat, s=4, cmap="jet", vmin=vmin, vmax=vmax)
            im2 = axes[i, 2].scatter(df["lon"], df["lat"], c=abs_err, s=4, cmap="magma", vmin=0.0, vmax=err_max)

        axes[i, 0].set_title(f"{ox_name} 参考真值 (wt%)", fontsize=11)
        axes[i, 1].set_title(f"{ox_name} PG-TDFNet 反演结果 (wt%)", fontsize=11)
        axes[i, 2].set_title(f"{ox_name} 绝对误差 |Δ| (wt%)", fontsize=11)

        for col_idx, im in enumerate([im0, im1, im2]):
            axes[i, col_idx].set_ylabel("纬度 (°)")
            if i == len(cfg.oxide_names) - 1:
                axes[i, col_idx].set_xlabel("经度 (°)")
            fig.colorbar(im, ax=axes[i, col_idx], fraction=0.035, pad=0.02)

    plt.savefig(save_path, dpi=200)
    plt.close(fig)


def plot_evaluation_summary(
    y_test: np.ndarray,
    pred_pg: np.ndarray,
    oxide_names: List[str],
    history_pg: List[Dict[str, float]],
    metrics_pg: Dict[str, Dict[str, float]],
    metrics_mlp: Dict[str, Dict[str, float]],
    save_path: str,
) -> None:
    """
    绘制模型训练收敛曲线、PG-TDFNet vs Baseline MLP 指标对比图及重点氧化物测试集散点图。
    """
    setup_chinese_font()
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5), constrained_layout=True)
    fig.suptitle("PG-TDFNet 模型收敛性、基线对比与测试集反演精度评估", fontsize=15, fontweight="bold")

    # 1. 训练与验证损失收敛曲线（对数纵轴清晰展示后期精细收敛）
    epochs = [item["epoch"] for item in history_pg]
    train_loss = [item["train_huber"] for item in history_pg]
    val_loss = [item["val_huber"] for item in history_pg]
    axes[0, 0].plot(epochs, train_loss, label="训练集 Huber 损失", linewidth=1.8)
    axes[0, 0].plot(epochs, val_loss, label="验证集 Huber 损失", linewidth=1.8, linestyle="--")
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_title("PG-TDFNet 训练收敛曲线 (对数尺度)")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Huber Loss (log)")
    axes[0, 0].grid(True, which="both", alpha=0.3)
    axes[0, 0].legend()

    # 2. 与传统 Baseline MLP 的测试集 RMSE 柱状对比
    x_pos = np.arange(len(oxide_names))
    width = 0.36
    rmse_pg = [metrics_pg[ox]["RMSE"] for ox in oxide_names]
    if metrics_mlp:
        rmse_base = [metrics_mlp[ox]["RMSE"] for ox in oxide_names]
        axes[0, 1].bar(x_pos - width / 2, rmse_base, width, label="Baseline MLP (无物理约束)", color="#8da0cb")
        axes[0, 1].bar(x_pos + width / 2, rmse_pg, width, label="PG-TDFNet (本文模型)", color="#fc8d62")
    else:
        axes[0, 1].bar(x_pos, rmse_pg, width, label="PG-TDFNet (本文模型)", color="#fc8d62")
    axes[0, 1].set_xticks(x_pos)
    axes[0, 1].set_xticklabels(oxide_names)
    axes[0, 1].set_ylabel("测试集 RMSE (wt% ↓)")
    axes[0, 1].set_title("各氧化物反演均方根误差 (RMSE) 对比")
    axes[0, 1].grid(True, axis="y", alpha=0.3)
    axes[0, 1].legend()

    # 3. 核心三种氧化物 (Al2O3, FeO, TiO2) + CaO 测试集预测拟合散点图
    scatter_indices = [(0, 2, 0), (1, 0, 1), (1, 1, 2), (1, 2, 3)]  # (row, col, oxide_idx)
    for r, c, ox_i in scatter_indices:
        ox_name = oxide_names[ox_i]
        yt = y_test[:, ox_i]
        yp = pred_pg[:, ox_i]
        lo = min(float(yt.min()), float(yp.min()))
        hi = max(float(yt.max()), float(yp.max()))

        axes[r, c].scatter(yt, yp, s=8, alpha=0.35, color="#2b8cbe", edgecolors="none")
        axes[r, c].plot([lo, hi], [lo, hi], "r--", linewidth=1.5, label="1:1 理想拟合线")
        r2_val = metrics_pg[ox_name]["R2"]
        rmse_val = metrics_pg[ox_name]["RMSE"]
        axes[r, c].set_title(f"{ox_name} 测试集拟合 (RMSE={rmse_val:.3f} wt%, R²={r2_val:.4f})")
        axes[r, c].set_xlabel(f"真实 {ox_name} 丰度 (wt%)")
        axes[r, c].set_ylabel(f"反演 {ox_name} 丰度 (wt%)")
        axes[r, c].grid(True, alpha=0.3)
        axes[r, c].legend(loc="upper left")

    plt.savefig(save_path, dpi=200)
    plt.close(fig)

# -*- coding: utf-8 -*-
"""
模型训练、验证、消融基线对比与显存监控主程序 (train.py)

使用方法：
    python train.py

核心特性（专为 4GB 显存显卡设计）：
1. 自动检测 GPU 并开启混合精度训练 (AMP)，实时汇报显存峰值占用；
2. 同时训练传统 Baseline MLP 与本文提出的物理引导网络 PG-TDFNet，定量对比反演指标；
3. 自动保存最优模型权重、评估指标 JSON，并生成全球月球氧化物反演图与精度对比图。
"""

import json
import os
import random
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import CELMSConfig
from data_simulator import load_or_create_dataset
from dataset import create_dataloaders
from losses import PhysicsGuidedOxideLoss
from models import PGTDFNet, BaselineMLP, count_parameters
from predict_and_visualize import (
    predict_full_globe,
    plot_global_oxide_maps,
    plot_evaluation_summary,
)


def set_random_seed(seed: int) -> None:
    """固定所有随机数种子，确保实验结果完全可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    oxide_names: List[str],
    sum_bounds: Tuple[float, float] = (38.0, 62.0),
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, float]]:
    """
    计算每种氧化物的 RMSE、MAE、R²，以及整体地球化学物理违背率。
    """
    per_oxide = {}
    rmses, maes, r2s = [], [], []

    for i, name in enumerate(oxide_names):
        yt = y_true[:, i]
        yp = y_pred[:, i]
        mse = float(np.mean((yp - yt) ** 2))
        rmse = float(np.sqrt(mse))
        mae = float(np.mean(np.abs(yp - yt)))
        ss_res = float(np.sum((yt - yp) ** 2))
        ss_tot = float(np.sum((yt - np.mean(yt)) ** 2)) + 1e-8
        r2 = float(1.0 - ss_res / ss_tot)

        per_oxide[name] = {"RMSE": round(rmse, 4), "MAE": round(mae, 4), "R2": round(r2, 4)}
        rmses.append(rmse)
        maes.append(mae)
        r2s.append(r2)

    # 统计地球化学合理性违背比例（出现负丰度，或五种氧化物总和越出合理物理区间）
    has_negative = np.any(y_pred < 0.0, axis=1)
    total_sum = np.sum(y_pred, axis=1)
    out_of_closure = (total_sum < sum_bounds[0]) | (total_sum > sum_bounds[1])
    violation_rate = float(np.mean(has_negative | out_of_closure) * 100.0)

    overall = {
        "Mean_RMSE": round(float(np.mean(rmses)), 4),
        "Mean_MAE": round(float(np.mean(maes)), 4),
        "Mean_R2": round(float(np.mean(r2s)), 4),
        "Physical_Violation_Rate_Pct": round(violation_rate, 3),
    }
    return per_oxide, overall


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    huber_delta: float = 1.0,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """在验证集或测试集上评估模型，返回平均 Huber 损失、真实标签数组与预测数组"""
    model.eval()
    total_huber = 0.0
    total_count = 0
    all_targets = []
    all_preds = []

    for batch in loader:
        xf = batch["x_freq"].to(device, non_blocking=True)
        xe = batch["x_env"].to(device, non_blocking=True)
        yo = batch["y_oxides"].to(device, non_blocking=True)

        outputs = model(xf, xe)
        preds = outputs["oxides_pred"]
        loss_h = F.huber_loss(preds.float(), yo.float(), delta=huber_delta)

        bsz = xf.size(0)
        total_huber += loss_h.item() * bsz
        total_count += bsz
        all_targets.append(yo.cpu().numpy())
        all_preds.append(preds.cpu().numpy())

    avg_huber = total_huber / max(total_count, 1)
    return avg_huber, np.concatenate(all_targets, axis=0), np.concatenate(all_preds, axis=0)


def train_model_pipeline(
    model: nn.Module,
    model_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: CELMSConfig,
    device: torch.device,
    use_physics_loss: bool = True,
) -> Tuple[nn.Module, List[Dict[str, float]], float]:
    """
    通用轻量级训练循环：支持 AMP 自动混合精度、梯度累积、余弦退火学习率与早停机制。
    返回最优模型、训练历史记录及 GPU 峰值显存占用 (MB)。
    """
    model = model.to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    criterion = PhysicsGuidedOxideLoss(
        huber_delta=cfg.huber_delta,
        lambda_dielectric=cfg.lambda_dielectric if use_physics_loss else 0.0,
        lambda_closure=cfg.lambda_closure if use_physics_loss else 0.0,
        lambda_corr=cfg.lambda_corr if use_physics_loss else 0.0,
        oxide_sum_bounds=cfg.oxide_sum_bounds,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=1e-5)

    amp_enabled = bool(cfg.use_amp and device.type == "cuda")
    if hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler(device.type if amp_enabled else "cpu", enabled=amp_enabled)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0
    history = []

    print(f"\n[{model_name}] 开始训练 | 可训练参数量: {count_parameters(model):,} | 设备: {device} | AMP混合精度: {amp_enabled}")
    start_time = time.time()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_huber = 0.0
        running_total = 0.0
        sample_count = 0
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(train_loader, start=1):
            xf = batch["x_freq"].to(device, non_blocking=True)
            xe = batch["x_env"].to(device, non_blocking=True)
            yo = batch["y_oxides"].to(device, non_blocking=True)
            ytd = batch["y_tandelta"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                outputs = model(xf, xe)
                loss, loss_dict = criterion(outputs, yo, ytd if use_physics_loss else None)
                loss_scaled = loss / cfg.grad_accum_steps

            scaler.scale(loss_scaled).backward()

            if step % cfg.grad_accum_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            bsz = xf.size(0)
            running_huber += loss_dict["loss_huber"] * bsz
            running_total += loss_dict["loss_total"] * bsz
            sample_count += bsz

        lr_scheduler.step()
        train_huber = running_huber / max(sample_count, 1)
        train_total = running_total / max(sample_count, 1)
        val_huber, _, _ = evaluate_model(model, val_loader, device, huber_delta=cfg.huber_delta)

        history.append(
            {
                "epoch": epoch,
                "train_total": round(train_total, 5),
                "train_huber": round(train_huber, 5),
                "val_huber": round(val_huber, 5),
            }
        )

        if val_huber < best_val_loss:
            best_val_loss = val_huber
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch == 1 or epoch % 10 == 0 or patience_counter == cfg.patience:
            print(
                f"  Epoch {epoch:03d}/{cfg.epochs:03d} | "
                f"Train Total: {train_total:.4f} | Train Huber: {train_huber:.4f} | "
                f"Val Huber: {val_huber:.4f} | Best Val: {best_val_loss:.4f}"
            )

        if patience_counter >= cfg.patience:
            print(f"  [早停触发] 验证集损失连续 {cfg.patience} 轮未改善，提前结束训练。")
            break

    elapsed = time.time() - start_time
    peak_vram_mb = 0.0
    if device.type == "cuda":
        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)

    if best_state is not None:
        model.load_state_dict(best_state)

    print(
        f"[{model_name}] 训练完成 | 耗时: {elapsed:.2f}s | "
        f"GPU 峰值显存占用: {peak_vram_mb:.2f} MB" if device.type == "cuda"
        else f"[{model_name}] 训练完成 | 耗时: {elapsed:.2f}s (CPU 模式)"
    )
    return model, history, peak_vram_mb


def main() -> None:
    cfg = CELMSConfig()
    cfg.ensure_dirs()
    set_random_seed(cfg.seed)

    # 1. 硬件环境与显存检测
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 72)
    print("  嫦娥二号 CELMS 全球月球表面氧化物丰度深度学习反演系统 (PG-TDFNet)")
    print("=" * 72)
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        total_vram_mb = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 2)
        print(f"检测到计算设备: {gpu_name} (总显存: {total_vram_mb:.0f} MB)")
    else:
        print("当前使用 CPU 运行（若需在 4GB NVIDIA 显卡上加速，请按 requirements.txt 安装 CUDA 版 PyTorch）")

    # 2. 加载真实 CELMS 数据或自动构建物理仿真全球格网数据集
    df, is_synthetic = load_or_create_dataset(cfg)
    data_source_desc = "基于辐射传输与月壤介电物理模型生成的全球格网数据" if is_synthetic else "本地真实 CSV 数据"
    print(f"数据集状态: {data_source_desc} | 总样本格网数: {len(df):,} | 路径: {cfg.real_data_csv}")

    # 3. 构造多频段物理特征与 DataLoader
    train_loader, val_loader, test_loader, scalers, split_info = create_dataloaders(df, cfg)
    freq_in_dim = split_info["x_freq_norm_all"].shape[-1]
    env_in_dim = split_info["x_env_norm_all"].shape[-1]

    # 4. 可选：先训练普通 Baseline MLP 作为对比参照
    metrics_mlp_per, metrics_mlp_all = {}, {}
    if cfg.run_baseline_comparison:
        baseline_model = BaselineMLP(raw_tb_dim=2, basic_env_dim=8, num_freqs=len(cfg.frequencies_ghz), hidden_dim=128)
        baseline_model, _, _ = train_model_pipeline(
            model=baseline_model,
            model_name="Baseline-MLP",
            train_loader=train_loader,
            val_loader=val_loader,
            cfg=cfg,
            device=device,
            use_physics_loss=False,
        )
        _, y_test_mlp, pred_test_mlp = evaluate_model(baseline_model, test_loader, device, cfg.huber_delta)
        metrics_mlp_per, metrics_mlp_all = compute_regression_metrics(
            y_test_mlp, pred_test_mlp, cfg.oxide_names, cfg.oxide_sum_bounds
        )

    # 5. 训练本文核心模型 PG-TDFNet
    pg_model = PGTDFNet(
        freq_in_dim=freq_in_dim,
        env_in_dim=env_in_dim,
        embed_dim=cfg.embed_dim,
        num_heads=cfg.num_heads,
        num_fusion_layers=cfg.num_fusion_layers,
        frequencies_ghz=cfg.frequencies_ghz,
        dropout=cfg.dropout,
    )
    pg_model, history_pg, peak_vram_mb = train_model_pipeline(
        model=pg_model,
        model_name="PG-TDFNet",
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=cfg,
        device=device,
        use_physics_loss=True,
    )

    # 6. 测试集定量评估与对比展示
    _, y_test, pred_test_pg = evaluate_model(pg_model, test_loader, device, cfg.huber_delta)
    metrics_pg_per, metrics_pg_all = compute_regression_metrics(
        y_test, pred_test_pg, cfg.oxide_names, cfg.oxide_sum_bounds
    )

    print("\n" + "=" * 72)
    print("  测试集反演精度评估报告 (单位: wt%)")
    print("=" * 72)
    if metrics_mlp_all:
        print(
            f"[Baseline MLP] 平均 RMSE: {metrics_mlp_all['Mean_RMSE']:.4f} | "
            f"平均 MAE: {metrics_mlp_all['Mean_MAE']:.4f} | 平均 R²: {metrics_mlp_all['Mean_R2']:.4f} | "
            f"物理违背率: {metrics_mlp_all['Physical_Violation_Rate_Pct']:.2f}%"
        )
    print(
        f"[PG-TDFNet   ] 平均 RMSE: {metrics_pg_all['Mean_RMSE']:.4f} | "
        f"平均 MAE: {metrics_pg_all['Mean_MAE']:.4f} | 平均 R²: {metrics_pg_all['Mean_R2']:.4f} | "
        f"物理违背率: {metrics_pg_all['Physical_Violation_Rate_Pct']:.2f}%"
    )
    print("-" * 72)
    for ox in cfg.oxide_names:
        m = metrics_pg_per[ox]
        base_str = f" (MLP RMSE: {metrics_mlp_per[ox]['RMSE']:.4f})" if ox in metrics_mlp_per else ""
        print(f"  {ox:<6s} -> RMSE: {m['RMSE']:.4f} wt% | MAE: {m['MAE']:.4f} wt% | R²: {m['R2']:.4f}{base_str}")
    print("=" * 72)

    # 7. 保存模型权重、标准化参数与评估报告
    ckpt_path = os.path.join(cfg.output_dir, "pg_tdfnet_best.pt")
    torch.save(
        {
            "model_state_dict": pg_model.state_dict(),
            "freq_scaler_mean": scalers["freq"].mean_,
            "freq_scaler_std": scalers["freq"].std_,
            "env_scaler_mean": scalers["env"].mean_,
            "env_scaler_std": scalers["env"].std_,
            "oxide_names": cfg.oxide_names,
            "frequencies_ghz": cfg.frequencies_ghz,
        },
        ckpt_path,
    )

    summary_report = {
        "device": str(device),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "pg_tdfnet_parameters": count_parameters(pg_model),
        "pg_tdfnet_overall": metrics_pg_all,
        "pg_tdfnet_per_oxide": metrics_pg_per,
        "baseline_mlp_overall": metrics_mlp_all,
        "baseline_mlp_per_oxide": metrics_mlp_per,
    }
    report_path = os.path.join(cfg.output_dir, "evaluation_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary_report, f, ensure_ascii=False, indent=2)

    # 8. 全球月球格网反演推理与科研结果制图
    print("\n正在生成全球月球氧化物丰度反演分布图与评估对比图...")
    global_preds = predict_full_globe(
        model=pg_model,
        x_freq_norm=split_info["x_freq_norm_all"],
        x_env_norm=split_info["x_env_norm_all"],
        device=device,
        batch_size=512,
    )

    map_fig_path = os.path.join(cfg.output_dir, "global_lunar_oxides_map.png")
    eval_fig_path = os.path.join(cfg.output_dir, "model_comparison_scatter.png")
    plot_global_oxide_maps(df, global_preds["oxides_pred"], cfg, map_fig_path)
    plot_evaluation_summary(
        y_test=y_test,
        pred_pg=pred_test_pg,
        oxide_names=cfg.oxide_names,
        history_pg=history_pg,
        metrics_pg=metrics_pg_per,
        metrics_mlp=metrics_mlp_per,
        save_path=eval_fig_path,
    )

    # 导出全球反演结果 CSV 产品表
    pred_df = df[["lat", "lon"]].copy()
    for i, ox in enumerate(cfg.oxide_names):
        pred_df[f"{ox}_true"] = df[ox].values
        pred_df[f"{ox}_pred"] = np.round(global_preds["oxides_pred"][:, i], 4)
    pred_csv_path = os.path.join(cfg.output_dir, "global_oxides_inversion_product.csv")
    pred_df.to_csv(pred_csv_path, index=False)

    print(f"已完成全部流程！输出文件清单：")
    print(f"  1. 最优模型权重: {ckpt_path}")
    print(f"  2. 定量评估报告: {report_path}")
    print(f"  3. 全球氧化物丰度图: {map_fig_path}")
    print(f"  4. 精度对比与散点图: {eval_fig_path}")
    print(f"  5. 全球反演数据产品: {pred_csv_path}")


if __name__ == "__main__":
    main()

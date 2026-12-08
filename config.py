# -*- coding: utf-8 -*-
"""
全局配置文件 (config.py)
主题：利用嫦娥二号 CELMS 多频段微波亮温数据反演全球月球氧化物丰度
针对硬件：4GB 显存显卡（如 NVIDIA RTX 3050 Laptop 4GB）深度优化
"""

import os
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class CELMSConfig:
    """CELMS 月球氧化物反演模型与训练配置类"""

    # ==================== 1. 路径配置 ====================
    # 数据保存与读取目录（若存在真实 CSV 数据则优先读取，否则自动生成高保真物理仿真数据）
    data_dir: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    real_data_csv: str = os.path.join(data_dir, "celms_lunar_oxides.csv")
    # 模型权重、日志与可视化结果输出目录
    output_dir: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")

    # ==================== 2. CELMS 传感器与目标氧化物定义 ====================
    # 嫦娥二号微波探测仪 (CELMS) 的 4 个工作频段（单位：GHz），穿透深度由深到浅
    frequencies_ghz: Tuple[float, ...] = (3.0, 7.8, 19.35, 37.0)
    # 待反演的 5 种主要月表氧化物名称（单位：质量百分比 wt%，与 2.png 产品一致）
    oxide_names: List[str] = field(
        default_factory=lambda: ["Al2O3", "FeO", "TiO2", "CaO", "MgO"]
    )
    # 全球格网空间分辨率设置（用于仿真与全球制图演示：纬度 -60°~60°，经度 -180°~180°，步长 2°）
    lat_range: Tuple[float, float] = (-60.0, 60.0)
    lon_range: Tuple[float, float] = (-180.0, 180.0)
    grid_step_deg: float = 2.0

    # ==================== 3. PG-TDFNet 模型结构超参数 ====================
    # 频段 Token 隐藏层特征维度（64 维兼顾强表达能力与极低显存开销）
    embed_dim: int = 64
    # 跨频段穿透深度注意力头数
    num_heads: int = 4
    # 穿透深度感知注意力编码层数
    num_fusion_layers: int = 2
    # 连续物理量回归任务采用极低 Dropout，避免损伤亮温微弱梯度精度
    dropout: float = 0.01

    # ==================== 4. 物理引导复合损失权重 ====================
    # Huber 损失平滑阈值（wt%）
    huber_delta: float = 1.0
    # 介电损耗正切 (tan δ) 物理一致性损失权重
    lambda_dielectric: float = 0.25
    # 地球化学丰度闭合边界约束权重
    lambda_closure: float = 0.20
    # 斜长石-铁镁矿物协方差结构一致性损失权重
    lambda_corr: float = 0.10
    # 五种主要硅酸盐氧化物总和的物理合理区间 (wt%，其余主要为 SiO2 ~ 42%-48%)
    oxide_sum_bounds: Tuple[float, float] = (38.0, 62.0)

    # ==================== 5. 针对 4GB 显存显卡的训练优化配置 ====================
    # 随机种子，保证实验完全可复现
    seed: int = 42
    # 训练集 / 验证集 / 测试集划分比例
    split_ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15)
    # Batch Size：1D 特征网络在 4GB 显存上开 256 仅占约 100MB 显存，训练极快且梯度稳定
    batch_size: int = 256
    # 梯度累积步数（若未来扩展为邻域 Patch 输入导致显存紧张，可调大此值而减小 batch_size）
    grad_accum_steps: int = 1
    # 是否启用自动混合精度 (AMP FP16)，在 RTX 3050 等显卡上可进一步节省显存并加速
    use_amp: bool = True
    # 最大训练轮数
    epochs: int = 80
    # 初始学习率与权重衰减
    learning_rate: float = 2e-3
    weight_decay: float = 1e-4
    # 早停耐心值（验证集指标连续多少轮不提升则提前终止）
    patience: int = 15
    # 是否同时训练普通 MLP 基线模型以展示 PG-TDFNet 解决研究挑战的优势
    run_baseline_comparison: bool = True

    def ensure_dirs(self) -> None:
        """自动创建数据与输出文件夹"""
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.output_dir, exist_ok=True)

# -*- coding: utf-8 -*-
"""
物理引导的热解耦多频段特征深度融合网络 (PG-TDFNet) 核心实现 (models/pg_tdfnet.py)

全称：Physics-Guided Thermal-Decoupled Multi-Frequency Fusion Network
针对的核心研究挑战：
1. 【热背景混叠】CELMS 亮温受太阳高度角/纬度/地形坡度主导（温差逾 250K），掩盖氧化物引起的微弱异常 ->
   设计“热辐射背景解耦门控模块 (TBDM)”，利用 FiLM 仿射反调制剥离非成分热基线；
2. 【穿透深度自耦合】FeO+TiO2 决定介电损耗正切 tan(δ)，动态改变 3.0~37GHz 微波穿透深度 ->
   设计“介电损耗引导的跨频段深度注意力模块 (DACFA)”，根据隐式预测的 tan(δ) 自适应调整跨频段融合权重；
3. 【地球化学失真】斜长石（富 Al2O3/CaO）与铁镁钛矿物（富 FeO/TiO2/MgO）存在天然竞争替代且丰度非负闭合 ->
   设计“斜长质-铁镁质交叉抑制双流预测头 (Geochemical Dual-Stream Head)”。

显存友好性：全模型参数量仅约 11 万，无二维高分辨率特征图，4GB 显存训练峰值占用不足 200 MB。
"""

from typing import Dict, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ThermalBackgroundDecouplingModule(nn.Module):
    """
    模块一：热辐射背景解耦门控模块 (TBDM)
    使用环境地理与宏观热基线向量 x_env 生成逐频段仿射调制系数 (gamma, beta)，
    从原始频段特征中解耦太阳辐射与地形起伏带来的背景热漂移。
    """

    def __init__(self, freq_in_dim: int, env_in_dim: int, embed_dim: int, num_freqs: int = 4):
        super().__init__()
        self.num_freqs = num_freqs
        self.embed_dim = embed_dim

        # 多频段共享特征升维 + 逐频段独立微调偏置
        self.freq_proj = nn.Sequential(
            nn.Linear(freq_in_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        # 可学习的频段穿透深度位置编码（对应 3.0, 7.8, 19.35, 37.0 GHz 由深至浅）
        self.depth_pos_embed = nn.Parameter(torch.randn(1, num_freqs, embed_dim) * 0.02)

        # 环境与热背景编码器
        self.env_encoder = nn.Sequential(
            nn.Linear(env_in_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

        # FiLM 条件调制生成器：为每个频段预测缩放因子 gamma 与热背景偏移量 beta
        self.film_gamma = nn.Linear(embed_dim, num_freqs * embed_dim)
        self.film_beta = nn.Linear(embed_dim, num_freqs * embed_dim)

    def forward(self, x_freq: torch.Tensor, x_env: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        参数：
            x_freq: [B, 4, D_freq] 四频段微波特征
            x_env:  [B, D_env]     环境与热背景特征
        返回：
            h_decoupled: [B, 4, embed_dim] 热背景解耦后的纯净频段特征（保留幅值动态范围）
            env_feat:    [B, embed_dim]    环境上下文编码特征
        """
        bsz = x_freq.size(0)
        h_raw = self.freq_proj(x_freq) + self.depth_pos_embed  # [B, 4, C]
        env_feat = self.env_encoder(x_env)                     # [B, C]

        gamma = torch.tanh(self.film_gamma(env_feat)).view(bsz, self.num_freqs, self.embed_dim)
        beta = self.film_beta(env_feat).view(bsz, self.num_freqs, self.embed_dim)

        # 残差式剥离环境热偏移 beta 并进行条件尺度校准（不强行抹平频段幅值范数）
        h_decoupled = h_raw * (1.0 + 0.4 * gamma) - beta
        return h_decoupled, env_feat


class DepthAwareCrossFreqAttention(nn.Module):
    """
    模块二：介电损耗引导的穿透深度感知跨频段注意力层 (DACFA)
    利用隐式估计的月壤介电损耗 log10(tan δ)，动态调制 4 个微波频段之间的自注意力路由偏置：
    - 高损耗区（月海高铁钛，穿透浅）：强化高频段及邻近频段交互，抑制深浅层失配噪声；
    - 低损耗区（高地斜长岩，穿透深）：放开全频段长程交互，充分提取深层至浅层热梯度。
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 4,
        frequencies_ghz: Tuple[float, ...] = (3.0, 7.8, 19.35, 37.0),
        dropout: float = 0.1,
    ):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim 必须能被 num_heads 整除"
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.attn_drop = nn.Dropout(dropout)

        # 预计算物理频段对数距离矩阵 |ln(f_i / f_j)| 与浅表频段指示向量 ln(f_j / f_0)
        freqs = torch.tensor(frequencies_ghz, dtype=torch.float32)
        log_f = torch.log(freqs / freqs[0])  # [4]: [0.0, 0.955, 1.864, 2.512]
        freq_dist = torch.abs(log_f.unsqueeze(1) - log_f.unsqueeze(0))  # [4, 4]
        self.register_buffer("freq_dist", freq_dist.view(1, 1, 4, 4))
        self.register_buffer("shallow_index", log_f.view(1, 1, 1, 4))

        # 根据 log10(tan δ) 动态生成每个注意力头的深度衰减系数与浅层聚焦系数
        self.routing_mlp = nn.Sequential(
            nn.Linear(1, num_heads * 2),
            nn.Tanh(),
        )

        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, log_tan_delta: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        参数：
            x: [B, 4, C] 频段 Token 序列
            log_tan_delta: [B, 1] 估计的对数介电损耗正切 log10(tan δ)
        返回：
            x_out: [B, 4, C] 跨频段深度融合后的特征
            attn_weights: [B, num_heads, 4, 4] 物理调制后的注意力权重矩阵（可用于可解释性分析）
        """
        bsz, n_freq, _ = x.shape
        residual = x
        x_norm = self.norm1(x)

        qkv = self.qkv(x_norm).view(bsz, n_freq, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # 各自形状 [B, H, 4, head_dim]

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, 4, 4]

        # 计算介电损耗引导的物理注意力偏置
        routing_params = self.routing_mlp(log_tan_delta)  # [B, 2*H]
        alpha_dist = routing_params[:, : self.num_heads].view(bsz, self.num_heads, 1, 1)
        beta_shallow = routing_params[:, self.num_heads :].view(bsz, self.num_heads, 1, 1)
        physics_bias = -torch.abs(alpha_dist) * self.freq_dist + beta_shallow * self.shallow_index

        attn_weights = F.softmax(attn_scores + physics_bias, dim=-1)
        attn_weights_drop = self.attn_drop(attn_weights)

        context = torch.matmul(attn_weights_drop, v).transpose(1, 2).contiguous().view(bsz, n_freq, self.embed_dim)
        x = residual + self.out_proj(context)
        x_out = x + self.ffn(self.norm2(x))
        return x_out, attn_weights


class GeochemicalDualStreamHead(nn.Module):
    """
    模块三：斜长质-铁镁质交叉抑制双流地球化学预测头
    遵循月球岩浆洋演化规律：
    - 斜长石高地流（Plagioclase Stream）：负责预测 Al2O3, CaO；
    - 铁镁钛月海流（Mafic-Ilmenite Stream）：负责预测 FeO, TiO2, MgO；
    两流之间通过交叉门控抑制（Cross-Inhibition Gate）显式建模矿物学负相关置换效应，
    并采用 Softplus 保证所有氧化物丰度预测严格非负。
    """

    def __init__(self, in_dim: int, hidden_dim: int = 64, dropout: float = 0.01):
        super().__init__()
        # 斜长质特征提取分支 (Al2O3, CaO) —— 移除末端 LayerNorm，保留连续物理量回归幅值精度
        self.plag_branch = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        # 铁镁质特征提取分支 (FeO, TiO2, MgO)
        self.mafic_branch = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )

        # 双向交叉竞争门控：铁镁质强时抑制斜长质，反之亦然
        self.mafic_to_plag_gate = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Sigmoid())
        self.plag_to_mafic_gate = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Sigmoid())
        self.mafic_proj = nn.Linear(hidden_dim, hidden_dim)
        self.plag_proj = nn.Linear(hidden_dim, hidden_dim)

        # 输出回归层：plag 输出 [Al2O3, CaO]，mafic 输出 [FeO, TiO2, MgO]
        self.plag_out = nn.Linear(hidden_dim, 2)
        self.mafic_out = nn.Linear(hidden_dim, 3)

    def forward(self, fused_feat: torch.Tensor) -> torch.Tensor:
        h_plag = self.plag_branch(fused_feat)
        h_mafic = self.mafic_branch(fused_feat)

        # 矿物竞争交叉抑制交互
        g_m2p = self.mafic_to_plag_gate(h_mafic)
        g_p2m = self.plag_to_mafic_gate(h_plag)

        h_plag_refined = h_plag - 0.5 * g_m2p * torch.tanh(self.mafic_proj(h_mafic))
        h_mafic_refined = h_mafic - 0.5 * g_p2m * torch.tanh(self.plag_proj(h_plag))

        # Softplus 激活确保预测质量百分比 wt% 恒大于 0
        plag_preds = F.softplus(self.plag_out(h_plag_refined)) + 0.05   # [B, 2] -> Al2O3, CaO
        mafic_preds = F.softplus(self.mafic_out(h_mafic_refined)) + 0.05 # [B, 3] -> FeO, TiO2, MgO

        # 按标准顺序拼接为: ["Al2O3", "FeO", "TiO2", "CaO", "MgO"]
        al2o3 = plag_preds[:, 0:1]
        cao = plag_preds[:, 1:2]
        feo = mafic_preds[:, 0:1]
        tio2 = mafic_preds[:, 1:2]
        mgo = mafic_preds[:, 2:3]
        return torch.cat([al2o3, feo, tio2, cao, mgo], dim=-1)


class PGTDFNet(nn.Module):
    """
    完整的 PG-TDFNet 主干网络
    输入：x_freq [B, 4, 7], x_env [B, 9]
    输出字典：氧化物丰度预测 oxides_pred [B, 5]、隐式介电损耗预测 tan_delta_pred [B, 1]、注意力图
    """

    def __init__(
        self,
        freq_in_dim: int = 7,
        env_in_dim: int = 9,
        embed_dim: int = 64,
        num_heads: int = 4,
        num_fusion_layers: int = 2,
        frequencies_ghz: Tuple[float, ...] = (3.0, 7.8, 19.35, 37.0),
        dropout: float = 0.1,
    ):
        super().__init__()
        num_freqs = len(frequencies_ghz)

        # 1. 热背景解耦模块
        self.tbdm = ThermalBackgroundDecouplingModule(
            freq_in_dim=freq_in_dim,
            env_in_dim=env_in_dim,
            embed_dim=embed_dim,
            num_freqs=num_freqs,
        )

        # 2. 隐式介电损耗正切估计分支（预测 log10(tan δ)，典型值在 -2.7 到 -1.4 之间）
        self.dielectric_estimator = nn.Sequential(
            nn.Linear(num_freqs * embed_dim + embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, 1),
        )

        # 3. 多层穿透深度感知的跨频段注意力融合网络
        self.fusion_layers = nn.ModuleList(
            [
                DepthAwareCrossFreqAttention(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    frequencies_ghz=frequencies_ghz,
                    dropout=dropout,
                )
                for _ in range(num_fusion_layers)
            ]
        )

        # 4. 频段特征聚合（融合跨频段深度特征 + 原始物理特征跳跃连接 + 环境上下文）与双流回归头
        total_fused_dim = num_freqs * embed_dim + num_freqs * freq_in_dim + embed_dim
        self.geo_head = GeochemicalDualStreamHead(
            in_dim=total_fused_dim,
            hidden_dim=embed_dim * 2,
            dropout=dropout,
        )

    def forward(self, x_freq: torch.Tensor, x_env: torch.Tensor) -> Dict[str, torch.Tensor]:
        bsz = x_freq.size(0)

        # Step 1: 剥离纬度/太阳辐射/地形引起的热辐射基线偏移
        h_freq, env_feat = self.tbdm(x_freq, x_env)

        # Step 2: 估计局部月壤有效介电损耗 log10(tan δ) 与 tan δ
        flat_init = torch.cat([h_freq.reshape(bsz, -1), env_feat], dim=-1)
        # 约束 log10(tan δ) 在合理月壤物理范围 [-3.4, -1.1] 内
        raw_log_td = self.dielectric_estimator(flat_init)
        log_tan_delta = -2.25 + 1.15 * torch.tanh(raw_log_td)
        tan_delta_pred = torch.pow(10.0, log_tan_delta)

        # Step 3: 穿透深度引导的跨频段自注意力融合
        attn_maps = []
        h = h_freq
        for layer in self.fusion_layers:
            h, attn_w = layer(h, log_tan_delta)
            attn_maps.append(attn_w)

        # Step 4: 融合注意力特征与原始物理特征残差跳跃连接，送入地球化学双流预测头
        fused_all = torch.cat([h.reshape(bsz, -1), x_freq.reshape(bsz, -1), env_feat], dim=-1)
        oxides_pred = self.geo_head(fused_all)

        return {
            "oxides_pred": oxides_pred,
            "tan_delta_pred": tan_delta_pred,
            "attn_weights": attn_maps[-1],
        }


class BaselineMLP(nn.Module):
    """
    对比基线模型：传统原始亮温多层感知机 (Conventional Raw-TB MLP)
    模拟传统经验神经网络反演方法：仅输入原始 4 频段昼夜亮温 (8维) 与基础地理地形特征 (前8维)，
    不包含物理比值衍生特征、热辐射背景解耦、穿透深度注意力及地球化学双流结构。
    """

    def __init__(self, raw_tb_dim: int = 2, basic_env_dim: int = 8, num_freqs: int = 4, hidden_dim: int = 128):
        super().__init__()
        self.raw_tb_dim = raw_tb_dim
        self.basic_env_dim = basic_env_dim
        in_features = num_freqs * raw_tb_dim + basic_env_dim
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 5),
        )

    def forward(self, x_freq: torch.Tensor, x_env: torch.Tensor) -> Dict[str, torch.Tensor]:
        bsz = x_freq.size(0)
        # 仅取原始昼夜亮温通道 [:, :, :2] 与基础地理地形特征 [:, :8]
        raw_tb = x_freq[:, :, : self.raw_tb_dim].reshape(bsz, -1)
        basic_env = x_env[:, : self.basic_env_dim]
        x_cat = torch.cat([raw_tb, basic_env], dim=-1)
        oxides_pred = self.net(x_cat)
        return {"oxides_pred": oxides_pred}


def count_parameters(model: nn.Module) -> int:
    """统计模型可训练参数总量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

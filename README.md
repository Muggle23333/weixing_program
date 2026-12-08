# 利用 CELMS 数据反演全球月球氧化物丰度：PG-TDFNet

本项目针对嫦娥二号微波探测仪（CELMS：3.0、7.8、19.35、37.0 GHz）全球月球氧化物（$\text{Al}_2\text{O}_3$、$\text{FeO}$、$\text{TiO}_2$、$\text{CaO}$、$\text{MgO}$）丰度反演中的核心物理瓶颈，设计了**物理引导的热解耦多频段特征深度融合网络（PG-TDFNet）**，并专门针对 **4GB 显存显卡**（如 RTX 3050 Laptop 4GB）进行了低显存与混合精度优化。

## 一、研究挑战

1. **昼夜与纬度热辐射背景干扰**：月表亮温受太阳高度角、纬度与坡度控制（昼夜及赤道-高纬温差超过 250 K），由氧化物介电性质差异引起的几 K 至十几 K 微弱亮温信号易被宏观热背景淹没。
2. **铁钛成分与微波穿透深度的非线性自耦合**：$\text{FeO}+\text{TiO}_2$ 直接决定月壤介电损耗正切 $\tan\delta$，使月海（强吸收、浅穿透）与高地（弱吸收、深穿透）呈现出截然不同的跨频段响应规律，静态特征融合难以兼顾。
3. **多氧化物地球化学闭合与负相关失真**：高地斜长石（富 $\text{Al}_2\text{O}_3$、$\text{CaO}$）与月海铁镁钛矿物（富 $\text{FeO}$、$\text{TiO}_2$、$\text{MgO}$）呈竞争替代关系且质量分数严格非负闭合，纯数据驱动回归易产生违背矿物学规律的预测。

## 二、PG-TDFNet 核心创新设计

- **热辐射背景解耦门控模块 (TBDM)**：基于多频段衍生特征（$\Delta T_B$、归一化亮温差指数 NBTDI）与球面地理地形编码，采用 FiLM 条件仿射反调制剥离非成分热基线。
- **穿透深度感知的跨频段注意力模块 (DACFA)**：引入隐式介电损耗估计分支预测 $\log_{10}(\tan\delta)$，动态调制 4 个微波频段之间的自注意力路由偏置，自适应匹配月海浅层与高地深层热梯度。
- **斜长质-铁镁质双流地球化学头与物理引导复合损失**：通过双向交叉抑制门建模矿物竞争关系，并在损失函数中联合施加 **Huber 鲁棒损失 + 介电损耗物理自洽约束 + 地球化学闭合边界惩罚 + 矿物协方差相关性约束**。

## 三、目录结构

- `config.py`：超参数、CELMS 物理频段与 4GB 显存训练配置
- `data_simulator.py`：真实 CSV 数据读取接口及基于月壤辐射传输方程的全球格网数据仿真器
- `dataset.py`：多频段物理特征构造、无泄露归一化与 PyTorch `DataLoader`
- `models/pg_tdfnet.py`：`PGTDFNet` 核心模型与对比基线 `BaselineMLP`
- `losses.py`：物理引导多目标复合损失函数 `PhysicsGuidedOxideLoss`
- `train.py`：一键训练、基线对比、显存监控与模型保存主程序
- `predict_and_visualize.py`：全球月球氧化物丰度制图与散点拟合可视化
- `requirements.txt`：Python 环境依赖清单

## 四、快速运行

```powershell
# 1. 创建虚拟环境（可选）并安装依赖
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 若使用 NVIDIA 4GB 显卡加速，建议先通过国内镜像源安装 CUDA 版 PyTorch：
pip install torch --index-url https://mirrors.aliyun.com/pytorch-wheels/cu121
pip install -r requirements.txt

# 2. 启动训练、基线对比与全球月球氧化物反演制图
python train.py
```

若您已有整理好的真实 CELMS 亮温与标定样本表，只需按同列名格式放入 `data/celms_lunar_oxides.csv`，再次运行 `python train.py` 即可自动切换为真实数据训练。

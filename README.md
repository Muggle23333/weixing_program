# 利用 CELMS 数据反演全球月球氧化物丰度：PG-TDFNet

本项目针对嫦娥二号微波探测仪（CELMS：3.0、7.8、19.35、37.0 GHz）全球月球氧化物丰度反演中的核心物理瓶颈，设计了物理引导的热解耦多频段特征深度融合网络（PG-TDFNet）

## 目录结构

- `config.py`：超参数、CELMS 物理频段与 4GB 显存训练配置
- `data_simulator.py`：真实 CSV 数据读取接口及基于月壤辐射传输方程的全球格网数据仿真器
- `dataset.py`：多频段物理特征构造、无泄露归一化与 PyTorch `DataLoader`
- `models/pg_tdfnet.py`：`PGTDFNet` 核心模型与对比基线 `BaselineMLP`
- `losses.py`：物理引导多目标复合损失函数 `PhysicsGuidedOxideLoss`
- `train.py`：一键训练、基线对比、显存监控与模型保存主程序
- `predict_and_visualize.py`：全球月球氧化物丰度制图与散点拟合可视化
- `requirements.txt`：Python 环境依赖清单

## 快速运行

```powershell
# 1. 创建虚拟环境
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 安装依赖：
pip install torch==2.5.1+cu121 --index-url https://mirrors.sjtug.sjtu.edu.cn/pytorch-wheels/cu121 --timeout 1000 --retries 20 --no-cache-dir
pip install -r requirements.txt

# 2. 启动训练、基线对比与全球月球氧化物反演制图
python train.py
、、、


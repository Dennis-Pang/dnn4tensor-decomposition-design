# DNN4TensorDecomposition v1.0 重构设计文档

> **版本**: v1.0 (初步设计)
> **目标**: 指导项目从 Jupyter Notebook 原型重构为标准深度学习管线
> **设计原则**: 配置驱动、分层抽象、2D/3D统一、可复现、可扩展

---

## 目录

- [1. 项目整体理解](#1-项目整体理解)
  - [1.1 项目目标](#11-项目目标)
  - [1.2 当前技术方案概述](#12-当前技术方案概述)
  - [1.3 数据流概述](#13-数据流概述)
  - [1.4 当前技术栈](#14-当前技术栈)
- [2. 目前问题](#2-目前问题)
  - [2.1 代码组织问题](#21-代码组织问题)
  - [2.2 架构设计问题](#22-架构设计问题)
  - [2.3 可复用性问题](#23-可复用性问题)
  - [2.4 可扩展性问题](#24-可扩展性问题)
  - [2.5 稳定性问题](#25-稳定性问题)
  - [2.6 可读性问题](#26-可读性问题)
  - [2.7 可复现性问题](#27-可复现性问题)
- [3. 重构后的抽象层级](#3-重构后的抽象层级)
  - [3.1 配置层 (Config Layer)](#31-配置层-config-layer)
  - [3.2 数据层 (Data Layer)](#32-数据层-data-layer)
  - [3.3 模型层 (Model Layer)](#33-模型层-model-layer)
  - [3.4 训练层 (Training Layer)](#34-训练层-training-layer)
  - [3.5 评估层 (Evaluation Layer)](#35-评估层-evaluation-layer)
  - [3.6 可视化层 (Visualization Layer)](#36-可视化层-visualization-layer)
  - [3.7 工具层 (Utility Layer)](#37-工具层-utility-layer)
  - [3.8 抽象层级依赖关系](#38-抽象层级依赖关系)
- [4. 重构后目录](#4-重构后目录)
  - [4.1 完整目录树](#41-完整目录树)
  - [4.2 关键模块依赖关系](#42-关键模块依赖关系)
  - [4.3 配置文件示例](#43-配置文件示例)
  - [4.4 入口脚本设计](#44-入口脚本设计)
- [5. 系统预期行为](#5-系统预期行为)
  - [5.1 命令行接口](#51-命令行接口)
  - [5.2 支持的实验类型](#52-支持的实验类型)
  - [5.3 配置驱动工作流](#53-配置驱动工作流)
  - [5.4 实验可复现](#54-实验可复现)
  - [5.5 批量实验](#55-批量实验)
  - [5.6 最小化集成测试要求](#56-最小化集成测试要求)
- [附录](#附录)
  - [A. 模型接口统一矩阵](#a-模型接口统一矩阵)
  - [B. 问题优先级映射表](#b-问题优先级映射表)

---

## 1. 项目整体理解

### 1.1 项目目标

**DNN4TensorDecomposition** 是一个基于深度学习的矩阵和张量分解研究项目，旨在用神经网络替代或增强传统矩阵/张量分解方法（如 SVD、CP、Tucker）。核心目标包括：

1. **2D 矩阵分解**: 学习神经网络参数化的 SVD 分解，以 CNN+FC 或 MLP+傅里叶特征的方式逐 rank 学习奇异向量对 `(U, V)`
2. **3D 张量分解**: 对 3D 体积数据（医学影像、分子结构等）实现多种深度张量分解方法，包括 CP 分解、Vector-Matrix 分解
3. **分解质量评估**: 与传统方法（SVD、HOSVD、CP-ALS）进行定量和定性的全面对比
4. **可解释性探索**: 通过正交性约束分析学习到的因子矩阵的质量

### 1.2 当前技术方案概述

#### 1.2.1 模型类型总览（7个模型）

| 维度 | 模型名 | 核心机制 | 分解类型 | 训练模式 |
|------|--------|---------|---------|---------|
| 2D | `CNNFC` | CNN 特征提取 + FC 逐 rank 输出 U/V | 矩阵 SVD | K-loop |
| 2D | `NeuralSVD_MLP` | 坐标 MLP + 傅里叶特征 → U/V | 矩阵 SVD | K-loop / Direct |
| 3D | `CP_DIP` | 3个 DIP_1D 编码-解码器生成 U/V/W | CP 分解 | Direct |
| 3D | `VM3D` | 3个 VM2D 分别处理 H/W/D 方向 | VM 分解 | K-loop |
| 3D | `SliceNet CP` | 3个 Fiber 处理不同 mode 切片 | CP 分解 | Direct |
| 3D* | `NeuralSVD_MLP` (展开) | MLP+傅里叶特征处理展开矩阵 | HOSVD-like | K-loop |

> **注**: 带 `*` 的展开模式在 `main_unfold.ipynb` 中内联定义。

#### 1.2.2 分解方法分类

| 分解方法 | 数学形式 | 模型对应 | 重建公式 |
|---------|---------|---------|---------|
| SVD (2D) | `X ≈ U Σ V^T` | CNNFC, NeuralSVD_MLP | `X_rec = U @ V^T` |
| CP (3D) | `X ≈ [[A, B, C]]` | CP_DIP, SliceNet CP | `einsum('bir,bjr,bkr->bijk', U, V, W)` |
| Vector-Matrix (3D) | `X ≈ v ∘ M` | VM3D | `einsum('bhk,bwdk->bhwd', V, M)` |
| Tucker/HOSVD (3D) | `X ≈ G ×_1 A ×_2 B ×_3 C` | 展开模式 + 投影核心 | HOSVD + 伪逆投影 |

#### 1.2.3 训练策略

- **K-Loop Sequential Nesting**: 逐 rank 训练，每步只激活前 `k` 个分量，之前分量通过 `.detach()` 固定
- **Direct Training**: 直接训练所有 rank 分量，无逐层嵌套
- **正交约束**: 交叉熵软正交损失（Gram 矩阵对角化），`temperature` 参数控制约束强度

### 1.3 数据流概述

#### 1.3.1 2D 数据流

```
.npy 文件 (灰度图像) → np.load() → torch.from_numpy().float() → unsqueeze(0) → [1, H, W]
                                                                    │
                                                                    v
                                                              直接输入模型
                                                              (无 DataLoader)
```

- **数据来源**: 本地 `.npy` 灰度图像文件
- **数据格式**: `(H, W)` → 通过 `unsqueeze(0)` 转为 `(1, H, W)`
- **批处理**: 无真正的 DataLoader，单张图像直接加载
- **预处理**: 仅 `.float()` 类型转换

#### 1.3.2 3D 数据流

```
.npy/.txt/.raw 文件 → 格式特定加载器 → 旋转/归一化/reshape → [B, D, H, W]
                                                                   │
                                                    +---------------+---------------+
                                                    │                               │
                                              axis=None                      axis=H/W/D
                                                    │                               │
                                              保持 3D 体积                unfold 为 2D 矩阵
                                                    │                               │
                                              3D 分解模型                 2D 分解模型 (展开模式)
```

- **数据来源**: skull 医学影像(68x256x256)、C60 分子、MNIST-3D(16x16x16)、hazelnut(512x512x512)
- **数据格式**: `.npy` (NumPy)、`.txt` (Python 列表字面量)、`.raw` (二进制原始数据)
- **批处理**: 无 DataLoader，单个体积数据直接加载
- **特殊处理**: skull 数据支持沿 H/W/D 轴的 mode-n unfolding

#### 1.3.3 数据流对比

| 属性 | 2D | 3D | 3D 展开模式 |
|------|-----|-----|-------------|
| 数据类型 | 2D 灰度图像 | 3D 体积 | 3D→2D 展开矩阵 |
| 形状 | `[1, H, W]` | `[B, D, H, W]` | `[B, N, M]` (N×M 展开矩阵) |
| 格式支持 | `.npy` | `.npy`, `.txt`, `.raw` | `.npy` |
| 批处理 | 无 | 无 | 无 |
| 数据验证 | 无 | 无 | 无 |
| 预处理 | 仅类型转换 | 旋转、归一化、unfold | 旋转、unfold |

### 1.4 当前技术栈

| 类别 | 依赖库 | 用途 | 备注 |
|------|--------|------|------|
| 深度学习框架 | PyTorch (`torch`, `torch.nn`) | 模型定义、训练、推理 | 核心依赖 |
| 张量分解 | TensorLy (`tensorly.decomposition`) | Tucker/HOSVD/CP-ALS 基准对比 | 仅 3D 可视化模块使用 |
| 3D 可视化 | ipyvolume (`ipv`) | 交互式 3D 体数据渲染 | 仅 Jupyter 环境可用 |
| 交互控件 | ipywidgets | Jupyter 交互式控件 | 配合 ipyvolume |
| 数据处理 | NumPy | 数据加载和预处理 | 核心依赖 |
| 数据表格 | pandas | loss CSV 保存 | 工具模块使用 |
| 可视化 | matplotlib | 2D 图像和正交性热力图 | 核心依赖 |
| 数据解析 | `ast.literal_eval` | 解析 `.txt` 格式的 3D MNIST 数据 | 仅 3D |

---

## 2. 目前问题

基于代码结构分析、模型架构分析、数据管线分析和 Notebook 分析四个维度的交叉验证，系统总结如下问题：

### 2.1 代码组织问题

| 问题编号 | 问题描述 | 严重程度 | 影响范围 | 根因 |
|---------|---------|---------|---------|------|
| `ORG-01` | 2D/3D 目录完全隔离，零代码共享 | **严重** | 全部 | 架构设计缺乏统一规划 |
| `ORG-02` | 工具函数 `utilitys.py` 80% 重复（`create_output_dir`、`save_loss_to_csv`） | **严重** | 2D+3D utility | 无共享模块机制 |
| `ORG-03` | `train()` 函数在 3 个 Notebook 中各定义一次（~90% 重复） | **严重** | 全部 Notebook | 训练逻辑未模块化为 `.py` |
| `ORG-04` | 废弃代码保留在注释中（`deep_tensor_3d.py` 含 100+ 行旧版 CP_DIP） | **严重** | 3D 模型 | 版本控制意识不足 |
| `ORG-05` | Notebook 内嵌完整模型定义（`NeuralSVD_MLP` 在 `main_unfold.ipynb` 中重新定义） | **严重** | 3D 展开 | DRY 原则被严重违反 |
| `ORG-06` | `utilitys.py` 拼写错误（应为 `utilities.py`） | 低 | 2D+3D | 英语拼写疏忽 |
| `ORG-07` | 可视化模块文件名不一致（2D 复数 `visualizations.py` vs 3D 单数 `visualization.py`） | 低 | 2D+3D | 命名规范缺失 |

**关键数据点**:
- 2D `utilitys.py` 共 85 行，其中约 68 行在 3D 版本中有完全相同的副本
- 3D `utilitys.py` 共 227 行，其中约 159 行是新增独有功能
- 三个 Notebook 共 32 个单元格，仅 1 个 Markdown 单元格且为空

### 2.2 架构设计问题

| 问题编号 | 问题描述 | 严重程度 | 影响范围 | 根因 |
|---------|---------|---------|---------|------|
| `ARC-01` | **所有模型直接继承 `nn.Module`，无统一抽象基类** | **严重** | 全部模型 | 缺乏接口设计意识 |
| `ARC-02` | `forward()` 方法签名不一致：`CNNFC(x, k=None)` vs `CP_DIP(X_true)` vs `VM3D(X, k=None, slice_batch=32)` | **严重** | 全部模型 | 无接口约束 |
| `ARC-03` | `loss()` 方法返回值格式不一致：`CNNFC → (mse, ortho, total)` vs `MLP → (mse, zero_tensor, nested_mse)` vs `VM3D → (rec, 0.0_tensor, rec)` | **严重** | 全部模型 | 无标准化接口 |
| `ARC-04` | 模型输出字典键名不一致：`{'X_rec', 'U', 'V', 'uv_list'}` vs `{'X_rec', 'U', 'V', 'W'}` vs `{'X_rec', 'U1', 'U2', 'U3'}` | **严重** | 全部模型 | 无输出格式规范 |
| `ARC-05` | 正交性损失函数 `orthogonality_loss()` 在 CNNFC 和 CP_DIP 中重复实现 | 中 | CNNFC, CP_DIP | 无共享损失函数模块 |
| `ARC-06` | Sequential Nesting 逻辑在 CNNFC 和 MLP 中重复实现（~80% 共同逻辑） | 中 | CNNFC, MLP | 无共享训练策略 |
| `ARC-07` | VM3D 三方向处理逻辑几乎相同但硬编码三次 | 中 | VM3D | 缺乏方向抽象 |
| `ARC-08` | CNNFC 网络结构硬编码 4 层卷积，输入尺寸必须是 16 的倍数 | 中 | CNNFC | 无自适应设计 |
| `ARC-09` | DIP_1D 编码器-解码器结构硬编码（4 层，固定卷积核 (3,1)） | 中 | CP_DIP | 无参数化设计 |
| `ARC-10` | 模型选择通过注释/解注释代码块切换（极其脆弱） | **严重** | 3D main | 无配置驱动机制 |

### 2.3 可复用性问题

| 问题编号 | 问题描述 | 严重程度 | 影响范围 |
|---------|---------|---------|---------|
| `RUS-01` | 训练函数 `train()` 定义在 Notebook 中，无法在 `.py` 中复用 | **严重** | 全部 Notebook |
| `RUS-02` | 2D 可视化与模型推理逻辑深度耦合（`visualize_results()` 内部直接调用 `model(data, k)`） | **严重** | 2D 可视化 |
| `RUS-03` | 2D 正交性计算函数定义在 `visualize_results()` 内部，无法复用 | 中 | 2D 可视化 |
| `RUS-04` | 正交性损失函数支持维度不通用（CNNFC 处理 2 个因子，CP_DIP 处理 3 个因子） | 中 | 模型层 |
| `RUS-05` | 3D 可视化依赖 Jupyter 环境（ipyvolume），无法在脚本中运行 | **严重** | 3D 可视化 |
| `RUS-06` | 2D 版本缺少损失曲线可视化（3D 有 `plot_losses()` 但 2D 无） | 中 | 2D 工具 |
| `RUS-07` | 2D 版本缺少实验参数记录（3D 有 `log_experiment_details()` 但 2D 无） | 中 | 2D 工具 |

### 2.4 可扩展性问题

| 问题编号 | 问题描述 | 严重程度 | 影响范围 |
|---------|---------|---------|---------|
| `EXT-01` | **全部参数硬编码**（路径、lr、epochs、rank、k、weight、temperature 等） | **严重** | 全部 |
| `EXT-02` | **无配置管理系统**（无 YAML/JSON/INI/CLI 参数/环境变量） | **严重** | 全部 |
| `EXT-03` | 数据路径硬编码 Windows 绝对路径（`E:\SVD\grey_data\...`） | **严重** | 全部数据加载 |
| `EXT-04` | 新模型接入需要：创建模型文件 + 修改 Notebook + 修改可视化 + 修改训练 | **严重** | 架构层 |
| `EXT-05` | 无学习率调度（Learning Rate Scheduler） | 中 | 训练层 |
| `EXT-06` | 无早停（Early Stopping）机制 | 中 | 训练层 |
| `EXT-07` | 无模型保存/加载（checkpoint）机制 | 中 | 训练层 |
| `EXT-08` | 超参数搜索（网格搜索/贝叶斯优化）不支持 | 中 | 实验层 |
| `EXT-09` | rank 参数命名不一致（`k`/`r`/`rank` 混用） | 低 | 全部模型 |

### 2.5 稳定性问题

| 问题编号 | 问题描述 | 严重程度 | 影响范围 |
|---------|---------|---------|---------|
| `STB-01` | **无异常处理**：数据加载无 try-except，forward 无边缘情况处理 | **严重** | 全部 |
| `STB-02` | **无随机种子管理**：`torch.manual_seed()` 和 `np.random.seed()` 均未设置 | **严重** | 全部 |
| `STB-03` | **无测试代码**：无任何单元测试或集成测试 | **严重** | 全部 |
| `STB-04` | CNNFC 在 `r==0` 时返回特殊字典格式，调用方可能未处理 | 中 | CNNFC |
| `STB-05` | CP-ALS 基准在分解失败时返回零张量，但仅打印 Warning | 中 | 3D 基准 |
| `STB-06` | 内存管理依赖 `del` 语句，不够可靠 | 低 | 3D 训练 |
| `STB-07` | `load_skull_data` 中 axis 参数错误时 ValueError 信息不完整 | 低 | 3D 数据 |

### 2.6 可读性问题

| 问题编号 | 问题描述 | 严重程度 | 影响范围 |
|---------|---------|---------|---------|
| `RD-01` | 无类型注解（函数参数和返回值类型未标注） | 中 | 全部 |
| `RD-02` | 文档字符串不完整（部分有、部分无、中英文混用） | 中 | 全部 |
| `RD-03` | 三个 Notebook 共 32 个单元格，仅 1 个空 Markdown 单元格 | **严重** | Notebook |
| `RD-04` | `CP` 类名过于通用（与 `CP_DIP` 区分不清） | 低 | SliceNet |
| `RD-05` | `Fiber` 类名与实际功能不完全匹配（处理的是 slices 而非 fibers） | 低 | SliceNet |
| `RD-06` | `loss()` 方法语义不一致（各模型返回值含义不同） | 中 | 全部模型 |
| `RD-07` | `temperature=0` 使正交损失恒为 0，但参数名不够直观 | 中 | 正交损失 |

### 2.7 可复现性问题

| 问题编号 | 问题描述 | 严重程度 | 影响范围 |
|---------|---------|---------|---------|
| `RPT-01` | **无随机种子** → 每次运行结果不同 | **严重** | 全部 |
| `RPT-02` | **无依赖版本记录** → 无 `requirements.txt` | **严重** | 全部 |
| `RPT-03` | **路径硬编码** → 数据获取困难 | **严重** | 全部 |
| `RPT-04` | 2D 版本无实验参数记录 | 中 | 2D |
| `RPT-05` | 无环境配置说明 | 中 | 全部 |
| `RPT-06` | 模型选择通过注释切换 → 无法追踪实际运行配置 | **严重** | 3D main |
| `RPT-07` | 输出目录只以 model1 命名，model2 结果混存 | 低 | 2D |

---

## 3. 重构后的抽象层级

重构后的系统采用 **7 层抽象架构**，遵循 **SOLID 设计原则** 和 **依赖倒置原则**。高层模块（训练、评估、可视化）依赖抽象接口，不依赖具体实现。

```
┌─────────────────────────────────────────────────────────────┐
│                    Entry Point (train.py)                    │
├──────────┬──────────┬──────────┬──────────────────────────────┤
│ Config   │  Data    │ Training │  Evaluation / Visualization  │
│  Layer   │  Layer   │  Layer   │        Layer                 │
├──────────┴──────────┴──────────┴──────────────────────────────┤
│                   Model Layer (BaseDecompositionModel)        │
├───────────────────────────────────────────────────────────────┤
│                    Utility Layer (logging, io, seed)          │
└───────────────────────────────────────────────────────────────┘
```

### 3.1 配置层 (Config Layer)

**职责**: 集中管理所有实验配置，支持 YAML 文件定义、命令行覆盖、多运行（multirun）。

**技术选型**: **Hydra** (`hydra-core`) + **OmegaConf**

**理由**:
- 原生支持 YAML 配置文件 + 命令行覆盖
- 内置 multirun 支持批量实验（网格搜索）
- 自动输出目录管理（每个实验自动创建时间戳目录）
- 与 PyTorch 生态兼容良好

**关键设计**:

```python
# configs/schema.py — 配置模式定义（用于 IDE 提示和校验）
from dataclasses import dataclass, field
from typing import List, Optional

@dataclass
class ExperimentConfig:
    name: str = "tensor_decomposition"
    seed: int = 42
    output_dir: str = "./outputs"
    device: str = "auto"  # "auto" | "cuda" | "cpu"

@dataclass
class DataConfig:
    name: str = ""          # 数据集标识，如 "4" (2D), "skull" (3D)
    path: str = "./data"    # 数据根目录
    format: str = "auto"    # "npy" | "txt" | "raw" | "auto"
    normalize: bool = True

@dataclass
class ModelConfig:
    name: str = ""                  # 模型名称
    rank: int = 8                   # 分解秩 (统一使用 rank，不再用 k)
    base_channels: int = 32         # 基础通道数
    hidden_dim: int = 128           # MLP 隐藏层维度
    depth: int = 3                  # 网络深度
    use_fourier: bool = False       # 是否使用傅里叶特征
    use_sequential_nesting: bool = True
    ortho_temperature: float = 1.0  # 正交约束温度 (0 = 禁用)
    ortho_weight: float = 0.0       # 正交损失权重

@dataclass
class TrainingConfig:
    epochs: int = 100
    optimizer: str = "Adam"
    lr: float = 1e-3
    use_k_loop: bool = True
    log_interval: int = 100
    scheduler: Optional[str] = None  # "plateau" | "step" | null
    early_stopping: Optional[int] = None  # patience epochs
    clip_grad: Optional[float] = None

@dataclass
class Config:
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
```

**Hydra 配置组织**:

```
configs/
├── _base_/                     # 基础配置（被其他配置继承）
│   ├── experiment.yaml
│   ├── data/
│   │   ├── 2d_image.yaml
│   │   ├── skull.yaml
│   │   ├── mnist3d.yaml
│   │   └── c60.yaml
│   └── training/
│       ├── kloop.yaml
│       └── direct.yaml
├── model/
│   ├── cnnfc.yaml
│   ├── neuralsvd_mlp.yaml
│   ├── cp_dip.yaml
│   ├── vm3d.yaml
│   └── slicenet.yaml
├── 2d_cnnfc.yaml               # 组合配置（实验入口）
├── 2d_mlp.yaml
├── 3d_cp_dip.yaml
├── 3d_vm3d.yaml
├── 3d_slicenet.yaml
└── 3d_unfold.yaml
```

### 3.2 数据层 (Data Layer)

**职责**: 统一 2D/3D 数据加载，支持多格式（`.npy` / `.txt` / `.raw`），提供标准化的 `Dataset` 和 `DataLoader` 接口。

**关键抽象**:

```python
# src/data/base.py
from abc import ABC, abstractmethod
from torch.utils.data import Dataset
import torch

class BaseTensorDataset(ABC, Dataset):
    """张量分解数据集基类。

    所有子类必须实现 `load()` 方法，返回 (data_tensor, metadata_dict)。
    data_tensor 的形状:
        - 2D: [1, H, W] 或 [N, H, W]
        - 3D: [B, D, H, W] 或 [1, D, H, W]
    """

    def __init__(self, data_path: str, name: str = ""):
        self.data_path = data_path
        self.name = name
        self.data: torch.Tensor = None
        self.metadata: dict = {}
        self._load()

    @abstractmethod
    def _load(self) -> None:
        """加载数据到 self.data 和 self.metadata。"""
        pass

    def __len__(self) -> int:
        return 1  # 默认单样本（整个张量作为整体分解）

    def __getitem__(self, idx: int) -> tuple:
        return self.data, self.metadata

    @property
    def shape(self) -> tuple:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return len(self.shape)


# src/data/loaders.py
class NPYDataset(BaseTensorDataset):
    """加载 .npy 格式的 NumPy 数组。"""
    def _load(self) -> None:
        arr = np.load(self.data_path)
        self.data = torch.from_numpy(arr).float()
        if self.data.ndim == 2:  # [H, W] → [1, H, W]
            self.data = self.data.unsqueeze(0)
        self.metadata = {"source": self.data_path, "format": "npy"}

class TXTDataset(BaseTensorDataset):
    """加载 .txt 格式的 Python 字面量（如 3D MNIST）。"""
    def _load(self) -> None:
        with open(self.data_path, 'r') as f:
            content = f.read()
        arr = np.array(ast.literal_eval(content))
        self.data = torch.from_numpy(arr).float().unsqueeze(0)
        self.metadata = {"source": self.data_path, "format": "txt"}

class RAWDataset(BaseTensorDataset):
    """加载 .raw 格式的二进制原始数据（如 hazelnut）。"""
    def __init__(self, data_path: str, name: str = "",
                 shape: tuple = None, dtype: np.dtype = np.uint8,
                 normalize: bool = True):
        self.raw_shape = shape
        self.raw_dtype = dtype
        self.normalize = normalize
        super().__init__(data_path, name)

    def _load(self) -> None:
        arr = np.fromfile(self.data_path, dtype=self.raw_dtype)
        arr = arr.reshape(self.raw_shape)
        arr = arr.astype(np.float32)
        if self.normalize:
            arr = arr / 255.0
        self.data = torch.from_numpy(arr).float().unsqueeze(0)
        self.metadata = {"source": self.data_path, "format": "raw",
                        "original_shape": self.raw_shape}


# src/data/factory.py — 数据集工厂
def create_dataset(cfg: DataConfig) -> BaseTensorDataset:
    """根据配置创建对应的数据集实例。"""
    # 自动解析路径和格式
    data_path = resolve_data_path(cfg.name, cfg.path, cfg.format)
    format_type = detect_format(data_path)

    dataset_class = {
        "npy": NPYDataset,
        "txt": TXTDataset,
        "raw": RAWDataset,
    }[format_type]

    return dataset_class(data_path=data_path, name=cfg.name)


# src/data/transforms.py — 数据变换（unfold 等）
def unfold_3d(tensor: torch.Tensor, axis: str) -> torch.Tensor:
    """3D 张量的 mode-n unfolding。

    Args:
        tensor: [B, D, H, W] 3D 张量
        axis: "H" | "W" | "D"，展开轴

    Returns:
        unfolded: [B, N, M] 2D 矩阵
    """
    B, D, H, W = tensor.shape
    if axis == "H":
        return tensor.permute(0, 2, 1, 3).contiguous().view(B, H, D * W)
    elif axis == "W":
        return tensor.permute(0, 3, 1, 2).contiguous().view(B, W, D * H)
    elif axis == "D":
        return tensor.contiguous().view(B, D, H * W)
    else:
        raise ValueError(f"axis must be 'H'/'W'/'D', got '{axis}'")
```

### 3.3 模型层 (Model Layer)

**职责**: 定义统一的抽象基类，所有分解模型继承该基类并实现标准接口。

**核心抽象**:

```python
# src/models/base.py
from abc import ABC, abstractmethod
from typing import Dict, Tuple, List
import torch
import torch.nn as nn

class DecompositionOutput:
    """标准化的分解输出容器。"""

    def __init__(
        self,
        reconstruction: torch.Tensor,   # [B, ...] 重建张量
        factors: List[torch.Tensor],    # [U, V, W, ...] 因子矩阵列表
        factor_dict: Dict[str, torch.Tensor] = None,  # 命名因子字典
    ):
        self.reconstruction = reconstruction  # X_rec
        self.factors = factors                # 列表形式 [U, V, ...]
        self.factor_dict = factor_dict or {}  # 字典形式 {"U": U, ...}

    def to_dict(self) -> Dict[str, torch.Tensor]:
        """转为字典，兼容旧代码的可视化需求。"""
        result = {"X_rec": self.reconstruction}
        if self.factor_dict:
            result.update(self.factor_dict)
        else:
            names = ["U", "V", "W", "A1", "A2", "A3"]
            for i, f in enumerate(self.factors):
                result[names[i] if i < len(names) else f"factor_{i}"] = f
        return result


class BaseDecompositionModel(nn.Module, ABC):
    """张量分解模型的抽象基类。

    所有分解模型（2D/3D）必须继承此类并实现以下接口。
    统一使用 `rank` 作为分解秩参数（替代原来不一致的 k/r）。
    """

    def __init__(self, rank: int, **kwargs):
        super().__init__()
        self.rank = rank
        self.model_name = self.__class__.__name__

    @abstractmethod
    def forward(self, x: torch.Tensor, **kwargs) -> DecompositionOutput:
        """前向传播，执行分解并返回重建结果和因子矩阵。

        Args:
            x: 输入张量
                - 2D: [B, H, W]
                - 3D: [B, D, H, W]
            **kwargs: 模型特定的可选参数

        Returns:
            DecompositionOutput: 标准化的分解输出
        """
        pass

    @abstractmethod
    def compute_loss(
        self,
        target: torch.Tensor,
        output: DecompositionOutput,
        **kwargs
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """计算损失函数。

        Args:
            target: 目标张量（原始输入）
            output: forward 的输出

        Returns:
            (reconstruction_loss, orthogonality_loss, total_loss)
            - reconstruction_loss: MSE 重建损失（始终 >= 0）
            - orthogonality_loss: 正交约束损失（始终 >= 0）
            - total_loss: 总损失 = recon_loss + ortho_weight * ortho_loss
        """
        pass

    def reconstruct(self, factors: List[torch.Tensor]) -> torch.Tensor:
        """从因子矩阵重建张量（默认 CP 风格外积求和）。

        子类可根据分解类型覆盖此方法。
        """
        if len(factors) == 2:  # 2D SVD
            return torch.matmul(factors[0], factors[1].transpose(-2, -1))
        elif len(factors) == 3:  # 3D CP
            return torch.einsum('bir,bjr,bkr->bijk',
                               factors[0], factors[1], factors[2])
        else:
            raise NotImplementedError(
                f"Reconstruction for {len(factors)} factors not implemented"
            )

    @property
    def info(self) -> str:
        """返回模型信息字符串，用于日志和实验记录。"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(
            p.numel() for p in self.parameters() if p.requires_grad
        )
        return (
            f"Model: {self.model_name}\n"
            f"  Rank: {self.rank}\n"
            f"  Total params: {total_params:,}\n"
            f"  Trainable params: {trainable_params:,}"
        )


# src/models/_2d/ — 2D 模型实现
class CNNFC(BaseDecompositionModel):
    """CNN+FC 神经网络 SVD 分解。"""
    def __init__(self, rank: int, input_size: tuple,
                 base_channels: int = 1, temperature: float = 1.0, **kwargs):
        super().__init__(rank=rank, **kwargs)
        H, W = input_size
        # ... (保持原有网络结构，但使用参数化层数)

    def forward(self, x: torch.Tensor, rank: int = None) -> DecompositionOutput:
        # ... 返回 DecompositionOutput(reconstruction, factors, factor_dict)
        pass

    def compute_loss(self, target, output, **kwargs):
        # ... 返回 (recon_loss, ortho_loss, total_loss)
        pass

class NeuralSVD_MLP(BaseDecompositionModel):
    """MLP+傅里叶特征 SVD 分解。"""
    def __init__(self, rank: int, input_size: tuple,
                 hidden: int = 128, depth: int = 3,
                 use_fourier: bool = True, **kwargs):
        super().__init__(rank=rank, **kwargs)
        # ...

# src/models/_3d/ — 3D 模型实现
class CP_DIP(BaseDecompositionModel):
    """基于 DIP 的 CP 张量分解。"""
    def __init__(self, rank: int, tensor_size: tuple,
                 base_channels: int = 32, **kwargs):
        super().__init__(rank=rank, **kwargs)
        # ... 组合 3 个 DIP_1D

class VM3D(BaseDecompositionModel):
    """Vector-Matrix 3D 分解。"""
    def __init__(self, rank: int, base_channels: int = 25, **kwargs):
        super().__init__(rank=rank, **kwargs)
        # ... 组合 3 个 VM2D

class SliceNetCP(BaseDecompositionModel):
    """基于 Slice 卷积网络的 CP 分解。"""
    def __init__(self, rank: int, base_channels: int = 32, **kwargs):
        super().__init__(rank=rank, **kwargs)
        # ... 组合 3 个 Fiber


# src/models/factory.py — 模型工厂
MODEL_REGISTRY = {
    "CNNFC": CNNFC,
    "NeuralSVD_MLP": NeuralSVD_MLP,
    "CP_DIP": CP_DIP,
    "VM3D": VM3D,
    "SliceNetCP": SliceNetCP,
}

def create_model(cfg: ModelConfig, data_info: dict) -> BaseDecompositionModel:
    """根据配置和数据信息创建模型实例。"""
    model_class = MODEL_REGISTRY[cfg.name]
    # 根据数据维度自动注入 input_size/tensor_size
    return model_class(
        rank=cfg.rank,
        base_channels=cfg.base_channels,
        # ... 其他参数从 cfg 中提取
    )
```

**正交性损失的通用实现**:

```python
# src/models/losses.py
import torch
import torch.nn.functional as F

def orthogonality_loss(*factors: torch.Tensor,
                       temperature: float = 1.0) -> torch.Tensor:
    """计算多个因子矩阵的正交性损失（通用版本）。

    支持任意数量的因子矩阵：2个（2D SVD）或3个（3D CP）。
    使用交叉熵软正交：将 Gram 矩阵对角线视为正类，非对角线视为负类。

    Args:
        *factors: 因子矩阵列表，每个形状 [B, N, R]
        temperature: 温度参数，控制 Gram 矩阵缩放
                     temperature=0 时损失恒为 0（禁用正交约束）

    Returns:
        正交性损失标量
    """
    if temperature == 0:
        return torch.tensor(0.0, device=factors[0].device)

    total_loss = 0.0
    for F_mat in factors:
        batch_size, _, r = F_mat.shape
        targets = torch.arange(r, device=F_mat.device)
        for b in range(batch_size):
            F_n = F.normalize(F_mat[b], p=2, dim=0)
            S = torch.matmul(F_n.t(), F_n) * temperature
            total_loss += F.cross_entropy(S, targets)
    return total_loss / len(factors)


class DecompositionLoss(nn.Module):
    """组合损失：重建损失 + 正交约束。"""

    def __init__(self, ortho_weight: float = 0.0,
                 ortho_temperature: float = 1.0):
        super().__init__()
        self.ortho_weight = ortho_weight
        self.ortho_temperature = ortho_temperature

    def forward(self, target: torch.Tensor,
                output: DecompositionOutput) -> tuple:
        recon_loss = F.mse_loss(output.reconstruction, target)

        if self.ortho_weight > 0:
            ortho_loss = orthogonality_loss(
                *output.factors,
                temperature=self.ortho_temperature
            )
        else:
            ortho_loss = torch.tensor(0.0, device=target.device)

        total_loss = recon_loss + self.ortho_weight * ortho_loss
        return recon_loss, ortho_loss, total_loss
```

### 3.4 训练层 (Training Layer)

**职责**: 提供统一的训练器，支持 K-loop 和 Direct 两种训练策略，内置回调机制。

**关键设计**:

```python
# src/training/trainer.py
from typing import Dict, Any, Optional, Callable, List
import torch
import time
from pathlib import Path

class TrainingCallback(ABC):
    """训练回调基类。"""
    def on_epoch_end(self, epoch: int, losses: dict, **kwargs) -> None: pass
    def on_training_end(self, history: dict, **kwargs) -> None: pass
    def on_k_start(self, k: int, **kwargs) -> None: pass

class Trainer:
    """统一训练器，支持 K-loop Sequential Nesting 和 Direct 两种模式。"""

    def __init__(
        self,
        model: BaseDecompositionModel,
        optimizer: torch.optim.Optimizer,
        loss_fn: DecompositionLoss,
        device: torch.device,
        use_k_loop: bool = False,
        log_interval: int = 100,
        callbacks: Optional[List[TrainingCallback]] = None,
    ):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device
        self.use_k_loop = use_k_loop
        self.log_interval = log_interval
        self.callbacks = callbacks or []
        self.history: Dict[str, Any] = {}

    def fit(self, data: torch.Tensor, epochs: int) -> Dict[str, Any]:
        """训练入口。"""
        self.model.train()
        data = data.to(self.device)
        start_time = time.time()

        if self.use_k_loop:
            self.history = self._train_k_loop(data, epochs)
        else:
            self.history = self._train_direct(data, epochs)

        self.history["elapsed_time"] = time.time() - start_time

        for cb in self.callbacks:
            cb.on_training_end(self.history)

        return self.history

    def _train_k_loop(self, data: torch.Tensor,
                      epochs: int) -> Dict[str, Any]:
        """K-Loop Sequential Nesting 训练。"""
        losses_by_k = {
            k: {"mse": [], "ortho": [], "total": []}
            for k in range(1, self.model.rank + 1)
        }

        for k in range(1, self.model.rank + 1):
            for cb in self.callbacks:
                cb.on_k_start(k)

            for epoch in range(epochs):
                self.optimizer.zero_grad()
                output = self.model(data, rank=k)
                recon, ortho, total = self.loss_fn(data, output)

                losses_by_k[k]["mse"].append(recon.item())
                losses_by_k[k]["ortho"].append(ortho.item())
                losses_by_k[k]["total"].append(total.item())

                total.backward()
                self.optimizer.step()

                if epoch % self.log_interval == 0:
                    print(f"  [rank={k}] Epoch {epoch}/{epochs}: "
                          f"MSE={recon.item():.6f}")

        return {"losses": losses_by_k, "mode": "k_loop"}

    def _train_direct(self, data: torch.Tensor,
                      epochs: int) -> Dict[str, Any]:
        """Direct 直接训练。"""
        losses = {"mse": [], "ortho": [], "total": []}

        for epoch in range(epochs):
            self.optimizer.zero_grad()
            output = self.model(data)
            recon, ortho, total = self.loss_fn(data, output)

            losses["mse"].append(recon.item())
            losses["ortho"].append(ortho.item())
            losses["total"].append(total.item())

            total.backward()
            self.optimizer.step()

            if epoch % self.log_interval == 0:
                print(f"  Epoch {epoch}/{epochs}: MSE={recon.item():.6f}")

        return {"losses": losses, "mode": "direct"}


# src/training/callbacks.py
class LossCSVCallback(TrainingCallback):
    """保存 loss 历史到 CSV。"""
    def __init__(self, save_dir: Path):
        self.save_dir = save_dir

    def on_training_end(self, history: dict, **kwargs):
        save_loss_to_csv(history["losses"], self.save_dir / "losses.csv")

class ExperimentLogCallback(TrainingCallback):
    """记录实验参数和结果。"""
    def __init__(self, config: dict, save_dir: Path):
        self.config = config
        self.save_dir = save_dir

    def on_training_end(self, history: dict, **kwargs):
        log_experiment_details(self.config, self.save_dir)

class CheckpointCallback(TrainingCallback):
    """保存模型检查点。"""
    def __init__(self, save_dir: Path, save_interval: int = 100):
        self.save_dir = save_dir
        self.save_interval = save_interval

    def on_epoch_end(self, epoch: int, losses: dict, **kwargs):
        if epoch % self.save_interval == 0:
            # 保存检查点逻辑
            pass
```

### 3.5 评估层 (Evaluation Layer)

**职责**: 提供标准化的评估指标（MSE、RelErr、OrthErr）和传统分解方法基准（SVD、HOSVD、CP-ALS）。

**关键设计**:

```python
# src/evaluation/metrics.py
import torch
import numpy as np

def mse(pred: torch.Tensor, target: torch.Tensor) -> float:
    """均方误差。"""
    return F.mse_loss(pred, target).item()

def relative_error(pred: torch.Tensor, target: torch.Tensor,
                   baseline_mse: float) -> float:
    """相对误差 = model_MSE / baseline_MSE。"""
    return F.mse_loss(pred, target).item() / (baseline_mse + 1e-12)

def orthogonality_error(factor: torch.Tensor) -> float:
    """正交误差 = ||F^T @ F - I||_fro / ||I||_fro。"""
    F_mat = factor[0] if factor.ndim == 3 else factor  # 取第一个 batch
    _, r = F_mat.shape
    F_n = F.normalize(F_mat, p=2, dim=0)
    gram = torch.matmul(F_n.t(), F_n)
    I = torch.eye(r, device=gram.device)
    return (torch.norm(gram - I, p='fro') / torch.norm(I, p='fro')).item()

def peak_memory_mb() -> float:
    """峰值显存占用 (MB)。"""
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1024 / 1024
    return 0.0


# src/evaluation/baselines.py
import torch
import tensorly as tl
from tensorly.decomposition import parafac, tucker

def svd_baseline(X: torch.Tensor, rank: int) -> torch.Tensor:
    """SVD 基准重建。

    Args:
        X: [B, H, W] 2D 矩阵
        rank: 分解秩

    Returns:
        X_rec: [B, H, W] SVD 重建
    """
    results = []
    for b in range(X.shape[0]):
        U, S, Vh = torch.linalg.svd(X[b], full_matrices=False)
        U_r, S_r, Vh_r = U[:, :rank], S[:rank], Vh[:rank, :]
        X_rec = U_r @ torch.diag(S_r) @ Vh_r
        results.append(X_rec)
    return torch.stack(results)

def hosvd_baseline(X: torch.Tensor, rank: int) -> torch.Tensor:
    """HOSVD (Tucker) 基准重建。

    Args:
        X: [B, D, H, W] 3D 张量
        rank: 分解秩（三个维度相同）

    Returns:
        X_rec: [B, D, H, W] HOSVD 重建
    """
    tl.set_backend('pytorch')
    results = []
    for b in range(X.shape[0]):
        core, factors = tucker(
            X[b], ranks=[rank, rank, rank],
            init='svd', svd='truncated_svd'
        )
        X_rec = tl.tucker_to_tensor((core, factors))
        results.append(X_rec)
    return torch.stack(results)

def cp_als_baseline(X: torch.Tensor, rank: int) -> torch.Tensor:
    """CP-ALS 基准重建。

    Args:
        X: [B, D, H, W] 3D 张量
        rank: 分解秩

    Returns:
        X_rec: [B, D, H, W] CP-ALS 重建
    """
    tl.set_backend('pytorch')
    results = []
    for b in range(X.shape[0]):
        try:
            X_np = X[b].cpu().numpy()
            X_mean, X_std = X_np.mean(), X_np.std()
            X_normalized = (X_np - X_mean) / (X_std + 1e-8)
            weights, factors = parafac(
                X_normalized, rank=rank,
                n_iter_max=500, init='svd', svd='truncated_svd'
            )
            X_rec = tl.cp_to_tensor((weights, factors))
            X_rec = X_rec * (X_std + 1e-8) + X_mean
            results.append(torch.from_numpy(X_rec).float())
        except Exception:
            results.append(torch.zeros_like(X[b]))
    return torch.stack(results)


# src/evaluation/evaluator.py
class Evaluator:
    """评估器：计算指标并与基准方法对比。"""

    def __init__(self, baselines: List[str] = None,
                 metrics: List[str] = None):
        self.baselines = baselines or ["svd"]
        self.metrics = metrics or ["mse", "relerr", "ortherr"]
        self.baseline_fn = {
            "svd": svd_baseline,
            "hosvd": hosvd_baseline,
            "cp_als": cp_als_baseline,
        }

    def run(self, data: torch.Tensor, model: BaseDecompositionModel,
            rank: int, save_dir: Optional[Path] = None) -> dict:
        """运行完整评估。"""
        model.eval()
        with torch.no_grad():
            output = model(data)

        results = {
            "model_name": model.model_name,
            "rank": rank,
            "metrics": {},
            "baselines": {},
        }

        # 计算模型指标
        results["metrics"]["mse"] = mse(output.reconstruction, data)
        for i, factor in enumerate(output.factors):
            results["metrics"][f"ortherr_{i}"] = orthogonality_error(factor)

        # 计算基准
        for bl_name in self.baselines:
            if bl_name in self.baseline_fn:
                bl_recon = self.baseline_fn[bl_name](data, rank)
                bl_mse = mse(bl_recon, data)
                results["baselines"][bl_name] = {
                    "mse": bl_mse,
                    "relerr": results["metrics"]["mse"] / (bl_mse + 1e-12),
                }

        return results
```

### 3.6 可视化层 (Visualization Layer)

**职责**: 与推理解耦的可视化工具，只接受预计算的张量结果，不直接调用模型。

**关键设计**:

```python
# src/visualization/plot_2d.py
import matplotlib.pyplot as plt
import torch
import numpy as np
from pathlib import Path

def plot_reconstruction_comparison(
    original: torch.Tensor,
    reconstructions: Dict[str, torch.Tensor],
    save_path: Optional[Path] = None,
    cmap: str = "gray",
    figsize: tuple = (20, 5),
):
    """绘制 2D 重建对比图。

    Args:
        original: [H, W] 原始图像
        reconstructions: {"SVD": rec_svd, "Model1": rec_1, ...}
        save_path: 保存路径（None 则不保存）
    """
    n = len(reconstructions) + 1
    fig, axes = plt.subplots(1, n, figsize=figsize)

    axes[0].imshow(original.cpu().numpy(), cmap=cmap)
    axes[0].set_title("Original")
    axes[0].axis("off")

    for i, (name, rec) in enumerate(reconstructions.items(), 1):
        axes[i].imshow(rec.squeeze().cpu().numpy(), cmap=cmap)
        axes[i].set_title(name)
        axes[i].axis("off")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_orthogonality_heatmap(
    factors: Dict[str, torch.Tensor],
    save_path: Optional[Path] = None,
    figsize: tuple = (15, 5),
):
    """绘制正交性热力图（Gram 矩阵）。"""
    n = len(factors)
    fig, axes = plt.subplots(1, n, figsize=figsize)
    if n == 1:
        axes = [axes]

    for i, (name, factor) in enumerate(factors.items()):
        F = factor[0] if factor.ndim == 3 else factor  # 取第一个 batch
        F_n = F.normalize(F, p=2, dim=0)
        gram = (F_n.t() @ F_n).cpu().numpy()
        im = axes[i].imshow(gram, cmap="viridis_r", vmin=-1, vmax=1)
        axes[i].set_title(f"{name}^T @ {name}")
        plt.colorbar(im, ax=axes[i])

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


# src/visualization/plot_3d.py
def plot_3d_volume(volume: torch.Tensor, threshold: float = 0.0,
                   save_path: Optional[Path] = None):
    """绘制 3D 体数据（使用 matplotlib 的 3D 投影作为非交互式备选）。

    注：ipyvolume 交互式可视化保留在 notebook 中使用，
        但脚本环境中使用 matplotlib 的 3D 投影。
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D

    vol = volume.squeeze().cpu().numpy()
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')

    # 使用体素点云渲染
    x, y, z = np.where(vol > threshold)
    ax.scatter(x, y, z, c=vol[x, y, z], cmap='viridis', s=1, alpha=0.5)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_loss_curves(losses: dict, save_path: Optional[Path] = None,
                     mode: str = "k_loop"):
    """绘制损失曲线。

    Args:
        losses: K-loop 格式 {k: {'mse': [], ...}} 或 Direct 格式
        mode: "k_loop" | "direct"
    """
    if mode == "k_loop":
        # K-loop: 2x2 子图
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        # ... 绘制 total/mse/ortho 曲线 + 最终损失 vs K
    else:
        # Direct: 1x3 子图
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for i, key in enumerate(["total", "mse", "ortho"]):
            axes[i].plot(losses[key])
            axes[i].set_title(f"{key.upper()} Loss")
            axes[i].set_yscale('log')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
```

### 3.7 工具层 (Utility Layer)

**职责**: 提供日志管理、IO 工具、随机种子管理、实验记录等跨层共享功能。

**关键设计**:

```python
# src/utils/seed.py
import torch
import numpy as np
import random

def set_seed(seed: int = 42) -> None:
    """设置全局随机种子，确保实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# src/utils/logging.py
import logging
import sys
from pathlib import Path

def setup_logger(name: str = "DNN4TensorDecomposition",
                 level: int = logging.INFO,
                 log_file: Optional[Path] = None) -> logging.Logger:
    """配置日志系统。"""
    logger = logging.getLogger(name)
    logger.setLevel(level)

    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s - %(name)s - %(message)s"
    )

    # 控制台输出
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 文件输出
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


# src/utils/io.py
import json
from pathlib import Path
from datetime import datetime

def create_output_dir(experiment_name: str, model_name: str,
                      data_name: str, rank: int,
                      base_dir: str = "./outputs") -> Path:
    """创建实验输出目录。

    命名格式: {base_dir}/{experiment_name}/{model}_{data}_r{rank}_{MMDD-HHMMSS}
    """
    timestamp = datetime.now().strftime("%m%d-%H%M%S")
    dir_name = f"{model_name}_{data_name}_r{rank}_{timestamp}"
    output_dir = Path(base_dir) / experiment_name / dir_name
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir

def save_loss_to_csv(losses: dict, save_path: Path,
                     mode: str = "k_loop") -> None:
    """保存损失历史到 CSV。

    Args:
        losses: K-loop {k: {'mse': [], ...}} 或 Direct {'mse': [], ...}
        mode: "k_loop" | "direct"
    """
    import pandas as pd

    if mode == "k_loop":
        rows = []
        for k, k_losses in losses.items():
            for epoch in range(len(k_losses["mse"])):
                rows.append({
                    "k": k, "epoch": epoch,
                    "mse": k_losses["mse"][epoch],
                    "ortho": k_losses["ortho"][epoch],
                    "total": k_losses["total"][epoch],
                })
        df = pd.DataFrame(rows)
    else:
        df = pd.DataFrame(losses)

    df.to_csv(save_path, index=False)

def log_experiment_details(config: dict, save_dir: Path) -> None:
    """记录实验参数到文本文件。"""
    details_path = save_dir / "experiment_details.txt"
    with open(details_path, 'w') as f:
        f.write(f"Experiment Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 50 + "\n")
        f.write("EXPERIMENT PARAMETERS:\n")
        f.write("=" * 50 + "\n")
        f.write(json.dumps(config, indent=2, default=str))
        f.write("\n" + "=" * 50 + "\n")


def save_config_snapshot(config: dict, save_dir: Path) -> None:
    """保存配置快照（YAML 格式），用于实验复现。"""
    import yaml
    snapshot_path = save_dir / "config_snapshot.yaml"
    with open(snapshot_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)


def get_device(device_str: str = "auto") -> torch.device:
    """自动检测并返回可用设备。"""
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)
```

### 3.8 抽象层级依赖关系

```
┌──────────────────────────────────────────────────────────────┐
│  Layer 6: Entry Point (train.py)                             │
│  ├─ 组装 Config + Data + Model + Trainer + Evaluator         │
│  └─ 依赖: Config, Data, Model, Training, Evaluation          │
├──────────────────────────────────────────────────────────────┤
│  Layer 5: Evaluation (metrics, baselines)                    │
│  ├─ 计算 MSE, OrthErr, RelErr                               │
│  ├─ 调用 SVD/HOSVD/CP-ALS 基准                               │
│  └─ 依赖: torch, tensorly                                    │
├──────────────────────────────────────────────────────────────┤
│  Layer 4: Visualization (plot_2d, plot_3d)                   │
│  ├─ 接受预计算张量，绘制对比图/热力图/损失曲线/3D 体         │
│  └─ 依赖: matplotlib, numpy (可选: ipyvolume)                │
├──────────────────────────────────────────────────────────────┤
│  Layer 3: Training (Trainer, callbacks, losses)              │
│  ├─ 统一 K-loop / Direct 训练                                │
│  ├─ 回调机制 (CSV, checkpoint, experiment log)               │
│  └─ 依赖: Model (BaseDecompositionModel), Utils              │
├──────────────────────────────────────────────────────────────┤
│  Layer 2: Model (BaseDecompositionModel + 具体模型)          │
│  ├─ 抽象基类定义统一接口 (forward, compute_loss)             │
│  ├─ 2D: CNNFC, NeuralSVD_MLP                                 │
│  ├─ 3D: CP_DIP, VM3D, SliceNetCP                             │
│  └─ 依赖: torch (nn.Module), losses (共享)                   │
├──────────────────────────────────────────────────────────────┤
│  Layer 1: Data (Dataset, DataLoader, transforms)             │
│  ├─ NPYDataset, TXTDataset, RAWDataset                       │
│  ├─ unfold_3d, normalize, reshape                            │
│  └─ 依赖: torch.utils.data, numpy                            │
├──────────────────────────────────────────────────────────────┤
│  Layer 0: Utility (seed, logging, io, device)                │
│  ├─ 无外部依赖，被所有上层模块依赖                           │
│  └─ set_seed, setup_logger, create_output_dir, get_device   │
└──────────────────────────────────────────────────────────────┘
```

**依赖规则**:
- 上层可以依赖下层，下层不能依赖上层
- 同层之间尽量减少依赖，通过接口通信
- `Utility Layer` 被所有层依赖，但自身不依赖任何项目内模块
- `Visualization Layer` 只接受预计算张量，不依赖 `Model Layer`
- `Evaluation Layer` 只依赖 `torch` 和 `tensorly`，不依赖 `Model Layer`

---

## 4. 重构后目录

### 4.1 完整目录树

```
DNN4TensorDecomposition/                      # 项目根目录
│
├── configs/                                  # Hydra 配置目录
│   ├── _base_/                               # 基础配置片段（被组合配置引用）
│   │   ├── experiment.yaml                   # 实验基础配置（种子、输出目录）
│   │   ├── data/
│   │   │   ├── 2d_image.yaml                 # 2D 图像数据配置
│   │   │   ├── skull.yaml                    # skull 3D 数据配置
│   │   │   ├── mnist3d.yaml                  # 3D MNIST 数据配置
│   │   │   └── c60.yaml                      # C60 分子数据配置
│   │   ├── training/
│   │   │   ├── kloop.yaml                    # K-loop 训练策略
│   │   │   └── direct.yaml                   # Direct 训练策略
│   │   └── model/
│   │       ├── cnnfc.yaml                    # CNNFC 模型默认参数
│   │       ├── neuralsvd_mlp.yaml            # MLP 模型默认参数
│   │       ├── cp_dip.yaml                   # CP-DIP 模型默认参数
│   │       ├── vm3d.yaml                     # VM3D 模型默认参数
│   │       └── slicenet.yaml                 # SliceNet 模型默认参数
│   │
│   ├── 2d_cnnfc.yaml                         # 2D CNNFC 实验组合配置
│   ├── 2d_mlp.yaml                           # 2D MLP 实验组合配置
│   ├── 3d_cp_dip.yaml                        # 3D CP-DIP 实验组合配置
│   ├── 3d_vm3d.yaml                          # 3D VM3D 实验组合配置
│   ├── 3d_slicenet.yaml                      # 3D SliceNet 实验组合配置
│   └── 3d_unfold.yaml                        # 3D 展开分解实验配置
│
├── src/                                      # 源代码根目录
│   ├── __init__.py                           # 包初始化
│   │
│   ├── models/                               # 模型层 (Model Layer)
│   │   ├── __init__.py                       # 导出 BaseDecompositionModel 和具体模型
│   │   ├── base.py                           # 抽象基类 BaseDecompositionModel
│   │   ├── losses.py                         # 共享损失函数 (DecompositionLoss, orthogonality_loss)
│   │   ├── registry.py                       # 模型注册表 MODEL_REGISTRY
│   │   ├── _2d/                              # 2D 矩阵分解模型
│   │   │   ├── __init__.py
│   │   │   ├── cnnfc.py                      # CNNFC 模型 (原 CNNFC.py 重构)
│   │   │   ├── neuralsvd_mlp.py              # NeuralSVD_MLP (原 MLP.py 重构)
│   │   │   └── fourier_features.py           # FourierFeatures1D (提取为独立模块)
│   │   └── _3d/                              # 3D 张量分解模型
│   │       ├── __init__.py
│   │       ├── cp_dip.py                     # CP_DIP 模型 (原 deep_tensor_3d.py 重构)
│   │       ├── dip_1d.py                     # DIP_1D 编码-解码器子模块
│   │       ├── vm3d.py                       # VM3D 模型 (原 vm_3d.py 重构)
│   │       ├── vm2d.py                       # VM2D 子模块
│   │       └── slicenet.py                   # SliceNet CP (原 SliceNet.py 重构)
│   │
│   ├── data/                                 # 数据层 (Data Layer)
│   │   ├── __init__.py                       # 导出 create_dataset, BaseTensorDataset
│   │   ├── base.py                           # BaseTensorDataset 抽象基类
│   │   ├── loaders.py                        # NPYDataset, TXTDataset, RAWDataset
│   │   ├── factory.py                        # create_dataset() 数据集工厂
│   │   └── transforms.py                     # unfold_3d, normalize 等数据变换
│   │
│   ├── training/                             # 训练层 (Training Layer)
│   │   ├── __init__.py                       # 导出 Trainer, TrainingCallback
│   │   ├── trainer.py                        # 统一 Trainer (K-loop + Direct)
│   │   └── callbacks.py                      # 回调实现 (CSV, checkpoint, experiment log)
│   │
│   ├── evaluation/                           # 评估层 (Evaluation Layer)
│   │   ├── __init__.py                       # 导出 Evaluator, metrics, baselines
│   │   ├── metrics.py                        # MSE, RelErr, OrthErr, peak_memory
│   │   ├── baselines.py                      # SVD, HOSVD, CP-ALS 基准实现
│   │   └── evaluator.py                      # Evaluator 评估器类
│   │
│   ├── visualization/                        # 可视化层 (Visualization Layer)
│   │   ├── __init__.py                       # 导出可视化函数
│   │   ├── plot_2d.py                        # 2D 对比图、正交性热力图
│   │   ├── plot_3d.py                        # 3D 体渲染、损失曲线
│   │   └── interactive.py                    # ipyvolume 交互式可视化 (可选，仅 Jupyter)
│   │
│   └── utils/                                # 工具层 (Utility Layer)
│       ├── __init__.py                       # 导出所有工具函数
│       ├── seed.py                           # set_seed() 随机种子管理
│       ├── logging.py                        # setup_logger() 日志配置
│       ├── io.py                             # create_output_dir, save_loss_to_csv, log_experiment_details
│       └── device.py                         # get_device() 设备管理
│
├── scripts/                                  # 入口脚本
│   ├── train.py                              # 统一训练入口 (支持 2D/3D/3D-unfold)
│   ├── evaluate.py                           # 评估入口 (计算指标+基准对比)
│   └── visualize.py                          # 可视化入口 (基于已保存的结果)
│
├── tests/                                    # 集成测试目录
│   ├── __init__.py
│   ├── conftest.py                           # pytest 共享 fixture
│   ├── test_data.py                          # 数据层冒烟测试
│   ├── test_models.py                        # 模型前向传播测试
│   ├── test_training.py                      # 训练流程测试
│   └── test_end_to_end.py                    # 端到端集成测试
│
├── notebooks/                                # Jupyter Notebook (保留用于演示)
│   ├── 2d_demo.ipynb                         # 2D 分解演示
│   └── 3d_demo.ipynb                         # 3D 分解演示
│
├── data/                                     # 数据目录 (gitignore)
│   └── .gitkeep
│
├── outputs/                                  # 输出目录 (gitignore)
│   └── .gitkeep
│
├── requirements.txt                          # Python 依赖
├── setup.py                                  # 包安装配置
├── pyproject.toml                            # 现代 Python 项目配置
├── .gitignore
└── README.md                                 # 项目文档
```

### 4.2 关键模块依赖关系

```
train.py (入口)
  ├── configs/*.yaml (通过 Hydra 注入)
  ├── src.models.factory → create_model(cfg.model, data_info)
  │     └── src.models.base (BaseDecompositionModel)
  │     └── src.models._2d/* / src.models._3d/*
  ├── src.data.factory → create_dataset(cfg.data)
  │     └── src.data.base (BaseTensorDataset)
  │     └── src.data.loaders (NPY/TXT/RAW Dataset)
  ├── src.training.trainer → Trainer(...)
  │     └── src.models.losses (DecompositionLoss)
  │     └── src.training.callbacks (CSV/Log/Checkpoint)
  ├── src.evaluation.evaluator → Evaluator(...)
  │     └── src.evaluation.metrics (mse, ortherr, relerr)
  │     └── src.evaluation.baselines (svd, hosvd, cp_als)
  ├── src.visualization.plot_2d / plot_3d
  └── src.utils (seed, logging, io, device)
```

### 4.3 配置文件示例

#### 4.3.1 2D CNNFC 实验配置

```yaml
# configs/2d_cnnfc.yaml
# @package _global_

defaults:
  - _base_/experiment
  - _base_/data/2d_image
  - _base_/training/kloop
  - _base_/model/cnnfc
  - _self_

experiment:
  name: "2d_matrix_decomposition"
  seed: 42

data:
  name: "4"                      # 数据集标识（对应 4.npy）
  path: "./data"                 # 数据根目录（相对路径）

model:
  name: "CNNFC"
  rank: 64
  base_channels: 1
  ortho_temperature: 1.0
  ortho_weight: 0.1

training:
  epochs: 100
  lr: 0.001
  use_k_loop: true
  log_interval: 100

evaluation:
  baselines: ["svd"]
  metrics: ["mse", "relerr", "ortherr"]

visualization:
  save_reconstruction: true
  save_orthogonality: true
  save_loss_curves: true
```

#### 4.3.2 3D CP-DIP 实验配置

```yaml
# configs/3d_cp_dip.yaml
# @package _global_

defaults:
  - _base_/experiment
  - _base_/data/skull
  - _base_/training/direct
  - _base_/model/cp_dip
  - _self_

experiment:
  name: "3d_tensor_decomposition"
  seed: 42

data:
  name: "skull"
  path: "./data"

model:
  name: "CP_DIP"
  rank: 8
  base_channels: 60
  ortho_temperature: 1.0
  ortho_weight: 0.0

training:
  epochs: 10
  lr: 0.001
  use_k_loop: false
  log_interval: 10

evaluation:
  baselines: ["hosvd", "cp_als"]
  metrics: ["mse", "ortherr"]

visualization:
  save_3d_volume: true
  save_orthogonality: true
```

#### 4.3.3 3D 展开分解实验配置

```yaml
# configs/3d_unfold.yaml
# @package _global_

defaults:
  - _base_/experiment
  - _base_/data/skull
  - _base_/training/kloop
  - _base_/model/neuralsvd_mlp
  - _self_

experiment:
  name: "3d_unfold_hosvd"
  seed: 42

data:
  name: "skull"
  path: "./data"
  unfold_axes: ["H", "W", "D"]       # 三个展开方向

model:
  name: "NeuralSVD_MLP"
  rank: 8
  hidden: 128
  depth: 3
  use_fourier: true
  ff_num_scales: 4
  ff_num_freq_per_scale: 256
  ff_base_sigma: 10.0
  ff_gamma: 0.5
  use_sequential_nesting: true

training:
  epochs: 4000                        # 每个轴向
  lr: 0.001
  use_k_loop: true
  log_interval: 10

evaluation:
  projection:
    rcond: 1.0e-4                    # 伪逆正则化参数
  baselines: ["hosvd"]
```

### 4.4 入口脚本设计

#### 4.4.1 统一训练入口 `scripts/train.py`

```python
#!/usr/bin/env python3
"""统一训练入口，支持 2D/3D/3D-unfold 所有实验类型。"""

import hydra
from omegaconf import DictConfig, OmegaConf
import torch

from src.data.factory import create_dataset
from src.models.factory import create_model, MODEL_REGISTRY
from src.models.losses import DecompositionLoss
from src.training.trainer import Trainer
from src.training.callbacks import LossCSVCallback, ExperimentLogCallback
from src.evaluation.evaluator import Evaluator
from src.utils.seed import set_seed
from src.utils.io import create_output_dir, save_config_snapshot, get_device


@hydra.main(config_path="../configs", config_name="2d_cnnfc", version_base=None)
def main(cfg: DictConfig) -> None:
    # ── 1. 设置随机种子 ──────────────────────────────────────────
    set_seed(cfg.experiment.seed)

    # ── 2. 创建输出目录 ──────────────────────────────────────────
    output_dir = create_output_dir(
        experiment_name=cfg.experiment.name,
        model_name=cfg.model.name,
        data_name=cfg.data.name,
        rank=cfg.model.rank,
        base_dir=cfg.experiment.output_dir,
    )
    save_config_snapshot(OmegaConf.to_container(cfg, resolve=True), output_dir)

    # ── 3. 加载数据 ──────────────────────────────────────────────
    dataset = create_dataset(cfg.data)
    data, metadata = dataset[0]
    data = data.to(get_device(cfg.experiment.device))
    print(f"[Data] Loaded '{cfg.data.name}', shape={data.shape}")

    # ── 4. 创建模型 ──────────────────────────────────────────────
    model = create_model(cfg.model, {"shape": data.shape, "ndim": data.ndim})
    model = model.to(get_device(cfg.experiment.device))
    print(f"[Model] {model.model_name}, rank={model.rank}")
    print(model.info)

    # ── 5. 创建优化器和损失 ──────────────────────────────────────
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.training.lr)
    loss_fn = DecompositionLoss(
        ortho_weight=cfg.model.get("ortho_weight", 0.0),
        ortho_temperature=cfg.model.get("ortho_temperature", 1.0),
    )

    # ── 6. 创建训练器并训练 ──────────────────────────────────────
    callbacks = [
        LossCSVCallback(output_dir),
        ExperimentLogCallback(
            OmegaConf.to_container(cfg, resolve=True), output_dir
        ),
    ]

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        device=get_device(cfg.experiment.device),
        use_k_loop=cfg.training.use_k_loop,
        log_interval=cfg.training.log_interval,
        callbacks=callbacks,
    )

    print(f"[Training] Starting {'K-loop' if cfg.training.use_k_loop else 'Direct'} "
          f"training for {cfg.training.epochs} epochs...")
    results = trainer.fit(data, epochs=cfg.training.epochs)
    print(f"[Training] Completed in {results['elapsed_time']:.1f}s")

    # ── 7. 评估 ──────────────────────────────────────────────────
    if cfg.get("evaluation"):
        evaluator = Evaluator(
            baselines=cfg.evaluation.get("baselines", []),
            metrics=cfg.evaluation.get("metrics", ["mse"]),
        )
        eval_results = evaluator.run(data, model, rank=cfg.model.rank)
        print(f"[Eval] MSE: {eval_results['metrics']['mse']:.6f}")

    # ── 8. 可视化 ──────────────────────────────────────────────────
    if cfg.get("visualization"):
        # 从 output_dir 读取已保存的 loss CSV 绘制曲线
        # 从 model 输出获取重建结果绘制对比图
        pass

    print(f"[Done] Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
```

---

## 5. 系统预期行为

### 5.1 命令行接口

重构后，所有实验通过统一入口 `scripts/train.py` 运行，通过 Hydra 的 `--config-name` 参数切换配置：

#### 5.1.1 基本用法

```bash
# 2D CNNFC 实验（使用 configs/2d_cnnfc.yaml）
python scripts/train.py --config-name=2d_cnnfc

# 2D MLP 实验
python scripts/train.py --config-name=2d_mlp

# 3D CP-DIP 实验
python scripts/train.py --config-name=3d_cp_dip

# 3D VM3D 实验
python scripts/train.py --config-name=3d_vm3d

# 3D SliceNet 实验
python scripts/train.py --config-name=3d_slicenet

# 3D 展开分解实验
python scripts/train.py --config-name=3d_unfold
```

#### 5.1.2 命令行覆盖参数

```bash
# 覆盖数据名称和 rank
python scripts/train.py --config-name=2d_cnnfc \
    data.name=5 \
    model.rank=128

# 覆盖训练参数
python scripts/train.py --config-name=3d_cp_dip \
    model.rank=16 \
    training.epochs=50 \
    training.lr=0.0005

# 覆盖正交约束参数
python scripts/train.py --config-name=2d_cnnfc \
    model.ortho_weight=0.1 \
    model.ortho_temperature=2.0

# 指定设备
python scripts/train.py --config-name=2d_cnnfc \
    experiment.device=cpu
```

#### 5.1.3 批量实验 (Multirun)

```bash
# 网格搜索：多个 rank 值
python scripts/train.py --config-name=2d_cnnfc \
    --multirun model.rank=4,8,16,32,64

# 网格搜索：多个模型
python scripts/train.py --multirun \
    --config-name=2d_cnnfc,2d_mlp

# 完整网格搜索：模型 x rank x 学习率
python scripts/train.py -m \
    --config-dir=configs \
    --config-name=2d_cnnfc \
    model.rank=4,8,16 \
    training.lr=0.001,0.0001
```

### 5.2 支持的实验类型

| 实验类型 | 配置名 | 模型 | 训练模式 | 基准对比 |
|---------|--------|------|---------|---------|
| **2D 矩阵分解** | `2d_cnnfc` | CNNFC | K-loop | SVD |
| **2D 矩阵分解** | `2d_mlp` | NeuralSVD_MLP | K-loop / Direct | SVD |
| **3D CP 分解** | `3d_cp_dip` | CP_DIP | Direct | HOSVD, CP-ALS |
| **3D VM 分解** | `3d_vm3d` | VM3D | K-loop | HOSVD, CP-ALS |
| **3D Slice CP** | `3d_slicenet` | SliceNetCP | Direct | HOSVD, CP-ALS |
| **3D 展开分解** | `3d_unfold` | NeuralSVD_MLP x3 | K-loop | HOSVD |

### 5.3 配置驱动工作流

重构后系统的核心范式是 **"配置即实验定义"**：

1. **定义实验**: 创建或修改 YAML 配置文件
2. **运行实验**: 一条命令启动
3. **参数覆盖**: 命令行临时覆盖任意参数
4. **结果保存**: 每个实验自动创建独立输出目录，包含配置快照

```yaml
# 示例：快速添加一个新的 3D 实验配置
# configs/3d_cp_dip_higher_rank.yaml

defaults:
  - 3d_cp_dip  # 继承基础配置
  - _self_

model:
  rank: 32                    # 更高的分解秩
  base_channels: 80           # 更大的模型容量

training:
  epochs: 50                  # 更多训练轮次
  lr: 0.0005                  # 更低的学习率
```

```bash
# 立即运行新实验，无需修改任何代码
python scripts/train.py --config-name=3d_cp_dip_higher_rank
```

### 5.4 实验可复现

重构后系统保证实验可复现的核心机制：

| 机制 | 实现 | 输出 |
|------|------|------|
| **随机种子** | `set_seed()` 在训练前设置 torch/numpy/random 种子 | 确定性训练结果 |
| **配置快照** | 实验启动时保存 `config_snapshot.yaml` | 完整配置记录 |
| **依赖记录** | `requirements.txt` 锁定所有包版本 | 环境可重建 |
| **输出隔离** | 每个实验独立目录 `{model}_{data}_r{rank}_{timestamp}` | 结果不混叠 |
| **实验日志** | `experiment_details.txt` 记录时间戳和参数 | 人工可读 |
| **Loss CSV** | `losses.csv` 记录每个 epoch 的损失值 | 可重新绘制 |

```
outputs/
└── tensor_decomposition/
    └── CNNFC_4_r64_0115-143052/         # 单次实验输出目录
        ├── config_snapshot.yaml         # 配置快照（复现实验必需）
        ├── experiment_details.txt       # 实验参数记录
        ├── losses.csv                   # 损失历史
        ├── model_checkpoint.pt          # 模型检查点（可选）
        ├── reconstruction.png           # 重建对比图
        ├── orthogonality.png            # 正交性热力图
        ├── loss_curves.png              # 损失曲线
        └── evaluation_results.json      # 评估指标（MSE, RelErr, OrthErr）
```

### 5.5 批量实验

重构后系统原生支持批量实验运行：

```bash
# 1. 单一参数扫描
python scripts/train.py -m --config-name=2d_cnnfc model.rank=4,8,16,32

# 2. 多参数网格搜索
python scripts/train.py -m \
    --config-name=2d_cnnfc \
    model.rank=4,8,16 \
    training.lr=0.001,0.0001,0.00001
# → 共 3 x 3 = 9 个实验自动运行

# 3. 多模型对比
python scripts/train.py -m \
    --config-name=2d_cnnfc,2d_mlp \
    model.rank=16,32,64
# → 共 2 x 3 = 6 个实验自动运行

# 4. 全量基准测试
python scripts/train.py -m \
    --config-name=3d_cp_dip,3d_vm3d,3d_slicenet \
    model.rank=4,8,16 \
    data.name=skull,mnist3d,c60
# → 共 3 x 3 x 3 = 27 个实验自动运行
```

Hydra 会自动为每个实验创建独立的输出子目录：

```
outputs/
└── tensor_decomposition/
    ├── CNNFC_4_r4_0115-143052/
    ├── CNNFC_4_r8_0115-143128/
    ├── CNNFC_4_r16_0115-143205/
    ├── CNNFC_4_r32_0115-143342/
    └── ...
```

### 5.6 最小化集成测试要求

以下测试用例作为系统的 **冒烟测试**（Smoke Tests），确保核心管线端到端可运行。不需要覆盖所有边界情况，但必须验证主要流程。

#### 5.6.1 测试矩阵

| 测试 ID | 描述 | 命令 | 通过标准 |
|---------|------|------|---------|
| `E2E-01` | 2D CNNFC 完整训练 | `python scripts/train.py --config-name=2d_cnnfc data.name=4 model.rank=4 training.epochs=2` | 训练完成，输出目录包含 losses.csv 和 config_snapshot.yaml |
| `E2E-02` | 2D MLP 完整训练 | `python scripts/train.py --config-name=2d_mlp data.name=4 model.rank=4 training.epochs=2` | 同 E2E-01 |
| `E2E-03` | 3D CP-DIP 完整训练 | `python scripts/train.py --config-name=3d_cp_dip data.name=skull model.rank=4 training.epochs=2` | 训练完成，输出目录包含 losses.csv 和 config_snapshot.yaml |
| `E2E-04` | 3D VM3D 完整训练 | `python scripts/train.py --config-name=3d_vm3d data.name=skull model.rank=4 training.epochs=2` | 同 E2E-03 |
| `E2E-05` | 3D SliceNet 完整训练 | `python scripts/train.py --config-name=3d_slicenet data.name=skull model.rank=4 training.epochs=2` | 同 E2E-03 |
| `E2E-06` | CPU 环境运行 | `python scripts/train.py --config-name=2d_cnnfc experiment.device=cpu model.rank=4 training.epochs=1` | 在 CPU 上正常运行完成 |
| `E2E-07` | 随机种子复现性 | 相同配置运行两次，比较 losses.csv 的 MSE 列 | 两次运行的 MSE 值完全相同（误差 < 1e-10） |
| `E2E-08` | 配置快照可复现 | 从 `config_snapshot.yaml` 重新运行实验 | 新实验的结果与原始实验相同 |
| `E2E-09` | 批量实验 (multirun) | `python scripts/train.py -m --config-name=2d_cnnfc model.rank=4,8 training.epochs=1` | 两个实验都完成，各自有独立输出目录 |
| `E2E-10` | 评估流程 | `python scripts/evaluate.py --config-name=2d_cnnfc` | 评估完成，输出 evaluation_results.json |

#### 5.6.2 测试文件组织

```python
# tests/test_end_to_end.py
import subprocess
import pytest
import json
from pathlib import Path

CONFIGS = ["2d_cnnfc", "2d_mlp", "3d_cp_dip", "3d_vm3d", "3d_slicenet"]

@pytest.mark.parametrize("config_name", CONFIGS)
def test_training_smoke(config_name, tmp_path):
    """E2E-01 到 E2E-05: 各模型训练冒烟测试。"""
    result = subprocess.run(
        ["python", "scripts/train.py",
         f"--config-name={config_name}",
         f"experiment.output_dir={tmp_path}",
         "model.rank=4",
         "training.epochs=1"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, f"Training failed: {result.stderr}"

    # 验证输出文件
    output_dirs = list(tmp_path.glob("*/*"))
    assert len(output_dirs) > 0, "No output directory created"
    latest_dir = max(output_dirs, key=lambda p: p.stat().st_mtime)
    assert (latest_dir / "config_snapshot.yaml").exists()

def test_reproducibility(tmp_path):
    """E2E-07: 随机种子复现性测试。"""
    # 运行两次相同配置
    for _ in range(2):
        subprocess.run(
            ["python", "scripts/train.py",
             "--config-name=2d_cnnfc",
             f"experiment.output_dir={tmp_path}",
             "model.rank=4",
             "training.epochs=2"],
            check=True,
            timeout=300,
        )

    # 比较两次的 losses.csv
    output_dirs = sorted(
        tmp_path.glob("*/*"),
        key=lambda p: p.stat().st_mtime,
    )[-2:]
    # ... 读取 CSV 比较 MSE 列

def test_cpu_mode(tmp_path):
    """E2E-06: CPU 环境运行测试。"""
    result = subprocess.run(
        ["python", "scripts/train.py",
         "--config-name=2d_cnnfc",
         f"experiment.output_dir={tmp_path}",
         "experiment.device=cpu",
         "model.rank=4",
         "training.epochs=1"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0
```

#### 5.6.3 运行测试

```bash
# 运行全部集成测试
pytest tests/ -v --timeout=300

# 运行端到端测试
pytest tests/test_end_to_end.py -v

# 运行特定测试
pytest tests/test_end_to_end.py::test_training_smoke -v
```

---

## 附录

### A. 模型接口统一矩阵

| 接口 | CNNFC | NeuralSVD_MLP | CP_DIP | VM3D | SliceNetCP |
|------|-------|---------------|--------|------|-----------|
| 继承 `BaseDecompositionModel` | ✅ | ✅ | ✅ | ✅ | ✅ |
| `forward(x) → DecompositionOutput` | ✅ | ✅ | ✅ | ✅ | ✅ |
| `compute_loss(target, output) → (recon, ortho, total)` | ✅ | ✅ | ✅ | ✅ | ✅ |
| 统一使用 `rank` 参数 | ✅ | ✅ | ✅ | ✅ | ✅ |
| 返回 `DecompositionOutput` | ✅ | ✅ | ✅ | ✅ | ✅ |

### B. 问题优先级映射表

| 优先级 | 问题编号 | 关联抽象层级 | 重构方案 |
|--------|---------|-------------|---------|
| **P0 (阻塞)** | ARC-01 (无基类) | 模型层 | 定义 `BaseDecompositionModel` |
| **P0 (阻塞)** | ORG-03 (train 重复) | 训练层 | 提取 `Trainer` 到 `src/training/` |
| **P0 (阻塞)** | EXT-02 (无配置) | 配置层 | 引入 Hydra + YAML |
| **P0 (阻塞)** | EXT-03 (硬编码路径) | 数据层 | 配置化路径 + `BaseTensorDataset` |
| **P1 (高)** | ORG-02 (工具重复) | 工具层 | 提取公共 `src/utils/` |
| **P1 (高)** | ARC-02/03/04 (接口不一致) | 模型层 | 标准化 `forward/compute_loss/output` |
| **P1 (高)** | RUS-02 (可视化耦合) | 可视化层 | 与推理解耦，接受预计算张量 |
| **P1 (高)** | STB-02 (无随机种子) | 工具层 | `set_seed()` |
| **P2 (中)** | ARC-05 (正交损失重复) | 模型层 | 通用 `orthogonality_loss(*factors)` |
| **P2 (中)** | ARC-06 (nesting 重复) | 训练层 | `Trainer` 内置 K-loop 逻辑 |
| **P2 (中)** | EXT-05/06 (无调度/早停) | 训练层 | `scheduler` + `early_stopping` |
| **P3 (低)** | ORG-06/07 (命名) | 全部 | 统一命名规范 |
| **P3 (低)** | RD-01 (无类型注解) | 全部 | 添加 `typing` hints |

---

> **文档维护**: 本设计文档为 v1.0 版本，随着重构推进将迭代更新。每次重大架构变更应同步更新本文档。

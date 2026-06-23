# DNN4TensorDecomposition v2.0 重构执行规格书

> **版本**: v2.0 (可执行规格)
> **基于**: design_v1.md review + 源码交叉核查
> **目标读者**: Claude Code / 自动化执行 Agent
> **设计原则**: 忠实保真、配置驱动、分层抽象、2D/3D统一、可复现、可扩展

---

## 目录

- [1. 概述与决策](#1-概述与决策)
- [2. 目录结构](#2-目录结构)
- [3. 配置层](#3-配置层)
- [4. 数据层](#4-数据层)
- [5. 模型层](#5-模型层)
- [6. 训练层](#6-训练层)
- [7. 评估层](#7-评估层)
- [8. 可视化层](#8-可视化层)
- [9. 工具层](#9-工具层)
- [10. 入口脚本](#10-入口脚本)
- [11. 测试计划](#11-测试计划)
- [12. 假设与约束](#12-假设与约束)

---

## 1. 概述与决策

### 1.1 重构目标

将 `DNN4TensorDecomposition` 从 Jupyter Notebook 原型（2D/3D 目录隔离、代码重复、参数硬编码、无可运行数据）重构为配置驱动的标准深度学习管线，**同时严格保证训练数学语义与原 notebook 一致**。

### 1.2 三项锁定决策

| 决策点 | 选定方案 | 含义 |
|--------|---------|------|
| **保真度** | 忠实保真 | 所有模型保留原始 loss 实现（含 Sequential Nesting + detach 嵌套逻辑），重构只做结构化/配置化/去重，数值结果对齐原 notebook |
| **数据策略** | 合成数据 + 文档 | 提供 `synthetic.py` 低秩矩阵/张量生成器让所有测试可跑通；真实数据格式与放置方式写入 README |
| **配置框架** | Hydra | YAML 组合配置、命令行覆盖、multirun 批量实验、自动输出目录管理 |

### 1.3 忠实保真原则（最高优先级）

**所有训练损失逻辑保留在模型内部**，不外置到 Trainer。原因是 K-loop Sequential Nesting 的核心算法——逐 rank 嵌套 MSE + 对前序分量 `.detach()`——是每个模型各自实现的。如果 Trainer 用统一的外部 loss 函数只做 `MSE + ortho_weight * ortho`，会改变 CNNFC / NeuralSVD_MLP 的训练行为，导致数值结果与原 notebook 不一致。

### 1.4 与 v1 的差异表（Review 修正）

以下是对 v1 设计文档中 6 处缺陷的修正，执行时以本文档为准：

| 编号 | v1 缺陷 | v2 修正 |
|------|---------|---------|
| C1 | Trainer 使用外部 `DecompositionLoss` 只做 `MSE + ortho_weight*ortho`，破坏了 Sequential Nesting | Trainer 调用 `model.compute_loss(data, output)` 委托回模型；`DecompositionLoss` 降级为共享工具函数 `orthogonality_loss(*factors, temperature)`，由模型内部调用 |
| C2 | `DecompositionOutput` + 基类 `reconstruct()` 不兼容 VM3D 的 3 组 vector/matrix 对 | `DecompositionOutput` 以 `factor_dict`（命名字典）为主，`factors` 列表为可选；基类不强制 `reconstruct()`，各模型自带重建逻辑 |
| C3 | v1 假设 `SliceNet.py` 中有 `SliceNet` 类，实际只有 `Fiber` 和 `CP` | 明确指出原 `CP` 类即 SliceNet 模型，重构命名为 `SliceNetCP` |
| C4 | 3D 形状写 `[B,D,H,W]`，模型实际按 `[B,I,J,K]` 取维 | 全程使用 `[B, I, J, K]`；skull 的两次 `rot90` 预处理作为 `load_skull_data` 固定行为保留 |
| C5 | 无可运行数据，E2E 测试引用不存在的 `data.name=4`/`skull` | 新增 `src/data/synthetic.py` 合成低秩数据；所有测试基于合成数据 |
| C6 | v1 的 `forward` 统一用 `rank` 但未说明 K-loop 调用形 | 统一关键字 `rank`，trainer 内 K-loop 调用 `model(data, rank=k)` |

---

## 2. 目录结构

```
DNN4TensorDecomposition/
│
├── configs/
│   ├── _base_/
│   │   ├── experiment.yaml
│   │   ├── data/
│   │   │   ├── synthetic_2d.yaml
│   │   │   ├── synthetic_3d.yaml
│   │   │   ├── 2d_image.yaml
│   │   │   ├── skull.yaml
│   │   │   ├── mnist3d.yaml
│   │   │   └── c60.yaml
│   │   ├── training/
│   │   │   ├── kloop.yaml
│   │   │   └── direct.yaml
│   │   └── model/
│   │       ├── cnnfc.yaml
│   │       ├── neuralsvd_mlp.yaml
│   │       ├── cp_dip.yaml
│   │       ├── vm3d.yaml
│   │       └── slicenet.yaml
│   ├── 2d_cnnfc.yaml
│   ├── 2d_mlp.yaml
│   ├── 3d_cp_dip.yaml
│   ├── 3d_vm3d.yaml
│   ├── 3d_slicenet.yaml
│   └── 3d_unfold.yaml
│
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   ├── losses.py
│   │   ├── registry.py
│   │   ├── _2d/
│   │   │   ├── __init__.py
│   │   │   ├── cnnfc.py
│   │   │   ├── neuralsvd_mlp.py
│   │   │   └── fourier_features.py
│   │   └── _3d/
│   │       ├── __init__.py
│   │       ├── cp_dip.py
│   │       ├── dip_1d.py
│   │       ├── vm3d.py
│   │       ├── vm2d.py
│   │       └── slicenet.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   ├── loaders.py
│   │   ├── factory.py
│   │   ├── synthetic.py
│   │   └── transforms.py
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py
│   │   └── callbacks.py
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py
│   │   ├── baselines.py
│   │   └── evaluator.py
│   ├── visualization/
│   │   ├── __init__.py
│   │   ├── plot_2d.py
│   │   ├── plot_3d.py
│   │   └── interactive.py
│   └── utils/
│       ├── __init__.py
│       ├── seed.py
│       ├── logging.py
│       ├── io.py
│       └── device.py
│
├── scripts/
│   ├── train.py
│   └── evaluate.py
│
├── tests/
│   ├── __init__.py
│   ├── conftest.py
│   ├── test_data.py
│   ├── test_models.py
│   ├── test_training.py
│   └── test_end_to_end.py
│
├── notebooks/
│   ├── 2d_demo.ipynb
│   └── 3d_demo.ipynb
│
├── data/
│   └── .gitkeep
├── outputs/
│   └── .gitkeep
├── requirements.txt
├── setup.py
├── pyproject.toml
├── .gitignore
└── README.md
```

**依赖规则**:
- 上层依赖下层，下层不依赖上层
- `src/utils/` 无项目内依赖，被所有层依赖
- `src/training/` 依赖 `src/models/`（通过 `BaseDecompositionModel` 接口）
- `src/evaluation/` 依赖 `torch` + `tensorly`，不依赖 `src/models/`
- `src/visualization/` 只接受预计算张量，不依赖 `src/models/`

---

## 3. 配置层

### 3.1 Dataclass Schema

定义在 `configs/schema.py`，用于 IDE 提示和结构化校验：

```python
# configs/schema.py
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any


@dataclass
class ExperimentConfig:
    name: str = "tensor_decomposition"
    seed: int = 42
    output_dir: str = "./outputs"
    device: str = "auto"  # "auto" | "cuda" | "cpu"


@dataclass
class DataConfig:
    name: str = "synthetic_2d"   # "synthetic_2d" | "synthetic_3d" | "skull" | ...
    path: str = "./data"         # 数据根目录
    format: str = "auto"         # "npy" | "txt" | "raw" | "synthetic" | "auto"
    normalize: bool = True
    # 仅合成数据
    synthetic_shape: Optional[List[int]] = None  # [H,W] 或 [I,J,K]
    synthetic_rank: Optional[int] = None         # 合成数据的真实低秩
    # 仅 skull unfold
    unfold_axis: Optional[str] = None            # None | "H" | "W" | "D"
    unfold_as_rows: bool = True


@dataclass
class ModelConfig:
    name: str = ""
    rank: int = 8
    base_channels: int = 32
    hidden_dim: int = 128
    depth: int = 3
    use_fourier: bool = False
    ff_num_scales: int = 4
    ff_num_freq_per_scale: int = 256
    ff_base_sigma: float = 10.0
    ff_gamma: float = 0.5
    use_sequential_nesting: bool = True
    ortho_temperature: float = 1.0
    ortho_weight: float = 0.0
    depthwise_first: bool = False
    # 仅 VM3D
    slice_batch: int = 32
    fiber_batch: int = 512


@dataclass
class TrainingConfig:
    epochs: int = 100
    optimizer: str = "Adam"
    lr: float = 1e-3
    use_k_loop: bool = True
    log_interval: int = 100
    clip_grad: Optional[float] = None


@dataclass
class EvaluationConfig:
    baselines: List[str] = field(default_factory=lambda: [])
    metrics: List[str] = field(default_factory=lambda: ["mse", "relerr", "ortherr"])


@dataclass
class VisualizationConfig:
    save_reconstruction: bool = True
    save_orthogonality: bool = True
    save_loss_curves: bool = True
    save_3d_volume: bool = False
    threshold: float = 0.0


@dataclass
class Config:
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
```

### 3.2 Hydra 配置组织

```
configs/
├── _base_/
│   ├── experiment.yaml
│   ├── data/
│   │   ├── synthetic_2d.yaml      # 合成 2D 低秩矩阵（测试默认）
│   │   ├── synthetic_3d.yaml      # 合成 3D 低秩张量（测试默认）
│   │   ├── 2d_image.yaml          # 真实 2D 灰度图（用户放置 .npy）
│   │   ├── skull.yaml             # 真实 skull 3D 体数据
│   │   ├── mnist3d.yaml           # 3D MNIST
│   │   └── c60.yaml               # C60 分子
│   ├── training/
│   │   ├── kloop.yaml             # K-loop Sequential Nesting
│   │   └── direct.yaml            # Direct 直接训练
│   └── model/
│       ├── cnnfc.yaml
│       ├── neuralsvd_mlp.yaml
│       ├── cp_dip.yaml
│       ├── vm3d.yaml
│       └── slicenet.yaml
├── 2d_cnnfc.yaml
├── 2d_mlp.yaml
├── 3d_cp_dip.yaml
├── 3d_vm3d.yaml
├── 3d_slicenet.yaml
└── 3d_unfold.yaml
```

### 3.3 基础配置示例

```yaml
# configs/_base_/experiment.yaml
defaults:
  - _self_

experiment:
  name: "tensor_decomposition"
  seed: 42
  output_dir: "./outputs"
  device: "auto"

evaluation:
  baselines: []
  metrics: ["mse", "relerr", "ortherr"]

visualization:
  save_reconstruction: true
  save_orthogonality: true
  save_loss_curves: true
  save_3d_volume: false
  threshold: 0.0
```

```yaml
# configs/_base_/data/synthetic_2d.yaml
data:
  name: "synthetic_2d"
  path: "./data"
  format: "synthetic"
  normalize: false
  synthetic_shape: [64, 64]
  synthetic_rank: 4
```

```yaml
# configs/_base_/data/synthetic_3d.yaml
data:
  name: "synthetic_3d"
  path: "./data"
  format: "synthetic"
  normalize: false
  synthetic_shape: [16, 16, 16]
  synthetic_rank: 4
```

```yaml
# configs/_base_/training/kloop.yaml
training:
  epochs: 100
  optimizer: "Adam"
  lr: 0.001
  use_k_loop: true
  log_interval: 100
  clip_grad: null
```

```yaml
# configs/_base_/training/direct.yaml
training:
  epochs: 10
  optimizer: "Adam"
  lr: 0.001
  use_k_loop: false
  log_interval: 100
  clip_grad: null
```

```yaml
# configs/_base_/model/cnnfc.yaml
model:
  name: "CNNFC"
  base_channels: 1
  ortho_temperature: 1.0
  ortho_weight: 0.1
  use_sequential_nesting: true
```

```yaml
# configs/_base_/model/neuralsvd_mlp.yaml
model:
  name: "NeuralSVD_MLP"
  hidden_dim: 128
  depth: 3
  use_fourier: true
  ff_num_scales: 4
  ff_num_freq_per_scale: 256
  ff_base_sigma: 10.0
  ff_gamma: 0.5
  use_sequential_nesting: true
```

```yaml
# configs/_base_/model/cp_dip.yaml
model:
  name: "CP_DIP"
  base_channels: 60
  ortho_temperature: 1.0
  ortho_weight: 0.0
  depthwise_first: false
```

```yaml
# configs/_base_/model/vm3d.yaml
model:
  name: "VM3D"
  base_channels: 25
  slice_batch: 32
  fiber_batch: 512
```

```yaml
# configs/_base_/model/slicenet.yaml
model:
  name: "SliceNetCP"
  base_channels: 32
```

### 3.4 实验组合配置示例

```yaml
# configs/2d_cnnfc.yaml
defaults:
  - _base_/experiment
  - _base_/data/synthetic_2d
  - _base_/training/kloop
  - _base_/model/cnnfc
  - _self_

experiment:
  name: "2d_matrix_decomposition"

model:
  rank: 8

evaluation:
  baselines: ["svd"]
```

```yaml
# configs/2d_mlp.yaml
defaults:
  - _base_/experiment
  - _base_/data/synthetic_2d
  - _base_/training/kloop
  - _base_/model/neuralsvd_mlp
  - _self_

experiment:
  name: "2d_matrix_decomposition"

model:
  rank: 8

evaluation:
  baselines: ["svd"]
```

```yaml
# configs/3d_cp_dip.yaml
defaults:
  - _base_/experiment
  - _base_/data/synthetic_3d
  - _base_/training/direct
  - _base_/model/cp_dip
  - _self_

experiment:
  name: "3d_tensor_decomposition"

model:
  rank: 4

evaluation:
  baselines: ["hosvd", "cp_als"]

visualization:
  save_3d_volume: true
```

```yaml
# configs/3d_vm3d.yaml
defaults:
  - _base_/experiment
  - _base_/data/synthetic_3d
  - _base_/training/kloop
  - _base_/model/vm3d
  - _self_

experiment:
  name: "3d_tensor_decomposition"

model:
  rank: 4

evaluation:
  baselines: ["hosvd", "cp_als"]
```

```yaml
# configs/3d_slicenet.yaml
defaults:
  - _base_/experiment
  - _base_/data/synthetic_3d
  - _base_/training/direct
  - _base_/model/slicenet
  - _self_

experiment:
  name: "3d_tensor_decomposition"

model:
  rank: 4

evaluation:
  baselines: ["hosvd", "cp_als"]
```

```yaml
# configs/3d_unfold.yaml
defaults:
  - _base_/experiment
  - _base_/data/skull
  - _base_/training/kloop
  - _base_/model/neuralsvd_mlp
  - _self_

experiment:
  name: "3d_unfold_hosvd"

data:
  name: "skull"
  path: "./data"
  unfold_axis: "H"

model:
  name: "NeuralSVD_MLP"
  rank: 4
  hidden_dim: 128
  depth: 3
  use_fourier: true
  use_sequential_nesting: true

training:
  epochs: 100

evaluation:
  baselines: ["hosvd"]
```

> **注意**: `3d_unfold.yaml` 默认引用 `skull` 数据。测试时通过命令行覆盖 `data.name=synthetic_3d` 并配合 `data.unfold_axis` 来跑通。详见测试计划。

---

## 4. 数据层

### 4.1 BaseTensorDataset

```python
# src/data/base.py
from abc import ABC, abstractmethod
from typing import Tuple, Dict
import torch
from torch.utils.data import Dataset


class BaseTensorDataset(ABC, Dataset):
    """张量分解数据集基类。

    所有子类必须实现 `_load()`，将数据写入 `self.data` (torch.Tensor) 和 `self.metadata` (dict)。

    数据形状约定:
        - 2D: [1, H, W]
        - 3D: [1, I, J, K]
    """

    def __init__(self, data_path: str = "", name: str = "", **kwargs):
        self.data_path = data_path
        self.name = name
        self.data: torch.Tensor = None
        self.metadata: Dict = {}
        self._load()

    @abstractmethod
    def _load(self) -> None:
        """加载数据到 self.data 和 self.metadata。"""
        ...

    def __len__(self) -> int:
        return 1

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict]:
        return self.data, self.metadata

    @property
    def shape(self) -> tuple:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return len(self.shape)
```

### 4.2 NPY / TXT / RAW Loaders

```python
# src/data/loaders.py
import ast
import numpy as np
import torch
from .base import BaseTensorDataset


class NPYDataset(BaseTensorDataset):
    """加载 .npy 格式的 NumPy 数组。

    2D 输入 [H, W] -> [1, H, W]
    3D 输入 [I, J, K] -> [1, I, J, K]
    """
    def _load(self) -> None:
        arr = np.load(self.data_path)
        t = torch.from_numpy(arr).float()
        if t.ndim == 2:
            t = t.unsqueeze(0)           # [1, H, W]
        elif t.ndim == 3:
            t = t.unsqueeze(0)           # [1, I, J, K]
        self.data = t
        self.metadata = {"source": self.data_path, "format": "npy",
                         "original_shape": tuple(arr.shape)}


class TXTDataset(BaseTensorDataset):
    """加载 .txt 格式的 Python 字面量（如 3D MNIST）。"""
    def _load(self) -> None:
        with open(self.data_path, "r") as f:
            content = f.read()
        arr = np.array(ast.literal_eval(content), dtype=np.float32)
        t = torch.from_numpy(arr).unsqueeze(0)   # [1, I, J, K]
        self.data = t
        self.metadata = {"source": self.data_path, "format": "txt"}


class RAWDataset(BaseTensorDataset):
    """加载 .raw 格式的二进制原始数据（如 hazelnut 512^3）。"""
    def __init__(self, data_path: str, name: str = "",
                 raw_shape: tuple = None, raw_dtype=np.uint8,
                 normalize: bool = True, **kwargs):
        self.raw_shape = raw_shape
        self.raw_dtype = raw_dtype
        self.normalize = normalize
        super().__init__(data_path, name)

    def _load(self) -> None:
        arr = np.fromfile(self.data_path, dtype=self.raw_dtype)
        arr = arr.reshape(self.raw_shape).astype(np.float32)
        if self.normalize:
            arr = arr / 255.0
        self.data = torch.from_numpy(arr).unsqueeze(0)
        self.metadata = {"source": self.data_path, "format": "raw",
                         "original_shape": self.raw_shape}
```

### 4.3 Synthetic Data Generator（新增）

```python
# src/data/synthetic.py
import torch
import numpy as np
from .base import BaseTensorDataset


def make_lowrank_matrix(H: int, W: int, rank: int,
                        seed: int = 42) -> torch.Tensor:
    """生成低秩 2D 矩阵 [H, W]。

    X = U @ V^T，其中 U ~ [H, rank], V ~ [W, rank]，标准正态分布。
    返回值已归一化到 [0, 1]。
    """
    gen = torch.Generator().manual_seed(seed)
    U = torch.randn(H, rank, generator=gen)
    V = torch.randn(W, rank, generator=gen)
    X = U @ V.T                         # [H, W]
    X = (X - X.min()) / (X.max() - X.min())   # 归一化到 [0,1]
    return X


def make_lowrank_tensor(I: int, J: int, K: int, rank: int,
                        seed: int = 42) -> torch.Tensor:
    """生成低秩 3D CP 张量 [I, J, K]。

    X = sum_r a_r outer b_r outer c_r，标准正态因子。
    返回值已归一化到 [0, 1]。
    """
    gen = torch.Generator().manual_seed(seed)
    A = torch.randn(I, rank, generator=gen)
    B = torch.randn(J, rank, generator=gen)
    C = torch.randn(K, rank, generator=gen)
    X = torch.einsum("ir,jr,kr->ijk", A, B, C)   # [I, J, K]
    X = (X - X.min()) / (X.max() - X.min())
    return X


class SyntheticMatrixDataset(BaseTensorDataset):
    """合成低秩矩阵数据集，用于测试和管线验证。

    data 形状: [1, H, W]
    metadata 包含 true_rank。
    """
    def __init__(self, data_path: str = "", name: str = "synthetic_2d",
                 synthetic_shape=(64, 64), synthetic_rank: int = 4,
                 seed: int = 42, **kwargs):
        self.synthetic_shape = tuple(synthetic_shape)
        self.synthetic_rank = synthetic_rank
        self.seed = seed
        super().__init__(name=name)

    def _load(self) -> None:
        H, W = self.synthetic_shape
        mat = make_lowrank_matrix(H, W, self.synthetic_rank, self.seed)
        self.data = mat.unsqueeze(0)    # [1, H, W]
        self.metadata = {"format": "synthetic", "true_rank": self.synthetic_rank,
                         "shape": (H, W)}


class SyntheticTensorDataset(BaseTensorDataset):
    """合成低秩 CP 张量数据集，用于测试和管线验证。

    data 形状: [1, I, J, K]
    metadata 包含 true_rank。
    """
    def __init__(self, data_path: str = "", name: str = "synthetic_3d",
                 synthetic_shape=(16, 16, 16), synthetic_rank: int = 4,
                 seed: int = 42, **kwargs):
        self.synthetic_shape = tuple(synthetic_shape)
        self.synthetic_rank = synthetic_rank
        self.seed = seed
        super().__init__(name=name)

    def _load(self) -> None:
        I, J, K = self.synthetic_shape
        vol = make_lowrank_tensor(I, J, K, self.synthetic_rank, self.seed)
        self.data = vol.unsqueeze(0)    # [1, I, J, K]
        self.metadata = {"format": "synthetic", "true_rank": self.synthetic_rank,
                         "shape": (I, J, K)}
```

### 4.4 Skull Loader（含 rot90 预处理）

```python
# src/data/loaders.py（续）

class SkullDataset(BaseTensorDataset):
    """skull 3D 体数据加载器，保留原始 rot90 预处理。

    原始文件经两次 rot90:
      rot90(dims=(2,3), k=1) -> rot90(dims=(1,2), k=1)
    最终 input_size = (H, W, D)。

    若 unfold_axis 指定，则做 mode-n unfolding 为 2D 矩阵。
    """
    def __init__(self, data_path: str, name: str = "skull",
                 unfold_axis: str = None, as_rows: bool = True,
                 normalize: bool = True, **kwargs):
        self.unfold_axis = unfold_axis
        self.as_rows = as_rows
        self.normalize = normalize
        super().__init__(data_path, name)

    def _load(self) -> None:
        arr = np.load(self.data_path)
        t = torch.from_numpy(arr).float().unsqueeze(0)     # [1, D0, D1, D2]
        if self.normalize:
            t = t / 255.0

        # 原始预处理：两次 rot90
        t = torch.rot90(t, k=1, dims=(2, 3))
        t = torch.rot90(t, k=1, dims=(1, 2))

        B, H, W, D = t.shape

        if self.unfold_axis is None:
            self.data = t                                  # [1, H, W, D]
            self.metadata = {"format": "npy", "shape": (H, W, D), "name": "skull"}
            return

        # mode-n unfolding
        if self.unfold_axis == "W":
            M = t.permute(0, 3, 1, 2).contiguous().view(B, W, D * H)
            rows, cols = (W, D * H) if self.as_rows else (D * H, W)
        elif self.unfold_axis == "H":
            M = t.permute(0, 2, 1, 3).contiguous().view(B, H, D * W)
            rows, cols = (H, D * W) if self.as_rows else (D * W, H)
        elif self.unfold_axis == "D":
            M = t.contiguous().view(B, D, H * W)
            rows, cols = (D, H * W) if self.as_rows else (H * W, D)
        else:
            raise ValueError(f"unfold_axis must be None/'H'/'W'/'D', got '{self.unfold_axis}'")

        if not self.as_rows:
            M = M.transpose(1, 2)

        self.data = M
        self.metadata = {"format": "npy", "shape": (rows, cols),
                         "name": f"skull_unfold_{self.unfold_axis}"}
```

### 4.5 Factory

```python
# src/data/factory.py
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from configs.schema import DataConfig

from .base import BaseTensorDataset
from .loaders import NPYDataset, TXTDataset, RAWDataset, SkullDataset
from .synthetic import SyntheticMatrixDataset, SyntheticTensorDataset


def create_dataset(cfg: "DataConfig") -> BaseTensorDataset:
    """根据配置创建数据集实例。

    支持的数据类型:
        - synthetic_2d / synthetic_3d: 合成低秩数据（测试默认）
        - skull: 含 rot90 预处理和可选 unfold
        - .npy / .txt / .raw: 按 path + name 自动解析
    """
    if cfg.name in ("synthetic_2d", "synthetic"):
        return SyntheticMatrixDataset(
            synthetic_shape=cfg.synthetic_shape or [64, 64],
            synthetic_rank=cfg.synthetic_rank or 4,
            name=cfg.name,
        )
    if cfg.name == "synthetic_3d":
        return SyntheticTensorDataset(
            synthetic_shape=cfg.synthetic_shape or [16, 16, 16],
            synthetic_rank=cfg.synthetic_rank or 4,
            name=cfg.name,
        )
    if cfg.name == "skull":
        return SkullDataset(
            data_path=str(Path(cfg.path) / "skull.npy"),
            unfold_axis=cfg.unfold_axis,
            as_rows=cfg.unfold_as_rows,
            normalize=cfg.normalize,
        )

    # 通用文件加载：按 name 解析文件名
    data_path = str(Path(cfg.path) / f"{cfg.name}.npy")
    fmt = cfg.format
    if fmt == "auto":
        if data_path.endswith(".txt"):
            fmt = "txt"
        elif data_path.endswith(".raw"):
            fmt = "raw"
        else:
            fmt = "npy"

    if fmt == "npy":
        return NPYDataset(data_path=data_path, name=cfg.name)
    elif fmt == "txt":
        return TXTDataset(data_path=data_path, name=cfg.name)
    elif fmt == "raw":
        return RAWDataset(data_path=data_path, name=cfg.name,
                          raw_shape=cfg.synthetic_shape,
                          normalize=cfg.normalize)
    else:
        raise ValueError(f"Unknown data format: {fmt}")
```

### 4.6 Transforms

```python
# src/data/transforms.py
import torch


def unfold_3d(tensor: torch.Tensor, axis: str) -> torch.Tensor:
    """3D 张量的 mode-n unfolding。

    Args:
        tensor: [B, I, J, K] 3D 张量
        axis: "I" | "J" | "K"，展开轴（该轴成为行）

    Returns:
        [B, axis_len, rest] 2D 矩阵
    """
    B, I, J, K = tensor.shape
    if axis == "I":
        return tensor.contiguous().view(B, I, J * K)
    elif axis == "J":
        return tensor.permute(0, 2, 1, 3).contiguous().view(B, J, I * K)
    elif axis == "K":
        return tensor.permute(0, 3, 1, 2).contiguous().view(B, K, I * J)
    else:
        raise ValueError(f"axis must be 'I'/'J'/'K', got '{axis}'")
```

---

## 5. 模型层

### 5.1 DecompositionOutput（修正 C2）

```python
# src/models/base.py（第 1 部分）
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import torch


@dataclass
class DecompositionOutput:
    """标准化的分解输出容器。

    factor_dict 是主存储，包含命名的因子张量：
        - 2D SVD: {"U": [B,H,R], "V": [B,W,R]}
        - 3D CP:  {"U": [B,I,R], "V": [B,J,R], "W": [B,K,R]}
        - 3D VM:  {"V_H": [B,H,R], "M_H": [B,W,D,R], "V_W":..., ...}

    factors 是可选的便捷列表，仅 CP/SVD 类模型填充。
    """
    reconstruction: torch.Tensor
    factor_dict: Dict[str, torch.Tensor] = field(default_factory=dict)
    factors: List[torch.Tensor] = field(default_factory=list)

    def to_dict(self) -> Dict[str, torch.Tensor]:
        """转为扁平字典，兼容旧可视化代码。"""
        result = {"X_rec": self.reconstruction}
        result.update(self.factor_dict)
        return result
```

### 5.2 BaseDecompositionModel（修正 C1）

```python
# src/models/base.py（第 2 部分）
from abc import ABC, abstractmethod
import torch.nn as nn


class BaseDecompositionModel(nn.Module, ABC):
    """张量分解模型的抽象基类。

    统一使用 `rank` 作为分解秩参数。

    关键修正: compute_loss 委托回各模型自身的 loss 实现，
    Trainer 不外置损失。这保证了 Sequential Nesting 的 .detach()
    嵌套逻辑得以保留（忠实保真）。
    """

    def __init__(self, rank: int, **kwargs):
        super().__init__()
        self.rank = rank
        self.model_name = self.__class__.__name__

    @abstractmethod
    def forward(self, x: torch.Tensor, rank: Optional[int] = None,
                **kwargs) -> DecompositionOutput:
        """前向传播，返回 DecompositionOutput。

        Args:
            x: 输入张量
                - 2D: [B, H, W]
                - 3D: [B, I, J, K]
            rank: 可选，K-loop 模式下指定当前激活的 rank 数量

        Returns:
            DecompositionOutput
        """
        ...

    @abstractmethod
    def compute_loss(
        self,
        target: torch.Tensor,
        output: DecompositionOutput,
        **kwargs,
    ) -> tuple:
        """计算损失函数。委托回模型自身的 loss 实现。

        各模型保留原始 loss 逻辑（含 Sequential Nesting + detach）。

        Returns:
            (reconstruction_loss, orthogonality_loss, total_loss)
        """
        ...

    @property
    def info(self) -> str:
        total_params = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return (f"Model: {self.model_name}\n"
                f"  Rank: {self.rank}\n"
                f"  Total params: {total_params:,}\n"
                f"  Trainable params: {trainable:,}")
```

### 5.3 共享正交损失（修正 C1）

```python
# src/models/losses.py
import torch
import torch.nn as nn
import torch.nn.functional as F


def orthogonality_loss(*factors: torch.Tensor,
                       temperature: float = 1.0) -> torch.Tensor:
    """计算多个因子矩阵的正交性损失（通用版本）。

    支持任意数量的因子矩阵：2 个（2D SVD）或 3 个（3D CP）。
    使用交叉熵软正交：将 Gram 矩阵对角线视为正类。

    Args:
        *factors: 因子矩阵列表，每个形状 [B, N, R]
        temperature: 温度参数。temperature=0 时损失恒为 0（禁用正交约束）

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
```

> **说明**: `DecompositionLoss` 类不再存在。各模型在自身的 `compute_loss` 中直接调用 `orthogonality_loss()`，或保留自身实现（如 CNNFC 的 Sequential Nesting 版本）。

### 5.4 2D 模型迁移

| 原文件 | 原类名 | 新文件 | 新类名 | forward 签名 | loss 语义 |
|--------|--------|--------|--------|-------------|-----------|
| `2D/decompositions/CNNFC.py` | `CNNFC` | `src/models/_2d/cnnfc.py` | `CNNFC` | `forward(x, rank=None)` | Sequential Nesting（含 detach）或标准 MSE |
| `2D/decompositions/MLP.py` | `NeuralSVD_MLP` | `src/models/_2d/neuralsvd_mlp.py` | `NeuralSVD_MLP` | `forward(x, rank=None)` | Sequential Nesting（含 detach）或标准 MSE |
| `MLP.py` 内嵌类 | `FourierFeatures1D` | `src/models/_2d/fourier_features.py` | `FourierFeatures1D` | `forward(x)` | N/A（特征模块） |

**CNNFC 迁移要点**:
- 构造参数 `k` -> `rank`
- `forward` 返回 `DecompositionOutput`（而非 dict），内部构造 `factor_dict={"U":..., "V":..., "uv_list":...}`
- `loss(x, output)` -> `compute_loss(target, output)`，保留 `_compute_sequential_nesting_loss` 逻辑原样
- CNN 结构保留 4 层卷积 + MaxPool，输入尺寸必须是 16 的倍数（在 README 中标注此约束）
- 正交损失调用共享 `orthogonality_loss(U, V, temperature=self.ortho_temperature)` 替代类内重复实现

**NeuralSVD_MLP 迁移要点**:
- 构造参数 `k` -> `rank`
- FourierFeatures1D 提取为独立模块文件
- `forward` 返回 `DecompositionOutput`
- `compute_loss` 保留 Sequential Nesting MSE 逻辑原样（含 detach 嵌套）

**CNNFC 骨架**:

```python
# src/models/_2d/cnnfc.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from ..base import BaseDecompositionModel, DecompositionOutput
from ..losses import orthogonality_loss


class CNNFC(BaseDecompositionModel):
    def __init__(self, rank: int, input_size: tuple,
                 base_channels: int = 1, ortho_temperature: float = 1.0,
                 ortho_weight: float = 0.0,
                 use_sequential_nesting: bool = True, **kwargs):
        super().__init__(rank=rank)
        self.H, self.W = input_size
        self.base_channels = base_channels
        self.ortho_temperature = ortho_temperature
        self.ortho_weight = ortho_weight
        self.use_sequential_nesting = use_sequential_nesting

        self.conv = nn.Sequential(
            nn.Conv2d(1, base_channels, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(base_channels, 2*base_channels, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(2*base_channels, 4*base_channels, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(4*base_channels, 8*base_channels, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
        )
        fc_input = 8 * base_channels * (self.H // 16) * (self.W // 16)
        self.fc_list = nn.ModuleList([nn.Linear(fc_input, self.H + self.W) for _ in range(rank)])

    def forward(self, x, rank=None, **kwargs) -> DecompositionOutput:
        B = x.size(0)
        r = rank if rank is not None else self.rank
        x_in = x.unsqueeze(1)
        feats = self.conv(x_in)
        uv_list = []
        for i in range(r):
            vec = self.fc_list[i](feats)
            uv_list.append((vec[:, :self.H], vec[:, self.H:self.H+self.W]))
        if r == 0:
            return DecompositionOutput(
                reconstruction=x.new_zeros(B, self.H, self.W),
                factor_dict={"U": x.new_zeros(B,self.H,0), "V": x.new_zeros(B,self.W,0)},
                factors=[],
            )
        U = torch.stack([p[0] for p in uv_list], dim=-1)
        V = torch.stack([p[1] for p in uv_list], dim=-1)
        X_rec = torch.matmul(U, V.transpose(-2, -1))
        return DecompositionOutput(
            reconstruction=X_rec,
            factor_dict={"U": U, "V": V, "uv_list": uv_list},
            factors=[U, V],
        )

    def compute_loss(self, target, output, **kwargs):
        if self.use_sequential_nesting:
            return self._sequential_nesting_loss(target, output.factor_dict["uv_list"])
        recon = output.reconstruction
        mse = F.mse_loss(recon, target)
        ortho = self.ortho_weight * orthogonality_loss(
            output.factor_dict["U"], output.factor_dict["V"],
            temperature=self.ortho_temperature)
        return mse, ortho, mse + ortho

    def _sequential_nesting_loss(self, x, uv_list):
        # 原样保留：逐 rank 嵌套 MSE + 对前序分量 detach
        B, H, W = x.shape
        k = len(uv_list)
        if k == 0:
            mse = F.mse_loss(torch.zeros_like(x), x)
            return mse, torch.zeros_like(mse), mse
        # monitor MSE (non-nested)
        U_full = torch.stack([u for u,_ in uv_list], dim=-1)
        V_full = torch.stack([v for _,v in uv_list], dim=-1)
        monitor_mse = F.mse_loss(U_full @ V_full.transpose(-2,-1), x)
        # nested MSE
        total_mse = x.new_tensor(0.0)
        total_ortho = x.new_tensor(0.0)
        for ell in range(1, k+1):
            U_cols, V_cols = [], []
            for j in range(ell):
                u_j, v_j = uv_list[j]
                if j < ell - 1:
                    U_cols.append(u_j.detach()); V_cols.append(v_j.detach())
                else:
                    U_cols.append(u_j); V_cols.append(v_j)
            U_ell = torch.stack(U_cols, dim=-1)
            V_ell = torch.stack(V_cols, dim=-1)
            X_ell = U_ell @ V_ell.transpose(-2,-1)
            total_mse += F.mse_loss(X_ell, x)
            total_ortho += orthogonality_loss(U_ell, V_ell, temperature=self.ortho_temperature)
        total = total_mse + self.ortho_weight * total_ortho
        return monitor_mse, total_ortho, total
```

### 5.5 3D 模型迁移

| 原文件 | 原类名 | 新文件 | 新类名 | forward 签名 | 训练模式 |
|--------|--------|--------|--------|-------------|---------|
| `3D/decompositions/deep_tensor_3d.py` | `DIP_1D` | `src/models/_3d/dip_1d.py` | `DIP_1D` | `forward(z)` | N/A（子模块） |
| `3D/decompositions/deep_tensor_3d.py` | `CP_DIP` | `src/models/_3d/cp_dip.py` | `CP_DIP` | `forward(X_true)` | Direct |
| `3D/decompositions/vm_3d.py` | `VM2D` | `src/models/_3d/vm2d.py` | `VM2D` | `forward(x, rank, slice_batch, fiber_batch)` | N/A（子模块） |
| `3D/decompositions/vm_3d.py` | `VM3D` | `src/models/_3d/vm3d.py` | `VM3D` | `forward(X, rank=None, slice_batch=32, fiber_batch=512)` | K-loop |
| `3D/decompositions/SliceNet.py` | `Fiber` | `src/models/_3d/slicenet.py` | `Fiber` | `forward(slices, slice_batch)` | N/A（子模块） |
| `3D/decompositions/SliceNet.py` | **`CP`** | `src/models/_3d/slicenet.py` | **`SliceNetCP`** | `forward(x, slice_batch=32)` | Direct |

**CP_DIP 迁移要点**:
- 构造参数 `k` -> `rank`，`input_size` 保留 `(I, J, K)`
- 噪声 buffer `zU_base/zV_base/zW_base` 形状 `[1, rank, L, 1]`（WR 输入，原样保留）
- `DIP_1D` 的 `in_channels=rank`（原样保留）
- `forward` 返回 `DecompositionOutput`（`factor_dict={"U":.., "V":.., "W":..}`）
- `compute_loss` 调用共享 `orthogonality_loss(U, V, W, temperature)`

**VM3D 迁移要点（修正 C2）**:
- 构造参数 `k` -> `rank`，`input_size` = `(H, W, D)`
- `forward` 保留三方向处理 + 大数据自适应 batch
- 返回 `DecompositionOutput`，`factor_dict` 含 `V_H/M_H/V_W/M_W/V_D/M_D`（不做 `factors` 列表）
- `compute_loss` 只做 `MSE(output['X_rec'], X)`，返回 `(mse, 0, mse)`
- `VM2D` 子模块原样迁移

**SliceNetCP 迁移要点（修正 C3）**:
- 原 `SliceNet.py` 中的 `CP` 类重命名为 `SliceNetCP`
- 原 `Fiber` 类保留名称不变
- README 中记录: 原仓库 `main.ipynb` 中 `from decompositions.SliceNet import SliceNet` 在原代码中即为 broken（文件中无 `SliceNet` 类，只有 `CP`）
- `forward` 返回 `DecompositionOutput`（`factor_dict={"U1":.., "U2":.., "U3":..}`）
- `compute_loss` 只做 `MSE(X_rec, X)`，返回 `(mse, mse, mse)`（原样保留）

### 5.6 Model Registry & Factory

```python
# src/models/registry.py
from ._2d.cnnfc import CNNFC
from ._2d.neuralsvd_mlp import NeuralSVD_MLP
from ._3d.cp_dip import CP_DIP
from ._3d.vm3d import VM3D
from ._3d.slicenet import SliceNetCP

MODEL_REGISTRY = {
    "CNNFC": CNNFC,
    "NeuralSVD_MLP": NeuralSVD_MLP,
    "CP_DIP": CP_DIP,
    "VM3D": VM3D,
    "SliceNetCP": SliceNetCP,
}


def create_model(cfg, data_info: dict) -> "BaseDecompositionModel":
    """根据配置和数据信息创建模型实例。

    data_info 包含:
        - shape: 数据形状 (不含 batch 维)，2D 为 (H,W)，3D 为 (I,J,K)
        - ndim: 2 或 3
    """
    name = cfg.name
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Available: {list(MODEL_REGISTRY.keys())}")

    cls = MODEL_REGISTRY[name]
    shape = data_info["shape"]
    ndim = data_info["ndim"]

    common_kwargs = {
        "rank": cfg.rank,
        "ortho_temperature": getattr(cfg, "ortho_temperature", 1.0),
        "ortho_weight": getattr(cfg, "ortho_weight", 0.0),
        "use_sequential_nesting": getattr(cfg, "use_sequential_nesting", True),
    }

    if name == "CNNFC":
        return cls(input_size=shape, base_channels=cfg.base_channels, **common_kwargs)
    elif name == "NeuralSVD_MLP":
        return cls(input_size=shape, hidden_dim=cfg.hidden_dim, depth=cfg.depth,
                   use_fourier=cfg.use_fourier, ff_num_scales=cfg.ff_num_scales,
                   ff_num_freq_per_scale=cfg.ff_num_freq_per_scale,
                   ff_base_sigma=cfg.ff_base_sigma, ff_gamma=cfg.ff_gamma,
                   use_sequential_nesting=cfg.use_sequential_nesting)
    elif name == "CP_DIP":
        return cls(input_size=shape, base_channels=cfg.base_channels,
                   ortho_temperature=cfg.ortho_temperature,
                   ortho_weight=cfg.ortho_weight,
                   depthwise_first=getattr(cfg, "depthwise_first", False))
    elif name == "VM3D":
        return cls(input_size=shape, base_channels=cfg.base_channels,
                   slice_batch=getattr(cfg, "slice_batch", 32),
                   fiber_batch=getattr(cfg, "fiber_batch", 512))
    elif name == "SliceNetCP":
        return cls(rank=cfg.rank, base_channels=cfg.base_channels)
    else:
        raise ValueError(f"Unhandled model: {name}")
```

---

## 6. 训练层

### 6.1 Trainer（修正 C1：委托模型计算损失）

```python
# src/training/trainer.py
import time
import torch
from typing import Dict, Any, Optional, List
from abc import ABC
from src.models.base import BaseDecompositionModel


class TrainingCallback(ABC):
    """训练回调基类。"""
    def on_k_start(self, k: int, **kwargs) -> None: pass
    def on_epoch_end(self, epoch: int, losses: dict, **kwargs) -> None: pass
    def on_training_end(self, history: dict, **kwargs) -> None: pass


class Trainer:
    """统一训练器，支持 K-loop Sequential Nesting 和 Direct 两种模式。

    关键设计: Trainer 委托 model.compute_loss() 计算损失，
    不外置损失函数。这保证了各模型保留自身训练语义（忠实保真）。
    """

    def __init__(
        self,
        model: BaseDecompositionModel,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        use_k_loop: bool = False,
        log_interval: int = 100,
        callbacks: Optional[List[TrainingCallback]] = None,
        clip_grad: Optional[float] = None,
    ):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.device = device
        self.use_k_loop = use_k_loop
        self.log_interval = log_interval
        self.clip_grad = clip_grad
        self.callbacks = callbacks or []
        self.history: Dict[str, Any] = {}

    def fit(self, data: torch.Tensor, epochs: int) -> Dict[str, Any]:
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

    def _train_k_loop(self, data: torch.Tensor, epochs: int) -> Dict:
        """K-Loop Sequential Nesting 训练。

        委托 model.compute_loss，逐 rank 激活。
        """
        k_losses = {k: {"mse": [], "ortho": [], "total": []}
                    for k in range(1, self.model.rank + 1)}

        for k in range(1, self.model.rank + 1):
            for cb in self.callbacks:
                cb.on_k_start(k)
            for epoch in range(epochs):
                self.optimizer.zero_grad()
                output = self.model(data, rank=k)
                # 委托模型计算损失（保留 Sequential Nesting + detach）
                recon, ortho, total = self.model.compute_loss(data, output)
                k_losses[k]["mse"].append(recon.item())
                k_losses[k]["ortho"].append(ortho.item())
                k_losses[k]["total"].append(total.item())
                total.backward()
                if self.clip_grad:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad)
                self.optimizer.step()
                if epoch % self.log_interval == 0:
                    print(f"  [rank={k}] Epoch {epoch}/{epochs}: MSE={recon.item():.6f}")
                for cb in self.callbacks:
                    cb.on_epoch_end(epoch, {"k": k, **k_losses[k]})

        return {"losses": k_losses, "mode": "k_loop"}

    def _train_direct(self, data: torch.Tensor, epochs: int) -> Dict:
        """Direct 直接训练。委托 model.compute_loss。"""
        losses = {"mse": [], "ortho": [], "total": []}
        for epoch in range(epochs):
            self.optimizer.zero_grad()
            output = self.model(data)
            recon, ortho, total = self.model.compute_loss(data, output)
            losses["mse"].append(recon.item())
            losses["ortho"].append(ortho.item())
            losses["total"].append(total.item())
            total.backward()
            if self.clip_grad:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad)
            self.optimizer.step()
            if epoch % self.log_interval == 0:
                print(f"  Epoch {epoch}/{epochs}: MSE={recon.item():.6f}")
            for cb in self.callbacks:
                cb.on_epoch_end(epoch, losses)
        return {"losses": losses, "mode": "direct"}
```

### 6.2 Callbacks

```python
# src/training/callbacks.py
from pathlib import Path
from .trainer import TrainingCallback
from src.utils.io import save_loss_to_csv, log_experiment_details
import json


class LossCSVCallback(TrainingCallback):
    def __init__(self, save_dir: Path):
        self.save_dir = Path(save_dir)

    def on_training_end(self, history: dict, **kwargs):
        mode = history.get("mode", "direct")
        save_loss_to_csv(history["losses"], self.save_dir / "losses.csv", mode=mode)


class ExperimentLogCallback(TrainingCallback):
    def __init__(self, config: dict, save_dir: Path):
        self.config = config
        self.save_dir = Path(save_dir)

    def on_training_end(self, history: dict, **kwargs):
        details = {**self.config, "elapsed_time": history.get("elapsed_time", 0),
                   "mode": history.get("mode", "unknown")}
        log_experiment_details(details, self.save_dir)
```

---

## 7. 评估层

### 7.1 Metrics

```python
# src/evaluation/metrics.py
import torch
import torch.nn.functional as F


def mse(pred: torch.Tensor, target: torch.Tensor) -> float:
    return F.mse_loss(pred, target).item()


def relative_error(pred: torch.Tensor, target: torch.Tensor,
                   baseline_mse: float) -> float:
    return F.mse_loss(pred, target).item() / (baseline_mse + 1e-12)


def orthogonality_error(factor: torch.Tensor) -> float:
    """正交误差 = ||F^T @ F - I||_fro / ||I||_fro。"""
    F_mat = factor[0] if factor.ndim == 3 else factor
    _, r = F_mat.shape
    F_n = F.normalize(F_mat, p=2, dim=0)
    gram = torch.matmul(F_n.t(), F_n)
    I = torch.eye(r, device=gram.device)
    return (torch.norm(gram - I, p="fro") / torch.norm(I, p="fro")).item()


def peak_memory_mb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1024 / 1024
    return 0.0
```

### 7.2 Baselines（沿用 notebook 实现）

```python
# src/evaluation/baselines.py
import torch
import torch.nn.functional as F
import tensorly as tl
from tensorly.decomposition import parafac, tucker


def svd_baseline(X: torch.Tensor, rank: int) -> torch.Tensor:
    """SVD 基准重建。X: [B, H, W]。"""
    results = []
    for b in range(X.shape[0]):
        U, S, Vh = torch.linalg.svd(X[b], full_matrices=False)
        X_rec = U[:, :rank] @ torch.diag(S[:rank]) @ Vh[:rank, :]
        results.append(X_rec)
    return torch.stack(results)


def hosvd_baseline(X: torch.Tensor, rank: int) -> torch.Tensor:
    """HOSVD (Tucker with truncated_svd)。X: [B, I, J, K]。"""
    tl.set_backend("pytorch")
    results = []
    for b in range(X.shape[0]):
        core, factors = tucker(X[b], rank=[rank, rank, rank],
                               init="svd", svd="truncated_svd")
        X_rec = tl.tucker_to_tensor((core, factors))
        results.append(X_rec)
    return torch.stack(results)


def cp_als_baseline(X: torch.Tensor, rank: int) -> torch.Tensor:
    """CP-ALS 基准重建。X: [B, I, J, K]。
    沿用 notebook 实现：标准化 + random init + 多次重启取最优。
    """
    tl.set_backend("pytorch")
    results = []
    for b in range(X.shape[0]):
        try:
            x = X[b]
            mean_val, std_val = x.mean(), x.std()
            if std_val > 0:
                x = (x - mean_val) / std_val
            weights, factors = parafac(x, rank=rank, n_iter_max=500,
                                       init="random", tol=1e-4, random_state=42)
            X_rec = tl.cp_to_tensor((weights, factors))
            if std_val > 0:
                X_rec = X_rec * std_val + mean_val
            results.append(X_rec)
        except Exception:
            results.append(torch.zeros_like(X[b]))
    return torch.stack(results)


BASELINE_REGISTRY = {
    "svd": svd_baseline,
    "hosvd": hosvd_baseline,
    "cp_als": cp_als_baseline,
}
```

### 7.3 Evaluator

```python
# src/evaluation/evaluator.py
import json
from pathlib import Path
from typing import List, Optional
import torch
from src.models.base import BaseDecompositionModel
from .metrics import mse, relative_error, orthogonality_error
from .baselines import BASELINE_REGISTRY


class Evaluator:
    def __init__(self, baselines: List[str] = None,
                 metrics: List[str] = None):
        self.baselines = baselines or []
        self.metrics = metrics or ["mse", "relerr", "ortherr"]

    def run(self, data: torch.Tensor, model: BaseDecompositionModel,
            rank: int, save_dir: Optional[Path] = None) -> dict:
        model.eval()
        with torch.no_grad():
            output = model(data)

        results = {"model_name": model.model_name, "rank": rank,
                   "metrics": {}, "baselines": {}}

        results["metrics"]["mse"] = mse(output.reconstruction, data)
        for name, factor in output.factor_dict.items():
            if factor.ndim == 3 and factor.shape[-1] == rank:
                results["metrics"][f"ortherr_{name}"] = orthogonality_error(factor)

        for bl_name in self.baselines:
            if bl_name in BASELINE_REGISTRY:
                bl_recon = BASELINE_REGISTRY[bl_name](data, rank)
                bl_mse = mse(bl_recon, data)
                results["baselines"][bl_name] = {
                    "mse": bl_mse,
                    "relerr": results["metrics"]["mse"] / (bl_mse + 1e-12),
                }

        if save_dir:
            with open(Path(save_dir) / "evaluation_results.json", "w") as f:
                json.dump(results, f, indent=2, default=str)

        return results
```

---

## 8. 可视化层

所有函数只接受预计算张量，不调用模型。

```python
# src/visualization/plot_2d.py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import numpy as np
from pathlib import Path
from typing import Dict, Optional
import torch.nn.functional as F


def plot_reconstruction_comparison(
    original: torch.Tensor,
    reconstructions: Dict[str, torch.Tensor],
    save_path: Optional[Path] = None,
    cmap: str = "gray",
    figsize: tuple = (20, 5),
):
    n = len(reconstructions) + 1
    fig, axes = plt.subplots(1, n, figsize=figsize)
    axes[0].imshow(original.squeeze().cpu().numpy(), cmap=cmap)
    axes[0].set_title("Original"); axes[0].axis("off")
    for i, (name, rec) in enumerate(reconstructions.items(), 1):
        axes[i].imshow(rec.squeeze().cpu().numpy(), cmap=cmap)
        axes[i].set_title(name); axes[i].axis("off")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_orthogonality_heatmap(
    factors: Dict[str, torch.Tensor],
    save_path: Optional[Path] = None,
    figsize: tuple = (15, 5),
):
    n = len(factors)
    if n == 0:
        return
    fig, axes = plt.subplots(1, n, figsize=figsize)
    if n == 1:
        axes = [axes]
    for i, (name, factor) in enumerate(factors.items()):
        F_mat = factor[0] if factor.ndim == 3 else factor
        F_n = F.normalize(F_mat, p=2, dim=0)
        gram = (F_n.t() @ F_n).cpu().numpy()
        im = axes[i].imshow(gram, cmap="viridis_r", vmin=-1, vmax=1)
        axes[i].set_title(f"{name}^T @ {name}")
        plt.colorbar(im, ax=axes[i])
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
```

```python
# src/visualization/plot_3d.py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import torch
import numpy as np
from pathlib import Path
from typing import Optional


def plot_3d_volume(volume: torch.Tensor, threshold: float = 0.0,
                   save_path: Optional[Path] = None):
    vol = volume.squeeze().cpu().numpy()
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection="3d")
    x, y, z = np.where(vol > threshold)
    if len(x) > 0:
        ax.scatter(x, y, z, c=vol[x, y, z], cmap="viridis", s=1, alpha=0.5)
    ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_loss_curves(losses: dict, save_path: Optional[Path] = None,
                     mode: str = "k_loop"):
    if mode == "k_loop":
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        # 最终 total loss vs k
        final_totals = [losses[k]["total"][-1] if losses[k]["total"] else 0
                        for k in sorted(losses.keys())]
        axes[0, 0].plot(sorted(losses.keys()), final_totals, "o-")
        axes[0, 0].set_title("Final Total Loss vs Rank")
        axes[0, 0].set_xlabel("Rank (k)")
        # 各 loss 类型
        for ax_i, key in enumerate(["total", "mse", "ortho"], 1):
            r, c = divmod(ax_i, 2)
            for k in sorted(losses.keys()):
                axes[r, c].plot(losses[k][key], label=f"k={k}", alpha=0.7)
            axes[r, c].set_title(f"{key.upper()} Loss")
            axes[r, c].set_yscale("log")
            axes[r, c].legend(fontsize=6)
    else:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for i, key in enumerate(["total", "mse", "ortho"]):
            axes[i].plot(losses[key])
            axes[i].set_title(f"{key.upper()} Loss")
            axes[i].set_yscale("log")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
```

```python
# src/visualization/interactive.py
"""ipyvolume 交互式可视化，仅 Jupyter 环境使用。
脚本环境不加载此模块。保留供 notebooks/ 使用。
"""
# 在 notebook 中按需导入 ipyvolume
```

---

## 9. 工具层

```python
# src/utils/seed.py
import torch
import numpy as np
import random


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
```

```python
# src/utils/logging.py
import logging
import sys
from pathlib import Path
from typing import Optional


def setup_logger(name: str = "DNN4TensorDecomposition",
                 level: int = logging.INFO,
                 log_file: Optional[Path] = None) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()
    formatter = logging.Formatter("[%(asctime)s] %(levelname)s - %(name)s - %(message)s")
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    logger.addHandler(console)
    if log_file:
        fh = logging.FileHandler(log_file)
        fh.setFormatter(formatter)
        logger.addHandler(fh)
    return logger
```

```python
# src/utils/io.py
import json
from pathlib import Path
from datetime import datetime
import torch


def create_output_dir(experiment_name: str, model_name: str,
                      data_name: str, rank: int,
                      base_dir: str = "./outputs") -> Path:
    timestamp = datetime.now().strftime("%m%d-%H%M%S")
    dir_name = f"{model_name}_{data_name}_r{rank}_{timestamp}"
    output_dir = Path(base_dir) / experiment_name / dir_name
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def save_loss_to_csv(losses: dict, save_path: Path, mode: str = "k_loop") -> None:
    import pandas as pd
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    if mode == "k_loop":
        rows = []
        for k, k_losses in losses.items():
            for epoch in range(len(k_losses["mse"])):
                rows.append({"k": k, "epoch": epoch,
                             "mse_loss": k_losses["mse"][epoch],
                             "ortho_loss": k_losses["ortho"][epoch],
                             "total_loss": k_losses["total"][epoch]})
        df = pd.DataFrame(rows)
    else:
        df = pd.DataFrame({
            "epoch": range(len(losses["mse"])),
            "mse_loss": losses["mse"],
            "ortho_loss": losses["ortho"],
            "total_loss": losses["total"],
        })
    df.to_csv(save_path, index=False)


def log_experiment_details(details: dict, save_dir: Path) -> None:
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    path = save_dir / "experiment_details.txt"
    with open(path, "w") as f:
        f.write(f"Experiment Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 50 + "\nEXPERIMENT PARAMETERS:\n" + "=" * 50 + "\n")
        for key, value in details.items():
            f.write(f"{key}: {value}\n")
        f.write("\n" + "=" * 50 + "\n")


def save_config_snapshot(config: dict, save_dir: Path) -> None:
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    path = save_dir / "config_snapshot.yaml"
    try:
        import yaml
        with open(path, "w") as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    except ImportError:
        with open(path, "w") as f:
            json.dump(config, f, indent=2, default=str)


def get_device(device_str: str = "auto") -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)
```

```python
# src/utils/device.py
# 已在 io.py 中定义 get_device，此处仅 re-export
from .io import get_device
```

---

## 10. 入口脚本

### 10.1 train.py

```python
# scripts/train.py
#!/usr/bin/env python3
"""统一训练入口，支持 2D/3D/3D-unfold 所有实验类型。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import hydra
from omegaconf import DictConfig, OmegaConf
import torch

from src.data.factory import create_dataset
from src.models.factory import create_model
from src.training.trainer import Trainer
from src.training.callbacks import LossCSVCallback, ExperimentLogCallback
from src.evaluation.evaluator import Evaluator
from src.visualization.plot_2d import plot_reconstruction_comparison, plot_orthogonality_heatmap
from src.visualization.plot_3d import plot_loss_curves, plot_3d_volume
from src.utils.seed import set_seed
from src.utils.io import create_output_dir, save_config_snapshot, get_device


@hydra.main(config_path="../configs", config_name="2d_cnnfc", version_base=None)
def main(cfg: DictConfig) -> None:
    # 1. seed
    set_seed(cfg.experiment.seed)

    # 2. output dir
    output_dir = create_output_dir(
        experiment_name=cfg.experiment.name,
        model_name=cfg.model.name,
        data_name=cfg.data.name,
        rank=cfg.model.rank,
        base_dir=cfg.experiment.output_dir,
    )
    save_config_snapshot(OmegaConf.to_container(cfg, resolve=True), output_dir)
    print(f"[Output] {output_dir}")

    # 3. data
    dataset = create_dataset(cfg.data)
    data, metadata = dataset[0]
    device = get_device(cfg.experiment.device)
    data = data.to(device)
    ndim = data.ndim - 1  # 去 batch 维
    shape = data.shape[1:]
    print(f"[Data] {cfg.data.name}, shape={data.shape}, ndim={ndim}")

    # 4. model
    model = create_model(cfg.model, {"shape": tuple(shape), "ndim": ndim})
    model = model.to(device)
    print(model.info)

    # 5. optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.training.lr)

    # 6. trainer
    callbacks = [
        LossCSVCallback(output_dir),
        ExperimentLogCallback(OmegaConf.to_container(cfg, resolve=True), output_dir),
    ]
    trainer = Trainer(
        model=model, optimizer=optimizer, device=device,
        use_k_loop=cfg.training.use_k_loop,
        log_interval=cfg.training.log_interval,
        callbacks=callbacks,
        clip_grad=cfg.training.get("clip_grad"),
    )
    print(f"[Training] {'K-loop' if cfg.training.use_k_loop else 'Direct'} "
          f"for {cfg.training.epochs} epochs...")
    results = trainer.fit(data, epochs=cfg.training.epochs)
    print(f"[Training] Done in {results['elapsed_time']:.1f}s")

    # 7. evaluation
    eval_results = None
    if cfg.get("evaluation"):
        evaluator = Evaluator(
            baselines=list(cfg.evaluation.get("baselines", []) or []),
            metrics=list(cfg.evaluation.get("metrics", ["mse"]) or ["mse"]),
        )
        eval_results = evaluator.run(data, model, rank=cfg.model.rank, save_dir=output_dir)
        print(f"[Eval] MSE: {eval_results['metrics']['mse']:.6f}")

    # 8. visualization
    if cfg.get("visualization"):
        model.eval()
        with torch.no_grad():
            output = model(data)
        vis_cfg = cfg.visualization

        if vis_cfg.get("save_loss_curves"):
            plot_loss_curves(results["losses"],
                             save_path=output_dir / "loss_curves.png",
                             mode=results["mode"])

        if vis_cfg.get("save_reconstruction"):
            recs = {model.model_name: output.reconstruction}
            if eval_results:
                for bl_name, bl_data in eval_results.get("baselines", {}).items():
                    if "reconstruction" in bl_data:
                        recs[bl_name] = bl_data["reconstruction"]
            plot_reconstruction_comparison(
                data, recs, save_path=output_dir / "reconstruction.png")

        if vis_cfg.get("save_orthogonality"):
            ortho_factors = {k: v for k, v in output.factor_dict.items()
                             if isinstance(v, torch.Tensor) and v.ndim == 3
                             and k.startswith(("U", "V", "W"))}
            if ortho_factors:
                plot_orthogonality_heatmap(ortho_factors,
                                           save_path=output_dir / "orthogonality.png")

        if vis_cfg.get("save_3d_volume") and ndim == 3:
            plot_3d_volume(output.reconstruction[0], threshold=vis_cfg.get("threshold", 0.0),
                           save_path=output_dir / "volume_3d.png")

    print(f"[Done] Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
```

### 10.2 evaluate.py

```python
# scripts/evaluate.py
#!/usr/bin/env python3
"""独立评估入口：加载已保存的 config_snapshot.yaml 重新评估。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import hydra
from omegaconf import DictConfig, OmegaConf
import torch

from src.data.factory import create_dataset
from src.models.factory import create_model
from src.evaluation.evaluator import Evaluator
from src.utils.seed import set_seed
from src.utils.io import get_device


@hydra.main(config_path="../configs", config_name="2d_cnnfc", version_base=None)
def main(cfg: DictConfig) -> None:
    set_seed(cfg.experiment.seed)
    dataset = create_dataset(cfg.data)
    data, _ = dataset[0]
    device = get_device(cfg.experiment.device)
    data = data.to(device)
    model = create_model(cfg.model, {"shape": tuple(data.shape[1:]),
                                     "ndim": data.ndim - 1}).to(device)
    evaluator = Evaluator(baselines=list(cfg.evaluation.get("baselines", [])),
                          metrics=list(cfg.evaluation.get("metrics", ["mse"])))
    results = evaluator.run(data, model, rank=cfg.model.rank)
    print(results)


if __name__ == "__main__":
    main()
```

### 10.3 命令行用法

```bash
# 基本运行（使用合成数据默认配置）
python scripts/train.py --config-name=2d_cnnfc
python scripts/train.py --config-name=3d_cp_dip

# 命令行覆盖
python scripts/train.py --config-name=2d_cnnfc model.rank=16 training.epochs=50

# CPU 模式
python scripts/train.py --config-name=2d_cnnfc experiment.device=cpu

# 批量实验 (multirun)
python scripts/train.py -m --config-name=2d_cnnfc model.rank=4,8,16

# 使用真实数据（需先放置数据文件到 data/）
python scripts/train.py --config-name=2d_cnnfc data.name=4 data.format=npy
```

---

## 11. 测试计划

### 11.1 测试策略

所有测试基于**合成数据**，不依赖外部数据文件。使用小尺寸 + 低 rank + 少量 epochs 保证测试速度（< 60s/test）。

### 11.2 conftest.py

```python
# tests/conftest.py
import pytest
import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.synthetic import make_lowrank_matrix, make_lowrank_tensor


@pytest.fixture
def synthetic_2d():
    """128x128 低秩矩阵，rank=4。"""
    return make_lowrank_matrix(128, 128, rank=4, seed=42).unsqueeze(0)


@pytest.fixture
def synthetic_3d():
    """32x32x32 低秩 CP 张量，rank=4。"""
    return make_lowrank_tensor(32, 32, 32, rank=4, seed=42).unsqueeze(0)


@pytest.fixture
def small_2d():
    """64x64 低秩矩阵，rank=2。"""
    return make_lowrank_matrix(64, 64, rank=2, seed=42).unsqueeze(0)


@pytest.fixture
def small_3d():
    """16x16x16 低秩 CP 张量，rank=2。"""
    return make_lowrank_tensor(16, 16, 16, rank=2, seed=42).unsqueeze(0)
```

### 11.3 单元测试

```python
# tests/test_data.py
import torch
from src.data.synthetic import make_lowrank_matrix, make_lowrank_tensor


def test_lowrank_matrix_shape():
    m = make_lowrank_matrix(64, 64, rank=4)
    assert m.shape == (64, 64)


def test_lowrank_matrix_range():
    m = make_lowrank_matrix(64, 64, rank=4)
    assert m.min() >= 0.0 and m.max() <= 1.0


def test_lowrank_tensor_shape():
    t = make_lowrank_tensor(16, 16, 16, rank=4)
    assert t.shape == (16, 16, 16)


def test_reproducibility():
    m1 = make_lowrank_matrix(64, 64, rank=4, seed=42)
    m2 = make_lowrank_matrix(64, 64, rank=4, seed=42)
    assert torch.allclose(m1, m2)
```

```python
# tests/test_models.py
import torch
import pytest
from src.models._2d.cnnfc import CNNFC
from src.models._2d.neuralsvd_mlp import NeuralSVD_MLP
from src.models._3d.cp_dip import CP_DIP
from src.models._3d.vm3d import VM3D
from src.models._3d.slicenet import SliceNetCP


def test_cnnfc_forward(small_2d):
    model = CNNFC(rank=2, input_size=(64, 64), base_channels=1)
    out = model(small_2d, rank=2)
    assert out.reconstruction.shape == (1, 64, 64)
    assert "U" in out.factor_dict and "V" in out.factor_dict


def test_mlp_forward(small_2d):
    model = NeuralSVD_MLP(rank=2, input_size=(64, 64), use_fourier=False)
    out = model(small_2d, rank=2)
    assert out.reconstruction.shape == (1, 64, 64)


def test_cp_dip_forward(small_3d):
    model = CP_DIP(rank=2, input_size=(16, 16, 16), base_channels=8)
    out = model(small_3d)
    assert out.reconstruction.shape == (1, 16, 16, 16)
    assert "U" in out.factor_dict


def test_vm3d_forward(small_3d):
    model = VM3D(rank=2, input_size=(16, 16, 16), base_channels=8)
    out = model(small_3d, rank=2)
    assert out.reconstruction.shape == (1, 16, 16, 16)
    assert "V_H" in out.factor_dict


def test_slicenet_forward(small_3d):
    model = SliceNetCP(rank=2, base_channels=8)
    out = model(small_3d)
    assert out.reconstruction.shape == (1, 16, 16, 16)
    assert "U1" in out.factor_dict


def test_loss_returns_three(small_2d):
    model = CNNFC(rank=2, input_size=(64, 64), base_channels=1)
    out = model(small_2d, rank=2)
    recon, ortho, total = model.compute_loss(small_2d, out)
    assert recon >= 0 and total >= recon - 1e-6
```

### 11.4 端到端冒烟测试

```python
# tests/test_end_to_end.py
import subprocess
import sys
import csv
from pathlib import Path
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

E2E_CONFIGS = [
    ("2d_cnnfc", "synthetic_2d"),
    ("2d_mlp", "synthetic_2d"),
    ("3d_cp_dip", "synthetic_3d"),
    ("3d_vm3d", "synthetic_3d"),
    ("3d_slicenet", "synthetic_3d"),
]


@pytest.mark.parametrize("config_name,data_name", E2E_CONFIGS)
def test_training_smoke(config_name, data_name, tmp_path):
    """各模型训练冒烟测试。合成数据，1 epoch，rank=2。"""
    result = subprocess.run(
        [sys.executable, "scripts/train.py",
         f"--config-name={config_name}",
         f"experiment.output_dir={tmp_path}",
         f"data.name={data_name}",
         "model.rank=2",
         "training.epochs=1"],
        capture_output=True, text=True, timeout=300,
        cwd=REPO_ROOT,
    )
    assert result.returncode == 0, f"Failed:\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    output_dirs = list(tmp_path.glob("*/*"))
    assert len(output_dirs) > 0, "No output directory created"
    latest = max(output_dirs, key=lambda p: p.stat().st_mtime)
    assert (latest / "losses.csv").exists()
    assert (latest / "config_snapshot.yaml").exists()


def test_reproducibility(tmp_path):
    """同 seed 两次运行，MSE 一致。"""
    for _ in range(2):
        subprocess.run(
            [sys.executable, "scripts/train.py",
             "--config-name=2d_cnnfc",
             f"experiment.output_dir={tmp_path}",
             "data.name=synthetic_2d",
             "model.rank=2", "training.epochs=2"],
            check=True, timeout=300, cwd=REPO_ROOT,
        )
    dirs = sorted(tmp_path.glob("*/*"), key=lambda p: p.stat().st_mtime)[-2:]
    mses = []
    for d in dirs:
        with open(d / "losses.csv") as f:
            rows = list(csv.DictReader(f))
            mses.append([float(r["mse_loss"]) for r in rows])
    assert len(mses[0]) == len(mses[1])
    for a, b in zip(mses[0], mses[1]):
        assert abs(a - b) < 1e-8, f"MSE mismatch: {a} vs {b}"


def test_cpu_mode(tmp_path):
    """CPU 运行测试。"""
    result = subprocess.run(
        [sys.executable, "scripts/train.py",
         "--config-name=2d_cnnfc",
         f"experiment.output_dir={tmp_path}",
         "experiment.device=cpu",
         "data.name=synthetic_2d",
         "model.rank=2", "training.epochs=1"],
        capture_output=True, text=True, timeout=300,
        cwd=REPO_ROOT,
    )
    assert result.returncode == 0, f"CPU run failed:\n{result.stderr}"
```

### 11.5 测试矩阵总结

| 测试 ID | 配置 | 数据 | rank | epochs | 断言 |
|---------|------|------|------|--------|------|
| E2E-01 | `2d_cnnfc` | synthetic_2d | 2 | 1 | exit=0, losses.csv, config_snapshot.yaml |
| E2E-02 | `2d_mlp` | synthetic_2d | 2 | 1 | 同上 |
| E2E-03 | `3d_cp_dip` | synthetic_3d | 2 | 1 | 同上 |
| E2E-04 | `3d_vm3d` | synthetic_3d | 2 | 1 | 同上 |
| E2E-05 | `3d_slicenet` | synthetic_3d | 2 | 1 | 同上 |
| E2E-06 | `2d_cnnfc` | synthetic_2d | 2 | 2 | 两次运行 MSE 一致 |
| E2E-07 | `2d_cnnfc` (cpu) | synthetic_2d | 2 | 1 | exit=0 |

### 11.6 运行测试

```bash
# 全部测试
pytest tests/ -v --timeout=300

# 仅端到端
pytest tests/test_end_to_end.py -v

# 仅单元测试
pytest tests/test_data.py tests/test_models.py -v
```

---

## 12. 假设与约束

### 12.1 技术栈

```
# requirements.txt
torch>=1.8
numpy
matplotlib
pandas
tensorly
hydra-core>=1.3
omegaconf
pyyaml
pytest
```

Python 3.9+。包安装通过 `pip install -e .`（setup.py / pyproject.toml）。

### 12.2 忠实保真约束

- 所有模型保留其原始 loss 实现，Trainer 委托 `model.compute_loss()`
- Sequential Nesting + `.detach()` 嵌套逻辑原样保留
- CP_DIP 的 WR 输入（in_channels=rank）原样保留
- VM3D 的三方向求和重建原样保留
- skull 的两次 rot90 预处理原样保留
- CNNFC 的 4 层卷积 + MaxPool 原样保留（输入尺寸必须 16 的倍数）

### 12.3 未来扩展（不在本次范围）

以下能力**不纳入**本次重构，保持忠实保真：

- LR scheduler（ReduceLROnPlateau / StepLR）
- Early stopping
- Checkpoint 保存/恢复训练（`model_checkpoint.pt`）
- 超参数搜索（网格/贝叶斯）
- 梯度累积
- 混合精度训练（AMP）

### 12.4 数据放置约定

真实数据由用户按以下结构放入 `data/`：

```
data/
├── skull.npy              # skull 3D 体数据 [D, H, W]
├── 4.npy                  # 2D 灰度图 [H, W]
├── C60Large.npy           # C60 分子 [I, J, K]
├── 3D_mnist.txt           # 3D MNIST (Python 字面量)
└── hnut512_uint.raw       # hazelnut 512^3 uint8
```

README 中记录每种数据的来源、格式、预期形状。合成数据用于测试和管线验证，不需要任何外部文件。

### 12.5 已知限制

- CNNFC 要求输入 H、W 是 16 的倍数
- DIP_1D 的编码器要求 L 能被 16 整除（4 次 stride=2 下采样）
- SliceNet 在原仓库中即 broken（无 `SliceNet` 类，实际模型为 `CP` 类），重构后命名为 `SliceNetCP`
- ipyvolume 交互式 3D 可视化仅在 Jupyter 环境可用，脚本环境使用 matplotlib 3D 投影

---

> **文档状态**: v2.0，可直接交付执行。所有接口签名、文件职责、行为约定、验收标准已锁定。

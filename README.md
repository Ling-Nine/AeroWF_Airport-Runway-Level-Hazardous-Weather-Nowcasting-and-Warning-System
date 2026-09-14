# AIC · 跑道级危险天气临近预警系统

> 成果定义：**一个能装进机场本地算力、吃观测流、逐跑道输出未来风险与置信度的决策辅助终端。**
> 技术基座为已发表的 AeroWF（KDD'26），来源与授权见 [NOTICE.md](NOTICE.md)。

本仓库**不含预训练链路**，只做「训练下游任务头」与「推理」。系统侧的两条主干接口是
**数据输入接口** 与 **模型调用接口** —— 换数据源或换推理后端都不影响其余部分。

---

## 目录结构

```
aic/
├── config.py                 超参与阈值配置
├── data/                     ── 数据输入接口
│   ├── schema.py               Window / WindowBatch 数据契约
│   ├── source.py               WindowSource 抽象 + NpyWindowSource + 实时流预留
│   ├── preprocess.py           通道 Min-Max 归一化、METAR 反标准化
│   ├── risk_labels.py          风险三级标签（业务阈值）
│   └── runway_heading.py       跑道方位角与跑道坐标系风分解
├── models/                   ── 论文架构
│   ├── blocks/                 逐字移植的架构模块（见 blocks/__init__.py 顶部）
│   ├── aerowf.py               主干装配 + encode / fuse
│   └── heads.py                可插拔任务头（风险 / 预报 / 插补）
├── inference/                ── 模型调用接口
│   ├── predictor.py            Predictor 抽象 + TorchPredictor + ONNX 预留
│   └── attribution.py          物理归因（不经过模型）
├── system/                   ── 编排与呈现
│   ├── pipeline.py             WarningPipeline（批量 / 回放 / 时延统计）
│   └── risk.py                 等级渲染、时间轴、等级切换点
└── eval/metrics.py           CSI / FAR / POD / ECE

scripts/train.py              训练
scripts/demo.py               演示入口
tests/test_interfaces.py      32 项接口与数值测试（不依赖数据文件）
```

---

## 快速开始

> ⚠️ **必须用 `py`，不要用 `python`。**
> 本机 `python` 是 3.8 + numpy 1.22，**读不了这份数据**（npy 是 numpy 2.x 序列化的，
> 会报 `No module named 'numpy._core'`）。`py` 是 3.13 + numpy 2.3.1，可以。
>
> ⚠️ **在 PowerShell 里请逐行执行，不要把整段连同 `\` 续行一起粘贴。**
> 反斜杠续行是 bash 语法，PowerShell 会把下一行当成新命令。

```bash
# 0) 依赖
py -m pip install -r requirements.txt

# 1) 训练（数据目录里放 *.npy）
py scripts/train.py --data_dir subset/finetune --epochs 20 --batch_size 16

# 2) 看系统长什么样（用训练好的权重回放一段真实时间窗）
py scripts/demo.py --data_dir subset/finetune --split val --checkpoint weights/risk_best.pth --replay ZBAA --limit 40

# 3) 只看链路是否通（随机权重，输出无意义）
py scripts/demo.py --data_dir subset/finetune --limit 5

# 4) 跑测试
py -m pytest tests -q
```

数据放在 `subset/finetune/`（每机场 500/100/100 条）。若目录不存在，从数据集发布页
取 `processed/` 或 `subset/` 放到这里；`--data_dir` 也可以直接指向外部绝对路径。

`demo.py` 的默认输出形如：

```
风险时间轴  2025-09-06T11:45 → 2025-09-10T15:45
  ██░░██░░██░░...

[ZBAA] 2025-09-10T10:00  正常  置信度 0.94  (正常:0.94, 受限:0.01, 危险:0.05)  14.9 ms
  跑道状态：
    18L/36R    风   185°/ 3.5 m/s   顶风    3.4   侧风    0.3   顺风   -3.4
    18R/36L    风   187°/ 4.1 m/s   顶风    4.0   侧风    0.5   顺风   -4.0
    01/19      风   172°/ 3.3 m/s   顶风   -3.2   侧风    1.0   顺风    3.2
  触发变量：
    · 能见度 5.3 mi
    · 跑道#1 风速 4.1 m/s
  建议：无需特别处置

端到端时延： n=12  p50_ms=15.51  p95_ms=18.41  p99_ms=20.73
```

---

## 两条主干接口

### 1. 数据输入接口 — `aic.data.WindowSource`

上层只认这个抽象，不认存储格式：

```python
class WindowSource(ABC):
    exo_config: dict          # 外生变量词表（喂给模型）
    feature_names: list[str]  # 跑道通道名，顺序与张量一致
    N_max: int
    def __len__(self) -> int
    def __getitem__(self, idx) -> Window
    def describe(self) -> dict          # 规模 + 标签分布，可直接进测试报告
    def model_config(self, **overrides) -> AeroWFConfig   # 由数据推导模型配置
```

`NpyWindowSource` 已实现（读取数据集发布的 `.npy`，自动 padding + node_mask +
归一化 + 标签）。`LiveStreamSource` 是**实时流接入的预留点**，实现时复用
`_pad` / `_compute_risk` 即可，上层无需改动。

### 2. 模型调用接口 — `aic.inference.Predictor`

```python
class Predictor(ABC):
    def predict(self, windows: Sequence[Window]) -> List[Prediction]
    def predict_one(self, window: Window) -> Prediction
    def describe(self) -> dict          # 后端/设备/参数量，可直接进测试报告
```

`TorchPredictor` 已实现；`OnnxPredictor` 是**量化部署的预留点**，实现时复用同一套
`Prediction` 输出契约与 `PhysicsAttributor`。

---

## 三个必须知道的设计取舍

**1. 模型输出是机场级，不是跑道级。**
AeroWF 的层次聚合器把 N 条跑道聚合成**一个**机场级表示，分类头因此只给一个风险等级。
跑道级的细节（哪条跑道侧风超限）来自 `attribution` 的**物理计算**，不经过模型。
这忠于论文的 `classify()` 结构。要做真正的跑道级预测需另训模型，见
`aic/inference/predictor.py` 的说明。

**2. 归因不走模型。**
侧风、能见度、云高都是对同一份输入的确定性物理计算。好处是模型换后端归因不变，
且归因可独立验证。

**3. `exo_continuous` 在数据文件里是标准化值，不是物理量。**
实测 `visibility` 均值≈0、标准差≈1；反变换参数在 npy 的 `exo_scaler` 字段里
（`cloud_height` 走 `log1p`）。模型输入用标准化值，**风险阈值与归因必须用物理量**，
否则"能见度 < 0.5 英里"会被套在 z-score 上，标签分布会完全失真。
`Window` 因此同时保留 `exo_continuous`（模型输入）与 `exo_continuous_physical`（物理量）。

---

## 数据事实（实测，影响任务定义）

| 项 | 实测值 |
|---|---|
| 窗口 | 96 步 × **15 分钟** = 24 小时；stride 1 |
| 跑道数 | ZBAA **3** / ZBAD **4** / ZSPD **4** / ZSSS **2**（`N_max=4`） |
| 跑道特征 | 11 维；其中 `wind_x/wind_y` 是**全局坐标**，非跑道坐标 |
| 天气码 | 词表 21 类，但全量数据只出现 `{2 晴好, 9 雨, 16 轻雾, 17 霾}`（2020 子集另含 12 雪、15 雾）→ **21 类分类不可做** |
| `gust_speed` | **恒为 0**，无效字段；阵风请用 `has_gust` |
| 划分 | 已按时间顺序（ZBAA train 2025-02-21→09-06，val 09-06→10-17，test 10-18→11-29，无重叠） |
| 长尾 | 真实量级 ~10²；`class_weights` 里的 1e12 是零样本类的 ε 占位，勿引用 |

**因此主任务定为风险三级**（正常 / 受限 / 危险），由 METAR 物理量按业务阈值构造，
`weather_code_id` 只作辅助触发条件。阈值定义在 `aic/data/risk_labels.py`，
默认值是**占位值**，上生产前必须替换为机场实际运行标准并留存依据。

---

## 归一化口径（不能错）

```
x_scaled = clip((x - x_min) / (x_max - x_min), 0, 1)
```

- bounds **只从训练集拟合**，验证/测试集复用训练时落盘的 `bounds.json`，
  否则测试集信息泄漏进统计量；
- 统计时**只计真实跑道节点**，padding 槽位不参与；
- 归一化后**重新置零 padding 槽位** —— 归一化会把 0 映射成非 0，不置零会污染聚合。

`build_pipeline` 会在 checkpoint 同目录自动寻找 `bounds.json`；在 val/test 上
跑却没提供 bounds 时会**发警告**。

---

## 环境

`py -3.13` 与 `py` (3.8) 两套环境目前不通用：

| 环境 | numpy | torch | 现象 |
|---|---|---|---|
| py -3.13 | 2.3.1 ✅ 能读 npy | 2.9.0+**cpu** | 能读数据，不能上卡 |
| python (3.8) | 1.22 ❌ `No module named 'numpy._core'` | 2.1.0+**cu118** ✅ | 能上卡，读不了数据 |

**推荐**：在 `py -3.13` 装 CUDA 版 torch（`cu126`/`cu128` wheel），一个环境同时满足两者：

```bash
py -m pip install torch --index-url https://download.pytorch.org/whl/cu126
py -c "import torch,numpy; print(torch.cuda.is_available(), numpy.__version__)"
```

训练时 `--batch_size` **不得小于 2**（编码器 downsample 里有 `BatchNorm1d`）。
本机为 RTX 4060 Laptop 8GB，建议 `--batch_size 16~32`。

---

## 尚未实现（明确的扩展点）

| 项 | 位置 | 状态 |
|---|---|---|
| ONNX 导出与 INT8 量化 | `scripts/export_onnx.py`（待建）、`OnnxPredictor` | 未实现 |
| 实时流接入 | `LiveStreamSource` | 未实现 |
| 跑道级预测 | `Predictor` 子类 | 未实现（需另训模型） |
| 预训练链路（掩码重建 / 对比学习 / SoftDTW） | — | **不在本系统范围** |
| Web 看板 | `aic/system/risk.py` 已定义等级/配色/文案 | 未实现（终端渲染已可用） |
| 跑道方位角核实 | `aic/data/runway_heading.py` | 表中磁差为 0，跑道下标与编号的对应关系为**假定值**，上生产前须按 AIP 核实 |

---

## 参考

- 论文：Li X, Huang Y, Fang Q, Yang Y, Zhao C, Cai K. *AeroWF: A Geometric
  Spectral-Temporal Dual-Stream Learning Framework for Aerodrome Weather
  Forecasting.* KDD '26. DOI: 10.1145/3770855.3817822
- 开源代码：https://github.com/MKC-Lab/AeroWF
- 来源与授权：[NOTICE.md](NOTICE.md)
- 开发方案：见工作区上级目录的 `文档/开发方案.md`

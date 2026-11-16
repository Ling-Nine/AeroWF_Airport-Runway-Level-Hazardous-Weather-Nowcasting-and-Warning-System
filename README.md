# AeroWF · 跑道级危险天气临近预警

> **What it is (EN):** A runway-level hazardous-weather early-warning terminal for airports. It fuses runway weather observations and METAR reports, then outputs per-runway risk levels, multi-horizon wind forecasts, and the physical evidence behind each call — in a single-screen dashboard with replay and live modes.

AeroWF 是一套**机场跑道级危险天气预警系统**：读取机场的跑道气象观测与 METAR 报文，逐跑道输出风险等级、未来 15 / 60 / 120 分钟的风场预报，以及触发风险的物理原因；配套一个单屏终端，支持历史回放与实时流两种模式。

> **来源**：数据集 [HuggingFace · 1yunyi/AeroWF](https://huggingface.co/datasets/1yunyi/AeroWF)　·　论文训练代码 [GitHub · MKC-Lab/AeroWF](https://github.com/MKC-Lab/AeroWF)

---

## 目录

- [快速开始](#快速开始)
- [系统架构](#系统架构)
- [数据](#数据)
- [模型](#模型)
- [训练](#训练)
- [配置](#配置)
- [目录说明](#目录说明)
- [开发须知](#开发须知)
- [已知限制](#已知限制)

---

## 快速开始

### 1. 环境

```bash
pip install -r requirements.txt
```

- Python 3.9–3.11（3.13 也可运行，但部分扩展未验证）
- PyTorch 2.x；有 CUDA 会自动用 GPU，没有则回退 CPU
- 无 Web 框架依赖：HTTP 服务基于标准库实现

### 2. 数据放置

数据**不随仓库分发**。把发布数据的四个 `.npy` 放到：

```
data/finetune/
├── ZBAA_train.npy
├── ZBAD_train.npy
├── ZSPD_train.npy
├── ZSSS_train.npy
└── global_weather_config.json
```

### 3. 启动终端

```bash
python run_ui.py
# 打开 http://127.0.0.1:8848/
```

常用参数：

```bash
python run_ui.py --meta-only                      # 只自检：加载权重/跑道表/阈值
python run_ui.py --port 8850                      # 换端口
python run_ui.py --data-dir /path/to/processed    # 换数据目录
python run_ui.py --device cpu                     # 强制 CPU
```

启动约需数秒（加载两个权重并构建 4 个机场的帧索引）。首次访问某机场会建索引（约 2–3 秒），之后切帧只读内存。

---

## 系统架构

系统分为两半，**执行上互不依赖**，只通过 `weights/` 与 `configs/` 沟通：

```
训练端                                   应用端
┌─────────────────────────┐             ┌──────────────────────────┐
│ models/AirFM/  (模型定义)│             │ ui/model/airfm/ (推理副本)│
│ training/      (训练流程)│  weights/   │ ui/model/  (适配/推理/规则)│
│ main.py        (预训练)  │ ──────────▶ │ ui/web/    (服务/界面)    │
└─────────────────────────┘  configs/    └──────────────────────────┘
                                    │
                        数据：data/finetune/*.npy
```

运行时的三层：

```
数据接入                 推理                          呈现
AWOS 跑道观测 (N,96,11) ─┐
                         ├→ AeroWF 编码器 → 分类头 → 风险概率
METAR 外生量 ────────────┘                → 预报头 → 逐跑道风场
                                          ↘ 物理规则引擎 → 三档判级 / 归因
                                                          ↓
                                            单屏终端：回放 / 实时流
```

**关键设计：规则与模型双轨并列。** 物理规则回答“是否越过运行限制”（侧风、风速、能见度、云高），模型回答“天气是否属于不利类别”。两者是不同问题，界面并列呈现、互不作证。

---

## 数据

### 格式

每个机场一个 `<ICAO>_train.npy`，文件名带 `_train` 只是历史命名，**文件内含 train / val / test 三段**。内容为 Python 字典：

| 键 | 形状 / 类型 | 含义 |
|---|---|---|
| `{split}_runway` | `(N, R, 96, 11)` float32 | 逐跑道、逐时间步的 11 个物理通道 |
| `{split}_exo_categorical` | 4 个 `(N,)` 整型数组 | METAR 类别量 |
| `{split}_exo_continuous` | `(N, 3)` float32 | 能见度（英里）、云高（英尺）、阵风速度 |
| `{split}_weather_label` | `(N,)` int64 | 天气类别（21 类词表） |
| `{split}_timestamps` | `(N,)` datetime64[ns] | **窗口起点** |
| `window_size` / `stride` | 96 / 1 | 一窗 96 步；相邻窗前进 1 步 |
| `num_runways` | 2–4 | 该机场真实跑道数 |

### 11 个跑道通道

| 索引 | 名称 | 单位 |
|---:|---|---|
| 0 | `cloud_base` | 英尺 |
| 1 | `wind_x` | m/s（**北**分量） |
| 2 | `wind_y` | m/s（**东**分量） |
| 3 | `pressure` | hPa |
| 4 | `temperature` | °C |
| 5 | `humidity` | % |
| 6 | `dewpoint` | °C |
| 7–10 | `hour_sin/cos`、`month_sin/cos` | — |

> **风矢量约定**：`wind_x = S·cos(D)`、`wind_y = S·sin(D)`，D 为气象来向。即 x 是北分量、y 是东分量、矢量指向风的来源。方向分解到跑道时，沿跑道为顶风/顺风，垂直为侧风。

### 规模

- 4 个机场：ZBAA（首都）、ZBAD（大兴）、ZSPD（浦东）、ZSSS（虹桥）
- 时间：2025-02-20 17:00 → 2025-11-30 00:00 UTC，15 分钟一步
- 每机场 27,101 帧，合计 **108,404 帧**
- 按时间顺序切 70% / 15% / 15%（禁止随机切分）

### 数据边界

- 已发布数据无缺测（1,372,800 个值中 0 个 NaN/Inf），因此系统**不做插补**，只做输入体检与拒判；
- 风速通道存在量程截断（上海 35.0 m/s、北京 30.0 m/s），判断过程强弱应看气压与能见度；
- 21 类天气中训练集只有 3–5 类有样本，整体不利天气占 **3.48%**（约 1:29）。

---

## 模型

### 结构

`models/AirFM/UnifiedSeries2Vec`：

| 组件 | 作用 |
|---|---|
| 宏观上下文注入 | 把 METAR 的环境状态广播注入高频传感器序列 |
| 谱–时双流编码器 | 时域 Transformer 抓瞬变；频域分支抓周期；门控融合 |
| 结构自适应分层聚合器 | 跑道视为可变基数集合：掩码归一化自底向上聚合，再自顶向下广播 |
| 几何一致预训练 | 混合掩码重建（保数值）+ 内在度量对齐（保结构） |

在此之上的增强：**Soft-CSI 损失**、**HA-GAT 航向感知图注意力**、**全要素预报头 + 热力学约束**、**TimeXer 跨模态注意力**、**多任务联合训练**。

### 生产权重

| 文件 | 用途 | 说明 |
|---|---|---|
| `weights/risk.pth` | 分类头 | 多任务模型，5,704,144 参数 |
| `weights/forecast_legacy.pth` | 预报头 | **旧残差预报模型**，5,033,166 参数 |
| `weights/best_model.pth` | 多任务完整权重 | 与 `risk.pth` 同一份 |
| `weights/best_model.torchscript.pt` | TorchScript 导出 | 22.1 MB |

> 为什么预报用 legacy：当前多任务联合权重（3 epoch）的预报头退化成了 persistence 的复制；旧残差头（30 epoch）保留了正技巧。`ui/model/predict.py` 会在文件名匹配 `forecast_legacy.pth` 时切换回旧架构加载。

### 实测指标

分类（本地训练记录，产物未入库，未在仓库内复核）：

| 指标 | 值 |
|---|---|
| CSI（验证集校准阈值） | ≈ 0.3061 |
| Recall / Precision | 40.92% / 54.86% |
| Macro-F1 | 0.7129 |

风场预报（完整 test，n=105,508，m/s）：

| 时程 | 旧残差（生产） MAE | persistence | 正技巧 | RMSE |
|---|---:|---:|---:|---:|
| T+1 | 1.151 | 1.136 | −1.4% | 3.01 |
| T+4 | **1.423** | 1.781 | **+20.1%** | 3.61 |
| T+8 | **1.770** | 2.198 | **+19.5%** | 4.00 |

> T+1 与 persistence 打平（略低 1.4%），但 RMSE 低约 30%——模型主要削大误差。当前多任务预报头的对应值是 1.152 / 1.792 / 2.212，**三个时程均低于 persistence**，因此未用于生产。

推理时延（RTX 4060 Laptop，`weights/benchmark_acceleration.json`）：

| 路径 | p50 |
|---|---:|
| PyTorch FP32 | 16.97 ms |
| TorchScript | 11.63 ms |
| batch=16 摊薄 | 1.28 ms/样本（≈783 FPS） |

---

## 训练

```bash
# 多任务（分类 + 风场预报）
python training/train.py --data-dir data/finetune \
  --task-type multitask --use-soft-csi --use-heading-gat --use-timexer \
  --forecast-channels wind --epochs 3 --batch-size 64 --out-dir Results/run_x

# 单独训预报（旧残差配方，得到正技巧的关键：训练量要够）
python training/train.py --data-dir data/finetune \
  --task-type forecast --forecast-channels wind \
  --epochs 30 --batch-size 64 --out-dir Results/forecast_x

# 自监督预训练
python main.py --task_type unified_pretrain --lambda_recon 1.0 --lambda_contrast 0.5
```

评估：

```bash
# 风预报 vs persistence / climatology
python training/evaluate_forecast.py --run-dir Results/run_x \
  --checkpoint Results/run_x/checkpoints/best_model.pth \
  --task-dir data/finetune --device cuda --out report.json
```

`training/` 与 `aerowf/` 是两套几乎相同的训练代码（后者服务于 `main.py`），修改时需同步。

---

## 配置

| 文件 | 作用 | 状态 |
|---|---|---|
| `configs/runways.json` | 跑道编号与真方位 | 方位为 5° 取整、磁差 0，**未按 AIP 核实** |
| `configs/thresholds.json` | 三档判级阈值 | **占位值**，上生产前须按机场运行标准替换 |
| `configs/capacity.json` | 标称小时容量与降级系数 | **示例基准，非核定运行容量** |

判级阈值默认：风速 15 / 25 m/s；侧风 7.7 / 12.9 m/s；能见度 3.1 / 0.93 mi；云底 1500 / 500 ft。

---

## 目录说明

| 路径 | 作用 |
|---|---|
| `models/AirFM/` | 模型定义（训练端唯一真源） |
| `ui/model/airfm/` | 推理端模型副本（不含训练器/SoftDTW） |
| `training/` | 训练、评估、指标、数据加载 |
| `aerowf/` | 同上的另一份副本，供 `main.py` 使用 |
| `ui/model/` | 数据适配、推理、跑道几何、规则、ATC |
| `ui/web/` | HTTP 服务、状态、实时流、前端静态资源 |
| `weights/` | 生产权重、归一化参数、多任务配置、加速基准 |
| `configs/` | 跑道方位、阈值、容量 |
| `data/finetune/` | 数据集（不入库） |
| `tests/` | 单元测试 |
| `docs/` | 论文、图表、改进报告 |

界面布局：左栏「空管跑道决策矩阵」；中栏「机场跑道空间气动雷达」+「跑道风况与时程预报」；右栏「运行风险与限制」+「METAR 气象与时延」；底部「风险时间轴」。

---

## 开发须知

1. **代码双副本**：`aerowf/` ↔ `training/`、`models/AirFM/` ↔ `ui/model/airfm/`。改动后需人工同步。
2. **训练产物不入库**：`Results/` 被 `.gitignore` 排除。任何“可复现”结论都要附上权重与指标文件，否则只能重跑。
3. **预测器会按 checkpoint 文件名切换架构**：`forecast_legacy.pth` 走旧模型，其他走新模型。改文件名会改变加载行为。
4. **时延口径**：面板同时给出 `batch=1` 在线时延与 `batch=16` 摊薄时延，两者相差约十倍，不要混用。
5. **数据加载是懒加载**：全量 108,404 帧若都常驻需约 3.4 GB；现在只保留轻量索引（约 2 MB/机场），窗口按需重建。

---

## 已知限制

- **只有 4 个机场有真实跑道级 AWOS 观测**。公开渠道（IEM/NOAA、HKO、OpenSky）无法提供更多机场的逐跑道风观测。
- **跑道方位、判级阈值、ATC 容量均为占位/示例值**，未按机场 AIP 与运行标准核实。
- **分类指标未在仓库内可复现**：训练产物（`Results/`）不在版本控制中。
- **多任务预报头无正技巧**：当前生产使用旧残差预报权重，详见上文指标表。
- **热力学约束只在多要素预报时有效**；当前生产预报只覆盖风场 2 通道，相关约束未参与。

---

## 参考

- AeroWF 论文与公开实现：`docs/AeroWF_KDD2026.pdf`
- 方法改进与基准报告：`docs/AIC_算法改进与全量基准突破报告.md`

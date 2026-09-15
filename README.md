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
├── web/                      ── 可视化看板（零第三方依赖）
│   ├── __main__.py             python -m aic.web 入口
│   ├── server.py               标准库 http.server 路由 + 静态文件 + SSE
│   ├── state.py                帧索引 / 预测缓存 / 快照构建（契约→UI 的翻译层）
│   ├── live.py                 LiveFeed 推送器 + SSE 订阅中心（实时模式）
│   └── static/                 原生 HTML/CSS/JS 看板（无构建、无 CDN）
└── eval/metrics.py           CSI / FAR / POD / ECE

scripts/train.py              训练
scripts/demo.py               演示入口（终端）
scripts/run_dashboard.ps1     看板一键启动器（环境/数据/端口自检 + 参数拼装）
scripts/probe_fields.py       看板字段自检（只读）
scripts/fit_bounds.py         从训练集拟合归一化 bounds（完整数据集上建议重跑）
scripts/capture_ui.mjs        无头浏览器抓图 + 页面自检（需 node，仅验收用）
tests/test_interfaces.py      32 项接口与数值测试（不依赖数据文件）
docs/UI设计.md                看板设计基线（信息架构 / 视觉系统 / 字段映射 / 实时流）
dashboard.bat                 启动器入口（双击即可）
```

---

## 快速开始

> ⚠️ **必须用 `python`，不要用 `py`。**
> 本机 `python` 是 3.11.9 + numpy 2.4.1 + torch 2.14.0（可用），
> 而 `py` 是 3.14 且**没有 torch**（README 早期的"必须用 py"在本机已失效）。
>
> ⚠️ **在 PowerShell 里请逐行执行，不要把整段连同 `\` 续行一起粘贴。**
> 反斜杠续行是 bash 语法，PowerShell 会把下一行当成新命令。

### 最省事：一键启动器

```powershell
.\dashboard.bat                      # 完整数据集 + 回放，自动选端口并开浏览器
.\dashboard.bat -Check               # 只体检环境与数据，不启动
.\dashboard.bat -Help                # 全部参数与危险帧坐标
.\dashboard.bat -Mode live -LiveRate 30 -Airport ZBAD -From 400   # 实时演示
.\dashboard.bat -Mode live -LiveRate 900 -Airport ZBAD -From 400  # 1:1 真实节奏
.\dashboard.bat -Profile subset -Limit 40                         # 抽样子集联调
```

启动器（`dashboard.bat` → `scripts/run_dashboard.ps1`）自动完成：

- **挑解释器**：逐个验证 `torch` 是否可用（本机 `py` 是 3.14 无 torch，会自动跳过并用 `python`）；
- **探测完整数据集**：按目录结构找（不写死 git-annex 的内容哈希），可用环境变量 `AIC_FULL_DATA` 覆盖；
- **自动切归一化参数**：完整数据集用 `weights/bounds_full.json`，子集用 `weights/bounds.json`；
- **端口占用顺延**、控制台 UTF-8（避免中文乱码）、打印本次实际使用的配置与三个访问地址
  （回放 / 实时 / 深链），并把完整命令行回显出来便于复现与写进测试报告。

等价的手工命令（想了解底层时看这段）：

```bash
# 0) 依赖
py -m pip install -r requirements.txt

# 1) 训练（数据目录里放 *.npy）
py scripts/train.py --data_dir subset/finetune --epochs 20 --batch_size 16

# 2) 看系统长什么样（用训练好的权重回放一段真实时间窗）
py scripts/demo.py --data_dir subset/finetune --split val --checkpoint weights/risk_best.pth --replay ZBAA --limit 40

# 3) 只看链路是否通（随机权重，输出无意义）
py scripts/demo.py --data_dir subset/finetune --limit 5

# 4) 打开可视化看板（浏览器，1920×1080 优先）
python -m aic.web --data_dir subset/finetune --split test --checkpoint weights/risk_best.pth --port 8848
#    然后访问 http://127.0.0.1:8848/
#    深链直接跳帧（index 是机场内序号 0~99）：http://127.0.0.1:8848/?icao=ZBAD&i=25
#    直接进实时模式（录屏用）：http://127.0.0.1:8848/?mode=live&icao=ZBAD

# 5) 看板字段自检（只读，确认数据契约与 UI 映射无遗漏）
py scripts/probe_fields.py --data_dir subset/finetune --split test

# 6) 跑测试
py -m pytest tests -q
```

### 看板的两种模式

| 模式 | 数据驱动方式 | 用途 |
|---|---|---|
| **回放** | 按帧拉取 `/api/snapshot`，键盘逐帧 | 挑危险窗口、录屏主线 |
| **实时** | `LiveStreamSource` 攒帧 → 真实推理 → **SSE 推送** | 演示"实时系统在跑" |

实时模式的关键实现：`LiveStreamSource`（`aic/data/source.py` 的预留点）已实现 ——
96 步环形缓冲，不足 96 步产不出窗口（攒帧），攒满后每来新观测整体前移一步；
归一化与阈值口径复用 `NpyWindowSource`，实测与离线产窗**逐元素完全一致**。

```bash
# 实时相关参数
python -m aic.web --live-rate 0.4 --live-icao ZBAD   # 0.4 s/帧，默认机场
python -m aic.web --no-live                          # 关掉实时，只留回放
python -m aic.web --no-loop                          # 播到末帧停止（默认循环）
```

> ⚠️ **实时演示的诚实口径**：`subset/` 是**抽样子集**，相邻窗口间隔中位约 7 小时，
> 没有连续 15 分钟序列，实时模式下窗口会整体跳变（界面会标出真实间隔）。
> **完整数据集是连续的**：相邻窗口正好滑动 1 步（实测重叠 95 步、最大差 0.000e+00），
> 见下节。要做"真正连续滑动"的实时演示，请指向完整数据集。

### 用完整数据集（连续滑窗，推荐用于实时演示）

完整数据集每个机场 `test` 段有 4066 帧、间隔**全部为 15 分钟**（stride=1 真滑窗）。
`blobs/` 是硬链接，**不需要复制**，直接把 `--data_dir` 指向 `processed/` 即可：

```powershell
# 建议先用完整 train 段重新拟合归一化参数（只读 train，避免泄漏）
python scripts/fit_bounds.py --data_dir "<数据集>\snapshots\<rev>\processed" --out weights/bounds_full.json

# 起服务（4 机场 test 共 16264 窗口；--limit 可按机场截断，便于演示）
python -m aic.web --data_dir "<数据集>\snapshots\<rev>\processed" `
    --split test --checkpoint weights/risk_best.pth --bounds weights/bounds_full.json `
    --limit 1200 --port 8848

# 实时模式：此时"观测间隔"恒为 15 min，窗口每次平滑滑动一格
#   http://127.0.0.1:8848/?mode=live&icao=ZBAA
```

### 15 分钟流式演示（推荐参数）

`--live-rate` 是**每条观测的间隔秒数**，不是"帧率"：

| `--live-rate` | 含义 | 用途 |
|---|---|---|
| `900` | **1:1 真实节奏**（15 分钟一条观测） | 真实时间演示，看"提前量" |
| `900` 以下 | 调度压缩 N×，界面明示压缩比 | 录屏，几十秒演完一次过程 |

```powershell
# 录屏用：压缩 30 倍（30 秒一条观测），从危险事件前 12 条观测开始
python -m aic.web --data_dir $FULL --split test --checkpoint weights/risk_best.pth `
    --bounds weights/bounds_full.json --limit 1200 `
    --live-rate 30 --live-icao ZBAD --live-from 400 --port 8848

# 真实节奏（1:1）：不会扑空，但每 15 分钟才推一条
python -m aic.web --data_dir $FULL ... --live-rate 900 --live-icao ZBAD --live-from 400
```

`--live-from N` 从机场内第 N 帧开始，配合下面的危险事件坐标使用。
建议每次只载入一个机场（`--live-icao` + `--limit`），减少首次预热时间。

**危险事件坐标**（完整数据集 test 段，`i` = 机场内序号）：

| 机场 | 危险事件起始帧 | 时刻 | 主要触发 |
|---|---|---|---|
| ZBAA | `i=454, 508, 551, 892, 935, 988, 1030` | 10-23 ~ 10-29 | 侧风 19~29 m/s、风速 30 m/s、能见度 1.56 mi |
| ZBAD | `i=412, 455, 508, 551, 603, 838` | 10-22 ~ 10-27 | 侧风 24~29 m/s、风速 30 m/s |
| ZSPD | `i=25, 263, 313, 359, 409, 1082` | 10-18 ~ 10-29 | 侧风 33~34 m/s、风速 35 m/s |

演示起点取"危险帧 - 12"即可看到风险抬升的完整过程（12 条观测 × 15 min = 3 小时）。
例如 ZBAD：`--live-from 400` → 12 条观测后到达 `i=412` 的危险峰。

完整数据集 ZBAA test 的危险帧位置（规则口径，共 37 个）：`i=454, 508, 551, 892, 935, 988, 1030 …`
（`i` 是机场内序号，可直接用于深链 `?icao=ZBAA&i=892`）

> ⚠️ **看板必须用 `python` 启动。** 本机 `py` 指向 3.14 且**没有 torch**，
> 实测可用的是 `python`（3.11.9 + numpy 2.4.1 + torch 2.14.0+cpu）。
> 看板只用标准库 `http.server`，**不引入任何新依赖**，断网可跑。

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
归一化 + 标签）。`LiveStreamSource` **已实现**（96 步环形缓冲 + 滑动窗口 + 攒帧，
归一化与阈值口径复用 `NpyWindowSource`），看板的实时模式直接架在它上面 ——
接入外部实时报文时只需替换 `push()` 的调用方，上层无需改动。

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
| 实时流接入 | `LiveStreamSource` | **已实现**（环形缓冲 + 滑动窗口 + 攒帧），看板实时模式已接通 |
| 实时报文源 | `LiveStreamSource.push()` 的调用方 | 未实现（当前由历史观测按到达节奏驱动） |
| 跑道级预测 | `Predictor` 子类 | 未实现（需另训模型） |
| 预训练链路（掩码重建 / 对比学习 / SoftDTW） | — | **不在本系统范围** |
| Web 看板 | `aic/web/` | **已实现**（深色控制台风、四面板、双口径、回放 + 实时双模式）；设计基线见 `docs/UI设计.md` |
| 跑道方位角核实 | `aic/data/runway_heading.py` | 表中磁差为 0，跑道下标与编号的对应关系为**假定值**，上生产前须按 AIP 核实（看板已在界面内标注） |

---

## 参考

- 论文：Li X, Huang Y, Fang Q, Yang Y, Zhao C, Cai K. *AeroWF: A Geometric
  Spectral-Temporal Dual-Stream Learning Framework for Aerodrome Weather
  Forecasting.* KDD '26. DOI: 10.1145/3770855.3817822
- 开源代码：https://github.com/MKC-Lab/AeroWF
- 来源与授权：[NOTICE.md](NOTICE.md)
- 开发方案：见工作区上级目录的 `文档/开发方案.md`

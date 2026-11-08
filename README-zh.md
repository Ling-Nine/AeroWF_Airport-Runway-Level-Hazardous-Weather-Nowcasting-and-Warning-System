# AeroWF：面向机场天气预报的几何感知谱时双流学习

## 概述

AeroWF 是一种新颖的几何感知谱时双流学习框架，旨在实现准确可靠的机场天气预报。该框架解决了机场气象数据中固有的多尺度动力学和结构异质性挑战，这些数据涉及可变数量的跑道、高频传感器流和低频环境背景。

## 主要贡献

1. **宏观上下文注入**：一个模块，将瞬态的微尺度传感器观测显式地锚定在缓变的宏观气象报告（METAR）中，确保跨时间尺度的物理一致性。
2. **谱时双流编码器**：通过以下方式解耦瞬态时间模式和全局频谱周期性：
   - 基于 Transformer 的时间分支，用于捕捉时间动态
   - 复值频域分支，用于捕捉频谱周期性
3. **结构自适应层次聚合器**：通过双向交互统一可变基数的跑道观测，无需依赖预定义的拓扑假设。
4. **几何一致预训练**：结合混合掩码重建与内在度量对齐，确保学习到的表示既保留局部保真度，又保留天气演化的底层流形结构。

## 模型架构

AeroWF 包含四个主要组件：

1. **时间分支**：基于 Transformer 的编码器，捕捉传感器观测中的短期动态。
2. **频谱分支**：基于复值 FFT 的编码器（FreTS），捕捉长期周期性。
3. **上下文注入**：用于跨尺度一致性的 METAR 集成模块。
4. **层次聚合器**：结构自适应 GNN，统一可变基数的跑道数据。

双流设计使模型能够学习瞬态模式和周期性模式的解耦表示，然后融合用于下游任务。

代码实现位于 `models/AirFM/`：`unified_model.py` 是主模型类 `UnifiedSeries2Vec`，`encoders/` 存放时间、FreTS、位置和 METAR 编码器，`fusion/` 存放双流融合。

## 数据集

使用同一套四机场数据集的两个版本，均位于
`datasets--1yunyi--AeroWF/snapshots/<revision>/` 下：

| 版本 | 目录 | 机场 | 每机场窗口数（训练 / 验证 / 测试） | 窗口总数 | 跑道数 | 时间步 | 特征数 |
|---|---|---|---|---|---|---|---|
| **Aero-Pre2020**（预训练） | `processed_2020/` | ZBAA, ZSPD, ZSSS | 32,638 / 6,994 / 6,994 | 139,878 | 2-4 | 96 | 11 |
| **Aero-Task**（下游任务） | `processed/` | ZBAA, ZBAD, ZSPD, ZSSS | 18,970 / 4,065 / 4,066 | 108,404 | 2-4 | 96 | 11 |

合计 **248,282 个窗口**，4 个机场，11 个跑道通道，采样间隔 15 分钟（96 步 = 24 小时输入窗口）。

- 跑道数是真正可变的，并按机场保留：ZSSS 2 条，ZBAA 3 条，ZBAD 4 条，ZSPD 4 条。
- ZBAD 只出现在 Aero-Task 中，在 Aero-Pre2020 里被有意剔除，以便作为小样本迁移协议中的未见机场。

**数据格式**：每个机场一个 `<AIRPORT>_train.npy`，但它是一个 pickle 字典，**内含全部三个划分**——`{train,val,test}_runway`，形状 `(N, num_runways, 96, 11)`，另有 `{split}_exo_categorical`、`{split}_exo_continuous`、`{split}_weather_label`、`{split}_timestamps`，以及元数据键（`num_runways`、`window_size`、`stride`、`runway_feature_names`、`class_weights`、`graph_structure` 等）。划分在字典里，不在文件名里。跑道数值是原始物理单位（未做 Min-Max），归一化由调用方负责。

`subset/` 下另附一套小样本子集（每机场 500 / 100 / 100 个窗口），用于快速冒烟测试：`subset/finetune/` 对应 4 个下游机场，`subset/pre_train/` 对应 3 个预训练机场。

## 项目结构

```
AeroWF/
├── run.bat                                 # 一条命令跑完整训练
├── aerowf/                                 # 本地实验框架
│   ├── config.py                           # 组装模型/训练器读取的 config
│   ├── train.py                            # 训练入口（单阶段）
│   ├── run_overnight.py                    # 无人值守多阶段运行（论文协议）
│   ├── two_stage.py                        # 论文 5.1 节两阶段协议，一条命令
│   ├── imputation.py                       # 论文 5.2 节传感器可靠性协议（库函数）
│   ├── metrics.py                          # Focal Loss、CSI、逐 horizon 预报指标
│   ├── fewshot.py                          # 论文 5.5 节向 ZBAD 的小样本迁移
│   ├── evaluate_forecast.py                # persistence / climatology 参照
│   ├── evaluate_supervised.py              # 按机场、按类别的拆分评测
│   ├── gates.py                            # 只读诊断闸门
│   ├── gates.json                          # 闸门结果
│   ├── diagnose_imputation.py              # 一次性插补诊断
│   └── data/                               # 数据集 -> 批次契约 的适配层
│       ├── schema.py                       # 发布版 .npy 文件的读取器
│       ├── loaders.py                      # 分机场 loader + 子集/划分处理
│       ├── dataset.py                      # 基于窗口契约的 torch Dataset
│       ├── batching.py                     # 可变跑道基数的 collate
│       ├── forecast.py                     # 预报窗口与 horizon
│       ├── labels.py                       # 二分类 Good-vs-Adverse 标签
│       └── scaling.py                      # 逐通道 Min-Max 归一化
├── models/
│   ├── AirFM/                              # AeroWF 模型实现
│   │   ├── unified_model.py                # 主模型（UnifiedSeries2Vec）
│   │   ├── unified_trainer.py              # 训练器类（训练/评测循环）
│   │   ├── HierarchicalGNN.py              # 层次聚合器
│   │   ├── Attention.py                    # 注意力模块
│   │   ├── fft_filter.py                   # FFT 工具
│   │   ├── loss.py                         # 损失函数
│   │   ├── masked.py                       # 掩码工具
│   │   ├── physics_distance.py             # 距离度量
│   │   ├── soft_dtw_cuda.py                # Soft-DTW 实现
│   │   ├── encoders/
│   │   │   ├── exogenous_encoder.py        # METAR 编码器
│   │   │   ├── frets_encoder.py            # 频谱分支
│   │   │   ├── positional_encoding.py      # 位置编码
│   │   │   └── transformer_encoder.py      # 时间分支
│   │   └── fusion/
│   │       └── dual_stream_fusion.py       # 融合策略
│   ├── model_factory.py                    # 上游遗留（见下方说明）
│   ├── optimizers.py                       # 上游遗留
│   └── unified_runner.py                   # 上游遗留
├── utils/                                  # 上游遗留（args、analysis、通用工具）
├── main.py                                 # 上游遗留入口
├── subset/                                 # 小样本子集
│   ├── finetune/                           # 4 个下游机场
│   └── pre_train/                          # 3 个预训练机场
├── datasets--1yunyi--AeroWF/               # HuggingFace 数据集缓存
│   ├── blobs/
│   ├── refs/
│   └── snapshots/<revision>/
│       ├── processed/                      # Aero-Task（4 机场）
│       └── processed_2020/                 # Aero-Pre2020（3 机场）
├── Results/                                # 训练产物根目录
├── README.md                               # 英文版
├── README-zh.md                            # 本文件
└── .gitignore
```

**关于上游遗留文件**：`main.py`、`utils/`、`models/model_factory.py`、`models/optimizers.py`、`models/unified_runner.py` 是原仓库的文件，为备查而保留，**不属于当前流水线**：`main.py` 引用的 `Dataset.multi_airport_dataset` 在本目录中不存在，因此无法运行。`aerowf/train.py` 有意绕开 `unified_runner.unified_train`，直接驱动 `UnifiedSeries2Vec` + `UnifiedTrainer`——后者会从单个 batch 的 `max(labels)` 推断分类头宽度，且其 tuple-loader 分支会丢掉节点掩码和两个外生字典。

## 安装

需要 **Python 3.8** 与 CUDA 版 PyTorch（`Results/` 中的各次运行均由 `py -3.8` 在 CUDA 上完成）。

```bash
pip install torch torchvision torchaudio
pip install numpy scipy scikit-learn numba tqdm tensorboard
```

实际被活代码路径（`aerowf/` + `models/AirFM/`）导入的第三方库：`torch`、`numpy`、`scipy`（`scipy.signal`）、`scikit-learn`、`numba`（Soft-DTW 的 CUDA kernel）、`tqdm`、`torch.utils.tensorboard`。

## 快速开始

### 1. 完整训练（论文协议）

论文的两阶段协议及其下游任务是一条无人值守命令。`run.bat` 用它包装了随仓库提供的数据路径：

```bash
py -3.8 aerowf/run_overnight.py --pre-dir "datasets--1yunyi--AeroWF/snapshots/24b4dcb1a55dc82b866a1ff13e103f47d9714115/processed_2020" --task-dir "datasets--1yunyi--AeroWF/snapshots/24b4dcb1a55dc82b866a1ff13e103f47d9714115/processed" --device cuda
```

阶段顺序：`pretrain`（在 Aero-Pre2020 上统一预训练）→ `imputation`（论文的 Rand 25/50/75% + Feature 协议）→ `forecast` → `supervised`（Focal Loss 的 Good-vs-Adverse 二分类）→ `impute_adapt`。每个阶段在独立子进程中运行并各自写日志；若其 `metrics.json` 已存在则跳过；中断后可从最新 checkpoint 续跑。加 `--dry-run` 只打印计划不训练，加 `--summarize-only` 重建 `summary.md`。

### 2. 单个阶段

```bash
py -3.8 aerowf/train.py --data-dir "datasets--1yunyi--AeroWF/snapshots/24b4dcb1a55dc82b866a1ff13e103f47d9714115/processed" --task-type supervised --epochs 20 --device cuda
```

`--task-type` 取值：`unified_pretrain`、`masked_recon`、`forecast`、`supervised`。常用参数：`--finetune-from <ckpt>`（只热启动权重）、`--resume <ckpt>`、`--limit N`、`--no-exo`（彻底关闭 METAR 注入）、`--airports ZBAA,ZBAD,ZSPD,ZSSS`、`--out-dir Results/<run>`。

### 3. 评测与诊断

```bash
py -3.8 aerowf/evaluate_forecast.py   --run-dir Results/forecast_resid --task-dir <task-dir> --device cuda
py -3.8 aerowf/evaluate_supervised.py --run-dir Results/fixrun        --task-dir <task-dir> --device cuda
py -3.8 aerowf/gates.py               --run-dir Results/overnight     --task-dir <task-dir> --device cuda
py -3.8 aerowf/fewshot.py             --pre-dir <pre-dir> --task-dir <task-dir> --target ZBAD
```

`--run-dir` 指向一个已完成的运行目录（脚本会读取它的 `checkpoints/` 和 `config.json`）；`--checkpoint` 可显式指定权重。`evaluate_forecast.py` 会同时给出 persistence 与 climatology 参照，这正是预报 MAE/RMSE 数字可被判断的原因。`gates.py` 对现有 checkpoint 只读，结果写入 `aerowf/gates.json`。

`aerowf/imputation.py` 是论文 5.2 节协议的库实现（`evaluate_imputation`），不是命令行脚本——它由 `run_overnight.py` 作为第 2 阶段调用。

## 训练产物（`Results/`）

每次运行写入 `<out-dir>/checkpoints/{best_model.pth,checkpoint_epoch_*.pth}`，并在同级目录写 `config.json`、`metrics.json`、`scaler.json`。

| 目录 | 内容 |
|---|---|
| `Results/overnight/` | 论文协议的完整运行：上述五个阶段，各自带 `metrics.json`，另有 `logs/*.log` 与 `summary.md` |
| `Results/forecast_resid/` | 仅预报头的重训，改为 persistence 上的残差（30 epoch 中第 15 轮早停） |
| `Results/fixrun/`、`Results/fixrun_noexo/` | 有/无 METAR 注入的监督微调对照组 |
| `Results/fixnoexo_800/`、`Results/fixnoexo_3000/` | 小样本监督运行（样本量见各自 `config.json` 的 `loader_sizes`） |
| `Results/thresh_eval/` | 阈值拟合评测；无 checkpoint |

## 性能

实测数字都在 `Results/` 的各次运行里：每个阶段的 `metrics.json` 存有各自的指标表，`Results/forecast_resid/baselines.json` 与 `Results/overnight/summary.md` 存有参照点，`aerowf/gates.json` 存有诊断闸门结果。

## 许可证

本项目采用 MIT 许可证授权 - 详见 LICENSE 文件。

## 致谢

我们感谢四大国际机场枢纽（ZBAA、ZBAD、ZSPD、ZSSS）为本研究提供气象数据。

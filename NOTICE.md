# 来源与授权说明

## 一、技术基座

本系统的模型架构（宏观上下文注入、谱—时双流编码器、结构自适应层次聚合器、
双流融合）来自以下已发表工作：

> Xinyu Li, Yunyi Huang, Quan Fang, Yang Yang, Can Zhao, Kaiquan Cai.
> **AeroWF: A Geometric Spectral-Temporal Dual-Stream Learning Framework for
> Aerodrome Weather Forecasting.** KDD '26.
> DOI: 10.1145/3770855.3817822
> 开源代码: https://github.com/MKC-Lab/AeroWF
> 数据与代码存档: https://doi.org/10.5281/zenodo.20423121

原项目采用 MIT 许可证。本仓库对其架构模块采取**逐字移植**（仅调整文件组织，
不修改计算逻辑），移植范围与对应关系记录在 `aic/models/blocks/__init__.py` 顶部。

**使用前请确认已取得原作者的书面授权**，并把授权书作为佐证材料提交。
参赛材料中须按规范标注原始出处。

## 二、本仓库自有的部分

以下内容为在本系统内自主实现，非移植自上述工作：

| 模块 | 内容 |
|---|---|
| `aic/data/source.py` | 数据输入接口（`WindowSource` 抽象 + `.npy` 实现 + 实时流预留） |
| `aic/data/risk_labels.py` | 基于业务阈值的风险三级标签体系 |
| `aic/data/runway_heading.py` | 跑道方位角表与跑道坐标系风分解 |
| `aic/data/preprocess.py` | 通道 Min-Max 归一化、METAR 反标准化 |
| `aic/data/schema.py` | 窗口数据契约 |
| `aic/models/aerowf.py` / `heads.py` | 主干装配与可插拔任务头 |
| `aic/inference/predictor.py` | 模型调用接口（`Predictor` 抽象 + torch 实现 + ONNX 预留） |
| `aic/inference/attribution.py` | 物理归因 |
| `aic/system/*` | 预警流水线与呈现 |
| `aic/eval/metrics.py` | CSI / FAR / POD / ECE 评估 |
| `scripts/*` | 训练与演示入口 |

## 三、数据

机场观测数据来自上述工作的公开数据集（`processed/` 与 `processed_2020/`）。
使用与再分发须遵守原作者的数据授权条款。

## 四、已知的与原实现的差异

- 本仓库**不包含预训练链路**（掩码重建、物理距离对比学习、SoftDTW）。
  系统只做「训练下游任务头」与「推理」。原实现的 SoftDTW 分支因
  `numba` 依赖与缺失的 `w1/softdtw_torch.py` 从未真正生效（详见开发方案的起点盘点）。
- 因此本系统产出的模型参数量约为 **3.18M**，低于论文报告的 4.2M —— 差额来自
  未装配的预训练组件（投影头、重建解码器、物理距离计算器），不影响前向计算结构。

# AeroWF 2.0 (AIC-Finals) 架构改进设计文档

> **状态**：方案待评审（等待用户批准后启动实操）  
> **目标**：打造具备高学术创新度、顶尖竞赛指标与工业级部署能力的民航机场天气与风险决策系统。

---

## 一、 当前初赛代码框架诊断与重构必要性

通过对 `D:\AeroWF` 根目录与 `UI部分代码/AIC_AEROWF` 的逆向审计，当前框架虽然在初赛中实现了跑通和看板展示，但在**备战全国总决赛**的严苛评审下，存在以下明显的结构性与工程性瓶颈：

| 现有问题 | 具表现象 | 潜在风险（评委/部署视角） |
| :--- | :--- | :--- |
| **代码双轨冗余** | `models/AirFM/` 与 `UI部分代码/AIC_AEROWF/model/airfm/` 存在大段重复代码，训练与推理分家 | 实验训练出的新改进难以顺畅同步到 Web 终端，极易造成权重与结构错位。 |
| **权重割裂** | 推理端必须同时加载 `risk.pth` 与 `forecast.pth`（双模型占用显存，跑两次前向） | 破坏表征统一性，显存与时延翻倍，无法体现端到端多任务学习的优越性。 |
| **预报要素残缺** | 预报头硬编码仅预测第 1、2 通道（`wind_x`, `wind_y`），能见度与云高等其他 5 大物理通道只能沿用当前值 | 评委一问“未来 2 小时的能见度突降能否预警？”系统直接露馅。 |
| **图结构过于简单** | `SimpleHierarchicalGNN` 采用简单的无权重均值池化，未利用任何跑道物理几何先验 | 缺乏航空领域的专业深度，容易被质疑为通用的盲目数据驱动模型。 |
| **损失函数与指标脱节** | 风险分类头使用通用 `FocalLoss`，而赛事核心评测标准为 `CSI`（临界成功指数） | 严重类不平衡下难以直接优化稀有极端天气，CSI 指标遇到瓶颈。 |

---

## 二、 改进后的全新模块化架构设计（AeroWF 2.0）

我们将整套项目重构为高内聚、低耦合、严谨专业的四大核心分层：

```
AeroWF/
├── configs/                            # 统一配置中心
│   ├── pretrain_default.yaml           # 几何预训练超参
│   ├── finetune_multitask.yaml         # 多任务端到端微调超参
│   └── operational_rules.json          # 跑道与气象运行阈值表
│
├── aerowf_core/                        # 核心算法与模型库（唯一事实来源，告别代码复制）
│   ├── data/                           # 统一数据适配流水线
│   │   ├── dataset.py                  # 窗口化 Dataset 与多机场缓存
│   │   ├── collate.py                  # 变基数跑道 (N_max=4) 动态掩码拼批
│   │   └── scalers.py                  # 逐通道 Min-Max 与 EMA 统计量持久化
│   │
│   ├── modules/                        # 细粒度专业可复用算子
│   │   ├── temporal_transformer.py     # 时域自注意力主干
│   │   ├── frets_spectral.py           # 复数频域 MLP 滤波分支
│   │   ├── cross_modal_attention.py    # [创新点1] 借鉴 TimeXer 的宏观 METAR 交叉注入
│   │   ├── heading_aware_gnn.py        # [创新点2] 融入跑道进近真方位角与物理拓扑的 GAT
│   │   └── fusion.py                   # 谱-时自适应门控融合层
│   │
│   ├── heads/                          # 专业任务头
│   │   ├── residual_forecast_head.py   # [创新点3] 多要素全通道物理残差预报头 (风/温/湿/压/云底)
│   │   └── risk_classification_head.py # 致灾天气风险分类头
│   │
│   ├── losses/                         # 优化目标库
│   │   ├── metric_alignment.py         # SoftDTW + 频谱内在度量对齐
│   │   └── compound_csi_loss.py        # [创新点4] 针对气象长尾的可微 Soft-CSI + Focal 复合损失
│   │
│   └── unified_model.py                # AeroWF 2.0 端到端统一大模型 (一体化骨干)
│
├── training/                           # 训练与实验流水线
│   ├── train_pretrain.py               # 阶段一：自监督几何一致预训练 (Aero-Pre2020)
│   ├── train_multitask.py              # 阶段二：端到端多任务联合微调 (Aero-Task)
│   └── evaluate_benchmark.py           # 全量基线对比与消融实验生成器
│
├── deployment/                         # 工业级推理引擎与服务
│   ├── engine.py                       # 统一推理引擎（支持 PyTorch / ONNX Runtime）
│   ├── export_onnx.py                  # 模型轻量化与 TensorRT/ONNX 导出脚本
│   └── decision_matrix.py              # [创新点5] 跑道可用度分析与最优进近跑道推荐矩阵
│
├── web_terminal/                       # AIC 实战可视化系统 (UI升级)
│   ├── server.py                       # 零依赖高性能标准库 HTTP + SSE 流式推演
│   └── static/                         # 现代化气象监控大屏前端 (态势推演 + 决策矩阵)
│
├── AIC_PROGRESS.md                     # 项目改进历程与亮点文档 (持续维护)
└── FRAMEWORK_PROPOSAL.md               # 本架构改进方案说明
```

---

## 三、 五大核心技术改进增量点

1. **增量 1：基于 TimeXer 思想的跨模态 Cross-Attention 注入**  
   * 彻底摒弃加法广播被重建抵消的缺陷，在编码器各层通过 Cross-Attention 让高频 AWOS 传感器主动感知 METAR 宏观天气系统。
2. **增量 2：融入航空几何先验的“航向感知跑道图注意力”（Heading-Aware GAT）**  
   * 将平行跑道协同、相交跑道正交等真方位角物理特性作为图先验注意力偏置矩阵 $A_{ij} = \cos(\theta_i - \theta_j)$，打破平庸的均值池化。
3. **增量 3：全要素物理残差联合预报（All-Factor Residual Forecast）**  
   * 预报头不仅预测风矢量，同时预测云底高、气温、露点和相对湿度，真正具备未来 2 小时全要素态势感知能力。
4. **增量 4：面向气象长尾的可微 Soft-CSI 强化损失**  
   * 构建可微的 Soft-CSI 损失，促使反向传播直接优化比赛与气象领域的金标准指标，预期拉升 CSI 5–10 个百分点。
5. **增量 5：一体化统一模型与跑道决策推荐闭环**  
   * 预报与风险分类合为单一权重，单次前向完成推断；前端增加“最优可用跑道放行建议”，形成完整的民航决策闭环。

---

## 四、 实施计划

* **阶段 1（经确认后启动）**：搭建 `aerowf_core/` 标准目录，将算子与模型类进行专业解耦与标准化；
* **阶段 2**：在主模型中装配 Soft-CSI 损失与 Heading-Aware GAT，完成多任务联合训练并产出突破性指标；
* **阶段 3**：重塑 `web_terminal/`，打通新模型与跑道推荐决策闭环，准备总决赛答辩演示。

*(本方案待用户审查与明确授权后，立即推进代码实操)*

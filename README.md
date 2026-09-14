# AIC_AEROWF
AeroWF/
├── main.py                    ← 总入口。解析参数 → 建数据 → 建模型 → 训练 → 存结果
├── README.md                  ← 官方说明（注意：里面的路径已过时，写的是 processed/）
├── FIXES.md                   ← 【新增】我这次的修复说明
├── .gitignore                 ← 忽略规则（有坑，见上）
│
├── Dataset/                   ← 【新增】之前完全缺失，导致启动即崩
│   ├── __init__.py
│   └── multi_airport_dataset.py   ← 读 npy、padding 到 N_max=4、生成 node_mask、
│                                    逐通道 Min-Max 归一化、输出 6 元组 batch
│
├── models/
│   ├── unified_runner.py      ← 训练总调度。建模型、建 Trainer、跑训练、存结果
│   ├── model_factory.py       ← 按配置造模型（另一条入口，main.py 没走这条）
│   ├── optimizers.py          ← 优化器定义
│   └── AirFM/                 ← 模型核心实现
│       ├── unified_model.py       ← ★ 主模型 UnifiedSeries2Vec，把所有模块串起来
│       ├── unified_trainer.py     ← ★ 训练循环。四种训练模式 + 评估 + 存权重
│       ├── HierarchicalGNN.py     ← 分层聚合器（论文模块 ③）
│       │                            自底向上带掩码聚合 → 自顶向下广播回每条跑道
│       ├── Attention.py           ← 注意力模块
│       ├── fft_filter.py          ← FFT 工具
│       ├── masked.py              ← 混合掩码生成 + 重建解码器
│       ├── physics_distance.py    ← 计算 SoftDTW / 频谱距离，作为对比学习的"标准答案"
│       ├── soft_dtw_cuda.py       ← SoftDTW 实现（依赖 numba）
│       ├── loss.py                ← 损失函数
│       ├── encoders/
│       │   ├── transformer_encoder.py  ← 时域流（论文模块 ② 的一半）
│       │   ├── frets_encoder.py        ← 频域流（FreTS，复数 FFT）
│       │   ├── exogenous_encoder.py    ← METAR 编码器（论文模块 ① 宏观上下文注入）
│       │   └── positional_encoding.py  ← 位置编码
│       └── fusion/
│           └── dual_stream_fusion.py   ← 双流融合（论文模块 ④）
│
├── utils/
│   ├── args.py                ← 命令行参数定义（所有可调超参都在这）
│   ├── utils.py               ← 杂项工具（日志、设备等）
│   └── analysis.py            ← 指标计算（F1、precision/recall 等）
│
└── subset/                    ← 仓库自带的小样本数据（每个机场 500 条）
    ├── pre_train/             ← 预训练用：ZBAA / ZSPD / ZSSS（3 个机场）
    └── finetune/              ← 下游任务用：ZBAA / ZBAD / ZSPD / ZSSS（4 个机场）

# 代码修复说明（让 AeroWF 能跑起来）

> 目标：修复从 GitHub 拉下来的代码，使其能在本机跑通。
> 原始状态：`python main.py` 立刻崩在 `ModuleNotFoundError: No module named 'Dataset'`。
> 修复后状态：`python main.py --use_multi_airport ...` **完整跑通 train/val/test 三段**，退出码 0，并产出可加载的 `best_model.pth`。

---

## 一、修复的问题清单

### 1. 缺失的 `Dataset` 模块（致命，直接导致无法启动）

`main.py:22` 引用 `from Dataset.multi_airport_dataset import create_multi_airport_loaders`，
但仓库里**根本没有 `Dataset/` 目录**（`git ls-files` 已确认）。

**新增**
- `Dataset/__init__.py`
- `Dataset/multi_airport_dataset.py`

该模块负责：
- 读取 `*.npy` 数据字典
- 把 2 / 3 / 4 条跑道统一 padding 到 `N_max=4`，并生成 `node_mask`
- 按官方 loader 的规格对跑道通道做 **Min-Max 归一化**（只统计真实节点，padding 槽位置零）
- 输出 `models/AirFM/unified_trainer.py::_parse_batch` 期望的 **6 元组**
  `(X, y, node_mask, exo_cat, exo_cont, meta)`

同时兼容两种磁盘布局：
- 平铺：`<data_dir>/ZBAA_train.npy`
- 子目录：`<data_dir>/ZBAA/ZBAA_train.npy`

并支持一种**关键的真实情况**：官方发布的全量文件把 train/val/test **三个 split 都存在同一个 `*_train.npy` 里**
（键名 `train_*` / `val_*` / `test_*`），不存在独立的 `*_val.npy`。loader 已按此处理。

### 2. 没有做归一化 → 损失爆炸到 1.6e7（致命，训练不可能收敛）

原始跑道特征**未归一化**，其中 `cloud_base` 最大约 **2.1e4**。
实测：一个输出全 0 的 decoder 其 MSE 就有 **1.7e7**，与首次前向观测到的 `loss=16253026` 完全吻合。

按官方 loader 规格补上逐通道 Min-Max（`clip` 到 `[0,1]`，bounds **只从 train 推导**并复用到 val/test）
之后，同样的前向 loss 降到 **8.64**。

### 3. `exo_config` 从未被设置 → 论文核心模块被静默关闭（严重）

`UnifiedSeries2Vec.__init__` 读取 `config['exo_config']`，缺失时 `use_exogenous=False`，
于是**"宏观上下文注入"（METAR）整条分支被跳过**——训练出来的权重里连 `exo_encoder` 都没有。

已修复：`models/unified_runner.py` 在拿到 train_loader 后自动从数据集元信息派生 `exo_config`。
修复后权重中确认包含 `exo_encoder.*`（共 212 个张量）。

### 4. `num_labels` 取自单个 batch → 可能越界崩溃（严重）

原实现 `int(max(train_label)) + 1` 只看**当前 batch**。
若某 batch 恰好只有 label 2，分类头就只有 3 个输出，之后遇到 label 17 会直接越界。

已修复：改为按**全量训练集**推导，并优先采用数据集声明的 `num_weather_classes`。
同时把单机场模式的 `problem` 置为 `multi_airport`，避免结果文件名退化成 `unknown_results.txt`。

### 5. `test_loader=None` 时崩溃（中等）

无测试集时 `unified_runner` 仍无条件调用 `evaluate_reconstruction(test_loader)`，
抛 `TypeError: 'NoneType' object is not iterable`。

已修复：`test_loader` 为 `None` 时跳过评估并给出明确提示（`pretrain` 分支同样处理）。

### 6. 无验证集时永远不保存权重（中等）

`best_model.pth` 只在 `_check_best(val_metrics)` 返回 True 时写出，
而没有验证集时 `val_metrics` 为空，**训练成功但拿不到任何权重** → 后续 ONNX 导出和推理都无从谈起。

已修复：训练结束时若 `best_model.pth` 不存在，则兜底保存最后一轮权重。

### 7. CLI 缺参数（轻微）

- `--num_workers`：loader 支持但 argparse 未暴露
- `--max_samples_per_airport`：全量文件单个 200–800 MB，需要一个快速跑通的口子

已补上，并把 `--airport_list` / `--max_samples_per_airport` 透传给 loader。

---

## 二、改动文件一览

| 文件 | 类型 | 说明 |
|---|---|---|
| `Dataset/__init__.py` | **新增** | 恢复包导入 |
| `Dataset/multi_airport_dataset.py` | **新增** | 数据加载 / padding / 归一化 / 6 元组构造 |
| `models/unified_runner.py` | 修改 | 派生 `exo_config`；修正 `num_labels`；`test_loader` 空值保护；结果文件命名 |
| `models/AirFM/unified_trainer.py` | 修改 | 无验证集时兜底保存权重；`test_loader` 空值保护 |
| `utils/args.py` | 修改 | 新增 `--num_workers`、`--max_samples_per_airport` |
| `main.py` | 修改 | 向 loader 透传 `airport_list` 与 `max_samples_per_airport` |

模型结构本身、损失函数、训练逻辑**未做任何改动**。

---

## 三、如何运行

### 快速验证（用仓库自带小样本，约 5 分钟，CPU 可跑）

```bash
python main.py --use_multi_airport \
  --data_dir "D:\AIC-CODE\AeroWF\subset\pre_train" \
  --task_type masked_recon --epochs 2 --batch_size 8 --gpu -1
```

实测结果（CPU）：train loss 2.4965 → 0.5884，val loss 1.0048 → 0.3382，test recon MSE **0.3249**。

### 用全量数据集（需要 GPU）

```bash
python main.py --use_multi_airport \
  --data_dir "<HF 缓存>/processed" \
  --task_type masked_recon --epochs 100 --batch_size 32 --gpu 0
```

全量数据四个机场共约 1.5 GB。本机为 CPU-only，实测一个 epoch 约 1.7 小时，建议在 GPU 上跑。
若只想快速跑通全量文件的读取链路，可加 `--max_samples_per_airport 2000`。

### 其他任务类型

```bash
python main.py --use_multi_airport --data_dir <dir> --task_type unified_pretrain \
  --lambda_recon 1.0 --lambda_contrast 1.0
```

---

## 四、验证结果

```
1. Dataset 包可导入                     PASS
2. 产出并加载 best_model.pth            PASS（含 exo_encoder，分类头 21 类）
3. 变基数跑道保真 (2/3/4)               PASS（4 跑道 ZBAD 触发了 padding 路径）
4. 归一化：真实节点落在 [0,1]、padding 为 0   PASS
5. batch 契约匹配 _parse_batch(6 元组)   PASS
6. exo_config 派生，METAR 注入开启       PASS（4,260,897 参数，与论文 4.2M 一致）
7. 权重可干净载入新模型                   PASS（missing 0 / unexpected 0）
```

---

## 五、注意事项

1. **`exo_continuous` 存的已经是物理量**，不是标准化值（实测能见度 1.5–6.2 miles、云高 1623–10000 ft）。
   官方 README 的 `exo_scaler` 反标准化公式是在此基础上再换算，不要在 UI 里重复反标准化。
2. **`gust_speed` 字段实测恒为 0**，是无效字段；阵风信息请用 `has_gust`，或自行由风速变化率构造阵风因子。
3. **分类任务的真实词表很小**：全量数据 `weather_code_id` 只出现 {2 晴好, 9 雨, 16 轻雾, 17 霾}
   （2020 子集另含 12 雪、15 雾）。`num_weather_classes=21` 是词表容量，不代表 21 类都有样本。
4. **8 GB 显存建议** `--batch_size 16~32`：`unified_pretrain` 含 `torch.cdist` 的 O(B²) 成对距离与 SoftDTW，是显存瓶颈。
5. 全量数据文件用 `allow_pickle=True` 加载，**只应加载可信来源**。

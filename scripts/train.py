"""训练脚本 —— 用论文架构训练跑道级风险分级模型。

    python scripts/train.py --data_dir subset/finetune --epochs 20 --batch_size 16

产出（默认落在 `weights/`）：

    risk_best.pth          最优权重（结构由文件内 config 决定，推理端无需传参）
    bounds.json            通道 Min-Max 归一化参数（验证/测试集必须复用它）
    thresholds.json        风险分级阈值表（供评审复核）
    train_log.json         逐轮指标

## 两条纪律

1. **归一化 bounds 只从训练集拟合**，验证/测试集复用同一份，
   否则测试集信息会泄漏进统计量，指标虚高。
2. **CSI 必须与 FAR 一起报**。CSI 忽略真负例，可以靠"多报警"刷高。

## 长尾

危险天气是稀有类。脚本默认按训练集类别频率的**倒数**加权（`--class_weights auto`），
因为数据里 21 个天气码只有 4~6 个出现过，危险类样本可能只有几十个。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import List

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from aic.config import RISK_LEVELS, AeroWFConfig
from aic.data import NpyWindowSource
from aic.eval import classification_report, format_report
from aic.models import AeroWF


class RiskWindowDataset(Dataset):
    """把 Window 包成 torch Dataset。只取模型需要的部分。"""

    def __init__(self, source: NpyWindowSource):
        self.source = source
        self.cat_keys = sorted(source.exo_config.get("categorical", {}).keys())
        self.cont_keys = list(source.exo_config.get("continuous", []))

    def __len__(self) -> int:
        return len(self.source)

    def __getitem__(self, i: int):
        w = self.source[i]
        x = torch.from_numpy(w.runway)
        node_mask = torch.from_numpy(w.node_mask)
        cat = torch.tensor([int(w.exo_categorical.get(k, 0)) for k in self.cat_keys], dtype=torch.long)
        cont = torch.tensor([float(w.exo_continuous.get(k, 0.0)) for k in self.cont_keys],
                            dtype=torch.float32)
        y = torch.tensor(int(w.risk_level), dtype=torch.long)
        # 返回 list，默认 collate 会把 cat/cont 堆成 (B, K)
        return x, node_mask, cat, cont, y


def make_collate(cat_keys: List[str], cont_keys: List[str]):
    def collate(batch):
        xs, masks, cats, conts, ys = zip(*batch)
        return (
            torch.stack(xs, 0),
            torch.stack(masks, 0),
            {k: torch.stack([c[i] for c in cats], 0) for i, k in enumerate(cat_keys)},
            {k: torch.stack([c[i] for c in conts], 0) for i, k in enumerate(cont_keys)},
            torch.stack(ys, 0),
        )
    return collate


@torch.no_grad()
def evaluate(model, loader, device, num_classes: int) -> dict:
    model.eval()
    ys, ps, probs = [], [], []
    for x, node_mask, cat, cont, y in loader:
        logits = model(x.to(device), task="risk",
                       exo_categorical={k: v.to(device) for k, v in cat.items()},
                       exo_continuous={k: v.to(device) for k, v in cont.items()},
                       node_mask=node_mask.to(device))
        p = torch.softmax(logits, dim=-1)
        ys.extend(y.tolist())
        ps.extend(p.argmax(-1).cpu().tolist())
        probs.append(p.cpu().numpy())
    probs_np = np.concatenate(probs, 0) if probs else np.zeros((0, num_classes))
    return classification_report(ys, ps, probs_np, num_classes=num_classes,
                                class_names=RISK_LEVELS, danger_class=2)


def main():
    ap = argparse.ArgumentParser(description="训练跑道级风险分级模型")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", default="weights")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=16,
                    help="训练批大小必须 >= 2（编码器里有 BatchNorm）")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--max_samples_per_airport", type=int, default=0)
    ap.add_argument("--class_weights", default="auto", choices=["auto", "none"])
    ap.add_argument("--select_by", default="f1_macro",
                    choices=["f1_macro", "danger_csi", "accuracy"],
                    help="按哪个验证指标选最优权重。默认 f1_macro（全样本口径）；"
                         "danger_csi 虽更贴近业务，但在验证集危险样本极少时是噪声选择")
    ap.add_argument("--save_every", type=int, default=1,
                    help="每 N 轮覆盖写一次 last.pth（断点续训用）。全量数据一轮很久，"
                         "设为 1 保证中断时最多丢一轮")
    ap.add_argument("--resume", action="store_true",
                    help="从 <out_dir>/last.pth 续训（恢复模型/优化器/调度器/最优分数/轮次）")
    ap.add_argument("--log_file", default="",
                    help="同时把终端输出追加写入该文件（便于长训练后台跑）")
    args = ap.parse_args()

    # ---- 可选：把输出同时写进日志文件（长训练必备，终端滚没了还能回看）----
    if args.log_file:
        os.makedirs(os.path.dirname(os.path.abspath(args.log_file)) or ".", exist_ok=True)
        logf = open(args.log_file, "a", encoding="utf-8")

        class _Tee:
            def write(self, s):
                sys.__stdout__.write(s)
                logf.write(s)
                logf.flush()

            def flush(self):
                sys.__stdout__.flush()
                logf.flush()

        sys.stdout = _Tee()
        print(f"\n{'='*78}\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] 本次运行开始\n{'='*78}")

    if args.batch_size < 2:
        ap.error("--batch_size 至少为 2：编码器 downsample 里有 BatchNorm1d，批为 1 会报错")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    os.makedirs(args.out_dir, exist_ok=True)

    print("=" * 78)
    print("加载数据")
    print("=" * 78)
    n_cap = args.max_samples_per_airport
    train_src = NpyWindowSource(args.data_dir, split="train", N_max=4,
                                max_samples_per_airport=n_cap, verbose=True)
    # 验证集复用训练集的 bounds —— 不能各自拟合，否则统计量不一致
    val_src = NpyWindowSource(args.data_dir, split="val", N_max=4,
                              max_samples_per_airport=n_cap,
                              bounds=train_src.normalizer, verbose=True)

    print()
    print(json.dumps(train_src.describe()["risk_distribution"], ensure_ascii=False))
    print(json.dumps(val_src.describe()["risk_distribution"], ensure_ascii=False))

    # ---- 验证集稀有类告警 ----
    # 危险天气在真实数据里本就稀有。若验证集里某类样本太少，该类指标（尤其 CSI）
    # 的粒度会粗到不可用：n 个正例时 CSI 的最小变化步长就是 1/n。
    val_counts = val_src.describe()["risk_distribution"].get("counts", {})
    sparse = {k: v for k, v in val_counts.items() if v < 10}
    if sparse:
        print()
        print("⚠️  验证集稀有类告警： " + "，".join(f"{k} 仅 {v} 个样本" for k, v in sparse.items()))
        print("    这些类的 CSI/FAR 粒度约 1/n，几乎不携带信息，不要单独引用；")
        print("    主结论请用宏 F1 与受限/正常类指标，或改用全量数据。")

    cfg: AeroWFConfig = train_src.model_config()
    model = AeroWF(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n模型参数量 {n_params:,}（{n_params/1e6:.2f}M）")

    cat_keys = sorted(train_src.exo_config.get("categorical", {}).keys())
    cont_keys = list(train_src.exo_config.get("continuous", []))
    collate = make_collate(cat_keys, cont_keys)

    train_loader = DataLoader(RiskWindowDataset(train_src), batch_size=args.batch_size,
                              shuffle=True, collate_fn=collate, drop_last=False)
    val_loader = DataLoader(RiskWindowDataset(val_src), batch_size=args.batch_size,
                            shuffle=False, collate_fn=collate)

    # ---- 类权重：长尾补偿 ----
    if args.class_weights == "auto":
        counts = np.zeros(cfg.num_risk_classes, dtype=float)
        for w in train_src:
            if 0 <= w.risk_level < cfg.num_risk_classes:
                counts[w.risk_level] += 1
        present = counts > 0
        weights = np.ones(cfg.num_risk_classes, dtype=np.float32)
        if present.sum() > 0:
            inv = np.zeros_like(counts)
            inv[present] = counts[present].sum() / (present.sum() * counts[present])
            weights = inv.astype(np.float32)
        print(f"\n类别样本数 {counts.tolist()}")
        print(f"类权重     {[round(float(x),4) for x in weights.tolist()]}")
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))
    else:
        criterion = nn.CrossEntropyLoss()

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.epochs)

    best_score, best_epoch, log = -1.0, -1, []
    ckpt_path = os.path.join(args.out_dir, "risk_best.pth")
    last_path = os.path.join(args.out_dir, "last.pth")
    start_epoch = 1

    # ---- 断点续训 ----
    if args.resume:
        if not os.path.isfile(last_path):
            print(f"\n⚠ --resume 指定了，但 {last_path} 不存在 —— 从头开始训练。")
        else:
            try:
                ck = torch.load(last_path, map_location="cpu", weights_only=False)
                model.load_state_dict(ck["state_dict"])
                if ck.get("optim") is not None:
                    optim.load_state_dict(ck["optim"])
                if ck.get("sched") is not None:
                    sched.load_state_dict(ck["sched"])
                # best_epoch 统一用 1-based（与终端输出、train_log.json 一致）
                best_epoch = int(ck.get("best_epoch", -1))
                best_score = float(ck.get("best_score", -1.0))
                if best_score != best_score:      # NaN
                    best_score = -1.0
                log = list(ck.get("log", []))
                start_epoch = int(ck.get("epoch", 0)) + 1
                print(f"\n✅ 从 {last_path} 续训：已完成 {start_epoch - 1} 轮，"
                      f"最优 {args.select_by}={best_score:.4f}（第 {best_epoch} 轮）")
                if start_epoch > args.epochs:
                    print(f"   已完成轮次 {start_epoch - 1} ≥ --epochs {args.epochs}，没有需要跑的了。")
                    print(f"   要接着练就加大 --epochs，例如 --epochs {start_epoch - 1 + 20}")
                    return
            except Exception as exc:  # pragma: no cover
                print(f"\n⚠ 续训失败（{type(exc).__name__}: {exc}）—— 从头开始训练。")

    print("\n" + "=" * 78)
    if start_epoch > 1:
        print(f"继续训练：第 {start_epoch} → {args.epochs} 轮")
    else:
        print("开始训练")
    print("=" * 78)
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t0 = time.perf_counter()
        total, n_seen = 0.0, 0

        for x, node_mask, cat, cont, y in train_loader:
            logits = model(x.to(device), task="risk",
                           exo_categorical={k: v.to(device) for k, v in cat.items()},
                           exo_continuous={k: v.to(device) for k, v in cont.items()},
                           node_mask=node_mask.to(device))
            loss = criterion(logits, y.to(device))
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optim.step()
            total += float(loss.item()) * y.numel()
            n_seen += y.numel()

        sched.step()
        train_loss = total / max(n_seen, 1)
        val_rep = evaluate(model, val_loader, device, cfg.num_risk_classes)
        score = float(val_rep.get(args.select_by, float("nan")))
        if score != score:  # NaN
            score = -1.0

        entry = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "lr": round(optim.param_groups[0]["lr"], 8),
            "val_accuracy": round(val_rep["accuracy"], 4),
            "val_f1_macro": round(val_rep["f1_macro"], 4),
            "val_danger_csi": round(val_rep["danger_csi"], 4) if val_rep["danger_csi"] == val_rep["danger_csi"] else None,
            "val_danger_far": round(val_rep["danger_far"], 4) if val_rep["danger_far"] == val_rep["danger_far"] else None,
            "seconds": round(time.perf_counter() - t0, 1),
        }
        log.append(entry)

        # 剩余时间估计：按本轮到目前的平均轮耗时线性外推
        done = [e["seconds"] for e in log]
        avg_s = sum(done) / len(done)
        remain = (args.epochs - epoch) * avg_s
        eta = time.strftime("%H:%M:%S", time.localtime(time.time() + remain))

        print(f"epoch {epoch:3d}/{args.epochs}  loss {train_loss:.4f}  "
              f"val_acc {val_rep['accuracy']:.4f}  F1 {val_rep['f1_macro']:.4f}  "
              f"危险CSI {entry['val_danger_csi']}  "
              f"危险FAR {entry['val_danger_far']}  "
              f"({entry['seconds']}s/轮, 已用 {sum(done)/60:.1f}min, "
              f"剩余约 {remain/60:.0f}min, 预计 {eta} 结束)")

        if score > best_score:
            best_score, best_epoch = score, epoch
            model.save(ckpt_path, extra={
                "epoch": epoch,
                "select_by": args.select_by,
                "score": score,
                "val_report": val_rep,
                "data_dir": args.data_dir,
            })
            print(f"           ↑ 保存最优权重（{args.select_by}={score:.4f}）")

        # ---- 断点续训点：覆盖写 last.pth（中断后最多丢一轮）----
        if args.save_every > 0 and (epoch % args.save_every == 0 or epoch == args.epochs):
            torch.save({
                "state_dict": model.state_dict(),
                "optim": optim.state_dict(),
                "sched": sched.state_dict(),
                "epoch": epoch,
                "best_score": best_score,
                "best_epoch": best_epoch,
                "log": log,
                "args": vars(args),
            }, last_path)

    # ---- 落盘附属产物 ----
    train_src.normalizer.save(os.path.join(args.out_dir, "bounds.json"))
    train_src.thresholds.save(os.path.join(args.out_dir, "thresholds.json"))
    with open(os.path.join(args.out_dir, "train_log.json"), "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "best_epoch": best_epoch,
                   "select_by": args.select_by, "best_score": best_score,
                   "log": log}, f, ensure_ascii=False, indent=2)

    # ---- 用**最优权重**（不是最后一轮）在验证集上出终版报告 ----
    # 注意：这里报的是验证集，不是测试集。测试集指标请用 scripts/eval_test.py 单独跑，
    # 否则"按验证集选权重 + 在测试集上报数"会变成用测试集调参，指标不可信。
    if os.path.isfile(ckpt_path):
        best_model = AeroWF.load(ckpt_path, map_location="cpu").to(device)
    else:
        best_model = model

    total_used = sum(e["seconds"] for e in log)
    print("\n" + "=" * 78)
    print(f"训练结束。最优轮次 {best_epoch}（{args.select_by}={best_score:.4f}）")
    print(f"本轮总耗时 {total_used/60:.1f} 分钟")
    print("=" * 78)
    print("[验证集结果 · 用最优权重]")
    print(format_report(evaluate(best_model, val_loader, device, cfg.num_risk_classes)))
    print(f"\n产物：\n  {ckpt_path}          （最优权重，看板用这个）\n"
          f"  {last_path}         （断点续训点，可删）\n"
          f"  {args.out_dir}/bounds.json\n"
          f"  {args.out_dir}/thresholds.json\n"
          f"  {args.out_dir}/train_log.json   （逐轮指标）")
    print("\n下一步：用这个权重起看板，或跑测试集评估拿最终指标：")
    print(f"  python -m aic.web --data_dir <数据目录> --split test \\")
    print(f"      --checkpoint {ckpt_path} --bounds {args.out_dir}/bounds.json")
    if args.log_file:
        print(f"\n完整日志已写入 {args.log_file}")


if __name__ == "__main__":
    main()

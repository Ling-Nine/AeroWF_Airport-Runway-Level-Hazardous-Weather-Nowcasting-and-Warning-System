"""Break a trained supervised checkpoint down by airport and by weather class.

The pooled test number hides the reason it is what it is: the val and test splits
hold different rare-weather populations (val is rain-heavy, test is mist-heavy),
so a checkpoint selected on val F1 can look fine there and be at chance on test.
This re-evaluates the same checkpoint per airport and against the 21-class
``weather_label`` the binary target was derived from, so "the model cannot see
mist" is a measurement rather than an inference.

Reports, for val and test:
  * pooled + per-airport ROC AUC, F1 macro, recall/precision/CSI, each against the
    constant-predictor reference for that subset
  * mean predicted probability and recall per true weather class
  * class-vs-good-weather AUC, i.e. can the model rank that phenomenon above calm
    weather at all

Usage:
    py -3.8 aerowf/evaluate_supervised.py \
        --run-dir Results/overnight/supervised \
        --task-dir datasets--1yunyi--AeroWF/snapshots/<sha>/processed \
        --device cuda
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aerowf.data.loaders import build_loaders
from aerowf.data.labels import to_binary
from aerowf.data.schema import GOOD_WEATHER_ID, load_airport, load_weather_vocab
from aerowf.metrics import best_threshold, classification_report, majority_f1_macro


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", default="Results/overnight/supervised",
                   help="stage directory holding config.json and checkpoints/best_model.pth")
    p.add_argument("--task-dir", required=True, help="the Aero-Task processed directory")
    p.add_argument("--checkpoint", default=None,
                   help="defaults to <run-dir>/checkpoints/best_model.pth")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--out", default=None, help="write the JSON report here")
    return p.parse_args(argv)


def collect(model, loader, device, criterion_free=True):
    """Per-sample positive-class probability, binary label and airport code.

    Mirrors ``aerowf.train._collect_classification``, which drops the airport; the
    breakdown needs it, and val/test loaders do not shuffle, so row order is the
    concatenation order of ``LoaderBundle.airports``.
    """
    probabilities, labels, airports = [], [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)
            node_mask = batch.get("runway_mask")
            if node_mask is not None:
                node_mask = node_mask.to(device)
            exo_cat, exo_cont = batch.get("exo_categorical"), batch.get("exo_continuous")
            if isinstance(exo_cat, dict):
                exo_cat = {k: v.to(device) for k, v in exo_cat.items()}
            if isinstance(exo_cont, dict):
                exo_cont = {k: v.to(device) for k, v in exo_cont.items()}
            logits = model(x, mode="classify", exo_categorical=exo_cat,
                           exo_continuous=exo_cont, node_mask=node_mask)
            probabilities.append(torch.softmax(logits, dim=-1)[:, 1].cpu().numpy())
            key = "label_2" if "label_2" in batch else "label_21"
            labels.append(batch[key].numpy())
            airports.extend(batch["airport"])
    return (np.concatenate(probabilities), np.concatenate(labels), np.asarray(airports))


def weather_labels(task_dir, airports, split):
    """The 21-class labels aligned with the loader's row order (see ``collect``)."""
    out = []
    for code in airports:
        path = os.path.join(task_dir, f"{code}_train.npy")
        out.append(load_airport(path).split(split).weather_label)
    return np.concatenate(out)


def auc(labels, probability):
    if labels.min() == labels.max():
        return float("nan")
    return float(roc_auc_score(labels, probability))


def confusion(labels, probability, threshold):
    """(tp, fp, fn, tn) at one threshold; everything below is computed from these."""
    predicted = probability >= threshold
    positive = labels == 1
    return (int((predicted & positive).sum()), int((predicted & ~positive).sum()),
            int((~predicted & positive).sum()), int((~predicted & ~positive).sum()))


def scores_at(labels, probability, threshold) -> dict:
    tp, fp, fn, tn = confusion(labels, probability, threshold)
    def f1(tp_, fp_, fn_):
        denominator = 2 * tp_ + fp_ + fn_
        return 2 * tp_ / denominator if denominator else 0.0
    return {
        "threshold": float(threshold),
        "f1_macro": (f1(tp, fp, fn) + f1(tn, fn, fp)) / 2,
        "f1_positive": f1(tp, fp, fn),
        "csi": tp / (tp + fp + fn) if (tp + fp + fn) else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) else 0.0,
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
    }


def best_macro_threshold(labels, probability, grid: int = 400) -> dict:
    """Threshold maximising macro F1, searched over the probability range.

    ``aerowf.metrics.best_threshold`` maximises the *positive-class* F1 (it reads
    sklearn's precision-recall curve), so it cannot be used to report a macro
    number -- on an imbalanced split the two optima are far apart.
    """
    if labels.min() == labels.max():
        return {"threshold": float("nan"), "f1_macro": float("nan"),
                "f1_positive": float("nan"), "csi": float("nan"),
                "recall": float("nan"), "precision": float("nan")}
    lo, hi = np.quantile(probability, [0.0005, 0.9995])
    best = None
    for threshold in np.linspace(lo, hi, grid):
        row = scores_at(labels, probability, threshold)
        if best is None or row["f1_macro"] > best["f1_macro"]:
            best = row
    return best


def sweep_section(label, val, test=None):
    """Print the best achievable macro F1 and, if given, the val->test transfer."""
    rows = [("0.50 (what the run reports)", scores_at(val[1], val[0], 0.5))]
    val_best = best_macro_threshold(val[1], val[0])
    rows.append(("best on val (oracle-ish)", val_best))
    if test is not None:
        rows.append((f"val threshold {val_best['threshold']:.4f} on test",
                     scores_at(test[1], test[0], val_best["threshold"])))
        rows.append(("best on test (oracle upper bound)",
                     best_macro_threshold(test[1], test[0])))
    print(f"\n  {label}")
    print(f"    {'threshold rule':>36} {'thr':>8} {'F1 macro':>10} "
          f"{'F1 pos':>9} {'recall':>8} {'CSI':>8}")
    for name, row in rows:
        print(f"    {name:>36} {row['threshold']:8.4f} {row['f1_macro']:10.4f} "
              f"{row['f1_positive']:9.4f} {row['recall']:8.4f} {row['csi']:8.4f}")


def subset_report(labels, probability, name, vocab, weather):
    """Everything printable about one (split, airport) subset."""
    report = classification_report(labels, probability, threshold=0.5)
    threshold, f1_at_best = best_threshold(labels, probability)
    report["best_threshold"] = threshold
    report["f1_macro_at_best_threshold"] = f1_at_best
    report["auc"] = auc(labels, probability)
    report["n"] = int(labels.size)
    report["adverse_rate"] = float(labels.mean())

    print(f"\n  {name}  n={report['n']}  adverse={report['adverse_rate']:.4f}")
    print(f"    AUC               = {report['auc']:.4f}")
    print(f"    F1_macro @0.50    = {report['f1_macro']:.4f}   "
          f"(constant predictor: {report['majority_f1_macro']:.4f})")
    print(f"    F1_macro @best    = {report['f1_macro_at_best_threshold']:.4f}   "
          f"(threshold {report['best_threshold']:.4f})")
    print(f"    recall / precision = {report['recall_positive']:.4f} / "
          f"{report['precision_positive']:.4f}    CSI = {report['csi']:.4f}")

    order = np.argsort(-np.bincount(weather, minlength=21))[:6]
    inverse = {v: k for k, v in vocab.items()}
    print(f"    {'class':>14} {'n':>6} {'mean p':>8} {'AUC vs good':>12} "
          f"{'recall@.5':>10} {'recall@best':>12}")
    for cid in order:
        if np.bincount(weather, minlength=21)[cid] == 0:
            continue
        selected = (weather == cid) | (weather == GOOD_WEATHER_ID)
        sub_labels = to_binary(weather[selected])
        sub_p = probability[selected]
        sub_auc = auc(sub_labels, sub_p)
        is_class = weather == cid
        recall_05 = float((probability[is_class] >= 0.5).mean())
        recall_best = float((probability[is_class] >= threshold).mean())
        label = inverse.get(int(cid), f"id{cid}")
        # For the calm class the two rate columns are false-positive rates -- the
        # smaller they are the better, which is the opposite of the other rows.
        if cid == GOOD_WEATHER_ID:
            label = "<GOOD_WX>"
            print(f"    {label:>14} {int(is_class.sum()):6d} "
                  f"{float(probability[is_class].mean()):8.4f} {sub_auc:12.4f} "
                  f"{recall_05:10.4f} {recall_best:12.4f}   (FP rate)")
            continue
        print(f"    {label:>14} {int(is_class.sum()):6d} "
              f"{float(probability[is_class].mean()):8.4f} {sub_auc:12.4f} "
              f"{recall_05:10.4f} {recall_best:12.4f}")
    report["per_class"] = {
        inverse.get(int(cid), f"id{cid}"): {
            "n": int((weather == cid).sum()),
            "mean_probability": float(probability[weather == cid].mean()),
            "auc_vs_good": auc(to_binary(weather[(weather == cid) | (weather == GOOD_WEATHER_ID)]),
                               probability[(weather == cid) | (weather == GOOD_WEATHER_ID)]),
        }
        for cid in np.unique(weather)
    }
    return report


def main(argv=None) -> int:
    args = parse_args(argv)
    checkpoint = args.checkpoint or os.path.join(args.run_dir, "checkpoints", "best_model.pth")
    with open(os.path.join(args.run_dir, "config.json"), "r", encoding="utf-8") as handle:
        config = json.load(handle)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[eval] checkpoint = {checkpoint}")
    print(f"[eval] device     = {device}")

    bundle = build_loaders(
        data_dir=args.task_dir,
        airports=None,
        batch_size=args.batch_size,
        label_mode="binary",
        num_workers=0,
        scale=True,
        scale_channels="physical",
        seed=args.seed,
        verbose=True,
    )

    from models.AirFM.unified_model import UnifiedSeries2Vec
    model = UnifiedSeries2Vec(config, num_classes=config["num_labels"]).to(device)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(payload.get("model_state_dict", payload))
    print(f"[eval] loaded epoch {payload.get('epoch')}, "
          f"best {payload.get('select_metric', 'val_metric')}="
          f"{payload.get('best_metric')}")

    vocab = load_weather_vocab(os.path.join(args.task_dir, "global_weather_config.json"))
    report: dict = {"checkpoint": checkpoint, "splits": {}}

    collected: dict = {}
    for split, loader in (("val", bundle.val), ("test", bundle.test)):
        if loader is None:
            continue
        probability, labels, airports = collect(model, loader, device)
        weather = weather_labels(args.task_dir, bundle.airports, split)
        if weather.shape[0] != labels.shape[0]:
            raise RuntimeError(
                f"{split}: aligned weather labels {weather.shape[0]} != loader rows "
                f"{labels.shape[0]} -- the row order assumption in collect() broke"
            )
        collected[split] = (labels, probability, airports, weather)
        print("\n" + "=" * 78)
        print(f"{split.upper()}  ({labels.shape[0]} windows)")
        print("=" * 78)
        report["splits"][split] = {
            "pooled": subset_report(labels, probability, "pooled", vocab, weather),
            "per_airport": {},
        }
        for code in bundle.airports:
            rows = airports == code
            report["splits"][split]["per_airport"][code] = subset_report(
                labels[rows], probability[rows], code, vocab, weather[rows]
            )

    if "test" in collected:
        print("\n" + "=" * 78)
        print("THRESHOLD SWEEP  (macro F1 is the number the run's 0.50 cutoff hides)")
        print("=" * 78)
        val = collected.get("val")
        test = collected["test"]
        if val is not None:
            sweep_section("pooled", (val[1], val[0]), (test[1], test[0]))
        for code in bundle.airports:
            test_rows = test[2] == code
            if val is None:
                sweep_section(code, (test[1][test_rows], test[0][test_rows]))
                continue
            val_rows = val[2] == code
            sweep_section(code, (val[1][val_rows], val[0][val_rows]),
                          (test[1][test_rows], test[0][test_rows]))

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
        print(f"\n[eval] report -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

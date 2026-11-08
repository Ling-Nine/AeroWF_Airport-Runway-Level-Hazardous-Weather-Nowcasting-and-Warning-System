"""Four cheap gates that decide whether a forecast/imputation fix is worth GPU time.

Motivation: the overnight run's forecast and imputation heads read a representation
whose time axis was destroyed by ``AdaptiveAvgPool1d`` (``unified_model.py:366``),
and the METAR pathway was trained down to nothing (``exo_scale`` 0.1 -> 0.0036).
Before touching the architecture, these gates test -- read-only, on the existing
checkpoints -- whether the information a fix would need is actually present.

Gate 1  F-structure : is the forecast head blind to the recent observations?
                      (shift the input window; correlate with the window's last wind)
Gate 2  F-decodable : can a LINEAR readout of the encoder's time-aware ``h_T``
                      beat persistence? If not, no head can.
Gate 3  I-decodable : from a masked input, can a linear readout of ``h_T`` at
                      position t recover the true value there better than
                      forward-fill?
Gate 4  C-METAR     : does adding the METAR to the pooled representation raise
                      classification AUC? (tests the proposed concat fix's premise)

All gates are falsifiable and run in minutes. Nothing is trained or written except
a JSON next to the checkpoint.

Usage:
    py -3.8 aerowf/gates.py --run-dir Results/overnight --task-dir <.../processed> \
        --device cuda [--limit 4000] [--out aerowf/gates.json]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aerowf.data.forecast import build_forecast_loaders
from aerowf.data.loaders import build_loaders
from aerowf.data.schema import WIND_CHANNELS
from aerowf.config import build_config
from aerowf.imputation import _parse_batch_tensors

FORECAST_EXO = {"categorical": {"has_gust": {"vocab_size": 2}, "is_cavok": {"vocab_size": 2}},
                "continuous": ["visibility", "cloud_height"]}


def _cfg(bundle, task_type, device, overrides=None):
    # NB: ``build_config`` does not set ``forecast_horizons`` -- the training entry
    # point passes it as an override -- so it has to be supplied here too, otherwise
    # the model is built without a forecast head and the checkpoint will not load.
    merged = dict(overrides or {})
    if task_type == "forecast":
        merged.setdefault("forecast_horizons", [1, 4, 8])
    cfg = build_config(bundle, task_type=task_type, output_dir="/tmp/_gates",
                       device=device, overrides=merged)
    cfg["exo_config"] = FORECAST_EXO
    return cfg


def _build(task_type, cfg, checkpoint, device):
    from models.AirFM.unified_model import UnifiedSeries2Vec
    model = UnifiedSeries2Vec(cfg, num_classes=2).to(device).eval()
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    sd = state["model_state_dict"]
    # ``strict=False`` tolerates missing and unexpected KEYS but still raises on a
    # shape mismatch, and the head shapes move whenever the architecture is fixed --
    # the METAR-token change resized every classifier (256 -> 288 here). That raise
    # is why gates 1 and 2 have no result: they aborted the whole run before writing.
    # Drop the mismatched tensors explicitly, and name them, because a gate that
    # silently measures a randomly-initialised head is worse than no gate at all.
    own = model.state_dict()
    mismatched = [k for k, v in sd.items() if k in own and own[k].shape != v.shape]
    for key in mismatched:
        del sd[key]
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"  [gate] {checkpoint}")
    print(f"    dropped, shape mismatch: {mismatched or 'none'}")
    print(f"    missing, left randomly initialised: {list(missing) or 'none'}")
    print(f"    unexpected, ignored: {list(unexpected) or 'none'}")
    return model


def _encoded_h_t(model, x, exo_cat, exo_cont, mask_ratio=None):
    """The encoder output WITH its time axis, plus the input it saw.

    Mirrors the first half of ``UnifiedSeries2Vec.encode`` without the pooling that
    ``gap_T`` applies, so the readouts below see the same tensor a time-aware head
    would.

    The exogenous term is deliberately NOT added. ``encode`` used to add it and no
    longer does -- pre-training drove ``exo_scale`` 0.1 -> 0.0036, because the
    addition was pure error against the reconstruction target -- so adding it here
    would feed the encoder a distribution it was never trained on and make every
    gate below measure a model that does not exist.
    """
    B, N, T, C = x.shape
    x_flat = x[:, :N, :, :].reshape(B * N, T, C).permute(0, 2, 1)      # (B*N, C, T)
    if mask_ratio is not None and mask_ratio > 0:
        from models.AirFM.masked import generate_hybrid_mask, apply_mask
        m, _, _ = generate_hybrid_mask(B, T, mask_ratio, random_strategy="random",
                                      causal_strategy="random_future", causal_prob=1.0)
        m = m.to(x.device).repeat_interleave(N, dim=0)
        x_flat = apply_mask(x_flat, m)
    else:
        m = None
    h = model.encoder_T(x_flat)                                         # (B*N, rep, T)
    return h, x_flat, m


def _ridge(X, Y, alpha=1.0):
    """Closed-form ridge with a bias column. X (n,d) float64, Y (n,k)."""
    X = np.concatenate([X, np.ones((len(X), 1))], axis=1)
    d = X.shape[1]
    A = X.T @ X + alpha * np.eye(d)
    return np.linalg.solve(A, X.T @ Y)


def _ridge_apply(W, X):
    X = np.concatenate([X, np.ones((len(X), 1))], axis=1)
    return X @ W


def gate1_forecast_blind(model, loader, device, scaler, max_batches):
    """Is the head using the most recent observations at all?"""
    preds, last_wind, shifted_preds = [], [], []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if max_batches and i >= max_batches:
                break
            x, nm, ec, eco = _parse_batch_tensors(model, batch, device)
            out = model(x, mode="forecast", exo_categorical=ec, exo_continuous=eco, node_mask=nm)
            # out is (B, N, H, targets); keep the runway axis so the node mask applies
            p = out[:, :, 0, 0][nm].cpu().numpy()                       # H=1, wind_x
            # the window's LAST observed step at that channel (what persistence uses)
            last = x[:, :, -1, WIND_CHANNELS[0]][nm].cpu().numpy()
            # same window shifted by one step (drop first, repeat last) -> if the head
            # were time-aware the prediction would move noticeably
            x_shift = torch.cat([x[:, :, 1:, :], x[:, :, -1:, :]], dim=2)
            out_s = model(x_shift, mode="forecast", exo_categorical=ec, exo_continuous=eco,
                          node_mask=nm)
            ps = out_s[:, :, 0, 0][nm].cpu().numpy()
            preds.append(p); last_wind.append(last); shifted_preds.append(ps)
    p = np.concatenate(preds); last = np.concatenate(last_wind); ps = np.concatenate(shifted_preds)
    corr = float(np.corrcoef(p, last)[0, 1])
    shift_delta = float(np.abs(p - ps).mean())
    spread = float(np.abs(p - p.mean()).mean())
    return {
        "corr_pred_with_last_observed_wind": corr,
        "mean_abs_change_when_window_shifted": shift_delta,
        "prediction_spread_about_its_mean": spread,
        "shift_change_over_spread": shift_delta / spread if spread else float("nan"),
        "verdict": ("head is effectively time-blind"
                    if abs(corr) < 0.2 and (spread == 0 or shift_delta / spread < 0.05)
                    else "head reacts to the window -- time axis not fully blind"),
    }


def gate2_forecast_decodable(model, train_loader, test_loader, device, scaler, max_batches):
    """Can a linear readout beat persistence, and which input does it need to do so?

    Testing only ``h_T``'s last step answers a narrower question than the fix
    deserves: the proposed fix hands the head the input window's RAW last observation
    (bypassing ``h_T`` entirely), so a readout restricted to ``h_T`` can fail while the
    fix still works. Three feature sets are therefore scored against persistence:

        h_T_last_only                     what the encoder retained
        last_observation_only             the raw value persistence uses
        h_T_last_plus_last_observation    what the fix would actually supply

    The second is a control: a ridge on the persistence feature alone should land near
    persistence's own error. If it does not, the readout is broken and no conclusion
    follows. The third is the number that decides whether the fix is worth writing.
    """
    def collect(loader):
        H, Y, LAST = [], [], []
        with torch.no_grad():
            for i, batch in enumerate(loader):
                if max_batches and i >= max_batches:
                    break
                x, nm, ec, eco = _parse_batch_tensors(model, batch, device)
                h, _, _ = _encoded_h_t(model, x, ec, eco)
                h_last = h[..., -1]                                # (B*N, rep)
                keep_dev = nm.reshape(-1)
                # forecast_target comes from the loader on CPU; index it with a CPU mask
                keep_cpu = keep_dev.cpu().numpy()
                tgt = batch["forecast_target"][:, :, 0, :]          # H=1 -> (B,N,2)
                tgt = tgt.reshape(-1, tgt.shape[-1]).numpy()        # (B*N, 2)
                lastw = x[:, :, -1, :][..., list(WIND_CHANNELS)].reshape(-1, 2)
                H.append(h_last[keep_dev].cpu().numpy())
                Y.append(tgt[keep_cpu])
                LAST.append(lastw[keep_dev].cpu().numpy())
        return (np.concatenate(H).astype(np.float64), np.concatenate(Y).astype(np.float64),
                np.concatenate(LAST).astype(np.float64))

    Htr, Ytr, LASTtr = collect(train_loader)
    Hte, Yte, LASTte = collect(test_loader)
    # Standardise the h_T block (raw entries are O(10-100)). The last-observation block
    # is deliberately left on the scaled input range so the ridge can hold a coefficient
    # near 1 and actually express persistence.
    mu, sd = Htr.mean(0), Htr.std(0) + 1e-8
    Hs_tr, Hs_te = (Htr - mu) / sd, (Hte - mu) / sd

    tgt_phys = scaler.inverse_subset(Yte.astype(np.float32), WIND_CHANNELS)
    pers_phys = scaler.inverse_subset(LASTte.astype(np.float32), WIND_CHANNELS)
    mae_pers = float(np.abs(pers_phys - tgt_phys).mean())

    feature_sets = {
        "h_T_last_only": (Hs_tr, Hs_te),
        "last_observation_only": (LASTtr, LASTte),
        "h_T_last_plus_last_observation": (np.hstack([Hs_tr, LASTtr]),
                                           np.hstack([Hs_te, LASTte])),
    }
    readouts = {}
    for name, (Xtr, Xte) in feature_sets.items():
        W = _ridge(Xtr, Ytr, alpha=1.0)
        pred_phys = scaler.inverse_subset(_ridge_apply(W, Xte).astype(np.float32), WIND_CHANNELS)
        mae = float(np.abs(pred_phys - tgt_phys).mean())
        readouts[name] = {"mae": mae, "skill": 1 - mae / mae_pers if mae_pers else float("nan")}
    best = min(readouts, key=lambda name: readouts[name]["mae"])
    control = readouts["last_observation_only"]["skill"]
    return {
        "n_train": int(len(Htr)), "n_test": int(len(Hte)),
        "persistence_mae": mae_pers,
        "readout_mae": readouts["h_T_last_only"]["mae"],
        "skill": readouts["h_T_last_only"]["skill"],
        "readouts": readouts,
        "best_feature_set": best,
        "control_ok": abs(control) < 0.15,
        "verdict": (
            f"fix is viable: {best} beats persistence by {-readouts[best]['skill']:.1%}"
            if readouts[best]["mae"] < mae_pers and abs(control) < 0.15 else
            "control failed (a readout of the persistence feature alone does not land "
            "near persistence), so the comparison is not interpretable"
            if abs(control) >= 0.15 else
            "no readout beats persistence even with the last observation supplied -- the "
            "fix can at best tie it, so the forecast ceiling here is the encoder's, not "
            "the head's"),
    }


def gate3_impute_decodable(model, train_loader, test_loader, device, max_batches, ratio=0.5):
    """Can a linear readout of the time-aware h_T fill masked steps better than forward-fill?

    Two defects in the first version made it answer "no" whether or not that was true:

    * it fitted the ridge on raw ``h_T`` (entries of order 10-100) with ``alpha=1``,
      which shrinks every weight towards zero and degenerates the readout into a
      constant predictor -- hence ``readout_mse_at_masked == readout_mse_at_unmasked``
      to four decimals. Features are standardised here, on the train split only.
    * ``h_T`` is not position-aligned with the input (two valid Conv1d pieces take 96
      steps to 87), so the offset was a guess -- and a verdict was reported anyway,
      even when the gate's own sanity field said the guess was wrong. The offset is
      swept, and a verdict is drawn only for alignments where the readout provably
      works.

    The constant-predictor control matters: "the readout is no better than predicting
    the training mean" is a defect to fix, not a finding about h_T.
    """
    def collect(loader):
        H, TGT, FF, MK = [], [], [], []
        with torch.no_grad():
            for i, batch in enumerate(loader):
                if max_batches and i >= max_batches:
                    break
                x, nm, ec, eco = _parse_batch_tensors(model, batch, device)
                B, N, T, C = x.shape
                h, _, m = _encoded_h_t(model, x, ec, eco, mask_ratio=ratio)
                h = h.permute(0, 2, 1)                              # (B*N, T, rep)
                keep = nm.reshape(-1)
                true = x.reshape(B * N, T, C).permute(0, 2, 1)       # (B*N, C, T)
                mk = m.bool()                                        # (B*N, T)
                # forward-fill: hold the last observed value
                ff = true.clone()
                for b in range(B * N):
                    last = None
                    for t in range(T):
                        if not mk[b, t]:
                            last = true[b, :, t]
                        elif last is not None:
                            ff[b, :, t] = last
                H.append(h[keep].cpu().numpy())
                TGT.append(true[keep].cpu().numpy())
                FF.append(ff[keep].cpu().numpy())
                MK.append(mk[keep].cpu().numpy())
        return (np.concatenate(H).astype(np.float64), np.concatenate(TGT).astype(np.float64),
                np.concatenate(FF).astype(np.float64), np.concatenate(MK))

    def mse(a, b, where):
        return float((((a - b) ** 2) * where).sum() / where.sum())

    Htr, Ttr, _, Mtr = collect(train_loader)
    Hte, Tte, FFte, Mte = collect(test_loader)
    n_tr, C, T_in = Ttr.shape
    T_h = Htr.shape[1]
    offset_max = T_in - T_h
    if offset_max < 0:
        raise ValueError(f"h_T ({T_h}) is longer than the input ({T_in}); alignment unknown")
    print(f"  [gate3] train windows={n_tr} test windows={len(Hte)} "
          f"h_T steps={T_h} input steps={T_in} offsets swept=0..{offset_max}")

    # Standardise on the train split only: raw h_T is O(10-100) and a ridge with
    # alpha=1 at that scale collapses to a constant.
    flat = Htr.reshape(-1, Htr.shape[-1])
    mu, sd = flat.mean(0), flat.std(0) + 1e-8
    Htr_s = (Htr - mu) / sd
    Hte_s = (Hte - mu) / sd
    Xte = Hte_s.reshape(-1, Hte_s.shape[-1])

    rows = []
    for offset in range(offset_max + 1):
        # h_T position q aligns with input position q + offset, and h_T has T_h steps,
        # so the target must be a T_h-long slice starting at offset. Slicing to the end
        # of the input instead (which is what a hard-coded offset = T_in - T_h happens
        # to produce) silently gives 96-offset rows and no longer lines up with h_T.
        Ytr = np.transpose(Ttr[:, :, offset:offset + T_h], (0, 2, 1)).reshape(-1, C)
        W = _ridge(Htr_s.reshape(-1, Htr_s.shape[-1]), Ytr, alpha=1.0)
        pred = np.transpose(
            _ridge_apply(W, Xte).reshape(len(Hte), T_h, C), (0, 2, 1))    # (n, C, T_h)
        true_te = Tte[:, :, offset:offset + T_h]
        ff_te = FFte[:, :, offset:offset + T_h]
        mask_c = np.repeat(Mte[:, offset:offset + T_h][:, None, :].astype(bool), C, axis=1)
        if mask_c.shape != pred.shape:
            continue
        const_mean = Ytr.mean(0)                                          # (C,)
        const_mse = float((((true_te - const_mean[None, :, None]) ** 2) * mask_c).sum()
                          / mask_c.sum())
        rows.append({
            "offset": int(offset),
            "readout_mse_masked": mse(pred, true_te, mask_c),
            "readout_mse_unmasked": mse(pred, true_te, ~mask_c),
            "forward_fill_mse_masked": mse(ff_te, true_te, mask_c),
            "constant_mse_masked": const_mse,
        })
        print(f"    offset {offset}: masked={rows[-1]['readout_mse_masked']:.4f} "
              f"unmasked={rows[-1]['readout_mse_unmasked']:.4f} "
              f"ff={rows[-1]['forward_fill_mse_masked']:.4f} "
              f"const={const_mse:.4f}")

    base = {
        "ratio": ratio, "encoder_time_steps": int(T_h), "input_steps": int(T_in),
        "n_train": int(n_tr), "n_test": int(len(Hte)), "offsets": rows,
    }
    # The readout only speaks about the encoder if it decodes VISIBLE steps better
    # than masked ones. Without that it is not decoding at all, and no conclusion --
    # in either direction -- may be drawn from it.
    working = [r for r in rows if r["readout_mse_unmasked"] < r["readout_mse_masked"]]
    if not working:
        return dict(base, best_offset=None, verdict=(
            "NO VERDICT: at no alignment does the readout decode visible steps better "
            "than masked ones, so the readout is degenerate (a constant predictor) and "
            "h_T's decodability is untested -- this is a gate defect, not a finding"))

    best = max(working, key=lambda r: r["readout_mse_masked"] - r["readout_mse_unmasked"])
    beats_ff = best["readout_mse_masked"] < best["forward_fill_mse_masked"]
    beats_const = best["readout_mse_masked"] < best["constant_mse_masked"]
    return dict(
        base, best_offset=best["offset"],
        readout_mse_masked=best["readout_mse_masked"],
        readout_mse_unmasked=best["readout_mse_unmasked"],
        forward_fill_mse_masked=best["forward_fill_mse_masked"],
        constant_mse_masked=best["constant_mse_masked"],
        beats_forward_fill=bool(beats_ff), beats_constant=bool(beats_const),
        verdict=("fix is viable: at its working alignment h_T linearly decodes masked "
                 "steps better than forward-fill" if (beats_ff and beats_const) else
                 "fix unlikely: even at its best working alignment the readout cannot "
                 "beat forward-fill (or the constant control), so a sequence-aware "
                 "decoder has no extra information to read"),
    )


def gate4_metar_usage(model, loader, device, max_batches):
    """Does adding the METAR to the pooled representation raise AUC?"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    import sklearn.pipeline as pipe

    def collect(loader):
        R, E, Y, A = [], [], [], []
        with torch.no_grad():
            for i, batch in enumerate(loader):
                if max_batches and i >= max_batches:
                    break
                x, nm, ec, eco = _parse_batch_tensors(model, batch, device)
                rep = model.get_representation(x, exo_categorical=ec, exo_continuous=eco,
                                               node_mask=nm)
                exo_feats = torch.cat([eco[k].unsqueeze(-1) for k in sorted(eco)], dim=-1)
                exo_feats = torch.cat([exo_feats, torch.stack([ec[k] for k in sorted(ec)], -1)],
                                      dim=-1)
                R.append(rep.cpu().numpy()); E.append(exo_feats.cpu().numpy())
                Y.append(batch["label_2"].numpy()); A.extend(batch["airport"])
        return (np.concatenate(R).astype(np.float64), np.concatenate(E).astype(np.float64),
                np.concatenate(Y), np.array(A))

    Rtr, Etr, Ytr, Atr = collect(loader)
    # Split so no feature set is scored on data it was fitted to -- otherwise every
    # AUC here would be optimistic and the comparison between them meaningless.
    n = len(Ytr)
    cut = n // 2
    idx = np.arange(n)
    tr, te = idx[:cut], idx[cut:]
    import collections
    out = {"n_fit": int(cut), "n_eval": int(n - cut),
           "airports": dict(collections.Counter(Atr.tolist()))}
    for name, X in (("pooled_rep_only", Rtr), ("metar_only", Etr),
                    ("pooled_rep_plus_metar", np.hstack([Rtr, Etr]))):
        clf = pipe.make_pipeline(StandardScaler(),
                                 LogisticRegression(max_iter=3000, class_weight="balanced"))
        clf.fit(X[tr], Ytr[tr])
        out[name] = float(roc_auc_score(Ytr[te], clf.predict_proba(X[te])[:, 1]))
        # per-airport, so a single-airport sample cannot masquerade as a general result
        per = {}
        for ap in sorted(set(Atr[te].tolist())):
            sel = Atr[te] == ap
            if len(np.unique(Ytr[te][sel])) > 1:
                per[ap] = float(roc_auc_score(Ytr[te][sel],
                                              clf.predict_proba(X[te][sel])[:, 1]))
        out[f"{name}_per_airport"] = per
    out["gain_from_adding_metar"] = out["pooled_rep_plus_metar"] - out["pooled_rep_only"]
    out["verdict"] = ("concat fix is sound: METAR adds real separable signal"
                      if out["gain_from_adding_metar"] > 0.03 else
                      "METAR adds little on top of the pooled representation")
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", default="Results/overnight")
    p.add_argument("--task-dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=3000,
                   help="windows per split for the gates (kept small; these are existence tests)")
    p.add_argument("--max-batches", type=int, default=40)
    p.add_argument("--only", default="1,2,3,4",
                   help="comma-separated gate numbers to run (e.g. '2,3' to redo those)")
    p.add_argument("--gate4-airports", default="ZSPD,ZSSS",
                   help="gate 4 population. Default is the two airports where the pooled "
                        "representation is weak; on ZBAA/ZBAD it already scores ~0.97, so "
                        "measuring the METAR's value there says nothing")
    p.add_argument("--out", default="aerowf/gates.json")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    device = torch.device(args.device)
    only = {int(part) for part in str(args.only).split(",") if part.strip()}
    results: dict = {}
    if os.path.exists(args.out):
        try:                      # keep earlier gates when re-running a subset
            with open(args.out, "r", encoding="utf-8") as handle:
                results = json.load(handle)
        except Exception:
            results = {}

    fcfg = _cfg(build_forecast_loaders(args.task_dir, batch_size=32, limit=args.limit,
                                       verbose=False), "forecast", args.device)
    fb = build_forecast_loaders(args.task_dir, batch_size=32, limit=args.limit, verbose=False)
    fmodel = None
    if only & {1, 2}:
        fmodel = _build("forecast", fcfg, os.path.join(args.run_dir, "forecast",
                                                       "checkpoints", "best_model.pth"), device)

    if 1 in only:
        print("=" * 74)
        print("Gate 1  F-structure: does the head react to the observation window?")
        results["gate1_f_structure"] = gate1_forecast_blind(fmodel, fb.test, device, fb.scaler,
                                                            args.max_batches)
        for k, v in results["gate1_f_structure"].items():
            print(f"  {k}: {v}")

    if 2 in only:
        print("=" * 74)
        print("Gate 2  F-decodable: can a linear readout of h_T beat persistence?")
        results["gate2_f_decodable"] = gate2_forecast_decodable(
            fmodel, fb.train, fb.test, device, fb.scaler, args.max_batches)
        for k, v in results["gate2_f_decodable"].items():
            print(f"  {k}: {v}")

    ib = None
    imodel = None
    if only & {3, 4}:
        icfg = _cfg(build_loaders(args.task_dir, batch_size=32, limit=args.limit, verbose=False),
                    "masked_recon", args.device)
        imodel = _build("masked_recon", icfg, os.path.join(args.run_dir, "impute_adapt",
                                                           "checkpoints", "best_model.pth"),
                        device)
        ib = build_loaders(args.task_dir, batch_size=32, limit=args.limit, verbose=False)

    if 3 in only:
        print("=" * 74)
        print("Gate 3  I-decodable: can a linear readout of h_T beat forward-fill?")
        results["gate3_i_decodable"] = gate3_impute_decodable(
            imodel, ib.train, ib.test, device, args.max_batches)
        for k, v in results["gate3_i_decodable"].items():
            print(f"  {k}: {v}")

    if 4 in only:
        print("=" * 74)
        print("Gate 4  C-METAR: does the METAR add separable signal to the pooled rep?")
        g4_airports = ([c.strip().upper() for c in str(args.gate4_airports).split(",") if c.strip()]
                       or None)
        g4b = build_loaders(args.task_dir, batch_size=32, limit=args.limit,
                            airports=g4_airports, verbose=False)
        print(f"  population: {g4_airports}")
        scfg = _cfg(build_loaders(args.task_dir, batch_size=32, limit=args.limit, verbose=False),
                    "supervised", args.device)
        smodel = _build("supervised", scfg, os.path.join(args.run_dir, "supervised",
                                                         "checkpoints", "best_model.pth"), device)
        results["gate4_c_metar"] = gate4_metar_usage(smodel, g4b.test, device, args.max_batches)
        results["gate4_c_metar"]["population"] = g4_airports
        for k, v in results["gate4_c_metar"].items():
            print(f"  {k}: {v}")

    print("=" * 74)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, ensure_ascii=False, default=str)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
Multi-Airport Dataset for AeroWF
================================

This module was referenced by ``main.py`` but was missing from the repository
(``from Dataset.multi_airport_dataset import create_multi_airport_loaders``),
which made the published code fail immediately on startup.

It loads the processed ``*.npy`` dictionaries released with Aero-Dataset,
unifies airports that have a different number of runways (2 / 3 / 4) into a
single fixed-shape tensor, and emits batches in the exact format expected by
``models/AirFM/unified_trainer.py::_parse_batch``.

Batch format emitted (6-tuple):
    (X, labels, node_mask, exo_categorical, exo_continuous, meta)

    X                : float32  (B, N_max, T, C)
    labels           : int64    (B,)
    node_mask        : bool     (B, N_max)   True = real runway, False = padding
    exo_categorical  : dict[str, int64 (B,)]
    exo_continuous   : dict[str, float32 (B,)]
    meta             : dict     (timestamps / airport id / true runway count)

Data schema expected in each ``{AIRPORT}_train.npy``
----------------------------------------------------
    {split}_runway            (N, R, T, C)  float32
    {split}_exo_categorical   dict[str, ndarray(N)]
    {split}_exo_continuous    (N, K)        float32
    {split}_weather_label     (N,)          int64
    {split}_timestamps        (N,)          datetime64[ns]   (optional)
    runway_feature_names, exo_categorical_names, exo_continuous_names (optional)

Two on-disk layouts are supported:
    flat :  <data_dir>/ZBAA_train.npy
    nested: <data_dir>/ZBAA/ZBAA_train.npy
"""

from __future__ import annotations

import glob
import logging
import os
from collections import OrderedDict

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger("__main__")

__all__ = [
    "MultiAirportDataset",
    "create_multi_airport_loaders",
    "discover_airport_files",
    "build_exo_config",
]

DEFAULT_AIRPORTS = ["ZBAA", "ZSPD", "ZBAD", "ZSSS"]

# Categorical exogenous variables we expect METAR to provide.
# vocab_size is inferred from the data at load time unless overridden.
_DEFAULT_CAT_VOCAB = {
    "weather_code_id": 21,
    "sky_condition": 8,
    "has_gust": 2,
    "is_cavok": 2,
}
_DEFAULT_CONT = ["visibility", "cloud_height", "gust_speed"]


# ----------------------------------------------------------------------------
# Discovery helpers
# ----------------------------------------------------------------------------
# Candidate suffixes used to locate an airport's .npy file. The published
# Aero-Dataset stores *all* splits inside a single ``{ICAO}_train.npy`` file
# (keys are ``train_*`` / ``val_*`` / ``test_*``), so "train" is the canonical
# filename even when we want the val or test arrays.
_SPLIT_CANDIDATES = ("train", "val", "test")


def discover_airport_files(data_dir, airports=None, split="train"):
    """Locate one ``.npy`` file per airport under *data_dir*.

    A single file may hold every split (the published Aero-Dataset layout), so
    the *split* argument only affects which filename suffixes are tried, not
    which arrays are later read. Supports flat and per-airport-subdir layouts.

    Returns an ordered ``{airport: path}`` mapping.
    """
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"data_dir does not exist: {data_dir}")

    wanted = list(airports) if airports else None
    found = OrderedDict()

    def _take(icao, path):
        if icao not in found:
            found[icao] = path

    # flat layout: <data_dir>/<ICAO>_<split>.npy  (all candidate suffixes)
    by_base = {}
    for path in sorted(glob.glob(os.path.join(data_dir, "*.npy"))):
        base = os.path.basename(path)[:-4]           # strip ".npy"
        for suf in _SPLIT_CANDIDATES:
            if base.endswith("_" + suf):
                by_base.setdefault(base[: -(len(suf) + 1)], {})[suf] = path
                break
    for icao, variants in by_base.items():
        # prefer the requested split, otherwise fall back to any available file
        for suf in (split,) + tuple(s for s in _SPLIT_CANDIDATES if s != split):
            if suf in variants:
                _take(icao, variants[suf])
                break

    # nested layout: <data_dir>/<ICAO>/<ICAO>_<split>.npy
    if not found:
        for sub in sorted(os.listdir(data_dir)):
            subdir = os.path.join(data_dir, sub)
            if not os.path.isdir(subdir):
                continue
            for suf in (split,) + tuple(s for s in _SPLIT_CANDIDATES if s != split):
                cand = os.path.join(subdir, f"{sub}_{suf}.npy")
                if os.path.exists(cand):
                    _take(sub, cand)
                    break

    if wanted:
        missing = [a for a in wanted if a not in found]
        found = OrderedDict((a, p) for a, p in found.items() if a in wanted)
        if missing and found:
            logger.warning(
                "[Dataset] split '%s': requested airports not present: %s",
                split, missing)

    if not found:
        raise FileNotFoundError(
            f"No airport '*_train.npy' / '*_{split}.npy' files found under "
            f"{data_dir}."
        )

    return found


def _split_keys(blob, split):
    """Return the per-split key group, or ``None`` if the split is absent.

    Published Aero-Dataset files carry every split, so ``val_*`` / ``test_*``
    are normally present. Small sample subsets (e.g. the in-repo ``subset/``
    files) only ship ``train_*``; in that case a non-train split is reported as
    absent rather than silently aliasing the training data.
    """
    keys = {}
    for name in ("runway", "exo_categorical", "exo_continuous",
                 "weather_label", "timestamps"):
        for candidate in (f"{split}_{name}", f"train_{name}"):
            if candidate in blob:
                keys[name] = candidate
                break

    runway_key = keys.get("runway")
    if runway_key is None or not runway_key.startswith(f"{split}_"):
        return None
    return keys


def build_exo_config(cat_names, cat_vocab_sizes, cont_names):
    """Build the ``exo_config`` dictionary consumed by ``ExogenousEncoder``."""
    categorical = {}
    for name in cat_names:
        categorical[name] = {"vocab_size": int(cat_vocab_sizes.get(name, 2))}
    return {"categorical": categorical, "continuous": list(cont_names)}


# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------
class MultiAirportDataset(Dataset):
    """Unified multi-airport dataset with variable runway cardinality.

    Args:
        file_map: ``{airport: npy_path}``
        split: one of ``train`` / ``val`` / ``test``
        N_max: pad/truncate runway dimension to this cardinality
        max_samples_per_airport: optional cap (deterministic even subsampling).
            Useful for quick smoke tests on large files. ``None`` = use all.
        airports: optional subset of airports to include
    """

    def __init__(self, file_map, split="train", N_max=4,
                 max_samples_per_airport=None, min_runways=1,
                 feature_bounds=None, normalize=True, clip=True):
        """
        Args:
            feature_bounds: optional ``(lo, hi)`` arrays of shape ``(C,)``.
                Must be computed from the TRAIN split and passed to val/test so
                that all splits share one scaling. When omitted (train split),
                bounds are computed from this split's own data.
            normalize: apply per-channel Min-Max scaling (documented behaviour of
                the official loader). Required: raw ``cloud_base`` reaches
                ~2.1e4, which makes an unnormalized reconstruction MSE ~1e7.
            clip: clip normalized values to [0, 1].
        """
        super().__init__()
        self.split = split
        self.N_max = int(N_max)
        self.normalize = bool(normalize)
        self.clip = bool(clip)
        self.feature_bounds = feature_bounds

        self._X = []          # list of (n_i, N_max, T, C) float32
        self._y = []          # list of (n_i,) int64
        self._mask = []       # list of (n_i, N_max) bool
        self._ts = []         # list of (n_i,) int64 (ns since epoch)
        self._airport_id = [] # list of (n_i,) int64

        self._exo_cat = OrderedDict()
        self._exo_cont = OrderedDict()

        self.airport_names = []
        self.runway_feature_names = None
        self.exo_categorical_names = []
        self.exo_continuous_names = []
        self.num_weather_classes = None
        self.num_sky_classes = None
        self.cat_vocab_sizes = {}
        self.skipped = []

        for aid, (icao, path) in enumerate(file_map.items()):
            blob = np.load(path, allow_pickle=True).item()
            keys = _split_keys(blob, split)

            if keys is None or "runway" not in keys:
                self.skipped.append((icao, f"no '{split}_runway' array"))
                continue

            X = np.asarray(blob[keys["runway"]], dtype=np.float32)
            if X.ndim != 4:
                self.skipped.append(
                    (icao, f"expected 4-D runway array (N,R,T,C), got {X.shape}"))
                continue
            n, R, T, C = X.shape

            if R < min_runways:
                self.skipped.append((icao, f"only {R} runway(s)"))
                continue

            if self.runway_feature_names is None and "runway_feature_names" in blob:
                self.runway_feature_names = list(blob["runway_feature_names"])
            if self.num_weather_classes is None and "num_weather_classes" in blob:
                self.num_weather_classes = int(blob["num_weather_classes"])
            if self.num_sky_classes is None and "num_sky_classes" in blob:
                self.num_sky_classes = int(blob["num_sky_classes"])

            # --- labels (fall back to weather_code_id from exo) ---
            if "weather_label" in keys:
                y = np.asarray(blob[keys["weather_label"]]).astype(np.int64)
            elif "exo_categorical" in keys and \
                    "weather_code_id" in blob[keys["exo_categorical"]]:
                y = np.asarray(
                    blob[keys["exo_categorical"]]["weather_code_id"]).astype(np.int64)
            else:
                y = np.zeros(n, dtype=np.int64)

            # --- runway padding to N_max ---
            if R > self.N_max:
                logger.warning(
                    "[Dataset] %s has %d runways > N_max=%d; truncating.",
                    icao, R, self.N_max)
                Xp = X[:, : self.N_max]
            elif R < self.N_max:
                Xp = np.zeros((n, self.N_max, T, C), dtype=np.float32)
                Xp[:, :R] = X
            else:
                Xp = X
            Xp = np.ascontiguousarray(Xp)

            mask = np.zeros((n, self.N_max), dtype=bool)
            mask[:, : min(R, self.N_max)] = True

            # --- optional deterministic subsampling ---
            if max_samples_per_airport is not None and n > max_samples_per_airport:
                idx = np.linspace(0, n - 1, max_samples_per_airport).round().astype(int)
                Xp, y, mask = Xp[idx], y[idx], mask[idx]
                if "timestamps" in keys:
                    blob["__ts_sampled__"] = np.asarray(
                        blob[keys["timestamps"]])[idx]
                    keys["timestamps"] = "__ts_sampled__"
                if "exo_categorical" in keys:
                    blob["__exocat_sampled__"] = {
                        k: np.asarray(v)[idx]
                        for k, v in blob[keys["exo_categorical"]].items()
                    }
                    keys["exo_categorical"] = "__exocat_sampled__"
                if "exo_continuous" in keys:
                    blob["__exocont_sampled__"] = np.asarray(
                        blob[keys["exo_continuous"]])[idx]
                    keys["exo_continuous"] = "__exocont_sampled__"
                n = max_samples_per_airport

            # --- timestamps ---
            if "timestamps" in keys:
                ts = np.asarray(blob[keys["timestamps"]]).astype("datetime64[ns]")
                ts = ts.astype(np.int64)
            else:
                ts = np.full(n, -1, dtype=np.int64)

            # --- exogenous categorical ---
            if "exo_categorical" in keys:
                raw = blob[keys["exo_categorical"]]
                for cname, cvals in raw.items():
                    cvals = np.asarray(cvals).astype(np.int64)
                    if cname not in self._exo_cat:
                        self._exo_cat[cname] = []
                        if cname not in self.exo_categorical_names:
                            self.exo_categorical_names.append(cname)
                    # all airports must contribute rows to keep tensor shapes equal
                    self._exo_cat[cname].append(cvals)
                cat_names_here = list(raw.keys())
            else:
                cat_names_here = []

            # airports with no exo data still need placeholder rows
            for cname in self.exo_categorical_names:
                if cname not in cat_names_here:
                    self._exo_cat[cname].append(np.zeros(n, dtype=np.int64))

            # --- exogenous continuous ---
            if "exo_continuous" in keys:
                cont = np.asarray(blob[keys["exo_continuous"]], dtype=np.float32)
                if cont.ndim == 1:
                    cont = cont[:, None]
                if self.exo_continuous_names:
                    names = self.exo_continuous_names
                elif "exo_continuous_names" in blob:
                    names = list(blob["exo_continuous_names"])
                    self.exo_continuous_names = names
                else:
                    names = [f"cont_{i}" for i in range(cont.shape[1])]
                    self.exo_continuous_names = names
                for j, cname in enumerate(names[: cont.shape[1]]):
                    if cname not in self._exo_cont:
                        self._exo_cont[cname] = []
                    self._exo_cont[cname].append(cont[:, j])
            else:
                for cname in self.exo_continuous_names:
                    self._exo_cont[cname].append(np.zeros(n, dtype=np.float32))

            self._X.append(Xp)
            self._y.append(y)
            self._mask.append(mask)
            self._ts.append(ts)
            self._airport_id.append(np.full(n, aid, dtype=np.int64))
            self.airport_names.append(icao)

            logger.info(
                "[Dataset] %-6s %-5s n=%-6d runways=%d -> padded to N_max=%d",
                icao, split, n, R, self.N_max)

        if not self._X:
            raise RuntimeError(
                f"No usable airports for split '{split}'. Skipped: {self.skipped}")

        # concatenate across airports
        self.X = torch.from_numpy(np.concatenate(self._X, axis=0))
        self.y = torch.from_numpy(np.concatenate(self._y, axis=0))
        self.node_mask = torch.from_numpy(np.concatenate(self._mask, axis=0))
        self.timestamps = torch.from_numpy(np.concatenate(self._ts, axis=0))
        self.airport_id = torch.from_numpy(np.concatenate(self._airport_id, axis=0))

        self.exo_categorical = {
            k: torch.from_numpy(np.concatenate(v, axis=0))
            for k, v in self._exo_cat.items()
        }
        self.exo_continuous = {
            k: torch.from_numpy(np.concatenate(v, axis=0))
            for k, v in self._exo_cont.items()
        }

        # infer vocab sizes for the exo config
        for k, v in self.exo_categorical.items():
            observed = int(v.max().item()) + 1 if v.numel() else 2
            self.cat_vocab_sizes[k] = max(observed,
                                          _DEFAULT_CAT_VOCAB.get(k, 2))

        # ---- Min-Max normalization over the runway channels ----
        # Applied AFTER padding, and padded runway slots are frozen to the
        # normalized minimum so they cannot contribute variance. Only real
        # nodes are used to derive the bounds, and bounds derived from the
        # train split are reused verbatim for val/test.
        if self.normalize:
            real = self.node_mask.unsqueeze(-1)              # (N, N_max, 1)
            lo, hi = self._resolve_bounds(real)
            span = torch.clamp(hi - lo, min=1e-8)
            Xn = (self.X - lo) / span
            if self.clip:
                Xn = torch.clamp(Xn, 0.0, 1.0)
            keep = real.unsqueeze(-1)                        # (N, N_max, 1, 1)
            Xn = torch.where(keep, Xn, torch.zeros_like(Xn))
            self.X = Xn.contiguous()
            self.feature_bounds = (lo, hi)
            logger.info(
                "[Dataset] Min-Max bounds (%s): lo=%s hi=%s",
                self.split,
                np.round(lo.numpy(), 4).tolist(),
                np.round(hi.numpy(), 4).tolist(),
            )

        self.num_samples = self.X.shape[0]
        self.num_runways = self.X.shape[1]
        self.seq_len = self.X.shape[2]
        self.num_channels = self.X.shape[3]

    def _resolve_bounds(self, real):
        """Return per-channel (lo, hi) tensors over real (non-padded) nodes."""
        if self.feature_bounds is not None:
            lo, hi = self.feature_bounds
            lo = torch.as_tensor(lo, dtype=torch.float32).reshape(-1)
            hi = torch.as_tensor(hi, dtype=torch.float32).reshape(-1)
            return lo, hi
        C = self.X.shape[-1]
        node_ok = real.squeeze(-1)                    # (N, N_max) bool
        sel = self.X[node_ok]                         # (M, T, C)
        lo = sel.amin(dim=(0, 1))
        hi = sel.amax(dim=(0, 1))
        return lo, hi

    # -- Dataset protocol ---------------------------------------------------
    def __len__(self):
        return self.num_samples

    def __getitem__(self, i):
        exo_cat = {k: v[i] for k, v in self.exo_categorical.items()}
        exo_cont = {k: v[i] for k, v in self.exo_continuous.items()}
        meta = {
            "timestamp": self.timestamps[i],
            "airport_id": self.airport_id[i],
            "n_runways": int(self.node_mask[i].sum().item()),
        }
        return (self.X[i], self.y[i], self.node_mask[i], exo_cat, exo_cont, meta)

    # -- convenience --------------------------------------------------------
    def describe(self):
        return (
            f"{self.split}: {self.num_samples} samples | "
            f"airports={self.airport_names} | "
            f"X=({self.num_samples}, {self.num_runways}, {self.seq_len}, "
            f"{self.num_channels}) | "
            f"exo_cat={list(self.exo_categorical)} | "
            f"exo_cont={list(self.exo_continuous)}"
        )

    def denormalize(self, x):
        """Invert the per-channel Min-Max scaling (for physical read-outs).

        Accepts a tensor/array shaped ``(..., C)``.
        """
        if not self.normalize or self.feature_bounds is None:
            return x
        lo, hi = self.feature_bounds
        if torch.is_tensor(x):
            return x * (hi.to(x.device) - lo.to(x.device)) + lo.to(x.device)
        lo, hi = lo.numpy(), hi.numpy()
        return np.asarray(x) * (hi - lo) + lo

    def get_bounds(self):
        """Return ``(lo, hi)`` numpy arrays of shape ``(C,)``, or ``None``."""
        if self.feature_bounds is None:
            return None
        lo, hi = self.feature_bounds
        return lo.numpy(), hi.numpy()


def _collate(batch):
    """Collate the 6-tuple, merging the per-sample dicts and meta."""
    xs, ys, ms, cats, conts, metas = zip(*batch)

    X = torch.stack(xs, dim=0)
    y = torch.stack(ys, dim=0)
    mask = torch.stack(ms, dim=0)

    cat_keys = cats[0].keys()
    exo_cat = {k: torch.stack([c[k] for c in cats], dim=0) for k in cat_keys}

    cont_keys = conts[0].keys()
    exo_cont = {k: torch.stack([c[k] for c in conts], dim=0) for k in cont_keys}

    meta = {
        "timestamp": torch.stack([m["timestamp"] for m in metas], dim=0),
        "airport_id": torch.stack([m["airport_id"] for m in metas], dim=0),
        "n_runways": torch.tensor([m["n_runways"] for m in metas], dtype=torch.int64),
    }
    return X, y, mask, exo_cat, exo_cont, meta


# ----------------------------------------------------------------------------
# Public factory (this is what main.py imports)
# ----------------------------------------------------------------------------
def create_multi_airport_loaders(data_dir, batch_size=8, N_max=4,
                                 mix_ratio="uniform", num_workers=0,
                                 airport_list=None, max_samples_per_airport=None,
                                 shuffle_train=True, drop_last=False,
                                 splits=("train", "val", "test")):
    """Build ``(train_loader, val_loader, test_loader)`` for multi-airport training.

    Args:
        data_dir: directory holding ``{AIRPORT}_{split}.npy`` files
        batch_size: batch size
        N_max: maximum runway cardinality (padding target)
        mix_ratio: accepted for API compatibility with main.py
        num_workers: DataLoader workers
        airport_list: optional iterable of ICAO codes; default ZBAA/ZSPD/ZBAD/ZSSS
        max_samples_per_airport: cap samples per airport (deterministic subsample)
        shuffle_train: shuffle the training loader
        drop_last: drop the final partial training batch
        splits: which splits to build

    Returns:
        (train_loader, val_loader, test_loader) — a loader is ``None`` when the
        corresponding split has no files on disk.
    """
    # NOTE: the isinstance check must come FIRST — list("ZBAA,ZSPD") would
    # otherwise explode the string into individual characters.
    if isinstance(airport_list, str):
        airports = [a.strip() for a in airport_list.split(",") if a.strip()]
    elif airport_list:
        airports = list(airport_list)
    else:
        airports = list(DEFAULT_AIRPORTS)

    logger.info("=" * 70)
    logger.info("Multi-airport loaders")
    logger.info("  data_dir : %s", os.path.abspath(data_dir))
    logger.info("  airports : %s", airports)
    logger.info("  N_max    : %d", N_max)
    logger.info("  batch    : %d", batch_size)
    logger.info("=" * 70)

    datasets = {}

    # ---- train first: its Min-Max bounds are reused by val/test ----
    train_map = discover_airport_files(data_dir, airports, split="train")
    train_ds = MultiAirportDataset(
        train_map, split="train", N_max=N_max,
        max_samples_per_airport=max_samples_per_airport,
    )
    datasets["train"] = train_ds
    logger.info("[Dataset] %s", train_ds.describe())
    bounds = train_ds.feature_bounds

    for split in [s for s in splits if s != "train"]:
        try:
            file_map = discover_airport_files(data_dir, airports, split=split)
        except FileNotFoundError as err:
            logger.warning("[Dataset] no '%s' split available: %s", split, err)
            datasets[split] = None
            continue
        datasets[split] = MultiAirportDataset(
            file_map, split=split, N_max=N_max,
            max_samples_per_airport=None,      # never subsample eval splits
            feature_bounds=bounds,             # reuse train scaling
        )
        logger.info("[Dataset] %s", datasets[split].describe())

    train_ds = datasets.get("train")
    if train_ds is None:
        raise RuntimeError("Training split could not be built.")

    # ---- infer/patch exo_config so the METAR injection path is actually used.
    # Without this the model silently runs with use_exogenous=False and the
    # macroscopic context injection described in the paper is disabled.
    exo_config = build_exo_config(
        cat_names=list(train_ds.exo_categorical.keys()),
        cat_vocab_sizes=train_ds.cat_vocab_sizes,
        cont_names=list(train_ds.exo_continuous.keys()),
    )
    logger.info("[Dataset] inferred exo_config: %s", exo_config)
    logger.info("[Dataset] N_max=%d  T=%d  C=%d  classes=%s",
                train_ds.num_runways, train_ds.seq_len, train_ds.num_channels,
                int(train_ds.y.max().item()) + 1)
    logger.info("[Dataset] (call set_exo_config(config, loaders) to inject it)")

    loaders = {}
    for split, ds in datasets.items():
        if ds is None:
            loaders[split] = None
            continue
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train" and shuffle_train),
            num_workers=num_workers,
            drop_last=(split == "train" and drop_last),
            collate_fn=_collate,
            pin_memory=torch.cuda.is_available(),
        )

    return loaders["train"], loaders.get("val"), loaders.get("test")


def set_exo_config(config, train_loader):
    """Attach an inferred ``exo_config`` to *config* so METAR is actually used.

    ``UnifiedSeries2Vec.__init__`` reads ``config['exo_config']``; when absent it
    sets ``use_exogenous = False`` and the whole macroscopic-context-injection
    branch is skipped. Call this after building the loaders and before the model
    is constructed.
    """
    ds = train_loader.dataset
    config["exo_config"] = build_exo_config(
        cat_names=list(ds.exo_categorical.keys()),
        cat_vocab_sizes=ds.cat_vocab_sizes,
        cont_names=list(ds.exo_continuous.keys()),
    )
    return config["exo_config"]

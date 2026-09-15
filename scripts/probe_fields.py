"""字段自检 —— 只读，把 UI 要吃的真实字段打印成表。

用途：在写看板之前确认「数据契约 -> UI 组件」的映射没有遗漏，
避免画完才发现字段对不上。不修改任何文件，不下载任何东西。

    python scripts/probe_fields.py --data_dir subset/finetune --split test

输出四段：
    1. WindowSource 元信息与规模
    2. Window 的全部字段（含 24h 曲线的派生量）
    3. Prediction / RunwayState / Attribution 的全部字段
    4. 看板所需字段的可得性核对表（✅ 已有 / ⚠ 需后端补）
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 终端中文输出：PowerShell 默认 GBK 会乱码
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # pragma: no cover
    pass

import numpy as np  # noqa: E402

from aic.config import RISK_LEVELS  # noqa: E402
from aic.data.preprocess import ChannelMinMax  # noqa: E402
from aic.data.risk_labels import RiskThresholds  # noqa: E402
from aic.data.runway_heading import decompose_wind, runway_headings, wind_vector_to_dir  # noqa: E402
from aic.data.source import NpyWindowSource  # noqa: E402

WIND_X_COL, WIND_Y_COL = 1, 2
RULE = "=" * 78


def hr(title: str) -> None:
    print(f"\n{RULE}\n{title}\n{RULE}")


def fmt(v, nd: int = 3) -> str:
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    if isinstance(v, np.ndarray):
        return f"ndarray{tuple(v.shape)} dtype={v.dtype}"
    return repr(v)


# ---------------------------------------------------------------- 1. 元信息


def section_source(src: NpyWindowSource) -> None:
    hr("1. WindowSource 元信息")
    d = src.describe()
    for k, v in d.items():
        print(f"  {k:24s} {v}")

    print(f"\n  feature_names            {src.feature_names}")
    print(f"  exo_continuous_names     {src.exo_continuous_names}")
    print(f"  exo_config               {src.exo_config}")
    print(f"  N_max                    {src.N_max}")

    # 采样间隔：决定时间轴怎么画（能不能画连续色带）
    print("\n  各机场采样间隔（决定时间轴形态）：")
    per: dict = {}
    for w in src:
        per.setdefault(w.icao, []).append(w.timestamp)
    for icao in sorted(per):
        ts = np.sort(np.array(per[icao]))
        gap = np.diff(ts.astype("datetime64[m]").astype(int))
        print(f"    {icao}  n={len(ts):4d}  {str(ts[0])[:16]} -> {str(ts[-1])[:16]}  "
              f"median_gap={int(np.median(gap))}min  min={int(gap.min())}  max={int(gap.max())}")

    # 危险帧书签（演示视频必需）
    print("\n  规则口径的危险帧（回放书签候选）：")
    n = 0
    for w in src:
        if w.risk_level >= 1:
            n += 1
            if n <= 12:
                print(f"    {w.icao} {str(w.timestamp)[:16]}  {w.risk_name:4s}  {w.risk_reasons}")
    print(f"    合计 受限+危险 = {n} / {len(src)}")


# ---------------------------------------------------------------- 2. Window


def section_window(src: NpyWindowSource) -> None:
    hr("2. Window 字段（系统最小数据单元）")
    w = src[0]
    print(f"  icao={w.icao} index={w.index} timestamp={w.timestamp} "
          f"num_runways={w.num_runways} risk={w.risk_name}")
    print()
    print(f"  {'字段':28s} {'类型/形状':26s} 说明")
    print(f"  {'-'*28} {'-'*26} {'-'*24}")
    rows = [
        ("icao", w.icao, "机场四字码"),
        ("index", w.index, "数据源内序号 = 回放帧号"),
        ("timestamp", str(w.timestamp)[:16], "窗口结束时刻（预测目标 T+15min）"),
        ("num_runways", w.num_runways, "真实跑道数（2~4，变基数）"),
        ("runway", w.runway, "模型输入，已归一化，padding 为 0"),
        ("runway_raw", w.runway_raw, "物理量，归因/曲线用这个"),
        ("node_mask", w.node_mask, "True=真实跑道"),
        ("exo_categorical", w.exo_categorical, "METAR 离散量"),
        ("exo_continuous", w.exo_continuous, "标准化值（模型输入）"),
        ("exo_continuous_physical", {k: round(v, 3) for k, v in w.exo_continuous_physical.items()},
         "物理量（阈值/归因/界面必须用这个）"),
        ("weather_label", w.weather_label, "原始 21 类天气码（仅参考）"),
        ("risk_level", w.risk_level, f"规则口径等级 = {w.risk_name}"),
        ("risk_reasons", w.risk_reasons, "规则触发原因"),
    ]
    for name, val, note in rows:
        print(f"  {name:28s} {str(val)[:26]:26s} {note}")

    print("\n  node_mask            ", w.node_mask)

    # 24h 曲线所需的派生量：验证每个时间步都能解出风速/风向
    print("\n  24h 曲线派生量验证（最后一个时间步）：")
    headings = runway_headings(w.icao, w.num_runways, warn_unverified=False)
    last = w.runway_raw[: w.num_runways, -1, :]
    print(f"    {'跑道':10s} {'风速':>7s} {'风向':>7s} {'顶风':>7s} {'侧风':>7s} {'顺风':>7s}  verified")
    for k in range(w.num_runways):
        sp = float(np.hypot(last[k, WIND_X_COL], last[k, WIND_Y_COL]))
        dr = wind_vector_to_dir(float(last[k, WIND_X_COL]), float(last[k, WIND_Y_COL]))
        dd = decompose_wind(sp, dr, headings[k].heading_true_deg)
        print(f"    {headings[k].designator:10s} {sp:7.1f} {dr:7.1f} "
              f"{dd['headwind']:7.1f} {dd['abs_crosswind']:7.1f} {dd['tailwind']:7.1f}  "
              f"{headings[k].verified}")

    # 时间轴曲线的最小/最大值域（给前端定坐标轴）
    wind_max = []
    vis_min = []
    for i in range(len(src)):
        ww = src[i]
        if ww.icao != w.icao:
            continue
        raw = ww.runway_raw[: ww.num_runways, :, :]
        sp = np.hypot(raw[:, :, WIND_X_COL], raw[:, :, WIND_Y_COL])
        wind_max.append(float(sp.max()))
        vis_min.append(float(ww.exo_continuous_physical.get("visibility", float("nan"))))
    print(f"\n  坐标轴值域（{w.icao}）：max风速 {max(wind_max):.1f} m/s  "
          f"min能见度 {np.nanmin(vis_min):.2f} mi  max能见度 {np.nanmax(vis_min):.2f} mi")


# ---------------------------------------------------------------- 3. Prediction


def section_prediction(src: NpyWindowSource, checkpoint: str, device: str) -> None:
    hr("3. Prediction / RunwayState / Attribution 字段")
    from aic.inference.predictor import TorchPredictor
    from aic.models import AeroWF

    model = AeroWF.load(checkpoint, map_location="cpu") if checkpoint else AeroWF(src.model_config())
    predictor = TorchPredictor(model, device=device)
    pred = predictor.predict([src[0]])[0]

    print("  Prediction:")
    for k in ("icao", "timestamp", "level", "level_name", "probs", "num_runways",
              "confidence", "latency_ms", "label_reasons"):
        print(f"    {k:18s} {str(getattr(pred, k))[:60]}")

    print("\n  RunwayState（跑道级物理量，UI 的风分解表用它）:")
    if pred.runway_states:
        rs = pred.runway_states[0]
        for k in ("index", "designator", "wind_speed", "wind_dir",
                  "headwind", "crosswind", "tailwind"):
            print(f"    {k:18s} {getattr(rs, k)}")
        print(f"    -> 共 {len(pred.runway_states)} 条跑道")
        print("    ⚠ 无 severity 字段，阈值刻度需在前端/后端按 RiskThresholds 自行归一")
    else:
        print("    (空)")

    print("\n  Attribution（触发变量，UI 的归因卡用它）:")
    for a in pred.attribution:
        print(f"    name={a.name:12s} value={a.value:8.2f} unit={a.unit:5s} "
              f"severity={a.severity:6.3f} runway_index={a.runway_index}")
        print(f"      detail: {a.detail}")

    print("\n  阈值表（画刻度线用）：")
    for k, v in RiskThresholds().to_dict().items():
        print(f"    {k:28s} {v}")

    print(f"\n  predictor.describe() = {predictor.describe()}")

# ---------------------------------------------------------------- 4. 核对表


def section_checklist() -> None:
    hr("4. 看板字段可得性核对表")
    items = [
        ("风险等级 / 概率 / 置信度", "已有", "Prediction.level / probs / confidence"),
        ("规则口径等级 + 触发原因", "已有", "Window.risk_level / risk_reasons"),
        ("跑道风分解（顶/侧/顺风）", "已有", "Prediction.runway_states[]"),
        ("触发变量 + 严重度", "已有", "Prediction.attribution[].severity"),
        ("跑道编号 18L/36R", "⚠ 需后端补", "runway_headings(); RunwayState.designator 偶为 #k"),
        ("跑道阈值刻度", "⚠ 需后端补", "RiskThresholds 需随 /api/meta 透出"),
        ("双口径一致性枚举", "⚠ 需后端补", "level vs risk_level 的 4 态判定"),
        ("24h 曲线（风速/侧风/能见度）", "⚠ 需后端补", "由 runway_raw + exo_physical 派生"),
        ("时间轴稀疏间隔标记", "⚠ 前端算", "相邻 timestamp 差 > 30min 画斜纹"),
        ("危险帧书签", "⚠ 需后端补", "扫 risk_level>=2 或 pred.level==2"),
        ("时延 p50/p95/p99", "已有", "pipeline.latency_stats()"),
        ("硬件/后端信息", "已有", "predictor.describe()"),
        ("建议动作文案", "已有", "aic.system.risk.LEVEL_ACTION"),
        ("等级配色", "已有", "aic.system.risk.LEVEL_COLOR（Web 需重映射为十六进制）"),
    ]
    print(f"  {'UI 元素':30s} {'状态':12s} 来源")
    print(f"  {'-'*30} {'-'*12} {'-'*36}")
    for name, st, src_ in items:
        print(f"  {name:30s} {st:12s} {src_}")


def main() -> None:
    p = argparse.ArgumentParser(description="看板字段自检（只读）")
    p.add_argument("--data_dir", default="subset/finetune")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--checkpoint", default="weights/risk_best.pth")
    p.add_argument("--device", default="cpu")
    p.add_argument("--airports", default="")
    p.add_argument("--bounds", default="", help="训练集落盘的 bounds.json；val/test 必须给，否则归一化泄漏")
    args = p.parse_args()

    airports = [a for a in args.airports.split(",") if a] or None

    # val/test 必须复用训练集的归一化参数，否则统计量会泄漏
    bounds_path = args.bounds
    if not bounds_path and args.split != "train":
        cand = os.path.join(os.path.dirname(os.path.abspath(args.checkpoint)), "bounds.json")
        if os.path.isfile(cand):
            bounds_path = cand

    print(f"数据目录 {args.data_dir} / split={args.split} / checkpoint={args.checkpoint}")
    print(f"归一化 bounds: {bounds_path or '（未提供 —— 将在本 split 上拟合，存在泄漏）'}")
    bounds = ChannelMinMax.load(bounds_path) if bounds_path else None
    src = NpyWindowSource(args.data_dir, split=args.split, airports=airports, bounds=bounds)
    print(f"载入 {len(src)} 个窗口")

    section_source(src)
    section_window(src)
    section_prediction(src, args.checkpoint, args.device)
    section_checklist()
    print("\n完成。以上均为实测字段，未修改任何文件。")


if __name__ == "__main__":
    main()

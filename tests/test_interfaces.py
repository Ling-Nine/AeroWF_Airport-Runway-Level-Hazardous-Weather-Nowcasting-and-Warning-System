"""接口与数值单元测试。

不依赖数据集文件 —— 全部用合成数据构造 Window，
这样测试可以在任何机器上秒级跑完：

    python -m pytest tests -q
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aic.config import RISK_DANGER, RISK_LEVELS, RISK_NORMAL, RISK_RESTRICTED, AeroWFConfig
from aic.data import (
    ChannelMinMax,
    ExoScaler,
    RiskThresholds,
    Window,
    WindowBatch,
    cohen_kappa,
    decompose_runways,
    decompose_wind,
    headings_for_icao,
    label_from_metar,
    pad_runways,
    runway_headings,
    runway_wind_series,
    wind_vector_to_dir,
)
from aic.data.runway_heading import designator_to_magnetic
from aic.data.source import compute_window_risk


# --------------------------------------------------------------------- 跑道几何


def test_designator_to_magnetic():
    assert designator_to_magnetic("18L/36R") == 180.0
    assert designator_to_magnetic("01/19") == 10.0
    assert designator_to_magnetic("17R/35L") == 170.0
    assert designator_to_magnetic("36") == 360.0


def test_runway_headings_cover_all_airports():
    """四个机场的跑道数与数据集 num_runways 一致（3/4/4/2）。"""
    for icao, n in (("ZBAA", 3), ("ZBAD", 4), ("ZSPD", 4), ("ZSSS", 2)):
        hs = runway_headings(icao, n, warn_unverified=False)
        assert len(hs) == n
        assert all(0.0 <= h.heading_true_deg < 360.0 for h in hs)


def test_runway_headings_rejects_mismatch():
    """跑道数与表不一致时必须报错，而不是静默用错的方位角。"""
    with pytest.raises(ValueError):
        runway_headings("ZBAA", 4, warn_unverified=False)


def test_wind_vector_roundtrip():
    for deg in (0.0, 45.0, 90.0, 180.0, 270.0, 359.0):
        speed = 7.5
        wx = speed * math.cos(math.radians(deg))
        wy = speed * math.sin(math.radians(deg))
        got = wind_vector_to_dir(wx, wy)
        assert abs((got - deg + 180) % 360 - 180) < 1e-6


def test_decompose_wind_pure_crosswind():
    """风正好垂直于跑道时，侧风 = 风速，顶风 = 0。"""
    d = decompose_wind(wind_speed=10.0, wind_dir_deg=270.0, heading_true_deg=180.0)
    assert abs(d["headwind"]) < 1e-9
    assert abs(d["abs_crosswind"] - 10.0) < 1e-9


def test_decompose_wind_pure_headwind():
    d = decompose_wind(wind_speed=10.0, wind_dir_deg=180.0, heading_true_deg=180.0)
    assert abs(d["headwind"] - 10.0) < 1e-9
    assert abs(d["abs_crosswind"]) < 1e-9


def test_decompose_wind_tailwind_is_negative_headwind():
    d = decompose_wind(wind_speed=8.0, wind_dir_deg=0.0, heading_true_deg=180.0)
    assert d["headwind"] < 0
    assert abs(d["tailwind"] + d["headwind"]) < 1e-9


# --------------------------------------------------------------------- 风险标签


def test_label_normal_when_cavok():
    d = label_from_metar(visibility_mi=10.0, cloud_height_ft=5000,
                         weather_code_id=2, is_cavok=True)
    assert d.level == RISK_NORMAL
    assert "CAVOK" in d.reasons


def test_label_danger_on_low_visibility():
    d = label_from_metar(visibility_mi=0.2, cloud_height_ft=5000, weather_code_id=2)
    assert d.level == RISK_DANGER
    assert any("能见度" in r for r in d.reasons)


def test_label_restricted_on_moderate_visibility():
    d = label_from_metar(visibility_mi=1.5, cloud_height_ft=5000, weather_code_id=2)
    assert d.level == RISK_RESTRICTED


def test_label_danger_on_crosswind():
    d = label_from_metar(visibility_mi=10.0, cloud_height_ft=5000,
                         weather_code_id=2, abs_crosswind_ms=18.0)
    assert d.level == RISK_DANGER
    assert any("侧风" in r for r in d.reasons)


def test_label_severe_weather_code_is_danger():
    d = label_from_metar(visibility_mi=10.0, cloud_height_ft=5000, weather_code_id=5)
    assert d.level == RISK_DANGER


def test_label_gust_at_least_restricted():
    d = label_from_metar(visibility_mi=10.0, cloud_height_ft=5000,
                         weather_code_id=2, has_gust=True)
    assert d.level == RISK_RESTRICTED


def test_label_thresholds_are_overridable():
    th = RiskThresholds(vis_danger_mi=5.0, vis_restricted_mi=8.0)
    d = label_from_metar(visibility_mi=6.0, cloud_height_ft=5000,
                         weather_code_id=2, thresholds=th)
    assert d.level == RISK_RESTRICTED  # 6 < 8 但不是 < 5


def test_cohen_kappa_perfect_and_chance():
    a = [0, 1, 2, 0, 1, 2]
    assert abs(cohen_kappa(a, a) - 1.0) < 1e-9
    # 完全反向的两份标注，一致性应远低于 1
    assert cohen_kappa([0, 0, 0], [1, 1, 1]) < 0.5


# --------------------------------------------------------------------- 预处理


def test_channel_minmax_roundtrip():
    rng = np.random.default_rng(0)
    arr = rng.normal(size=(3, 20, 11)).astype(np.float32) * 100 + 50
    nz = ChannelMinMax().fit([arr])
    scaled = nz.transform(arr)
    assert scaled.min() >= 0.0 and scaled.max() <= 1.0
    back = nz.inverse_transform(scaled)
    assert np.allclose(back, arr, atol=1e-3)


def test_channel_minmax_ignores_padding():
    """掩码外的槽位不应影响 bounds —— 否则虚拟跑道会把最小值拉到 0。"""
    real = np.full((2, 10, 5), 100.0, dtype=np.float32)
    padded = np.zeros((4, 10, 5), dtype=np.float32)
    padded[:2] = real
    mask = np.array([True, True, False, False])

    nz = ChannelMinMax().fit([padded], [mask])
    assert np.allclose(nz.x_min, 100.0)
    assert np.allclose(nz.x_max, 100.0)


def test_exoscaler_inverse_standard():
    sc = ExoScaler(spec={"visibility": {"mean": 5.779, "std": 0.697}})
    assert abs(sc.inverse("visibility", 0.0) - 5.779) < 1e-3


def test_exoscaler_inverse_log1p():
    """cloud_height 走 log1p：反变换必须是 expm1。"""
    sc = ExoScaler(spec={"cloud_height": {"transform": "log1p", "mean": 9.0949, "std": 0.25}})
    got = sc.inverse("cloud_height", 0.0)
    assert abs(got - math.expm1(9.0949)) < 1e-3
    assert got > 1000  # 量级应是英尺


def test_exoscaler_missing_spec_passthrough():
    sc = ExoScaler(spec={})
    assert sc.inverse("unknown", 3.5) == 3.5


# --------------------------------------------------------------------- 统一风分解
#
# 这几项锁住「数据源算标签 / 归因面板 / 看板跑道表」共用的那一份实现。
# 早先同一套三角函数在四处各写了一遍，任何一处约定改动都会静默算错其余三处。


def _wind_array(n: int, t: int = 4, c: int = 11, wx: float = 15.0, wy: float = 0.0):
    """构造 (N_max, T, C) 的原始跑道数组，只设最后一步的风矢量。"""
    arr = np.zeros((4, t, c), dtype=np.float32)
    arr[:n, -1, 1] = wx
    arr[:n, -1, 2] = wy
    return arr


def test_pad_runways_shapes_and_mask():
    arr = np.ones((3, 5, 11), dtype=np.float32)
    out, mask = pad_runways(arr, 4)
    assert out.shape == (4, 5, 11)
    assert mask.tolist() == [True, True, True, False]
    assert out[3].sum() == 0.0            # 填充槽必须为零
    assert np.allclose(out[:3], 1.0)      # 真实跑道原样保留


def test_pad_runways_rejects_overflow():
    with pytest.raises(ValueError):
        pad_runways(np.zeros((5, 5, 11), dtype=np.float32), 4)


def test_decompose_runways_agrees_with_scalar_helper():
    """批量实现与单跑道标量实现必须给出同一结果（防两套口径漂移）。"""
    arr = _wind_array(3, wx=15.0, wy=0.0)
    headings = runway_headings("ZBAA", 3, warn_unverified=False)
    rows = decompose_runways(arr, 3, headings)

    assert len(rows) == 3
    for rw, h in zip(rows, headings):
        ref = decompose_wind(rw.wind_speed, rw.wind_dir, h.heading_true_deg)
        assert rw.usable
        assert abs(rw.headwind - ref["headwind"]) < 1e-9
        assert abs(rw.crosswind - ref["crosswind"]) < 1e-9
        assert abs(rw.tailwind - ref["tailwind"]) < 1e-9
        assert rw.designator == h.designator


def test_decompose_runways_without_headings_is_not_usable():
    rows = decompose_runways(_wind_array(2), 2, None)
    assert all(not r.usable for r in rows)
    assert all(r.crosswind is None for r in rows)
    assert all(r.wind_speed > 0 for r in rows)          # 风速仍应给出
    assert all(r.designator == f"#{k}" for k, r in enumerate(rows))


def test_runway_wind_series_takes_worst_runway_per_step():
    arr = np.zeros((4, 5, 11), dtype=np.float32)
    # 第 0 条跑道每步风速递增，其余跑道恒定
    arr[0, :, 1] = np.arange(5, dtype=np.float32)
    headings = runway_headings("ZBAA", 3, warn_unverified=False)
    speeds, crosses = runway_wind_series(arr, 3, headings)
    assert speeds == sorted(speeds)                      # 取最严 -> 单调不减
    assert len(crosses) == len(speeds)


def test_runway_wind_series_no_headings_omits_crosswind():
    speeds, crosses = runway_wind_series(_wind_array(2), 2, None)
    assert len(speeds) == 4
    assert crosses == []                                 # 无方位角 -> 不画侧风线


def test_headings_for_icao_caches_and_degrades():
    hs = headings_for_icao("ZBAA", 3)
    assert hs is not None and len(hs) == 3
    assert headings_for_icao("ZBAA", 3) is hs            # 命中缓存，同一对象
    assert headings_for_icao("XXXX", 2) is None          # 未收录机场
    assert headings_for_icao("ZBAA", 4) is None          # 跑道数不匹配
    assert headings_for_icao("ZBAA", 0) is None


def test_compute_window_risk_matches_label_from_metar():
    """数据源与实时源共用的窗口级风险函数，必须与阈值表口径一致。"""
    headings = runway_headings("ZBAA", 3, warn_unverified=False)
    exo_cat = {"weather_code_id": 2, "has_gust": 0, "is_cavok": 0}

    # 平静：低风速、能见度好 -> 正常
    level, _ = compute_window_risk(
        _wind_array(3, wx=2.0), 3, headings, exo_cat,
        {"visibility": 6.0, "cloud_height": 8000.0},
    )
    assert level == RISK_NORMAL

    # 强侧风：正北风 20 m/s 吹 18L/36R（方位 180°）-> 纯顺风，不算侧风
    level_head, _ = compute_window_risk(
        _wind_array(3, wx=0.0, wy=20.0), 3, headings, exo_cat,
        {"visibility": 6.0, "cloud_height": 8000.0},
    )
    assert level_head == RISK_DANGER                   # 风速 20 触顶

    # 低能见度 -> 危险
    level_vis, reasons = compute_window_risk(
        _wind_array(3, wx=1.0), 3, headings, exo_cat,
        {"visibility": 0.2, "cloud_height": 8000.0},
    )
    assert level_vis == RISK_DANGER
    assert any("能见度" in r for r in reasons)


# --------------------------------------------------------------------- 数据契约


def _make_window(icao="ZBAA", n=3, t=96, c=11, seed=0) -> Window:
    rng = np.random.default_rng(seed)
    raw = np.zeros((4, t, c), dtype=np.float32)
    raw[:n] = rng.normal(size=(n, t, c)).astype(np.float32)
    norm = raw.copy()
    mask = np.zeros((4,), dtype=bool)
    mask[:n] = True
    return Window(
        icao=icao, index=0, timestamp=np.datetime64("2025-07-14T14:30:00"),
        num_runways=n, runway=norm, runway_raw=raw, node_mask=mask,
        exo_categorical={"weather_code_id": 2, "sky_condition": 0,
                         "has_gust": 0, "is_cavok": 1},
        exo_continuous={"visibility": 0.0, "cloud_height": 0.0, "gust_speed": 0.0},
        exo_continuous_physical={"visibility": 5.9, "cloud_height": 10000.0, "gust_speed": 0.0},
        weather_label=2, risk_level=RISK_NORMAL, risk_reasons=["CAVOK"],
    )


def test_window_real_runway_excludes_padding():
    w = _make_window(n=3)
    assert w.real_runway.shape == (3, 96, 11)


def test_window_batch_shapes():
    ws = [_make_window(n=n, seed=i) for i, n in enumerate((2, 3, 4))]
    b = WindowBatch.from_windows(ws)
    assert b.size == 3
    assert b.x.shape == (3, 4, 96, 11)
    assert b.node_mask.shape == (3, 4)
    assert b.node_mask.sum() == 2 + 3 + 4
    assert b.exo_categorical["weather_code_id"].shape == (3,)
    assert b.exo_continuous["visibility"].shape == (3,)


def test_window_batch_tolerates_missing_keys():
    ws = [_make_window(), _make_window()]
    ws[1].exo_categorical.pop("has_gust")
    b = WindowBatch.from_windows(ws)
    assert b.exo_categorical["has_gust"].tolist() == [0, 0]


# --------------------------------------------------------------------- 模型


def _cfg() -> AeroWFConfig:
    return AeroWFConfig(
        input_channels=11, seq_len=96, N_max=4,
        emb_size=32, rep_size=64, dim_ff=64, gnn_hidden=32,
        encoder_num_heads=2, encoder_num_layers=2,
        exo_config={"categorical": {"weather_code_id": {"vocab_size": 21},
                                    "sky_condition": {"vocab_size": 8},
                                    "has_gust": {"vocab_size": 2},
                                    "is_cavok": {"vocab_size": 2}},
                    "continuous": ["visibility", "cloud_height", "gust_speed"]},
    )


def test_model_forward_risk_shapes():
    import torch
    from aic.models import AeroWF

    model = AeroWF(_cfg()).eval()
    x = torch.randn(3, 4, 96, 11)
    node_mask = torch.tensor([[True, True, False, False],
                              [True, True, True, False],
                              [True, True, True, True]])
    cat = {k: torch.zeros(3, dtype=torch.long) for k in
           ("weather_code_id", "sky_condition", "has_gust", "is_cavok")}
    cont = {k: torch.zeros(3) for k in ("visibility", "cloud_height", "gust_speed")}

    with torch.no_grad():
        logits = model(x, task="risk", exo_categorical=cat,
                       exo_continuous=cont, node_mask=node_mask)
    assert logits.shape == (3, len(RISK_LEVELS))


def test_model_represent_and_other_heads():
    import torch
    from aic.models import AeroWF

    model = AeroWF(_cfg()).eval()
    x = torch.randn(2, 4, 96, 11)
    with torch.no_grad():
        rep = model(x, task="represent")
        fc = model(x, task="forecast")
        im = model(x, task="impute")
    assert rep.shape == (2, model.fusion.output_dim)
    assert fc.shape == (2, _cfg().num_forecast_steps, 2)
    assert im.shape == (2, 96, 11)


def test_model_rejects_bad_task():
    import torch
    from aic.models import AeroWF

    model = AeroWF(_cfg())
    with pytest.raises(ValueError):
        model(torch.randn(2, 4, 96, 11), task="nope")


def test_model_save_load_roundtrip(tmp_path):
    import torch
    from aic.models import AeroWF

    model = AeroWF(_cfg()).eval()
    path = str(tmp_path / "m.pth")
    model.save(path)
    loaded = AeroWF.load(path)
    x = torch.randn(2, 4, 96, 11)
    with torch.no_grad():
        assert torch.allclose(model(x, task="risk"), loaded(x, task="risk"), atol=1e-6)


# --------------------------------------------------------------------- 预测器与归因


def test_torch_predictor_returns_prediction_per_window():
    from aic.inference import TorchPredictor
    from aic.models import AeroWF

    pred = TorchPredictor(AeroWF(_cfg()), device="cpu")
    ws = [_make_window(n=n, seed=i) for i, n in enumerate((2, 3, 4))]
    out = pred.predict(ws)
    assert len(out) == 3
    for p, w in zip(out, ws):
        assert p.icao == w.icao
        assert 0 <= p.level < len(RISK_LEVELS)
        assert abs(float(p.probs.sum()) - 1.0) < 1e-5
        assert p.num_runways == w.num_runways


def test_torch_predictor_empty_input():
    from aic.inference import TorchPredictor
    from aic.models import AeroWF

    pred = TorchPredictor(AeroWF(_cfg()), device="cpu")
    assert pred.predict([]) == []


def test_attribution_produces_runway_states():
    from aic.inference import TorchPredictor
    from aic.models import AeroWF

    w = _make_window(n=3)
    # 造一个正西风 15 m/s（wind_x = 15, wind_y = 0）
    w.runway_raw[:3, -1, 1] = 15.0
    w.runway_raw[:3, -1, 2] = 0.0

    pred = TorchPredictor(AeroWF(_cfg()), device="cpu")
    p = pred.predict([w])[0]

    assert len(p.runway_states) == 3
    rs = p.runway_states[0]
    assert abs(rs.wind_speed - 15.0) < 1e-5
    assert abs(rs.wind_dir - 0.0) < 1e-5
    # ZBAA 18L/36R 方位 180°，正北风 -> 纯顺风
    assert abs(rs.crosswind) < 1e-4
    assert rs.tailwind > 0


def test_attribution_ranks_by_severity():
    from aic.inference.attribution import PhysicsAttributor

    w = _make_window(n=3)
    w.runway_raw[:3, -1, 1] = 20.0   # 强风
    w.runway_raw[:3, -1, 2] = 0.0
    w.exo_continuous_physical["visibility"] = 0.5

    states, items = PhysicsAttributor(top_k=3).compute(w)
    severities = [i.severity for i in items]
    assert severities == sorted(severities, reverse=True), "归因项应按严重度降序"


def test_attribution_missing_heading_degrades_gracefully():
    """未知机场不应崩，只是不做跑道分解（侧风为 None）。"""
    from aic.inference.attribution import PhysicsAttributor

    w = _make_window(icao="XXXX", n=2)
    states, items = PhysicsAttributor().compute(w, icao="XXXX")
    assert len(states) == 2
    assert all(not s.usable for s in states)
    assert all(s.crosswind is None for s in states)
    # 无分解时仍应给出风速归因，只是不带侧风项
    assert any(i.name == "风速" for i in items)
    assert not any(i.name == "侧风" for i in items)


# --------------------------------------------------------------------- 实时流


DATA_DIR = "subset/finetune"
BOUNDS_PATH = "weights/bounds.json"


def _test_source():
    """构造 test 段数据源。

    显式传入训练集落盘的 bounds，避免"在 test 上重新拟合"触发泄漏警告 ——
    本测试关心的是机场/跑道数契约，不希望被无关警告淹没。
    """
    from aic.data import NpyWindowSource

    bounds = ChannelMinMax.load(BOUNDS_PATH) if os.path.isfile(BOUNDS_PATH) else None
    return NpyWindowSource(DATA_DIR, split="test", normalize=True, bounds=bounds)


@pytest.mark.skipif(not os.path.isdir(DATA_DIR), reason="需要 subset/finetune 数据")
def test_live_source_pins_its_airport_and_runway_count():
    """`LiveStreamSource` 的 icao / num_runways 在构造后固定 —— 换机场必须新建。

    这是实时看板"切机场"正确性的契约：早先 `LiveFeed` 只在 `_live is None` 时构造，
    换机场后复用旧实例，于是 ZBAD（4 条跑道）的观测被按 ZBAA（3 条）切片、
    并用 ZBAA 的跑道方位算侧风，快照上却标着 ZBAD —— 数据静默错位。
    """
    from aic.data import LiveStreamSource, observations_from_window

    src = _test_source()
    for icao in ("ZBAA", "ZBAD", "ZSSS"):
        first = next((w for w in src if w.icao == icao), None)
        if first is None:
            continue
        live = LiveStreamSource(src, num_runways=first.num_runways, icao=icao)
        assert live.icao == icao
        assert live.num_runways == first.num_runways

        obs = observations_from_window(first)
        win = live.push_many(obs)
        assert win is not None, "攒满 96 步后应产出窗口"
        assert win.icao == icao
        assert win.num_runways == first.num_runways
        assert win.runway.shape[0] == src.N_max
        assert win.node_mask.sum() == first.num_runways


@pytest.mark.skipif(not os.path.isdir(DATA_DIR), reason="需要 subset/finetune 数据")
def test_live_source_rejects_observation_with_wrong_runway_slots():
    """观测张量的槽位数必须等于参照源的 N_max，否则应显式报错而非静默截断。"""
    from aic.data import LiveStreamSource

    src = _test_source()
    live = LiveStreamSource(src, num_runways=3, icao="ZBAA")

    class _BadObs:
        runway = np.zeros((2, 11), dtype=np.float32)     # N_max 应为 4
        timestamp = np.datetime64("2025-01-01T00:00")
        num_runways = 3
        exo_categorical: dict = {}
        exo_continuous: dict = {}
        exo_continuous_physical: dict = {}
        weather_label = -1

    with pytest.raises(ValueError):
        live.push(_BadObs())

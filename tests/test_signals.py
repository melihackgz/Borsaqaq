"""Madde 9: tarayıcı ve backtest AYNI sinyal fonksiyonunu kullanır; rejim (XU100 + breadth) ve göreceli güç."""
import numpy as np
import pandas as pd
import pytest

import backtest.engine as engine
import strategy.signals as signals
from backtest.engine import BacktestConfig, run_walk_forward_backtest
from config import REGIME_BREADTH_MIN_STOCKS, RS_LOOKBACK_DAYS, TZ
from data.bist_rules import is_at_ceiling
from strategy.analyzer import analyze_stock_swing
from strategy.signals import (
    at_ceiling_vec, compute_regime_series, compute_swing_frame, evaluate_live_regime, index_close_series, swing_checks,
)


def make_df(seed=0, n=200, start=40.0, end=90.0, noise=0.01, vol=3_000_000.0, end_day=None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    end_day = end_day or (pd.Timestamp.now(TZ).normalize() - pd.Timedelta(days=3))
    idx = pd.bdate_range(end=end_day, periods=n, tz=TZ)
    close = np.linspace(start, end, n) * (1 + rng.normal(0, noise, n))
    v = vol * (1 + np.abs(rng.normal(0, 0.5, n)))
    return pd.DataFrame({"Open": close * 0.998, "High": close * 1.003, "Low": close * 0.994, "Close": close, "Volume": v}, index=idx)


def make_index(df: pd.DataFrame, slope=0.0005, noise=0.002, seed=9) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 10_000 * np.cumprod(1 + slope + rng.normal(0, noise, len(df)))
    return pd.DataFrame({"Open": close, "High": close * 1.002, "Low": close * 0.998, "Close": close, "Volume": 1e9}, index=df.index)


# ---------------------------------------------------------------- vektörel tavan = skaler tavan
def test_vectorized_ceiling_matches_scalar_for_all_tick_bands():
    rng = np.random.default_rng(1)
    prev = pd.Series(np.concatenate([rng.uniform(1, 30, 400), rng.uniform(30, 600, 400), rng.uniform(600, 6000, 400)]))
    # fiyat: bazen tam tavan, bazen tavanın bir adım altı/üstü, bazen rastgele
    from data.bist_rules import get_bist_daily_limits, get_tick_size
    prices = []
    for pc in prev:
        _, ceil_p = get_bist_daily_limits(float(pc))
        prices.append(rng.choice([ceil_p, ceil_p - get_tick_size(ceil_p), ceil_p + get_tick_size(ceil_p), pc * rng.uniform(0.9, 1.1)]))
    price = pd.Series(prices)
    vec = at_ceiling_vec(price, prev)
    scalar = pd.Series([is_at_ceiling(float(p), float(pc)) for p, pc in zip(price, prev)])
    assert (vec.to_numpy() == scalar.to_numpy()).all()
    assert vec.any() and (~vec).any()


def test_ceiling_vec_handles_nan_and_nonpositive_prev_close():
    out = at_ceiling_vec(pd.Series([10.0, 10.0, 10.0]), pd.Series([np.nan, 0.0, -1.0]))
    assert not out.any()


# ---------------------------------------------------------------- canlı kontroller = çerçeve sütunları
@pytest.mark.parametrize("seed", range(6))
def test_live_analyzer_checks_equal_frame_columns(seed):
    df = make_df(seed)
    xu = make_index(df)
    for index_close in (None, xu["Close"]):
        item = analyze_stock_swing("TST", df, {"capital": 50_000, "risk_pct": 1.0, "comm": 0.0005, "bsmv": 0.05, "slip": 0.001},
                                   float(signals.atr(df).iloc[-1]), index_close=index_close)
        frame = compute_swing_frame(df, index_close=index_close)
        expected = swing_checks(frame.iloc[-1], use_rs=index_close is not None)
        # Seans içi yarım mum düzeltmesi yalnızca "bugün" verisinde devreye girer; test verisi geçmiş günlerde biter.
        assert [ok for _, ok in item["Kontroller"]] == [ok for _, ok in expected]
        assert item["Toplam"] == (7 if index_close is not None else 6)


def test_partial_last_bar_scales_rvol_and_uses_previous_wick():
    df = make_df(3)
    df.iloc[-1, df.columns.get_loc("High")] = df["Close"].iloc[-1] * 1.20      # son mumda dev üst fitil
    full = compute_swing_frame(df)
    part = compute_swing_frame(df, partial_last_fraction=0.5)
    assert part["rvol"].iloc[-1] == pytest.approx(full["rvol"].iloc[-1] * 2.0)
    assert not bool(full["c_wick"].iloc[-1])
    assert part["wick_ratio"].iloc[-1] == pytest.approx(full["wick_ratio"].iloc[-2])
    np.testing.assert_array_equal(part.iloc[:-1][["rvol", "wick_ratio"]].to_numpy(), full.iloc[:-1][["rvol", "wick_ratio"]].to_numpy())


# ---------------------------------------------------------------- göreceli güç (63 gün)
def test_relative_strength_positive_when_stock_beats_index_and_negative_otherwise():
    df = make_df(0, start=40, end=90)                       # güçlü yükseliş
    strong_idx = make_index(df, slope=0.0001)               # zayıf endeks
    weak_idx = make_index(df, slope=0.01)                   # çok güçlü endeks
    f_strong = compute_swing_frame(df, index_close=strong_idx["Close"])
    f_weak = compute_swing_frame(df, index_close=weak_idx["Close"])
    assert f_strong["rs63"].iloc[-1] > 0 and bool(f_strong["c_rs"].iloc[-1])
    assert f_weak["rs63"].iloc[-1] < 0 and not bool(f_weak["c_rs"].iloc[-1])
    assert not bool(f_weak["signal"].iloc[-1])              # RS sağlanmayınca sinyal yok


def test_relative_strength_unprovable_with_short_history_counts_as_fail():
    df = make_df(0, n=60)
    xu = make_index(df)
    f = compute_swing_frame(df, index_close=xu["Close"])
    assert f["rs63"].isna().all() and not f["c_rs"].any() and not f["signal"].any()
    row_checks = dict(swing_checks(f.iloc[-1], use_rs=True))
    assert any("veri yetersiz" in k for k in row_checks)


def test_relative_strength_aligns_index_with_different_timestamps():
    df = make_df(0)
    xu = make_index(df)
    xu.index = xu.index.normalize() + pd.Timedelta(hours=3)          # farklı saat damgası (başka veri kaynağı)
    a = compute_swing_frame(df, index_close=xu["Close"])["rs63"]
    b = compute_swing_frame(df, index_close=make_index(df)["Close"])["rs63"]
    pd.testing.assert_series_equal(a, b)


def test_index_close_series_requires_enough_history():
    short = make_index(make_df(0, n=RS_LOOKBACK_DAYS))
    assert index_close_series(short) is None and index_close_series(None) is None
    assert index_close_series(make_index(make_df(0, n=RS_LOOKBACK_DAYS + 1))) is not None


# ---------------------------------------------------------------- rejim: XU100 + breadth
def _universe(n_stocks, trending_up=True, n=160):
    out = {}
    for i in range(n_stocks):
        s, e = (40, 90) if trending_up else (90, 40)
        out[f"S{i:02d}"] = make_df(i, n=n, start=s, end=e)
    return out


def test_regime_index_drop_day_turns_regime_off():
    uni = _universe(25)
    xu = make_index(next(iter(uni.values())), slope=0.001, noise=0.0005)
    xu.iloc[-1, xu.columns.get_loc("Close")] = xu["Close"].iloc[-2] * 0.97       # -%3 gün
    reg = compute_regime_series(xu, uni)
    assert bool(reg["regime_ok"].iloc[-2]) and not bool(reg["idx_ok"].iloc[-1]) and not bool(reg["regime_ok"].iloc[-1])


def test_regime_low_breadth_turns_regime_off_even_if_index_is_fine():
    uni = _universe(25, trending_up=False)                  # tüm hisseler EMA50 altında
    xu = make_index(next(iter(uni.values())), slope=0.001, noise=0.0005)
    reg = compute_regime_series(xu, uni)
    last = reg.iloc[-1]
    assert bool(last["idx_ok"]) and last["breadth"] < 0.40 and not bool(last["breadth_ok"]) and not bool(last["regime_ok"])


def test_regime_breadth_is_neutral_when_too_few_stocks():
    uni = _universe(REGIME_BREADTH_MIN_STOCKS - 1, trending_up=False)
    xu = make_index(next(iter(uni.values())), slope=0.001, noise=0.0005)
    last = compute_regime_series(xu, uni).iloc[-1]
    assert bool(last["breadth_ok"]) and bool(last["regime_ok"])


def test_regime_returns_none_without_index_data():
    assert compute_regime_series(None, _universe(3)) is None
    assert compute_regime_series(pd.DataFrame(), _universe(3)) is None


def test_live_regime_status_reports_and_handles_missing_index():
    uni = _universe(25)
    xu = make_index(next(iter(uni.values())), slope=0.001, noise=0.0005)
    st_ok = evaluate_live_regime(xu, uni, now=pd.Timestamp.now(TZ).replace(hour=20))
    assert st_ok.ok is True and st_ok.breadth_measured and "UYGUN" in st_ok.message and st_ok.as_of
    none_st = evaluate_live_regime(pd.DataFrame(), uni)
    assert none_st.ok is None and "değerlendirilemedi" in none_st.message


def test_live_regime_ignores_partial_today_bar_during_session(monkeypatch):
    uni = _universe(25)
    xu = make_index(next(iter(uni.values())), slope=0.001, noise=0.0005)
    # Seans içinde "bugün" yarım mumu -%5 görünüyor: rejim son TAMAMLANMIŞ güne göre hesaplanmalı.
    today = pd.Timestamp.now(TZ).normalize().replace(hour=0)
    xu = xu.copy()
    xu.index = xu.index[:-1].append(pd.DatetimeIndex([today]))
    xu.iloc[-1, xu.columns.get_loc("Close")] = xu["Close"].iloc[-2] * 0.95
    now = today.replace(hour=12, minute=0)
    if now.weekday() >= 5:
        pytest.skip("Hafta sonu: seans içi senaryosu kurulamaz")
    status = evaluate_live_regime(xu, {k: v for k, v in uni.items()}, now=now)
    assert status.ok is True and status.idx_chg > -1.2


# ---------------------------------------------------------------- backtest AYNI sinyali kullanır
def _signal_rich_universe(n_stocks=6, n=300):
    uni = {}
    for i in range(n_stocks):
        df = make_df(i, n=n, start=30, end=120, noise=0.012, vol=2_000_000.0)
        uni[f"T{i}"] = df
    return uni


def test_backtest_entries_are_exactly_the_shared_signal(monkeypatch):
    uni = _signal_rich_universe()
    xu = make_index(next(iter(uni.values())), slope=0.0002)
    calls = []
    real = engine.compute_swing_frame
    monkeypatch.setattr(engine, "compute_swing_frame", lambda *a, **k: calls.append(1) or real(*a, **k))

    res = run_walk_forward_backtest(uni, xu100_df=xu, cfg=BacktestConfig(hold_days=5, top_n_liquid_per_day=10, min_tl_vol_m=1.0, use_regime_filter=False))
    assert len(calls) == len(uni)                                   # backtest sinyali signals.py'den üretir
    assert res is not None and res["overall"]["count"] > 0

    frames = {t: real(d, index_close=xu["Close"]) for t, d in uni.items()}
    for _, tr in res["df"].iterrows():
        assert bool(frames[tr["Hisse"]].loc[tr["Giriş"], "signal"]), f"{tr['Hisse']} {tr['Giriş']} sinyal olmadan girildi"


def test_backtest_regime_filter_blocks_entries_on_regime_off_days():
    uni = _signal_rich_universe()
    xu0 = make_index(next(iter(uni.values())), slope=0.0002)
    cfg_off = BacktestConfig(top_n_liquid_per_day=10, min_tl_vol_m=1.0, use_regime_filter=False)
    cfg_on = BacktestConfig(top_n_liquid_per_day=10, min_tl_vol_m=1.0, use_regime_filter=True)

    # Endeksi ilk giriş gününde -%15 çökert: o gün ve sonraki haftalar rejim kapalı olur.
    first_entry = run_walk_forward_backtest(uni, xu100_df=xu0, cfg=cfg_off)["df"]["Giriş"].min()
    xu = xu0.copy()
    xu.iloc[xu.index.get_loc(first_entry):, xu.columns.get_loc("Close")] *= 0.85
    reg = compute_regime_series(xu, uni)
    off_days = set(reg.index[~reg["regime_ok"]])

    unfiltered = run_walk_forward_backtest(uni, xu100_df=xu, cfg=cfg_off)
    filtered = run_walk_forward_backtest(uni, xu100_df=xu, cfg=cfg_on)
    unf_days = {signals.day_key(d) for d in unfiltered["df"]["Giriş"]}
    assert unf_days & off_days, "Ön koşul: filtre kapalıyken rejim-dışı günlerde giriş olmalı (test ayırt edici değil)"
    fil_days = {signals.day_key(d) for d in filtered["df"]["Giriş"]} if filtered else set()
    assert not (fil_days & off_days)
    assert filtered is None or filtered["overall"]["count"] < unfiltered["overall"]["count"]

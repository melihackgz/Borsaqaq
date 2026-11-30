import numpy as np
import pandas as pd
from backtest.engine import BacktestConfig, run_walk_forward_backtest
from data.bist_rules import get_bist_daily_limits, is_at_ceiling, round_to_tick
from indicators.technical import atr, compute_flow, ema, rsi
from risk.position import calculate_position_size
from strategy.planner import compute_smart_plan


def test_bist_tick_rounding_and_limits():
    assert round_to_tick(18.436, "nearest") == 18.44
    assert round_to_tick(45.13, "down") == 45.12
    assert round_to_tick(102.33, "up") == 102.40
    floor_p, ceil_p = get_bist_daily_limits(100.0)
    assert floor_p == 90.00
    assert ceil_p == 110.00
    assert is_at_ceiling(110.00, 100.0) is True


def test_position_sizing_gives_three_lots_and_respects_risk_limit():
    # %1 risk = 100 TL; 1 lot'un maliyet dahil riski ~31.17 TL -> 3 lot (93.52 TL) uygundur, 4 lot (124.7 TL) limiti aşar.
    res = calculate_position_size(entry=400.0, stop=370.0, target1=460.0, capital=10_000.0, risk_pct=1.0)
    assert res.affordable is True
    assert res.lot == 3
    assert res.expected_stop_loss_tl <= 100.0
    assert res.expected_stop_loss_tl / res.lot * (res.lot + 1) > 100.0  # bir lot daha eklense limit aşılırdı


def test_position_sizing_zero_lot_when_one_lot_exceeds_risk_limit():
    # Risk limiti 100 TL; stop mesafesi 150 TL/lot (+maliyet) -> 1 lot dahi risk limitini aşar.
    res = calculate_position_size(entry=400.0, stop=250.0, target1=460.0, capital=10_000.0, risk_pct=1.0)
    assert res.affordable is False
    assert res.lot == 0
    assert res.total_cost == 0.0
    assert "1 lot dahi uygun değil" in res.reason


def test_position_sizing_zero_lot_when_one_lot_exceeds_allocation_limit():
    # Risk limiti 8 lota izin verir (stop mesafesi 10 TL) ama max pozisyon ağırlığı %35 = 3.500 TL < 1 lot (4.000 TL).
    res = calculate_position_size(entry=4000.0, stop=3990.0, target1=4100.0, capital=10_000.0, risk_pct=1.0)
    assert res.affordable is False
    assert res.lot == 0


def test_position_sizing_boundary_exactly_one_lot_is_affordable():
    # Stop mesafesi 60 TL: 1 lot riski ~61.1 TL <= 100 TL, 2 lot (~122 TL) limiti aşar -> tam 1 lot.
    res = calculate_position_size(entry=400.0, stop=340.0, target1=460.0, capital=10_000.0, risk_pct=1.0)
    assert res.affordable is True
    assert res.lot == 1


def test_compute_smart_plan_consistency():
    # Destek 98 -> stop mesafesi 1.65 ATR (<= 1.8): normal, reddedilmeyen plan. (Geniş stop senaryoları: test_planner.py)
    plan = compute_smart_plan(entry=100.0, raw_support=98.0, daily_atr=2.0, temel_puan=70, tek_puan=85, is_swing=True)
    assert not plan.is_wide
    assert plan.stop < plan.entry < plan.target1 < plan.target2
    assert plan.risk_per_share == round(plan.entry - plan.stop, 4)


def test_indicators_and_backtest_synthetic():
    idx = pd.date_range("2025-01-01", periods=140, freq="B", tz="Europe/Istanbul")
    close = np.linspace(50, 95, 140) + np.sin(np.arange(140)) * 0.8
    df = pd.DataFrame({
        "Open": close * 0.995,
        "High": close * 1.012,
        "Low": close * 0.990,
        "Close": close,
        "Volume": np.full(140, 3_000_000.0),
    }, index=idx)

    assert len(ema(df["Close"], 20)) == 140
    assert 0 <= rsi(df["Close"]).iloc[-1] <= 100
    assert atr(df).iloc[-1] > 0
    pts, cmf, _, _ = compute_flow(df)
    assert 0 <= pts <= 3

    bt = run_walk_forward_backtest({"TEST": df}, cfg=BacktestConfig(hold_days=5, top_n_liquid_per_day=5))
    assert bt is None or bt["overall"]["count"] >= 0

"""Madde 10: stop 1.8 ATR'ye KIRPILMAZ; çok genişse plan reddedilir; IsWide bayrağı korunur."""
import pytest

import backtest.engine as engine
from backtest.engine import BacktestConfig, run_walk_forward_backtest
from config import MAX_STOP_ATR_INTRADAY, MAX_STOP_ATR_SWING
from data.bist_rules import round_to_tick
from strategy.analyzer import size_position
from strategy.planner import compute_smart_plan

PARAMS = {"capital": 50_000, "risk_pct": 1.0, "comm": 0.0005, "bsmv": 0.05, "slip": 0.001}


def test_normal_swing_plan_is_not_rejected_and_keeps_true_stop():
    # destek 98, bilanço güçlü -> buffer 0.65 x ATR 2 = 1.3 -> ham stop 96.7 (mesafe 3.3 = 1.65 ATR <= 1.8)
    p = compute_smart_plan(entry=100.0, raw_support=98.0, daily_atr=2.0, temel_puan=70, tek_puan=85, is_swing=True)
    assert not p.is_wide and not p.rejected and p.reject_reason == ""
    assert p.stop == round_to_tick(96.7, "down")
    assert p.stop < p.entry < p.target1 < p.target2
    assert p.risk_per_share == round(p.entry - p.stop, 4)
    assert p.stop_atr_mult == pytest.approx(1.65, abs=1e-3) and p.max_stop_atr_mult == MAX_STOP_ATR_SWING


def test_wide_swing_stop_is_rejected_and_NOT_clipped_to_1_8_atr():
    # destek 90 -> ham stop 90 - 1.3 = 88.7 (mesafe 11.3 = 5.65 ATR)
    p = compute_smart_plan(entry=100.0, raw_support=90.0, daily_atr=2.0, temel_puan=70, tek_puan=85, is_swing=True)
    assert p.is_wide and p.rejected
    assert p.stop == round_to_tick(88.7, "down")                       # gerçek stop korunur
    assert p.stop < 100.0 - 1.8 * 2.0                                  # eski kırpılmış değer (96.4) DEĞİL
    assert p.risk_per_share > MAX_STOP_ATR_SWING * 2.0
    assert "reddedildi" in p.reject_reason and "5.65" in p.reject_reason and "1.8" in p.reject_reason
    assert p.stop_atr_mult == pytest.approx(5.65, abs=1e-3)


def test_boundary_exactly_at_limit_is_accepted_and_just_beyond_is_rejected():
    # tek_puan<80, bilanço yok, swing: buffer 0.50. ATR=2 -> stop mesafesi = (entry - support) + 1.0
    at_limit = compute_smart_plan(entry=100.0, raw_support=97.4, daily_atr=2.0, temel_puan=None, tek_puan=50, is_swing=True)   # 2.6+1.0 = 3.6 = 1.8 ATR
    beyond = compute_smart_plan(entry=100.0, raw_support=97.3, daily_atr=2.0, temel_puan=None, tek_puan=50, is_swing=True)     # 3.7 = 1.85 ATR
    assert not at_limit.is_wide and beyond.is_wide


def test_intraday_limit_is_tighter_and_also_rejects():
    # gün içi buffer 0.30: destek 99.0, ATR 2 -> ham stop 98.4 (mesafe 1.6 = 0.8 ATR) kabul; destek 98.0 -> 2.6 = 1.3 ATR red
    ok = compute_smart_plan(entry=100.0, raw_support=99.0, daily_atr=2.0, temel_puan=None, tek_puan=70, is_swing=False)
    bad = compute_smart_plan(entry=100.0, raw_support=98.0, daily_atr=2.0, temel_puan=None, tek_puan=70, is_swing=False)
    assert not ok.is_wide and bad.is_wide and bad.max_stop_atr_mult == MAX_STOP_ATR_INTRADAY
    assert bad.stop == round_to_tick(97.4, "down")


def test_very_tight_support_is_widened_to_min_distance_not_rejected():
    p = compute_smart_plan(entry=100.0, raw_support=99.9, daily_atr=2.0, temel_puan=70, tek_puan=85, is_swing=True)
    assert not p.is_wide and p.entry - p.stop >= 0.35 * 2.0 - 0.05


def test_intraday_band_clamp_does_not_break_targets_relation():
    p = compute_smart_plan(entry=100.0, raw_support=99.0, daily_atr=2.0, temel_puan=None, tek_puan=70, is_swing=False, prev_close=99.0)
    assert p.stop < p.entry < p.target1 <= p.target2
    assert p.risk_per_share == round(p.entry - p.stop, 4)


def test_rejected_plan_gets_zero_lot_with_reason():
    p = compute_smart_plan(entry=100.0, raw_support=90.0, daily_atr=2.0, temel_puan=70, tek_puan=85, is_swing=True)
    pos = size_position(p, PARAMS)
    assert pos.lot == 0 and pos.affordable is False and pos.reason == p.reject_reason
    ok = size_position(compute_smart_plan(entry=100.0, raw_support=98.0, daily_atr=2.0, temel_puan=70, tek_puan=85, is_swing=True), PARAMS)
    assert ok.affordable and ok.lot >= 1


def test_backtest_skips_wide_plans(monkeypatch):
    """Backtest, canlıdaki reddetme kuralını kullanır: reddedilen planlarla işlem açılmaz."""
    from tests.test_signals import _signal_rich_universe, make_index
    uni = _signal_rich_universe()
    xu = make_index(next(iter(uni.values())), slope=0.0002)
    cfg = BacktestConfig(top_n_liquid_per_day=10, min_tl_vol_m=1.0, use_regime_filter=False)
    base = run_walk_forward_backtest(uni, xu100_df=xu, cfg=cfg)
    assert base is not None and base["overall"]["count"] > 0

    real = engine.compute_smart_plan
    seen = {"calls": 0}

    def always_wide(**kw):
        seen["calls"] += 1
        plan = real(**kw)
        plan.is_wide = True
        return plan

    monkeypatch.setattr(engine, "compute_smart_plan", always_wide)
    assert run_walk_forward_backtest(uni, xu100_df=xu, cfg=cfg) is None
    assert seen["calls"] > 0

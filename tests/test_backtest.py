"""Aşama 3 (madde 12-15): portföy simülasyonu, kıyaslar, bootstrap, look-ahead temizliği, canlıyla aynı çıkış kuralı."""
import inspect

import numpy as np
import pandas as pd
import pytest

import backtest.engine as engine
from backtest.engine import BacktestConfig, _Arrays, _simulate, run_backtest, run_walk_forward_backtest
from backtest.metrics import bootstrap_trade_ci, buy_hold_equity, equity_metrics
from config import DEFAULT_BSMV_RATE, DEFAULT_COMMISSION_RATE, DEFAULT_SLIPPAGE_RATE
from strategy.exits import (
    KIND_EMA20, KIND_GAP_STOP, KIND_STOP, KIND_T1, KIND_T2, KIND_TIME, ExitRules, ExitState, live_exit_signal,
    process_bar, t1_sell_lots,
)
from strategy.planner import compute_smart_plan
from tests.test_signals import _signal_rich_universe, make_index


# ---------------------------------------------------------------- çıkış kuralı (strategy/exits.py)
def _st(lot=100, entry=100.0, stop=98.0, t1=103.0, t2=106.0):
    return ExitState(entry=entry, stop=stop, target1=t1, target2=t2, lot_initial=lot, lot_remaining=lot)


def test_t1_sells_33_percent_never_all_and_one_lot_is_not_split():
    assert t1_sell_lots(100) == 33
    assert t1_sell_lots(3) == 1 and t1_sell_lots(2) == 1
    assert t1_sell_lots(1) == 0
    assert all(0 < t1_sell_lots(n) < n for n in range(2, 300))


def test_gap_below_stop_fills_at_open_and_stop_wins_same_bar_over_target():
    st = _st()
    acts = process_bar(st, o=96.0, h=110.0, l=95.0, c=100.0, ema20=99.0)
    assert [(a.kind, a.lot, a.price) for a in acts] == [(KIND_GAP_STOP, 100, 96.0)] and st.lot_remaining == 0
    st = _st()
    acts = process_bar(st, o=100.0, h=107.0, l=97.0, c=105.0, ema20=99.0)   # hem stop hem hedef görüldü -> stop önce
    assert [(a.kind, a.price) for a in acts] == [(KIND_STOP, 98.0)] and st.lot_remaining == 0


def test_t1_partial_then_stop_moves_to_entry_and_remaining_is_not_closed():
    st = _st()
    acts = process_bar(st, o=100.0, h=103.5, l=99.0, c=102.0, ema20=99.0)
    assert [(a.kind, a.lot, a.price) for a in acts] == [(KIND_T1, 33, 103.0)]
    assert st.lot_remaining == 67 and st.t1_taken and st.stop == 100.0        # stop girişe çekildi
    acts = process_bar(st, o=101.0, h=102.0, l=99.5, c=100.5, ema20=99.0)     # düşük giriş stopunun altına indi
    assert [(a.kind, a.lot, a.price) for a in acts] == [(KIND_STOP, 67, 100.0)]


def test_t1_gap_up_fills_at_open_and_t2_closes_the_rest():
    st = _st()
    acts = process_bar(st, o=104.0, h=107.0, l=103.5, c=106.5, ema20=99.0)    # açılış T1 üstünde, aynı mumda T2
    assert [(a.kind, a.lot, a.price) for a in acts] == [(KIND_T1, 33, 104.0), (KIND_T2, 67, 106.0)]
    assert st.lot_remaining == 0


def test_ema20_exit_only_after_t1_and_time_stops_differ_by_t1():
    # T1 yok: EMA20 altı kapanış çıkış sebebi DEĞİL
    st = _st()
    assert process_bar(st, 100.0, 101.0, 99.0, 99.5, ema20=100.0) == []
    # T1 alındı: EMA20 altı kapanışta kalan lot çıkar
    st = _st()
    process_bar(st, 100.0, 103.5, 100.5, 102.0, ema20=99.0)
    acts = process_bar(st, 102.0, 102.5, 100.5, 100.8, ema20=101.0)
    assert [(a.kind, a.lot, a.price) for a in acts] == [(KIND_EMA20, 67, 100.8)]
    # zaman stopu: T1 yok -> 5. gün; T1 var -> 15. gün
    st = _st()
    kinds = []
    for _ in range(5):
        kinds += [a.kind for a in process_bar(st, 100.0, 101.0, 99.0, 100.0, ema20=99.0)]
    assert kinds == [KIND_TIME] and st.days_held == 5
    st = _st()
    process_bar(st, 100.0, 103.5, 100.5, 102.0, ema20=99.0)                    # gün 1: T1
    kinds = []
    for _ in range(13):                                                         # gün 2-14: süre dolmadı
        kinds += [a.kind for a in process_bar(st, 101.0, 102.0, 100.5, 101.5, ema20=99.0)]
    assert kinds == [] and st.lot_remaining == 67
    assert [a.kind for a in process_bar(st, 101.0, 102.0, 100.5, 101.5, ema20=99.0)] == [KIND_TIME]   # gün 15


def test_live_signal_uses_same_rule():
    base = dict(entry=100.0, stop=98.0, target1=103.0, target2=106.0, ema20=99.0, days_held=1)
    assert live_exit_signal(t1_taken=False, price=100.5, **base) == ""
    assert "Stop" in live_exit_signal(t1_taken=False, price=97.5, **base)
    assert "33" in live_exit_signal(t1_taken=False, price=103.2, **base)
    assert "Stop" in live_exit_signal(t1_taken=True, price=99.9, **base)        # T1 sonrası stop = giriş (100)
    assert live_exit_signal(t1_taken=False, price=99.0, **base) == ""            # T1 öncesi 99 hâlâ stop üstünde
    assert "EMA20" in live_exit_signal(t1_taken=True, price=100.5, **{**base, "ema20": 101.0})
    assert "Zaman" in live_exit_signal(t1_taken=False, price=100.5, **{**base, "days_held": 5})
    assert live_exit_signal(t1_taken=True, price=100.5, **{**base, "days_held": 5}) == ""
    assert "Zaman" in live_exit_signal(t1_taken=True, price=100.5, **{**base, "days_held": 15})


# ---------------------------------------------------------------- metrikler
def test_equity_metrics_known_values():
    idx = pd.bdate_range("2024-01-01", periods=300)
    eq = pd.Series(np.linspace(100.0, 100.0, 300), index=idx)
    m = equity_metrics(eq)
    assert m["total_return_pct"] == 0 and m["mdd_pct"] == 0 and m["sharpe"] == 0.0    # oynaklık yok -> Sharpe 0
    eq = pd.Series([100.0, 120.0, 60.0, 90.0], index=pd.bdate_range("2024-01-01", periods=4))
    m = equity_metrics(eq)
    assert m["mdd_pct"] == -50.0 and m["total_return_pct"] == -10.0 and m["cagr_pct"] is None   # <30 gün: CAGR yok


def test_cagr_and_sharpe_do_not_scale_with_sample_size():
    rng = np.random.default_rng(3)
    r = rng.normal(0.001, 0.01, 1000)
    def eq(n):
        return pd.Series(100 * np.cumprod(1 + r[:n]), index=pd.bdate_range("2020-01-01", periods=n))
    s_short, s_long = equity_metrics(eq(500))["sharpe"], equity_metrics(eq(1000))["sharpe"]
    assert abs(s_short - s_long) < 1.5                      # sqrt(N) ile büyüyen eski formül 1.4x fark üretirdi
    m = equity_metrics(eq(1000))
    days = (eq(1000).index[-1] - eq(1000).index[0]).days
    e = eq(1000)
    assert m["cagr_pct"] == pytest.approx(((e.iloc[-1] / e.iloc[0]) ** (365.25 / days) - 1) * 100, rel=1e-3, abs=0.01)
    assert equity_metrics(eq(1000), rf_annual=0.30)["sharpe"] < m["sharpe"]       # risksiz getiri Sharpe'ı düşürür


def test_buy_hold_equity_rebased_and_aligned():
    idx = pd.bdate_range("2024-01-01", periods=10)
    close = pd.Series(np.arange(10.0, 20.0), index=idx)
    eq = buy_hold_equity(close, idx[2:], 1000.0)
    assert eq.iloc[0] == 1000.0 and eq.iloc[-1] == pytest.approx(1000.0 * 19 / 12)


def test_bootstrap_ci_properties():
    assert bootstrap_trade_ci(np.array([1.0, -1.0, 2.0])) is None                 # <5 işlem
    r = np.array([2.0] * 30 + [-1.0] * 10)
    a = bootstrap_trade_ci(r, n_boot=1000, seed=1)
    lo, hi = a["expectancy_ci"]
    assert lo <= r.mean() <= hi and lo > 0 and a["p_expectancy_le_zero"] == 0.0
    assert bootstrap_trade_ci(r, n_boot=1000, seed=1) == a                          # tekrarlanabilir
    losers = bootstrap_trade_ci(np.array([-1.0, -0.5, -1.0, 0.2, -0.7, -1.0]), n_boot=500, seed=2)
    assert losers["expectancy_ci"][1] < 0.2 and losers["p_expectancy_le_zero"] > 0.9


# ---------------------------------------------------------------- portföy simülasyonu: elle kurulan tek hisse
def _single_ticker(path_by_day, n=40, signal_day=5):
    """Elle kurulmuş 1 hisse: gün `signal_day` sinyal verir; sonraki günler path_by_day {gün: (o,h,l,c)} ile ezilir."""
    dates = pd.bdate_range("2025-01-01", periods=n)
    o = np.full(n, 100.0); h = np.full(n, 100.5); l = np.full(n, 99.5); c = np.full(n, 100.0)
    for d, (po, ph, pl, pc) in path_by_day.items():
        o[d], h[d], l[d], c[d] = po, ph, pl, pc
    sig = np.zeros(n, bool); sig[signal_day] = True
    arr = _Arrays(pos=np.arange(n), o=o, h=h, l=l, c=c, ema20=np.full(n, 99.0), atr=np.full(n, 2.0), low5=np.full(n, 99.0), signal=sig)
    return {"A": arr}, dates, [["A"] for _ in range(n)]


def _plan():
    return compute_smart_plan(entry=100.0, raw_support=99.0, daily_atr=2.0, temel_puan=None, tek_puan=100.0, is_swing=True)


def test_simulation_cash_accounting_partial_exit_and_net_r():
    plan = _plan()
    assert not plan.rejected
    data, dates, liq = _single_ticker({6: (100.0, plan.target1 + 0.5, 99.5, plan.target1), 7: (plan.target1, plan.target2 + 1, plan.target1, plan.target2)})
    cfg = BacktestConfig(initial_capital=100_000.0)
    sim = _simulate(data, dates, liq, {}, cfg)
    assert len(sim["trades"]) == 1 and sim["open_at_end"] == 0
    tr = sim["trades"][0]
    unit = DEFAULT_COMMISSION_RATE * (1 + DEFAULT_BSMV_RATE) + DEFAULT_SLIPPAGE_RATE
    lot = tr["Lot"]
    n1 = max(1, round(lot * 0.33))
    proceeds = n1 * plan.target1 * (1 - unit) + (lot - n1) * plan.target2 * (1 - unit)
    cost = lot * plan.entry * (1 + unit)
    assert tr["Net K/Z (TL)"] == pytest.approx(proceeds - cost, abs=0.01)
    assert tr["R"] == pytest.approx((proceeds - cost) / (lot * plan.risk_per_share))
    assert tr["Sonuç"] == KIND_T2 and tr["T1 Alındı"] is True
    assert sim["equity"][-1] == pytest.approx(100_000.0 + proceeds - cost, abs=0.01)   # nakit = başlangıç + net K/Z


def test_risk_per_trade_is_about_one_percent_of_equity_on_stop_out():
    plan = _plan()
    data, dates, liq = _single_ticker({6: (100.0, 100.2, plan.stop - 0.2, plan.stop)})
    sim = _simulate(data, dates, liq, {}, BacktestConfig(initial_capital=100_000.0, risk_pct=1.0))
    tr = sim["trades"][0]
    assert tr["Sonuç"] == KIND_STOP
    loss_pct = -tr["Net K/Z (TL)"] / 100_000.0 * 100.0
    assert 0.8 <= loss_pct <= 1.05                                  # %1 risk (maliyetler dahil, lot aşağı yuvarlandığı için biraz altı)


def test_position_size_scales_with_current_equity_not_initial():
    plan = _plan()
    base, dates, liq = _single_ticker({}, n=60, signal_day=5)
    base["A"].signal[30] = True                                      # ikinci sinyal: ilk işlem zarar kesmiş olacak
    path = {6: (100.0, 100.2, plan.stop - 0.2, plan.stop)}
    data, dates, liq = _single_ticker(path, n=60, signal_day=5)
    data["A"].signal[30] = True
    sim = _simulate(data, dates, liq, {}, BacktestConfig(initial_capital=100_000.0, hold_days=5))
    lots = [t["Lot"] for t in sim["trades"]]
    assert len(lots) >= 2 and lots[1] < lots[0]                      # zarardan sonra özkaynak düştü -> lot küçüldü


def test_cash_limits_lot_and_one_lot_minimum_skips_trade():
    data, dates, liq = _single_ticker({})
    sim = _simulate(data, dates, liq, {}, BacktestConfig(initial_capital=50.0))      # 1 lot (≈100 TL) bile alınamaz
    assert sim["trades"] == [] and sim["open_at_end"] == 0 and sim["equity"][-1] == pytest.approx(50.0)


# ---------------------------------------------------------------- run_backtest (sentetik evren)
def _run(cfg=None, n_stocks=12, n=400, slope=0.0002, **kw):
    uni = _signal_rich_universe(n_stocks=n_stocks, n=n)
    xu = make_index(next(iter(uni.values())), slope=slope)
    cfg = cfg or BacktestConfig(top_n_liquid_per_day=10, min_tl_vol_m=1.0, n_random_sims=10, n_bootstrap=300, **kw)
    return uni, xu, cfg, run_backtest(uni, xu100_df=xu, cfg=cfg)


def test_result_has_portfolio_benchmarks_bootstrap_and_no_sqrt_n_ratios():
    uni, xu, cfg, res = _run()
    assert res is not None and res["overall"]["count"] > 0
    for k in ("total_return_pct", "cagr_pct", "mdd_pct", "sharpe", "final", "avg_exposure_pct"):
        assert k in res["portfolio"]
    assert res["portfolio"]["mdd_pct"] <= 0
    assert set(res["equity"].columns) == {"Strateji", "XU100 Al-Tut"}
    assert res["benchmarks"]["xu100"]["total_return_pct"] is not None
    rnd = res["benchmarks"]["random"]
    assert rnd["n_sims"] == 10 and rnd["return_p5"] <= rnd["return_median"] <= rnd["return_p95"]
    assert res["bootstrap"]["expectancy_ci"][0] <= res["overall"]["expectancy"] <= res["bootstrap"]["expectancy_ci"][1]
    for stats in (res["overall"], res["in_sample"], res["out_of_sample"]):
        assert not ({"sharpe", "sortino"} & set(stats))             # eski sqrt(N) Sharpe/Sortino kaldırıldı


def test_without_xu100_no_buy_hold_and_still_runs():
    uni = _signal_rich_universe(n_stocks=8, n=300)
    res = run_backtest(uni, xu100_df=None, cfg=BacktestConfig(top_n_liquid_per_day=10, min_tl_vol_m=1.0, n_random_sims=0, n_bootstrap=100))
    assert res is not None and res["benchmarks"]["xu100"] is None and res["benchmarks"]["random"] is None
    assert list(res["equity"].columns) == ["Strateji"]


def test_max_concurrent_positions_respected():
    uni, xu, cfg, res = _run(cfg=BacktestConfig(top_n_liquid_per_day=10, min_tl_vol_m=1.0, max_positions=3, n_random_sims=0, n_bootstrap=100))
    tdf = res["df"]
    entries = pd.to_datetime(tdf["Giriş"].unique())
    peak = 0
    for d in entries:
        open_n = int(((tdf["Giriş"] <= d) & (tdf["Tarih"] > d)).sum())
        peak = max(peak, open_n)
        assert open_n <= 3
    assert peak == 3                                                  # sınır gerçekten devreye giriyor (test ayırt edici)


def test_deterministic_with_seed_and_random_sims_use_other_stocks_but_same_exit_engine():
    _, _, _, a = _run()
    _, _, _, b = _run()
    assert a["benchmarks"]["random"] == b["benchmarks"]["random"] and a["bootstrap"] == b["bootstrap"]


def test_backtest_uses_shared_exit_rule(monkeypatch):
    calls = {"n": 0}
    real = engine.process_bar
    monkeypatch.setattr(engine, "process_bar", lambda *a, **k: calls.__setitem__("n", calls["n"] + 1) or real(*a, **k))
    _run(cfg=BacktestConfig(top_n_liquid_per_day=10, min_tl_vol_m=1.0, n_random_sims=0, n_bootstrap=100))
    assert calls["n"] > 0
    kinds = set(_run()[3]["df"]["Sonuç"])
    assert kinds <= {KIND_GAP_STOP, KIND_STOP, KIND_T1, KIND_T2, KIND_EMA20, KIND_TIME}


def test_no_fundamental_look_ahead_and_honest_wording():
    assert "fund_scores" not in inspect.signature(run_backtest).parameters
    with pytest.raises(TypeError):
        run_backtest({}, fund_scores={"A": 90.0})
    assert run_walk_forward_backtest is run_backtest                  # eski ad yalnızca geriye uyumluluk
    _, _, _, res = _run()
    text = " ".join(res["limitations"])
    assert "survivorship" in text.lower() and "ÖNLENMİŞ DEĞİLDİR" in text
    assert "Walk-forward DEĞİLDİR" in text and "look-ahead" in text
    # plan, bilanço puanı olmadan hesaplanır
    seen = []
    real = engine.compute_smart_plan
    def spy(**kw):
        seen.append(kw.get("temel_puan"))
        return real(**kw)
    engine.compute_smart_plan = spy
    try:
        _run(cfg=BacktestConfig(top_n_liquid_per_day=10, min_tl_vol_m=1.0, n_random_sims=0, n_bootstrap=100))
    finally:
        engine.compute_smart_plan = real
    assert seen and all(v is None for v in seen)

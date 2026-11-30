"""Portföy düzeyinde backtest: max N eş zamanlı pozisyon, işlem başına %risk, günlük özkaynak eğrisi.

- Sinyal: strategy.signals.compute_swing_frame (canlı tarayıcıyla AYNI) + rejim filtresi (XU100 + genişlik).
- Plan: strategy.planner.compute_smart_plan (canlıyla AYNI; çok geniş stop reddedilir).
- Lot: risk.position.calculate_position_size (canlıyla AYNI), özkaynağa göre.
- Çıkış: strategy.exits.process_bar (canlı uyarılarla AYNI: kısmi T1 + giriş stopu + EMA20 + zaman stopu).
Bilanço puanı KULLANILMAZ: geçmiş tarihli bilanço verisi olmadığından bugünün puanı geçmişe uygulanırsa look-ahead olur.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from backtest.metrics import bootstrap_trade_ci, buy_hold_equity, equity_metrics, normalize_days
from config import (
    BACKTEST_BOOTSTRAP_N, BACKTEST_MAX_POSITIONS, BACKTEST_RANDOM_SIMS, BACKTEST_RISK_PCT,
    DEFAULT_BSMV_RATE, DEFAULT_COMMISSION_RATE, DEFAULT_SLIPPAGE_RATE,
    EXIT_T1_FRACTION, EXIT_TIME_STOP_DAYS_AFTER_T1, EXIT_TIME_STOP_DAYS_NO_T1,
)
from risk.position import calculate_position_size
from strategy.exits import ExitRules, ExitState, process_bar
from strategy.planner import compute_smart_plan
from strategy.signals import compute_regime_series, compute_swing_frame, day_key, index_close_series, regime_ok_by_day

LIMITATIONS: List[str] = [
    "Evren, hisseler.txt'deki GÜNCEL listedir; borsadan çıkmış/işlem görmeyen hisseler yoktur. Hayatta kalma yanlılığı "
    "(survivorship bias) ÖNLENMİŞ DEĞİLDİR; günlük likidite sıralaması yalnızca o günkü hacme bakar.",
    "Bilanço puanı simülasyona dahil değildir (geçmiş tarihli bilanço verisi yok; bugünün puanını geçmişe uygulamak "
    "look-ahead olurdu). Plan, bilançasız hedef/stop dalıyla hesaplanır; canlı sonuçlar bilançaya göre farklı olabilir.",
    "Walk-forward DEĞİLDİR: parametreler optimize edilmedi; 'in-sample / out-of-sample' yalnızca işlemlerin zaman sıralı "
    "%70/%30 bölünmesidir.",
    "Giriş, sinyal gününün kapanış fiyatından varsayılır. Mum içi sıra bilinmediğinden aynı mumda stop önce işlenir.",
    "Gün içi (15 dk) sinyal bu simülasyonda test edilmez.",
]


@dataclass
class BacktestConfig:
    hold_days: int = EXIT_TIME_STOP_DAYS_NO_T1               # T1 alınmadıysa zaman stopu (iş günü)
    hold_days_after_t1: int = EXIT_TIME_STOP_DAYS_AFTER_T1   # T1 alındıysa zaman stopu (iş günü)
    t1_fraction: float = EXIT_T1_FRACTION
    top_n_liquid_per_day: int = 40
    min_tl_vol_m: float = 50.0
    commission_rate: float = DEFAULT_COMMISSION_RATE
    bsmv_rate: float = DEFAULT_BSMV_RATE
    slippage_rate: float = DEFAULT_SLIPPAGE_RATE
    use_regime_filter: bool = True
    in_sample_ratio: float = 0.70
    initial_capital: float = 100_000.0
    risk_pct: float = BACKTEST_RISK_PCT
    max_positions: int = BACKTEST_MAX_POSITIONS
    max_position_weight: float = 0.35
    risk_free_annual: float = 0.0          # TL'de risksiz getiri yüksektir; 0 almak Sharpe'ı olduğundan iyi gösterir
    n_random_sims: int = BACKTEST_RANDOM_SIMS
    n_bootstrap: int = BACKTEST_BOOTSTRAP_N
    seed: int = 42


@dataclass
class _Arrays:
    pos: np.ndarray        # küresel gün i -> hissenin satır konumu (-1: o gün veri yok)
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    ema20: np.ndarray
    atr: np.ndarray
    low5: np.ndarray
    signal: np.ndarray


def _build_arrays(prepared: Dict[str, pd.DataFrame], dates: pd.DatetimeIndex) -> Dict[str, _Arrays]:
    out: Dict[str, _Arrays] = {}
    for t, f in prepared.items():
        out[t] = _Arrays(
            pos=f.index.get_indexer(dates),
            o=f["Open"].to_numpy(float), h=f["High"].to_numpy(float), l=f["Low"].to_numpy(float),
            c=f["Close"].to_numpy(float), ema20=f["ema20"].to_numpy(float), atr=f["atr"].to_numpy(float),
            low5=f["recent_low5"].to_numpy(float), signal=f["signal"].to_numpy(bool),
        )
    return out


def _liquidity_order(prepared: Dict[str, pd.DataFrame], dates: pd.DatetimeIndex, min_tl_vol_m: float) -> List[List[str]]:
    """Her gün için: 20g ort. TL hacmi eşiği geçen hisseler, hacme göre azalan."""
    vols = {t: f["tl_vol"].reindex(dates).to_numpy(float) for t, f in prepared.items()}
    order: List[List[str]] = []
    for i in range(len(dates)):
        row = [(v[i], t) for t, v in vols.items() if np.isfinite(v[i]) and v[i] >= min_tl_vol_m]
        row.sort(key=lambda x: x[0], reverse=True)
        order.append([t for _, t in row])
    return order


def _simulate(
    data: Dict[str, _Arrays], dates: pd.DatetimeIndex, liq: List[List[str]],
    regime_ok: Dict[pd.Timestamp, bool], cfg: BacktestConfig, rng: Optional[np.random.Generator] = None,
) -> dict:
    """Günlük portföy simülasyonu. rng verilirse 'rastgele giriş' modu: aynı günlerde, o gün sinyal veren hisse SAYISI
    kadar hisse, aynı likit havuzdan rastgele seçilir (zamanlama ve adet aynı, seçim rastgele); çıkış kuralı aynıdır."""
    rules = ExitRules(cfg.t1_fraction, cfg.hold_days, cfg.hold_days_after_t1)
    unit = cfg.commission_rate * (1.0 + cfg.bsmv_rate) + cfg.slippage_rate     # tek yön oransal maliyet
    n = len(dates)
    cash = float(cfg.initial_capital)
    open_pos: Dict[str, dict] = {}
    last_close: Dict[str, float] = {}
    trades: List[dict] = []
    equity = np.empty(n)
    exposure = np.zeros(n)

    for i in range(n):
        for t in list(open_pos):
            a = data[t]
            p = a.pos[i]
            if p < 0:
                continue
            pos = open_pos[t]
            st: ExitState = pos["state"]
            for act in process_bar(st, a.o[p], a.h[p], a.l[p], a.c[p], a.ema20[p], rules):
                proceeds = act.lot * act.price * (1.0 - unit)
                cash += proceeds
                pos["proceeds"] += proceeds
                pos["last_kind"] = act.kind
            last_close[t] = a.c[p]
            if st.lot_remaining == 0:
                net = pos["proceeds"] - pos["cost"]
                trades.append({
                    "Tarih": dates[i], "Hisse": t, "Sonuç": pos["last_kind"], "R": net / pos["risk_tl"],
                    "Giriş": pos["entry_date"], "Lot": pos["lot0"], "Net K/Z (TL)": round(net, 2),
                    "T1 Alındı": st.t1_taken, "Tutma (gün)": st.days_held,
                })
                del open_pos[t]

        regime_blocked = bool(regime_ok) and not regime_ok.get(day_key(dates[i]), True)
        if not regime_blocked and len(open_pos) < cfg.max_positions:
            pool = [t for t in liq[i] if t not in open_pos][: cfg.top_n_liquid_per_day]
            n_sig = sum(1 for t in pool if data[t].signal[data[t].pos[i]])
            if rng is None:
                picks = [t for t in pool if data[t].signal[data[t].pos[i]]]
            else:
                k = min(n_sig, len(pool))
                picks = [pool[j] for j in rng.choice(len(pool), size=k, replace=False)] if k else []
            if picks:
                equity_now = cash + sum(p_["state"].lot_remaining * last_close[t] for t, p_ in open_pos.items())
                for t in picks:
                    if len(open_pos) >= cfg.max_positions:
                        break
                    a = data[t]
                    p = a.pos[i]
                    if not (a.atr[p] > 0 and np.isfinite(a.ema20[p]) and np.isfinite(a.low5[p])):
                        continue
                    plan = compute_smart_plan(
                        entry=float(a.c[p]), raw_support=max(float(a.ema20[p]), float(a.low5[p])),
                        daily_atr=float(a.atr[p]), temel_puan=None,
                        tek_puan=100.0,          # Yalnızca TÜM kriterleri sağlayan sinyaller işleme girer
                        is_swing=True,
                    )
                    if plan.rejected:            # Stop çok geniş: canlıdaki gibi işlem açılmaz
                        continue
                    size = calculate_position_size(
                        plan.entry, plan.stop, plan.target1, equity_now, cfg.risk_pct, cfg.max_position_weight,
                        cfg.commission_rate, cfg.bsmv_rate, cfg.slippage_rate,
                    )
                    unit_cost = plan.entry * (1.0 + unit)
                    lot = min(int(size.lot), int(cash // unit_cost))
                    if lot < 1:
                        continue
                    cost = lot * unit_cost
                    cash -= cost
                    open_pos[t] = {
                        "state": ExitState(plan.entry, plan.stop, plan.target1, plan.target2, lot, lot),
                        "cost": cost, "proceeds": 0.0, "entry_date": dates[i], "lot0": lot,
                        "risk_tl": lot * plan.risk_per_share, "last_kind": "",
                    }
                    last_close[t] = float(a.c[p])

        invested = sum(p_["state"].lot_remaining * last_close[t] for t, p_ in open_pos.items())
        equity[i] = cash + invested
        exposure[i] = invested / equity[i] if equity[i] > 0 else 0.0

    return {"trades": trades, "equity": equity, "exposure": exposure, "open_at_end": len(open_pos)}


def _trade_stats(sub: pd.DataFrame) -> dict:
    if sub.empty:
        return {"count": 0, "win_rate": 0.0, "pf": 0.0, "expectancy": 0.0, "net_r": 0.0}
    wins = sub[sub["R"] > 0]["R"]
    losses = sub[sub["R"] <= 0]["R"]
    pf = float(wins.sum() / abs(losses.sum())) if losses.sum() < 0 else np.inf
    return {
        "count": len(sub),
        "win_rate": round(len(wins) / len(sub) * 100.0, 1),
        "pf": round(pf, 2) if np.isfinite(pf) else 99.0,
        "expectancy": round(float(sub["R"].mean()), 3),
        "net_r": round(float(sub["R"].sum()), 2),
    }


def run_backtest(
    daily_dict: Dict[str, pd.DataFrame],
    xu100_df: Optional[pd.DataFrame] = None,
    cfg: Optional[BacktestConfig] = None,
) -> Optional[dict]:
    cfg = cfg or BacktestConfig()
    index_close = index_close_series(xu100_df)

    prepared: Dict[str, pd.DataFrame] = {}
    all_dates = set()
    for t, d in daily_dict.items():
        if d is None or len(d) < 80:
            continue
        frame = compute_swing_frame(d, index_close=index_close)
        frame = frame[~frame.index.duplicated(keep="last")].sort_index()
        prepared[t] = frame
        all_dates.update(frame.index[55:])
    if not prepared or not all_dates:
        return None

    dates = pd.DatetimeIndex(sorted(all_dates))
    regime_ok: Dict[pd.Timestamp, bool] = {}
    if cfg.use_regime_filter:
        regime_ok = regime_ok_by_day(compute_regime_series(xu100_df, prepared))

    data = _build_arrays(prepared, dates)
    liq = _liquidity_order(prepared, dates, cfg.min_tl_vol_m)

    sim = _simulate(data, dates, liq, regime_ok, cfg)
    if not sim["trades"]:
        return None

    tdf = pd.DataFrame(sim["trades"]).sort_values("Tarih").reset_index(drop=True)
    tdf["Kümülatif Kazanç (R)"] = tdf["R"].cumsum()
    split_idx = max(1, int(len(tdf) * cfg.in_sample_ratio))
    tdf["Ay"] = normalize_days(pd.DatetimeIndex(tdf["Tarih"])).to_period("M").astype(str)
    monthly = tdf.groupby("Ay", as_index=False)["R"].agg(İşlem="count", Net_R="sum", Ortalama_R="mean")

    day_idx = normalize_days(dates)
    eq = pd.Series(sim["equity"], index=day_idx)
    port = equity_metrics(eq, cfg.risk_free_annual)
    port.update({
        "initial": round(cfg.initial_capital, 2), "final": round(float(eq.iloc[-1]), 2),
        "avg_exposure_pct": round(float(sim["exposure"].mean() * 100.0), 1),
        "open_at_end": sim["open_at_end"], "start": day_idx[0], "end": day_idx[-1],
    })

    curves = pd.DataFrame({"Strateji": eq})
    xu_eq = buy_hold_equity(xu100_df["Close"], day_idx, cfg.initial_capital) if xu100_df is not None and not xu100_df.empty else None
    xu_stats = None
    if xu_eq is not None:
        curves["XU100 Al-Tut"] = xu_eq
        xu_stats = equity_metrics(xu_eq, cfg.risk_free_annual)

    random_summary = None
    if cfg.n_random_sims > 0:
        rng = np.random.default_rng(cfg.seed)
        rets, exps = [], []
        for _ in range(int(cfg.n_random_sims)):
            rs = _simulate(data, dates, liq, regime_ok, cfg, rng=rng)
            m = equity_metrics(pd.Series(rs["equity"], index=day_idx), cfg.risk_free_annual)
            rets.append(m["total_return_pct"] if m["total_return_pct"] is not None else 0.0)
            exps.append(float(np.mean([x["R"] for x in rs["trades"]])) if rs["trades"] else 0.0)
        rets_a, exps_a = np.array(rets), np.array(exps)
        strat_ret = port["total_return_pct"] or 0.0
        strat_exp = float(tdf["R"].mean())
        random_summary = {
            "n_sims": len(rets_a),
            "return_median": round(float(np.median(rets_a)), 2),
            "return_p5": round(float(np.percentile(rets_a, 5)), 2),
            "return_p95": round(float(np.percentile(rets_a, 95)), 2),
            "expectancy_median": round(float(np.median(exps_a)), 3),
            "expectancy_p5": round(float(np.percentile(exps_a, 5)), 3),
            "expectancy_p95": round(float(np.percentile(exps_a, 95)), 3),
            "strategy_beats_return_pct": round(float((rets_a < strat_ret).mean() * 100.0), 1),
            "strategy_beats_expectancy_pct": round(float((exps_a < strat_exp).mean() * 100.0), 1),
        }

    return {
        "overall": _trade_stats(tdf),
        "in_sample": _trade_stats(tdf.iloc[:split_idx]),
        "out_of_sample": _trade_stats(tdf.iloc[split_idx:]),
        "portfolio": port,
        "equity": curves,
        "benchmarks": {"xu100": xu_stats, "random": random_summary},
        "bootstrap": bootstrap_trade_ci(tdf["R"].to_numpy(), cfg.n_bootstrap, cfg.seed),
        "monthly": monthly,
        "df": tdf,
        "limitations": LIMITATIONS,
    }


# Eski ad (geriye uyumluluk). Simülasyon walk-forward DEĞİLDİR; yeni kodda run_backtest kullanın.
run_walk_forward_backtest = run_backtest

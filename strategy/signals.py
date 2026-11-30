"""Swing sinyalinin ve piyasa rejiminin TEK kaynağı.

Canlı tarayıcı (strategy/analyzer.py), arka plan görevi (jobs/scheduled_scan.py) ve backtest
(backtest/engine.py) sinyal koşullarını BURADAKİ fonksiyonlardan alır; eşikler config.py'dedir.
Böylece "tarayıcıda geçen sinyal ile backtest'te işlem açılan sinyal" aynı tanımdır.

Kapsam notu: Gün içi (15 dk) analiz bu modülün DIŞINDADIR; backtest günlük veriyle çalıştığı için
gün içi sinyalin geçmiş testi yapılamaz.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import (
    REGIME_BREADTH_MIN_STOCKS, REGIME_INDEX_EMA_TOLERANCE, REGIME_INDEX_MAX_DROP_PCT, REGIME_MIN_BREADTH,
    RS_LOOKBACK_DAYS, SWING_CHG_RANGE, SWING_MIN_RVOL, SWING_RSI_RANGE, TZ, WICK_MAX_RATIO,
)
from data.bist_rules import TICK_TABLE
from indicators.technical import atr, ema, get_completed_daily_bars, rsi

_BASE_CHECK_COLS: Tuple[str, ...] = ("c_trend", "c_rsi", "c_rvol", "c_chg", "c_wick", "c_ceiling")
RS_CHECK_COL = "c_rs"

# --------------------------------------------------------------------------------------
# Vektörel BIST tavan kontrolü (data.bist_rules.is_at_ceiling ile birebir aynı sonucu verir; testle doğrulanır)
# --------------------------------------------------------------------------------------
_TICK_UPPERS = np.array([u for u, _ in TICK_TABLE[:-1]], dtype=float)
_TICK_STEPS = np.array([s for _, s in TICK_TABLE], dtype=float)


def _tick_size_vec(price: np.ndarray) -> np.ndarray:
    return _TICK_STEPS[np.searchsorted(_TICK_UPPERS, price, side="right")]


def at_ceiling_vec(price: pd.Series, prev_close: pd.Series) -> pd.Series:
    """Her satır için: fiyat, önceki kapanışa göre +%10 tavan fiyatında mı? (prev_close NaN/<=0 -> False)"""
    p = price.to_numpy(dtype=float)
    pc = prev_close.to_numpy(dtype=float)
    valid = np.isfinite(p) & np.isfinite(pc) & (pc > 0)
    pc_safe = np.where(valid, pc, 1.0)
    p_safe = np.where(valid, np.maximum(0.01, p), 1.0)

    cap_raw = np.maximum(0.01, pc_safe * 1.10)
    cap_step = _tick_size_vec(cap_raw)
    cap = np.round(np.maximum(cap_step, np.floor(cap_raw / cap_step + 1e-9) * cap_step), 2)

    p_step = _tick_size_vec(p_safe)
    p_nearest = np.round(np.maximum(p_step, np.round(p_safe / p_step) * p_step), 2)
    return pd.Series(valid & (p_nearest >= cap), index=price.index)


# --------------------------------------------------------------------------------------
# Sinyal çerçevesi
# --------------------------------------------------------------------------------------
def _day_index(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Saat dilimi/saat farkından bağımsız karşılaştırma için tz'siz gün başlangıcı."""
    if idx.tz is not None:
        idx = idx.tz_convert(TZ).tz_localize(None)
    return idx.normalize()


def _relative_strength(close: pd.Series, index_close: pd.Series, lookback: int) -> pd.Series:
    """Hissenin `lookback` günlük getirisi - endeksin getirisi (yüzde puan). Yetersiz veri -> NaN."""
    ic = index_close.copy()
    ic.index = _day_index(pd.DatetimeIndex(ic.index))
    ic = ic[~ic.index.duplicated(keep="last")].sort_index()
    idx_ret = ic.pct_change(lookback)
    stock_days = _day_index(pd.DatetimeIndex(close.index))
    idx_ret_aligned = idx_ret.reindex(stock_days, method="ffill").to_numpy()
    stock_ret = close.pct_change(lookback).to_numpy()
    return pd.Series((stock_ret - idx_ret_aligned) * 100.0, index=close.index)


def compute_swing_frame(
    df: pd.DataFrame,
    index_close: Optional[pd.Series] = None,
    partial_last_fraction: Optional[float] = None,
) -> pd.DataFrame:
    """Günlük OHLCV'den tüm göstergeleri ve swing sinyal koşullarını TÜM satırlar için tek seferde üretir.

    index_close: XU100 kapanış serisi verilirse "endekse göre göreceli güç" koşulu eklenir. Hissenin 63 günlük
        verisi yoksa (NaN) bu koşul SAĞLANMAMIŞ sayılır (kanıtlanamayan güç, güç değildir).
    partial_last_fraction: Son mum seans içi YARIM mumsa (0-1 arası geçen seans oranı): son satırın RVOL'ü bu oranla
        normalize edilir ve fitil kontrolü yarım mum yerine bir önceki tamamlanmış mumdan alınır.
    Çıktı sütunları: ema20, ema50, rsi, atr, vol20, tl_vol, recent_low5, chg, rvol, wick_ratio, [rs63],
        c_trend, c_rsi, c_rvol, c_chg, c_wick, c_ceiling, [c_rs], signal.
    """
    d = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    d["ema20"] = ema(d["Close"], 20)
    d["ema50"] = ema(d["Close"], 50)
    d["rsi"] = rsi(d["Close"])
    d["atr"] = atr(d)
    d["vol20"] = d["Volume"].rolling(20).mean()
    d["tl_vol"] = (d["Close"] * d["Volume"]).rolling(20).mean() / 1e6
    d["recent_low5"] = d["Low"].rolling(5).min()

    prev_close = d["Close"].shift(1)
    d["chg"] = (d["Close"] / prev_close - 1.0) * 100.0
    d["rvol"] = np.where(d["vol20"] > 0, d["Volume"] / d["vol20"], np.where(d["vol20"].isna(), np.nan, 1.0))

    bar_range = d["High"] - d["Low"]
    upper_wick = d["High"] - np.maximum(d["Open"], d["Close"])
    d["wick_ratio"] = np.where(bar_range > 0, upper_wick / bar_range.where(bar_range > 0, 1.0), 0.0)

    if partial_last_fraction is not None and len(d) >= 2:
        last, prev = d.index[-1], d.index[-2]
        frac = max(float(partial_last_fraction), 1e-6)
        d.loc[last, "rvol"] = d.loc[last, "rvol"] / frac
        d.loc[last, "wick_ratio"] = d.loc[prev, "wick_ratio"]

    rsi_lo, rsi_hi = SWING_RSI_RANGE
    chg_lo, chg_hi = SWING_CHG_RANGE
    d["c_trend"] = (d["Close"] > d["ema20"]) & (d["ema20"] > d["ema50"])
    d["c_rsi"] = (d["rsi"] >= rsi_lo) & (d["rsi"] <= rsi_hi)
    d["c_rvol"] = d["rvol"] >= SWING_MIN_RVOL
    d["c_chg"] = (d["chg"] >= chg_lo) & (d["chg"] <= chg_hi)
    d["c_wick"] = d["wick_ratio"] <= WICK_MAX_RATIO
    d["c_ceiling"] = ~at_ceiling_vec(d["Close"], prev_close)

    cols = list(_BASE_CHECK_COLS)
    if index_close is not None:
        d["rs63"] = _relative_strength(d["Close"], index_close, RS_LOOKBACK_DAYS)
        d[RS_CHECK_COL] = d["rs63"] > 0.0
        cols.append(RS_CHECK_COL)

    d["signal"] = d[cols].all(axis=1) & (d["atr"] > 0)
    return d


def index_close_series(xu100_df: Optional[pd.DataFrame]) -> Optional[pd.Series]:
    """Göreceli güç için XU100 kapanışları; 63 günlük getiri hesaplanamayacak kadar kısa/boşsa None."""
    if xu100_df is None or xu100_df.empty or len(xu100_df) < RS_LOOKBACK_DAYS + 1:
        return None
    return xu100_df["Close"]


def swing_checks(row: pd.Series, use_rs: bool) -> List[Tuple[str, bool]]:
    """Arayüz için (etiket, sağlandı mı) listesi. Boolean değerler compute_swing_frame sütunlarından GELİR."""
    lo, hi = SWING_RSI_RANGE
    checks: List[Tuple[str, bool]] = [
        ("Orta/uzun vade trend yukarı (Fiyat > EMA20 > EMA50)", bool(row["c_trend"])),
        (f"Momentum dengeli (RSI {row['rsi']:.0f})", bool(row["c_rsi"])),
        (f"Normalize alıcı hacmi ortalamanın üzerinde ({row['rvol']:.2f}x)", bool(row["c_rvol"])),
        (f"Fiyat aşırı primli değil (%{row['chg']:+.1f})", bool(row["c_chg"])),
        ("Tamamlanmış mumda üst fitil baskısı yok", bool(row["c_wick"])),
        ("Hisse tavan fiyatta değil", bool(row["c_ceiling"])),
    ]
    if use_rs:
        rs = row.get("rs63", np.nan)
        label = (
            f"Endekse göre göreceli güç pozitif ({RS_LOOKBACK_DAYS} gün: {rs:+.1f} puan)"
            if pd.notna(rs) else f"Endekse göre göreceli güç ({RS_LOOKBACK_DAYS} gün): veri yetersiz"
        )
        checks.append((label, bool(row[RS_CHECK_COL])))
    return checks


# --------------------------------------------------------------------------------------
# Piyasa rejimi: XU100 + piyasa genişliği
# --------------------------------------------------------------------------------------
def compute_regime_series(
    xu100_df: Optional[pd.DataFrame],
    daily_dict: Dict[str, pd.DataFrame],
) -> Optional[pd.DataFrame]:
    """Gün bazında rejim. İndeks: tz'siz gün. Sütunlar:
    idx_chg (%), idx_vs_ema20 (%), idx_ok, breadth (0-1), n_breadth, breadth_ok, regime_ok.

    - idx_ok: endeks günlük değişimi > REGIME_INDEX_MAX_DROP_PCT VE kapanış >= EMA20 x REGIME_INDEX_EMA_TOLERANCE.
    - breadth: o gün EMA50 hesaplanabilen hisselerin kaçı kendi EMA50'sinin üzerinde kapattı.
      Ölçülebilen hisse sayısı REGIME_BREADTH_MIN_STOCKS'tan azsa breadth_ok NÖTR (True) sayılır.
    - regime_ok = idx_ok & breadth_ok. XU100 verisi yoksa None döner (rejim değerlendirilemez).
    """
    if xu100_df is None or xu100_df.empty or len(xu100_df) < 25:
        return None
    xc = xu100_df["Close"].copy()
    xc.index = _day_index(pd.DatetimeIndex(xc.index))
    xc = xc[~xc.index.duplicated(keep="last")].sort_index()
    x_ema20 = ema(xc, 20)
    out = pd.DataFrame(index=xc.index)
    out["idx_chg"] = xc.pct_change() * 100.0
    out["idx_vs_ema20"] = (xc / x_ema20 - 1.0) * 100.0
    out["idx_ok"] = (out["idx_chg"] > REGIME_INDEX_MAX_DROP_PCT) & (xc >= x_ema20 * REGIME_INDEX_EMA_TOLERANCE)

    above: Dict[str, pd.Series] = {}
    for t, d in daily_dict.items():
        if d is None or len(d) < 51:
            continue
        c = d["Close"].copy()
        c.index = _day_index(pd.DatetimeIndex(c.index))
        c = c[~c.index.duplicated(keep="last")].sort_index()
        e50 = ema(c, 50)
        flag = (c > e50).astype(float)
        flag.iloc[:50] = np.nan                       # EMA50 ısınma dönemi ölçüme katılmaz
        above[t] = flag
    if above:
        panel = pd.concat(above, axis=1).reindex(out.index)
        out["breadth"] = panel.mean(axis=1, skipna=True)
        out["n_breadth"] = panel.notna().sum(axis=1).astype(int)
    else:
        out["breadth"] = np.nan
        out["n_breadth"] = 0
    measurable = out["n_breadth"] >= REGIME_BREADTH_MIN_STOCKS
    out["breadth_ok"] = np.where(measurable, out["breadth"] >= REGIME_MIN_BREADTH, True)
    out["breadth_ok"] = out["breadth_ok"].astype(bool)
    out["regime_ok"] = out["idx_ok"].fillna(False).astype(bool) & out["breadth_ok"]
    return out


def regime_ok_by_day(regime: Optional[pd.DataFrame]) -> Dict[pd.Timestamp, bool]:
    if regime is None:
        return {}
    return {dt: bool(v) for dt, v in regime["regime_ok"].items()}


def day_key(ts: pd.Timestamp) -> pd.Timestamp:
    """Hisse zaman damgasını compute_regime_series indeksindeki gün anahtarına çevirir."""
    return _day_index(pd.DatetimeIndex([ts]))[0]


@dataclass(frozen=True)
class RegimeStatus:
    ok: Optional[bool]               # None: değerlendirilemedi (XU100 verisi yok) -> filtre engellemez, uyarı verilir
    as_of: Optional[str]
    idx_chg: Optional[float]
    idx_vs_ema20: Optional[float]
    breadth: Optional[float]
    n_breadth: int
    breadth_measured: bool
    message: str


def evaluate_live_regime(
    xu100_df: Optional[pd.DataFrame],
    daily_dict: Dict[str, pd.DataFrame],
    now: Optional[pd.Timestamp] = None,
) -> RegimeStatus:
    """Canlı tarama için SON TAMAMLANMIŞ günün rejimi (seans içi yarım mum rejimi bozmasın diye hariç tutulur)."""
    now = now or pd.Timestamp.now(TZ)
    x = get_completed_daily_bars(xu100_df, now) if xu100_df is not None else None
    stocks = {t: get_completed_daily_bars(d, now) for t, d in daily_dict.items() if d is not None and not d.empty}
    reg = compute_regime_series(x, stocks)
    if reg is None or reg.empty:
        return RegimeStatus(None, None, None, None, None, 0, False,
                            "XU100 verisi alınamadı; piyasa rejimi değerlendirilemedi (filtre uygulanmadı).")
    last = reg.iloc[-1]
    measured = int(last["n_breadth"]) >= REGIME_BREADTH_MIN_STOCKS
    ok = bool(last["regime_ok"])
    parts = [
        f"XU100 günlük %{last['idx_chg']:+.2f}, EMA20'ye göre %{last['idx_vs_ema20']:+.2f}",
        (f"piyasa genişliği %{last['breadth'] * 100:.0f} (eşik %{REGIME_MIN_BREADTH * 100:.0f}, {int(last['n_breadth'])} hisse)"
         if measured else f"piyasa genişliği ölçülemedi (<{REGIME_BREADTH_MIN_STOCKS} hisse; nötr sayıldı)"),
    ]
    msg = ("Piyasa rejimi UYGUN — " if ok else "Piyasa rejimi UYGUN DEĞİL — ") + "; ".join(parts) + "."
    return RegimeStatus(
        ok=ok, as_of=reg.index[-1].strftime("%d.%m.%Y"),
        idx_chg=float(last["idx_chg"]), idx_vs_ema20=float(last["idx_vs_ema20"]),
        breadth=float(last["breadth"]) if measured else None, n_breadth=int(last["n_breadth"]),
        breadth_measured=measured, message=msg,
    )

"""Backtest metrikleri: günlük özkaynak serisinden CAGR / MDD (%) / Sharpe ve trade'ler üzerinden bootstrap güven aralığı."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from config import TZ

TRADING_DAYS = 252


def normalize_days(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Saat dilimi/saatten bağımsız, tz'siz gün başlangıcı."""
    idx = pd.DatetimeIndex(idx)
    if idx.tz is not None:
        idx = idx.tz_convert(TZ).tz_localize(None)
    return idx.normalize()


def equity_metrics(equity: pd.Series, rf_annual: float = 0.0) -> Dict[str, Optional[float]]:
    """GÜNLÜK özkaynak serisinden: toplam getiri %, CAGR %, Max Drawdown % (negatif), yıllıklandırılmış Sharpe.

    Sharpe = ortalama(günlük getiri - rf/252) / std(günlük getiri, ddof=1) x sqrt(252). Sıfır oynaklıkta 0.
    CAGR, 30 günden kısa dönemde anlamsız olduğu için None döner.
    """
    eq = equity.dropna().astype(float)
    if len(eq) < 2 or eq.iloc[0] <= 0:
        return {"total_return_pct": None, "cagr_pct": None, "mdd_pct": None, "sharpe": None, "days": 0}
    rets = eq.pct_change().dropna()
    days = int((eq.index[-1] - eq.index[0]).days)
    total = float(eq.iloc[-1] / eq.iloc[0] - 1.0)
    cagr = None
    if days >= 30:
        cagr = -100.0 if total <= -1.0 else ((1.0 + total) ** (365.25 / days) - 1.0) * 100.0
    mdd = float((eq / eq.cummax() - 1.0).min() * 100.0)
    excess = rets - rf_annual / TRADING_DAYS
    sd = float(excess.std(ddof=1)) if len(excess) > 1 else 0.0
    sharpe = float(excess.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else 0.0
    return {
        "total_return_pct": round(total * 100.0, 2),
        "cagr_pct": round(cagr, 2) if cagr is not None else None,
        "mdd_pct": round(mdd, 2),
        "sharpe": round(sharpe, 2),
        "days": days,
    }


def buy_hold_equity(close: pd.Series, day_index: pd.DatetimeIndex, initial: float) -> Optional[pd.Series]:
    """Aynı günlerde (tz'siz gün indeksi) al-tut özkaynak serisi; ilk gün `initial` TL'ye ölçeklenir."""
    if close is None or len(close) == 0:
        return None
    c = close.dropna().astype(float).copy()
    c.index = normalize_days(c.index)
    c = c[~c.index.duplicated(keep="last")].sort_index()
    aligned = c.reindex(day_index, method="ffill")
    if aligned.isna().all() or pd.isna(aligned.iloc[0]) or aligned.iloc[0] <= 0:
        return None
    return aligned / aligned.iloc[0] * initial


def bootstrap_trade_ci(
    r: np.ndarray, n_boot: int = 2000, seed: int = 42, alpha: float = 0.05,
) -> Optional[dict]:
    """İşlem R'leri üzerinden bootstrap (yerine koyarak yeniden örnekleme) güven aralıkları.

    Uyarı: işlemlerin bağımsız olduğunu varsayar; aynı dönemde açık işlemler birbirine bağlıdır, bu yüzden
    aralıklar olduğundan DAR olabilir. 5'ten az işlemde hesaplanmaz (None).
    """
    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < 5:
        return None
    rng = np.random.default_rng(seed)
    samples = r[rng.integers(0, len(r), size=(int(n_boot), len(r)))]
    exp_r = samples.mean(axis=1)
    wins = np.where(samples > 0, samples, 0.0).sum(axis=1)
    losses = -np.where(samples <= 0, samples, 0.0).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        pf = np.where(losses > 0, wins / losses, np.nan)
    win_rate = (samples > 0).mean(axis=1) * 100.0
    lo, hi = alpha / 2 * 100.0, (1 - alpha / 2) * 100.0

    def ci(a: np.ndarray) -> Optional[tuple]:
        a = a[np.isfinite(a)]
        return (round(float(np.percentile(a, lo)), 3), round(float(np.percentile(a, hi)), 3)) if len(a) else None

    return {
        "n_trades": int(len(r)), "n_boot": int(n_boot), "confidence": 1.0 - alpha,
        "expectancy_ci": ci(exp_r), "profit_factor_ci": ci(pf), "win_rate_ci": ci(win_rate),
        "p_expectancy_le_zero": round(float((exp_r <= 0).mean()), 3),
    }

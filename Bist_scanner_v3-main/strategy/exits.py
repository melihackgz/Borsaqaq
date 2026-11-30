"""Çıkış kuralının TEK kaynağı: backtest (backtest/engine.py) ve canlı pozisyon uyarıları (app.py) buradan beslenir.

Kural (config.py'deki sabitlerle):
  1. Stop: açılış stop altındaysa AÇILIŞTA (gap), değilse stop fiyatından çıkılır. Aynı mumda stop ve hedef birlikte
     görülürse mum içi sıra bilinmediğinden STOP önce işlenir (temkinli).
  2. T1: pozisyonun EXIT_T1_FRACTION'ı satılır, stop girişe çekilir (T1 mumunun düşüğü giriş stopuna karşı test edilmez).
  3. T2: kalan lotun tamamı satılır.
  4. T1 sonrası: kapanış EMA20'nin altındaysa kalan lot kapanışta çıkılır.
  5. Zaman stopu: girişten itibaren iş günü sayısı, T1 alınmadıysa hold_days, alındıysa hold_days_after_t1'e ulaşınca
     kalan lot kapanışta çıkılır.
Limit emirleri (T1/T2) gap'li açılışta açılış fiyatından dolar (hedeften iyi fiyat).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from config import EXIT_T1_FRACTION, EXIT_TIME_STOP_DAYS_AFTER_T1, EXIT_TIME_STOP_DAYS_NO_T1

KIND_GAP_STOP = "Gap Stop"
KIND_STOP = "Zarar Kes"
KIND_T1 = "Kâr Hedefi 1 (Kısmi)"
KIND_T2 = "Kâr Hedefi 2"
KIND_EMA20 = "EMA20 Altı Kapanış"
KIND_TIME = "Süre Sonu"


@dataclass(frozen=True)
class ExitRules:
    t1_fraction: float = EXIT_T1_FRACTION
    hold_days: int = EXIT_TIME_STOP_DAYS_NO_T1
    hold_days_after_t1: int = EXIT_TIME_STOP_DAYS_AFTER_T1


@dataclass
class ExitState:
    entry: float
    stop: float                 # GÜNCEL stop (T1 sonrası girişe çekilmiş olabilir)
    target1: float
    target2: float
    lot_initial: int
    lot_remaining: int
    t1_taken: bool = False
    days_held: int = 0


@dataclass(frozen=True)
class ExitAction:
    kind: str
    lot: int
    price: float


def t1_sell_lots(lot_initial: int, fraction: float = EXIT_T1_FRACTION) -> int:
    """T1'de satılacak lot. 1 lotluk pozisyon bölünemez (0 döner: yalnızca stop girişe çekilir);
    pozisyonun tamamı hiçbir zaman T1'de satılmaz."""
    if lot_initial < 2:
        return 0
    return int(min(lot_initial - 1, max(1, round(lot_initial * fraction))))


def _close_all(state: ExitState, kind: str, price: float, out: List[ExitAction]) -> None:
    if state.lot_remaining > 0:
        out.append(ExitAction(kind, state.lot_remaining, float(price)))
        state.lot_remaining = 0


def process_bar(
    state: ExitState, o: float, h: float, l: float, c: float, ema20: float, rules: ExitRules = ExitRules(),
) -> List[ExitAction]:
    """Girişten SONRAKİ her günlük mum için çağrılır; durumu günceller ve gerçekleşen çıkışları döndürür."""
    out: List[ExitAction] = []
    state.days_held += 1

    if o <= state.stop:
        _close_all(state, KIND_GAP_STOP, o, out)
        return out
    if l <= state.stop:
        _close_all(state, KIND_STOP, state.stop, out)
        return out

    if not state.t1_taken and h >= state.target1:
        n = t1_sell_lots(state.lot_initial, rules.t1_fraction)
        n = min(n, state.lot_remaining)
        if n > 0:
            out.append(ExitAction(KIND_T1, n, float(max(o, state.target1))))
            state.lot_remaining -= n
        state.t1_taken = True
        state.stop = max(state.stop, state.entry)

    if state.lot_remaining > 0 and h >= state.target2:
        _close_all(state, KIND_T2, max(o, state.target2), out)
        return out

    if state.t1_taken and np.isfinite(ema20) and c < ema20:
        _close_all(state, KIND_EMA20, c, out)
        return out

    limit = rules.hold_days_after_t1 if state.t1_taken else rules.hold_days
    if state.days_held >= limit:
        _close_all(state, KIND_TIME, c, out)
    return out


def live_exit_signal(
    entry: float, stop: float, target1: float, target2: float, t1_taken: bool,
    price: float, ema20: float, days_held: int, rules: ExitRules = ExitRules(),
) -> str:
    """Açık pozisyon için güncel fiyata göre ilgili çıkış kriteri metni ('' = kriter yok). Karar kullanıcıya aittir."""
    eff_stop = max(stop, entry) if t1_taken else stop
    if price <= eff_stop:
        return "🛑 Stop seviyesine ulaşıldı" + (" (T1 sonrası giriş seviyesi)" if t1_taken else "")
    if price >= target2:
        return "🎯 2. hedefe ulaşıldı (kalan lot çıkış kriteri)"
    if not t1_taken and price >= target1:
        return f"✅ 1. hedefe ulaşıldı (kural: pozisyonun %{rules.t1_fraction * 100:.0f}'ü satılır, stop girişe çekilir)"
    if t1_taken and np.isfinite(ema20) and price < ema20:
        return "⚠️ EMA20 altı (T1 sonrası kalan lot çıkış kriteri)"
    limit = rules.hold_days_after_t1 if t1_taken else rules.hold_days
    if days_held >= limit:
        return f"⏳ Zaman stopu: {days_held} iş günü (sınır {limit})"
    return ""

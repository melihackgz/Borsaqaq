from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
from config import MAX_STOP_ATR_INTRADAY, MAX_STOP_ATR_SWING
from data.bist_rules import clamp_to_bist_band, round_to_tick


@dataclass
class TradePlan:
    entry: float
    stop: float
    risk_per_share: float
    target1: float
    target2: float
    is_wide: bool
    plan_note: str
    rr1: float
    rr2: float
    band_clamped: bool = False
    stop_atr_mult: float = 0.0       # Gerçek stop mesafesi / günlük ATR
    max_stop_atr_mult: float = 0.0   # İzin verilen üst sınır (ATR katı)
    reject_reason: str = ""

    @property
    def rejected(self) -> bool:
        """Stop mesafesi üst sınırı aşıyorsa plan REDDEDİLİR (stop daraltılıp riski gizlenmez)."""
        return self.is_wide


def compute_smart_plan(
    entry: float,
    raw_support: float,
    daily_atr: float,
    temel_puan: Optional[float],
    tek_puan: float,
    is_swing: bool,
    prev_close: Optional[float] = None,
) -> TradePlan:
    """Canlı tarama ve backtest motorunun ortak kullandığı tek kaynaklı stop/hedef motoru."""
    if is_swing and temel_puan is not None:
        if temel_puan >= 65:
            atr_buffer, rr1, rr2 = 0.65, 2.2, 3.8
            plan_note = f"Bilanço güçlü ({temel_puan:.0f}/100): Destek payı korundu, hedefler genişletildi."
        elif temel_puan >= 45:
            atr_buffer, rr1, rr2 = 0.50, 1.8, 3.0
            plan_note = f"Bilanço orta ({temel_puan:.0f}/100): Standart teknik destek ve hedefler uygulandı."
        else:
            atr_buffer, rr1, rr2 = 0.35, 1.4, 2.2
            plan_note = f"Bilanço zayıf ({temel_puan:.0f}/100): Stop sıkılaştırıldı, hedefler yakın tutuldu."
    else:
        atr_buffer = 0.30 if not is_swing else 0.50
        rr1 = 1.6 if tek_puan >= 80 else 1.4
        rr2 = 2.6 if tek_puan >= 80 else 2.2
        plan_note = "Teknik destek (EMA/VWAP) ve günlük ATR baz alınarak hesaplandı."

    stop = raw_support - atr_buffer * daily_atr
    min_stop_dist = 0.35 * daily_atr
    if (entry - stop) < min_stop_dist:
        stop = entry - min_stop_dist

    # Stop KIRPILMAZ: destekten türeyen gerçek mesafe üst sınırı aşıyorsa plan reddedilir.
    # (Eski davranış stop'u sessizce 1.8 ATR'ye çekiyor, destek altında çok daha yakın bir stop üretip
    # riski olduğundan küçük gösteriyordu.) Karşılaştırma tick yuvarlamasından ÖNCEKİ mesafeyle yapılır.
    max_mult = MAX_STOP_ATR_SWING if is_swing else MAX_STOP_ATR_INTRADAY
    raw_dist = entry - stop
    stop_mult = (raw_dist / daily_atr) if daily_atr > 0 else float("inf")
    is_wide = stop_mult > max_mult + 1e-9

    entry_tick = round_to_tick(entry, direction="nearest")
    stop_tick = round_to_tick(stop, direction="down")
    if stop_tick >= entry_tick:
        stop_tick = round_to_tick(entry_tick - max(0.01, 0.35 * daily_atr), direction="down")

    band_clamped = False
    if prev_close is not None and prev_close > 0 and not is_swing:
        stop_tick, band_clamped = clamp_to_bist_band(stop_tick, prev_close)

    risk = max(entry_tick - stop_tick, 0.01)
    t1_tick = round_to_tick(entry_tick + rr1 * risk, direction="up")
    t2_tick = round_to_tick(entry_tick + rr2 * risk, direction="up")

    if prev_close is not None and prev_close > 0 and not is_swing:
        t1_tick, c2 = clamp_to_bist_band(t1_tick, prev_close)
        t2_tick, c3 = clamp_to_bist_band(t2_tick, prev_close)
        band_clamped = band_clamped or c2 or c3

    reject_reason = ""
    if is_wide:
        reject_reason = (
            f"Stop mesafesi {stop_mult:.2f} ATR; izin verilen üst sınır {max_mult:.1f} ATR. "
            f"Teknik destek girişten çok uzak olduğu için işlem planı reddedildi (stop daraltılmadı)."
        )

    return TradePlan(
        entry=entry_tick,
        stop=stop_tick,
        risk_per_share=round(max(entry_tick - stop_tick, 0.01), 4),
        target1=t1_tick,
        target2=t2_tick,
        is_wide=is_wide,
        plan_note=plan_note,
        rr1=rr1,
        rr2=rr2,
        band_clamped=band_clamped,
        stop_atr_mult=round(stop_mult, 3) if stop_mult != float("inf") else stop_mult,
        max_stop_atr_mult=max_mult,
        reject_reason=reject_reason,
    )

from __future__ import annotations
from typing import Tuple
import pandas as pd
from config import BIST_DAILY_BAND, IPO_EXEMPT_BARS, SPLIT_ANOMALY_THRESHOLD

ANOMALY_WINDOW_BARS = 30


def detect_unadjusted_split_anomaly(
    df: pd.DataFrame,
    threshold: float = SPLIT_ANOMALY_THRESHOLD,
    ipo_exempt_bars: int = IPO_EXEMPT_BARS,
) -> Tuple[bool, str]:
    """Düzeltilmemiş bedelsiz/bölünme kaynaklı yapay fiyat düşüşlerini tespit eder.

    Mantık: Pay Piyasası'nda günlük fiyat marjı ±%10'dur (BIST_DAILY_BAND); bu yüzden bir hissenin TEK günde
    %10.5'ten fazla düşmesi piyasa hareketiyle açıklanamaz, seri düzeltilmemiş bir kurumsal olay içerir.
    %10.5 eşiği, fiyat adımı yuvarlamasına pay bırakır; tam taban (-%10) bayrak üretmez.

    Sınırlar (bilinçli):
    - Seri başındaki ilk `ipo_exempt_bars` işlem gününün getirileri hariç tutulur (halka arz ilk günleri). Seri
      başlangıcı ile halka arz tarihi aynı kabul edilir; ilgili günler son 30 mum penceresine yalnızca kısa
      (yeni listelenmiş) serilerde girer. Halka arz tarihi bilinmediği için bu bir veri tabanlı yaklaşımdır.
    - %11.7'den küçük düşüş üreten bedelsizler (örn. %10 bedelsiz ≈ -%9.1) fiyat marjı içinde kalır ve BU YÖNTEMLE
      normal bir düşüşten ayırt edilemez.
    - Yalnızca DÜŞÜŞ taranır (ters bölünme kaynaklı yukarı sıçramalar taranmaz).
    """
    if df is None or len(df) < 15:
        return False, ""
    pct = df["Close"].pct_change()
    if ipo_exempt_bars > 0:
        pct.iloc[: ipo_exempt_bars + 1] = float("nan")
    recent = pct.tail(ANOMALY_WINDOW_BARS).dropna()
    extreme = recent[recent < -threshold]
    if not extreme.empty:
        dt_str = extreme.index[-1].strftime("%d.%m.%Y")
        drop_pct = float(extreme.iloc[-1]) * 100
        return True, (
            f"{dt_str} tarihinde %{drop_pct:.1f} tek günlük düşüş: BIST ±%{BIST_DAILY_BAND * 100:.0f} günlük fiyat "
            f"marjının dışında (olası bedelsiz/bölünme düzeltme farkı)."
        )
    return False, ""

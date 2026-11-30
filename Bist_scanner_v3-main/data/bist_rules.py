from __future__ import annotations
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Set, Tuple
import pandas as pd
from config import BANNED_LIST_STALE_DAYS, BIST_HALF_DAYS, BIST_HOLIDAYS, TZ
from logger import get_logger
from storage.repository import DB_PATH, get_banned_tickers

log = get_logger("bist_rules")

# Seans saatleri (tek kaynak: bist_market_status ve should_warn_intraday_close ortak kullanır)
REGULAR_CLOSE_HM = (18, 10)       # Kapanış seansı dahil son dakika
HALF_DAY_CLOSE_HM = (12, 40)
REGULAR_WARN_HM = (17, 30)        # "Seans kapanışına 30 dk'dan az" eşiği
HALF_DAY_WARN_HM = (12, 15)

# Borsa İstanbul Pay Piyasası Fiyat Adımı Tablosu (BIST Yönergesi)
TICK_TABLE = [
    (20.00, 0.01),
    (50.00, 0.02),
    (100.00, 0.05),
    (250.00, 0.10),
    (500.00, 0.25),
    (1000.00, 0.50),
    (2500.00, 1.00),
    (float("inf"), 2.50),
]


def get_tick_size(price: float) -> float:
    p = max(0.01, float(price))
    for upper, step in TICK_TABLE:
        if p < upper:
            return step
    return 2.50


def round_to_tick(price: float, direction: str = "nearest") -> float:
    p = max(0.01, float(price))
    step = get_tick_size(p)
    ratio = p / step
    if direction == "down":
        ticks = math.floor(ratio + 1e-9)
    elif direction == "up":
        ticks = math.ceil(ratio - 1e-9)
    else:
        ticks = round(ratio)
    return round(max(step, ticks * step), 2)


def get_bist_daily_limits(prev_close: float) -> Tuple[float, float]:
    """Önceki kapanışa göre BIST ±%10 taban ve tavan fiyatlarını geçerli adıma yuvarlar."""
    floor_p = round_to_tick(prev_close * 0.90, direction="up")
    ceil_p = round_to_tick(prev_close * 1.10, direction="down")
    return floor_p, ceil_p


def is_at_ceiling(price: float, prev_close: float) -> bool:
    if prev_close <= 0:
        return False
    _, ceil_p = get_bist_daily_limits(prev_close)
    return round_to_tick(price, "nearest") >= ceil_p


def clamp_to_bist_band(price: float, prev_close: float) -> Tuple[float, bool]:
    floor_p, ceil_p = get_bist_daily_limits(prev_close)
    if price < floor_p:
        return floor_p, True
    if price > ceil_p:
        return ceil_p, True
    return price, False


def bist_market_status(now: pd.Timestamp | None = None) -> Tuple[str, str]:
    now = now or pd.Timestamp.now(TZ)
    d_str = now.strftime("%Y-%m-%d")
    hm = (now.hour, now.minute)

    if now.weekday() >= 5 or d_str in BIST_HOLIDAYS:
        return "closed", "BIST bugün kapalı (Hafta sonu / Resmi-Dini Tatil). Veriler son işlem gününe aittir."

    is_half = d_str in BIST_HALF_DAYS
    close_hm = HALF_DAY_CLOSE_HM if is_half else REGULAR_CLOSE_HM
    if hm < (9, 40) or hm > close_hm:
        return "closed", "Borsa şu an kapalı. Görünen rakamlar son işlem gününe aittir."
    if is_half and hm >= HALF_DAY_WARN_HM:
        return "late", "Arife (yarım gün) seansı kapanmak üzere (12:40). Yeni işlem açmayın."
    if hm < (10, 15):
        return "early", "Açılış seansı / ilk 15 dk oynaklığı yüksek. 10:15 sonrası daha sağlıklıdır."
    if (18, 0) <= hm <= (18, 10):
        return "late", "Kapanış seansı (18:00–18:10) aktif; yalnızca kapanış fiyatından eşleşme yapılır."
    if hm >= REGULAR_WARN_HM:
        return "late", "Seans kapanışına 30 dakikadan az kaldı. Gün içi işlemleri kapatma zamanı."
    return "open", "BIST sürekli müzayede seansı açık."


def should_warn_intraday_close(now: Optional[pd.Timestamp] = None) -> bool:
    """Gün içi pozisyonlar için "kapanışa az kaldı" uyarısı: işlem günü VE seans içinde VE (saat, dakika) >= eşik.

    Eski kontrol `hour >= 17 and minute >= 30` idi: 18:05'te yanlışlıkla False (dakika < 30),
    19:45'te ise seans bittiği hâlde True dönüyordu.
    """
    now = now or pd.Timestamp.now(TZ)
    d_str = now.strftime("%Y-%m-%d")
    if now.weekday() >= 5 or d_str in BIST_HOLIDAYS:
        return False
    is_half = d_str in BIST_HALF_DAYS
    warn_hm = HALF_DAY_WARN_HM if is_half else REGULAR_WARN_HM
    close_hm = HALF_DAY_CLOSE_HM if is_half else REGULAR_CLOSE_HM
    return warn_hm <= (now.hour, now.minute) <= close_hm


# --------------------------------------------------------------------------------------
# Kullanıcı yönetimli VBTS / Brüt Takas / Tedbirli hisse listesi (SQLite). Ağ çağrısı YOKTUR.
# --------------------------------------------------------------------------------------
_TICKER_RE = re.compile(r"^[A-Z0-9]{2,8}$")


@dataclass
class BannedListInfo:
    tickers: Set[str] = field(default_factory=set)
    updated_at: Optional[str] = None
    warning: Optional[str] = None


def parse_ticker_text(text: str) -> Tuple[List[str], List[str]]:
    """Virgül/boşluk/satır ayraçlı metni (geçerli, geçersiz) sembol listelerine ayırır. `.IS` eki atılır."""
    tokens = [t.strip().upper().removesuffix(".IS") for t in re.split(r"[,\s;]+", text or "") if t.strip()]
    valid, invalid = [], []
    for t in tokens:
        (valid if _TICKER_RE.match(t) else invalid).append(t)
    return sorted(set(valid)), sorted(set(invalid))


def banned_list_warning(
    updated_at: Optional[str],
    now: Optional[pd.Timestamp] = None,
    stale_days: float = BANNED_LIST_STALE_DAYS,
) -> Optional[str]:
    """Liste hiç kaydedilmediyse veya `stale_days` günden eskiyse kullanıcıya gösterilecek uyarı; güncelse None."""
    if not updated_at:
        return ("Tedbirli (VBTS / Brüt Takas) hisse listesi HİÇ GİRİLMEDİ. Liste şu an boş olduğundan tedbirli hisseler "
                "taramaya dahil olabilir. Güncel listeyi Borsa İstanbul / KAP duyurularından kontrol edip kaydedin.")
    now = now or pd.Timestamp.now(TZ)
    try:
        ts = pd.Timestamp(updated_at)
        ts = ts.tz_localize(TZ) if ts.tzinfo is None else ts.tz_convert(TZ)
    except Exception:
        return "Tedbirli hisse listesinin son güncelleme zamanı okunamadı; listeyi yeniden kaydedin."
    age_days = (now - ts).total_seconds() / 86400.0
    if age_days > stale_days:
        return (f"Tedbirli (VBTS / Brüt Takas) hisse listesi {int(age_days)} gün önce ({ts.strftime('%d.%m.%Y %H:%M')}) "
                f"güncellendi ve ESKİ olabilir. Borsa İstanbul / KAP'tan kontrol edip güncelleyin veya \"hâlâ güncel\" olarak onaylayın.")
    return None


def load_banned_tickers(db_path: Path = DB_PATH, now: Optional[pd.Timestamp] = None) -> BannedListInfo:
    tickers, updated_at = get_banned_tickers(db_path)
    return BannedListInfo(tickers=tickers, updated_at=updated_at, warning=banned_list_warning(updated_at, now))

from __future__ import annotations
from typing import Dict, List, Tuple

TZ = "Europe/Istanbul"
APP_VERSION = "2.0.0"

# Analiz modu etiketleri (UI, günlük kaydı ve karar mantığı bu sabitleri kullanır)
MODE_INTRADAY = "⚡ Gün İçi (Aynı Gün Kapanış)"
MODE_SWING = "🌊 Birkaç Günlük / Haftalık (Swing)"

# Bütçe ve Tarama Limitleri
MAX_HEAVY_ANALYSIS_CANDIDATES = 120
MAX_FUNDAMENTAL_CANDIDATES = 120
SCAN_TIME_BUDGET_SEC = 25.0

# Komisyon, BSMV ve Kayma Varsayılanları (Türkiye aracı kurum standartları)
DEFAULT_COMMISSION_RATE = 0.0005      # On binde 5 (%0.05)
DEFAULT_BSMV_RATE = 0.05              # Komisyon üzerinden %5 BSMV
DEFAULT_SLIPPAGE_RATE = 0.0010        # Tek yön %0.10 kayma

# Skor Ağırlıkları (Merkezi Config)
INTRADAY_WEIGHTS: Dict[str, float] = {"tek": 0.65, "para": 0.35}
SWING_WEIGHTS: Dict[str, float] = {"tek": 0.40, "temel": 0.35, "para": 0.25}

# Kalibre Edilmiş Skor Etiketleri (Tahmin gücü ima etmeyen karar destek etiketleri)
SCORE_LABELS: List[Tuple[float, str, str]] = [
    (75.0, "KRİTER UYUMU YÜKSEK", "#16a34a"),
    (60.0, "KRİTERLERE UYGUN", "#2563eb"),
    (0.0, "İZLEME / TEMKİNLİ", "#d97706"),
]

# Risk Profilleri: (min_rvol, chg_lo, chg_hi, rsi_lo, rsi_hi, min_tl_m, min_atr_pct)
PROFILES: Dict[str, Tuple[float, float, float, float, float, float, float]] = {
    "🛡️ Sakin ve Güvenli": (2.0, 1.5, 4.0, 50.0, 65.0, 100.0, 2.5),
    "⚖️ Dengeli (Varsayılan)": (1.5, 1.5, 6.0, 50.0, 70.0, 100.0, 2.5),
    "🔥 Hızlı ve Hareketli": (1.2, 1.0, 7.0, 50.0, 75.0, 50.0, 2.0),
}

# --- Swing sinyali: tarayıcı (canlı) ve backtest AYNI eşikleri strategy/signals.py üzerinden kullanır ---
SWING_RSI_RANGE = (50.0, 68.0)
SWING_MIN_RVOL = 1.1
SWING_CHG_RANGE = (-1.0, 6.5)           # Günlük değişim bandı (%)
WICK_MAX_RATIO = 0.45                    # Üst fitil / mum aralığı üst sınırı
RS_LOOKBACK_DAYS = 63                    # Endekse göre göreceli güç penceresi (iş günü)

# --- Piyasa rejimi filtresi (XU100 + piyasa genişliği) ---
REGIME_INDEX_MAX_DROP_PCT = -1.2         # Endeks günlük değişimi bunun ALTINDAYSA rejim kapalı
REGIME_INDEX_EMA_TOLERANCE = 0.99        # Endeks kapanışı EMA20 x bu değerin altındaysa rejim kapalı
REGIME_MIN_BREADTH = 0.40                # Evrenin en az %40'ı kendi EMA50'sinin üzerinde olmalı
REGIME_BREADTH_MIN_STOCKS = 20           # Bundan az hisseyle genişlik ölçülmez (nötr sayılır)

# --- İşlem planı: stop mesafesi üst sınırı (ATR katı). Aşılırsa stop DARALTILMAZ, plan reddedilir. ---
MAX_STOP_ATR_SWING = 1.8
MAX_STOP_ATR_INTRADAY = 0.9

# --- Çıkış kuralı: canlı uyarılar (strategy/exits.py) ve backtest AYNI sabitleri kullanır ---
# T1'de pozisyonun bu oranı satılır; stop girişe çekilir; kalan lot EMA20 altı kapanışta çıkılır;
# zaman stopu: T1 alınmadıysa EXIT_TIME_STOP_DAYS_NO_T1, alındıysa EXIT_TIME_STOP_DAYS_AFTER_T1 iş günü (girişten itibaren).
EXIT_T1_FRACTION = 0.33
EXIT_TIME_STOP_DAYS_NO_T1 = 5
EXIT_TIME_STOP_DAYS_AFTER_T1 = 15

# --- Backtest portföy simülasyonu varsayılanları ---
BACKTEST_MAX_POSITIONS = 5               # Eş zamanlı en fazla pozisyon
BACKTEST_RISK_PCT = 1.0                  # İşlem başına risk (özkaynağın %'si)
BACKTEST_RANDOM_SIMS = 100               # "Rastgele giriş" kıyas simülasyon sayısı
BACKTEST_BOOTSTRAP_N = 2000              # Bootstrap yeniden örnekleme sayısı

# --- Kurumsal olay (düzeltilmemiş bölünme/bedelsiz) tespiti ---
BIST_DAILY_BAND = 0.10                   # Pay Piyasası günlük fiyat marjı (±%10)
SPLIT_ANOMALY_THRESHOLD = 0.105          # Tek günlük düşüş bunu aşarsa fiyat marjı DIŞI -> olası düzeltme farkı
IPO_EXEMPT_BARS = 5                      # Seri başındaki (halka arz ilk) işlem günleri kontrol dışı

# DOĞRULANMADI: İş Yatırım dahili uç noktaları ve alan eşlemeleri
ISYATIRIM_DAILY_URL = "https://www.isyatirim.com.tr/_layouts/15/Isyatirim.Website/Common/Data.aspx/HisseTekil"
ISYATIRIM_FUND_URL = "https://www.isyatirim.com.tr/_layouts/15/Isyatirim.Website/Common/Data.aspx/HisseSenetleri"

ISYATIRIM_FIELD_MAP: Dict[str, List[str]] = {
    "code": ["HisseKodu", "Kod", "HISSE_KODU"],
    "sector": ["SektorAdi", "Sektor", "SEKTOR_ADI"],
    "trailingPE": ["FK", "FiyatKazanc"],
    "priceToBook": ["PDDD", "PiyasaDegeriDefterDegeri"],
    "returnOnEquity": ["OzsermayeKarliligi", "ROE"],
    "profitMargins": ["NetKarMarji"],
    "earningsGrowth": ["NetKarBuyume"],
    "debtToEquity": ["ToplamBorcOzsermaye", "BorcOzsermaye"],
}

# VBTS / Brüt Takas / Tedbirli hisse listesi KULLANICI YÖNETİMLİDİR (SQLite: banned_tickers).
# Uygulama bu listeyi internetten çekmez. Son güncelleme bu kadar günden eskiyse arayüz uyarı verir.
BANNED_LIST_STALE_DAYS = 3

# BIST Resmi Tatil ve Yarım Gün (Arife) Takvimi (2025-2027)
BIST_HOLIDAYS = {
    "2025-01-01", "2025-03-30", "2025-03-31", "2025-04-01", "2025-04-23",
    "2025-05-01", "2025-05-19", "2025-06-06", "2025-06-07", "2025-06-08",
    "2025-06-09", "2025-07-15", "2025-08-30", "2025-10-29",
    "2026-01-01", "2026-03-20", "2026-03-21", "2026-03-22", "2026-04-23",
    "2026-05-01", "2026-05-19", "2026-05-27", "2026-05-28", "2026-05-29",
    "2026-05-30", "2026-07-15", "2026-08-30", "2026-10-29",
    "2027-01-01", "2027-03-09", "2027-03-10", "2027-03-11", "2027-04-23",
    "2027-05-01", "2027-05-16", "2027-05-17", "2027-05-18", "2027-05-19",
    "2027-07-15", "2027-08-30", "2027-10-29",
}

BIST_HALF_DAYS = {
    "2025-03-29", "2025-06-05", "2025-10-28",
    "2026-03-19", "2026-05-26", "2026-10-28",
    "2027-03-08", "2027-05-15", "2027-10-28",
}

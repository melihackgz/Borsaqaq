from __future__ import annotations
from typing import List, Optional, Tuple


def _ok_num(x) -> bool:
    return x is not None and isinstance(x, (int, float)) and x == x


_TR_ASCII = str.maketrans({"ı": "i", "İ": "i", "I": "i", "ş": "s", "Ş": "s", "ğ": "g", "Ğ": "g",
                           "ü": "u", "Ü": "u", "ö": "o", "Ö": "o", "ç": "c", "Ç": "c"})


def _norm_text(text: Optional[str]) -> str:
    """Türkçe karakterleri ASCII'ye indirip küçük harfe çevirir (Yahoo İngilizce, İş Yatırım Türkçe döner)."""
    return str(text or "").translate(_TR_ASCII).lower()


def normalize_debt_to_equity(raw_dte: Optional[float], source: Optional[str]) -> Optional[float]:
    """Borç/Özkaynak değerini KAYNAĞA göre orana (x) çevirir; değer büyüklüğüne bakarak tahmin YAPMAZ.

    - Yahoo Finance: debtToEquity her zaman YÜZDE döner (140.0 = 1.40x; 8.0 = 0.08x).
    - İş Yatırım: oran (x) döner kabul edilir (1.40 = 1.40x). UYARI: uç nokta alan anlamı DOĞRULANMADI.
    - Kaynak bilinmiyorsa None döner (yanlış ölçekle puanlamaktansa bu kalemi puanlamaya katmaz).
    """
    if not _ok_num(raw_dte) or raw_dte < 0:
        return None
    src = _norm_text(source)
    if src.startswith("yahoo"):
        return float(raw_dte) / 100.0
    if src.startswith("is yatirim"):
        return float(raw_dte)
    return None


# Sınıflandırma anahtar kelimeleri (ASCII-normalize metin üzerinde aranır).
_GYO_KEYS = ("gyo", "gayrimenkul", "reit", "real estate")
_HOLDING_KEYS = ("conglomerate", "holding", "yatirim ortak")
_FINANS_KEYS = (
    "bank", "insurance", "sigorta", "financ", "finans", "faktoring", "factoring",
    "finansal kiralama", "araci", "capital markets", "asset management", "credit services", "brokerage",
)


def classify_bist_sector(sector_text: Optional[str], industry_text: Optional[str] = None) -> str:
    """Sektör (sector) VE alt sektör (industry) birlikte değerlendirilir; önce daha spesifik olan industry bakılır.

    Yahoo bankaya sector="Financial Services", industry="Banks - Regional" der; yalnızca sector'e bakmak
    bankayı SANAYI'ye düşürüyordu. Sıra: GYO -> HOLDING -> FINANS -> SANAYI. (Örn. "Financial Conglomerates"
    finans değil HOLDING sayılır.)
    """
    ind = _norm_text(industry_text)
    sec = _norm_text(sector_text)
    for text in (ind, sec):
        if not text:
            continue
        if any(k in text for k in _GYO_KEYS):
            return "GYO"
        if any(k in text for k in _HOLDING_KEYS):
            return "HOLDING"
        if any(k in text for k in _FINANS_KEYS):
            return "FINANS"
    return "SANAYI"


def compute_fundamental_score(info: dict) -> Tuple[Optional[int], int, List[tuple], str]:
    """
    Sektöre özel ve TMS 29 enflasyon muhasebesi / yüksek nominal faiz ortamına
    kalibre edilmiş bilanço puanlaması.
    """
    sec_type = classify_bist_sector(info.get("sector"), info.get("industry"))

    pe = info.get("trailingPE")
    pb = info.get("priceToBook")
    roe = info.get("returnOnEquity")
    pm = info.get("profitMargins")
    eg = info.get("earningsGrowth")
    # D/E kaynağı alan bazlı tutulur (_dte_source); yoksa kaydın genel kaynağına (_source) düşülür.
    dte = normalize_debt_to_equity(info.get("debtToEquity"), info.get("_dte_source") or info.get("_source"))

    if sec_type == "FINANS":
        items = [
            ("Fiyat / Kazanç (Banka Eşiği <= 10)", pe, 25, lambda v: 0 < v <= 10, lambda v: f"{v:.1f}", "10 ve altı"),
            ("Piyasa / Defter Değeri (<= 1.8)", pb, 30, lambda v: 0 < v <= 1.8, lambda v: f"{v:.2f}", "1.8 ve altı"),
            ("Özkaynak Kârlılığı (Enflasyon Uyumlu >= %25)", roe, 30, lambda v: v >= 0.25, lambda v: f"%{v*100:.0f}", "%25 ve üzeri"),
            ("Kâr Büyümesi (Pozitif)", eg, 15, lambda v: v > 0, lambda v: f"%{v*100:.0f}", "Pozitif"),
        ]
    elif sec_type in ("GYO", "HOLDING"):
        items = [
            ("Piyasa / Defter Değeri (İskonto <= 1.3)", pb, 35, lambda v: 0 < v <= 1.3, lambda v: f"{v:.2f}", "1.3 ve altı"),
            ("Fiyat / Kazanç (<= 15)", pe, 20, lambda v: 0 < v <= 15, lambda v: f"{v:.1f}", "15 ve altı"),
            ("Özkaynak Kârlılığı (>= %18)", roe, 25, lambda v: v >= 0.18, lambda v: f"%{v*100:.0f}", "%18 ve üzeri"),
            ("Net Borç / Özkaynak (<= 1.2x)", dte, 20, lambda v: v <= 1.2, lambda v: f"{v:.2f}x", "1.2x ve altı"),
        ]
    else:
        items = [
            ("Fiyat / Kazanç (<= 18)", pe, 20, lambda v: 0 < v <= 18, lambda v: f"{v:.1f}", "18 ve altı"),
            ("Piyasa / Defter Değeri (<= 3.5)", pb, 15, lambda v: 0 < v <= 3.5, lambda v: f"{v:.2f}", "3.5 ve altı"),
            ("Özkaynak Kârlılığı (Nominal >= %22)", roe, 25, lambda v: v >= 0.22, lambda v: f"%{v*100:.0f}", "%22 ve üzeri"),
            ("Net Kâr Marjı (>= %8)", pm, 15, lambda v: v >= 0.08, lambda v: f"%{v*100:.0f}", "%8 ve üzeri"),
            ("Kâr Büyümesi (Pozitif)", eg, 10, lambda v: v > 0, lambda v: f"%{v*100:.0f}", "Pozitif"),
            ("Borç / Özkaynak Oranı (<= 1.5x)", dte, 15, lambda v: v <= 1.5, lambda v: f"{v:.2f}x", "1.5x ve altı"),
        ]

    pts = mx = 0
    rows = []
    for name, v, w, test, fmt, rule in items:
        if _ok_num(v):
            mx += w
            good = bool(test(v))
            pts += w if good else 0
            rows.append((name, fmt(v), rule, good))

    score = round(pts / mx * 100) if mx >= 40 else None
    return score, mx, rows, sec_type

import pandas as pd
import pytest
import requests

import data.bist_rules as bist_rules
from config import TZ
from data.bist_rules import (
    banned_list_warning, bist_market_status, load_banned_tickers, parse_ticker_text, should_warn_intraday_close
)
from storage.repository import get_banned_tickers, init_db, set_banned_tickers, touch_banned_list


def ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz=TZ)


# --- Madde 5: 17:30 uyarısı ---
@pytest.mark.parametrize("when,expected", [
    ("2026-11-30 17:29", False),   # Pazartesi, eşikten önce
    ("2026-11-30 17:30", True),
    ("2026-11-30 17:45", True),
    ("2026-11-30 18:05", True),    # ESKİ KOD: dakika(5) < 30 olduğu için yanlışlıkla False
    ("2026-11-30 18:10", True),    # son seans dakikası
    ("2026-11-30 18:11", False),   # seans bitti
    ("2026-11-30 19:45", False),   # ESKİ KOD: saat>=17 ve dakika>=30 -> yanlışlıkla True
    ("2026-11-30 20:30", False),   # ESKİ KOD: yanlışlıkla True
    ("2026-11-30 10:45", False),
    ("2026-11-28 17:45", False),   # Cumartesi
    ("2026-11-29 17:45", False),   # Pazar
    ("2026-10-29 17:45", False),   # Cumhuriyet Bayramı (tatil)
    ("2026-10-28 12:10", False),   # Arife yarım gün: eşik 12:15
    ("2026-10-28 12:15", True),
    ("2026-10-28 12:40", True),
    ("2026-10-28 12:41", False),
    ("2026-10-28 17:45", False),   # Arife günü 17:45 seans dışı
])
def test_should_warn_intraday_close(when, expected):
    assert should_warn_intraday_close(ts(when)) is expected


def test_market_status_behavior_unchanged_after_constants_refactor():
    assert bist_market_status(ts("2026-11-30 11:00"))[0] == "open"
    assert bist_market_status(ts("2026-11-30 09:50"))[0] == "early"
    assert bist_market_status(ts("2026-11-30 17:30"))[0] == "late"
    assert bist_market_status(ts("2026-11-30 18:05"))[0] == "late"
    assert bist_market_status(ts("2026-11-30 18:11"))[0] == "closed"
    assert bist_market_status(ts("2026-10-28 12:20"))[0] == "late"
    assert bist_market_status(ts("2026-11-28 12:00"))[0] == "closed"


# --- Madde 4: kullanıcı yönetimli liste ---
def test_parse_ticker_text():
    valid, invalid = parse_ticker_text("akbnk, GARAN.IS\n thyao;  x!y a1cap")
    assert valid == ["A1CAP", "AKBNK", "GARAN", "THYAO"]
    assert invalid == ["X!Y"]
    assert parse_ticker_text("") == ([], [])


def test_banned_list_never_set_warns_and_is_empty(tmp_path):
    db = tmp_path / "t.db"
    init_db(db)
    info = load_banned_tickers(db)
    assert info.tickers == set() and info.updated_at is None
    assert "HİÇ GİRİLMEDİ" in info.warning


def test_banned_list_roundtrip_and_replace(tmp_path):
    db = tmp_path / "t.db"
    init_db(db)
    assert set_banned_tickers(["akbnk", " GARAN ", "AKBNK", ""], db) == 2
    tickers, updated = get_banned_tickers(db)
    assert tickers == {"AKBNK", "GARAN"} and updated
    set_banned_tickers(["THYAO"], db)                       # tam değiştirme
    assert get_banned_tickers(db)[0] == {"THYAO"}
    set_banned_tickers([], db)                              # boş liste = "tedbirli yok" onayı, uyarı vermez
    tickers, updated = get_banned_tickers(db)
    assert tickers == set() and updated is not None
    assert load_banned_tickers(db).warning is None


def test_banned_list_staleness():
    now = ts("2026-11-30 12:00")
    assert banned_list_warning("2026-11-30T09:00:00+03:00", now) is None            # taze
    assert banned_list_warning("2026-11-27T12:00:00+03:00", now) is None            # tam 3 gün: sınırda uyarı yok
    stale = banned_list_warning("2026-11-20T12:00:00+03:00", now)                   # 10 gün
    assert stale and "10 gün önce" in stale
    assert banned_list_warning("2026-11-27T11:00:00+03:00", now) is not None        # 3 günü aştı
    assert banned_list_warning("2026-11-20T12:00:00", now) is not None              # tz'siz değer de okunur
    assert "okunamadı" in banned_list_warning("bozuk-tarih", now)


def test_touch_refreshes_timestamp_without_changing_list(tmp_path):
    db = tmp_path / "t.db"
    init_db(db)
    set_banned_tickers(["AKBNK"], db)
    import sqlite3
    with sqlite3.connect(db) as c:   # zamanı eskiye çek
        c.execute("UPDATE banned_meta SET value='2026-01-01T00:00:00+03:00' WHERE key='updated_at'")
    assert load_banned_tickers(db).warning is not None
    touch_banned_list(db)
    info = load_banned_tickers(db)
    assert info.tickers == {"AKBNK"} and info.warning is None


def test_no_network_call_when_loading_banned_list(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("Yasaklı liste yüklenirken ağ çağrısı yapılmamalı")
    monkeypatch.setattr(requests, "get", boom)
    monkeypatch.setattr(requests.Session, "request", boom)
    db = tmp_path / "t.db"
    init_db(db)
    set_banned_tickers(["AKBNK"], db)
    assert load_banned_tickers(db).tickers == {"AKBNK"}
    assert not hasattr(bist_rules, "requests")
    assert not hasattr(bist_rules, "fetch_banned_tickers_with_fallback")

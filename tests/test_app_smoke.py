"""Streamlit AppTest ile app.py uçtan uca duman testi (ağ yok; veri kaynakları ve DB geçici/sahte)."""
import inspect
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import data.bist_rules as bist_rules
import data.sources as sources
import storage.repository as repo
import streamlit_autorefresh
from config import MODE_INTRADAY, MODE_SWING, TZ
from storage.repository import add_trade, get_trades, init_db, set_banned_tickers

APP = str(__import__("pathlib").Path(__file__).resolve().parent.parent / "app.py")


def make_daily(end_price: float, n: int = 160) -> pd.DataFrame:
    end = pd.Timestamp.now(TZ).normalize() - pd.Timedelta(days=1)
    idx = pd.bdate_range(end=end, periods=n, tz=TZ)
    close = np.linspace(end_price * 0.55, end_price, n)
    return pd.DataFrame({"Open": close * 0.995, "High": close * 1.03, "Low": close * 0.97, "Close": close,
                         "Volume": np.full(n, 3_000_000.0)}, index=idx)


GOOD_FUND = {"sector": "Industrials", "industry": "Steel", "_source": "Yahoo Finance", "trailingPE": 9, "priceToBook": 1.5,
             "returnOnEquity": 0.35, "profitMargins": 0.12, "earningsGrowth": 0.3, "debtToEquity": 80.0}


def _redirect_db(monkeypatch, path):
    """db_path varsayılanı fonksiyon tanımında bağlandığı için varsayılanları geçici DB'ye çevirir."""
    for mod in (repo, bist_rules):
        for fn in vars(mod).values():
            if not (inspect.isfunction(fn) and fn.__module__ == mod.__name__):
                continue
            prm = inspect.signature(fn).parameters.get("db_path")
            if prm is not None and prm.default is not inspect.Parameter.empty:     # varsayılanı olan db_path
                params = list(inspect.signature(fn).parameters)
                defaults = list(fn.__defaults__ or ())
                di = params.index("db_path") - (fn.__code__.co_argcount - len(defaults))
                defaults[di] = path
                monkeypatch.setattr(fn, "__defaults__", tuple(defaults))


@pytest.fixture()
def app_env(tmp_path, monkeypatch):
    db = tmp_path / "journal.db"
    init_db(db)
    _redirect_db(monkeypatch, db)
    daily = {"AAA": make_daily(95.0), "XU100": make_daily(10_000.0)}
    health = sources.SourceHealth("Sahte", True, 1)
    monkeypatch.setattr(sources, "get_daily_with_health", lambda t: (daily, [health]))
    monkeypatch.setattr(sources, "get_fundamentals_with_health", lambda t: ({x: GOOD_FUND for x in t}, health))
    monkeypatch.setattr(sources, "get_intraday_with_health", lambda t: ({}, health))          # 15 dk veri YOK
    monkeypatch.setattr(sources, "get_tv_realtime_snapshot", lambda t: ({}, "10:00", None))
    monkeypatch.setattr(streamlit_autorefresh, "st_autorefresh", lambda *a, **k: None)
    set_banned_tickers([], db)
    return db


def run_app(**kw) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=90)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def pick(at, label):
    return next(s for s in at.selectbox if s.label == label)


def analyze_single(at, ticker="AAA"):
    next(t for t in at.text_input if t.label.startswith("BIST Sembolü")).input(ticker)
    next(b for b in at.button if b.label == "Analiz Et").click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


# --- Madde 7: gün içi modda 15 dk veri yoksa açık uyarı + doğru mod etiketi ---
def test_intraday_without_15m_data_warns_and_labels_swing(app_env):
    at = run_app()
    pick(at, "Analiz Ufku").set_value(MODE_INTRADAY)
    at.run()
    analyze_single(at)

    warns = " ".join(w.value for w in at.warning)
    assert "15 dakikalık veri alınamadı" in warns and "GÜNLÜK (Swing)" in warns

    # Kart swing olarak etiketlenmiş olmalı -> günlüğe eklenen işlemin modu swing olur (gün içi DEĞİL)
    log_btn = next(b for b in at.button if b.label == "📝 Günlüğe Ekle" and f"single_{MODE_SWING}" in b.key)
    assert not log_btn.disabled
    log_btn.click()
    at.run()
    trades = get_trades(app_env)
    assert len(trades) == 1 and trades.iloc[0]["mode"] == MODE_SWING
    assert int(trades.iloc[0]["remaining_lot"]) == int(trades.iloc[0]["lot"])


def test_swing_mode_no_fallback_warning(app_env):
    at = run_app()
    analyze_single(at)
    assert not any("15 dakikalık" in w.value for w in at.warning)


def test_intraday_list_mode_reports_tickers_without_15m_data(app_env):
    at = run_app()
    pick(at, "Analiz Ufku").set_value(MODE_INTRADAY)
    at.run()
    assert not at.exception
    assert any("15 dakikalık veri alınamadı" in w.value and "swing'e düşürülmedi" in w.value for w in at.warning)


# --- Madde 4: liste uyarısı ve kayıt ---
def test_banned_list_warning_shown_when_never_set(tmp_path, monkeypatch, app_env):
    import sqlite3
    with sqlite3.connect(app_env) as c:
        c.execute("DELETE FROM banned_meta")                       # hiç güncellenmemiş durum
    at = run_app()
    assert any("HİÇ GİRİLMEDİ" in w.value for w in at.warning)


def test_banned_list_save_from_ui(app_env):
    at = run_app()
    next(t for t in at.text_area if t.label.startswith("Taramadan hariç")).input("akbnk, garan")
    next(b for b in at.button if b.label == "💾 Listeyi Kaydet").click()
    at.run()
    assert not at.exception
    assert repo.get_banned_tickers(app_env)[0] == {"AKBNK", "GARAN"}


# --- Madde 6: arayüzden kısmi satış ---
def test_partial_sale_from_ui_keeps_position_open(app_env):
    tid = add_trade("m", "AAA", 50.0, 47.0, 55.0, 60.0, 100, db_path=app_env)
    at = run_app()
    next(n for n in at.number_input if n.label == "Satılan Lot").set_value(40)
    next(n for n in at.number_input if n.label == "Satış Fiyatı (TL)").set_value(55.0)
    next(b for b in at.button if b.label == "💰 Satışı Kaydet").click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    r = get_trades(app_env).iloc[0]
    assert r["status"] == "AÇIK" and int(r["remaining_lot"]) == 60 and r["pnl"] > 0
    # Sekme 2 canlı tablo kalan lotu gösteriyor
    live = next(df for df in at.dataframe if "Kalan Lot" in df.value.columns)
    assert int(live.value.iloc[0]["Kalan Lot"]) == 60


# --- Madde 8: tarama kayıtları sekmesi ---
def test_scan_snapshots_tab_empty_and_filled(app_env):
    at = run_app()
    assert any("Henüz arka plan taraması kaydı yok" in i.value for i in at.info)
    repo.add_scan_snapshots([{"scanned_at": "2026-11-30T09:00:00+03:00", "mode": "Arka Plan Tarama (Swing)", "ticker": "AAA",
                              "price": 95.0, "stop": 90.0, "target1": 104.0, "score": 81.7, "source": "ScheduledJob"}], app_env)
    at = run_app()
    snap = next(df for df in at.dataframe if "Skor" in df.value.columns)
    assert snap.value.iloc[0]["Hisse"] == "AAA" and snap.value.iloc[0]["Skor"] == pytest.approx(81.7)


# --- Madde 9/10: rejim filtresi canlı taramada ve IsWide arayüzde ---
def _log_button(at):
    return next(b for b in at.button if b.label == "📝 Günlüğe Ekle" and "single_" in b.key)


def _crashed_xu100():
    xu = make_daily(10_000.0)
    xu.iloc[-1, xu.columns.get_loc("Close")] = float(xu["Close"].iloc[-2]) * 0.95       # son tamamlanmış gün -%5
    return xu


def test_regime_ok_banner_is_shown(app_env):
    at = run_app()
    assert any("Piyasa rejimi UYGUN" in s.value for s in at.success)


def test_regime_off_disables_logging_and_filter_toggle_reenables_it(app_env, monkeypatch):
    health = sources.SourceHealth("Sahte", True, 1)
    daily = {"AAA": make_daily(95.0), "XU100": _crashed_xu100()}
    monkeypatch.setattr(sources, "get_daily_with_health", lambda t: (daily, [health]))

    at = run_app()
    assert any("Piyasa rejimi UYGUN DEĞİL" in w.value and "Rejim filtresi aktif" in w.value for w in at.warning)
    analyze_single(at)
    btn = _log_button(at)
    assert btn.disabled
    assert any("rejimi filtresi nedeniyle günlüğe ekleme kapalı" in c.value for c in at.caption)

    next(c for c in at.checkbox if c.label.startswith("Piyasa rejimi filtresi aktif")).set_value(False)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Rejim filtresi KAPALI" in w.value for w in at.warning)
    assert not _log_button(at).disabled


def test_wide_stop_is_flagged_in_card_and_blocks_logging(app_env, monkeypatch):
    health = sources.SourceHealth("Sahte", True, 1)
    aaa = make_daily(95.0)
    for col in ("Open", "High", "Low", "Close"):                      # son 2 gün +%12 sıçrama: destek girişten uzaklaşır
        aaa.iloc[-2:, aaa.columns.get_loc(col)] *= 1.12
    monkeypatch.setattr(sources, "get_daily_with_health", lambda t: ({"AAA": aaa, "XU100": make_daily(10_000.0)}, [health]))

    at = run_app()
    analyze_single(at)
    assert any("GENİŞ STOP" in m.value and "Geniş Stop (IsWide)" in m.value for m in at.markdown)
    assert any("İşlem Planı Reddedildi" in e.value for e in at.error)
    assert _log_button(at).disabled

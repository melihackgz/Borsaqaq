import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace

import jobs.scheduled_scan as job
from config import TZ
from indicators.technical import atr
from storage.repository import get_scan_run_times, get_scan_snapshots, init_db, set_banned_tickers
from strategy.analyzer import analyze_stock_swing
from strategy.fundamental import compute_fundamental_score


def make_daily(seed: int, end_price: float, n: int = 140) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    end = pd.Timestamp.now(TZ).normalize() - pd.Timedelta(days=1)
    idx = pd.bdate_range(end=end, periods=n, tz=TZ)
    close = np.linspace(end_price * 0.55, end_price, n) * (1 + rng.normal(0, 0.004, n))
    return pd.DataFrame({
        "Open": close * 0.995, "High": close * 1.03, "Low": close * 0.97, "Close": close,
        "Volume": np.full(n, 3_000_000.0),
    }, index=idx)


GOOD_FUND = {"sector": "Industrials", "industry": "Steel", "_source": "Yahoo Finance", "trailingPE": 9, "priceToBook": 1.5,
             "returnOnEquity": 0.35, "profitMargins": 0.12, "earningsGrowth": 0.3, "debtToEquity": 80.0}


@pytest.fixture()
def patched(monkeypatch):
    daily = {"AAA": make_daily(1, 95.0), "BBB": make_daily(2, 70.0), "BANNED": make_daily(3, 80.0)}
    fund = {"AAA": GOOD_FUND, "BBB": {}, "BANNED": GOOD_FUND}
    monkeypatch.setattr(job, "load_universe", lambda: SimpleNamespace(tickers=list(daily)))
    monkeypatch.setattr(job, "get_daily_with_health", lambda tickers: (daily, []))
    monkeypatch.setattr(job, "get_fundamentals_with_health", lambda tickers: ({t: fund.get(t, {}) for t in tickers}, None))
    return daily, fund


def test_scan_stores_real_scores_not_constant_70(tmp_path, patched):
    daily, fund = patched
    db = tmp_path / "j.db"
    init_db(db)
    set_banned_tickers(["BANNED"], db)

    n = job.run_background_scan(db_path=db)
    assert n == 2

    snap = get_scan_snapshots(db_path=db).set_index("ticker")
    assert set(snap.index) == {"AAA", "BBB"}                 # tedbirli hisse hariç tutuldu

    for t in ("AAA", "BBB"):
        temel = compute_fundamental_score(fund[t])[0]
        item = analyze_stock_swing(t, daily[t], job.SCAN_PARAMS, float(atr(daily[t]).iloc[-1]), temel_puan=temel)
        # Skor, stop ve hedef arayüzdeki gerçek analizle birebir aynı (ESKİ KOD: sabit 70.0, stop=kapanış-ATR, hedef=kapanış+2*ATR)
        assert snap.loc[t, "score"] == pytest.approx(round(item["Genel"], 1))
        assert snap.loc[t, "stop"] == pytest.approx(item["Stop"])
        assert snap.loc[t, "target1"] == pytest.approx(item["Hedef1"])
        assert snap.loc[t, "price"] == pytest.approx(item["Fiyat"])

    assert snap.loc["AAA", "source"] == "ScheduledJob"
    assert snap.loc["BBB", "source"] == "ScheduledJob • bilanço yok"   # bilançesiz skor işaretlenir
    assert snap.loc["AAA", "score"] != snap.loc["BBB", "score"]        # skor ayırt edici (bilanço katkısı farklı)


def test_scan_snapshots_listing_helpers(tmp_path, patched):
    db = tmp_path / "j.db"
    assert get_scan_snapshots(db_path=(init_db(db) or db)).empty
    assert get_scan_run_times(db_path=db) == []
    job.run_background_scan(db_path=db)
    job.run_background_scan(db_path=db)
    times = get_scan_run_times(db_path=db)
    assert 1 <= len(times) <= 2                                  # aynı saniyede çalışırsa tek zaman damgası olabilir
    assert len(get_scan_snapshots(times[0], db_path=db)) >= 2


def test_scan_writes_nothing_when_no_candidates(tmp_path, monkeypatch):
    db = tmp_path / "j.db"
    flat = make_daily(5, 50.0)
    flat["Volume"] = 1_000.0                                     # likidite filtresini geçemez
    monkeypatch.setattr(job, "load_universe", lambda: SimpleNamespace(tickers=["ZZZ"]))
    monkeypatch.setattr(job, "get_daily_with_health", lambda tickers: ({"ZZZ": flat}, []))
    assert job.run_background_scan(db_path=db) == 0
    assert get_scan_snapshots(db_path=db).empty


def test_scan_marks_snapshots_when_regime_is_off(tmp_path, patched, monkeypatch):
    daily, fund = patched
    xu = make_daily(7, 10_000.0)
    xu.iloc[-1, xu.columns.get_loc("Close")] = float(xu["Close"].iloc[-2]) * 0.95          # son gün -%5 -> rejim kapalı
    monkeypatch.setattr(job, "get_daily_with_health", lambda tickers: ({**daily, "XU100": xu}, []))
    assert "XU100" in job.get_daily_with_health(("AAA",))[0]
    db = tmp_path / "j.db"
    init_db(db)
    set_banned_tickers(["BANNED"], db)

    assert job.run_background_scan(db_path=db) == 2
    snap = get_scan_snapshots(db_path=db).set_index("ticker")
    assert set(snap.index) == {"AAA", "BBB"}                    # XU100 taranan hisse olarak kaydedilmez
    assert snap.loc["AAA", "source"] == "ScheduledJob • rejim uygun değil"
    assert snap.loc["BBB", "source"] == "ScheduledJob • bilanço yok • rejim uygun değil"


def test_scan_requests_xu100_for_regime_and_relative_strength(tmp_path, patched, monkeypatch):
    daily, _ = patched
    seen = {}
    monkeypatch.setattr(job, "get_daily_with_health", lambda tickers: seen.setdefault("t", tickers) and (daily, []))
    job.run_background_scan(db_path=tmp_path / "j.db")
    assert "XU100" in seen["t"]

"""Madde 11: düşüş eşiği BIST ±%10 bandının hemen dışı (%10.5); halka arz ilk günleri hariç."""
import numpy as np
import pandas as pd
import pytest

from data.corporate_actions import detect_unadjusted_split_anomaly


def series(returns_at: dict, n: int = 80, base: float = 50.0) -> pd.DataFrame:
    """n günlük sakin seri; returns_at={konum: günlük getiri} ile belirli günlere şok koyar."""
    idx = pd.bdate_range(end="2026-11-27", periods=n, tz="Europe/Istanbul")
    rets = np.full(n, 0.0005)
    rets[0] = 0.0
    for pos, r in returns_at.items():
        rets[pos] = r
    close = base * np.cumprod(1 + rets)
    return pd.DataFrame({"Open": close, "High": close * 1.002, "Low": close * 0.998, "Close": close, "Volume": 1e6}, index=idx)


@pytest.mark.parametrize("drop", [-0.05, -0.09, -0.10, -0.104])
def test_drops_within_or_at_band_are_not_flagged(drop):
    # -%10 = taban; -%10.4 yuvarlama payı içinde. İkisi de piyasa hareketiyle açıklanabilir.
    warn, msg = detect_unadjusted_split_anomaly(series({-5: drop}))
    assert warn is False and msg == ""


@pytest.mark.parametrize("drop", [-0.106, -0.12, -0.20, -0.35, -0.50])
def test_drops_beyond_band_are_flagged_with_date_and_pct(drop):
    df = series({-5: drop})
    warn, msg = detect_unadjusted_split_anomaly(df)
    assert warn is True
    assert df.index[-5].strftime("%d.%m.%Y") in msg and f"{drop * 100:.1f}" in msg and "±%10" in msg


def test_old_threshold_would_have_missed_these():
    # Eski kod yalnızca < -%35'i yakalıyordu: %50 bedelsiz (-%33) ve -%20 kaçıyordu.
    assert detect_unadjusted_split_anomaly(series({-5: -0.33}))[0] is True
    assert detect_unadjusted_split_anomaly(series({-5: -0.20}))[0] is True


def test_only_last_30_bars_are_examined():
    assert detect_unadjusted_split_anomaly(series({-40: -0.5}))[0] is False
    assert detect_unadjusted_split_anomaly(series({-25: -0.5}))[0] is True


def test_upward_gaps_are_not_flagged():
    assert detect_unadjusted_split_anomaly(series({-5: 0.30}))[0] is False


def test_too_short_series_returns_false():
    assert detect_unadjusted_split_anomaly(series({}, n=14)) == (False, "")
    assert detect_unadjusted_split_anomaly(None) == (False, "")


def test_ipo_first_days_are_exempt_only_at_series_start():
    # Yeni listelenmiş (25 mumluk) seri: 3. günde -%15 halka arz ilk günleri sayılır -> bayrak yok
    ipo = series({3: -0.15}, n=25)
    assert detect_unadjusted_split_anomaly(ipo)[0] is False
    # Aynı şok 10. günde (muafiyet penceresi dışı) bayrak üretir
    assert detect_unadjusted_split_anomaly(series({10: -0.15}, n=25))[0] is True
    # Muafiyet kapatılırsa (ipo_exempt_bars=0) ilk durum da bayraklanır
    assert detect_unadjusted_split_anomaly(ipo, ipo_exempt_bars=0)[0] is True


def test_long_history_start_does_not_hide_recent_anomaly():
    # Uzun seride seri başı muafiyeti son 30 mumdaki gerçek anomaliyi saklamamalı
    df = series({-3: -0.4}, n=400)
    assert detect_unadjusted_split_anomaly(df)[0] is True

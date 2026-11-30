"""Cron / GitHub Actions ile arka planda çalıştırılıp sonuçları SQLite'a yazan zamanlayıcı görevi.

Kayıtlı `score`, arayüzdeki swing analizinin "Genel" skorunun AYNISIDIR (analyze_stock_swing); stop/hedef de
aynı plan motorundan (compute_smart_plan) gelir. Bilanço verisi alınamayan hisselerde skor yalnızca teknik+para
akışından hesaplanır ve `source` alanında "bilanço yok" diye işaretlenir.
"""
from __future__ import annotations
from pathlib import Path
from typing import Dict, List

import pandas as pd

from config import DEFAULT_BSMV_RATE, DEFAULT_COMMISSION_RATE, DEFAULT_SLIPPAGE_RATE, PROFILES, TZ
from data.bist_rules import load_banned_tickers
from data.sources import get_daily_with_health, get_fundamentals_with_health
from data.universe import load_universe
from logger import get_logger
from storage.repository import DB_PATH, add_scan_snapshots, init_db
from strategy.analyzer import analyze_stock_swing, build_daily_summary_table
from strategy.fundamental import compute_fundamental_score
from strategy.signals import evaluate_live_regime, index_close_series

log = get_logger("scheduled_scan")

SCAN_MODE_LABEL = "Arka Plan Tarama (Swing)"
SCAN_PROFILE = "⚖️ Dengeli (Varsayılan)"
TOP_N = 30
# Skor, pozisyon büyüklüğünden bağımsızdır; plan/pozisyon hesabı için uygulamanın varsayılanları kullanılır.
SCAN_PARAMS = {
    "capital": 50_000, "risk_pct": 1.0,
    "comm": DEFAULT_COMMISSION_RATE, "bsmv": DEFAULT_BSMV_RATE, "slip": DEFAULT_SLIPPAGE_RATE,
}


def _source_label(temel, item: dict, regime_ok) -> str:
    """Kaynak alanı: bilanço/rejim/geniş stop durumlarını işaretler (sinyal listelerini filtrelerken kullanılır)."""
    label = "ScheduledJob" if temel is not None else "ScheduledJob • bilanço yok"
    if regime_ok is False:
        label += " • rejim uygun değil"
    if item.get("IsWide"):
        label += " • stop çok geniş (plan reddedildi)"
    return label


def run_background_scan(db_path: Path = DB_PATH, top_n: int = TOP_N) -> int:
    init_db(db_path)
    uni = load_universe()
    banned_info = load_banned_tickers(db_path)
    if banned_info.warning:
        log.warning("Tedbirli hisse listesi uyarısı: %s", banned_info.warning)

    daily_all, _ = get_daily_with_health(tuple(sorted(set(uni.tickers + ["XU100"]))))
    xu100_df = daily_all.get("XU100")
    daily = {k: v for k, v in daily_all.items() if k != "XU100"}
    index_close = index_close_series(xu100_df)
    # Canlı tarayıcıyla aynı rejim filtresi: kayıt yine yazılır ama kaynak alanında işaretlenir.
    regime = evaluate_live_regime(xu100_df, daily)
    log.info("Piyasa rejimi: %s", regime.message)
    _, _, _, _, _, min_tl, min_atr = PROFILES[SCAN_PROFILE]
    dtab = build_daily_summary_table(daily, min_tl, min_atr, banned_info.tickers)
    if dtab.empty:
        log.warning("Arka plan taraması: günlük veri tablosu boş, kayıt yazılmadı.")
        return 0
    passed = dtab[dtab["Geçti"]].sort_values("İşlem (M TL)", ascending=False).head(top_n)
    if passed.empty:
        log.info("Arka plan taraması: ön elemeyi geçen hisse yok.")
        return 0

    fund_map, _ = get_fundamentals_with_health(tuple(passed["Hisse"]))
    now_iso = pd.Timestamp.now(TZ).isoformat(timespec="seconds")
    rows: List[Dict] = []
    for _, r in passed.iterrows():
        t = r["Hisse"]
        temel = compute_fundamental_score(fund_map.get(t, {}))[0]
        item = analyze_stock_swing(t, daily[t], SCAN_PARAMS, float(r["DailyATR"]), temel_puan=temel, index_close=index_close)
        if item is None:
            continue
        rows.append({
            "scanned_at": now_iso,
            "mode": SCAN_MODE_LABEL,
            "ticker": t,
            "price": float(item["Fiyat"]),
            "stop": float(item["Stop"]),
            "target1": float(item["Hedef1"]),
            "score": round(float(item["Genel"]), 1),
            "source": _source_label(temel, item, regime.ok),
        })

    if rows:
        add_scan_snapshots(rows, db_path)
    log.info("Arka plan taraması tamamlandı: %d aday kaydedildi.", len(rows))
    return len(rows)


if __name__ == "__main__":
    run_background_scan()

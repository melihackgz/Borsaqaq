from __future__ import annotations
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_autorefresh import st_autorefresh

from backtest.engine import BacktestConfig, run_backtest
from config import (
    BIST_HOLIDAYS, EXIT_T1_FRACTION, EXIT_TIME_STOP_DAYS_AFTER_T1, EXIT_TIME_STOP_DAYS_NO_T1,
    DEFAULT_BSMV_RATE, DEFAULT_COMMISSION_RATE, DEFAULT_SLIPPAGE_RATE,
    MAX_HEAVY_ANALYSIS_CANDIDATES, MODE_INTRADAY, MODE_SWING, PROFILES, TZ
)
from data.bist_rules import (
    bist_market_status, load_banned_tickers, parse_ticker_text, should_warn_intraday_close
)
from data.sources import (
    get_daily_with_health, get_fundamentals_with_health,
    get_intraday_with_health, get_tv_realtime_snapshot
)
from data.universe import load_universe, refresh_universe_from_web
from exceptions import ValidationError
from indicators.technical import atr, ema
from risk.notifier import send_telegram_alert
from risk.portfolio import evaluate_portfolio_risk
from storage.repository import (
    add_sell_fill, delete_fill, delete_trade, export_df_to_excel_bytes, get_fills,
    get_scan_run_times, get_scan_snapshots, get_trades, init_db, set_banned_tickers,
    touch_banned_list, update_trade_entry
)
from strategy.analyzer import analyze_stock_intraday, analyze_stock_swing, build_daily_summary_table
from strategy.exits import live_exit_signal
from strategy.fundamental import compute_fundamental_score
from strategy.signals import evaluate_live_regime, index_close_series
from ui.components import render_legal_disclaimer, render_signal_card, render_source_health_panel

st.set_page_config(page_title="BIST Karar Destek Tarayıcı", page_icon="📈", layout="wide")
st.markdown("""<style>
#MainMenu,footer{visibility:hidden}
.block-container{max-width:1040px;padding-top:1.1rem}
.hdr{background:linear-gradient(135deg,#0f172a,#1e3a8a);color:#fff;padding:18px 22px;border-radius:16px;margin-bottom:12px}
.hdr h1{margin:0;font-size:1.5rem;color:#fff}
.hdr p{margin:6px 0 0;opacity:.85;font-size:.88rem}
.card{border:1px solid rgba(128,128,128,.25);border-radius:16px;padding:16px 18px;margin:12px 0 6px;background:rgba(128,128,128,.05)}
.card-live{border:2px solid #16a34a;border-radius:16px;padding:16px 18px;margin:12px 0 6px;background:rgba(22,163,74,.05)}
.top{display:flex;justify-content:space-between;align-items:center;gap:10px}
.tk{font-size:1.5rem;font-weight:800}
.sub{opacity:.78;font-size:.84rem;margin-top:2px}
.pill{padding:6px 14px;border-radius:999px;font-weight:700;font-size:.8rem;color:#fff;white-space:nowrap}
.live-badge{display:inline-block;padding:2px 8px;border-radius:6px;background:#16a34a;color:#fff;font-size:.7rem;font-weight:700;margin-left:8px}
.src-badge{display:inline-block;padding:2px 8px;border-radius:6px;background:#0284c7;color:#fff;font-size:.7rem;font-weight:700;margin-left:6px}
.summary-box{margin:10px 0;padding:8px 12px;border-radius:10px;background:rgba(37,99,235,.08);font-size:.85rem}
.grid{display:grid;grid-template-columns:repeat(2,1fr);gap:10px;margin-top:10px}
@media(min-width:650px){.grid{grid-template-columns:repeat(4,1fr)}}
.box{border-radius:12px;padding:10px 12px;background:rgba(128,128,128,.1)}
.box small{opacity:.75;display:block;font-size:.74rem;margin-bottom:2px}
.box b{font-size:1.05rem}
.wide-badge{display:inline-block;padding:2px 8px;border-radius:6px;background:#dc2626;color:#fff;font-size:.7rem;font-weight:700;margin-left:6px}
.wide-box{margin:10px 0;padding:8px 12px;border-radius:10px;background:rgba(220,38,38,.10);border:1px solid rgba(220,38,38,.35);font-size:.85rem}
</style>""", unsafe_allow_html=True)

init_db()

if "last_toast" in st.session_state:
    st.toast(st.session_state.pop("last_toast"), icon="📌")

st.markdown(
    '<div class="hdr"><h1>📈 BIST Nicel Karar Destek & Tarama Platformu</h1>'
    '<p>Eğitim ve Karar Destek Amaçlı Teknik, Bilanço ve Risk Yönetimi Analiz Motoru</p></div>',
    unsafe_allow_html=True,
)
render_legal_disclaimer()
st_autorefresh(interval=10 * 60 * 1000, key="auto_refresh_timer")

universe_res = load_universe()
if universe_res.warning:
    st.warning(f"⚠️ **Evren Uyarısı:** {universe_res.warning}")

live_prices = st.session_state.setdefault("live_prices", {})
live_times = st.session_state.setdefault("live_times", {})

banned_info = load_banned_tickers()
banned_set = banned_info.tickers

with st.container(border=True):
    st.markdown("#### ⚙️ 1. Adım: Strateji, Bütçe ve Maliyet Parametreleri")
    c1, c2, c3 = st.columns(3)
    with c1:
        capital = st.number_input("Toplam Portföy Bütçesi (TL)", min_value=5_000, max_value=100_000_000, value=50_000, step=5_000)
    with c2:
        mode = st.selectbox("Analiz Ufku", [MODE_INTRADAY, MODE_SWING], index=1)
    with c3:
        prof = st.selectbox("Filtre Profili", list(PROFILES), index=1)

    with st.expander("🛠️ Gelişmiş Ayarlar (Komisyon, BSMV, Kayma, Tedbirli Hisseler, Evren)"):
        a1, a2, a3, a4 = st.columns(4)
        with a1:
            risk_pct = st.slider("İşlem Başı Maks. Risk (%)", 0.25, 2.5, 1.0, 0.25)
        with a2:
            comm_bps = st.number_input("Komisyon (On Binde)", min_value=0.0, max_value=50.0, value=DEFAULT_COMMISSION_RATE * 10000, step=0.5)
        with a3:
            slip_bps = st.number_input("Tahmini Kayma (On Binde)", min_value=0.0, max_value=100.0, value=DEFAULT_SLIPPAGE_RATE * 10000, step=1.0)
        with a4:
            tf = st.selectbox("Bilanço Eşiği (Swing)", ["Kapalı", "Orta (50+)", "Sıkı (65+)"], index=1)

        use_regime = st.checkbox(
            "Piyasa rejimi filtresi aktif (XU100 + piyasa genişliği)", value=True,
            help="Aktifken rejim uygun değilse tarama sonuçları sinyal olarak listelenmez ve günlüğe ekleme kapanır. "
                 "Backtest ile aynı kuraldır: XU100 günlük değişimi > %-1.2, XU100 >= EMA20 x 0.99 ve hisselerin en az %40'ı EMA50 üzerinde.",
        )
        st.markdown("**🚫 VBTS / Brüt Takas / Tedbirli Hisse Listesi (kullanıcı yönetimli)**")
        st.caption(
            "Bu liste internetten otomatik ÇEKİLMEZ; Borsa İstanbul / KAP duyurularından siz güncellersiniz. "
            f"Son güncelleme: **{banned_info.updated_at or 'hiç girilmedi'}**"
        )
        with st.form("banned_form"):
            banned_text = st.text_area(
                "Taramadan hariç tutulacak hisseler (virgül, boşluk veya satırla ayırın)",
                value=", ".join(sorted(banned_info.tickers)),
            )
            bf1, bf2 = st.columns(2)
            banned_save = bf1.form_submit_button("💾 Listeyi Kaydet", use_container_width=True, type="primary")
            banned_confirm = bf2.form_submit_button("✔️ Liste hâlâ güncel (tarihi yenile)", use_container_width=True)
        if banned_save:
            b_valid, b_invalid = parse_ticker_text(banned_text)
            if b_invalid:
                st.error(f"❌ Geçersiz sembol(ler): {', '.join(b_invalid)}. Düzeltip tekrar kaydedin.")
            else:
                n_saved = set_banned_tickers(b_valid)
                st.session_state["last_toast"] = f"✅ Tedbirli hisse listesi kaydedildi ({n_saved} hisse)."
                st.rerun()
        if banned_confirm:
            touch_banned_list()
            st.session_state["last_toast"] = "✅ Liste güncel olarak onaylandı."
            st.rerun()

        u1, u2, u3 = st.columns(3)
        with u1:
            if st.button("🔄 Verileri & Önbelleği Yenile", use_container_width=True):
                st.cache_data.clear()
                st.rerun()
        with u2:
            if st.button("🌐 BIST Evrenini Güncelle (hisseler.txt)", use_container_width=True):
                ok_u, msg_u = refresh_universe_from_web()
                (st.success if ok_u else st.error)(msg_u)
        with u3:
            if st.button("🧹 Manuel Fiyatları Sıfırla", use_container_width=True):
                st.session_state["live_prices"] = {}
                st.session_state["live_times"] = {}
                st.rerun()

rv, c_lo, c_hi, r_lo, r_hi, min_tl, min_atr = PROFILES[prof]
params = {
    "capital": capital,
    "risk_pct": risk_pct,
    "rvol": rv,
    "chg_lo": c_lo,
    "chg_hi": c_hi,
    "rsi_lo": r_lo,
    "rsi_hi": r_hi,
    "comm": comm_bps / 10000.0,
    "bsmv": DEFAULT_BSMV_RATE,
    "slip": slip_bps / 10000.0,
}
min_temel = {"Kapalı": 0, "Orta (50+)": 50, "Sıkı (65+)": 65}[tf] if mode == MODE_SWING else 0
st.session_state["fee_params"] = (params["comm"], params["bsmv"])

state, m_msg = bist_market_status()
{"open": st.success, "early": st.warning, "late": st.warning, "closed": st.info}[state]("🕒 " + m_msg)
if banned_info.warning:
    st.warning("🚫 **Tedbirli Hisse Listesi:** " + banned_info.warning)

all_query_tickers = tuple(sorted(set(universe_res.tickers + ["XU100"])))
daily_all, health_list = get_daily_with_health(all_query_tickers)
xu100_df = daily_all.get("XU100", pd.DataFrame())
daily_stocks = {k: v for k, v in daily_all.items() if k != "XU100"}
index_close = index_close_series(xu100_df)
regime = evaluate_live_regime(xu100_df, daily_stocks)
regime_block = bool(use_regime and regime.ok is False)
if regime.ok is None:
    st.info("ℹ️ " + regime.message)
elif regime.ok:
    st.success(f"🟢 {regime.message} (Veri günü: {regime.as_of})")
elif use_regime:
    st.warning(f"🔴 {regime.message} (Veri günü: {regime.as_of}) Rejim filtresi aktif: yeni sinyal listelenmez, günlüğe ekleme kapalıdır.")
else:
    st.warning(f"🔴 {regime.message} (Veri günü: {regime.as_of}) Rejim filtresi KAPALI: yalnızca bilgi amaçlıdır.")
if index_close is None and not xu100_df.empty:
    st.caption("ℹ️ XU100 geçmişi 63 günden kısa: endekse göre göreceli güç koşulu uygulanamadı.")

dtab = build_daily_summary_table(daily_stocks, min_tl, min_atr, banned_set) if daily_stocks else pd.DataFrame()
passed_df = dtab[dtab["Geçti"]].sort_values("İşlem (M TL)", ascending=False) if not dtab.empty else pd.DataFrame()
all_passed_tickers = passed_df["Hisse"].tolist()
analyzed_tickers = all_passed_tickers[:MAX_HEAVY_ANALYSIS_CANDIDATES]
truncated_count = max(0, len(all_passed_tickers) - len(analyzed_tickers))

render_source_health_panel(
    health_list,
    {
        "universe": len(universe_res.tickers),
        "loaded": len(daily_stocks),
        "passed_pre": len(all_passed_tickers),
        "analyzed": len(analyzed_tickers),
        "truncated": truncated_count,
    },
)

if mode == MODE_SWING and analyzed_tickers:
    fund_map, _ = get_fundamentals_with_health(tuple(analyzed_tickers))
    fs_map = {t: compute_fundamental_score(fund_map.get(t, {})) for t in analyzed_tickers}
else:
    fund_map = {}
    fs_map = {t: (None, 0, [], "SANAYI") for t in analyzed_tickers}

tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 Tarama Sonuçları & Tekil Analiz",
    "📒 İşlem Günlüğü & Portföy Riski",
    "🧪 Geçmiş Performans Simülasyonu (Backtest)",
    "🗂️ Arka Plan Tarama Kayıtları",
])

with tab1:
    with st.container(border=True):
        st.markdown("#### 🔎 Tekil Hisse Analizi")
        with st.form("single_stock_form"):
            q1, q2, q3 = st.columns([2.2, 1.8, 1.0])
            with q1:
                q_ticker = st.text_input("BIST Sembolü (Örn: THYAO)", placeholder="ASELS").strip().upper()
            with q2:
                q_price = st.number_input("Manuel Fiyat (TL - İsteğe Bağlı)", min_value=0.0, value=0.0, step=0.05)
            with q3:
                st.write("")
                st.write("")
                q_submit = st.form_submit_button("Analiz Et", use_container_width=True, type="primary")

        if q_submit and q_ticker:
            st.session_state["active_custom_ticker"] = q_ticker
            if q_price > 0:
                live_prices[q_ticker] = q_price
                live_times[q_ticker] = pd.Timestamp.now(TZ).strftime("%H:%M")

        act_t = st.session_state.get("active_custom_ticker", "")
        if act_t:
            d1d_s = daily_stocks.get(act_t, pd.DataFrame())
            if d1d_s.empty or len(d1d_s) < 55:
                st.error(f"❌ '{act_t}' için yeterli veri bulunamadı. Veri kaynağını kontrol edin.")
            else:
                f_single, _ = get_fundamentals_with_health((act_t,))
                info_s = f_single.get(act_t, {})
                sc_s, _, frows_s, _ = compute_fundamental_score(info_s)
                d_atr_s = float(atr(d1d_s).iloc[-1])
                man_p = live_prices.get(act_t)
                card_mode = mode  # Kartın/günlük kaydının mod etiketi: yapılan analizin GERÇEK türüyle aynı olmalı
                if mode == MODE_INTRADAY:
                    intra_s, _ = get_intraday_with_health((act_t,))
                    d15_s = intra_s.get(act_t, pd.DataFrame())
                    if not d15_s.empty:
                        item_s = analyze_stock_intraday(act_t, d15_s, d1d_s, params, d_atr_s, live_price=man_p, updated_at=live_times.get(act_t))
                        chart_s = d15_s
                        if item_s is None:
                            st.warning(f"⚠️ '{act_t}' için gün içi analiz üretilemedi (15 dk verisinde önceki seans günü yok).")
                    else:
                        st.warning(
                            f"⚠️ **'{act_t}' için 15 dakikalık veri alınamadı; GÜN İÇİ analiz yapılamıyor.** "
                            f"Aşağıda onun yerine **GÜNLÜK (Swing) analiz** gösteriliyor; bu bir gün içi sinyal DEĞİLDİR "
                            f"ve günlüğe '{MODE_SWING}' modu ile kaydedilir."
                        )
                        card_mode = MODE_SWING
                        item_s = analyze_stock_swing(act_t, d1d_s, params, d_atr_s, temel_puan=sc_s, live_price=man_p, updated_at=live_times.get(act_t), index_close=index_close)
                        chart_s = d1d_s
                else:
                    item_s = analyze_stock_swing(act_t, d1d_s, params, d_atr_s, temel_puan=sc_s, live_price=man_p, updated_at=live_times.get(act_t), index_close=index_close)
                    chart_s = d1d_s

                if item_s:
                    item_s["RegimeBlocked"] = regime_block
                    render_signal_card(item_s, info_s, frows_s, card_mode, chart_df=chart_s, key_prefix="single")

    st.divider()
    if not analyzed_tickers:
        st.info("Mevcut filtrelerle ön elemeyi geçen hisse bulunamadı.")
    else:
        drow = dtab.set_index("Hisse")
        tv_snaps, tv_time, _ = get_tv_realtime_snapshot(tuple(analyzed_tickers))
        results = []

        if mode == MODE_INTRADAY:
            intra_map, _ = get_intraday_with_health(tuple(analyzed_tickers))
            no_15m = []
            for t in analyzed_tickers:
                d15_t = intra_map.get(t)
                if d15_t is None or d15_t.empty:
                    no_15m.append(t)
                    continue
                man_p = live_prices.get(t)
                eff_p = man_p or tv_snaps.get(t)
                src_l = "TradingView Canlı" if (not man_p and tv_snaps.get(t)) else "Piyasa Verisi"
                upd_l = live_times.get(t) if man_p else (tv_time if tv_snaps.get(t) else None)
                it = analyze_stock_intraday(t, d15_t, daily_stocks[t], params, float(drow.loc[t, "DailyATR"]), live_price=eff_p, price_source=src_l, updated_at=upd_l)
                if it:
                    it["IsLive"] = bool(man_p)
                    it["_chart_df"] = d15_t
                    results.append(it)
            if no_15m:
                st.warning(
                    f"⚠️ **{len(no_15m)} hisse için 15 dakikalık veri alınamadı; gün içi analize DAHİL EDİLMEDİ** "
                    f"(swing'e düşürülmedi): {', '.join(no_15m[:20])}{' …' if len(no_15m) > 20 else ''}"
                )
        else:
            for t in analyzed_tickers:
                d1d_t = daily_stocks.get(t)
                if d1d_t is None or d1d_t.empty:
                    continue
                man_p = live_prices.get(t)
                eff_p = man_p or tv_snaps.get(t)
                src_l = "TradingView Canlı" if (not man_p and tv_snaps.get(t)) else "Piyasa Verisi"
                upd_l = live_times.get(t) if man_p else (tv_time if tv_snaps.get(t) else None)
                it = analyze_stock_swing(t, d1d_t, params, float(drow.loc[t, "DailyATR"]), temel_puan=fs_map[t][0], live_price=eff_p, price_source=src_l, updated_at=upd_l, index_close=index_close)
                if it:
                    it["IsLive"] = bool(man_p)
                    it["_chart_df"] = d1d_t
                    results.append(it)

        ok_temel = lambda x: min_temel == 0 or (x["Temel"] is not None and x["Temel"] >= min_temel)
        full_match = sorted([x for x in results if x["Puan"] == x["Toplam"] and ok_temel(x)], key=lambda x: -x["Genel"])
        near_match = sorted([x for x in results if x["Puan"] == x["Toplam"] - 1 and ok_temel(x)], key=lambda x: -x["Genel"])

        for x in results:
            x["RegimeBlocked"] = regime_block

        if regime_block:
            st.warning(
                "⛔ **Piyasa rejimi uygun değil (filtre aktif):** kriterleri karşılayan hisseler sinyal olarak listelenmiyor. "
                "Yalnızca inceleme için aşağıdaki katlanmış bölümde görülebilir; bu kartlarda günlüğe ekleme kapalıdır."
            )
            list_box = st.expander(f"Rejim nedeniyle sinyal dışı bırakılanlar ({len(full_match)} tam uyum, {len(near_match)} bir kriter eksik)")
        else:
            list_box = st.container()

        with list_box:
            st.markdown(f"#### ✨ Tüm Kriterleri Karşılayanlar ({len(full_match)} hisse)")
            for x in full_match[:12]:
                t = x["Hisse"]
                render_signal_card(x, fund_map.get(t, {}), fs_map[t][2], mode, chart_df=x["_chart_df"], key_prefix="opp")

            if near_match:
                st.markdown(f"#### 👀 1 Kriteri Eksik İzleme Listesi ({len(near_match)} hisse)")
                for x in near_match[:8]:
                    t = x["Hisse"]
                    render_signal_card(x, fund_map.get(t, {}), fs_map[t][2], mode, chart_df=x["_chart_df"], key_prefix="near")

with tab2:
    st.subheader("📒 İşlem Günlüğü ve Portföy Risk Kontrolü")
    tdf = get_trades()
    open_df = tdf[tdf["status"] == "AÇIK"].copy() if not tdf.empty else pd.DataFrame()
    sector_lookup = {k: (v.get("sector") or v.get("industry") or "") for k, v in fund_map.items()}
    port_risk = evaluate_portfolio_risk(open_df, capital, sector_lookup)

    for w in port_risk["warnings"]:
        st.warning(f"⚠️ **Portföy Uyarısı:** {w}")

    if mode == MODE_INTRADAY and not open_df.empty and should_warn_intraday_close():
        st.error("⏰ **Gün Sonu Kapanış Uyarısı:** Seans kapanışına 30 dakikadan az kaldı. Gün içi modda açık pozisyonlar için kapanış planınızı gözden geçirin.")

    if not tdf.empty:
        live_rows = []
        for _, row in open_df.iterrows():
            tk = row["ticker"]
            rem_lot = int(row["remaining_lot"])
            cur_p = live_prices.get(tk) or (float(daily_stocks[tk]["Close"].iloc[-1]) if tk in daily_stocks else float(row["entry"]))
            unrealized = round((cur_p - float(row["entry"])) * rem_lot, 2)
            realized = float(row["pnl"]) if pd.notna(row["pnl"]) else 0.0
            # Çıkış kriterleri backtest ile AYNI kaynaktan (strategy/exits.py): stop, T1 (kısmi), T2, EMA20, zaman stopu.
            ema20_now = float(ema(daily_stocks[tk]["Close"], 20).iloc[-1]) if tk in daily_stocks and len(daily_stocks[tk]) >= 20 else float("nan")
            try:
                days_held = int(np.busday_count(pd.Timestamp(row["created_at"]).date(), pd.Timestamp.now(TZ).date(), holidays=sorted(BIST_HOLIDAYS)))
            except Exception:
                days_held = 0
            alert_txt = live_exit_signal(
                entry=float(row["entry"]), stop=float(row["stop"]), target1=float(row["target1"]), target2=float(row["target2"]),
                t1_taken=bool(row.get("partial_t1_taken", 0)), price=float(cur_p), ema20=ema20_now, days_held=days_held,
            ) or "Normal"
            live_rows.append({
                "No": row["id"], "Hisse": tk, "Alış": row["entry"], "Güncel": cur_p, "Stop": row["stop"], "Hedef1": row["target1"],
                "Kalan Lot": rem_lot, "Anlık K/Z (TL)": unrealized, "Gerçekleşen Net K/Z (TL)": realized, "Durum Uyarısı": alert_txt,
            })

        if live_rows:
            st.markdown("**📡 Açık Pozisyonların Canlı Durumu**")
            st.caption("Anlık K/Z: kalan lot için brüt (komisyonsuz) tahmindir. Gerçekleşen Net K/Z: yapılmış kısmi satışların komisyon+BSMV dahil net sonucudur.")
            st.dataframe(pd.DataFrame(live_rows), use_container_width=True, hide_index=True)
            if st.button("📲 Açık Pozisyon Özetini Telegram'a Gönder"):
                msg_lines = ["<b>BIST Açık Pozisyon Özeti</b>"] + [f"• {r['Hisse']}: {r['Güncel']} TL ({r['Anlık K/Z (TL)']:+.2f} TL) - {r['Durum Uyarısı']}" for r in live_rows]
                ok_tg, msg_tg = send_telegram_alert("\n".join(msg_lines))
                (st.success if ok_tg else st.warning)(msg_tg)

        d_exp1, d_exp2 = st.columns(2)
        with d_exp1:
            st.download_button("⬇️ İşlem Günlüğünü CSV İndir", data=tdf.to_csv(index=False).encode("utf-8-sig"), file_name="bist_islem_gunlugu.csv", mime="text/csv", use_container_width=True)
        with d_exp2:
            st.download_button("⬇️ İşlem Günlüğünü Excel (.xlsx) İndir", data=export_df_to_excel_bytes(tdf), file_name="bist_islem_gunlugu.xlsx", use_container_width=True)

        st.dataframe(tdf, use_container_width=True, hide_index=True)

        comm_rate, bsmv_rate = params["comm"], params["bsmv"]
        with st.container(border=True):
            st.markdown("**✏️ İşlem Yönetimi (Kısmi / Tam Satış, Düzeltme, Silme)**")
            sel_id = st.selectbox("Kayıt Seç", tdf["id"].tolist())
            cur_r = tdf[tdf["id"] == sel_id].iloc[0]
            rem_sel = int(cur_r["remaining_lot"])
            pnl_sel = f"{float(cur_r['pnl']):+,.2f} TL" if pd.notna(cur_r["pnl"]) else "—"
            st.caption(
                f"**{cur_r['ticker']}** • Alış {float(cur_r['entry']):.2f} • Toplam {int(cur_r['lot'])} lot • "
                f"**Kalan {rem_sel} lot** • Durum: {cur_r['status']} • Gerçekleşen net K/Z (komisyon dahil): **{pnl_sel}**"
            )

            fills_df = get_fills(int(sel_id))
            st.dataframe(fills_df, use_container_width=True, hide_index=True)

            if rem_sel > 0:
                with st.form(f"sell_form_{sel_id}"):
                    sl1, sl2, sl3 = st.columns(3)
                    with sl1:
                        s_kind = st.selectbox("Satış Türü", ["T1 (Kısmi Kâr)", "T2", "Stop", "Manuel"])
                    with sl2:
                        s_lot = st.number_input("Satılan Lot", min_value=1, max_value=rem_sel, value=rem_sel, step=1)
                    with sl3:
                        s_price = st.number_input("Satış Fiyatı (TL)", min_value=0.01, value=float(cur_r["target1"]), step=0.05)
                    sell_click = st.form_submit_button("💰 Satışı Kaydet", use_container_width=True, type="primary")
                if sell_click:
                    try:
                        kind_code = {"T1 (Kısmi Kâr)": "T1", "T2": "T2", "Stop": "STOP", "Manuel": "MANUEL"}[s_kind]
                        add_sell_fill(int(sel_id), int(s_lot), float(s_price), kind=kind_code, commission_rate=comm_rate, bsmv_rate=bsmv_rate)
                        st.session_state["last_toast"] = f"✅ #{sel_id}: {int(s_lot)} lot satış kaydedildi."
                        st.rerun()
                    except ValidationError as exc:
                        st.error(f"❌ Doğrulama Hatası: {exc}")

            sell_fills = fills_df[fills_df["side"] == "SELL"] if not fills_df.empty else fills_df
            has_sells = not sell_fills.empty

            with st.expander("🛠️ Alış Düzelt / Satış Kaydı Sil / İşlemi Sil"):
                if has_sells:
                    st.info("Bu işlemde satış kaydı var; alış fiyatı/lotu değiştirilemez. Önce yanlış satış kaydını silin.")
                else:
                    with st.form(f"edit_form_{sel_id}"):
                        e1, e2 = st.columns(2)
                        with e1:
                            n_entry = st.number_input("Alış Fiyatı", min_value=0.01, value=float(cur_r["entry"]), step=0.05)
                        with e2:
                            n_lot = st.number_input("Lot", min_value=1, value=int(cur_r["lot"]), step=1)
                        edit_click = st.form_submit_button("💾 Alışı Güncelle", use_container_width=True)
                    if edit_click:
                        try:
                            update_trade_entry(int(sel_id), float(n_entry), int(n_lot), commission_rate=comm_rate, bsmv_rate=bsmv_rate)
                            st.session_state["last_toast"] = f"✅ #{sel_id} güncellendi."
                            st.rerun()
                        except ValidationError as exc:
                            st.error(f"❌ Doğrulama Hatası: {exc}")

                if has_sells:
                    del_fill_id = st.selectbox("Silinecek satış kaydı (No)", sell_fills["id"].tolist(), key=f"del_fill_{sel_id}")
                    if st.button("↩️ Seçili Satış Kaydını Sil", key=f"btn_del_fill_{sel_id}"):
                        try:
                            delete_fill(int(del_fill_id))
                            st.session_state["last_toast"] = "✅ Satış kaydı silindi; işlem yeniden hesaplandı."
                            st.rerun()
                        except ValidationError as exc:
                            st.error(f"❌ {exc}")

                if st.button("🗑️ Bu İşlemi Tamamen Sil", key=f"btn_del_trade_{sel_id}"):
                    delete_trade(int(sel_id))
                    st.rerun()

with tab3:
    st.subheader("🧪 Geçmiş Performans Simülasyonu (Portföy Düzeyinde Backtest)")
    st.caption(
        "Canlı tarayıcıyla aynı sinyal, plan, lot hesabı ve çıkış kuralı kullanılır: en fazla 5 eş zamanlı pozisyon, işlem başına %1 risk, "
        f"T1'de pozisyonun %{EXIT_T1_FRACTION * 100:.0f}'ü satılır ve stop girişe çekilir, kalan lot EMA20 altı kapanışta çıkılır; "
        f"zaman stopu T1 alınmadıysa {EXIT_TIME_STOP_DAYS_NO_T1}, alındıysa {EXIT_TIME_STOP_DAYS_AFTER_T1} iş günüdür. "
        "Bilanço puanı simülasyona dahil değildir."
    )
    b1, b2, b3 = st.columns(3)
    with b1:
        bt_top_n = st.slider("Günlük dinamik likit evren sayısı", 20, 100, 40, 10)
    with b2:
        bt_days = st.slider("Zaman stopu - T1 alınmadıysa (iş günü)", 3, 15, EXIT_TIME_STOP_DAYS_NO_T1)
    with b3:
        bt_regime = st.checkbox("XU100 Endeks Rejimi Filtresi Aktif", value=True)
    b4, b5 = st.columns(2)
    with b4:
        bt_rf = st.number_input("Yıllık risksiz getiri varsayımı (%) - Sharpe için", min_value=0.0, max_value=100.0, value=0.0, step=1.0,
                                help="0 alınırsa TL'de Sharpe olduğundan yüksek görünür; mevduat/tahvil faizini girerek daha gerçekçi okuyabilirsiniz.")
    with b5:
        bt_sims = st.slider("Rastgele giriş kıyas simülasyonu sayısı", 0, 300, 100, 50)

    if st.button("🚀 Simülasyonu Çalıştır", type="primary"):
        if not daily_stocks:
            st.error("Önce günlük veriler yüklenmelidir.")
        else:
            bt_cfg = BacktestConfig(
                hold_days=bt_days,
                top_n_liquid_per_day=bt_top_n,
                commission_rate=params["comm"],
                bsmv_rate=params["bsmv"],
                slippage_rate=params["slip"],
                use_regime_filter=bt_regime,
                initial_capital=float(capital),
                risk_free_annual=bt_rf / 100.0,
                n_random_sims=int(bt_sims),
            )
            with st.spinner("Portföy simülasyonu ve kıyaslar hesaplanıyor..."):
                st.session_state["bt_result"] = run_backtest(daily_stocks, xu100_df=xu100_df, cfg=bt_cfg)
            st.session_state["bt_ran"] = True

    bt_res = st.session_state.get("bt_result")
    if st.session_state.get("bt_ran") and not bt_res:
        st.warning("Seçilen koşullarda hiç işlem oluşmadı (sinyal yok, rejim kapalı veya planlar reddedildi).")
    if bt_res:
        ov, oos, pf = bt_res["overall"], bt_res["out_of_sample"], bt_res["portfolio"]

        def _fmt(v, suffix="", plus=False):
            return "-" if v is None else (f"{v:+.2f}{suffix}" if plus else f"{v:.2f}{suffix}")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Toplam İşlem", ov["count"])
        m2.metric("Kazanma Oranı", f"%{ov['win_rate']}")
        m3.metric("Profit Factor", f"{ov['pf']}x")
        m4.metric("Beklenti (Expectancy)", f"{ov['expectancy']:+.3f} R")
        m5, m6, m7, m8 = st.columns(4)
        m5.metric("Toplam Getiri", _fmt(pf["total_return_pct"], " %", True))
        m6.metric("CAGR", _fmt(pf["cagr_pct"], " %", True))
        m7.metric("Max Drawdown", _fmt(pf["mdd_pct"], " %"))
        m8.metric("Sharpe (günlük getiriden)", _fmt(pf["sharpe"]))
        st.caption(
            f"Başlangıç {pf['initial']:,.0f} TL → bitiş {pf['final']:,.0f} TL • Ortalama yatırım oranı %{pf['avg_exposure_pct']} • "
            f"Dönem sonunda açık pozisyon: {pf['open_at_end']} (işlem istatistiklerine dahil değil, özkaynakta güncel fiyatla var)."
        )
        st.line_chart(bt_res["equity"])

        st.markdown("##### 📏 Kıyaslar")
        xu, rnd = bt_res["benchmarks"]["xu100"], bt_res["benchmarks"]["random"]
        rows = [{"Seri": "Strateji", "Toplam Getiri %": pf["total_return_pct"], "CAGR %": pf["cagr_pct"], "Max DD %": pf["mdd_pct"], "Sharpe": pf["sharpe"]}]
        if xu:
            rows.append({"Seri": "XU100 Al-Tut", "Toplam Getiri %": xu["total_return_pct"], "CAGR %": xu["cagr_pct"], "Max DD %": xu["mdd_pct"], "Sharpe": xu["sharpe"]})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        if not xu:
            st.info("XU100 verisi alınamadığı için al-tut kıyası hesaplanamadı.")
        if rnd:
            st.info(
                f"🎲 **Rastgele giriş, aynı çıkış ({rnd['n_sims']} simülasyon):** her gün sinyal veren hisse sayısı kadar hisse likit havuzdan rastgele seçildi; "
                f"giriş sayısı/zamanlaması, plan, lot ve çıkış kuralı aynı. Toplam getiri medyanı %{rnd['return_median']:+.2f} "
                f"(%5-%95 aralığı: {rnd['return_p5']:+.2f} / {rnd['return_p95']:+.2f}); beklenti medyanı {rnd['expectancy_median']:+.3f} R. "
                f"Strateji, rastgele simülasyonların %{rnd['strategy_beats_return_pct']}'ini getiriyle, %{rnd['strategy_beats_expectancy_pct']}'ini beklentiyle geçti."
            )
        bs = bt_res["bootstrap"]
        if bs:
            st.info(
                f"🔁 **Bootstrap %{bs['confidence'] * 100:.0f} güven aralığı ({bs['n_trades']} işlem, {bs['n_boot']} yeniden örnekleme):** "
                f"Beklenti {bs['expectancy_ci'][0]:+.3f} ile {bs['expectancy_ci'][1]:+.3f} R arasında"
                + (f"; Profit Factor {bs['profit_factor_ci'][0]:.2f} - {bs['profit_factor_ci'][1]:.2f}" if bs["profit_factor_ci"] else "")
                + (f"; Kazanma oranı %{bs['win_rate_ci'][0]:.0f} - %{bs['win_rate_ci'][1]:.0f}" if bs["win_rate_ci"] else "")
                + f". Beklentinin ≤ 0 çıktığı örnek oranı: %{bs['p_expectancy_le_zero'] * 100:.1f}. İşlemlerin bağımsız olduğu varsayılır; "
                "eş zamanlı açık işlemler birbirine bağlı olduğundan aralıklar olduğundan dar olabilir."
            )
        else:
            st.info("Bootstrap güven aralığı için en az 5 işlem gerekir.")

        st.info(f"📊 **Zaman bölmeli test (son %30 işlem):** {oos['count']} işlem • Kazanma: **%{oos['win_rate']}** • Profit Factor: **{oos['pf']}x** • Net: **{oos['net_r']:+.2f} R**")
        st.dataframe(bt_res["monthly"], use_container_width=True, hide_index=True)
        with st.expander("🔎 İşlem Listesi"):
            st.dataframe(bt_res["df"].drop(columns=["Kümülatif Kazanç (R)", "Ay"]), use_container_width=True, hide_index=True)
        with st.expander("⚠️ Bu simülasyonun sınırlılıkları", expanded=True):
            for lim in bt_res["limitations"]:
                st.markdown(f"- {lim}")

with tab4:
    st.subheader("🗂️ Arka Plan Tarama Kayıtları")
    st.caption("`python -m jobs.scheduled_scan` ile (cron / GitHub Actions) üretilen kayıtlar. Skor, swing analizinin 'Genel' skorudur.")
    run_times = get_scan_run_times()
    if not run_times:
        st.info("Henüz arka plan taraması kaydı yok. Görevi çalıştırmak için: `python -m jobs.scheduled_scan`")
    else:
        sel_run = st.selectbox("Tarama zamanı", run_times, index=0)
        snap = get_scan_snapshots(sel_run)
        snap = snap.rename(columns={
            "scanned_at": "Zaman", "mode": "Mod", "ticker": "Hisse", "price": "Fiyat",
            "stop": "Stop", "target1": "Hedef 1", "score": "Skor", "source": "Kaynak",
        })
        st.dataframe(snap, use_container_width=True, hide_index=True)

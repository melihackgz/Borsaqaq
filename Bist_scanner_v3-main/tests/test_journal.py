import sqlite3
import pytest

from exceptions import ValidationError
from risk.pnl import Fill, compute_position_state, fill_commission
from risk.portfolio import evaluate_portfolio_risk
from storage.repository import (
    CURRENT_SCHEMA_VERSION, add_sell_fill, add_trade, delete_fill, delete_trade, get_fills,
    get_trades, init_db, update_trade_entry
)

COMM, BSMV = 0.0005, 0.05          # efektif %0.0525 (tek yön)
EFF = COMM * (1 + BSMV)


@pytest.fixture()
def db(tmp_path):
    path = tmp_path / "journal.db"
    init_db(path)
    return path


def new_trade(db, lot=100, entry=50.0, stop=47.0, t1=55.0, t2=60.0):
    return add_trade("test", "THYAO", entry, stop, t1, t2, lot, db_path=db, commission_rate=COMM, bsmv_rate=BSMV)


def row(db, tid):
    df = get_trades(db)
    return df[df["id"] == tid].iloc[0]


# --- saf hesap ---
def test_position_state_average_cost_with_commission():
    buy_c = fill_commission(50.0, 100, COMM, BSMV)
    s1 = fill_commission(55.0, 40, COMM, BSMV)
    s2 = fill_commission(52.0, 60, COMM, BSMV)
    st = compute_position_state([
        Fill("BUY", 100, 50.0, buy_c), Fill("SELL", 40, 55.0, s1), Fill("SELL", 60, 52.0, s2),
    ])
    gross = (40 * 55 + 60 * 52) - 100 * 50           # 320 TL
    assert st.remaining_lot == 0 and st.sold_lot == 100
    assert st.realized_pnl == pytest.approx(gross - (buy_c + s1 + s2), abs=0.01)   # ~314.58
    assert st.avg_exit_price == pytest.approx(53.2)


def test_position_state_rejects_oversell():
    with pytest.raises(ValidationError):
        compute_position_state([Fill("BUY", 10, 10.0, 0.0), Fill("SELL", 11, 10.0, 0.0)])


# --- Madde 6: kısmi satış, kalan lot açık, net K/Z ---
def test_partial_t1_keeps_remaining_lot_open(db):
    tid = new_trade(db)
    state = add_sell_fill(tid, 40, 55.0, kind="T1", db_path=db, commission_rate=COMM, bsmv_rate=BSMV)
    r = row(db, tid)
    assert state.remaining_lot == 60
    assert r["status"] == "AÇIK"                       # ESKİ KOD: tüm lotu kapatıyordu
    assert int(r["remaining_lot"]) == 60 and int(r["lot"]) == 100
    assert r["partial_t1_taken"] == 1
    assert r["exit_price"] is None or r["exit_price"] != r["exit_price"]   # henüz kapanmadı
    # Gerçekleşen K/Z: 40 lot için komisyon dahil net (alış komisyonu 40/100 oranında payalaşılır)
    buy_c = fill_commission(50.0, 100, COMM, BSMV)
    s1 = fill_commission(55.0, 40, COMM, BSMV)
    expected = 40 * 55 - s1 - 0.4 * (100 * 50 + buy_c)
    assert r["pnl"] == pytest.approx(expected, abs=0.01)
    assert r["pnl"] < 40 * (55 - 50)                   # brüt 200 TL'den küçük: komisyon düşülmüş


def test_closing_remainder_closes_trade_with_total_net_pnl(db):
    tid = new_trade(db)
    add_sell_fill(tid, 40, 55.0, kind="T1", db_path=db, commission_rate=COMM, bsmv_rate=BSMV)
    add_sell_fill(tid, 60, 52.0, kind="T2", db_path=db, commission_rate=COMM, bsmv_rate=BSMV)
    r = row(db, tid)
    total_comm = sum(fill_commission(p, l, COMM, BSMV) for p, l in [(50.0, 100), (55.0, 40), (52.0, 60)])
    assert r["status"] == "KÂR İLE KAPATILDI"
    assert int(r["remaining_lot"]) == 0
    assert r["pnl"] == pytest.approx(320 - total_comm, abs=0.01)
    assert r["exit_price"] == pytest.approx(53.2)


def test_full_sale_at_loss_is_loss_status_and_net_includes_commission(db):
    tid = new_trade(db, lot=10, entry=100.0, stop=95.0)
    add_sell_fill(tid, 10, 100.0, kind="STOP", db_path=db, commission_rate=COMM, bsmv_rate=BSMV)  # başabaş fiyat
    r = row(db, tid)
    assert r["pnl"] < 0                                 # başabaşta bile komisyon yüzünden net zarar
    assert r["status"] == "ZARAR KES OLDU"


def test_cannot_oversell_or_sell_closed_trade(db):
    tid = new_trade(db)
    with pytest.raises(ValidationError):
        add_sell_fill(tid, 101, 55.0, db_path=db)
    add_sell_fill(tid, 100, 55.0, db_path=db)
    with pytest.raises(ValidationError):
        add_sell_fill(tid, 1, 55.0, db_path=db)
    with pytest.raises(ValidationError):
        add_sell_fill(tid + 99, 1, 55.0, db_path=db)
    with pytest.raises(ValidationError):
        add_sell_fill(tid, 1, 0.0, db_path=db)
    with pytest.raises(ValidationError):
        add_sell_fill(tid, 1, 55.0, kind="BILINMEYEN", db_path=db)


def test_deleting_sell_fill_recomputes_and_reopens(db):
    tid = new_trade(db)
    add_sell_fill(tid, 40, 55.0, kind="T1", db_path=db)
    add_sell_fill(tid, 60, 52.0, kind="T2", db_path=db)
    assert row(db, tid)["status"] == "KÂR İLE KAPATILDI"
    last_sell = get_fills(tid, db).query("side == 'SELL'")["id"].max()
    delete_fill(int(last_sell), db_path=db)
    r = row(db, tid)
    assert r["status"] == "AÇIK" and int(r["remaining_lot"]) == 60
    first_sell = get_fills(tid, db).query("side == 'SELL'")["id"].min()
    delete_fill(int(first_sell), db_path=db)
    r = row(db, tid)
    assert r["status"] == "AÇIK" and int(r["remaining_lot"]) == 100 and r["partial_t1_taken"] == 0
    assert r["pnl"] is None or r["pnl"] != r["pnl"]
    buy_id = get_fills(tid, db).query("side == 'BUY'")["id"].iloc[0]
    with pytest.raises(ValidationError):
        delete_fill(int(buy_id), db_path=db)


def test_entry_edit_updates_buy_fill_only_without_sells(db):
    tid = new_trade(db)
    update_trade_entry(tid, 51.0, 120, db_path=db, commission_rate=COMM, bsmv_rate=BSMV)
    buy = get_fills(tid, db).query("side == 'BUY'").iloc[0]
    assert buy["price"] == 51.0 and buy["lot"] == 120
    assert buy["commission"] == pytest.approx(fill_commission(51.0, 120, COMM, BSMV))
    with pytest.raises(ValidationError):
        update_trade_entry(tid, 46.0, 120, db_path=db)          # stop (47) >= yeni alış
    add_sell_fill(tid, 20, 55.0, db_path=db)
    with pytest.raises(ValidationError):
        update_trade_entry(tid, 52.0, 120, db_path=db)          # satış varken alış değişmez


def test_delete_trade_removes_fills(db):
    tid = new_trade(db)
    add_sell_fill(tid, 10, 55.0, db_path=db)
    delete_trade(tid, db_path=db)
    with sqlite3.connect(db) as c:
        assert c.execute("SELECT COUNT(*) FROM fills").fetchone()[0] == 0
        assert c.execute("SELECT COUNT(*) FROM trades").fetchone()[0] == 0


def test_portfolio_risk_uses_remaining_lot(db):
    tid = new_trade(db, lot=100, entry=50.0, stop=47.0)          # 3 TL * 100 = 300 TL risk
    add_sell_fill(tid, 40, 55.0, kind="T1", db_path=db)
    open_df = get_trades(db)
    open_df = open_df[open_df["status"] == "AÇIK"]
    res = evaluate_portfolio_risk(open_df, 10_000.0, {})
    assert res["total_risk_tl"] == pytest.approx(180.0)          # 60 kalan lot * 3 TL


# --- Migrasyon: v2 veritabanı ---
def make_v2_db(path):
    with sqlite3.connect(path) as c:
        c.execute("CREATE TABLE schema_meta (version INTEGER PRIMARY KEY)")
        c.execute("""CREATE TABLE trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, mode TEXT NOT NULL, ticker TEXT NOT NULL,
            entry REAL NOT NULL, stop REAL NOT NULL, target1 REAL NOT NULL, target2 REAL NOT NULL, lot INTEGER NOT NULL,
            status TEXT NOT NULL DEFAULT 'AÇIK', exit_price REAL, pnl REAL,
            partial_t1_taken INTEGER NOT NULL DEFAULT 0, notes TEXT DEFAULT '')""")
        c.execute("""CREATE TABLE scan_snapshots (id INTEGER PRIMARY KEY AUTOINCREMENT, scanned_at TEXT NOT NULL,
            mode TEXT NOT NULL, ticker TEXT NOT NULL, price REAL NOT NULL, stop REAL NOT NULL, target1 REAL NOT NULL,
            score REAL NOT NULL, source TEXT NOT NULL)""")
        c.execute("INSERT INTO schema_meta VALUES (2)")
        ins = ("INSERT INTO trades (created_at, mode, ticker, entry, stop, target1, target2, lot, status, exit_price, pnl, partial_t1_taken) "
               "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)")
        c.execute(ins, ("2026-11-01T10:00:00+03:00", "m", "AAA", 10.0, 9.0, 12.0, 13.0, 100, "AÇIK", None, None, 0))
        c.execute(ins, ("2026-11-02T10:00:00+03:00", "m", "BBB", 10.0, 9.0, 12.0, 13.0, 100, "KÂR İLE KAPATILDI", 12.0, 200.0, 0))
        c.execute(ins, ("2026-11-03T10:00:00+03:00", "m", "CCC", 10.0, 9.0, 12.0, 13.0, 100, "KISMİ KÂR (T1)", 12.0, 200.0, 1))


def test_migration_v2_to_v3_preserves_semantics_and_is_idempotent(tmp_path):
    path = tmp_path / "old.db"
    make_v2_db(path)
    init_db(path)
    init_db(path)                                               # ikinci çağrı fill ÇOĞALTMAMALI
    with sqlite3.connect(path) as c:
        assert c.execute("SELECT MAX(version) FROM schema_meta").fetchone()[0] == CURRENT_SCHEMA_VERSION
        assert c.execute("SELECT COUNT(*) FROM fills").fetchone()[0] == 1 + 2 + 2   # AAA:1 alış; BBB,CCC: alış+satış
    df = get_trades(path).set_index("ticker")
    assert df.loc["AAA", "status"] == "AÇIK" and int(df.loc["AAA", "remaining_lot"]) == 100
    assert df.loc["BBB", "status"] == "KÂR İLE KAPATILDI" and int(df.loc["BBB", "remaining_lot"]) == 0
    assert df.loc["BBB", "pnl"] < 200.0                          # eski brüt 200 -> komisyon dahil net
    assert df.loc["BBB", "pnl"] == pytest.approx(200 - (1000 + 1200) * EFF, abs=0.02)   # alış+satış komisyonu düşülmüş
    assert df.loc["CCC", "status"] == "KISMİ KÂR (T1)"          # eski statü etiketi korunur (kapalı)
    ccc_sell = get_fills(int(df.loc["CCC", "id"]), path).query("side == 'SELL'").iloc[0]
    assert ccc_sell["kind"] == "T1" and "silip" in ccc_sell["note"]
    # Düzeltme yolu: eski hatalı "tam kapalı T1" satışı silinince işlem yeniden açılır
    delete_fill(int(ccc_sell["id"]), db_path=path)
    ccc = get_trades(path).set_index("ticker").loc["CCC"]
    assert ccc["status"] == "AÇIK" and int(ccc["remaining_lot"]) == 100

from __future__ import annotations
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
import sqlite3
from typing import Dict, Iterable, Iterator, List, Optional, Set, Tuple
import pandas as pd
from config import DEFAULT_BSMV_RATE, DEFAULT_COMMISSION_RATE, TZ
from exceptions import ValidationError
from risk.pnl import Fill, PositionState, compute_position_state, fill_commission

DB_PATH = Path(__file__).resolve().parent.parent / "journal.db"
CURRENT_SCHEMA_VERSION = 3

SELL_KINDS = ("T1", "T2", "STOP", "MANUEL")
STATUS_OPEN = "AÇIK"
STATUS_WIN = "KÂR İLE KAPATILDI"
STATUS_LOSS = "ZARAR KES OLDU"


def _now_iso() -> str:
    return pd.Timestamp.now(TZ).isoformat(timespec="seconds")


@contextmanager
def _connect(db_path: Path) -> Iterator[sqlite3.Connection]:
    """Foreign key'leri açık, işlem sonunda commit/rollback yapıp bağlantıyı gerçekten kapatan bağlantı."""
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# --------------------------------------------------------------------------------------
# Şema / migrasyon
# --------------------------------------------------------------------------------------
def init_db(db_path: Path = DB_PATH) -> None:
    with _connect(db_path) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS schema_meta (version INTEGER PRIMARY KEY)")
        cur_v = conn.execute("SELECT MAX(version) FROM schema_meta").fetchone()[0] or 0

        if cur_v < 1:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    entry REAL NOT NULL,
                    stop REAL NOT NULL,
                    target1 REAL NOT NULL,
                    target2 REAL NOT NULL,
                    lot INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'AÇIK',
                    exit_price REAL,
                    pnl REAL
                )
            """)
            cur_v = 1

        if cur_v < 2:
            cols = {r[1] for r in conn.execute("PRAGMA table_info(trades)").fetchall()}
            if "partial_t1_taken" not in cols:
                conn.execute("ALTER TABLE trades ADD COLUMN partial_t1_taken INTEGER NOT NULL DEFAULT 0")
            if "notes" not in cols:
                conn.execute("ALTER TABLE trades ADD COLUMN notes TEXT DEFAULT ''")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS scan_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    scanned_at TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    price REAL NOT NULL,
                    stop REAL NOT NULL,
                    target1 REAL NOT NULL,
                    score REAL NOT NULL,
                    source TEXT NOT NULL
                )
            """)
            cur_v = 2

        if cur_v < 3:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS fills (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    trade_id INTEGER NOT NULL REFERENCES trades(id) ON DELETE CASCADE,
                    side TEXT NOT NULL CHECK (side IN ('BUY', 'SELL')),
                    lot INTEGER NOT NULL CHECK (lot > 0),
                    price REAL NOT NULL CHECK (price > 0),
                    commission REAL NOT NULL DEFAULT 0,
                    kind TEXT NOT NULL DEFAULT 'MANUEL',
                    filled_at TEXT NOT NULL,
                    note TEXT NOT NULL DEFAULT ''
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_fills_trade ON fills(trade_id)")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS banned_tickers (
                    ticker TEXT PRIMARY KEY,
                    added_at TEXT NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS banned_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
            """)
            _backfill_legacy_fills(conn)
            cur_v = 3

        conn.execute("DELETE FROM schema_meta")
        conn.execute("INSERT INTO schema_meta (version) VALUES (?)", (CURRENT_SCHEMA_VERSION,))


def _backfill_legacy_fills(conn: sqlite3.Connection) -> None:
    """v2'den gelen kayıtlar için fills üretir. Eski sürümde kapalı kayıt = TÜM lot satılmış kabul edilirdi;
    bu davranış korunur (statü etiketine dokunulmaz), yalnızca pnl komisyon dahil net olarak yeniden hesaplanır."""
    rows = conn.execute(
        "SELECT id, created_at, entry, lot, status, exit_price FROM trades "
        "WHERE id NOT IN (SELECT DISTINCT trade_id FROM fills)"
    ).fetchall()
    for tid, created_at, entry, lot, status, exit_price in rows:
        conn.execute(
            "INSERT INTO fills (trade_id, side, lot, price, commission, kind, filled_at, note) VALUES (?,?,?,?,?,?,?,?)",
            (tid, "BUY", int(lot), float(entry),
             fill_commission(entry, lot, DEFAULT_COMMISSION_RATE, DEFAULT_BSMV_RATE), "ENTRY", created_at, "migrasyon (v2)"),
        )
        if exit_price is None:
            continue
        kind = "T1" if "KISMİ" in (status or "") else ("STOP" if "ZARAR" in (status or "") else "MANUEL")
        note = "migrasyon (v2): eski sürümde tüm lot kapalı sayıldı"
        if kind == "T1":
            note += "; gerçekte kalan lot varsa bu satışı silip doğru lotla yeniden girin"
        conn.execute(
            "INSERT INTO fills (trade_id, side, lot, price, commission, kind, filled_at, note) VALUES (?,?,?,?,?,?,?,?)",
            (tid, "SELL", int(lot), float(exit_price),
             fill_commission(exit_price, lot, DEFAULT_COMMISSION_RATE, DEFAULT_BSMV_RATE), kind, created_at, note),
        )
        state = _state_for_trade(conn, tid)
        conn.execute("UPDATE trades SET pnl = ? WHERE id = ?", (state.realized_pnl, tid))


# --------------------------------------------------------------------------------------
# İşlem günlüğü + fills
# --------------------------------------------------------------------------------------
def _state_for_trade(conn: sqlite3.Connection, trade_id: int) -> PositionState:
    rows = conn.execute(
        "SELECT side, lot, price, commission FROM fills WHERE trade_id = ? ORDER BY id", (trade_id,)
    ).fetchall()
    return compute_position_state(Fill(side=r[0], lot=int(r[1]), price=float(r[2]), commission=float(r[3])) for r in rows)


def _recompute_trade(conn: sqlite3.Connection, trade_id: int) -> PositionState:
    """Fill'lerden trades satırındaki türetilmiş alanları (status, pnl, exit_price, partial_t1_taken) yeniden yazar."""
    state = _state_for_trade(conn, trade_id)
    has_t1 = conn.execute(
        "SELECT 1 FROM fills WHERE trade_id = ? AND side = 'SELL' AND kind = 'T1' LIMIT 1", (trade_id,)
    ).fetchone() is not None

    if state.remaining_lot > 0:
        status, exit_price = STATUS_OPEN, None
    else:
        status = STATUS_WIN if state.realized_pnl >= 0 else STATUS_LOSS
        exit_price = round(state.avg_exit_price, 2) if state.avg_exit_price is not None else None
    pnl = state.realized_pnl if state.sold_lot > 0 else None

    conn.execute(
        "UPDATE trades SET status = ?, exit_price = ?, pnl = ?, partial_t1_taken = ? WHERE id = ?",
        (status, exit_price, pnl, int(has_t1), trade_id),
    )
    return state


def add_trade(
    mode: str, ticker: str, entry: float, stop: float, t1: float, t2: float, lot: int,
    db_path: Path = DB_PATH,
    commission_rate: float = DEFAULT_COMMISSION_RATE,
    bsmv_rate: float = DEFAULT_BSMV_RATE,
) -> int:
    if lot < 1:
        raise ValidationError("0 lot ile işlem kaydedilemez. Bütçe veya risk limitinizi kontrol edin.")
    if stop >= entry:
        raise ValidationError("Zarar kes (stop) fiyatı alış fiyatından düşük olmalıdır.")
    now = _now_iso()
    with _connect(db_path) as conn:
        cur = conn.execute(
            """INSERT INTO trades (created_at, mode, ticker, entry, stop, target1, target2, lot, status)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'AÇIK')""",
            (now, mode, ticker.upper(), round(entry, 2), round(stop, 2), round(t1, 2), round(t2, 2), int(lot)),
        )
        trade_id = int(cur.lastrowid)
        conn.execute(
            "INSERT INTO fills (trade_id, side, lot, price, commission, kind, filled_at) VALUES (?,?,?,?,?,?,?)",
            (trade_id, "BUY", int(lot), round(entry, 2),
             fill_commission(round(entry, 2), lot, commission_rate, bsmv_rate), "ENTRY", now),
        )
    return trade_id


def get_trades(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Tüm işlemler; `remaining_lot` fill'lerden türetilir (kısmi satışlar sonrası kalan lot)."""
    query = """
        SELECT t.*,
               t.lot - COALESCE(SUM(CASE WHEN f.side = 'SELL' THEN f.lot END), 0) AS remaining_lot
        FROM trades t
        LEFT JOIN fills f ON f.trade_id = t.id
        GROUP BY t.id
        ORDER BY t.id DESC
    """
    with _connect(db_path) as conn:
        return pd.read_sql_query(query, conn)


def get_fills(trade_id: int, db_path: Path = DB_PATH) -> pd.DataFrame:
    with _connect(db_path) as conn:
        return pd.read_sql_query(
            "SELECT id, side, kind, lot, price, commission, filled_at, note FROM fills WHERE trade_id = ? ORDER BY id",
            conn, params=(trade_id,),
        )


def add_sell_fill(
    trade_id: int, lot: int, price: float, kind: str = "MANUEL",
    db_path: Path = DB_PATH,
    commission_rate: float = DEFAULT_COMMISSION_RATE,
    bsmv_rate: float = DEFAULT_BSMV_RATE,
    note: str = "",
) -> PositionState:
    """Kısmi veya tam satış kaydeder. Kalan lot 0 olursa işlem otomatik kapanır."""
    kind = kind.upper()
    if kind not in SELL_KINDS:
        raise ValidationError(f"Geçersiz satış türü: {kind}")
    if int(lot) < 1:
        raise ValidationError("Satılan lot en az 1 olmalıdır.")
    if price is None or float(price) <= 0:
        raise ValidationError("Satış fiyatı 0'dan büyük olmalıdır.")

    with _connect(db_path) as conn:
        if conn.execute("SELECT 1 FROM trades WHERE id = ?", (trade_id,)).fetchone() is None:
            raise ValidationError("Kayıt bulunamadı.")
        state = _state_for_trade(conn, trade_id)
        if state.remaining_lot <= 0:
            raise ValidationError("Bu işlem tamamen kapalı; satış eklenemez.")
        if int(lot) > state.remaining_lot:
            raise ValidationError(f"Kalan lot {state.remaining_lot}; {int(lot)} lot satılamaz.")
        px = round(float(price), 2)
        conn.execute(
            "INSERT INTO fills (trade_id, side, lot, price, commission, kind, filled_at, note) VALUES (?,?,?,?,?,?,?,?)",
            (trade_id, "SELL", int(lot), px, fill_commission(px, lot, commission_rate, bsmv_rate), kind, _now_iso(), note),
        )
        return _recompute_trade(conn, trade_id)


def delete_fill(fill_id: int, db_path: Path = DB_PATH) -> None:
    """Yalnızca SATIŞ kaydı silinebilir (yanlış girişi düzeltmek için). İşlem yeniden hesaplanır, gerekirse yeniden açılır."""
    with _connect(db_path) as conn:
        row = conn.execute("SELECT trade_id, side FROM fills WHERE id = ?", (fill_id,)).fetchone()
        if row is None:
            raise ValidationError("Satış kaydı bulunamadı.")
        if row[1] != "SELL":
            raise ValidationError("Alış kaydı silinemez; işlemin tamamını silin veya alış fiyatını/lotunu düzenleyin.")
        conn.execute("DELETE FROM fills WHERE id = ?", (fill_id,))
        _recompute_trade(conn, int(row[0]))


def update_trade_entry(
    trade_id: int, new_entry: float, new_lot: int,
    db_path: Path = DB_PATH,
    commission_rate: float = DEFAULT_COMMISSION_RATE,
    bsmv_rate: float = DEFAULT_BSMV_RATE,
) -> None:
    """Alış fiyatı/lotu düzeltir. Satış kaydı varsa izin verilmez (maliyet bazı tutarsız kalır)."""
    if new_entry is None or new_entry <= 0:
        raise ValidationError("Alış fiyatı 0'dan büyük olmalıdır.")
    if int(new_lot) < 1:
        raise ValidationError("Lot en az 1 olmalıdır.")
    with _connect(db_path) as conn:
        row = conn.execute("SELECT stop FROM trades WHERE id = ?", (trade_id,)).fetchone()
        if row is None:
            raise ValidationError("Kayıt bulunamadı.")
        if float(row[0]) >= float(new_entry):
            raise ValidationError("Zarar kes (stop) fiyatı alış fiyatından düşük olmalıdır.")
        if conn.execute("SELECT 1 FROM fills WHERE trade_id = ? AND side = 'SELL' LIMIT 1", (trade_id,)).fetchone():
            raise ValidationError("Bu işlemde satış kaydı var; alış değiştirmek için önce satış kayıtlarını silin.")
        px = round(float(new_entry), 2)
        conn.execute("UPDATE trades SET entry = ?, lot = ? WHERE id = ?", (px, int(new_lot), trade_id))
        conn.execute(
            "UPDATE fills SET price = ?, lot = ?, commission = ? WHERE trade_id = ? AND side = 'BUY'",
            (px, int(new_lot), fill_commission(px, new_lot, commission_rate, bsmv_rate), trade_id),
        )
        _recompute_trade(conn, trade_id)


def delete_trade(trade_id: int, db_path: Path = DB_PATH) -> None:
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM fills WHERE trade_id = ?", (trade_id,))
        conn.execute("DELETE FROM trades WHERE id = ?", (trade_id,))


def export_df_to_excel_bytes(df: pd.DataFrame) -> bytes:
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Veriler")
    return buf.getvalue()


# --------------------------------------------------------------------------------------
# Kullanıcı yönetimli VBTS / Brüt Takas / Tedbirli hisse listesi
# --------------------------------------------------------------------------------------
def get_banned_tickers(db_path: Path = DB_PATH) -> Tuple[Set[str], Optional[str]]:
    """(hisse kümesi, son güncelleme ISO zamanı). Liste hiç kaydedilmediyse zaman None döner."""
    with _connect(db_path) as conn:
        tickers = {r[0] for r in conn.execute("SELECT ticker FROM banned_tickers").fetchall()}
        meta = conn.execute("SELECT value FROM banned_meta WHERE key = 'updated_at'").fetchone()
    return tickers, (meta[0] if meta else None)


def set_banned_tickers(tickers: Iterable[str], db_path: Path = DB_PATH) -> int:
    """Listeyi tamamen değiştirir ve güncelleme zamanını damgalar. Boş liste de geçerlidir ("tedbirli hisse yok" onayı)."""
    clean = sorted({t.strip().upper() for t in tickers if t and t.strip()})
    now = _now_iso()
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM banned_tickers")
        conn.executemany("INSERT INTO banned_tickers (ticker, added_at) VALUES (?, ?)", [(t, now) for t in clean])
        conn.execute("INSERT OR REPLACE INTO banned_meta (key, value) VALUES ('updated_at', ?)", (now,))
    return len(clean)


def touch_banned_list(db_path: Path = DB_PATH) -> None:
    """Listeyi değiştirmeden "hâlâ güncel" olarak onaylar (güncelleme zamanını yeniler)."""
    with _connect(db_path) as conn:
        conn.execute("INSERT OR REPLACE INTO banned_meta (key, value) VALUES ('updated_at', ?)", (_now_iso(),))


# --------------------------------------------------------------------------------------
# Arka plan tarama kayıtları (scan_snapshots)
# --------------------------------------------------------------------------------------
def add_scan_snapshots(rows: List[Dict], db_path: Path = DB_PATH) -> int:
    """rows: scanned_at, mode, ticker, price, stop, target1, score, source anahtarlı sözlükler."""
    with _connect(db_path) as conn:
        conn.executemany(
            """INSERT INTO scan_snapshots (scanned_at, mode, ticker, price, stop, target1, score, source)
               VALUES (:scanned_at, :mode, :ticker, :price, :stop, :target1, :score, :source)""",
            rows,
        )
    return len(rows)


def get_scan_run_times(limit: int = 30, db_path: Path = DB_PATH) -> List[str]:
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT DISTINCT scanned_at FROM scan_snapshots ORDER BY scanned_at DESC LIMIT ?", (int(limit),)
        ).fetchall()
    return [r[0] for r in rows]


def get_scan_snapshots(scanned_at: Optional[str] = None, db_path: Path = DB_PATH) -> pd.DataFrame:
    """Belirli bir tarama zamanının kayıtları (None ise en son tarama), skora göre azalan."""
    with _connect(db_path) as conn:
        if scanned_at is None:
            latest = conn.execute("SELECT MAX(scanned_at) FROM scan_snapshots").fetchone()[0]
            if latest is None:
                return pd.DataFrame(columns=["scanned_at", "mode", "ticker", "price", "stop", "target1", "score", "source"])
            scanned_at = latest
        return pd.read_sql_query(
            "SELECT scanned_at, mode, ticker, price, stop, target1, score, source "
            "FROM scan_snapshots WHERE scanned_at = ? ORDER BY score DESC, ticker",
            conn, params=(scanned_at,),
        )

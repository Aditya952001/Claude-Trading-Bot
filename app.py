"""
app.py - Web Dashboard & Background Bot Manager for Render / Cloud Hosting.

Runs an interactive, professional Fintech Pro status dashboard on the cloud PORT
while keeping the Deriv trading bot running 24/7 in the background with dynamic Mode Switching.
"""
import os
import re
import sys
import json
import subprocess
import threading
import time
import sqlite3
import urllib.parse
from datetime import datetime, timezone, timedelta
from typing import Optional
import pandas as pd

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Global state
bot_process = None
active_mode = os.environ.get("TRADE_MODE", "arena").strip().lower()
active_tracks = os.environ.get("ACTIVE_TRACKS", "v6,v7,v8").strip().lower()
_bot_lock = threading.Lock()

def start_bot_process(mode=None, tracks=None):
    global bot_process, active_mode, active_tracks
    with _bot_lock:
        if mode:
            active_mode = mode.strip().lower()
            os.environ["TRADE_MODE"] = active_mode
        if tracks is not None:
            norm = ",".join(t for t in ("v6", "v7", "v8") if t in {x.strip().lower() for x in tracks.split(",") if x.strip()})
            active_tracks = norm or "v6,v7,v8"
        os.environ["ACTIVE_TRACKS"] = active_tracks

        # Cleanly terminate existing tracked process if running
        if bot_process is not None and bot_process.poll() is None:
            try:
                bot_process.terminate()
                bot_process.wait(timeout=5)
            except Exception:
                try:
                    bot_process.kill()
                except Exception:
                    pass

        # Terminate any duplicate or orphaned main.py processes
        try:
            import signal
            res = subprocess.run(["pgrep", "-f", "main.py"], capture_output=True, text=True)
            for pid_str in res.stdout.strip().split():
                if pid_str:
                    p = int(pid_str)
                    if p != os.getpid():
                        try:
                            os.kill(p, signal.SIGKILL)
                        except Exception:
                            pass
        except Exception:
            pass

        # Clear stale instance locks unconditionally (never delete sqlite wal files manually)
        for lock_path in ("data/bot.lock", "STOP_AFTER_TRADE"):
            if os.path.exists(lock_path):
                try:
                    os.unlink(lock_path)
                except Exception:
                    pass

        os.environ["BOT_LOG_STDOUT_REDIRECTED"] = "1"
        cmd = [sys.executable, "main.py", "--mode", active_mode, "--force-lock"]
        os.makedirs("logs", exist_ok=True)
        log_file = open("logs/bot.log", "a")
        bot_process = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
        print(f"Trading bot started in [{active_mode.upper()}] mode with PID {bot_process.pid}")
        return f"Bot started in [{active_mode.upper()}] mode (PID: {bot_process.pid})"

def bot_supervisor():
    """Background watchdog thread that ensures main.py stays alive 24/7."""
    global bot_process, active_mode
    time.sleep(5)  # Allow initial launch to settle cleanly before monitoring
    while True:
        try:
            if bot_process is None or bot_process.poll() is not None:
                exit_code = bot_process.poll() if bot_process else "None"
                print(f"[WATCHDOG] Bot process down (code: {exit_code}). Auto-restarting in {active_mode} mode...")
                start_bot_process(active_mode)
        except Exception as e:
            print(f"[WATCHDOG] Exception: {e}")
        time.sleep(10)

def get_recent_logs(lines=45):
    log_path = "logs/bot.log"
    if not os.path.exists(log_path):
        return "Log file not created yet. Waiting for bot initialization..."
    try:
        # High-speed tail: read at most last 64KB from file end (prevents server blocking)
        with open(log_path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            seek_bytes = min(size, 65536)
            f.seek(size - seek_bytes)
            chunk = f.read().decode("utf-8", errors="ignore")
            raw_lines = [l for l in chunk.splitlines() if l.strip()]
            # Filter consecutive duplicate lines (eliminates duplicate log records)
            deduped = []
            for l in raw_lines:
                if not deduped or l != deduped[-1]:
                    deduped.append(l)
            return "\n".join(deduped[-lines:]) + "\n"
    except Exception as e:
        return f"Error reading logs: {e}"

from config import ALL_BOOK_TYPES, ALL_TRACKS, V6_ACTIVE_BOOKS, get_session_reset_epoch

_BOOK_CATALOG = {
    "vanilla": ("💎 Vanillas", "R_25 + 1HZ100V/10V/90V ($1)"),
    "multiplier": ("🟣 Multiplier", "FX, Crypto & Synthetic Indices ($1)"),
    "touch_notouch": ("📍 Touch / No Touch", "Retired"),
    "turbos": ("🚀 Turbos", "Retired"),
    "rise_fall": ("⚡ Rise / Fall", "Retired"),
    "higher_lower": ("🎯 Higher / Lower", "Retired"),
    "accumulator": ("📈 Accumulators", "Retired"),
}

_TRACK_BOOK_CATALOG = {
    "v6:vanilla": ("🟦 V6 Vanillas", "30m R_25 CALL / Strict PUT (06-12|18-24 IST)"),
    "v6:multiplier": ("🟦 V6 Multiplier", "9 Assets • FX/Crypto 15m & R_75 5m ($1)"),
    "v7:vanilla": ("🟪 V7 Vanillas", "1 Asset (30m) • R_25 Structure+HL/LH+MTF (06-11:45|18-24)"),
    "v7:multiplier": ("🟪 V7 Multiplier", "1 Asset (ETH 15m + 1h Trend 24/7) • Swing Trail ($1)"),
    "v8:multiplier": ("🟩 V8 Real-Mkt", "6 Legs • Gold/EUR x200 & ETH/BTC/Gold/BTC x100 ($1, 1h/4h)"),
}


def get_active_book_meta():
    """Return UI metadata strictly for currently active/tradable base methods."""
    raw_env = os.environ.get("ACTIVE_BOOKS", "").strip()
    if raw_env:
        parsed = [b.strip().lower() for b in raw_env.split(",") if b.strip() and b.strip().lower() in ALL_BOOK_TYPES]
        active_keys = parsed or list(V6_ACTIVE_BOOKS)
    else:
        active_keys = list(V6_ACTIVE_BOOKS)
    return [(k, *_BOOK_CATALOG.get(k, (k.title(), ""))) for k in active_keys]


def get_active_track_book_meta(tracks_str=None):
    """Return UI metadata for parallel (track, book) tabs, e.g. ('v6:vanilla', ...)."""
    raw_tracks = (tracks_str if tracks_str is not None else os.environ.get("ACTIVE_TRACKS", "v6,v7,v8")).strip()
    t_list = [t.strip().lower() for t in raw_tracks.split(",") if t.strip().lower() in ALL_TRACKS]
    if not t_list:
        t_list = list(ALL_TRACKS)
    base_books = [k for k, _, _ in get_active_book_meta()]
    out = []
    for t in t_list:
        books_for_t = ["multiplier"] if t == "v8" else base_books
        for b in books_for_t:
            tb_k = f"{t}:{b}"
            out.append((tb_k, *_TRACK_BOOK_CATALOG.get(tb_k, (f"{t.upper()} {b.title()}", ""))))
    return out


BOOK_META = get_active_book_meta()


def _toggle_paused_pair(pair_key: str) -> None:
    """Toggle manual pause state for a '<track>:<book>:<symbol>' or '<book>:<symbol>' pair in SQLite kv."""
    db_path = "data/bot_memory.sqlite3"
    if not pair_key or ":" not in pair_key or not os.path.exists(db_path):
        return
    try:
        conn = sqlite3.connect(db_path, timeout=5.0)
        cur = conn.cursor()
        row = cur.execute("SELECT value FROM kv WHERE key='paused_pairs'").fetchone()
        paused = set(json.loads(row[0])) if (row and row[0]) else set()
        if pair_key in paused:
            paused.remove(pair_key)
            book_k, sym_k = pair_key.rsplit(":", 1)
            b_row = cur.execute("SELECT value FROM kv WHERE key=?", (f"adaptive_bench:{book_k}",)).fetchone()
            if b_row and b_row[0]:
                try:
                    bmap = json.loads(b_row[0])
                    if sym_k in bmap:
                        bmap[sym_k] = {
                            "mode": "active", "until": 0.0, "strikes_today": 0,
                            "consec_day_benches": 0, "min_entry_ts": time.time(),
                            "shadow_since": 0.0, "last_promote_ts": time.time(), "reason": "",
                        }
                        cur.execute(
                            "INSERT OR REPLACE INTO kv (key, value) VALUES (?, ?)",
                            (f"adaptive_bench:{book_k}", json.dumps(bmap)),
                        )
                except Exception:
                    pass
        else:
            paused.add(pair_key)
        cur.execute("INSERT OR REPLACE INTO kv (key, value) VALUES ('paused_pairs', ?)", (json.dumps(sorted(paused)),))
        conn.commit()
        conn.close()
    except Exception:
        pass


def _parse_iso_day(raw: Optional[str], today_key: str) -> Optional[str]:
    if not raw:
        return None
    s = raw.strip()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return None
    try:
        datetime.strptime(s, "%Y-%m-%d")
    except ValueError:
        return None
    return min(s, today_key)


def get_dashboard_data(
    selected_day: Optional[str] = None,
    start_day: Optional[str] = None,
    end_day: Optional[str] = None,
    scope: str = "active",
    track: str = "all",
):
    """Extract live telemetry, flexible date/range stats, active vs all scope, parallel V6/V7 stats & Option A analytics."""
    db_path = "data/bot_memory.sqlite3"
    IST = timezone(timedelta(hours=5, minutes=30))
    now_ist = datetime.now(timezone.utc).astimezone(IST)
    today_key = now_ist.strftime("%Y-%m-%d")
    midnight_ist_epoch = now_ist.replace(hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc).timestamp()
    session_reset_epoch = get_session_reset_epoch()
    today_start_epoch = max(midnight_ist_epoch, session_reset_epoch) if session_reset_epoch > midnight_ist_epoch else midnight_ist_epoch

    norm_scope = "all" if str(scope or "").strip().lower() == "all" else "active"
    raw_tr = str(track or "all").strip().lower()
    norm_track = raw_tr if raw_tr in ("v6", "v7", "v8") else "all"

    # Resolve single-day (?day=) or flexible range (?start=...&end=...)
    p_day = _parse_iso_day(selected_day, today_key)
    p_start = _parse_iso_day(start_day, today_key)
    p_end = _parse_iso_day(end_day, today_key)
    if p_day and not p_start and not p_end:
        p_start = p_day
        p_end = p_day
    elif p_start and not p_end:
        p_end = p_start
    elif p_end and not p_start:
        p_start = p_end
    if p_start and p_end and p_start > p_end:
        p_start, p_end = p_end, p_start

    is_past_day = bool(p_start and p_end and not (p_start == today_key and p_end == today_key))
    view_start_day = p_start if is_past_day else today_key
    view_end_day = p_end if is_past_day else today_key
    is_multi_day = is_past_day and (view_start_day != view_end_day)

    if is_past_day:
        s_dt = datetime.strptime(view_start_day, "%Y-%m-%d").replace(tzinfo=IST)
        e_dt = datetime.strptime(view_end_day, "%Y-%m-%d").replace(tzinfo=IST)
        view_start_epoch = s_dt.timestamp()
        view_end_epoch = (e_dt + timedelta(days=1)).timestamp()
        if view_start_day == view_end_day:
            view_date_label = s_dt.strftime("%b %d, %Y")
        else:
            view_date_label = f"{s_dt.strftime('%b %d')} – {e_dt.strftime('%b %d, %Y')}"
    else:
        view_start_epoch = today_start_epoch
        view_end_epoch = None
        view_date_label = now_ist.strftime("%b %d, %Y")

    active_book_meta = get_active_book_meta()
    active_book_keys = [k for k, _, _ in active_book_meta]
    active_track_book_meta = get_active_track_book_meta()
    active_track_book_keys = [k for k, _, _ in active_track_book_meta]
    default_books = {
        k: {"trades": 0, "wins": 0, "losses": 0, "wr": 0.0, "pnl": 0.0}
        for k in active_book_keys
    }
    default_track_books = {
        k: {"trades": 0, "wins": 0, "losses": 0, "wr": 0.0, "pnl": 0.0}
        for k in active_track_book_keys
    }
    default_tracks = {
        t: {"trades": 0, "wins": 0, "losses": 0, "wr": 0.0, "pnl": 0.0, "vanilla_pnl": 0.0, "mult_pnl": 0.0}
        for t in ALL_TRACKS
    }
    data = {
        "ist_time": now_ist.strftime("%H:%M:%S IST"),
        "today_date": view_date_label,
        "today_label": now_ist.strftime("%b %d, %Y"),
        "today_key": today_key,
        "selected_day": view_start_day,
        "view_start_day": view_start_day,
        "view_end_day": view_end_day,
        "is_past_day": is_past_day,
        "is_multi_day": is_multi_day,
        "scope": norm_scope,
        "track": norm_track,
        "min_available_day": today_key,
        "available_days_count": 1,
        "active_books": active_book_meta,
        "active_track_books": active_track_book_meta,
        "balance": "-- USD",
        "account_id": "DOT94806841",
        "live_today_pnl": 0.0,
        "live_today_trades": 0,
        "today_pnl": 0.0,
        "today_trades": 0,
        "today_wins": 0,
        "today_losses": 0,
        "today_wr": 0.0,
        "legacy_day_pnl": 0.0,
        "legacy_day_trades": 0,
        "rf_trades": 0,
        "rf_wins": 0,
        "rf_losses": 0,
        "rf_wr": 0.0,
        "rf_pnl": 0.0,
        "mult_trades": 0,
        "mult_wins": 0,
        "mult_losses": 0,
        "mult_wr": 0.0,
        "mult_pnl": 0.0,
        "tracks": default_tracks,
        "track_books": default_track_books,
        "track_book_assets": {k: [] for k in active_track_book_keys},
        "track_book_skipped": {k: [] for k in active_track_book_keys},
        "books": default_books,
        "book_assets": {k: [] for k in active_book_keys},
        "book_skipped": {k: [] for k in active_book_keys},
        "daily_history": [],
        "history_summary": {"days": 0, "trades": 0, "wins": 0, "losses": 0, "wr": 0.0, "net_pnl": 0.0, "retired_pnl": 0.0, "retired_trades": 0, "best_method": "-"},
        "analytics_range_label": "All Available History",
        "session_windows": [],
        "top_assets": [],
        "worst_assets": [],
        "recent_trades_total": 0,
        "eligible_asset_count": 0,
        "paused_pairs": [],
        "open_trades": [],
        "recent_trades": [],
    }

    # 1. Extract live balance directly from SQLite kv if available
    try:
        if os.path.exists(db_path):
            _conn = sqlite3.connect(db_path, timeout=5.0)
            _cur = _conn.cursor()
            # Try explicit account_balance first
            _cur.execute("SELECT value FROM kv WHERE key='account_balance'")
            _row = _cur.fetchone()
            if _row and _row[0]:
                data["balance"] = str(_row[0]).strip()
            else:
                # Fallback to persistent risk_state equity calculation
                _cur.execute("SELECT value FROM kv WHERE key LIKE 'risk_state%'")
                for _r in _cur.fetchall():
                    if _r and _r[0]:
                        s = json.loads(_r[0])
                        eq = float(s.get("day_start_equity", 0.0)) + float(s.get("realized_pnl_today", 0.0))
                        if eq > 0:
                            data["balance"] = f"{eq:,.2f} USD"
                            break
            _conn.close()
    except Exception:
        pass

    # 2. Extract live balance and account ID from recent bot logs as fallback
    try:
        log_path = "logs/bot.log"
        if os.path.exists(log_path):
            with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
                for line in reversed(f.readlines()[-250:]):
                    if data["balance"] == "-- USD" and ("balance" in line.lower() or "equity" in line.lower()):
                        m = re.search(r"(?:balance[:\s=]+|Day Equity:\s*\$?|Updated Balance:\s*\$?)\s*([0-9,]+(?:\.[0-9]+)?)", line, re.IGNORECASE)
                        if m:
                            bal_str = m.group(1).strip()
                            try:
                                bal_float = float(bal_str.replace(",", ""))
                                data["balance"] = f"{bal_float:,.2f} USD"
                            except Exception:
                                data["balance"] = bal_str if "USD" in bal_str else f"{bal_str} USD"
                    if "Authorized" in line or "Account " in line:
                        m = re.search(r"(?:Authorized.*loginid=|Account\s+)([A-Za-z0-9]+)", line)
                        if m:
                            data["account_id"] = m.group(1).strip()
                    if data["balance"] != "-- USD" and data["account_id"] != "DOT94806841":
                        break
    except Exception:
        pass

    if not os.path.exists(db_path):
        return data

    try:
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()

        # Check if trades table exists
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='trades'")
        if not cur.fetchone():
            conn.close()
            return data

        # Schema compatibility if queried before bot startup
        t_cols = {r[1] for r in cur.execute("PRAGMA table_info(trades)").fetchall()}
        if "strategy_version" not in t_cols:
            try:
                cur.execute("ALTER TABLE trades ADD COLUMN strategy_version TEXT DEFAULT 'v6'")
                conn.commit()
            except Exception:
                pass

        # 0. Earliest available date & real live today KPI (never overwritten by past selection)
        avail_row = cur.execute(
            """
            SELECT MIN(date(entry_time, 'unixepoch', '+330 minutes')) AS min_d,
                   COUNT(DISTINCT date(entry_time, 'unixepoch', '+330 minutes')) AS ndays
            FROM trades
            WHERE status = 'closed' AND pnl IS NOT NULL
              AND (date(entry_time, 'unixepoch', '+330 minutes') < ? OR entry_time >= ?)
            """,
            (today_key, today_start_epoch),
        ).fetchone()
        if avail_row and avail_row["min_d"]:
            data["min_available_day"] = str(avail_row["min_d"])
            data["available_days_count"] = max(1, int(avail_row["ndays"] or 1))

        active_placeholders = ",".join(["?"] * len(active_book_keys))
        scope_where = f"AND LOWER(COALESCE(contract_type, 'multiplier')) IN ({active_placeholders})" if (norm_scope == "active" and active_book_keys) else ""
        scope_params = tuple(active_book_keys) if (norm_scope == "active" and active_book_keys) else ()
        track_where = "AND LOWER(COALESCE(strategy_version, 'v6')) = ?" if norm_track in ("v6", "v7", "v8") else ""
        track_params = (norm_track,) if norm_track in ("v6", "v7", "v8") else ()
        filter_where = f"{scope_where} {track_where}"
        filter_params = scope_params + track_params

        live_row = cur.execute(
            f"""
            SELECT COUNT(*) AS total, SUM(COALESCE(pnl, 0.0)) AS net_pnl
            FROM trades
            WHERE status = 'closed' AND pnl IS NOT NULL AND entry_time >= ?
            {"AND LOWER(COALESCE(contract_type, 'multiplier')) IN (" + active_placeholders + ")" if active_book_keys else ""}
            """,
            (today_start_epoch, *(active_book_keys if active_book_keys else ())),
        ).fetchone()
        if live_row and live_row["total"]:
            data["live_today_trades"] = int(live_row["total"] or 0)
            data["live_today_pnl"] = round(float(live_row["net_pnl"] or 0.0), 2)

        # 1. Inspected date or date-range stats query (IST boundary; today respects SESSION_RESET_EPOCH)
        if is_past_day:
            time_where = (
                "entry_time >= ? AND entry_time < ? "
                "AND (date(entry_time, 'unixepoch', '+330 minutes') < ? OR entry_time >= ?)"
            )
            time_params = (view_start_epoch, view_end_epoch, today_key, today_start_epoch)
        else:
            time_where = "entry_time >= ?"
            time_params = (today_start_epoch,)

        q_view = f"""
            SELECT
                COUNT(*) as total,
                SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) as wins,
                SUM(CASE WHEN pnl < 0 THEN 1 ELSE 0 END) as losses,
                SUM(COALESCE(pnl, 0.0)) as net_pnl,
                SUM(CASE WHEN contract_type = 'rise_fall' THEN 1 ELSE 0 END) as rf_total,
                SUM(CASE WHEN contract_type = 'rise_fall' AND pnl > 0 THEN 1 ELSE 0 END) as rf_wins,
                SUM(CASE WHEN contract_type = 'rise_fall' AND pnl < 0 THEN 1 ELSE 0 END) as rf_losses,
                SUM(CASE WHEN contract_type = 'rise_fall' THEN COALESCE(pnl, 0.0) ELSE 0 END) as rf_pnl,
                SUM(CASE WHEN contract_type = 'multiplier' THEN 1 ELSE 0 END) as mult_total,
                SUM(CASE WHEN contract_type = 'multiplier' AND pnl > 0 THEN 1 ELSE 0 END) as mult_wins,
                SUM(CASE WHEN contract_type = 'multiplier' AND pnl < 0 THEN 1 ELSE 0 END) as mult_losses,
                SUM(CASE WHEN contract_type = 'multiplier' THEN COALESCE(pnl, 0.0) ELSE 0 END) as mult_pnl
            FROM trades
            WHERE status = 'closed' AND pnl IS NOT NULL AND {time_where} {filter_where}
        """
        row = cur.execute(q_view, time_params + filter_params).fetchone()
        if row and row['total']:
            total = int(row['total'])
            wins = int(row['wins'] or 0)
            losses = int(row['losses'] or 0)
            pnl = float(row['net_pnl'] or 0.0)
            data["today_trades"] = total
            data["today_wins"] = wins
            data["today_losses"] = losses
            data["today_pnl"] = round(pnl, 2)
            data["today_wr"] = round((wins / total * 100.0), 1) if total > 0 else 0.0

            rf_total = int(row['rf_total'] or 0)
            rf_wins = int(row['rf_wins'] or 0)
            rf_losses = int(row['rf_losses'] or 0)
            data["rf_trades"] = rf_total
            data["rf_wins"] = rf_wins
            data["rf_losses"] = rf_losses
            data["rf_pnl"] = round(float(row['rf_pnl'] or 0.0), 2)
            data["rf_wr"] = round((rf_wins / rf_total * 100.0), 1) if rf_total > 0 else 0.0

            mult_total = int(row['mult_total'] or 0)
            mult_wins = int(row['mult_wins'] or 0)
            mult_losses = int(row['mult_losses'] or 0)
            data["mult_trades"] = mult_total
            data["mult_wins"] = mult_wins
            data["mult_losses"] = mult_losses
            data["mult_pnl"] = round(float(row['mult_pnl'] or 0.0), 2)
            data["mult_wr"] = round((mult_wins / mult_total * 100.0), 1) if mult_total > 0 else 0.0

        # Per-method book breakdown & Per-track (V6 vs V7) side-by-side scoreboard
        active_set = set(active_book_keys)
        legacy_pnl = 0.0
        legacy_cnt = 0
        for b_row in cur.execute(
            f"""
            SELECT LOWER(COALESCE(strategy_version, 'v6')) AS sv,
                   LOWER(COALESCE(contract_type, 'multiplier')) AS ct,
                   COUNT(*) as total,
                   SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) as wins,
                   SUM(CASE WHEN pnl < 0 THEN 1 ELSE 0 END) as losses,
                   SUM(COALESCE(pnl, 0.0)) as net_pnl
            FROM trades WHERE status = 'closed' AND pnl IS NOT NULL AND {time_where} {track_where}
            GROUP BY sv, ct
            """,
            time_params + track_params,
        ).fetchall():
            sv_k = str(b_row["sv"] or "v6").lower()
            b_key = str(b_row["ct"] or "multiplier").lower()
            b_net = round(float(b_row["net_pnl"] or 0.0), 2)
            t_cnt = int(b_row["total"] or 0)
            w_cnt = int(b_row["wins"] or 0)
            l_cnt = int(b_row["losses"] or 0)
            if b_key not in active_set:
                legacy_pnl = round(legacy_pnl + b_net, 2)
                legacy_cnt += t_cnt
                continue
            cur_b = data["books"].setdefault(b_key, {"trades": 0, "wins": 0, "losses": 0, "wr": 0.0, "pnl": 0.0})
            cur_b["trades"] += t_cnt
            cur_b["wins"] += w_cnt
            cur_b["losses"] += l_cnt
            cur_b["pnl"] = round(cur_b["pnl"] + b_net, 2)
            cur_b["wr"] = round((cur_b["wins"] / cur_b["trades"] * 100.0), 1) if cur_b["trades"] > 0 else 0.0

            tb_k = f"{sv_k}:{b_key}"
            if tb_k in data["track_books"]:
                data["track_books"][tb_k] = {
                    "trades": t_cnt, "wins": w_cnt, "losses": l_cnt,
                    "wr": round((w_cnt / t_cnt * 100.0), 1) if t_cnt > 0 else 0.0,
                    "pnl": b_net,
                }
        data["legacy_day_pnl"] = legacy_pnl
        data["legacy_day_trades"] = legacy_cnt

        # Unfiltered by ?track so Live & History can always compare V6 vs V7 totals side-by-side
        for t_row in cur.execute(
            f"""
            SELECT LOWER(COALESCE(strategy_version, 'v6')) AS sv,
                   COUNT(*) AS total,
                   SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) AS wins,
                   SUM(CASE WHEN pnl < 0 THEN 1 ELSE 0 END) AS losses,
                   SUM(COALESCE(pnl, 0.0)) AS net_pnl,
                   SUM(CASE WHEN contract_type = 'vanilla' THEN COALESCE(pnl, 0.0) ELSE 0.0 END) AS v_pnl,
                   SUM(CASE WHEN contract_type = 'multiplier' THEN COALESCE(pnl, 0.0) ELSE 0.0 END) AS m_pnl
            FROM trades WHERE status = 'closed' AND pnl IS NOT NULL AND {time_where} {scope_where}
            GROUP BY sv
            """,
            time_params + scope_params,
        ).fetchall():
            sv_k = str(t_row["sv"] or "v6").lower()
            if sv_k in data["tracks"]:
                tt = int(t_row["total"] or 0)
                tw = int(t_row["wins"] or 0)
                tl = int(t_row["losses"] or 0)
                data["tracks"][sv_k] = {
                    "trades": tt, "wins": tw, "losses": tl,
                    "wr": round((tw / tt * 100.0), 1) if tt > 0 else 0.0,
                    "pnl": round(float(t_row["net_pnl"] or 0.0), 2),
                    "vanilla_pnl": round(float(t_row["v_pnl"] or 0.0), 2),
                    "mult_pnl": round(float(t_row["m_pnl"] or 0.0), 2),
                }

        # Option A Past Days Analytics: follows chosen range when inspecting past/range, or all available days on Today Live
        if is_past_day:
            ana_where = time_where
            ana_params = time_params
            data["analytics_range_label"] = view_date_label
        else:
            ana_where = "(date(entry_time, 'unixepoch', '+330 minutes') < ? OR entry_time >= ?)"
            ana_params = (today_key, today_start_epoch)
            try:
                min_lbl = datetime.strptime(data["min_available_day"], "%Y-%m-%d").strftime("%b %d")
                data["analytics_range_label"] = f"{min_lbl} – {now_ist.strftime('%b %d')} (All Synced)"
            except Exception:
                data["analytics_range_label"] = "All Available History"

        hist_rows = cur.execute(
            f"""
            SELECT
                date(entry_time, 'unixepoch', '+330 minutes') AS day_ist,
                COUNT(*) AS total_all,
                SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) AS wins_all,
                SUM(CASE WHEN pnl < 0 THEN 1 ELSE 0 END) AS losses_all,
                SUM(COALESCE(pnl, 0.0)) AS net_all,
                SUM(CASE WHEN LOWER(COALESCE(contract_type, 'multiplier')) IN ({active_placeholders}) THEN 1 ELSE 0 END) AS total_act,
                SUM(CASE WHEN LOWER(COALESCE(contract_type, 'multiplier')) IN ({active_placeholders}) AND pnl > 0 THEN 1 ELSE 0 END) AS wins_act,
                SUM(CASE WHEN LOWER(COALESCE(contract_type, 'multiplier')) IN ({active_placeholders}) AND pnl < 0 THEN 1 ELSE 0 END) AS losses_act,
                SUM(CASE WHEN LOWER(COALESCE(contract_type, 'multiplier')) IN ({active_placeholders}) THEN COALESCE(pnl, 0.0) ELSE 0.0 END) AS net_act,
                SUM(CASE WHEN contract_type = 'vanilla' THEN COALESCE(pnl, 0.0) ELSE 0.0 END) AS vanilla_pnl,
                SUM(CASE WHEN contract_type = 'multiplier' THEN COALESCE(pnl, 0.0) ELSE 0.0 END) AS mult_pnl,
                SUM(CASE WHEN LOWER(COALESCE(contract_type, 'multiplier')) NOT IN ({active_placeholders}) THEN 1 ELSE 0 END) AS ret_cnt,
                SUM(CASE WHEN LOWER(COALESCE(contract_type, 'multiplier')) NOT IN ({active_placeholders}) THEN COALESCE(pnl, 0.0) ELSE 0.0 END) AS ret_pnl
            FROM trades
            WHERE status = 'closed' AND pnl IS NOT NULL AND {ana_where} {track_where}
            GROUP BY day_ist
            ORDER BY day_ist DESC
            LIMIT 31
            """,
            (*active_book_keys, *active_book_keys, *active_book_keys, *active_book_keys, *active_book_keys, *active_book_keys, *ana_params, *track_params),
        ).fetchall()

        daily_history = []
        h_trades = h_wins = h_losses = r_cnt_sum = 0
        h_pnl = r_pnl_sum = v_sum = m_sum = 0.0
        for hr in hist_rows:
            d_iso = str(hr["day_ist"] or "")
            if not d_iso:
                continue
            try:
                d_lbl = datetime.strptime(d_iso, "%Y-%m-%d").strftime("%b %d")
            except ValueError:
                d_lbl = d_iso
            use_all = (norm_scope == "all")
            t_n = int((hr["total_all"] if use_all else hr["total_act"]) or 0)
            w_n = int((hr["wins_all"] if use_all else hr["wins_act"]) or 0)
            l_n = int((hr["losses_all"] if use_all else hr["losses_act"]) or 0)
            n_pnl = round(float((hr["net_all"] if use_all else hr["net_act"]) or 0.0), 2)
            all_pnl = round(float(hr["net_all"] or 0.0), 2)
            act_pnl = round(float(hr["net_act"] or 0.0), 2)
            v_pnl = round(float(hr["vanilla_pnl"] or 0.0), 2)
            m_pnl = round(float(hr["mult_pnl"] or 0.0), 2)
            o_pnl = round(float(hr["ret_pnl"] or 0.0), 2)
            o_cnt = int(hr["ret_cnt"] or 0)
            daily_history.append({
                "day_iso": d_iso,
                "label": d_lbl,
                "is_today": d_iso == today_key,
                "trades": t_n,
                "total_all_trades": int(hr["total_all"] or 0),
                "wins": w_n,
                "losses": l_n,
                "wr": round((w_n / t_n * 100.0), 1) if t_n > 0 else 0.0,
                "net_pnl": n_pnl,
                "active_pnl": act_pnl,
                "all_pnl": all_pnl,
                "vanilla_pnl": v_pnl,
                "mult_pnl": m_pnl,
                "other_pnl": o_pnl,
                "other_trades": o_cnt,
            })
            h_trades += t_n
            h_wins += w_n
            h_losses += l_n
            h_pnl += n_pnl
            v_sum += v_pnl
            m_sum += m_pnl
            r_cnt_sum += o_cnt
            r_pnl_sum += o_pnl

        best_m = "Vanillas" if v_sum >= m_sum else "Multiplier"
        best_m_val = v_sum if v_sum >= m_sum else m_sum
        data["daily_history"] = daily_history
        data["history_summary"] = {
            "days": len(daily_history),
            "trades": h_trades,
            "wins": h_wins,
            "losses": h_losses,
            "wr": round((h_wins / h_trades * 100.0), 1) if h_trades > 0 else 0.0,
            "net_pnl": round(h_pnl, 2),
            "retired_pnl": round(r_pnl_sum, 2),
            "retired_trades": r_cnt_sum,
            "best_method": best_m,
            "best_method_pnl": round(best_m_val, 2),
        }

        # IST Session breakdown across analytics window (00-06, 06-12, 12-18, 18-24)
        sess_buckets = {
            "18-24": {"label": "🌙 18–24 IST", "trades": 0, "wins": 0, "pnl": 0.0},
            "00-06": {"label": "🌃 00–06 IST", "trades": 0, "wins": 0, "pnl": 0.0},
            "06-12": {"label": "🌅 06–12 IST", "trades": 0, "wins": 0, "pnl": 0.0},
            "12-18": {"label": "☀️ 12–18 IST", "trades": 0, "wins": 0, "pnl": 0.0},
        }
        for s_row in cur.execute(
            f"""
            SELECT CAST(strftime('%H', entry_time, 'unixepoch', '+330 minutes') AS INTEGER) AS hr_ist,
                   COUNT(*) AS total,
                   SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) AS wins,
                   SUM(COALESCE(pnl, 0.0)) AS net_pnl
            FROM trades
            WHERE status = 'closed' AND pnl IS NOT NULL AND {ana_where} {filter_where}
            GROUP BY hr_ist
            """,
            ana_params + filter_params,
        ).fetchall():
            hr_i = int(s_row["hr_ist"] or 0)
            sk = "00-06" if hr_i < 6 else ("06-12" if hr_i < 12 else ("12-18" if hr_i < 18 else "18-24"))
            sess_buckets[sk]["trades"] += int(s_row["total"] or 0)
            sess_buckets[sk]["wins"] += int(s_row["wins"] or 0)
            sess_buckets[sk]["pnl"] = round(sess_buckets[sk]["pnl"] + float(s_row["net_pnl"] or 0.0), 2)
        sess_list = []
        for sk in ("18-24", "00-06", "06-12", "12-18"):
            sb = sess_buckets[sk]
            sb["key"] = sk
            sb["wr"] = round((sb["wins"] / sb["trades"] * 100.0), 1) if sb["trades"] > 0 else 0.0
            sess_list.append(sb)
        data["session_windows"] = sess_list

        # Top & Bottom Assets across analytics window
        sym_perf = []
        for sp in cur.execute(
            f"""
            SELECT symbol, contract_type,
                   COUNT(*) AS total,
                   SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) AS wins,
                   SUM(COALESCE(pnl, 0.0)) AS net_pnl
            FROM trades
            WHERE status = 'closed' AND pnl IS NOT NULL AND {ana_where} {filter_where}
            GROUP BY symbol, contract_type
            ORDER BY net_pnl DESC
            """,
            ana_params + filter_params,
        ).fetchall():
            sym_perf.append({
                "symbol": str(sp["symbol"] or ""),
                "book": str(sp["contract_type"] or ""),
                "trades": int(sp["total"] or 0),
                "wins": int(sp["wins"] or 0),
                "pnl": round(float(sp["net_pnl"] or 0.0), 2),
            })
        data["top_assets"] = [a for a in sym_perf[:3] if a["pnl"] > 0]
        data["worst_assets"] = [a for a in reversed(sym_perf[-2:]) if a["pnl"] < 0]

        # Load arena capabilities, paused pairs & 3-tier Adaptive Bench states from kv
        arena_caps = {}
        paused_set = set()
        adaptive_bench = {}
        live_scan_status = {}
        for kv_row in cur.execute(
            "SELECT key, value FROM kv WHERE key IN ('arena_capabilities', 'paused_pairs', 'live_scan_status') OR key LIKE 'adaptive_bench:%'"
        ).fetchall():
            if kv_row["key"] == "arena_capabilities" and kv_row["value"]:
                arena_caps = json.loads(kv_row["value"])
            elif kv_row["key"] == "paused_pairs" and kv_row["value"]:
                paused_set = set(json.loads(kv_row["value"]))
            elif kv_row["key"] == "live_scan_status" and kv_row["value"]:
                live_scan_status = json.loads(kv_row["value"])
            elif kv_row["key"].startswith("adaptive_bench:") and kv_row["value"]:
                adaptive_bench[kv_row["key"].split(":", 1)[1]] = json.loads(kv_row["value"])
        data["paused_pairs"] = sorted(paused_set)

        # Per-(track, book, symbol) stats & legacy (book, symbol) stats for selected day
        pair_stats = {}
        track_pair_stats = {}
        for p_row in cur.execute(
            f"""
            SELECT LOWER(COALESCE(strategy_version, 'v6')) AS sv,
                   LOWER(COALESCE(contract_type, 'multiplier')) AS contract_type,
                   symbol,
                   COUNT(*) as total,
                   SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) as wins,
                   SUM(CASE WHEN pnl < 0 THEN 1 ELSE 0 END) as losses,
                   SUM(COALESCE(pnl, 0.0)) as net_pnl,
                   AVG(CASE WHEN pnl > 0 THEN pnl ELSE NULL END) as avg_win,
                   AVG(CASE WHEN pnl < 0 THEN pnl ELSE NULL END) as avg_loss
            FROM trades WHERE status = 'closed' AND pnl IS NOT NULL AND {time_where}
            GROUP BY sv, contract_type, symbol
            """,
            time_params,
        ).fetchall():
            sv_k = str(p_row["sv"] or "v6").lower()
            bt = str(p_row["contract_type"] or "multiplier").lower()
            sym = str(p_row["symbol"] or "")
            rec_st = {
                "trades": int(p_row["total"] or 0),
                "wins": int(p_row["wins"] or 0),
                "losses": int(p_row["losses"] or 0),
                "net_pnl": round(float(p_row["net_pnl"] or 0.0), 2),
                "avg_win": float(p_row["avg_win"] or 0.0),
                "avg_loss": float(p_row["avg_loss"] or 0.0),
            }
            track_pair_stats[(f"{sv_k}:{bt}", sym)] = rec_st
            prev_st = pair_stats.get((bt, sym))
            if not prev_st:
                pair_stats[(bt, sym)] = dict(rec_st)
            else:
                tot_w = prev_st["wins"] + rec_st["wins"]
                tot_l = prev_st["losses"] + rec_st["losses"]
                prev_st["trades"] += rec_st["trades"]
                prev_st["wins"] = tot_w
                prev_st["losses"] = tot_l
                prev_st["net_pnl"] = round(prev_st["net_pnl"] + rec_st["net_pnl"], 2)

        def _build_asset_rows(cap_key: str, base_key: str, stats_dict: dict, use_prefix: bool):
            cap_map = arena_caps.get(cap_key) or (arena_caps.get(base_key, {}) if cap_key != base_key else {})
            all_syms = set(cap_map.keys()) | {s for (bt, s) in stats_dict if bt == cap_key}
            rows_list = []
            skipped_list = []
            for sym in sorted(all_syms):
                rec = cap_map.get(sym, {"symbol": sym, "asset_class": "-", "eligible": True, "reason": "", "info": ""})
                st = stats_dict.get((cap_key, sym), {"trades": 0, "wins": 0, "losses": 0, "net_pnl": 0.0, "avg_win": 0.0, "avg_loss": 0.0})
                if not rec.get("eligible", True) and st["trades"] == 0:
                    skipped_list.append(f"{sym} ({rec.get('reason', 'unsupported')})")
                    continue
                if rec.get("eligible", True):
                    seen_eligible_syms.add(sym)
                t_cnt = st["trades"]
                w_cnt = st["wins"]
                wr = round((w_cnt / t_cnt * 100.0), 1) if t_cnt > 0 else 0.0
                pair_id = f"{cap_key}:{sym}"
                b_rec = (adaptive_bench.get(cap_key) or adaptive_bench.get(base_key) or {}).get(sym, {})
                b_mode = str(b_rec.get("mode") or "active")
                gate_detail = ""
                if pair_id in paused_set or f"{base_key}:{sym}" in paused_set:
                    gate_state = "paused"
                elif b_mode == "cooldown" and float(b_rec.get("until") or 0.0) > time.time():
                    rem_m = max(1, int((float(b_rec.get("until") or 0.0) - time.time() + 59) // 60))
                    gate_state = "cooldown"
                    gate_detail = f"{rem_m}m"
                elif b_mode == "day_bench" and b_rec.get("day") == now_ist.strftime("%Y-%m-%d"):
                    gate_state = "day_bench"
                elif b_mode == "shadow":
                    gate_state = "shadow"
                elif st["net_pnl"] <= -1.00 or (st["net_pnl"] < -0.30 and t_cnt >= 3 and wr < 40.0):
                    gate_state = "benched"
                else:
                    gate_state = "active"
                scan_rec = live_scan_status.get(pair_id) or {}
                scan_note = ""
                if scan_rec.get("msg"):
                    s_ts = float(scan_rec.get("ts") or 0.0)
                    t_lbl = datetime.fromtimestamp(s_ts, tz=now_ist.tzinfo).strftime("%H:%M") if s_ts > 0 else ""
                    scan_note = f"{scan_rec['msg']} ({t_lbl} IST)" if t_lbl else str(scan_rec["msg"])
                rows_list.append({
                    "symbol": sym,
                    "asset_class": rec.get("asset_class", "-"),
                    "info": rec.get("info", ""),
                    "scan_note": scan_note,
                    "trades": t_cnt,
                    "wins": w_cnt,
                    "losses": st["losses"],
                    "wr": wr,
                    "avg_win": st["avg_win"],
                    "avg_loss": st["avg_loss"],
                    "net_pnl": st["net_pnl"],
                    "gate_state": gate_state,
                    "gate_detail": gate_detail,
                    "paused": (pair_id in paused_set) or (f"{base_key}:{sym}" in paused_set),
                })
            rows_list.sort(key=lambda r: (r["net_pnl"], r["trades"], r["wins"]), reverse=True)
            return rows_list, skipped_list

        seen_eligible_syms = set()
        for tb_key, _, _ in active_track_book_meta:
            _, base_k = tb_key.split(":", 1)
            t_rows, t_skip = _build_asset_rows(tb_key, base_k, track_pair_stats, use_prefix=True)
            data["track_book_assets"][tb_key] = t_rows
            data["track_book_skipped"][tb_key] = t_skip
        for b_key, _, _ in active_book_meta:
            b_rows, b_skip = _build_asset_rows(b_key, b_key, pair_stats, use_prefix=False)
            data["book_assets"][b_key] = b_rows
            data["book_skipped"][b_key] = b_skip
        data["eligible_asset_count"] = len(seen_eligible_syms)

        # 2. Open Trades query (all active open broker contracts from last 7d; reconciled on startup & 45s loop)
        q_open = "SELECT * FROM trades WHERE (status = 'open' OR pnl IS NULL) AND entry_time >= ? ORDER BY id DESC LIMIT 50"
        open_rows = cur.execute(q_open, (time.time() - 7 * 86400,)).fetchall()
        open_list = []
        for r in open_rows:
            d = dict(r)
            d["strategy_version"] = str(d.get("strategy_version") or "v6").lower()
            etime = d.get("entry_time") or time.time()
            d["duration_sec"] = int(time.time() - etime)
            d["time_str"] = datetime.fromtimestamp(etime, tz=IST).strftime("%H:%M:%S")
            open_list.append(d)
        data["open_trades"] = open_list

        # 3. Selected date/range Trades Query (respects scope + engine track filter; bounded at 250 latest rows for snappy UI)
        cnt_row = cur.execute(
            f"SELECT COUNT(*) AS c FROM trades WHERE {time_where} {filter_where}",
            time_params + filter_params,
        ).fetchone()
        data["recent_trades_total"] = int(cnt_row["c"] or 0) if cnt_row else 0

        q_view_trades = f"""
            SELECT * FROM trades
            WHERE {time_where} {filter_where}
            ORDER BY entry_time DESC, id DESC
            LIMIT 250
        """
        today_rows = cur.execute(q_view_trades, time_params + filter_params).fetchall()
        today_list = []
        t_fmt = "%m-%d %H:%M:%S" if is_multi_day else "%H:%M:%S"
        for r in today_rows:
            d = dict(r)
            d["strategy_version"] = str(d.get("strategy_version") or "v6").lower()
            etime = d.get("entry_time") or time.time()
            d["time_str"] = datetime.fromtimestamp(etime, tz=IST).strftime(t_fmt)
            today_list.append(d)
        data["recent_trades"] = today_list

        conn.close()
    except Exception as exc:
        data["error"] = str(exc)

    return data

def keep_alive_heartbeat():
    """Pings the web service every 8 minutes to prevent Render free tier from hibernating overnight."""
    app_url = os.environ.get("RENDER_EXTERNAL_URL", "https://claude-trading-bot-kc7x.onrender.com")
    time.sleep(30)
    while True:
        try:
            req = urllib.request.Request(f"{app_url}/?api=status", headers={"User-Agent": "RenderKeepAlive/1.0"})
            with urllib.request.urlopen(req, timeout=15) as res:
                _ = res.read(100)
            log.debug("Keep-alive heartbeat sent to %s", app_url)
        except Exception as exc:
            log.debug("Keep-alive heartbeat notice: %s", exc)
        time.sleep(480) # 8 minutes

# Start bot initially with supervisor watchdog (single launcher)
if __name__ == "__main__":
    # Do not auto-start bot on import when run under gunicorn or external web servers
    if os.environ.get("WERKZEUG_RUN_MAIN") == "true" or not os.environ.get("GUNICORN_WORKER"):
        start_bot_process(active_mode)
        threading.Thread(target=bot_supervisor, daemon=True).start()
        threading.Thread(target=keep_alive_heartbeat, daemon=True).start()

# Web Server (Listens on Render $PORT or standard 7860/10000)
port = int(os.environ.get("PORT", 7860))

try:
    import gradio as gr

    with gr.Blocks(title="Deriv Trading Bot") as demo:
        gr.Markdown("# 🚀 Deriv Autonomous Trading Bot (Live Controller)")
        with gr.Row():
            mode_dropdown = gr.Dropdown(
                choices=["rise_fall", "multiplier", "hybrid"],
                value=active_mode,
                label="Active Trading Mode"
            )
            switch_btn = gr.Button("⚡ Switch Mode & Restart Bot", variant="primary")
            refresh_btn = gr.Button("🔄 Refresh Live Feed")

        status_text = gr.Textbox(
            value=f"🟢 Engine Active in [{active_mode.upper()}] Mode",
            label="System Status",
            interactive=False
        )

        with gr.Tab("Live Console Logs"):
            log_output = gr.Code(value=get_recent_logs, label="Recent bot.log Output", language="shell", every=10)

        switch_btn.click(fn=start_bot_process, inputs=[mode_dropdown], outputs=[status_text])
        refresh_btn.click(fn=lambda: f"🟢 Active [{active_mode.upper()}] | Refreshed: {time.strftime('%H:%M:%S')}", outputs=[status_text])

    if __name__ == "__main__":
        demo.queue().launch(server_name="0.0.0.0", server_port=port)

except ImportError:
    # Fallback HTTP server when Gradio is not installed (e.g. Render)
    from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

    class StatusHandler(BaseHTTPRequestHandler):
        timeout = 10

        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-type", "text/html; charset=utf-8")
            self.end_headers()

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)

            # Fast response for mobile browser probe requests (avoids heavy DB/log read)
            if parsed.path in ("/favicon.ico", "/apple-touch-icon.png", "/apple-touch-icon-precomposed.png", "/robots.txt"):
                self.send_response(204)
                self.end_headers()
                return

            query = urllib.parse.parse_qs(parsed.query)

            # API Endpoints
            if "api" in query:
                endpoint = query["api"][0]
                if endpoint == "trades":
                    self.send_response(200)
                    self.send_header("Content-type", "application/json")
                    self.end_headers()
                    db_path = "data/bot_memory.sqlite3"
                    trades_data = []
                    if os.path.exists(db_path):
                        try:
                            conn = sqlite3.connect(db_path)
                            conn.row_factory = sqlite3.Row
                            cur = conn.cursor()
                            rows = cur.execute("SELECT * FROM trades ORDER BY id ASC").fetchall()
                            trades_data = [dict(r) for r in rows]
                            conn.close()
                        except Exception as e:
                            trades_data = [{"error": str(e)}]
                    self.wfile.write(json.dumps(trades_data).encode("utf-8"))
                    return

                elif endpoint == "status":
                    self.send_response(200)
                    self.send_header("Content-type", "application/json")
                    self.end_headers()
                    d = get_dashboard_data()
                    is_running = bot_process is not None and bot_process.poll() is None
                    status_info = {
                        "status": "running" if is_running else "stopped",
                        "mode": active_mode,
                        "tracks": active_tracks,
                        "pid": bot_process.pid if is_running else None,
                        "balance": d.get("balance"),
                        "today_pnl": d.get("today_pnl"),
                        "today_trades": d.get("today_trades"),
                        "today_wr": d.get("today_wr"),
                        "open_positions": len(d.get("open_trades", [])),
                        "timemachine": "active (5,000 replays, 55% hurdle)"
                    }
                    self.wfile.write(json.dumps(status_info, indent=2).encode("utf-8"))
                    return

                elif endpoint == "logs":
                    self.send_response(200)
                    self.send_header("Content-type", "text/plain; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(get_recent_logs(200).encode("utf-8"))
                    return

                elif endpoint == "download_db":
                    db_path = "data/bot_memory.sqlite3"
                    if os.path.exists(db_path):
                        import tempfile
                        tmp_fd, tmp_bak = tempfile.mkstemp(suffix=".sqlite3")
                        os.close(tmp_fd)
                        try:
                            src = sqlite3.connect(db_path, timeout=10.0)
                            dst = sqlite3.connect(tmp_bak)
                            src.backup(dst)
                            dst.close()
                            src.close()
                            with open(tmp_bak, "rb") as f:
                                payload = f.read()
                        finally:
                            if os.path.exists(tmp_bak):
                                os.remove(tmp_bak)
                        self.send_response(200)
                        self.send_header("Content-type", "application/octet-stream")
                        self.send_header("Content-Disposition", 'attachment; filename="bot_memory_live.sqlite3"')
                        self.end_headers()
                        self.wfile.write(payload)
                    else:
                        self.send_response(404)
                        self.end_headers()
                        self.wfile.write(b"Database file not found.")
                    return

            # Handle 1-click mode/track switch or pair toggle with 302 redirect (prevents reset on refresh)
            if "mode" in query or "tracks" in query:
                req_mode = query.get("mode", [active_mode])[0].lower()
                req_tracks = query.get("tracks", [active_tracks])[0].lower()
                if req_mode in ("arena", "multiplier"):
                    start_bot_process(req_mode, tracks=req_tracks)
                elif "tracks" in query:
                    start_bot_process(active_mode, tracks=req_tracks)
                self.send_response(302)
                self.send_header("Location", "/")
                self.end_headers()
                return

            if "toggle_pair" in query:
                pair_key = query["toggle_pair"][0]
                tab_q = query.get("tab", ["v7:multiplier"])[0]
                day_q = query.get("day", [""])[0]
                s_q = query.get("start", [""])[0]
                e_q = query.get("end", [""])[0]
                sc_q = query.get("scope", [""])[0]
                tr_q = query.get("track", [""])[0]
                view_q = query.get("view", [""])[0]
                _toggle_paused_pair(pair_key)
                self.send_response(302)
                params_q = [f"tab={tab_q}"]
                if s_q: params_q.append(f"start={s_q}")
                if e_q: params_q.append(f"end={e_q}")
                if day_q and not s_q: params_q.append(f"day={day_q}")
                if sc_q: params_q.append(f"scope={sc_q}")
                if tr_q: params_q.append(f"track={tr_q}")
                base_p = "/history" if (parsed.path == "/history" or view_q == "history" or s_q or day_q) else "/"
                self.send_header("Location", f"{base_p}?" + "&".join(params_q))
                self.end_headers()
                return

            msg = ""
            is_history_page = (
                parsed.path == "/history"
                or query.get("view", [""])[0].strip().lower() == "history"
                or bool(query.get("day", [""])[0].strip() or query.get("start", [""])[0].strip() or query.get("end", [""])[0].strip())
            )
            active_track_meta = get_active_track_book_meta("v6,v7,v8" if is_history_page else active_tracks)
            valid_tabs = {k for k, _, _ in active_track_meta}
            raw_tab = query.get("tab", ["v7:multiplier"])[0].lower()
            if raw_tab in ("multiplier", "vanilla"):
                raw_tab = f"v7:{raw_tab}" if f"v7:{raw_tab}" in valid_tabs else f"v6:{raw_tab}"
            selected_tab = raw_tab if raw_tab in valid_tabs else (
                "v7:multiplier" if "v7:multiplier" in valid_tabs else active_track_meta[0][0]
            )
            requested_day = query.get("day", [""])[0].strip()
            requested_start = query.get("start", [""])[0].strip()
            requested_end = query.get("end", [""])[0].strip()
            requested_scope = query.get("scope", ["active"])[0].strip().lower()
            requested_track = query.get("track", ["all"])[0].strip().lower()
            if requested_track not in ("all", "v6", "v7", "v8"):
                requested_track = "all"
            if is_history_page and requested_track in ("v6", "v7", "v8"):
                active_track_meta = get_active_track_book_meta(requested_track)
                valid_tabs = {k for k, _, _ in active_track_meta}
                if selected_tab not in valid_tabs:
                    selected_tab = (
                        f"{requested_track}:multiplier"
                        if f"{requested_track}:multiplier" in valid_tabs
                        else active_track_meta[0][0]
                    )

            # When opening /history directly without explicit dates, load all synced past days cleanly
            if is_history_page and not requested_day and not requested_start and not requested_end:
                _probe = get_dashboard_data(scope=requested_scope, track=requested_track)
                requested_start = _probe.get("min_available_day") or _probe.get("today_key")
                requested_end = _probe.get("today_key")

            self.send_response(200)
            self.send_header("Content-type", "text/html; charset=utf-8")
            self.end_headers()

            # Live page strictly evaluates Today Live; History page evaluates selected date/range & track filter
            if is_history_page:
                d = get_dashboard_data(
                    selected_day=requested_day,
                    start_day=requested_start,
                    end_day=requested_end,
                    scope=requested_scope,
                    track=requested_track,
                )
            else:
                d = get_dashboard_data(scope="active", track="all")
            norm_scope = d.get("scope", "active")
            norm_track = d.get("track", "all")
            logs = get_recent_logs(50)
            is_running = bot_process is not None and bot_process.poll() is None
            pid = bot_process.pid if is_running else "N/A"

            def _build_url(tab=None, start=None, end=None, scope_val=None, track_val=None):
                qs = [
                    f"tab={tab or selected_tab}",
                    f"scope={scope_val or norm_scope}",
                    f"track={track_val or norm_track}",
                ]
                if start:
                    qs.append(f"start={start}")
                if end:
                    qs.append(f"end={end}")
                return "/history?" + "&".join(qs)

            # Color helpers with proper negative sign preservation
            pnl_val = d['today_pnl']
            pnl_class = "green" if pnl_val > 0 else ("red" if pnl_val < 0 else "neutral")
            pnl_sign = "+" if pnl_val > 0 else ("-" if pnl_val < 0 else "")

            rf_pnl_val = d['rf_pnl']
            rf_pnl_class = "green" if rf_pnl_val > 0 else ("red" if rf_pnl_val < 0 else "neutral")
            rf_pnl_sign = "+" if rf_pnl_val > 0 else ("-" if rf_pnl_val < 0 else "")

            m_pnl_val = d['mult_pnl']
            m_pnl_class = "green" if m_pnl_val > 0 else ("red" if m_pnl_val < 0 else "neutral")
            m_pnl_sign = "+" if m_pnl_val > 0 else ("-" if m_pnl_val < 0 else "")

            # Active Open Positions Block
            open_v6 = sum(1 for o in d['open_trades'] if str(o.get("strategy_version") or "v6").lower() == "v6")
            open_v7 = sum(1 for o in d['open_trades'] if str(o.get("strategy_version") or "v6").lower() == "v7")
            open_v8 = sum(1 for o in d['open_trades'] if str(o.get("strategy_version") or "v6").lower() == "v8")
            open_html = ""
            if d['open_trades']:
                open_rows = ""
                for o in d['open_trades']:
                    sym = o.get("symbol", "UNKNOWN")
                    ctype = str(o.get("contract_type", "multiplier")).upper()
                    sv_tr = str(o.get("strategy_version") or "v6").lower()
                    sv_badge = "<span class='badge badge-v8'>🟩 V8</span>" if sv_tr == "v8" else ("<span class='badge badge-v7'>🟪 V7</span>" if sv_tr == "v7" else "<span class='badge badge-v6'>🟦 V6</span>")
                    dir_str = str(o.get("direction", "long")).upper()
                    dir_badge = f"<span class='badge badge-long'>🟢 {dir_str}</span>" if "LONG" in dir_str or "CALL" in dir_str else f"<span class='badge badge-short'>🔴 {dir_str}</span>"
                    stake = float(o.get("stake") or 1.0)
                    eprice = float(o.get("entry_price") or 0.0)
                    dur_s = o.get("duration_sec", 0)
                    mins, secs = divmod(dur_s, 60)
                    time_held = f"{mins}m {secs:02d}s"
                    cid = o.get("contract_id") or o.get("id")

                    open_rows += f"""
                    <tr>
                        <td><code>#{cid}</code></td>
                        <td>{sv_badge}</td>
                        <td><b>{sym}</b></td>
                        <td><span class='badge badge-ctype'>{ctype}</span></td>
                        <td>{dir_badge}</td>
                        <td>${stake:.2f}</td>
                        <td>{eprice:.4f}</td>
                        <td><span class='badge badge-time'>⏱️ {time_held}</span></td>
                        <td><span class='badge badge-active pulse'>ACTIVE RUNNER</span></td>
                    </tr>
                    """
                open_html = f"""
                <div class='card section-card open-trades-card'>
                    <div class='card-header'>
                        <div class='flex-row'>
                            <span class='live-dot pulse'></span>
                            <h3>🔴 LIVE RUNNING TRADES ({len(d['open_trades'])})</h3>
                        </div>
                        <span class='sub-label'>Real-time tick tracking across 🟦 V6 ({open_v6}) • 🟪 V7 ({open_v7}) • 🟩 V8 ({open_v8})</span>
                    </div>
                    <div class='table-responsive'>
                        <table class='data-table'>
                            <thead>
                                <tr>
                                    <th>Contract ID</th>
                                    <th>Engine</th>
                                    <th>Symbol</th>
                                    <th>Book</th>
                                    <th>Direction</th>
                                    <th>Stake</th>
                                    <th>Entry Price</th>
                                    <th>Duration</th>
                                    <th>Status</th>
                                </tr>
                            </thead>
                            <tbody>
                                {open_rows}
                            </tbody>
                        </table>
                    </div>
                </div>
                """
            else:
                open_html = f"""
                <div class='card section-card open-idle-card'>
                    <div class='idle-flex'>
                        <span class='idle-icon'>⚡</span>
                        <div>
                            <b>No active open contracts right now.</b>
                            <span class='sub-label'>Parallel 🟦 V6 + 🟪 V7 + 🟩 V8 engines actively scanning {d.get('eligible_asset_count') or 15} markets on closed candles...</span>
                        </div>
                    </div>
                </div>
                """

            # Recent Trades Rows
            recent_rows = ""
            v6_row_cnt = v7_row_cnt = v8_row_cnt = 0
            if d['recent_trades']:
                total_today = len(d['recent_trades'])
                for idx, r in enumerate(d['recent_trades']):
                    seq_num = total_today - idx
                    cid = r.get("contract_id") or r.get("id")
                    cid_tag = f"<span style='font-size:10px;color:#64748b;display:block;'>#{cid}</span>"
                    t_str = r.get("time_str", "")
                    sym = r.get("symbol", "")
                    sv_tr = str(r.get("strategy_version") or "v6").lower()
                    if sv_tr == "v8":
                        v8_row_cnt += 1
                        sv_badge = "<span class='badge badge-v8'>🟩 V8</span>"
                    elif sv_tr == "v7":
                        v7_row_cnt += 1
                        sv_badge = "<span class='badge badge-v7'>🟪 V7</span>"
                    else:
                        v6_row_cnt += 1
                        sv_badge = "<span class='badge badge-v6'>🟦 V6</span>"
                    ctype = str(r.get("contract_type", "")).upper()
                    dir_str = str(r.get("direction", "")).upper()
                    dir_badge = f"<span class='badge badge-long'>🟢 {dir_str}</span>" if "LONG" in dir_str or "CALL" in dir_str else f"<span class='badge badge-short'>🔴 {dir_str}</span>"
                    pnl_raw = r.get("pnl")
                    score_val = r.get("score")
                    score_badge = f"<span class='badge badge-score'>{score_val:.1f}</span>" if score_val is not None else "-"
                    regime = r.get("regime") or "-"

                    val = float(pnl_raw) if pnl_raw is not None else 0.0
                    outcome = "win" if val > 0 else ("loss" if val < 0 else "open")
                    book_type = str(r.get("contract_type") or "").lower()
                    if not book_type:
                        book_type = "rise_fall" if ("CALL" in ctype or "PUT" in ctype) else "multiplier"
                    tb_attr = f"{sv_tr}:{book_type}"

                    if pnl_raw is not None:
                        res_pnl = f"<span class='pnl-pill {'pnl-win' if val > 0 else 'pnl-loss'}'>{'+' if val > 0 else ''}${val:.2f}</span>"
                        res_status = f"<span class='badge {'badge-won' if val > 0 else 'badge-lost'}'>{'WON' if val > 0 else 'LOST'}</span>"
                    else:
                        res_pnl = "<span class='pnl-pill pnl-open'>OPEN</span>"
                        res_status = "<span class='badge badge-active'>RUNNING</span>"

                    recent_rows += f"""
                    <tr class='trade-row' data-book='{book_type}' data-track='{sv_tr}' data-track-book='{tb_attr}' data-symbol='{sym}' data-outcome='{outcome}'>
                        <td><b>#{seq_num}</b>{cid_tag}</td>
                        <td>{t_str}</td>
                        <td>{sv_badge}</td>
                        <td><b>{sym}</b></td>
                        <td><span class='badge badge-ctype'>{ctype}</span></td>
                        <td>{dir_badge}</td>
                        <td>{res_status}</td>
                        <td>{res_pnl}</td>
                        <td>{score_badge}</td>
                        <td><span class='badge badge-regime'>{regime}</span></td>
                    </tr>
                    """
            else:
                empty_day_label = f"on {d['today_date']}" if d.get("is_past_day") else "yet today"
                recent_rows = f"<tr><td colspan='10' style='text-align:center;padding:24px;color:#94a3b8;'>⚡ No trades recorded {empty_day_label}. Parallel 🟦 V6 + 🟪 V7 + 🟩 V8 engines monitoring {d.get('eligible_asset_count') or 15} markets on closed candles...</td></tr>"

            # Mode & Track Button Highlights
            t_set = {x.strip().lower() for x in active_tracks.split(",") if x.strip()}
            all3_active = "active-mode" if active_mode in ("arena", "hybrid") and {"v6", "v7", "v8"}.issubset(t_set) else ""
            parallel_active = "active-mode" if active_mode in ("arena", "hybrid") and t_set == {"v6", "v7"} else ""
            v6_only_active = "active-mode" if active_mode in ("arena", "hybrid") and t_set == {"v6"} else ""
            v7_only_active = "active-mode" if active_mode in ("arena", "hybrid") and t_set == {"v7"} else ""
            v8_only_active = "active-mode" if active_mode in ("arena", "hybrid") and t_set == {"v8"} else ""
            mult_active = "active-mode" if active_mode == "multiplier" else ""

            # Build Parallel Engine KPI Cards (🟦 V6 Old Best vs 🟪 V7 Structure vs 🟩 V8 Real-Markets)
            tracks_map = d.get("tracks", {})
            track_kpi_cards = ""
            for tr_k, tr_title, tr_sub, default_tab in (
                ("v6", "🟦 V6 OLD BEST", "Baseline • 30m Van + 9 Mult ($1)", "v6:multiplier"),
                ("v7", "🟪 V7 NEW CHAMPION", "1 Van (R_25 Structure) + ETH 1h-Trend ($1)", "v7:multiplier"),
                ("v8", "🟩 V8 REAL-MKT", "6 Legs • 1h/4h Gold/EUR/ETH/BTC ($1 • -$5/d)", "v8:multiplier"),
            ):
                tm = tracks_map.get(tr_k, {"trades": 0, "wins": 0, "losses": 0, "wr": 0.0, "pnl": 0.0, "vanilla_pnl": 0.0, "mult_pnl": 0.0})
                tp = tm["pnl"]
                tp_cls = "green" if tp > 0 else ("red" if tp < 0 else "neutral")
                tp_sign = "+" if tp > 0 else ("-" if tp < 0 else "")
                twr_cls = "bg-green" if tm["wr"] >= 50 else ("bg-red" if tm["trades"] > 0 else "bg-blue")
                vp, mp = tm.get("vanilla_pnl", 0.0), tm.get("mult_pnl", 0.0)
                vp_s = f"{'+' if vp > 0 else ('-' if vp < 0 else '')}${abs(vp):.2f}"
                mp_s = f"{'+' if mp > 0 else ('-' if mp < 0 else '')}${abs(mp):.2f}"
                sel_tr_cls = "selected-book" if selected_tab.startswith(f"{tr_k}:") else ""
                track_kpi_cards += f"""
                <div class="card book-card {sel_tr_cls}" onclick="showMethodTab('{default_tab}')" style="cursor:pointer;">
                    <div class="card-label">{tr_title} <span style="font-size:10px;color:#64748b;">{tr_sub}</span></div>
                    <div class="card-val val-{tp_cls}">{tp_sign}${abs(tp):.2f}</div>
                    <div class="card-sub">
                        <span class="stat-badge {twr_cls}">{tm['wr']}% WR</span>
                        <span>{tm['wins']}W / {tm['losses']}L ({tm['trades']}t) • Van {vp_s} | Mult {mp_s}</span>
                    </div>
                </div>
                """

            # Build 4 Parallel Tabs & Supported Asset Breakdown Panels
            tb_map = d.get("track_books", {})
            method_tabs_html = ""
            method_panels_html = ""
            filter_pills_html = f"""
            <button class="filter-pill" onclick="applyFilter('track:v6', this)">🟦 V6 Only ({v6_row_cnt})</button>
            <button class="filter-pill" onclick="applyFilter('track:v7', this)">🟪 V7 Only ({v7_row_cnt})</button>
            <button class="filter-pill" onclick="applyFilter('track:v8', this)">🟩 V8 Only ({v8_row_cnt})</button>
            """

            for tb_key, b_label, b_desc in active_track_meta:
                bm = tb_map.get(tb_key, {"trades": 0, "wins": 0, "losses": 0, "wr": 0.0, "pnl": 0.0})
                bp = bm["pnl"]
                bp_cls = "green" if bp > 0 else ("red" if bp < 0 else "neutral")
                bp_sign = "+" if bp > 0 else ("-" if bp < 0 else "")
                a_rows = d.get("track_book_assets", {}).get(tb_key, [])
                skip_rows = d.get("track_book_skipped", {}).get(tb_key, [])
                tab_act = "active" if tb_key == selected_tab else ""
                method_tabs_html += f"""
                <button class="method-tab {tab_act}" data-tab="{tb_key}" onclick="showMethodTab('{tb_key}')">
                    {b_label} <span class="tab-pill">{bp_sign}${abs(bp):.2f} • {len(a_rows)} Assets</span>
                </button>
                """
                filter_pills_html += f"""
                <button class="filter-pill" onclick="applyFilter('{tb_key}', this)">{b_label} ({bm['trades']})</button>
                """

                asset_trs = ""
                if a_rows:
                    for ar in a_rows:
                        apnl = ar["net_pnl"]
                        acls = "val-green" if apnl > 0 else ("val-red" if apnl < 0 else "val-neutral")
                        asign = "+" if apnl > 0 else ("-" if apnl < 0 else "")
                        awr_col = "#10b981" if ar["wr"] >= 52 else ("#3b82f6" if ar["wr"] >= 45 else "#ef4444")
                        if ar["gate_state"] == "paused":
                            st_badge = "<span class='badge badge-lost'>⏸️ PAUSED</span>"
                        elif ar["gate_state"] == "cooldown":
                            st_badge = f"<span class='badge' style='background:rgba(245,158,11,0.16);color:#fbbf24;'>🌡️ COOLED ({ar.get('gate_detail') or '60m'})</span>"
                        elif ar["gate_state"] == "day_bench":
                            st_badge = "<span class='badge badge-lost'>🛑 DAY BENCH (00:00 IST)</span>"
                        elif ar["gate_state"] == "shadow":
                            st_badge = "<span class='badge' style='background:rgba(139,92,246,0.18);color:#c4b5fd;'>👻 SHADOW PROBATION</span>"
                        elif ar["gate_state"] == "benched":
                            st_badge = "<span class='badge' style='background:rgba(245,158,11,0.16);color:#fbbf24;'>⚠️ SLUMP WATCH</span>"
                        else:
                            st_badge = "<span class='badge badge-won'>🟢 ACTIVE</span>"
                        tbtn_lbl = "Enable" if ar["paused"] else "Pause"
                        avg_w_s = f"+${ar['avg_win']:.2f}" if ar["avg_win"] > 0 else "$0.00"
                        avg_l_s = f"-${abs(ar['avg_loss']):.2f}" if ar["avg_loss"] < 0 else "$0.00"
                        scan_raw = str(ar.get("scan_note") or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                        scan_html = f"<div style='font-size:10px;color:#64748b;margin-top:2px;'>Live: {scan_raw}</div>" if scan_raw else ""
                        asset_trs += f"""
                        <tr>
                            <td><b>{ar['symbol']}</b></td>
                            <td>{ar['asset_class']}</td>
                            <td style="font-size:11px;color:#94a3b8;">{ar['info'] or '-'}{scan_html}</td>
                            <td>{ar['trades']}</td>
                            <td>{ar['wins']}W / {ar['losses']}L</td>
                            <td><span class="wr-bar"><span class="wr-fill" style="width:{min(100, max(3, ar['wr']))}%;background:{awr_col};"></span></span>{ar['wr']:.1f}%</td>
                            <td style="font-size:11px;">{avg_w_s} / {avg_l_s}</td>
                            <td class="{acls}" style="font-weight:700;">{asign}${abs(apnl):.2f}</td>
                            <td>{st_badge}</td>
                            <td style="white-space:nowrap;">
                                <button class="toolbar-btn" style="padding:3px 8px;font-size:11px;" onclick="filterByAsset('{tb_key}', '{ar['symbol']}')">Trades</button>
                                <a class="toolbar-btn" style="padding:3px 8px;font-size:11px;text-decoration:none;" href="/?toggle_pair={tb_key}:{ar['symbol']}&tab={tb_key}{'&view=history&start=' + d['view_start_day'] + '&end=' + d['view_end_day'] + '&scope=' + norm_scope + '&track=' + norm_track if is_history_page else ''}">{tbtn_lbl}</a>
                            </td>
                        </tr>
                        """
                else:
                    asset_trs = "<tr><td colspan='10' style='text-align:center;padding:18px;color:#94a3b8;'>Waiting for startup capability scan or no assets eligible for this track &amp; method.</td></tr>"

                skip_badge = f"<span class='sub-label' style='color:#60a5fa;'>Skipped ({len(skip_rows)}): {', '.join(skip_rows[:6])}{'...' if len(skip_rows) > 6 else ''}</span>" if skip_rows else "<span class='sub-label'>All queried assets eligible at current stake</span>"
                disp_style = "block" if tb_key == selected_tab else "none"
                view_period_txt = f"Net PnL ({d['today_date']})" if d.get("is_past_day") else "live Net PnL today"
                method_panels_html += f"""
                <div class="method-panel" id="panel-{tb_key}" style="display:{disp_style};">
                    <div class="card-header" style="margin-bottom:12px;">
                        <div>
                            <h3>{b_label} — Supported Asset Breakdown ({len(a_rows)} Assets)</h3>
                            <span class="sub-label">{b_desc} • Sorted by {view_period_txt}</span>
                        </div>
                        {skip_badge}
                    </div>
                    <div class="table-responsive">
                        <table class="data-table">
                            <thead>
                                <tr>
                                    <th>Asset</th><th>Class</th><th>Contract Setup</th><th>Trades</th><th>W / L</th>
                                    <th>Win Rate</th><th>Avg W / L</th><th>Net PnL</th><th>Gate Status</th><th>Action</th>
                                </tr>
                            </thead>
                            <tbody>{asset_trs}</tbody>
                        </table>
                    </div>
                </div>
                """

            # If scope == 'all' and retired trades exist in the viewed period, add a transparent Retired card so KPI math always reconciles!
            retired_kpi_card = ""
            if norm_scope == "all" and d.get("legacy_day_trades", 0) > 0:
                lp = float(d.get("legacy_day_pnl") or 0.0)
                lp_cls = "green" if lp > 0 else ("red" if lp < 0 else "neutral")
                lp_sign = "+" if lp > 0 else ("-" if lp < 0 else "")
                retired_kpi_card = f"""
                <div class="card">
                    <div class="card-label">📦 Retired Methods <span style="font-size:10px;color:#64748b;">Touch / RiseFall / Older</span></div>
                    <div class="card-val val-{lp_cls}">{lp_sign}${abs(lp):.2f}</div>
                    <div class="card-sub">
                        <span class="stat-badge bg-{lp_cls}">Included in All Scope</span>
                        <span>{d['legacy_day_trades']} trades</span>
                    </div>
                </div>
                """

            # Quick date preset endpoints
            today_iso = d["today_key"]
            min_iso = d.get("min_available_day") or today_iso
            today_dt_obj = datetime.strptime(today_iso, "%Y-%m-%d")
            yest_iso = (today_dt_obj - timedelta(days=1)).strftime("%Y-%m-%d")
            d3_iso = max(min_iso, (today_dt_obj - timedelta(days=2)).strftime("%Y-%m-%d"))
            d7_iso = max(min_iso, (today_dt_obj - timedelta(days=6)).strftime("%Y-%m-%d"))
            try:
                min_lbl_short = datetime.strptime(min_iso, "%Y-%m-%d").strftime("%b %d")
            except ValueError:
                min_lbl_short = min_iso

            live_t_pnl = float(d.get("live_today_pnl") or 0.0)
            live_t_cnt = int(d.get("live_today_trades") or 0)
            live_t_sign = "+" if live_t_pnl > 0 else ("-" if live_t_pnl < 0 else "")

            url_live = f"/?tab={selected_tab}"
            url_yest = _build_url(start=yest_iso, end=yest_iso, scope_val=norm_scope, track_val=norm_track)
            url_3d = _build_url(start=d3_iso, end=today_iso, scope_val=norm_scope, track_val=norm_track)
            url_7d = _build_url(start=d7_iso, end=today_iso, scope_val=norm_scope, track_val=norm_track)
            url_all_avail = _build_url(start=min_iso, end=today_iso, scope_val=norm_scope, track_val=norm_track)
            url_scope_active = _build_url(start=d["view_start_day"], end=d["view_end_day"], scope_val="active", track_val=norm_track)
            url_scope_all = _build_url(start=d["view_start_day"], end=d["view_end_day"], scope_val="all", track_val=norm_track)
            url_tr_all = _build_url(start=d["view_start_day"], end=d["view_end_day"], scope_val=norm_scope, track_val="all")
            url_tr_v6 = _build_url(start=d["view_start_day"], end=d["view_end_day"], scope_val=norm_scope, track_val="v6")
            url_tr_v7 = _build_url(start=d["view_start_day"], end=d["view_end_day"], scope_val=norm_scope, track_val="v7")
            url_tr_v8 = _build_url(start=d["view_start_day"], end=d["view_end_day"], scope_val=norm_scope, track_val="v8")

            # Build Option A Visual Daily PnL Bars + IST Session Grid + Top/Lagging Assets
            hist_list = d.get("daily_history", [])
            hist_sum = d.get("history_summary", {"days": 0, "trades": 0, "wins": 0, "losses": 0, "wr": 0.0, "net_pnl": 0.0, "retired_pnl": 0.0, "retired_trades": 0, "best_method": "Vanillas", "best_method_pnl": 0.0})
            h_pnl = float(hist_sum.get("net_pnl", 0.0))
            h_sign = "+" if h_pnl > 0 else ("-" if h_pnl < 0 else "")
            h_cls = "green" if h_pnl > 0 else ("red" if h_pnl < 0 else "blue")
            bm_name = hist_sum.get("best_method", "Vanillas")
            bm_val = float(hist_sum.get("best_method_pnl", 0.0))
            bm_sign = "+" if bm_val > 0 else ("-" if bm_val < 0 else "")
            max_abs_bar = max([abs(float(h["net_pnl"])) for h in hist_list] + [1.0])

            bars_html = ""
            for h in hist_list:
                hp = float(h["net_pnl"])
                h_row_cls = "val-green" if hp > 0 else ("val-red" if hp < 0 else "val-neutral")
                h_row_sign = "+" if hp > 0 else ("-" if hp < 0 else "")
                pct_w = max(4, min(100, int(round((abs(hp) / max_abs_bar) * 100)))) if abs(hp) > 0 else 4
                fill_cls = "bar-fill-g" if hp > 0 else ("bar-fill-r" if hp < 0 else "bar-fill-n")
                is_sel_row = d.get("is_past_day") and (d["view_start_day"] <= h["day_iso"] <= d["view_end_day"])
                day_click_url = _build_url(start=h["day_iso"], end=h["day_iso"], scope_val=norm_scope) if not h["is_today"] else url_live
                lbl_today = f"{h['label']} (Today)" if h["is_today"] else h["label"]
                other_cmp = ""
                if norm_scope == "active" and h.get("other_trades", 0) > 0:
                    ap = float(h.get("all_pnl", 0.0))
                    a_s = "+" if ap > 0 else ("-" if ap < 0 else "")
                    other_cmp = f" <span style='color:#64748b;'>(All: {a_s}${abs(ap):.2f})</span>"
                bars_html += f"""
                <a class="bar-row {'bar-active' if is_sel_row else ''}" href="{day_click_url}" title="Click to inspect {h['day_iso']}">
                    <span><b>{lbl_today}</b><span style='display:block;font-size:10px;color:#64748b;'>{h['day_iso']}</span></span>
                    <div class="bar-track"><div class="{fill_cls}" style="width:{pct_w}%;"></div></div>
                    <b class="{h_row_cls}" style="font-family:'JetBrains Mono',monospace;">{h_row_sign}${abs(hp):.2f}</b>
                    <span class="sub-label">{h['trades']}t • {h['wins']}W/{h['losses']}L ({h['wr']:.0f}%){other_cmp}</span>
                </a>
                """
            if not bars_html:
                bars_html = "<div style='padding:18px;text-align:center;color:#94a3b8;'>No closed daily history synced yet for this selection.</div>"

            sess_html = ""
            for sb in d.get("session_windows", []):
                sp = float(sb["pnl"])
                s_cls = "val-green" if sp > 0 else ("val-red" if sp < 0 else "val-neutral")
                s_sign = "+" if sp > 0 else ("-" if sp < 0 else "")
                sess_html += f"""
                <div class="sess-box">
                    <div>
                        <div style="font-weight:700;font-size:12px;">{sb['label']}</div>
                        <div class="sub-label" style="font-size:11px;">{sb['trades']} trades • {sb['wr']:.0f}% WR</div>
                    </div>
                    <b class="{s_cls}" style="font-family:'JetBrains Mono',monospace;">{s_sign}${abs(sp):.2f}</b>
                </div>
                """

            top_assets_list = d.get("top_assets", [])
            worst_assets_list = d.get("worst_assets", [])
            top_txt = " • ".join(
                f"<b class='val-green'>{a['symbol']} ({a['book'][:3].title()}) +${a['pnl']:.2f}</b>"
                for a in top_assets_list
            ) or "<span class='sub-label'>None in range</span>"
            worst_txt = " • ".join(
                f"<b class='val-red'>{a['symbol']} ({a['book'][:3].title()}) -${abs(a['pnl']):.2f}</b>"
                for a in worst_assets_list
            ) or "<span class='sub-label'>None</span>"

            retired_ana_note = ""
            if norm_scope == "active" and hist_sum.get("retired_trades", 0) > 0:
                rp = float(hist_sum.get("retired_pnl", 0.0))
                r_s = "+" if rp > 0 else ("-" if rp < 0 else "")
                retired_ana_note = f" • Retired/Archived separated: {r_s}${abs(rp):.2f} ({hist_sum['retired_trades']}t)"

            past_day_banner_html = ""
            if d.get("is_past_day"):
                legacy_val = float(d.get("legacy_day_pnl") or 0.0)
                legacy_cnt = int(d.get("legacy_day_trades") or 0)
                legacy_note = ""
                if norm_scope == "active" and legacy_cnt > 0:
                    l_sign = "+" if legacy_val > 0 else ("-" if legacy_val < 0 else "")
                    legacy_note = f" • Showing <b>Active V6.1 Only</b> (Retired methods separated: {l_sign}${abs(legacy_val):.2f} across {legacy_cnt}t — <a href='{url_scope_all}' style='color:#38bdf8;'>Switch to All</a>)"
                past_day_banner_html = f"""
                <div class="past-day-banner">
                    <div>
                        📅 <b>Viewing Historical Selection: {d['today_date']} (IST)</b>
                        <span class="sub-label" style="margin-left:8px;">All KPIs, analytics, asset tables &amp; trades below reflect this selection{legacy_note}</span>
                    </div>
                    <a class="btn-mode btn-hyb active-mode" href="{url_live}" style="padding:6px 14px;font-size:12px;">⬅ Return to Today Live ({live_t_sign}${abs(live_t_pnl):.2f})</a>
                </div>
                """

            period_noun = f"Selected ({d['today_date']})" if d.get("is_past_day") else "Today's"
            tot_r = int(d.get("recent_trades_total") or len(d["recent_trades"]))
            shown_r = len(d["recent_trades"])
            trunc_note = f" (showing newest {shown_r} of {tot_r})" if tot_r > shown_r else ""
            trades_heading = f"📊 Trades: {d['today_date']}" if d.get("is_past_day") else "📊 Today's Trades"
            trades_sub = f"Settled transactions in {d['today_date']} IST ({'All methods' if norm_scope == 'all' else 'Active V6.1 only'}){trunc_note}" if d.get("is_past_day") else f"Transactions executed today ({d['today_date']}) in IST (Newest first)"
            filter_all_lbl = f"All ({shown_r})" if d.get("is_past_day") else f"All Today ({shown_r})"

            html = f"""
            <!DOCTYPE html>
            <html lang="en">
            <head>
                <meta charset="UTF-8">
                <title>Deriv Trading Bot — Fintech Pro Dashboard</title>
                <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=5.0">
                <link rel="preconnect" href="https://fonts.googleapis.com">
                <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
                <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
                <style>
                    :root {{
                        --bg: #0a0e17;
                        --card-bg: #111827;
                        --card-border: #1f293d;
                        --text: #f8fafc;
                        --text-muted: #94a3b8;
                        --green: #10b981;
                        --green-bg: rgba(16, 185, 129, 0.12);
                        --red: #ef4444;
                        --red-bg: rgba(239, 68, 68, 0.12);
                        --blue: #3b82f6;
                        --cyan: #06b6d4;
                        --purple: #8b5cf6;
                    }}
                    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
                    body {{
                        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
                        background: var(--bg);
                        color: var(--text);
                        padding: 24px;
                        min-height: 100vh;
                        line-height: 1.5;
                    }}
                    .container {{ max-width: 1400px; margin: 0 auto; }}

                    /* Top Header */
                    .top-nav {{
                        display: flex;
                        justify-content: space-between;
                        align-items: center;
                        flex-wrap: wrap;
                        gap: 16px;
                        padding-bottom: 20px;
                        border-bottom: 1px solid var(--card-border);
                        margin-bottom: 24px;
                    }}
                    .brand {{ display: flex; align-items: center; gap: 12px; }}
                    .brand h1 {{ font-size: 20px; font-weight: 700; color: #fff; letter-spacing: -0.5px; }}
                    .meta-row {{ display: flex; gap: 16px; align-items: center; font-size: 13px; color: var(--text-muted); }}
                    .meta-tag {{ background: #1e293b; padding: 4px 10px; border-radius: 6px; border: 1px solid #334155; }}
                    .meta-tag b {{ color: #f8fafc; font-family: 'JetBrains Mono', monospace; }}

                    /* Mode Switch Bar */
                    .mode-bar {{
                        display: flex;
                        align-items: center;
                        gap: 10px;
                        margin-bottom: 24px;
                        flex-wrap: wrap;
                    }}
                    .mode-title {{ font-size: 13px; font-weight: 600; color: var(--text-muted); margin-right: 8px; text-transform: uppercase; letter-spacing: 0.5px; }}
                    .btn-mode {{
                        padding: 8px 16px;
                        border-radius: 8px;
                        text-decoration: none;
                        font-size: 13px;
                        font-weight: 600;
                        color: #cbd5e1;
                        background: #1e293b;
                        border: 1px solid #334155;
                        transition: all 0.2s;
                        display: inline-flex;
                        align-items: center;
                        gap: 6px;
                    }}
                    .btn-mode:hover {{ background: #334155; color: #fff; transform: translateY(-1px); }}
                    .btn-mode.active-mode {{
                        background: linear-gradient(135deg, #059669 0%, #10b981 100%);
                        color: #fff;
                        border-color: #34d399;
                        box-shadow: 0 0 16px rgba(16, 185, 129, 0.35);
                    }}
                    .btn-mode.btn-rf.active-mode {{
                        background: linear-gradient(135deg, #1d4ed8 0%, #3b82f6 100%);
                        border-color: #60a5fa;
                        box-shadow: 0 0 16px rgba(59, 130, 246, 0.35);
                    }}
                    .btn-mode.btn-mult.active-mode {{
                        background: linear-gradient(135deg, #6d28d9 0%, #8b5cf6 100%);
                        border-color: #a78bfa;
                        box-shadow: 0 0 16px rgba(139, 92, 246, 0.35);
                    }}

                    /* Toast */
                    .toast {{
                        padding: 12px 18px;
                        border-radius: 8px;
                        margin-bottom: 20px;
                        font-size: 14px;
                    }}
                    .toast.success {{ background: rgba(5, 150, 105, 0.2); border: 1px solid #059669; color: #6ee7b7; }}

                    /* 5 KPI Grid */
                    .kpi-grid {{
                        display: grid;
                        grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
                        gap: 16px;
                        margin-bottom: 24px;
                    }}
                    .card {{
                        background: var(--card-bg);
                        border: 1px solid var(--card-border);
                        border-radius: 12px;
                        padding: 18px 20px;
                        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
                        position: relative;
                        overflow: hidden;
                    }}
                    .card-label {{ font-size: 11px; font-weight: 700; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.8px; margin-bottom: 8px; }}
                    .card-val {{ font-size: 26px; font-weight: 700; font-family: 'JetBrains Mono', monospace; letter-spacing: -0.5px; margin-bottom: 4px; }}
                    .card-sub {{ font-size: 12px; color: var(--text-muted); display: flex; align-items: center; gap: 8px; }}
                    .val-green {{ color: var(--green); }}
                    .val-red {{ color: var(--red); }}
                    .val-neutral {{ color: #cbd5e1; }}
                    .stat-badge {{
                        padding: 2px 8px;
                        border-radius: 4px;
                        font-size: 11px;
                        font-weight: 600;
                        font-family: 'JetBrains Mono', monospace;
                    }}
                    .stat-badge.bg-green {{ background: var(--green-bg); color: var(--green); }}
                    .stat-badge.bg-red {{ background: var(--red-bg); color: var(--red); }}
                    .stat-badge.bg-blue {{ background: rgba(59, 130, 246, 0.15); color: #60a5fa; }}

                    /* Section Cards */
                    .section-card {{ margin-bottom: 24px; }}
                    .card-header {{
                        display: flex;
                        justify-content: space-between;
                        align-items: center;
                        margin-bottom: 16px;
                        padding-bottom: 12px;
                        border-bottom: 1px solid var(--card-border);
                    }}
                    .card-header h3 {{ font-size: 15px; font-weight: 700; color: #fff; letter-spacing: -0.3px; }}
                    .sub-label {{ font-size: 12px; color: var(--text-muted); }}
                    .flex-row {{ display: flex; align-items: center; gap: 10px; }}

                    /* Live Open Trades */
                    .open-idle-card {{
                        background: #0f172a;
                        border: 1px dashed #334155;
                        padding: 16px 20px;
                    }}
                    .idle-flex {{ display: flex; align-items: center; gap: 14px; font-size: 13px; color: #cbd5e1; }}
                    .idle-icon {{ font-size: 20px; color: #f59e0b; }}

                    /* Tables */
                    .table-responsive {{ overflow-x: auto; }}
                    .data-table {{
                        width: 100%;
                        border-collapse: collapse;
                        font-size: 13px;
                        text-align: left;
                    }}
                    .data-table th {{
                        padding: 10px 14px;
                        font-size: 11px;
                        font-weight: 700;
                        text-transform: uppercase;
                        letter-spacing: 0.6px;
                        color: var(--text-muted);
                        border-bottom: 1px solid var(--card-border);
                        background: rgba(15, 23, 42, 0.5);
                    }}
                    .data-table td {{
                        padding: 12px 14px;
                        border-bottom: 1px solid #1a2234;
                        color: #e2e8f0;
                    }}
                    .data-table tr:hover td {{ background: rgba(30, 41, 59, 0.4); }}
                    .data-table code {{ font-family: 'JetBrains Mono', monospace; font-size: 12px; color: #94a3b8; }}

                    /* Badges */
                    .badge {{
                        display: inline-block;
                        padding: 3px 8px;
                        border-radius: 4px;
                        font-size: 11px;
                        font-weight: 600;
                        text-transform: uppercase;
                        letter-spacing: 0.4px;
                    }}
                    .badge-long {{ background: rgba(16, 185, 129, 0.15); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.3); }}
                    .badge-short {{ background: rgba(239, 68, 68, 0.15); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.3); }}
                    .badge-won {{ background: var(--green-bg); color: var(--green); }}
                    .badge-lost {{ background: var(--red-bg); color: var(--red); }}
                    .badge-ctype {{ background: #1e293b; color: #94a3b8; border: 1px solid #334155; font-size: 10px; }}
                    .badge-active {{ background: rgba(6, 182, 212, 0.15); color: #22d3ee; border: 1px solid #0891b2; }}
                    .badge-score {{ background: #1e1b4b; color: #a5b4fc; border: 1px solid #4338ca; font-family: 'JetBrains Mono', monospace; }}
                    .badge-regime {{ background: #262626; color: #a3a3a3; font-size: 10px; }}
                    .badge-time {{ background: #1e293b; color: #cbd5e1; font-family: 'JetBrains Mono', monospace; }}

                    .pnl-pill {{
                        display: inline-block;
                        padding: 3px 10px;
                        border-radius: 6px;
                        font-family: 'JetBrains Mono', monospace;
                        font-weight: 700;
                        font-size: 12px;
                    }}
                    .pnl-win {{ background: var(--green-bg); color: var(--green); }}
                    .pnl-loss {{ background: var(--red-bg); color: var(--red); }}
                    .pnl-open {{ background: rgba(59, 130, 246, 0.15); color: #60a5fa; }}

                    /* Console Terminal */
                    .terminal-box {{
                        background: #070b12;
                        border: 1px solid #1e293b;
                        border-radius: 8px;
                        padding: 14px 16px;
                        font-family: 'JetBrains Mono', monospace;
                        font-size: 12px;
                        line-height: 1.45;
                        color: #94a3b8;
                        height: 380px;
                        overflow-y: auto;
                        white-space: pre-wrap;
                        word-break: break-all;
                    }}
                    .toolbar-btn {{
                        padding: 4px 10px;
                        border-radius: 4px;
                        background: #1e293b;
                        color: #cbd5e1;
                        font-size: 11px;
                        border: 1px solid #334155;
                        cursor: pointer;
                        text-decoration: none;
                    }}
                    .toolbar-btn:hover {{ background: #334155; color: #fff; }}

                    /* Pulsing Live Dot */
                    .live-dot {{
                        width: 8px;
                        height: 8px;
                        border-radius: 50%;
                        background: var(--green);
                        display: inline-block;
                    }}
                    .pulse {{
                        animation: pulse 1.8s infinite;
                    }}
                    @keyframes pulse {{
                        0% {{ transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7); }}
                        70% {{ transform: scale(1); box-shadow: 0 0 0 8px rgba(16, 185, 129, 0); }}
                        100% {{ transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }}
                    }}

                    /* Interactive Filter Bar */
                    .filter-bar {{
                        display: flex;
                        gap: 8px;
                        margin-bottom: 16px;
                        overflow-x: auto;
                        padding-bottom: 4px;
                        -webkit-overflow-scrolling: touch;
                    }}
                    .filter-pill {{
                        padding: 6px 14px;
                        border-radius: 20px;
                        background: #1e293b;
                        border: 1px solid #334155;
                        color: #94a3b8;
                        font-size: 12px;
                        font-weight: 600;
                        cursor: pointer;
                        white-space: nowrap;
                        transition: all 0.15s;
                        display: inline-flex;
                        align-items: center;
                        gap: 6px;
                        user-select: none;
                        min-height: 36px;
                    }}
                    .filter-pill:hover {{ background: #334155; color: #f8fafc; }}
                    .filter-pill.active {{
                        background: #3b82f6;
                        border-color: #60a5fa;
                        color: #fff;
                        box-shadow: 0 0 12px rgba(59, 130, 246, 0.4);
                    }}

                    /* Multi-Method Arena Tabs & Asset Bars */
                    .card.selected-book {{
                        border-color: #22d3ee;
                        background: linear-gradient(180deg, rgba(34, 211, 238, 0.08) 0%, var(--card-bg) 100%);
                        box-shadow: 0 0 0 1px rgba(34, 211, 238, 0.35);
                    }}
                    .method-tabs {{
                        display: flex; flex-wrap: wrap; gap: 8px;
                        padding-bottom: 14px; border-bottom: 1px solid var(--card-border); margin-bottom: 16px;
                    }}
                    .method-tab {{
                        padding: 8px 13px; border-radius: 8px; font-size: 12px; font-weight: 700;
                        background: #172033; border: 1px solid #263248; color: #cbd5e1;
                        cursor: pointer; display: inline-flex; align-items: center; gap: 6px;
                    }}
                    .method-tab.active {{
                        background: linear-gradient(135deg, #0891b2 0%, #2563eb 100%);
                        border-color: #38bdf8; color: #fff;
                    }}
                    .tab-pill {{
                        font-size: 10px; padding: 1px 6px; border-radius: 99px; background: rgba(0, 0, 0, 0.32);
                    }}
                    .wr-bar {{
                        width: 56px; height: 6px; background: #1f2937; border-radius: 3px;
                        overflow: hidden; display: inline-block; vertical-align: middle; margin-right: 6px;
                    }}
                    .wr-fill {{ display: block; height: 100%; border-radius: 3px; }}
                    .badge-v6 {{ background: rgba(59, 130, 246, 0.16); color: #60a5fa; border: 1px solid rgba(59, 130, 246, 0.35); font-weight: 700; }}
                    .badge-v7 {{ background: rgba(139, 92, 246, 0.20); color: #c4b5fd; border: 1px solid rgba(139, 92, 246, 0.45); font-weight: 700; }}
                    .badge-v8 {{ background: rgba(16, 185, 129, 0.18); color: #6ee7b7; border: 1px solid rgba(16, 185, 129, 0.45); font-weight: 700; }}

                    /* Past Day Performance Strip & Banner */
                    .past-day-banner {{
                        display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
                        background: linear-gradient(135deg, rgba(245, 158, 11, 0.14) 0%, rgba(59, 130, 246, 0.12) 100%);
                        border: 1px solid rgba(245, 158, 11, 0.45);
                        border-radius: 10px; padding: 12px 16px; margin-bottom: 16px; font-size: 13px; color: #f8fafc;
                    }}
                    .range-bar {{
                        display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;
                        background: #0f172a; border: 1px solid #1f293d; border-radius: 10px;
                        padding: 10px 14px; margin-bottom: 18px;
                    }}
                    .range-form {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
                    .date-input {{
                        background: #172033; border: 1px solid #334155; color: #f8fafc;
                        border-radius: 6px; padding: 5px 9px; font-size: 12px; font-family: 'Inter', sans-serif;
                        color-scheme: dark;
                    }}
                    .seg {{ display: inline-flex; background: #0a0e17; border: 1px solid #263248; border-radius: 8px; padding: 3px; gap: 3px; }}
                    .seg-btn {{
                        padding: 5px 10px; border-radius: 6px; font-size: 11px; font-weight: 700;
                        color: #94a3b8; text-decoration: none;
                    }}
                    .seg-btn.active {{ background: #2563eb; color: #fff; }}
                    .ana-grid {{ display: grid; grid-template-columns: 1.35fr 1fr; gap: 14px; }}
                    .subbox {{ background: #0b1220; border: 1px solid #1e293b; border-radius: 10px; padding: 12px 14px; }}
                    .bar-row {{
                        display: grid; grid-template-columns: 108px 1fr 82px 160px; align-items: center; gap: 10px;
                        padding: 7px 6px; border-bottom: 1px solid #162033; font-size: 12px;
                        text-decoration: none; color: inherit; border-radius: 6px;
                    }}
                    .bar-row:hover {{ background: rgba(30, 41, 59, 0.45); }}
                    .bar-row.bar-active {{ background: rgba(34, 211, 238, 0.10); border: 1px solid rgba(34, 211, 238, 0.35); }}
                    .bar-track {{ height: 14px; background: #172033; border-radius: 7px; overflow: hidden; padding: 2px; }}
                    .bar-fill-g {{ height: 100%; border-radius: 5px; background: linear-gradient(90deg, #059669, #10b981); }}
                    .bar-fill-r {{ height: 100%; border-radius: 5px; background: linear-gradient(90deg, #dc2626, #ef4444); }}
                    .bar-fill-n {{ height: 100%; border-radius: 5px; background: #475569; }}
                    .sess-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; margin-top: 6px; }}
                    .sess-box {{
                        background: #111a2e; border: 1px solid #1f2b44; border-radius: 8px;
                        padding: 9px 11px; display: flex; justify-content: space-between; align-items: center;
                    }}
                    @media (max-width: 900px) {{
                        .ana-grid {{ grid-template-columns: 1fr; }}
                        .bar-row {{ grid-template-columns: 84px 1fr 70px; }}
                        .bar-row > .sub-label {{ grid-column: 1 / -1; }}
                    }}

                    /* Advanced Mobile Responsiveness */
                    @media (max-width: 768px) {{
                        body {{ padding: 12px 10px; }}
                        .top-nav {{ flex-direction: column; align-items: stretch; gap: 12px; }}
                        .brand h1 {{ font-size: 16px; }}
                        .meta-row {{ flex-wrap: wrap; gap: 6px; }}
                        .meta-tag {{ font-size: 11px; padding: 4px 8px; }}
                        .kpi-grid {{ grid-template-columns: repeat(2, 1fr); gap: 10px; }}
                        .card {{ padding: 14px 12px; }}
                        .card-val {{ font-size: 20px; }}
                        .card-label {{ font-size: 10px; }}
                        .btn-mode {{ flex: 1 1 30%; justify-content: center; min-height: 44px; font-size: 12px; padding: 8px 10px; }}
                        .data-table th, .data-table td {{ padding: 8px 10px; font-size: 11px; }}
                        .terminal-box {{ height: 260px; font-size: 11px; }}
                    }}

                    @media (max-width: 480px) {{
                        .kpi-grid {{ grid-template-columns: 1fr; }}
                        .btn-mode {{ flex: 1 1 100%; }}
                        .filter-pill {{ font-size: 11px; padding: 6px 12px; min-height: 40px; }}
                    }}
                </style>
            </head>
            <body>
                <div class="container">
                    <!-- Top Navigation -->
                    <div class="top-nav">
                        <div class="brand">
                            <span class="live-dot pulse"></span>
                            <h1>🚀 DERIV QUANT COMMAND CENTER</h1>
                            <span class="meta-tag">PID: <b>{pid}</b></span>
                            <span class="meta-tag"><b>{'🟢 ACTIVE' if is_running else '🔴 RESTARTING'}</b></span>
                        </div>
                        <div class="meta-row">
                            <span class="meta-tag">Account: <b>{d['account_id']}</b></span>
                            <span class="meta-tag">Balance: <b>{d['balance']}</b></span>
                            <span class="meta-tag">Clock: <b>{d['ist_time']}</b></span>
                            <a href="/?tab={selected_tab}" class="btn-mode {'btn-hyb active-mode' if not is_history_page else ''}" style="padding:5px 12px;font-size:11.5px;">⚡ Live Dashboard</a>
                            <a href="/history?tab={selected_tab}" class="btn-mode {'btn-hyb active-mode' if is_history_page else ''}" style="padding:5px 12px;font-size:11.5px;">📅 Past Day Analysis</a>
                        </div>
                    </div>

                    {f"""
                    <!-- Parallel Live Mode Switcher -->
                    <div class="mode-bar">
                        <span class="mode-title">Live Engines:</span>
                        <a class="btn-mode btn-hyb {all3_active}" href="/?mode=arena&tracks=v6,v7,v8">★ PARALLEL V6 + V7 + V8 {'(ACTIVE)' if all3_active else ''}</a>
                        <a class="btn-mode btn-mult {parallel_active}" href="/?mode=arena&tracks=v6,v7">V6 + V7 {'(ACTIVE)' if parallel_active else ''}</a>
                        <a class="btn-mode btn-mult {v6_only_active}" href="/?mode=arena&tracks=v6">🟦 V6 ONLY {'(ACTIVE)' if v6_only_active else ''}</a>
                        <a class="btn-mode btn-mult {v7_only_active}" href="/?mode=arena&tracks=v7">🟪 V7 ONLY {'(ACTIVE)' if v7_only_active else ''}</a>
                        <a class="btn-mode btn-mult {v8_only_active}" href="/?mode=arena&tracks=v8">🟩 V8 ONLY {'(ACTIVE)' if v8_only_active else ''}</a>
                        <a class="btn-mode btn-mult {mult_active}" href="/?mode=multiplier&tracks=v6">⚡ MULTIPLIER ONLY {'(ACTIVE)' if mult_active else ''}</a>
                    </div>
                    """ if not is_history_page else f"""
                    <!-- Dedicated History Scope, Engine Filter & Return Bar -->
                    <div class="mode-bar" style="justify-content:space-between;">
                        <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
                            <a class="btn-mode btn-hyb active-mode" href="{url_live}">⬅ Back to Live Dashboard ({live_t_sign}${abs(live_t_pnl):.2f} • {live_t_cnt}t)</a>
                            <span class="sub-label">Viewing archived &amp; past days only — Live bot settings untouched</span>
                        </div>
                        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
                            <div class="seg" title="Filter historical analytics by Engine Version">
                                <a class="seg-btn {'active' if norm_track == 'all' else ''}" href="{url_tr_all}">All Engines</a>
                                <a class="seg-btn {'active' if norm_track == 'v6' else ''}" href="{url_tr_v6}">🟦 V6 Only</a>
                                <a class="seg-btn {'active' if norm_track == 'v7' else ''}" href="{url_tr_v7}">🟪 V7 Only</a>
                                <a class="seg-btn {'active' if norm_track == 'v8' else ''}" href="{url_tr_v8}">🟩 V8 Only</a>
                            </div>
                            <div class="seg" title="Switch between Active books only vs full historical account totals">
                                <a class="seg-btn {'active' if norm_scope == 'active' else ''}" href="{url_scope_active}">💎 Active V6+V7+V8</a>
                                <a class="seg-btn {'active' if norm_scope == 'all' else ''}" href="{url_scope_all}">All Account (Incl. Retired)</a>
                            </div>
                        </div>
                    </div>

                    <!-- Option A Flexible Date / Date Range Selector -->
                    <div class="range-bar">
                        <form class="range-form" method="get" action="/history">
                            <input type="hidden" name="tab" value="{selected_tab}">
                            <input type="hidden" name="scope" value="{norm_scope}">
                            <input type="hidden" name="track" value="{norm_track}">
                            <span style="font-size:12px;font-weight:700;color:#94a3b8;">📅 Select Date / Range ({min_lbl_short} → Today):</span>
                            <label class="sub-label">From <input class="date-input" type="date" name="start" min="{min_iso}" max="{today_iso}" value="{d['view_start_day']}"></label>
                            <label class="sub-label">To <input class="date-input" type="date" name="end" min="{min_iso}" max="{today_iso}" value="{d['view_end_day']}"></label>
                            <button type="submit" class="toolbar-btn" style="background:#2563eb;border-color:#38bdf8;color:#fff;font-weight:700;padding:6px 12px;">Apply Date / Range</button>
                        </form>
                        <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
                            <a class="toolbar-btn" style="padding:5px 10px;" href="{url_yest}">Yesterday</a>
                            <a class="toolbar-btn" style="padding:5px 10px;" href="{url_3d}">Last 3D</a>
                            <a class="toolbar-btn" style="padding:5px 10px;" href="{url_7d}">Last 7D</a>
                            <a class="toolbar-btn" style="padding:5px 10px;" href="{url_all_avail}">All ({d.get('available_days_count', 1)}d from {min_lbl_short})</a>
                        </div>
                    </div>
                    """}

                    {msg}
                    {past_day_banner_html if is_history_page else ''}

                    <!-- Global & Per-Method Book KPI Summary Grid -->
                    <div class="kpi-grid">
                        <div class="card">
                            <div class="card-label">{period_noun if is_history_page else "Today's"} Realized PnL</div>
                            <div class="card-val val-{pnl_class}">{pnl_sign}${abs(pnl_val):.2f}</div>
                            <div class="card-sub">
                                <span class="stat-badge bg-{pnl_class}">{pnl_sign}{pnl_val:.2f} USD</span>
                                <span>{d['today_date']}</span>
                            </div>
                        </div>

                        <div class="card">
                            <div class="card-label">{period_noun if is_history_page else "Today's"} Total Trades</div>
                            <div class="card-val val-neutral">{d['today_trades']}</div>
                            <div class="card-sub">
                                <span class="stat-badge {'bg-green' if d['today_wr'] >= 50 else 'bg-red'}">{d['today_wr']}% Win Rate</span>
                                <span>{d['today_wins']}W / {d['today_losses']}L</span>
                            </div>
                        </div>

                        {track_kpi_cards}
                        {retired_kpi_card if is_history_page else ''}

                        {"" if is_history_page else f"""
                        <div class="card">
                            <div class="card-label">Live Open Positions</div>
                            <div class="card-val {'val-green' if len(d['open_trades']) > 0 else 'val-neutral'}">{len(d['open_trades'])}</div>
                            <div class="card-sub">
                                <span class="stat-badge bg-blue">V6: {open_v6} • V7: {open_v7} • V8: {open_v8}</span>
                                <span>{d.get('eligible_asset_count') or 15} eligible assets</span>
                            </div>
                        </div>
                        """}
                    </div>

                    {f"""
                    <!-- Dedicated History Page: Visual Past Days & Date-Range Performance Analysis -->
                    <div class="card section-card" id="analyticsPanel" style="border-color:rgba(34,211,238,0.4);">
                        <div class="card-header">
                            <div>
                                <h3>📊 Past Days Performance Analysis — {d.get('analytics_range_label', '')}</h3>
                                <span class="sub-label">Scope: <b>{'All Account (Incl. Retired)' if norm_scope == 'all' else 'Active Strategies Only (Vanillas + Multiplier)'}</b>{retired_ana_note} • Click any bar to drill into that single day</span>
                            </div>
                            <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
                                <span class="stat-badge bg-{h_cls}">Range Total ({hist_sum['days']}d): {h_sign}${abs(h_pnl):.2f} • {hist_sum['trades']}t ({hist_sum['wr']:.1f}% WR)</span>
                                <span class="stat-badge bg-blue">Best Method: {bm_name} ({bm_sign}${abs(bm_val):.2f})</span>
                            </div>
                        </div>
                        <div class="ana-grid">
                            <div class="subbox">
                                <div class="card-header" style="margin-bottom:8px;padding-bottom:6px;">
                                    <b style="font-size:12px;">Daily PnL Bars (Click any day bar)</b>
                                    <span class="sub-label">{'Active vs Total' if norm_scope == 'active' else 'All Methods'}</span>
                                </div>
                                {bars_html}
                            </div>
                            <div class="subbox">
                                <div class="card-header" style="margin-bottom:8px;padding-bottom:6px;">
                                    <b style="font-size:12px;">⏰ Best Time Window (IST) &amp; Top Assets</b>
                                    <span class="sub-label">{d.get('analytics_range_label', '')}</span>
                                </div>
                                <div class="sess-grid">
                                    {sess_html}
                                </div>
                                <div style="margin-top:12px;padding-top:10px;border-top:1px solid #1e293b;font-size:11.5px;display:flex;flex-direction:column;gap:4px;">
                                    <div>🏆 Top: {top_txt}</div>
                                    <div>⚠️ Lagging: {worst_txt}</div>
                                </div>
                            </div>
                        </div>
                    </div>
                    """ if is_history_page else ''}

                    <!-- Interactive Method Tabs & Supported Asset Breakdown -->
                    <div class="card section-card">
                        <div class="method-tabs">
                            {method_tabs_html}
                        </div>
                        {method_panels_html}
                    </div>

                    <!-- Time Machine Monte Carlo Intelligence Banner -->
                    <div class="card section-card" style="background: linear-gradient(135deg, rgba(6, 182, 212, 0.08) 0%, rgba(59, 130, 246, 0.08) 100%); border-color: rgba(6, 182, 212, 0.3);">
                        <div class="card-header" style="border-bottom: 1px solid rgba(6, 182, 212, 0.2);">
                            <div class="flex-row">
                                <span class="badge" style="background: rgba(6, 182, 212, 0.2); color: #22d3ee; border: 1px solid #0891b2;">TIME MACHINE V3</span>
                                <h3>⚡ 5,000-Replay Monte Carlo Pre-Trade Odds Gate</h3>
                            </div>
                            <span class="sub-label">Simulates 5,000 forward paths from live candles before risking capital</span>
                        </div>
                        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px; font-size: 13px;">
                            <div style="background: rgba(15, 23, 42, 0.6); padding: 12px; border-radius: 8px; border: 1px solid #1e293b;">
                                <div style="color: #94a3b8; font-size: 11px; text-transform: uppercase;">Simulation Engine</div>
                                <div style="font-weight: 700; color: #f8fafc; font-family: 'JetBrains Mono'; margin-top: 2px;">5,000 Vectorized Replays</div>
                                <div style="color: #10b981; font-size: 11px; margin-top: 4px;">⚡ Sub-millisecond (0.26ms)</div>
                            </div>
                            <div style="background: rgba(15, 23, 42, 0.6); padding: 12px; border-radius: 8px; border: 1px solid #1e293b;">
                                <div style="color: #94a3b8; font-size: 11px; text-transform: uppercase;">💎 Vanillas Parallel</div>
                                <div style="font-weight: 700; color: #38bdf8; font-family: 'JetBrains Mono'; margin-top: 2px;">V6 R_25 30m | V7 R_25 Structure</div>
                                <div style="color: #94a3b8; font-size: 11px; margin-top: 4px;">Green/Red+EMA9+HL/LH+5m/15m • Win-Stack • 15m Loss Wait</div>
                            </div>
                            <div style="background: rgba(15, 23, 42, 0.6); padding: 12px; border-radius: 8px; border: 1px solid #1e293b;">
                                <div style="color: #94a3b8; font-size: 11px; text-transform: uppercase;">🟣 Multiplier Parallel</div>
                                <div style="font-weight: 700; color: #a78bfa; font-family: 'JetBrains Mono'; margin-top: 2px;">V6 9 Pairs | V7 ETH Only ($1)</div>
                                <div style="color: #94a3b8; font-size: 11px; margin-top: 4px;">1h Trend Filter (ETH) • No sideways cut • EV &gt; +$0.02</div>
                            </div>
                            <div style="background: rgba(15, 23, 42, 0.6); padding: 12px; border-radius: 8px; border: 1px solid #1e293b;">
                                <div style="color: #94a3b8; font-size: 11px; text-transform: uppercase;">Parallel Risk Isolation</div>
                                <div style="font-weight: 700; color: #34d399; font-family: 'JetBrains Mono'; margin-top: 2px;">Swing Trail + Global -$15 Cap</div>
                                <div style="color: #94a3b8; font-size: 11px; margin-top: 4px;">-$15/d V6/V7 • -$5/d V8 • 6 Real-Mkt 1h/4h Legs</div>
                            </div>
                        </div>
                    </div>

                    <!-- Live Running Trades Section (Live page only) -->
                    {open_html if not is_history_page else ''}

                    <!-- Recent Trades Table -->
                    <div class="card section-card">
                        <div class="card-header">
                            <div>
                                <h3>{trades_heading} ({len(d['recent_trades'])})</h3>
                                <span class="sub-label">{trades_sub}</span>
                            </div>
                            <div class="flex-row">
                                <a href="/?api=trades" target="_blank" class="toolbar-btn">📥 JSON Feed</a>
                                <a href="/?api=download_db" class="toolbar-btn">💾 Backup DB</a>
                            </div>
                        </div>

                        <!-- Interactive Filter Bar -->
                        <div class="filter-bar">
                            <button class="filter-pill active" onclick="applyFilter('all', this)">{filter_all_lbl}</button>
                            {filter_pills_html}
                            <button class="filter-pill" onclick="applyFilter('win', this)">🟢 Wins ({d['today_wins']})</button>
                            <button class="filter-pill" onclick="applyFilter('loss', this)">🔴 Losses ({d['today_losses']})</button>
                        </div>

                        <div class="table-responsive">
                            <table class="data-table" id="tradesTable">
                                <thead>
                                    <tr>
                                        <th>ID</th>
                                        <th>Time (IST)</th>
                                        <th>Engine</th>
                                        <th>Symbol</th>
                                        <th>Book</th>
                                        <th>Direction</th>
                                        <th>Result</th>
                                        <th>PnL</th>
                                        <th>Score</th>
                                        <th>Regime</th>
                                    </tr>
                                </thead>
                                <tbody>
                                    {recent_rows}
                                </tbody>
                            </table>
                        </div>
                    </div>

                    <!-- Live Console Logs -->
                    <div class="card section-card">
                        <div class="card-header">
                            <div>
                                <h3>📜 Live Console Logs</h3>
                                <span class="sub-label">Real-time stdout stream (Background-aware auto-refresh)</span>
                            </div>
                            <div class="flex-row">
                                <button id="autoRefreshBtn" onclick="toggleAutoRefresh(this);" class="toolbar-btn">⏸️ Pause Auto-Refresh</button>
                                <button onclick="navigator.clipboard.writeText(document.getElementById('term').innerText);alert('Logs copied to clipboard!');" class="toolbar-btn">📋 Copy Logs</button>
                                <button onclick="const t = document.getElementById('term'); t.scrollTop = t.scrollHeight;" class="toolbar-btn">⬇️ Scroll Bottom</button>
                            </div>
                        </div>
                        <div id="term" class="terminal-box">{logs}</div>
                    </div>
                </div>

                <script>
                    function showMethodTab(book) {{
                        document.querySelectorAll('.method-tab').forEach(function(t) {{
                            t.classList.toggle('active', t.getAttribute('data-tab') === book);
                        }});
                        document.querySelectorAll('.method-panel').forEach(function(p) {{
                            p.style.display = (p.id === 'panel-' + book) ? 'block' : 'none';
                        }});
                        try {{
                            var u = new URL(window.location.href);
                            u.searchParams.set('tab', book);
                            window.history.replaceState({{}}, '', u.toString());
                        }} catch (e) {{}}
                    }}

                    function filterByAsset(book, sym) {{
                        applyFilter(book, null, sym);
                        var tbl = document.getElementById('tradesTable');
                        if (tbl) tbl.scrollIntoView({{ behavior: 'smooth', block: 'start' }});
                    }}

                    // Filter today's trades table instantaneously in client-side JS
                    function applyFilter(category, btn, symFilter) {{
                        document.querySelectorAll('.filter-pill').forEach(function(b) {{ b.classList.remove('active'); }});
                        if (btn) btn.classList.add('active');

                        var rows = document.querySelectorAll('.trade-row');
                        rows.forEach(function(row) {{
                            var book = row.getAttribute('data-book');
                            var tr = row.getAttribute('data-track') || 'v6';
                            var tb = row.getAttribute('data-track-book') || (tr + ':' + book);
                            var sym = row.getAttribute('data-symbol');
                            var outcome = row.getAttribute('data-outcome');

                            if (symFilter) {{
                                row.style.display = ((tb === category || book === category) && sym === symFilter) ? '' : 'none';
                            }} else if (category === 'all') {{
                                row.style.display = '';
                            }} else if (category === 'win') {{
                                row.style.display = (outcome === 'win') ? '' : 'none';
                            }} else if (category === 'loss') {{
                                row.style.display = (outcome === 'loss') ? '' : 'none';
                            }} else if (category.indexOf('track:') === 0) {{
                                row.style.display = (tr === category.slice(6)) ? '' : 'none';
                            }} else if (category.indexOf(':') !== -1) {{
                                row.style.display = (tb === category) ? '' : 'none';
                            }} else {{
                                row.style.display = (book === category) ? '' : 'none';
                            }}
                        }});
                    }}

                    // Smart Visibility-Aware Auto-Refresh
                    // Automatically pauses when phone is locked or screen is off to prevent mobile background socket lag
                    var refreshTimer = null;
                    var isPaused = false;

                    function scheduleRefresh() {{
                        if (refreshTimer) clearTimeout(refreshTimer);
                        if (!isPaused && !document.hidden) {{
                            refreshTimer = setTimeout(function() {{
                                if (!document.hidden && !isPaused) {{
                                    window.location.reload();
                                }}
                            }}, 25000);
                        }}
                    }}

                    function toggleAutoRefresh(btn) {{
                        isPaused = !isPaused;
                        if (isPaused) {{
                            if (refreshTimer) clearTimeout(refreshTimer);
                            btn.innerText = '▶️ Resume Auto-Refresh';
                            btn.style.color = '#f59e0b';
                        }} else {{
                            btn.innerText = '⏸️ Pause Auto-Refresh';
                            btn.style.color = '#cbd5e1';
                            scheduleRefresh();
                        }}
                    }}

                    document.addEventListener('visibilitychange', function() {{
                        if (document.hidden) {{
                            if (refreshTimer) clearTimeout(refreshTimer);
                        }} else {{
                            scheduleRefresh();
                        }}
                    }});

                    window.addEventListener('load', function() {{
                        var term = document.getElementById('term');
                        if (term) term.scrollTop = term.scrollHeight;
                        scheduleRefresh();
                    }});
                </script>
            </body>
            </html>
            """
            self.wfile.write(html.encode("utf-8"))

    if __name__ == "__main__":
        server = ThreadingHTTPServer(("0.0.0.0", port), StatusHandler)
        server.serve_forever()

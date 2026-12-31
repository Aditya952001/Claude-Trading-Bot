"""
main.py - Autonomous orchestrator.

Pipeline per closed candle:
    CandleFeed -> StrategyEngine -> RiskManager (veto/sizing) -> DerivClient
              -> contract tracking -> MemoryStore -> SelfLearner (periodic)

Usage:
    python main.py --preflight      # connect, authorize, validate symbols, exit
    python main.py --dry-run        # full pipeline, but NO orders are sent
    python main.py                  # trade (demo unless DERIV_ENV=live + confirmation)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import signal
import sys
import time
from datetime import datetime, timedelta, timezone
from dataclasses import dataclass, field, replace
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Dict, Optional

from config import (ALL_BOOK_TYPES, ALL_TRACKS, AssetClass, Config, Environment,
                    PROFIT_PROFILE_PAUSED_PAIRS, PROFIT_PROFILE_V2_VERSION,
                    RiskConfig, SymbolConfig, TradeMode, get_session_reset_epoch)
from deriv_client import CandleFeed, DerivAPIError, DerivClient
from gemini_advisor import GeminiAdvisor
from memory_and_learning import MemoryStore, SelfLearner
from risk_manager import (HARD_MAX_TOTAL_OPEN_RISK, OpenPosition, RiskManager,
                          TradeIntent)
from strategy_engine import (_V6_MULT_SPECS, _V7_MULT_SPECS,
                             _VANILLA_V6_ALLOWED, _VANILLA_V7_ALLOWED,
                             StrategyEngine,
                             mult_symbol_excluded, rf_symbol_excluded,
                             symbol_excluded)
from deriv_timemachine import DerivTimeMachine
from deriv_exit_planner import DerivExitPlanner, BracketExitPlan
from telegram_notifier import TelegramNotifier
from v8_real_markets import (V8_LEG_BY_ID, V8_LEGS, V8_SYMBOLS,
                             build_closed_df, evaluate_v8_entry,
                             evaluate_v8_exit, resample_closed_4h_from_1h)

log = logging.getLogger("bot")


@dataclass
class ActiveTradeTracker:
    contract_id: int
    symbol: str
    direction: str
    stake: float
    entry_price: float
    entry_time: float
    contract_type: str = "multiplier"     # 'multiplier' | 'rise_fall'
    peak_profit: float = 0.0
    current_profit: float = 0.0
    bars_held: int = 0
    consecutive_loss_bars: int = 0
    selling: bool = False
    recent_profits: list = field(default_factory=list)
    green_shield_active: bool = False
    exit_reason: str = "Broker settlement / market close"
    entry_indicators: dict = field(default_factory=dict)
    pre_trade_veto: str = ""
    exit_plan: Optional[BracketExitPlan] = None
    risk_amount: float = 0.20
    target_ticks: int = 15
    min_profit: float = 0.0
    bid_price: float = 0.0
    max_payout: float = 0.0
    expiry_time: float = 0.0
    is_valid_to_sell: bool = False
    strategy_version: str = "v6"
    book_key: str = ""
    leg_id: str = ""
    entry_bar_ts: int = 0


def _safe_exit_ts(poc: dict, entry_time: float = 0.0) -> float:
    """Return valid Unix close timestamp; ignore Deriv +100y Year-2126 indefinite expiries."""
    now = time.time()
    for key in ("sell_time", "date_expiry"):
        try:
            val = float(poc.get(key) or 0.0)
        except (TypeError, ValueError):
            val = 0.0
        if val > 0 and (entry_time <= 0 or val <= entry_time + 604800.0):
            return val
    return now


def _is_fx_weekend_closed(now_ts: Optional[float] = None) -> bool:
    """Return True during Deriv Forex/Gold weekend market closure (Fri 21:40 UTC -> Sun 21:55 UTC)."""
    dt = datetime.fromtimestamp(float(now_ts if now_ts is not None else time.time()), tz=timezone.utc)
    wd, hm = dt.weekday(), (dt.hour, dt.minute)
    return (wd == 4 and hm >= (21, 40)) or (wd == 5) or (wd == 6 and hm < (21, 55))


def setup_logging(log_dir: str, level: str) -> None:
    import sys
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)-14s %(message)s")
    root = logging.getLogger()
    root.setLevel(level.upper())
    root.handlers.clear()
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    root.addHandler(sh)

    # Avoid duplicate lines when stdout is already redirected to bot.log by supervisor/app.py
    # When stdout is redirected by subprocess, sys.stdout.isatty() is False, meaning
    # StreamHandler(sys.stdout) is already writing directly into bot.log!
    is_stdout_redirected = (not sys.stdout.isatty()) or (os.getenv("BOT_LOG_STDOUT_REDIRECTED") == "1")
    if not is_stdout_redirected:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        fh = RotatingFileHandler(Path(log_dir) / "bot.log", maxBytes=5_000_000, backupCount=5)
        fh.setFormatter(fmt)
        root.addHandler(fh)


class TradingBot:
    def __init__(self, cfg: Config, dry_run: bool = False):
        self.cfg = cfg
        self.dry_run = dry_run
        self.client = DerivClient(cfg.deriv)
        self.strategy = StrategyEngine(cfg.strategy)
        self.store = MemoryStore(cfg.learning.db_path)
        is_demo = (cfg.deriv.environment is Environment.DEMO)
        unbounded = (is_demo and cfg.trade_mode is TradeMode.ARENA and bool(getattr(cfg, "arena_unrestricted", False)))
        self._unbounded_demo = unbounded
        self._last_global_veto_min: Dict[str, int] = {}
        self.learner = SelfLearner(self.store, cfg.learning, allow_regime_blocks=not unbounded)
        if self.store and hasattr(self.store, "set_kv"):
            reset_ep = get_session_reset_epoch()
            reset_tag = f"profit_profile_reset_{int(reset_ep)}"
            if reset_ep > 0 and self.store.get_kv("profit_profile_reset_key") != reset_tag:
                ist_tz = timezone(timedelta(hours=5, minutes=30))
                midnight_ist = datetime.now(timezone.utc).astimezone(ist_tz).replace(
                    hour=0, minute=0, second=0, microsecond=0
                ).astimezone(timezone.utc).timestamp()
                if reset_ep > midnight_ist:
                    try:
                        with self.store._lock, self.store._db:
                            self.store._db.execute(
                                "DELETE FROM trades WHERE status='closed' AND entry_time >= ? AND entry_time < ?",
                                (midnight_ist, reset_ep),
                            )
                    except Exception:
                        pass
                for b in ALL_BOOK_TYPES:
                    self.store.set_kv(f"risk_state:{b}", "")
                    for t in ALL_TRACKS:
                        self.store.set_kv(f"risk_state:{t}:{b}", "")
                self.store.set_kv("paused_pairs", json.dumps(sorted(PROFIT_PROFILE_PAUSED_PAIRS)))
                self.store.set_kv("profit_profile_reset_key", reset_tag)
            if self.store.get_kv("profit_profile_version") != PROFIT_PROFILE_V2_VERSION:
                self.store.set_kv("paused_pairs", json.dumps(sorted(PROFIT_PROFILE_PAUSED_PAIRS)))
                for b in ALL_BOOK_TYPES:
                    self.store.set_kv(f"adaptive_bench:{b}", "{}")
                    self.store.set_kv(f"risk_state:{b}", "")
                    for t in ALL_TRACKS:
                        self.store.set_kv(f"adaptive_bench:{t}:{b}", "{}")
                        self.store.set_kv(f"risk_state:{t}:{b}", "")
                self.store.set_kv("v2_epoch", str(time.time()))
                self.store.set_kv("profit_profile_version", PROFIT_PROFILE_V2_VERSION)
        mult_slots = 200 if unbounded else 3
        rf_slots = 200 if unbounded else 3
        book_slots = 200 if unbounded else 2
        vanilla_v7_slots = 200 if unbounded else 4
        mult_risk_cfg = replace(cfg.risk, max_open_positions=mult_slots)
        rf_risk_cfg = replace(cfg.risk, max_open_positions=rf_slots)
        book_risk_cfg = replace(
            cfg.risk,
            max_open_positions=book_slots,
            max_daily_loss_usd=0.0 if unbounded else float(getattr(cfg, "per_book_daily_loss_usd", 12.00) or 12.00),
        )
        vanilla_v7_risk_cfg = replace(
            cfg.risk,
            max_open_positions=vanilla_v7_slots,
            max_daily_loss_usd=0.0 if unbounded else float(getattr(cfg, "per_book_daily_loss_usd", 12.00) or 12.00),
        )
        v8_stake = max(1.0, float(getattr(cfg, "v8_stake_usd", 1.00) or 1.00))
        v8_daily_cap = float(getattr(cfg, "v8_daily_loss_usd", round(5.0 * v8_stake, 2)) or round(5.0 * v8_stake, 2))
        v8_risk_cfg = replace(
            cfg.risk,
            max_open_positions=6,
            fixed_stake=v8_stake,
            max_daily_loss_usd=v8_daily_cap,
            max_consecutive_losses=99,
            loss_cooldown_minutes=0,
            adaptive_bench_enabled=False,
        )

        self._tracks: tuple[str, ...] = (
            tuple(getattr(cfg, "active_tracks", ALL_TRACKS) or ALL_TRACKS)
            if cfg.trade_mode is TradeMode.ARENA else ("v6",)
        )
        if cfg.trade_mode is TradeMode.ARENA:
            self.risk_books = {}
            for t in self._tracks:
                if t == "v8":
                    self.risk_books["v8:multiplier"] = RiskManager(
                        v8_risk_cfg, store=self.store, rf_asset_classes=(),
                        book="v8:multiplier", unbounded_demo=False,
                    )
                    continue
                for b in getattr(cfg, "active_books", ALL_BOOK_TYPES):
                    self.risk_books[f"{t}:{b}"] = RiskManager(
                        mult_risk_cfg if b == "multiplier" else (
                            rf_risk_cfg if b == "rise_fall" else (
                                vanilla_v7_risk_cfg if (t == "v7" and b == "vanilla") else book_risk_cfg
                            )
                        ),
                        store=self.store, rf_asset_classes=cfg.rf_allowed_assets, book=f"{t}:{b}",
                        unbounded_demo=unbounded,
                    )
        elif cfg.trade_mode is TradeMode.HYBRID and cfg.hybrid_isolated_risk:
            self.risk_books = {
                "multiplier": RiskManager(mult_risk_cfg, store=self.store,
                                          rf_asset_classes=cfg.rf_allowed_assets,
                                          book="multiplier"),
                "rise_fall": RiskManager(rf_risk_cfg, store=self.store,
                                         rf_asset_classes=cfg.rf_allowed_assets,
                                         book="rise_fall"),
            }
        elif cfg.trade_mode is TradeMode.TURBOS:
            t_manager = RiskManager(book_risk_cfg, store=self.store,
                                    rf_asset_classes=cfg.rf_allowed_assets,
                                    book="turbos")
            self.risk_books = {"turbos": t_manager, "multiplier": t_manager, "rise_fall": t_manager}
        elif cfg.trade_mode is TradeMode.RISE_FALL:
            rf_manager = RiskManager(rf_risk_cfg, store=self.store,
                                     rf_asset_classes=cfg.rf_allowed_assets,
                                     book="rise_fall")
            self.risk_books = {"multiplier": rf_manager, "rise_fall": rf_manager}
        else:
            shared = RiskManager(mult_risk_cfg, store=self.store,
                                 rf_asset_classes=cfg.rf_allowed_assets,
                                 book="multiplier")
            self.risk_books = {"multiplier": shared, "rise_fall": shared}
        # Legacy alias: used for book-agnostic tasks (kill switch, flattening,
        # global status). Position accounting always goes through _book_for().
        if cfg.trade_mode is TradeMode.RISE_FALL:
            self.risk = self.risk_books["rise_fall"]
        elif cfg.trade_mode is TradeMode.TURBOS:
            self.risk = self.risk_books["turbos"]
        else:
            self.risk = (
                self.risk_books.get("multiplier")
                or self.risk_books.get("v6:multiplier")
                or self.risk_books.get("v7:multiplier")
                or next(iter(self.risk_books.values()))
            )
        self._cfg_sym_map: Dict[str, SymbolConfig] = {s.symbol: s for s in cfg.symbols}
        self._closed_markets: set[str] = set()
        self._verified_open_markets: set[str] = set()
        self._feed_backoff_until: Dict[str, float] = {}
        # Equity for sizing/limits must include the other book's open stakes,
        # while closed-market positions do not consume active open slots.
        for name, book in self.risk_books.items():
            others = [b for n, b in self.risk_books.items() if n != name and b is not book]
            if others:
                book.other_stakes_fn = (
                    lambda others=others: sum(p.stake for b in others
                                              for p in b.open_positions.values()))
            book.is_market_open_fn = (lambda sym, _self=self: not _self._is_symbol_market_closed(sym))
        # Dynamic symbol ownership in HYBRID mode is derived from each book's
        # open positions: the book that opens first holds the symbol until the
        # contract closes. This is not a static split — both books scan their
        # full capability sets.
        self.gemini = GeminiAdvisor()
        self.timemachine = DerivTimeMachine(
            replays=getattr(cfg, "timemachine_replays", 5000),
            rf_edge_hurdle=getattr(cfg, "timemachine_rf_hurdle", 0.550),
            mult_min_ev_usd=getattr(cfg, "timemachine_mult_min_ev", 0.020)
        )
        self.exit_planner = DerivExitPlanner(
            risk_unit_usd=getattr(cfg.risk, "max_loss_cut_usd", 0.20),
            tier1_r=1.0,
            tier2_r=1.5,
            tier3_r=2.5,
            trail_fraction=getattr(cfg.risk, "trail_profit_fraction", 0.75),
            green_shield_lock_usd=0.10,
        )
        self.telegram = TelegramNotifier(
            bot_token=cfg.telegram.bot_token,
            chat_id=cfg.telegram.chat_id,
            enabled=cfg.telegram.enabled,
        )
        self._last_audit_report_time: float = 0.0
        self._last_bar_close_minute: int = -1
        self._last_candle_resync_time: float = time.time()
        self._last_feed_watchdog_time: float = time.time()
        self._weekend_flattened: bool = False

        self.symbols: Dict[str, SymbolConfig] = {}
        self.feeds: Dict[str, CandleFeed] = {}
        self._feed_subs = []
        self._sym_subs: Dict[str, object] = {}
        self._contract_subs: Dict[int, object] = {}
        self._active_trackers: Dict[int, ActiveTradeTracker] = {}
        self._in_flight_orders: set[tuple[str, str]] = set()
        self._pair_last_open: Dict[tuple[str, str], float] = {}
        self._pair_meta: Dict[tuple[str, str], dict] = {}
        self._live_scan_status: Dict[str, dict] = {}
        self._live_scan_saved_ts: float = 0.0
        self._v8_last_bar_ts: Dict[str, int] = {}
        self._v8_last_poll_slot: int = -1
        self._v8_in_flight: set[str] = set()
        self._v8_leg_status: Dict[str, str] = {}
        cap_keys = (
            [f"{t}:{b}" for t in self._tracks for b in (("multiplier",) if t == "v8" else ALL_BOOK_TYPES)]
            if cfg.trade_mode is TradeMode.ARENA else list(ALL_BOOK_TYPES)
        )
        self._arena_capabilities: Dict[str, Dict[str, dict]] = {b: {} for b in cap_keys}
        self._finalized: set[int] = set()
        self._entry_set: set[int] = set()
        self._shadow_open: Dict[tuple[str, str], dict] = {}
        self._last_market_refresh: float = time.time()
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._stop = asyncio.Event()
        self._tasks: list[asyncio.Task] = []
        self._flattened = False

    # ------------------------------------------------------------------ #
    # Strategy & market-state isolation helpers
    # ------------------------------------------------------------------ #
    def _is_symbol_market_closed(self, symbol: str) -> bool:
        """Return True when a symbol's market is known closed (weekend or broker holiday)."""
        now = time.time()
        if symbol in self._closed_markets or now < self._feed_backoff_until.get(symbol, 0.0):
            return True
        sc = self.symbols.get(symbol) or self._cfg_sym_map.get(symbol)
        if sc and _is_fx_weekend_closed(now) and sc.asset_class in (AssetClass.FOREX, AssetClass.COMMODITIES):
            return True
        return False

    def _mark_market_closed(self, symbol: str, backoff_sec: float = 1800.0) -> None:
        self._closed_markets.add(symbol)
        self._verified_open_markets.discard(symbol)
        self._feed_backoff_until[symbol] = max(self._feed_backoff_until.get(symbol, 0.0), time.time() + backoff_sec)

    def _active_tracks(self) -> tuple[str, ...]:
        if self.cfg.trade_mode is TradeMode.ARENA:
            return tuple(getattr(self.cfg, "active_tracks", ALL_TRACKS) or ALL_TRACKS)
        return ("v6",)

    def _book_key(self, contract_type: str, strategy_version: str = "v6") -> str:
        """Canonical ledger key (`v6:vanilla` in parallel ARENA mode, or bare contract_type)."""
        sv = str(strategy_version or "v6").lower()
        key = f"{sv}:{contract_type}"
        if key in self.risk_books:
            return key
        return contract_type

    def _book_for(self, contract_type: str, strategy_version: Optional[str] = None) -> RiskManager:
        """Return the risk ledger that owns this (strategy_version, contract_type)."""
        if ":" in contract_type and contract_type in self.risk_books:
            return self.risk_books[contract_type]
        if strategy_version:
            k = f"{str(strategy_version).lower()}:{contract_type}"
            if k in self.risk_books:
                return self.risk_books[k]
        for cand in (contract_type, f"v6:{contract_type}", f"v7:{contract_type}", f"v8:{contract_type}"):
            if cand in self.risk_books:
                return self.risk_books[cand]
        return self.risk_books.get("multiplier") or self.risk

    def _active_books(self) -> tuple[str, ...]:
        m = self.cfg.trade_mode
        if m is TradeMode.ARENA:
            return getattr(self.cfg, "active_books", ALL_BOOK_TYPES)
        if m is TradeMode.HYBRID:
            return ("multiplier", "rise_fall")
        if m is TradeMode.TURBOS:
            return ("turbos",)
        if m is TradeMode.RISE_FALL:
            return ("rise_fall",)
        return ("multiplier",)

    def _leg_enabled(self, book: str, symbol: str) -> bool:
        """Apply optional per-book allow-list (empty = all capable symbols)."""
        if book == "rise_fall":
            wl = self.cfg.hybrid_rf_symbols
        elif book == "multiplier":
            wl = self.cfg.hybrid_mult_symbols
        else:
            wl = ()
        return not wl or symbol.upper() in {s.upper() for s in wl}

    def _scan_contract_type(self, symbol: str, sc: SymbolConfig) -> str:
        """Contract type used for the legacy engine scan."""
        if self.cfg.trade_mode is TradeMode.RISE_FALL:
            return "rise_fall"
        if self.cfg.trade_mode is TradeMode.TURBOS:
            return "turbos"
        if self.cfg.trade_mode is TradeMode.MULTIPLIER:
            return "multiplier"
        if self.cfg.hybrid_signal_priority == "rise_fall" and sc.supports_rise_fall and self._leg_enabled("rise_fall", symbol):
            return "rise_fall"
        if sc.supports_multiplier and self._leg_enabled("multiplier", symbol):
            return "multiplier"
        if sc.supports_rise_fall and self._leg_enabled("rise_fall", symbol):
            return "rise_fall"
        return "multiplier"

    def _reconcile_books_from_store(self, balance: float, verbose: bool = False) -> None:
        """Reconcile every isolated risk book strictly from its own (track, contract_type) stats today."""
        if not (self.store and hasattr(self.store, "get_day_stats")):
            return
        try:
            seen_books = set()
            multi_book = len(self.risk_books) > 1
            for name, book in self.risk_books.items():
                if id(book) in seen_books:
                    continue
                seen_books.add(id(book))
                if ":" in name:
                    sv, ct = name.split(":", 1)
                else:
                    sv, ct = None, name
                try:
                    b_stats = self.store.get_day_stats(
                        0, "entry", contract_type=ct if multi_book else None, strategy_version=sv
                    )
                except TypeError:
                    try:
                        b_stats = self.store.get_day_stats(0, "entry", contract_type=ct if multi_book else None)
                    except TypeError:
                        b_stats = self.store.get_day_stats(0, "entry")
                b_pnl = float(b_stats.get("pnl", 0.0) or 0.0)
                b_trades = int(b_stats.get("total_trades", 0) or 0)
                book.realized_pnl_today = b_pnl
                book.peak_realized_pnl_today = max(book.peak_realized_pnl_today, b_pnl)
                book.trades_today = b_trades
                book.reconcile_equity(balance)
                book._save()
                if verbose:
                    log.info("Book [%s] reconciled: PnL %+.2f USD (%d trades, halted=%s)",
                             name.upper(), book.realized_pnl_today, book.trades_today, book.daily_limit_hit())
        except Exception as exc:
            if verbose:
                log.warning("Risk ledger reconciliation skipped: %s", exc)

    def _cross_strategy_holder(self, symbol: str, contract_type: str) -> Optional[RiskManager]:
        """Return another book if cross-symbol blocking is enabled and holds this symbol."""
        if not self.cfg.hybrid_block_cross_symbol:
            return None
        own = self._book_for(contract_type)
        for name, book in self.risk_books.items():
            if name != contract_type and book is not own and book.has_open_on_symbol(symbol):
                return book
        return None

    def _track_realized_pnl(self, track: str) -> float:
        """Sum today's realized PnL across ledgers belonging to `track`."""
        seen = set()
        total = 0.0
        prefix = f"{track}:"
        for name, book in self.risk_books.items():
            belongs = name.startswith(prefix) or (track == "v6" and ":" not in name)
            if belongs and id(book) not in seen:
                seen.add(id(book))
                total += float(getattr(book, "realized_pnl_today", 0.0) or 0.0)
        return total

    def _global_daily_loss_hit(self, track: Optional[str] = None) -> bool:
        """Independent per-track daily loss circuit breaker (-global_daily_loss_usd per track).
        V6 and V7 each get their own -$4.00 daily allowance so neither halts the other.
        When `track` is None, returns True only when EVERY active track is halted.
        """
        if getattr(self, "_unbounded_demo", False):
            return False
        if track == "v8":
            v8_lim = float(getattr(self.cfg, "v8_daily_loss_usd", 5.0) or 5.0)
            return v8_lim > 0 and self._track_realized_pnl("v8") <= -v8_lim
        lim = float(getattr(self.cfg, "global_daily_loss_usd", 0.0) or 0.0)
        if lim <= 0:
            return False
        if track is not None:
            return self._track_realized_pnl(track) <= -lim
        tracks = self._active_tracks()
        return all(self._global_daily_loss_hit(t) for t in tracks)

    def _risk_snapshot(self) -> dict:
        """Aggregate status across all active isolated books."""
        unique_books = []
        seen = set()
        for name, book in self.risk_books.items():
            if id(book) not in seen:
                seen.add(id(book))
                unique_books.append((name, book.status()))
        if not unique_books:
            return {}
        base = dict(unique_books[0][1])
        if len(unique_books) > 1:
            base["realized_pnl_today"] = sum(s["realized_pnl_today"] for _, s in unique_books)
            base["trades_today"] = sum(s["trades_today"] for _, s in unique_books)
            base["open"] = sum(s["open"] for _, s in unique_books)
            base["consecutive_losses"] = max(s["consecutive_losses"] for _, s in unique_books)
            base["halted"] = all(s["halted"] for _, s in unique_books)
            base["daily_limit_hit"] = all(s["daily_limit_hit"] for _, s in unique_books) or self._global_daily_loss_hit()
            base["daily_profit_target_hit"] = False
            for name, s in unique_books:
                base[name] = s
        else:
            base["daily_limit_hit"] = bool(base.get("daily_limit_hit")) or self._global_daily_loss_hit()
        return base

    async def preflight(self) -> None:
        await self.client.connect()
        bal = await self.client.get_balance()
        log.info("Account %s | balance %.2f | env=%s", self.client.account.get("loginid"),
                 bal, self.cfg.deriv.environment.value)
        errors, warnings = self._account_economics(bal)
        for w in warnings:
            log.warning("Account economics: %s", w)
        for e in errors:
            log.error("Account economics: %s", e)
        await self._validate_symbols()
        log.info("Tradable symbols: %s", list(self.symbols))

    def _account_economics(self, balance: float) -> tuple[list[str], list[str]]:
        """Find configurations that cannot place a single Rise/Fall trade.

        Rise/Fall sizes at `fixed_stake`, but every entry is also capped by
        `max_total_open_risk * equity`. If that cap is below the stake, the
        risk manager vetoes 100% of entries: the bot looks alive while doing
        nothing. On a $10 account the default 3% cap is $0.30 against a $1
        stake, and even the 6% hard ceiling is only $0.60, so $10 is not
        tradeable at a $1 stake under any configuration.

        Returns (errors, warnings). Errors are fatal on a real-money start.
        """
        rc = self.cfg.risk
        stake = rc.fixed_stake if rc.fixed_stake > 0 else rc.min_stake
        cap_pct = min(rc.max_total_open_risk, HARD_MAX_TOTAL_OPEN_RISK)
        cap_usd = cap_pct * balance
        min_funding = stake / cap_pct if cap_pct > 0 else float("inf")
        errors: list[str] = []
        warnings: list[str] = []

        if balance < rc.min_balance:
            errors.append(
                f"balance ${balance:.2f} < MIN_BALANCE ${rc.min_balance:.2f}; "
                f"every entry is vetoed")
        if cap_usd < stake:
            errors.append(
                f"MAX_TOTAL_OPEN_RISK {cap_pct*100:.0f}% of ${balance:.2f} = "
                f"${cap_usd:.2f} < fixed stake ${stake:.2f}, so every Rise/Fall "
                f"entry is vetoed. Fund to >= ${min_funding:.2f}, lower FIXED_STAKE, "
                f"or raise MAX_TOTAL_OPEN_RISK (hard ceiling "
                f"{HARD_MAX_TOTAL_OPEN_RISK*100:.0f}%).")
        if rc.max_daily_drawdown * balance < stake:
            warnings.append(
                f"MAX_DAILY_DRAWDOWN {rc.max_daily_drawdown*100:.0f}% of "
                f"${balance:.2f} = ${rc.max_daily_drawdown*balance:.2f} < one "
                f"${stake:.2f} loss: the day halts after a single loss")

        if self.cfg.deriv.environment is Environment.LIVE:
            if not rc.rf_edge_guard:
                errors.append(
                    "LIVE with RF_EDGE_GUARD_ENABLED=false: no evidence gate on a "
                    "real account")
            elif rc.rf_edge_min_trades > RiskConfig.rf_edge_min_trades:
                errors.append(
                    f"LIVE with RF_EDGE_MIN_TRADES={rc.rf_edge_min_trades} "
                    f"(exploration mode; default {RiskConfig.rf_edge_min_trades}). "
                    f"The guard would not veto entries until that many closed "
                    f"trades. Set RF_EDGE_MIN_TRADES="
                    f"{RiskConfig.rf_edge_min_trades} for real money.")
            if balance < 20 * stake:
                warnings.append(
                    f"LIVE with ${balance:.2f} against a ${stake:.2f} stake: at the "
                    f"measured 49.1% win rate and 0.908 payout, a Monte Carlo of "
                    f"this exact setup is ruined before doubling in ~82% of runs")
        return errors, warnings

    def _rf_asset_allowed(self, sc: SymbolConfig) -> bool:
        """Rise/Fall allowed exclusively for Synthetics (88%-95%+ payouts). Forex binary options banned."""
        return getattr(sc.asset_class, "value", str(sc.asset_class)).lower() == "synthetic"

    def _rf_session_allowed(self, sc: SymbolConfig) -> bool:
        """Restricts Forex and Commodities Rise/Fall entries to London & NY liquid hours (13:00 to 22:30 IST).
        Synthetics (Crash/Boom, Volatility indices) trade 24/7 without session restriction.
        Multipliers trade 24/7 without session restriction.
        """
        asset_class = sc.asset_class.value.lower()
        if asset_class not in ("forex", "commodities"):
            return True

        # Current IST time (UTC + 5 hours 30 minutes)
        ist_now = datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)
        minute_of_day = ist_now.hour * 60 + ist_now.minute

        # 13:00 IST is 13 * 60 = 780; 22:30 IST is 22 * 60 + 30 = 1350
        in_window = (780 <= minute_of_day <= 1350)
        if not in_window:
            log.debug("%s: Rise/Fall paused outside London/NY window (13:00–22:30 IST; current %02d:%02d IST)",
                      sc.symbol, ist_now.hour, ist_now.minute)
        return in_window

    def get_market_session(self) -> str:
        """
        Determines current trading session based on Indian Standard Time (IST):
          - 'golden': High-liquidity power hours (06:00-07:30, 11:00-13:00, 17:00-20:00 IST)
                      Trades standard high-expectancy setups: Time Machine hurdle >= 70%, max open = 3.
          - 'dead_zone': Consolidation hours (07:30-11:00, 13:00-17:00, 20:00-22:30 IST)
                         Switches to Ultra-Selective Sniper Gate: Time Machine hurdle >= 85%, Score >= 4.5,
                         max open = 1 (single position only, zero wave risk!), goldmine assets only.
          - 'sleep': Late night / overnight (22:30-06:00 IST) -> Fully paused (spreads widen).
        """
        ist_now = datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)
        mins = ist_now.hour * 60 + ist_now.minute

        # 1. Golden Windows: 06:00-07:30, 11:00-13:00, 17:00-20:00 IST
        if (360 <= mins <= 450) or (660 <= mins <= 780) or (1020 <= mins <= 1200):
            return "golden"

        # 2. Consolidation / Dead Zones: 07:30-11:00, 13:00-17:00, 20:00-22:30 IST
        if (451 <= mins <= 659) or (781 <= mins <= 1019) or (1201 <= mins <= 1350):
            return "dead_zone"

        # 3. Overnight: 22:30 - 06:00
        return "sleep"

    def _is_active_trading_hour(self) -> bool:
        """24/7 continuous reverse contrarian trading across day and full night sessions."""
        return True

    async def _validate_symbols(self, symbols_subset: Optional[list] = None) -> None:
        """Keep only symbols that are actively open today and supported under the selected trade_mode."""
        market_status = {}
        for attempt in range(2):
            try:
                res = await self.client.request({"active_symbols": "brief"})
                for s in res.get("active_symbols", []):
                    sym = s.get("underlying_symbol", s.get("symbol"))
                    market_status[sym] = s
                if market_status:
                    break
            except Exception as exc:
                if attempt == 0:
                    await asyncio.sleep(0.5)
                else:
                    log.warning("Could not fetch active_symbols brief (%s); will verify individually", exc)
        was_closed_before = set(self._closed_markets)

        mode = self.cfg.trade_mode
        active_books = set(self._active_books())
        active_tracks = self._active_tracks()
        cap_targets = (
            [f"{t}:{b}" for t in active_tracks for b in active_books]
            if mode is TradeMode.ARENA else list(active_books)
        )
        stake = float(self.cfg.risk.fixed_stake if self.cfg.risk.fixed_stake > 0 else 1.0)
        targets = list(symbols_subset) if symbols_subset is not None else list(self.cfg.symbols)
        log.info("Validating %d symbols under trade mode: %s (tracks=%s, active_books=%s, stake=$%.2f)",
                 len(targets), mode.value.upper(), list(active_tracks), sorted(active_books), stake)

        def _cap_rec(sym: str, asset_cls: str, eligible: bool, reason: str = "", info_txt: str = "") -> dict:
            return {"symbol": sym, "asset_class": asset_cls, "eligible": eligible, "reason": reason, "info": info_txt}

        def _set_cap(book_name: str, sym: str, asset_cls: str, eligible: bool, reason: str = "", info_txt: str = "") -> None:
            if mode is TradeMode.ARENA:
                for t in active_tracks:
                    self._arena_capabilities.setdefault(f"{t}:{book_name}", {})[sym] = _cap_rec(
                        sym, asset_cls, eligible, reason, info_txt
                    )
            else:
                self._arena_capabilities.setdefault(book_name, {})[sym] = _cap_rec(
                    sym, asset_cls, eligible, reason, info_txt
                )

        for sc in targets:
            if not sc.enabled:
                continue

            if sc.symbol in market_status:
                s_info = market_status[sc.symbol]
                if s_info.get("exchange_is_open") == 0 or s_info.get("is_trading_suspended") == 1:
                    self._mark_market_closed(sc.symbol)
                    self.symbols.pop(sc.symbol, None)
                    log.info("%s: market is closed or suspended; skipping", sc.symbol)
                    for ck in cap_targets:
                        self._arena_capabilities.setdefault(ck, {})[sc.symbol] = _cap_rec(
                            sc.symbol, sc.asset_class.value, False, "market_closed"
                        )
                    continue
                self._closed_markets.discard(sc.symbol)
                self._verified_open_markets.add(sc.symbol)
            elif sc.symbol in was_closed_before:
                self._mark_market_closed(sc.symbol)
                continue

            try:
                await asyncio.sleep(0.18)
                info = await self.client.contracts_for(sc.symbol)
                avail = info.get("available", [])

            # 1. Multiplier
                mult_contracts = [c for c in avail if c.get("contract_category") == "multiplier"]
                has_mult_raw = sc.supports_multiplier and ("multiplier" in active_books) and len(mult_contracts) > 0
                eff_mult = sc.multiplier
                if has_mult_raw:
                    allowed = mult_contracts[0].get("multiplier_range", [])
                    if allowed and eff_mult not in allowed:
                        eff_mult = min(allowed, key=lambda x: abs(x - eff_mult))
                sym_u = sc.symbol.upper()
                has_mult = False
                if mode is TradeMode.ARENA:
                    for t in active_tracks:
                        if t == "v8":
                            v8_legs = [lg for lg in V8_LEGS if lg.symbol.upper() == sym_u]
                            v8_ok = bool(has_mult_raw and v8_legs)
                            has_mult = has_mult or v8_ok
                            if v8_ok:
                                v8_info = " + ".join(f"{lg.timeframe} {lg.strategy} x{lg.multiplier}" for lg in v8_legs)
                                v8_rsn = ""
                            else:
                                v8_info = ""
                                v8_rsn = "v8_excluded" if not v8_legs else ("unsupported" if "multiplier" in active_books else "disabled")
                            self._arena_capabilities.setdefault("v8:multiplier", {})[sc.symbol] = _cap_rec(
                                sc.symbol, sc.asset_class.value, v8_ok, v8_rsn, v8_info
                            )
                            continue
                        spec_tbl = _V7_MULT_SPECS if t == "v7" else _V6_MULT_SPECS
                        spec = spec_tbl.get(sym_u)
                        t_ok = bool(has_mult_raw and spec)
                        has_mult = has_mult or t_ok
                        if not has_mult_raw:
                            m_reason = "v3_excluded" if not sc.supports_multiplier else ("unsupported" if "multiplier" in active_books else "disabled")
                            m_info = ""
                        elif not spec:
                            m_reason = "v7_only" if (t == "v6" and sym_u in _V7_MULT_SPECS) else ("v6_only" if (t == "v7" and sym_u in _V6_MULT_SPECS) else "v3_excluded")
                            m_info = ""
                        else:
                            m_reason = ""
                            if t == "v7":
                                mult_min = 5 if sc.granularity <= 300 else 15
                            else:
                                mult_min = 15 if sym_u == "FRXEURUSD" else (5 if (sym_u in ("R_50", "R_75") and sc.granularity == 60) else max(1, sc.granularity // 60))
                            m_info = f"{mult_min}m • x{eff_mult} ({spec[0]} + 1h Trend)" if (t == "v7" and sym_u == "CRYETHUSD") else f"{mult_min}m • x{eff_mult} ({spec[0]})"
                        self._arena_capabilities.setdefault(f"{t}:multiplier", {})[sc.symbol] = _cap_rec(
                            sc.symbol, sc.asset_class.value, t_ok, m_reason, m_info
                        )
                else:
                    has_mult = has_mult_raw
                    mult_min = 5 if (sym_u in ("R_50", "R_75") and sc.granularity == 60) else max(1, sc.granularity // 60)
                    _set_cap(
                        "multiplier", sc.symbol, sc.asset_class.value, has_mult,
                        "" if has_mult else ("v3_excluded" if not sc.supports_multiplier else "unsupported"),
                        f"{mult_min}m • x{eff_mult}" if has_mult else ""
                    )

                # 2. Rise/Fall (V3 strictly curated to verified 15m stpRNG edge)
                rf_contracts = [c for c in avail if c.get("contract_category") == "callput" and c.get("contract_type") in ("CALL", "PUT")]
                has_rf = sc.supports_rise_fall and ("rise_fall" in active_books) and len(rf_contracts) > 0
                rf_dur_ok = has_rf and (sc.asset_class != AssetClass.FOREX or any("m" in str(c.get("min_contract_duration", "")) for c in rf_contracts))
                rf_ok = has_rf and rf_dur_ok and (mode is TradeMode.ARENA or self._rf_asset_allowed(sc))
                rf_reason = "" if rf_ok else ("v3_excluded" if not sc.supports_rise_fall else ("unsupported" if not rf_contracts else "policy_excluded"))
                rf_dur_lbl = "5m Calm MR" if (rf_ok and sym_u == "STPRNG") else (f"{self.cfg.rise_fall_duration}{self.cfg.rise_fall_duration_unit}")
                _set_cap(
                    "rise_fall", sc.symbol, sc.asset_class.value, rf_ok, rf_reason, f"{rf_dur_lbl} CALL/PUT" if rf_ok else ""
                )

                # 3. Turbos (probe min_stake <= stake & valid payout_per_point)
                tb_contracts = [c for c in avail if c.get("contract_category") == "turbos"]
                has_turbos = False
                if tb_contracts and sc.supports_turbos and "turbos" in active_books:
                    try:
                        ppp_val = "0.1"
                        try:
                            rp = await self.client.request({
                                "proposal": 1, "amount": round(stake, 2), "basis": "stake",
                                "contract_type": "TURBOSLONG", "currency": self.cfg.deriv.currency,
                                "underlying_symbol": sc.symbol, "duration": 30, "duration_unit": "m",
                                "payout_per_point": ppp_val,
                            })
                        except DerivAPIError as exc:
                            if "payout per points are" in str(exc):
                                choices = [x.strip().rstrip(".") for x in str(exc).split("are")[-1].split(",")]
                                ppp_val = choices[min(2, len(choices) // 2)]
                                rp = await self.client.request({
                                    "proposal": 1, "amount": round(stake, 2), "basis": "stake",
                                    "contract_type": "TURBOSLONG", "currency": self.cfg.deriv.currency,
                                    "underlying_symbol": sc.symbol, "duration": 30, "duration_unit": "m",
                                    "payout_per_point": ppp_val,
                                })
                            else:
                                raise
                        pr = rp["proposal"]
                        det = pr.get("contract_details") or {}
                        dist = abs(float(pr.get("barrier_spot_distance") or det.get("barrier_spot_distance") or 0.0))
                        fee = max(0.0, 1.0 - float(ppp_val) * dist)
                        has_turbos = True
                        self._pair_meta[("turbos", sc.symbol)] = {"ppp": ppp_val, "fee": fee, "dist": dist}
                        _set_cap("turbos", sc.symbol, sc.asset_class.value, True, "", f"30m • {ppp_val}/pt • ${fee:.3f} fee")
                    except Exception as exc:
                        if isinstance(exc, DerivAPIError) and exc.code == "RateLimit":
                            has_turbos = True
                            self._pair_meta[("turbos", sc.symbol)] = {"ppp": "0.1", "fee": 0.0, "dist": 0.0}
                            _set_cap("turbos", sc.symbol, sc.asset_class.value, True, "", "30m • auto ppp")
                        else:
                            _set_cap("turbos", sc.symbol, sc.asset_class.value, False, str(exc)[:48])
                else:
                    _set_cap("turbos", sc.symbol, sc.asset_class.value, False, "v3_excluded" if not sc.supports_turbos else "unsupported")

                # 4. Vanilla (V6: R_25 30m | V7 Structure: R_25 30m HL/LH+MTF+Win-Stack)
                vn_contracts = [c for c in avail if c.get("contract_category") == "vanilla"]
                has_vanilla = False
                v_bar_label = "+0.00"
                v_probe_dur = 30 if sym_u in ("R_25", "1HZ100V") else 10
                if vn_contracts and sc.supports_vanilla and "vanilla" in active_books:
                    try:
                        bar_str = "+0.00"
                        try:
                            rp = await self.client.request({
                                "proposal": 1, "amount": round(stake, 2), "basis": "stake",
                                "contract_type": "VANILLALONGCALL", "currency": self.cfg.deriv.currency,
                                "underlying_symbol": sc.symbol, "duration": v_probe_dur, "duration_unit": "m",
                                "barrier": bar_str,
                            })
                        except DerivAPIError as exc:
                            if "Barriers available are" in str(exc):
                                b_choices = [x.strip().rstrip(".") for x in str(exc).split("are")[-1].split(",")]
                                bar_str = min(b_choices, key=lambda st: abs(float(st)))
                                rp = await self.client.request({
                                    "proposal": 1, "amount": round(stake, 2), "basis": "stake",
                                    "contract_type": "VANILLALONGCALL", "currency": self.cfg.deriv.currency,
                                    "underlying_symbol": sc.symbol, "duration": v_probe_dur, "duration_unit": "m",
                                    "barrier": bar_str,
                                })
                            else:
                                raise
                        has_vanilla = True
                        v_bar_label = bar_str
                        self._pair_meta[("vanilla", sc.symbol)] = {"barrier": bar_str}
                    except Exception as exc:
                        if isinstance(exc, DerivAPIError) and exc.code == "RateLimit":
                            has_vanilla = True
                            v_bar_label = "auto"
                            self._pair_meta[("vanilla", sc.symbol)] = {"barrier": "+0.00"}
                        else:
                            _set_cap("vanilla", sc.symbol, sc.asset_class.value, False, str(exc)[:48])
                else:
                    _set_cap("vanilla", sc.symbol, sc.asset_class.value, False, "v3_excluded")
                if has_vanilla:
                    if mode is TradeMode.ARENA:
                        _v7_van_lbl = {
                            "R_25": f"30m Structure+HL/LH+MTF Win-2x ({v_bar_label})",
                        }
                        for t in active_tracks:
                            if t == "v8":
                                continue
                            van_allow = _VANILLA_V7_ALLOWED if t == "v7" else _VANILLA_V6_ALLOWED
                            t_v_ok = sym_u in van_allow
                            if t_v_ok:
                                lbl = _v7_van_lbl.get(sym_u, f"10m Donch20 ({v_bar_label})") if t == "v7" else f"30m CALL / Strict PUT ({v_bar_label})"
                                v_rsn = ""
                            else:
                                lbl = ""
                                v_rsn = "v7_only" if (t == "v6" and sym_u in _VANILLA_V7_ALLOWED) else "v3_excluded"
                            self._arena_capabilities.setdefault(f"{t}:vanilla", {})[sc.symbol] = _cap_rec(
                                sc.symbol, sc.asset_class.value, t_v_ok, v_rsn, lbl
                            )
                    else:
                        _set_cap("vanilla", sc.symbol, sc.asset_class.value, True, "", f"30m CALL / Strict PUT ({v_bar_label})")

                # 5. Higher/Lower
                hl_contracts = [c for c in avail if c.get("contract_category") == "higherlower"]
                has_hl = sc.supports_higher_lower and ("higher_lower" in active_books) and any(
                    str(c.get("min_contract_duration", "")).endswith(("s", "m", "t"))
                    for c in hl_contracts
                )
                _set_cap("higher_lower", sc.symbol, sc.asset_class.value, has_hl, "" if has_hl else "v3_excluded", "5m +0.60x OTM Calm MR" if has_hl else "")

                # 6. Touch/No Touch
                tnt_contracts = [c for c in avail if c.get("contract_category") == "touchnotouch"]
                has_tnt = sc.supports_touch_notouch and ("touch_notouch" in active_books) and any(
                    str(c.get("min_contract_duration", "")).endswith(("s", "m", "t"))
                    for c in tnt_contracts
                )
                _tnt_lbl = {
                    "R_25": "3m ONETOUCH (ADX<20, >=2.05x)",
                    "1HZ10V": "3m ONETOUCH (06-12 IST, >=1.40x)",
                }
                _set_cap("touch_notouch", sc.symbol, sc.asset_class.value, has_tnt, "" if has_tnt else "v3_excluded", _tnt_lbl.get(sc.symbol, "ONETOUCH/NOTOUCH") if has_tnt else "")

                # 7. Accumulator
                ac_contracts = [c for c in avail if c.get("contract_category") == "accumulator"]
                has_accu = False
                if ac_contracts and sc.supports_accumulator and "accumulator" in active_books:
                    try:
                        await self.client.request({
                            "proposal": 1, "amount": round(stake, 2), "basis": "stake",
                            "contract_type": "ACCU", "currency": self.cfg.deriv.currency,
                            "underlying_symbol": sc.symbol, "growth_rate": 0.03,
                        })
                        has_accu = True
                        _set_cap("accumulator", sc.symbol, sc.asset_class.value, True, "", "3% Calm • 25t ($1.09 TP)")
                    except Exception as exc:
                        if isinstance(exc, DerivAPIError) and exc.code == "RateLimit":
                            has_accu = True
                            _set_cap("accumulator", sc.symbol, sc.asset_class.value, True, "", "3% Calm • 25t")
                        else:
                            _set_cap("accumulator", sc.symbol, sc.asset_class.value, False, str(exc)[:48])
                else:
                    _set_cap("accumulator", sc.symbol, sc.asset_class.value, False, "v3_excluded")

                any_ok = (
                    (("multiplier" in active_books) and has_mult)
                    or (("rise_fall" in active_books) and rf_ok)
                    or (("turbos" in active_books) and has_turbos)
                    or (("vanilla" in active_books) and has_vanilla)
                    or (("higher_lower" in active_books) and has_hl)
                    or (("touch_notouch" in active_books) and has_tnt)
                    or (("accumulator" in active_books) and has_accu)
                )
                if not any_ok:
                    continue

                self._closed_markets.discard(sc.symbol)
                self.symbols[sc.symbol] = replace(
                    sc,
                    multiplier=eff_mult,
                    supports_multiplier=has_mult and ("multiplier" in active_books),
                    supports_rise_fall=rf_ok and ("rise_fall" in active_books),
                    supports_turbos=has_turbos and ("turbos" in active_books),
                    supports_vanilla=has_vanilla and ("vanilla" in active_books),
                    supports_higher_lower=has_hl and ("higher_lower" in active_books),
                    supports_touch_notouch=has_tnt and ("touch_notouch" in active_books),
                    supports_accumulator=has_accu and ("accumulator" in active_books),
                )

            except Exception as exc:
                if isinstance(exc, DerivAPIError) and (exc.code == "MarketIsClosed" or "closed" in exc.message.lower()):
                    self._mark_market_closed(sc.symbol)
                    self.symbols.pop(sc.symbol, None)
                    log.info("%s: market is closed (%s); skipping", sc.symbol, exc.message)
                    for ck in cap_targets:
                        self._arena_capabilities.setdefault(ck, {})[sc.symbol] = _cap_rec(
                            sc.symbol, sc.asset_class.value, False, "market_closed"
                        )
                elif sc.symbol in was_closed_before or (
                    not market_status and sc.asset_class in (AssetClass.FOREX, AssetClass.COMMODITIES)
                ):
                    self._mark_market_closed(sc.symbol)
                    self.symbols.pop(sc.symbol, None)
                    log.info("%s: cannot confirm market open (%s); keeping closed", sc.symbol, exc)
                else:
                    log.info("%s: contracts_for notice (%s); using config capabilities", sc.symbol, exc)
                    self.symbols[sc.symbol] = sc

        if self.store and hasattr(self.store, "set_kv"):
            try:
                self.store.set_kv("arena_capabilities", json.dumps(self._arena_capabilities))
            except Exception as exc:
                log.debug("Failed saving arena_capabilities: %s", exc)

        for b in sorted(self._arena_capabilities.keys()):
            elig = sorted(s for s, rec in self._arena_capabilities.get(b, {}).items() if rec.get("eligible"))
            log.info("BOOK [%s] eligible symbols (%d): %s", b.upper(), len(elig), elig)

    async def _recover_open_trades(self) -> None:
        """Re-attach contracts that were open when we last stopped,
        reconciling both local store and live broker portfolio cleanly.
        """
        known_cids = set()
        now_ts = time.time()
        try:
            broker_contracts = await self.client.portfolio()
        except Exception as exc:
            log.warning("Could not fetch broker portfolio on startup: %s", exc)
            broker_contracts = None

        live_broker_ids = (
            {c.get("contract_id") for c in broker_contracts if c.get("contract_id")}
            if broker_contracts is not None else None
        )

        from config import DEFAULT_SYMBOLS
        default_sym_map = {s.symbol: s for s in DEFAULT_SYMBOLS}
        for t in self.store.open_trades():
            cid = t["contract_id"]
            en_t = float(t.get("entry_time") or 0.0)
            ctype = t.get("contract_type", "multiplier") or "multiplier"

            # If broker says this contract is already settled/gone, reconcile exact final PnL cleanly
            if live_broker_ids is not None and cid not in live_broker_ids:
                try:
                    poc_res = await self.client._request({"proposal_open_contract": 1, "contract_id": cid})
                    poc = poc_res.get("proposal_open_contract", {})
                    pnl = float(poc.get("profit", 0.0))
                    exit_price = float(poc.get("exit_tick") or poc.get("sell_spot") or poc.get("current_spot") or t.get("entry_price") or 0.0)
                    exit_ts = _safe_exit_ts(poc, en_t)
                except Exception:
                    pnl = 0.0
                    exit_price = float(t.get("entry_price") or 0.0)
                    exit_ts = en_t + 180.0
                log.info("Settling previously-open contract #%s (%s) missing from live broker portfolio: pnl=%+.2f",
                         cid, t.get("symbol"), pnl)
                self.store.log_close_trade(contract_id=cid, exit_price=exit_price, pnl=pnl, exit_time=exit_ts)
                self._active_trackers.pop(cid, None)
                sym_settle = str(t.get("symbol") or "")
                for _bk in self.risk_books.values():
                    pos_pop = _bk.open_positions.pop(cid, None)
                    if pnl < 0 and sym_settle and (pos_pop is not None or str(t.get("strategy_version") or "").lower() == _bk._strategy_version()):
                        if exit_ts > float(_bk.last_loss_ts.get(sym_settle, 0.0) or 0.0):
                            _bk.last_loss_ts[sym_settle] = exit_ts
                            _bk._save()
                continue

            if live_broker_ids is None and ((ctype == "rise_fall" and (now_ts - en_t > 1200.0)) or (ctype == "multiplier" and (now_ts - en_t > 72000.0))):
                log.info("Closing stale orphaned trade %s (%s, age %.0fm) from SQLite memory store",
                         cid, t.get("symbol"), (now_ts - en_t) / 60.0)
                self.store.log_close_trade(
                    contract_id=cid,
                    exit_price=float(t.get("entry_price") or 0.0),
                    pnl=0.0,
                    exit_time=en_t + 180.0,
                )
                self._active_trackers.pop(cid, None)
                for _bk in self.risk_books.values():
                    _bk.open_positions.pop(cid, None)
                continue

            known_cids.add(cid)
            sv = str(
                t.get("strategy_version")
                or (self.store.get_kv(f"cid_track:{cid}") if hasattr(self.store, "get_kv") else None)
                or "v6"
            ).lower()
            book_k = self._book_key(ctype, sv)
            self._book_for(ctype, sv).open_positions[cid] = OpenPosition(
                cid, t["symbol"], t["risk_amount"], t["stake"], ctype)
            if self.cfg.trade_mode is TradeMode.HYBRID:
                other = self._book_for("multiplier" if ctype == "rise_fall" else "rise_fall")
                if other is not self._book_for(ctype, sv) and other.has_open_on_symbol(t["symbol"]):
                    log.warning(
                        "Recovered %s contract %s on %s while the other book also holds "
                        "that symbol; both will be managed to close and no new entry "
                        "will open there until they settle.",
                        ctype, cid, t["symbol"])
            sc_rec = self.symbols.get(t["symbol"]) or default_sym_map.get(t["symbol"])
            gran_rec = max(60, int(sc_rec.granularity if sc_rec else 300))
            rec_leg_id = ""
            rec_entry_bar_ts = 0
            if sv == "v8" and hasattr(self.store, "get_kv"):
                rec_leg_id = str(self.store.get_kv(f"cid_leg:{cid}") or "")
                raw_meta = self.store.get_kv(f"cid_meta:{cid}")
                if raw_meta:
                    try:
                        m_obj = json.loads(raw_meta)
                        rec_leg_id = str(m_obj.get("leg_id") or rec_leg_id)
                        rec_entry_bar_ts = int(m_obj.get("entry_bar_ts") or 0)
                    except Exception:
                        pass
                if rec_leg_id in V8_LEG_BY_ID:
                    gran_rec = V8_LEG_BY_ID[rec_leg_id].granularity
            init_bars = max(0, int((now_ts - float(en_t or now_ts)) // gran_rec)) if ctype == "multiplier" else 0
            self._active_trackers[cid] = ActiveTradeTracker(
                contract_id=cid,
                symbol=t["symbol"],
                direction=t.get("direction", "long"),
                stake=t["stake"],
                entry_price=t.get("entry_price", 0.0),
                entry_time=t.get("entry_time", time.time()),
                contract_type=ctype,
                bars_held=init_bars,
                strategy_version=sv,
                book_key=book_k,
                leg_id=rec_leg_id,
                entry_bar_ts=rec_entry_bar_ts,
            )

        # 2. Broker portfolio reconciliation (critical for cloud container restarts)
        if not broker_contracts:
            return
        sorted_contracts = sorted(
            broker_contracts,
            key=lambda c: (float(c.get("purchase_time", 0)), int(c.get("contract_id", 0))),
        )
        for c in sorted_contracts:
            cid = c.get("contract_id")
            if not cid or cid in known_cids:
                continue
            p_time = float(c.get("purchase_time", time.time()))
            exp_time = float(c.get("expiry_time", 0.0))
            ctype_raw = str(c.get("contract_type", "")).lower()
            ctype_u = ctype_raw.upper()
            if "turbo" in ctype_raw:
                ctype = "turbos"
            elif "vanilla" in ctype_raw:
                ctype = "vanilla"
            elif "onetouch" in ctype_raw or "notouch" in ctype_raw:
                ctype = "touch_notouch"
            elif "higher" in ctype_raw or "lower" in ctype_raw:
                ctype = "higher_lower"
            elif "accu" in ctype_raw:
                ctype = "accumulator"
            elif "call" in ctype_raw or "put" in ctype_raw:
                ctype = "rise_fall"
            else:
                ctype = "multiplier"

            # Reject stale binary contracts that expired while container was offline
            if ctype == "rise_fall" and (now_ts - p_time > 600.0 or (exp_time > 0 and now_ts >= exp_time)):
                log.info("Ignoring expired stale broker contract %s on %s (purchased %.0fm ago)",
                         cid, c.get("underlying_symbol"), (now_ts - p_time) / 60.0)
                continue

            known_cids.add(cid)
            sym = c.get("underlying_symbol", "")
            direction = "long" if ("UP" in ctype_u or "CALL" in ctype_u) else "short"
            stake = float(c.get("buy_price", 1.0))
            sc_obj = self.symbols.get(sym) or default_sym_map.get(sym)
            ac_val = sc_obj.asset_class.value if sc_obj else ("forex" if sym.startswith("frx") else ("crypto" if sym.startswith("cry") else "synthetic"))
            mult_val = sc_obj.multiplier if sc_obj else 100

            entry_spot = 0.0
            try:
                poc_init = await self.client._request({"proposal_open_contract": 1, "contract_id": cid})
                poc_d = poc_init.get("proposal_open_contract", {})
                entry_spot = float(poc_d.get("entry_tick") or poc_d.get("entry_spot") or 0.0)
            except Exception:
                pass

            kv_sv = self.store.get_kv(f"cid_track:{cid}") if hasattr(self.store, "get_kv") else None
            adopt_leg_id = ""
            adopt_entry_bar_ts = 0
            if kv_sv in ("v6", "v7", "v8"):
                sv = str(kv_sv)
                if sv == "v8" and hasattr(self.store, "get_kv"):
                    adopt_leg_id = str(self.store.get_kv(f"cid_leg:{cid}") or "")
                    raw_m = self.store.get_kv(f"cid_meta:{cid}")
                    if raw_m:
                        try:
                            m_obj = json.loads(raw_m)
                            adopt_leg_id = str(m_obj.get("leg_id") or adopt_leg_id)
                            adopt_entry_bar_ts = int(m_obj.get("entry_bar_ts") or 0)
                        except Exception:
                            pass
            else:
                sym_u = sym.upper()
                dur_m = round((exp_time - p_time) / 60.0) if (exp_time > p_time > 0) else 30
                p_ist_hr = datetime.fromtimestamp(p_time, tz=timezone(timedelta(hours=5, minutes=30))).hour
                v6_holds_pair = any(
                    tr.symbol == sym and tr.contract_type == ctype and tr.strategy_version == "v6"
                    for tr in self._active_trackers.values()
                )
                if ctype == "multiplier" and ((sym_u in _V7_MULT_SPECS and sym_u not in _V6_MULT_SPECS) or sym_u in ("R_50", "R_10", "1HZ10V")):
                    sv = "v7"
                elif ctype == "multiplier" and sym_u == "CRYETHUSD" and not ((6 <= p_ist_hr < 12) or (16 <= p_ist_hr < 22)):
                    sv = "v7"
                elif ctype == "multiplier" and sym_u == "FRXEURUSD" and (round(p_time / 300.0) % 3) != 0:
                    sv = "v7"
                elif ctype == "vanilla" and (sym_u in ("1HZ100V", "1HZ10V", "1HZ90V") or (sym_u == "R_25" and (dur_m < 20 or not ((6 <= p_ist_hr < 12) or (18 <= p_ist_hr < 24))))):
                    sv = "v7"
                elif self._active_tracks() == ("v7",):
                    sv = "v7"
                elif v6_holds_pair and "v7" in self._active_tracks() and (ctype != "multiplier" or sym_u in _V7_MULT_SPECS):
                    sv = "v7"
                else:
                    sv = "v6"
            if hasattr(self.store, "set_kv"):
                self.store.set_kv(f"cid_track:{cid}", sv)
            book_k = self._book_key(ctype, sv)
            gran_adopt = max(60, int(sc_obj.granularity if sc_obj else 300))
            init_bars = max(0, int((now_ts - p_time) // gran_adopt)) if ctype == "multiplier" else 0

            log.info("Adopting orphaned broker contract %s [%s] on %s (%s, %s, entry=%.4f, age_bars=%d)",
                     cid, sv.upper(), sym, ctype, direction, entry_spot, init_bars)

            self._book_for(ctype, sv).open_positions[cid] = OpenPosition(
                cid, sym, stake, stake, ctype, direction=direction, opened_at=p_time
            )
            self._active_trackers[cid] = ActiveTradeTracker(
                contract_id=cid,
                symbol=sym,
                direction=direction,
                stake=stake,
                entry_price=entry_spot,
                entry_time=p_time,
                contract_type=ctype,
                bars_held=init_bars,
                expiry_time=exp_time,
                strategy_version=sv,
                book_key=book_k,
                leg_id=adopt_leg_id,
                entry_bar_ts=adopt_entry_bar_ts,
            )
            try:
                self.store.log_open_trade(
                    contract_id=cid,
                    symbol=sym,
                    asset_class=ac_val,
                    direction=direction,
                    status="open",
                    entry_time=p_time,
                    entry_price=entry_spot,
                    stake=stake,
                    multiplier=mult_val,
                    risk_amount=stake,
                    sl_amount=0.85 if ctype == "multiplier" else stake,
                    tp_amount=2.50 if ctype == "multiplier" else 0.0,
                    regime="trend",
                    confidence=0.8,
                    score=4.0,
                    indicators={},
                    components={},
                    contract_type=ctype,
                    strategy_version=sv,
                )
            except Exception as db_exc:
                log.warning("Failed persisting adopted contract #%s to SQLite: %s", cid, db_exc)

    async def _sync_recent_broker_trades(self, include_past_days: bool = False) -> None:
        """Reconciles closed contracts from Deriv profit table with pagination.
        Ensures today's post-reset trades survive container restarts and optionally
        backfills up to 7 past IST days for dashboard history without affecting today's risk cap."""
        try:
            ist = timezone(timedelta(hours=5, minutes=30))
            now_ist = datetime.now(timezone.utc).astimezone(ist)
            midnight_ist = int(now_ist.replace(hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc).timestamp())
            today_start = max(midnight_ist, int(get_session_reset_epoch()))

            current_date_to = None
            total_synced = 0
            while True:
                req = {
                    "profit_table": 1,
                    "description": 1,
                    "limit": 100,
                    "sort": "DESC",
                    "date_from": today_start,
                }
                if current_date_to is not None:
                    req["date_to"] = current_date_to

                try:
                    res = await self.client.request(req)
                except Exception as req_exc:
                    log.warning("Broker trade sync batch notice: %s", req_exc)
                    break

                txs = res.get("profit_table", {}).get("transactions", [])
                if not txs:
                    break

                # Save each batch immediately into SQLite so progress is never lost
                ins = self.store.sync_broker_transactions(txs)
                total_synced += ins

                oldest_time = int(txs[-1].get("purchase_time", 0))
                if oldest_time <= today_start or len(txs) < 100:
                    break

                # On periodic syncs, if no new trades were inserted in this batch, we are already caught up
                if ins == 0 and total_synced > 0:
                    break

                current_date_to = oldest_time - 1
                await asyncio.sleep(0.35)

            if total_synced > 0:
                log.info("Broker trade sync: Reconciled %d closed contracts from Deriv profit table for today", total_synced)

            # Backfill available prior IST days (up to 30d) in safe 4-batch chunks to avoid Deriv RateLimit
            if self.store and hasattr(self.store, "set_kv"):
                await self._sync_past_history_chunk(
                    midnight_ist=midnight_ist,
                    today_key=now_ist.strftime("%Y-%m-%d"),
                    max_batches=4 if include_past_days else 3,
                )
        except Exception as exc:
            log.warning("Broker trade sync skipped: %s", exc)

    async def _sync_past_history_chunk(self, midnight_ist: int, today_key: str, max_batches: int = 4) -> None:
        """Incrementally backfill up to 30 IST days of settled trades (< midnight_ist) for dashboard range analysis."""
        if self.store.get_kv("past_days_done_date") == today_key:
            return
        if self.store.get_kv("past_days_cursor_date") != today_key:
            self.store.set_kv("past_days_cursor_date", today_key)
            self.store.set_kv("past_days_cursor_to", str(midnight_ist - 1))

        past_floor = midnight_ist - (30 * 86400)
        raw_to = self.store.get_kv("past_days_cursor_to")
        past_date_to = int(raw_to) if raw_to and str(raw_to).isdigit() else (midnight_ist - 1)
        if past_date_to < past_floor:
            self.store.set_kv("past_days_done_date", today_key)
            return

        past_synced = 0
        reached_end = False
        for _ in range(max_batches):
            try:
                p_res = await self.client.request({
                    "profit_table": 1,
                    "description": 1,
                    "limit": 500,
                    "sort": "DESC",
                    "date_from": past_floor,
                    "date_to": past_date_to,
                })
            except Exception as p_exc:
                log.warning("Past-day broker history sync notice: %s", p_exc)
                break
            p_txs = p_res.get("profit_table", {}).get("transactions", [])
            if not p_txs:
                reached_end = True
                break
            past_synced += self.store.sync_broker_transactions(p_txs)
            oldest_past = int(p_txs[-1].get("purchase_time", 0))
            past_date_to = oldest_past - 1
            if oldest_past <= past_floor or len(p_txs) < 500:
                reached_end = True
                break
            await asyncio.sleep(0.65)

        self.store.set_kv("past_days_cursor_to", str(past_date_to))
        if reached_end:
            self.store.set_kv("past_days_done_date", today_key)
        if past_synced > 0:
            log.info("Past-day broker sync: Backfilled %d settled trades (done=%s)", past_synced, reached_end)

    async def _startup(self) -> None:
        await self.preflight()
        if not self.symbols:
            raise RuntimeError("No tradable symbols after validation.")
        balance = await self.client.get_balance()
        if self.store and hasattr(self.store, "set_kv"):
            self.store.set_kv("account_balance", f"{balance:,.2f} USD")
        errors, warnings = self._account_economics(balance)
        for w in warnings:
            log.warning("Account economics: %s", w)
        if errors:
            raise RuntimeError("Refusing to start: " + " | ".join(errors))
        self.risk.roll_day_if_needed(balance)
        self.risk.reconcile_equity(balance)
        for name, book in self.risk_books.items():
            if book is self.risk:
                continue
            book.roll_day_if_needed(balance)
            book.reconcile_equity(balance)

        # Recover trades that were open when we last stopped (local + broker)
        await self._recover_open_trades()
        await self._sync_recent_broker_trades(include_past_days=True)

        # Reconcile full day risk ledger from broker database (full day record preserved)
        fresh_test = os.getenv("FRESH_TEST_SESSION_TODAY", "false").lower() in ("true", "1", "yes")
        if fresh_test:
            log.info("🌟 ANTI-CONFLUENCE LOSS-MAXIMIZER ACTIVATED: Starting 1-week test from balance $%.2f USD (Shorting Bull Trends, Buying Falling Knives, 30s-45s Expiries)!", balance)
            for name, book in self.risk_books.items():
                book.day_start_equity = balance
                book.realized_pnl_today = 0.0
                book.peak_realized_pnl_today = 0.0
                book.trades_today = 0
                book.consecutive_losses = 0
                book.halted_until = 0.0
                book.profit_lock_halted_until = 0.0
                book.locked_profit_baseline = 0.0
                book.circuit_breaker_used = False
                book.last_close_ts.clear()
                book._save()
        elif self.store and hasattr(self.store, "get_day_stats"):
            self._reconcile_books_from_store(balance, verbose=True)

        for sym, sc in list(self.symbols.items()):
            await self._subscribe_symbol_feed(sym, sc)

        # Track open contracts AFTER all candle streams so market feeds always claim WebSocket slots first
        for cid, tracker in list(self._active_trackers.items()):
            await self._track_contract(cid)
            log.info("Re-attached to open contract %s (%s, %s)",
                     cid, tracker.symbol, tracker.contract_type)

    _SCAN_REASON_TEXT: Dict[str, str] = {
        "vanilla_r25_window": "Paused: outside 06:00–11:45 & 18:00–24:00 IST",
        "vanilla_adx_band": "Waiting: trend strength too weak or too hot",
        "vanilla_ema": "Waiting: fast/slow trend lines not lined up",
        "vanilla_overextended": "Waiting: price stretched too far (RSI/ext)",
        "vanilla_weak_candle": "Waiting: candle body too small",
        "vanilla_put_strict": "Waiting: DOWN setup needs calmer trend",
        "vanilla_candle_dir": "Blocked: wrong candle color / wrong side of fast line",
        "vanilla_falling_knife": "Blocked: 3-min price moving against trade",
        "vanilla_chasing_ema": "Blocked: too far from trend line",
        "vanilla_sr_ceiling": "Blocked: too close to 2h ceiling",
        "vanilla_sr_floor": "Blocked: too close to 2h floor",
        "vanilla_put_no_pause": "Waiting: needs calm pause before DOWN",
        "vanilla_ms_structure": "Blocked: swing structure broken (LL/LH)",
        "vanilla_mtf_trend": "Blocked: 5m/15m chart trend disagrees",
        "mult_v7_1h_trend": "Blocked: 1-hour ETH trend disagrees",
        "mult_v7_pullback_wait": "Watching: waiting for 15m pullback bounce",
        "mult_v6_pullback_wait": "Watching: waiting for pullback bounce",
        "mult_v6_ema9x21_wait": "Watching: waiting for trend crossover",
        "mult_v6_donchian20_wait": "Watching: waiting for 20-bar breakout",
        "mult_adx_or_nan": "Waiting: trend strength too weak",
        "mult_session": "Paused: outside trading hours",
        "mult_warmup": "Warming up candle history",
        "stack_spacing_5m": "Open trade active: 5m gap before 2nd stack",
        "stack_opp_dir": "Open trade active: opposite signal skipped",
        "stack_not_winning": "Open trade active: no 2nd stack while not winning",
        "loss_cooloff": "Cool-off: waiting 15m after last loss",
        "risk_veto": "Waiting: risk guard paused entry",
        "signal_ok": "Signal passed! Placing trade",
    }

    def _record_scan_status(self, book_key: str, symbol: str, code: str, raw_note: str = "") -> None:
        if not self.store or not hasattr(self.store, "set_kv"):
            return
        k = f"{book_key}:{symbol}"
        now_ts = time.time()
        msg = raw_note or self._SCAN_REASON_TEXT.get(code, f"Watching ({code})")
        prev = self._live_scan_status.get(k)
        changed = (prev is None) or (prev.get("code") != code) or (prev.get("msg") != msg)
        self._live_scan_status[k] = {
            "code": code,
            "msg": msg,
            "ts": round(now_ts, 1),
        }
        if changed or (now_ts - self._live_scan_saved_ts) >= 120.0:
            try:
                self.store.set_kv("live_scan_status", json.dumps(self._live_scan_status))
                self._live_scan_saved_ts = now_ts
            except Exception:
                pass

    def _history_count_for(self, sym: str, gran: int) -> int:
        """Fetch deeper history when a single WebSocket feed serves a resampled higher timeframe.
        - frxEURUSD 300s (900 bars -> 300 x 15m bars for V6 AND native 5m for V7)
        - R_50 / R_75 60s (1250 bars -> 250 x 5m bars)
        - R_25 60s (600 bars -> 40 x 15m completed bars for V7 15m/5m MTF + HL/LH pivots)
        - cryETHUSD 900s (400 bars -> 100 x 1h completed bars for V7 1h top-down trend)
        """
        sym_u = sym.upper()
        if sym_u == "FRXEURUSD" and gran == 300:
            return 900
        if sym_u == "R_25" and gran == 60:
            return 600
        if sym_u == "CRYETHUSD" and gran == 900:
            return 400
        if sym_u in ("R_50", "R_75") and gran == 60:
            return 1250
        return self.cfg.strategy.history_candles

    async def _subscribe_symbol_feed(self, sym: str, sc: SymbolConfig) -> bool:
        """Subscribe candle stream for `sym`; returns True if symbol remains active."""
        hist_count = self._history_count_for(sym, sc.granularity)
        feed = CandleFeed(sym, sc.granularity, max_bars=max(600, hist_count + 200), on_bar_close=self._on_bar_close)
        subscribed = False
        rate_limited_out = False
        for attempt in range(4):
            try:
                await asyncio.sleep(0.65)
                sub = await self.client.subscribe_candles(
                    sym, sc.granularity, hist_count, feed.handle
                )
                self.feeds[sym] = feed
                self._feed_subs.append(sub)
                self._sym_subs[sym] = sub
                self._closed_markets.discard(sym)
                log.info("Streaming %s (%ss candles), %d bars loaded", sym, sc.granularity, len(feed.frame()))
                subscribed = True
                break
            except Exception as exc:
                if isinstance(exc, DerivAPIError) and exc.code in ("RateLimit", "SubscriptionLimitExceeded"):
                    if exc.code == "RateLimit" and attempt < 3:
                        wait_sec = 5.0 * (attempt + 1)
                        log.info("%s: rate limit hit on candle history, waiting %.1fs before retry (attempt %d/3)...",
                                 sym, wait_sec, attempt + 1)
                        await asyncio.sleep(wait_sec)
                        continue
                    rate_limited_out = exc.code
                    break
                if isinstance(exc, DerivAPIError) and (exc.code == "MarketIsClosed" or "closed" in exc.message.lower()):
                    self._mark_market_closed(sym)
                    log.warning("%s: market is presently closed (%s); skipping for now", sym, exc.message)
                else:
                    log.warning("%s: subscribe_candles failed (%s); skipping for now", sym, exc)
                break
        if not subscribed:
            unverified_fx_holiday = (
                sc.asset_class in (AssetClass.FOREX, AssetClass.COMMODITIES)
                and sym not in self._verified_open_markets
            )
            if rate_limited_out and sym not in self._closed_markets and not unverified_fx_holiday:
                log.warning("%s: subscription throttled (%s); keeping symbol and deferring to 60s watchdog", sym, rate_limited_out)
                feed.last_ohlc_ts = 0.0
                self.feeds[sym] = feed
                return True
            if rate_limited_out:
                log.warning("%s: throttled (%s) while market unverified/closed; skipping for now", sym, rate_limited_out)
            self.symbols.pop(sym, None)
            self.feeds.pop(sym, None)
            return False
        return True

    async def _refresh_closed_markets(self) -> None:
        """Re-probe weekend/closed symbols (e.g. Forex/Gold) and subscribe automatically once market opens."""
        missing = [sc for sc in self.cfg.symbols if sc.enabled and sc.symbol not in self.symbols]
        if not missing:
            return
        before = set(self.symbols.keys())
        await self._validate_symbols(symbols_subset=missing)
        newly_open = [s for s in self.symbols if s not in before]
        for sym in newly_open:
            log.info("MARKET OPENED: Activating live stream & capabilities for %s", sym)
            await self._subscribe_symbol_feed(sym, self.symbols[sym])

        p = self.learner.params
        log.info("Strategy params v%d: rsi_long_max=%.0f rsi_short_min=%.0f min_score=%.2f "
                 "asset_w=%s blocked=%s", p.version, p.rsi_long_max, p.rsi_short_min, p.min_score,
                 p.asset_class_weights, list(p.blocked))
        self._log_rf_edge_status()

    def _log_rf_edge_status(self) -> None:
        """Print the objective evidence the Rise/Fall guard will act on."""
        rc = self.cfg.risk
        log.info("Rise/Fall policy: assets=%s | edge_guard=%s (min_n=%d, lookback=%d) | "
                 "confidence_staking=%s | gemini_veto=%s",
                 ",".join(self.cfg.rf_allowed_assets) or "none",
                 "ON" if rc.rf_edge_guard else "OFF", rc.rf_edge_min_trades,
                 rc.rf_edge_lookback, "ON" if rc.confidence_staking else "OFF",
                 "ON" if self.cfg.gemini_veto_enabled else "OFF (advisory)")
        if not hasattr(self.store, "rf_edge_stats"):
            return
        try:
            s = self.store.rf_edge_stats(limit=rc.rf_edge_lookback,
                                         asset_classes=self.cfg.rf_allowed_assets)
        except Exception as exc:
            log.warning("Rise/Fall edge stats unavailable: %s", exc)
            return
        if not s:
            log.info("Rise/Fall evidence: no closed RF trades yet; exploration allowed at "
                     "minimum stake until n>=%d", rc.rf_edge_min_trades)
            return
        log.info("Rise/Fall evidence: n=%d WR=%.1f%% (95%% LB %.1f%%) breakeven=%.1f%% "
                 "netPnL=%+.2f -> %s", s["n"], s["wr"] * 100, s["wr_lo"] * 100,
                 s["breakeven"] * 100, s["pnl"],
                 "EDGE SUPPORTED" if s["wr_lo"] >= s["breakeven"] else
                 ("INSUFFICIENT SAMPLE" if s["n"] < rc.rf_edge_min_trades else "NO EDGE -> entries vetoed"))

    # ------------------------------------------------------------------ #
    # Main loop
    # ------------------------------------------------------------------ #
    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, self._stop.set)
            except NotImplementedError:          # Windows
                pass
        try:
            await self._startup()
            st = self._risk_snapshot()
            log.info("=" * 65)
            log.info("Bot ACTIVE (dry_run=%s) | Account: %s | Day Equity: $%.2f",
                     self.dry_run, self.client.account.get("loginid"), st.get("day_start_equity", 0.0))
            if self.cfg.trade_mode in (TradeMode.HYBRID, TradeMode.ARENA):
                seen_log = set()
                for name, b in self.risk_books.items():
                    if id(b) in seen_log:
                        continue
                    seen_log.add(id(b))
                    log.info("Book %-14s: trades_today=%d open=%d realised=%+.2f halted=%s",
                             name, b.trades_today, len(b.open_positions),
                             b.realized_pnl_today, b.halted_until > time.time())
            log.info("Limits: Risk/Trade: %.1f%% | Max Daily Loss: -%.1f%% | Profit Target: +%.1f%%",
                     self.cfg.risk.max_risk_per_trade * 100,
                     self.cfg.risk.max_daily_drawdown * 100,
                     self.cfg.risk.target_daily_profit * 100)
            log.info("Streaming active markets: %s", list(self.symbols.keys()))
            log.info("Create the file '%s' or press Ctrl+C to halt trading.", self.cfg.risk.kill_switch_file)
            log.info("=" * 65)
            self._tasks = [asyncio.create_task(self._signal_worker(), name="signals"),
                           asyncio.create_task(self._maintenance_loop(), name="maintenance")]
            if self.cfg.trade_mode is TradeMode.ARENA and "v8" in self._active_tracks():
                self._tasks.append(asyncio.create_task(self._v8_loop(), name="v8_real_markets"))
            await self._stop.wait()
        finally:
            await self._shutdown()

    def _on_bar_close(self, symbol: str) -> None:
        self._queue.put_nowait(symbol)

    async def _signal_worker(self) -> None:
        while True:
            # Drain batch of symbols closing on the same minute mark
            symbols = [await self._queue.get()]
            # Synchronized 3.5s Bar-Close Collection Window:
            # Allows slower-ticking goldmine assets (Step/Vol indices) to arrive in batch before ranking
            await asyncio.sleep(3.5)
            while not self._queue.empty():
                try:
                    symbols.append(self._queue.get_nowait())
                except asyncio.QueueEmpty:
                    break

            # Cross-Asset Opportunity Ranking: Prioritize symbols by proven win rate and profit
            if len(symbols) > 1 and self.store and hasattr(self.store, "get_symbol_stats"):
                def _sym_rank(sym: str) -> tuple:
                    st = self.store.get_symbol_stats(sym, limit=15)
                    return (float(st.get("net_pnl", 0.0) or 0.0), float(st.get("win_rate", 0.0) or 0.0))
                symbols.sort(key=_sym_rank, reverse=True)

            for symbol in symbols:
                try:
                    await self._process_symbol(symbol)
                except Exception:
                    log.exception("Error processing %s", symbol)

    # ------------------------------------------------------------------ #
    # Decision pipeline
    # ------------------------------------------------------------------ #
    async def _process_symbol(self, symbol: str) -> None:
        sc, feed = self.symbols[symbol], self.feeds[symbol]
        params = self.learner.params

        # 1. Manage active positions on this symbol (Dynamic Profit & Dynamic Loss exits)
        for cid, tracker in list(self._active_trackers.items()):
            if tracker.symbol == symbol and not tracker.selling:
                tracker.bars_held += 1
                profit = tracker.current_profit
                if profit < 0:
                    tracker.consecutive_loss_bars += 1
                else:
                    tracker.consecutive_loss_bars = 0

                # Fixed expiry Rise/Fall contracts settle automatically with Deriv at expiry; skip manual early cuts
                # V8 Real-Market Multiplier legs manage their own closed-bar 1h/4h exits inside _v8_loop
                if tracker.contract_type != "multiplier" or tracker.strategy_version == "v8":
                    continue

                # --- Dynamic Loss Cuts (Pillar 1 & Pillar 3) ---
                # Skip premature <5m micro-loss cuts (<=3.5m lost -$209 at 2-21% WR vs >=6m +$104 at PF 2.2-3.2);
                # server-side stop loss on Deriv protects open trades during the initial bars.
                use_v3_swing = float(getattr(self.cfg.risk, "mult_trail_arm_frac", 0.0) or 0.0) > 0
                if (not use_v3_swing) and self.cfg.risk.dynamic_loss_enabled and profit < 0 and tracker.bars_held >= 5:
                    # Pillar 3: Stagnant loser cut (time-decay in loss)
                    if tracker.consecutive_loss_bars >= self.cfg.risk.max_bars_in_loss and profit <= -0.18:
                        tracker.selling = True
                        tracker.exit_reason = f"Stagnant negative for {tracker.consecutive_loss_bars} consecutive bars"
                        log.info("DYNAMIC LOSS CUT [%s #%s]: Stagnant in negative for %d consecutive bars (loss -$%.2f) -> Cutting loss early!",
                                 symbol, cid, tracker.consecutive_loss_bars, abs(profit))
                        try:
                            await self.client.sell_contract(cid)
                        except Exception as exc:
                            log.warning("sell_contract #%s failed: %s", cid, exc)
                            tracker.selling = False
                        continue

                    # Pillar 1: Thesis invalidation cut (candle breaks contrary to Fast EMA)
                    if self.cfg.risk.early_cut_on_invalidation and profit <= -0.20:
                        raw_df = feed.frame()
                        if len(raw_df) >= self.cfg.strategy.min_candles:
                            try:
                                ind_df = compute_indicators(raw_df, self.cfg.strategy)
                                last_bar = ind_df.iloc[-1]
                                invalidated = False
                                inv_reason = ""
                                if tracker.direction == "long":
                                    if last_bar["close"] < last_bar["ema_fast"] and last_bar["close"] < last_bar["open"]:
                                        invalidated = True
                                        inv_reason = f"bearish candle broke below Fast EMA ({last_bar['close']:.4f} < {last_bar['ema_fast']:.4f})"
                                elif tracker.direction == "short":
                                    if last_bar["close"] > last_bar["ema_fast"] and last_bar["close"] > last_bar["open"]:
                                        invalidated = True
                                        inv_reason = f"bullish candle broke above Fast EMA ({last_bar['close']:.4f} > {last_bar['ema_fast']:.4f})"

                                if invalidated:
                                    tracker.selling = True
                                    tracker.exit_reason = f"Thesis invalidated ({inv_reason})"
                                    log.info("DYNAMIC LOSS CUT [%s #%s]: Thesis invalidated (%s, loss -$%.2f) -> Cutting loss early!",
                                             symbol, cid, inv_reason, abs(profit))
                                    try:
                                        await self.client.sell_contract(cid)
                                    except Exception as exc:
                                        log.warning("sell_contract #%s failed: %s", cid, exc)
                                        tracker.selling = False
                                    continue
                            except Exception as exc:
                                log.debug("Indicator check error for loss cut: %s", exc)

                # V7 FX & Gold 8-hour time-horizon exit (OOS walk-forward validated edge)
                if (
                    tracker.strategy_version == "v7"
                    and sc.asset_class in (AssetClass.FOREX, AssetClass.COMMODITIES)
                    and (time.time() - float(tracker.entry_time or 0.0)) >= 8 * 3600
                ):
                    tracker.selling = True
                    tracker.exit_reason = f"V7 FX 8h time-horizon cap (PnL ${profit:+.2f})"
                    log.info("V7 FX 8H EXIT [%s #%s]: Held >=8h (PnL $%.2f) -> Closing cleanly!",
                             symbol, cid, profit)
                    try:
                        await self.client.sell_contract(cid)
                    except Exception as exc:
                        if "MarketIsClosed" in str(exc) or "market is presently closed" in str(exc).lower():
                            self._mark_market_closed(symbol)
                        log.warning("sell_contract #%s failed: %s", cid, exc)
                        tracker.selling = False
                    continue

                # V3 Swing Time-Horizon Exit (16 bars on 1h BTC, 32 bars on 15m ETH/FX/XAU, 96 bars = 8h on 5m EURUSD, 60 bars on 1m/5m synthetics)
                if symbol.upper() == "FRXEURUSD" and sc.granularity == 300:
                    max_hold_bars = 96
                else:
                    max_hold_bars = 16 if sc.granularity >= 3600 else (32 if sc.granularity >= 900 else 60)
                wall_bars = int(max(0.0, time.time() - float(tracker.entry_time or 0.0)) // max(60, sc.granularity)) if tracker.entry_time > 0 else 0
                eff_bars = max(tracker.bars_held, wall_bars)
                if eff_bars >= max_hold_bars and (use_v3_swing or profit < 0.150):
                    tracker.selling = True
                    tracker.exit_reason = f"Horizon cap reached ({eff_bars} bars, PnL ${profit:+.2f})"
                    log.info("SWING HORIZON EXIT [%s #%s]: Held %d bars (PnL $%.2f) -> Closing cleanly!",
                             symbol, cid, eff_bars, profit)
                    try:
                        await self.client.sell_contract(cid)
                    except Exception as exc:
                        if "MarketIsClosed" in str(exc) or "market is presently closed" in str(exc).lower():
                            self._mark_market_closed(symbol)
                        log.warning("sell_contract #%s failed: %s", cid, exc)
                        tracker.selling = False
                    continue

                # --- Dynamic Profit Takes (skipped in V3 swing mode where peak trailing @ +$0.90*stake governs) ---
                if (not use_v3_swing) and self.cfg.risk.dynamic_profit_enabled and profit >= 0.200:
                    # Time-decay / stagnation: take profit after N bars in green ONLY if not actively making new highs
                    if tracker.bars_held >= self.cfg.risk.max_hold_bars_in_profit and profit < tracker.peak_profit * 0.90:
                        tracker.selling = True
                        log.info("DYNAMIC PROFIT TAKE [%s #%s]: Stagnating in profit after %d bars ($+%.2f, peak $+%.2f) -> Closing now!",
                                 symbol, cid, tracker.bars_held, profit, tracker.peak_profit)
                        try:
                            await self.client.sell_contract(cid)
                        except Exception as exc:
                            log.warning("sell_contract #%s failed: %s", cid, exc)
                            tracker.selling = False
                        continue

                    # Candlestick reversal while in strong profit (>= min_profit_take_usd): avoid cutting micro <$0.35 moves
                    if self.cfg.risk.early_exit_on_reversal and profit >= float(self.cfg.risk.min_profit_take_usd):
                        df = feed.frame()
                        if len(df) >= 2:
                            last_bar = df.iloc[-1]
                            reversal = False
                            rev_reason = ""
                            if tracker.direction == "long" and last_bar["close"] < last_bar["open"]:
                                reversal = True
                                rev_reason = f"bearish candle close ({last_bar['close']:.4f} < {last_bar['open']:.4f})"
                            elif tracker.direction == "short" and last_bar["close"] > last_bar["open"]:
                                reversal = True
                                rev_reason = f"bullish candle close ({last_bar['close']:.4f} > {last_bar['open']:.4f})"

                            if reversal:
                                tracker.selling = True
                                log.info("DYNAMIC PROFIT TAKE [%s #%s]: %s while in profit ($+%.2f) -> Securing win!",
                                         symbol, cid, rev_reason, profit)
                                try:
                                    await self.client.sell_contract(cid)
                                except Exception as exc:
                                    log.warning("sell_contract #%s failed: %s", cid, exc)
                                    tracker.selling = False

        # Active Trading Session Hours Guard (06:00 to 22:30 IST)
        # Captures Tokyo open & London/NY overlap; cuts 22:30-06:00 dead zone (-$39.39 loss). Open positions managed 24/7.
        if not self._is_active_trading_hour():
            log.debug("[%s] Bar closed @ %.4f | Outside active trading hours (06:00–22:30 IST); skipping new entry scan", symbol, feed.last_price)
            return

        price = feed.last_price
        # Settle mature virtual Shadow Probation trades first on closed candle data
        raw_df = feed.frame()
        if len(raw_df) > 0 and self._shadow_open:
            last_row = raw_df.iloc[-1]
            cur_p = price if math.isfinite(price) else float(last_row["close"])
            self._settle_shadow_on_bar(
                symbol, cur_p, float(last_row.get("high", cur_p)), float(last_row.get("low", cur_p))
            )

        # Evaluate every active track (V6, V7) & book that supports this symbol on the shared bar feed
        mode = self.cfg.trade_mode
        unrestricted = (mode is TradeMode.ARENA)
        active_tracks = self._active_tracks()
        if self._global_daily_loss_hit():
            cur_min = int(time.time() // 60)
            if cur_min != self._last_global_veto_min.get("__all__", -1):
                self._last_global_veto_min["__all__"] = cur_min
                snap = self._risk_snapshot()
                log.warning("🛑 GLOBAL CIRCUIT BREAKER: All active tracks reached -$%.2f daily cap (total %+.2f USD) -> Halting new entries today!",
                            float(getattr(self.cfg, "global_daily_loss_usd", 15.0) or 15.0),
                            float(snap.get("realized_pnl_today", 0.0) or 0.0))
            return
        weight = params.asset_class_weights.get(sc.asset_class.value, 1.0)
        balance = None
        pending_pairs = []

        for sv in active_tracks:
            if sv == "v8":
                continue
            if self._global_daily_loss_hit(sv):
                cur_min = int(time.time() // 60)
                if cur_min != self._last_global_veto_min.get(sv, -1):
                    self._last_global_veto_min[sv] = cur_min
                    log.warning("🛑 TRACK CIRCUIT BREAKER [%s]: Track PnL %+.2f USD <= -$%.2f limit -> Halting %s today (other track unaffected)!",
                                sv.upper(), self._track_realized_pnl(sv),
                                float(getattr(self.cfg, "global_daily_loss_usd", 15.0) or 15.0), sv.upper())
                continue

            for book_type in self._active_books():
                if not getattr(sc, f"supports_{book_type}", False):
                    continue
                if book_type == "multiplier":
                    if not unrestricted and mult_symbol_excluded(symbol):
                        continue
                    spec_tbl = _V7_MULT_SPECS if sv == "v7" else _V6_MULT_SPECS
                    if unrestricted and symbol.upper() not in spec_tbl:
                        continue
                if book_type == "vanilla":
                    van_allowed = _VANILLA_V7_ALLOWED if sv == "v7" else _VANILLA_V6_ALLOWED
                    if unrestricted and symbol.upper() not in van_allowed:
                        continue
                if book_type == "rise_fall" and not unrestricted and (not self._rf_asset_allowed(sc) or rf_symbol_excluded(symbol)):
                    continue
                if book_type == "rise_fall" and not unrestricted and not self._rf_session_allowed(sc):
                    continue
                if not self._leg_enabled(book_type, symbol):
                    continue
                book_key = self._book_key(book_type, sv)
                same_open = [
                    t for t in self._active_trackers.values()
                    if t.symbol == symbol and t.contract_type == book_type
                    and t.strategy_version == sv and not t.selling
                ]
                is_v7_r25_stack = (sv == "v7" and book_type == "vanilla" and symbol.upper() == "R_25")
                if same_open:
                    if not is_v7_r25_stack or len(same_open) >= 2:
                        continue
                    latest_entry_ts = max(float(t.entry_time or 0.0) for t in same_open)
                    if (time.time() - latest_entry_ts) < 300.0:
                        self._record_scan_status(book_key, symbol, "stack_spacing_5m")
                        continue
                if (book_key, symbol) in self._in_flight_orders:
                    continue
                if unrestricted and not (sv == "v7" and book_type == "vanilla"):
                    if (time.time() - self._pair_last_open.get((book_key, symbol), 0.0)) < 180.0:
                        continue

                b_sig = self.strategy.evaluate(
                    symbol, sc.asset_class.value, feed.frame(), params,
                    contract_type=book_type, unrestricted=unrestricted,
                    strategy_version=sv,
                )
                if b_sig is None:
                    self._record_scan_status(book_key, symbol, self.strategy.last_reject.get(symbol, "waiting"))
                    continue
                if is_v7_r25_stack and same_open:
                    if any(t.direction != b_sig.direction for t in same_open):
                        self._record_scan_status(book_key, symbol, "stack_opp_dir")
                        continue
                    cur_px = price if math.isfinite(price) else b_sig.price
                    t0 = same_open[0]
                    fav_move = (t0.entry_price > 0.0) and (
                        (cur_px > t0.entry_price) if b_sig.direction == "long" else (cur_px < t0.entry_price)
                    )
                    bid_ok = (t0.bid_price <= 0.0) or (t0.bid_price > t0.stake)
                    if not (fav_move and bid_ok):
                        self._record_scan_status(book_key, symbol, "stack_not_winning")
                        log.debug("[%s] Skipping V7 R_25 2nd stack: 1st trade #%s not in profit (cur=%.4f, ent=%.4f, bid=%.2f)",
                                  symbol, t0.contract_id, cur_px, t0.entry_price, t0.bid_price)
                        continue

                if balance is None:
                    balance = await self.client.get_balance()
                    if self.store and hasattr(self.store, "set_kv"):
                        self.store.set_kv("account_balance", f"{balance:,.2f} USD")
                cur_price = price if math.isfinite(price) else b_sig.price

                use_v3_swing = float(getattr(self.cfg.risk, "mult_trail_arm_frac", 0.0) or 0.0) > 0
                if (not use_v3_swing) and self.cfg.risk.cut_on_opposing_signal and book_type == "multiplier":
                    for cid, tracker in list(self._active_trackers.items()):
                        if (
                            tracker.symbol == symbol and not tracker.selling
                            and tracker.contract_type == "multiplier"
                            and tracker.strategy_version == sv
                            and tracker.current_profit <= -0.150
                        ):
                            if (tracker.direction == "long" and b_sig.direction == "short") or (tracker.direction == "short" and b_sig.direction == "long"):
                                tracker.selling = True
                                tracker.exit_reason = f"Opposing {b_sig.direction.upper()} signal fired while in loss"
                                try:
                                    await self.client.sell_contract(cid)
                                except Exception as exc:
                                    log.warning("sell_contract #%s failed: %s", cid, exc)
                                    tracker.selling = False

                dur = int(b_sig.duration or (self.cfg.rise_fall_duration if book_type == "rise_fall" else 30))
                dur_unit = b_sig.duration_unit or ("m" if book_type != "accumulator" else "t")
                if book_type == "rise_fall":
                    dur_unit = b_sig.duration_unit or self.cfg.rise_fall_duration_unit
                    if sc.asset_class == AssetClass.FOREX:
                        dur = max(15, dur)
                        dur_unit = "m"
                    elif sc.asset_class == AssetClass.COMMODITIES:
                        dur = max(5, dur)
                        dur_unit = "m"
                    elif not b_sig.duration:
                        dur = self.cfg.rise_fall_duration

                intent = TradeIntent(
                    symbol=symbol, asset_class=sc.asset_class.value, direction=b_sig.direction,
                    entry_price=cur_price, atr=b_sig.atr, confidence=b_sig.confidence, regime=b_sig.regime,
                    multiplier=sc.multiplier if book_type == "multiplier" else 0,
                    tick_age_sec=feed.tick_age_sec, granularity=sc.granularity,
                    contract_type=book_type, duration=dur, duration_unit=dur_unit, score=float(b_sig.score),
                )
                decision = self._book_for(book_type, sv).evaluate(intent, balance, asset_weight=weight)
                if not (decision.approved and decision.order):
                    reason_joined = "; ".join(decision.reasons)
                    if "Adaptive Bench [SHADOW]" in reason_joined and (book_key, symbol) not in self._shadow_open:
                        self._open_shadow_virtual(book_key, b_sig, cur_price, dur, dur_unit, base_ct=book_type)
                    self._record_scan_status(
                        book_key, symbol,
                        "loss_cooloff" if "cool-off" in reason_joined else "risk_veto",
                    )
                    log.info("VETO [%s] %s %s: %s", book_key.upper(), symbol, b_sig.direction, reason_joined)
                    continue
                self._record_scan_status(book_key, symbol, "signal_ok", f"{b_sig.direction.upper()} signal ready")
                pending_pairs.append((sv, decision.order, b_sig, cur_price))

        if not pending_pairs:
            current_min = int(time.time() // 60)
            if current_min != self._last_bar_close_minute:
                self._last_bar_close_minute = current_min
                stats = self.store.get_today_audit_stats()
                open_cnt = len(self._active_trackers)
                utc_time = time.strftime("%H:%M:%S UTC", time.gmtime())
                log.info("📊 [BAR CLOSE] %s | %d assets | Open: %d | Today PnL: %+.2f USD (%dW / %dL)",
                         utc_time, len(self.symbols), open_cnt, stats.get("day_pnl", 0.0), stats.get("wins", 0), stats.get("losses", 0))
            return

        if Path("STOP_AFTER_TRADE").exists():
            return

        if mode is TradeMode.HYBRID and self.cfg.hybrid_block_cross_symbol and len(pending_pairs) > 1:
            prio = self.cfg.hybrid_signal_priority
            pending_pairs.sort(key=lambda item: 0 if item[1].contract_type == prio else 1)
            pending_pairs = [pending_pairs[0]]

        ai_reason = "Multi-Method Strategy Engine"
        if self.dry_run:
            for sv, o, b_sig, _ in pending_pairs:
                log.info("[DRY RUN] Approved [%s:%s] %s %s stake=%.2f dur=%d%s",
                         sv.upper(), o.contract_type.upper(), o.symbol, o.direction, o.stake, o.duration, o.duration_unit)
            return

        for idx, (sv, o, sig, entry_spot) in enumerate(pending_pairs):
            if idx > 0:
                await asyncio.sleep(0.25)
            book_key = self._book_key(o.contract_type, sv)
            pair_key = (book_key, o.symbol)
            if pair_key in self._in_flight_orders:
                continue
            self._last_order_time = time.time()
            self._in_flight_orders.add(pair_key)
            try:
                buy = await self._send_book_order(o, sig)
                cid = int(buy["contract_id"])
                dur_str = f"{o.duration}{o.duration_unit}" if o.duration else "N/A"
                reason_str = getattr(sig, "duration_reason", o.contract_type)
                log.info("🚀 OPEN [%s:%s] %s %s stake=$%.2f #%d (%s)",
                         sv.upper(), o.contract_type.upper(), o.symbol, o.direction.upper(), o.stake, cid, reason_str)

                exit_plan = None
                if o.contract_type == "multiplier":
                    exit_plan = self.exit_planner.plan_bracket(
                        symbol=o.symbol, direction=o.direction,
                        entry_price=entry_spot, atr=sig.atr,
                        stake=o.stake, multiplier=o.multiplier,
                    )

                self._pair_last_open[pair_key] = time.time()
                target_ticks = int(getattr(o, "duration", 15) or 15) if o.contract_type == "accumulator" else 15
                est_expiry = 0.0
                if o.contract_type not in ("multiplier", "accumulator") and getattr(o, "duration", 0):
                    mult_s = 60.0 if getattr(o, "duration_unit", "m") == "m" else (1.0 if getattr(o, "duration_unit", "m") == "s" else 2.0)
                    est_expiry = time.time() + float(o.duration) * mult_s
                self._book_for(o.contract_type, sv).register_open(
                    cid, o.symbol, o.risk_amount, o.stake,
                    contract_type=o.contract_type, direction=o.direction, opened_at=time.time(),
                )
                self._active_trackers[cid] = ActiveTradeTracker(
                    contract_id=cid, symbol=o.symbol, direction=o.direction,
                    stake=o.stake, entry_price=entry_spot, entry_time=time.time(),
                    contract_type=o.contract_type,
                    entry_indicators=dict(sig.indicators),
                    pre_trade_veto=ai_reason,
                    exit_plan=exit_plan,
                    risk_amount=o.risk_amount,
                    target_ticks=target_ticks,
                    expiry_time=est_expiry,
                    strategy_version=sv,
                    book_key=book_key,
                )
                self.store.log_open_trade(
                    contract_id=cid, symbol=o.symbol, asset_class=sc.asset_class.value,
                    direction=o.direction, entry_time=time.time(), entry_price=entry_spot,
                    stake=o.stake, multiplier=o.multiplier, risk_amount=o.risk_amount,
                    sl_amount=o.stop_loss_amount, tp_amount=o.take_profit_amount,
                    regime=sig.regime, confidence=sig.confidence, score=sig.score,
                    indicators=sig.indicators, components=sig.components,
                    contract_type=o.contract_type,
                    strategy_version=sv,
                )
                if hasattr(self.store, "set_kv"):
                    self.store.set_kv(f"cid_track:{cid}", sv)

                if getattr(self.cfg.telegram, "notify_trade_open", True):
                    asyncio.create_task(self.telegram.notify_trade_open({
                        "contract_id": cid, "symbol": o.symbol, "direction": o.direction,
                        "contract_type": o.contract_type, "strategy_version": sv, "stake": o.stake, "entry_price": entry_spot,
                        "duration": getattr(o, "duration", 0), "duration_unit": getattr(o, "duration_unit", "m"),
                        "duration_reason": f"{sv.upper()} {o.contract_type.upper()} • {reason_str}",
                        "score": sig.score, "indicators": dict(sig.indicators),
                    }))
                await self._track_contract(cid)
            except DerivAPIError as exc:
                if exc.code == "LowPayoutGuard":
                    log.info("Order skipped by V5 payout guard [%s %s]: %s", o.contract_type, o.symbol, exc.message)
                elif exc.code == "MarketIsClosed" or "closed" in exc.message.lower():
                    self._mark_market_closed(o.symbol)
                    log.info("Order skipped: market closed [%s %s]: %s", o.contract_type, o.symbol, exc.message)
                else:
                    log.error("Order rejected by Deriv [%s %s]: %s", o.contract_type, o.symbol, exc)
            except Exception as exc:
                log.error("Unexpected error opening %s order on %s: %s", o.contract_type, o.symbol, exc)
            finally:
                self._in_flight_orders.discard(pair_key)

    async def _send_book_order(self, o, sig) -> dict:
        """Dispatch an ApprovedOrder to the matching Deriv contract executor."""
        ct = o.contract_type
        if ct == "multiplier":
            return await self.client.buy_multiplier(
                symbol=o.symbol, direction=o.direction, stake=o.stake, multiplier=o.multiplier,
                stop_loss=o.stop_loss_amount, take_profit=o.take_profit_amount,
            )
        if ct == "rise_fall":
            return await self.client.buy_rise_fall(
                symbol=o.symbol, direction=o.direction, stake=o.stake,
                duration=o.duration, duration_unit=o.duration_unit,
            )
        if ct == "turbos":
            meta = self._pair_meta.get(("turbos", o.symbol), {})
            ppp = meta.get("ppp", "0.1")
            try:
                return await self.client.buy_turbo(
                    symbol=o.symbol, direction=o.direction, stake=o.stake,
                    duration=o.duration, duration_unit=o.duration_unit,
                    payout_per_point=ppp, take_profit=round(1.20 * o.stake, 2),
                )
            except DerivAPIError as exc:
                if "payout per points are" in str(exc):
                    choices = [x.strip().rstrip(".") for x in str(exc).split("are")[-1].split(",")]
                    fallback_ppp = choices[min(2, len(choices) // 2)]
                    self._pair_meta.setdefault(("turbos", o.symbol), {})["ppp"] = fallback_ppp
                    return await self.client.buy_turbo(
                        symbol=o.symbol, direction=o.direction, stake=o.stake,
                        duration=o.duration, duration_unit=o.duration_unit,
                        payout_per_point=fallback_ppp, take_profit=round(1.20 * o.stake, 2),
                    )
                raise
        if ct == "vanilla":
            meta = self._pair_meta.get(("vanilla", o.symbol), {})
            bar_str = meta.get("barrier", "+0.00")
            try:
                return await self.client.buy_vanilla(
                    symbol=o.symbol, direction=o.direction, stake=o.stake,
                    duration=o.duration, duration_unit=o.duration_unit,
                    barrier=bar_str,
                )
            except DerivAPIError as exc:
                if "Barriers available are" in str(exc):
                    b_choices = [x.strip().rstrip(".") for x in str(exc).split("are")[-1].split(",")]
                    fallback_bar = min(b_choices, key=lambda st: abs(float(st)))
                    return await self.client.buy_vanilla(
                        symbol=o.symbol, direction=o.direction, stake=o.stake,
                        duration=o.duration, duration_unit=o.duration_unit,
                        barrier=fallback_bar,
                    )
                raise
        if ct == "higher_lower":
            hl_min_mult = float(getattr(sig, "min_payout_mult", 0.0) or 0.0) or 1.40
            return await self.client.buy_higher_lower(
                symbol=o.symbol, direction=o.direction, stake=o.stake,
                duration=o.duration, duration_unit=o.duration_unit,
                barrier=getattr(sig, "barrier", "") or "-0.10", min_payout_mult=hl_min_mult,
            )
        if ct == "touch_notouch":
            tnt_min_mult = float(getattr(sig, "min_payout_mult", 0.0) or 0.0) or 1.40
            return await self.client.buy_touch_notouch(
                symbol=o.symbol, contract_type=getattr(sig, "contract_variant", "") or "ONETOUCH",
                stake=o.stake, duration=o.duration, duration_unit=o.duration_unit,
                barrier=getattr(sig, "barrier", "") or "+0.50", min_payout_mult=tnt_min_mult,
            )
        if ct == "accumulator":
            return await self.client.buy_accumulator(
                symbol=o.symbol, stake=o.stake, growth_rate=0.03, take_profit=round(1.15 * o.stake, 2),
            )
        raise ValueError(f"Unsupported contract type: {ct}")

    # ------------------------------------------------------------------ #
    # Contract lifecycle
    # ------------------------------------------------------------------ #
    async def _track_contract(self, cid: int) -> None:
        async def cb(msg: dict, _cid=cid):
            await self._on_contract_update(_cid, msg)
        try:
            sub = await self.client.subscribe_contract(cid, cb)
            if cid in self._finalized:
                await self.client.unsubscribe(sub)
            else:
                self._contract_subs[cid] = sub
        except (DerivAPIError, TimeoutError, asyncio.TimeoutError) as exc:
            if isinstance(exc, (TimeoutError, asyncio.TimeoutError)) or exc.code == "SubscriptionLimitExceeded" or "subscription limit" in exc.message.lower():
                log.info("Contract %s: tracking via polling fallback every 1.5s (%s)", cid, exc)
                asyncio.create_task(self._poll_contract(cid))
            else:
                raise

    async def _poll_contract(self, cid: int) -> None:
        while cid not in self._finalized and not self._stop.is_set():
            try:
                poc_res = await self.client._request({"proposal_open_contract": 1, "contract_id": cid})
                await self._on_contract_update(cid, poc_res)
                poc = poc_res.get("proposal_open_contract", {})
                if poc.get("is_sold") or poc.get("is_expired") or (str(poc.get("status", "")).lower() in ("won", "lost", "sold")):
                    break
            except Exception as exc:
                log.debug("Poll contract %s: %s", cid, exc)
            await asyncio.sleep(1.5)

    def _open_shadow_virtual(self, book_type: str, sig, entry_price: float,
                             duration: int, duration_unit: str,
                             base_ct: Optional[str] = None) -> None:
        """Open a $0-risk virtual Shadow Probation trade to monitor recovering edges."""
        now = time.time()
        dur_sec = float(duration) * (60.0 if duration_unit == "m" else (2.0 if duration_unit == "t" else 1.0))
        dur_sec = max(60.0, min(1800.0, dur_sec or 300.0))
        atr = max(1e-6, float(getattr(sig, "atr", 0.0) or 1e-4))
        variant = (getattr(sig, "contract_variant", "") or "ONETOUCH").upper()
        ct_base = base_ct or book_type.split(":")[-1]
        try:
            bar_off = float(getattr(sig, "barrier", "") or 0.0)
        except (TypeError, ValueError):
            bar_off = 0.0
        if bar_off == 0.0:
            off = 0.50 * atr
            bar_off = off if sig.direction == "long" else -off
        min_mult = float(getattr(sig, "min_payout_mult", 0.0) or 0.0)
        est_profit = round(max(0.42, min_mult - 1.0), 2) if min_mult > 1.0 else 0.42
        sv_str = book_type.split(":", 1)[0].lower() if ":" in str(book_type) else ""
        self._shadow_open[(book_type, sig.symbol)] = {
            "symbol": sig.symbol,
            "book_key": book_type,
            "contract_type": ct_base,
            "strategy_version": sv_str,
            "direction": sig.direction,
            "variant": variant,
            "barrier_sign": 1 if bar_off >= 0 else -1,
            "est_profit": est_profit,
            "entry_price": float(entry_price),
            "atr": atr,
            "opened_at": now,
            "expiry_ts": now + dur_sec,
            "max_high": float(entry_price),
            "min_low": float(entry_price),
            "touch_target": float(entry_price) + bar_off,
        }
        log.info("👻 SHADOW OPEN [%s] %s %s @ %.4f (dur=%.0fs, $0 risk probation)",
                 book_type.upper(), sig.symbol, sig.direction.upper(), entry_price, dur_sec)

    def _settle_shadow_on_bar(self, symbol: str, close_p: float, bar_high: float, bar_low: float) -> None:
        """Update and settle any virtual Shadow Probation positions due for `symbol`."""
        now = time.time()
        for key, rec in list(self._shadow_open.items()):
            bk, sym = key
            bt = rec.get("contract_type") or bk.split(":")[-1]
            if sym != symbol:
                continue
            rec["max_high"] = max(rec["max_high"], bar_high)
            rec["min_low"] = min(rec["min_low"], bar_low)
            bsign = rec.get("barrier_sign", 1 if rec["direction"] == "long" else -1)
            touched = (
                rec["max_high"] >= rec["touch_target"]
                if bsign >= 0 else
                rec["min_low"] <= rec["touch_target"]
            )
            if bt == "touch_notouch" and touched:
                settle_now = True
            else:
                settle_now = (now >= rec["expiry_ts"])
            if not settle_now:
                continue

            self._shadow_open.pop(key, None)
            ep = rec["entry_price"]
            atr = rec["atr"]
            dir_move = (close_p - ep) if rec["direction"] == "long" else (ep - close_p)
            if bt == "touch_notouch":
                est_p = float(rec.get("est_profit", 0.42))
                if rec.get("variant") == "NOTOUCH":
                    pnl = -1.00 if touched else est_p
                else:
                    pnl = est_p if touched else -1.00
            elif bt == "higher_lower":
                pnl = 1.40 if dir_move > 0.55 * atr else -1.00
            elif bt == "rise_fall":
                pnl = 0.88 if dir_move > 0 else -1.00
            elif bt == "vanilla":
                pnl = round(max(-1.00, min(4.00, (dir_move / atr) * 0.90)), 2)
            elif bt == "turbos":
                pnl = round(max(-0.28, min(1.20, (dir_move / atr) * 0.25)), 2)
            elif bt == "multiplier":
                pnl = round(max(-0.20, min(0.45, (dir_move / atr) * 0.16)), 2)
            else:
                pnl = 1.09 if dir_move >= -0.25 * atr else -1.00

            sv_sh = str(rec.get("strategy_version") or (bk.split(":", 1)[0] if ":" in str(bk) else "") or "").lower() or None
            if self.store and hasattr(self.store, "log_shadow_trade"):
                try:
                    self.store.log_shadow_trade(
                        symbol=sym, contract_type=bt, direction=rec["direction"],
                        entry_price=ep, exit_price=close_p, pnl=pnl,
                        reason="shadow_bar_settle", ts=now,
                        strategy_version=sv_sh,
                    )
                except TypeError:
                    self.store.log_shadow_trade(
                        symbol=sym, contract_type=bt, direction=rec["direction"],
                        entry_price=ep, exit_price=close_p, pnl=pnl,
                        reason="shadow_bar_settle", ts=now,
                    )
            gate = self._book_for(rec.get("book_key") or bk).pair_gate_status(bt, sym, now=now, auto_update=False)
            log.info("👻 SHADOW SETTLE [%s] %s %s pnl=%+.2f -> mode=%s (%d/%d win)",
                     (rec.get("book_key") or bk).upper(), sym, rec["direction"].upper(), pnl, gate.get("mode"),
                     gate.get("shadow_wins", 0), gate.get("shadow_n", 0))

    def _evaluate_non_multiplier_exit(self, tracker: ActiveTradeTracker, current_profit: float, now: float) -> tuple[bool, str, str]:
        """Contract-aware pre-expiry early close (Deriv resale via is_valid_to_sell == 1).

        Deriv enforces a resale spread and locks resale roughly 15s before expiry, so
        we only harvest when peak/payout protection clearly outweighs spread cost:
          - Vanilla: peak trailing (>= 85% peak -> 72% floor) & late time-decay lock
          - Turbos: mid-flight peak trail (>= 40% stake -> 70% floor) under $0.75 TP
          - Rise/Fall & Higher/Lower: >= 85% max-win late cashout or peak ratchet
        """
        rc = self.cfg.risk
        if not getattr(rc, "early_close_enabled", True) or not tracker.is_valid_to_sell:
            return False, "", ""
        if current_profit <= 0:
            return False, "", ""
        time_left = (tracker.expiry_time - now) if tracker.expiry_time > 0 else 9999.0
        if time_left < 20.0:
            return False, "", ""

        ct = tracker.contract_type
        stake = max(0.50, float(tracker.stake or 1.0))
        peak = float(tracker.peak_profit or 0.0)

        if ct == "vanilla":
            if peak >= 4.50 * stake:
                lock_frac = 0.85
            elif peak >= 3.50 * stake:
                lock_frac = 0.78
            else:
                lock_frac = 0.65
            if peak >= 1.60 * stake:
                floor = max(0.80 * stake, round(peak * lock_frac, 2))
                if current_profit <= floor:
                    return True, (
                        f"VANILLA PEAK TRAIL: Locked ${current_profit:+.2f} "
                        f"({int(round(lock_frac * 100))}% of peak ${peak:+.2f}, bid=${tracker.bid_price:.2f})"
                    ), "profit"
            total_dur = max(60.0, float(tracker.expiry_time - tracker.entry_time)) if tracker.expiry_time > tracker.entry_time else 1800.0
            decay_win = min(150.0, max(45.0, total_dur * 0.35))
            if time_left <= decay_win and peak >= 0.70 * stake and current_profit >= 0.35 * stake:
                if current_profit <= round(peak * 0.70, 2):
                    return True, (
                        f"VANILLA LATE DECAY SHIELD: Secured ${current_profit:+.2f} "
                        f"with {int(time_left)}s left (peak ${peak:+.2f})"
                    ), "profit"
            return False, "", ""

        if ct == "turbos":
            if peak >= 0.40 * stake:
                floor = max(0.22 * stake, round(peak * 0.70, 2))
                if current_profit <= floor:
                    return True, (
                        f"TURBOS PEAK TRAIL: Locked ${current_profit:+.2f} "
                        f"(70% of peak ${peak:+.2f})"
                    ), "profit"
            return False, "", ""

        if ct in ("rise_fall", "higher_lower"):
            max_win = float(tracker.max_payout or 0.0) - stake
            if max_win <= 0.15:
                return False, "", ""
            elapsed = max(0.0, now - float(tracker.entry_time or now))
            if elapsed < 30.0:
                return False, "", ""
            # Higher/Lower (-0.40 ATR) secures >= 85% max win once <= 120s left (after initial 30s settles);
            # Rise/Fall guards deep-ITM payouts inside final 60s without premature ratcheting.
            win_pct = 0.90
            time_cap = 60.0
            if time_left <= time_cap and current_profit >= win_pct * max_win:
                return True, (
                    f"{ct.upper()} DEEP-ITM LOCK: Secured ${current_profit:+.2f} "
                    f"({current_profit/max_win*100:.0f}% of max +${max_win:.2f}, {int(time_left)}s left)"
                ), "profit"
        return False, "", ""

    def _evaluate_realtime_trade_ai(self, tracker: ActiveTradeTracker, current_profit: float,
                                    now: Optional[float] = None) -> tuple[bool, str, str]:
        """
        Real-time AI trade management evaluated on EVERY TICK across ALL contract types.
        Returns: (should_close, reason, action_type: 'profit' | 'loss')
        """
        rc = self.cfg.risk
        if tracker.selling:
            return False, "", ""

        now_ts = float(now if now is not None else time.time())
        elapsed_sec = max(0.0, now_ts - float(tracker.entry_time or now_ts))
        # Guard peak_profit/min_profit against Deriv initial pre-settlement POC spikes (<8s on non-multipliers)
        tracker.current_profit = current_profit
        if tracker.contract_type == "multiplier" or elapsed_sec >= 8.0:
            if current_profit > tracker.peak_profit:
                tracker.peak_profit = current_profit
            if current_profit < tracker.min_profit:
                tracker.min_profit = current_profit
        tracker.recent_profits.append(current_profit)
        if len(tracker.recent_profits) > 8:
            tracker.recent_profits.pop(0)

        if tracker.contract_type != "multiplier":
            return self._evaluate_non_multiplier_exit(tracker, current_profit, now_ts)
        if tracker.strategy_version == "v8":
            return False, "", ""

        stake = max(0.50, float(tracker.stake or 1.0))
        v3_arm = float(getattr(rc, "mult_trail_arm_frac", 0.0) or 0.0)
        if v3_arm > 0:
            if rc.dynamic_profit_enabled and tracker.peak_profit >= v3_arm * stake and current_profit > 0:
                lock_frac = float(getattr(rc, "mult_trail_lock_frac", 0.65) or 0.65)
                floor = max(0.15 * stake, round(tracker.peak_profit * lock_frac, 2))
                if current_profit <= floor:
                    return True, (f"V3 SWING TRAIL LOCK: Secured ${current_profit:+.2f} "
                                  f"(Floor ${floor:.2f} = {lock_frac*100:.0f}% of peak ${tracker.peak_profit:+.2f})"), "profit"
            return False, "", ""

        # -------------------------------------------------------------
        # 1. ATR-SCALED R-MULTIPLE TRAILING LOCK (>= 2.0R trigger -> 70% peak lock)
        # -------------------------------------------------------------
        r_unit = max(0.05, float(getattr(tracker, "risk_amount", 0.20) or 0.20))
        trail_r = float(getattr(rc, "mult_trail_trigger_r", 2.0) or 2.0)
        if rc.dynamic_profit_enabled and tracker.peak_profit >= trail_r * r_unit and current_profit > 0:
            floor = round(tracker.peak_profit * 0.70, 2)
            if current_profit <= floor:
                return True, (f"ATR-R TRAIL LOCK: Secured ${current_profit:+.2f} "
                              f"(Floor ${floor:.2f} hit, peak was ${tracker.peak_profit:+.2f}, 1R=${r_unit:.2f})"), "profit"

        # 2. GREEN SHIELD (Fallback floor when peak >= max(green_shield_trigger_usd, 1.8R))
        gs_trigger = max(float(rc.green_shield_trigger_usd), 1.8 * r_unit)
        if tracker.peak_profit >= gs_trigger:
            tracker.green_shield_active = True

        if tracker.green_shield_active and current_profit <= max(0.100, round(0.8 * r_unit, 2)):
            return True, (f"GREEN SHIELD TRIGGERED: Secured profit ${current_profit:+.2f} "
                          f"(peak was ${tracker.peak_profit:+.2f}) -> Gain locked!"), "profit"

        # -------------------------------------------------------------
        # 2. REAL-TIME AI PROFIT LOCKING
        # -------------------------------------------------------------
        if rc.dynamic_profit_enabled and current_profit > 0:
            # A. Dynamic Trailing Tier 1
            if tracker.peak_profit >= rc.breakeven_trigger_usd:
                floor = max(0.200, round(tracker.peak_profit * rc.trail_profit_fraction, 2))
                if current_profit <= floor:
                    return True, (f"DYNAMIC TRAIL LOCK: Secured ${current_profit:+.2f} "
                                  f"(Floor ${floor:.2f} hit, peak was ${tracker.peak_profit:+.2f})"), "profit"

            # B. Dynamic Trailing Tier 2
            elif tracker.peak_profit >= rc.min_profit_take_usd:
                floor = max(0.150, round(tracker.peak_profit * 0.70, 2))
                if current_profit <= floor:
                    return True, (f"PROFIT TRAIL SECURED: Captured ${current_profit:+.2f} "
                                  f"from peak ${tracker.peak_profit:+.2f}"), "profit"

            # C. AI Momentum Exhaustion Cut on Tick (raised to >= min_profit_take_usd to protect 3R targets)
            if rc.fast_exhaustion_cut and tracker.peak_profit >= rc.min_profit_take_usd and len(tracker.recent_profits) >= 4:
                p3, p2, p1 = tracker.recent_profits[-3], tracker.recent_profits[-2], tracker.recent_profits[-1]
                if p3 > p2 > p1 and current_profit <= round(tracker.peak_profit * 0.75, 2) and current_profit >= 0.150:
                    return True, (f"AI MOMENTUM EXHAUSTION: 3 consecutive tick decline detected "
                                  f"(${tracker.peak_profit:+.2f} -> ${current_profit:+.2f}) -> Locking peak gain now!"), "profit"

        # -------------------------------------------------------------
        # 3. REAL-TIME AI LOSS PREVENTION & CAPITAL PROTECTION
        # -------------------------------------------------------------
        if rc.dynamic_loss_enabled and current_profit < 0:
            abs_loss = abs(current_profit)
            if current_profit <= -rc.max_loss_cut_usd:
                tracker.exit_reason = f"Hit software loss limit (-${abs_loss:.2f})"
                return True, (f"REAL-TIME LOSS CAP: Hit software limit (loss -${abs_loss:.2f} "
                              f"<= -${rc.max_loss_cut_usd:.2f}) -> Cutting loss!"), "loss"

            if tracker.bars_held >= rc.max_bars_in_loss and current_profit <= -0.18:
                tracker.exit_reason = f"Stagnant negative after {tracker.bars_held} bars (-${abs_loss:.2f})"
                return True, (f"AI STAGNANT LOSER CUT: Negative after {tracker.bars_held} bars "
                              f"(loss -${abs_loss:.2f}) without upward traction -> Exiting clean!"), "loss"

        return False, "", ""

    async def _on_contract_update(self, cid: int, msg: dict) -> None:
        poc = msg.get("proposal_open_contract")
        if not poc:
            return
        entry = poc.get("entry_tick") or poc.get("entry_spot")
        if entry and cid not in self._entry_set:
            self._entry_set.add(cid)
            self.store.update_entry_price(cid, float(entry))
            if cid in self._active_trackers:
                self._active_trackers[cid].entry_price = float(entry)

        # Check if contract has settled/expired or sold
        is_settled = bool(poc.get("is_sold")) or bool(poc.get("is_expired")) or (str(poc.get("status", "")).lower() in ("won", "lost", "sold"))
        # Accumulator tick-count auto-take profit (15 ticks survived ~ +55% gain at 3% growth)
        if not is_settled:
            profit = float(poc.get("profit", 0.0))
            tracker = self._active_trackers.get(cid)
            if tracker and not tracker.selling:
                tracker.bid_price = float(poc.get("bid_price") or 0.0)
                tracker.is_valid_to_sell = bool(int(poc.get("is_valid_to_sell") or 0))
                payout_v = float(poc.get("payout") or 0.0)
                if payout_v > 0:
                    tracker.max_payout = payout_v
                exp_v = float(poc.get("date_expiry") or 0.0)
                if exp_v > 0 and (tracker.entry_time <= 0 or exp_v <= tracker.entry_time + 604800.0):
                    tracker.expiry_time = exp_v

                if tracker.contract_type == "accumulator":
                    tracker.current_profit = profit
                    tracker.peak_profit = max(tracker.peak_profit, profit)
                    tracker.min_profit = min(tracker.min_profit, profit)
                    ticks_now = int(poc.get("tick_passed") or 0)
                    target_ticks = int(getattr(tracker, "target_ticks", 25) or 25)
                    stake_f = max(0.50, float(tracker.stake or 1.0))
                    if (ticks_now >= target_ticks and profit > 0) or profit >= round(1.15 * stake_f, 2):
                        tracker.selling = True
                        tracker.exit_reason = f"ACCU target harvest ({ticks_now}/{target_ticks} ticks)"
                        log.info("ACCU PROFIT HARVEST [%s #%s]: tick_passed=%d/%d profit=$%+.2f -> Closing cleanly!",
                                 tracker.symbol, cid, ticks_now, target_ticks, profit)
                        try:
                            await self.client.sell_contract(cid)
                        except Exception as exc:
                            log.warning("sell_contract #%s failed: %s", cid, exc)
                            tracker.selling = False
                        return
                    return
                should_close, reason, action_type = self._evaluate_realtime_trade_ai(tracker, profit)
                if should_close:
                    tracker.selling = True
                    tracker.exit_reason = reason
                    log_tag = "EARLY PROFIT LOCK" if tracker.contract_type != "multiplier" else (
                        "DYNAMIC PROFIT LOCK" if action_type == "profit" else "DYNAMIC LOSS CUT"
                    )
                    log.info("%s [%s #%s]: %s -> Market-closing now!",
                             log_tag, tracker.symbol, cid, reason)
                    try:
                        await self.client.sell_contract(cid)
                    except Exception as exc:
                        log.warning("sell_contract #%s failed: %s", cid, exc)
                        tracker.selling = False
                    return
            return

        if cid in self._finalized:
            return

        self._finalized.add(cid)
        tracker = self._active_trackers.pop(cid, None)
        pnl = float(poc.get("profit", 0.0))
        exit_price = float(poc.get("exit_tick") or poc.get("sell_spot") or poc.get("current_spot") or 0.0)
        exit_ts = _safe_exit_ts(poc, tracker.entry_time if tracker else 0.0)
        self.store.log_close_trade(
            cid, exit_price, pnl, exit_time=exit_ts,
            peak_profit=tracker.peak_profit if tracker else None,
            exit_reason=tracker.exit_reason if tracker else None,
        )
        ct_close = tracker.contract_type if tracker else "multiplier"
        sv_close = (
            tracker.strategy_version
            if tracker else (self.store.get_kv(f"cid_track:{cid}") if hasattr(self.store, "get_kv") else None) or "v6"
        )
        self._book_for(ct_close, sv_close).register_close(cid, pnl)

        stats = self.store.get_today_audit_stats()
        entry_price = tracker.entry_price if tracker else 0.0
        symbol = tracker.symbol if tracker else "UNKNOWN"
        direction = tracker.direction if tracker else "UNKNOWN"
        stake = tracker.stake if tracker else 1.0
        dur_sec = (exit_ts or time.time()) - (tracker.entry_time if tracker else time.time())
        # Prefer the broker's real balance. The previous reconstruction
        # (day_start_equity + day PnL) printed $9960.63 while the account held
        # $10001.72, because the stored day-start equity was stale.
        try:
            bal = await self.client.get_balance()
            for book in {id(b): b for b in self.risk_books.values()}.values():
                book.reconcile_equity(bal)
        except Exception as exc:
            log.debug("Balance fetch failed (%s); using derived equity", exc)
            risk_status = self._risk_snapshot()
            bal = risk_status.get("day_start_equity", 0.0) + risk_status.get("realized_pnl_today", 0.0)

        yesterday = stats.get("yesterday", {})
        prev_str = (f"{yesterday.get('wins', 0)}W / {yesterday.get('losses', 0)}L "
                    f"({yesterday.get('win_rate', 0.0):.1f}%) "
                    f"{yesterday.get('pnl', 0.0):+.2f} USD"
                    if yesterday.get("total_trades") else "no trades")
        # Positions opened earlier that settled today (crossed UTC midnight, or
        # the bot was down at expiry). Shown separately so "today's trades" stays
        # what was actually taken today.
        settled = stats.get("settled_today", {})
        carried = max(0, int(settled.get("total_trades", 0)) - int(stats.get("total_trades", 0)))
        carry_str = ""
        if carried:
            carry_str = (f"║  Settled today (cash): {settled.get('total_trades', 0)} "
                         f"({settled.get('wins', 0)}W / {settled.get('losses', 0)}L) "
                         f"{settled.get('pnl', 0.0):+.2f} USD, incl. {carried} opened earlier\n")

        outcome_tag = f"WIN (+{(pnl/stake*100):.1f}%)" if pnl > 0 else f"LOSS (-${abs(pnl):.2f})"
        dur_str = f"{int(dur_sec//60)}m {int(dur_sec%60)}s"
        close_card = (
            f"\n╔════════════════════════════════════════════════════════════════════════╗\n"
            f"║  {'✅' if pnl > 0 else '❌'} TRADE CLOSED [{sv_close.upper()} {ct_close.upper()} • {outcome_tag}]\n"
            f"║  Asset: {symbol:<14} | Direction: {direction.upper():<6} | Contract: #{cid}\n"
            f"║  Entry: {entry_price:.4f} ➔ Exit: {exit_price:.4f} | Hold Time: {dur_str}\n"
            f"║  PnL: {pnl:+.2f} USD | Active Win Streak: {stats.get('win_streak', 0)} Wins\n"
            f"║  Updated Balance: ${bal:.2f} USD | Today (opened): {stats.get('wins', 0)}W / {stats.get('losses', 0)}L ({stats.get('win_rate', 0):.1f}%)\n"
            f"║  Yesterday: {prev_str}\n"
            f"{carry_str}"
            f"╚════════════════════════════════════════════════════════════════════════╝"
        )
        log.info(close_card)
        sub = self._contract_subs.pop(cid, None)
        if sub:
            await self.client.unsubscribe(sub)

        # Dispatch real-time Telegram alert
        asyncio.create_task(self.telegram.notify_trade_close({
            "contract_id": cid,
            "symbol": symbol,
            "direction": direction,
            "pnl": pnl,
            "entry_price": entry_price,
            "exit_price": exit_price,
            "stake": stake,
            "duration_sec": dur_sec,
            "win_streak": stats.get("win_streak", 0),
            "total_trades": stats.get("total_trades", 0),
            "wins": stats.get("wins", 0),
            "losses": stats.get("losses", 0),
            "balance": bal,
            "day_pnl": stats.get("day_pnl", 0.0),
            "yesterday": yesterday,
            "settled_today": settled,
            "carried": carried,
        }))

        # Automated Loss Forensic Post-Mortem Hook
        if pnl < 0:
            asyncio.create_task(self._conduct_loss_post_mortem(
                cid=cid, tracker=tracker, pnl=pnl, exit_price=exit_price,
                status=poc.get("status", "sold")
            ))

        # 10-Trade Automated Milestone & Loss Learning Report
        milestone = self.learner.check_and_run_milestone()
        if milestone:
            self._log_milestone_banner(milestone)
            asyncio.create_task(self._run_gemini_milestone_audit(milestone))

        await self._maybe_review()

        if Path("STOP_AFTER_TRADE").exists() and len(self._active_trackers) == 0:
            log.info("🏁 DRAIN COMPLETE: All active trades have closed. Shutting down bot gracefully as requested.")
            self._stop.set()

    async def _conduct_loss_post_mortem(self, cid: int, tracker: Optional[ActiveTradeTracker],
                                         pnl: float, exit_price: float, status: str) -> None:
        """
        Captures exact indicators, asset state, and Gemini analysis upon any losing trade.
        """
        try:
            trade = self.store.get_trade(cid) or {}
            symbol = tracker.symbol if tracker else trade.get("symbol", "UNKNOWN")
            direction = tracker.direction if tracker else trade.get("direction", "UNKNOWN")
            entry_price = tracker.entry_price if tracker else trade.get("entry_price", 0.0)
            entry_time = tracker.entry_time if tracker else trade.get("entry_time", time.time())
            duration_sec = time.time() - entry_time
            peak_profit = tracker.peak_profit if tracker else 0.0
            exit_reason = (tracker.exit_reason if tracker and tracker.exit_reason != "Broker settlement / market close"
                           else f"Broker settlement ({status})")
            entry_ind = (tracker.entry_indicators if tracker and tracker.entry_indicators
                         else trade.get("indicators", {}))

            # Capture latest exit indicators from candle feed if available
            exit_ind = {}
            if symbol in self.feeds:
                try:
                    df = self.feeds[symbol].frame()
                    if len(df) >= self.cfg.strategy.min_candles:
                        ind_df = compute_indicators(df, self.cfg.strategy)
                        last_bar = ind_df.iloc[-1]
                        exit_ind = {
                            "rsi": float(last_bar["rsi"]),
                            "macd_hist": float(last_bar["macd_hist"]),
                            "bb_pctb": float(last_bar["bb_pctb"]),
                            "adx": float(last_bar["adx"]),
                            "atr": float(last_bar["atr"]),
                            "close": float(last_bar["close"]),
                            "ema_fast": float(last_bar["ema_fast"]),
                            "ema_slow": float(last_bar["ema_slow"]),
                            "ema_higher_tf": float(last_bar["ema_higher_tf"]),
                        }
                except Exception as exc:
                    log.debug("Exit indicator capture notice: %s", exc)

            pre_veto = tracker.pre_trade_veto if tracker else ""
            trade_id = trade.get("id", cid)

            # Ground truth for the audit trail. The LLM post-mortem used to be
            # handed the fill price alongside signal-bar indicators and then
            # "discover" a rule breach that never happened (e.g. #322: fill
            # 7328.50 vs EMA9 7328.97, while the signal bar closed 7329.10,
            # comfortably above EMA9). Record what the rules actually saw.
            sig_close = float(entry_ind.get("close") or entry_price)
            ema9, ema21 = entry_ind.get("ema_fast"), entry_ind.get("ema_slow")
            ema50, macd = entry_ind.get("ema_trend"), entry_ind.get("macd_hist")
            facts = []
            if ema9 is not None:
                ok = sig_close >= float(ema9) if direction == "long" else sig_close <= float(ema9)
                facts.append(f"close{'>=' if direction == 'long' else '<='}ema9 {'ok' if ok else 'FAILED'}")
            if ema50 is not None:
                ok = sig_close >= float(ema50) if direction == "long" else sig_close <= float(ema50)
                facts.append(f"close{'>=' if direction == 'long' else '<='}ema50 {'ok' if ok else 'FAILED'}")
            if ema9 is not None and ema21 is not None:
                ok = float(ema9) > float(ema21) if direction == "long" else float(ema9) < float(ema21)
                facts.append(f"ema9{'>' if direction == 'long' else '<'}ema21 {'ok' if ok else 'FAILED'}")
            if macd is not None:
                ok = float(macd) > 0 if direction == "long" else float(macd) < 0
                facts.append(f"macd {float(macd):+.4f} {'ok' if ok else 'FAILED'}")
            log.info("  * Signal-bar facts: close=%.4f ema9=%.4f ema21=%.4f ema50=%.4f | %s | fill=%.4f",
                     sig_close, float(entry_ind.get("ema_fast") or 0),
                     float(entry_ind.get("ema_slow") or 0),
                     float(entry_ind.get("ema_trend") or 0),
                     ", ".join(facts) or "n/a", entry_price)

            pm = await self.gemini.analyze_loss(
                trade_id=trade_id, symbol=symbol, direction=direction, pnl=pnl,
                entry_price=entry_price, exit_price=exit_price, duration_sec=duration_sec,
                peak_profit=peak_profit, exit_reason=exit_reason,
                entry_indicators=entry_ind, exit_indicators=exit_ind,
                pre_trade_veto=pre_veto, signal_close=sig_close,
            )

            # Store in database
            self.store.log_loss_post_mortem(
                contract_id=cid, symbol=symbol, direction=direction, pnl=pnl,
                entry_price=entry_price, exit_price=exit_price, duration_sec=duration_sec,
                peak_profit=peak_profit, exit_reason=exit_reason,
                entry_indicators=entry_ind, exit_indicators=exit_ind,
                gemini_post_mortem=pm, failure_category=pm.get("failure_category", "Unknown"),
                root_cause=pm.get("root_cause", ""),
                recommended_patch=str(pm.get("recommended_patch", "")),
            )

            # Append to persistent JSONL log
            pm_record = {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "trade_id": trade_id,
                "contract_id": cid,
                "symbol": symbol,
                "direction": direction,
                "pnl": pnl,
                "entry_price": entry_price,
                "exit_price": exit_price,
                "duration_sec": round(duration_sec, 1),
                "peak_profit": round(peak_profit, 3),
                "exit_reason": exit_reason,
                "entry_indicators": entry_ind,
                "exit_indicators": exit_ind,
                "gemini_analysis": pm,
            }
            pm_path = Path(self.cfg.log_dir) / "loss_post_mortems.jsonl"
            with open(pm_path, "a") as f:
                f.write(json.dumps(pm_record) + "\n")

            # Structured console/file log
            log.info("=" * 72)
            log.info("🚨 POST-MORTEM FORENSIC ANALYSIS: TRADE LOSS [Trade #%s | %s %s | -$%.2f]",
                     trade_id, symbol, direction.upper(), abs(pnl))
            log.info("  * Duration: %.1fs | Peak Profit: +$%.2f | Exit Reason: %s",
                     duration_sec, peak_profit, exit_reason)
            log.info("  * Entry Indicators: RSI=%.1f | MACDh=%.4f | BB%%B=%.2f | ADX=%.1f | ATR=%.4f",
                     float(entry_ind.get("rsi") or 0), float(entry_ind.get("macd_hist") or 0),
                     float(entry_ind.get("bb_pctb") or 0), float(entry_ind.get("adx") or 0),
                     float(entry_ind.get("atr") or 0))
            if exit_ind:
                log.info("  * Exit Indicators:  RSI=%.1f | MACDh=%.4f | BB%%B=%.2f | ADX=%.1f",
                         float(exit_ind.get("rsi") or 0), float(exit_ind.get("macd_hist") or 0),
                         float(exit_ind.get("bb_pctb") or 0), float(exit_ind.get("adx") or 0))
            log.info("  * Category: %s", pm.get("failure_category", "N/A"))
            log.info("  * Root Cause: %s", pm.get("root_cause", "N/A"))
            log.info("  * Flawed Indicators: %s", pm.get("flawed_indicators", []))
            log.info("  * Recommended Strategy Patch: %s", pm.get("recommended_patch", "N/A"))
            log.info("=" * 72)
        except Exception as exc:
            log.exception("Error in _conduct_loss_post_mortem for cid %s: %s", cid, exc)

    async def _run_gemini_milestone_audit(self, milestone: dict) -> None:
        try:
            b_idx = milestone["batch_index"]
            batch_trades = self.store.recent_closed(self.cfg.learning.review_every_n_trades)
            params = self.learner.params.to_json()
            audit_res = await self.gemini.audit_milestone_batch(b_idx, batch_trades, json.loads(params))
            if audit_res.get("audit"):
                log.info("=" * 72)
                log.info("🤖 GEMINI AI MILESTONE AUDIT (Batch #%d):", b_idx)
                for line in audit_res["audit"].split("\n"):
                    if line.strip():
                        log.info("  * %s", line.strip())
                log.info("=" * 72)
        except Exception as exc:
            log.debug("Gemini milestone audit error: %s", exc)

    def _log_milestone_banner(self, m: dict) -> None:
        b_idx = m["batch_index"]
        b_win = m["batch_wins"]
        b_loss = m["batch_losses"]
        b_wr = m["batch_win_rate"] * 100
        b_net = m["batch_net_pnl"]
        b_prof = m["batch_gross_profit"]
        b_loss_amt = m["batch_gross_loss"]
        b_pf = m["batch_profit_factor"]

        o_trades = m["overall_trades"]
        o_win = m["overall_wins"]
        o_loss = m["overall_losses"]
        o_wr = m["overall_win_rate"] * 100
        o_net = m["overall_net_pnl"]
        o_pf = m["overall_profit_factor"]

        lines = [
            "=" * 72,
            f"📊 MILESTONE: 10 TRADES COMPLETED (Batch #{b_idx} | Total {o_trades} Trades)",
            "-" * 72,
            f"BATCH PERFORMANCE (Last 10 Trades):",
            f"  * Win Rate:      {b_wr:.1f}% ({b_win} Wins, {b_loss} Losses, {m.get('batch_be', 0)} Breakeven)",
            f"  * Gross Profit:  +${b_prof:.2f}",
            f"  * Gross Loss:    -${b_loss_amt:.2f}",
            f"  * Batch Net PnL: {'+' if b_net >= 0 else ''}${b_net:.2f}",
            f"  * Profit Factor: {b_pf:.2f}",
            "",
            f"SESSION PERFORMANCE ({o_trades} Total Trades in Memory):",
            f"  * Win Rate:      {o_wr:.1f}% ({o_win} Wins, {o_loss} Losses)",
            f"  * Total Gross:   +${m['overall_gross_profit']:.2f} | Gross Loss: -${m['overall_gross_loss']:.2f}",
            f"  * Total Net PnL: {'+' if o_net >= 0 else ''}${o_net:.2f}",
            f"  * Profit Factor: {o_pf:.2f}",
            "",
            f"AI PARAMETERS & CONTINUOUS LEARNING:",
            f"  * Active Strategy: v{m['params_version']} | Min Score: {m['min_score']:.2f} | RSI Bounds: [{m['rsi_short_min']:.1f} - {m['rsi_long_max']:.1f}]",
        ]
        if m.get("notes"):
            for note in m["notes"]:
                lines.append(f"  * {note}")
        lines.append("=" * 72)
        for line in lines:
            log.info(line)

    # ------------------------------------------------------------------ #
    # Self-learning + housekeeping
    # ------------------------------------------------------------------ #
    async def _maybe_review(self) -> None:
        if self.learner.should_review():
            report = await asyncio.to_thread(self.learner.review)
            if report.changes:
                log.warning("STRATEGY ADJUSTED: %s", report.changes)

    async def _maintenance_loop(self) -> None:
        last_status = 0.0
        last_portfolio_sync = 0.0
        while True:
            await asyncio.sleep(15)
            try:
                if self.risk.kill_switch_active():
                    if self.cfg.risk.flatten_on_kill_switch and not self._flattened:
                        await self._flatten_all()

                # Periodic portfolio reconciliation with Deriv broker state
                if not self.dry_run and self._active_trackers and time.time() - last_portfolio_sync >= 45:
                    last_portfolio_sync = time.time()
                    try:
                        port_res = await self.client._request({"portfolio": 1})
                        active_ids = {c.get("contract_id") for c in port_res.get("portfolio", {}).get("contracts", [])}
                        for cid in list(self._active_trackers.keys()):
                            if cid not in active_ids:
                                poc_res = await self.client._request({"proposal_open_contract": 1, "contract_id": cid})
                                poc = poc_res.get("proposal_open_contract", {})
                                pnl = float(poc.get("profit", 0.0))
                                exit_price = float(poc.get("exit_tick") or poc.get("sell_spot") or poc.get("current_spot") or 0.0)
                                log.info("RECONCILED: Contract %s was closed externally on Deriv (status=%s, pnl=%.2f, exit=%s)",
                                         cid, poc.get("status"), pnl, exit_price)
                                ext_tracker = self._active_trackers.get(cid)
                                safe_ts = _safe_exit_ts(poc, ext_tracker.entry_time if ext_tracker else 0.0)
                                self.store.log_close_trade(
                                    cid, exit_price, pnl, exit_time=safe_ts,
                                    peak_profit=ext_tracker.peak_profit if ext_tracker else None,
                                    exit_reason=ext_tracker.exit_reason if ext_tracker else None,
                                )
                                ct_ext = ext_tracker.contract_type if ext_tracker else "multiplier"
                                sv_ext = (
                                    ext_tracker.strategy_version
                                    if ext_tracker else (self.store.get_kv(f"cid_track:{cid}") if hasattr(self.store, "get_kv") else None) or "v6"
                                )
                                self._book_for(ct_ext, sv_ext).register_close(cid, pnl)
                                self.learner.note_trade_closed()
                                milestone = self.learner.check_and_run_milestone()
                                if milestone:
                                    self._log_milestone_banner(milestone)
                                    asyncio.create_task(self._run_gemini_milestone_audit(milestone))
                                tracker = self._active_trackers.pop(cid, None)
                                self._finalized.add(cid)
                                sub = self._contract_subs.pop(cid, None)
                                if sub:
                                    try:
                                        await self.client.unsubscribe(sub)
                                    except Exception:
                                        pass
                                if pnl < 0:
                                    asyncio.create_task(self._conduct_loss_post_mortem(
                                        cid=cid, tracker=tracker, pnl=pnl, exit_price=exit_price,
                                        status=poc.get("status", "sold")
                                    ))
                    except Exception as exc:
                        log.debug("Portfolio reconciliation skipped: %s", exc)

                if Path("STOP_AFTER_TRADE").exists():
                    if not getattr(self, "_drain_mode_announced", False):
                        self._drain_mode_announced = True
                        log.info("🛑 DRAIN MODE ACTIVE: No new trades will be opened. Waiting for %d active trade(s) to close before shutdown.",
                                 len(self._active_trackers))
                    if len(self._active_trackers) == 0:
                        log.info("🏁 DRAIN COMPLETE: All active trades have closed. Shutting down bot gracefully as requested.")
                        self._stop.set()
                        break

                # Hourly Pristine REST Candle Re-Sync (Flushes incremental tick drift every 60 minutes)
                if not self.dry_run and time.time() - getattr(self, "_last_candle_resync_time", 0.0) >= 3600.0:
                    self._last_candle_resync_time = time.time()
                    asyncio.create_task(self._resync_all_candle_history())

                # Dead-Feed Watchdog (every 60s): detect dropped OHLC subscriptions and re-subscribe automatically
                if not self.dry_run and time.time() - getattr(self, "_last_feed_watchdog_time", 0.0) >= 60.0:
                    self._last_feed_watchdog_time = time.time()
                    asyncio.create_task(self._recover_stale_feeds())

                # Periodic closed-market capability refresh (every 15m): activates Forex/Gold on weekday open
                if not self.dry_run and time.time() - getattr(self, "_last_market_refresh", 0.0) >= 900.0:
                    self._last_market_refresh = time.time()
                    asyncio.create_task(self._refresh_closed_markets())

                # 15-Minute Periodic Live Engine Audit Report (Log + Telegram)
                audit_interval_sec = max(60, self.cfg.telegram.report_interval_min * 60)
                if self._last_audit_report_time == 0.0 or (time.time() - self._last_audit_report_time >= audit_interval_sec):
                    self._last_audit_report_time = time.time()
                    await self._emit_engine_audit_report()

                # Weekend FX pre-close flatten (Fri >= 21:40 UTC): prevent leaving Forex/Gold open across weekend gaps
                if not self.dry_run:
                    if _is_fx_weekend_closed():
                        if not self._weekend_flattened:
                            self._weekend_flattened = True
                            await self._flatten_weekend_fx()
                    else:
                        if self._weekend_flattened:
                            self._weekend_flattened = False
                            self._feed_backoff_until.clear()
                            for _sym, _sc in self._cfg_sym_map.items():
                                if _sc.asset_class in (AssetClass.FOREX, AssetClass.COMMODITIES):
                                    self._closed_markets.discard(_sym)

                # Periodic broker reconciliation: sync recently settled broker trades every 5 minutes (avoids RateLimit)
                if time.time() - getattr(self, "_last_broker_trade_sync", 0.0) >= 300.0:
                    self._last_broker_trade_sync = time.time()
                    await self._sync_recent_broker_trades()
                    try:
                        sync_bal = await self.client.get_balance()
                        if self.store and hasattr(self.store, "set_kv"):
                            self.store.set_kv("account_balance", f"{sync_bal:,.2f} USD")
                        fresh_test = os.getenv("FRESH_TEST_SESSION_TODAY", "false").lower() in ("true", "1", "yes")
                        if not fresh_test and self.store and hasattr(self.store, "get_day_stats"):
                            self._reconcile_books_from_store(sync_bal, verbose=False)
                    except Exception:
                        pass

                await self._maybe_send_daily_summary()

                if time.time() - last_status >= 15:
                    last_status = time.time()
                    if self._active_trackers:
                        pos_summary = ", ".join(
                            f"{t.symbol}: ${t.current_profit:+.2f} (pk ${t.peak_profit:+.2f})"
                            for t in self._active_trackers.values()
                        )
                        log.info("📊 LIVE ACTIVE POSITIONS (%d): %s", len(self._active_trackers), pos_summary)
                    else:
                        prices = " | ".join(
                            f"{s}: {self.feeds[s].last_price:.4f}"
                            for s in self.symbols
                            if s in self.feeds and math.isfinite(self.feeds[s].last_price)
                        )
                        log.debug("SCAN [%s] Balance: $%.2f | Ticks: %s",
                                  "DRY-RUN" if self.dry_run else "LIVE",
                                  self._risk_snapshot().get("day_start_equity", 0.0),
                                  prices or "streaming...")

                await self._maybe_review()
            except Exception:
                log.exception("maintenance error")

    async def _emit_engine_audit_report(self) -> None:
        """Emits beautified Live Engine Audit Report to console/log and Telegram."""
        stats = self.store.get_today_audit_stats()
        open_pos = len(self._active_trackers)
        st = self._risk_snapshot()
        # Live broker balance is authoritative; reconcile the day-start equity
        # so the daily loss/profit limits cannot drift from reality.
        try:
            bal = await self.client.get_balance()
            for book in {id(b): b for b in self.risk_books.values()}.values():
                book.reconcile_equity(bal)
            st = self._risk_snapshot()
        except Exception as exc:
            log.debug("Audit balance fetch failed (%s); using derived equity", exc)
            bal = st.get("day_start_equity", 0.0) + st.get("realized_pnl_today", 0.0)
        ist_time = (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).strftime("%I:%M:%S %p IST")
        total = stats.get("total_trades", 0)
        wins = stats.get("wins", 0)
        losses = stats.get("losses", 0)
        wr = stats.get("win_rate", 0.0)
        day_pnl = stats.get("day_pnl", 0.0)
        streak = stats.get("win_streak", 0)
        yday = stats.get("yesterday", {})
        allt = stats.get("all_time", {})
        settled = stats.get("settled_today", {})
        carried = max(0, int(settled.get("total_trades", 0)) - int(total))
        prev_str = (f"{yday.get('wins', 0)}W / {yday.get('losses', 0)}L "
                    f"({yday.get('win_rate', 0.0):.1f}%) | {yday.get('pnl', 0.0):+.2f} USD"
                    if yday.get("total_trades") else "no trades")
        carry_line = ""
        if carried:
            carry_line = (f"║  Settled today (cash): {settled.get('total_trades', 0)} Trades "
                          f"({settled.get('wins', 0)}W / {settled.get('losses', 0)}L) | "
                          f"{settled.get('pnl', 0.0):+.2f} USD, incl. {carried} opened earlier\n")
        day_label = stats.get("date", "today")
        pnl_mark = "🟢" if day_pnl >= 0 else "🔴"

        audit_card = (
            f"\n╔══════════════════════════════════════════════════════════════════════════════╗\n"
            f"║                         LIVE ENGINE AUDIT UPDATE                             ║\n"
            f"╠══════════════════════════════════════════════════════════════════════════════╣\n"
            f"║  Scan Engine Status: {ist_time} bar close nominal across {len(self.symbols)} symbols\n"
            f"║  Active Open Contracts: {open_pos:<4}                                               \n"
            f"║  Current Account Balance: ${bal:.2f} USD                                      \n"
            f"║  Today (opened, IST, {day_label}): {total} Trades ({wins}W / {losses}L) | Win Rate: {wr:.1f}% | {day_pnl:+.2f} USD {pnl_mark}\n"
            f"{carry_line}"
            f"║  Yesterday: {prev_str}\n"
            f"║  All-time Journal: {allt.get('total_trades', 0)} Trades ({allt.get('wins', 0)}W / {allt.get('losses', 0)}L) | Win Rate: {allt.get('win_rate', 0.0):.1f}% | {allt.get('pnl', 0.0):+.2f} USD\n"
            f"║  Active Win Streak: {streak} Consecutive Wins                                  \n"
            f"║  Loss Clamp: {self.cfg.risk.max_consecutive_losses} consecutive losses -> cooldown\n"
            f"║  Active Filters: regime + ATR gates, Rise/Fall edge guard (see startup log)   \n"
            f"╚══════════════════════════════════════════════════════════════════════════════╝"
        )
        log.info(audit_card)

        # Dispatch 15-min update to Telegram
        audit_payload = {
            "open_positions": open_pos,
            "balance": bal,
            "total_trades": total,
            "wins": wins,
            "losses": losses,
            "day_pnl": day_pnl,
            "win_streak": streak,
            "day_label": day_label,
            "yesterday": yday,
            "settled_today": settled,
            "carried": carried,
            "all_time": allt,
            "pnl_mark": pnl_mark,
            "symbol_count": len(self.symbols),
            "loss_clamp": self.cfg.risk.max_consecutive_losses,
        }
        await self.telegram.notify_engine_audit(audit_payload)

    async def _maybe_send_daily_summary(self) -> None:
        """Send a summary of the completed UTC day once, right after rollover.

        Without this, the first alert of a new day reports "today: 0 trades" and
        yesterday's result is never announced on its own. The marker is stored in
        the journal so restarts do not duplicate or skip the summary.
        """
        # Indian Standard Time (IST, UTC+5:30): rollover check at 12:00 AM midnight IST
        ist_now = datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)
        today = ist_now.strftime("%Y-%m-%d")
        now = time.time()
        if now - getattr(self, "_last_summary_check", 0.0) < 60:
            return
        self._last_summary_check = now
        last = self.store.get_kv("last_daily_summary_day")
        if last == today:
            return
        if last is None:
            # First run with this feature: do not retro-send an arbitrary day.
            self.store.set_kv("last_daily_summary_day", today)
            return
        prev = self.store.get_day_stats(1)
        if prev.get("total_trades"):
            allt = self.store.get_all_time_stats()
            await self.telegram.notify_daily_summary(
                prev, allt, self.store.get_day_stats(1, "settled"))
            log.info("🗓 Daily summary sent for %s: %d trades, %dW/%dL, %+.2f USD",
                     prev.get("date"), prev.get("total_trades", 0), prev.get("wins", 0),
                     prev.get("losses", 0), prev.get("pnl", 0.0))
        else:
            log.info("🗓 No trades settled on %s; daily summary skipped", prev.get("date"))
        self.store.set_kv("last_daily_summary_day", today)

    def _all_open_positions(self) -> Dict[int, OpenPosition]:
        """Union of open positions across the isolated books."""
        merged: Dict[int, OpenPosition] = {}
        for book in self.risk_books.values():
            merged.update(book.open_positions)
        return merged

    async def _flatten_weekend_fx(self) -> None:
        """Close open Forex/Gold positions ahead of Friday weekend close to avoid multi-day gap risk."""
        for cid, tracker in list(self._active_trackers.items()):
            sc = self.symbols.get(tracker.symbol)
            if not sc or sc.asset_class not in (AssetClass.FOREX, AssetClass.COMMODITIES) or tracker.selling:
                continue
            tracker.selling = True
            tracker.exit_reason = "Weekend FX pre-close flatten"
            log.info("WEEKEND FX FLATTEN [%s #%s]: Closing before weekend market close (PnL $%+.2f)",
                     tracker.symbol, cid, tracker.current_profit)
            try:
                await self.client.sell_contract(cid)
            except Exception as exc:
                if "MarketIsClosed" in str(exc) or "market is presently closed" in str(exc).lower():
                    self._mark_market_closed(tracker.symbol)
                log.warning("Weekend flatten skipped for %s #%s (%s)", tracker.symbol, cid, exc)
                tracker.selling = False

    async def _recover_stale_feeds(self) -> None:
        """Re-subscribe any open-market symbol whose live WebSocket OHLC stream stopped ticking."""
        now = time.time()
        fx_closed = _is_fx_weekend_closed(now)
        for sym, feed in list(self.feeds.items()):
            sc = self.symbols.get(sym)
            if not sc:
                continue
            if fx_closed and sc.asset_class in (AssetClass.FOREX, AssetClass.COMMODITIES):
                continue
            if now < self._feed_backoff_until.get(sym, 0.0):
                continue
            stale_limit = max(180.0, float(feed.granularity) * 2.5)
            age = feed.ohlc_age_sec
            if age <= stale_limit:
                continue
            log.warning("🔄 DEAD FEED WATCHDOG [%s]: No live OHLC ticks for %.0fs (> %.0fs) -> Re-subscribing stream!",
                        sym, age, stale_limit)
            old_sub = self._sym_subs.pop(sym, None)
            if old_sub:
                try:
                    await self.client.unsubscribe(old_sub)
                except Exception:
                    pass
            try:
                await asyncio.sleep(0.5)
                new_sub = await self.client.subscribe_candles(
                    sym, sc.granularity, self._history_count_for(sym, sc.granularity), feed.handle,
                )
                feed.last_ohlc_ts = time.time()
                self._sym_subs[sym] = new_sub
                self._feed_subs.append(new_sub)
                self._feed_backoff_until.pop(sym, None)
                self._closed_markets.discard(sym)
                log.info("✓ DEAD FEED RECOVERED [%s]: Live OHLC subscription restored (%d bars)", sym, len(feed.frame()))
            except Exception as exc:
                msg = str(exc)
                if "MarketIsClosed" in msg or "closed" in msg.lower():
                    self._mark_market_closed(sym)
                    log.info("Closed market detected for %s (%s); pausing feed watchdog 30m", sym, msg)
                else:
                    log.warning("Dead-feed recovery failed for %s (%s); will retry next cycle", sym, exc)

    async def _resync_all_candle_history(self) -> None:
        """Background task that re-fetches 249 finalized exchange candles directly from Deriv's REST API.
        Eliminates WebSocket incremental tick-delta drift and keeps all indicators pristine."""
        log.info("🔄 HOURLY CANDLE RE-SYNC: Refreshing pristine exchange candles for all active symbols...")
        resynced = 0
        now = time.time()
        fx_closed = _is_fx_weekend_closed(now)
        for sym, feed in list(self.feeds.items()):
            sc = self.symbols.get(sym)
            if sc and fx_closed and sc.asset_class in (AssetClass.FOREX, AssetClass.COMMODITIES):
                continue
            if now < self._feed_backoff_until.get(sym, 0.0):
                continue
            try:
                res = await self.client.request({
                    "ticks_history": sym,
                    "adjust_start_time": 1,
                    "count": self._history_count_for(sym, feed.granularity),
                    "end": "latest",
                    "style": "candles",
                    "granularity": feed.granularity
                })
                candles = res.get("candles", [])
                if candles:
                    feed._load_history(candles)
                    self._closed_markets.discard(sym)
                    resynced += 1
                await asyncio.sleep(0.3)
            except Exception as exc:
                msg = str(exc)
                if "MarketIsClosed" in msg or "closed" in msg.lower():
                    self._mark_market_closed(sym)
        log.info("✓ HOURLY CANDLE RE-SYNC COMPLETE: Refreshed %d/%d active symbols!", resynced, len(self.feeds))

    async def _flatten_all(self) -> None:
        self._flattened = True
        log.warning("Kill switch: closing all open contracts")
        for cid in list(self._all_open_positions()):
            try:
                await self.client.sell_contract(cid)
            except DerivAPIError as exc:
                log.error("Could not close %s: %s", cid, exc)

    # ------------------------------------------------------------------ #
    # V8 Real-Market Multiplier 6-Engine Loop (100% isolated from V6/V7)
    # ------------------------------------------------------------------ #
    async def _v8_fetch_closed_df(self, symbol: str, granularity: int, count: int, now_ts: float):
        """Fetch strictly closed 1h/4h bars for V8 (with 1h->4h resampling fallback)."""
        try:
            raw = await self.client.get_candles(symbol, granularity, count)
            df = build_closed_df(raw, granularity, now_ts)
            if len(df) >= 212 or granularity != 14400:
                return df
        except DerivAPIError as exc:
            if exc.code == "MarketIsClosed" or "closed" in exc.message.lower():
                self._mark_market_closed(symbol)
                raise
            if granularity != 14400:
                raise
        raw_1h = await self.client.get_candles(symbol, 3600, 1000)
        df_1h = build_closed_df(raw_1h, 3600, now_ts)
        return resample_closed_4h_from_1h(df_1h, now_ts)

    def _v8_open_tracker_for_leg(self, leg_id: str) -> Optional[ActiveTradeTracker]:
        for t in self._active_trackers.values():
            if t.strategy_version == "v8" and t.leg_id == leg_id and not t.selling:
                return t
        return None

    async def _v8_open_leg(self, sig, balance: float) -> bool:
        """Open a single V8 real-market Multiplier leg with server-side 85% SL and no TP cap."""
        leg = sig.leg
        stake = max(1.0, float(getattr(self.cfg, "v8_stake_usd", 1.0) or 1.0))
        sl_amt = round(max(0.10, stake * leg.sl_frac), 2)
        v8_book = self._book_for("multiplier", "v8")
        if self.dry_run:
            log.info("[DRY RUN] V8 OPEN %s (%s) %s stake=$%.2f x%d SL=$%.2f (%s)",
                     leg.leg_id, leg.symbol, sig.direction.upper(), stake, leg.multiplier, sl_amt, sig.reason)
            return True
        if Path("STOP_AFTER_TRADE").exists():
            return False
        self._v8_in_flight.add(leg.leg_id)
        try:
            buy = await self.client.buy_multiplier(
                symbol=leg.symbol, direction=sig.direction, stake=stake,
                multiplier=leg.multiplier, stop_loss=sl_amt, take_profit=None,
            )
            cid = int(buy["contract_id"])
            now_ts = time.time()
            self._v8_last_bar_ts[leg.leg_id] = int(sig.bar_ts)
            if self.store and hasattr(self.store, "set_kv"):
                self.store.set_kv(f"v8_last_bar:{leg.leg_id}", str(int(sig.bar_ts)))
                self.store.set_kv(f"cid_track:{cid}", "v8")
                self.store.set_kv(f"cid_leg:{cid}", leg.leg_id)
                self.store.set_kv(f"cid_meta:{cid}", json.dumps({
                    "leg_id": leg.leg_id,
                    "entry_bar_ts": int(sig.bar_ts),
                    "max_bars": int(leg.max_bars),
                    "gran": int(leg.granularity),
                    "mult": int(leg.multiplier),
                    "direction": sig.direction,
                }))
            v8_book.register_open(
                cid, leg.symbol, sl_amt, stake,
                contract_type="multiplier", direction=sig.direction, opened_at=now_ts,
            )
            self._active_trackers[cid] = ActiveTradeTracker(
                contract_id=cid, symbol=leg.symbol, direction=sig.direction,
                stake=stake, entry_price=sig.price, entry_time=now_ts,
                contract_type="multiplier",
                entry_indicators=dict(sig.indicators),
                pre_trade_veto="V8 Real-Market Multiplier Engine",
                risk_amount=sl_amt,
                strategy_version="v8",
                book_key="v8:multiplier",
                leg_id=leg.leg_id,
                entry_bar_ts=int(sig.bar_ts),
            )
            self.store.log_open_trade(
                contract_id=cid, symbol=leg.symbol, asset_class=leg.asset_class,
                direction=sig.direction, entry_time=now_ts, entry_price=sig.price,
                stake=stake, multiplier=leg.multiplier, risk_amount=sl_amt,
                sl_amount=sl_amt, tp_amount=0.0,
                regime=leg.strategy.lower(), confidence=0.80, score=4.0,
                indicators=dict(sig.indicators), components={"leg_id": leg.leg_id},
                contract_type="multiplier", strategy_version="v8",
            )
            log.info("🚀 OPEN [V8:%s] %s %s stake=$%.2f x%d SL=$%.2f #%d (%s)",
                     leg.leg_id, leg.symbol, sig.direction.upper(), stake, leg.multiplier, sl_amt, cid, sig.reason)
            if getattr(self.cfg.telegram, "notify_trade_open", True):
                asyncio.create_task(self.telegram.notify_trade_open({
                    "contract_id": cid, "symbol": leg.symbol, "direction": sig.direction,
                    "contract_type": "multiplier", "strategy_version": "v8", "stake": stake,
                    "entry_price": sig.price, "duration": 0, "duration_unit": "m",
                    "duration_reason": f"V8 {leg.label} • {sig.reason}",
                    "score": 4.0, "indicators": dict(sig.indicators),
                }))
            await self._track_contract(cid)
            return True
        except DerivAPIError as exc:
            if exc.code == "MarketIsClosed" or "closed" in exc.message.lower():
                self._mark_market_closed(leg.symbol)
                log.info("V8 skipped (market closed) [%s %s]: %s", leg.leg_id, leg.symbol, exc.message)
            else:
                log.error("V8 order rejected by Deriv [%s %s]: %s", leg.leg_id, leg.symbol, exc)
            return False
        except Exception as exc:
            log.error("V8 unexpected error opening %s (%s): %s", leg.leg_id, leg.symbol, exc)
            return False
        finally:
            self._v8_in_flight.discard(leg.leg_id)

    async def _run_v8_cycle(self, now_ts: Optional[float] = None) -> None:
        """Evaluate closed-bar exits first, then entries, across all 6 V8 legs."""
        if self.cfg.trade_mode is not TradeMode.ARENA or "v8" not in self._active_tracks():
            return
        now = float(now_ts if now_ts is not None else time.time())
        v8_book = self._book_for("multiplier", "v8")
        if v8_book.day != v8_book._today():
            try:
                cur_bal = await self.client.get_balance()
            except Exception:
                cur_bal = float(v8_book.day_start_equity or 0.0)
            v8_book.roll_day_if_needed(cur_bal)

        # Fetch each required (symbol, granularity) once per cycle
        df_cache: Dict[tuple[str, int], object] = {}
        needed = sorted({(leg.symbol, leg.granularity) for leg in V8_LEGS})
        for sym, gran in needed:
            has_open = any(
                t.strategy_version == "v8" and t.symbol == sym and not t.selling
                for t in self._active_trackers.values()
            )
            if self._is_symbol_market_closed(sym) and not has_open:
                continue
            try:
                df_cache[(sym, gran)] = await self._v8_fetch_closed_df(sym, gran, 320, now)
            except DerivAPIError as exc:
                if exc.code == "MarketIsClosed" or "closed" in exc.message.lower():
                    log.debug("V8 candle skip (closed): %s %ss", sym, gran)
                else:
                    log.warning("V8 candle fetch failed (%s %ss): %s", sym, gran, exc)
            except Exception as exc:
                log.warning("V8 candle fetch error (%s %ss): %s", sym, gran, exc)

        # Phase A: Manage exits strictly on completed 1h / 4h bars
        for cid, tracker in list(self._active_trackers.items()):
            if tracker.strategy_version != "v8" or tracker.selling:
                continue
            leg = V8_LEG_BY_ID.get(tracker.leg_id)
            if not leg:
                continue
            df_closed = df_cache.get((leg.symbol, leg.granularity))
            if df_closed is None or df_closed.empty:
                continue
            eff_entry_bar = int(tracker.entry_bar_ts or 0)
            if eff_entry_bar <= 0:
                eff_entry_bar = int(float(tracker.entry_time or now) // leg.granularity) * leg.granularity
            should_exit, reason = evaluate_v8_exit(leg, tracker.direction, eff_entry_bar, df_closed, now)
            if should_exit:
                tracker.selling = True
                tracker.exit_reason = reason
                log.info("V8 EXIT [%s #%s]: %s (PnL %+.2f USD)", leg.leg_id, cid, reason, tracker.current_profit)
                try:
                    await self.client.sell_contract(cid)
                except Exception as exc:
                    if "MarketIsClosed" in str(exc) or "market is presently closed" in str(exc).lower():
                        self._mark_market_closed(leg.symbol)
                    log.warning("V8 sell_contract #%s failed: %s", cid, exc)
                    tracker.selling = False

        # Phase B: Evaluate entries across all 6 legs
        kill_hit = Path(self.cfg.risk.kill_switch_file).exists()
        v8_halted = self._global_daily_loss_hit("v8")
        balance = None
        sym_notes: Dict[str, list[str]] = {}
        for leg in V8_LEGS:
            sym = leg.symbol
            if self._is_symbol_market_closed(sym):
                st_txt = f"{leg.leg_id}: Market closed"
                self._v8_leg_status[leg.leg_id] = st_txt
                sym_notes.setdefault(sym, []).append(st_txt)
                continue
            df_closed = df_cache.get((sym, leg.granularity))
            if df_closed is None or df_closed.empty:
                st_txt = f"{leg.leg_id}: Waiting candles"
                self._v8_leg_status[leg.leg_id] = st_txt
                sym_notes.setdefault(sym, []).append(st_txt)
                continue

            open_tr = self._v8_open_tracker_for_leg(leg.leg_id)
            if open_tr is not None:
                st_txt = f"{leg.leg_id}: OPEN #{open_tr.contract_id} {open_tr.direction.upper()} ({open_tr.current_profit:+.2f})"
                self._v8_leg_status[leg.leg_id] = st_txt
                sym_notes.setdefault(sym, []).append(st_txt)
                continue

            sig, status = evaluate_v8_entry(leg, df_closed)
            st_txt = f"{leg.leg_id}: {status}"
            self._v8_leg_status[leg.leg_id] = st_txt
            sym_notes.setdefault(sym, []).append(st_txt)
            if sig is None:
                continue
            if kill_hit:
                log.info("V8 [%s] skipped: kill switch active", leg.leg_id)
                continue
            if v8_halted:
                cur_min = int(now // 60)
                if cur_min != self._last_global_veto_min.get("v8", -1):
                    self._last_global_veto_min["v8"] = cur_min
                    log.warning("🛑 TRACK CIRCUIT BREAKER [V8]: PnL %+.2f USD <= -$%.2f -> Halting V8 today (V6/V7 unaffected)",
                                self._track_realized_pnl("v8"), float(getattr(self.cfg, "v8_daily_loss_usd", 5.0) or 5.0))
                continue
            if leg.leg_id in self._v8_in_flight or len(v8_book.open_positions) >= 6:
                continue

            last_bar = self._v8_last_bar_ts.get(leg.leg_id, 0)
            if last_bar <= 0 and self.store and hasattr(self.store, "get_kv"):
                raw_lb = self.store.get_kv(f"v8_last_bar:{leg.leg_id}")
                if raw_lb:
                    try:
                        last_bar = int(raw_lb)
                        self._v8_last_bar_ts[leg.leg_id] = last_bar
                    except ValueError:
                        pass
            if int(sig.bar_ts) <= last_bar:
                continue

            if balance is None:
                balance = await self.client.get_balance()
                if self.store and hasattr(self.store, "set_kv"):
                    self.store.set_kv("account_balance", f"{balance:,.2f} USD")
            if balance < float(self.cfg.risk.min_balance):
                log.warning("V8 [%s] skipped: balance $%.2f < min $%.2f", leg.leg_id, balance, self.cfg.risk.min_balance)
                continue
            await self._v8_open_leg(sig, balance)
            v8_halted = self._global_daily_loss_hit("v8")

        for sym, notes in sym_notes.items():
            self._record_scan_status("v8:multiplier", sym, "v8_scan", " | ".join(notes))

    async def _v8_loop(self) -> None:
        """Background hourly scheduler for the isolated V8 Real-Market Multiplier track."""
        log.info("🟩 V8 Real-Market Multiplier track ACTIVE: %d legs | stake=$%.2f | daily_cap=-$%.2f",
                 len(V8_LEGS), float(getattr(self.cfg, "v8_stake_usd", 1.0) or 1.0),
                 float(getattr(self.cfg, "v8_daily_loss_usd", 5.0) or 5.0))
        await asyncio.sleep(8.0)
        while not self._stop.is_set():
            now_ts = time.time()
            hour_slot = int(now_ts // 3600)
            sec_into_hour = now_ts % 3600
            # Run immediately on boot, then ~15s after every closed UTC hour (keeps closed candles fresh)
            if self._v8_last_poll_slot < 0 or (hour_slot != self._v8_last_poll_slot and sec_into_hour >= 15.0):
                self._v8_last_poll_slot = hour_slot
                try:
                    await self._run_v8_cycle(now_ts)
                except Exception:
                    log.exception("V8 cycle error")
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=30.0)
            except asyncio.TimeoutError:
                pass

    async def _shutdown(self) -> None:
        log.info("Shutting down. Open contracts keep their server-side SL/TP: %s",
                 list(self._all_open_positions()))
        for t in self._tasks:
            t.cancel()
        for sub in self._feed_subs:
            try:
                await self.client.unsubscribe(sub)
            except Exception:
                pass
        await self.client.close()


async def _amain(args) -> None:
    cfg = Config.from_env()
    if getattr(args, "mode", None):
        cfg = replace(cfg, trade_mode=TradeMode(args.mode.lower()))
    setup_logging(cfg.log_dir, args.log_level)
    bot = TradingBot(cfg, dry_run=args.dry_run)
    if args.preflight:
        try:
            await bot.preflight()
        finally:
            await bot.client.close()
        return
    await bot.run()


def _acquire_instance_lock(path: Path = Path("data/bot.lock"), force: bool = False):
    """Refuse to start a second bot against the same journal/account using kernel-level file locking."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if force:
        path.unlink(missing_ok=True)
    try:
        import fcntl
        f = open(path, "a+")
        try:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            f.seek(0)
            f.truncate()
            f.write(str(os.getpid()))
            f.flush()
            return f
        except (BlockingIOError, IOError):
            try:
                f.seek(0)
                other = f.read().strip()
            except Exception:
                other = "unknown"
            print(f"FATAL: Another bot instance is already running (PID {other}). "
                  f"Kernel lock held. Refusing to start duplicate.",
                  file=sys.stderr)
            f.close()
            return None
    except Exception as exc:
        print(f"Warning on instance lock ({exc}); falling back to basic check", file=sys.stderr)
        return open(path, "w")
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Deriv autonomous trading bot")
    ap.add_argument("--mode", choices=["multiplier", "rise_fall", "turbos", "hybrid", "arena"], default=None,
                    help="Trading mode: 'multiplier', 'rise_fall', 'turbos', 'hybrid', or 'arena' (all active books)")
    ap.add_argument("--force-lock", action="store_true", help="force overwrite any existing lock file")
    ap.add_argument("--preflight", action="store_true", help="connect, validate, exit")
    ap.add_argument("--dry-run", action="store_true", help="evaluate everything, send no orders")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()

    # Preflight is read-only; it may run alongside a live instance.
    lock = None if args.preflight else _acquire_instance_lock(force=args.force_lock)
    if lock is None and not args.preflight:
        raise SystemExit(1)
    try:
        asyncio.run(_amain(args))
    finally:
        if lock is not None:
            try:
                Path("data/bot.lock").unlink(missing_ok=True)
            except OSError:
                pass
            lock.close()


if __name__ == "__main__":
    main()

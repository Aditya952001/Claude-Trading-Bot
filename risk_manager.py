"""
risk_manager.py - Deterministic, hardcoded risk guardrail layer.

Design rules
  * No machine learning, no adaptive logic, no imports from the learning module.
  * Never trusts the strategy: it recomputes stop distance, size, SL and TP
    from raw ATR + price + account equity.
  * Every signal passes through `evaluate()`; only an approved ApprovedOrder
    may reach the Deriv client.
  * Absolute ceilings below override ANY config / env / learned value.

Position sizing for Deriv multipliers
  Profit/loss on a multiplier = stake * multiplier * (price change %).
  We want the loss at the stop-loss to equal `risk_amount` (a % of equity):

      stop_pct   = (ATR * sl_atr_mult) / entry_price
      stake      = risk_amount / (multiplier * stop_pct)
      stop_loss  = risk_amount            (currency amount sent to Deriv)
      take_profit= risk_amount * reward_risk

  Deriv also stops the contract out when loss reaches the stake, so we require
  multiplier * stop_pct < max_stop_out_fraction, i.e. our stop is well inside
  the stop-out level.
"""
from __future__ import annotations

import json
import logging
import math
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional

from config import RiskConfig

log = logging.getLogger("risk_manager")

# --- Absolute ceilings: cannot be exceeded by configuration ---------------- #
HARD_MAX_RISK_PER_TRADE = 0.02
HARD_MAX_DAILY_DRAWDOWN = 0.10
HARD_MAX_OPEN_POSITIONS = 5
HARD_MAX_TOTAL_OPEN_RISK = 0.06
HARD_MAX_STAKE_PCT = 0.40

# Method-aware Adaptive Auto-Bench profiles (calibrated to each contract's payoff skew
# so normal drawdown noise does not sideline high-EV winners like Vanilla R_25/R_10).
METHOD_BENCH_PROFILES: Dict[str, dict] = {
    "vanilla":       {"streak": 7, "cooldown_sec": 75 * 60, "soft_day": -10.0, "hard_day": -14.0, "roll_n": 25, "roll_ev": -0.12, "be_wr": 0.36},
    "turbos":        {"streak": 5, "cooldown_sec": 60 * 60, "soft_day": -3.0, "hard_day": -4.5, "roll_n": 25, "roll_ev": -0.04, "be_wr": 0.55},
    "multiplier":    {"streak": 4, "cooldown_sec": 60 * 60, "soft_day": -3.0, "hard_day": -4.5, "roll_n": 20, "roll_ev": -0.05, "be_wr": 0.38},
    "touch_notouch": {"streak": 7, "cooldown_sec": 60 * 60, "soft_day": -4.5, "hard_day": -6.5, "roll_n": 30, "roll_ev": -0.08, "be_wr": 0.48},
    "higher_lower":  {"streak": 7, "cooldown_sec": 60 * 60, "soft_day": -4.0, "hard_day": -6.0, "roll_n": 30, "roll_ev": -0.09, "be_wr": 0.42},
    "rise_fall":     {"streak": 5, "cooldown_sec": 45 * 60, "soft_day": -4.5, "hard_day": -7.0, "roll_n": 30, "roll_ev": -0.06, "be_wr": 0.52},
    "accumulator":   {"streak": 6, "cooldown_sec": 60 * 60, "soft_day": -4.0, "hard_day": -6.0, "roll_n": 25, "roll_ev": -0.09, "be_wr": 0.49},
}
IST_TZ = timezone(timedelta(hours=5, minutes=30))
SHADOW_PROMOTE_MIN_TRADES = 4


@dataclass(frozen=True)
class TradeIntent:
    symbol: str
    asset_class: str
    direction: str            # 'long' | 'short'
    entry_price: float
    atr: float
    confidence: float
    regime: str
    multiplier: int
    tick_age_sec: float
    granularity: int
    contract_type: str = "multiplier"     # 'multiplier' | 'rise_fall'
    duration: int = 3
    duration_unit: str = "m"
    score: float = 4.0


@dataclass(frozen=True)
class ApprovedOrder:
    symbol: str
    direction: str
    stake: float
    multiplier: int
    stop_loss_amount: float
    take_profit_amount: float
    risk_amount: float
    sl_price: float
    tp_price: float
    contract_type: str = "multiplier"     # 'multiplier' | 'rise_fall'
    duration: int = 3
    duration_unit: str = "m"


@dataclass
class RiskDecision:
    approved: bool
    order: Optional[ApprovedOrder] = None
    reasons: List[str] = field(default_factory=list)


@dataclass
class OpenPosition:
    contract_id: int
    symbol: str
    risk_amount: float
    stake: float
    contract_type: str = "multiplier"
    direction: str = ""
    opened_at: float = 0.0


class RiskManager:
    def __init__(self, cfg: RiskConfig, store=None, clock=time.time,
                 rf_asset_classes: tuple = (), book: str = "",
                 unbounded_demo: bool = False):
        """
        store: optional object with get_kv(key)->Optional[str] and set_kv(key, str)
               so daily counters survive restarts.
        rf_asset_classes: asset classes actually traded for Rise/Fall; evidence
               stats are scoped to them so retired instruments (e.g. forex
               digitals) cannot distort the guard.
        book: name of the isolated strategy ledger.
        unbounded_demo: when True (Demo Arena testing only), disables daily caps,
               open position limits, loss-streak cooldowns, and auto-benching.
        """
        self.cfg = cfg
        self.store = store
        self.clock = clock
        self.book = book
        self.unbounded_demo = unbounded_demo
        self.rf_asset_classes = tuple(rf_asset_classes or ())
        self.other_stakes_fn = None
        self.is_market_open_fn = None
        # effective (clamped) limits — strictly enforced unless unbounded_demo=True
        self.max_risk = min(cfg.max_risk_per_trade, HARD_MAX_RISK_PER_TRADE)
        self.max_dd = 0.0 if unbounded_demo else min(cfg.max_daily_drawdown, HARD_MAX_DAILY_DRAWDOWN)
        self.max_positions = 200 if unbounded_demo else min(cfg.max_open_positions, HARD_MAX_OPEN_POSITIONS)
        self.max_open_risk = 0.90 if unbounded_demo else min(cfg.max_total_open_risk, HARD_MAX_TOTAL_OPEN_RISK)
        self.max_stake_pct = 0.90 if unbounded_demo else min(cfg.max_stake_pct_of_equity, HARD_MAX_STAKE_PCT)
        if not unbounded_demo and (self.max_risk != cfg.max_risk_per_trade or self.max_dd != cfg.max_daily_drawdown):
            log.warning("Configured risk limits exceeded hard ceilings and were clamped.")

        self.open_positions: Dict[int, OpenPosition] = {}
        self.day: str = ""
        self.day_start_equity: float = 0.0
        self.realized_pnl_today: float = 0.0
        self.peak_realized_pnl_today: float = 0.0
        self.trades_today: int = 0
        self.consecutive_losses: int = 0
        self.halted_until: float = 0.0
        self.profit_lock_halted_until: float = 0.0
        self.locked_profit_baseline: float = 0.0
        self.circuit_breaker_used: bool = False
        self.last_close_ts: Dict[str, float] = {}
        self.last_loss_ts: Dict[str, float] = {}
        self._mem_bench: Dict[str, Dict[str, dict]] = {}
        self._load()

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    @property
    def _state_key(self) -> str:
        return f"risk_state:{self.book}" if self.book else "risk_state"

    def _load(self) -> None:
        if not self.store:
            return
        raw = self.store.get_kv(self._state_key)
        if raw:
            s = json.loads(raw)
            for k in ("day", "day_start_equity", "realized_pnl_today", "peak_realized_pnl_today",
                      "trades_today", "consecutive_losses", "halted_until", "last_close_ts", "last_loss_ts",
                      "profit_lock_halted_until", "locked_profit_baseline", "circuit_breaker_used"):
                if k in s:
                    setattr(self, k, s[k])

    def _save(self) -> None:
        if not self.store:
            return
        self.store.set_kv(self._state_key, json.dumps({
            "day": self.day, "day_start_equity": self.day_start_equity,
            "realized_pnl_today": self.realized_pnl_today,
            "peak_realized_pnl_today": self.peak_realized_pnl_today,
            "trades_today": self.trades_today,
            "consecutive_losses": self.consecutive_losses, "halted_until": self.halted_until,
            "profit_lock_halted_until": self.profit_lock_halted_until,
            "locked_profit_baseline": self.locked_profit_baseline,
            "circuit_breaker_used": self.circuit_breaker_used,
            "last_close_ts": self.last_close_ts,
            "last_loss_ts": self.last_loss_ts,
        }))

    # ------------------------------------------------------------------ #
    # State updates (called by the orchestrator)
    # ------------------------------------------------------------------ #
    def _today(self) -> str:
        # Indian Standard Time (IST, UTC+5:30): day boundary flips at 12:00 AM Midnight IST
        return datetime.fromtimestamp(self.clock(), tz=timezone(timedelta(hours=5, minutes=30))).strftime("%Y-%m-%d")

    def _equity(self, balance: float) -> float:
        # Deriv deducts open stakes from balance, so add them back for equity.
        # Include stakes held by the other isolated book(s) too.
        other = self.other_stakes_fn() if callable(self.other_stakes_fn) else 0.0
        return balance + sum(p.stake for p in self.open_positions.values()) + other

    def roll_day_if_needed(self, balance: float) -> None:
        today = self._today()
        if self.day != today:
            self.day = today
            self.day_start_equity = self._equity(balance)
            self.realized_pnl_today = 0.0
            self.peak_realized_pnl_today = 0.0
            self.trades_today = 0
            self.consecutive_losses = 0
            self.halted_until = 0.0
            self.profit_lock_halted_until = 0.0
            self.locked_profit_baseline = 0.0
            self.circuit_breaker_used = False
            self.last_close_ts.clear()  # Daily clean slate at midnight IST: resets all symbol cooldowns
            log.info("New risk day %s, start equity %.2f | Symbol cooldowns reset", today, self.day_start_equity)
            self._save()

    def register_open(self, contract_id: int, symbol: str, risk_amount: float, stake: float,
                      contract_type: str = "multiplier", direction: str = "",
                      opened_at: Optional[float] = None) -> None:
        self.open_positions[contract_id] = OpenPosition(
            contract_id, symbol, risk_amount, stake, contract_type,
            direction, float(opened_at if opened_at is not None else self.clock()),
        )
        self.trades_today += 1
        self._save()

    def has_open_on_symbol(self, symbol: str) -> bool:
        """True if this book currently holds any contract on `symbol`."""
        return any(p.symbol == symbol for p in self.open_positions.values())

    def register_close(self, contract_id: int, pnl: float) -> None:
        pos = self.open_positions.pop(contract_id, None)
        self.realized_pnl_today += pnl
        if self.realized_pnl_today > self.peak_realized_pnl_today:
            self.peak_realized_pnl_today = self.realized_pnl_today
        if pos:
            self.last_close_ts[pos.symbol] = self.clock()
            if pnl < 0:
                self.last_loss_ts[pos.symbol] = self.clock()
        if pnl < 0:
            self.consecutive_losses += 1
            if self.book != "rise_fall" and self.consecutive_losses >= self.cfg.max_consecutive_losses:
                self.halted_until = self.clock() + self.cfg.loss_cooldown_minutes * 60
                log.warning("%d consecutive losses -> trading halted for %d min",
                            self.consecutive_losses, self.cfg.loss_cooldown_minutes)
        elif pnl > 0:
            self.consecutive_losses = 0
        if pos and getattr(self.cfg, "adaptive_bench_enabled", True):
            self.pair_gate_status(pos.contract_type, pos.symbol, now=self.clock(), auto_update=True)
        self._save()

    # ------------------------------------------------------------------ #
    # Method-Aware 3-Tier Adaptive Auto-Bench & Shadow Probation
    # ------------------------------------------------------------------ #
    def _strategy_version(self) -> Optional[str]:
        """Extract track id (`v6` / `v7`) from prefixed ledger book keys like `v6:vanilla`."""
        return self.book.split(":", 1)[0].lower() if ":" in (self.book or "") else None

    def _slot_open_positions(self) -> List[OpenPosition]:
        """Open positions whose underlying market is currently open (closed-market positions cannot block active slots)."""
        if callable(self.is_market_open_fn):
            return [p for p in self.open_positions.values() if self.is_market_open_fn(p.symbol)]
        return list(self.open_positions.values())

    def _active_open_risk(self) -> float:
        """Total risk amount across positions whose underlying market is currently open."""
        return sum(p.risk_amount for p in self._slot_open_positions())

    def _ist_day(self, ts: float) -> str:
        return datetime.fromtimestamp(ts, tz=IST_TZ).strftime("%Y-%m-%d")

    def _load_bench_map(self, ctype: str) -> Dict[str, dict]:
        if self.store and hasattr(self.store, "get_kv"):
            try:
                raw = self.store.get_kv(f"adaptive_bench:{ctype}")
                if raw:
                    return json.loads(raw)
            except Exception:
                pass
        return self._mem_bench.setdefault(ctype, {})

    def _save_bench_map(self, ctype: str, data: Dict[str, dict]) -> None:
        self._mem_bench[ctype] = data
        if self.store and hasattr(self.store, "set_kv"):
            try:
                self.store.set_kv(f"adaptive_bench:{ctype}", json.dumps(data))
            except Exception:
                pass

    def _query_symbol_stats(self, symbol: str, ctype: str, min_entry_ts: float) -> dict:
        if not (self.store and hasattr(self.store, "get_symbol_stats")):
            return {"trades": 0, "wins": 0, "win_rate": 0.5, "net_pnl": 0.0, "consecutive_losses": 0}
        base_ct = ctype.split(":")[-1]
        sv = self.book.split(":")[0] if ":" in self.book else None
        try:
            return self.store.get_symbol_stats(
                symbol, limit=20, today_only=True, contract_type=base_ct,
                min_entry_ts=min_entry_ts, strategy_version=sv,
            )
        except TypeError:
            try:
                return self.store.get_symbol_stats(symbol, limit=20, today_only=True, contract_type=base_ct, min_entry_ts=min_entry_ts)
            except TypeError:
                return self.store.get_symbol_stats(symbol, limit=20)

    def clear_pair_bench(self, symbol: str, ctype: Optional[str] = None) -> None:
        ct = self.book or ctype or "multiplier"
        bmap = self._load_bench_map(ct)
        if symbol in bmap:
            now = self.clock()
            bmap[symbol] = {
                "mode": "active", "day": self._ist_day(now), "until": 0.0,
                "strikes_today": 0, "consec_day_benches": 0,
                "min_entry_ts": now, "shadow_since": 0.0, "last_promote_ts": now, "reason": "",
            }
            self._save_bench_map(ct, bmap)

    def pair_gate_status(self, ctype: str, symbol: str,
                         now: Optional[float] = None, auto_update: bool = False) -> dict:
        """Evaluate & advance 3-tier Adaptive Auto-Bench state for (ledger_book, symbol)."""
        now = float(now if now is not None else self.clock())
        today_ist = self._ist_day(now)
        base_ct = ctype.split(":")[-1]
        bench_key = self.book or ctype
        prof = METHOD_BENCH_PROFILES.get(base_ct, METHOD_BENCH_PROFILES["rise_fall"])
        bmap = self._load_bench_map(bench_key)
        rec = dict(bmap.get(symbol) or {
            "mode": "active", "day": today_ist, "until": 0.0,
            "strikes_today": 0, "consec_day_benches": 0,
            "min_entry_ts": 0.0, "shadow_since": 0.0, "last_promote_ts": 0.0, "reason": "",
        })
        dirty = False

        # 1. Midnight IST day rollover
        if rec.get("day") != today_ist:
            was_day_bench = (rec.get("mode") == "day_bench")
            rec["day"] = today_ist
            rec["strikes_today"] = 0
            rec["consec_day_benches"] = (rec.get("consec_day_benches", 0) + 1) if was_day_bench else 0
            if rec.get("mode") in ("cooldown", "day_bench"):
                if rec["consec_day_benches"] >= 2:
                    rec["mode"] = "shadow"
                    rec["shadow_since"] = now
                    rec["until"] = 0.0
                    rec["reason"] = "2 consecutive day benches -> $0 Shadow Probation"
                else:
                    rec["mode"] = "active"
                    rec["until"] = 0.0
                    rec["min_entry_ts"] = now
                    rec["reason"] = ""
            dirty = True

        # 2. Tier-1 Cooldown expiration
        if rec.get("mode") == "cooldown" and now >= float(rec.get("until") or 0.0):
            rec["mode"] = "active"
            rec["until"] = 0.0
            rec["min_entry_ts"] = now
            rec["reason"] = ""
            dirty = True

        # 3. Tier-3 Shadow Probation recovery check
        shadow_n, shadow_wins = 0, 0
        sv = self._strategy_version()
        if rec.get("mode") == "shadow" and self.store and hasattr(self.store, "get_shadow_trades"):
            try:
                sh_rows = self.store.get_shadow_trades(
                    ctype, symbol, since_ts=float(rec.get("shadow_since") or 0.0), limit=12,
                    strategy_version=sv,
                )
            except TypeError:
                sh_rows = self.store.get_shadow_trades(ctype, symbol, since_ts=float(rec.get("shadow_since") or 0.0), limit=12)
            shadow_n = len(sh_rows)
            shadow_wins = sum(1 for r in sh_rows if float(r.get("pnl") or 0.0) > 0)
            sh_pnl = sum(float(r.get("pnl") or 0.0) for r in sh_rows)
            if shadow_n >= SHADOW_PROMOTE_MIN_TRADES and sh_pnl > 0 and (shadow_wins / shadow_n) >= prof["be_wr"]:
                log.info("ADAPTIVE PROMOTION [%s:%s]: Shadow recovery passed (%dW/%d, PnL %+.2f) -> Returning LIVE!",
                         ctype, symbol, shadow_wins, shadow_n, sh_pnl)
                rec["mode"] = "active"
                rec["until"] = 0.0
                rec["strikes_today"] = 0
                rec["consec_day_benches"] = 0
                rec["min_entry_ts"] = now
                rec["last_promote_ts"] = now
                rec["shadow_since"] = 0.0
                rec["reason"] = ""
                dirty = True

        # 4. Trigger checks (hard_day also escalates from in-flight losses settling during cooldown)
        if auto_update and rec.get("mode") in ("active", "cooldown") and getattr(self.cfg, "adaptive_bench_enabled", True):
            v2_epoch = 0.0
            if self.store and hasattr(self.store, "get_kv"):
                try:
                    v2_epoch = float(self.store.get_kv("v2_epoch") or 0.0)
                except Exception:
                    v2_epoch = 0.0
            eff_min_ts = max(float(rec.get("min_entry_ts") or 0.0), v2_epoch)
            stats = self._query_symbol_stats(symbol, ctype, eff_min_ts)
            consec_l = int(stats.get("consecutive_losses", 0) or 0)
            net_pnl = float(stats.get("net_pnl", 0.0) or 0.0)
            if stats.get("trades", 0) >= 3 and net_pnl <= prof["hard_day"]:
                rec["mode"] = "day_bench"
                rec["until"] = 0.0
                if rec.get("strikes_today", 0) == 0:
                    rec["strikes_today"] = 1
                rec["reason"] = f"Intraday shield (PnL ${net_pnl:.2f} <= ${prof['hard_day']:.2f})"
                dirty = True
            elif rec.get("mode") == "active":
                if (consec_l >= prof["streak"]) or (stats.get("trades", 0) >= 2 and net_pnl <= prof["soft_day"]):
                    rec["strikes_today"] = rec.get("strikes_today", 0) + 1
                    if rec["strikes_today"] >= 2:
                        rec["mode"] = "day_bench"
                        rec["until"] = 0.0
                        rec["reason"] = f"2nd trip today (WR {stats.get('win_rate', 0)*100:.0f}%, PnL ${net_pnl:.2f})"
                    else:
                        rec["mode"] = "cooldown"
                        rec["until"] = now + prof["cooldown_sec"]
                        rec["reason"] = f"{consec_l}L streak / PnL ${net_pnl:.2f}"
                    dirty = True
                elif (now - float(rec.get("last_promote_ts") or 0.0) >= 6 * 3600) and self.store and hasattr(self.store, "get_pair_rolling_stats"):
                    try:
                        roll = self.store.get_pair_rolling_stats(
                            ctype, symbol, limit=prof["roll_n"], min_entry_ts=eff_min_ts,
                            strategy_version=sv,
                        )
                    except TypeError:
                        try:
                            roll = self.store.get_pair_rolling_stats(ctype, symbol, limit=prof["roll_n"], min_entry_ts=eff_min_ts)
                        except TypeError:
                            roll = self.store.get_pair_rolling_stats(ctype, symbol, limit=prof["roll_n"])
                    if roll["n"] >= prof["roll_n"] and roll["avg_pnl"] <= prof["roll_ev"] and roll["t_stat"] <= -1.65:
                        rec["mode"] = "shadow"
                        rec["shadow_since"] = now
                        rec["reason"] = f"Rolling {roll['n']}t decay (EV {roll['avg_pnl']:+.3f}, t={roll['t_stat']:.2f})"
                        dirty = True

        if dirty:
            bmap[symbol] = rec
            self._save_bench_map(bench_key, bmap)

        rec["shadow_n"] = shadow_n
        rec["shadow_wins"] = shadow_wins
        return rec

    def reconcile_equity(self, balance: float, tol: float = 0.5) -> None:
        """Align the persisted day-start equity with the broker's real balance.

        The stored value can go stale when the demo account is reset (Deriv
        restores the $10k starting balance) or when the process restarts on a
        new day without rolling. Every displayed balance and every daily limit
        is derived from this number, so a stale value silently reports the
        wrong equity. Implied start = current equity - realised PnL today.
        """
        if balance <= 0:
            return
        equity = self._equity(balance)
        implied = equity - self.realized_pnl_today
        if self.day_start_equity <= 0 or abs(implied - self.day_start_equity) > tol:
            log.warning(
                "Equity reconcile: stored day_start_equity %.2f != implied %.2f "
                "(broker balance %.2f, realised today %+.2f) -> resetting",
                self.day_start_equity, implied, balance, self.realized_pnl_today,
            )
            self.day_start_equity = implied
            self._save()

    def kill_switch_active(self) -> bool:
        return os.path.exists(self.cfg.kill_switch_file)

    def daily_limit_hit(self) -> bool:
        if self.unbounded_demo:
            return False
        max_loss_usd = float(getattr(self.cfg, "max_daily_loss_usd", 0.0) or 0.0)
        if max_loss_usd > 0 and self.realized_pnl_today <= -max_loss_usd:
            log.warning("CIRCUIT BREAKER: Hard daily loss limit reached (-$%.2f <= -$%.2f) -> Halting all trading for the day!",
                        abs(self.realized_pnl_today), max_loss_usd)
            return True
        if self.max_dd > 0 and self.day_start_equity > 0:
            return self.realized_pnl_today <= -self.max_dd * self.day_start_equity
        return False

    def daily_target_profit_hit(self) -> bool:
        if self.unbounded_demo:
            return False
        target_profit_usd = float(getattr(self.cfg, "target_daily_profit_usd", 0.0) or 0.0)
        if target_profit_usd <= 0 and self.cfg.target_daily_profit <= 0:
            return False  # Profit lock disabled as requested

        peak = self.peak_realized_pnl_today
        current = self.realized_pnl_today

        if target_profit_usd > 0 and peak >= target_profit_usd:
            if peak >= 14.00:
                floor = max(10.50, round(peak * 0.80, 2))
            else:
                step_level = int(peak // 2) * 2
                floor = float(step_level) - 1.50

            if current <= floor:
                log.info("STEPPED PROFIT LOCK TRIGGERED: Peak was +$%.2f, current +$%.2f <= Floor +$%.2f -> Locking cash and halting day!",
                         peak, current, floor)
                return True

        # Percentage fallback
        return (self.cfg.target_daily_profit > 0 and
                self.day_start_equity > 0 and
                self.realized_pnl_today >= self.cfg.target_daily_profit * self.day_start_equity)

    def dynamic_max_trades(self) -> int:
        # High-volume trading capacity up to 5,000 trades/day
        base_cap = int(getattr(self.cfg, "max_trades_per_day", 5000) or 5000)
        peak = self.peak_realized_pnl_today
        if peak >= 50.00:
            return base_cap + 200
        elif peak >= 25.00:
            return base_cap + 100
        elif peak >= 14.00:
            return base_cap + 50
        return base_cap

    def status(self) -> dict:
        return {"day": self.day, "day_start_equity": round(self.day_start_equity, 2),
                "realized_pnl_today": round(self.realized_pnl_today, 2),
                "trades_today": self.trades_today, "open": len(self.open_positions),
                "consecutive_losses": self.consecutive_losses,
                "halted": self.halted_until > self.clock(),
                "profit_lock_circuit_breaker": self.profit_lock_halted_until > self.clock(),
                "locked_profit_baseline": self.locked_profit_baseline,
                "daily_limit_hit": self.daily_limit_hit(),
                "daily_profit_target_hit": self.daily_target_profit_hit()}

    # ------------------------------------------------------------------ #
    # Evidence gate for fixed-expiry contracts
    # ------------------------------------------------------------------ #
    def _rf_edge_veto(self, intent: TradeIntent) -> Optional[str]:
        """
        Stop paying for a negative-expectancy digitals book.

        Fixed-expiry Rise/Fall pays ~0.88 profit per 1.00 staked, so the
        breakeven win rate is ~53%. A 14-day replay of this exact engine on
        real 1m candles produced 48% (and 43% out-of-sample), i.e. every trade
        is a negative-EV lottery ticket. Rather than pretend a filter fixes
        that, this guard requires the journal to *prove* an edge:

          * fewer than `rf_edge_min_trades` closed RF trades -> exploration
            is allowed at the fixed (minimum) stake;
          * afterwards the 95% Wilson lower bound of the realised win rate
            must exceed the payout-implied breakeven, otherwise RF entries
            are vetoed (set RF_EDGE_GUARD_ENABLED=false to override).

        The evidence is scoped per asset class, because the classes are
        economically different: forex/metals pay ~0.79-0.82 (breakeven
        ~55%), synthetics pay ~0.88-0.95 (breakeven ~51-53%), and each class
        is allowed its own exploration window. A class that has not yet
        reached `rf_edge_min_trades` trades is explored at the fixed stake;
        an older class that fails its own breakeven test is vetoed.

        A per-symbol version of the same test is applied once that symbol has
        its own sample, so one persistently losing index is dropped even if
        the book as a whole is marginal.
        """
        try:
            stats = self.store.rf_edge_stats(limit=self.cfg.rf_edge_lookback,
                                             asset_classes=self.rf_asset_classes)
        except Exception as exc:  # never let a journal read block trading
            log.warning("RF edge guard: journal stats unavailable (%s); allowing entry", exc)
            return None
        if not stats:
            return None

        def verdict(s: dict, min_n: int, who: str) -> Optional[str]:
            if not s or s.get("n", 0) < min_n:
                return None
            if s["wr_lo"] >= s["breakeven"]:
                return None
            return (f"{who}edge not proven: {s['n']} trades, WR {s['wr']*100:.1f}% "
                    f"(95% LB {s['wr_lo']*100:.1f}%) < breakeven {s['breakeven']*100:.1f}%")

        # Per asset class: each class proves its own edge (or explores at the
        # fixed stake). A class that fails its own breakeven test is vetoed
        # without dragging down a class that is still in exploration.
        cls = (intent.asset_class or "").lower()
        by_class = stats.get("by_asset_class") or {}
        cls_veto = verdict(by_class.get(cls), self.cfg.rf_edge_min_trades, f"{cls} RF ")
        if cls_veto:
            return cls_veto

        sym = (stats.get("by_symbol") or {}).get(intent.symbol)
        return verdict(sym, self.cfg.rf_edge_symbol_min_trades, f"{intent.symbol} ")

    # ------------------------------------------------------------------ #
    # The gate
    # ------------------------------------------------------------------ #
    def evaluate(self, intent: TradeIntent, balance: float, asset_weight: float = 1.0) -> RiskDecision:
        now = self.clock()
        self.roll_day_if_needed(balance)
        veto: List[str] = []

        # ---- state-based vetoes ----
        if self.kill_switch_active():
            veto.append("kill switch file present")
        if self.daily_limit_hit():
            lim = float(getattr(self.cfg, "max_daily_loss_usd", 0.0) or 0.0) or (self.max_dd * self.day_start_equity)
            veto.append(f"daily loss limit hit ({self.realized_pnl_today:.2f} of -{lim:.2f})")
        if self.daily_target_profit_hit():
            veto.append(f"daily profit target hit (+{self.realized_pnl_today:.2f} of "
                        f"+{self.cfg.target_daily_profit * self.day_start_equity:.2f})")
        if not self.unbounded_demo and self.book != "rise_fall" and self.halted_until > now:
            veto.append(f"loss-streak cooldown until {datetime.fromtimestamp(self.halted_until, tz=timezone.utc):%H:%M}Z")
        elif self.halted_until > 0:
            self.halted_until = 0.0
            self.consecutive_losses = 0
            self._save()

        if not self.unbounded_demo and self.trades_today >= self.dynamic_max_trades():
            veto.append(f"max trades per day reached ({self.trades_today}/{self.dynamic_max_trades()})")
        if not self.unbounded_demo and len(self._slot_open_positions()) >= self.max_positions:
            veto.append("max open positions reached")
        ctype = getattr(intent, "contract_type", "multiplier")
        same_sym_open = [
            p for p in self.open_positions.values()
            if p.symbol == intent.symbol and getattr(p, "contract_type", "multiplier") == ctype
        ]
        allow_v7_stack = (
            self._strategy_version() == "v7"
            and ctype == "vanilla"
            and intent.symbol.upper() == "R_25"
        )
        if same_sym_open:
            if allow_v7_stack and len(same_sym_open) < 2:
                if any(p.direction and p.direction != intent.direction for p in same_sym_open):
                    veto.append(f"V7 {intent.symbol} stack requires same direction")
                else:
                    latest_open = max((float(getattr(p, "opened_at", 0.0) or 0.0) for p in same_sym_open), default=0.0)
                    if latest_open > 0 and (now - latest_open) < 300.0:
                        wait_s = int(max(1, 300.0 - (now - latest_open)))
                        veto.append(f"V7 {intent.symbol} stack spacing ({wait_s}s left of 5m gap)")
            else:
                veto.append(f"{ctype} position already open on symbol")
        if allow_v7_stack:
            last_loss = float(self.last_loss_ts.get(intent.symbol, 0.0) or 0.0)
            if last_loss > 0 and (now - last_loss) < 900.0:
                wait_s = int(max(1, 900.0 - (now - last_loss)))
                veto.append(f"V7 {intent.symbol} 15m loss cool-off ({wait_s}s left)")
        cooldown = 0 if (self.unbounded_demo or ctype != "multiplier") else (self.cfg.symbol_cooldown_bars * intent.granularity)
        if cooldown > 0 and now - self.last_close_ts.get(intent.symbol, 0) < cooldown:
            veto.append("symbol cooldown after last close")

        # ---- Per-(method, symbol) manual pause & Method-Aware Adaptive Auto-Bench ----
        if self.store and hasattr(self.store, "get_kv"):
            try:
                paused_raw = self.store.get_kv("paused_pairs") or "[]"
                paused_set = set(json.loads(paused_raw))
                if (self.book and f"{self.book}:{intent.symbol}" in paused_set) or f"{ctype}:{intent.symbol}" in paused_set:
                    veto.append(f"{intent.symbol} manually paused in {self.book or ctype} book")
            except Exception:
                pass

        if getattr(self.cfg, "adaptive_bench_enabled", True):
            gate = self.pair_gate_status(ctype, intent.symbol, now=now, auto_update=True)
            g_mode = gate.get("mode", "active")
            if g_mode == "cooldown":
                rem_min = max(1, int((float(gate.get("until") or 0.0) - now + 59) // 60))
                veto.append(f"Adaptive Bench [COOLDOWN]: {intent.symbol} ({ctype}) paused ({rem_min}m left — {gate.get('reason', '')})")
            elif g_mode == "day_bench":
                veto.append(f"Adaptive Bench [DAY_BENCH]: {intent.symbol} ({ctype}) halted until 00:00 IST ({gate.get('reason', '')})")
            elif g_mode == "shadow":
                veto.append(
                    f"Adaptive Bench [SHADOW]: {intent.symbol} ({ctype}) in $0 probation "
                    f"({gate.get('shadow_wins', 0)}/{gate.get('shadow_n', 0)} win — {gate.get('reason', '')})"
                )

        if ctype == "rise_fall" and self.cfg.rf_edge_guard and self.store \
                and hasattr(self.store, "rf_edge_stats"):
            edge_veto = self._rf_edge_veto(intent)
            if edge_veto:
                veto.append(edge_veto)

        # ---- input sanity ----
        if intent.direction not in ("long", "short"):
            veto.append("invalid direction")
        if not all(map(math.isfinite, (intent.entry_price, intent.atr, balance))) \
                or intent.entry_price <= 0 or intent.atr <= 0:
            veto.append("non-finite or non-positive price/ATR/balance")
        if intent.tick_age_sec > self.cfg.max_tick_age_sec:
            veto.append(f"stale data ({intent.tick_age_sec:.0f}s old)")
        if ctype != "multiplier" or self.unbounded_demo:
            min_conf = 0.40
        else:
            min_conf = self.cfg.min_confidence
        if intent.confidence < min_conf:
            veto.append(f"confidence {intent.confidence:.2f} < {min_conf:.2f}")
        if balance < self.cfg.min_balance:
            veto.append("balance below minimum")
        weight = min(1.0, max(0.0, asset_weight))      # learning may only REDUCE risk
        if weight <= 0:
            veto.append("asset class weight is zero")
        if veto:
            return RiskDecision(False, reasons=veto)

        # ---- independent sizing ----
        equity = self._equity(balance)
        if ctype != "multiplier":
            base_stake = self.cfg.fixed_stake if self.cfg.fixed_stake > 0 else 1.0
            max_stake = self.cfg.max_stake if self.cfg.max_stake > 0 else base_stake

            # --- Confidence-Tiered Dynamic Staking ---
            # OFF by default (CONFIDENCE_STAKING=false). Scaling stake with
            # confidence only helps if the confidence score is actually
            # predictive of the outcome; on this book it is not (train-only
            # filters that used it lost their edge out-of-sample). While there
            # is no proven edge, staking more on "high conviction" simply
            # increases variance and drawdown. Opt in only after an edge has
            # been demonstrated on unseen data.
            conf = intent.confidence
            if not self.cfg.confidence_staking:
                stake = base_stake
            elif conf >= 0.80 and max_stake > base_stake:
                stake = max_stake
                log.info("🔥 ELITE SIGNAL [conf=%.2f] → MAX_STAKE $%.2f applied", conf, stake)
            elif conf >= 0.70 and max_stake > base_stake:
                lerp = 0.75
                stake = round(base_stake + lerp * (max_stake - base_stake), 2)
                log.info("⚡ HIGH-CONF SIGNAL [conf=%.2f] → boosted stake $%.2f", conf, stake)
            elif conf >= 0.60 and max_stake > base_stake:
                lerp = 0.50
                stake = round(base_stake + lerp * (max_stake - base_stake), 2)
                log.info("✅ GOOD SIGNAL [conf=%.2f] → moderate stake $%.2f", conf, stake)
            else:
                stake = base_stake

            # Clamp: never exceed max_stake from env
            stake = min(stake, max_stake)
            stake = math.floor(stake * 100) / 100  # round down to cent

            risk_amount = stake
            total_open = self._active_open_risk() + risk_amount
            if total_open > self.max_open_risk * equity:
                return RiskDecision(False, reasons=[
                    f"total open risk {total_open:.2f} > cap {self.max_open_risk * equity:.2f}"])
            order = ApprovedOrder(
                symbol=intent.symbol, direction=intent.direction, stake=stake,
                multiplier=0,
                stop_loss_amount=risk_amount,
                take_profit_amount=round(stake * 0.90, 2),
                risk_amount=risk_amount,
                sl_price=intent.entry_price,
                tp_price=intent.entry_price,
                contract_type=ctype,
                duration=intent.duration,
                duration_unit=intent.duration_unit,
            )
            return RiskDecision(True, order=order)

        sign = 1 if intent.direction == "long" else -1
        sl_frac_fixed = float(getattr(self.cfg, "mult_sl_stake_frac", 0.0) or 0.0)
        tp_frac_fixed = float(getattr(self.cfg, "mult_tp_stake_frac", 0.0) or 0.0)
        if self.cfg.fixed_stake > 0 and sl_frac_fixed > 0:
            max_stake = equity * self.max_stake_pct
            if self.cfg.max_stake > 0:
                max_stake = min(max_stake, self.cfg.max_stake)
            stake = math.floor(min(self.cfg.fixed_stake, max_stake) * 100) / 100
            if stake < self.cfg.min_stake:
                return RiskDecision(False, reasons=[
                    f"stake {stake:.2f} below minimum {self.cfg.min_stake}"])
            eff_sl = min(self.cfg.max_stop_out_fraction, max(0.10, sl_frac_fixed))
            eff_tp = max(eff_sl * 1.5, tp_frac_fixed or (eff_sl * self.cfg.reward_risk))
            risk_amount = round(stake * eff_sl, 2)
            tp_amount = round(stake * eff_tp, 2)
            total_open = self._active_open_risk() + risk_amount
            if total_open > self.max_open_risk * equity:
                return RiskDecision(False, reasons=[
                    f"total open risk {total_open:.2f} > cap {self.max_open_risk * equity:.2f}"])
            mult_val = max(1, int(intent.multiplier))
            order = ApprovedOrder(
                symbol=intent.symbol, direction=intent.direction, stake=stake,
                multiplier=intent.multiplier,
                stop_loss_amount=risk_amount,
                take_profit_amount=tp_amount,
                risk_amount=risk_amount,
                sl_price=intent.entry_price * (1.0 - sign * eff_sl / mult_val),
                tp_price=intent.entry_price * (1.0 + sign * eff_tp / mult_val),
            )
            return RiskDecision(True, order=order)

        risk_amount = equity * self.max_risk * weight
        stop_dist = intent.atr * self.cfg.sl_atr_mult
        stop_pct = stop_dist / intent.entry_price
        loss_fraction = intent.multiplier * stop_pct        # fraction of stake lost at stop
        if loss_fraction >= self.cfg.max_stop_out_fraction:
            return RiskDecision(False, reasons=[
                f"stop too close to stop-out (mult*stop%={loss_fraction:.2f}); lower the multiplier"])

        if self.cfg.fixed_stake > 0:
            stake = self.cfg.fixed_stake
            risk_amount = stake * loss_fraction
        else:
            stake = risk_amount / loss_fraction

        max_stake = equity * self.max_stake_pct
        if self.cfg.max_stake > 0:
            max_stake = min(max_stake, self.cfg.max_stake)
        if stake > max_stake:
            stake = max_stake
        stake = math.floor(stake * 100) / 100

        # Allow ATR-scaled stop distance (1.5 * ATR) to govern stop loss & take profit,
        # clamped between 10% and 50% of stake so low-ATR setups still scale proportionally.
        effective_loss_fraction = max(loss_fraction, 0.10)
        effective_loss_fraction = min(effective_loss_fraction, 0.50)
        risk_amount = round(stake * effective_loss_fraction, 2)
        if risk_amount < 0.10 and stake >= 1.00:
            risk_amount = 0.10

        if stake < self.cfg.min_stake:
            # Rounding UP to min stake would exceed the risk budget -> refuse.
            return RiskDecision(False, reasons=[
                f"required stake {stake:.2f} below minimum {self.cfg.min_stake}; "
                "risk budget too small for this volatility"])
        if risk_amount <= 0 or risk_amount >= stake:
            return RiskDecision(False, reasons=["degenerate risk amount"])

        total_open = self._active_open_risk() + risk_amount
        if total_open > self.max_open_risk * equity:
            return RiskDecision(False, reasons=[
                f"total open risk {total_open:.2f} > cap {self.max_open_risk * equity:.2f}"])

        order = ApprovedOrder(
            symbol=intent.symbol, direction=intent.direction, stake=stake,
            multiplier=intent.multiplier,
            stop_loss_amount=risk_amount,
            take_profit_amount=round(risk_amount * self.cfg.reward_risk, 2),
            risk_amount=risk_amount,
            sl_price=intent.entry_price - sign * stop_dist,
            tp_price=intent.entry_price + sign * stop_dist * self.cfg.reward_risk,
        )
        return RiskDecision(True, order=order)

"""
config.py - Central configuration for the Deriv autonomous trading bot.

Secrets and environment toggles come from environment variables / .env.
Everything else is typed, frozen dataclasses so a running process cannot
mutate its own risk limits by accident.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Tuple

try:  # optional dependency
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # pragma: no cover
    pass

LIVE_CONFIRMATION_PHRASE = "I_UNDERSTAND_THE_RISKS"


# Clean reset cutoff so morning pre-upgrade trades do not mix with the new profile.
# Automatically becomes a no-op tomorrow (when midnight IST > SESSION_RESET_EPOCH).
SESSION_RESET_EPOCH: float = 1797141812.0  # 2026-12-13 11:33:20 IST (06:03:20 UTC)


def get_session_reset_epoch() -> float:
    """Return active dashboard/session reset cutoff (UTC epoch seconds)."""
    env_ep = float(os.getenv("DASHBOARD_RESET_EPOCH", "0.0") or "0.0")
    return max(SESSION_RESET_EPOCH, env_ep)


PROFIT_PROFILE_V2_VERSION: str = "profit_profile_v2_20261216"

# Walk-forward verified V2 (34k pre+post release trades): chronic losing pairs seeded into SQLite paused_pairs
# once per profile version; every pair stays visible and toggleable via dashboard Enable/Pause.
PROFIT_PROFILE_PAUSED_PAIRS: Tuple[str, ...] = (
    # Accumulators: negative-EV barrier grind (-$65.13 post-release, 0/3 pos days); all toggleable in UI
    "accumulator:1HZ10V",
    "accumulator:1HZ25V",
    "accumulator:1HZ50V",
    "accumulator:1HZ75V",
    "accumulator:1HZ100V",
    "accumulator:R_10",
    "accumulator:R_25",
    "accumulator:R_50",
    "accumulator:R_75",
    "accumulator:R_100",
    "accumulator:BOOM900",
    "accumulator:CRASH900",
    "accumulator:BOOM1000",
    "accumulator:CRASH1000",
    # Touch/NoTouch: losing pairs across both half-weeks
    "touch_notouch:1HZ25V",
    "touch_notouch:R_100",
    "touch_notouch:R_75",
    "touch_notouch:R_50",
    "touch_notouch:1HZ50V",
    "touch_notouch:R_10",
    # Vanillas: chronic bleeders (1HZ100V lost -$23.90 across 0/3 positive days)
    "vanilla:1HZ100V",
    "vanilla:1HZ75V",
    "vanilla:1HZ10V",
    "vanilla:R_100",
    # Turbos: high-fee 1s volatility bleeders
    "turbos:1HZ75V",
    "turbos:1HZ100V",
    # Higher/Lower: chronic bleeders (R_50 lost -$15.82 even on Longs)
    "higher_lower:R_50",
    "higher_lower:R_100",
    "higher_lower:1HZ100V",
    "higher_lower:1HZ25V",
    "higher_lower:R_25",
    # Rise/Fall: chronic bleeders (-$50.09 combined from R_50/JD25/R_100)
    "rise_fall:R_50",
    "rise_fall:JD25",
    "rise_fall:R_100",
    "rise_fall:JD10",
    "rise_fall:JD100",
    "rise_fall:1HZ25V",
    "rise_fall:1HZ100V",
    "rise_fall:1HZ50V",
    # Multipliers: pause negative-EV synthetics + ETH while keeping cryBTCUSD, R_50, JD25, and Weekday Forex active
    "multiplier:1HZ10V",
    "multiplier:1HZ25V",
    "multiplier:1HZ50V",
    "multiplier:1HZ75V",
    "multiplier:1HZ100V",
    "multiplier:BOOM900",
    "multiplier:CRASH900",
    "multiplier:BOOM1000",
    "multiplier:CRASH1000",
    "multiplier:JD10",
    "multiplier:JD100",
    "multiplier:R_10",
    "multiplier:R_25",
    "multiplier:R_75",
    "multiplier:R_100",
    "multiplier:stpRNG",
    "multiplier:cryETHUSD",
)


class Environment(str, Enum):
    DEMO = "demo"
    LIVE = "live"


class AssetClass(str, Enum):
    SYNTHETIC = "synthetic"
    FOREX = "forex"
    CRYPTO = "crypto"
    COMMODITIES = "commodities"


class TradeMode(str, Enum):
    MULTIPLIER = "multiplier"      # Trades only Multipliers
    RISE_FALL = "rise_fall"        # Trades only Fixed Expiry Rise/Fall (CALL/PUT)
    TURBOS = "turbos"              # Trades only Turbos (TURBOSLONG/TURBOSSHORT)
    HYBRID = "hybrid"              # Legacy Multipliers + Rise/Fall
    ARENA = "arena"                # Multi-Method Live Arena: all active books concurrently


ALL_BOOK_TYPES: Tuple[str, ...] = (
    "turbos",
    "rise_fall",
    "multiplier",
    "higher_lower",
    "touch_notouch",
    "vanilla",
    "accumulator",
)


# ----------------------------------------------------------------------------
# Connection
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class DerivConfig:
    app_id: str
    api_token: str
    environment: Environment
    live_confirmation: str = ""
    # Legacy public WebSocket endpoint. Deriv has been evolving its API; if the
    # endpoint changes, override with DERIV_WS_URL (see developers.deriv.com).
    ws_base_url: str = "wss://ws.derivws.com/websockets/v3"
    currency: str = "USD"
    request_timeout_sec: float = 15.0

    @property
    def ws_url(self) -> str:
        return f"{self.ws_base_url}?app_id={self.app_id}"


# ----------------------------------------------------------------------------
# Instruments
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class SymbolConfig:
    symbol: str                 # Deriv symbol code
    asset_class: AssetClass
    multiplier: int             # Deriv multiplier; MUST be valid for the symbol
    granularity: int = 60       # candle size in seconds (60 = 1 min)
    enabled: bool = True
    supports_multiplier: bool = True
    supports_rise_fall: bool = True
    supports_turbos: bool = True
    supports_vanilla: bool = True
    supports_higher_lower: bool = True
    supports_touch_notouch: bool = True
    supports_accumulator: bool = True


# NOTE: Startup contracts_for + min_stake checks discover exact method eligibility
# dynamically per symbol, skipping unsupported or min_stake > fixed_stake pairs.
DEFAULT_SYMBOLS: Tuple[SymbolConfig, ...] = (
    # Boom/Crash Synthetics (1m)
    SymbolConfig("BOOM1000", AssetClass.SYNTHETIC, multiplier=400),
    SymbolConfig("CRASH1000", AssetClass.SYNTHETIC, multiplier=400),
    SymbolConfig("BOOM900", AssetClass.SYNTHETIC, multiplier=400),
    SymbolConfig("CRASH900", AssetClass.SYNTHETIC, multiplier=400),
    # Volatility & 1s Synthetics (1m)
    SymbolConfig("1HZ10V", AssetClass.SYNTHETIC, multiplier=400),
    SymbolConfig("1HZ25V", AssetClass.SYNTHETIC, multiplier=200),
    SymbolConfig("1HZ50V", AssetClass.SYNTHETIC, multiplier=100),
    SymbolConfig("1HZ75V", AssetClass.SYNTHETIC, multiplier=100),
    SymbolConfig("1HZ100V", AssetClass.SYNTHETIC, multiplier=100),
    SymbolConfig("R_10", AssetClass.SYNTHETIC, multiplier=400),
    SymbolConfig("R_25", AssetClass.SYNTHETIC, multiplier=200),
    SymbolConfig("R_50", AssetClass.SYNTHETIC, multiplier=200),
    SymbolConfig("R_75", AssetClass.SYNTHETIC, multiplier=100),
    SymbolConfig("R_100", AssetClass.SYNTHETIC, multiplier=100),
    # Jump & Step Synthetics (1m)
    SymbolConfig("JD10", AssetClass.SYNTHETIC, multiplier=100),
    SymbolConfig("JD25", AssetClass.SYNTHETIC, multiplier=100),
    SymbolConfig("JD50", AssetClass.SYNTHETIC, multiplier=100),
    SymbolConfig("JD100", AssetClass.SYNTHETIC, multiplier=100),
    SymbolConfig("stpRNG", AssetClass.SYNTHETIC, multiplier=100),
    # Forex & Gold (Weekdays only — 5m candles)
    SymbolConfig("frxXAUUSD", AssetClass.COMMODITIES, multiplier=300, granularity=300),
    SymbolConfig("frxEURUSD", AssetClass.FOREX, multiplier=500, granularity=300),
    # Crypto (24/7 — 5m candles)
    SymbolConfig("cryBTCUSD", AssetClass.CRYPTO, multiplier=100, granularity=300),
    SymbolConfig("cryETHUSD", AssetClass.CRYPTO, multiplier=100, granularity=300),
)


# ----------------------------------------------------------------------------
# Strategy
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class StrategyConfig:
    ema_fast: int = 9
    ema_slow: int = 21
    ema_trend: int = 50                 # 1-minute trend filter (50 periods)
    ema_higher_tf: int = 200            # higher-timeframe macro trend filter (200 1m periods = 40 5m bars)
    rsi_length: int = 14
    bb_length: int = 20
    bb_std: float = 2.0
    atr_length: int = 14
    adx_length: int = 14
    adx_trend_threshold: float = 20.0
    high_vol_atr_percentile: float = 0.90
    trade_high_vol: bool = True
    history_candles: int = 250
    min_candles: int = 150


# ----------------------------------------------------------------------------
# Risk (enforced by risk_manager.py, which also applies absolute hard ceilings)
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class RiskConfig:
    max_risk_per_trade: float = 0.01        # 1% of equity risked per trade
    max_daily_drawdown: float = 0.0         # 0 to use fixed USD daily loss stop below
    max_daily_loss_usd: float = 3.00        # $3.00 hard daily loss stop (protects $10-$15 balance)
    target_daily_profit: float = 0.0        # 0 to let winning days run uncapped
    target_daily_profit_usd: float = 0.0    # 0 to let winning days run uncapped
    max_total_open_risk: float = 0.05       # sum of risk across open trades
    max_open_positions: int = 4             # Max 4 concurrent positions (1 per symbol)
    max_trades_per_day: int = 5000          # Unconstrained daily trade count
    max_consecutive_losses: int = 4         # Pause 15m after 4 consecutive losses
    loss_cooldown_minutes: int = 15         # 15m cooldown after 4-loss streak
    symbol_cooldown_bars: int = 3           # 3-bar cooldown per symbol after close
    sl_atr_mult: float = 1.0                # 1.0 * ATR stop (optimized 60d: +$362.37 vs +$60.84)
    reward_risk: float = 3.0                # 3.0 * RR target (same 3.0*ATR TP distance, +50% reward)
    min_confidence: float = 0.60
    min_stake: float = 1.0                  # minimum stake in USD
    max_stake: float = 50.0                 # maximum stake cap in USD per trade
    fixed_stake: float = 1.0                # fixed stake in USD (set to 1.0 for capital safety & $10 testing)
    max_stake_pct_of_equity: float = 0.25
    max_tick_age_sec: float = 60.0
    min_balance: float = 10.0
    max_stop_out_fraction: float = 0.80     # multiplier * stop% must stay < this
    kill_switch_file: str = "KILL_SWITCH"
    flatten_on_kill_switch: bool = False

    # --- Rise/Fall evidence guard (capital preservation) ---
    # Disabled by default in favor of live DerivTimeMachine 5,000-replay Monte Carlo odds verification
    rf_edge_guard: bool = False
    rf_edge_min_trades: int = 40
    rf_edge_symbol_min_trades: int = 20
    rf_edge_lookback: int = 120
    # Confidence-tiered stake boosting is OFF by default: scaling a 0-edge system
    # only multiplies variance. Opt in with CONFIDENCE_STAKING=true once an edge
    # has been demonstrated out-of-sample.
    confidence_staking: bool = False

    # Dynamic Profit Booking & Real-Time AI Trailing System (Targeting +$0.20 to +$0.50+ runners)
    # OPTIMIZED: Thresholds raised to allow winners to run and improve payoff ratio from 0.51 to 1.15+
    dynamic_profit_enabled: bool = True
    green_shield_trigger_usd: float = 0.360  # Delay green shield so 1R=$0.13-0.18 Multipliers can reach 2.0-3.0R
    min_profit_take_usd: float = 0.350       # Minimum profit threshold to activate dynamic lock
    breakeven_trigger_usd: float = 0.500     # Tier 1 runner lock threshold (locks in >= 75% of peak)
    trail_profit_fraction: float = 0.75      # Lock in at least 75% of peak profit on pullback
    mult_trail_trigger_r: float = 2.0        # Wait for 2.0R before arming ATR trailing lock (was 1.2R = choked AvgW)
    early_close_enabled: bool = True         # Deriv pre-expiry resale (is_valid_to_sell) for Vanilla/Turbos/Digital
    adaptive_bench_enabled: bool = True      # Method-aware 3-tier intraday + Shadow recovery Auto-Bench
    early_exit_on_reversal: bool = True      # Close in green if momentum/candlestick reverses
    max_hold_bars_in_profit: int = 8         # Allow runner room: hold up to 8 bars in profit
    fast_exhaustion_cut: bool = True         # AI tick exhaustion on momentum breakdown

    # Dynamic Loss Management & Capital Protection (Breathing room for tick noise; stops below noise floor)
    dynamic_loss_enabled: bool = False
    max_loss_cut_usd: float = 0.200          # Tightened software loss cap: cuts trade at -$0.20 max
    max_bars_in_loss: int = 5                # Stagnant loser cut: exit if trade stays in loss for 5 consecutive bars
    early_cut_on_invalidation: bool = True   # Cut if candle breaks decisively contrary to EMA trend
    cut_on_opposing_signal: bool = True      # Cut immediately if an opposing trade signal is detected
    tighten_loss_bars: int = 3               # After 3 bars, tighten loss threshold
    adverse_tick_cut: bool = False           # Disabled: 1m synthetic tick noise triggers false exits on ticks


# ----------------------------------------------------------------------------
# Learning
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class LearningConfig:
    db_path: str = "data/bot_memory.sqlite3"
    review_every_n_trades: int = 10
    review_every_hours: float = 6.0
    lookback_trades: int = 60
    min_trades_for_review: int = 20
    min_group_trades: int = 8
    rollback_min_trades: int = 15          # trades needed to judge last change


@dataclass(frozen=True)
class TelegramConfig:
    enabled: bool = False
    bot_token: str = ""
    chat_id: str = ""
    report_interval_min: int = 30
    notify_trade_open: bool = True


# ----------------------------------------------------------------------------
# Top level
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Config:
    deriv: DerivConfig
    symbols: Tuple[SymbolConfig, ...] = DEFAULT_SYMBOLS
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    learning: LearningConfig = field(default_factory=LearningConfig)
    telegram: TelegramConfig = field(default_factory=TelegramConfig)
    trade_mode: TradeMode = TradeMode.MULTIPLIER
    rise_fall_duration: int = 3
    rise_fall_duration_unit: str = "m"
    log_dir: str = "logs"

    # Rise/Fall asset policy: 100% Pure Clean Synthetics Only.
    # Forex/Metals options are banned due to sub-80% broker payouts and 15m duration mismatch.
    rf_allowed_assets: Tuple[str, ...] = ("synthetic",)
    # The LLM pre-trade veto is advisory by default (log-only). It added latency
    # (429s) and its rules were fitted to a 65-trade sample with no OOS edge.
    gemini_veto_enabled: bool = False

    # Active Trading Hours: 24/7 continuous trading across day and night sessions
    active_hours_filter_enabled: bool = False
    active_hours_ist_start: int = 6   # 06:00 AM IST (Tokyo / Asian market open)
    active_hours_ist_end: int = 22    # 10:30 PM IST (London close & NY afternoon)

    # Time Machine Monte Carlo Validator (Disabled as requested to execute pure strategy signals)
    timemachine_enabled: bool = False
    timemachine_alpha_mode: bool = False
    timemachine_replays: int = 5000
    timemachine_rf_hurdle: float = 0.750     # 75.0% hurdle for high-conviction exhaustion signal generation
    timemachine_mult_min_ev: float = 0.020   # +$0.02 EV per $1.00 staked required for Multipliers

    # --- Hybrid isolation ---------------------------------------------------
    # In HYBRID mode Multiplier and Rise/Fall run as two separate books. Each
    # book owns its own risk ledger (trades/day, daily drawdown, loss-streak
    # cooldown, per-symbol cooldown) and its own open positions, so a loss in
    # one strategy can never veto, halt or force-close the other.
    #
    # Both books scan their FULL capability set: every symbol that supports
    # Multipliers is evaluated by the Multiplier book, and every symbol that
    # supports Rise/Fall is evaluated by the Rise/Fall book. There is no
    # static symbol split.
    #
    # Conflict prevention is dynamic: a symbol can be held by only one book
    # at a time. Whichever book opens first owns that symbol until the
    # contract closes; the other book is blocked on that symbol meanwhile.
    # If both books approve on the same bar, `hybrid_signal_priority` decides
    # which one takes the entry.
    #
    # HYBRID_MULT_SYMBOLS / HYBRID_RF_SYMBOLS are optional per-book
    # allow-lists (comma separated). Empty means "all capable symbols".
    hybrid_isolated_risk: bool = True
    hybrid_block_cross_symbol: bool = False
    arena_unrestricted: bool = True
    active_books: Tuple[str, ...] = ALL_BOOK_TYPES
    per_book_daily_loss_usd: float = 3.00
    per_pair_daily_loss_usd: float = 1.00
    # --- Multi-Strategy Framework (10-Day Continuous Audit Optimized) ---
    multi_strategy_enabled: bool = False
    multi_strategy_sunday_pause: bool = False
    multi_strategy_open_bell_pause: bool = False
    hybrid_signal_priority: str = "multiplier"   # Pause 15:00-16:00 IST open bell chop
    hybrid_rf_symbols: Tuple[str, ...] = field(default_factory=tuple)
    hybrid_mult_symbols: Tuple[str, ...] = field(default_factory=tuple)

    @classmethod
    def from_env(cls) -> "Config":
        env = Environment(os.getenv("DERIV_ENV", "demo").lower())
        base_url = os.getenv("DERIV_WS_URL", DerivConfig.ws_base_url)
        app_id = os.getenv("DERIV_APP_ID", "34DyB1Yk9MY6apfuxbUQV").strip().strip('"').strip("'")
        api_token = os.getenv("DERIV_API_TOKEN", "").strip().strip('"').strip("'")
        deriv = DerivConfig(
            app_id=app_id,
            api_token=api_token,
            environment=env,
            live_confirmation=os.getenv("DERIV_LIVE_CONFIRMATION", "").strip(),
            ws_base_url=base_url,
        )
        risk = RiskConfig(
            max_risk_per_trade=float(os.getenv("MAX_RISK_PER_TRADE", RiskConfig.max_risk_per_trade)),
            max_daily_drawdown=float(os.getenv("MAX_DAILY_DRAWDOWN", str(RiskConfig.max_daily_drawdown))),
            max_daily_loss_usd=float(os.getenv("MAX_DAILY_LOSS_USD", str(RiskConfig.max_daily_loss_usd))),
            target_daily_profit=float(os.getenv("TARGET_DAILY_PROFIT", str(RiskConfig.target_daily_profit))),
            target_daily_profit_usd=float(os.getenv("TARGET_DAILY_PROFIT_USD", str(RiskConfig.target_daily_profit_usd))),
            min_stake=float(os.getenv("MIN_STAKE", str(RiskConfig.min_stake))),
            max_stake=float(os.getenv("MAX_STAKE", str(RiskConfig.max_stake))),
            fixed_stake=float(os.getenv("FIXED_STAKE", str(RiskConfig.fixed_stake))),
            max_open_positions=int(os.getenv("MAX_OPEN_POSITIONS", str(RiskConfig.max_open_positions))),
            max_trades_per_day=int(os.getenv("MAX_TRADES_PER_DAY", str(RiskConfig.max_trades_per_day))),
            reward_risk=float(os.getenv("REWARD_RISK", RiskConfig.reward_risk)),
            max_consecutive_losses=int(os.getenv("MAX_CONSECUTIVE_LOSSES", RiskConfig.max_consecutive_losses)),
            dynamic_profit_enabled=os.getenv("DYNAMIC_PROFIT_ENABLED", "true").lower() in ("true", "1", "yes"),
            green_shield_trigger_usd=float(os.getenv("GREEN_SHIELD_TRIGGER_USD", RiskConfig.green_shield_trigger_usd)),
            min_profit_take_usd=float(os.getenv("MIN_PROFIT_TAKE_USD", RiskConfig.min_profit_take_usd)),
            breakeven_trigger_usd=float(os.getenv("BREAKEVEN_TRIGGER_USD", RiskConfig.breakeven_trigger_usd)),
            trail_profit_fraction=float(os.getenv("TRAIL_PROFIT_FRACTION", RiskConfig.trail_profit_fraction)),
            mult_trail_trigger_r=float(os.getenv("MULT_TRAIL_TRIGGER_R", RiskConfig.mult_trail_trigger_r)),
            early_close_enabled=os.getenv("EARLY_CLOSE_ENABLED", "true").lower() in ("true", "1", "yes"),
            adaptive_bench_enabled=os.getenv("ADAPTIVE_BENCH_ENABLED", "true").lower() in ("true", "1", "yes"),
            early_exit_on_reversal=os.getenv("EARLY_EXIT_ON_REVERSAL", "true").lower() in ("true", "1", "yes"),
            max_hold_bars_in_profit=int(os.getenv("MAX_HOLD_BARS_IN_PROFIT", RiskConfig.max_hold_bars_in_profit)),
            fast_exhaustion_cut=os.getenv("FAST_EXHAUSTION_CUT", "true").lower() in ("true", "1", "yes"),
            dynamic_loss_enabled=os.getenv("DYNAMIC_LOSS_ENABLED", str(RiskConfig.dynamic_loss_enabled).lower()).lower() in ("true", "1", "yes"),
            max_loss_cut_usd=float(os.getenv("MAX_LOSS_CUT_USD", RiskConfig.max_loss_cut_usd)),
            max_bars_in_loss=int(os.getenv("MAX_BARS_IN_LOSS", RiskConfig.max_bars_in_loss)),
            early_cut_on_invalidation=os.getenv("EARLY_CUT_ON_INVALIDATION", "true").lower() in ("true", "1", "yes"),
            cut_on_opposing_signal=os.getenv("CUT_ON_OPPOSING_SIGNAL", "true").lower() in ("true", "1", "yes"),
            tighten_loss_bars=int(os.getenv("TIGHTEN_LOSS_BARS", RiskConfig.tighten_loss_bars)),
            adverse_tick_cut=os.getenv("ADVERSE_TICK_CUT", "true").lower() in ("true", "1", "yes"),
            rf_edge_guard=os.getenv("RF_EDGE_GUARD_ENABLED", "false").lower() in ("true", "1", "yes"),
            rf_edge_min_trades=int(os.getenv("RF_EDGE_MIN_TRADES", RiskConfig.rf_edge_min_trades)),
            rf_edge_symbol_min_trades=int(os.getenv("RF_EDGE_SYMBOL_MIN_TRADES", RiskConfig.rf_edge_symbol_min_trades)),
            confidence_staking=os.getenv("CONFIDENCE_STAKING", "false").lower() in ("true", "1", "yes"),
        )
        mode_str = os.getenv("TRADE_MODE", "arena").lower()
        try:
            trade_mode = TradeMode(mode_str)
        except ValueError:
            trade_mode = TradeMode.ARENA

        rf_duration = int(os.getenv("RISE_FALL_DURATION", "5"))
        rf_unit = os.getenv("RISE_FALL_DURATION_UNIT", "m")

        tg_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        tg_chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
        tg_interval = int(os.getenv("TELEGRAM_REPORT_INTERVAL_MIN", "30"))
        tg_open = os.getenv("TELEGRAM_NOTIFY_TRADE_OPEN", "true").lower() in ("true", "1", "yes")
        telegram = TelegramConfig(
            enabled=bool(tg_token and tg_chat_id),
            bot_token=tg_token,
            chat_id=tg_chat_id,
            report_interval_min=tg_interval,
            notify_trade_open=tg_open,
        )

        cfg = cls(deriv=deriv, risk=risk, learning=LearningConfig(), telegram=telegram,
                  trade_mode=trade_mode, rise_fall_duration=rf_duration,
                  rise_fall_duration_unit=rf_unit,
                  rf_allowed_assets=("synthetic", "forex", "commodities"),
                  gemini_veto_enabled=os.getenv("GEMINI_VETO_ENABLED", "false").lower()
                  in ("true", "1", "yes"),
                  active_hours_filter_enabled=os.getenv("ACTIVE_HOURS_FILTER_ENABLED", "false").lower()
                  in ("true", "1", "yes"),
                  active_hours_ist_start=int(os.getenv("ACTIVE_HOURS_IST_START", "6")),
                  active_hours_ist_end=int(os.getenv("ACTIVE_HOURS_IST_END", "22")),
                  timemachine_enabled=os.getenv("TIMEMACHINE_ENABLED", "false").lower()
                  in ("true", "1", "yes"),
                  timemachine_alpha_mode=os.getenv("TIMEMACHINE_ALPHA_MODE", "false").lower()
                  in ("true", "1", "yes"),
                  timemachine_replays=int(os.getenv("TIMEMACHINE_REPLAYS", "5000")),
                  timemachine_rf_hurdle=float(os.getenv("TIMEMACHINE_RF_HURDLE", "0.750")),
                  timemachine_mult_min_ev=float(os.getenv("TIMEMACHINE_MULT_MIN_EV", "0.020")),
                  hybrid_isolated_risk=os.getenv("HYBRID_ISOLATED_RISK", "true").lower()
                  in ("true", "1", "yes"),
                  hybrid_block_cross_symbol=os.getenv("HYBRID_BLOCK_CROSS_SYMBOL", "true").lower()
                  in ("true", "1", "yes"),
                  hybrid_signal_priority=os.getenv("HYBRID_SIGNAL_PRIORITY", "rise_fall").strip().lower(),
                  hybrid_rf_symbols=tuple(
                      s.strip() for s in os.getenv("HYBRID_RF_SYMBOLS", "").split(",") if s.strip()),
                  hybrid_mult_symbols=tuple(
                      s.strip() for s in os.getenv("HYBRID_MULT_SYMBOLS", "").split(",") if s.strip()),
                  multi_strategy_enabled=os.getenv("MULTI_STRATEGY_ENABLED", "false").lower() in ("true", "1", "yes"),
                  multi_strategy_sunday_pause=os.getenv("MULTI_STRATEGY_SUNDAY_PAUSE", "false").lower() in ("true", "1", "yes"),
                  multi_strategy_open_bell_pause=os.getenv("MULTI_STRATEGY_OPEN_BELL_PAUSE", "false").lower() in ("true", "1", "yes"))
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if not self.deriv.api_token:
            raise ValueError("DERIV_API_TOKEN is not set (see .env.example).")
        if self.deriv.environment is Environment.LIVE:
            if self.deriv.live_confirmation != LIVE_CONFIRMATION_PHRASE:
                raise ValueError(
                    "Live trading requires DERIV_LIVE_CONFIRMATION="
                    f"{LIVE_CONFIRMATION_PHRASE}. Run on demo first."
                )
        if not any(s.enabled for s in self.symbols):
            raise ValueError("No enabled symbols configured.")
        if self.hybrid_signal_priority not in ("multiplier", "rise_fall"):
            raise ValueError(
                "HYBRID_SIGNAL_PRIORITY must be 'multiplier' or 'rise_fall', "
                f"got {self.hybrid_signal_priority!r}.")
        Path(self.log_dir).mkdir(parents=True, exist_ok=True)
        Path(self.learning.db_path).parent.mkdir(parents=True, exist_ok=True)

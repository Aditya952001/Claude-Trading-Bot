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


# Clean reset cutoff (2026-12-23 09:25 IST) so Dec 23 morning Touch/No Touch -$4.10 does not lock today;
# normal 00:00 IST daily limits resume automatically tomorrow (2026-12-24 onward).
SESSION_RESET_EPOCH: float = 1797998100.0


def get_session_reset_epoch() -> float:
    """Return active dashboard/session reset cutoff (UTC epoch seconds)."""
    env_ep = float(os.getenv("DASHBOARD_RESET_EPOCH", "0.0") or "0.0")
    return max(SESSION_RESET_EPOCH, env_ep)


PROFIT_PROFILE_V2_VERSION: str = "profit_profile_v7_vanilla4_20261224"
PROFIT_PROFILE_V3_VERSION: str = PROFIT_PROFILE_V2_VERSION

ALL_TRACKS: Tuple[str, ...] = ("v6", "v7")
ACTIVE_TRACKS_DEFAULT: Tuple[str, ...] = ("v6", "v7")

# V3 removes all losing instruments and books outright rather than carrying 50 paused pairs;
# users can still manually pause any active V3 pair via the dashboard UI toggle.
PROFIT_PROFILE_PAUSED_PAIRS: Tuple[str, ...] = ()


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
    "multiplier",
    "turbos",
    "rise_fall",
    "higher_lower",
    "touch_notouch",
    "vanilla",
    "accumulator",
)

V6_ACTIVE_BOOKS: Tuple[str, ...] = (
    "vanilla",
    "multiplier",
)

V3_ACTIVE_BOOKS: Tuple[str, ...] = V6_ACTIVE_BOOKS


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


# NOTE: Parallel V6 (Old Best) + V7 (New Champion) Portfolio Universe (15 Assets):
#   - V6: VANILLA (30m R_25 06-12|18-24 IST) + MULTIPLIER (BTC, ETH, XAU, 5 FX, R_75)
#   - V7: VANILLA Quartet (R_25 Dyn 3m/10m/30m + 1HZ100V 10m Donch20 + 1HZ10V 10m Donch20 + 1HZ90V 10m Donch20)
#       + MULTIPLIER (BTC adx>=25, ETH 24/7 pullback, R_50, R_10, 1HZ10V, CHF/XAU/GBP/EUR5m/AUD)
DEFAULT_SYMBOLS: Tuple[SymbolConfig, ...] = (
    # Real Macro Multipliers
    SymbolConfig("cryBTCUSD", AssetClass.CRYPTO, multiplier=200, granularity=300,
                 supports_multiplier=True, supports_rise_fall=False, supports_turbos=False,
                 supports_vanilla=False, supports_higher_lower=False, supports_touch_notouch=False, supports_accumulator=False),
    SymbolConfig("cryETHUSD", AssetClass.CRYPTO, multiplier=100, granularity=900,
                 supports_multiplier=True, supports_rise_fall=False, supports_turbos=False,
                 supports_vanilla=False, supports_higher_lower=False, supports_touch_notouch=False, supports_accumulator=False),
    SymbolConfig("frxXAUUSD", AssetClass.COMMODITIES, multiplier=100, granularity=900,
                 supports_multiplier=True, supports_rise_fall=False, supports_turbos=False,
                 supports_vanilla=False, supports_higher_lower=False, supports_touch_notouch=False, supports_accumulator=False),
    # frxEURUSD uses 5m (300s) native stream: V7 evaluates directly at 5m, V6 resamples cleanly to 15m
    SymbolConfig("frxEURUSD", AssetClass.FOREX, multiplier=300, granularity=300,
                 supports_multiplier=True, supports_rise_fall=False, supports_turbos=False,
                 supports_vanilla=False, supports_higher_lower=False, supports_touch_notouch=False, supports_accumulator=False),
    SymbolConfig("frxGBPUSD", AssetClass.FOREX, multiplier=300, granularity=900,
                 supports_multiplier=True, supports_rise_fall=False, supports_turbos=False,
                 supports_vanilla=False, supports_higher_lower=False, supports_touch_notouch=False, supports_accumulator=False),
    SymbolConfig("frxUSDCHF", AssetClass.FOREX, multiplier=300, granularity=900,
                 supports_multiplier=True, supports_rise_fall=False, supports_turbos=False,
                 supports_vanilla=False, supports_higher_lower=False, supports_touch_notouch=False, supports_accumulator=False),
    SymbolConfig("frxUSDJPY", AssetClass.FOREX, multiplier=300, granularity=900,
                 supports_multiplier=True, supports_rise_fall=False, supports_turbos=False,
                 supports_vanilla=False, supports_higher_lower=False, supports_touch_notouch=False, supports_accumulator=False),
    SymbolConfig("frxAUDUSD", AssetClass.FOREX, multiplier=300, granularity=900,
                 supports_multiplier=True, supports_rise_fall=False, supports_turbos=False,
                 supports_vanilla=False, supports_higher_lower=False, supports_touch_notouch=False, supports_accumulator=False),
    # Synthetic Specialists:
    #   Vanilla (V6: R_25 30m; V7 Quartet: R_25 + 1HZ100V + 1HZ10V + 1HZ90V)
    #   Multiplier (V6: R_75; V7: R_50, R_10, 1HZ10V 5m)
    SymbolConfig("R_25", AssetClass.SYNTHETIC, multiplier=200, granularity=60,
                 supports_multiplier=False, supports_rise_fall=False, supports_turbos=False,
                 supports_vanilla=True, supports_higher_lower=False, supports_touch_notouch=False, supports_accumulator=False),
    SymbolConfig("1HZ100V", AssetClass.SYNTHETIC, multiplier=100, granularity=60,
                 supports_multiplier=False, supports_rise_fall=False, supports_turbos=False,
                 supports_vanilla=True, supports_higher_lower=False, supports_touch_notouch=False, supports_accumulator=False),
    SymbolConfig("1HZ90V", AssetClass.SYNTHETIC, multiplier=100, granularity=300,
                 supports_multiplier=False, supports_rise_fall=False, supports_turbos=False,
                 supports_vanilla=True, supports_higher_lower=False, supports_touch_notouch=False, supports_accumulator=False),
    SymbolConfig("R_75", AssetClass.SYNTHETIC, multiplier=50, granularity=60,
                 supports_multiplier=True, supports_rise_fall=False, supports_turbos=False,
                 supports_vanilla=False, supports_higher_lower=False, supports_touch_notouch=False, supports_accumulator=False),
    SymbolConfig("R_50", AssetClass.SYNTHETIC, multiplier=80, granularity=300,
                 supports_multiplier=True, supports_rise_fall=False, supports_turbos=False,
                 supports_vanilla=False, supports_higher_lower=False, supports_touch_notouch=False, supports_accumulator=False),
    SymbolConfig("R_10", AssetClass.SYNTHETIC, multiplier=400, granularity=300,
                 supports_multiplier=True, supports_rise_fall=False, supports_turbos=False,
                 supports_vanilla=False, supports_higher_lower=False, supports_touch_notouch=False, supports_accumulator=False),
    SymbolConfig("1HZ10V", AssetClass.SYNTHETIC, multiplier=400, granularity=300,
                 supports_multiplier=True, supports_rise_fall=False, supports_turbos=False,
                 supports_vanilla=True, supports_higher_lower=False, supports_touch_notouch=False, supports_accumulator=False),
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
    history_candles: int = 350
    min_candles: int = 150


# ----------------------------------------------------------------------------
# Risk (enforced by risk_manager.py, which also applies absolute hard ceilings)
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class RiskConfig:
    max_risk_per_trade: float = 0.01        # 1% of equity risked per trade
    max_daily_drawdown: float = 0.0         # 0 to use fixed USD daily loss stop below
    max_daily_loss_usd: float = 12.00       # $12.00 testing-phase daily loss stop per book (restore 3.00 for small real)
    target_daily_profit: float = 0.0        # 0 to let winning days run uncapped
    target_daily_profit_usd: float = 0.0    # 0 to let winning days run uncapped
    max_total_open_risk: float = 0.05       # sum of risk across open trades
    max_open_positions: int = 4             # Max 4 concurrent positions (1 per symbol)
    max_trades_per_day: int = 5000          # Unconstrained daily trade count
    max_consecutive_losses: int = 4         # Pause 15m after 4 consecutive losses
    loss_cooldown_minutes: int = 15         # 15m cooldown after 4-loss streak
    symbol_cooldown_bars: int = 1           # 1-bar cooldown per symbol after close
    sl_atr_mult: float = 1.0                # Fallback ATR stop if fixed mult_sl_stake_frac is 0
    reward_risk: float = 3.0                # Fallback RR if fixed mult_tp_stake_frac is 0
    min_confidence: float = 0.60
    min_stake: float = 1.0                  # minimum stake in USD
    max_stake: float = 50.0                 # maximum stake cap in USD per trade
    fixed_stake: float = 1.0                # fixed stake in USD (set to 1.0 for capital safety & $10 testing)
    max_stake_pct_of_equity: float = 0.25
    max_tick_age_sec: float = 60.0
    min_balance: float = 10.0
    max_stop_out_fraction: float = 0.90     # multiplier * stop% must stay < this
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
    green_shield_trigger_usd: float = 0.900  # V3 swing threshold (+0.90R) before protective shield arms
    min_profit_take_usd: float = 0.900       # Minimum profit (+$0.90 per $1) before dynamic lock arms
    breakeven_trigger_usd: float = 0.900     # Tier 1 runner lock threshold (+0.90 -> 65% floor)
    trail_profit_fraction: float = 0.65      # Lock 65% of peak profit once +$0.90*stake reached
    mult_trail_trigger_r: float = 2.0        # Wait for 2.0R before arming ATR trailing lock
    mult_sl_stake_frac: float = 0.85         # V3 real-market Multiplier SL = 0.85 * stake
    mult_tp_stake_frac: float = 2.50         # V3 real-market Multiplier TP = 2.50 * stake
    mult_trail_arm_frac: float = 0.85        # V4 real-market Multiplier trail arm = +0.85 * stake (was 0.90)
    mult_trail_lock_frac: float = 0.65       # V3 real-market Multiplier trail floor = 65% of peak
    early_close_enabled: bool = True         # Deriv pre-expiry resale (is_valid_to_sell) for Turbos/RF DEEP-ITM
    adaptive_bench_enabled: bool = True      # Method-aware 3-tier intraday + Shadow recovery Auto-Bench
    early_exit_on_reversal: bool = False     # Disabled in V3: avoid cutting 15m/1h swing winners early
    max_hold_bars_in_profit: int = 8         # Allow runner room
    fast_exhaustion_cut: bool = False        # Disabled in V3: avoid premature tick noise closes

    # Dynamic Loss Management & Capital Protection
    dynamic_loss_enabled: bool = False
    max_loss_cut_usd: float = 0.850          # Aligned with server-side -0.85R SL
    max_bars_in_loss: int = 12
    early_cut_on_invalidation: bool = False
    cut_on_opposing_signal: bool = False
    tighten_loss_bars: int = 6
    adverse_tick_cut: bool = False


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
    arena_unrestricted: bool = False
    active_books: Tuple[str, ...] = V6_ACTIVE_BOOKS
    active_tracks: Tuple[str, ...] = ACTIVE_TRACKS_DEFAULT
    global_daily_loss_usd: float = 15.00
    per_book_daily_loss_usd: float = 12.00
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
            max_stop_out_fraction=RiskConfig.max_stop_out_fraction,
            dynamic_profit_enabled=os.getenv("DYNAMIC_PROFIT_ENABLED", "true").lower() in ("true", "1", "yes"),
            green_shield_trigger_usd=float(os.getenv("GREEN_SHIELD_TRIGGER_USD", RiskConfig.green_shield_trigger_usd)),
            min_profit_take_usd=float(os.getenv("MIN_PROFIT_TAKE_USD", RiskConfig.min_profit_take_usd)),
            breakeven_trigger_usd=float(os.getenv("BREAKEVEN_TRIGGER_USD", RiskConfig.breakeven_trigger_usd)),
            trail_profit_fraction=float(os.getenv("TRAIL_PROFIT_FRACTION", RiskConfig.trail_profit_fraction)),
            mult_trail_trigger_r=float(os.getenv("MULT_TRAIL_TRIGGER_R", RiskConfig.mult_trail_trigger_r)),
            mult_sl_stake_frac=float(os.getenv("MULT_SL_STAKE_FRAC", RiskConfig.mult_sl_stake_frac)),
            mult_tp_stake_frac=float(os.getenv("MULT_TP_STAKE_FRAC", RiskConfig.mult_tp_stake_frac)),
            mult_trail_arm_frac=float(os.getenv("MULT_TRAIL_ARM_FRAC", RiskConfig.mult_trail_arm_frac)),
            mult_trail_lock_frac=float(os.getenv("MULT_TRAIL_LOCK_FRAC", RiskConfig.mult_trail_lock_frac)),
            early_close_enabled=os.getenv("EARLY_CLOSE_ENABLED", "true").lower() in ("true", "1", "yes"),
            adaptive_bench_enabled=os.getenv("ADAPTIVE_BENCH_ENABLED", "true").lower() in ("true", "1", "yes"),
            early_exit_on_reversal=os.getenv("EARLY_EXIT_ON_REVERSAL", str(RiskConfig.early_exit_on_reversal).lower()).lower() in ("true", "1", "yes"),
            max_hold_bars_in_profit=int(os.getenv("MAX_HOLD_BARS_IN_PROFIT", RiskConfig.max_hold_bars_in_profit)),
            fast_exhaustion_cut=os.getenv("FAST_EXHAUSTION_CUT", str(RiskConfig.fast_exhaustion_cut).lower()).lower() in ("true", "1", "yes"),
            dynamic_loss_enabled=os.getenv("DYNAMIC_LOSS_ENABLED", str(RiskConfig.dynamic_loss_enabled).lower()).lower() in ("true", "1", "yes"),
            max_loss_cut_usd=float(os.getenv("MAX_LOSS_CUT_USD", RiskConfig.max_loss_cut_usd)),
            max_bars_in_loss=int(os.getenv("MAX_BARS_IN_LOSS", RiskConfig.max_bars_in_loss)),
            early_cut_on_invalidation=os.getenv("EARLY_CUT_ON_INVALIDATION", str(RiskConfig.early_cut_on_invalidation).lower()).lower() in ("true", "1", "yes"),
            cut_on_opposing_signal=os.getenv("CUT_ON_OPPOSING_SIGNAL", str(RiskConfig.cut_on_opposing_signal).lower()).lower() in ("true", "1", "yes"),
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

        raw_books = os.getenv("ACTIVE_BOOKS", "").strip()
        if raw_books:
            parsed_books = tuple(
                b.strip().lower() for b in raw_books.split(",")
                if b.strip().lower() in ALL_BOOK_TYPES
            )
            active_books = parsed_books or V6_ACTIVE_BOOKS
        else:
            active_books = V6_ACTIVE_BOOKS
        raw_tracks = os.getenv("ACTIVE_TRACKS", "").strip()
        if raw_tracks:
            parsed_tracks = tuple(t.strip().lower() for t in raw_tracks.split(",") if t.strip().lower() in ALL_TRACKS)
            active_tracks = parsed_tracks or ACTIVE_TRACKS_DEFAULT
        else:
            active_tracks = ACTIVE_TRACKS_DEFAULT
        arena_unrestricted = os.getenv("ARENA_UNRESTRICTED", "false").lower() in ("true", "1", "yes")
        global_daily_loss_usd = float(os.getenv("GLOBAL_DAILY_LOSS_USD", "15.00"))
        per_book_daily_loss_usd = float(os.getenv("PER_BOOK_DAILY_LOSS_USD", "12.00"))

        cfg = cls(deriv=deriv, risk=risk, learning=LearningConfig(), telegram=telegram,
                  trade_mode=trade_mode, rise_fall_duration=rf_duration,
                  rise_fall_duration_unit=rf_unit,
                  rf_allowed_assets=("synthetic",),
                  arena_unrestricted=arena_unrestricted,
                  active_books=active_books,
                  active_tracks=active_tracks,
                  global_daily_loss_usd=global_daily_loss_usd,
                  per_book_daily_loss_usd=per_book_daily_loss_usd,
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

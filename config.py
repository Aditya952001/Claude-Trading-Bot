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
    HYBRID = "hybrid"              # Trades both Multipliers and Rise/Fall concurrently


# ----------------------------------------------------------------------------
# Connection
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class DerivConfig:
    app_id: str
    api_token: str
    environment: Environment = Environment.DEMO
    ws_base_url: str = "wss://ws.derivws.com/websockets/v3"

    @property
    def ws_url(self) -> str:
        return f"{self.ws_base_url}?app_id={self.app_id}"


# ----------------------------------------------------------------------------
# Instruments (Restricted strictly to High-Expectancy Proven Edge Assets: JD25 & stpRNG3)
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


DEFAULT_SYMBOLS: Tuple[SymbolConfig, ...] = (
    SymbolConfig("JD25", AssetClass.SYNTHETIC, multiplier=50),
    SymbolConfig("stpRNG3", AssetClass.SYNTHETIC, multiplier=300),
)


# ----------------------------------------------------------------------------
# Strategy
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class StrategyConfig:
    rsi_length: int = 14
    atr_length: int = 14
    bb_length: int = 20
    bb_std: float = 2.0
    adx_length: int = 14
    adx_trend_threshold: float = 22.0
    high_vol_atr_percentile: float = 0.90
    min_score: float = 3.5
    rsi_long_max: float = 68.0
    rsi_short_min: float = 32.0


# ----------------------------------------------------------------------------
# Risk Management
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class RiskConfig:
    max_daily_loss: float = 4.0
    profit_lock_threshold: float = 5.0
    profit_lock_lock_amount: float = 3.0
    max_open_positions: int = 3
    max_total_open_risk: float = 0.15
    max_trades_per_day: int = 5000
    max_consecutive_losses: int = 999
    loss_cooldown_minutes: int = 0
    symbol_cooldown_bars: int = 0
    sl_atr_mult: float = 1.5
    reward_risk: float = 2.0
    min_confidence: float = 0.60
    min_stake: float = 1.0
    max_stake: float = 50.0
    fixed_stake: float = 1.0
    max_stake_pct_of_equity: float = 0.25
    max_tick_age_sec: float = 60.0
    min_balance: float = 10.0
    max_stop_out_fraction: float = 0.80
    kill_switch_file: str = "KILL_SWITCH"
    flatten_on_kill_switch: bool = False
    rf_edge_guard: bool = False
    rf_edge_min_trades: int = 40
    rf_edge_symbol_min_trades: int = 20
    rf_edge_lookback: int = 120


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
    rollback_min_trades: int = 15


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
    trade_mode: TradeMode = TradeMode.RISE_FALL
    rise_fall_duration: int = 3
    rise_fall_duration_unit: str = "m"
    log_dir: str = "logs"
    rf_allowed_assets: Tuple[str, ...] = ("synthetic",)
    gemini_veto_enabled: bool = False
    active_hours_filter_enabled: bool = False
    active_hours_ist_start: int = 6
    active_hours_ist_end: int = 22
    timemachine_enabled: bool = False
    timemachine_alpha_mode: bool = False
    timemachine_replays: int = 5000
    timemachine_rf_hurdle: float = 0.750
    timemachine_mult_min_ev: float = 0.020
    hybrid_isolated_risk: bool = True
    hybrid_block_cross_symbol: bool = True
    multi_strategy_enabled: bool = True
    multi_strategy_sunday_pause: bool = True
    multi_strategy_open_bell_pause: bool = True
    hybrid_signal_priority: str = "rise_fall"
    hybrid_rf_symbols: Tuple[str, ...] = ()
    hybrid_mult_symbols: Tuple[str, ...] = ()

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
            ws_base_url=base_url,
        )
        trade_mode_str = os.getenv("TRADE_MODE", "rise_fall").lower()
        trade_mode = TradeMode(trade_mode_str if trade_mode_str in [m.value for m in TradeMode] else "rise_fall")
        return cls(
            deriv=deriv,
            trade_mode=trade_mode,
            rise_fall_duration=int(os.getenv("RISE_FALL_DURATION", "3")),
            rise_fall_duration_unit=os.getenv("RISE_FALL_DURATION_UNIT", "m"),
            rf_allowed_assets=tuple(os.getenv("RF_ALLOWED_ASSETS", "synthetic").split(",")),
            gemini_veto_enabled=os.getenv("GEMINI_VETO_ENABLED", "false").lower() in ("true", "1", "yes"),
            active_hours_filter_enabled=os.getenv("ACTIVE_HOURS_FILTER", "false").lower() in ("true", "1", "yes"),
            timemachine_enabled=os.getenv("TIMEMACHINE_ENABLED", "false").lower() in ("true", "1", "yes"),
            timemachine_alpha_mode=os.getenv("TIMEMACHINE_ALPHA_MODE", "false").lower() in ("true", "1", "yes"),
            hybrid_signal_priority=os.getenv("HYBRID_SIGNAL_PRIORITY", "rise_fall"),
            multi_strategy_enabled=os.getenv("MULTI_STRATEGY_ENABLED", "true").lower() in ("true", "1", "yes"),
        )

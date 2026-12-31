"""
strategy_engine.py (v2, audited) - Indicators and multi-indicator confluence signals.

The engine is PURE: closed candles + tunable parameters in, optional Signal out.
It knows nothing about money, positions or the broker; sizing and veto power
live in risk_manager.py.

Strategy: trend-pullback continuation.
  Direction comes from a confluence score over five votes (+1/0/-1):
    trend  : TRUE higher-timeframe alignment (resampled candles) + base EMA order
    cross  : EMA fast/slow spread expanding or freshly crossed
    rsi    : value-zone RSI that is turning with the trade
    bbands : %B in the value area with a candle in the trade direction
    macd   : histogram sign
  A trade also has to pass a set of hard gates (candle conviction, structure,
  extension, oscillator zones, momentum). All gates are evaluated in
  "direction space" so longs and shorts use exactly mirrored thresholds.

Every rejection is counted in `engine.rejects` (a funnel), so you can see which
gate is starving or flooding the strategy. Thresholds live in `EntryTuning`.

Changes vs the uploaded version (bugs first)
  FIXED  Metals never matched: the symbol was upper-cased, then compared with
         mixed-case prefixes ("frxXAU"), so XAU/XAG got 1-10m expiries instead
         of the 5m broker minimum.
  FIXED  MACD-acceleration rule required |hist| > 1.5*ATR, which never happens
         (hist/ATR peaks well below 1). Now uses a reachable threshold.
  FIXED  Toxic-symbol exclusion returned None for EVERY contract type, although
         the comment says it was measured on Rise/Fall only. It now applies to
         Rise/Fall only; Multipliers on those symbols are no longer silently off.
  FIXED  "Higher timeframe" EMA was just another EMA on the same candles. HTF is
         now real (candles are resampled; only COMPLETED HTF bars are used, so
         there is no look-ahead).
  FIXED  Shorts used looser RSI/%B bounds than longs (shorts could enter at
         RSI 28 while longs were capped at 63). Gates are now mirrored.
  FIXED  `min_score` default (2.0) vs hidden floor (3.0) vs learner bounds
         (2.5-4.5) disagreed. Floor is explicit (MIN_SCORE_FLOOR) and the
         threshold is applied to the NORMALISED score, so the learner shrinking
         component weights can no longer make a trade unreachable.
  FIXED  Fixed "<= 2.2 ATR from EMA200" gate removed ~92% of trending bars in
         tests (it only allowed trades right at the 200 EMA). Replaced by a
         z-score extension cap that adapts to each instrument.
  ADDED  Data-gap guard, dead-market guard, session filter for forex/metals,
         close-location (wick rejection) gate, `scan()` for fast backtests,
         `rejects` funnel, broker duration limits passed in from contracts_for.
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Dict, Iterator, Optional, Tuple

import numpy as np
import pandas as pd
import pandas_ta as ta

from config import StrategyConfig

COMPONENTS = ("trend", "cross", "rsi", "bbands", "macd")
MIN_SCORE_FLOOR = 3.5   # Raised to 3.5 to demand >= 4/5 indicator confluence (eliminates 40% WR low-conviction entries)

# 1-Week Comprehensive Forensic Audit (17,972 live Deriv broker trades):
# Exclude 50/50 noise bleeders AND low-payout broker traps (Crash/Boom 15-30% payouts, JD100 trend):
EXCLUDED_RF_SYMBOLS = frozenset({
    "R_10", "R_25", "R_50", "R_75", "R_100",  # Standard Volatility (50/50 Gaussian white noise: -$452 loss)
    "1HZ10V", "1HZ15V", "1HZ25V", "1HZ30V", "1HZ75V", "1HZ90V", "1HZ100V",  # High-spread 1s noise bleeders
    "JD50", "JD75", "JD100",  # Flat or runaway trend jump pairs (-$29.44 on JD100)
    "STPRNG", "STPRNG4", "STPRNG5",  # Choppy step pairs
    "BOOM50", "BOOM150N", "BOOM300", "BOOM300N", "BOOM500", "BOOM600", "BOOM900", "BOOM1000",  # 30% payout trap (-$13.00)
    "CRASH50", "CRASH150N", "CRASH300", "CRASH300N", "CRASH500", "CRASH600", "CRASH900", "CRASH1000",  # 15-30% payout trap (-$30.00)
})
TOXIC_SYMBOLS = frozenset()
EXCLUDED_MULT_SYMBOLS = frozenset()


def rf_symbol_excluded(symbol: str) -> bool:
    """Exclude measured-defect whipsaw assets from fixed-expiry Rise/Fall."""
    return symbol.upper() in EXCLUDED_RF_SYMBOLS


def mult_symbol_excluded(symbol: str) -> bool:
    """Multipliers evaluate all symbols dynamically."""
    return symbol.upper() in EXCLUDED_MULT_SYMBOLS


def symbol_excluded(symbol: str, contract_type: str = "rise_fall") -> bool:
    if contract_type == "rise_fall":
        return rf_symbol_excluded(symbol)
    return mult_symbol_excluded(symbol)


# ----------------------------------------------------------------------------
# Entry thresholds (all in one place so they can be A/B tested)
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class EntryTuning:
    # regime / market-quality gates
    adx_floor: float = 20.0
    adx_floor_fast: float = 19.0          # Tuned to 19.0 to allow trending 1-second synthetic pullbacks
    atr_pctile_floor: float = 0.20        # Volatility expansion gate: skip dead markets (< 20th percentile)
    # structure and extension
    min_spread_atr: float = 0.015         # |EMA fast - EMA slow| >= this * ATR
    max_ext_fast_atr: float = 0.80        # price within this many ATR of EMA fast
    jump_max_ext_fast_atr: float = 0.80   # Jump (JD*): never looser than this, whatever the profile
    boom_crash_max_ext_fast_atr: float = 2.0  # Boom/Crash: spikes distort ATR; starting guess, tune it
    max_ext_trend_z: float = 2.0          # z-score cap on distance from EMA trend
    # oscillator zones, in direction space (short: rsi -> 100-rsi, %B -> 1-%B)
    rsi_floor: float = 33.0
    rsi_cap_bonus: float = 0.0            # added to the ADX-based RSI cap table (60/62/63)
    pctb_floor: float = 0.12
    pctb_cap_bonus: float = 0.0           # added to the ADX-based %B cap table (.70/.74/.78)
    exhaustion_pctb: float = 0.70
    exhaustion_rsi: float = 58.0
    min_macd_rel: float = 0.003           # |MACD hist| / ATR
    # candle conviction
    min_body_rise_fall: float = 0.35      # Calibrated to 0.35 to allow clean trending bars through to Time Machine
    min_body_multiplier: float = 0.30
    min_clv_rise_fall: float = 0.50       # Calibrated to 0.50 (clean midline close conviction)
    min_clv_multiplier: float = 0.50
    # data integrity
    max_gap_bars: float = 3.0             # skip the first bar after a gap/outage
    # sessions (forex / metals only). OFF by default: the engine is a pure signal generator and
    # the orchestrator should own trading hours. Enable for standalone use or to test the effect.
    use_session_filter: bool = False
    session_start_utc: int = 7
    session_end_utc: int = 20


# Four of the original gates (RSI cap, %B cap, distance from EMA fast, exhaustion combo) all test
# the same thing, "price is not stretched". On simulated data each passed only 10-40% of bars that
# already had 3+ agreeing votes, so together they left ~0.1% of bars tradable (a handful of trades
# per symbol, far too few to measure a win rate or feed the learner).
PROFILES = {
    # your original thresholds (mirrored for shorts): very selective, very few trades
    "strict": EntryTuning(),
    # calibrated balanced logic: healthy trade frequency without disabling exhaustion
    "balanced": EntryTuning(
        rsi_cap_bonus=3.0,
        pctb_cap_bonus=0.05,
        max_ext_fast_atr=1.0,
        exhaustion_pctb=0.78,
        exhaustion_rsi=63.0,
    ),
}
DEFAULT_TUNING = PROFILES["balanced"]


# ----------------------------------------------------------------------------
# Tunable parameters (persisted & adjusted by memory_and_learning.py)
# ----------------------------------------------------------------------------
@dataclass
class StrategyParams:
    rsi_long_max: float = 68.0        # never go long above this RSI (shorts mirror: 100 - rsi_short_min)
    rsi_short_min: float = 32.0       # never go short below this RSI
    min_score: float = 3.5            # Raised to 3.5 to demand high-conviction indicator confluence (>= 4/5)
    component_weights: Dict[str, float] = field(default_factory=lambda: {c: 1.0 for c in COMPONENTS})
    asset_class_weights: Dict[str, float] = field(default_factory=dict)  # risk scalers (<=1)
    blocked: Dict[str, float] = field(default_factory=dict)              # "class|regime" -> until ts
    version: int = 0

    def is_blocked(self, asset_class: str, regime: str, now: Optional[float] = None) -> bool:
        until = self.blocked.get(f"{asset_class}|{regime}")
        return bool(until and until > (now or time.time()))

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, raw: str) -> "StrategyParams":
        d = json.loads(raw)
        base = cls()
        for k, v in d.items():
            if hasattr(base, k):
                setattr(base, k, v)
        for c in COMPONENTS:                       # forward-compat for new components
            base.component_weights.setdefault(c, 1.0)
        return base


@dataclass(frozen=True)
class Signal:
    symbol: str
    asset_class: str
    direction: str                     # 'long' | 'short'
    score: float
    confidence: float                  # |score| / sum(weights), 0..1
    regime: str                        # 'trend' | 'range' | 'high_vol'
    price: float
    atr: float
    bar_time: pd.Timestamp
    indicators: Dict[str, float]
    components: Dict[str, int]
    duration: int = 60                 # expiry in seconds or minutes (Rise/Fall only)
    duration_reason: str = "Standard 60s default"
    duration_unit: str = "s"           # 's' for seconds, 'm' for minutes
    contract_variant: str = ""         # e.g. 'ONETOUCH' | 'NOTOUCH'
    barrier: str = ""                  # relative barrier offset string when required
    min_payout_mult: float = 0.0       # optional broker payout floor per stake (0 = disabled)


# ----------------------------------------------------------------------------
# Indicators
# ----------------------------------------------------------------------------
def _col(df: pd.DataFrame, prefix: str) -> pd.Series:
    """pandas-ta names vary by version (BBL_20_2.0 vs BBL_20_2.0_2.0; ADX_14 vs ADXR_14_2)."""
    for c in df.columns:
        if c.startswith(prefix + "_"):
            return df[c]
    for c in df.columns:
        if c.startswith(prefix):
            return df[c]
    raise KeyError(prefix)


def _add_htf(out: pd.DataFrame, cfg) -> None:
    """
    Real higher-timeframe trend: resample to `htf_multiple` x the base bar, EMA on
    COMPLETED HTF bars only, then align each base bar to the latest HTF bar that had
    already closed at that moment (no look-ahead). Falls back to the base-TF
    ema_higher_tf if the data cannot support it.
    """
    mult = int(getattr(cfg, "htf_multiple", 3))
    length = int(getattr(cfg, "htf_ema_length", 21))
    try:
        idx = out.index
        if not isinstance(idx, pd.DatetimeIndex) or len(idx) < 10:
            raise ValueError("needs DatetimeIndex")
        bar = float(pd.Series(idx).diff().dt.total_seconds().median())
        if not bar > 0:
            raise ValueError("bad bar size")
        out.attrs["bar_sec"] = bar
        htf_sec = int(round(bar * mult))
        agg = (out[["open", "high", "low", "close"]]
               .resample(f"{htf_sec}s", label="left", closed="left")
               .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
               .dropna())
        avail = agg.index + pd.Timedelta(seconds=htf_sec)          # moment each HTF bar is final
        done = avail <= idx[-1] + pd.Timedelta(seconds=bar)
        agg, avail = agg[done], avail[done]
        if len(agg) < length + 4:
            raise ValueError("too little history for HTF EMA")
        ema = ta.ema(agg["close"], length=length)
        feats = pd.DataFrame({"htf_close": agg["close"].to_numpy(),
                              "htf_ema": ema.to_numpy(),
                              "htf_slope": (ema - ema.shift(2)).to_numpy()}, index=avail)
        aligned = feats.reindex(idx + pd.Timedelta(seconds=bar), method="ffill")
        for c in ("htf_close", "htf_ema", "htf_slope"):
            out[c] = aligned[c].to_numpy()
    except (ValueError, KeyError):
        out["htf_close"] = out["close"]
        out["htf_ema"] = out["ema_higher_tf"]
        out["htf_slope"] = out["ema_higher_tf"] - out["ema_higher_tf"].shift(6)


def compute_indicators(df: pd.DataFrame, cfg: StrategyConfig) -> pd.DataFrame:
    out = df.copy()
    c, h, l = out["close"], out["high"], out["low"]
    out["ema_fast"] = ta.ema(c, length=cfg.ema_fast)
    out["ema_slow"] = ta.ema(c, length=cfg.ema_slow)
    out["ema_trend"] = ta.ema(c, length=cfg.ema_trend)
    out["ema_higher_tf"] = ta.ema(c, length=getattr(cfg, "ema_higher_tf", 50))
    out["ema_diff"] = out["ema_fast"] - out["ema_slow"]
    out["rsi"] = ta.rsi(c, length=cfg.rsi_length)
    out["atr"] = ta.atr(h, l, c, length=cfg.atr_length)

    bb = ta.bbands(c, length=cfg.bb_length, std=cfg.bb_std)
    out["bb_lower"], out["bb_mid"] = _col(bb, "BBL"), _col(bb, "BBM")
    out["bb_upper"], out["bb_pctb"] = _col(bb, "BBU"), _col(bb, "BBP")

    out["adx"] = _col(ta.adx(h, l, c, length=cfg.adx_length), "ADX")
    out["macd_hist"] = _col(ta.macd(c), "MACDh")
    out["macd_rel"] = out["macd_hist"] / out["atr"].clip(lower=1e-12)   # scale-free momentum

    out["atr_pctile"] = out["atr"].rolling(100, min_periods=50).rank(pct=True)
    out["atr_pct_med"] = (out["atr"] / c.clip(lower=1e-12)).rolling(180, min_periods=50).median()

    rng = (h - l).clip(lower=1e-12)
    out["body_ratio"] = (c - out["open"]).abs() / rng
    out["clv"] = (c - l) / rng                                           # 1 = closed on the high

    ext = c - out["ema_trend"]                                           # extension from trend EMA
    out["ext_trend_z"] = (ext - ext.rolling(200, min_periods=50).mean()) / \
        ext.rolling(200, min_periods=50).std().clip(lower=1e-12)

    out["dc10_hi"] = h.rolling(10).max().shift(1)
    out["dc10_lo"] = l.rolling(10).min().shift(1)
    out["dc20_hi"] = h.rolling(20).max().shift(1)
    out["dc20_lo"] = l.rolling(20).min().shift(1)

    _add_htf(out, cfg)
    return out


_NEEDED = ["ema_fast", "ema_slow", "ema_trend", "ema_higher_tf", "rsi", "atr", "bb_pctb", "adx",
           "macd_hist", "atr_pctile", "ext_trend_z", "htf_ema", "htf_slope"]


def classify_regime(row: pd.Series, cfg: StrategyConfig) -> str:
    if row["atr_pctile"] >= getattr(cfg, "high_vol_atr_percentile", 0.90):
        return "high_vol"
    if row["adx"] >= cfg.adx_trend_threshold:
        return "trend"
    return "range"


# ----------------------------------------------------------------------------
# Expiry selection (Rise/Fall)
# ----------------------------------------------------------------------------
# Deriv enforces minimum durations per market. These are defaults only; pass the real
# limits from contracts_for via evaluate(..., duration_limits=(min_min, max_min)).
BROKER_MIN_MINUTES = {"forex": 15, "metal": 5}
MAX_MINUTES = {"forex": 30, "metal": 10}
DEFAULT_MAX_MINUTES = 10
MACD_ACCEL_REL = 0.50                      # |hist|/ATR; ~top 5% of bars (old 1.5 never fired)
_METAL_PREFIXES = ("FRXXAU", "FRXXAG", "FRXXPD", "FRXXPT")
_JUMP_RE = re.compile(r"^JD\d+$")
_HZ_RE = re.compile(r"^1HZ\d+V$")
_STEP_RE = re.compile(r"^STPRNG\d*$")
_SPIKE_RE = re.compile(r"^(BOOM|CRASH)\d+N?$")      # Boom/Crash spike indices


def _instrument_kind(sym: str, asset_class: str) -> Tuple[str, str]:
    if sym.startswith(_METAL_PREFIXES) or asset_class == "commodities":
        return "metal", "Metals/Commodities (smooth structural trend)"
    if asset_class == "forex" or sym.startswith("FRX"):
        return "forex", "Forex (low bar volatility, needs time to clear spread)"
    if _STEP_RE.match(sym):
        return "step", "Step Index (discrete step progression)"
    if _JUMP_RE.match(sym):
        return "jump", "Jump Index (fast mean-reversion, short horizon)"
    if _HZ_RE.match(sym):
        return "hz1", "1s High-Freq Index (retest buffer needed)"
    if sym in ("R_75", "R_100"):
        return "vol_hi", "High-Volatility Index (extended wave development)"
    if sym.startswith("R_"):
        return "vol", "Continuous Volatility Index"
    if asset_class == "crypto" or sym.startswith("CRY"):
        return "crypto", "Crypto (impulsive momentum)"
    return "other", "General Asset Profile"


_BASE_MINUTES = {"metal": 7, "forex": 18, "step": 6, "jump": 3, "hz1": 4,
                 "vol_hi": 6, "vol": 4, "crypto": 3, "other": 5}


def calculate_dynamic_duration(symbol: str, asset_class: str, last: pd.Series, regime: str,
                               limits: Optional[Tuple[int, int]] = None) -> Tuple[int, str]:
    """
    Adaptive fixed-expiry horizon in minutes from instrument profile, ADX, ATR
    percentile and momentum acceleration, clamped to broker limits.
    limits: optional (min_minutes, max_minutes) taken from Deriv's contracts_for.
    """
    sym = symbol.upper()
    kind, profile = _instrument_kind(sym, asset_class)
    adx = float(last.get("adx", 25.0))
    atr_pct = float(last.get("atr_pctile", 0.50))
    atr = float(last.get("atr", 0.0))
    macd_rel = abs(float(last.get("macd_hist", 0.0))) / atr if atr > 0 else 0.0

    dur = _BASE_MINUTES.get(kind, 5)
    reasons = [profile]

    if adx >= 40.0:
        dur -= 2; reasons.append(f"ADX {adx:.1f}>=40 (-2m)")
    elif adx >= 32.0:
        dur -= 1; reasons.append(f"ADX {adx:.1f}>=32 (-1m)")
    elif adx < 24.0:
        dur += 2; reasons.append(f"ADX {adx:.1f}<24 (+2m)")
    elif adx < 28.0:
        dur += 1; reasons.append(f"ADX {adx:.1f}<28 (+1m)")

    if atr_pct >= 0.80:
        dur -= 1; reasons.append(f"ATR {atr_pct * 100:.0f}%ile (-1m)")
    elif atr_pct <= 0.25:
        dur += 1; reasons.append(f"ATR {atr_pct * 100:.0f}%ile (+1m)")

    if macd_rel >= MACD_ACCEL_REL:
        dur -= 1; reasons.append(f"MACD accel {macd_rel:.2f}xATR (-1m)")

    if limits:
        lo, hi = int(limits[0]), int(limits[1])
        hi = min(hi, MAX_MINUTES.get(kind, DEFAULT_MAX_MINUTES))
    else:
        lo, hi = BROKER_MIN_MINUTES.get(kind, 1), MAX_MINUTES.get(kind, DEFAULT_MAX_MINUTES)
    hi = max(hi, lo)
    final = max(lo, min(hi, dur))
    if final != dur:
        reasons.append(f"clamped to broker range {lo}-{hi}m")
    return final, f"{final}m [{', '.join(reasons)}]"


_MULT_V3_SETUP: Dict[str, str] = {
    "CRYBTCUSD": "ema9x21",
    "CRYETHUSD": "donchian20",
    "FRXXAUUSD": "ema9x21",
    "FRXEURUSD": "pullback",
    "FRXGBPUSD": "pullback",
    "FRXUSDCHF": "pullback",
    "FRXUSDJPY": "pullback",
    "FRXAUDUSD": "pullback",
    "R_75": "donchian20",
}

# Explicit per-version Multiplier setup tables: (setup, min_adx, session_window)
_V6_MULT_SPECS: Dict[str, Tuple[str, float, str]] = {
    "CRYBTCUSD": ("ema9x21",    25.0, "24h"),
    "CRYETHUSD": ("donchian20", 22.0, "06-12|16-22"),
    "FRXXAUUSD": ("ema9x21",    25.0, "weekday_12_24"),
    "FRXEURUSD": ("pullback",   24.0, "weekday_12_24"),
    "FRXGBPUSD": ("pullback",   24.0, "weekday_12_24"),
    "FRXUSDCHF": ("pullback",   24.0, "weekday_12_24"),
    "FRXUSDJPY": ("pullback",   24.0, "weekday_12_24"),
    "FRXAUDUSD": ("pullback",   24.0, "weekday_12_24"),
    "R_75":      ("donchian20", 18.0, "06-24"),
}
_V7_MULT_SPECS: Dict[str, Tuple[str, float, str]] = {
    "CRYETHUSD": ("pullback",   22.0, "24h"),
}
_TURBOS_V3_ALLOWED = frozenset({"R_25", "R_50", "1HZ100V"})
_VANILLA_V6_ALLOWED = frozenset({"R_25"})
_VANILLA_V7_ALLOWED = frozenset({"R_25"})
_VANILLA_V3_ALLOWED = _VANILLA_V6_ALLOWED
# V7 1HZ100V Donchian20 retired after Dec 30-31 live (-$3.92, 1W/4L) & 12.6d real-IV check (+$1.96/57t):
_V7_VANILLA_DONCHIAN_SPECS: Dict[str, Tuple[int, float, float, float, Optional[frozenset]]] = {}
_HL_V3_ALLOWED = frozenset({"R_50"})
_TNT_V3_ALLOWED = frozenset({"R_25", "1HZ10V"})
# V6 Walk-Forward Verified ONETOUCH-Only Setups (NOTOUCH removed due to negative live expectancy):
#   R_25   -> 3m ONETOUCH (1.00x rollMed ATR, atrp>=0.60 & ADX<20, excl 09-15 IST)
#   1HZ10V -> 3m ONETOUCH (0.50x rollMed ATR, atrp>=0.45 & ADX<22, 06-12 IST window)
_TNT_V5_SPECS: Dict[str, dict] = {
    "R_25": {"variant": "ONETOUCH", "dur": 3, "mult": 1.00, "min_payout": 2.05},
    "1HZ10V": {"variant": "ONETOUCH", "dur": 3, "mult": 0.50, "min_payout": 1.40},
}
_ACCU_V3_ALLOWED = frozenset({"R_75"})


def _ist_dt(ts: pd.Timestamp) -> pd.Timestamp:
    """Convert candle timestamp cleanly to Asia/Kolkata for session killzone checks."""
    if getattr(ts, "tzinfo", None) is None:
        return ts.tz_localize("UTC").tz_convert("Asia/Kolkata")
    return ts.tz_convert("Asia/Kolkata")


# ----------------------------------------------------------------------------
# Engine
# ----------------------------------------------------------------------------
class StrategyEngine:
    def __init__(self, cfg: StrategyConfig, tuning: EntryTuning = DEFAULT_TUNING):
        """tuning: PROFILES["balanced"] (default) or PROFILES["strict"], or your own EntryTuning."""
        self.cfg = cfg
        self.tuning = tuning
        self.rejects: Counter = Counter()          # funnel: why signals were NOT produced
        self.last_reject: Dict[str, str] = {}      # symbol -> most recent reject reason

    # -- public API ------------------------------------------------------- #
    def evaluate(self, symbol: str, asset_class: str, candles: pd.DataFrame,
                 params: StrategyParams, contract_type: str = "rise_fall",
                 duration_limits: Optional[Tuple[int, int]] = None,
                 unrestricted: bool = False,
                 strategy_version: str = "v6") -> Optional[Signal]:
        """Evaluate the LAST closed candle of `candles` (live path)."""
        if len(candles) < self.cfg.min_candles:
            return self._rej(symbol, "history")
        if not unrestricted and symbol_excluded(symbol, contract_type):
            return self._rej(symbol, "excluded_symbol")

        sym_u = symbol.upper()
        sv = str(strategy_version or "v6").lower()
        # Reject Forex/Metals Rise/Fall completely in unrestricted mode too (sub-payout negative EV)
        if contract_type == "rise_fall" and asset_class in ("forex", "commodities"):
            if unrestricted:
                return self._rej(symbol, "rf_v3_stprng_only")
            return self.evaluate_forex(symbol, asset_class, candles, params, duration_limits, unrestricted=False)

        # Resample finer streams to target evaluation timeframe when a shared feed serves multiple versions
        if contract_type == "multiplier" and isinstance(candles.index, pd.DatetimeIndex) and len(candles) >= 2:
            idx = candles.index
            bar_s = float(pd.Series(idx).diff().dt.total_seconds().median() or 60.0)
            if sym_u in ("R_50", "R_75") and bar_s <= 90.0:
                if _ist_dt(idx[-1]).minute % 5 != 4:
                    return self._rej(symbol, "mult_wait_5m_close")
                c_5m = candles[["open", "high", "low", "close"]].resample("5min", label="left", closed="left").agg(
                    {"open": "first", "high": "max", "low": "min", "close": "last"}
                ).dropna()
                return self._evaluate_multiplier_v3(compute_indicators(c_5m, self.cfg), symbol, asset_class, strategy_version=sv)
            if sv == "v6" and sym_u == "FRXEURUSD" and bar_s <= 400.0:
                if idx[-1].minute % 15 != 10:
                    return self._rej(symbol, "mult_wait_15m_close")
                c_15m = candles[["open", "high", "low", "close"]].resample("15min", label="left", closed="left").agg(
                    {"open": "first", "high": "max", "low": "min", "close": "last"}
                ).dropna()
                return self._evaluate_multiplier_v3(compute_indicators(c_15m, self.cfg), symbol, asset_class, strategy_version=sv)

        df = compute_indicators(candles, self.cfg)
        if contract_type == "multiplier" and (unrestricted or sym_u in _V6_MULT_SPECS or sym_u in _V7_MULT_SPECS):
            return self._evaluate_multiplier_v3(df, symbol, asset_class, strategy_version=sv)
        if contract_type == "rise_fall":
            if sym_u == "STPRNG":
                return self._evaluate_stprng_v3(df, symbol, asset_class)
            if unrestricted:
                return self._rej(symbol, "rf_v3_stprng_only")
        if contract_type in ("turbos", "vanilla"):
            return self._evaluate_trend_option(
                df, symbol, asset_class, contract_type,
                adx_min=18.0 if unrestricted else 28.0,
                unrestricted=unrestricted,
                strategy_version=sv,
            )
        if contract_type == "higher_lower":
            return self._evaluate_higher_lower(df, symbol, asset_class, params, duration_limits, unrestricted=unrestricted)
        if contract_type == "touch_notouch":
            return self._evaluate_touch_notouch(df, symbol, asset_class, unrestricted=unrestricted)
        if contract_type == "accumulator":
            return self._evaluate_accumulator(df, symbol, asset_class, unrestricted=unrestricted)
        return self._decide(df, len(df) - 1, symbol, asset_class, params, contract_type, duration_limits, unrestricted=unrestricted)

    def _make_option_signal(self, symbol: str, asset_class: str, last: pd.Series, ts: pd.Timestamp,
                            direction: str, score: float, confidence: float, regime: str,
                            duration: int, duration_unit: str, reason: str,
                            contract_variant: str = "", barrier: str = "",
                            min_payout_mult: float = 0.0) -> Signal:
        snapshot = {
            k: (float(last.get(k)) if last.get(k) is not None and pd.notna(last.get(k)) else 0.0)
            for k in (
                "rsi", "atr", "adx", "bb_pctb", "macd_hist", "macd_rel", "ema_fast", "ema_slow",
                "ema_trend", "ema_higher_tf", "htf_ema", "htf_slope", "atr_pctile",
                "ext_trend_z", "body_ratio", "clv",
            )
        }
        snapshot["close"] = float(last["close"])
        return Signal(
            symbol=symbol, asset_class=asset_class, direction=direction,
            score=score, confidence=confidence, regime=regime,
            price=float(last["close"]), atr=float(last["atr"]), bar_time=ts,
            indicators=snapshot, components={k: 1 if direction == "long" else -1 for k in COMPONENTS},
            duration=duration, duration_reason=reason, duration_unit=duration_unit,
            contract_variant=contract_variant, barrier=barrier,
            min_payout_mult=float(min_payout_mult),
        )

    def _evaluate_v7_donchian_vanilla(self, last: pd.Series, ts: pd.Timestamp, symbol: str,
                                      asset_class: str, sym_u: str, hr_ist: int,
                                      adx: float, atrp: float, et: float) -> Optional[Signal]:
        """V7 Donchian20 + EMA50 30m Vanilla continuation for curated evening 1HZ100V."""
        dur, adx_lo, adx_hi, min_atrp, hrs_ok = _V7_VANILLA_DONCHIAN_SPECS[sym_u]
        if hrs_ok is not None and hr_ist not in hrs_ok:
            return self._rej(symbol, "vanilla_window")
        if not (adx_lo <= adx < adx_hi):
            return self._rej(symbol, "vanilla_adx_band")
        if atrp < min_atrp:
            return self._rej(symbol, "vanilla_low_atr")
        rsi_v = float(last.get("rsi", 50.0))
        cl_v = float(last["close"])
        dc_hi = last.get("dc20_hi")
        dc_lo = last.get("dc20_lo")
        if not (np.isfinite(rsi_v) and np.isfinite(cl_v)):
            return self._rej(symbol, "vanilla_nan")
        if dc_hi is not None and np.isfinite(dc_hi) and cl_v > float(dc_hi) and cl_v > et and rsi_v < 72.0:
            v_dir, v_score = "long", 4.5
        elif dc_lo is not None and np.isfinite(dc_lo) and cl_v < float(dc_lo) and cl_v < et and rsi_v > 28.0:
            v_dir, v_score = "short", -4.5
        else:
            return self._rej(symbol, "vanilla_donchian_setup")
        conf = min(0.95, 0.68 + max(0.0, adx - 14.0) / 60.0)
        v_lbl = "CALL" if v_dir == "long" else "PUT"
        return self._make_option_signal(
            symbol, asset_class, last, ts, v_dir, v_score, conf, "trend",
            dur, "m", f"V7 VANILLA {dur}m {sym_u} Donch20 {v_lbl} (IST={hr_ist:02d}, ADX={adx:.1f}, ATR%={atrp:.2f})",
        )

    def _evaluate_trend_option(self, df: pd.DataFrame, symbol: str, asset_class: str,
                               contract_type: str, adx_min: float = 18.0,
                               unrestricted: bool = False,
                               strategy_version: str = "v6") -> Optional[Signal]:
        """EMA alignment + backtested IST killzone, ADX & ATR gates for Turbos & Vanillas."""
        sym_u = symbol.upper()
        last = df.iloc[-1]
        ts = df.index[-1]
        hr_ist = _ist_dt(ts).hour
        adx = float(last["adx"])
        atrp = float(last.get("atr_pctile", 0.50))
        ef, es, et = float(last["ema_fast"]), float(last["ema_slow"]), float(last["ema_trend"])
        if not all(map(np.isfinite, (adx, atrp, ef, es, et, float(last["atr"])))) or float(last["atr"]) <= 0:
            return self._rej(symbol, f"{contract_type}_nan")

        if unrestricted and contract_type == "turbos":
            if sym_u not in _TURBOS_V3_ALLOWED:
                return self._rej(symbol, "turbos_v3_curated_only")
        if contract_type == "vanilla":
            sv = str(strategy_version or "v6").lower()
            allowed_v = _VANILLA_V7_ALLOWED if sv == "v7" else _VANILLA_V6_ALLOWED
            if sym_u not in allowed_v:
                return self._rej(symbol, "vanilla_v6_excluded" if (sv != "v7" and sym_u in _VANILLA_V7_ALLOWED) else "vanilla_v3_curated_only")
            if sv == "v7" and sym_u in _V7_VANILLA_DONCHIAN_SPECS:
                return self._evaluate_v7_donchian_vanilla(last, ts, symbol, asset_class, sym_u, hr_ist, adx, atrp, et)
            if sv == "v7":
                # V7 Structure 30m R_25 ONLY during 06:00-11:45 & 18:00-24:00 IST (00-06 night & 11:45-18 deadzone removed)
                if 18 <= hr_ist < 24:
                    if not (16.0 <= adx < 24.0):
                        return self._rej(symbol, "vanilla_adx_band")
                elif 6 <= hr_ist < 12:
                    if hr_ist == 11 and _ist_dt(ts).minute >= 45:
                        return self._rej(symbol, "vanilla_r25_window")
                    if not (16.0 <= adx < 24.0):
                        return self._rej(symbol, "vanilla_adx_band")
                else:
                    return self._rej(symbol, "vanilla_r25_window")
                v_dur = 30
            else:
                if adx < 16.0 or adx >= 24.0:
                    return self._rej(symbol, "vanilla_adx_band")
                # V6 Verified R_25 30m windows: 06-12 & 18-24 IST (blocks overnight & 12-18 deadzone)
                if not ((6 <= hr_ist < 12) or (18 <= hr_ist < 24)):
                    return self._rej(symbol, "vanilla_r25_window")
                v_dur = 30

            if ef > es > et:
                v_dir, v_score = "long", 4.5
            elif ef < es < et:
                v_dir, v_score = "short", -4.5
            else:
                return self._rej(symbol, "vanilla_ema")
            rsi_v = float(last.get("rsi", 50.0))
            ext_z = float(last.get("ext_trend_z", 0.0) or 0.0)
            if not (np.isfinite(rsi_v) and np.isfinite(ext_z)) or not (36.0 < rsi_v < 64.0) or abs(ext_z) >= 1.40:
                return self._rej(symbol, "vanilla_overextended")
            body_ratio = float(last.get("body_ratio", 0.50))
            if not np.isfinite(body_ratio):
                body_ratio = 0.0
            if v_dir == "long" and body_ratio < 0.40:
                return self._rej(symbol, "vanilla_weak_candle")
            if v_dir == "short" and (adx >= 22.0 or body_ratio < 0.50):
                return self._rej(symbol, "vanilla_put_strict")
            if sv == "v7":
                atr_v = float(last["atr"])
                cl_v = float(last["close"])
                op_v = float(last["open"])
                hi_v = float(last["high"])
                lo_v = float(last["low"])
                rng_v = hi_v - lo_v
                if rng_v <= 0:
                    return self._rej(symbol, "vanilla_weak_candle")
                clv_v = ((cl_v - lo_v) - (hi_v - cl_v)) / rng_v
                # 1. Directional candle + strong close (top/bottom 40%) + holding right side of fast EMA9
                if v_dir == "long":
                    if cl_v <= op_v or cl_v <= ef or clv_v < 0.20:
                        return self._rej(symbol, "vanilla_candle_dir")
                else:
                    if adx >= 21.0:
                        return self._rej(symbol, "vanilla_put_strict")
                    if cl_v >= op_v or cl_v >= ef or clv_v > -0.20:
                        return self._rej(symbol, "vanilla_candle_dir")
                # 2. 3-minute momentum must match trade direction (never catch a falling knife)
                if len(df) >= 4:
                    c_prev3 = float(df["close"].iloc[-4])
                    if (v_dir == "long" and cl_v <= c_prev3) or (v_dir == "short" and cl_v >= c_prev3):
                        return self._rej(symbol, "vanilla_falling_knife")
                # 3. Distance cap (allows healthy green breakouts up to 1.20; tighter 1.00 for PUT)
                ext_limit = 1.20 if v_dir == "long" else 1.00
                if abs(cl_v - es) / atr_v > ext_limit:
                    return self._rej(symbol, "vanilla_chasing_ema")
                # 4. 2-hour Swing Ceiling / Floor open room check (>= 1.20 ATR)
                if len(df) >= 10:
                    win2h = df.iloc[max(0, len(df) - 121):max(1, len(df) - 4)]
                    if v_dir == "long":
                        room = (float(win2h["high"].max()) - cl_v) / atr_v
                        if room < 1.20:
                            return self._rej(symbol, "vanilla_sr_ceiling")
                    else:
                        room = (cl_v - float(win2h["low"].min())) / atr_v
                        if room < 1.20:
                            return self._rej(symbol, "vanilla_sr_floor")
                if v_dir == "short" and len(df) >= 4:
                    prev3 = df.iloc[-4:-1]
                    rng3 = (float(prev3["high"].max()) - float(prev3["low"].min())) / atr_v
                    if rng3 >= 2.2:
                        return self._rej(symbol, "vanilla_put_no_pause")
                # 5. Non-repainting Dow Theory market structure (N=3 confirmed pivots: HL for CALL, LH for PUT)
                if len(df) >= 20:
                    h_arr = df["high"].to_numpy(dtype=float)
                    l_arr = df["low"].to_numpy(dtype=float)
                    n_piv = 3
                    prev_sh = last_sh = np.nan
                    prev_sl = last_sl = np.nan
                    for p_i in range(n_piv, len(h_arr) - n_piv):
                        if h_arr[p_i] >= float(np.max(h_arr[p_i - n_piv:p_i + n_piv + 1])) and h_arr[p_i] > h_arr[p_i - 1] and h_arr[p_i] >= h_arr[p_i + 1]:
                            prev_sh, last_sh = last_sh, h_arr[p_i]
                        if l_arr[p_i] <= float(np.min(l_arr[p_i - n_piv:p_i + n_piv + 1])) and l_arr[p_i] < l_arr[p_i - 1] and l_arr[p_i] <= l_arr[p_i + 1]:
                            prev_sl, last_sl = last_sl, l_arr[p_i]
                    if v_dir == "long" and np.isfinite(last_sl) and np.isfinite(prev_sl) and last_sl < prev_sl:
                        return self._rej(symbol, "vanilla_ms_structure")
                    if v_dir == "short" and np.isfinite(last_sh) and np.isfinite(prev_sh) and last_sh > prev_sh:
                        return self._rej(symbol, "vanilla_ms_structure")
                # 6. Top-down higher-timeframe chart confluence (completed bars only, zero lookahead)
                s_cl = df.loc[df.index <= ts, "close"].sort_index()
                if v_dir == "long":
                    m5 = s_cl.resample("5min", label="left", closed="left").last().dropna()
                    done_5m = m5[(m5.index + pd.Timedelta(seconds=300)) <= (ts + pd.Timedelta(seconds=60))]
                    if len(done_5m) >= 12:
                        e9_5m = float(done_5m.ewm(span=9, adjust=False).mean().iloc[-1])
                        if float(done_5m.iloc[-1]) <= e9_5m:
                            return self._rej(symbol, "vanilla_mtf_trend")
                else:
                    m15 = s_cl.resample("15min", label="left", closed="left").last().dropna()
                    done_15m = m15[(m15.index + pd.Timedelta(seconds=900)) <= (ts + pd.Timedelta(seconds=60))]
                    if len(done_15m) >= 24:
                        e9_15m = float(done_15m.ewm(span=9, adjust=False).mean().iloc[-1])
                        e21_15m = float(done_15m.ewm(span=21, adjust=False).mean().iloc[-1])
                        c_15m = float(done_15m.iloc[-1])
                        if not (c_15m < e9_15m < e21_15m):
                            return self._rej(symbol, "vanilla_mtf_trend")
            conf = min(0.95, 0.65 + (adx - 16.0) / 60.0)
            v_lbl = "CALL" if v_dir == "long" else "PUT"
            return self._make_option_signal(
                symbol, asset_class, last, ts, v_dir, v_score, conf, "trend",
                v_dur, "m", f"{sv.upper()} VANILLA {v_dur}m R_25 {v_lbl} (IST={hr_ist:02d}, ADX={adx:.1f}, body={body_ratio:.2f})",
            )

        if adx <= adx_min:
            return self._rej(symbol, f"{contract_type}_adx")
        if unrestricted:
            if atrp < 0.25:
                return self._rej(symbol, f"{contract_type}_low_atr")
            if 0.55 < atrp <= 0.80:
                return self._rej(symbol, f"{contract_type}_atr_chop_band")
            if contract_type == "turbos" and adx > 26.0:
                return self._rej(symbol, "turbos_adx_high")
        if ef > es > et:
            d_str, score = "long", 4.5
        elif ef < es < et:
            d_str, score = "short", -4.5
        else:
            return self._rej(symbol, f"{contract_type}_ema")
        dur = 30 if (contract_type == "turbos" and unrestricted) else (15 if contract_type == "vanilla" else (5 if (adx >= 34 or atrp >= 0.70) else (10 if adx >= 26 else (15 if adx >= 21 else 30))))
        conf = min(0.95, 0.65 + (adx - adx_min) / 60.0)
        return self._make_option_signal(
            symbol, asset_class, last, ts, d_str, score, conf, "trend",
            dur, "m", f"{contract_type.upper()} {dur}m EMA+ADX({adx:.1f})",
        )

    def _evaluate_multiplier_v3(self, df: pd.DataFrame, symbol: str, asset_class: str,
                                strategy_version: str = "v6") -> Optional[Signal]:
        """Unified Multiplier evaluator parameterized per strategy version (V6 Old Best vs V7 Champion)."""
        sym_u = symbol.upper()
        sv = str(strategy_version or "v6").lower()
        spec_tbl = _V7_MULT_SPECS if sv == "v7" else _V6_MULT_SPECS
        spec = spec_tbl.get(sym_u)
        if not spec:
            return self._rej(symbol, f"mult_{sv}_excluded")
        setup, min_adx, sess_mode = spec
        if len(df) < (205 if setup == "pullback" else 60):
            return self._rej(symbol, "mult_warmup")
        last, prev = df.iloc[-1], df.iloc[-2]
        ts = df.index[-1]
        ist_ts = _ist_dt(ts)
        if sess_mode == "weekday_12_24":
            if ist_ts.weekday() >= 5 or not (12 <= ist_ts.hour <= 23):
                return self._rej(symbol, "mult_session")
        elif sess_mode == "06-12|16-22":
            if not ((6 <= ist_ts.hour < 12) or (16 <= ist_ts.hour < 22)):
                return self._rej(symbol, "mult_session")
        elif sess_mode == "06-24":
            if ist_ts.hour < 6:
                return self._rej(symbol, "mult_session")

        adx = float(last["adx"])
        close, atr = float(last["close"]), float(last["atr"])
        if not all(map(np.isfinite, (adx, close, atr))) or atr <= 0 or adx < min_adx:
            return self._rej(symbol, "mult_adx_or_nan")

        direction = ""
        tag = sv.upper()
        if setup == "pullback":
            ef, prev_ef = float(last["ema_fast"]), float(prev["ema_fast"])
            et, e200, prev_c = float(last["ema_trend"]), float(last["ema_higher_tf"]), float(prev["close"])
            if not all(map(np.isfinite, (ef, prev_ef, et, e200, prev_c))):
                return self._rej(symbol, "mult_warmup")
            if et > e200 and prev_c < prev_ef and close > ef:
                direction = "long"
            elif et < e200 and prev_c > prev_ef and close < ef:
                direction = "short"
            reason = f"{tag} Pullback9+E200 ADX({adx:.1f})"
        elif setup == "ema9x21":
            ef, es, et = float(last["ema_fast"]), float(last["ema_slow"]), float(last["ema_trend"])
            p_ef, p_es = float(prev["ema_fast"]), float(prev["ema_slow"])
            if not all(map(np.isfinite, (ef, es, et, p_ef, p_es))):
                return self._rej(symbol, "mult_warmup")
            if p_ef <= p_es and ef > es and close > et:
                direction = "long"
            elif p_ef >= p_es and ef < es and close < et:
                direction = "short"
            reason = f"{tag} EMA9x21+E50 ADX({adx:.1f})"
        elif setup == "donchian20":
            dc_hi, dc_lo = float(last["dc20_hi"]), float(last["dc20_lo"])
            et = float(last["ema_trend"])
            if not (np.isfinite(dc_hi) and np.isfinite(dc_lo) and np.isfinite(et)):
                return self._rej(symbol, "mult_warmup")
            if close > dc_hi and close > et:
                direction = "long"
            elif close < dc_lo and close < et:
                direction = "short"
            reason = f"{tag} Donchian20+E50 ADX({adx:.1f})"
        else:
            dc_hi, dc_lo = float(last["dc10_hi"]), float(last["dc10_lo"])
            et = float(last["ema_trend"])
            if not (np.isfinite(dc_hi) and np.isfinite(dc_lo) and np.isfinite(et)):
                return self._rej(symbol, "mult_warmup")
            if close > dc_hi and (sv != "v7" or close > et):
                direction = "long"
            elif close < dc_lo and (sv != "v7" or close < et):
                direction = "short"
            reason = f"{tag} Donchian10 ADX({adx:.1f})"

        if not direction:
            return self._rej(symbol, f"mult_{sv}_{setup}_wait")
        if sv == "v7" and sym_u == "CRYETHUSD":
            s_close = df.loc[df.index <= ts, "close"].sort_index()
            h1 = s_close.resample("1h", label="left", closed="left").last().dropna()
            avail_1h = h1.index + pd.Timedelta(seconds=3600)
            done_1h = h1[avail_1h <= ts + pd.Timedelta(seconds=900)]
            if len(done_1h) >= 24:
                e9_1h = float(done_1h.ewm(span=9, adjust=False).mean().iloc[-1])
                e21_1h = float(done_1h.ewm(span=21, adjust=False).mean().iloc[-1])
                c_1h = float(done_1h.iloc[-1])
                if direction == "long" and not (c_1h > e9_1h > e21_1h):
                    return self._rej(symbol, "mult_v7_1h_trend")
                if direction == "short" and not (c_1h < e9_1h < e21_1h):
                    return self._rej(symbol, "mult_v7_1h_trend")
        score = 4.6 if direction == "long" else -4.6
        conf = min(0.95, 0.70 + max(0.0, adx - 20.0) / 50.0)
        return self._make_option_signal(
            symbol, asset_class, last, ts, direction, score, conf, "trend",
            0, "m", reason,
        )

    def _evaluate_stprng_v3(self, df: pd.DataFrame, symbol: str, asset_class: str) -> Optional[Signal]:
        """V5.1 Step Index 5m Calm Mean-Reversion (RSI<=35/BB<=0.15 or >=65/>=0.85, atrp<=0.45, ADX<22)."""
        last = df.iloc[-1]
        ts = df.index[-1]
        rsi = float(last["rsi"])
        adx = float(last.get("adx", 20.0))
        atrp = float(last.get("atr_pctile", 0.50))
        bb = float(last.get("bb_pctb", 0.50))
        atr = float(last["atr"])
        if not all(map(np.isfinite, (rsi, adx, atrp, bb, atr))) or atr <= 0:
            return self._rej(symbol, "rf_nan")
        if atrp > 0.45 or adx >= 22.0:
            return self._rej(symbol, "stprng_mr_not_calm")
        if rsi <= 35.0 and bb <= 0.15:
            d_str, score = "long", 4.5
        elif rsi >= 65.0 and bb >= 0.85:
            d_str, score = "short", -4.5
        else:
            return self._rej(symbol, "stprng_mr_wait")
        conf = min(0.92, 0.68 + abs(rsi - 50.0) / 60.0)
        return self._make_option_signal(
            symbol, asset_class, last, ts, d_str, score, conf, "range",
            5, "m", f"stpRNG 5m Calm MR (RSI={rsi:.1f}, BB={bb:.2f}, ADX={adx:.1f})",
        )

    def _evaluate_higher_lower(self, df: pd.DataFrame, symbol: str, asset_class: str,
                               params: StrategyParams,
                               duration_limits: Optional[Tuple[int, int]],
                               unrestricted: bool = False) -> Optional[Signal]:
        """Higher/Lower V5.1: Calm R_50 5m OTM (+0.60x rollMed) Mean-Reversion (PF 1.25, +$1.59 payout)."""
        sym_u = symbol.upper()
        if unrestricted:
            if sym_u not in _HL_V3_ALLOWED:
                return self._rej(symbol, "hl_v3_curated_only")
            last = df.iloc[-1]
            ts = df.index[-1]
            price = float(last["close"])
            atr = float(last["atr"])
            adx = float(last.get("adx", 25.0))
            atrp = float(last.get("atr_pctile", 0.50))
            rsi = float(last.get("rsi", 50.0))
            bb = float(last.get("bb_pctb", 0.50))
            if not all(map(np.isfinite, (price, atr, adx, atrp, rsi, bb))) or atr <= 0 or price <= 0:
                return self._rej(symbol, "hl_nan")
            if adx >= 20.0 or atrp >= 0.45:
                return self._rej(symbol, "hl_high_vol_trend")
            if rsi <= 34.0 and bb <= 0.15:
                d_str, score = "long", 4.5
            elif rsi >= 66.0 and bb >= 0.85:
                d_str, score = "short", -4.5
            else:
                return self._rej(symbol, "hl_mr_wait")
            atr_med_pct = float(last.get("atr_pct_med", float("nan")))
            smooth_atr = (price * atr_med_pct) if (np.isfinite(atr_med_pct) and atr_med_pct > 0) else atr
            dec = 2 if price >= 100 else 3
            off = max(0.01, round(smooth_atr * 0.60, dec))
            bar_str = f"+{off:.{dec}f}" if d_str == "long" else f"-{off:.{dec}f}"
            return self._make_option_signal(
                symbol, asset_class, last, ts, d_str, score, 0.72, "range", 5, "m",
                f"Higher/Lower R_50 5m OTM (+0.60x, RSI={rsi:.1f}, BB={bb:.2f})",
                contract_variant="HIGHER" if d_str == "long" else "LOWER",
                barrier=bar_str, min_payout_mult=2.25,
            )

        sig = self._decide(df, len(df) - 1, symbol, asset_class, params, "higher_lower", duration_limits, unrestricted=False)
        if not sig:
            return None
        off = max(0.01, round(sig.atr * 0.40, 2))
        bar_str = f"-{off:.2f}" if sig.direction == "long" else f"+{off:.2f}"
        dyn_dur = max(2, min(10, int(sig.duration or 5)))
        return Signal(
            symbol=sig.symbol, asset_class=sig.asset_class, direction=sig.direction,
            score=sig.score, confidence=sig.confidence, regime=sig.regime,
            price=sig.price, atr=sig.atr, bar_time=sig.bar_time,
            indicators=sig.indicators, components=sig.components,
            duration=dyn_dur, duration_unit="m", duration_reason=f"Higher/Lower {dyn_dur}m dynamic ITM",
            contract_variant="HIGHER" if sig.direction == "long" else "LOWER",
            barrier=bar_str,
        )

    def _evaluate_touch_notouch(self, df: pd.DataFrame, symbol: str, asset_class: str,
                                unrestricted: bool = False) -> Optional[Signal]:
        """V6 Curated Touch: Strictly ONETOUCH on R_25 (ADX<20, atrp>=0.60, excl 09-15 IST) & 1HZ10V (06-12 IST, ADX<22)."""
        sym_u = symbol.upper()
        last = df.iloc[-1]
        ts = df.index[-1]
        hr_ist = _ist_dt(ts).hour
        price = float(last["close"])
        atr = float(last["atr"])
        atrp = float(last["atr_pctile"])
        adx = float(last.get("adx", 20.0))
        if not np.isfinite(atr) or atr <= 0 or not np.isfinite(atrp) or not np.isfinite(price) or price <= 0:
            return self._rej(symbol, "tnt_nan")

        spec = _TNT_V5_SPECS.get(sym_u)
        if spec is None:
            return self._rej(symbol, "tnt_v3_curated_only")
        atr_med_pct = float(last.get("atr_pct_med", float("nan")))
        smooth_atr = (price * atr_med_pct) if (np.isfinite(atr_med_pct) and atr_med_pct > 0) else atr
        off = max(0.02, round(smooth_atr * float(spec["mult"]), 2))
        direction = "long" if price >= float(last["ema_fast"]) else "short"

        if sym_u == "R_25":
            if 9 <= hr_ist < 15:
                return self._rej(symbol, "tnt_r25_dead_zone")
            if adx >= 20.0:
                return self._rej(symbol, "tnt_r25_low_adx_only")
            if atrp < 0.60:
                return self._rej(symbol, "tnt_neutral_vol")
        elif sym_u == "1HZ10V":
            if not (6 <= hr_ist < 12):
                return self._rej(symbol, "tnt_1hz10v_window")
            if adx >= 22.0:
                return self._rej(symbol, "tnt_1hz10v_low_adx")
            if atrp < 0.45:
                return self._rej(symbol, "tnt_neutral_vol")

        bar_str = f"+{off:.2f}" if direction == "long" else f"-{off:.2f}"
        dur = int(spec["dur"])
        return self._make_option_signal(
            symbol, asset_class, last, ts, direction, 4.0, 0.72, "high_vol", dur, "m",
            f"ONETOUCH {dur}m {sym_u} ({spec['mult']:.2f}x rollMed, ADX={adx:.1f}, atrp={atrp:.2f})",
            contract_variant="ONETOUCH", barrier=bar_str, min_payout_mult=float(spec["min_payout"]),
        )

    def _evaluate_accumulator(self, df: pd.DataFrame, symbol: str, asset_class: str,
                              unrestricted: bool = False) -> Optional[Signal]:
        """Enter Accumulators strictly on calm-regime R_75 (ADX<18, ATR%<=0.35, 09-18 IST or weekend)."""
        sym_u = symbol.upper()
        last = df.iloc[-1]
        ts = df.index[-1]
        ist_ts = _ist_dt(ts)
        atr = float(last["atr"])
        atrp = float(last["atr_pctile"])
        adx = float(last.get("adx", 20.0))
        pb = float(last.get("bb_pctb", 0.50))
        rng = float(last["high"]) - float(last["low"])
        if not all(map(np.isfinite, (atr, atrp, adx, pb))) or atr <= 0:
            return self._rej(symbol, "accu_nan")
        if unrestricted:
            if sym_u not in _ACCU_V3_ALLOWED:
                return self._rej(symbol, "accu_v3_r75_only")
            if not ((9 <= ist_ts.hour < 18) or ist_ts.weekday() >= 5):
                return self._rej(symbol, "accu_session")
        max_adx = 18.0 if unrestricted else 25.0
        if adx >= max_adx or not (0.20 <= pb <= 0.80):
            return self._rej(symbol, "accu_trend_extreme")
        max_atrp = 0.25 if unrestricted else 0.40
        max_rng = 1.2
        if atrp > max_atrp or rng > max_rng * atr:
            return self._rej(symbol, "accu_high_vol")
        ticks_target = 25 if unrestricted else (20 if atrp < 0.25 else 15)
        return self._make_option_signal(
            symbol, asset_class, last, ts, "long", 3.8, 0.70, "range",
            ticks_target, "t", f"ACCU R_75 3% {ticks_target}t calm (atrp={atrp:.2f}, adx={adx:.1f})", contract_variant="ACCU",
        )

    def evaluate_forex(self, symbol: str, asset_class: str, candles: pd.DataFrame,
                       params: StrategyParams, duration_limits: Optional[Tuple[int, int]] = None,
                       unrestricted: bool = False) -> Optional[Signal]:
        """
        Dedicated Institutional Forex & Commodities Strategy.
        Tailored specifically for 15-minute fixed-expiry contracts (Deriv minimum duration).

        Strategy Mechanism (62.2% Empirical Win Rate on Deriv):
          - Excludes sub-70% payout traps (e.g. Gold frxXAUUSD at 68% payout).
          - Resamples 1-minute candle stream to 5-minute bars.
          - Computes 5m Bollinger Bands (length=20, std=2.0) and 5m RSI (length=14).
          - Mean-Reversion Exhaustion Fade:
              * CALL (Long, 15m): 5m RSI <= 34.0 and 5m Close <= Lower Bollinger Band (2.0 std).
              * PUT (Short, 15m): 5m RSI >= 66.0 and 5m Close >= Upper Bollinger Band (2.0 std).
        """
        # 1. Permanent exclusion of sub-70% payout trap assets (bypassed in unrestricted Arena)
        if not unrestricted and "XAU" in symbol.upper():
            return self._rej(symbol, "forex_low_payout_trap")

        if len(candles) < 60:
            return self._rej(symbol, "forex_history")

        try:
            df = candles.copy()
            if not isinstance(df.index, pd.DatetimeIndex):
                if "epoch" in df.columns:
                    df.index = pd.to_datetime(df["epoch"], unit="s")
                else:
                    df.index = pd.to_datetime(df.index)

            # Resample 1m candles into 5-minute bars
            df_5m = df[["open", "high", "low", "close"]].resample("5min").agg({
                "open": "first", "high": "max", "low": "min", "close": "last"
            }).dropna()

            if len(df_5m) < 25:
                return self._rej(symbol, "forex_5m_history")

            close_5m = df_5m["close"]
            bb_5m = ta.bbands(close_5m, length=20, std=2.0)
            if bb_5m is None or len(bb_5m) == 0:
                return self._rej(symbol, "forex_bb_calc")

            bbl_5m = bb_5m.iloc[:, 0]  # Lower Band (2.0 std)
            bbm_5m = bb_5m.iloc[:, 1]  # Middle Band (20 SMA)
            bbu_5m = bb_5m.iloc[:, 2]  # Upper Band (2.0 std)
            rsi_5m = ta.rsi(close_5m, length=14)

            last_c = float(close_5m.iloc[-1])
            last_bbl = float(bbl_5m.iloc[-1])
            last_bbu = float(bbu_5m.iloc[-1])
            last_rsi = float(rsi_5m.iloc[-1]) if rsi_5m is not None else 50.0

            cur_p = float(candles["close"].iloc[-1])
            atr_val = float(candles["high"].iloc[-1] - candles["low"].iloc[-1])

            # A. Oversold Snapback -> 15-Minute CALL
            if last_rsi <= 34.0 and last_c <= last_bbl:
                return Signal(
                    symbol=symbol,
                    asset_class=asset_class,
                    direction="long",
                    score=4.80,
                    confidence=0.90,
                    regime="range",
                    price=cur_p,
                    atr=max(1e-5, atr_val),
                    bar_time=candles.index[-1],
                    indicators={"rsi": last_rsi, "bb_pctb": 0.05, "atr": atr_val},
                    components={"bbands": 1, "rsi": 1, "mean_reversion": 1},
                    duration=15,
                    duration_reason="Dedicated Forex 5m/15m Mean-Reversion Oversold Snapback (RSI <= 34 & Band Touch)"
                )

            # B. Overbought Fade -> 15-Minute PUT
            if last_rsi >= 66.0 and last_c >= last_bbu:
                return Signal(
                    symbol=symbol,
                    asset_class=asset_class,
                    direction="short",
                    score=-4.80,
                    confidence=0.90,
                    regime="range",
                    price=cur_p,
                    atr=max(1e-5, atr_val),
                    bar_time=candles.index[-1],
                    indicators={"rsi": last_rsi, "bb_pctb": 0.95, "atr": atr_val},
                    components={"bbands": -1, "rsi": -1, "mean_reversion": 1},
                    duration=15,
                    duration_reason="Dedicated Forex 5m/15m Mean-Reversion Overbought Fade (RSI >= 66 & Band Touch)"
                )

            return self._rej(symbol, "forex_no_reversal_setup")

        except Exception as exc:
            return self._rej(symbol, f"forex_eval_error_{exc}")

    def scan(self, symbol: str, asset_class: str, candles: pd.DataFrame, params: StrategyParams,
             contract_type: str = "rise_fall", duration_limits: Optional[Tuple[int, int]] = None
             ) -> Iterator[Tuple[int, Signal]]:
        """Yield (row position, Signal) for every bar. Same logic as evaluate(); for backtests."""
        if symbol_excluded(symbol, contract_type):
            self._rej(symbol, "excluded_symbol")
            return
        # Synthetic 5m Multipliers (R_50 / R_75) arrive on 1m streams: evaluate only on completed 5m bars
        if contract_type == "multiplier" and sym_u in ("R_50", "R_75"):
            idx = candles.index
            if isinstance(idx, pd.DatetimeIndex) and len(idx) >= 2:
                bar_s = float(pd.Series(idx).diff().dt.total_seconds().median() or 60.0)
                if bar_s <= 90.0:
                    if _ist_dt(idx[-1]).minute % 5 != 4:
                        return self._rej(symbol, "mult_wait_5m_close")
                    c_5m = candles[["open", "high", "low", "close"]].resample("5min", label="left", closed="left").agg(
                        {"open": "first", "high": "max", "low": "min", "close": "last"}
                    ).dropna()
                    return self._evaluate_multiplier_v3(compute_indicators(c_5m, self.cfg), symbol, asset_class)

        df = compute_indicators(candles, self.cfg)
        for pos in range(max(self.cfg.min_candles, 6) - 1, len(df)):
            sig = self._decide(df, pos, symbol, asset_class, params, contract_type, duration_limits)
            if sig is not None:
                yield pos, sig

    # -- internals -------------------------------------------------------- #
    def _rej(self, symbol: str, reason: str) -> None:
        self.rejects[reason] += 1
        self.last_reject[symbol] = reason
        return None

    def _adx_floor(self, sym: str) -> float:
        T = self.tuning
        if _SPIKE_RE.match(sym):
            return 8.0  # Crash/Boom drift has naturally low ADX between spikes
        return T.adx_floor_fast if (_JUMP_RE.match(sym) or _HZ_RE.match(sym)) else T.adx_floor

    def _in_session(self, asset_class: str, sym: str, ts: pd.Timestamp) -> bool:
        T = self.tuning
        if not T.use_session_filter:
            return True
        if not (asset_class in ("forex", "commodities") or sym.startswith("FRX")):
            return True                                   # synthetics / crypto trade 24/7
        return ts.weekday() < 5 and T.session_start_utc <= ts.hour < T.session_end_utc

    def _decide(self, df: pd.DataFrame, pos: int, symbol: str, asset_class: str,
                params: StrategyParams, contract_type: str,
                limits: Optional[Tuple[int, int]],
                unrestricted: bool = False) -> Optional[Signal]:
        T, sym = self.tuning, symbol.upper()
        last, prev = df.iloc[pos], df.iloc[pos - 1]
        if last[_NEEDED].isna().any() or last["atr"] <= 0:
            return self._rej(symbol, "warmup")

        # data integrity + session (decision time = close of the signal bar)
        bar = float(df.attrs.get("bar_sec") or 0.0)
        ts = df.index[pos]
        if bar > 0 and (ts - df.index[pos - 1]).total_seconds() > T.max_gap_bars * bar:
            return self._rej(symbol, "data_gap")
        if bar > 0 and not self._in_session(asset_class, sym, ts + pd.Timedelta(seconds=bar)):
            return self._rej(symbol, "session")

        # regime / market quality
        regime = classify_regime(last, self.cfg)
        if regime == "high_vol" and not getattr(self.cfg, "trade_high_vol", False):
            return self._rej(symbol, "high_vol")
        if not unrestricted and params.is_blocked(asset_class, regime):
            return self._rej(symbol, "blocked_regime")
        adx = float(last["adx"])
        is_fx_mult = (contract_type == "multiplier" and asset_class in ("forex", "commodities"))
        is_relaxed = is_fx_mult or unrestricted
        adx_floor = 12.0 if unrestricted else (15.0 if is_fx_mult else self._adx_floor(sym))
        atr_floor = 0.05 if unrestricted else (0.10 if is_fx_mult else T.atr_pctile_floor)
        if adx < adx_floor:
            return self._rej(symbol, "adx_floor")
        if float(last["atr_pctile"]) < atr_floor and not _SPIKE_RE.match(sym):
            return self._rej(symbol, "dead_market")      # Boom/Crash are exempt: tick drift is normal

        # Standard 5-component confluence across all contract types
        votes = self._votes(df, pos)
        w = params.component_weights
        score = sum(w.get(k, 1.0) * v for k, v in votes.items())
        denom = sum(w.get(k, 1.0) for k in votes) or 1.0
        norm = score / denom
        if unrestricted and contract_type in ("rise_fall", "higher_lower"):
            score_floor = 1.0
        elif is_relaxed:
            score_floor = 1.5
        else:
            score_floor = MIN_SCORE_FLOOR
        eff_min_score = min(float(params.min_score), score_floor) if is_relaxed else max(score_floor, float(params.min_score))
        need = eff_min_score / len(COMPONENTS)
        if norm >= need:
            d = 1
        elif norm <= -need:
            d = -1
        else:
            return self._rej(symbol, "score")

        # Structural Drift-Only Guard on Boom/Crash:
        # Never trade against the structural tick drift (only SHORT BOOM, only LONG CRASH).
        if sym.startswith("BOOM") and d > 0:
            return self._rej(symbol, "boom_counter_drift")
        if sym.startswith("CRASH") and d < 0:
            return self._rej(symbol, "crash_counter_drift")

        if unrestricted:
            dir_rsi = float(last["rsi"]) if d > 0 else (100.0 - float(last["rsi"]))
            if contract_type == "multiplier":
                if adx < 35.0:
                    return self._rej(symbol, "mult_low_adx")
                if asset_class == "synthetic" and dir_rsi > 60.0:
                    return self._rej(symbol, "mult_rsi_overextended")
            if contract_type == "rise_fall" and asset_class == "synthetic":
                # Walk-forward V2 edge (PF 1.26, 3/3 positive days): catch active directional momentum, skip chop & exhaustion
                if not (64.0 < dir_rsi <= 75.0):
                    return self._rej(symbol, "rf_momentum_window")

        fail = self._gates(d, last, prev, adx, sym, params, contract_type, is_fx_mult=is_relaxed)
        if fail:
            return self._rej(symbol, fail)

        snapshot = {
            k: (float(last.get(k)) if last.get(k) is not None and pd.notna(last.get(k)) else 0.0)
            for k in (
                "rsi", "atr", "adx", "bb_pctb", "macd_hist", "macd_rel", "ema_fast", "ema_slow",
                "ema_trend", "ema_higher_tf", "htf_ema", "htf_slope", "atr_pctile",
                "ext_trend_z", "body_ratio", "clv",
            )
        }
        snapshot["close"] = float(last["close"])
        dur, why = calculate_dynamic_duration(symbol, asset_class, last, regime, limits)
        self.last_reject.pop(symbol, None)
        return Signal(
            symbol=symbol, asset_class=asset_class, direction="long" if d > 0 else "short",
            score=float(score), confidence=min(1.0, abs(norm)), regime=regime,
            price=float(last["close"]), atr=float(last["atr"]), bar_time=ts,
            indicators=snapshot, components=votes, duration=dur, duration_unit="m", duration_reason=why,
        )

    def _gates(self, d: int, last: pd.Series, prev: Optional[pd.Series], adx: float, sym: str, params: StrategyParams,
               contract_type: str, is_fx_mult: bool = False) -> Optional[str]:
        """All hard gates in direction space (d=+1 long, d=-1 short). Returns failing gate or None."""
        T = self.tuning
        close, atr = float(last["close"]), float(last["atr"])
        rf = contract_type == "rise_fall"

        # Volatility Expansion Gate (adapted from day-trader-skill)
        # Dead markets (< 20th percentile ATR) produce chop, spread traps and slippage
        atr_floor = 0.05 if is_fx_mult else T.atr_pctile_floor
        if float(last.get("atr_pctile", 0.50)) < atr_floor:
            return "low_volatility"

        # Minimum Candle Range: must be at least 0.35 * ATR (0.20 * ATR in relaxed demo)
        candle_range = max(1e-12, float(last["high"]) - float(last["low"]))
        if candle_range < (0.20 if is_fx_mult else 0.35) * atr:
            return "micro_range"

        # candle conviction: body size, direction, and close location (rejects wick-heavy bars)
        min_body = 0.12 if is_fx_mult else (T.min_body_rise_fall if rf else T.min_body_multiplier)
        if float(last["body_ratio"]) < min_body \
                or d * (close - float(last["open"])) <= 0:
            return "candle_body"
        clv = float(last["clv"]) if d > 0 else 1.0 - float(last["clv"])
        min_clv = 0.25 if is_fx_mult else (T.min_clv_rise_fall if rf else T.min_clv_multiplier)
        if clv < min_clv:
            return "candle_close"

        # Micro-Pullback Trap Filter (adapted from day-trader-skill trader-entry)
        # Long: Close must not fail below prior bar low; Short: Close must not fail above prior bar high
        if prev is not None and not is_fx_mult:
            if d > 0 and close < float(prev["low"]):
                return "bull_trap"
            elif d < 0 and close > float(prev["high"]):
                return "bear_trap"

        # higher-timeframe trend must agree for restricted Multipliers (trend following)
        if not rf and not is_fx_mult and (d * (close - float(last["htf_ema"])) < 0 or d * float(last["htf_slope"]) <= 0):
            return "htf_trend"

        # base-timeframe structure
        min_spread = -0.25 if is_fx_mult else T.min_spread_atr
        if d * (float(last["ema_fast"]) - float(last["ema_slow"])) < min_spread * atr:
            return "ema_structure"
        ext_fast = d * (close - float(last["ema_fast"])) / atr
        cap_fast = max(T.max_ext_fast_atr, 2.5) if is_fx_mult else T.max_ext_fast_atr
        if _JUMP_RE.match(sym) and not is_fx_mult:
            cap_fast = min(cap_fast, T.jump_max_ext_fast_atr)       # don't chase jump-gap tops
        elif _SPIKE_RE.match(sym):
            cap_fast = max(cap_fast, T.boom_crash_max_ext_fast_atr)
        min_ext_fast = -0.50 if is_fx_mult else 0.0
        if ext_fast < min_ext_fast or ext_fast > cap_fast:
            return "ext_fast"
        min_trend_atr = -0.50 if is_fx_mult else 0.0
        max_trend_z = 3.2 if is_fx_mult else T.max_ext_trend_z
        if d * (close - float(last["ema_trend"])) < min_trend_atr * atr or d * float(last["ext_trend_z"]) > max_trend_z:
            return "ext_trend"

        # oscillator zones (mirrored for shorts)
        max_bb, max_rsi = self._bounds(adx, sym)
        rsi = float(last["rsi"]) if d > 0 else 100.0 - float(last["rsi"])
        cap = params.rsi_long_max if d > 0 else 100.0 - params.rsi_short_min
        eff_rsi_floor = 18.0 if is_fx_mult else T.rsi_floor
        eff_rsi_max = 84.0 if is_fx_mult else min(max_rsi, float(cap))
        if not (eff_rsi_floor <= rsi <= eff_rsi_max):
            return "rsi_zone"
        pb = float(last["bb_pctb"]) if d > 0 else 1.0 - float(last["bb_pctb"])
        eff_bb_floor = 0.02 if is_fx_mult else T.pctb_floor
        eff_bb_max = 1.05 if is_fx_mult else max_bb
        if not (eff_bb_floor <= pb <= eff_bb_max):
            return "bb_zone"
        if not is_fx_mult and pb > T.exhaustion_pctb and rsi > T.exhaustion_rsi:
            return "exhaustion"

        # momentum
        if not is_fx_mult and (d * float(last["macd_hist"]) <= 0 or d * float(last["macd_rel"]) < T.min_macd_rel):
            return "macd"
        return None

    def _bounds(self, adx: float, sym: str) -> Tuple[float, float]:
        """(max %B, max RSI) in direction space; stronger trends tolerate a little more extension."""
        if _HZ_RE.match(sym):
            bb, rsi = (0.74, 60.0) if adx >= 28.0 else (0.68, 57.0)
        elif adx >= 30.0:
            bb, rsi = 0.78, 63.0
        elif adx >= 25.0:
            bb, rsi = 0.74, 62.0
        else:
            bb, rsi = 0.70, 60.0
        return min(1.0, bb + self.tuning.pctb_cap_bonus), min(100.0, rsi + self.tuning.rsi_cap_bonus)

    def _votes(self, df: pd.DataFrame, pos: int) -> Dict[str, int]:
        last, prev = df.iloc[pos], df.iloc[pos - 1]
        v = {k: 0 for k in COMPONENTS}
        close, rsi, pctb = last["close"], last["rsi"], last["bb_pctb"]

        # trend: true HTF alignment plus base EMA order
        if close > last["htf_ema"] and last["htf_slope"] > 0 and last["ema_fast"] > last["ema_slow"]:
            v["trend"] = 1
        elif close < last["htf_ema"] and last["htf_slope"] < 0 and last["ema_fast"] < last["ema_slow"]:
            v["trend"] = -1

        # EMA momentum: spread expanding or a fresh cross within 3 bars
        diff = df["ema_diff"].iloc[pos - 4:pos + 1]
        if diff.iloc[-1] > 0 and (diff.iloc[-1] >= diff.iloc[-2] or (diff.iloc[:-1].tail(3) <= 0).any()):
            v["cross"] = 1
        elif diff.iloc[-1] < 0 and (diff.iloc[-1] <= diff.iloc[-2] or (diff.iloc[:-1].tail(3) >= 0).any()):
            v["cross"] = -1

        # RSI pullback into value, turning with the trade (zones are exact mirrors)
        if 38.0 <= rsi <= 64.0 and rsi >= prev["rsi"]:
            v["rsi"] = 1
        elif 36.0 <= rsi <= 62.0 and rsi <= prev["rsi"]:
            v["rsi"] = -1

        # Bollinger %B: value area with a candle in the trade direction (mirror: x -> 1-x)
        if 0.15 <= pctb <= 0.70 and close > last["open"]:
            v["bbands"] = 1
        elif 0.30 <= pctb <= 0.85 and close < last["open"]:
            v["bbands"] = -1

        # MACD histogram direction
        if last["macd_hist"] > 0:
            v["macd"] = 1
        elif last["macd_hist"] < 0:
            v["macd"] = -1
        return v

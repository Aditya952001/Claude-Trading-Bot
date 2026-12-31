"""
v8_real_markets.py - Isolated V8 Real-Market Multiplier 6-Engine Module.

Runs 6 walk-forward-validated real-market Multiplier legs completely independently
from V6 and V7 (no shared candle stream, no V6/V7 early exits or swing trails,
no auto-benches, own per-leg state, own stake & daily loss limit):

  1. xau_ldn   : frxXAUUSD  1h  Session_LDN  x200  SL 85%  exit >=21:00 UTC / 14h
  2. eur_rsi2  : frxEURUSD  4h  RSI2_MR      x200  SL 85%  exit close vs EMA5 / 72h
  3. eth_rsi2  : cryETHUSD  4h  RSI2_MR      x100  SL 85%  exit close vs EMA5 / 72h
  4. btc_rsi2  : cryBTCUSD  4h  RSI2_MR      x100  SL 85%  exit close vs EMA5 / 72h
  5. xau_ema   : frxXAUUSD  1h  EMA20x50     x100  SL 85%  exit opp cross / 240h
  6. btc_ema   : cryBTCUSD  1h  EMA20x50     x100  SL 85%  exit opp cross / 240h

All signals and exits are evaluated strictly on CLOSED 1h / 4h UTC candles
matching the research backtest 1:1.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class V8LegSpec:
    leg_id: str
    symbol: str
    asset_class: str          # "commodities" | "forex" | "crypto"
    timeframe: str            # "1h" | "4h"
    granularity: int          # 3600 | 14400
    strategy: str             # "Session_LDN" | "RSI2_MR" | "EMA20x50"
    multiplier: int           # 100 | 200
    sl_frac: float            # 0.85 -> -$0.85 on $1 stake
    max_bars: int             # max completed bars held before forced exit
    history_count: int = 320  # >=300 bars warm up EMA200 cleanly
    label: str = ""


V8_LEGS: Tuple[V8LegSpec, ...] = (
    V8LegSpec(
        leg_id="xau_ldn", symbol="frxXAUUSD", asset_class="commodities",
        timeframe="1h", granularity=3600, strategy="Session_LDN",
        multiplier=200, sl_frac=0.85, max_bars=14, history_count=320,
        label="Gold 1h London Breakout x200",
    ),
    V8LegSpec(
        leg_id="eur_rsi2", symbol="frxEURUSD", asset_class="forex",
        timeframe="4h", granularity=14400, strategy="RSI2_MR",
        multiplier=200, sl_frac=0.85, max_bars=18, history_count=320,
        label="EURUSD 4h RSI2 Dip/Bounce x200",
    ),
    V8LegSpec(
        leg_id="eth_rsi2", symbol="cryETHUSD", asset_class="crypto",
        timeframe="4h", granularity=14400, strategy="RSI2_MR",
        multiplier=100, sl_frac=0.85, max_bars=18, history_count=320,
        label="ETH 4h RSI2 Dip/Bounce x100",
    ),
    V8LegSpec(
        leg_id="btc_rsi2", symbol="cryBTCUSD", asset_class="crypto",
        timeframe="4h", granularity=14400, strategy="RSI2_MR",
        multiplier=100, sl_frac=0.85, max_bars=18, history_count=320,
        label="BTC 4h RSI2 Dip/Bounce x100",
    ),
    V8LegSpec(
        leg_id="xau_ema", symbol="frxXAUUSD", asset_class="commodities",
        timeframe="1h", granularity=3600, strategy="EMA20x50",
        multiplier=100, sl_frac=0.85, max_bars=240, history_count=320,
        label="Gold 1h EMA20x50 Trend x100",
    ),
    V8LegSpec(
        leg_id="btc_ema", symbol="cryBTCUSD", asset_class="crypto",
        timeframe="1h", granularity=3600, strategy="EMA20x50",
        multiplier=100, sl_frac=0.85, max_bars=240, history_count=320,
        label="BTC 1h EMA20x50 Trend x100",
    ),
)

V8_LEG_BY_ID: Dict[str, V8LegSpec] = {leg.leg_id: leg for leg in V8_LEGS}
V8_SYMBOLS: Tuple[str, ...] = tuple(dict.fromkeys(leg.symbol for leg in V8_LEGS))


def build_closed_df(candles: List[dict], granularity: int, now_ts: float) -> pd.DataFrame:
    """Convert raw Deriv candles into a UTC-indexed DataFrame of STRICTLY CLOSED bars."""
    if not candles:
        return pd.DataFrame(columns=["open", "high", "low", "close", "epoch"])
    rows = []
    gran = max(60, int(granularity))
    cutoff = float(now_ts)
    for c in candles:
        try:
            ep = int(c["epoch"])
            if ep + gran > cutoff:
                continue  # drop live unfinished candle
            rows.append({
                "epoch": ep,
                "open": float(c["open"]),
                "high": float(c["high"]),
                "low": float(c["low"]),
                "close": float(c["close"]),
            })
        except (KeyError, TypeError, ValueError):
            continue
    if not rows:
        return pd.DataFrame(columns=["open", "high", "low", "close", "epoch"])
    df = pd.DataFrame(rows)
    df["dt"] = pd.to_datetime(df["epoch"], unit="s", utc=True)
    df = df.set_index("dt")[["epoch", "open", "high", "low", "close"]].sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df


def resample_closed_4h_from_1h(df_1h: pd.DataFrame, now_ts: float) -> pd.DataFrame:
    """Fallback 1h -> 4h UTC resampling matching run_path2_research.resample_4h exactly."""
    if df_1h is None or df_1h.empty:
        return pd.DataFrame(columns=["epoch", "open", "high", "low", "close"])
    agg = df_1h.resample("4h", label="left", closed="left").agg({
        "open": "first", "high": "max", "low": "min", "close": "last",
    }).dropna()
    agg["epoch"] = [int(ts.timestamp()) for ts in agg.index]
    agg = agg[agg["epoch"] + 14400 <= float(now_ts)]
    return agg[["epoch", "open", "high", "low", "close"]]


def compute_v8_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Exact indicator parity with run_path2_research.add_ind."""
    out = df.copy()
    c = out["close"].astype(float)
    out["e5"] = c.ewm(span=5, adjust=False).mean()
    out["e20"] = c.ewm(span=20, adjust=False).mean()
    out["e50"] = c.ewm(span=50, adjust=False).mean()
    out["e200"] = c.ewm(span=200, adjust=False).mean()
    delta = c.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=0.5, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=0.5, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi2 = 100.0 - 100.0 / (1.0 + rs)
    # When loss == 0: flat -> 50.0, strictly rising -> 100.0
    zero_loss = loss <= 0.0
    rsi2 = rsi2.where(~zero_loss, np.where(gain > 0.0, 100.0, 50.0))
    out["rsi2"] = rsi2
    return out


@dataclass(frozen=True)
class V8Signal:
    leg: V8LegSpec
    direction: str          # "long" | "short"
    bar_ts: int             # closed signal bar epoch
    price: float            # closed bar close price
    reason: str
    indicators: dict


def evaluate_v8_entry(leg: V8LegSpec, df_closed: pd.DataFrame) -> Tuple[Optional[V8Signal], str]:
    """Evaluate a leg's entry condition on the latest CLOSED bar.

    Returns (V8Signal | None, plain_english_status).
    """
    if df_closed is None or len(df_closed) < 212:
        cnt = 0 if df_closed is None else len(df_closed)
        return None, f"warming_up ({cnt}/212 closed {leg.timeframe} bars)"

    ind = compute_v8_indicators(df_closed)
    i = len(ind) - 1
    ts = ind.index[i]
    bar_ts = int(ind["epoch"].iloc[i])
    c = float(ind["close"].iloc[i])
    o = float(ind["open"].iloc[i])
    e5 = float(ind["e5"].iloc[i])
    e20 = float(ind["e20"].iloc[i])
    e50 = float(ind["e50"].iloc[i])
    e200 = float(ind["e200"].iloc[i])
    rsi2 = float(ind["rsi2"].iloc[i])

    if leg.strategy == "Session_LDN":
        if not (7 <= ts.hour < 16):
            return None, f"outside London/NY window (UTC {ts.hour:02d}:00, active 07–16)"
        day = ts.date()
        asian = ind[(ind.index.date == day) & (ind.index.hour >= 0) & (ind.index.hour < 7)]
        if asian.empty:
            return None, "missing Asian range bars (00–07 UTC)"
        a_hi = float(asian["high"].max())
        a_lo = float(asian["low"].min())
        if c > a_hi and c > o:
            return V8Signal(
                leg=leg, direction="long", bar_ts=bar_ts, price=c,
                reason=f"Broke above Asian high {a_hi:.2f} (close {c:.2f})",
                indicators={"strategy": leg.strategy, "leg_id": leg.leg_id, "tf": leg.timeframe,
                            "asian_hi": round(a_hi, 4), "asian_lo": round(a_lo, 4)},
            ), f"LONG breakout > {a_hi:.2f}"
        if c < a_lo and c < o:
            return V8Signal(
                leg=leg, direction="short", bar_ts=bar_ts, price=c,
                reason=f"Broke below Asian low {a_lo:.2f} (close {c:.2f})",
                indicators={"strategy": leg.strategy, "leg_id": leg.leg_id, "tf": leg.timeframe,
                            "asian_hi": round(a_hi, 4), "asian_lo": round(a_lo, 4)},
            ), f"SHORT breakout < {a_lo:.2f}"
        return None, f"inside Asian range {a_lo:.2f}–{a_hi:.2f}"

    if leg.strategy == "RSI2_MR":
        if not (math.isfinite(e200) and math.isfinite(rsi2)):
            return None, "indicators warming up"
        if c > e200 and rsi2 < 10.0:
            return V8Signal(
                leg=leg, direction="long", bar_ts=bar_ts, price=c,
                reason=f"Dip in uptrend: RSI2={rsi2:.1f} < 10 above EMA200 ({e200:.4f})",
                indicators={"strategy": leg.strategy, "leg_id": leg.leg_id, "tf": leg.timeframe,
                            "rsi2": round(rsi2, 2), "ema5": round(e5, 4), "ema200": round(e200, 4)},
            ), f"LONG RSI2 dip ({rsi2:.1f})"
        if c < e200 and rsi2 > 90.0:
            return V8Signal(
                leg=leg, direction="short", bar_ts=bar_ts, price=c,
                reason=f"Spike in downtrend: RSI2={rsi2:.1f} > 90 below EMA200 ({e200:.4f})",
                indicators={"strategy": leg.strategy, "leg_id": leg.leg_id, "tf": leg.timeframe,
                            "rsi2": round(rsi2, 2), "ema5": round(e5, 4), "ema200": round(e200, 4)},
            ), f"SHORT RSI2 bounce ({rsi2:.1f})"
        trend_lbl = "above" if c > e200 else "below"
        return None, f"waiting RSI2 extreme (now {rsi2:.1f}, price {trend_lbl} EMA200)"

    if leg.strategy == "EMA20x50":
        e20_prev = float(ind["e20"].iloc[i - 1])
        e50_prev = float(ind["e50"].iloc[i - 1])
        if not all(math.isfinite(x) for x in (e20, e50, e200, e20_prev, e50_prev)):
            return None, "indicators warming up"
        if e20_prev <= e50_prev and e20 > e50 and c > e200:
            return V8Signal(
                leg=leg, direction="long", bar_ts=bar_ts, price=c,
                reason=f"EMA20 crossed above EMA50 in uptrend (>EMA200 {e200:.4f})",
                indicators={"strategy": leg.strategy, "leg_id": leg.leg_id, "tf": leg.timeframe,
                            "ema20": round(e20, 4), "ema50": round(e50, 4), "ema200": round(e200, 4)},
            ), "LONG EMA20x50 cross"
        if e20_prev >= e50_prev and e20 < e50 and c < e200:
            return V8Signal(
                leg=leg, direction="short", bar_ts=bar_ts, price=c,
                reason=f"EMA20 crossed below EMA50 in downtrend (<EMA200 {e200:.4f})",
                indicators={"strategy": leg.strategy, "leg_id": leg.leg_id, "tf": leg.timeframe,
                            "ema20": round(e20, 4), "ema50": round(e50, 4), "ema200": round(e200, 4)},
            ), "SHORT EMA20x50 cross"
        rel = "EMA20>EMA50" if e20 > e50 else "EMA20<EMA50"
        return None, f"no fresh cross ({rel}, price {'>' if c > e200 else '<'} EMA200)"

    return None, "unknown_strategy"


def evaluate_v8_exit(
    leg: V8LegSpec,
    direction: str,
    entry_bar_ts: int,
    df_closed: pd.DataFrame,
    now_ts: Optional[float] = None,
) -> Tuple[bool, str]:
    """Check whether an open V8 leg should exit at the close of the latest completed bar.

    Matches backtest parity:
      - Strategy exit_fn activates after >= 2 completed bars post-signal (k > i+1).
      - Forced max-hold exit fires once bars_held >= leg.max_bars.
    """
    if df_closed is None or len(df_closed) < 60:
        return False, ""
    ind = compute_v8_indicators(df_closed)
    last_bar_ts = int(ind["epoch"].iloc[-1])
    if last_bar_ts <= int(entry_bar_ts):
        return False, ""

    # Number of closed bars elapsed since the signal bar (k - i in backtest)
    # entry happened on bar i+1 open; k > i+1 means at least 2 closed bars after signal bar.
    bars_after_signal = max(1, int((last_bar_ts - int(entry_bar_ts)) // max(60, leg.granularity)))
    bars_held_est = bars_after_signal  # matches k - i (max_bars in sim_mult_trade is range i+1 .. i+max_bars)

    if bars_held_est >= leg.max_bars:
        return True, f"V8 {leg.leg_id} max hold ({bars_held_est}/{leg.max_bars} {leg.timeframe} bars)"

    if bars_after_signal < 2:
        return False, ""

    ts = ind.index[-1]
    c = float(ind["close"].iloc[-1])
    e5 = float(ind["e5"].iloc[-1])
    e20 = float(ind["e20"].iloc[-1])
    e50 = float(ind["e50"].iloc[-1])

    if leg.strategy == "Session_LDN":
        if ts.hour >= 21 or (ts.weekday() == 4 and ts.hour >= 20):
            return True, f"V8 {leg.leg_id} London session close ({ts.hour:02d}:00 UTC)"
        return False, ""

    if leg.strategy == "RSI2_MR":
        if direction == "long" and c > e5:
            return True, f"V8 {leg.leg_id} bounce target hit (close {c:.4f} > EMA5 {e5:.4f})"
        if direction == "short" and c < e5:
            return True, f"V8 {leg.leg_id} pullback target hit (close {c:.4f} < EMA5 {e5:.4f})"
        return False, ""

    if leg.strategy == "EMA20x50":
        if direction == "long" and e20 < e50:
            return True, f"V8 {leg.leg_id} EMA20 crossed back below EMA50"
        if direction == "short" and e20 > e50:
            return True, f"V8 {leg.leg_id} EMA20 crossed back above EMA50"
        return False, ""

    return False, ""

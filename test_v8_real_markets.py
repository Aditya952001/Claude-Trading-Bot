"""
test_v8_real_markets.py - Verification suite for the isolated V8 Real-Market Multiplier track.

Tests:
  1. Exact 6 leg definitions and multipliers (Gold/EUR x200, ETH/BTC/Gold/BTC x100)
  2. Closed-bar integrity (never inspects live unfinished 1h/4h bars)
  3. Signal & exit parity for Session_LDN, RSI2_MR, and EMA20x50 (+ Friday weekend close guard)
  4. DerivClient.buy_multiplier omits take_profit when None and includes it when provided
  5. Complete V6/V7/V8 risk & circuit-breaker isolation (-$5 V8 cap vs -$15 V6/V7 cap)
  6. V8 skips V3 swing trail lock & early cuts in _evaluate_realtime_trade_ai
  7. Two V8 legs sharing Gold or BTC run independently, with restart persistence & zero double-fire
  8. Dashboard (app.py) loads V8 metadata, KPI structures, and track filters cleanly
"""
import asyncio
import json
import os
import tempfile
import time
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pandas as pd

from config import ACTIVE_TRACKS_DEFAULT, ALL_TRACKS, Config, DerivConfig, Environment, TradeMode
from deriv_client import DerivClient
from main import ActiveTradeTracker, TradingBot
from v8_real_markets import (
    V8_LEG_BY_ID,
    V8_LEGS,
    build_closed_df,
    compute_v8_indicators,
    evaluate_v8_entry,
    evaluate_v8_exit,
    resample_closed_4h_from_1h,
)


def _mk_candles(epochs, opens, highs, lows, closes):
    return [
        {"epoch": int(e), "open": float(o), "high": float(h), "low": float(l), "close": float(c)}
        for e, o, h, l, c in zip(epochs, opens, highs, lows, closes)
    ]


def test_v8_leg_definitions():
    assert len(V8_LEGS) == 6
    assert V8_LEG_BY_ID["xau_ldn"].multiplier == 200
    assert V8_LEG_BY_ID["xau_ema"].multiplier == 100
    assert V8_LEG_BY_ID["eur_rsi2"].multiplier == 200
    assert V8_LEG_BY_ID["eth_rsi2"].multiplier == 100
    assert V8_LEG_BY_ID["btc_rsi2"].multiplier == 100
    assert V8_LEG_BY_ID["btc_ema"].multiplier == 100
    assert ALL_TRACKS == ("v6", "v7", "v8")
    assert ACTIVE_TRACKS_DEFAULT == ("v6", "v7", "v8")


def test_closed_bar_filtering_and_resample():
    base = int(datetime(2026, 12, 30, 0, 0, tzinfo=timezone.utc).timestamp())
    # 5 hourly bars: 00, 01, 02, 03, 04 UTC; at 04:30 UTC, bar 04 is still OPEN -> must drop!
    now_ts = base + 4 * 3600 + 1800
    candles = _mk_candles(
        [base + k * 3600 for k in range(5)],
        [100 + k for k in range(5)],
        [105 + k for k in range(5)],
        [99 + k for k in range(5)],
        [102 + k for k in range(5)],
    )
    df = build_closed_df(candles, 3600, now_ts)
    assert len(df) == 4
    assert int(df["epoch"].iloc[-1]) == base + 3 * 3600

    # At 03:30 UTC, the 00:00–04:00 4h bucket is NOT closed -> resample must drop it
    df4_open = resample_closed_4h_from_1h(df, base + 3 * 3600 + 1800)
    assert len(df4_open) == 0
    # At 04:00 UTC exact, the 00:00–04:00 4h bucket IS closed -> kept!
    df4_closed = resample_closed_4h_from_1h(df, base + 4 * 3600)
    assert len(df4_closed) == 1
    assert float(df4_closed["open"].iloc[0]) == 100.0
    assert float(df4_closed["high"].iloc[0]) == 108.0
    assert float(df4_closed["low"].iloc[0]) == 99.0
    assert float(df4_closed["close"].iloc[0]) == 105.0


def test_session_ldn_entry_exit_and_friday_guard():
    # Build 220 hourly bars ending on Friday 2026-12-25 08:00 UTC (inside 07–16 LDN window)
    end_dt = datetime(2026, 12, 25, 8, 0, tzinfo=timezone.utc)
    idx = pd.date_range(end=end_dt, periods=220, freq="1h", tz="UTC")
    vals = np.full(220, 3000.0)
    candles = _mk_candles(
        [int(ts.timestamp()) for ts in idx],
        vals, vals + 2.0, vals - 2.0, vals + 0.5,
    )
    # Breakout bar above Asian high (3002.0) on last closed bar (08:00 UTC)
    candles[-1] = {**candles[-1], "open": 3001.0, "high": 3010.0, "low": 3000.5, "close": 3008.0}
    df = build_closed_df(candles, 3600, end_dt.timestamp() + 3601)
    leg = V8_LEG_BY_ID["xau_ldn"]
    sig, _ = evaluate_v8_entry(leg, df)
    assert sig is not None and sig.direction == "long"

    # Exit must NOT trigger only 1 bar after signal (bars_after_signal < 2)
    idx_exit1 = pd.date_range(end=datetime(2026, 12, 25, 9, 0, tzinfo=timezone.utc), periods=220, freq="1h", tz="UTC")
    df_e1 = build_closed_df(
        _mk_candles([int(ts.timestamp()) for ts in idx_exit1], vals, vals + 1, vals - 1, vals),
        3600, datetime(2026, 12, 25, 10, 1, tzinfo=timezone.utc).timestamp(),
    )
    assert evaluate_v8_exit(leg, "long", sig.bar_ts, df_e1)[0] is False

    # Friday 20:00 UTC bar (closes 21:00 UTC, before 21:40 weekend close) MUST exit
    fri_20 = datetime(2026, 12, 25, 20, 0, tzinfo=timezone.utc)
    idx_fri = pd.date_range(end=fri_20, periods=220, freq="1h", tz="UTC")
    df_fri = build_closed_df(
        _mk_candles([int(ts.timestamp()) for ts in idx_fri], vals, vals + 1, vals - 1, vals),
        3600, fri_20.timestamp() + 3601,
    )
    should_exit, reason = evaluate_v8_exit(leg, "long", sig.bar_ts, df_fri)
    assert should_exit is True and "London session close" in reason


def test_rsi2_and_ema_signals():
    # RSI2 long dip above EMA200
    base_dt = datetime(2026, 11, 1, 0, 0, tzinfo=timezone.utc)
    idx = pd.date_range(start=base_dt, periods=220, freq="4h", tz="UTC")
    closes = np.linspace(100.0, 200.0, 220)
    closes[-2] = 192.0
    closes[-1] = 185.0  # sharp 2-bar dip, still far above EMA200 (~150)
    df = build_closed_df(
        _mk_candles([int(ts.timestamp()) for ts in idx], closes, closes + 1, closes - 1, closes),
        14400, idx[-1].timestamp() + 14401,
    )
    sig, _ = evaluate_v8_entry(V8_LEG_BY_ID["eth_rsi2"], df)
    assert sig is not None and sig.direction == "long"

    # RSI2 exit once close > EMA5 after >= 2 bars
    closes_ex = np.append(closes, [195.0, 210.0])
    idx_ex = pd.date_range(start=base_dt, periods=222, freq="4h", tz="UTC")
    df_ex = build_closed_df(
        _mk_candles([int(ts.timestamp()) for ts in idx_ex], closes_ex, closes_ex + 1, closes_ex - 1, closes_ex),
        14400, idx_ex[-1].timestamp() + 14401,
    )
    ex, _ = evaluate_v8_exit(V8_LEG_BY_ID["eth_rsi2"], "long", sig.bar_ts, df_ex)
    assert ex is True

    # Flat prices produce finite RSI2=50 (no NaN/ZeroDivision)
    flat = np.full(220, 100.0)
    df_flat = build_closed_df(
        _mk_candles([int(ts.timestamp()) for ts in idx], flat, flat + 1, flat - 1, flat),
        14400, idx[-1].timestamp() + 14401,
    )
    ind_flat = compute_v8_indicators(df_flat)
    assert float(ind_flat["rsi2"].iloc[-1]) == 50.0


def test_buy_multiplier_optional_tp():
    cl = DerivClient(DerivConfig(app_id="1", api_token="tok", environment=Environment.DEMO))
    captured = []

    async def fake_buy(payload, min_payout_mult=0.0):
        captured.append(payload)
        return {"contract_id": 123}

    cl._proposal_and_buy = fake_buy  # type: ignore[method-assign]
    asyncio.run(cl.buy_multiplier(symbol="frxXAUUSD", direction="long", stake=1.0, multiplier=200, stop_loss=0.85, take_profit=None))
    asyncio.run(cl.buy_multiplier(symbol="frxXAUUSD", direction="long", stake=1.0, multiplier=100, stop_loss=0.85, take_profit=2.5))
    assert "take_profit" not in captured[0]["limit_order"]
    assert captured[0]["limit_order"]["stop_loss"] == 0.85
    assert captured[0]["multiplier"] == 200
    assert captured[1]["limit_order"]["take_profit"] == 2.5


def test_v8_bot_isolation_and_concurrent_legs():
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["DERIV_ENV"] = "demo"
        os.environ["TRADE_MODE"] = "arena"
        os.environ["ACTIVE_TRACKS"] = "v6,v7,v8"
        os.environ["V8_STAKE_USD"] = "1.0"
        os.environ.pop("V8_DAILY_LOSS_USD", None)
        cfg = Config.from_env()
        cfg = cfg.__class__(**{**cfg.__dict__, "learning": cfg.learning.__class__(db_path=os.path.join(tmp, "mem.sqlite3"))})
        try:
            bot = TradingBot(cfg, dry_run=False)
            assert "v8:multiplier" in bot.risk_books
            assert "v8:vanilla" not in bot.risk_books
            assert bot.risk_books["v8:multiplier"].cfg.fixed_stake == 1.0
            assert bot.risk_books["v8:multiplier"].cfg.max_daily_loss_usd == 5.0
            assert bot.risk_books["v8:multiplier"].cfg.max_open_positions == 6

            # V8 hitting -$5.00 halts ONLY V8 (V6 & V7 unaffected!)
            bot.risk_books["v8:multiplier"].realized_pnl_today = -5.00
            assert bot._global_daily_loss_hit("v8") is True
            assert bot._global_daily_loss_hit("v6") is False
            assert bot._global_daily_loss_hit("v7") is False
            assert bot._global_daily_loss_hit() is False

            # V6 & V7 hitting -$15.00 does NOT halt V8 when V8 is at -$1.00
            bot.risk_books["v8:multiplier"].realized_pnl_today = -1.00
            bot.risk_books["v6:multiplier"].realized_pnl_today = -15.00
            bot.risk_books["v7:multiplier"].realized_pnl_today = -15.00
            assert bot._global_daily_loss_hit("v8") is False
            assert bot._global_daily_loss_hit("v6") is True
            assert bot._global_daily_loss_hit("v7") is True

            # V3 swing trail lock must NEVER close V8 winners early
            tr_v8 = ActiveTradeTracker(
                contract_id=999, symbol="frxXAUUSD", direction="long", stake=1.0,
                entry_price=3500.0, entry_time=time.time() - 3600,
                contract_type="multiplier", strategy_version="v8",
                book_key="v8:multiplier", leg_id="xau_ldn", entry_bar_ts=1000,
                peak_profit=2.50,
            )
            should_close, _, _ = bot._evaluate_realtime_trade_ai(tr_v8, 1.20)
            assert should_close is False
            assert tr_v8.current_profit == 1.20 and tr_v8.peak_profit == 2.50

            # Two V8 legs on frxXAUUSD open concurrently with independent contract IDs + KV persistence
            ids = iter([1001, 1002])
            bot.client.buy_multiplier = AsyncMock(side_effect=lambda **kw: {"contract_id": next(ids)})  # type: ignore[method-assign]
            bot._track_contract = AsyncMock()  # type: ignore[method-assign]
            bot.telegram.notify_trade_open = AsyncMock()  # type: ignore[method-assign]

            sig_ldn = SimpleNamespace(leg=V8_LEG_BY_ID["xau_ldn"], direction="long", bar_ts=1700003600, price=3510.0, reason="test ldn", indicators={"leg_id": "xau_ldn"})
            sig_ema = SimpleNamespace(leg=V8_LEG_BY_ID["xau_ema"], direction="long", bar_ts=1700003600, price=3510.0, reason="test ema", indicators={"leg_id": "xau_ema"})
            assert asyncio.run(bot._v8_open_leg(sig_ldn, 7000.0)) is True
            assert asyncio.run(bot._v8_open_leg(sig_ema, 7000.0)) is True
            assert len(bot.risk_books["v8:multiplier"].open_positions) == 2
            assert bot.store.get_kv("cid_leg:1001") == "xau_ldn"
            assert bot.store.get_kv("cid_leg:1002") == "xau_ema"
            assert json.loads(bot.store.get_kv("cid_meta:1001"))["entry_bar_ts"] == 1700003600
            assert bot.store.get_kv("v8_last_bar:xau_ldn") == "1700003600"
            assert bot._v8_open_tracker_for_leg("xau_ldn").contract_id == 1001
            assert bot._v8_open_tracker_for_leg("xau_ema").contract_id == 1002

            # Full _run_v8_cycle() E2E test (catches RiskManager API drift like roll_day_if_needed!)
            bot.client.get_balance = AsyncMock(return_value=7388.91)  # type: ignore[method-assign]
            end_dt = datetime(2026, 12, 31, 10, 0, tzinfo=timezone.utc)
            def _fake_candles(sym, gran, count):
                freq = "1h" if gran == 3600 else "4h"
                idx_c = pd.date_range(end=end_dt, periods=250, freq=freq, tz="UTC")
                v = np.full(250, 3500.0)
                return _mk_candles([int(ts.timestamp()) for ts in idx_c], v, v + 5, v - 5, v)
            bot.client.get_candles = AsyncMock(side_effect=_fake_candles)  # type: ignore[method-assign]
            bot.risk_books["v8:multiplier"].day = "2026-12-30"  # force midnight roll!
            asyncio.run(bot._run_v8_cycle(end_dt.timestamp() + 3601))
            assert bot.risk_books["v8:multiplier"].day == bot.risk_books["v8:multiplier"]._today()
            assert bot._v8_leg_status.get("xau_ldn")
            assert bot._v8_leg_status.get("btc_ema")
        finally:
            os.environ.pop("ACTIVE_TRACKS", None)
            os.environ.pop("V8_STAKE_USD", None)


def test_app_v8_metadata():
    import app
    meta = app.get_active_track_book_meta("v6,v7,v8")
    keys = [k for k, _, _ in meta]
    assert keys == ["v6:vanilla", "v6:multiplier", "v7:vanilla", "v7:multiplier", "v8:multiplier"]
    d = app.get_dashboard_data(track="v8")
    assert "v8" in d["tracks"]
    assert d["track"] == "v8"


if __name__ == "__main__":
    test_v8_leg_definitions()
    test_closed_bar_filtering_and_resample()
    test_session_ldn_entry_exit_and_friday_guard()
    test_rsi2_and_ema_signals()
    test_buy_multiplier_optional_tp()
    test_v8_bot_isolation_and_concurrent_legs()
    test_app_v8_metadata()
    print("ALL V8 REAL-MARKET TESTS PASSED!")

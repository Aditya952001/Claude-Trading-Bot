"""
test_v3_profit_engine.py - Full unit + async E2E verification suite for the
V3 3-Pillar Profit Engine (Real-Market 15m/1h Multipliers, 30m Turbos,
15m stpRNG Rise/Fall, Non-Ratchet Exits, and Live Dashboard UI).
"""
import asyncio
import json
import os
import tempfile
import time
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pandas as pd

import app
from config import (
    ACTIVE_TRACKS_DEFAULT,
    ALL_BOOK_TYPES,
    ALL_TRACKS,
    DEFAULT_SYMBOLS,
    PROFIT_PROFILE_V3_VERSION,
    SESSION_RESET_EPOCH,
    V3_ACTIVE_BOOKS,
    V6_ACTIVE_BOOKS,
    Config,
    DerivConfig,
    Environment,
    LearningConfig,
    RiskConfig,
    TradeMode,
)
from deriv_client import CandleFeed, DerivAPIError, DerivClient
from main import ActiveTradeTracker, TradingBot, _is_fx_weekend_closed
from memory_and_learning import MemoryStore
from risk_manager import METHOD_BENCH_PROFILES, RiskManager, TradeIntent
from strategy_engine import Signal, StrategyConfig, StrategyEngine, StrategyParams, compute_indicators


def _make_ohlc(n: int = 260, freq: str = "15min", start: str = "2026-12-10 08:00",
               drift: float = 0.001, base: float = 100.0) -> pd.DataFrame:
    idx = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    closes = base * np.exp(np.cumsum(np.full(n, drift)))
    for i in range(0, n, 5):
        closes[i] *= 0.9985
    highs = closes * 1.0015
    lows = closes * 0.9985
    opens = np.roll(closes, 1)
    opens[0] = base
    df = pd.DataFrame({"open": opens, "high": highs, "low": lows, "close": closes}, index=idx)
    df.attrs["bar_sec"] = 3600.0 if freq == "1h" else (900.0 if freq == "15min" else 60.0)
    return df


def _make_bot(tmp_db: str) -> TradingBot:
    cfg = Config(
        deriv=DerivConfig(app_id="1089", api_token="dummy_token", environment=Environment.DEMO),
        risk=RiskConfig(
            dynamic_profit_enabled=True,
            early_close_enabled=True,
            adaptive_bench_enabled=True,
            dynamic_loss_enabled=False,
            max_trades_per_day=0,
        ),
        learning=LearningConfig(db_path=tmp_db),
        trade_mode=TradeMode.ARENA,
    )
    return TradingBot(cfg, dry_run=False)


def test_v3_config_and_universe():
    print("\n--- Test 1: Parallel V6 + V7 Universe (10 Assets), Tracks, Books & Guards ---")
    syms = {s.symbol: s for s in DEFAULT_SYMBOLS}
    expected = {
        "cryBTCUSD", "cryETHUSD", "frxXAUUSD", "frxEURUSD", "frxGBPUSD", "frxUSDCHF", "frxUSDJPY", "frxAUDUSD",
        "R_25", "R_75",
    }
    assert set(syms.keys()) == expected, f"Unexpected symbols: {set(syms.keys())}"
    for bad in ("BOOM1000", "BOOM900", "CRASH1000", "CRASH900", "JD25", "JD50", "JD100", "1HZ75V", "1HZ90V", "1HZ10V", "1HZ100V", "R_50", "R_10", "stpRNG"):
        assert bad not in syms, f"Eliminated bleeder/retired {bad} still in DEFAULT_SYMBOLS!"
    assert syms["cryBTCUSD"].granularity == 300 and syms["cryBTCUSD"].multiplier == 200
    assert syms["cryETHUSD"].granularity == 900 and syms["cryETHUSD"].multiplier == 100
    assert syms["frxXAUUSD"].granularity == 900 and syms["frxXAUUSD"].multiplier == 100
    assert syms["frxEURUSD"].granularity == 300 and syms["frxEURUSD"].multiplier == 300
    assert syms["frxUSDJPY"].granularity == 900 and syms["frxUSDJPY"].multiplier == 300 and syms["frxUSDJPY"].supports_multiplier
    assert syms["frxAUDUSD"].granularity == 900 and syms["frxAUDUSD"].multiplier == 300 and syms["frxAUDUSD"].supports_multiplier
    assert syms["R_25"].supports_vanilla and not syms["R_25"].supports_touch_notouch and not syms["R_25"].supports_turbos
    assert syms["R_75"].supports_multiplier and syms["R_75"].multiplier == 50 and not syms["R_75"].supports_accumulator
    assert ALL_TRACKS == ("v6", "v7", "v8") and ACTIVE_TRACKS_DEFAULT == ("v6", "v7", "v8")
    assert V6_ACTIVE_BOOKS == ("vanilla", "multiplier")
    assert V3_ACTIVE_BOOKS == V6_ACTIVE_BOOKS and len(ALL_BOOK_TYPES) == 7
    cfg_default = Config(deriv=DerivConfig(app_id="1089", api_token="dummy", environment=Environment.DEMO))
    assert cfg_default.active_books == V6_ACTIVE_BOOKS
    assert cfg_default.active_tracks == ("v6", "v7", "v8")
    assert cfg_default.arena_unrestricted is False
    assert cfg_default.global_daily_loss_usd == 15.00
    assert cfg_default.per_book_daily_loss_usd == 12.00
    assert cfg_default.rf_allowed_assets == ("synthetic",)

    # Verify ACTIVE_BOOKS & ACTIVE_TRACKS env override
    os.environ["DERIV_API_TOKEN"] = "dummy_env_tok"
    os.environ["ACTIVE_BOOKS"] = "vanilla,multiplier"
    os.environ["ACTIVE_TRACKS"] = "v7"
    os.environ["GLOBAL_DAILY_LOSS_USD"] = "5.50"
    try:
        cfg_env = Config.from_env()
        assert cfg_env.active_books == ("vanilla", "multiplier")
        assert cfg_env.active_tracks == ("v7",)
        assert cfg_env.global_daily_loss_usd == 5.50
    finally:
        os.environ.pop("ACTIVE_BOOKS", None)
        os.environ.pop("ACTIVE_TRACKS", None)
        os.environ.pop("GLOBAL_DAILY_LOSS_USD", None)
        os.environ.pop("DERIV_API_TOKEN", None)

    assert RiskConfig().fixed_stake == 1.0
    assert RiskConfig().mult_sl_stake_frac == 0.85
    assert RiskConfig().mult_tp_stake_frac == 2.50
    assert RiskConfig().mult_trail_arm_frac == 0.85
    assert RiskConfig().mult_trail_lock_frac == 0.65
    assert PROFIT_PROFILE_V3_VERSION == "profit_profile_v7_structure_20261231"
    assert SESSION_RESET_EPOCH >= 1797998100.0
    print("✓ Test 1 passed: Parallel V6+V7 10-asset portfolio verified!")


def test_v3_strategy_gates():
    print("\n--- Test 2: V6 Real-Money Sniper Strategy Gates & Live Parity ---")
    eng = StrategyEngine(StrategyConfig(history_candles=300, min_candles=150))
    params = StrategyParams()

    # 1. cryBTCUSD 5m EMA9x21 requires ADX>=25; cryETHUSD 15m Donchian20 rejects 01:30 IST
    btc_raw = _make_ohlc(260, freq="5min", start="2026-12-15 00:00", drift=0.0005, base=40000.0)
    btc_ind = compute_indicators(btc_raw, eng.cfg)
    btc_ind.index = pd.DatetimeIndex(list(btc_ind.index[:-1]) + [pd.Timestamp("2026-12-16 20:00", tz="UTC")])  # 01:30 IST
    btc_ind.loc[btc_ind.index[-1], "adx"] = 24.5
    btc_ind.loc[btc_ind.index[-1], "ema_trend"] = 43000.0
    btc_ind.loc[btc_ind.index[-2], "ema_fast"] = 43100.0
    btc_ind.loc[btc_ind.index[-2], "ema_slow"] = 43150.0
    btc_ind.loc[btc_ind.index[-1], "ema_fast"] = 43220.0
    btc_ind.loc[btc_ind.index[-1], "ema_slow"] = 43180.0
    btc_ind.loc[btc_ind.index[-1], "close"] = 43300.0
    assert eng._evaluate_multiplier_v3(btc_ind, "cryBTCUSD", "crypto") is None
    assert eng.last_reject.get("cryBTCUSD") == "mult_adx_or_nan"
    btc_ind.loc[btc_ind.index[-1], "adx"] = 26.0
    sig_btc = eng._evaluate_multiplier_v3(btc_ind, "cryBTCUSD", "crypto")
    assert sig_btc is not None and sig_btc.direction == "long" and "EMA9x21" in sig_btc.duration_reason
    # cryETHUSD still rejects 00-06 IST dead zone (e.g. 20:00 UTC = 01:30 IST)
    assert eng._evaluate_multiplier_v3(btc_ind, "cryETHUSD", "crypto") is None
    assert eng.last_reject.get("cryETHUSD") == "mult_session"

    # 2. frxXAUUSD 15m EMA9x21+ADX>=25 inside 12-24 IST (07:00 UTC = 12:30 IST passes; 03:00 UTC = 08:30 IST rejected!)
    xau_raw = _make_ohlc(260, freq="15min", start="2026-12-14 00:00", drift=0.0005, base=3600.0)
    xau_ind = compute_indicators(xau_raw, eng.cfg)
    xau_ind.index = pd.DatetimeIndex(list(xau_ind.index[:-1]) + [pd.Timestamp("2026-12-16 07:00", tz="UTC")])  # 12:30 IST
    xau_ind.loc[xau_ind.index[-1], "adx"] = 26.5
    xau_ind.loc[xau_ind.index[-1], "ema_trend"] = 3650.0
    xau_ind.loc[xau_ind.index[-2], "ema_fast"] = 3670.0
    xau_ind.loc[xau_ind.index[-2], "ema_slow"] = 3675.0
    xau_ind.loc[xau_ind.index[-1], "ema_fast"] = 3685.0
    xau_ind.loc[xau_ind.index[-1], "ema_slow"] = 3680.0
    xau_ind.loc[xau_ind.index[-1], "close"] = 3695.0
    sig_xau = eng._evaluate_multiplier_v3(xau_ind, "frxXAUUSD", "commodities")
    assert sig_xau is not None and sig_xau.direction == "long", f"reject={eng.last_reject.get('frxXAUUSD')}"
    xau_asian_trap = xau_ind.copy()
    xau_asian_trap.index = pd.DatetimeIndex(list(xau_ind.index[:-1]) + [pd.Timestamp("2026-12-16 03:00", tz="UTC")])  # 08:30 IST
    assert eng._evaluate_multiplier_v3(xau_asian_trap, "frxXAUUSD", "commodities") is None
    assert eng.last_reject.get("frxXAUUSD") == "mult_session"

    # 2b. frxUSDJPY & frxAUDUSD 15m Pullback9+E200 require ADX>=24 inside 12-24 IST weekday window
    fx_ind = xau_ind.copy()
    fx_ind.loc[fx_ind.index[-1], "adx"] = 24.5
    fx_ind.loc[fx_ind.index[-1], "ema_trend"] = 3650.0
    fx_ind.loc[fx_ind.index[-1], "ema_higher_tf"] = 3600.0
    fx_ind.loc[fx_ind.index[-2], "ema_fast"] = 3680.0
    fx_ind.loc[fx_ind.index[-2], "close"] = 3675.0
    fx_ind.loc[fx_ind.index[-1], "ema_fast"] = 3682.0
    fx_ind.loc[fx_ind.index[-1], "close"] = 3690.0
    assert eng._evaluate_multiplier_v3(fx_ind, "frxUSDJPY", "forex", strategy_version="v6") is not None
    assert eng._evaluate_multiplier_v3(fx_ind, "frxAUDUSD", "forex", strategy_version="v6") is not None
    assert eng._evaluate_multiplier_v3(fx_ind, "R_50", "synthetic", strategy_version="v6") is None
    assert eng.last_reject.get("R_50") == "mult_v6_excluded"

    # 2b-v7. V7 Multiplier Option B: ONLY cryETHUSD (24/7 pullback + 1h top-down trend) allowed!
    eth_v7 = fx_ind.copy()
    eth_v7.index = pd.date_range("2026-12-14 03:30", periods=len(eth_v7), freq="15min", tz="UTC")
    eth_v7.loc[eth_v7.index[:-2], "close"] = np.linspace(3400.0, 3685.0, len(eth_v7) - 2)
    eth_v7.loc[eth_v7.index[-1], "adx"] = 22.5
    sig_eth_v7 = eng._evaluate_multiplier_v3(eth_v7, "cryETHUSD", "crypto", strategy_version="v7")
    assert sig_eth_v7 is not None and "V7" in sig_eth_v7.duration_reason
    # Counter-trend completed 1h bar blocks V7 cryETHUSD long bounce!
    eth_v7_1h_down = eth_v7.copy()
    eth_v7_1h_down.loc[eth_v7_1h_down.index[:-2], "close"] = np.linspace(4500.0, 3500.0, len(eth_v7_1h_down) - 2)
    assert eng._evaluate_multiplier_v3(eth_v7_1h_down, "cryETHUSD", "crypto", strategy_version="v7") is None
    assert eng.last_reject.get("cryETHUSD") == "mult_v7_1h_trend"

    for excluded_sym, cls in [
        ("cryBTCUSD", "crypto"), ("R_50", "synthetic"), ("R_10", "synthetic"),
        ("1HZ10V", "synthetic"), ("R_75", "synthetic"), ("frxUSDJPY", "forex"), ("frxEURUSD", "forex"),
    ]:
        assert eng._evaluate_multiplier_v3(btc_ind if cls != "forex" else fx_ind, excluded_sym, cls, strategy_version="v7") is None
        assert eng.last_reject.get(excluded_sym) == "mult_v7_excluded", (excluded_sym, eng.last_reject.get(excluded_sym))

    # Shared frxEURUSD 300s stream: V6 gates on 15m close (% 15 == 10), V7 excludes EUR
    eur_5m = _make_ohlc(900, freq="5min", start="2026-12-13 00:00", drift=0.0001, base=1.0800)
    eur_wait = eur_5m.copy()
    eur_wait.index = pd.date_range(end=pd.Timestamp("2026-12-16 12:05", tz="UTC"), periods=len(eur_wait), freq="5min")
    assert eng.evaluate("frxEURUSD", "forex", eur_wait, params, contract_type="multiplier", unrestricted=True, strategy_version="v6") is None
    assert eng.last_reject.get("frxEURUSD") == "mult_wait_15m_close"
    assert eng.evaluate("frxEURUSD", "forex", eur_wait, params, contract_type="multiplier", unrestricted=True, strategy_version="v7") is None
    assert eng.last_reject.get("frxEURUSD") == "mult_v7_excluded"

    # 2c. Synthetic R_75 1m->5m Donchian20+E50 Multiplier gates cleanly on 5m boundaries
    r75_1m = _make_ohlc(350, freq="1min", start="2026-12-16 08:00", drift=0.001, base=40000.0)
    r75_wait = r75_1m.copy()
    r75_wait.index = pd.DatetimeIndex(list(r75_wait.index[:-1]) + [pd.Timestamp("2026-12-16 13:52", tz="UTC")])  # min%5 != 4
    assert eng.evaluate("R_75", "synthetic", r75_wait, params, contract_type="multiplier", unrestricted=False) is None
    assert eng.last_reject.get("R_75") == "mult_wait_5m_close"
    r75_close = r75_1m.copy()
    r75_close.loc[r75_close.index[-5:], "close"] *= 1.03
    r75_close.loc[r75_close.index[-5:], "high"] *= 1.03
    sig_r75_m = eng.evaluate("R_75", "synthetic", r75_close, params, contract_type="multiplier", unrestricted=False)
    assert sig_r75_m is not None and "Donchian20" in sig_r75_m.duration_reason, eng.last_reject.get("R_75")

    # 3. Vanilla V6 (BOTH unrestricted=True and False parity!):
    # R_25 30m in (06-12 | 18-24 IST), 16<=adx<24, 36<rsi<64, |ext_z|<1.40;
    # CALL requires body>=0.40; PUT requires adx<22 & body>=0.50!
    tb_raw = _make_ohlc(220, freq="1min", drift=0.0005, base=3000.0)
    tb_ind = compute_indicators(tb_raw, eng.cfg)
    tb_ind.loc[tb_ind.index[:-4], "high"] = 3020.0
    tb_ind.loc[tb_ind.index[:-4], "low"] = 2995.0
    tb_ind.loc[tb_ind.index[:-4], "close"] = 3008.0
    tb_ind.loc[tb_ind.index[-4:-1], "close"] = 3009.5
    tb_ind.loc[tb_ind.index[-4:-1], "high"] = 3010.5
    tb_ind.loc[tb_ind.index[-4:-1], "low"] = 3008.5
    tb_ind.loc[tb_ind.index[-1], ["open", "high", "low", "close", "adx", "atr_pctile", "atr", "ema_fast", "ema_slow", "ema_trend", "rsi", "ext_trend_z", "body_ratio"]] = [
        3009.0, 3011.5, 3008.8, 3011.2, 20.5, 0.40, 2.0, 3010.5, 3010.0, 3000.0, 56.0, 0.60, 0.55
    ]
    tb_ind.index = pd.DatetimeIndex(list(tb_ind.index[:-1]) + [pd.Timestamp("2026-12-16 14:00", tz="UTC")])  # 19:30 IST allowed
    # Parity check: works even when unrestricted=False (Pre-Live / Live parity!)
    sig_vn_c = eng._evaluate_trend_option(tb_ind, "R_25", "synthetic", "vanilla", 18.0, False)
    assert sig_vn_c is not None and sig_vn_c.duration == 30 and sig_vn_c.direction == "long"

    # Weak candle body CALL rejected
    van_weak = tb_ind.copy()
    van_weak.loc[van_weak.index[-1], "body_ratio"] = 0.30
    assert eng._evaluate_trend_option(van_weak, "R_25", "synthetic", "vanilla", 18.0, False) is None
    assert eng.last_reject.get("R_25") == "vanilla_weak_candle"

    # PUT strict gate: adx=20.5, body=0.55, red candle, below EMA9, tight prev3 pause (<2.2 ATR) & close near EMA21 PASSES
    tb_put = tb_ind.copy()
    tb_put.loc[tb_put.index[:-4], "high"] = 2996.0
    tb_put.loc[tb_put.index[:-4], "low"] = 2978.0
    tb_put.loc[tb_put.index[:-4], "close"] = 2991.0
    tb_put.loc[tb_put.index[-4:-1], "close"] = 2990.0
    tb_put.loc[tb_put.index[-4:-1], "high"] = 2991.0
    tb_put.loc[tb_put.index[-4:-1], "low"] = 2989.0
    tb_put.loc[tb_put.index[-1], ["open", "high", "low", "close", "ema_fast", "ema_slow", "ema_trend", "rsi", "ext_trend_z", "adx", "body_ratio"]] = [
        2991.0, 2991.2, 2988.5, 2988.8, 2989.5, 2990.0, 3000.0, 44.0, -0.60, 20.5, 0.55
    ]
    sig_vn_p = eng._evaluate_trend_option(tb_put, "R_25", "synthetic", "vanilla", 18.0, False)
    assert sig_vn_p is not None and sig_vn_p.duration == 30 and sig_vn_p.direction == "short"
    assert eng._evaluate_trend_option(tb_put, "R_25", "synthetic", "vanilla", 18.0, True, strategy_version="v7").duration == 30
    tb_put_noisy = tb_put.copy()
    tb_put_noisy.loc[tb_put_noisy.index[-3], "high"] = 3000.0
    tb_put_noisy.loc[tb_put_noisy.index[-3], "low"] = 2980.0
    assert eng._evaluate_trend_option(tb_put_noisy, "R_25", "synthetic", "vanilla", 18.0, True, strategy_version="v7") is None
    assert eng.last_reject.get("R_25") == "vanilla_put_no_pause"

    # V7 Price-Action Structure checks (V6 untouched per Option 1!):
    # 1) RED falling candle CALL (exact Dec 31 11:09 screenshot bug!) blocked on V7, allowed on V6
    tb_red_call = tb_ind.copy()
    tb_red_call.loc[tb_red_call.index[-1], ["open", "high", "low", "close"]] = [3012.5, 3012.6, 3010.8, 3011.2]
    assert eng._evaluate_trend_option(tb_red_call, "R_25", "synthetic", "vanilla", 18.0, True, strategy_version="v7") is None
    assert eng.last_reject.get("R_25") == "vanilla_candle_dir"
    assert eng._evaluate_trend_option(tb_red_call, "R_25", "synthetic", "vanilla", 18.0, True, strategy_version="v6") is not None
    # 2) Close below EMA9 CALL (exact Dec 31 11:11 screenshot bug!) blocked on V7, allowed on V6
    tb_below_ef = tb_ind.copy()
    tb_below_ef.loc[tb_below_ef.index[-1], "ema_fast"] = 3015.0
    assert eng._evaluate_trend_option(tb_below_ef, "R_25", "synthetic", "vanilla", 18.0, True, strategy_version="v7") is None
    assert eng.last_reject.get("R_25") == "vanilla_candle_dir"
    assert eng._evaluate_trend_option(tb_below_ef, "R_25", "synthetic", "vanilla", 18.0, True, strategy_version="v6") is not None
    # 3) Falling-knife 3m slope blocked on V7
    tb_knife = tb_ind.copy()
    tb_knife.loc[tb_knife.index[-4], "close"] = 3013.0
    assert eng._evaluate_trend_option(tb_knife, "R_25", "synthetic", "vanilla", 18.0, True, strategy_version="v7") is None
    assert eng.last_reject.get("R_25") == "vanilla_falling_knife"
    # 4) Green candle PUT blocked on V7
    tb_grn_put = tb_put.copy()
    tb_grn_put.loc[tb_grn_put.index[-1], ["open", "high", "low", "close"]] = [2987.5, 2989.2, 2987.4, 2988.8]
    assert eng._evaluate_trend_option(tb_grn_put, "R_25", "synthetic", "vanilla", 18.0, True, strategy_version="v7") is None
    assert eng.last_reject.get("R_25") == "vanilla_candle_dir"
    # 5) Freshness cap (<=1.20 CALL, <=1.00 PUT) & 2h S&R Room (>=1.20 ATR) on V7 ONLY (V6 untouched!)
    tb_chase = tb_ind.copy()
    tb_chase.loc[tb_chase.index[-1], ["open", "high", "low", "close", "ema_fast"]] = [3011.5, 3013.0, 3011.4, 3012.8, 3012.0]  # ext=1.40 > 1.20
    assert eng._evaluate_trend_option(tb_chase, "R_25", "synthetic", "vanilla", 18.0, True, strategy_version="v7") is None
    assert eng.last_reject.get("R_25") == "vanilla_chasing_ema"
    assert eng._evaluate_trend_option(tb_chase, "R_25", "synthetic", "vanilla", 18.0, True, strategy_version="v6") is not None
    tb_sr_ceil = tb_ind.copy()
    tb_sr_ceil.loc[tb_sr_ceil.index[-121:-4], "high"] = 3012.0  # ceiling room = 0.40 ATR < 1.20
    assert eng._evaluate_trend_option(tb_sr_ceil, "R_25", "synthetic", "vanilla", 18.0, True, strategy_version="v7") is None
    assert eng.last_reject.get("R_25") == "vanilla_sr_ceiling"
    assert eng._evaluate_trend_option(tb_sr_ceil, "R_25", "synthetic", "vanilla", 18.0, True, strategy_version="v6") is not None
    tb_sr_flr = tb_put.copy()
    tb_sr_flr.loc[tb_sr_flr.index[-121:-4], "low"] = 2988.0  # floor room = 0.40 ATR < 1.20
    assert eng._evaluate_trend_option(tb_sr_flr, "R_25", "synthetic", "vanilla", 18.0, True, strategy_version="v7") is None
    assert eng.last_reject.get("R_25") == "vanilla_sr_floor"
    assert eng._evaluate_trend_option(tb_sr_flr, "R_25", "synthetic", "vanilla", 18.0, True, strategy_version="v6") is not None
    # 6) Dow Theory Lower Low breaks V7 CALL market structure (vanilla_ms_structure)
    tb_ll = tb_ind.copy()
    tb_ll.loc[tb_ll.index[-30], "low"] = 2992.0  # prev swing low
    tb_ll.loc[tb_ll.index[-10], "low"] = 2988.0  # lower swing low!
    assert eng._evaluate_trend_option(tb_ll, "R_25", "synthetic", "vanilla", 18.0, True, strategy_version="v7") is None
    assert eng.last_reject.get("R_25") == "vanilla_ms_structure"
    # 7) Top-down 5m bearish blocks V7 CALL on 600-bar 1m frame
    mtf_raw = _make_ohlc(600, freq="1min", drift=0.0001, base=3000.0)
    mtf_ind = compute_indicators(mtf_raw, eng.cfg)
    mtf_ind.index = pd.date_range("2026-12-16 04:04", periods=len(mtf_ind), freq="1min", tz="UTC")  # ends 14:03 UTC (19:33 IST); [-4:-1] in incomplete 14:00 5m bar
    mtf_ind.loc[mtf_ind.index[:-4], "high"] = 3020.0
    mtf_ind.loc[mtf_ind.index[:-4], "low"] = 2995.0
    mtf_ind.loc[mtf_ind.index[:-4], "close"] = np.linspace(3018.0, 3002.0, len(mtf_ind) - 4)  # falling 5m trend!
    mtf_ind.loc[mtf_ind.index[-4:-1], "close"] = 3009.5
    mtf_ind.loc[mtf_ind.index[-4:-1], "high"] = 3010.5
    mtf_ind.loc[mtf_ind.index[-4:-1], "low"] = 3008.5
    mtf_ind.loc[mtf_ind.index[-1], ["open", "high", "low", "close", "adx", "atr_pctile", "atr", "ema_fast", "ema_slow", "ema_trend", "rsi", "ext_trend_z", "body_ratio"]] = [
        3009.0, 3011.5, 3008.8, 3011.2, 20.5, 0.40, 2.0, 3010.5, 3010.0, 3000.0, 56.0, 0.60, 0.55
    ]
    assert eng._evaluate_trend_option(mtf_ind, "R_25", "synthetic", "vanilla", 18.0, True, strategy_version="v7") is None
    assert eng.last_reject.get("R_25") == "vanilla_mtf_trend"
    tb_put_hi_adx = tb_put.copy()
    tb_put_hi_adx.loc[tb_put_hi_adx.index[-1], "adx"] = 22.8
    assert eng._evaluate_trend_option(tb_put_hi_adx, "R_25", "synthetic", "vanilla", 18.0, False) is None
    assert eng.last_reject.get("R_25") == "vanilla_put_strict"

    # Non-R_25 rejected; 15:00 IST & 02:00 IST night rejected on BOTH V6 and V7!
    assert eng._evaluate_trend_option(tb_ind, "R_10", "synthetic", "vanilla", 18.0, True) is None
    van_15 = tb_ind.copy()
    van_15.index = pd.DatetimeIndex(list(tb_ind.index[:-1]) + [pd.Timestamp("2026-12-16 09:30", tz="UTC")])  # 15:00 IST
    assert eng._evaluate_trend_option(van_15, "R_25", "synthetic", "vanilla", 18.0, True, strategy_version="v6") is None
    assert eng._evaluate_trend_option(van_15, "R_25", "synthetic", "vanilla", 18.0, True, strategy_version="v7") is None
    assert eng.last_reject.get("R_25") == "vanilla_r25_window"

    # V7 30m R_25 ONLY across 06:00-11:45 IST and 18:00-24:00 IST (02:00 IST late night REJECTED!)
    sig_vn7_eve = eng._evaluate_trend_option(tb_ind, "R_25", "synthetic", "vanilla", 18.0, True, strategy_version="v7")
    assert sig_vn7_eve is not None and sig_vn7_eve.duration == 30
    van_night = tb_ind.copy()
    van_night.index = pd.DatetimeIndex(list(tb_ind.index[:-1]) + [pd.Timestamp("2026-12-16 20:30", tz="UTC")])  # 02:00 IST
    van_night.loc[van_night.index[-1], "adx"] = 20.5
    assert eng._evaluate_trend_option(van_night, "R_25", "synthetic", "vanilla", 18.0, True, strategy_version="v6") is None
    assert eng._evaluate_trend_option(van_night, "R_25", "synthetic", "vanilla", 18.0, True, strategy_version="v7") is None
    assert eng.last_reject.get("R_25") == "vanilla_r25_window"
    van_morn = tb_ind.copy()
    van_morn.index = pd.DatetimeIndex(list(tb_ind.index[:-1]) + [pd.Timestamp("2026-12-16 03:00", tz="UTC")])  # 08:30 IST
    sig_vn7_30m = eng._evaluate_trend_option(van_morn, "R_25", "synthetic", "vanilla", 18.0, True, strategy_version="v7")
    assert sig_vn7_30m is not None and sig_vn7_30m.duration == 30
    # 11:45 AM IST cutoff blocks deadzone spillover on V7 (11:40 IST passes; 11:46 IST rejected; V6 untouched!)
    van_1140 = tb_ind.copy()
    van_1140.index = pd.DatetimeIndex(list(tb_ind.index[:-1]) + [pd.Timestamp("2026-12-16 06:10", tz="UTC")])  # 11:40 IST
    assert eng._evaluate_trend_option(van_1140, "R_25", "synthetic", "vanilla", 18.0, True, strategy_version="v7") is not None
    van_1146 = tb_ind.copy()
    van_1146.index = pd.DatetimeIndex(list(tb_ind.index[:-1]) + [pd.Timestamp("2026-12-16 06:16", tz="UTC")])  # 11:46 IST
    assert eng._evaluate_trend_option(van_1146, "R_25", "synthetic", "vanilla", 18.0, True, strategy_version="v7") is None
    assert eng.last_reject.get("R_25") == "vanilla_r25_window"
    assert eng._evaluate_trend_option(van_1146, "R_25", "synthetic", "vanilla", 18.0, True, strategy_version="v6") is not None

    # 1HZ100V retired from BOTH V6 and V7 Vanillas!
    dc20_van = tb_ind.copy()
    dc20_van.loc[dc20_van.index[-1], ["close", "dc20_hi", "ema_trend", "rsi", "adx", "atr_pctile"]] = [
        2500.0, 2490.0, 2470.0, 62.0, 20.5, 0.48
    ]
    assert eng._evaluate_trend_option(dc20_van, "1HZ100V", "synthetic", "vanilla", 18.0, True, strategy_version="v6") is None
    assert eng._evaluate_trend_option(dc20_van, "1HZ100V", "synthetic", "vanilla", 18.0, True, strategy_version="v7") is None
    assert eng.last_reject.get("1HZ100V") == "vanilla_v3_curated_only"

    # 1HZ10V and 1HZ90V both retired from V6 & V7 Vanillas!
    for ret_sym in ("1HZ10V", "1HZ90V"):
        assert eng._evaluate_trend_option(dc20_van, ret_sym, "synthetic", "vanilla", 18.0, True, strategy_version="v6") is None
        assert eng._evaluate_trend_option(dc20_van, ret_sym, "synthetic", "vanilla", 18.0, True, strategy_version="v7") is None
        assert eng.last_reject.get(ret_sym) == "vanilla_v3_curated_only"

    # 4. Touch V6: STRICTLY ONETOUCH ONLY on R_25 (excl 09-15, ADX<20, atrp>=0.60) & 1HZ10V (06-12 IST, ADX<22, atrp>=0.45)!
    # NOTOUCH R_10 & 1HZ100V completely rejected! Live parity (unrestricted=False) enforced!
    tnt_ind = tb_ind.copy()
    tnt_ind.loc[tnt_ind.index[-1], ["atr_pctile", "adx", "atr_pct_med"]] = [0.75, 16.0, 0.0005]
    assert eng._evaluate_touch_notouch(tnt_ind, "R_10", "synthetic", False) is None
    assert eng.last_reject.get("R_10") == "tnt_v3_curated_only"
    assert eng._evaluate_touch_notouch(tnt_ind, "1HZ100V", "synthetic", False) is None
    assert eng.last_reject.get("1HZ100V") == "tnt_v3_curated_only"

    sig_r25_tnt = eng._evaluate_touch_notouch(tnt_ind, "R_25", "synthetic", False)  # 19:30 IST passes
    assert sig_r25_tnt is not None and sig_r25_tnt.contract_variant == "ONETOUCH" and sig_r25_tnt.duration == 3
    assert sig_r25_tnt.min_payout_mult >= 2.0
    tnt_r25_hiadx = tnt_ind.copy()
    tnt_r25_hiadx.loc[tnt_r25_hiadx.index[-1], "adx"] = 21.5
    assert eng._evaluate_touch_notouch(tnt_r25_hiadx, "R_25", "synthetic", False) is None
    assert eng.last_reject.get("R_25") == "tnt_r25_low_adx_only"

    # 1HZ10V ONLY 06-12 IST (03:00 UTC = 08:30 IST passes; 19:30 IST rejected)
    assert eng._evaluate_touch_notouch(tnt_ind, "1HZ10V", "synthetic", False) is None
    assert eng.last_reject.get("1HZ10V") == "tnt_1hz10v_window"
    tnt_1hz10_morn = tnt_ind.copy()
    tnt_1hz10_morn.index = pd.DatetimeIndex(list(tnt_ind.index[:-1]) + [pd.Timestamp("2026-12-16 03:00", tz="UTC")])  # 08:30 IST
    tnt_1hz10_morn.loc[tnt_1hz10_morn.index[-1], ["atr_pctile", "adx", "atr_pct_med"]] = [0.55, 18.0, 0.0005]
    sig_1hz10 = eng._evaluate_touch_notouch(tnt_1hz10_morn, "1HZ10V", "synthetic", False)
    assert sig_1hz10 is not None and sig_1hz10.contract_variant == "ONETOUCH" and sig_1hz10.duration == 3
    assert sig_1hz10.min_payout_mult == 1.40

    # Keep direct unit sanity for stpRNG / Turbos / HL / Accu helpers in case optional overrides are used
    hl_ind = compute_indicators(tb_raw, eng.cfg)
    hl_ind.loc[hl_ind.index[-1], ["adx", "atr_pctile", "rsi", "bb_pctb", "atr_pct_med"]] = [17.0, 0.30, 32.0, 0.12, 0.001]
    assert eng._evaluate_higher_lower(hl_ind, "R_50", "synthetic", params, None, True) is not None
    ac_ind = tb_ind.copy()
    ac_ind.index = pd.DatetimeIndex(list(tb_ind.index[:-1]) + [pd.Timestamp("2026-12-16 07:00", tz="UTC")])
    ac_ind.loc[ac_ind.index[-1], ["atr_pctile", "adx", "bb_pctb", "high", "low", "atr"]] = [0.22, 14.0, 0.50, 3001.0, 3000.0, 2.0]
    assert eng._evaluate_accumulator(ac_ind, "R_75", "synthetic", True) is not None
    stp_ind = compute_indicators(tb_raw, eng.cfg)
    stp_ind.loc[stp_ind.index[-1], ["rsi", "bb_pctb", "adx", "atr_pctile"]] = [33.0, 0.12, 18.0, 0.35]
    sig_stp = eng._evaluate_stprng_v3(stp_ind, "stpRNG", "synthetic")
    assert sig_stp is not None and sig_stp.direction == "long" and sig_stp.duration == 5 and sig_stp.duration_unit == "m"
    stp_hot = stp_ind.copy()
    stp_hot.loc[stp_hot.index[-1], "adx"] = 24.0
    assert eng._evaluate_stprng_v3(stp_hot, "stpRNG", "synthetic") is None
    assert eng.last_reject.get("stpRNG") == "stprng_mr_not_calm"
    print("✓ Test 2 passed: All 7 V5.1 method gates, 5m/30m setups & smooth barriers verified!")


def test_v3_risk_sizing_and_exits():
    print("\n--- Test 3: V3 Multiplier $0.85/$2.50 Limits, +$0.90 Trail & No Binary Peak Ratchet ---")
    with tempfile.TemporaryDirectory() as td:
        bot = _make_bot(os.path.join(td, "v3.sqlite3"))
        rm = RiskManager(bot.cfg.risk, store=bot.store, book="multiplier")
        intent = TradeIntent(
            symbol="cryBTCUSD", asset_class="crypto", direction="long",
            entry_price=43000.0, atr=250.0, confidence=0.80, regime="trend",
            multiplier=200, tick_age_sec=1.0, granularity=3600, contract_type="multiplier",
        )
        dec = rm.evaluate(intent, balance=1000.0)
        assert dec.approved and dec.order is not None
        assert dec.order.stake == 1.00
        assert dec.order.stop_loss_amount == 0.85, f"Expected $0.85 SL, got {dec.order.stop_loss_amount}"
        assert dec.order.take_profit_amount == 2.50, f"Expected $2.50 TP, got {dec.order.take_profit_amount}"

        # Adaptive Auto-Bench: 2 normal -$0.85 losses (-$1.70) MUST NOT bench cryBTCUSD (soft_day = -3.0)
        assert METHOD_BENCH_PROFILES["multiplier"]["soft_day"] == -3.0
        for cid in (101, 102):
            bot.store.log_open_trade(
                contract_id=cid, symbol="cryBTCUSD", asset_class="crypto", direction="long",
                entry_time=time.time() - 60, entry_price=43000.0, stake=1.0, multiplier=200,
                risk_amount=0.85, contract_type="multiplier",
            )
            bot.store.log_close_trade(cid, 42800.0, -0.85, exit_time=time.time())
        gate = rm.pair_gate_status("multiplier", "cryBTCUSD", now=time.time(), auto_update=True)
        assert gate["mode"] == "active", f"2 losses shouldn't bench V3 multiplier: {gate}"

        # Multiplier exits: +0.35 or -0.25 must NOT prematurely close; +0.95 peak pulling back to +0.60 MUST lock!
        now = time.time()
        tr_m = ActiveTradeTracker(contract_id=1, symbol="cryBTCUSD", direction="long", stake=1.0, entry_price=43000.0, entry_time=now, contract_type="multiplier")
        assert bot._evaluate_realtime_trade_ai(tr_m, 0.45, now=now + 10)[0] is False
        assert bot._evaluate_realtime_trade_ai(tr_m, -0.25, now=now + 20)[0] is False
        assert bot._evaluate_realtime_trade_ai(tr_m, 0.96, now=now + 30)[0] is False  # new high peak=0.96
        should_close, reason, act = bot._evaluate_realtime_trade_ai(tr_m, 0.60, now=now + 40)  # floor = 0.62 -> triggers!
        assert should_close and act == "profit" and "V3 SWING TRAIL LOCK" in reason, (should_close, reason)

        # Rise/Fall non-ratchet & peak_profit <8s guard: initial POC spike at +1s must NOT pollute peak_profit!
        tr_rf = ActiveTradeTracker(contract_id=2, symbol="stpRNG", direction="long", stake=1.0, entry_price=100.0, entry_time=now, contract_type="rise_fall", is_valid_to_sell=True, max_payout=1.95, expiry_time=now + 90.0)
        assert bot._evaluate_realtime_trade_ai(tr_rf, 0.93, now=now + 1)[0] is False
        assert tr_rf.peak_profit == 0.0, f"Initial <8s Deriv POC spike should not pollute peak_profit: {tr_rf.peak_profit}"
        assert bot._evaluate_realtime_trade_ai(tr_rf, 0.52, now=now + 10)[0] is False, "PEAK RATCHET must be disabled on rise_fall!"
        # Deep-ITM >= 90% (+0.86 of +0.95 max) with <= 60s left & >= 30s elapsed DOES lock cleanly
        sc_itm, r_itm, _ = bot._evaluate_realtime_trade_ai(tr_rf, 0.86, now=now + 40)
        assert sc_itm and "DEEP-ITM LOCK" in r_itm, (sc_itm, r_itm)

        # Higher/Lower R_50 OTM: elapsed>=30s, time_left<=60s, profit>=90% max_win (+1.45 of +1.59) MUST lock!
        tr_hl = ActiveTradeTracker(contract_id=3, symbol="R_50", direction="long", stake=1.0, entry_price=70.0, entry_time=now, contract_type="higher_lower", is_valid_to_sell=True, max_payout=2.59, expiry_time=now + 300.0)
        assert bot._evaluate_realtime_trade_ai(tr_hl, 1.48, now=now + 3)[0] is False
        assert tr_hl.peak_profit == 0.0, "Initial <8s Higher/Lower POC spike must not pollute peak_profit!"
        sc_hl, r_hl, _ = bot._evaluate_realtime_trade_ai(tr_hl, 1.45, now=now + 255)  # 45s left <= 60s, 91% of +1.59
        assert sc_hl and "DEEP-ITM LOCK" in r_hl, (sc_hl, r_hl)

        # Vanilla Option B stepped high-peak trailing:
        # +$1.80 -> +$1.15 triggers 65% floor ($1.17); +$4.00 holds at +$3.25 & locks at +$3.10 (78% floor = $3.12);
        # +$5.00 holds at +$4.35 & locks at +$4.25 (85% floor = $4.25).
        tr_vn = ActiveTradeTracker(contract_id=4, symbol="R_25", direction="long", stake=1.0, entry_price=3000.0, entry_time=now - 300, contract_type="vanilla", is_valid_to_sell=True, expiry_time=now + 600.0, bid_price=2.15)
        assert bot._evaluate_realtime_trade_ai(tr_vn, 1.10, now=now)[0] is False
        assert bot._evaluate_realtime_trade_ai(tr_vn, 0.75, now=now)[0] is False
        assert bot._evaluate_realtime_trade_ai(tr_vn, 1.80, now=now)[0] is False
        sc_vn, r_vn, _ = bot._evaluate_realtime_trade_ai(tr_vn, 1.15, now=now)
        assert sc_vn and "VANILLA PEAK TRAIL" in r_vn and "65%" in r_vn, (sc_vn, r_vn)

        tr_vn4 = ActiveTradeTracker(contract_id=40, symbol="R_25", direction="long", stake=1.0, entry_price=3000.0, entry_time=now - 300, contract_type="vanilla", is_valid_to_sell=True, expiry_time=now + 600.0, bid_price=4.10)
        assert bot._evaluate_realtime_trade_ai(tr_vn4, 4.00, now=now)[0] is False
        assert bot._evaluate_realtime_trade_ai(tr_vn4, 3.25, now=now)[0] is False
        sc_vn4, r_vn4, _ = bot._evaluate_realtime_trade_ai(tr_vn4, 3.10, now=now)
        assert sc_vn4 and "78%" in r_vn4, (sc_vn4, r_vn4)

        tr_vn5 = ActiveTradeTracker(contract_id=41, symbol="R_25", direction="long", stake=1.0, entry_price=3000.0, entry_time=now - 300, contract_type="vanilla", is_valid_to_sell=True, expiry_time=now + 600.0, bid_price=5.25)
        assert bot._evaluate_realtime_trade_ai(tr_vn5, 5.00, now=now)[0] is False
        assert bot._evaluate_realtime_trade_ai(tr_vn5, 4.35, now=now)[0] is False
        sc_vn5, r_vn5, _ = bot._evaluate_realtime_trade_ai(tr_vn5, 4.25, now=now)
        assert sc_vn5 and "85%" in r_vn5, (sc_vn5, r_vn5)

        # Tight 65% Peak Trail restored on V7 too (no 45% giveback) & no early sideways cut on ETH Multiplier!
        tr_vn7 = ActiveTradeTracker(contract_id=42, symbol="R_25", direction="long", stake=1.0, entry_price=3000.0, entry_time=now - 300, contract_type="vanilla", is_valid_to_sell=True, expiry_time=now + 600.0, bid_price=2.28, peak_profit=2.00, strategy_version="v7")
        sc_t7, r_t7, _ = bot._evaluate_realtime_trade_ai(tr_vn7, 1.28, now=now)
        assert sc_t7 and "VANILLA PEAK TRAIL" in r_t7 and "65%" in r_t7, (sc_t7, r_t7)

        tr_eth7 = ActiveTradeTracker(contract_id=43, symbol="cryETHUSD", direction="long", stake=1.0, entry_price=3000.0, entry_time=now - 62 * 60, contract_type="multiplier", peak_profit=0.12, strategy_version="v7")
        assert bot._evaluate_realtime_trade_ai(tr_eth7, -0.28, now=now)[0] is False  # No sideways early cut!

        # Proportional Vanilla Decay Shield for V7 3m (180s) expiry: 63s window (does NOT close at 100s left!)
        tr_vn3 = ActiveTradeTracker(contract_id=5, symbol="R_25", direction="long", stake=1.0, entry_price=3000.0, entry_time=now, contract_type="vanilla", is_valid_to_sell=True, expiry_time=now + 180.0, bid_price=1.80, peak_profit=1.00, strategy_version="v7")
        assert bot._evaluate_realtime_trade_ai(tr_vn3, 0.50, now=now + 80.0)[0] is False  # 100s left > 63s
        sc_vn3, r_vn3, _ = bot._evaluate_realtime_trade_ai(tr_vn3, 0.50, now=now + 130.0)  # 50s left <= 63s
        assert sc_vn3 and "VANILLA LATE DECAY SHIELD" in r_vn3, (sc_vn3, r_vn3)

        # Parallel Track Daily Loss Cap Isolation + V7 4-slot Vanilla concurrency!
        assert bot.risk_books["v7:vanilla"].max_positions == 4
        assert bot.risk_books["v6:vanilla"].max_positions == 2
        assert not bot._global_daily_loss_hit()
        assert not bot._global_daily_loss_hit("v6")
        assert not bot._global_daily_loss_hit("v7")
        bot.risk_books["v6:vanilla"].realized_pnl_today = -7.50
        bot.risk_books["v6:multiplier"].realized_pnl_today = -7.80
        assert bot._global_daily_loss_hit("v6") is True
        assert bot._global_daily_loss_hit("v7") is False
        assert bot._global_daily_loss_hit() is False, "V6 hitting -$15 must NOT halt V7!"
        bot.risk_books["v7:multiplier"].realized_pnl_today = -15.10
        assert bot._global_daily_loss_hit("v7") is True
        if "v8:multiplier" in bot.risk_books:
            assert bot._global_daily_loss_hit() is False, "V6+V7 hitting -$15 must NOT halt V8!"
            bot.risk_books["v8:multiplier"].realized_pnl_today = -5.10
            assert bot._global_daily_loss_hit("v8") is True
        assert bot._global_daily_loss_hit() is True
        assert bot._risk_snapshot()["daily_limit_hit"] is True
    print("✓ Test 3 passed: Parallel risk isolation, proportional 3m Vanilla decay shield & V6/V7 independent -$15 caps verified!")


def test_v3_async_e2e_and_dashboard():
    print("\n--- Test 4: Async E2E _process_symbol (BTC Mult, R_25 Vanilla, Past-Day Sync) + Dashboard ---")
    with tempfile.TemporaryDirectory() as td:
        bot = _make_bot(os.path.join(td, "v3_e2e.sqlite3"))
        bought = []
        sold = []

        async def mock_balance():
            return 1000.0

        async def mock_buy_mult(**kw):
            cid = 5000 + len(bought)
            bought.append(("multiplier", cid, kw))
            return {"contract_id": cid, "buy_price": kw["stake"], "payout": 0}

        async def mock_buy_turbo(**kw):
            cid = 6000 + len(bought)
            bought.append(("turbos", cid, kw))
            return {"contract_id": cid, "buy_price": kw["stake"], "payout": 0}

        async def mock_buy_rf(**kw):
            cid = 7000 + len(bought)
            bought.append(("rise_fall", cid, kw))
            return {"contract_id": cid, "buy_price": kw["stake"], "payout": 1.95}

        async def mock_sell(cid):
            sold.append(cid)
            return {"sold": cid}

        async def mock_sub(cid, cb):
            return None

        bot.client.get_balance = mock_balance
        bot.client.buy_multiplier = mock_buy_mult
        bot.client.buy_turbo = mock_buy_turbo
        bot.client.buy_rise_fall = mock_buy_rf
        bot.client.sell_contract = mock_sell
        bot.client.subscribe_contract = mock_sub

        # Seed capabilities cleanly for ETH (parallel V6+V7), BTC (V6 only), and R_25
        syms_cfg = {s.symbol: s for s in DEFAULT_SYMBOLS}
        for sym, freq in [("cryETHUSD", "1h"), ("cryBTCUSD", "1h"), ("R_25", "1min")]:
            df = _make_ohlc(260, freq=freq, start="2026-12-01 00:00", drift=0.001, base=1000.0)
            sc = syms_cfg[sym]
            feed = CandleFeed(sym, sc.granularity)
            bars = [{"epoch": int(ts.timestamp()), "open": float(r["open"]), "high": float(r["high"]),
                     "low": float(r["low"]), "close": float(r["close"])} for ts, r in df.iterrows()]
            feed._load_history(bars + [bars[-1]])
            feed.last_price = float(df["close"].iloc[-1])
            bot.symbols[sym] = sc
            bot.feeds[sym] = feed

        bot._pair_meta[("vanilla", "R_25")] = {"barrier": "+0.00"}
        from strategy_engine import Signal

        async def mock_buy_van(**kw):
            cid = 8000 + len(bought)
            bought.append(("vanilla", cid, kw))
            return {"contract_id": cid, "buy_price": kw["stake"], "payout": 0}

        bot.client.buy_vanilla = mock_buy_van

        assert bot._history_count_for("frxEURUSD", 300) == 900
        assert bot._history_count_for("R_75", 60) == 1250
        assert bot._history_count_for("R_25", 60) == 600
        assert bot._history_count_for("cryETHUSD", 900) == 400
        orig_eval = bot.strategy.evaluate
        def forced_v3_eval(sym, ac, frame, params, contract_type="rise_fall", unrestricted=False, strategy_version="v6"):
            ts = frame.index[-1]
            c = float(frame["close"].iloc[-1])
            if sym in ("cryETHUSD", "cryBTCUSD") and contract_type == "multiplier":
                return Signal(sym, ac, "long", 4.6, 0.85, "trend", c, 200.0, ts, {"adx": 26.0}, {}, duration=0, duration_unit="m", duration_reason=f"{strategy_version.upper()} EMA9x21")
            if sym == "R_25" and contract_type == "vanilla":
                vdur = 30
                return Signal(sym, ac, "long", 4.5, 0.78, "trend", c, 3.0, ts, {"adx": 20.0}, {}, duration=vdur, duration_unit="m", duration_reason=f"{strategy_version.upper()} VANILLA {vdur}m R_25 CALL")
            return None

        bot.strategy.evaluate = forced_v3_eval

        async def run():
            await bot._process_symbol("cryETHUSD")
            await bot._process_symbol("R_25")
            assert len(bought) == 4, f"Expected BOTH V6 & V7 parallel trades (2 ETH Mult + 2 R_25 Van), got {bought}"
            await bot._process_symbol("cryBTCUSD")
            assert len(bought) == 5 and bought[4][2]["symbol"] == "cryBTCUSD", f"Expected cryBTCUSD in V6 only, got {bought}"
            btc_only_db = {r["contract_id"]: r["strategy_version"] for r in bot.store.open_trades()}
            assert btc_only_db[bought[4][1]] == "v6"
            assert bought[0][0] == "multiplier" and bought[0][2]["stop_loss"] == 0.85 and bought[0][2]["take_profit"] == 2.50
            assert bought[1][0] == "multiplier" and bought[1][2]["stop_loss"] == 0.85 and bought[1][2]["take_profit"] == 2.50
            assert bought[2][0] == "vanilla" and bought[2][2]["duration"] == 30
            assert bought[3][0] == "vanilla" and bought[3][2]["duration"] == 30
            assert btc_only_db[bought[0][1]] == "v6" and btc_only_db[bought[1][1]] == "v7"
            assert btc_only_db[bought[2][1]] == "v6" and btc_only_db[bought[3][1]] == "v7"

            # Verify V7 R_25 Winner-Only 2-Stacking: <5m blocked; underwater blocked; >=5m winning same-dir opens 2nd (max 2)!
            v7_r25_cid = bought[3][1]
            await bot._process_symbol("R_25")
            assert len(bought) == 5, f"Must not stack before 5m gap, got {bought}"
            bot._active_trackers[v7_r25_cid].entry_time = time.time() - 310.0
            bot.risk_books["v7:vanilla"].open_positions[v7_r25_cid].opened_at = time.time() - 310.0
            rm_v7v = bot.risk_books["v7:vanilla"]
            opp_dec = rm_v7v.evaluate(TradeIntent("R_25", "synthetic", "short", 1000.0, 3.0, 0.80, "trend", 0, 1.0, 60, "vanilla", 30, "m"), 5000.0)
            assert not opp_dec.approved and "same direction" in "; ".join(opp_dec.reasons), opp_dec.reasons
            # Unpriced (entry_price==0.0) AND underwater 1st trade MUST NOT stack (no averaging down!)
            bot._active_trackers[v7_r25_cid].entry_price = 0.0
            await bot._process_symbol("R_25")
            assert len(bought) == 5, f"Must NOT stack when 1st trade entry_price is unpriced (0.0), got {bought}"
            bot._active_trackers[v7_r25_cid].entry_price = bot.feeds["R_25"].last_price + 5.0
            await bot._process_symbol("R_25")
            assert len(bought) == 5, f"Must NOT stack while 1st trade is underwater, got {bought}"
            # Verify plain-English live scan status recorded cleanly for dashboard
            scan_raw = bot.store.get_kv("live_scan_status")
            assert scan_raw and "stack_not_winning" in scan_raw and "not winning" in scan_raw, scan_raw
            # Winning 1st trade stacks cleanly!
            bot._active_trackers[v7_r25_cid].entry_price = bot.feeds["R_25"].last_price - 5.0
            bot._active_trackers[v7_r25_cid].bid_price = 1.45
            await bot._process_symbol("R_25")
            assert len(bought) == 6 and bought[5][0] == "vanilla", f"Expected 2nd winning same-dir V7 R_25 stack, got {bought}"
            assert len([t for t in bot._active_trackers.values() if t.symbol == "R_25" and t.strategy_version == "v7"]) == 2
            max2_dec = rm_v7v.evaluate(TradeIntent("R_25", "synthetic", "long", 1000.0, 3.0, 0.80, "trend", 0, 1.0, 60, "vanilla", 30, "m"), 5000.0)
            assert not max2_dec.approved and "already open" in "; ".join(max2_dec.reasons), max2_dec.reasons
            # 0m after WIN, 15m (900s) cool-off after LOSS!
            c2 = bought[5][1]
            rm_v7v.register_close(v7_r25_cid, 1.20)
            bot._active_trackers.pop(v7_r25_cid, None)
            win_dec = rm_v7v.evaluate(TradeIntent("R_25", "synthetic", "long", 1000.0, 3.0, 0.80, "trend", 0, 1.0, 60, "vanilla", 30, "m"), 5000.0)
            assert not any("cool-off" in r for r in win_dec.reasons), win_dec.reasons
            rm_v7v.register_close(c2, -1.00)
            bot._active_trackers.pop(c2, None)
            loss_dec = rm_v7v.evaluate(TradeIntent("R_25", "synthetic", "long", 1000.0, 3.0, 0.80, "trend", 0, 1.0, 60, "vanilla", 30, "m"), 5000.0)
            assert not loss_dec.approved and "15m loss cool-off" in "; ".join(loss_dec.reasons), loss_dec.reasons
            rm_v7v.last_loss_ts["R_25"] = time.time() - 905.0
            await bot._process_symbol("R_25")
            assert len(bought) == 7, f"Expected re-entry after 15m loss cool-off elapsed, got {bought}"

            # Verify live POC tick triggers V3 SWING TRAIL LOCK on ETH Multiplier once peak >= +0.90 -> falls <= 65%
            eth_cid = bought[0][1]
            await bot._on_contract_update(eth_cid, {"proposal_open_contract": {"contract_id": eth_cid, "entry_tick": 1200.0, "profit": 1.10}})
            await bot._on_contract_update(eth_cid, {"proposal_open_contract": {"contract_id": eth_cid, "entry_tick": 1200.0, "profit": 0.68}})
            assert eth_cid in sold, f"Expected ETH V3 Swing Trail close at +0.68 <= 0.65*1.10, sold={sold}"

            # Verify V7 FX 8h time-horizon cap closes a V7 FX position >=8h old
            syms_all = {s.symbol: s for s in DEFAULT_SYMBOLS}
            bot.symbols["frxXAUUSD"] = syms_all["frxXAUUSD"]
            bot.feeds["frxXAUUSD"] = bot.feeds["cryETHUSD"]
            bot._active_trackers[88801] = ActiveTradeTracker(
                88801, "frxXAUUSD", "long", 1.0, 3600.0, time.time() - 8 * 3600 - 30,
                contract_type="multiplier", strategy_version="v7", book_key="v7:multiplier",
            )
            await bot._process_symbol("frxXAUUSD")
            assert 88801 in sold, f"Expected V7 FX 8h cap to sell contract 88801, sold={sold}"

            # Verify past-day broker backfill stores prior-day closed trades without counting toward today's cap
            from datetime import datetime, timezone, timedelta
            ist = timezone(timedelta(hours=5, minutes=30))
            midnight_ist = int(datetime.now(timezone.utc).astimezone(ist).replace(hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc).timestamp())
            yest_ts = midnight_ist - 3600
            async def mock_req(payload):
                if payload.get("date_to") and payload["date_to"] < midnight_ist:
                    return {"profit_table": {"transactions": [
                        {"contract_id": 991001, "purchase_time": yest_ts, "sell_time": yest_ts + 180,
                         "buy_price": 1.0, "sell_price": 2.15, "contract_type": "MULTUP", "shortcode": "MULTUP_R_75_1.00_50"}
                    ]}}
                return {"profit_table": {"transactions": []}}
            bot.client.request = mock_req
            await bot._sync_recent_broker_trades(include_past_days=True)
            assert bot.store.get_day_stats(1)["total_trades"] >= 1
            assert bot.store.get_day_stats(0)["total_trades"] == 0, "Past-day sync must not count toward today's cap!"

            # Verify sync_broker_transactions disambiguates V6 vs V7 twins, 06-12 30m Vanilla pairs, off-window ETH & solo pre-cutover BTC across separate batches
            from memory_and_learning import MemoryStore
            s_re = MemoryStore(os.path.join(td, "resync_test.sqlite3"))
            ts_0935 = int(datetime(2026, 12, 24, 9, 35, 5, tzinfo=ist).timestamp())
            ts_0300 = int(datetime(2026, 12, 24, 3, 0, 7, tzinfo=ist).timestamp())
            ts_0245 = int(datetime(2026, 12, 24, 2, 45, 7, tzinfo=ist).timestamp())
            ts_0340 = int(datetime(2026, 12, 24, 3, 40, 6, tzinfo=ist).timestamp())
            # Insert higher-cid V7 twin in batch 1 and lower-cid V6 twin in batch 2 to prove batch-split safety!
            s_re.sync_broker_transactions([
                {"contract_id": 980002, "purchase_time": ts_0935 + 1, "sell_time": ts_0935 + 1700, "buy_price": 1.0, "sell_price": 1.38, "contract_type": "VANILLALONGPUT", "shortcode": f"VANILLALONGPUT_R_25_1.00_{ts_0935+1}_{ts_0935+1801}_S10P_0.4_0"},
                {"contract_id": 980003, "purchase_time": ts_0300, "sell_time": ts_0300 + 2800, "buy_price": 1.0, "sell_price": 1.85, "contract_type": "MULTUP", "shortcode": "MULTUP_cryETHUSD_1.00_100"},
                {"contract_id": 980004, "purchase_time": ts_0245, "sell_time": ts_0245 + 2900, "buy_price": 1.0, "sell_price": 0.09, "contract_type": "MULTDOWN", "shortcode": "MULTDOWN_cryBTCUSD_1.00_200"},
                {"contract_id": 980006, "purchase_time": ts_0340 + 2, "sell_time": ts_0340 + 2000, "buy_price": 1.0, "sell_price": 0.13, "contract_type": "MULTUP", "shortcode": "MULTUP_cryBTCUSD_1.00_200"},
                {"contract_id": 980007, "purchase_time": ts_0935 + 3, "sell_time": ts_0935 + 603, "buy_price": 1.0, "sell_price": 2.40, "contract_type": "VANILLALONGCALL", "shortcode": f"VANILLALONGCALL_1HZ100V_1.00_{ts_0935+3}_{ts_0935+603}_S10P_0.22_0"},
                {"contract_id": 980008, "purchase_time": ts_0935 + 4, "sell_time": ts_0935 + 604, "buy_price": 1.0, "sell_price": 0.00, "contract_type": "VANILLALONGPUT", "shortcode": f"VANILLALONGPUT_1HZ90V_1.00_{ts_0935+4}_{ts_0935+604}_S10P_0.026_0"},
            ])
            s_re.sync_broker_transactions([
                {"contract_id": 980001, "purchase_time": ts_0935, "sell_time": ts_0935 + 1700, "buy_price": 1.0, "sell_price": 1.45, "contract_type": "VANILLALONGPUT", "shortcode": f"VANILLALONGPUT_R_25_1.00_{ts_0935}_{ts_0935+1800}_S10P_0.4_0"},
                {"contract_id": 980005, "purchase_time": ts_0340, "sell_time": ts_0340 + 2000, "buy_price": 1.0, "sell_price": 0.11, "contract_type": "MULTUP", "shortcode": "MULTUP_cryBTCUSD_1.00_200"},
            ])
            re_map = {r["contract_id"]: r["strategy_version"] for r in s_re._db.execute("SELECT contract_id, strategy_version FROM trades").fetchall()}
            assert re_map == {980001: "v6", 980002: "v7", 980003: "v7", 980004: "v7", 980005: "v6", 980006: "v7", 980007: "v7", 980008: "v7"}, re_map

            # Verify _recover_open_trades cleanly adopts Vanilla (V7 3m vs V6 30m + 1HZ* V7-only), restores bars_held age, and disambiguates V6/V7 duplicates
            async def mock_portfolio():
                now_p = time.time()
                ts_morn = datetime(2026, 12, 24, 9, 0, tzinfo=ist).timestamp()
                return [
                    {"contract_id": 992001, "underlying_symbol": "R_25", "contract_type": "VANILLALONGPUT", "buy_price": 1.0, "purchase_time": now_p - 60, "expiry_time": now_p + 120, "shortcode": "VANILLALONGPUT_R_25_1.00_1798000804_1798000984_S10P_0.422882_0"},
                    {"contract_id": 992002, "underlying_symbol": "cryBTCUSD", "contract_type": "MULTUP", "buy_price": 1.0, "purchase_time": now_p - 4200, "shortcode": "MULTUP_cryBTCUSD_1.00_200_1798000000"},
                    {"contract_id": 992003, "underlying_symbol": "R_50", "contract_type": "MULTUP", "buy_price": 1.0, "purchase_time": now_p - 300, "shortcode": "MULTUP_R_50_1.00_100_1798000000"},
                    {"contract_id": 992004, "underlying_symbol": "frxGBPUSD", "contract_type": "MULTDOWN", "buy_price": 1.0, "purchase_time": now_p - 29100, "shortcode": "MULTDOWN_frxGBPUSD_1.00_300_1798000000"},
                    {"contract_id": 992005, "underlying_symbol": "cryETHUSD", "contract_type": "MULTUP", "buy_price": 1.0, "purchase_time": ts_morn, "shortcode": "MULTUP_cryETHUSD_1.00_100_1798000000"},
                    {"contract_id": 992008, "underlying_symbol": "cryETHUSD", "contract_type": "MULTUP", "buy_price": 1.0, "purchase_time": ts_morn + 60, "shortcode": "MULTUP_cryETHUSD_1.00_100_1798000000"},
                    {"contract_id": 992006, "underlying_symbol": "1HZ100V", "contract_type": "VANILLALONGCALL", "buy_price": 1.0, "purchase_time": now_p - 120, "expiry_time": now_p + 480, "shortcode": "VANILLALONGCALL_1HZ100V_1.00_1798000800_1798001400_S10P_0.22_0"},
                    {"contract_id": 992007, "underlying_symbol": "1HZ90V", "contract_type": "VANILLALONGPUT", "buy_price": 1.0, "purchase_time": now_p - 90, "expiry_time": now_p + 510, "shortcode": "VANILLALONGPUT_1HZ90V_1.00_1798000800_1798001400_S10P_0.026_0"},
                ]
            async def mock_poc_req(payload):
                if payload.get("proposal_open_contract"):
                    return {"proposal_open_contract": {"contract_id": payload["contract_id"], "entry_tick": 3000.5}}
                return {"profit_table": {"transactions": []}}
            bot.client.portfolio = mock_portfolio
            bot.client._request = mock_poc_req
            await bot._recover_open_trades()
            adopted = {r["contract_id"]: dict(r) for r in bot.store.open_trades()}
            assert 992001 in adopted and adopted[992001]["direction"] == "short" and adopted[992001]["contract_type"] == "vanilla" and adopted[992001]["strategy_version"] == "v7"
            assert 992002 in adopted and adopted[992002]["direction"] == "long" and adopted[992002]["contract_type"] == "multiplier" and adopted[992002]["strategy_version"] == "v6"
            assert 992003 in adopted and adopted[992003]["strategy_version"] == "v7"
            assert 992004 in adopted and adopted[992004]["strategy_version"] == "v6"
            assert 992005 in adopted and adopted[992005]["strategy_version"] == "v6"
            assert 992008 in adopted and adopted[992008]["strategy_version"] == "v7"
            assert 992006 in adopted and adopted[992006]["strategy_version"] == "v7" and adopted[992006]["symbol"] == "1HZ100V"
            assert 992007 in adopted and adopted[992007]["strategy_version"] == "v7" and adopted[992007]["symbol"] == "1HZ90V"
            assert bot._active_trackers[992002].bars_held >= 13
            assert bot._active_trackers[992004].bars_held >= 32  # restored >8h age cleanly!

        asyncio.run(run())
        bot.strategy.evaluate = orig_eval

    # Test Live Dashboard (/) + Separate Past Day Analysis (/history) + Open Position Visibility (>1h too!)
    orig_dir = os.getcwd()
    with tempfile.TemporaryDirectory() as td_dash:
        os.makedirs(os.path.join(td_dash, "data"), exist_ok=True)
        os.chdir(td_dash)
        try:
            from memory_and_learning import MemoryStore
            from datetime import datetime, timezone, timedelta
            store = MemoryStore(os.path.join(td_dash, "data", "bot_memory.sqlite3"))
            ist = timezone(timedelta(hours=5, minutes=30))
            now_ist = datetime.now(timezone.utc).astimezone(ist)
            midnight_ist = now_ist.replace(hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc).timestamp()
            yest_dt = now_ist - timedelta(days=1)
            d2_dt = now_ist - timedelta(days=2)
            yest_iso = yest_dt.strftime("%Y-%m-%d")
            d2_iso = d2_dt.strftime("%Y-%m-%d")
            yest_ts = midnight_ist - 7200
            d2_ts = midnight_ist - 86400 - 3600
            pre_reset_ts = midnight_ist + 1800
            post_reset_ts = max(time.time() - 30.0, SESSION_RESET_EPOCH + 10.0)
            with store._lock, store._db:
                # Open Multiplier held >1.5h must STILL appear in LIVE RUNNING TRADES on /
                store._db.execute(
                    "INSERT INTO trades (contract_id, symbol, contract_type, direction, stake, entry_price, entry_time, status, regime, strategy_version) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (7099, "cryBTCUSD", "multiplier", "long", 1.0, 47000.0, time.time() - 5400.0, "open", "trend", "v7"),
                )
                # 2 days ago: Vanilla V6 +$3.10
                store._db.execute(
                    "INSERT INTO trades (contract_id, symbol, contract_type, direction, stake, entry_price, entry_time, exit_time, pnl, status, regime, strategy_version) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (7000, "R_25", "vanilla", "long", 1.0, 100.0, d2_ts, d2_ts + 300, 3.10, "closed", "trend", "v6"),
                )
                # Yesterday: Active V6 Multiplier +$2.40, V7 Multiplier +$1.25 AND Retired Touch/No Touch -$5.00
                store._db.execute(
                    "INSERT INTO trades (contract_id, symbol, contract_type, direction, stake, entry_price, entry_time, exit_time, pnl, status, regime, strategy_version) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (7001, "R_75", "multiplier", "long", 1.0, 100.0, yest_ts, yest_ts + 300, 2.40, "closed", "trend", "v6"),
                )
                store._db.execute(
                    "INSERT INTO trades (contract_id, symbol, contract_type, direction, stake, entry_price, entry_time, exit_time, pnl, status, regime, strategy_version) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (7005, "R_50", "multiplier", "long", 1.0, 100.0, yest_ts + 120, yest_ts + 420, 1.25, "closed", "trend", "v7"),
                )
                store._db.execute(
                    "INSERT INTO trades (contract_id, symbol, contract_type, direction, stake, entry_price, entry_time, exit_time, pnl, status, regime, strategy_version) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (7004, "R_25", "touch_notouch", "long", 1.0, 100.0, yest_ts + 600, yest_ts + 780, -5.00, "closed", "range", "v6"),
                )
                # Today pre-reset (must remain excluded) + post-reset V6 (+1.50) + post-reset V7 (+0.85)
                store._db.execute(
                    "INSERT INTO trades (contract_id, symbol, contract_type, direction, stake, entry_price, entry_time, exit_time, pnl, status, regime, strategy_version) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (7002, "R_25", "touch_notouch", "long", 1.0, 100.0, pre_reset_ts, pre_reset_ts + 180, -3.10, "closed", "range", "v6"),
                )
                store._db.execute(
                    "INSERT INTO trades (contract_id, symbol, contract_type, direction, stake, entry_price, entry_time, exit_time, pnl, status, regime, strategy_version) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (7003, "R_25", "vanilla", "long", 1.0, 100.0, post_reset_ts, post_reset_ts + 180, 1.50, "closed", "trend", "v6"),
                )
                store._db.execute(
                    "INSERT INTO trades (contract_id, symbol, contract_type, direction, stake, entry_price, entry_time, exit_time, pnl, status, regime, strategy_version) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (7006, "R_25", "vanilla", "long", 1.0, 100.0, post_reset_ts + 10, post_reset_ts + 190, 0.85, "closed", "trend", "v7"),
                )
            store._db.close()

            server = ThreadingHTTPServer(("127.0.0.1", 0), app.StatusHandler)
            port = server.server_address[1]
            th = threading.Thread(target=server.serve_forever, daemon=True)
            th.start()
            try:
                # 1. Pure Live Dashboard (/) shows Parallel V6+V7 cards, 4 tabs, Engine badges, LIVE RUNNING TRADES (1), NO /history clutter
                for q in ("/", "/?tab=v7:multiplier", "/?tab=v6:multiplier", "/?tab=v7:vanilla", "/?tab=v6:vanilla", "/?tab=touch_notouch"):
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}{q}", timeout=5) as resp:
                        assert resp.status == 200
                        html = resp.read().decode("utf-8")
                        assert "V6 OLD BEST" in html and "V7 NEW CHAMPION" in html
                        assert "V6 Vanillas" in html and "V7 Vanillas" in html and "V6 Multiplier" in html and "V7 Multiplier" in html
                        assert "PARALLEL V6 + V7" in html
                        assert "LIVE RUNNING TRADES (1)" in html and "7099" in html and "cryBTCUSD" in html and "🟪 V7" in html and "🟦 V6" in html
                        assert "/history?tab=" in html
                        assert "Daily PnL Bars" not in html and "Past Days Performance Analysis" not in html
                        assert "+$2.35" in html and "+$1.50" in html and "+$0.85" in html and "-$3.10" not in html
                        for retired in ("🚀 Turbos", "⚡ Rise / Fall", "🎯 Higher / Lower", "📈 Accumulators", "📍 Touch / No Touch", "/?mode=turbos", "/?mode=rise_fall", "/?mode=hybrid"):
                            assert retired not in html, f"Retired method UI leak in dashboard: {retired}"

                # 2. Separate Past Day Analysis (/history) renders visual bars, IST sessions & range presets cleanly
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/history", timeout=5) as resp:
                    assert resp.status == 200
                    html_hist = resp.read().decode("utf-8")
                    assert "Past Days Performance Analysis" in html_hist and "Best Time Window (IST)" in html_hist
                    assert yest_iso in html_hist and d2_iso in html_hist and "Back to Live Dashboard" in html_hist

                # 3. Single past day (active scope): Yesterday shows +$3.65 (+$2.40 V6 + +$1.25 V7), Back-to-Live stays +$2.35!
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/history?day={yest_iso}&tab=v6:multiplier", timeout=5) as resp:
                    assert resp.status == 200
                    html_yest = resp.read().decode("utf-8")
                    assert "Viewing Historical Selection:" in html_yest
                    assert "+$3.65" in html_yest and "R_75" in html_yest and "R_50" in html_yest
                    assert "Back to Live Dashboard (+$2.35 • 2t)" in html_yest

                # 3b. Engine filter on /history (?track=v7 vs ?track=v6) isolates cleanly!
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/history?day={yest_iso}&track=v7", timeout=5) as resp:
                    assert resp.status == 200
                    html_yest_v7 = resp.read().decode("utf-8")
                    assert "+$1.25" in html_yest_v7 and "R_50" in html_yest_v7 and "R_75" not in html_yest_v7

                # 4. Single past day (all scope): Yesterday reconciles +$2.40 + +$1.25 + -$5.00 = -$1.35 with Retired card!
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/history?start={yest_iso}&end={yest_iso}&scope=all", timeout=5) as resp:
                    assert resp.status == 200
                    html_yest_all = resp.read().decode("utf-8")
                    assert "-$1.35" in html_yest_all and "Retired Methods" in html_yest_all and "-$5.00" in html_yest_all

                # 5. Multi-day custom range (d2 -> yesterday, active scope): +$3.10 + +$3.65 = +$6.75!
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/history?start={d2_iso}&end={yest_iso}&scope=active", timeout=5) as resp:
                    assert resp.status == 200
                    html_rng = resp.read().decode("utf-8")
                    assert "+$6.75" in html_rng and d2_iso in html_rng and yest_iso in html_rng
            finally:
                server.shutdown()
                server.server_close()
        finally:
            os.chdir(orig_dir)

    # Test V5 LowPayoutGuard + Weekend closure & FX flatten helpers
    assert _is_fx_weekend_closed(pd.Timestamp("2026-12-18 21:45", tz="UTC").timestamp()) is True
    assert _is_fx_weekend_closed(pd.Timestamp("2026-12-19 16:00", tz="UTC").timestamp()) is True
    assert _is_fx_weekend_closed(pd.Timestamp("2026-12-20 22:00", tz="UTC").timestamp()) is False

    async def test_guards():
        dc = DerivClient(DerivConfig(app_id="1089", api_token="dummy", environment=Environment.DEMO))
        calls = []
        async def fake_req(payload):
            calls.append(payload)
            if "proposal" in payload:
                return {"proposal": {"id": "p1", "ask_price": 1.0, "payout": 1.27}}
            return {"buy": {"contract_id": 999}}
        dc._request = fake_req
        try:
            await dc.buy_touch_notouch(symbol="R_25", contract_type="ONETOUCH", stake=1.0, duration=3, barrier="+1.45", min_payout_mult=2.05)
            assert False, "Expected LowPayoutGuard to block $1.27 payout!"
        except DerivAPIError as exc:
            assert exc.code == "LowPayoutGuard" and len(calls) == 1, (exc, calls)

        # Verify Shadow Probation settles NOTOUCH & ONETOUCH barriers accurately
        with tempfile.TemporaryDirectory() as td3:
            bot3 = _make_bot(os.path.join(td3, "shd.sqlite3"))
            fake_nt = Signal("1HZ100V", "synthetic", "long", 4.0, 0.72, "range", 2000.0, 4.0, pd.Timestamp.now("UTC"), {}, {}, duration=5, duration_unit="m", contract_variant="NOTOUCH", barrier="-5.00", min_payout_mult=1.52)
            bot3._open_shadow_virtual("touch_notouch", fake_nt, 2000.0, 5, "m")
            bot3._shadow_open[("touch_notouch", "1HZ100V")]["expiry_ts"] = time.time() - 1.0
            bot3._settle_shadow_on_bar("1HZ100V", 2001.0, 2002.0, 1998.0)  # never touched 1995.0 -> NOTOUCH WIN (+$0.52)
            sh_rows = bot3.store._db.execute("SELECT pnl FROM shadow_trades ORDER BY id DESC").fetchall()
            assert sh_rows and abs(float(sh_rows[0][0]) - 0.52) < 1e-6, sh_rows
            bot3._open_shadow_virtual("touch_notouch", fake_nt, 2000.0, 5, "m")
            bot3._settle_shadow_on_bar("1HZ100V", 1994.0, 2000.5, 1994.0)  # touched 1995.0 -> NOTOUCH LOSS (-$1.00)
            sh_rows2 = bot3.store._db.execute("SELECT pnl FROM shadow_trades ORDER BY id DESC").fetchall()
            assert sh_rows2 and abs(float(sh_rows2[0][0]) + 1.00) < 1e-6, sh_rows2

        with tempfile.TemporaryDirectory() as td2:
            bot2 = _make_bot(os.path.join(td2, "wknd.sqlite3"))
            syms_cfg = {s.symbol: s for s in DEFAULT_SYMBOLS}
            bot2.symbols["frxEURUSD"] = syms_cfg["frxEURUSD"]
            bot2.symbols["R_25"] = syms_cfg["R_25"]
            closed_cids = []
            async def fake_sell(cid):
                closed_cids.append(cid)
                return {"sold": cid}
            bot2.client.sell_contract = fake_sell
            bot2._active_trackers[111] = ActiveTradeTracker(111, "frxEURUSD", "long", 1.0, 1.10, time.time(), contract_type="multiplier")
            bot2._active_trackers[222] = ActiveTradeTracker(222, "R_25", "long", 1.0, 3000.0, time.time(), contract_type="vanilla")
            await bot2._flatten_weekend_fx()
            assert closed_cids == [111], f"Only FX should flatten before weekend, got {closed_cids}"

    asyncio.run(test_guards())
    print("✓ Test 4 passed: Async E2E, V5 LowPayoutGuard, Weekend FX Flatten & Dashboard 200 OK verified!")


def test_v6_v7_isolation_and_closed_market_slots():
    """Verify V6/V7 adaptive rolling & shadow isolation + closed-market slot exemption."""
    with tempfile.TemporaryDirectory() as td:
        dbp = os.path.join(td, "iso.sqlite3")
        store = MemoryStore(dbp)
        now = time.time()

        # 1. V7 logs 25 decaying R_25 vanilla trades (spanning yesterday + today so rolling decay fires,
        #    without hitting today's hard_day stop); V6 logs 2 winning V6 R_25 vanilla trades.
        v7_pnls = [-1.00, 0.55, -1.00, -0.60, 0.45] * 4 + [-1.00, 0.55, -1.00, -1.00, 0.40]
        for i, vpnl in enumerate(v7_pnls):
            cid = 9000 + i
            en_t = (now - 90000 + i * 60) if i < 20 else (now - 600 + (i - 20) * 60)
            store.log_open_trade(
                contract_id=cid, symbol="R_25", asset_class="synthetic", direction="long",
                entry_time=en_t, entry_price=2900.0, stake=1.0, multiplier=0,
                risk_amount=1.0, sl_amount=1.0, tp_amount=2.0, regime="trend",
                confidence=0.7, score=4.0, contract_type="vanilla", strategy_version="v7",
            )
            store.log_close_trade(cid, 2899.0 if vpnl < 0 else 2901.0, vpnl, exit_time=en_t + 30)

        for i in range(2):
            cid = 9100 + i
            store.log_open_trade(
                contract_id=cid, symbol="R_25", asset_class="synthetic", direction="long",
                entry_time=now - 500 + i * 10, entry_price=2900.0, stake=1.0, multiplier=0,
                risk_amount=1.0, sl_amount=1.0, tp_amount=2.0, regime="trend",
                confidence=0.7, score=4.0, contract_type="vanilla", strategy_version="v6",
            )
            store.log_close_trade(cid, 2902.0, 1.05, exit_time=now - 400 + i * 10)

        cfg = Config.from_env()
        rm_v6 = RiskManager(cfg.risk, store=store, book="v6:vanilla")
        rm_v7 = RiskManager(cfg.risk, store=store, book="v7:vanilla")

        # V6 must stay ACTIVE despite V7's 25 losses; V7 triggers rolling decay SHADOW.
        g6 = rm_v6.pair_gate_status("vanilla", "R_25", now=now, auto_update=True)
        g7 = rm_v7.pair_gate_status("vanilla", "R_25", now=now, auto_update=True)
        assert g6["mode"] == "active", f"V6 leaked V7 decay into shadow: {g6}"
        assert g7["mode"] == "shadow", f"V7 should enter rolling decay shadow: {g7}"

        # Shadow trades logged for V7 must not count toward V6 recovery, and vice versa.
        bot = _make_bot(dbp)
        bmap6 = bot._book_for("vanilla", "v6")._load_bench_map("v6:vanilla")
        bmap6["R_25"] = {
            "mode": "shadow", "day": rm_v6._ist_day(now), "until": 0.0,
            "strikes_today": 0, "consec_day_benches": 0, "min_entry_ts": 0.0,
            "shadow_since": now - 10.0, "last_promote_ts": 0.0, "reason": "test",
        }
        bot._book_for("vanilla", "v6")._save_bench_map("v6:vanilla", bmap6)
        for _ in range(4):
            store.log_shadow_trade("R_25", "vanilla", "long", 2900.0, 2902.0, 1.05, ts=now, strategy_version="v7")
        g6_after = bot._book_for("vanilla", "v6").pair_gate_status("vanilla", "R_25", now=now + 1.0, auto_update=False)
        assert g6_after["mode"] == "shadow" and g6_after["shadow_n"] == 0, f"V7 shadows promoted V6: {g6_after}"

        # End-to-end _open_shadow_virtual + _settle_shadow_on_bar tags strategy_version per track cleanly
        fake_v6 = Signal("R_25", "synthetic", "long", 4.0, 0.72, "trend", 2900.0, 1.5, pd.Timestamp.now("UTC"), {}, {}, duration=30, duration_unit="m")
        bot._open_shadow_virtual("v6:vanilla", fake_v6, 2900.0, 30, "m", base_ct="vanilla")
        bot._shadow_open[("v6:vanilla", "R_25")]["expiry_ts"] = time.time() - 1.0
        bot._settle_shadow_on_bar("R_25", 2903.0, 2903.5, 2899.5)
        sv_rows = store._db.execute("SELECT strategy_version FROM shadow_trades ORDER BY id DESC LIMIT 1").fetchall()
        assert sv_rows and sv_rows[0][0] == "v6", sv_rows
        assert len(store.get_shadow_trades("vanilla", "R_25", since_ts=now - 10.0, strategy_version="v6")) == 1

        # 2. Closed-market FX positions must NOT block open-market Multiplier slots (e.g. R_75).
        bot._closed_markets.update({"frxUSDCHF", "frxGBPUSD", "frxEURUSD"})
        rm_m6 = bot._book_for("multiplier", "v6")
        rm_m6.register_open(8001, "frxUSDCHF", 0.85, 1.0, contract_type="multiplier")
        rm_m6.register_open(8002, "frxGBPUSD", 0.85, 1.0, contract_type="multiplier")
        rm_m6.register_open(8003, "frxEURUSD", 0.85, 1.0, contract_type="multiplier")
        assert len(rm_m6.open_positions) == 3

        r75_intent = TradeIntent(
            symbol="R_75", asset_class="synthetic", direction="short",
            entry_price=50000.0, atr=100.0, confidence=0.80, regime="trend",
            multiplier=50, tick_age_sec=1.0, granularity=60, contract_type="multiplier",
        )
        dec_closed_fx = rm_m6.evaluate(r75_intent, 7000.0)
        assert dec_closed_fx.approved, f"Closed FX should not block R_75 slot: {dec_closed_fx.reasons}"
        assert rm_m6._equity(7000.0) >= 7003.0  # Frozen FX stakes still count in equity

        # Once FX markets reopen, the 3 open FX trades count against slots again!
        bot._closed_markets.clear()
        if _is_fx_weekend_closed():
            for s in ("frxUSDCHF", "frxGBPUSD", "frxEURUSD"):
                bot._closed_markets.discard(s)
        # Simulate open market directly to keep test deterministic even on weekends
        rm_m6.is_market_open_fn = lambda sym: True
        dec_open_fx = rm_m6.evaluate(r75_intent, 7000.0)
        assert not dec_open_fx.approved and "max open positions reached" in "; ".join(dec_open_fx.reasons), dec_open_fx

        # 3. Holiday closed-market FX pair must NOT slip back via RateLimit fallback when active_symbols fails
        async def verify_holiday_guard():
            async def fail_active_req(payload):
                if "active_symbols" in payload:
                    raise DerivAPIError("RateLimit", "Too many requests")
                if "contracts_for" in payload:
                    return {"contracts_for": {"available": [{"contract_category": "multiplier", "multiplier_range": [100, 300]}]}}
                return {}
            async def rate_limited_sub(*args, **kwargs):
                raise DerivAPIError("RateLimit", "Too many requests")
            bot._closed_markets.add("frxUSDCHF")
            bot._verified_open_markets.discard("frxUSDCHF")
            bot.client.request = fail_active_req
            bot.client.subscribe_candles = rate_limited_sub
            chf_sc = next(s for s in DEFAULT_SYMBOLS if s.symbol == "frxUSDCHF")
            await bot._validate_symbols(symbols_subset=[chf_sc])
            assert "frxUSDCHF" not in bot.symbols, "Previously closed FX market must not re-enable without confirmed open active_symbols!"
            bot.symbols["frxUSDCHF"] = chf_sc
            ok_sub = await bot._subscribe_symbol_feed("frxUSDCHF", chf_sc)
            assert ok_sub is False and "frxUSDCHF" not in bot.symbols and "frxUSDCHF" not in bot.feeds
        asyncio.run(verify_holiday_guard())

    print("✓ Test 5 passed: V6/V7 isolation, closed-market slot exemption & holiday rate-limit fix verified!")


if __name__ == "__main__":
    test_v3_config_and_universe()
    test_v3_strategy_gates()
    test_v3_risk_sizing_and_exits()
    test_v3_async_e2e_and_dashboard()
    test_v6_v7_isolation_and_closed_market_slots()
    print("\n🎉 ALL V3 PROFIT ENGINE UNIT + E2E TESTS PASSED 100%!")

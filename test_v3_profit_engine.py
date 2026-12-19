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
    ALL_BOOK_TYPES,
    DEFAULT_SYMBOLS,
    PROFIT_PROFILE_V3_VERSION,
    SESSION_RESET_EPOCH,
    V3_ACTIVE_BOOKS,
    Config,
    DerivConfig,
    Environment,
    LearningConfig,
    RiskConfig,
    TradeMode,
)
from deriv_client import CandleFeed, DerivAPIError, DerivClient
from main import ActiveTradeTracker, TradingBot, _is_fx_weekend_closed
from risk_manager import METHOD_BENCH_PROFILES, RiskManager, TradeIntent
from strategy_engine import StrategyConfig, StrategyEngine, StrategyParams, compute_indicators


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
    print("\n--- Test 1: V5 All-7 Portfolio Universe, Books & Constants ($1 Stake) ---")
    syms = {s.symbol: s for s in DEFAULT_SYMBOLS}
    expected = {
        "cryBTCUSD", "cryETHUSD", "frxXAUUSD", "frxEURUSD", "frxGBPUSD", "frxUSDCHF", "frxUSDJPY", "frxAUDUSD",
        "R_25", "1HZ10V", "R_50", "stpRNG", "R_10", "R_75",
    }
    assert set(syms.keys()) == expected, f"Unexpected symbols: {set(syms.keys())}"
    for bad in ("BOOM1000", "BOOM900", "CRASH1000", "CRASH900", "JD25", "JD50", "JD100", "1HZ75V", "1HZ100V"):
        assert bad not in syms, f"Eliminated bleeder {bad} still in DEFAULT_SYMBOLS!"
    assert syms["cryBTCUSD"].granularity == 3600 and syms["cryBTCUSD"].multiplier == 200
    assert syms["cryETHUSD"].granularity == 900 and syms["cryETHUSD"].multiplier == 100
    assert syms["frxXAUUSD"].granularity == 900 and syms["frxXAUUSD"].multiplier == 100
    assert syms["frxEURUSD"].granularity == 900 and syms["frxEURUSD"].multiplier == 300
    assert syms["frxUSDJPY"].granularity == 900 and syms["frxUSDJPY"].multiplier == 300 and syms["frxUSDJPY"].supports_multiplier
    assert syms["frxAUDUSD"].granularity == 900 and syms["frxAUDUSD"].multiplier == 300 and syms["frxAUDUSD"].supports_multiplier
    assert not syms["1HZ10V"].supports_turbos and not syms["1HZ10V"].supports_higher_lower and syms["1HZ10V"].supports_touch_notouch
    assert not syms["R_10"].supports_vanilla and syms["R_10"].supports_higher_lower
    assert V3_ACTIVE_BOOKS == ALL_BOOK_TYPES and len(V3_ACTIVE_BOOKS) == 7
    cfg_default = Config(deriv=DerivConfig(app_id="1089", api_token="dummy", environment=Environment.DEMO))
    assert cfg_default.active_books == ALL_BOOK_TYPES
    assert cfg_default.rf_allowed_assets == ("synthetic",)
    assert RiskConfig().fixed_stake == 1.0
    assert RiskConfig().mult_sl_stake_frac == 0.85
    assert RiskConfig().mult_tp_stake_frac == 2.50
    assert RiskConfig().mult_trail_arm_frac == 0.85
    assert RiskConfig().mult_trail_lock_frac == 0.65
    assert PROFIT_PROFILE_V3_VERSION == "profit_profile_v5_20261219"
    assert SESSION_RESET_EPOCH >= 1797440100.0
    print("✓ Test 1 passed: All 7 methods & 14 curated V5 assets ($1 Multiplier stake, excl 1HZ100V) verified!")


def test_v3_strategy_gates():
    print("\n--- Test 2: All-7 Method Strategy Gates & IST Session Killzones ---")
    eng = StrategyEngine(StrategyConfig(history_candles=300, min_candles=150))
    params = StrategyParams()

    # 1. cryBTCUSD 1h Pullback9+E200+ADX>20 inside Crypto Killzone (16-22 IST, e.g. 13:00 UTC = 18:30 IST)
    btc_raw = _make_ohlc(260, freq="1h", start="2026-12-05 18:00", drift=0.002, base=40000.0)
    btc_ind = compute_indicators(btc_raw, eng.cfg)
    # Force last index cleanly to 13:00 UTC (18:30 IST)
    btc_ind.index = pd.DatetimeIndex(list(btc_ind.index[:-1]) + [pd.Timestamp("2026-12-16 13:00", tz="UTC")])
    btc_ind.loc[btc_ind.index[-1], "adx"] = 24.5
    btc_ind.loc[btc_ind.index[-1], "ema_trend"] = 46000.0
    btc_ind.loc[btc_ind.index[-1], "ema_higher_tf"] = 44000.0
    btc_ind.loc[btc_ind.index[-2], "ema_fast"] = 47000.0
    btc_ind.loc[btc_ind.index[-2], "close"] = 46950.0
    btc_ind.loc[btc_ind.index[-1], "ema_fast"] = 47020.0
    btc_ind.loc[btc_ind.index[-1], "close"] = 47100.0
    sig_btc = eng._evaluate_multiplier_v3(btc_ind, "cryBTCUSD", "crypto")
    assert sig_btc is not None and sig_btc.direction == "long" and "Pullback9+E200" in sig_btc.duration_reason
    # Reject Crypto in 00-06 IST dead zone (e.g. 20:00 UTC = 01:30 IST)
    btc_dead = btc_ind.copy()
    btc_dead.index = pd.DatetimeIndex(list(btc_ind.index[:-1]) + [pd.Timestamp("2026-12-16 20:00", tz="UTC")])
    assert eng._evaluate_multiplier_v3(btc_dead, "cryBTCUSD", "crypto") is None
    assert eng.last_reject.get("cryBTCUSD") == "mult_session"

    # 2. frxXAUUSD 15m Donchian10+ADX>20 inside 16-24 IST NY Focus (13:00 UTC = 18:30 IST passes; 08:00 UTC = 13:30 IST London fakeout rejected!)
    xau_raw = _make_ohlc(260, freq="15min", start="2026-12-14 00:00", drift=0.0005, base=3600.0)
    xau_ind = compute_indicators(xau_raw, eng.cfg)
    xau_ind.index = pd.DatetimeIndex(list(xau_ind.index[:-1]) + [pd.Timestamp("2026-12-16 13:00", tz="UTC")])
    xau_ind.loc[xau_ind.index[-1], "adx"] = 23.0
    xau_ind.loc[xau_ind.index[-1], "close"] = float(xau_ind["dc10_hi"].iloc[-1]) + 5.0
    sig_xau = eng._evaluate_multiplier_v3(xau_ind, "frxXAUUSD", "commodities")
    assert sig_xau is not None and sig_xau.direction == "long", f"reject={eng.last_reject.get('frxXAUUSD')}"
    xau_london_trap = xau_ind.copy()
    xau_london_trap.index = pd.DatetimeIndex(list(xau_ind.index[:-1]) + [pd.Timestamp("2026-12-16 08:00", tz="UTC")])
    assert eng._evaluate_multiplier_v3(xau_london_trap, "frxXAUUSD", "commodities") is None
    assert eng.last_reject.get("frxXAUUSD") == "mult_session"

    # 2b. frxUSDJPY & frxAUDUSD 15m Pullback9+E200 inside 16-24 IST NY killzone (13:00 UTC = 18:30 IST)
    fx_ind = xau_ind.copy()
    fx_ind.loc[fx_ind.index[-1], "ema_trend"] = 3650.0
    fx_ind.loc[fx_ind.index[-1], "ema_higher_tf"] = 3600.0
    fx_ind.loc[fx_ind.index[-2], "ema_fast"] = 3680.0
    fx_ind.loc[fx_ind.index[-2], "close"] = 3675.0
    fx_ind.loc[fx_ind.index[-1], "ema_fast"] = 3682.0
    fx_ind.loc[fx_ind.index[-1], "close"] = 3690.0
    assert eng._evaluate_multiplier_v3(fx_ind, "frxUSDJPY", "forex") is not None
    assert eng._evaluate_multiplier_v3(fx_ind, "frxAUDUSD", "forex") is not None

    # 3. Turbos: R_25 (ADX<=21) & R_50 (ADX<=24) pass in 18-21 IST; rejected in 00-03, 06-09, 15-18, 21-24 IST; R_25 ADX=22.5 rejected
    tb_raw = _make_ohlc(220, freq="1min", drift=0.0005, base=3000.0)
    assert eng.evaluate("R_10", "synthetic", tb_raw, params, contract_type="turbos", unrestricted=True) is None
    assert eng.last_reject.get("R_10") == "turbos_v3_curated_only"
    assert eng.evaluate("1HZ10V", "synthetic", tb_raw, params, contract_type="turbos", unrestricted=True) is None
    assert eng.last_reject.get("1HZ10V") == "turbos_v3_curated_only"
    tb_ind = compute_indicators(tb_raw, eng.cfg)
    tb_ind.loc[tb_ind.index[-1], ["adx", "atr_pctile", "atr", "ema_fast", "ema_slow", "ema_trend", "rsi", "ext_trend_z"]] = [20.0, 0.40, 2.0, 3020.0, 3010.0, 3000.0, 56.0, 0.60]
    tb_ind.index = pd.DatetimeIndex(list(tb_ind.index[:-1]) + [pd.Timestamp("2026-12-16 14:00", tz="UTC")])  # 19:30 IST
    assert eng._evaluate_trend_option(tb_ind, "R_25", "synthetic", "turbos", 18.0, True) is not None
    assert eng._evaluate_trend_option(tb_ind, "R_50", "synthetic", "turbos", 18.0, True) is not None
    tb_r25_hiadx = tb_ind.copy()
    tb_r25_hiadx.loc[tb_r25_hiadx.index[-1], "adx"] = 22.5
    assert eng._evaluate_trend_option(tb_r25_hiadx, "R_25", "synthetic", "turbos", 18.0, True) is None
    assert eng.last_reject.get("R_25") == "turbos_adx_high"
    assert eng._evaluate_trend_option(tb_r25_hiadx, "R_50", "synthetic", "turbos", 18.0, True) is not None
    for utc_h in ("2026-12-16 02:00", "2026-12-16 20:00", "2026-12-16 16:30"):  # 07:30, 01:30, 22:00 IST
        tb_dead = tb_ind.copy()
        tb_dead.index = pd.DatetimeIndex(list(tb_ind.index[:-1]) + [pd.Timestamp(utc_h, tz="UTC")])
        assert eng._evaluate_trend_option(tb_dead, "R_25", "synthetic", "turbos", 18.0, True) is None
        assert eng.last_reject.get("R_25") == "turbos_dead_zone"

    # 4. Vanilla: ONLY R_25 LONG inside 06-09 or 18-21 IST with rsi<64 & ext_z<1.4; 03-06 IST & overextended rejected
    assert eng._evaluate_trend_option(tb_ind, "R_25", "synthetic", "vanilla", 18.0, True).duration == 15
    assert eng._evaluate_trend_option(tb_ind, "R_10", "synthetic", "vanilla", 18.0, True) is None
    assert eng._evaluate_trend_option(tb_ind, "1HZ100V", "synthetic", "vanilla", 18.0, True) is None
    van_04 = tb_ind.copy()
    van_04.index = pd.DatetimeIndex(list(tb_ind.index[:-1]) + [pd.Timestamp("2026-12-15 23:00", tz="UTC")])  # 04:30 IST
    assert eng._evaluate_trend_option(van_04, "R_25", "synthetic", "vanilla", 18.0, True) is None
    assert eng.last_reject.get("R_25") == "vanilla_r25_window"
    van_ext = tb_ind.copy()
    van_ext.loc[van_ext.index[-1], "rsi"] = 67.0
    assert eng._evaluate_trend_option(van_ext, "R_25", "synthetic", "vanilla", 18.0, True) is None
    assert eng.last_reject.get("R_25") == "vanilla_overextended"

    # 5. Touch/NoTouch: V5 drops 1HZ100V; R_25 (5m 0.75x ATR) & 1HZ10V LONG (5m 0.55x ATR, 00-09 IST) pass
    tnt_ind = tb_ind.copy()
    tnt_ind.loc[tnt_ind.index[-1], ["atr_pctile", "adx", "htf_slope"]] = [0.75, 16.0, 0.0]
    assert eng._evaluate_touch_notouch(tnt_ind, "1HZ100V", "synthetic", True) is None
    assert eng.last_reject.get("1HZ100V") == "tnt_v3_curated_only"
    assert eng._evaluate_touch_notouch(tnt_ind, "1HZ10V", "synthetic", True) is None  # 19:30 IST rejected
    tnt_night = tnt_ind.copy()
    tnt_night.index = pd.DatetimeIndex(list(tnt_ind.index[:-1]) + [pd.Timestamp("2026-12-16 20:00", tz="UTC")])  # 01:30 IST
    sig_10v = eng._evaluate_touch_notouch(tnt_night, "1HZ10V", "synthetic", True)
    assert sig_10v is not None and sig_10v.duration == 5 and sig_10v.barrier == "+1.10"
    sig_r25_tnt = eng._evaluate_touch_notouch(tnt_ind, "R_25", "synthetic", True)
    assert sig_r25_tnt is not None and sig_r25_tnt.duration == 5 and sig_r25_tnt.barrier == "+1.50"

    # 6. Higher/Lower: ONLY calm R_10 LONG (adx<21, atrp<0.35); adx=22.5 or 1HZ10V/1HZ75V rejected
    hl_ind = compute_indicators(tb_raw, eng.cfg)
    hl_ind.loc[hl_ind.index[-1], ["adx", "atr_pctile", "rsi"]] = [18.0, 0.25, 58.0]
    assert eng._evaluate_higher_lower(hl_ind, "R_10", "synthetic", params, None, True) is not None
    assert eng._evaluate_higher_lower(hl_ind, "R_50", "synthetic", params, None, True) is None
    assert eng._evaluate_higher_lower(hl_ind, "1HZ10V", "synthetic", params, None, True) is None
    hl_hi_adx = hl_ind.copy()
    hl_hi_adx.loc[hl_hi_adx.index[-1], "adx"] = 22.5
    assert eng._evaluate_higher_lower(hl_hi_adx, "R_10", "synthetic", params, None, True) is None
    assert eng.last_reject.get("R_10") == "hl_high_vol_trend"

    # 7. Accumulator: R_75 super-calm (atrp<=0.25, adx<18, 09-18 IST) passes w/ 20t target; atrp=0.32 rejected
    ac_ind = tb_ind.copy()
    ac_ind.index = pd.DatetimeIndex(list(tb_ind.index[:-1]) + [pd.Timestamp("2026-12-16 07:00", tz="UTC")])  # 12:30 IST
    ac_ind.loc[ac_ind.index[-1], ["atr_pctile", "adx", "bb_pctb", "high", "low", "atr"]] = [0.22, 14.0, 0.50, 3001.0, 3000.0, 2.0]
    sig_ac = eng._evaluate_accumulator(ac_ind, "R_75", "synthetic", True)
    assert sig_ac is not None and sig_ac.duration == 20 and "2%" in sig_ac.duration_reason
    ac_hot = ac_ind.copy()
    ac_hot.loc[ac_hot.index[-1], "atr_pctile"] = 0.32
    assert eng._evaluate_accumulator(ac_hot, "R_75", "synthetic", True) is None
    assert eng.last_reject.get("R_75") == "accu_high_vol"
    assert eng._evaluate_accumulator(ac_ind, "R_10", "synthetic", True) is None

    # 8. Rise/Fall: stpRNG 15m requires ADX >= 18 & valid session (03-09 or 18-24 IST; excludes 00-03 & 09-18 IST!)
    assert eng.evaluate("frxEURUSD", "forex", tb_raw, params, contract_type="rise_fall", unrestricted=True) is None
    assert eng.evaluate("R_25", "synthetic", tb_raw, params, contract_type="rise_fall", unrestricted=True) is None
    stp_ind = compute_indicators(tb_raw, eng.cfg)
    stp_ind.index = pd.DatetimeIndex(list(stp_ind.index[:-1]) + [pd.Timestamp("2026-12-16 02:00", tz="UTC")])  # 07:30 IST
    stp_ind.loc[stp_ind.index[-1], ["rsi", "adx", "ema_fast", "ema_slow"]] = [61.5, 22.0, 3015.0, 3010.0]
    sig_stp = eng._evaluate_stprng_v3(stp_ind, "stpRNG", "synthetic")
    assert sig_stp is not None and sig_stp.direction == "long" and sig_stp.duration == 15 and sig_stp.duration_unit == "m"
    stp_low_adx = stp_ind.copy()
    stp_low_adx.loc[stp_low_adx.index[-1], "adx"] = 14.0
    assert eng._evaluate_stprng_v3(stp_low_adx, "stpRNG", "synthetic") is None
    assert eng.last_reject.get("stpRNG") == "stprng_v4_low_adx"
    for bad_utc in ("2026-12-16 06:00", "2026-12-16 10:30", "2026-12-16 20:00"):  # 11:30, 16:00, 01:30 IST
        stp_dead = stp_ind.copy()
        stp_dead.index = pd.DatetimeIndex(list(stp_ind.index[:-1]) + [pd.Timestamp(bad_utc, tz="UTC")])
        assert eng._evaluate_stprng_v3(stp_dead, "stpRNG", "synthetic") is None
        assert eng.last_reject.get("stpRNG") == "stprng_v4_dead_zone"
    print("✓ Test 2 passed: All 7 V5 method gates, 5m Touch, Vanilla anti-chasing, R_10 ADX<21 & 09-18 stpRNG filter verified!")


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

        # Higher/Lower R_10: elapsed>=30s, time_left<=120s, profit>=85% max_win (+0.45 of +0.52) MUST lock!
        tr_hl = ActiveTradeTracker(contract_id=3, symbol="R_10", direction="long", stake=1.0, entry_price=5000.0, entry_time=now, contract_type="higher_lower", is_valid_to_sell=True, max_payout=1.52, expiry_time=now + 180.0)
        assert bot._evaluate_realtime_trade_ai(tr_hl, 0.49, now=now + 3)[0] is False
        assert tr_hl.peak_profit == 0.0, "Initial <8s Higher/Lower POC spike must not pollute peak_profit!"
        sc_hl, r_hl, _ = bot._evaluate_realtime_trade_ai(tr_hl, 0.45, now=now + 75)  # 105s left <= 120s, 87% of +0.52
        assert sc_hl and "DEEP-ITM LOCK" in r_hl, (sc_hl, r_hl)

        # Vanilla V4 wide trailing: +$1.10 -> +$0.75 must NOT close early (cuts off <$1.60 runners),
        # while +$1.80 -> +$1.15 MUST trigger VANILLA PEAK TRAIL (65% of $1.80 = $1.17 floor).
        tr_vn = ActiveTradeTracker(contract_id=4, symbol="R_25", direction="long", stake=1.0, entry_price=3000.0, entry_time=now - 300, contract_type="vanilla", is_valid_to_sell=True, expiry_time=now + 600.0, bid_price=2.15)
        assert bot._evaluate_realtime_trade_ai(tr_vn, 1.10, now=now)[0] is False
        assert bot._evaluate_realtime_trade_ai(tr_vn, 0.75, now=now)[0] is False
        assert bot._evaluate_realtime_trade_ai(tr_vn, 1.80, now=now)[0] is False
        sc_vn, r_vn, _ = bot._evaluate_realtime_trade_ai(tr_vn, 1.15, now=now)
        assert sc_vn and "VANILLA PEAK TRAIL" in r_vn, (sc_vn, r_vn)
    print("✓ Test 3 passed: $0.85 SL/$2.50 TP, +$0.85 trail, <8s POC spike guard, HL 120s lock & Vanilla 1.60x trail verified!")


def test_v3_async_e2e_and_dashboard():
    print("\n--- Test 4: Async E2E _process_symbol (BTC 1h, R_25 Turbos, stpRNG 15m) + Dashboard ---")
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

        # Seed capabilities cleanly for BTC, R_25, stpRNG
        syms_cfg = {s.symbol: s for s in DEFAULT_SYMBOLS}
        for sym, freq in [("cryBTCUSD", "1h"), ("R_25", "1min"), ("stpRNG", "1min")]:
            df = _make_ohlc(260, freq=freq, start="2026-12-01 00:00", drift=0.001, base=1000.0)
            sc = syms_cfg[sym]
            feed = CandleFeed(sym, sc.granularity)
            bars = [{"epoch": int(ts.timestamp()), "open": float(r["open"]), "high": float(r["high"]),
                     "low": float(r["low"]), "close": float(r["close"])} for ts, r in df.iterrows()]
            feed._load_history(bars + [bars[-1]])
            feed.last_price = float(df["close"].iloc[-1])
            bot.symbols[sym] = sc
            bot.feeds[sym] = feed

        bot._pair_meta[("turbos", "R_25")] = {"ppp": "0.07", "fee": 0.015, "dist": 14.0}
        from strategy_engine import Signal

        orig_eval = bot.strategy.evaluate
        def forced_v3_eval(sym, ac, frame, params, contract_type="rise_fall", unrestricted=False):
            ts = frame.index[-1]
            c = float(frame["close"].iloc[-1])
            if sym == "cryBTCUSD" and contract_type == "multiplier":
                return Signal(sym, ac, "long", 4.6, 0.85, "trend", c, 200.0, ts, {"adx": 24.0}, {}, duration=0, duration_unit="m", duration_reason="V3 Pullback9+E200")
            if sym == "R_25" and contract_type == "turbos":
                return Signal(sym, ac, "long", 4.5, 0.78, "trend", c, 3.0, ts, {"adx": 21.0, "atr_pctile": 0.40}, {}, duration=30, duration_unit="m", duration_reason="TURBOS 30m")
            if sym == "stpRNG" and contract_type == "rise_fall":
                return Signal(sym, ac, "long", 4.5, 0.75, "trend", c, 0.5, ts, {"rsi": 62.0}, {}, duration=15, duration_unit="m", duration_reason="stpRNG 15m Momentum")
            return None

        bot.strategy.evaluate = forced_v3_eval

        async def run():
            await bot._process_symbol("cryBTCUSD")
            await bot._process_symbol("R_25")
            await bot._process_symbol("stpRNG")
            assert len(bought) == 3, f"Expected all 3 V3 pillars to open, got {bought}"
            assert bought[0][0] == "multiplier" and bought[0][2]["stop_loss"] == 0.85 and bought[0][2]["take_profit"] == 2.50
            assert bought[1][0] == "turbos" and bought[1][2]["duration"] == 30 and bought[1][2]["payout_per_point"] == "0.07"
            assert bought[2][0] == "rise_fall" and bought[2][2]["duration"] == 15 and bought[2][2]["duration_unit"] == "m"

            # Verify live POC tick triggers V3 SWING TRAIL LOCK on BTC Multiplier once peak >= +0.90 -> falls <= 65%
            btc_cid = bought[0][1]
            await bot._on_contract_update(btc_cid, {"proposal_open_contract": {"contract_id": btc_cid, "entry_tick": 1200.0, "profit": 1.10}})
            await bot._on_contract_update(btc_cid, {"proposal_open_contract": {"contract_id": btc_cid, "entry_tick": 1200.0, "profit": 0.68}})
            assert btc_cid in sold, f"Expected BTC V3 Swing Trail close at +0.68 <= 0.65*1.10, sold={sold}"

        asyncio.run(run())
        bot.strategy.evaluate = orig_eval

    # Test Dashboard HTTP 200 across all 3 active V3 tabs
    orig_dir = os.getcwd()
    try:
        server = ThreadingHTTPServer(("127.0.0.1", 0), app.StatusHandler)
        port = server.server_address[1]
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        for q in ("/", "/?tab=multiplier", "/?tab=turbos", "/?tab=rise_fall", "/?tab=vanilla", "/?tab=touch_notouch", "/?tab=higher_lower", "/?tab=accumulator"):
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{q}", timeout=5) as resp:
                assert resp.status == 200
                html = resp.read().decode("utf-8")
                assert "15m/1h Real Markets" in html and "15m stpRNG (Excl 09-18)" in html and "Calm 2% R_75" in html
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
            await dc.buy_touch_notouch(symbol="R_25", contract_type="ONETOUCH", stake=1.0, duration=5, barrier="+0.50", min_payout_mult=1.40)
            assert False, "Expected LowPayoutGuard to block $1.27 payout!"
        except DerivAPIError as exc:
            assert exc.code == "LowPayoutGuard" and len(calls) == 1, (exc, calls)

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
            bot2._active_trackers[222] = ActiveTradeTracker(222, "R_25", "long", 1.0, 3000.0, time.time(), contract_type="turbos")
            await bot2._flatten_weekend_fx()
            assert closed_cids == [111], f"Only FX should flatten before weekend, got {closed_cids}"

    asyncio.run(test_guards())
    print("✓ Test 4 passed: Async E2E, V5 LowPayoutGuard, Weekend FX Flatten & Dashboard 200 OK verified!")


if __name__ == "__main__":
    test_v3_config_and_universe()
    test_v3_strategy_gates()
    test_v3_risk_sizing_and_exits()
    test_v3_async_e2e_and_dashboard()
    print("\n🎉 ALL V3 PROFIT ENGINE UNIT + E2E TESTS PASSED 100%!")

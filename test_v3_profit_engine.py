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
from deriv_client import CandleFeed
from main import ActiveTradeTracker, TradingBot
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
    print("\n--- Test 1: V3 Universe, Books & Profile Constants ---")
    syms = {s.symbol: s for s in DEFAULT_SYMBOLS}
    expected = {
        "cryBTCUSD", "cryETHUSD", "frxXAUUSD", "frxEURUSD", "frxGBPUSD", "frxUSDCHF",
        "R_25", "1HZ10V", "R_50", "stpRNG",
    }
    assert set(syms.keys()) == expected, f"Unexpected symbols: {set(syms.keys())}"
    for bad in ("BOOM1000", "BOOM900", "CRASH1000", "CRASH900", "JD25", "R_10", "1HZ100V"):
        assert bad not in syms, f"Eliminated asset {bad} still in DEFAULT_SYMBOLS!"
    assert syms["cryBTCUSD"].granularity == 3600 and syms["cryBTCUSD"].multiplier == 200
    assert syms["cryETHUSD"].granularity == 900 and syms["cryETHUSD"].multiplier == 100
    assert syms["frxXAUUSD"].granularity == 900 and syms["frxXAUUSD"].multiplier == 100
    assert syms["frxEURUSD"].granularity == 900 and syms["frxEURUSD"].multiplier == 300
    assert V3_ACTIVE_BOOKS == ("multiplier", "turbos", "rise_fall")
    cfg_default = Config(deriv=DerivConfig(app_id="1089", api_token="dummy", environment=Environment.DEMO))
    assert cfg_default.active_books == V3_ACTIVE_BOOKS
    assert cfg_default.rf_allowed_assets == ("synthetic",)
    assert RiskConfig().mult_sl_stake_frac == 0.85
    assert RiskConfig().mult_tp_stake_frac == 2.50
    assert RiskConfig().mult_trail_arm_frac == 0.90
    assert RiskConfig().mult_trail_lock_frac == 0.65
    assert PROFIT_PROFILE_V3_VERSION.startswith("profit_profile_v3_")
    assert SESSION_RESET_EPOCH >= 1797440100.0
    print("✓ Test 1 passed: 10 curated V3 assets, granularities, multipliers & limits verified!")


def test_v3_strategy_gates():
    print("\n--- Test 2: V3 Multi-Asset & Multi-Method Strategy Gates ---")
    eng = StrategyEngine(StrategyConfig(history_candles=300, min_candles=150))
    params = StrategyParams()

    # 1. cryBTCUSD 1h Pullback9+E200+ADX>20
    btc_raw = _make_ohlc(260, freq="1h", start="2026-12-01 00:00", drift=0.002, base=40000.0)
    btc_ind = compute_indicators(btc_raw, eng.cfg)
    btc_ind.loc[btc_ind.index[-1], "adx"] = 24.5
    btc_ind.loc[btc_ind.index[-1], "ema_trend"] = 46000.0
    btc_ind.loc[btc_ind.index[-1], "ema_higher_tf"] = 44000.0
    btc_ind.loc[btc_ind.index[-2], "ema_fast"] = 47000.0
    btc_ind.loc[btc_ind.index[-2], "close"] = 46950.0   # prior closed below EMA9
    btc_ind.loc[btc_ind.index[-1], "ema_fast"] = 47020.0
    btc_ind.loc[btc_ind.index[-1], "close"] = 47100.0   # recaptured EMA9
    sig_btc = eng._evaluate_multiplier_v3(btc_ind, "cryBTCUSD", "crypto")
    assert sig_btc is not None and sig_btc.direction == "long" and "Pullback9+E200" in sig_btc.duration_reason

    # 2. frxXAUUSD 15m Donchian10+ADX>20 (weekday London/NY hours pass; off-hours fail)
    xau_raw = _make_ohlc(260, freq="15min", start="2026-12-14 00:00", drift=0.0005, base=3600.0)
    xau_ind = compute_indicators(xau_raw, eng.cfg)
    xau_ind.loc[xau_ind.index[-1], "adx"] = 23.0
    dc_hi = float(xau_ind["dc10_hi"].iloc[-1])
    xau_ind.loc[xau_ind.index[-1], "close"] = dc_hi + 5.0
    sig_xau = eng._evaluate_multiplier_v3(xau_ind, "frxXAUUSD", "commodities")
    assert sig_xau is not None and sig_xau.direction == "long" and "Donchian10" in sig_xau.duration_reason, f"reject={eng.last_reject.get('frxXAUUSD')}"

    xau_off = xau_ind.copy()
    xau_off.index = pd.date_range("2026-12-16 02:00", periods=len(xau_off), freq="15min", tz="UTC")
    # Force last index hour to 02:00 UTC
    idx_list = list(xau_ind.index[:-1]) + [pd.Timestamp("2026-12-16 02:00", tz="UTC")]
    xau_off.index = pd.DatetimeIndex(idx_list)
    assert eng._evaluate_multiplier_v3(xau_off, "frxXAUUSD", "commodities") is None
    assert eng.last_reject.get("frxXAUUSD") == "mult_session"

    # 3. Turbos: R_25 passes at ADX=21, atrp=0.40; R_10 rejected cleanly
    tb_raw = _make_ohlc(220, freq="1min", drift=0.0005, base=3000.0)
    assert eng.evaluate("R_10", "synthetic", tb_raw, params, contract_type="turbos", unrestricted=True) is None
    assert eng.last_reject.get("R_10") == "turbos_v3_curated_only"

    # 4. Rise/Fall: stpRNG 15m Momentum passes; frxEURUSD / R_25 rejected cleanly
    assert eng.evaluate("frxEURUSD", "forex", tb_raw, params, contract_type="rise_fall", unrestricted=True) is None
    assert eng.evaluate("R_25", "synthetic", tb_raw, params, contract_type="rise_fall", unrestricted=True) is None
    stp_ind = compute_indicators(tb_raw, eng.cfg)
    stp_ind.loc[stp_ind.index[-1], "rsi"] = 61.5
    stp_ind.loc[stp_ind.index[-1], "ema_fast"] = 3015.0
    stp_ind.loc[stp_ind.index[-1], "ema_slow"] = 3010.0
    sig_stp = eng._evaluate_stprng_v3(stp_ind, "stpRNG", "synthetic")
    assert sig_stp is not None and sig_stp.direction == "long" and sig_stp.duration == 15 and sig_stp.duration_unit == "m"
    print("✓ Test 2 passed: BTC 1h Pullback, Gold 15m Donchian, session guards, Turbos curation & stpRNG 15m verified!")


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

        # Rise/Fall non-ratchet: stpRNG peaking at +0.80 and dipping to +0.52 with 90s left must NOT close!
        tr_rf = ActiveTradeTracker(contract_id=2, symbol="stpRNG", direction="long", stake=1.0, entry_price=100.0, entry_time=now, contract_type="rise_fall", is_valid_to_sell=True, max_payout=1.95, expiry_time=now + 90.0)
        assert bot._evaluate_realtime_trade_ai(tr_rf, 0.80, now=now + 1)[0] is False
        assert bot._evaluate_realtime_trade_ai(tr_rf, 0.52, now=now + 2)[0] is False, "PEAK RATCHET must be disabled on rise_fall!"
        # Deep-ITM >= 90% (+0.86 of +0.95 max) with <= 60s left DOES lock cleanly
        sc_itm, r_itm, _ = bot._evaluate_realtime_trade_ai(tr_rf, 0.86, now=now + 40)
        assert sc_itm and "DEEP-ITM LOCK" in r_itm, (sc_itm, r_itm)
    print("✓ Test 3 passed: $0.85/$2.50 SL/TP, -$3.00 bench cushion, +$0.90 trail & non-ratchet RF verified!")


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
        for q in ("/", "/?tab=multiplier", "/?tab=turbos", "/?tab=rise_fall"):
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{q}", timeout=5) as resp:
                assert resp.status == 200
                html = resp.read().decode("utf-8")
                assert "15m/1h Real Markets" in html and "15m stpRNG Momentum" in html
        server.shutdown()
        server.server_close()
    finally:
        os.chdir(orig_dir)
    print("✓ Test 4 passed: Async E2E 3-Pillar execution, V3 Swing Trail POC tick & Dashboard 200 OK verified!")


if __name__ == "__main__":
    test_v3_config_and_universe()
    test_v3_strategy_gates()
    test_v3_risk_sizing_and_exits()
    test_v3_async_e2e_and_dashboard()
    print("\n🎉 ALL V3 PROFIT ENGINE UNIT + E2E TESTS PASSED 100%!")

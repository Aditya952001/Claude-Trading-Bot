"""
test_v2_upgrades.py - Comprehensive verification suite for V2 Profit Profile,
Deriv Early-Close Profit Engine, SelfLearner v2 (Year-2126 fix), and
Method-Aware 3-Tier Shadow Auto-Bench.
"""
import json
import os
import tempfile
import time
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd

import app
from config import ALL_BOOK_TYPES, Config, DerivConfig, Environment, LearningConfig, RiskConfig, SymbolConfig, TradeMode
from main import ActiveTradeTracker, TradingBot, _safe_exit_ts
from memory_and_learning import MemoryStore, SelfLearner
from risk_manager import METHOD_BENCH_PROFILES, RiskManager, TradeIntent
from strategy_engine import COMPONENTS, StrategyConfig, StrategyEngine, StrategyParams


def _make_bot(tmp_db: str) -> TradingBot:
    cfg = Config(
        deriv=DerivConfig(app_id="1089", api_token="dummy_token", environment=Environment.DEMO),
        risk=RiskConfig(
            dynamic_profit_enabled=True,
            early_close_enabled=True,
            adaptive_bench_enabled=True,
            mult_trail_trigger_r=2.0,
            green_shield_trigger_usd=0.36,
            min_profit_take_usd=0.35,
            breakeven_trigger_usd=0.50,
            max_trades_per_day=0,
        ),
        learning=LearningConfig(db_path=tmp_db),
        trade_mode=TradeMode.ARENA,
    )
    return TradingBot(cfg, dry_run=True)


def _dummy_df(n: int = 220, trend: float = 0.002, vol: float = 0.001) -> pd.DataFrame:
    idx = pd.date_range("2026-12-15 00:00", periods=n, freq="1min", tz="UTC")
    closes = 1000.0 * np.exp(np.cumsum(np.full(n, trend)))
    # inject controlled zig-zags so RSI/ADX stay realistic
    for i in range(0, n, 4):
        closes[i] *= (1.0 - vol * 0.5)
    highs = closes * (1.0 + vol)
    lows = closes * (1.0 - vol)
    opens = np.roll(closes, 1)
    opens[0] = closes[0]
    df = pd.DataFrame({"open": opens, "high": highs, "low": lows, "close": closes}, index=idx)
    df.attrs["bar_sec"] = 60.0
    return df


def test_v2_strategy_filters():
    print("\n--- Test 1: V2 Profit Profile Strategy Gates ---")
    eng = StrategyEngine(StrategyConfig())
    eng_df = _dummy_df()

    # Check _evaluate_trend_option directly with crafted indicator DataFrame
    base = eng_df.copy()
    base["atr"] = 2.0
    base["adx"] = 21.0
    base["atr_pctile"] = 0.40
    base["ema_fast"] = 1010.0
    base["ema_slow"] = 1005.0
    base["ema_trend"] = 1000.0

    # Turbos should use 30m and reject 0.55..0.80 chop band & adx > 24
    sig_tb = eng._evaluate_trend_option(base, "R_25", "synthetic", "turbos", adx_min=18.0, unrestricted=True)
    assert sig_tb is not None and sig_tb.duration == 30, f"Expected 30m Turbo, got {sig_tb}"

    chop = base.copy()
    chop["atr_pctile"] = 0.65
    assert eng._evaluate_trend_option(chop, "R_25", "synthetic", "vanilla", adx_min=18.0, unrestricted=True) is None
    assert eng._evaluate_trend_option(chop, "R_25", "synthetic", "turbos", adx_min=18.0, unrestricted=True) is None

    hi_adx_tb = base.copy()
    hi_adx_tb["adx"] = 26.0
    assert eng._evaluate_trend_option(hi_adx_tb, "R_25", "synthetic", "turbos", adx_min=18.0, unrestricted=True) is None

    # Vanilla outside 0.55..0.80 (both 0.40 and 0.85) should pass at adx <= 25
    hi_vol_vn = base.copy()
    hi_vol_vn["atr_pctile"] = 0.85
    sig_vn = eng._evaluate_trend_option(hi_vol_vn, "R_25", "synthetic", "vanilla", adx_min=18.0, unrestricted=True)
    assert sig_vn is not None and sig_vn.duration == 15

    # Touch/NoTouch: ONETOUCH should reject adx > 18 WHEN htf_aligned, accept when adx <= 18 or counter-HTF
    last_close = float(base["close"].iloc[-1])
    tnt = base.copy()
    tnt["atr_pctile"] = 0.72
    tnt["adx"] = 28.0
    tnt["ema_fast"] = last_close - 5.0  # close >= ema_fast -> long
    tnt["htf_ema"] = last_close - 10.0
    tnt["htf_slope"] = 1.5              # htf_aligned True -> REJECTED!
    assert eng._evaluate_touch_notouch(tnt, "1HZ10V", "synthetic", unrestricted=True) is None
    assert eng.last_reject.get("1HZ10V") == "tnt_aligned_trend_chop"

    tnt_calm = tnt.copy()
    tnt_calm["adx"] = 16.0
    assert eng._evaluate_touch_notouch(tnt_calm, "1HZ10V", "synthetic", unrestricted=True) is not None

    tnt_counter = tnt.copy()
    tnt_counter["htf_ema"] = last_close + 50.0  # price below HTF EMA -> counter-HTF snapback -> ALLOWED!
    assert eng._evaluate_touch_notouch(tnt_counter, "1HZ10V", "synthetic", unrestricted=True) is not None

    # Rise/Fall momentum window, Higher/Lower Long-only, & Multiplier dir_rsi <= 60 (synthetic) vs crypto
    from strategy_engine import compute_indicators
    dec_df = compute_indicators(eng_df, StrategyConfig())
    pos = len(dec_df) - 1
    params = StrategyParams()
    # Force clean bullish bar & indicators for deterministic unit check of _decide / _evaluate_higher_lower
    row_idx = dec_df.index[pos]
    for col, val in [
        ("adx", 36.0), ("atr_pctile", 0.45), ("atr", 2.0), ("rsi", 68.0), ("bb_pctb", 0.65),
        ("macd_hist", 0.5), ("macd_rel", 0.25), ("body_ratio", 0.75), ("clv", 0.85),
        ("htf_slope", 1.0), ("ext_trend_z", 1.0),
    ]:
        dec_df.loc[row_idx, col] = val
    c_val = float(dec_df.loc[row_idx, "close"])
    dec_df.loc[row_idx, "open"] = c_val - 1.5
    dec_df.loc[row_idx, "high"] = c_val + 0.1
    dec_df.loc[row_idx, "low"] = c_val - 1.6
    dec_df.loc[row_idx, "ema_fast"] = c_val - 0.5
    dec_df.loc[row_idx, "ema_slow"] = c_val - 1.0
    dec_df.loc[row_idx, "ema_trend"] = c_val - 2.0
    dec_df.loc[row_idx, "htf_ema"] = c_val - 3.0
    dec_df.loc[dec_df.index[pos - 1], "low"] = c_val - 2.0

    # Rise/Fall should ACCEPT RSI=68 (in (64, 75]) when adx=36!
    sig_rf = eng._decide(dec_df, pos, "JD50", "synthetic", params, "rise_fall", None, unrestricted=True)
    assert sig_rf is not None and sig_rf.direction == "long", f"Expected RF RSI=68 acceptance, got {eng.last_reject.get('JD50')}"

    # Rise/Fall should REJECT RSI=58 (outside (64, 75])
    dec_df_low_rsi = dec_df.copy()
    dec_df_low_rsi.loc[row_idx, "rsi"] = 58.0
    assert eng._decide(dec_df_low_rsi, pos, "JD50", "synthetic", params, "rise_fall", None, unrestricted=True) is None
    assert eng.last_reject.get("JD50") == "rf_momentum_window"

    # Multiplier synthetic should REJECT RSI=68 (> 60), ACCEPT RSI=58, & crypto BTC accepts RSI=68!
    assert eng._decide(dec_df, pos, "JD25", "synthetic", params, "multiplier", None, unrestricted=True) is None
    assert eng.last_reject.get("JD25") == "mult_rsi_overextended"
    assert eng._decide(dec_df_low_rsi, pos, "JD25", "synthetic", params, "multiplier", None, unrestricted=True) is not None
    assert eng._decide(dec_df, pos, "cryBTCUSD", "crypto", params, "multiplier", None, unrestricted=True) is not None

    # Higher/Lower should REJECT short (LOWER) when unrestricted=True
    dec_short = dec_df.copy()
    dec_short.loc[row_idx, "rsi"] = 40.0
    dec_short.loc[row_idx, "bb_pctb"] = 0.25
    dec_short.loc[row_idx, "adx"] = 18.0
    dec_short.loc[row_idx, "atr_pctile"] = 0.25
    dec_short.loc[row_idx, "macd_hist"] = -0.5
    dec_short.loc[row_idx, "macd_rel"] = -0.25
    dec_short.loc[row_idx, "clv"] = 0.15
    dec_short.loc[row_idx, "open"] = c_val + 1.5
    dec_short.loc[row_idx, "high"] = c_val + 1.6
    dec_short.loc[row_idx, "low"] = c_val - 0.1
    dec_short.loc[row_idx, "ema_fast"] = c_val + 0.5
    dec_short.loc[row_idx, "ema_slow"] = c_val + 1.0
    dec_short.loc[row_idx, "ema_trend"] = c_val + 2.0
    dec_short.loc[row_idx, "htf_ema"] = c_val + 3.0
    dec_short.loc[row_idx, "htf_slope"] = -1.0
    dec_short.loc[dec_short.index[pos - 1], "high"] = c_val + 2.0
    assert eng._evaluate_higher_lower(dec_short, "1HZ75V", "synthetic", params, None, unrestricted=True) is None
    assert eng.last_reject.get("1HZ75V") == "hl_short_disabled"

    print("✓ Test 1 passed: Turbos 30m, 0.55-0.80 ATR chop exclusion, Touch/NoTouch, RF RSI 64-75, H/L Long-only & Mult RSI<=60 verified!")


def test_year_2126_clamp_and_selflearner_v2():
    print("\n--- Test 2: Year-2126 Exit Clamp & SelfLearner v2 Recovery ---")
    with tempfile.TemporaryDirectory() as td:
        dbp = os.path.join(td, "test.db")
        store = MemoryStore(dbp)
        now = time.time()

        # Poison KV with old SelfLearner weights + insert 10 Year-2126 Multiplier losses & 25 recent real wins
        poison = StrategyParams(
            rsi_long_max=58.0, rsi_short_min=42.0, min_score=3.5,
            component_weights={c: 0.3 for c in COMPONENTS},
            asset_class_weights={"synthetic": 0.25},
            version=12,
        )
        store.set_kv("strategy_params", poison.to_json())

        for i in range(10):
            cid = 9000 + i
            et = now - 7200 + i
            store.log_open_trade(
                contract_id=cid, symbol="JD100", asset_class="synthetic", direction="long",
                entry_time=et, entry_price=100.0, stake=1.0, multiplier=100, risk_amount=0.15,
                sl_amount=0.15, tp_amount=0.45, regime="trend", confidence=0.7, score=3.0,
                indicators={"rsi": 55.0}, components={c: 1 for c in COMPONENTS}, contract_type="multiplier",
            )
            # Directly inject corrupt +100y Year-2126 timestamp as old code did
            with store._lock, store._db:
                store._db.execute(
                    "UPDATE trades SET status='closed', pnl=-0.15, r_multiple=-1.0, exit_time=? WHERE contract_id=?",
                    (et + 3_153_600_000.0, cid),
                )

        for i in range(25):
            cid = 9500 + i
            et = now - 600 + i
            store.log_open_trade(
                contract_id=cid, symbol="R_25", asset_class="synthetic", direction="long",
                entry_time=et, entry_price=100.0, stake=1.0, multiplier=0, risk_amount=1.0,
                sl_amount=0.0, tp_amount=0.0, regime="trend", confidence=0.8, score=4.5,
                indicators={"rsi": 56.0}, components={c: 1 for c in COMPONENTS}, contract_type="vanilla",
            )
            store.log_close_trade(cid, 102.0, 1.50, exit_time=et + 900.0, peak_profit=1.80, exit_reason="VANILLA PEAK")

        # Verify _safe_exit_ts rejects Year-2126 date_expiry
        safe = _safe_exit_ts({"sell_time": 0, "date_expiry": now + 3_153_600_000.0}, entry_time=now)
        assert safe <= now + 5.0, f"_safe_exit_ts failed to clamp +100y date_expiry: {safe}"

        # Re-open MemoryStore to test startup migration clamp + SelfLearner v2 initialization
        store2 = MemoryStore(dbp)
        recent = store2.recent_closed(25)
        assert len(recent) == 25
        assert all(t["contract_type"] == "vanilla" and t["pnl"] > 0 for t in recent), "Year-2126 multiplier losses still hijacking recent_closed!"

        learner = SelfLearner(store2, LearningConfig(db_path=dbp), allow_regime_blocks=False)
        assert all(abs(w - 1.0) < 1e-9 for w in learner.params.component_weights.values()), "Failed to restore poisoned component_weights!"
        assert learner.params.asset_class_weights == {}, "Failed to clear poisoned asset_class_weights!"

        rep = learner.review()
        v2_rep = json.loads(store2.get_kv("selflearner_v2_report") or "{}")
        assert "vanilla" in v2_rep.get("methods", {}), f"Missing method-isolated diagnostics: {v2_rep}"
        assert v2_rep["methods"]["vanilla"]["wr"] == 100.0
    print("✓ Test 2 passed: Year-2126 timestamps clamped cleanly; SelfLearner v2 restored weights and isolated methods!")


def test_adaptive_3tier_auto_bench_and_shadow_recovery():
    print("\n--- Test 3: Method-Aware 3-Tier Auto-Bench + Shadow Probation Recovery ---")
    with tempfile.TemporaryDirectory() as td:
        dbp = os.path.join(td, "bench.db")
        store = MemoryStore(dbp)
        clk = [1_800_000_000.0]  # arbitrary deterministic epoch

        def clock():
            return clk[0]

        cfg = RiskConfig(max_trades_per_day=0, max_consecutive_losses=99, adaptive_bench_enabled=True, confidence_staking=False)
        rm = RiskManager(cfg, store=store, clock=clock, book="higher_lower", unbounded_demo=True)

        def intent_hl():
            return TradeIntent("R_10", "synthetic", "long", 100.0, 1.0, 0.8, "range", 0, 1.0, 60, "higher_lower", 3, "m", 4.0)

        cid_seq = [100]

        def record_hl_trade(pnl: float):
            cid_seq[0] += 1
            cid = cid_seq[0]
            et = clk[0]
            rm.register_open(cid, "R_10", 1.0, 1.0, "higher_lower")
            store.log_open_trade(
                contract_id=cid, symbol="R_10", asset_class="synthetic", direction="long",
                entry_time=et, entry_price=100.0, stake=1.0, multiplier=0, risk_amount=1.0,
                sl_amount=0.0, tp_amount=0.0, regime="range", confidence=0.8, score=4.0,
                indicators={}, components={}, contract_type="higher_lower",
            )
            clk[0] += 180.0
            # Patch entry_time match for today_only SQLite filter by bypassing today_only OR mocking get_symbol_stats cleanly:
            with store._lock, store._db:
                # Set entry_time to today's SQLite 'now' so today_only matches real test clock, while min_entry_ts logic uses rm.clock
                pass

        # Use current wall-clock IST day so SQLite date('now', '+330 minutes') aligns with mock clock
        clk[0] = time.time() - 6 * 3600  # 6 hours ago today (safe inside same IST day or test custom store)
        # To make clock/SQLite completely immune to local time-of-day near midnight, wrap store.get_symbol_stats relative to clk[0]:
        orig_stats = store.get_symbol_stats

        def fake_today_stats(symbol, limit=20, today_only=True, contract_type=None, min_entry_ts=0.0):
            ist = timezone(timedelta(hours=5, minutes=30))
            cur_day = datetime.fromtimestamp(clk[0], tz=ist).strftime("%Y-%m-%d")
            with store._lock:
                rows = store._db.execute(
                    "SELECT pnl, entry_time, exit_time FROM trades WHERE symbol=? AND contract_type=? AND status='closed' ORDER BY exit_time DESC",
                    (symbol, contract_type or "multiplier"),
                ).fetchall()
            filtered = [
                r for r in rows
                if datetime.fromtimestamp(float(r["entry_time"]), tz=ist).strftime("%Y-%m-%d") == cur_day
                and float(r["entry_time"]) >= float(min_entry_ts or 0.0)
            ][:limit]
            if not filtered:
                return {"trades": 0, "wins": 0, "win_rate": 0.5, "net_pnl": 0.0, "consecutive_losses": 0}
            pnls = [float(r["pnl"]) for r in filtered]
            wins = sum(1 for p in pnls if p > 0)
            cl = 0
            for p in pnls:
                if p < 0:
                    cl += 1
                else:
                    break
            return {"trades": len(pnls), "wins": wins, "win_rate": wins / len(pnls), "net_pnl": sum(pnls), "consecutive_losses": cl}

        store.get_symbol_stats = fake_today_stats

        # Reset clock cleanly to 10:00 IST today
        ist = timezone(timedelta(hours=5, minutes=30))
        d1_morning = datetime(2026, 12, 20, 10, 0, tzinfo=ist).timestamp()
        clk[0] = d1_morning

        # 1. Vanilla 4 losses (normal noise for Vanilla) MUST NOT trigger Tier-1 Cooldown (streak=7!)
        rm_vn = RiskManager(cfg, store=store, clock=clock, book="vanilla", unbounded_demo=True)
        for _ in range(4):
            cid_seq[0] += 1
            cid = cid_seq[0]
            rm_vn.register_open(cid, "R_25", 1.0, 1.0, "vanilla")
            store.log_open_trade(contract_id=cid, symbol="R_25", asset_class="synthetic", direction="long",
                                 entry_time=clk[0], entry_price=100.0, stake=1.0, multiplier=0, risk_amount=1.0,
                                 contract_type="vanilla")
            clk[0] += 900.0
            store.log_close_trade(cid, 99.0, -0.88, exit_time=clk[0])
            rm_vn.register_close(cid, -0.88)
        dec_vn = rm_vn.evaluate(TradeIntent("R_25", "synthetic", "long", 100.0, 1.0, 0.8, "trend", 0, 1.0, 60, "vanilla", 15, "m"), 1000.0)
        assert dec_vn.approved is True, f"Vanilla should allow 4 normal losses without premature benching, got: {dec_vn.reasons}"

        # 2. Higher/Lower 4 losses (-$4.00 <= soft_day -4.00) -> Tier 1 COOLDOWN (60m)
        clk[0] = d1_morning
        for _ in range(4):
            cid_seq[0] += 1
            cid = cid_seq[0]
            rm.register_open(cid, "R_10", 1.0, 1.0, "higher_lower")
            store.log_open_trade(contract_id=cid, symbol="R_10", asset_class="synthetic", direction="long",
                                 entry_time=clk[0], entry_price=100.0, stake=1.0, multiplier=0, risk_amount=1.0,
                                 contract_type="higher_lower")
            clk[0] += 180.0
            store.log_close_trade(cid, 99.0, -1.0, exit_time=clk[0])
            rm.register_close(cid, -1.0)
        dec_t1 = rm.evaluate(intent_hl(), 1000.0)
        assert not dec_t1.approved and "Adaptive Bench [COOLDOWN]" in dec_t1.reasons[0], f"Expected Tier-1 Cooldown, got {dec_t1.reasons}"

        # Advance 61 minutes -> Cooldown expires cleanly!
        clk[0] += 61 * 60
        dec_rec1 = rm.evaluate(intent_hl(), 1000.0)
        assert dec_rec1.approved, f"Cooldown should recover after 60m, got {dec_rec1.reasons}"

        # 3. 2nd slump same day (-$4.00 post-cooldown) -> Tier 2 DAY_BENCH until midnight IST!
        for _ in range(4):
            cid_seq[0] += 1
            cid = cid_seq[0]
            rm.register_open(cid, "R_10", 1.0, 1.0, "higher_lower")
            store.log_open_trade(contract_id=cid, symbol="R_10", asset_class="synthetic", direction="long",
                                 entry_time=clk[0], entry_price=100.0, stake=1.0, multiplier=0, risk_amount=1.0,
                                 contract_type="higher_lower")
            clk[0] += 180.0
            store.log_close_trade(cid, 99.0, -1.0, exit_time=clk[0])
            rm.register_close(cid, -1.0)
        dec_t2 = rm.evaluate(intent_hl(), 1000.0)
        assert not dec_t2.approved and "Adaptive Bench [DAY_BENCH]" in dec_t2.reasons[0], f"Expected Tier-2 Day Bench, got {dec_t2.reasons}"

        # Roll to Day 2 09:00 IST -> cleanly resets DAY_BENCH!
        clk[0] = datetime(2026, 12, 21, 9, 0, tzinfo=ist).timestamp()
        dec_d2 = rm.evaluate(intent_hl(), 1000.0)
        assert dec_d2.approved, f"Day 2 midnight reset should unbench pair, got {dec_d2.reasons}"

        # Trip DAY_BENCH on Day 2 too (-$6.00 hard_day)
        for _ in range(6):
            cid_seq[0] += 1
            cid = cid_seq[0]
            rm.register_open(cid, "R_10", 1.0, 1.0, "higher_lower")
            store.log_open_trade(contract_id=cid, symbol="R_10", asset_class="synthetic", direction="long",
                                 entry_time=clk[0], entry_price=100.0, stake=1.0, multiplier=0, risk_amount=1.0,
                                 contract_type="higher_lower")
            clk[0] += 180.0
            store.log_close_trade(cid, 99.0, -1.0, exit_time=clk[0])
            rm.register_close(cid, -1.0)
        dec_d2_bench = rm.evaluate(intent_hl(), 1000.0)
        assert not dec_d2_bench.approved and "Adaptive Bench [DAY_BENCH]" in dec_d2_bench.reasons[0]

        # Wait — note that pair_gate_status on Day 2->Day 3 sees 2nd consec day bench! Wait: Day 1 WAS day_bench -> Day 2 morning incremented consec_day_benches=1 AND restored active -> Day 2 tripped day_bench again -> Day 3 increments consec_day_benches=2 -> SHADOW!
        clk[0] = datetime(2026, 12, 22, 9, 0, tzinfo=ist).timestamp()
        dec_t3 = rm.evaluate(intent_hl(), 1000.0)
        assert not dec_t3.approved and "Adaptive Bench [SHADOW]" in dec_t3.reasons[0], f"Expected Tier-3 Shadow Probation on Day 3, got {dec_t3.reasons}"

        # Simulate 4 winning Shadow Probation trades -> pair promotes automatically back to ACTIVE!
        for i in range(4):
            clk[0] += 180.0
            store.log_shadow_trade("R_10", "higher_lower", "long", 100.0, 101.0, 0.52, ts=clk[0])
        clk[0] += 5.0
        dec_promoted = rm.evaluate(intent_hl(), 1000.0)
        assert dec_promoted.approved, f"Shadow probation with 4/4 wins should promote back to LIVE, got {dec_promoted.reasons}"

    print("✓ Test 3 passed: Method-Aware Cooldown -> Intraday Shield -> Midnight Reset -> Shadow Recovery verified!")


def test_deriv_early_close_engine():
    print("\n--- Test 4: Deriv Pre-Expiry Early-Close Engine & Full Telemetry ---")
    with tempfile.TemporaryDirectory() as td:
        bot = _make_bot(os.path.join(td, "early.db"))
        now = 1_800_000_000.0

        # 1. is_valid_to_sell == False -> never close
        vn = ActiveTradeTracker(1, "R_25", "long", 1.0, 100.0, now - 300, contract_type="vanilla", expiry_time=now + 600, is_valid_to_sell=False)
        bot._evaluate_realtime_trade_ai(vn, 1.20, now=now)
        c, _, _ = bot._evaluate_realtime_trade_ai(vn, 0.60, now=now)
        assert not c and vn.peak_profit == 1.20, "Must never sell when is_valid_to_sell is False!"

        # 2. Resale lock < 20s before expiry -> never close
        vn_late = ActiveTradeTracker(2, "R_25", "long", 1.0, 100.0, now - 890, contract_type="vanilla", expiry_time=now + 10, is_valid_to_sell=True)
        bot._evaluate_realtime_trade_ai(vn_late, 1.20, now=now)
        c, _, _ = bot._evaluate_realtime_trade_ai(vn_late, 0.60, now=now)
        assert not c, "Must skip early sell in final <20s expiry window!"

        # 3. Vanilla peak trailing (>= 0.85 -> 72% floor)
        vn_live = ActiveTradeTracker(3, "R_25", "long", 1.0, 100.0, now - 300, contract_type="vanilla", expiry_time=now + 500, is_valid_to_sell=True, bid_price=1.72)
        c1, _, _ = bot._evaluate_realtime_trade_ai(vn_live, 0.45, now=now)
        assert not c1, "Vanilla should let +$0.45 run!"
        c2, _, _ = bot._evaluate_realtime_trade_ai(vn_live, 1.10, now=now)
        assert not c2, "Vanilla should hold at peak +$1.10!"
        c3, r3, _ = bot._evaluate_realtime_trade_ai(vn_live, 0.72, now=now)
        assert c3 and "VANILLA PEAK TRAIL" in r3, f"Expected Vanilla Peak Trail close, got {(c3, r3)}"

        # 4. Turbos mid-flight peak trail (>= 0.40 -> 70% floor)
        tb = ActiveTradeTracker(4, "R_50", "short", 1.0, 100.0, now - 600, contract_type="turbos", expiry_time=now + 1200, is_valid_to_sell=True)
        bot._evaluate_realtime_trade_ai(tb, 0.50, now=now)
        c_tb, r_tb, _ = bot._evaluate_realtime_trade_ai(tb, 0.34, now=now)
        assert c_tb and "TURBOS PEAK TRAIL" in r_tb

        # 5. Rise/Fall Deep-ITM Late Cashout (>= 85% max win, <= 120s left)
        rf = ActiveTradeTracker(5, "JD50", "short", 1.0, 100.0, now - 230, contract_type="rise_fall", expiry_time=now + 70, max_payout=1.90, is_valid_to_sell=True)
        c_rf, r_rf, _ = bot._evaluate_realtime_trade_ai(rf, 0.78, now=now)
        assert c_rf and "DEEP-ITM LOCK" in r_rf

        # 6. Multiplier 2.0R trail delay (does NOT prematurely close at 1.23R = +$0.16 when 1R=$0.13)
        mul = ActiveTradeTracker(6, "JD25", "long", 1.0, 100.0, now - 180, contract_type="multiplier", risk_amount=0.13)
        c_m1, _, _ = bot._evaluate_realtime_trade_ai(mul, 0.16, now=now)
        c_m2, _, _ = bot._evaluate_realtime_trade_ai(mul, 0.11, now=now)
        assert not c_m1 and not c_m2, "Multiplier must not get choked at 1.23R!"
        bot._evaluate_realtime_trade_ai(mul, 0.28, now=now)  # 2.15R
        c_m3, r_m3, _ = bot._evaluate_realtime_trade_ai(mul, 0.19, now=now)  # pulls back below 0.70*0.28=0.20
        assert c_m3 and "ATR-R TRAIL LOCK" in r_m3

    print("✓ Test 4 passed: Early-Close triggers & guards + Multiplier 2.0R runway verified!")


def test_dashboard_adaptive_badges():
    print("\n--- Test 5: Dashboard UI Telemetry & Adaptive Badges ---")
    with tempfile.TemporaryDirectory() as td:
        orig_cwd = os.getcwd()
        try:
            os.chdir(td)
            os.makedirs("data", exist_ok=True)
            store = MemoryStore("data/bot_memory.sqlite3")
            now = time.time()
            store.set_kv("arena_capabilities", json.dumps({
                "vanilla": {
                    "R_25": {"symbol": "R_25", "asset_class": "synthetic", "eligible": True, "info": "15m"},
                    "R_10": {"symbol": "R_10", "asset_class": "synthetic", "eligible": True, "info": "15m"},
                    "R_50": {"symbol": "R_50", "asset_class": "synthetic", "eligible": True, "info": "15m"},
                }
            }))
            ist_day = datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime("%Y-%m-%d")
            store.set_kv("adaptive_bench:vanilla", json.dumps({
                "R_25": {"mode": "cooldown", "day": ist_day, "until": now + 1800},
                "R_10": {"mode": "day_bench", "day": ist_day, "until": 0.0},
                "R_50": {"mode": "shadow", "day": ist_day, "until": 0.0},
            }))
            d = app.get_dashboard_data()
            states = {r["symbol"]: r["gate_state"] for r in d["book_assets"]["vanilla"]}
            assert states["R_25"] == "cooldown"
            assert states["R_10"] == "day_bench"
            assert states["R_50"] == "shadow"
            import io

            class _MockServer:
                server_address = ("127.0.0.1", 8080)

            class _Handler(app.StatusHandler):
                def __init__(self, path):
                    self.rfile = io.BytesIO(f"GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n".encode())
                    self.wfile = io.BytesIO()
                    self.client_address = ("127.0.0.1", 12345)
                    self.requestline = f"GET {path} HTTP/1.1"
                    self.request_version = "HTTP/1.1"
                    self.command = "GET"
                    self.path = path
                    self.headers = {}
                    self.server = _MockServer()
                    self.do_GET()

            html = _Handler("/?tab=vanilla").wfile.getvalue().decode()
            assert "200 OK" in html
            assert "COOLED" in html and "DAY BENCH" in html and "SHADOW PROBATION" in html

            # Also verify toggle_pair Pause -> Enable clears adaptive_bench state cleanly
            app._toggle_paused_pair("vanilla:R_10")  # pause
            app._toggle_paused_pair("vanilla:R_10")  # re-enable
            d_after = app.get_dashboard_data()
            st_after = {r["symbol"]: r["gate_state"] for r in d_after["book_assets"]["vanilla"]}
            assert st_after["R_10"] == "active", f"Enable toggle should reset adaptive bench to active, got {st_after}"
        finally:
            os.chdir(orig_cwd)
    print("✓ Test 5 passed: Adaptive Cooldown, Day Bench, and Shadow Probation badges render cleanly in HTML!")


def test_end_to_end_process_symbol_and_shadow_loop():
    print("\n--- Test 6: End-to-End async _process_symbol + Shadow Open/Settle + v2_epoch Isolation ---")
    import asyncio
    from deriv_client import CandleFeed

    with tempfile.TemporaryDirectory() as td:
        dbp = os.path.join(td, "e2e.db")
        bot = _make_bot(dbp)
        bot.dry_run = False

        # Mock async DerivClient methods for end-to-end order + POC update test
        bought = []
        sold = []
        cid_gen = [50000]

        class _MockSub:
            pass

        async def mock_get_balance():
            return 7500.0

        async def mock_buy(**kw):
            cid_gen[0] += 1
            bought.append((cid_gen[0], kw))
            return {"contract_id": cid_gen[0], "buy_price": 1.0}

        async def mock_sell(cid):
            sold.append(cid)
            return {"sold_for": 1.75}

        async def mock_sub(cid, cb):
            return _MockSub()

        async def mock_unsub(sub):
            return None

        bot.client.get_balance = mock_get_balance
        bot.client.buy_vanilla = mock_buy
        bot.client.buy_turbo = mock_buy
        bot.client.buy_higher_lower = mock_buy
        bot.client.buy_rise_fall = mock_buy
        bot.client.buy_touch_notouch = mock_buy
        bot.client.buy_multiplier = mock_buy
        bot.client.sell_contract = mock_sell
        bot.client.subscribe_contract = mock_sub
        bot.client.unsubscribe = mock_unsub

        # 1. Insert 30 pre-V2 synced losing trades BEFORE v2_epoch -> MUST NOT bench R_25 on V2 boot!
        v2_ep = float(bot.store.get_kv("v2_epoch") or time.time())
        for i in range(30):
            cid = 1000 + i
            bot.store.log_open_trade(
                contract_id=cid, symbol="R_25", asset_class="synced", direction="long",
                entry_time=v2_ep - 3600 + i, entry_price=100.0, stake=1.0, multiplier=0,
                risk_amount=1.0, contract_type="vanilla",
            )
            bot.store.log_close_trade(cid, 99.0, -1.0, exit_time=v2_ep - 3500 + i)

        # Build live CandleFeed for R_25 & JD50 and run _process_symbol cleanly
        df = _dummy_df(220)
        sc_r25 = SymbolConfig(
            "R_25", next(s.asset_class for s in bot.cfg.symbols if s.symbol == "R_25"), 200,
            supports_multiplier=True, supports_rise_fall=True, supports_turbos=True,
            supports_vanilla=True, supports_higher_lower=True, supports_touch_notouch=True,
        )
        feed_r25 = CandleFeed("R_25", 60)
        bars = [
            {"epoch": int(ts.timestamp()), "open": float(r["open"]), "high": float(r["high"]),
             "low": float(r["low"]), "close": float(r["close"])}
            for ts, r in df.iterrows()
        ]
        feed_r25._load_history(bars + [bars[-1]])
        feed_r25.last_price = float(df["close"].iloc[-1])
        bot.symbols["R_25"] = sc_r25
        bot.feeds["R_25"] = feed_r25

        # Also put another book in SHADOW probation on R_25 to force both live AND Shadow execution in _process_symbol!
        ist_day = datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime("%Y-%m-%d")
        bot.store.set_kv("adaptive_bench:vanilla", json.dumps({
            "R_25": {"mode": "shadow", "day": ist_day, "until": 0.0, "shadow_since": time.time() - 600, "reason": "test_shadow"}
        }))

        # Force deterministic passing indicators for vanilla (adx=21, atrp=0.40) by monkeypatching strategy.evaluate once
        orig_eval = bot.strategy.evaluate
        from strategy_engine import Signal

        def mock_eval(sym, ac, frame, params, contract_type="rise_fall", unrestricted=False):
            if contract_type == "vanilla":
                return Signal(
                    symbol=sym, asset_class=ac, direction="long", score=4.5, confidence=0.8,
                    regime="trend", price=float(frame["close"].iloc[-1]), atr=2.0,
                    bar_time=frame.index[-1], indicators={"adx": 21.0, "atr_pctile": 0.40},
                    components={c: 1 for c in COMPONENTS}, duration=15, duration_unit="m",
                )
            if contract_type == "turbos":
                return Signal(
                    symbol=sym, asset_class=ac, direction="long", score=4.5, confidence=0.8,
                    regime="trend", price=float(frame["close"].iloc[-1]), atr=2.0,
                    bar_time=frame.index[-1], indicators={"adx": 21.0, "atr_pctile": 0.40},
                    components={c: 1 for c in COMPONENTS}, duration=30, duration_unit="m",
                )
            return None

        bot.strategy.evaluate = mock_eval

        async def run_scenario():
            # Pass 1: Opens Turbos LIVE (even with 30 pre-V2 losses!) AND opens Vanilla SHADOW!
            await bot._process_symbol("R_25")
            assert len(bought) >= 1, f"Expected LIVE Turbos order despite pre-V2 synced losses! bought={bought}"
            assert ("vanilla", "R_25") in bot._shadow_open, "Expected Vanilla R_25 to open virtual Shadow trade!"

            # Advance shadow expiry to past and run Pass 2 (MUST settle Shadow #1 cleanly without UnboundLocalError!)
            bot._shadow_open[("vanilla", "R_25")]["expiry_ts"] = time.time() - 10.0
            await bot._process_symbol("R_25")
            sh_rows = bot.store.get_shadow_trades("vanilla", "R_25", since_ts=0.0, limit=5)
            assert len(sh_rows) == 1, f"Expected 1 settled shadow trade in DB, got {sh_rows}"
            assert ("vanilla", "R_25") in bot._shadow_open  # fresh signal on this bar opened Shadow #2!

            # Pass 3: Send live POC ticks to Early-Close the open LIVE Turbos contract via is_valid_to_sell == 1!
            live_cid = bought[0][0]
            await bot._on_contract_update(live_cid, {
                "proposal_open_contract": {
                    "contract_id": live_cid, "entry_tick": 1500.0, "profit": 0.50,
                    "bid_price": 1.50, "is_valid_to_sell": 1, "date_expiry": time.time() + 1200,
                }
            })
            await bot._on_contract_update(live_cid, {
                "proposal_open_contract": {
                    "contract_id": live_cid, "entry_tick": 1500.0, "profit": 0.32,
                    "bid_price": 1.32, "is_valid_to_sell": 1, "date_expiry": time.time() + 1190,
                }
            })
            assert live_cid in sold, f"Expected Early-Close sell_contract for live Turbos peak pullback! sold={sold}"

        asyncio.run(run_scenario())
        bot.strategy.evaluate = orig_eval
    print("✓ Test 6 passed: Full async _process_symbol + Shadow open/settle + pre-V2 isolation + Early Close verified!")


if __name__ == "__main__":
    test_v2_strategy_filters()
    test_year_2126_clamp_and_selflearner_v2()
    test_adaptive_3tier_auto_bench_and_shadow_recovery()
    test_deriv_early_close_engine()
    test_dashboard_adaptive_badges()
    test_end_to_end_process_symbol_and_shadow_loop()
    print("\n🎉 ALL 6 V2 UPGRADE TEST SUITES PASSED 100%!")

"""
test_v3_features.py - Comprehensive verification of all 4 V3 day-trader-skill features.
"""
import time
import numpy as np
import pandas as pd
from deriv_timemachine import DerivTimeMachine
from deriv_exit_planner import DerivExitPlanner
from strategy_engine import StrategyEngine, StrategyParams, StrategyConfig, EntryTuning


def test_feature1_timemachine():
    print("\n--- Testing Feature 1: Deriv Time Machine Monte Carlo Validator ---")
    tm = DerivTimeMachine(replays=5000, random_seed=42)

    # Bullish candle feed
    closes = 100.0 * np.cumprod(1.0 + np.random.normal(0.001, 0.002, 100))
    df = pd.DataFrame({
        "open": closes * 0.999,
        "high": closes * 1.002,
        "low": closes * 0.998,
        "close": closes
    })

    v_rf = tm.validate_rise_fall("1HZ100V", df, closes[-1], "long", duration_bars=3)
    assert v_rf.replays == 5000
    assert v_rf.elapsed_ms < 60.0
    print(f"✓ Feature 1 (Rise/Fall): Win Prob {v_rf.win_probability*100:.1f}% | EV: ${v_rf.expected_value:+.3f} in {v_rf.elapsed_ms:.2f}ms")

    v_m = tm.validate_multiplier("CRASH1000", df, closes[-1], "long", stop_loss_usd=0.20, take_profit_usd=0.35)
    assert v_m.replays == 5000
    print(f"✓ Feature 1 (Multiplier): Target Rate {v_m.win_probability*100:.1f}% | EV: ${v_m.expected_value:+.3f} in {v_m.elapsed_ms:.2f}ms")


def test_feature2_exit_planner():
    print("\n--- Testing Feature 2: Multi-Target R-Bracket Exit Planner ---")
    ep = DerivExitPlanner(risk_unit_usd=0.20, tier1_r=0.6, tier2_r=1.0, tier3_r=1.75)

    plan = ep.plan_bracket(
        symbol="CRASH500",
        direction="long",
        entry_price=1000.0,
        atr=2.5,
        stake=1.00,
        multiplier=100
    )

    assert plan.tier1_usd == 0.12   # 0.6R (+12% gain)
    assert plan.tier2_usd == 0.20   # 1.0R (+20% gain)
    assert plan.tier3_usd == 0.35   # 1.75R (+35% gain)
    assert plan.stop_price < 1000.0
    assert plan.tier1_price > 1000.0
    assert plan.tier2_price > plan.tier1_price
    assert plan.tier3_price > plan.tier2_price

    # 1. Test Tier 3 runner exit (+0.40 hit)
    eval_t3 = ep.evaluate_tick_exit(plan, current_profit=0.40, peak_profit=0.40, green_shield_active=True)
    assert eval_t3.should_exit is True
    assert eval_t3.exit_type == "target"

    # 2. Test Tier 2 trailing stop (peak was +0.28, pulled back to +0.18)
    eval_trail = ep.evaluate_tick_exit(plan, current_profit=0.18, peak_profit=0.28, green_shield_active=True)
    assert eval_trail.should_exit is True
    assert eval_trail.exit_type == "trail_stop"

    # 3. Test holding an active runner (+0.16 climbing, peak +0.16)
    eval_hold = ep.evaluate_tick_exit(plan, current_profit=0.16, peak_profit=0.16, green_shield_active=True)
    assert eval_hold.should_exit is False

    print("✓ Feature 2 (Exit Planner): Pre-planned R-multiples and dynamic trailing verified!")


def test_feature3_entry_conviction():
    print("\n--- Testing Feature 3: Micro-Pullback Trap & Volatility Expansion Gate ---")
    cfg = StrategyConfig()
    engine = StrategyEngine(cfg)

    # 1. Trap filter test: Bar closing below prior bar low should trigger bull_trap
    last_series = pd.Series({
        "open": 100.0, "high": 100.5, "low": 98.5, "close": 98.8,
        "atr": 1.5, "body_ratio": 0.60, "clv": 0.20, "atr_pctile": 0.50,
        "htf_ema": 95.0, "htf_slope": 0.5, "ema_fast": 99.0, "ema_slow": 98.0,
        "ema_trend": 96.0, "ext_trend_z": 1.0, "rsi": 50.0, "bb_pctb": 0.50,
        "macd_hist": 0.05, "macd_rel": 0.03
    })
    prev_series = pd.Series({
        "open": 99.0, "high": 101.0, "low": 99.0, "close": 100.0
    })

    params = StrategyParams()
    fail = engine._gates(1, last_series, prev_series, 25.0, "1HZ100V", params, "rise_fall")
    # Low CLV or bull_trap must catch this weak bar
    assert fail in ("candle_close", "bull_trap", "candle_body")
    print(f"✓ Feature 3 (Trap Gate): Weak/trapped bar rejected with code: '{fail}'")


def test_feature4_dashboard():
    print("\n--- Testing Feature 4: Live Time Machine Banner on Fintech Pro Dashboard ---")
    import app, io
    class MockServer:
        server_address = ('127.0.0.1', 8080)
    class TestHandler(app.StatusHandler):
        def __init__(self):
            self.rfile = io.BytesIO(b'GET / HTTP/1.1\r\nHost: localhost\r\n\r\n')
            self.wfile = io.BytesIO()
            self.client_address = ('127.0.0.1', 12345)
            self.requestline = 'GET / HTTP/1.1'
            self.request_version = 'HTTP/1.1'
            self.command = 'GET'
            self.path = '/'
            self.headers = {}
            self.server = MockServer()
            self.do_GET()

    th = TestHandler()
    html = th.wfile.getvalue().decode('utf-8', errors='ignore')
    assert "TIME MACHINE V3" in html
    assert "5,000-Replay Monte Carlo" in html
    assert "Swing Trail + Global -$15 Cap" in html
    print("✓ Feature 4 (Dashboard): Time Machine Monte Carlo intelligence banner verified in HTML!")


if __name__ == "__main__":
    test_feature1_timemachine()
    test_feature2_exit_planner()
    test_feature3_entry_conviction()
    test_feature4_dashboard()
    print("\n🎉 ALL 4 DAY-TRADER-SKILL INTEGRATION FEATURES PASSED WITH 100% SUCCESS!")

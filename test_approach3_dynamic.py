"""
test_approach3_dynamic.py - Comprehensive verification of Approach 3 (Dynamic Auto-Pruning).
"""
import time
import numpy as np
import pandas as pd
from config import Config, RiskConfig
from risk_manager import RiskManager, TradeIntent
from strategy_engine import (
    TOXIC_SYMBOLS, EXCLUDED_MULT_SYMBOLS, EXCLUDED_RF_SYMBOLS,
    rf_symbol_excluded, mult_symbol_excluded, symbol_excluded
)
from deriv_timemachine import DerivTimeMachine
from deriv_exit_planner import DerivExitPlanner


def test_no_hardcoded_blacklists():
    print("\n--- Test 1: Verify Static Blacklists are Removed ---")
    assert len(TOXIC_SYMBOLS) == 0, f"TOXIC_SYMBOLS should be empty, got {len(TOXIC_SYMBOLS)}"
    assert len(EXCLUDED_MULT_SYMBOLS) == 0, f"EXCLUDED_MULT_SYMBOLS should be empty, got {len(EXCLUDED_MULT_SYMBOLS)}"
    assert len(EXCLUDED_RF_SYMBOLS) == 0, f"EXCLUDED_RF_SYMBOLS should be empty, got {len(EXCLUDED_RF_SYMBOLS)}"

    # Test any symbol: should return False (no static veto)
    test_symbols = ["R_10", "BOOM1000", "CRASH500", "JD75", "1HZ100V", "CRYBTCUSD", "FRXEURUSD"]
    for sym in test_symbols:
        assert not rf_symbol_excluded(sym), f"{sym} should not be statically blocked"
        assert not mult_symbol_excluded(sym), f"{sym} should not be statically blocked"
        assert not symbol_excluded(sym), f"{sym} should not be statically blocked"

    print("✓ Test 1 passed: All static blacklists are completely removed! Assets are evaluated dynamically.")


def test_dynamic_ai_pruner():
    print("\n--- Test 2: Verify Dynamic Journal Auto-Pruner & 4h Cooldown ---")

    class MockMemoryStore:
        def __init__(self, stats_dict):
            self.stats_dict = stats_dict
            self.kv = {}
        def get_kv(self, key):
            return self.kv.get(key)
        def set_kv(self, key, val):
            self.kv[key] = val
        def get_symbol_stats(self, symbol, limit=15):
            return self.stats_dict.get(symbol, {"trades": 0, "wins": 0, "win_rate": 0.5, "net_pnl": 0.0, "consecutive_losses": 0})

    # Case A: High-performing symbol (e.g. 1HZ100V, 70% win rate)
    store = MockMemoryStore({
        "1HZ100V": {"trades": 10, "wins": 7, "win_rate": 0.70, "net_pnl": 4.50, "consecutive_losses": 0},
        "LOSING_SYM": {"trades": 10, "wins": 3, "win_rate": 0.30, "net_pnl": -2.50, "consecutive_losses": 1},
        "STREAK_LOSER": {"trades": 8, "wins": 5, "win_rate": 0.625, "net_pnl": 1.00, "consecutive_losses": 3},
    })

    rm = RiskManager(RiskConfig(max_trades_per_day=0), store=store)
    now = time.time()
    rm.last_close_ts["STREAK_LOSER"] = now - 1800  # lost 30 mins ago

    # 1. 1HZ100V should PASS
    intent_good = TradeIntent("1HZ100V", "synthetic", "long", 100.0, 1.0, 0.8, "trend", 0, 1.0, 60, "rise_fall")
    dec_good = rm.evaluate(intent_good, 1000.0)
    assert dec_good.approved is True, f"1HZ100V should be approved, reasons: {dec_good.reasons}"
    print("✓ Good performer (70% WR) is APPROVED!")

    # 2. LOSING_SYM (<45% WR, negative PnL) should be VETOED by Dynamic Pruner
    intent_bad = TradeIntent("LOSING_SYM", "synthetic", "long", 100.0, 1.0, 0.8, "trend", 0, 1.0, 60, "rise_fall")
    dec_bad = rm.evaluate(intent_bad, 1000.0)
    assert dec_bad.approved is False
    assert any("Dynamic asset pruner" in r for r in dec_bad.reasons), f"Expected Dynamic asset pruner veto, got: {dec_bad.reasons}"
    print(f"✓ Underperforming symbol (<45% WR) correctly VETOED by Dynamic Pruner: {dec_bad.reasons}")

    # 3. STREAK_LOSER (3 consecutive losses within 4h) should be VETOED by 4h Cooldown
    intent_streak = TradeIntent("STREAK_LOSER", "synthetic", "long", 100.0, 1.0, 0.8, "trend", 0, 1.0, 60, "multiplier")
    dec_streak = rm.evaluate(intent_streak, 1000.0)
    assert dec_streak.approved is False
    assert any("cooldown" in r.lower() for r in dec_streak.reasons), f"Expected cooldown veto, got: {dec_streak.reasons}"
    print(f"✓ Loss streak symbol (3 consecutive losses) correctly placed in 4h Cooldown: {dec_streak.reasons}")


def test_dynamic_timemachine_validation():
    print("\n--- Test 3: Verify Time Machine Gating on Any Asset ---")
    np.random.seed(42)
    tm = DerivTimeMachine(replays=3000, random_seed=42)

    # Synthetic candles with flat/negative drift
    closes = 100.0 * (1.0 + np.random.normal(-0.0005, 0.002, 100))
    df_weak = pd.DataFrame({
        "open": closes * 0.999,
        "high": closes * 1.001,
        "low": closes * 0.997,
        "close": closes
    })

    # CALL in flat/weak market should be rejected by Time Machine
    verdict = tm.validate_rise_fall("ANY_SYMBOL", df_weak, 100.0, "long", duration_bars=3)
    print(f"Time Machine on weak setup: Win Prob={verdict.win_probability*100:.1f}%, Approved={verdict.approved}")
    assert verdict.approved is False
    assert "below" in verdict.reason.lower() or "veto" in verdict.reason.lower()
    print("✓ Test 3 passed: Time Machine independently protects capital regardless of symbol!")


def test_config_all_assets_allowed():
    print("\n--- Test 4: Verify Config Allows All Asset Classes ---")
    cfg = Config.from_env()
    assert "synthetic" in cfg.rf_allowed_assets
    assert "forex" in cfg.rf_allowed_assets
    assert "commodities" in cfg.rf_allowed_assets
    assert "crypto" in cfg.rf_allowed_assets
    print(f"✓ Test 4 passed: All asset classes enabled: {cfg.rf_allowed_assets}")


if __name__ == "__main__":
    test_no_hardcoded_blacklists()
    test_dynamic_ai_pruner()
    test_dynamic_timemachine_validation()
    test_config_all_assets_allowed()
    print("\n🎉 ALL APPROACH 3 DYNAMIC UNIT TESTS PASSED WITH 100% SUCCESS!")

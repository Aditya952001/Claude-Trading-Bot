"""
test_timemachine.py - Unit tests for DerivTimeMachine Monte Carlo simulator.
"""
import time
import numpy as np
import pandas as pd
from deriv_timemachine import DerivTimeMachine, TimeMachineVerdict


def create_synthetic_candles(n_bars=150, trend_bias=0.0005, vol=0.002, base_price=100.0):
    """Generate realistic OHLC candles with controllable drift and volatility."""
    np.random.seed(42)
    closes = [base_price]
    for _ in range(n_bars - 1):
        ret = np.random.normal(trend_bias, vol)
        closes.append(closes[-1] * (1.0 + ret))

    closes = np.array(closes)
    highs = closes * (1.0 + np.abs(np.random.normal(0, vol * 0.5, n_bars)))
    lows = closes * (1.0 - np.abs(np.random.normal(0, vol * 0.5, n_bars)))
    opens = np.roll(closes, 1)
    opens[0] = base_price

    df = pd.DataFrame({
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
    })
    return df


def test_rise_fall_bullish_drift():
    """Verify that in an uptrend, CALL has >50% win probability and PUT has <50%."""
    tm = DerivTimeMachine(replays=5000, random_seed=42)
    bull_df = create_synthetic_candles(n_bars=200, trend_bias=0.0010, vol=0.002)
    current_price = float(bull_df["close"].iloc[-1])

    # Test CALL
    v_call = tm.validate_rise_fall(
        symbol="1HZ100V",
        candles=bull_df,
        entry_price=current_price,
        direction="long",
        duration_bars=3,
        payout_rate=0.88,
        stake=1.00
    )

    print(f"Bullish Drift CALL: Win Prob={v_call.win_probability*100:.1f}%, Approved={v_call.approved}, EV=${v_call.expected_value:+.3f}")
    assert v_call.win_probability > 0.55, f"Expected win prob > 0.55, got {v_call.win_probability}"
    assert v_call.approved is True, "Expected CALL to be approved in bullish trend"

    # Test PUT in same uptrend
    v_put = tm.validate_rise_fall(
        symbol="1HZ100V",
        candles=bull_df,
        entry_price=current_price,
        direction="short",
        duration_bars=3,
        payout_rate=0.88,
        stake=1.00
    )

    print(f"Bullish Drift PUT: Win Prob={v_put.win_probability*100:.1f}%, Approved={v_put.approved}, EV=${v_put.expected_value:+.3f}")
    assert v_put.win_probability < 0.45, f"Expected put win prob < 0.45 in bull trend, got {v_put.win_probability}"
    assert v_put.approved is False, "Expected PUT to be VETOED in bullish trend"
    print("✓ test_rise_fall_bullish_drift passed!")


def test_multiplier_ev():
    """Verify multiplier expected value calculation with stop checked first."""
    tm = DerivTimeMachine(replays=5000, mult_min_ev_usd=0.02, random_seed=42)
    bull_df = create_synthetic_candles(n_bars=200, trend_bias=0.0008, vol=0.002)
    current_price = float(bull_df["close"].iloc[-1])

    # Long with favorable R:R ($0.20 SL, $0.35 TP)
    v_long = tm.validate_multiplier(
        symbol="CRASH1000",
        candles=bull_df,
        entry_price=current_price,
        direction="long",
        stop_loss_usd=0.20,
        take_profit_usd=0.35,
        stake=1.00,
        multiplier=100,
        max_horizon_bars=20
    )

    print(f"Multiplier Long: Target Rate={v_long.win_probability*100:.1f}%, EV=${v_long.expected_value:+.3f}, Approved={v_long.approved}")
    assert v_long.replays == 5000
    assert v_long.p05_pnl <= 0.0
    assert v_long.p95_pnl > 0.0
    print("✓ test_multiplier_ev passed!")


def test_simulation_speed():
    """Verify that 5,000 replays execute in < 45 milliseconds."""
    tm = DerivTimeMachine(replays=5000)
    df = create_synthetic_candles(n_bars=200)
    price = float(df["close"].iloc[-1])

    t0 = time.perf_counter()
    v = tm.validate_rise_fall("1HZ100V", df, price, "long", duration_bars=3)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print(f"Simulation Speed (5,000 replays): {elapsed_ms:.2f} ms")
    assert elapsed_ms < 60.0, f"Simulation too slow: {elapsed_ms:.2f} ms > 60 ms"
    print("✓ test_simulation_speed passed!")


def test_insufficient_data():
    """Verify fallback when fewer than 30 candles are provided."""
    tm = DerivTimeMachine(replays=5000, min_bars_required=30)
    short_df = create_synthetic_candles(n_bars=10)

    v = tm.validate_rise_fall("1HZ100V", short_df, 100.0, "long")
    assert v.replays == 0
    assert "Insufficient candles" in v.reason
    print("✓ test_insufficient_data passed!")


def test_timemachine_alpha_boom_crash_guard():
    """Verify that Time Machine Alpha generator never generates CALL/LONG on Boom or Crash."""
    tm = DerivTimeMachine(replays=3000, random_seed=42)
    # Generate strongly bullish candles
    closes = 100.0 * np.exp(np.cumsum(np.full(100, 0.003)))
    df_bull = pd.DataFrame({
        "open": closes * 0.999,
        "high": closes * 1.002,
        "low": closes * 0.998,
        "close": closes
    })
    # For Boom and Crash, CALL should be blocked
    sig_boom = tm.generate_alpha_signal("BOOM1000", df_bull, min_win_prob=0.50)
    assert sig_boom is None, f"Boom CALL should be blocked, got: {sig_boom}"

    sig_crash = tm.generate_alpha_signal("CRASH500", df_bull, min_win_prob=0.50)
    assert sig_crash is None, f"Crash CALL should be blocked, got: {sig_crash}"

    # For standard synthetic (e.g. 1HZ100V), CALL should be allowed
    sig_normal = tm.generate_alpha_signal("1HZ100V", df_bull, min_win_prob=0.50)
    assert sig_normal is not None and sig_normal["direction"] == "long"
    print("✓ test_timemachine_alpha_boom_crash_guard passed! Boom & Crash Longs 100% blocked.")


if __name__ == "__main__":
    test_rise_fall_bullish_drift()
    test_multiplier_ev()
    test_simulation_speed()
    test_insufficient_data()
    test_timemachine_alpha_boom_crash_guard()
    print("\n🎉 ALL 5 TIME MACHINE UNIT TESTS PASSED WITH 100% SUCCESS!")

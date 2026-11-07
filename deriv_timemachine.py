"""
deriv_timemachine.py - Real-Time Monte Carlo Pre-Trade Simulator for Deriv.
Adapted from Jakeschincariol/day-trader-skill for continuous synthetics and forex.

Before risking capital, replays 5,000 to 10,000 simulated forward paths
from the symbol's empirical candle distribution to compute honest win probabilities.
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd

log = logging.getLogger("timemachine")


@dataclass(frozen=True)
class TimeMachineVerdict:
    approved: bool
    win_probability: float          # 0.0 to 1.0 (e.g. 0.625 = 62.5%)
    breakeven_hurdle: float         # e.g. 0.550 for Rise/Fall
    expected_value: float           # Expected profit in USD per $1.00 staked
    replays: int
    median_pnl: float               # 50th percentile simulated PnL
    p05_pnl: float                  # 5th percentile worst-case PnL
    p95_pnl: float                  # 95th percentile best-case PnL
    elapsed_ms: float               # Simulation compute latency in milliseconds
    reason: str


class DerivTimeMachine:
    """
    Monte Carlo forward simulator for Deriv Rise/Fall and Multiplier contracts.

    Uses empirical bar ratio transitions from recent candles to simulate forward price
    trajectories and verify if a setup beats the mathematical breakeven hurdle.
    """

    def __init__(
        self,
        replays: int = 5000,
        rf_edge_hurdle: float = 0.550,     # 55.0% minimum win probability for Rise/Fall
        mult_min_ev_usd: float = 0.020,    # +$0.02 expected value per $1 staked for Multipliers
        min_bars_required: int = 30,
        random_seed: Optional[int] = None,
    ):
        self.replays = replays
        self.rf_edge_hurdle = rf_edge_hurdle
        self.mult_min_ev_usd = mult_min_ev_usd
        self.min_bars_required = min_bars_required
        self.rng = np.random.default_rng(random_seed)

    def _extract_ratio_pool(self, df: pd.DataFrame) -> Optional[np.ndarray]:
        """
        Extract empirical 1-bar relative ratios:
        (open/prev_close, high/prev_close, low/prev_close, close/prev_close)
        """
        if df is None or len(df) < self.min_bars_required:
            return None

        closes = df["close"].values
        highs = df["high"].values
        lows = df["low"].values
        opens = df["open"].values

        prev_closes = closes[:-1]
        valid_mask = prev_closes > 1e-12

        if np.sum(valid_mask) < self.min_bars_required - 1:
            return None

        c_prev = prev_closes[valid_mask]
        c_ratios = closes[1:][valid_mask] / c_prev
        h_ratios = highs[1:][valid_mask] / c_prev
        l_ratios = lows[1:][valid_mask] / c_prev
        o_ratios = opens[1:][valid_mask] / c_prev

        # Shape: (N_bars, 4) -> [open_r, high_r, low_r, close_r]
        pool = np.column_stack([o_ratios, h_ratios, l_ratios, c_ratios])
        return pool

    def validate_rise_fall(
        self,
        symbol: str,
        candles: pd.DataFrame,
        entry_price: float,
        direction: str,              # 'long'/'call' or 'short'/'put'
        duration_bars: int = 3,      # Default 3m expiry = 3 bars
        payout_rate: float = 0.88,   # Standard Deriv payout ~88%
        stake: float = 1.00,
    ) -> TimeMachineVerdict:
        """
        Replay Rise/Fall contract 5,000-10,000 times over duration_bars.
        Win condition: Price strictly beyond entry price at expiry (ties lose).
        """
        t0 = time.perf_counter()
        pool = self._extract_ratio_pool(candles)

        if pool is None:
            # Not enough data: fall through conservatively
            return TimeMachineVerdict(
                approved=True,
                win_probability=0.50,
                breakeven_hurdle=self.rf_edge_hurdle,
                expected_value=0.0,
                replays=0,
                median_pnl=0.0,
                p05_pnl=-stake,
                p95_pnl=stake * payout_rate,
                elapsed_ms=0.0,
                reason="Insufficient candles for Time Machine simulation; passing with warning"
            )

        n_pool = len(pool)
        duration_bars = max(1, int(duration_bars))

        # Vectorized bootstrapping: draw (replays, duration_bars) random bar steps
        idx = self.rng.integers(0, n_pool, size=(self.replays, duration_bars))
        close_ratios = pool[idx, 3]  # close/prev_close is index 3

        # Cumulative price multiplier at expiry
        cum_mult = np.prod(close_ratios, axis=1)
        final_prices = entry_price * cum_mult

        is_call = direction.lower() in ("long", "call", "higher")

        # Ties lose on Deriv digital options: must be strictly higher for CALL, strictly lower for PUT
        if is_call:
            wins_mask = final_prices > entry_price
        else:
            wins_mask = final_prices < entry_price

        win_count = int(np.sum(wins_mask))
        win_prob = win_count / self.replays

        # Mathematical breakeven hurdle for this specific payout
        # e.g. at 0.88 payout, breakeven is 1/(1+0.88) = 53.19%
        breakeven = 1.0 / (1.0 + payout_rate)
        hurdle = max(breakeven, self.rf_edge_hurdle)

        # Expected Value (EV) per trade in USD
        # EV = (P_win * payout * stake) - ((1 - P_win) * stake)
        expected_value = (win_prob * payout_rate * stake) - ((1.0 - win_prob) * stake)

        # PnL distribution
        sim_pnls = np.where(wins_mask, stake * payout_rate, -stake)
        median_pnl = float(np.median(sim_pnls))
        p05 = float(np.percentile(sim_pnls, 5))
        p95 = float(np.percentile(sim_pnls, 95))

        approved = win_prob >= hurdle and expected_value >= 0.0

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if approved:
            reason = (f"Time Machine APPROVED: {self.replays} replays show {win_prob*100:.1f}% win rate "
                      f"(beats {hurdle*100:.1f}% hurdle | EV: +${expected_value:.3f})")
        else:
            reason = (f"Time Machine VETO: {self.replays} replays show only {win_prob*100:.1f}% win rate "
                      f"(below {hurdle*100:.1f}% hurdle | EV: ${expected_value:+.3f})")

        return TimeMachineVerdict(
            approved=approved,
            win_probability=round(win_prob, 4),
            breakeven_hurdle=round(hurdle, 4),
            expected_value=round(expected_value, 4),
            replays=self.replays,
            median_pnl=round(median_pnl, 2),
            p05_pnl=round(p05, 2),
            p95_pnl=round(p95, 2),
            elapsed_ms=round(elapsed_ms, 2),
            reason=reason
        )

    def validate_multiplier(
        self,
        symbol: str,
        candles: pd.DataFrame,
        entry_price: float,
        direction: str,              # 'long' or 'short'
        stop_loss_usd: float = 0.20,
        take_profit_usd: float = 0.30,
        stake: float = 1.00,
        multiplier: int = 100,
        max_horizon_bars: int = 30,  # Max bars to simulate forward
    ) -> TimeMachineVerdict:
        """
        Replay Multiplier contract 5,000-10,000 times bar by bar.
        Conservative rule: Stop-loss is checked BEFORE take-profit on every bar.
        """
        t0 = time.perf_counter()
        pool = self._extract_ratio_pool(candles)

        if pool is None:
            return TimeMachineVerdict(
                approved=True,
                win_probability=0.50,
                breakeven_hurdle=0.50,
                expected_value=0.0,
                replays=0,
                median_pnl=0.0,
                p05_pnl=-stop_loss_usd,
                p95_pnl=take_profit_usd,
                elapsed_ms=0.0,
                reason="Insufficient candles for Multiplier Time Machine; passing"
            )

        n_pool = len(pool)
        max_horizon_bars = max(5, int(max_horizon_bars))

        # Convert dollar stops to fractional price shifts:
        # PnL = stake * multiplier * (price_change_pct)
        # Therefore, price_change_pct = PnL / (stake * multiplier)
        notional = max(1.0, float(stake * multiplier))
        sl_pct = stop_loss_usd / notional
        tp_pct = take_profit_usd / notional

        is_long = direction.lower() in ("long", "call", "up")

        # Calculate absolute price boundaries
        if is_long:
            sl_price = entry_price * (1.0 - sl_pct)
            tp_price = entry_price * (1.0 + tp_pct)
        else:
            sl_price = entry_price * (1.0 + sl_pct)
            tp_price = entry_price * (1.0 - tp_pct)

        # Draw random transitions for all replays: shape (replays, max_horizon_bars, 4)
        idx = self.rng.integers(0, n_pool, size=(self.replays, max_horizon_bars))
        sampled_bars = pool[idx]  # [o, h, l, c] relative to prev close

        outcomes = np.zeros(self.replays, dtype=np.float32)  # +take_profit or -stop_loss
        settled = np.zeros(self.replays, dtype=bool)

        curr_prices = np.full(self.replays, entry_price, dtype=np.float64)

        # Walk forward bar by bar
        for step in range(max_horizon_bars):
            if np.all(settled):
                break

            step_bars = sampled_bars[:, step, :]  # shape: (replays, 4)
            high_r = step_bars[:, 1]
            low_r = step_bars[:, 2]
            close_r = step_bars[:, 3]

            step_high = curr_prices * high_r
            step_low = curr_prices * low_r
            curr_prices = curr_prices * close_r

            active = ~settled

            if is_long:
                # Conservative rule: Check Stop Loss first
                hit_sl = active & (step_low <= sl_price)
                outcomes[hit_sl] = -stop_loss_usd
                settled[hit_sl] = True

                # Check Take Profit for remaining active
                hit_tp = (~settled) & active & (step_high >= tp_price)
                outcomes[hit_tp] = take_profit_usd
                settled[hit_tp] = True
            else:
                # Short: High touches SL -> Stop out first
                hit_sl = active & (step_high >= sl_price)
                outcomes[hit_sl] = -stop_loss_usd
                settled[hit_sl] = True

                # Low touches TP -> Target hit
                hit_tp = (~settled) & active & (step_low <= tp_price)
                outcomes[hit_tp] = take_profit_usd
                settled[hit_tp] = True

        # Unsettled positions at horizon: mark-to-market at final price
        unsettled = ~settled
        if np.any(unsettled):
            if is_long:
                pct_diff = (curr_prices[unsettled] - entry_price) / entry_price
            else:
                pct_diff = (entry_price - curr_prices[unsettled]) / entry_price
            mtm_pnl = np.clip(stake * multiplier * pct_diff, -stop_loss_usd, take_profit_usd)
            outcomes[unsettled] = mtm_pnl

        wins_mask = outcomes > 0.0
        win_count = int(np.sum(wins_mask))
        win_prob = win_count / self.replays

        # Mathematical breakeven hurdle for this risk/reward ratio
        breakeven = stop_loss_usd / (stop_loss_usd + take_profit_usd)
        expected_value = float(np.mean(outcomes))

        median_pnl = float(np.median(outcomes))
        p05 = float(np.percentile(outcomes, 5))
        p95 = float(np.percentile(outcomes, 95))

        approved = (expected_value >= self.mult_min_ev_usd) and (win_prob >= breakeven)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if approved:
            reason = (f"Time Machine APPROVED: {self.replays} replays show {win_prob*100:.1f}% target rate "
                      f"(breakeven {breakeven*100:.1f}% | EV: +${expected_value:.3f})")
        else:
            reason = (f"Time Machine VETO: {self.replays} replays show only {win_prob*100:.1f}% target rate "
                      f"(below breakeven {breakeven*100:.1f}% | EV: ${expected_value:+.3f})")

        return TimeMachineVerdict(
            approved=approved,
            win_probability=round(win_prob, 4),
            breakeven_hurdle=round(breakeven, 4),
            expected_value=round(expected_value, 4),
            replays=self.replays,
            median_pnl=round(median_pnl, 2),
            p05_pnl=round(p05, 2),
            p95_pnl=round(p95, 2),
            elapsed_ms=round(elapsed_ms, 2),
            reason=reason
        )

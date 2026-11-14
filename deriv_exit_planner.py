"""
deriv_exit_planner.py - Structural Multi-Target R-Multiple Bracket Exit Planner.
Adapted from Jakeschincariol/day-trader-skill (trader-exit) for Deriv Multipliers.

Plans structural 1R, 1.5R, and 2.5R profit targets and dynamic trailing stops BEFORE entry,
eliminating arbitrary fixed-cent exits and enabling trades to capture full trend runners.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class BracketExitPlan:
    """Pre-planned structural bracket levels for a trade."""
    symbol: str
    direction: str                # 'long' or 'short'
    entry_price: float
    atr: float
    risk_unit_usd: float          # 1R in USD (default $0.20)

    # Dollar profit tiers
    tier1_usd: float              # 1.0R (+0.20) -> Green Shield activation
    tier2_usd: float              # 1.5R (+0.30) -> 75% Peak Profit Lock
    tier3_usd: float              # 2.5R (+0.50) -> Full Runner Target

    # Absolute price levels
    stop_price: float             # 1R Stop level
    tier1_price: float            # 1.0R Target level
    tier2_price: float            # 1.5R Target level
    tier3_price: float            # 2.5R Target level


@dataclass(frozen=True)
class ExitEvaluation:
    """Real-time exit evaluation result."""
    should_exit: bool
    exit_type: str                # 'target' | 'trail_stop' | 'green_shield' | 'loss_cap' | 'stagnation' | 'none'
    realized_usd: float
    reason: str


class DerivExitPlanner:
    """
    Plans and manages structural R-multiple bracket exits for Deriv Multipliers.
    """

    def __init__(
        self,
        risk_unit_usd: float = 0.20,      # 1R = $0.20 (matches -$0.20 max loss cap)
        tier1_r: float = 0.6,             # 0.6R = +$0.12 (Green Shield activation at +12% gain)
        tier2_r: float = 1.0,             # 1.0R = +$0.20 (75% Trail Lock at +20% gain)
        tier3_r: float = 1.75,            # 1.75R = +$0.35 (Runner Target at +35% gain)
        trail_fraction: float = 0.75,     # Lock 75% of peak profit in Tier 2
        green_shield_lock_usd: float = 0.05, # Guaranteed +$0.05 profit floor once Green Shield triggers
    ):
        self.risk_unit_usd = risk_unit_usd
        self.tier1_r = tier1_r
        self.tier2_r = tier2_r
        self.tier3_r = tier3_r
        self.trail_fraction = trail_fraction
        self.green_shield_lock_usd = green_shield_lock_usd

    def plan_bracket(
        self,
        symbol: str,
        direction: str,
        entry_price: float,
        atr: float,
        stake: float = 1.00,
        multiplier: int = 100,
    ) -> BracketExitPlan:
        """
        Compute structural R-multiple targets and price levels before entry.
        """
        is_long = direction.lower() in ("long", "call", "up")
        notional = max(1.0, float(stake * multiplier))

        r_usd = self.risk_unit_usd
        t1_usd = round(r_usd * self.tier1_r, 3)
        t2_usd = round(r_usd * self.tier2_r, 3)
        t3_usd = round(r_usd * self.tier3_r, 3)

        # Price shifts based on notional: price_shift = (USD / notional) * entry_price
        sl_shift = (r_usd / notional) * entry_price
        t1_shift = (t1_usd / notional) * entry_price
        t2_shift = (t2_usd / notional) * entry_price
        t3_shift = (t3_usd / notional) * entry_price

        if is_long:
            stop_price = entry_price - sl_shift
            t1_price = entry_price + t1_shift
            t2_price = entry_price + t2_shift
            t3_price = entry_price + t3_shift
        else:
            stop_price = entry_price + sl_shift
            t1_price = entry_price - t1_shift
            t2_price = entry_price - t2_shift
            t3_price = entry_price - t3_shift

        return BracketExitPlan(
            symbol=symbol,
            direction=direction,
            entry_price=entry_price,
            atr=atr,
            risk_unit_usd=r_usd,
            tier1_usd=t1_usd,
            tier2_usd=t2_usd,
            tier3_usd=t3_usd,
            stop_price=round(stop_price, 5),
            tier1_price=round(t1_price, 5),
            tier2_price=round(t2_price, 5),
            tier3_price=round(t3_price, 5),
        )

    def evaluate_tick_exit(
        self,
        plan: BracketExitPlan,
        current_profit: float,
        peak_profit: float,
        green_shield_active: bool,
    ) -> ExitEvaluation:
        """
        Evaluate real-time exit rules on every tick.
        """
        # 1. Hard software loss cap (-1.0R = -$0.20)
        if current_profit <= -plan.risk_unit_usd:
            return ExitEvaluation(
                should_exit=True,
                exit_type="loss_cap",
                realized_usd=current_profit,
                reason=f"Hit 1.0R Software Loss Cap (-${abs(current_profit):.2f})"
            )

        # 2. Tier 3 Target Hit (2.5R = +$0.50+)
        if current_profit >= plan.tier3_usd:
            return ExitEvaluation(
                should_exit=True,
                exit_type="target",
                realized_usd=current_profit,
                reason=f"Hit 2.5R Runner Target (+${current_profit:.2f} >= ${plan.tier3_usd:.2f})"
            )

        # 3. Tier 2: Dynamic Trailing Lock (Peak was >= 1.5R = +$0.30)
        if peak_profit >= plan.tier2_usd:
            trail_floor = max(plan.tier1_usd, round(peak_profit * self.trail_fraction, 2))
            if current_profit <= trail_floor:
                return ExitEvaluation(
                    should_exit=True,
                    exit_type="trail_stop",
                    realized_usd=current_profit,
                    reason=f"1.5R Dynamic Trail Stop Hit: Captured +${current_profit:.2f} (Floor was ${trail_floor:.2f}, Peak was ${peak_profit:.2f})"
                )

        # 4. Tier 1: Green Shield Lock (Peak was >= 1.0R = +$0.20, or triggered earlier)
        if (peak_profit >= plan.tier1_usd or green_shield_active) and current_profit <= self.green_shield_lock_usd:
            return ExitEvaluation(
                should_exit=True,
                exit_type="green_shield",
                realized_usd=current_profit,
                reason=f"Green Shield Lock: Secured profit +${current_profit:.2f} (Peak was +${peak_profit:.2f})"
            )

        return ExitEvaluation(
            should_exit=False,
            exit_type="none",
            realized_usd=current_profit,
            reason="Holding position in bracket"
        )

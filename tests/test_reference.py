"""Compare the engine with a slow, independent model of the README fill rules.

The model works in whole ticks and whole cents, so it shares no float
arithmetic with the C++ code. Rule numbers refer to the README table.
"""

from collections import Counter

import numpy as np
import pytest
from backtest_engine import ExitReason, run_engine

SERIES = 3_000
ORDERS_PER_SERIES = 6
COMMISSION_CENTS = 62

# tick size, dollars per point, cents per tick
CONTRACTS = [
    pytest.param(0.25, 5.0, 125, id="MES"),
    pytest.param(0.25, 2.0, 50, id="MNQ"),
    pytest.param(0.1, 10.0, 100, id="tenth-tick"),   # 0.1 is inexact in binary
]


def reference_entry(bars, order):
    """Return (bar, price, filled_at_open), or None if the order never fills."""
    signal, side, is_limit, limit = order[:4]
    for i in range(signal + 1, len(bars)):
        open_, high, low, _, session, contract = bars[i]
        if (session, contract) != bars[signal][4:]:
            return None                                       # rules 8 and 9
        if not is_limit:
            return i, open_ + side, True                      # rule 1
        if side == 1:
            if open_ < limit:
                return i, min(open_ + 1, limit), True         # rule 7
            if low <= limit - 1:
                return i, limit, False                        # rule 6
        else:
            if open_ > limit:
                return i, max(open_ - 1, limit), True
            if high >= limit + 1:
                return i, limit, False
    return None


def reference_exit(bars, order, entry_bar, at_open, slippage):
    """Return (bar, price, reason)."""
    side, stop, target = order[1], order[4], order[5]
    for i in range(entry_bar, len(bars)):
        open_, high, low, close, session, contract = bars[i]
        touched_stop = low <= stop if side == 1 else high >= stop
        if touched_stop:                                      # rule 3: stop first
            worst = min(open_, stop) if side == 1 else max(open_, stop)
            return i, worst - side * slippage, ExitReason.STOP          # rule 2
        through_target = high > target if side == 1 else low < target
        if through_target and (at_open or i > entry_bar):     # rules 10 and 11
            return i, target, ExitReason.TARGET
        flat = close - side * slippage                        # rule 4
        if i + 1 == len(bars):
            return i, flat, ExitReason.END_OF_DATA
        if bars[i + 1][4] != session:
            return i, flat, ExitReason.SESSION
        if bars[i + 1][5] != contract:
            return i, flat, ExitReason.ROLL
    raise AssertionError("unreachable")


def reference_run(bars, orders, slippage, cents_per_tick):
    trades = []
    for index, order in enumerate(orders):
        entry = reference_entry(bars, order)
        if entry is None:
            continue
        entry_bar, entry_price, at_open = entry
        exit_bar, exit_price, reason = reference_exit(
            bars, order, entry_bar, at_open, slippage)
        side, contracts = order[1], order[6]
        cents = contracts * ((exit_price - entry_price) * side * cents_per_tick
                             - 2 * COMMISSION_CENTS)
        trades.append((index, entry_bar, exit_bar, entry_price, exit_price,
                       int(reason), cents))
    return trades


def random_case(rng):
    """Short, jumpy series and tight orders, so that edge cases are common."""
    n = int(rng.integers(3, 25))
    bars, price, session, contract = [], 18_000, 1, 1
    for _ in range(n):
        session += int(rng.random() < 0.1)
        contract += int(rng.random() < 0.05)
        open_ = price + int(rng.integers(-3, 4))
        close = open_ + int(rng.integers(-4, 5))
        high = max(open_, close) + int(rng.integers(0, 4))
        low = min(open_, close) - int(rng.integers(0, 4))
        bars.append((open_, high, low, close, session, contract))
        price = close

    orders = []
    for _ in range(ORDERS_PER_SERIES):
        signal = int(rng.integers(0, n))
        side = int(rng.choice([1, -1]))
        near = bars[signal][3]
        orders.append((
            signal, side, int(rng.integers(0, 2)),
            near + int(rng.integers(-6, 7)),
            near - side * int(rng.integers(1, 12)),
            near + side * int(rng.integers(1, 12)),
            int(rng.integers(1, 4)),
        ))
    return bars, orders, int(rng.integers(0, 4))


def engine_run(bars, orders, slippage, tick_size, point_value):
    # Divide rather than multiply for 0.1, to get the same float as the
    # decimal price in a data file.
    per_point = round(1 / tick_size)
    b, o = list(zip(*bars)), list(zip(*orders))
    prices = [np.array(col, dtype=np.float64) / per_point for col in b[:4]]
    levels = [np.array(col, dtype=np.float64) / per_point for col in o[3:6]]
    return run_engine(
        *prices, np.array(b[4], dtype=np.int32), np.array(b[5], dtype=np.int64),
        np.array(o[0], dtype=np.int64), np.array(o[1], dtype=np.int32),
        np.array(o[2], dtype=np.int32), *levels, np.array(o[6], dtype=np.int32),
        tick_size, point_value, COMMISSION_CENTS / 100,
        exit_slippage_ticks=slippage,
    )


@pytest.mark.parametrize("tick_size, point_value, cents_per_tick", CONTRACTS)
def test_engine_matches_reference(tick_size, point_value, cents_per_tick):
    seen = Counter()
    for seed in range(SERIES):
        bars, orders, slippage = random_case(np.random.default_rng(seed))
        expected = reference_run(bars, orders, slippage, cents_per_tick)
        trades = engine_run(bars, orders, slippage, tick_size, point_value)
        actual = [
            (oi, eb, xb, round(ep / tick_size, 4), round(xp / tick_size, 4),
             reason, round(pnl * 100, 4))
            for oi, eb, xb, ep, xp, reason, pnl in trades.tolist()
        ]
        assert actual == expected, f"seed {seed}: {bars=} {orders=} {slippage=}"
        seen.update(ExitReason(t[5]).name for t in expected)
        seen["unfilled"] += len(orders) - len(expected)

    # Guard against a generator change that quietly stops covering a path.
    for outcome in [*(r.name for r in ExitReason), "unfilled"]:
        assert seen[outcome] > 100, f"{outcome} is barely tested: {seen}"

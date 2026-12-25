# backtest-engine-cpp

A C++20 backtest execution engine with Python bindings. Signals stay in Python; order execution runs in C++.

## Install

Needs Python 3.10+ and a C++20 compiler (MSVC on Windows, GCC on Linux).

```
python -m pip install git+https://github.com/ruhanpandit/backtest-engine-cpp
```

## Usage

```python
import numpy as np
from backtest_engine import ExitReason, run_engine

trades = run_engine(
    # bars: 1-D, C-contiguous, equal length
    np.array([4500.0, 4503.0, 4508.0]),                      # open
    np.array([4505.0, 4510.0, 4515.0]),                      # high
    np.array([4498.0, 4501.0, 4506.0]),                      # low
    np.array([4503.0, 4508.0, 4514.0]),                      # close
    np.array([20230901] * 3, dtype=np.int32),                # session_date
    np.array([1] * 3, dtype=np.int64),                       # instrument_id
    # orders: one row per order
    np.array([0], dtype=np.int64),                           # signal_bar
    np.array([1], dtype=np.int32),                           # side: 1 buy, -1 sell
    np.array([0], dtype=np.int32),                           # entry_type: 0 market, 1 limit
    np.array([0.0]),                                         # entry_price (limit orders only)
    np.array([4500.0]),                                      # stop
    np.array([4514.0]),                                      # target
    np.array([1], dtype=np.int32),                           # contracts
    # tick size, dollars per point, commission per side
    0.25, 5.0, 0.62,
    exit_slippage_ticks=1,                                   # stop and flatten exits; 1 is the default
)

trades["pnl"].sum()                                   # 52.51
trades[trades["exit_reason"] == ExitReason.TARGET]    # trades that hit the target
```

`trades` is a NumPy structured array with `order_index`, `entry_bar`, `exit_bar`, `entry_price`, `exit_price`, `exit_reason` and `pnl`.

An order that never fills produces no trade, so row `k` of `trades` is not always order `k`. `order_index` is the order's position in the input arrays: `stop[trades["order_index"]]` gives each trade's stop.

Bars are read directly from NumPy's memory with no copy. A wrong dtype, a non-contiguous bar array or a length mismatch raises an error instead of silently copying. The GIL is released while the engine runs, so backtests can run in parallel threads; do not modify the arrays during a run.

## Fill rules

OHLC bars do not show the order of prices inside a bar. When a bar is ambiguous, the engine assumes the worse outcome: wrongly trusting a bad strategy costs more than passing on a good one.

An order signalled on bar `i` can first fill on bar `i+1`, so there is no lookahead.

| # | Situation | Rule | Why | Status |
|---|---|---|---|---|
| 1 | Market entry | Fill at the next bar's open plus 1 tick against the trade | A market order crosses the spread, and price can move before it fills. One tick is a simple estimate and may be too low in fast markets. | Done |
| 2 | Bar opens through the stop | Fill from the open, not the stop price, less exit slippage | A triggered stop becomes a market order, so it gets the next available price. | Done |
| 3 | Stop and target both inside one bar | Stop wins | The bar cannot show which came first. Assuming the stop avoids inflating the win rate. | Done |
| 4 | Last bar of a session, a contract or the data | Check stop, then target, then flatten at that bar's close, less exit slippage | Stops and targets are live during the bar; the flatten happens at its close. Using the close keeps overnight and roll gaps out of P&L. | Done |
| 5 | Stop or target on the entry bar (entry at the open) | Allowed | The whole bar happens after an entry at the open. | Done |
| 6 | Price reaches a limit entry | Needs a trade-through of at least 1 tick; fill at the limit price | On a touch, other orders may be ahead in the queue. | Done |
| 7 | Bar opens past the limit at a better price | Fill like a market order with a price cap: buy at min(open + 1 tick, limit), sell at max(open - 1 tick, limit) | The order can trade at once, so it crosses the spread like rule 1. The limit is still the worst price it accepts. | Done |
| 8 | Signal on the last bar of a session or contract | Cancel the order | Stop and target levels are stale after an overnight gap, and priced off the wrong contract after a roll. | Done |
| 9 | Limit entry not filled | Cancel at the end of the session or contract | Same reason as rule 8. | Done |
| 10 | Limit fills mid-bar | Only the stop can exit on that bar; the target counts from the next bar | Price must pass through the limit to reach the stop, but the target may have traded before the fill. | Done |
| 11 | Price reaches a target | Needs a trade-through of at least 1 tick; fill at the target price | A target is a resting limit order, so the queue argument in rule 6 applies to it too. | Done |

Stop and flatten exits pay `exit_slippage_ticks` (default 1), because they are market orders. Targets fill at the target price. A limit entry that fills mid-bar (rule 6) pays no slippage. If a session and a contract end on the same bar, the exit reason is `SESSION`.

Limit entry prices, stops and targets must be multiples of `tick_size`. Anything else raises a `ValueError` that names the order.

## Contract specs

| Contract | Dollars per point | Tick size | Dollars per tick |
|---|---|---|---|
| MES | $5.00 | 0.25 | $1.25 |
| MNQ | $2.00 | 0.25 | $0.50 |

Commission is a parameter, charged per contract per side. P&L is net of commission and rounded to the cent once per trade.

## Limitations

- **Orders are independent.** The engine does not track a net position, account balance or margin, so overlapping trades never affect each other.
- **Price order inside a bar is unknown.** Ambiguous bars take the worse outcome (rules 3 and 10), so results lean pessimistic.
- **Slippage is fixed.** Market entries always pay 1 tick, and stop and flatten exits pay `exit_slippage_ticks`. Real slippage grows in fast markets, so stops may still be optimistic there.
- **Orders always fill in full.** There is no order book or queue model beyond the trade-through rule.

## Benchmark

Real ES one-minute bars, 2019 to 2024 (2,114,000 bars), with a market order every 30 bars. Single thread, AMD Ryzen 7 8845HS, Windows, MSVC.

| Workload | Trades | Bars visited | Median time | Bars per second |
|---|---|---|---|---|
| 10-point stop, 20-point target | 70,419 | 20.2 million | 63 to 64 ms | 317 to 321 million |
| Hold to session end | 70,419 | 48.0 million | 114 to 117 ms | 411 to 422 million |

Bars per second counts only the bars each order visits, not the whole history. Ranges are the medians of three runs. The timing covers the full `run_engine` call, including validation and building the result, but not data loading.

```
python -m pip install -e ".[bench]"
python bench/benchmark.py
```

The benchmark needs `EDGE_LAB_DATA_DIR` to point at a futures-data-store data folder.

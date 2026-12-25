"""Bars-per-second benchmark on real ES history.

    python -m pip install -e ".[bench]"
    python bench/benchmark.py

Needs EDGE_LAB_DATA_DIR. Only the run_engine call is timed, not data loading.

A bar counts once for each order that visits it. The engine scans from entry
to exit, so counting the whole history would overstate its speed. All orders
are market orders, whose scan covers exactly entry_bar to exit_bar inclusive.
"""

import os
import statistics
import sys
import time

import numpy as np
from backtest_engine import run_engine

START, END = "2019-01-01", "2024-12-30"
BARS_BETWEEN_SIGNALS = 30
REPEATS = 15

# name: (stop distance, target distance) in points
WORKLOADS = {
    "10pt stop / 20pt target": (10.0, 20.0),
    "hold to session end": (1e6, 1e6),
}


def make_orders(close, stop_points, target_points):
    """A market order every BARS_BETWEEN_SIGNALS bars, alternating buy and sell."""
    signal = np.arange(0, len(close) - 1, BARS_BETWEEN_SIGNALS, dtype=np.int64)
    n = len(signal)
    side = np.where(np.arange(n) % 2 == 0, 1, -1).astype(np.int32)
    price = close[signal]
    return (
        signal,
        side,
        np.zeros(n, dtype=np.int32),
        np.zeros(n, dtype=np.float64),
        price - side * stop_points,
        price + side * target_points,
        np.ones(n, dtype=np.int32),
    )


def main():
    if not os.environ.get("EDGE_LAB_DATA_DIR"):
        sys.exit("Set EDGE_LAB_DATA_DIR to the futures-data-store data folder.")
    from futures_data_store.query import get_bars, to_arrays

    arrays = to_arrays(get_bars("ES", START, END, session="globex"))
    bars = [arrays[k] for k in
            ("open", "high", "low", "close", "session_date", "instrument_id")]
    print(f"ES {START} to {END}: {len(bars[0]):,} bars in history\n")
    print(f"{'workload':<26}{'trades':>9}{'bars visited':>15}"
          f"{'median ms':>12}{'M bars/s':>11}")

    for name, (stop, target) in WORKLOADS.items():
        orders = make_orders(arrays["close"], stop, target)
        trades = run_engine(*bars, *orders, 0.25, 5.0, 0.62)
        visited = int((trades["exit_bar"] - trades["entry_bar"] + 1).sum())

        times = []
        for _ in range(REPEATS):
            start = time.perf_counter()
            run_engine(*bars, *orders, 0.25, 5.0, 0.62)
            times.append(time.perf_counter() - start)
        median = statistics.median(times)
        print(f"{name:<26}{len(trades):>9,}{visited:>15,}"
              f"{median * 1e3:>12.1f}{visited / median / 1e6:>11.0f}")


if __name__ == "__main__":
    main()

"""Optional checks on real ES bars. Skipped without the data or the bench extra."""

import os

import numpy as np
import pytest
from backtest_engine import ExitReason, run_engine

if not os.environ.get("EDGE_LAB_DATA_DIR"):
    pytest.skip("EDGE_LAB_DATA_DIR is not set", allow_module_level=True)
query = pytest.importorskip("futures_data_store.query")


def test_two_weeks_spanning_a_roll():
    a = query.to_arrays(query.get_bars("ES", "2023-09-08", "2023-09-22", session="globex"))
    assert len(np.unique(a["instrument_id"])) == 2, "window should contain one roll"

    signal = np.arange(0, len(a["close"]) - 1, 30, dtype=np.int64)
    n = len(signal)
    side = np.where(np.arange(n) % 2 == 0, 1, -1).astype(np.int32)
    price = a["close"][signal]
    trades = run_engine(
        a["open"], a["high"], a["low"], a["close"], a["session_date"], a["instrument_id"],
        signal, side, np.zeros(n, dtype=np.int32), np.zeros(n),
        price - side * 10.0, price + side * 20.0, np.ones(n, dtype=np.int32),
        0.25, 5.0, 0.62,
    )
    entry, exit_ = trades["entry_bar"], trades["exit_bar"]

    assert len(trades) > 100
    assert {ExitReason.TARGET, ExitReason.STOP, ExitReason.SESSION} <= set(trades["exit_reason"])
    # No trade is held across a session or a roll.
    assert (a["session_date"][entry] == a["session_date"][exit_]).all()
    assert (a["instrument_id"][entry] == a["instrument_id"][exit_]).all()
    # Every exit is within its bar, give or take the 1 tick of exit slippage.
    assert (trades["exit_price"] >= a["low"][exit_] - 0.25).all()
    assert (trades["exit_price"] <= a["high"][exit_] + 0.25).all()

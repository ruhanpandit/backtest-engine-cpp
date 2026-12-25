"""Core engine tests against the hand-calculated 10-bar fixture."""

import numpy as np
import pytest
from backtest_engine._core import run_engine

TICK_SIZE = 0.25
POINT_VALUE = 5.0   # MES: $5/point
COMMISSION = 0.62   # per side


def _run(bars, orders):
    """Helper: call the C++ engine with the fixture data."""
    return run_engine(
        bars["open"], bars["high"], bars["low"], bars["close"],
        bars["session_date"], bars["instrument_id"],
        orders["signal_bar"],
        orders["side"],
        orders["entry_type"],
        orders["entry_price"],
        orders["stop"],
        orders["target"],
        orders["contracts"],
        TICK_SIZE, POINT_VALUE, COMMISSION,
    )


class TestFillRules:
    """Each test maps to one exit path in the fixture."""

    def test_trade_count(self, ten_bar_fixture):
        """Engine must produce exactly 3 trades."""
        bars, orders, expected = ten_bar_fixture
        trades = _run(bars, orders)
        assert len(trades) == 3

    def test_target_hit(self, ten_bar_fixture):
        """Trade 1: market buy bar 0, target 4514.00 hit on bar 2."""
        bars, orders, expected = ten_bar_fixture
        trade = _run(bars, orders)[0]
        exp = expected[0]

        assert trade["entry_bar"]   == exp["entry_bar"]
        assert trade["exit_bar"]    == exp["exit_bar"]
        assert trade["entry_price"] == pytest.approx(exp["entry_price"])
        assert trade["exit_price"]  == pytest.approx(exp["exit_price"])
        assert trade["exit_reason"] == exp["exit_reason"]
        assert trade["pnl"]         == exp["pnl"]

    def test_stop_hit_same_bar(self, ten_bar_fixture):
        """Trade 2: market buy bar 4, stop and target both in range bar 5, stop wins."""
        bars, orders, expected = ten_bar_fixture
        trade = _run(bars, orders)[1]
        exp = expected[1]

        assert trade["entry_bar"]   == exp["entry_bar"]
        assert trade["exit_bar"]    == exp["exit_bar"]
        assert trade["entry_price"] == pytest.approx(exp["entry_price"])
        assert trade["exit_price"]  == pytest.approx(exp["exit_price"])
        assert trade["exit_reason"] == exp["exit_reason"]
        assert trade["pnl"]         == exp["pnl"]

    def test_session_flatten(self, ten_bar_fixture):
        """Trade 3: market buy bar 7, bar 8 is the last of its session, flatten at its close."""
        bars, orders, expected = ten_bar_fixture
        trade = _run(bars, orders)[2]
        exp = expected[2]

        assert trade["entry_bar"]   == exp["entry_bar"]
        assert trade["exit_bar"]    == exp["exit_bar"]
        assert trade["entry_price"] == pytest.approx(exp["entry_price"])
        assert trade["exit_price"]  == pytest.approx(exp["exit_price"])
        assert trade["exit_reason"] == exp["exit_reason"]
        assert trade["pnl"]         == exp["pnl"]

    def test_total_pnl(self, ten_bar_fixture):
        """Sum of all three trades must equal +$47.53."""
        bars, orders, expected = ten_bar_fixture
        trades = _run(bars, orders)
        total = sum(t["pnl"] for t in trades)
        assert round(total, 2) == 47.53


def _run_one(rows, side, stop, target, session=None, instrument=None):
    """Run one market order signalled on bar 0. rows = (open, high, low, close)."""
    o, h, l, c = (np.array(col, dtype=np.float64) for col in zip(*rows))
    n = len(rows)
    bars = {
        "open": o, "high": h, "low": l, "close": c,
        "session_date": np.array(session or [20230901] * n, dtype=np.int32),
        "instrument_id": np.array(instrument or [1] * n, dtype=np.int64),
    }
    orders = {
        "signal_bar": np.array([0], dtype=np.int64),
        "side": np.array([side], dtype=np.int32),
        "entry_type": np.array([0], dtype=np.int32),
        "entry_price": np.array([0.0]),
        "stop": np.array([stop], dtype=np.float64),
        "target": np.array([target], dtype=np.float64),
        "contracts": np.array([1], dtype=np.int32),
    }
    trades = _run(bars, orders)
    assert len(trades) == 1
    t = trades[0]
    return t["exit_reason"], t["exit_bar"], t["exit_price"], t["pnl"]


def test_plain_stop():
    """Stop hit on a later bar, target never in range."""
    rows = [(100, 101, 99, 100), (100, 101, 99, 100), (100, 101, 94, 96)]
    # (95 - 100.25) * $5 - $1.24
    assert _run_one(rows, 1, 95, 110) == ("stop", 2, 95.0, -27.49)


# The final bar gaps to 120, so any exit priced off it is obviously wrong.
BOUNDARIES = [
    pytest.param("session", {"session": [20230901, 20230901, 20230902]}, id="session"),
    pytest.param("roll", {"instrument": [1, 1, 2]}, id="roll"),
]
GAP_BAR = (120, 121, 119, 120)


@pytest.mark.parametrize("reason, boundary", BOUNDARIES)
class TestLastBarBeforeBoundary:
    """Bar 1 is both the entry bar and the last bar of its session or contract."""

    def test_long_stop_beats_flatten(self, reason, boundary):
        rows = [(100, 101, 99, 100), (100, 101, 90, 92), GAP_BAR]
        # (95 - 100.25) * $5 - $1.24
        assert _run_one(rows, 1, 95, 110, **boundary) == ("stop", 1, 95.0, -27.49)

    def test_short_stop_beats_flatten(self, reason, boundary):
        rows = [(100, 101, 99, 100), (100, 106, 99, 104), GAP_BAR]
        # short entry 99.75: (99.75 - 105) * $5 - $1.24
        assert _run_one(rows, -1, 105, 90, **boundary) == ("stop", 1, 105.0, -27.49)

    def test_target_beats_flatten(self, reason, boundary):
        rows = [(100, 101, 99, 100), (100, 111, 99, 108), GAP_BAR]
        # (110 - 100.25) * $5 - $1.24
        assert _run_one(rows, 1, 95, 110, **boundary) == ("target", 1, 110.0, 47.51)

    def test_flatten_at_last_close(self, reason, boundary):
        rows = [(100, 101, 99, 100), (100, 102, 99, 101), GAP_BAR]
        # (101 - 100.25) * $5 - $1.24
        assert _run_one(rows, 1, 95, 110, **boundary) == (reason, 1, 101.0, 2.51)

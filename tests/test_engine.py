"""Core engine tests against the hand-calculated 10-bar fixture."""

import numpy as np
import pytest
from backtest_engine import ExitReason, run_engine

TICK_SIZE = 0.25
POINT_VALUE = 5.0   # MES: $5/point
COMMISSION = 0.62   # per side


def _run(bars, orders, **params):
    """Call the C++ engine and return each trade as a dict, for easy comparison."""
    trades = run_engine(
        bars["open"], bars["high"], bars["low"], bars["close"],
        bars["session_date"], bars["instrument_id"],
        orders["signal_bar"],
        orders["side"],
        orders["entry_type"],
        orders["entry_price"],
        orders["stop"],
        orders["target"],
        orders["contracts"],
        TICK_SIZE, POINT_VALUE, COMMISSION, **params,
    )
    rows = [dict(zip(trades.dtype.names, row)) for row in trades.tolist()]
    for row in rows:
        row["exit_reason"] = ExitReason(row["exit_reason"]).name.lower()
    return rows


class TestFillRules:
    """Each test maps to one exit path in the fixture."""

    def test_trade_count(self, ten_bar_fixture):
        """Engine must produce exactly 4 trades."""
        bars, orders, expected = ten_bar_fixture
        trades = _run(bars, orders)
        assert len(trades) == 4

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
        """Trade 3: market buy bar 7, bar 8 is the last of its session, flatten at its close less 1 tick."""
        bars, orders, expected = ten_bar_fixture
        trade = _run(bars, orders)[2]
        exp = expected[2]

        assert trade["entry_bar"]   == exp["entry_bar"]
        assert trade["exit_bar"]    == exp["exit_bar"]
        assert trade["entry_price"] == pytest.approx(exp["entry_price"])
        assert trade["exit_price"]  == pytest.approx(exp["exit_price"])
        assert trade["exit_reason"] == exp["exit_reason"]
        assert trade["pnl"]         == exp["pnl"]

    def test_stop_hit_short(self, ten_bar_fixture):
        """Trade 4: market sell bar 0, only the stop is in range on bar 1."""
        bars, orders, expected = ten_bar_fixture
        assert _run(bars, orders)[3] == expected[3]

    def test_total_pnl(self, ten_bar_fixture):
        """Sum of all four trades must equal +$16.29."""
        bars, orders, expected = ten_bar_fixture
        trades = _run(bars, orders)
        total = sum(t["pnl"] for t in trades)
        assert round(total, 2) == 16.29


def _simulate(rows, side, stop, target, limit=None, session=None, instrument=None,
              **params):
    """Run one order signalled on bar 0. rows = (open, high, low, close).

    Market order unless limit is given. Returns a list of
    (exit_reason, exit_bar, exit_price, pnl).
    """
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
        "entry_type": np.array([0 if limit is None else 1], dtype=np.int32),
        "entry_price": np.array([limit or 0.0], dtype=np.float64),
        "stop": np.array([stop], dtype=np.float64),
        "target": np.array([target], dtype=np.float64),
        "contracts": np.array([1], dtype=np.int32),
    }
    return [
        (t["exit_reason"], t["exit_bar"], t["exit_price"], t["pnl"])
        for t in _run(bars, orders, **params)
    ]


def _run_one(*args, **kwargs):
    """Like _simulate, but requires exactly one trade and returns it."""
    trades = _simulate(*args, **kwargs)
    assert len(trades) == 1
    return trades[0]


def test_plain_stop():
    """Stop hit on a later bar, target never in range."""
    rows = [(100, 101, 99, 100), (100, 101, 99, 100), (100, 101, 94, 96)]
    # (94.75 - 100.25) * $5 - $1.24
    assert _run_one(rows, 1, 95, 110) == ("stop", 2, 94.75, -28.74)


@pytest.mark.parametrize("ticks, fill, pnl", [(0, 95.0, -27.49), (3, 94.25, -31.24)])
def test_exit_slippage_ticks_is_configurable(ticks, fill, pnl):
    rows = [(100, 101, 99, 100), (100, 101, 94, 96)]
    got = _run_one(rows, 1, 95, 110, exit_slippage_ticks=ticks)
    assert got == ("stop", 1, fill, pnl)


@pytest.mark.parametrize("noise", [-1e-9, 1e-9])
def test_float_noise_in_a_target_does_not_block_the_fill(noise):
    """Validation accepts these prices, so the fill checks must too."""
    rows = [(100, 101, 99, 100), (100, 110.25, 99, 105)]
    assert _run_one(rows, 1, 95, 110 + noise)[0] == "target"


@pytest.mark.parametrize("side, stop, target, fill", [
    pytest.param(1, 95, 110, 100.75, id="long"),
    pytest.param(-1, 105, 90, 101.25, id="short"),
])
def test_end_of_data_flatten_pays_slippage(side, stop, target, fill):
    rows = [(100, 101, 99, 100), (100, 102, 99, 101)]
    reason, bar, price, _ = _run_one(rows, side, stop, target)
    assert (reason, bar, price) == ("end_of_data", 1, fill)


@pytest.mark.parametrize("side, stop, target, touch, through", [
    pytest.param(1, 95, 110, (100, 110, 99, 105), (105, 110.25, 104, 108), id="long"),
    pytest.param(-1, 105, 90, (100, 101, 90, 95), (95, 96, 89.75, 92), id="short"),
])
def test_target_needs_one_tick_through(side, stop, target, touch, through):
    """Rule 11: bar 1 exactly touches the target, bar 2 trades one tick through."""
    rows = [(100, 101, 99, 100), touch, through]
    # 9.75 points * $5 - $1.24, filled at the target with no slippage
    assert _run_one(rows, side, stop, target) == ("target", 2, float(target), 47.51)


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
        # (94.75 - 100.25) * $5 - $1.24
        assert _run_one(rows, 1, 95, 110, **boundary) == ("stop", 1, 94.75, -28.74)

    def test_short_stop_beats_flatten(self, reason, boundary):
        rows = [(100, 101, 99, 100), (100, 106, 99, 104), GAP_BAR]
        # short entry 99.75: (99.75 - 105.25) * $5 - $1.24
        assert _run_one(rows, -1, 105, 90, **boundary) == ("stop", 1, 105.25, -28.74)

    def test_target_beats_flatten(self, reason, boundary):
        rows = [(100, 101, 99, 100), (100, 111, 99, 108), GAP_BAR]
        # (110 - 100.25) * $5 - $1.24
        assert _run_one(rows, 1, 95, 110, **boundary) == ("target", 1, 110.0, 47.51)

    def test_flatten_at_last_close(self, reason, boundary):
        rows = [(100, 101, 99, 100), (100, 102, 99, 101), GAP_BAR]
        # (100.75 - 100.25) * $5 - $1.24
        assert _run_one(rows, 1, 95, 110, **boundary) == (reason, 1, 100.75, 1.26)


@pytest.mark.parametrize("side, stop, target, gap_bar, fill", [
    pytest.param(1, 95, 110, (90, 91, 89, 90), 89.75, id="long"),
    pytest.param(-1, 105, 90, (110, 111, 109, 110), 110.25, id="short"),
])
def test_gap_through_stop_fills_from_the_open(side, stop, target, gap_bar, fill):
    """Rule 2: 10.5 points lost, not the 5.5 a fill from the stop price would give."""
    rows = [(100, 101, 99, 100), (100, 101, 99, 100), gap_bar]
    assert _run_one(rows, side, stop, target) == ("stop", 2, fill, -53.74)


@pytest.mark.parametrize("boundary", [
    pytest.param({"session": [20230901, 20230902, 20230902]}, id="session"),
    pytest.param({"instrument": [1, 2, 2]}, id="roll"),
])
def test_market_signal_on_last_bar_is_cancelled(boundary):
    """Rule 8."""
    rows = [(100, 101, 99, 100), (100, 101, 99, 100), (100, 111, 99, 110)]
    assert _simulate(rows, 1, 95, 110, **boundary) == []


# Limit 4500, stop 5 points away, target 10 points away, on both sides.
BUY = {"side": 1, "limit": 4500, "stop": 4495, "target": 4510}
SELL = {"side": -1, "limit": 4500, "stop": 4505, "target": 4490}
BUY_SIGNAL = (4505, 4506, 4504, 4505)
SELL_SIGNAL = (4495, 4496, 4494, 4495)


class TestLimitEntry:
    @pytest.mark.parametrize("order, rows", [
        pytest.param(BUY, [BUY_SIGNAL, (4505, 4506, 4500, 4501)], id="buy"),
        pytest.param(SELL, [SELL_SIGNAL, (4495, 4500, 4494, 4499)], id="sell"),
    ])
    def test_touch_does_not_fill(self, order, rows):
        """Rule 6."""
        assert _simulate(rows, **order) == []

    @pytest.mark.parametrize("order, rows, expected", [
        pytest.param(BUY, [BUY_SIGNAL, (4505, 4506, 4499.75, 4501), (4501, 4511, 4500.5, 4509)],
                     ("target", 2, 4510.0, 48.76), id="buy"),
        pytest.param(SELL, [SELL_SIGNAL, (4495, 4500.25, 4494, 4499), (4499, 4499.5, 4489, 4491)],
                     ("target", 2, 4490.0, 48.76), id="sell"),
    ])
    def test_one_tick_through_fills_at_limit(self, order, rows, expected):
        """Rule 6: 10 points * $5 - $1.24, no slippage."""
        assert _run_one(rows, **order) == expected

    @pytest.mark.parametrize("order, rows, expected", [
        pytest.param(BUY, [BUY_SIGNAL, (4498, 4511, 4497, 4508)],
                     ("target", 1, 4510.0, 57.51), id="buy"),
        pytest.param(BUY, [BUY_SIGNAL, (4499.75, 4511, 4499, 4508)],
                     ("target", 1, 4510.0, 48.76), id="buy-capped"),
        pytest.param(SELL, [SELL_SIGNAL, (4502, 4503, 4489, 4492)],
                     ("target", 1, 4490.0, 57.51), id="sell"),
        pytest.param(SELL, [SELL_SIGNAL, (4500.25, 4501, 4489, 4492)],
                     ("target", 1, 4490.0, 48.76), id="sell-capped"),
    ])
    def test_open_past_limit_fills_like_a_capped_market_order(self, order, rows, expected):
        """Rule 7: open + 1 tick, never past the limit. The target counts on the fill bar."""
        assert _run_one(rows, **order) == expected

    @pytest.mark.parametrize("order, rows, expected", [
        pytest.param(BUY, [BUY_SIGNAL, (4505, 4511, 4499, 4502), (4502, 4503, 4494, 4495)],
                     ("stop", 2, 4494.75, -27.49), id="buy"),
        pytest.param(SELL, [SELL_SIGNAL, (4495, 4501, 4489, 4498), (4498, 4506, 4497, 4505)],
                     ("stop", 2, 4505.25, -27.49), id="sell"),
    ])
    def test_mid_bar_fill_ignores_target_on_that_bar(self, order, rows, expected):
        """Rule 10: target in range on bar 1 may predate the fill."""
        assert _run_one(rows, **order) == expected

    @pytest.mark.parametrize("order, rows, expected", [
        pytest.param(BUY, [BUY_SIGNAL, (4505, 4506, 4494, 4496)],
                     ("stop", 1, 4494.75, -27.49), id="buy"),
        pytest.param(SELL, [SELL_SIGNAL, (4495, 4506, 4494, 4504)],
                     ("stop", 1, 4505.25, -27.49), id="sell"),
    ])
    def test_mid_bar_fill_can_stop_on_that_bar(self, order, rows, expected):
        """Rule 10."""
        assert _run_one(rows, **order) == expected

    @pytest.mark.parametrize("boundary", [
        pytest.param({"session": [20230901, 20230901, 20230902]}, id="session"),
        pytest.param({"instrument": [1, 1, 2]}, id="roll"),
    ])
    def test_unfilled_limit_is_cancelled_at_boundary(self, boundary):
        """Rule 9: bar 2 would fill, but the order is already dead."""
        rows = [BUY_SIGNAL, (4505, 4506, 4504, 4505), (4498, 4499, 4497, 4498)]
        assert _simulate(rows, **BUY, **boundary) == []

    def test_mid_bar_fill_on_last_bar_flattens_at_close(self):
        """Rules 4 and 10 together: target ignored, exit at the close."""
        rows = [BUY_SIGNAL, (4505, 4511, 4499, 4502), (4550, 4551, 4549, 4550)]
        got = _run_one(rows, **BUY, session=[20230901, 20230901, 20230902])
        assert got == ("session", 1, 4501.75, 7.51)

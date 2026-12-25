"""Input validation and zero-copy tests for the Python/C++ boundary."""

import threading
import time

import numpy as np
import pytest
from backtest_engine import _core

BAR_NAMES = ["open", "high", "low", "close", "session_date", "instrument_id"]
ORDER_NAMES = ["signal_bar", "side", "entry_type", "entry_price", "stop", "target", "contracts"]


@pytest.fixture()
def inputs(ten_bar_fixture):
    bars, orders, _ = ten_bar_fixture
    data = {name: bars[name] for name in BAR_NAMES}
    data.update({name: orders[name].copy() for name in ORDER_NAMES})
    return data


def _run(data):
    return _core.run_engine(*(data[n] for n in BAR_NAMES + ORDER_NAMES), 0.25, 5.0, 0.62)


def test_bars_are_zero_copy(inputs):
    """C++ must see the same memory address NumPy reports."""
    seen = _core._bar_addresses(*(inputs[n] for n in BAR_NAMES))
    assert seen == {n: inputs[n].__array_interface__["data"][0] for n in BAR_NAMES}


@pytest.mark.parametrize("name", BAR_NAMES + ORDER_NAMES)
def test_wrong_dtype_raises(inputs, name):
    wrong = np.float32 if inputs[name].dtype == np.float64 else np.int16
    inputs[name] = np.zeros(len(inputs[name]), dtype=wrong)
    with pytest.raises(TypeError, match=f"{name} must have dtype"):
        _run(inputs)


@pytest.mark.parametrize("name", BAR_NAMES)
def test_non_contiguous_bars_raise(inputs, name):
    inputs[name] = np.repeat(inputs[name], 2)[::2]
    with pytest.raises(ValueError, match=f"{name} must be C-contiguous"):
        _run(inputs)


@pytest.mark.parametrize("name", BAR_NAMES[1:] + ORDER_NAMES[1:])
def test_length_mismatch_raises(inputs, name):
    inputs[name] = inputs[name][:-1]
    with pytest.raises(ValueError, match=f"{name} must have the same length as"):
        _run(inputs)


def test_two_dimensional_array_raises(inputs):
    inputs["open"] = inputs["open"].reshape(2, 5)
    with pytest.raises(ValueError, match="open must be 1-dimensional"):
        _run(inputs)


def test_list_instead_of_array_raises(inputs):
    inputs["open"] = inputs["open"].tolist()
    with pytest.raises(TypeError):
        _run(inputs)


@pytest.mark.parametrize("name, bad", [
    ("signal_bar", -5),
    ("signal_bar", 10),   # 10 bars, so the last valid index is 9
    ("side", 0),
    ("entry_type", 2),
    ("contracts", 0),
])
def test_bad_order_value_raises(inputs, name, bad):
    inputs[name][1] = bad
    with pytest.raises(ValueError, match=rf"{name}\[1\]"):
        _run(inputs)


@pytest.mark.parametrize("name", ["entry_price", "stop", "target"])
@pytest.mark.parametrize("bad", [4497.3814, 4500.125, float("nan"), float("inf")])
def test_off_grid_price_raises(inputs, name, bad):
    inputs["entry_type"][1] = 1
    inputs["entry_price"][1] = 4505.0
    inputs[name][1] = bad
    with pytest.raises(ValueError, match=rf"{name}\[1\].*multiple of tick_size"):
        _run(inputs)


def test_tiny_float_error_in_a_price_is_accepted(inputs):
    inputs["stop"][1] += 1e-9
    assert len(_run(inputs)) == 4


def test_market_order_ignores_entry_price(inputs):
    inputs["entry_price"][1] = 4497.3814
    assert len(_run(inputs)) == 4


@pytest.mark.parametrize("params, message", [
    pytest.param((0.0, 5.0, 0.62), "tick_size", id="tick_size"),
    pytest.param((0.25, 5.0, 0.62, -1), "exit_slippage_ticks", id="exit_slippage_ticks"),
])
def test_bad_param_raises(inputs, params, message):
    with pytest.raises(ValueError, match=message):
        _core.run_engine(*(inputs[n] for n in BAR_NAMES + ORDER_NAMES), *params)


def test_signal_on_final_bar_is_valid_but_never_fills(inputs):
    inputs["signal_bar"][2] = 9
    assert len(_run(inputs)) == 3


def test_order_index_matches_trades_to_orders(inputs):
    """Orders 0 and 2 never fill, so row position alone would mislabel 1 and 3."""
    inputs["entry_type"][0] = 1
    inputs["entry_price"][0] = 4400.0   # limit far below the market
    inputs["signal_bar"][2] = 9         # signal on the last bar
    trades = _run(inputs)
    assert trades["order_index"].tolist() == [1, 3]
    assert trades["entry_bar"].tolist() == [5, 1]


def test_empty_orders_returns_no_trades(inputs):
    for name in ORDER_NAMES:
        inputs[name] = inputs[name][:0]
    assert len(_run(inputs)) == 0


def test_trades_are_a_structured_array(inputs):
    trades = _run(inputs)
    assert isinstance(trades, np.ndarray)
    assert {n: trades.dtype[n] for n in trades.dtype.names} == {
        "order_index": np.int64,
        "entry_bar": np.int64, "exit_bar": np.int64,
        "entry_price": np.float64, "exit_price": np.float64,
        "exit_reason": np.int32, "pnl": np.float64,
    }
    assert trades["pnl"].tolist() == [52.51, -13.74, 6.26, -28.74]


def test_gil_is_released_during_run():
    """Another Python thread must keep running while the engine loop runs.

    With the GIL held, the main thread freezes for the whole call, so its
    longest pause is about as long as the call itself.
    """
    n_bars, n_orders = 200_000, 1_000
    flat = np.full(n_bars, 100.0)
    bars = [flat, flat, flat, flat,
            np.ones(n_bars, dtype=np.int32), np.ones(n_bars, dtype=np.int64)]
    # Stop and target are never reached, so every order scans every bar.
    orders = [np.zeros(n_orders, dtype=np.int64), np.ones(n_orders, dtype=np.int32),
              np.zeros(n_orders, dtype=np.int32), np.zeros(n_orders),
              np.full(n_orders, 50.0), np.full(n_orders, 150.0),
              np.ones(n_orders, dtype=np.int32)]
    call_time = []

    def work():
        start = time.perf_counter()
        _core.run_engine(*bars, *orders, 0.25, 5.0, 0.62)
        call_time.append(time.perf_counter() - start)

    worker = threading.Thread(target=work)
    longest_pause, last = 0.0, time.perf_counter()
    worker.start()
    while worker.is_alive():
        now = time.perf_counter()
        longest_pause, last = max(longest_pause, now - last), now
    longest_pause = max(longest_pause, time.perf_counter() - last)
    worker.join()

    assert call_time[0] > 0.05, "workload too short to measure"
    assert longest_pause < call_time[0] / 2

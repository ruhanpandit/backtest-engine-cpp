"""Input validation and zero-copy tests for the Python/C++ boundary."""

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


def test_signal_on_final_bar_is_valid_but_never_fills(inputs):
    inputs["signal_bar"][2] = 9
    assert len(_run(inputs)) == 3


def test_empty_orders_returns_no_trades(inputs):
    for name in ORDER_NAMES:
        inputs[name] = inputs[name][:0]
    assert _run(inputs) == []

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine.hpp"

namespace py = pybind11;

std::string hello() { return "backtest-engine-cpp is alive"; }

// ---- Input validation -----------------------------------------------------
//
// Arguments are plain py::array, not py::array_t<T>: array_t converts a
// mismatched array by default, which is a silent copy. py::array takes the
// caller's array as it is, so we can check it and raise instead.

template <typename T>
void check_column(const py::array& a, const std::string& name) {
    if (!py::isinstance<py::array_t<T>>(a)) {
        throw py::type_error(
            name + " must have dtype "
            + py::str(py::dtype::of<T>()).cast<std::string>()
            + ", got " + py::str(a.dtype()).cast<std::string>());
    }
    if (a.ndim() != 1) {
        throw std::invalid_argument(name + " must be 1-dimensional");
    }
}

void check_length(const py::array& a, const std::string& name,
                  py::ssize_t expected, const std::string& reference) {
    if (a.shape(0) != expected) {
        throw std::invalid_argument(
            name + " must have the same length as " + reference + " ("
            + std::to_string(expected) + "), got "
            + std::to_string(a.shape(0)));
    }
}

// Pointer into the caller's own memory. The engine walks it as a plain C
// array, so the values must be side by side and aligned.
template <typename T>
const T* bar_pointer(const py::array& a, const std::string& name,
                     py::ssize_t num_bars) {
    check_column<T>(a, name);
    check_length(a, name, num_bars, "open");
    constexpr int aligned = py::detail::npy_api::NPY_ARRAY_ALIGNED_;
    if (!(a.flags() & py::array::c_style) || !(a.flags() & aligned)) {
        throw std::invalid_argument(
            name + " must be C-contiguous and aligned; "
                   "use np.ascontiguousarray() to make a copy");
    }
    return static_cast<const T*>(a.data());
}

struct Bars {
    const double*  open;
    const double*  high;
    const double*  low;
    const double*  close;
    const int32_t* session_date;
    const int64_t* instrument_id;
    int64_t        num_bars;
};

Bars view_bars(const py::array& open, const py::array& high,
               const py::array& low, const py::array& close,
               const py::array& session_date, const py::array& instrument_id) {
    check_column<double>(open, "open");
    const auto n = open.shape(0);
    return {
        bar_pointer<double>(open, "open", n),
        bar_pointer<double>(high, "high", n),
        bar_pointer<double>(low, "low", n),
        bar_pointer<double>(close, "close", n),
        bar_pointer<int32_t>(session_date, "session_date", n),
        bar_pointer<int64_t>(instrument_id, "instrument_id", n),
        n,
    };
}

// Orders are few and get packed into Order structs, so they are read one
// value at a time. That allows columns of a structured array, which are
// strided and may be unaligned (hence memcpy).
template <typename T>
T read(const py::array& a, py::ssize_t i) {
    T value;
    std::memcpy(&value, a.data(i), sizeof(T));
    return value;
}

[[noreturn]] void bad_order(const std::string& name, py::ssize_t i,
                            int64_t value, const std::string& rule) {
    throw std::invalid_argument(name + "[" + std::to_string(i) + "] = "
                                + std::to_string(value) + ", " + rule);
}

void check_on_tick(const std::string& name, py::ssize_t i,
                   double price, double tick_size) {
    if (!engine::on_tick(price, tick_size)) {
        throw std::invalid_argument(
            name + "[" + std::to_string(i) + "] = "
            + py::repr(py::float_(price)).cast<std::string>()
            + ", must be a multiple of tick_size ("
            + py::repr(py::float_(tick_size)).cast<std::string>() + ")");
    }
}

std::vector<engine::Order> read_orders(
    const py::array& signal_bar, const py::array& side,
    const py::array& entry_type, const py::array& entry_price,
    const py::array& stop, const py::array& target,
    const py::array& contracts, int64_t num_bars, double tick_size) {
    check_column<int64_t>(signal_bar, "signal_bar");
    check_column<int32_t>(side, "side");
    check_column<int32_t>(entry_type, "entry_type");
    check_column<double>(entry_price, "entry_price");
    check_column<double>(stop, "stop");
    check_column<double>(target, "target");
    check_column<int32_t>(contracts, "contracts");

    const auto n = signal_bar.shape(0);
    check_length(side, "side", n, "signal_bar");
    check_length(entry_type, "entry_type", n, "signal_bar");
    check_length(entry_price, "entry_price", n, "signal_bar");
    check_length(stop, "stop", n, "signal_bar");
    check_length(target, "target", n, "signal_bar");
    check_length(contracts, "contracts", n, "signal_bar");

    std::vector<engine::Order> orders;
    orders.reserve(static_cast<size_t>(n));
    for (py::ssize_t i = 0; i < n; ++i) {
        const auto sb = read<int64_t>(signal_bar, i);
        const auto sd = read<int32_t>(side, i);
        const auto et = read<int32_t>(entry_type, i);
        const auto ct = read<int32_t>(contracts, i);

        if (sb < 0 || sb >= num_bars) {
            bad_order("signal_bar", i, sb, "must be a valid bar index (0 to "
                      + std::to_string(num_bars - 1) + ")");
        }
        if (sd != 1 && sd != -1) {
            bad_order("side", i, sd, "must be 1 (buy) or -1 (sell)");
        }
        if (et != 0 && et != 1) {
            bad_order("entry_type", i, et, "must be 0 (market) or 1 (limit)");
        }
        if (ct <= 0) {
            bad_order("contracts", i, ct, "must be positive");
        }
        const auto ep = read<double>(entry_price, i);
        const auto sp = read<double>(stop, i);
        const auto tp = read<double>(target, i);
        if (et == 1) {   // market orders ignore entry_price
            check_on_tick("entry_price", i, ep, tick_size);
        }
        check_on_tick("stop", i, sp, tick_size);
        check_on_tick("target", i, tp, tick_size);

        orders.push_back({
            sb,
            static_cast<engine::Side>(sd),
            static_cast<engine::EntryType>(et),
            ep,
            sp,
            tp,
            ct,
        });
    }
    return orders;
}

// ---- Bindings -------------------------------------------------------------

py::array_t<engine::Trade> run_engine_py(
    const py::array& open,
    const py::array& high,
    const py::array& low,
    const py::array& close,
    const py::array& session_date,
    const py::array& instrument_id,
    // order fields
    const py::array& signal_bar,
    const py::array& side,
    const py::array& entry_type,
    const py::array& entry_price,
    const py::array& stop,
    const py::array& target,
    const py::array& contracts,
    // params
    double tick_size,
    double point_value,
    double commission_per_side,
    int32_t exit_slippage_ticks)
{
    if (!std::isfinite(tick_size) || tick_size <= 0.0) {
        throw std::invalid_argument("tick_size must be positive");
    }
    if (exit_slippage_ticks < 0) {
        throw std::invalid_argument("exit_slippage_ticks must not be negative");
    }
    const Bars bars = view_bars(open, high, low, close,
                                session_date, instrument_id);
    const auto orders = read_orders(signal_bar, side, entry_type, entry_price,
                                    stop, target, contracts, bars.num_bars,
                                    tick_size);

    engine::EngineParams params{tick_size, point_value, commission_per_side,
                                exit_slippage_ticks};

    // The loop touches only raw pointers and C++ structs, so other Python
    // threads can run meanwhile. The arguments keep the arrays alive, but
    // callers must not modify them until this returns.
    std::vector<engine::Trade> trades;
    {
        py::gil_scoped_release release;
        trades = engine::run(
            bars.open, bars.high, bars.low, bars.close,
            bars.session_date, bars.instrument_id,
            bars.num_bars,
            orders.data(), static_cast<int64_t>(orders.size()),
            params);
    }   // GIL is held again here, before creating the NumPy result

    // One block copy into a NumPy structured array, one row per trade.
    return py::array_t<engine::Trade>(
        static_cast<py::ssize_t>(trades.size()), trades.data());
}

// Addresses the engine reads from, via the same path run_engine uses.
// Lets a test prove that no copy was made.
py::dict bar_addresses(
    const py::array& open, const py::array& high,
    const py::array& low, const py::array& close,
    const py::array& session_date, const py::array& instrument_id) {
    const Bars b = view_bars(open, high, low, close,
                             session_date, instrument_id);
    const auto address = [](const void* p) {
        return reinterpret_cast<std::uintptr_t>(p);
    };
    py::dict d;
    d["open"]          = address(b.open);
    d["high"]          = address(b.high);
    d["low"]           = address(b.low);
    d["close"]         = address(b.close);
    d["session_date"]  = address(b.session_date);
    d["instrument_id"] = address(b.instrument_id);
    return d;
}

PYBIND11_MODULE(_core, m) {
    PYBIND11_NUMPY_DTYPE(engine::Trade, order_index, entry_bar, exit_bar,
                         entry_price, exit_price, exit_reason, pnl);

    // Names for the integer exit_reason codes, defined once, in engine.hpp.
    py::dict reasons;
    reasons["TARGET"]      = static_cast<int32_t>(engine::ExitReason::Target);
    reasons["STOP"]        = static_cast<int32_t>(engine::ExitReason::Stop);
    reasons["SESSION"]     = static_cast<int32_t>(engine::ExitReason::Session);
    reasons["ROLL"]        = static_cast<int32_t>(engine::ExitReason::Roll);
    reasons["END_OF_DATA"] = static_cast<int32_t>(engine::ExitReason::EndOfData);
    m.attr("EXIT_REASONS") = reasons;

    m.doc() = "C++20 backtest execution engine";
    m.def("hello", &hello, "Smoke test that the C++ extension loads");
    m.def("run_engine", &run_engine_py,
          "Run the backtest engine; returns a structured array of trades",
          py::arg("open"), py::arg("high"), py::arg("low"), py::arg("close"),
          py::arg("session_date"), py::arg("instrument_id"),
          py::arg("signal_bar"), py::arg("side"), py::arg("entry_type"),
          py::arg("entry_price"), py::arg("stop"), py::arg("target"),
          py::arg("contracts"),
          py::arg("tick_size"), py::arg("point_value"),
          py::arg("commission_per_side"), py::arg("exit_slippage_ticks") = 1);
    m.def("_bar_addresses", &bar_addresses, "Bar data addresses seen by C++");
}

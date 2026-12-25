#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>

namespace engine {

// ---- Order / Trade structs ------------------------------------------------

enum class Side : int32_t { Buy = 1, Sell = -1 };
enum class EntryType : int32_t { Market = 0, Limit = 1 };

enum class ExitReason : int32_t {
    Target  = 0,
    Stop    = 1,
    Session = 2,
    Roll    = 3,
    EndOfData = 4,
};

struct Order {
    int64_t signal_bar;
    Side    side;
    EntryType entry_type;
    double  entry_price;   // 0.0 for market orders
    double  stop;
    double  target;
    int32_t contracts;
};

struct Trade {
    int64_t order_index;   // position of the order in the input arrays
    int64_t entry_bar;
    int64_t exit_bar;
    double  entry_price;
    double  exit_price;
    ExitReason exit_reason;
    double  pnl;           // net of commission, rounded to the cent
};

// ---- Engine parameters ----------------------------------------------------

struct EngineParams {
    double tick_size;          // 0.25 for ES/MES/NQ/MNQ
    double point_value;        // MES=5.0, MNQ=2.0
    double commission_per_side;
    int32_t exit_slippage_ticks;   // paid by stop and flatten exits, not targets
};

// ---- Core function --------------------------------------------------------

inline double round_cent(double x) {
    return std::round(x * 100.0) / 100.0;
}

// Prices within this fraction of a tick count as equal. 100.1 + 0.1 is not
// exactly 100.2 in binary, so a bare <= can miss a true one-tick move.
inline constexpr double kTickTolerance = 1e-6;

// True if price is a whole number of ticks. False for NaN and infinity,
// because any comparison with NaN is false.
inline bool on_tick(double price, double tick_size) {
    const double ticks = price / tick_size;
    return std::abs(ticks - std::round(ticks)) <= kTickTolerance;
}

// ---- Limit entry fills ----------------------------------------------------

struct LimitFill {
    int64_t bar;
    double  price;
    bool    at_open;   // true: target can count on the fill bar (rule 10)
};

inline std::optional<LimitFill> find_buy_limit_fill(
    const double* open, const double* low,
    const int32_t* session_date, const int64_t* instrument_id,
    int64_t num_bars, int64_t signal_bar,
    double limit, double tick_size)
{
    const double tolerance = kTickTolerance * tick_size;
    for (int64_t bi = signal_bar + 1; bi < num_bars; ++bi) {
        // Rules 8, 9: session or contract changed, cancel
        if (session_date[bi] != session_date[signal_bar]
            || instrument_id[bi] != instrument_id[signal_bar]) {
            return std::nullopt;
        }
        // Rule 7: opened past the limit, fill like a market order capped
        // at the limit
        if (open[bi] < limit - tolerance) {
            return LimitFill{bi, std::min(open[bi] + tick_size, limit), true};
        }
        // Rule 6: traded at least one tick through, fill at the limit
        if (low[bi] <= limit - tick_size + tolerance) {
            return LimitFill{bi, limit, false};
        }
    }
    return std::nullopt;   // never filled
}

inline std::optional<LimitFill> find_sell_limit_fill(
    const double* open, const double* high,
    const int32_t* session_date, const int64_t* instrument_id,
    int64_t num_bars, int64_t signal_bar,
    double limit, double tick_size)
{
    const double tolerance = kTickTolerance * tick_size;
    for (int64_t bi = signal_bar + 1; bi < num_bars; ++bi) {
        // Rules 8, 9: session or contract changed, cancel
        if (session_date[bi] != session_date[signal_bar]
            || instrument_id[bi] != instrument_id[signal_bar]) {
            return std::nullopt;
        }
        // Rule 7: opened past the limit, fill like a market order capped
        // at the limit
        if (open[bi] > limit + tolerance) {
            return LimitFill{bi, std::max(open[bi] - tick_size, limit), true};
        }
        // Rule 6: traded at least one tick through, fill at the limit
        if (high[bi] >= limit + tick_size - tolerance) {
            return LimitFill{bi, limit, false};
        }
    }
    return std::nullopt;   // never filled
}

inline std::vector<Trade> run(
    // bar arrays (length = num_bars)
    const double* open,
    const double* high,
    const double* low,
    const double* close,
    const int32_t* session_date,
    const int64_t* instrument_id,
    int64_t num_bars,
    // orders (length = num_orders)
    const Order* orders,
    int64_t num_orders,
    // params
    const EngineParams& params)
{
    const double tolerance = kTickTolerance * params.tick_size;
    std::vector<Trade> trades;
    trades.reserve(static_cast<size_t>(num_orders));

    for (int64_t oi = 0; oi < num_orders; ++oi) {
        const auto& ord = orders[oi];
        int64_t entry_bar = ord.signal_bar + 1;

        if (entry_bar >= num_bars) continue;

        // -- Compute entry price ----------------------------------------
        double entry_price = 0.0;
        bool at_open = true;   // false only for a mid-bar limit fill
        int side_sign = static_cast<int>(ord.side);  // +1 buy, -1 sell

        if (ord.entry_type == EntryType::Market) {
            // Rule 8: signal on the last bar of a session or contract
            if (session_date[entry_bar] != session_date[ord.signal_bar]
                || instrument_id[entry_bar] != instrument_id[ord.signal_bar]) {
                continue;
            }
            // Rule 1: open + 1 tick slippage in trade direction
            entry_price = open[entry_bar]
                        + side_sign * params.tick_size;
        } else {
            const auto fill = (ord.side == Side::Buy)
                ? find_buy_limit_fill(open, low, session_date, instrument_id,
                                      num_bars, ord.signal_bar,
                                      ord.entry_price, params.tick_size)
                : find_sell_limit_fill(open, high, session_date, instrument_id,
                                       num_bars, ord.signal_bar,
                                       ord.entry_price, params.tick_size);
            if (!fill) continue;
            entry_bar   = fill->bar;
            entry_price = fill->price;
            at_open     = fill->at_open;
        }

        // Every exit goes through here, so P&L is computed in one place.
        // Stops and flattens are market orders, so they pay slippage. A
        // target is a limit order and fills at its own price.
        const auto record_trade = [&](int64_t exit_bar, double exit_price,
                                      ExitReason reason) {
            if (reason != ExitReason::Target) {
                exit_price -= side_sign * params.exit_slippage_ticks
                            * params.tick_size;
            }
            const double raw_pnl = (exit_price - entry_price)
                                 * side_sign * params.point_value
                                 * ord.contracts;
            trades.push_back({
                oi, entry_bar, exit_bar, entry_price, exit_price, reason,
                round_cent(raw_pnl - 2.0 * params.commission_per_side
                           * ord.contracts),
            });
        };

        // A stop triggers on a touch. Rule 11: a target is a resting limit
        // order, so like rule 6 it needs a trade-through of one tick.
        // Computed once here because the scan below is the hot loop.
        const double stop_trigger = ord.stop + side_sign * tolerance;
        const double target_trigger =
            ord.target + side_sign * (params.tick_size - tolerance);

        // -- Scan for exit ----------------------------------------------
        bool filled = false;

        for (int64_t bi = entry_bar; bi < num_bars; ++bi) {

            // Stop and target check
            bool stop_in_range = false;
            bool target_in_range = false;

            if (ord.side == Side::Buy) {
                stop_in_range   = low[bi]  <= stop_trigger;
                target_in_range = high[bi] >= target_trigger;
            } else {
                stop_in_range   = high[bi] >= stop_trigger;
                target_in_range = low[bi]  <= target_trigger;
            }

            // Rule 10: after a mid-bar fill, the target may have traded
            // before we were in, so it cannot count on the fill bar
            if (bi == entry_bar && !at_open) {
                target_in_range = false;
            }

            // Rule #3: both in range on same bar -> stop wins
            if (stop_in_range && target_in_range) {
                target_in_range = false;
            }

            if (stop_in_range) {
                // Gap-through: bar opens past the stop
                double exit_price;
                if (ord.side == Side::Buy) {
                    exit_price = (open[bi] < ord.stop)
                               ? open[bi] : ord.stop;
                } else {
                    exit_price = (open[bi] > ord.stop)
                               ? open[bi] : ord.stop;
                }

                record_trade(bi, exit_price, ExitReason::Stop);
                filled = true;
                break;
            }

            if (target_in_range) {
                record_trade(bi, ord.target, ExitReason::Target);
                filled = true;
                break;
            }

            // Flatten checks run after stop/target: those orders were live
            // during this bar, the flatten only happens at its close.
            // Filling at close[bi], not open[bi + 1], keeps the overnight
            // gap and the contract price gap out of P&L.

            // Session flatten: this is the last bar of its session_date
            if (bi + 1 < num_bars
                && session_date[bi + 1] != session_date[bi]) {
                record_trade(bi, close[bi], ExitReason::Session);
                filled = true;
                break;
            }

            // Roll flatten: this is the last bar of its instrument_id
            if (bi + 1 < num_bars
                && instrument_id[bi + 1] != instrument_id[bi]) {
                record_trade(bi, close[bi], ExitReason::Roll);
                filled = true;
                break;
            }
        }

        // If we scanned all bars with no exit, flatten at last close
        if (!filled) {
            record_trade(num_bars - 1, close[num_bars - 1],
                         ExitReason::EndOfData);
        }
    }

    return trades;
}

}  // namespace engine

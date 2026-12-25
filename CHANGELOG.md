# Changelog

## 0.2.0

Fill rules changed, so results differ from 0.1.0. Each fix lists the probe that found it. Probes use a 0.25 tick, and bars trade around 4500 unless stated.

### Fixed

| # | Fix | Probe | 0.1.0 | 0.2.0 |
|---|---|---|---|---|
| 1 | Trades carry `order_index` (int64, first field), the order's position in the input arrays. | Three orders: an unfilled limit, a market order, a signal on the last bar | One trade, with no way to match it to an order | One trade with `order_index` 1 |
| 2 | Limit entry prices, stops and targets must be multiples of `tick_size`, within a small float tolerance. | Stop at 4497.3814 | Filled at 4497.3814 | `ValueError` naming `stop[0]` |
| 3 | Rule 7: a marketable limit fills like a market order capped at the limit. | Buy limit at 4550, next open 4500 | Filled at 4500.00, while a market buy paid 4500.25 | Both fill at 4500.25 |
| 4 | Rule 11 (new): a target needs a trade-through of 1 tick, for the same queue reason as rule 6. | Bar high exactly equal to a 4510 target | Target filled | No fill; the target needs 4510.25 |
| 5 | Stop and flatten exits pay `exit_slippage_ticks` (new parameter, default 1). Targets do not. | Long stop at 4490; session flatten at a 4500 close | Filled at 4490.00 and 4500.00 | Fill at 4489.75 and 4499.75 |
| 6 | Price comparisons allow for float error. | Adding one tick to prices with a 0.1 tick | `4096.1 + 0.1` came out above 4096.2, so a true one-tick trade-through was missed | Counted as a trade-through |

### Added

- `tests/test_reference.py`: a slow Python model of the README rules, compared trade for trade with the engine on seeded random series.
- `run_engine` accepts keyword arguments.
- `tick_size` must be positive, and `exit_slippage_ticks` must not be negative.

### Changed

- `order_index` is now the first field of the trades array, so code that reads fields by position must be updated.

### Removed

- A duplicate `#include <optional>` in `engine.hpp`.

## 0.1.0

First release.

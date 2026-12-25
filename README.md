# backtest-engine-cpp

A C++20 backtest execution engine with Python bindings. Signals stay in Python; order execution runs in C++.

## Fill rules

OHLC bars do not show the order of prices inside a bar. When a bar is ambiguous, the engine assumes the worse outcome: wrongly trusting a bad strategy costs more than passing on a good one.

An order signalled on bar `i` can first fill on bar `i+1`, so there is no lookahead.

| # | Situation | Rule | Why | Status |
|---|---|---|---|---|
| 1 | Market entry | Fill at the next bar's open plus 1 tick against the trade | A market order crosses the spread, and price can move before it fills. One tick is a simple estimate and may be too low in fast markets. | Done |
| 2 | Bar opens through the stop | Fill at the open, not the stop price | A triggered stop becomes a market order, so it gets the next available price. | Done |
| 3 | Stop and target both inside one bar | Stop wins | The bar cannot show which came first. Assuming the stop avoids inflating the win rate. | Done |
| 4 | Last bar of a session or contract | Check stop, then target, then flatten at that bar's close | Stops and targets are live during the bar; the flatten happens at its close. Using the close keeps overnight and roll gaps out of P&L. | Done |
| 5 | Stop or target on the entry bar (entry at the open) | Allowed | The whole bar happens after an entry at the open. | Done |
| 6 | Price reaches a limit entry | Needs a trade-through of at least 1 tick; fill at the limit price | On a touch, other orders may be ahead in the queue. | Done |
| 7 | Bar opens past the limit at a better price | Fill at the open | A limit means "this price or better". | Done |
| 8 | Signal on the last bar of a session or contract | Cancel the order | Stop and target levels are stale after an overnight gap, and priced off the wrong contract after a roll. | Done |
| 9 | Limit entry not filled | Cancel at the end of the session or contract | Same reason as rule 8. | Done |
| 10 | Limit fills mid-bar | Only the stop can exit on that bar; the target counts from the next bar | Price must pass through the limit to reach the stop, but the target may have traded before the fill. | Done |

Limit entries pay no slippage, because the limit is the worst price the order accepts.

## Contract specs

| Contract | Dollars per point | Tick size | Dollars per tick |
|---|---|---|---|
| MES | $5.00 | 0.25 | $1.25 |
| MNQ | $2.00 | 0.25 | $0.50 |

Commission is a parameter, charged per contract per side. P&L is net of commission and rounded to the cent once per trade.

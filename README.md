[![make.fun](https://make.fun/badge/token-radar-01.svg)](https://make.fun/bounty/token-radar-01)
[![rank](https://make.fun/badge/token-radar-01/khaliefk/token-radar-01-r4/rank.svg)](https://make.fun/bounty/token-radar-01)
[![reward](https://make.fun/badge/token-radar-01/khaliefk/token-radar-01-r4/reward.svg)](https://make.fun/bounty/token-radar-01)

# Token Radar — pre-token protocols ranked by implied launch value

A token launch radar. It reads a sealed snapshot of DefiLlama's protocol index
(758 protocols, fetched 2026-11-14), accounts for every protocol in it, and ranks
the pre-token ones by what a token launch would be worth if their record stayed
as it is. Each ranked protocol carries a point value, a low–high band and an
eight-step farm plan with costs and times.

Bounty: https://make.fun/bounty/token-radar-01

## The accounting

Every protocol lands in exactly one set:

- **198 ranked**: 40 watchlist protocols (the house list, at or above the $50M
  floor with no token on record), 138 early protocols below the floor that pass
  the same visible tests, and 20 adjacent protocols at or above the floor that
  pass every visible test and sit off the house list only on DefiLlama's
  parent-protocol record, which the snapshot does not carry. Adjacent rows are
  flagged wherever they appear. No ranked row fails a watchlist test.
- **416 live**: protocols that record a token, shown at market values and never
  ranked. 128 of them carry a market cap and a category; those priced protocols
  are what the model fits and backtests on.
- **144 set aside**: protocols that record no token but are wrapped, staked,
  bridged, versioned or exchange products of tokens that already trade, each
  listed with the watchlist rule's reason. Ranking them as launches would
  double-count those tokens.

## The model (radar-5)

Radar-4 priced scale with a TVL exponent of 0.60, median category offsets
shrunk by head-count, and a smooth log-age maturity ramp. Radar-5 keeps the
scale idea and changes the three choices the priced set argues with:

- **Scale exponent 0.50.** The least-squares slope of log market-cap-to-TVL on
  log TVL over the 128 priced protocols is −0.4777, an exponent of 0.5223.
  Radar-5 rounds that reading to 0.50 instead of keeping the grouped-median
  reading behind radar-4's 0.60.
- **Empirical-Bayes category offsets.** Each category's offset is its
  winsorized mean residual shrunk by its own variance against the
  between-category variance (n/(n + s²/τ²)), capped at ±0.25 in log space. A
  category whose priced protocols agree keeps most of its offset; a scattered
  one falls back toward the centre. Radar-4 shrank every category by head-count
  alone, so tight and scattered categories were treated the same.
- **Age premium window.** Protocols tracked for 180 to 365 days trade at a
  median market-cap-to-TVL of 1.63 in the priced set, against 0.36 at one to
  two years and 0.19 beyond two years. Age enters as a trapezoid in log age:
  weight 0 below 120 days, 1 from 180 to 365 days, 0 past 540 days, with the
  height fitted from the priced set's median residual gap between protocols
  inside the window and outside it, shrunk by n/(n+4) and capped at 0.65 in
  log space (×1.92 at full weight). An unknown age carries weight 0 and is
  flagged.

Seven-day growth keeps a small positive weight (0.10, half of radar-4's): once
scale and category are priced, raw growth carries almost no rank signal in the
priced set, so it nudges value instead of steering it.

```
lt        = ln(tvl);  ltRef = median lt over the priced set
base      = (alpha-1)*(lt - ltRef),  alpha = 0.50
intercept = median( ln(mcap/tvl) - base - offset - amp*w )
offset(c) = clamp( mean winsorized resid(c) * n/(n + s2/tau2), -0.25, +0.25 )
w(age)    = trapezoid: 0 below 120d, 1 at 180-365d, 0 past 540d
amp       = clamp( (median resid w=1 - median resid w=0) * n1/(n1+4), -0.65, +0.65 )
growth    = 1 + clamp(change_7d, -60, 120)/100 * 0.10
implied   = round( tvl * exp(intercept + base + offset + amp*w) * growth )
band      = implied * exp( residual p8..p92, category-blended by n/(n+5) )
```

The centre, offsets and premium height are fitted by three median backfitting
passes. The band comes from the priced set's residuals under this formula, with
a category's own residual percentiles blended in by n/(n+5); a category with no
priced protocol gets offset 0 and the global band.

`lib/model.ts` backtests radar-5 against radar-4 and radar-3 leave-one-out on
the 128 priced protocols through one shared harness, and the dashboard
recomputes all three backtests in the page from the shipped priced set and
checks them against the board's numbers:

| Metric (n=128) | radar-5 | radar-4 | radar-3 |
| --- | ---: | ---: | ---: |
| Spearman rank correlation | 0.4883 | 0.4424 | 0.3989 |
| Kendall tau | 0.3391 | 0.3135 | 0.2835 |
| Median absolute % error | 0.8372 | 0.8500 | 0.9021 |
| Mean \|log error\| | 1.5345 | 1.5572 | 1.7863 |
| Band coverage | 0.7734 | 0.7578 | 0.7344 |
| Band median width | 84.76× | 67.77× | 78.84× |

The band is wider than radar-4's and covers more: radar-5's residuals run
heavier in the tails, so its band quantiles sit at p8–p92 where radar-4 used
p9–p91. The dashboard also carries a model sandbox: move α, the offset cap,
the growth weight or the age premium cap and the page refits the model,
re-ranks the board and recomputes the leave-one-out Spearman. No protocol name
is special-cased: one classification and one scoring function handle every
row, and each detail view recomputes its value in the page and says whether it
agrees with the board. Implied value is a model, not a promise: it says what a
token would be worth if the protocol's record stayed as it is, never whether
or when a token is issued, and a protocol that records no token may still have
one its record does not carry.

## Farm plans

Each ranked row carries eight steps derived from the protocol's own record
(category, chains, TVL, seven-day move, age): a wallet and gas setup priced by
its first chain's cost tier, a main action with capital from its TVL tier
(staged when its TVL fell more than 15% in the week, topped up when it rose
more than 20%), a breadth step across its real second and third chains, a
weekly action scaled to its capital tier, a hold duration set by where its age
sits against the premium window, a weekly risk check against the snapshot TVL
with a trigger tightened when the week already fell, a claim-safety check
naming the scam shape its category attracts, and a log-and-unwind step in the
order its position type requires. Each step states what it costs and how long
it takes, and the plan's estimated all-in outlay is summed from its own
figures.

## Run it

Node 22, standard library only, no network, nothing to install:

```sh
mkdir -p out && MAKEFUN_OUTPUT_DIR=out node main.ts --input ../token-radar-01-kit/input/snapshot.json
```

That writes `out/board.json` (198 rows), `out/data.js` (the dashboard's data),
`out/dashboard/` (the static page: `index.html`, `app.css`, `app.js`),
`out/screenshots/` (board, detail, filtered), and `out/dossier.json` (the
judge's dossier, built by `vendor/makefun-board.ts`). Two runs write the same
bytes.

## Layout

- `main.ts` — the entry point: reads the snapshot, writes the outputs, checks
  the accounting closes and the board passes the gate's rules.
- `lib/model.ts` — classification, the radar-5 fit, scoring, the band, the
  leave-one-out backtest against radar-4 and radar-3, the board builder, farm
  plans.
- `dashboard/` — the static page, no network: tiered sortable/filterable board
  with log-scaled value bands and age-premium chips, live and set-aside sets,
  per-protocol detail drawer with the value build-up, rank drivers and farm
  totals, TVL-versus-value scatter, category offsets, age premium curve,
  backtest table and model sandbox.
- `vendor/makefun-board.ts` — make.fun's dossier library (vendored).
- `screenshots/` — the three screenshots of the dashboard, 1440×900.

## License

MIT. See `LICENSE`.

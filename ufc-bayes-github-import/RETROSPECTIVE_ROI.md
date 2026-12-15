# Conditional selective ROI simulation — October 8, 2026

Using the exact baseline probabilities behind the previously reported 76.4% subset, the available archived-price simulation yields **+$119.50 on $900 wagered: 13.28% ROI**. This is an exploratory hypothetical return, not verified profit or a complete ROI for all 220 eligible fights.

Rule: both fighters have at least two observed prior UFC bouts; take the model-favored fighter only when its predicted probability is at least 70% and `probability * decimal_odds - 1 > 0`. Stake $10 on each selected single. Positive EV rather than model-minus-no-vig probability is used because a probability difference can fail to cover the bookmaker margin. The $10 stake is fixed, without compounding. No parlays.

| Coverage | Fights |
|---|---:|
| Original history-qualified / >=70% subset | 220 |
| Wins across original confidence subset | 168 (76.36%) |
| Exact date/name matches with valid archived prices | 139 |
| Missing usable prices | 81 |
| Price-covered fights without positive quoted EV | 49 |
| Simulated positive-EV bets | 90 |
| Bet wins / losses | 61 / 29 (67.78% winners) |

The 90 bets total $900 of turnover; total hypothetical payout including returned winning stakes is $1,019.50. ROI divides net profit by the sum of all wagers, not by a starting bankroll. All matched archived outcome labels agree with the canonical fight labels. Matches use exact event date plus normalized fighter-pair names; no fuzzy aliases or best-price shopping. Missing odds are excluded and audited, never assumed to have zero profit.

| Year | Bets | Staked | Net profit | ROI |
|---|---:|---:|---:|---:|
| 2019 | 27 | $270 | +$93.10 | +34.48% |
| 2020 | 13 | $130 | +$28.80 | +22.15% |
| 2021 | 19 | $190 | +$2.90 | +1.53% |
| 2022 | 14 | $140 | -$5.50 | -3.93% |
| 2023 | 17 | $170 | +$0.20 | +0.12% |
| Total | 90 | $900 | +$119.50 | +13.28% |

The full profit is concentrated in 2019–2020; 2021–2023 combined return is -$2.40 on $500 (-0.48%). This descriptive post hoc slice is not a separate optimized strategy. All 40 confidence-qualified 2024 fights lack prices; the other 41 missing quotes span 2019–2023. Results do not support projecting the full-period ROI onto today's market.

Reducing winning net payouts by 2% gives +$111.31 / +12.37% ROI. Event-settled maximum drawdown is $35.50. A 10,000-draw event-cluster descriptive bootstrap, seed 42, gives ROI interval [-4.22%, +31.02%]. These checks do not account for missing prices or authenticate executable prices. The interval crosses zero and is not an independent confirmatory test.

Source: existing `data/external/odds_raw.csv` from a free BetMMA historical archive. It ends in December 2023. Its timestamps represent scraping after events, not quote publication/availability. The paired prices are not verified executable same-book quotes. No pre-event timestamps are invented. Only prices, source URLs and provenance are imported; archived current fighter aggregates and archived outcome labels never enter model features. The model probabilities were chronological, but development years and the confidence rule were already inspected. Model selection and threshold selection prevent treating this as a fresh profitability validation.

Earlier reports saying historical ROI was unavailable referred to verified timestamp-valid ROI. This archive supports conditional arithmetic, with the above limitations. A complete and stronger evaluation requires prices for all 220 fights and verified bookmaker/quote timing. No new paid service or Odds API request was used. The Odds API historical snapshots require a paid plan: https://the-odds-api.com/historical-odds-data/ .

## Conditional variable sizing

The requested fallback was not triggered because the full flat-stake archived-price result is positive. No variable stakes are deployed. The evaluator includes a separately labeled fallback if a future run's flat return is nonpositive: fixed quarter Kelly, illustrative $1,000 starting bankroll, maximum 2% per fight and 5% per event date. Fractions use `(p * decimal_odds - 1) / (decimal_odds - 1)` and positive EV only. Every same-date stake uses the date's opening bankroll; winnings cannot fund other same-date bets. The parameters are fixed, not searched until the backtest becomes profitable. Source/model calibration uncertainty remains essential; sizing does not establish a positive expected edge.

Detailed run: `reports/selective_roi/20261008T223640911487Z`, containing all 2,970 prediction coverage rows, the 90-bet ledger, per-event and annual returns, unmatched source rows, input hashes and summary. Six tests validate fixed-dollar arithmetic, price omissions, outcome-independent selection, away-side outcomes, capped Kelly exposure and orientation matching. All 125 project tests pass. Original paper/shadow locks remain unchanged; cloud/productization remains paused.

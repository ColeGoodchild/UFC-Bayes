# Broader ROI comparison and evidence plan

Run: reports/all_eligible_roi/20261008T224840472965Z. Exact baseline/all_history annual out-of-time predictions from 2019–2024; both fighters need at least two observed prior UFC bouts. Removed the 70% probability cutoff. No model refitting or stake parameter optimization.

Of 2,970 predictions, 1,902 pass history filters. Archived paired prices cover 1,209; 693 have no valid matched price. Thus this covers every eligible **price-covered** fight, not a complete ROI for all 1,902. Archive scrape times do not establish pre-fight availability or executable sportsbook prices. All results remain retrospective exploratory arithmetic.

| Selection rule | Bets | Staking | Total wagers | Net profit | ROI on wagers |
|---|---:|---|---:|---:|---:|
| Original model-favored side, positive EV | 626 | $10 flat | $6,260.00 | $203.30 | 3.25% |
| Same | 626 | Fixed-reference quarter Kelly | $8,288.71 | $254.53 | 3.07% |
| Same | 626 | Compounded quarter Kelly | $9,237.24 | $200.50 | 2.17% |
| Highest positive EV on either side | 1,165 | $10 flat | $11,650.00 | -$120.40 | -1.03% |
| Same | 1,165 | Fixed-reference quarter Kelly | $9,750.55 | -$98.79 | -1.01% |
| Same | 1,165 | Compounded quarter Kelly | $8,001.48 | -$164.20 | -2.05% |

Kelly fraction: f = 0.25 * (p*d - 1)/(d - 1), capped at 2% per bet and 5% per date. Starting bankroll $1,000. Date-level exposure is scaled proportionally; stakes use the date's opening bankroll, without spending intra-card winnings. Fixed-reference sizing always uses the initial $1,000, subject to current affordability; its percentage caps therefore reference initial capital. Compounded sizing uses current capital. Flat $10 stakes are a comparator, not a Kelly rule. Full Kelly is deliberately not used with uncertain probabilities.

Compounded ending bankroll: $1,200.50 favorite-only, $835.80 either-side. Bankroll return is distinct from ROI on total repeated wagers. Favorite-only flat descriptive event-bootstrap 95% ROI interval: -4.99% to 11.37%; either-side: -7.69% to 5.81%. Neither interval demonstrates positive return. A 2% reduction in winning payouts gives flat ROI 2.19% / -2.20%, respectively. No fresh validation, fees, taxes or live execution. Side selection never depends on observed outcomes. Both definitions are disclosed rather than choosing the favorable one after results. Deployment remains paused.

## What credible ROI requires

1. Freeze model, data/feature versions, history/confidence/edge filters, chosen side, stake rule and quote decision cutoff before outcomes. Use probability calibration, Brier/log loss, and sportsbook baselines alongside accuracy.
2. Capture both sides from the same sportsbook with actual quote timestamps before the decision. Preserve odds revisions, availability, limits and settlement rules. Missing prices stay missing; report coverage by year, confidence and fighter experience. Free archived prices cannot repair unknown timing. The Odds API historical endpoint is paid; do not spend on it for this experiment.
3. Record executable odds, spread, depth, fees and slippage where applicable. Reconcile independent fight outcomes, draws, no-contests, cancellations and voids. Current historical study is decisive fights only.
4. Keep a full chronological ledger: timestamp, prediction, selection, stake, exposure, price, payout, fees, net return, bankroll and drawdown. ROI = net profit / total settled stakes; bankroll growth = net profit / initial capital. Treat venue settlement differences explicitly.
5. Evaluate untouched prospective cards with preregistered rules. Bootstrap at event level and assess time stability, calibration and payout stress. Existing first-30-card/100-paired-fight shadow review is an initial checkpoint, not an automatic proof of sufficient statistical power. Define any deployment gate before looking at those results. Continue paper evaluation; no cloud/productization yet.

## Grounded fight explanations and probability improvements

Current records/streak and KO/submission-rate candidates have already been compared chronologically; none has established a convincing lift over the frozen baseline. Build factual evidence first: current streak, KO finishes in the last five *prior* fights, opponent strength, inactivity and observed UFC experience. Rates must identify denominators: KO wins / all bouts differs from KO wins / wins. Distinguish missing history from zero.

Later add official weigh-in measurements, weight limit/allowance, notice days, confirmed replacement and sourced injury/camp information. Each fact needs source URL, event/fighter identity, observed_at, available_at, confidence and missingness. Missed weight becomes available at weigh-in; it cannot be used for an earlier forecast. Historical backfill must reproduce information available at each decision time, never post-fight summaries.

The explanation layer should cite those facts, present supported pros/cons, distinguish descriptive context from measured model contributions, and state unknown information. An LLM writes the narrative; it must not invent facts or choose arbitrary probability adjustments. Test structured context features or a regularized correction to the baseline log-odds with chronological ablations and calibration, then freeze a separate challenger prospectively. Signs and impact sizes must be learned and validated; a win streak or missed weight is not automatically a fixed positive/negative adjustment. Leave already locked October 10 predictions unchanged.

## Prediction-market visibility

Read-only integration is a future step, not connected in this update. Resolve exact fight, fighter, contract, event time and payout/void rules before matching markets. Store quote timestamps, yes/no bid/ask, depth, market-specific fees and collection time. Show model probability, sportsbook raw implied and paired no-vig probability, and Polymarket/Kalshi benchmark prices separately. A midpoint is informational, not necessarily executable.

Example: model 70%, sportsbook raw implied 64%, Polymarket midpoint 66%, Kalshi midpoint 68% gives model-minus-market differences of +6, +4 and +2 percentage points. Markets do not independently supply an 8% predictive edge. For a $1 binary contract bought at 66 cents, before fees, expected profit is 70 - 66 = 4 cents; expected ROI is 4/66 = 6.06%. Use the ask, actual fees and depth for an actionable comparison, not midpoint. Verify payout/void equivalence before comparing venues. Do not average correlated prices as independent votes; market features or ensembles need their own untouched chronological/prospective validation.

Primary references:
- https://the-odds-api.com/historical-odds-data/
- https://help.polymarket.com/en/articles/13364488-how-are-prices-calculated
- https://github.com/Polymarket/agent-skills/blob/main/market-data.md
- https://polymarket.com/fees
- https://help.kalshi.com/en/articles/13823828-the-orderbook
- https://help.kalshi.com/en/articles/13823854-kalshi-api
- https://help.kalshi.com/en/articles/13823805-fees

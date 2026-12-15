# Why the estimated betting edge is overstated

Reproducible diagnostic: `PYTHONPATH=src python scripts/diagnose_kelly_exposure.py`. Saved run: `reports/kelly_diagnostics/20261008T231155632524Z`. No probabilities, selected fights, locked studies or policies were modified.

For the 537 original-probability, positive-EV>=5% model-favored selections:

- Mean predicted win probability: 60.42%; observed win rate: 48.04%.
- Stake-weighted overprediction: 12.31 percentage points. Descriptive event-bootstrap 95% interval: 7.96–16.50 pp. This is conditional calibration in a selected development sample, not a fresh significance test or a globally applicable correction.
- Estimated aggregate profit at the model probabilities and simulated stakes: $3,262.61. Actual archived-price simulated profit: $120.55. This conditional calculation sums each realized stake times estimated return; it is not a forecast of expected compounded terminal wealth.
- Model Brier score: 0.2531 versus paired archived no-vig market 0.2273. Model log loss: 0.7004 versus market 0.6461. Lower is better. These are matched selected-fight comparisons only.
- 296 bets with more than 1.5% of opening bankroll per fight used $5,813.71, or 68.12% of total turnover. Their predicted win rate was 60.70%, actual 48.99%; simulated turnover ROI was +1.37%. Concentration alone does not identify all losing bets.

## Disagreement isolates a useful research question

Market probability here is proportional no-vig probability from the paired archived prices. Difference is original selected-side model probability minus that market estimate.

| Difference | Bets | Mean model probability | Actual wins | Kelly turnover ROI |
|---|---:|---:|---:|---:|
| <=5 pp | 45 | 60.54% | 66.67% | +25.70% |
| 5–10 pp | 131 | 60.44% | 62.60% | +17.18% |
| 10–20 pp | 227 | 60.40% | 45.81% | -3.23% |
| >20 pp | 134 | 60.39% | 31.34% | -14.47% |

The >20 pp group overpredicted wins in each year, 2019–2023. Its year-level ROI was positive in 2019 and 2020, negative in 2021–2023: overprediction and realized profit are distinct. Combined, the >10 pp groups consumed $5,729.63 (67.14% of turnover) and lost $424.60. This is a diagnostic partition of the existing portfolio, not the result of rerunning a strategy after excluding groups; removal would change bankroll evolution and per-date allocation.

The two-point probability haircut plus 2% payout-stress policy selected 469 fights. Their original mean probability was 60.27%, observed wins 45.63%; weighted original-probability overprediction was 15.38 pp. The scalar haircut removed marginal-EV selections while leaving more extreme disagreement. It did not repair the conditional calibration problem. This does not prove all such haircuts worsen future returns.

## What to test next

Test a small, regularized market-informed probability model using log-odds of baseline and paired market probability, with fighter-order symmetry preserved. Compare baseline, market-only, and a blend using year-forward folds: train any blend/calibration parameters only on earlier-year out-of-time predictions, then evaluate later years. Report all eligible price-covered fights first, and the frozen selection rule separately. Do not choose blending weights or a disagreement cutoff by maximizing profit on the evaluation year. Preserve no-price coverage and evaluate payout stress, calibration and drawdown as well as ROI.

A market-informed model cannot establish a deployable edge from this archive because quote availability/timing are unverified. It is a research challenger requiring fresh timestamped prices and a separately registered prospective comparison. The observed successful bins must not become a supposedly validated rule. The original 76.4% confidence subset uses different selection criteria and is not contradicted by—or a remedy for—this selected-bet calibration result.

No deployment, live betting, threshold change or model promotion follows from this analysis. The original eight October 10 selections and existing shadow study remain intact.

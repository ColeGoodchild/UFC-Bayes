# Chronological market-informed model experiment

Two saved runs:
- Original comparison: `reports/market_blend/20261008T231519690681Z`
- Price-provenance sensitivity: `reports/market_blend/20261009T153512631164Z`

## Method

Start with the frozen annual out-of-time baseline forecasts, both fighters having at least two observed prior UFC bouts. Match paired archive prices by exact fighter identities and date. Of 1,902 eligible fights, 1,209 have prices; 693 remain missing. Use 247 covered 2019 fights only for initial training, then test on 962 fights across 2020–2023. Every year's calibration/combination is fitted only on earlier years. All four candidates share the same test fights.

Comparators: original baseline; proportional no-vig market probability; a market-only logistic recalibration; and a logistic combination of baseline and market log-odds. C=1 is fixed, there is no intercept, and symmetric augmentation preserves complemented probabilities when fighters switch sides. Coefficients are unconstrained regression coefficients, not percentages that sum to one. No return-based weight or threshold search was performed. There is no final production model fit or promotion.

## Original matched predictive comparison

| Model | Accuracy | Log loss | Brier |
|---|---:|---:|---:|
| Baseline | 60.40% | 0.65545 | 0.23163 |
| Market | 66.94% | 0.61866 | 0.21461 |
| Calibrated market | 66.94% | 0.61810 | 0.21428 |
| Blend | 66.74% | 0.61669 | 0.21356 |

Lower log loss and Brier are better. The blend improves log loss relative to the market by 0.00197, but the descriptive event-bootstrap 95% interval for improvement is -0.00315 to +0.00698. Relative to calibrated market, the interval is -0.00147 to +0.00430. Thus the baseline features' added value beyond market pricing is not established. Blend log loss was lower than raw market in each of the four years, but these folds are not four independent new confirmations of an already selected hypothesis.

The learned market coefficient was 1.07–1.15; baseline coefficient 0.15–0.27. The combination leaned strongly on market information. Its accuracy was slightly below market-only despite better probability scoring.

## Historical paper arithmetic

Every candidate uses its own favored side, EV>=5%, $10 flat or compounded quarter Kelly from $1,000, capped at 2% per fight/5% per date. Predictive comparisons share fights; betting subsets differ according to predictions. Stress subtracts 2 percentage points from selected-side probabilities and reduces winning payouts 2%, then repeats selection and sizing.

| Price cohort | Blend scenario | Bets | Flat profit | Flat ROI | Kelly profit | Kelly ROI |
|---|---|---:|---:|---:|---:|---:|
| All matched | Original | 270 | $315.50 | 11.69% | $593.20 | 9.75% |
| All matched | Stress | 56 | $40.70 | 7.27% | $66.84 | 5.71% |
| Exclude underround pairs | Original | 109 | $157.80 | 14.48% | $318.33 | 13.22% |
| Exclude underround pairs | Stress | 10 | -$20.31 | -20.31% | -$37.25 | -18.95% |

These ROI figures use total wagers, not initial bankroll. Original all-pair flat ROI descriptive interval is 3.49% to 19.52%; stressed interval is -14.09% to 27.03%. A positive exploratory interval cannot resolve price provenance or accumulated development selection.

## Price-provenance finding

193 of 962 test pairs have 1/odds_A + 1/odds_B < 1: an underround. They might represent cross-book best prices, differing times, genuine arbitrage or errors. This alone does not prove corruption, but simultaneous same-book availability cannot be assumed. Pure no-vig market probabilities necessarily produce positive quoted EV when their own price pair is sufficiently underround, explaining its 12 apparent original selections.

The explicitly post-hoc robustness run excludes underround pairs from both training and evaluation and refits using prior years only. It leaves 769 test fights. This filter does not authenticate the remaining quotes. Market-only and calibrated-market candidates make zero qualifying bets in this run; blend log loss is 0.61793 versus market 0.61905, with gain interval -0.00411 to +0.00626. The ten stressed blend bets are too few to estimate a stable return.

## Decision and next evidence

Retain the market-informed blend as a research candidate; do not promote it or change the October 10 locks. No robust, deployable profitability has been demonstrated. A useful future test needs simultaneous timestamped paired prices from the same named bookmaker, a frozen blend fit and decision rule, and fresh prospective enrollment separate from existing cohorts. Preserve market-only and calibrated-market comparators so the test measures what the baseline adds beyond odds.

Reproduce the initial specification with `PYTHONPATH=src python scripts/experiment_market_blend.py`; reproduce the provenance sensitivity with the additional `--exclude-underround` argument. Scripts save every candidate's forecasts, calibration tables, annual metrics, selection coverage and flat/Kelly ledgers. New tests verify fighter-order symmetry and that changing test-year outcomes cannot alter that year's forecasts.

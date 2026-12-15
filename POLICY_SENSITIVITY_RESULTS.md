# Recommendation-policy sensitivity test

Source run: `reports/policy_sensitivity/20261008T230849217922Z`. The nine scenarios, inputs, ledgers and yearly results are retained. This uses the exact existing 2019–2024 chronological baseline predictions, both fighters with at least two observed prior UFC bouts, model-favored side only, no 70% cutoff, and at least 5% stressed expected return. Price coverage is unchanged: 1,209 of 1,902 history-eligible fights; the archive ends in 2023. Historical quote timing and DraftKings/FanDuel availability are unverified.

| Probability reduction | Winning payout reduction | Bets | $10 flat profit | Flat ROI | Compounded quarter-Kelly profit | Kelly ROI |
|---|---|---:|---:|---:|---:|---:|
| 0 pp | 0% | 537 | $124.20 | 2.31% | $120.55 | 1.41% |
| 0 pp | 2% | 524 | $18.79 | 0.36% | -$53.53 | -0.69% |
| 0 pp | 5% | 499 | -$4.77 | -0.10% | -$106.38 | -1.43% |
| 2 pp | 0% | 482 | $52.40 | 1.09% | -$29.42 | -0.39% |
| 2 pp | 2% | 469 | -$0.73 | -0.02% | -$131.77 | -1.88% |
| 2 pp | 5% | 451 | -$102.63 | -2.28% | -$276.11 | -4.53% |
| 5 pp | 0% | 411 | -$103.10 | -2.51% | -$318.65 | -5.71% |
| 5 pp | 2% | 402 | -$199.00 | -4.95% | -$385.38 | -7.38% |
| 5 pp | 5% | 385 | -$259.61 | -6.74% | -$449.74 | -9.64% |

ROI means net profit / total wagers. Kelly starts at $1,000 and uses quarter Kelly capped at 2% per fight and 5% per event date, with proportional scaling and no intra-date reuse of winnings. Under the middle stress scenario, ending bankroll is $868.23: -13.18% bankroll return, distinct from -1.88% turnover ROI.

Probability reductions change selection and sizing; they do not change observed historical outcomes. Payout reductions change quoted expected return, sizing and realized simulated winning payouts: stressed decimal price = 1 + (original price - 1)*(1 - haircut). They are hypothetical price/cost stresses, not measured fees. The selected fighter is not switched when a haircut lowers probability below 50%. All nine scenarios are disclosed; none is an independent test because this development period was already inspected. Different stress scenarios select different fights, so the table is a policy-sensitivity comparison, not purely a same-bet payout comparison.

The modest 2 pp/2% candidate scenario was designated before running the grid, rather than selected for the best observed profit. It is an arbitrary sensitivity assumption, not a calibrated confidence bound. The results do not justify an optimal policy, a probability improvement or a real-money recommendation. Keep deployment paused and the candidate experimental. The previous +3.25% flat result used any positive EV; the +2.31% baseline here uses the proposed 5% threshold.

## Defined future candidate, not enrolled

Preferences now specify a candidate cutoff of 12:00 UTC on the day before the verified event date. Quotes must be collected in the preceding 30 minutes and updated no more than 60 minutes before cutoff. Choose the best valid stressed DraftKings/FanDuel price on the original model-favored side, with bookmaker-name tie breaking. Require two observed prior UFC bouts per fighter and stressed EV>=5%. Compare $10 flat against the existing capped quarter-Kelly assumptions. No additional confidence cutoff.

This timing rule is a proposed operating convention, not a historically tested improvement. If collection misses its window, record a skipped card; never backfill enrollment after seeing outcomes. A future registration must preserve protocol hashes, card coverage, skipped-card reasons, price provenance and the predetermined review horizon. Exclude October 10 and already inspected events. A new study is not registered by editing the preferences file.

Next research priority: use chronological calibration and disagreement diagnostics to investigate overstated probabilities, particularly where Kelly concentrates exposure. The existing baseline-versus-shrinkage prospective study is already positioned to evaluate one challenger without changing the original eight paper selections. New timestamped venue-specific prices and future outcomes provide stronger evidence than another development threshold search.

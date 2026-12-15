# Selective prediction experiment — October 8, 2026

The dashboard now defaults to showing only matchups where both fighters have at least two observed prior UFC bouts. The complete forecast archive and original prospective studies remain intact. Nine of twelve October 10 matchups pass; Frye–Harris, Price–Shahbazyan, and Wellmaker–Tanzilovi are hidden by default. Confidence controls can further narrow the view; they do not place bets or change a locked strategy.

We compared two distinct changes: filtering predictions from an all-history model, and training a separate model using only historically eligible rows. The same 1,902 eligible out-of-time fights are used for each restricted comparison. Qualification uses pre-event counts, never final career counts. The dataset begins in 2014, so these are observed bouts rather than complete professional histories. Restricted training candidates are exploratory; the live model is unchanged.

| Candidate | Training rows | Eligible accuracy | Eligible log loss |
|---|---|---:|---:|
| Current logistic | All earlier fights | 58.68% | 0.659401 |
| Logistic | Eligible earlier fights | 59.78% | **0.656138** |
| Existing shrinkage | All earlier fights | 59.83% | 0.657699 |
| Existing shrinkage | Eligible earlier fights | 60.20% | 0.657075 |
| Streak + percentage logistic | All earlier fights | 60.57% | 0.658514 |
| Streak + percentage logistic | Eligible earlier fights | 60.83% | 0.657133 |
| Streak + percentage forest | All earlier fights | 59.94% | 0.662465 |
| Streak + percentage forest | Eligible earlier fights | **61.57%** | 0.660027 |

Simply filtering the current logistic changes accuracy from 58.59% over all 2,970 fights to 58.68% over eligible fights. Eligible coverage is 64.0%. Training restrictions help point accuracy, but every run-specific adjusted paired probability-improvement interval includes zero. Seven comparisons were corrected within this run; this does not cover all prior research choices. No post-2024 labels or new holdout used.

Current decisive win/loss streaks and longest win streak were already implemented. This experiment adds KO and submission win rates per decisive bout, KO/submission shares of wins, and KO/submission loss rates per decisive bout. Both definitions matter: one KO in four decisive fights is 25%, while one KO among two wins is 50%. Zero denominators remain missing. Histories exclude current and same-day outcomes; draws/NC are ignored for decisive streaks.

Confidence/coverage for the current all-history logistic, restricted to eligible fights:

| Minimum favored probability | Selected fights | Coverage of all 2,970 | Observed win accuracy |
|---|---:|---:|---:|
| 50% | 1,902 | 64.0% | 58.7% |
| 60% | 831 | 28.0% | 68.0% |
| 65% | 476 | 16.0% | 72.3% |
| 70% | 220 | 7.4% | 76.4% |
| 75% | 78 | 2.6% | 74.4% |
| 80% | 27 | 0.9% | 74.1% |

These are fixed descriptive thresholds on previously inspected development data, not newly validated selective strategies. The highest threshold does not guarantee the highest success rate. Model-specific thresholds retain different fights; cross-model accuracy at a threshold is not a paired comparison. No threshold was chosen as optimal or promoted to a prospective primary strategy. Price-aware historical ROI is unavailable because matched historical quotes are absent.

The separate October 10 filtered research view includes saved prices and quoted EV. Confidence-only favorites can differ from the original expected-return selections. A high predicted chance can still be overpriced. For illustration using saved quotes: Felipe Franco has 74.3% predicted probability at 1.29 odds, which is approximately -4.2% model quoted EV; Julius Walker has 75.4% at 1.34, only +1.0% model quoted EV. Those estimates are uncertain and prices are not current execution guarantees.

`eligible_shortlist.py` accepts independently specified minimum confidence and quoted-EV filters; neither is an optimized or proven rule. A .65 confidence / .05 quoted-EV illustrative view retains two favored sides at the saved prices, but it does not replace the original eight-selection paper cohort. Any future primary selective return study must be separately registered before outcomes and evaluated at a fixed horizon.

Detailed run: reports/research/20261008T215727342667Z. Includes per-year metrics, all chronological predictions, adjusted paired intervals and confidence coverage for both training variants. 119 tests pass; dashboard filtering was exercised on the actual frozen card: nine eligible / three at 70% / twelve with filtering off. No extra API credits or cloud expense.

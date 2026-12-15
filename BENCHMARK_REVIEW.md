# UFC prediction benchmark review — October 8, 2026

Reported high-sixties accuracy is a plausible research target, but it is not a verified return target. These are author-reported results; we have not reproduced their experiments or audited every historical input timestamp.

| Source | Reported accuracy | What matters for comparison |
|---|---:|---|
| jdanielbcosta/ufc-predictor | 68.45% | Five-model average, rolling features, rankings and betting-odds probability included; claims pre-2023 training / 2023–2026 testing. Market-informed rather than an independent stats-only signal. |
| CodedMed/ufc-predictor | 69.88% | Chronological split, logistic regression, 996 held-out fights. Moneyline difference is an input. Author explicitly says the displayed market edge is not independent or a profitability signal. |
| CageMetrics | 65.67% on current retrieved page | 367 holdout fights since October 3, 2025; filters to both fighters having at least two prior UFC bouts. Uses boosting, absolute age and side histories. Market beats its model on the matched priced subset. |

Primary sources retrieved October 8:
- https://github.com/jdanielbcosta/ufc-predictor
- https://github.com/CodedMed/ufc-predictor
- https://www.cagemetrics.com/predictions/

A 2020 paper abstract reports up to 68%, but full evaluation methodology could not be retrieved during this review. Do not infer chronological or leakage-safe performance from the abstract alone: https://sersc.org/journals/index.php/IJAST/article/view/3101

Accuracy differences can reflect time period, inclusion of market prices, minimum-history filters, corner assignment, historical feature availability, and repeated selection on the same test set. Date-splitting alone does not prove that a feature was available before each fight. Conversely, a stronger reported result is not evidence of leakage without an audit. Selective high-confidence accuracy must include coverage and odds; picking many expensive favorites does not by itself earn money.

Our latest controlled experiment used the same 2,970 annual out-of-time predictions for 2019–2024, trained only on earlier development dates. These development years have already been inspected. The previously scored holdout was not reused.

| Fixed candidate | Accuracy | Log loss |
|---|---:|---:|
| Current symmetric logistic | 58.59% | 0.663557 |
| Shrinkage-only logistic | 59.12% | 0.662219 |
| Symmetric random forest | 59.56% | 0.665509 |
| Forest with absolute context | 58.86% | 0.668557 |
| Nonlinear age/layoff/experience logistic | 58.38% | 0.663656 |
| Equal logistic/context-forest blend | 59.53% | 0.662598 |
| Prior-year model selector | 59.16% | 0.663602 |

Forest parameters were fixed before running: 300 trees, depth 6, minimum leaf 10, seed 42. Context retains both fighters' historical levels using symmetric means, mean age, minimum history and bout metadata. Augmented training and swapped-prediction projection enforce exact probability complementarity. Logistic nonlinear features add age-squared, log-layoff and log-experience differences. The blend is fixed 50/50, not optimized against outer labels.

Every nonbaseline familywise-adjusted improvement interval includes zero. The blend's unadjusted log-loss improvement interval is [-0.00224, 0.00428]. The prior-year selector does not improve overall log loss. No candidate is promoted. This limited correction covers this run's five nonbaseline contrasts, not all historical research choices.

Restricting our own data to both fighters having at least two observed fights retains 64.0% of predictions. Baseline accuracy is 58.68%; forest accuracy is 60.25%. This filter does not explain away our remaining gap to other reported results. It is a coverage comparison, not a new live selection rule.

Detailed experiment: reports/research/20261008T213945199108Z.

Before October 10: preserve locks, recheck the official card, review final weigh-ins/cancellations when available, timestamp any new market snapshots separately, and record dated context without discretionary unvalidated probability edits. Current local audit verifies the 12 paired forecasts, eight original paper selections and original model hash. It flags three low-history matchups. Niko Price's baseline home probability is 52.0%, versus 45.9% under shrinkage; Wellmaker's shifts from 46.3% to 50.5%, reversing the preferred side against Tanzilovi. Those are sensitivity warnings, not evidence that either candidate is correct.

Further research hypotheses, without promised gains:
1. Collect archived, pre-fight odds and compare every model against a matched bookmaker no-vig baseline. Any odds-informed model must demonstrate incremental probability/return value over that baseline.
2. Add richer pre-fight records (win/loss streaks, separate KO/submission history) and historical striking-position/target rates if the parser can establish adequate coverage. Compute them strictly before the event; missing regional history remains a major limitation for newcomers.
3. Evaluate height/reach and division context with explicit historical availability assumptions; current scraped attributes and rankings must not be silently treated as archived pre-fight measurements.
4. Test a small shallow-boosting ensemble with the richer features using nested chronological selection. Existing simple boosting, opponent adjustment, and calibration attempts have not shown reliable improvements here.
5. Continue collecting fixed prospective evidence. Additional model searches on these same development years cannot manufacture a new holdout.

98 tests pass. No live model, frozen paper strategy or registered shadow protocol changed. No API credit or cloud expense incurred. Positive return remains unproven.

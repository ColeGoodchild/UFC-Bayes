# Model research: October 8, 2026

Cloud deployment and productization are paused until credible positive-return evidence is demonstrated. No new model was promoted, no bets placed, and no Odds API requests made.

## Chronological comparisons

All candidates use the same 2,970 development fights across annual test folds in 2019–2024. Each fold trains strictly before its test year. Nested selection chooses using only the previous calendar year, then refits on earlier data. These years have already been available to research; this is not an untouched holdout.

| Candidate | Accuracy | Log loss | Brier |
|---|---:|---:|---:|
| symmetric_baseline | 58.59% | 0.66356 | 0.23541 |
| nested_selection | 59.02% | 0.66373 | 0.23575 |
| symmetric_regularized | 59.02% | 0.66459 | 0.23593 |
| symmetric_boosted | 58.99% | 0.66582 | 0.23675 |
| symmetric_rolling | 58.69% | 0.66842 | 0.23775 |
| elo_reference | 56.70% | 0.68305 | 0.24500 |

The current baseline retains the best pooled log loss. Nested selection gains about 0.44 percentage points in accuracy but slightly worsens log loss; its paired event-bootstrap log-loss improvement interval spans zero (-0.00379 to +0.00369). Boosted/rolling candidates do not provide a demonstrated improvement. The rolling candidate is worse on this metric, with an improvement interval entirely below zero.

The original model holdout and the current live model/locked predictions were preserved. Candidate changes remain research only. Elo is a simple rating reference, not a bookmaker benchmark. No economic return can be inferred from these accuracy/log-loss comparisons.

## Diagnostic findings

- Light heavyweight: 214 development fights, 51.4% accuracy and 0.7042 log loss, roughly chance-level probability discrimination. This is an exploratory weakness to investigate, not a preapproved exclusion rule.
- Predicted favorites in the 50–60% confidence bin: 1,700 fights, average forecast 54.6%, observed wins 52.0%. Low-confidence selections have little demonstrated advantage.
- Predicted favorites in the 80–90% bin: only 40 fights, average forecast 82.7%, observed wins 72.5%. This suggests possible overconfidence, but the sample is small.
- Overall corner-oriented 10-bin calibration error is 0.04746; it depends on binning and is development-only. Favorite-oriented calibration is reported separately to avoid confusing corner effects with selected-side confidence.
- Experience, layoffs, year and normalized division tables are retained. Do not search these tables for profitable retrospective exclusions and treat that as prospective evidence.

## Prospective paper return test

The earliest Oct 10 prediction lock is retained as the benchmark. A new paper protocol was registered Oct 8 at 20:57 UTC, before outcomes. It fixes DraftKings as the comparison bookmaker, minimum model expected return 5%, flat one-unit stakes, and at most one side per fight. Eight selections from 12 covered fights are locked. None has a result yet.

Raw quoted paper return and a 2% reduction in winning net payouts are scored separately. Pending selections stay pending; draw/NC/cancellation are void under the paper rule. The denominator is settled nonvoid stake. The protocol was registered later than quote capture; recorded prices are not verified available at registration. There is no realized profit or execution evidence.

A primary review protocol was registered before outcomes: first 30 chronologically registered event cards, at least 100 settled selections, all primary selections reconciled, and positive raw/stressed return with event-bootstrap 95% lower bounds above zero. These are conservative review criteria, not a guarantee that 30 cards provide sufficient statistical power. Interim reports are descriptive; an inconclusive test is not extended opportunistically until positive. Provenance and execution assumptions still need review, and paper profit is not actual betting profit.

## Next research priorities

1. Test opponent-adjusted striking/grappling and schedule-strength features with strict prior-event construction.
2. Test symmetry-preserving calibration and division/context interactions within chronological training/validation folds.
3. Compare candidates against properly timestamped bookmaker probabilities and continue frozen future predictions. The free older odds dataset lacks sufficient timing provenance for a defensible ROI claim.
4. Reconcile the Oct 10 outcomes after the event and accumulate the fixed future cohort. No promise of positive return and no cloud spending.

Detailed run: reports/research/20261008T210214382008Z. Paper lock: reports/paper_evaluation/45c527aa3b3330f9d87bf4c7edfe805b0dc4cef3ef6fd89807a016a696e0ee5b.

Verification: 65 tests pass, including candidate symmetry, paper selection timing/identity, void/pending settlement, score recomputation, tamper rejection and no premature profitability claim.


## Second research round: opponent adjustment and calibration

Development-only chronological comparison on 2,970 fights, 2019–2024. No original holdout reuse, live model change, paper-strategy change, betting or cloud deployment.

| Candidate | Accuracy | Log loss | Brier |
|---|---:|---:|---:|
| baseline_raw | 58.59% | 0.66356 | 0.23541 |
| adjusted_raw | 58.86% | 0.66375 | 0.23545 |
| adjusted_calibrated | 58.86% | 0.66459 | 0.23595 |
| baseline_calibrated | 58.59% | 0.66462 | 0.23599 |
| nested_selection | 58.52% | 0.66562 | 0.23646 |

The current raw baseline still has the lowest log loss. Opponent-adjusted features improve accuracy by 0.27 percentage points but slightly worsen log loss (0.66375 vs 0.66356). Its event-bootstrap log-loss gain interval is -0.00226 to +0.00175, so no improvement is demonstrated. Calibration and nested selection also fail to improve pooled log loss. None of the new candidates is promoted.

Opponent features record the strength of opponents at the time of each historical encounter and minute-weighted striking/takedown residuals relative to their prior offensive/defensive rates. At least 15 earlier statistical minutes are required for the opponent-rate baseline. Every event date is processed as a batch; no current/same-day/future result can affect the pre-event profiles. Ratings use earlier results, not current career summaries. These features are exploratory adjustments, not causal estimates of fighter skill.

Sparse coverage is material: 40.4% of development matchup residual differences are missing because one or both historical profiles lack qualifying opponent references. Missing differences are zero-imputed only inside each training model. The new feature count/coverage is explicit, and the report does not equate a missing history with a known neutral skill estimate.

Calibration fits a bounded nonnegative logit slope with no intercept using preceding-year out-of-time predictions. It preserves p(reverse)=1-p(original), .5 for identical inputs, and prediction ranking. The base model is then refitted using earlier data for the next year. Nested selection evaluates candidates on the preceding year with their calibration fitted on the year before that, not on the selection year itself. Calibration-transfer performance is therefore evaluated out of time. Bounds and penalty were fixed before inspecting this experiment.

Both model files and the initial paper selections remain hash-verified and unchanged. Research uses inspected development data: its confidence intervals do not account for all research choices and are not future return evidence.

Next useful work: improve sparse-history shrinkage/coverage, audit whether added style/quality signals are reliably measured, and accumulate timestamped prospective model-versus-market observations. The fixed current-model paper cohort continues separately. Do not keep changing that cohort until its ROI becomes positive.

70 tests pass, including current/future/same-day feature leakage checks, adjusted-feature sign reversal, reference-rate arithmetic, and calibration symmetry/ranking/boundaries.

Detailed run: reports/research/20261008T210939028082Z.


## Third round: sparse-history shrinkage

Exploratory chronological development comparison, 2019–2024, 2,970 fights. The original holdout, current live model and frozen paper selections are not changed. No deployment, collection or wagering.

| Candidate | Accuracy | Log loss | Brier |
|---|---:|---:|---:|
| history_shrink3 | 59.16% | 0.66193 | 0.23470 |
| history_shrink10 | 59.73% | 0.66218 | 0.23479 |
| nested_selection | 58.89% | 0.66336 | 0.23535 |
| baseline | 58.59% | 0.66356 | 0.23541 |
| history_and_adjusted_shrink3 | 58.75% | 0.66392 | 0.23567 |

Three-observation history shrinkage has the lowest pooled log loss (0.66193 vs baseline 0.66356); its accuracy is 59.16% vs 58.59%. The paired event-bootstrap 95% log-loss gain interval is -0.00151 to +0.00492, so the benefit is not established. Ten-observation shrinkage has higher accuracy (59.73%) but worse log loss than three-observation shrinkage. These are previously inspected development years and the confidence intervals do not account for the whole research process.

The three-observation variant improves log loss in four of six test years, but worsens in 2021 and 2022. The main point improvement is in bouts where at least one fighter has at most two observed historical fights: 0.66392 vs baseline 0.66736 on 1,414 bouts. The three-plus-history subgroup is essentially unchanged (0.66012 vs 0.66010). Do not turn those exploratory subgroups into retrospective bet-selection rules.

The transform learns a common prior from earlier training A/B feature rows, never from outer test data or labels. It shrinks each fighter rate toward that prior by n/(n+k), then takes the difference. Exposure uses earlier decisive fights for win rates, earlier wins for finish-win rates, and earlier statistical fights for performance rates. Missing corner values use the common prior, retaining the other corner information. Missingness and adjusted coverage use odd A-minus-B features; swapping fighters complements model probabilities.

The treatment combines side-wise missing handling, missingness indicators and shrinkage. It does not isolate the causal contribution of each change. The next controlled experiment should separate those effects before deciding what to carry forward. Adding shrunk opponent residuals does not improve this comparison. Nested prior-year-only candidate selection gives only a small improvement (log loss 0.66336) with an interval spanning zero.

Decision: retain the live baseline and initial paper protocol. Keep the three-observation treatment as a research candidate; no automatic promotion, no demonstrated betting return. A future candidate must use a separate preregistered cohort rather than altering the existing one.

74 tests pass. New tests verify prior fitting isolation, preservation of a known corner when the other is missing, neutral zero-exposure estimates, stronger-prior shrinkage, and sign reversal for coverage/missingness/adjusted features.

Detailed files: protocol.json, candidate_summary.json, fold_metrics.csv, experience_metrics.csv, training_priors.json, nested_selections.json, and chronological_predictions.parquet.

Detailed run: reports/research/20261008T211303810190Z.


## Fourth round: factorial ablation

Fixed 2x2x2 development experiment on the same 2,970 chronological test fights, 2019–2024. Factors: three-observation shrinkage on/off, side-wise common-prior filling on/off, odd missingness flags on/off. Priors and model preprocessing fit inside earlier training folds. Nested candidate selection uses only the previous year.

| Candidate | Accuracy | Log loss | Brier |
|---|---:|---:|---:|
| shrink3_side_fill_flags | 59.16% | 0.66193 | 0.23470 |
| shrink3_and_side_fill | 59.49% | 0.66207 | 0.23469 |
| shrink3_only | 59.12% | 0.66222 | 0.23482 |
| shrink3_and_flags | 59.16% | 0.66248 | 0.23497 |
| nested_selection | 58.86% | 0.66328 | 0.23535 |
| missing_flags_only | 58.52% | 0.66342 | 0.23539 |
| baseline | 58.59% | 0.66356 | 0.23541 |
| side_fill_and_flags | 59.12% | 0.66375 | 0.23551 |
| side_fill_only | 58.62% | 0.66406 | 0.23561 |

Point estimates suggest shrinkage drives most of the previous combined improvement. Shrinkage alone reaches log loss 0.66222 versus baseline 0.66356. Filling alone worsens it to 0.66406; missingness flags alone are nearly unchanged at 0.66342. Combined treatment remains best at 0.66193, but is only 0.00029 better than shrinkage alone. These isolate implementation changes, not causal fighter effects.

One paired contrast (adding shrinkage after side filling) had a positive unadjusted 95% event-bootstrap gain interval, +0.00014 to +0.00400. After nominal Bonferroni correction for the eight fixed contrasts with 10,000 event-bootstrap draws, its interval becomes -0.00064 to +0.00477. All eight corrected intervals span zero. No clear improvement is established after this multiplicity check. Bootstrap intervals are approximate and do not cover all earlier research choices.

| Paired contrast | Log-loss gain | Nominal family-adjusted interval |
|---|---:|---|
| flags_with_original_missingness | 0.000135 | [-0.0017646163302167282, 0.0018901852862650023] |
| side_filling_without_shrinkage_or_flags | -0.000501 | [-0.0031382010398994463, 0.0020515449940893093] |
| flags_after_side_filling | 0.000305 | [-0.002392727018577636, 0.0029142354556825033] |
| shrinkage_with_original_missingness | 0.001338 | [-0.0015414861837975645, 0.004273704418964446] |
| shrinkage_after_side_filling | 0.001984 | [-0.0006422015574697017, 0.0047736756696054854] |
| shrinkage_after_side_filling_and_flags | 0.001825 | [-0.0009074290051709049, 0.0047155772600763176] |
| flags_after_shrinkage_and_side_filling | 0.000145 | [-0.002760797925141362, 0.0029040225785899126] |
| combined_treatment | 0.001628 | [-0.002847915448051246, 0.005999758722566892] |

Decision: do not promote a replacement model. Shrinkage without extra flags/filling is a useful simpler research candidate; the full treatment is not proven better than that simpler choice. Continue the initial paper strategy unchanged. Positive betting return remains unproven and cloud/productization remain paused.

Next meaningful evidence: a separately preregistered future baseline-versus-shrinkage shadow comparison. Further searching these same development years cannot create a fresh validation set. A shadow comparison must not change or cherry-pick the initial paper cohort.

77 tests pass, including no-op ablation fidelity, independent missingness controls, zero-exposure handling, sign reversal, training-prior isolation, and existing leakage/prospective checks. No wagers, Odds API requests, cloud operations or live model changes.

Detailed run: reports/research/20261008T211852954488Z.

## Prospective probability shadow study registered October 8, 2026

`reports/shadow_evaluation/baseline_shrink3_v1` freezes a separate baseline-versus-strength-3 shrinkage study. Both models have locked forecasts for 12 October 10 fights. The original model and paper-return strategy remain unchanged. Challenger weights/priors use 5,282 development rows through 2024 only. The first 30 eligible cards, at least 100 paired decisive outcomes, and a single primary event-bootstrap review are specified in the protocol. Probability improvement does not demonstrate positive betting return. Future cards require separate pre-event locks; nothing schedules them automatically. No additional Odds API credits used.

Random forest was already tested in the older baseline experiment: 58.55% accuracy and 0.67043 log loss versus original logistic regression's 58.08% and 0.67567 on 2,970 development fights. It has not received a controlled comparison using the current symmetric feature pipeline. Any updated forest experiment is exploratory and separate from this frozen two-model study.

## Paired scorer implemented October 8, 2026

The shadow evaluator now pairs both frozen forecasts on exactly the same decisive outcomes and reports log loss, Brier score and accuracy. Missing outcomes remain pending; draws, no contests and cancellations are counted separately. Outcome identity, explicit timezone, post-event timing and allowed source URLs are validated; URL authenticity remains an external review responsibility. Score evidence is append-only, hashed and recomputed on reporting. New snapshots cannot drop or contradict earlier outcomes.

The primary review uses only the first 30 chronological enrolled cards, requires every fight reconciled and at least 100 decisive pairs, and then computes the registered 10,000-draw event bootstrap with seed 42. Interim metrics have no primary confidence interval. Later cards cannot extend the original horizon. No scoring criterion promotes a model or authorizes cloud/productization. Current actual status: one card registered, 12 pending, zero scored. An empty identity-filled outcome template is included; no synthetic test outcomes enter the study.

## Updated symmetric random forest and absolute-context experiment

Controlled 2019–2024 comparisons on the same 2,970 fights now include fixed symmetric forest, context forest, nonlinear logistic and equal probability blend. Forest accuracy improved to 59.56% but log loss worsened to 0.665509 versus baseline 0.663557. The fixed equal blend scored 59.53% / 0.662598; its gain interval spans zero, as do all five run-specific adjusted contrasts. Previous-year nested selection log loss was 0.663602. No model promotion. Three tests cover context swap semantics, nonlinear feature antisymmetry and exact forest complementarity.

Full benchmark explanation and next hypotheses: BENCHMARK_REVIEW.md. Run: reports/research/20261008T213945199108Z. Pre-event audit: reports/pre_event_audits/20261008T214105866887Z. Original 12 paired forecasts and eight paper selections verified unchanged. 98 tests pass; no paid data or cloud operation.

## Richer observed records and matched market benchmark — October 8

Nine new pre-event features capture current decisive win/loss streaks, longest decisive win streak, and separate KO/submission/decision wins and losses. Date-batched updates exclude current and same-day results. Draws/NC are ignored for decisive streaks. These describe observed UFC history since our 2014 coverage start, not complete professional records.

Fixed annual 2019–2024 comparisons on 2,970 fights:

| Candidate | Accuracy | Log loss |
|---|---:|---:|
| Current baseline | 58.59% | 0.663557 |
| Record logistic | 59.19% | 0.664581 |
| Record + existing-rate shrinkage | 59.56% | 0.664194 |
| Record forest | 59.19% | 0.666092 |
| Previous-year candidate selector | 58.92% | 0.664269 |

All candidates worsen overall probability log loss; no candidate promoted. Run-specific adjusted paired intervals span zero. The previously tested shrinkage-only candidate's 0.662219 remains better than adding record features. These are already-inspected development years, not fresh validation. Detailed run: reports/research/20261008T214909191412Z.

A separate descriptive DraftKings benchmark is locked alongside the October 10 shadow card, covering all 12 fights. It normalizes the two saved inverse decimal prices to sum to one. Both quote timestamps and collection times must precede paired forecasts; identities and evidence hashes are checked. Scores compare market, original baseline and shrinkage on identical covered decisive outcomes. It uses the saved October 8 quotes and zero new credits; quote execution is unverified. This reference does not change the registered two-model primary review or paper ROI ledger. Current market status: 12 pending, no metrics.

The optional significant-strike parser extracts head/body/leg and distance/clinch/ground landed/attempted totals. It keeps missing values missing and uses aggregate totals rather than combining totals and rounds. The main fight parser now includes these fields when present, with no extra HTTP request. Offline extraction checks cache identity and saves separate coverage evidence; no primary dataset is overwritten. Current workspace coverage is zero: all 6,333 fight HTML pages are absent. Only synthetic parser fixtures have been validated here; real-page validation and adequate historical coverage are required before using the fields for model training.

Tests cover record chronology and sign reversal, optional parser pairing/missingness/integration, benchmark provenance, no-vig calculation, quote timing, identical scoring coverage and tampering. Frozen models, forecasts and original eight paper selections remain unchanged. No cloud expense or extra Odds API request.

## Two-prior-bout eligibility and KO/submission percentage signals

Implemented requested selective display, six explicit finish percentages and controlled training-versus-filtering comparisons. See SELECTIVE_EVALUATION.md and reports/research/20261008T215727342667Z. Eligible predictions retain 1,902/2,970 development fights. Filter-only current logistic accuracy barely changes (58.68%); training eligible-only logistic reaches 59.78% with best eligible log loss 0.656138. New streak/percentage forest reaches 61.57% eligible accuracy but log loss 0.660027. All adjusted paired improvement intervals span zero. No promotion.

Fixed confidence diagnostics for current logistic show 72.3% winner accuracy at >=65% predicted probability (476 fights, 16.0% total coverage) and 76.4% at >=70% (220 fights, 7.4% coverage). Higher thresholds are not monotonically better and small subsets are unstable. These are exploratory, not profitable-return evidence or a selected optimal threshold.

The included dashboard defaults to both fighters having >=2 observed prior UFC bouts, with optional confidence controls and explicit coverage. The complete forecast archive and original paper/shadow primary studies remain unchanged. Offline research shortlist offers optional saved-quote EV filtering, distinct from probability ranking. Nine October 10 matchups are eligible. 119 tests pass plus actual-card JavaScript filter checks; no new API or cloud expense.

## Conditional $10 ROI on the 76.4% confidence subset

Existing free archive supports indicative price arithmetic, not verified timestamp-valid ROI. Exact >=70% current-baseline / both-two-prior rule has 220 fights; 139 have prices, 49 lack positive quoted EV, and 90 are simulated. $900 staked, 61 wins / 29 losses, +$119.50, +13.28% ROI; 2% winning-payout stress +12.37%. Descriptive event-bootstrap interval [-4.22%, +31.02%]. Most profit is in 2019–2020; 2021–2023 combined -0.48%. Missing 81 price rows include all 40 qualifying 2024 fights. No complete ROI or demonstrated positive-return claim. Variable sizing fallback not triggered by positive total point return. RETROSPECTIVE_ROI.md explains assumptions and limitations. Run reports/selective_roi/20261008T223640911487Z; 125 tests pass.

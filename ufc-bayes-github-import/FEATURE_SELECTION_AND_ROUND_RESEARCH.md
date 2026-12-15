# Main model, stepwise selection and round-data research — October 11, 2026

## Main dashboard model
The user-requested **pooled-breakdown logistic model** is now the default for new forecasts: 27 baseline inputs plus 30 pooled head/body/leg and distance/clinch/ground history features. `models/dashboard_main.joblib` is a byte-for-byte copy of the fitted `expanded_breakdowns.joblib`; `models/dashboard_main.json` and `reports/dashboard_main.json` record its source hashes, training cutoff, promotion authority and raw probability mode. The 61.62% figure is retrospective year-forward development accuracy on the experienced-fighter cohort, not a guarantee for the next card.

`refresh_dashboard.py` now reconstructs the detailed historical features for upcoming fighters. It checks the promoted model and training-source hashes and fails if a required feature is unbuilt. The API exposes `/api/active-model`; the dashboard labels the active model and each snapshot's model separately. A new October 17 snapshot uses the new model and history through October 10. Previous frozen forecasts remain byte-for-byte intact. The official card HTML and October 10 odds snapshot were reused; this is a model refresh, not fresh verification of the current card or available prices. A fresh official-page lookup was blocked with 403. No Odds API credits were consumed. Quotes remain visibly timestamped. No stake recommendation or new paper ledger entry was created.

Existing local dashboards need the updated project files and a restart (or a rebuilt Docker image) to show these changes. Docker runtime serves saved forecasts; it does not retrain models. The PowerShell rebuild helper now refreshes the already user-selected main model after successfully rebuilding the same feature family. Selection experiments never silently replace it.

## Selection methods and leakage control

The source matrix was rebuilt from the accepted direct round data plus labeled older history, including all supported historical feature families: records, finish rates, streaks, rolling 3/5-bout form, age/height/reach/stance, prior opponent strength/residuals, round persistence, round-specific output/absorption/grappling/exposure, pooled strike targets/positions and the previously explored age/mileage, reach/style, layoff and five-round interactions. **235 candidate features** were considered. Separate A/B levels, current outcomes, future metadata, and nonexistent weight-cut/foul/altitude/weapon annotations were excluded. Shrinkage strengths and estimator classes are model configurations, not additional independent primitive features.

Forward selection starts with an intercept-only unpenalized logistic fit. At each step it refits every available one-feature addition and chooses the largest log-likelihood gain, stopping separately when AIC or BIC stops decreasing. Backward selection starts from the full identifiable model and repeatedly tries dropping the largest two-sided Wald p-value, stopping separately when AIC or BIC no longer decreases. The likelihood is unpenalized: AIC = −2 LL + 2 k; BIC = −2 LL + log(n) k, where k includes the fitted intercept. IC was not incorrectly computed from regularized sklearn fits.

Exact dependencies and training-constant fields are removed with training-only centered pivoted QR. The through-2024 set has **209 identifiable features from 235 candidates**. Dropped aliases/constant fields are saved in every selection trace. Reversible whitening improves optimizer conditioning without introducing a penalty; its likelihood/AIC/BIC implementation was checked against statsmodels. Convergence gradients passed the prescribed tolerance.

Feature selection was repeated independently inside each 2019–2024 annual training fold, using **only earlier years**, then the chosen subset was fitted using our existing C=1 symmetric estimator. This measures how selection performs with the dashboard estimator and enforces fighter-order complementarity. It is not the same likelihood as the unconstrained MLE used for screening. This distinction matters: smaller statistical criteria need not produce better regularized, symmetric probability estimates.

Final feature lists were chosen using data through 2024 only. Those lists were fixed for the separately reported 2025–2026 comparisons, whose outcomes were already inspected earlier and are not an untouched holdout. Final research bundles were fitted on all 6,230 original audited decisive target labels through October 10 only after evaluation. Same-day fight statistics remain unavailable to one another.

## Results
Final selected counts and **nested year-forward** development results, 1,907 fights where both fighters had at least two prior UFC bouts:

| Procedure | Final feature count | Nested accuracy | Nested log loss |
|---|---:|---:|---:|
| backward_aic | 61 | 60.88% | 0.675487 |
| backward_bic | 14 | 59.94% | 0.660478 |
| forward_aic | 41 | 61.56% | 0.662536 |
| forward_bic | 10 | 60.04% | 0.659736 |
| main_pooled_57 | 57 | 61.62% | 0.652429 |

The counts describe final through-2024 lists; nested validation reselects independently each year, so individual fold counts vary. **None of the selection procedures improves the main model's log loss.** Forward AIC is close on accuracy, but its probability quality is worse. The 10-feature forward-BIC model is the most parsimonious among the resulting nonempty sets, and its BIC is slightly lower than backward BIC; it is a useful compact research benchmark rather than a justified replacement for the 57-feature main model.

Training-only MLE criteria for final lists:

| Set | Features | AIC | BIC |
|---|---:|---:|---:|
| forward_bic | 10 | 6672.013 | 6744.306 |
| forward_aic | 41 | 6592.253 | 6868.279 |
| backward_aic | 61 | 6588.246 | 6995.714 |
| backward_bic | 14 | 6649.772 | 6748.353 |

AIC/BIC compare likelihood and complexity on the same training rows; they are not held-out accuracy or betting ROI. Full-cohort and previously-seen-period results are saved too, rather than hiding less favorable populations.

## Which features survived?

The final 10-feature forward-BIC set:

- `signal_age_log_layoff`
- `signal_reach_inches_missing`
- `diff_pre_elo`
- `diff_pre_last5_sig_absorbed_per_min`
- `diff_pre_win_streak`
- `detailed_prior_distance_accuracy`
- `diff_pre_td_attempts_per15`
- `diff_pre_last5_sig_defense`
- `signal_reach_x_mean_pre_sig_str_per_min`
- `diff_pre_win_opponent_elo_mean`

In plain language: age/layoff interaction, a missing-reach flag, Elo, recent absorbed strikes and striking defense, current UFC win streak, distance striking accuracy, takedown attempt rate, reach × average striking volume, and average prior strength of defeated opponents.

Elo and the missing-reach flag appeared in all six forward-BIC folds; the age/layoff interaction appeared in five. This is evidence of selection stability in this dataset, not causality. **Missing reach is a data-availability indicator**, potentially reflecting profile coverage or survivor bias; it must not be interpreted as a physical advantage. Current profiles are not historically time-attested. Several correlated alternatives can substitute for each other, which is why forward and backward lists differ.

All four final lists, per-year selected features, additions/deletions, criteria, Wald p-values, excluded dependencies and predictions are saved under the directory referenced by `reports/stepwise_selection_latest.json`. Wald p-values are conditional, unadjusted for repeated fighters/events and post-selection; they are not confirmatory significance tests. Stepwise search can find local solutions and is not proof of the globally best subset. Retaining the user-promoted 57-feature model is supported by these comparisons.

## Original research questions: what round data now enables

| Original question | What we can measure now | What remains missing or unidentifiable |
|---|---|---|
| Severe weight cuts / short notice and late-round degradation | Round 1→3 output, absorption, accuracy, TD defense and control changes, adjusted for actual exposure | Comprehensive weigh-in/short-notice flags and timing; causal chin vs cardio effects. Exponential decline must be tested, not assumed. |
| Age, mileage and division-specific cliffs | Age/weight-class associations with prior UFC time, absorbed strikes, KD/KO history and round-specific durability proxies | True career damage, non-UFC mileage, historically attested profiles, and sufficient data/uncertainty for an exact cliff. Age-win association was already possible; rounds improve the exposure proxies. |
| Reach/height by pressure wrestler vs volume striker | Reach/height × prior style proxies, plus target/position-specific offense and absorption by round | Objective elite-pressure/style labels and weapon-level jab/kick data; matchup confounding remains. |
| Momentum cost of fouls | No reliable foul-pause analysis from these tables | Foul victim/offender, precise pause timing/duration and uninterrupted comparison segments. |
| Knockdown conversion and recovery | Round-1/2 KD associations with later finish, decision or loss, by division | Exact KD timestamps: first 90 seconds or last 30 seconds cannot be recovered from round totals. |
| Point deductions and anchoring bias | No reliable point-deduction/judge-bias analysis | Point-deduction annotations, individual judge round scores and foul/decision context. |
| Southpaw vs orthodox | Stance/division win associations and round/location performance patterns | Historically accurate stance changes and specific rear-cross/body-kick identification. The broad win-rate question was already possible before round data. |
| Control versus damage in judging | Round control, KD and significant-strike differentials; association with full-bout decision outcomes | Visible cuts/wobbles, individual round scores and causal judge perception; no universal threshold follows from these data. |
| First-time five-round fatigue | Actual rounds 4/5 accuracy, TD success and pace compared with earlier rounds, stratified by prior observed five-round experience | Non-UFC experience, the counterfactual of being “forced” into five rounds, and survivor/opponent confounding. |
| Altitude adaptation | Round-level volume and takedown measures to compare after venue/camp annotation | Venue altitude joins, fighter training-camp altitude, arrival/acclimatization dates; nationality is not an altitude-training label. |
| Inactivity and younger vs veteran decline | Post-layoff round performance and interactions with age and prior UFC mileage | Injury/layoff cause and a validated universal threshold; a continuous or spline relationship needs evaluation. Layoff-win associations were already possible. |

## First descriptive measurements

These are unadjusted research descriptions, not betting probabilities or causal effects:

- Among **4,367 bouts / 8,734 fighter-bouts** with rounds 1 and 3 each observed for at least 240 seconds, significant-strike attempts per minute increased by **0.92 on average** (median +0.60) from round 1 to round 3. This does not support assuming a universal exponential output decline. The sample excludes fights ending earlier.
- In **2,031 round-1 knockdown-scoring fighter opportunities across 1,992 bouts**, the scorer won **83.11%**, won by finish **70.75%**, and won by decision **12.36%**. Both fighters can contribute opportunities in one bout; these observations are correlated. Timing within the round is unknown. This is an in-fight association, not an 83% pre-fight model accuracy claim.
- Among fighters reaching rounds 4/5 with defined accuracy in both phases, first observed five-round competitors had mean late-minus-early significant-strike accuracy of **+0.83 percentage points** (198 fighter-bouts), versus **+1.08 points** (593 fighter-bouts) for those with earlier five-round appearances. This does not demonstrate a fatigue penalty: surviving to late rounds and opponent/pace differences strongly condition the sample.

The raw matched observations and summaries are under `reports/round_research_capabilities/`. These give us measured endpoints for follow-up studies; adding the missing contextual annotations is necessary before answering the original causal questions.

## Reproduce and explore

`data/notebook/selection/matchup_features.csv` holds the 235-candidate matrix plus readable metadata and side histories; `feature_columns.json` supplies the explicit predictor allowlist. Model outcome/source metadata must not be added as features. Read with `pd.read_csv(..., parse_dates=['event_date'], low_memory=False)`.

From the project root:

```powershell
python scripts/build_selection_features.py
python scripts/research_stepwise_selection.py
python scripts/research_round_capabilities.py
```

These research scripts do not consume Odds API credits, place bets, or overwrite the selected main model. See the source files for exact formulas, and keep future frozen predictions as the independent evaluation. The main model remains a paper-research model; these results do not establish profitability.

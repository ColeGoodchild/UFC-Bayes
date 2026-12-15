# All-fight evaluation and round-statistics research

## Scope and decision

All 6,230 decisive target fights are included, including matchups where either fighter has zero or one prior UFC fight. The original target date window is retained; 2,570 older fights supply historical features rather than new target labels. Draws and no contests remain available as history. This is not a claim to have collected every fight ever on UFCStats.

The main pooled-breakdown logistic model was already trained on all 6,230 fights. Its previous 61.62% headline was an experienced-fighter evaluation subset. The dashboard benchmark now describes the full population: 2,970 year-forward development fights in 2019–2024, comprising 1,907 experienced matchups and 1,063 rookie matchups. The model weights and frozen predictions have not changed.

| Candidate | Features | All-fight accuracy | Raw log loss |
|---|---:|---:|---:|
| Main pooled breakdowns | 57 | 60.67% | 0.662109 |
| Main plus layoff signals | 60 | 60.34% | 0.661710 |
| Main plus reach/style signals | 63 | 60.88% | 0.663054 |
| Prior-year candidate selection | varies | 60.57% | 0.662124 |
| All supported research signals | 114 | 59.06% | 0.675750 |
| All supported, stronger regularization | 114 | 59.49% | 0.671709 |

Lower log loss is better. Layoff's 0.000400 improvement has an event-bootstrap 95% interval of −0.001557 to +0.002420, including no improvement; its accuracy decreased. Reach/style improved accuracy but worsened log loss. No research candidate provides convincing overall improvement, so the main 57-feature model remains active. Thirteen fixed candidates were fitted on all 6,230 labels; the additional prior-year selection procedure was also evaluated without using its test year's outcomes.

Main-model accuracy is 61.62% for the 1,907 experienced development matchups and 58.98% for the 1,063 rookie matchups. Rookies remain visible and predicted. Across 3,907 already-observed evaluation fights in 2019–2026 before October 10, main accuracy is 61.66%, raw log loss 0.655959, and calibrated log loss 0.655853. That longer, previously examined pool is not a fresh holdout and cannot establish an improvement over the earlier subset score. October 10's 11 decisive results enter final fitting only, not these comparison scores.

## Answers to the eleven research questions

These are observational associations, not causal or medical conclusions. Research regressions use complete cases when a particular question requires attributes or prior history, and report their own sample counts. None imposes the two-prior-UFC-fight filter. Current-fight statistics are used to study outcomes, never as inputs to that same fight's pre-fight prediction.

1. **Weight cuts and short notice:** Among 3,252 bouts reaching sufficiently long first and third rounds (6,504 fighter observations), significant-strike attempts increased by 1.06/min and absorption by 0.56/min on average from round 1 to round 3. Takedown defense increased by 3.46 percentage points among 2,676 observations with takedown attempts in both phases; control share increased by 2.73 points. This survivor sample does not show a universal exponential output decline. Weight misses, cut severity, short-notice dates and injuries are unavailable, so we cannot attribute changes to them or establish a chin-versus-wrestling penalty.

2. **Age and mileage:** In 6,229 complete observations, age difference is negatively associated with winning after adjustment for Elo and recorded UFC exposure/damage proxies (log-odds coefficient −0.077/year; 95% interval −0.092 to −0.062). Tested light/heavy division age knots do not identify a reliable single cliff. A swap-neutral, matched-Elo/exposure comparison of age 35 versus 30 gives illustrative probabilities of 39.49% in men's lighter divisions (interval 34.14–44.84%) and 45.19% in men's heavier divisions (37.50–52.89%). These are conditional regression illustrations, not calibrated fight forecasts; recorded UFC damage is not total career trauma.

3. **Reach versus style:** After adjustment, at the typical opponent's historical output and takedown rate, five extra inches of reach associate with 1.17% more significant strikes landed (rate-ratio interval 0.9945–1.0292) and 1.05% less absorption (0.9728–1.0065). Both intervals include no effect. The analysis does not establish a universal offensive/defensive advantage or validate an elite-wrestler penalty. UFCStats does not identify jabs or individual kick weapons.

4. **Foul momentum:** Pause timing, duration, offender and victim are not in these tables. An adrenaline crash or tactical reset cannot be estimated from this dataset.

5. **Knockdown conversion:** In 1,379 first-round knockdown-scoring fighter opportunities, 85.50% won: 72.88% won by finish and 12.62% by decision. First-round finish-win shares ranged from 59.74% in men's flyweight to 83.47% in heavyweight, with division-specific counts in the CSV. This is a conditional in-fight association, not pre-fight accuracy. Per-round counts cannot distinguish the first 90 seconds from the final 30 seconds or measure recovery timing.

6. **Point deductions and judge bias:** Point deductions and individual judge round scores are absent. We cannot estimate deduction survival rates or anchoring bias.

7. **Southpaw mismatch:** Southpaws won 52.13% of 1,711 southpaw–orthodox matchups, 2.13 points above the symmetric 50% benchmark; the raw 95% interval is 49.76–54.49%. An adjusted stance association is weak and exploratory, without correction for the many hypotheses tested. Adding stance signals did not improve validation log loss. Orthodox-versus-orthodox fighter win rate is 50% by construction; it is not an independent causal control. Weapon-level explanations are unavailable.

8. **Control versus damage:** Across 3,064 decisions, one extra control minute associates with approximately 1.22 times the odds of winning (coefficient interval 0.167–0.237); ten extra significant strikes associate with approximately 2.05 times the odds (coefficient interval 0.651–0.784). These full-bout associations do not yield a universal judging threshold. Cuts, wobbles and individual judge round scores are missing, and strike count is an imperfect damage proxy.

9. **First five-round bouts:** Among fighters reaching late rounds in their first observed five-round UFC bout, late-minus-early striking accuracy averaged +2.86 percentage points (136 observations); takedown accuracy averaged −2.28 points (74 observations with attempts in both phases). Previously experienced five-round fighters averaged +1.44 striking points (487) and −0.58 takedown points (262). Survivor selection and opponent differences prevent a causal fatigue conclusion. Earlier full history determines experience status; non-UFC five-round experience remains unknown.

10. **Altitude:** No joinable venue altitude, training-camp elevation or acclimatization history is available. Venue and camp annotations are needed before estimating altitude adaptation.

11. **Layoff:** In 4,927 observations with usable prior-fight history, a layoff of at least 365 days has adjusted win odds ratio approximately 0.854, with interval 0.714–1.020. This does not identify a reliable universal 12-month cliff; age interactions also remain uncertain. UFC debutants' UFC layoff is undefined and non-UFC activity is incomplete. They remain in model training and evaluation through the existing missing-data handling.

## Implemented research features and reproducibility

Research candidates include age/mileage, reach/style, stance, layoff, decision-control interactions, historical round-1-to-3 change, five-round experience, durability, and 15 new historical late-phase/knockdown-conversion signals. The new signals use shrinkage and evidence counts to avoid treating tiny histories as certain. All snapshots precede updates for every bout on the same event date. No unsupported foul, altitude or weight-cut values were invented.

- `data/notebook/all_fight_research/matchup_features.csv`: 6,230 rows × 450 columns, including identifiers and exploratory columns. Use `feature_columns.json` allowlists for prediction inputs; do not blindly use every column, since labels and identifiers are included.
- `data/notebook/all_fight_research/matchup_features.parquet`: equivalent pandas data.
- `reports/all_fight_research_latest.json`: points to the saved comparison, predictions, chronology protocol and unpromoted fitted research candidates.
- `reports/research_question_answers/`: coefficients, descriptive tables, phase changes and uncertainty estimates in CSV, plus summary JSON.
- `notebooks/all_fight_research.ipynb`: loads comparisons and feature data without applying an experience cutoff.

From the project root, after installing project requirements:

```powershell
python scripts/research_all_fights.py
python scripts/answer_research_questions.py
```

The comparison script uses the previously rebuilt selection matrix included in this project. Keep chronological folds and prior-only transformations when trying your own features. All candidates share identical evaluated fight IDs. Calibration uses only earlier out-of-fold predictions; the adaptive selection procedure uses only prior years. Repeatedly explored 2025–2026 results are labelled accordingly rather than called untouched evidence.

Nine targeted tests passed, covering historical/same-day leakage, missing control values and round extraction. Additional audits checked input hashes, identical candidate cohorts, strict training/calibration/selection chronology, all-population fitting, probability swap symmetry, CSV readability and preservation of model weights and frozen forecasts.

These results do not demonstrate profitable betting. Profitability still requires the frozen prospective price/stake/settlement ledger; classification improvement alone is not ROI evidence. Remaining contextual questions require timestamped weight/notice/injury annotations, foul and deduction logs, judge round scores, and venue/camp data.

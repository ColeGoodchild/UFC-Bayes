> **Data integrity correction:** Round-level reconciliation found legacy round-one statistics labeled as fight totals. Earlier metrics and ROI claims require revalidation. See `ROOKIE_AND_ROUND_DATA_UPDATE.md` and `reports/data_integrity_alert.json`.

# UFC predictive-signal research: evidence, measured results and feature candidates

Research date: October 10, 2026. This is exploratory research, not a change to tonight's locked forecasts or a claim of profitability.

## Data and experiment boundaries

Current collection: 6,333 fights, 12,666 fighter-total rows and 1,963 fighter profiles. There are no round-level statistics, strike timestamps, foul pauses, point deductions, judge-by-round cards, visible-damage annotations, historical weight-cut/notice labels or training-altitude histories in the processed tables. Only one raw cached HTML file is available here, so the absent round history cannot be reconstructed locally. Weight-class and scheduled-round metadata exist; a processed event-location table does not. Full-career histories and sparring damage are not observed.

To preserve later data for their established uses, analysis/model fitting used the existing 2014–2024 development data only. Each 2019–2024 test year was predicted from earlier years. Models use the same symmetric logistic specification; each of seven fixed candidate families was added separately to the baseline. Pre-event histories are frozen before the whole event date. The headline comparison is on the same 1,902 fights where both fighters have at least two observed prior UFC bouts (2,970 test fights before that filter). No parameter search or outcome-selected cutoff was performed.

Current profile reach/height/stance measurements were joined retrospectively. Reach is missing for 6.78% of profiles, height for 0.15%, stance for 1.12%. These measurements, especially stance, are not authenticated as-of every historical bout; profile-related findings are provisional even with chronological model fitting. Missing values are imputed inside each training fold. No event outcome enters that event's features. Same-date leakage has a dedicated test.

## Chronological feature tests

| Added family | Accuracy | Log loss | Improvement interval vs baseline* |
|---|---:|---:|---|
| age_mileage | 58.52% | 0.66076 | [-0.00614, 0.00293] |
| baseline | 58.68% | 0.65940 | [0.00000, 0.00000] |
| control_interaction | 58.78% | 0.65947 | [-0.00082, 0.00069] |
| durability | 59.57% | 0.66250 | [-0.00913, 0.00275] |
| five_round_experience | 58.57% | 0.66034 | [-0.00495, 0.00290] |
| layoff | 59.04% | 0.65898 | [-0.00371, 0.00443] |
| reach_style | 59.94% | 0.65826 | [-0.00323, 0.00544] |
| stance | 58.68% | 0.66015 | [-0.00391, 0.00235] |

*Intervals are descriptive event-cluster bootstrap intervals with a seven-comparison Bonferroni adjustment (99.286% individual coverage). Positive values mean lower log loss than baseline. This adjustment covers this run, not the many earlier development experiments; repeated fighters also create dependence across events. No interval excludes zero. Accuracy can improve while probability quality worsens, as seen for durability. No feature family is promoted.

Reach–style and layoff are modest research leads. These tests do not identify universal physical thresholds or prove mechanisms.

## 1. Severe cuts, short notice and late-round degradation

**Answer:** We cannot estimate an exponential round-1-to-3 decline, or determine whether takedown defense or resistance to knockouts is affected more, from fight totals and five current-card context facts. Missing weight is not a measurement of dehydration or weight lost: a fighter who makes weight may have cut more severely than one who misses. Replacement status does not establish notice duration.

A combat-sports meta-analysis found small immediate reductions in selected strength/repeated-effort outcomes after rapid weight loss, but no clear overall difference after regain/recovery; results do not supply an MMA late-round penalty [1]. A subsequent review reports heterogeneous effects [2]. Neither establishes exponential decay or a fixed probability haircut.

**Collect:** official weight and allowance, normal pre-cut mass if reliably available, time between weigh-in and bout, opponent-change announcement time, actual notice days, and source availability. For performance collect round minutes, attempted/landed significant strikes for both fighters, takedowns attempted/landed and knockdowns. Report rates per active minute and denominators, not raw totals. Compare linear, spline and exponential-shaped round interactions rather than assuming an exponential function. Model early finishes jointly or with explicit censoring: fighters who reach round 3 are a selected subset. Adjust for opponent ability, division, prior output and fight state. Do not label a knockout as measured physiological “chin durability.”

**Candidate inputs:** missed_weight, pounds_over_allowance, notice_days, unknown flags, prior measured late-round rate slopes and their sample sizes. Same-fight late-round data are in-fight inputs only.

## 2. Age, mileage and division cliffs

**Answer:** No specific cliff has been established. We tested fixed age hinges at 28/32/35/38 separately for men's Flyweight–Lightweight and Light Heavyweight/Heavyweight, plus age-by-observed-minutes and cumulative absorbed-significant-strike proxies, on top of the baseline's opponent/history information. The family worsened eligible-set log loss. These knots are hypotheses, not discovered biological thresholds. Women's divisions and the intervening male divisions require their own analysis; they are not pooled into those two groups.

A 2,229-bout study found winners were younger on average, but did not establish a universal cliff controlling career damage [3]. Our observed minutes, KO losses and received knockdowns are incomplete exposure proxies; they do not measure sparring, non-UFC history, concussion severity or recovery. Fighter survival/retirement selection and opponent quality matter. A proper breakpoint study needs smooth age curves, uncertainty, opponent controls, fighter effects and chronological stability before declaring an age cutoff.

**Candidates implemented:** division-specific age hinges, age × log prior minutes, log observed absorbed-strike total, prior knockdowns absorbed and prior KO/TKO losses.

## 3. Reach/height by opponent style

**Answer:** A small predictive lead exists, but neither offensive jab advantage nor defensive evasion is measured directly. Reach–style features improved eligible log loss from 0.65940 to 0.65826; the interval includes no gain. Features use reach/height differences and reach difference × matchup-average prior takedown-attempt or significant-strike rates. Those continuous rates are style proxies, not labels for elite pressure wrestlers or kickboxers.

The five-year morphology study found little general height/reach differentiation outside particular divisions [3]. A separate study directly examines fight-ending punches and anthropometry [4], but a finish-selected sample cannot establish universal matchup effects. Our totals have no jab, rear-cross, body-kick, distance-pressure or entry-level labels.

**Next:** test reach × opponent historical takedown pressure against reach × striking volume using pre-fight opponent strengths and held-out outcomes, then separate subsequent offense/absorption targets. Technique and pressure annotations are needed to answer the weapon/mechanism question.

## 4. Foul pauses and momentum

**Answer:** Not identifiable from the current data. We found no primary evidence in this search that supplies a reliable UFC foul-pause probability adjustment. Eye injury studies are not eye-poke rest-effect studies: an injury can occur from legal strikes, and outcomes do not isolate the pause [5]. Laboratory fatigue/reaction findings also do not establish an adrenaline crash after a foul [6].

**Collect:** foul type, offender/victim IDs, exact fight clock, pause duration, physician intervention, resumption, preceding damage/output and betting quote timestamps if studying live odds. Estimate state-matched post-pause rates and win/finish hazards. Pause allocation is endogenous to injury and referee judgment; causal claims require much stronger controls. Physiological “adrenaline crash” needs direct measurement, not narrative attribution. Store unknown effects as unknown.

**Candidates:** historical foul rates/recovery summaries with sample sizes for future pre-fight research; actual current-fight pauses belong only in a separate live model.

## 5. Knockdown timing and recovery

**Answer:** Totals identify whether a fighter scored/received a knockdown, not whether it happened in the first 90 seconds or last 30 seconds of round 2. Bout-level associations are saved in `knockdown_bout_associations.csv`; they are not timed conversion rates. A finish may occur much later and cannot automatically be attributed to that knockdown.

**Collect:** knockdown clock, sequence/number, referee response, recovery to standing or effective defense, stoppage clock and finish mechanism. Define “conversion” before analysis (e.g. stoppage within 30 seconds versus eventual finish). Compare competing outcomes—finish, later decision, loss—while accounting for remaining fight time and censoring. A round-2 sample has already survived earlier rounds; naive comparison to round 1 is biased.

**Candidates implemented:** smoothed prior knockdown-scoring-bout finish-win rate and prior knockdown-suffering-bout non-KO/TKO-loss rate, plus exposure counts. The latter is bout survival, not proven neurological recovery. Current-bout counts are used only for descriptive outcomes, never current pre-fight inputs. The durability family did not improve log loss.

## 6. Point deductions and anchoring

**Answer:** No trustworthy rate or anchoring effect can be calculated without deductions and judge-level scorecards. A lower score caused mechanically by subtraction is not evidence of judge bias. First reconstruct raw round scores, deduction instructions and adjusted totals; compare the official decision to the counterfactual arithmetic without the deduction. That identifies mechanical impact only.

For anchoring, study subsequent close rounds with judge/fighter/event effects and independent blinded round ratings where possible. Offender behavior may change after a warning/deduction, so a scoring change alone is not anchoring. Jurisdiction and rule-version metadata are required [7]. Candidate historical discipline features should be normalized by exposure and use only prior bouts.

## 7. Stance mismatch

**Measured:** Southpaws won 765/1,466 mixed southpaw–orthodox decisive development bouts: 52.18%, or +2.18 percentage points relative to 50%. This is unadjusted association, not a causal advantage. Canonical division breakdowns including title bouts are in `stance_canonical_divisions.csv`; current-profile stance and repeated fighters limit inference.

Orthodox-vs-orthodox bouts cannot themselves establish an orthodox style “win rate” above or below 50% when both fighters are counted: one wins and one loses. Use southpaw-versus-orthodox orientation and adjusted fighter ability instead. Earlier MMA research found southpaws overrepresented without a statistically significant overall winning-percentage association [8]. Our added stance indicators did not improve eligible log loss.

No exact rear-cross/body-kick contribution is estimable from available totals. Stance may change during a bout and current profile stance can mislabel older fights. Candidate division × stance and stance-experience features require historically verified stance/technique labels before stronger conclusions.

## 8. Control versus damage and judging

**Answer:** There is no universal number of control seconds that should override effective damage. ABC criteria prioritize effective striking/grappling; merely holding position is insufficient. The 2025 clarification emphasizes the results of effective techniques and treats passive positional control differently from productive offense [9]. Historical commissions may have adopted criteria at different times.

Our totals do not measure cuts, wobbles, submission danger or judge-round scores. The saved subset of decision fighters with more control but fewer significant strikes is descriptive, not a judging threshold. Counting significant strikes is not equivalent to measuring damage. Current-bout totals can explain outcomes retrospectively but would leak the target if inserted into a pre-fight model.

**Candidates tested:** prior control fraction × prior striking/submission rates. No clear gain. Next collect round scorecards and structured effective-damage/grappling labels; learn coefficients chronologically for historical-style features or a separate round-scoring model rather than hand-weighting control.

## 9. First five-round fights

**Answer:** We can measure prior observed scheduled-five-round bouts and minutes fought after minute 15, and identify first observed five-round assignments. We cannot measure fourth/fifth-round accuracy or takedown declines with totals. “First observed” is not necessarily first career five-round bout because collection begins in 2014 and excludes other promotions.

The five-round-experience interaction family did not improve eligible log loss. Saved raw first-versus-experienced win rates are selection-confounded: title/main-event assignment, opponent quality and career stage differ. Time-motion research supports studying pacing by round, but does not supply a validated penalty for a first five-round UFC assignment [10].

**Next:** round-specific attempts/landings and exposure, prior late-round pace with shrinkage, and a scheduled-five-round interaction. Account explicitly for who survives into rounds 4–5; missing late rounds are not zero performance.

## 10. Altitude adaptation

**Answer:** Unavailable in current processed data. Venue geography alone cannot identify a sea-level resident or an altitude-adapted camp. Birthplace/nationality are poor substitutes for current training altitude and arrival timing. A study of 18 MMA athletes examined physiological/performance responses around altitude training, not UFC fight-win penalties by venue [11].

**Collect:** event location/elevation, fighter camp location/elevation at that time, arrival date, documented altitude exposure, travel distance/time-zone change and local/opponent status. Model venue elevation × camp-elevation difference × acclimatization time, with round output/attempt rates as intermediate targets. Compare repeat fighters across venues where possible; geography and matchmaking are confounded. Do not hardcode a Mexico City or Salt Lake City probability deduction.

## 11. Inactivity and age

**Answer:** No critical month threshold has been identified. Tested log layoff, a prespecified 365-day indicator and age × log layoff slightly improved log loss to 0.65898, with an interval spanning no improvement. This supports further smooth-interaction work, not a proven 12-month cliff.

A ringside-physician position statement lists >1 year inactivity among risk-screening criteria at low evidence level; that is not an empirical betting-performance threshold [12]. Layoffs for injury, suspension, pregnancy, contract disputes and deliberate preparation differ. Use known reasons and source dates; absence of a documented reason is unknown, not healthy recovery. Prior activity counts, opponent ability, career stage and age should be considered jointly.

## Additional measured descriptive results

All figures below use the 2014–2024 development cohort and current profile metadata; these are not new prospective estimates.

- In 1,140 fighter-bouts with a scored knockdown, the fighter won 84.65%, won by KO/TKO/submission 70.70%, and won by decision 13.33%. Other outcomes account for the remainder. Both fighters can score knockdowns, so these are fighter-bout observations, not 1,140 necessarily unique bouts. No timing or recovery mechanism is observed.
- Among 874 decision fighter-bouts with more control time but fewer significant strikes, win rate was 43.14%. This is not a control-time threshold and does not measure visible damage.
- First observed scheduled-five-round competitors won 45.28% across 307 fighter-bouts, versus 51.99% across 729 previously exposed fighter-bouts. Opponent selection and incomplete pre-2014 history prevent interpreting this as a fatigue penalty.
- Southpaw-versus-orthodox rates after consolidating title and regular bouts: men's Flyweight 41.94% (93), Bantamweight 43.80% (121), Featherweight 58.27% (139), Lightweight 54.51% (288), Welterweight 55.71% (219), Middleweight 54.50% (211), Light Heavyweight 46.15% (117), Heavyweight 51.61% (93). Women's results are kept separately in the exported table; some groups are very small.

## Priority and deployment boundary

1. Keep reach–style and nonlinear layoff as exploratory candidate families, with profile provenance limitations. No automatic promotion based on small point gains.
2. Collect round-level UFCStats history with a separate normalized `(fight_id, fighter_id, round)` table and reconciliation to totals. Cache availability is the current blocker. This unlocks pacing, late-round defense and first-five-round research, but not sub-round knockdown/foul timing.
3. Build timestamped weigh-in, replacement, injury and venue/camp records. The new research evidence schema preserves when information became available. Do not backfill post-event narratives as if known pre-event.
4. Treat video-timestamped fouls/knockdowns and judge-level scoring as separate, costly annotation projects with operational definitions and inter-rater reliability.
5. Test a small frozen challenger chronologically, then prospectively against both baseline and market. Do not consume October 10 results for selecting today's model. Accuracy gains alone do not establish ROI.

## Primary literature and official rules

[1] [Brechney et al., weight-cutting meta-analysis](https://pubmed.ncbi.nlm.nih.gov/35523423/)
[2] [Martínez-Aranda et al., rapid-weight-loss systematic review](https://pubmed.ncbi.nlm.nih.gov/36982067/)
[3] [Kirk, five-year age/stature/armspan analysis](https://pubmed.ncbi.nlm.nih.gov/37826856/)
[4] [Barley et al., fight-ending punches and anthropometry](https://journals.sagepub.com/doi/10.1177/17479541251338509)
[5] [Nevada MMA eye-injury cohort](https://pubmed.ncbi.nlm.nih.gov/34211265/)
[6] [Acute fatigue and reaction consistency in MMA](https://pubmed.ncbi.nlm.nih.gov/32004350/)
[7] [Official Unified Rules, published by California commission](https://www.dca.ca.gov/csac/forms_pubs/publications/unified_rules_judging_criteria.pdf)
[8] [Southpaw advantage study](https://pubmed.ncbi.nlm.nih.gov/24260301/)
[9] [ABC scoring clarification, July 2025](https://www.abcboxing.com/wp-content/uploads/2025/08/ABC-MMA-Scoring-Criteira-Clarification-7.2025.pdf)
[10] [Time-motion analysis by ending round](https://pubmed.ncbi.nlm.nih.gov/28135226/)
[11] [MMA altitude-training and hypoxic re-exposure study](https://pubmed.ncbi.nlm.nih.gov/33426576/)
[12] [Association of Ringside Physicians risk position statement](https://pubmed.ncbi.nlm.nih.gov/41413937/)

# Rookie profiles, DWCS watchlist and round-history research

## Critical correction: earlier model evidence needs revalidation

Round-source reconciliation identified **3,642 historical fights** where the saved statistics match round one rather than the full fight. The existing parser selected the first body row of its first statistics table; it now sums complete multi-row tables instead. Regression tests cover the failure mode. Direct inspection of original downloaded fight HTML was not possible here, so the exact original page layouts still need an offline cache audit.

Example: Holm–Aldana, 2020-10-03. The saved Holm significant-strike count is 21; the round sum and UFC's official record are 154. Official source: https://statleaders.ufc.com/en/fight?weight_class=WBW

This invalidates treating earlier model/ROI reports, including the preceding signal research, as reliable evidence of performance. It does not prove every prediction was wrong. Existing predictions and paper ledgers remain unchanged for audit. The dashboard shows a critical alert and hides model-based stake suggestions. The legacy prediction script blocks new forecasts until a replacement is rebuilt and validated. Do not simply delete the alert to resume forecasting.

## Data recovered

- 23,964 fighter-round rows covering **4,945 / 6,333 fights (78.1%)**.
- **1,388 fights remain unreconciled**. They are not silently assigned legacy statistics in the new experiment.
- First source: https://github.com/Kairo-Angle/ufc — exact UFCStats fight IDs plus paired normalized fighter names.
- Second source: https://github.com/DanMcInerney/mma-ai — exact event IDs and both fighter IDs, with date/round/time checks.
- Both mirrors derive from UFCStats; their agreement is not independent physiological evidence. 2,477 overlapping fights agreed on round statistics.
- Complete contiguous rounds and ten historical statistics must reconcile to either full totals or round one for both fighters. Ambiguous/mismatched records are rejected and listed in the import reports.
- Reconstructed totals are stored separately in `data/processed/round_reconstructed_totals.parquet`; original files are preserved.
- No paid API requests were used. Source CSVs, hashes and import diagnostics are included for reproduction.

The available local HTML cache contained no matching fight-detail pages. UFCStats direct requests returned a loading/challenge page, so it was not treated as data. The cached-round collector is ready for the larger cache on your computer.

## Model integration and results

Ten new candidate inputs encode differences in prior round-three versus round-one output, absorption, accuracy, takedown defense and control, plus evidence counts. Rates use round exposure; both rounds must last at least four minutes. Estimates shrink toward zero using five prior pseudo-bouts. No current-fight statistics enter that fight's prediction. Same-date results cannot update another same-date input. These are persistence associations among survivors, not causal fatigue or weight-cut estimates.

Rebuilt the baseline from reconstructed statistics. Unreconciled statistics remain missing; all observed bout outcomes still contribute to experience, record and Elo. Compared the same symmetric logistic model with and without round features on 2019–2024 chronological folds. No 2025–2026 outcome was used for fitting or evaluation.

| Population | Fights | Baseline accuracy | Round candidate accuracy | Baseline log loss | Candidate log loss |
|---|---:|---:|---:|---:|---:|
| All | 2,970 | 59.66% | 59.87% | 0.66107 | 0.66136 |
| Both with 2+ prior UFC bouts | 1,902 | 59.41% | 59.31% | 0.65859 | 0.65913 |
| At least one rookie | 1,068 | 60.11% | 60.86% | 0.66549 | 0.66532 |

No population shows a clear log-loss improvement; event-bootstrap intervals adjusted for three population comparisons include zero. The modest rookie accuracy increase is not evidence of profitable betting. Repeated use of development data, partial coverage, current-profile age data and survivor selection remain limitations. The fitted candidate is saved for research only, not promoted.

Authoritative run: `reports/round_research/20261010T222953844185Z`. Earlier runs are retained with superseded notices. Do not compare these results with legacy reports as if both used the same validated inputs.

## Dashboard changes

All locked matchups are visible by default. The optional 2+ bouts filter still works. A fighter with fewer than two observed prior UFC bouts receives a **Rookie** badge next to their name. This describes observed UFC experience, not age or total professional experience. DWCS participation never counts as a UFC bout.

Details include observed UFC wins and decisive streak, finish wins divided by wins, age at the event, height/reach and signed differences from the opponent, sourced professional record/finish breakdown where collected, and DWCS evidence. Unknown career streaks stay unknown; a UFC streak is not presented as a career streak. Current reported career information is explicitly enrichment collected after the lock, not a historical model input. Official profile result badges sometimes conflict with written outcomes; verified local bout outcomes control UFC streaks.

The current card's four rookies are Allen Frye Jr., RJ Harris, Leon Shahbazyan and Otari Tanzilovi. Sourced professional profiles were added for all four. Professional finish rate is distinct from UFC finish rate.

## DWCS scouting

The new tab contains **12 official contract recipients** from Season 10 weeks 1, 8 and 9. This is a selected watchlist, not complete season coverage or a calibrated prospect ranking. It includes finish method/time, record at signing and age where the report actually supplies them. Missing fields remain unknown. No invented talent score or automatic probability bonus is applied.

Useful candidates for deeper scouting include Bilal Hasan (quick DWCS finish, later UFC debut victory reported separately), George Staines (reported unbeaten at signing), and Mateus Soares (young first-round finisher). Competition quality, opposition experience and performance against UFC opposition are still needed before ranking likely long-term success. Roque Conceicao's earlier DWCS loss is retained rather than recording only his successful audition. Reported short notice for Preston LaGrange is a contextual fact, not a numerical handicap.

Sources:
- https://www.ufc.com/news/dana-whites-contender-series-season-10-week-1-results
- https://www.ufc.com/news/dana-whites-contender-series-season-10-week-8-results
- https://www.ufc.com/news/dana-whites-contender-series-season-10-week-9-results
- https://www.ufc.com/news/welcome-ufc-dwcs-season-10-week-9
- https://www.ufc.com/athlete/bilal-hasan
- https://www.ufc.com/athlete/allen-frye-jr
- https://www.ufc.com/athlete/rj-harris
- https://www.ufc.com/athlete/leon-shahbazyan
- https://www.ufc.com/athlete/otari-tanzilovi

DWCS/career rows are not backfilled into historical model training: the current reports cannot establish what was available before those old bouts. Training a prospect model requires a representative historical cohort including unsuccessful auditions and later UFC outcomes with fixed follow-up windows. Signing-only data creates selection bias.

## Reproduction and remaining work

From the project directory in PowerShell:

```powershell
$env:PYTHONPATH = "src"
python scripts/import_round_history.py
python scripts/import_additional_rounds.py
python scripts/research_round_features.py
```

To recover additional official rounds from your existing local cache without network requests:

```powershell
python scripts/collect_cached_rounds.py
```

Optional `--fetch --limit 20` downloads up to a small batch of missing pages with delays and timeouts; it does not bypass loading/challenge pages. Existing validated rows are preserved. Re-run the research after improving coverage. A full reliable replacement requires completing the source audit, reconstructing all training inputs, revalidating calibration and ROI, then starting a new frozen prospective cohort. Existing prospective locks must not be rewritten.

Start the updated dashboard normally:

```powershell
python -m uvicorn ufc_predictor.api.app:app --host 127.0.0.1 --port 8000
```

The local UI is at http://127.0.0.1:8000. Stop with Ctrl+C. Docker is optional. If using the existing Compose setup, rebuild with `docker compose up -d --build` after applying the updated project files.

Still missing for the more ambitious hypotheses: timestamped weight-cut magnitude, comprehensive notice/injury histories, arrival/camp altitude, foul-pause clocks, knockdown timestamps and judge-round scorecards. No numeric model adjustments for these were invented.

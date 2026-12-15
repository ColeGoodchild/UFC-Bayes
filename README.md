> Dashboard update: the October 17 card is loaded. See [one-command refresh and daily Windows automation](DASHBOARD_UPDATES.md).

> Updated 2026-10-11: see [audit, calibration and ROI results](AUDIT_CALIBRATION_ROI_RESULTS.md). Corrected CSVs are in `data/notebook`; legacy model statistics are superseded.

> **Data integrity correction:** Round-level reconciliation found legacy round-one statistics labeled as fight totals. Earlier metrics and ROI claims require revalidation. See `ROOKIE_AND_ROUND_DATA_UPDATE.md` and `reports/data_integrity_alert.json`.

# UFC Fight Predictor

Leakage-safe, time-aware ML system for UFC fight prediction.

V1:
- UFCStats ingestion
- raw/normalized data separation
- as-of historical feature reconstruction
- matchup difference features
- chronological walk-forward evaluation
- logistic regression, random forest, histogram gradient boosting, XGBoost
- accuracy, ROC-AUC, log loss, Brier score

Core rule: for a fight on date D, every feature must be computable from information available strictly before D.

Quick start:
    python -m venv .venv
    pip install -r requirements.txt
    python scripts/bootstrap_ufcstats.py --start-year 2010 --end-year 2026

Start with a limited year range while validating the parser. Do not train until normalized fight data has been inspected.

Planned V2: PostgreSQL, Parquet/S3 snapshots, Elo/Glicko, rankings, odds/market movement, calibration, MLflow, Docker, AWS scheduled retraining.

## Normalized UFCStats bootstrap

From the project directory:

```bash
python -m pip install -r requirements.txt
# macOS/Linux
export PYTHONPATH=src
# Windows PowerShell: $env:PYTHONPATH = "src"
python scripts/bootstrap_ufcstats.py --start-year 2025 --end-year 2026 --max-events 2
```

Outputs: `data/processed/{events,fighters,fights,fight_stats,fighter_attributes}.{csv,parquet}` and `reports/data_quality.json`.
Load a table with `pd.read_parquet("data/processed/fights.parquet")`.
Start with two events and inspect the report before a full bootstrap. Remove
`--max-events` to process the selected years. Raw HTML is cached; rerunning
reuses successful downloads. `--offline` reparses only cached pages. Delete
selected cache files to refresh corrected source pages. Outputs represent the
selected run, not an append to prior tables. Requests are spaced at least
1.5 seconds apart and network failures are retried three times.

Attributes include retrieval timestamps. Current fighter career aggregate
statistics are deliberately excluded from historical model inputs. Height,
reach, stance and DOB snapshots are not proof of historical availability;
review these before using them as pre-fight features. Missing counts remain
missing. Only fight totals are exported; per-round breakdowns are not yet
exported. Unrecognized duration formats remain missing rather than assuming
five-minute rounds. Draws and no contests retain separate outcome labels.

The parser tests use synthetic HTML fixtures. Live source compatibility still
requires a successful small scrape; synthetic fixtures are not real fight data.

### Unexpected index or browser challenge

HTTP 200 does not guarantee a data page. The bootstrap now validates page
structure before caching, ignores invalid old cache entries during online runs,
and saves rejected responses as `data/raw/rejected_response.html`. A browser
challenge requires resolving source access; this script does not execute or
bypass challenges. Open the requested URL in your browser to diagnose access.
Use `--refresh` to refetch valid cached pages; it cannot be combined with
`--offline`. If reporting a failure, include the new error and the title/text
of the rejected response (no cookies or credentials).


### Browser transport (Windows PowerShell)

```powershell
python -m pip install playwright
python -m playwright install chromium
$env:PYTHONPATH = "src"
python scripts/bootstrap_ufcstats.py --browser --start-year 2025 --end-year 2026 --max-events 2
```

A visible Chromium window opens with an isolated temporary session. Keep it
open until the run finishes. Pages can execute their normal JavaScript; any
manual check can be completed in this window. The loader waits up to 60 seconds
for recognizable UFCStats content and stops with a saved diagnostic if access
remains blocked. It does not use stealth options or copy cookies from your
personal browser. Success in ordinary Chrome does not guarantee access from
this browser. Valid cache files and the existing parser are reused. Browser
transport has not been verified against the live site in the hosted environment.

## Pre-fight feature dataset

```powershell
$env:PYTHONPATH = "src"
python scripts/build_dataset.py
```

This builds `pre_fight_snapshots.parquet`, `matchup_dataset.parquet`,
`matchup_dataset.csv`, and `reports/feature_quality.json` from normalized
Parquet inputs. Profiles are frozen before each date; fights on that date never
inform each other. History includes draws and no contests, but binary model
rows include only decisive outcomes. Win-rate denominators include decisive
fights only. Statistics require complete paired totals and valid duration;
zero attempts produce missing accuracy rather than zero accuracy.

Use the explicit `feature_columns` in the report for numeric model inputs.
Identifiers and dates are metadata. Weight-class encoding can be added within
training folds. Missing values must be imputed within training folds only.
Current fighter attributes are excluded by default. Counts refer to observed
history, not full career history. The uploaded dataset begins in February 2014,
so early profiles are incomplete; Elo starts at 1500 and uses K=32. Do not
interpret a first observed fighter as necessarily making a UFC debut.

The primary supported feature pipeline is now `features/asof.py`; older
`historical.py` and `matchup.py` remain legacy scaffold modules.


## Chronological model benchmark

Run `python scripts/train_models.py` with `PYTHONPATH=src` to reproduce the
fixed baseline walk-forward evaluation. It scores 2019–2024 only; 2025 onward
is reserved. Reports contain fold metrics, pooled metrics with event-bootstrap
intervals, and per-fight validation probabilities. See `reports/baseline_results.md`.
XGBoost runs only if installed. No calibration or model tuning is performed.

Reproduce the validation-only audit with `python scripts/audit_features.py`.
Reports include experience groups, redundancy, controlled logistic ablations,
and paired event-bootstrap intervals. Export the source index for coverage
diagnosis using `python scripts/export_cached_index.py`; it creates
`data/raw/events_index.html` from the existing cache without network access.


For an incomplete cached index, use `--browser --refresh-index`. Only the index
is refetched; valid detail pages remain cached. The loader now waits for the
browser load event, and the bootstrap stops before overwriting exports when
the oldest index year is later than the requested start year. This detects a
missing year boundary; it is not proof of completeness within the oldest year.
Refreshing may not resolve source-side truncation. No baseline is rerun until
coverage is inspected.

## Age and rolling-window experiment

Run `python scripts/experiment_rolling.py` with `PYTHONPATH=src` to reproduce
validation-only comparisons. It builds `development_rolling_dataset.parquet`
from fights before 2025 and writes rolling results, per-year metrics, validation
predictions and exact feature lists in `reports/rolling_config.json`. See
`reports/rolling_results.md` for findings and DOB assumptions. This experiment
does not replace the original matchup dataset or score the final holdout.

Reproduce chronological calibration with `python scripts/calibrate_model.py`.
It fits Platt and isotonic calibration only on earlier out-of-sample years and
evaluates 2020–2024. See `reports/calibration_results.md`; the raw age model
currently performs best. No final-holdout outcomes are scored.

## Frozen final evaluation

`reports/final_holdout.json` and `final_holdout.md` contain the one-time final
2025–2026 evaluation. This period is now scored and must not be represented as
untouched after further tuning. `models/frozen_age_logistic.joblib` stores the
frozen pre-2025 model and feature ordering. `evaluate_holdout.py` refuses to
overwrite existing final results. Further iterations require a fresh future
assessment period. No betting ROI has been evaluated.

## Historical odds import and simulation

`data/templates/historical_odds_template.csv` defines the required paired
moneyline schema. A/B must match the canonical fighter ordering in `fights`;
use fight IDs, not unverified name matching. Both side prices must come from
the same bookmaker snapshot. Provider data needs a reviewed mapping before
this importer can be used. The schema validates time cutoffs but cannot prove
that timestamps or prices supplied by a provider are authentic.

Run `python scripts/backtest_odds.py PATH_TO_ODDS.csv` with `PYTHONPATH=src`.
The script rejects future snapshots, same-event-day decisions (exact start
 times are unavailable), unknown IDs and duplicate snapshots. It uses the
latest available quote per bookmaker and one fixed decision timestamp per
fight. It removes margin by proportional normalization for market comparisons;
expected return uses actual quoted decimal odds. At most one simulated flat
one-unit bet per fight is selected when expected return is at least 5%.
No real betting action is performed. Empty template input is rejected, and
no ROI result has been produced without historical odds.

The 2025–2026 labels have already been evaluated; any betting study on them is
exploratory. A fresh profitability claim requires a locked strategy evaluated
on new future events with captured prices and prediction timestamps.

## Free exploratory market comparison

`python scripts/compare_free_odds.py` joins public historical odds from
https://github.com/jansen88/ufc-data (data/odds_raw.csv; source betmma.tips)
to canonical fights using exact event date and normalized paired names. No
fuzzy joins are guessed. The downloaded file ends December 16, 2023.
Its timestamp denotes extraction, not known quote availability, so it does
not enter the strict timestamp-validated betting importer. No ROI is calculated.

There are 3,616 source odds matches to fight IDs, with 1,896 overlapping the
age-model 2019–2023 validation predictions. On this identical subset:
model accuracy 60.60%, log loss 0.6570, Brier 0.2322; indicative market accuracy
66.61%, log loss 0.6117, Brier 0.2118. This does not compare against the 2025–2026
holdout, and does not establish profitable tradeable disagreement. Source
prices may be aggregate quotes rather than same-book executable prices.
Outputs: free_odds_summary.json, free_odds_comparison.csv, and unmatched rows.

## Free-plan Odds API collection

Set ODDS_API_KEY in the same terminal and run
`python scripts/collect_odds_api.py`. This one-shot collector requests current
MMA h2h decimal odds for the US region; it performs no automatic retries or
historical calls. JSON/CSV snapshots go to `data/odds_api/`, with retrieval time,
provider market-update times, event IDs, commence times, and quota headers.
The key is never printed or stored in snapshots. Errors suppress request URLs.

Inspect quota headers before choosing any recurring collection frequency.
Provider MMA listings may contain non-UFC bouts; provider home/away ordering
must be matched explicitly to UFCStats A/B fighter IDs. No predictions, joins,
automation or betting actions occur in this collector. Future inference needs
an upcoming-card parser and refreshed fighter histories before prediction
snapshots can be locked. Save each prediction timestamp alongside collected
prices; an old frozen model trained through 2024 is a benchmark, not an
up-to-date production recommendation.

## First verified-card prediction snapshot

`python scripts/predict_verified_card.py` scores only the reviewed October 10
card and creates timestamped `reports/live_predictions` outputs. Model weights
remain frozen through 2024, and historical inputs update through October 3,
2026. Home is assigned to model A; no odds enter model inputs. All 12 pairs
are scored, with 81 bookmaker comparisons. Median margin-normalized market
probabilities are descriptive, not executable consolidated odds.

**Order sensitivity found:** complementing predictions with fighter order
reversed changes probabilities by 5.6–15.1 percentage points. A/B source ordering
has materially influenced this candidate; provider home/away does not preserve
that convention. These predictions are diagnostic, not actionable betting edges.
Fix orientation invariance using training-only symmetric augmentation or a
constrained model, then evaluate on development data and a fresh future period.
Do not reclassify the already scored holdout as untouched.

## Order-consistent candidate

`train_symmetric.py` uses difference features including age difference, with
training-fold-only sign/complement augmentation, zero imputation, no centering
and zero intercept. This enforces p(x)+p(-x)=1. On 2019–2024 development data:
58.59% accuracy, log loss 0.6636, Brier 0.2354, AUC 0.6227. It performs worse
than the original age model on development data but removes order dependence.
The old final holdout is not rescored and its metrics do not describe this
new candidate. `predict_verified_card.py --symmetric` saves a separate upcoming
snapshot with model identity and exactly complementary swapped probabilities.
Original predictions and frozen model remain preserved. No bets are placed.

## Prospective locked evaluation

`prospective_evaluation.py lock SNAPSHOT_DIRECTORY` preserves prediction and
odds bytes under a SHA-256 lock ID; reruns verify the same content. This is a
local integrity check, not a third-party timestamp attestation. The October 10
symmetric snapshot is locked with all 12 predictions. A blank result template
is included. No future outcome is filled in.

After the event, populate provider_event_id, result (home/away/draw/no_contest/
cancelled), result_observed_at, and result_source_url with verified results.
Run `prospective_evaluation.py score LOCK_DIRECTORY RESULTS_CSV`. It rejects
unknown/duplicate IDs, missing sources and pre-event result timestamps, verifies
locked prediction bytes, and writes timestamped scoring reports. All decisive
fights are scored; cancelled/nonbinary fights are counted separately. Partial
reports identify pending fights. A source URL field records provenance but is
not itself automated independent verification. No scheduled task or automatic
result collection has been configured. No real bets or ROI are inferred.

## Dashboard API (local prototype)

Install requirements and run with PYTHONPATH=src:
`python -m uvicorn ufc_predictor.api.app:app --host 127.0.0.1 --port 8000`.
Interactive API docs: http://127.0.0.1:8000/docs.
Endpoints: /health, /api/cards, /api/cards/{card_id}, /api/cards/{card_id}/odds,
/api/cards/{card_id}/evaluation, /api/models. Only read operations are exposed.
Stored locked artifacts are hash-verified before being returned. API responses show
snapshot ages and separate model training cutoff from updated histories.
This is a local, unauthenticated prototype; do not expose it publicly without
adding the access controls in ROADMAP.md. The integrated dashboard is available locally at the root URL. No cloud
deployment has been created yet. No API key is required to read existing snapshot data.

## Reusable live pipeline

`run_live_pipeline.py --card-csv REVIEWED_CARD.csv --snapshot ODDS.json
--aliases REVIEWED_ALIASES.json` verifies input freshness, matches by canonical
fighter pair, generates symmetric predictions and locks a new timestamped run.
Alternative card inputs: `--event-html FILE --event-url UFCSTATS_EVENT_URL`, or
`--fetch-card UFCSTATS_EVENT_URL` to fetch the official upcoming card through a
visible browser and retain HTML. Only UFCStats event URLs are accepted for
browser fetching. The browser fetch path is not live-tested in this environment.

Tested local run: 12/12 verified fights, 81 quotes, 41 unrelated provider
listings excluded. Provider ordering is independently mapped to canonical IDs.
The run report distinguishes full verified-card size from matched coverage.
Snapshots older than 24 hours, histories older than 14 days, past cards, new
fighter identities and duplicate bookings require resolution before prediction.

Completed-history refresh and odds collection remain separate existing commands;
this runner does not silently make paid/history API calls or schedule requests.
New fighter profiles still require ingestion. Prediction locks are append-only
snapshots: use a predeclared cutoff/earliest lock for prospective scoring and
never select whichever snapshot performs best after observing results. The
original Oct 8 lock is retained as the initial benchmark.

## Post-event reconciliation

After refreshing completed UFCStats data, run
`reconcile_results.py LOCK_DIRECTORY --score`. It maps normalized completed
fights to locked provider IDs using exact event date and both canonical fighter
IDs, independent of corner order. It records source fight URLs and observation
time, writes a timestamped reconciliation report, and calls the locked scorer
only when verified outcomes exist. An absent fight remains pending; absence
is not proof of cancellation. Draws and no contests retain separate labels.

The runner refuses before the event-date UTC day has ended. This was verified
against the real upcoming Oct 10 lock: no results or scores were written.
Synthetic fixtures test winner mapping and NC handling; they are not live
results. Source dataset refresh remains an explicit step and no background
schedule has been enabled. Source URLs record provenance; manually supplied
or modified datasets are not independently authenticated by the runner.

## Dashboard interface

The integrated Octagon Atlas interface opens at http://127.0.0.1:8000.
It includes saved-card selection, searchable matchup probabilities, bookmaker
quote details, observed fight counts, separate model evidence, and data/result
status. Recorded odds are snapshots, not live prices. No API key is sent to the
browser. No JavaScript build step is required.

From the project directory in Windows PowerShell:

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH = "src"
python -m uvicorn ufc_predictor.api.app:app --host 127.0.0.1 --port 8000
```

Keep this terminal open while using the dashboard; Ctrl+C stops the server.
API and frontend data integration are tested. The user confirmed that the local
dashboard opens and runs correctly. Automated screenshot review was unavailable
in the build environment; systematic mobile/accessibility review remains a
launch check.

## Durable local database

The dashboard now serves an append-only SQLite ledger at
`reports/dashboard.sqlite3`. Existing immutable reports are imported at server
startup. Repeat imports do not duplicate cards, fighters, predictions or quotes.
The prediction locking and scoring CLI also synchronizes the database after
successful writes, so a running dashboard sees new records on its next request.
Manually generated reconciliation reports can be imported explicitly.

The database stores canonical fighter identities, provenance-scoped events,
model hashes/training cutoffs, prediction snapshots, bookmaker quote rows,
versioned reconciliation outcomes, scores, and model evidence reports. Raw CSV
and manifest bytes are retained and hash-checked on reads. SQL triggers reject
updates/deletes; changed source locks or same-name result files fail import.
Imports are transactional. Do not edit the ledger by hand.

With `PYTHONPATH=src` set, use:

```powershell
python scripts/manage_database.py status
python scripts/manage_database.py import
python scripts/manage_database.py backup backups/ledger-backup.sqlite3
```

Backups use SQLite's consistent backup API and refuse an existing destination.
To test a restore or select another database before starting the server:

```powershell
$env:UFC_DATABASE_PATH = "backups/ledger-backup.sqlite3"
python -m uvicorn ufc_predictor.api.app:app --host 127.0.0.1 --port 8000
```

Use the same environment variable for prediction/scoring/import commands.
Startup imports any new local report files into the selected ledger. A restored
ledger also works when the report folder is absent. Keep model binaries, raw
odds snapshots and source datasets backed up separately: the ledger preserves
locked prediction evidence, not every training or collection artifact.

This is the local foundation of roadmap stage 5. PostgreSQL, S3 storage,
cloud migrations, automatic backups and cloud deployment remain pending.
No odds requests or API credits are consumed by database import or dashboard
reads. Reconciliation imports retain recorded provenance; they do not
independently authenticate source URLs or recompute supplied scoring reports.

## Collection operations and quota controls

`collect_odds_api.py` now records collection runs and every reserved network
attempt in `data/odds_api/collection.sqlite3`. Its default policy is 100 attempts
per UTC calendar month, four per UTC day, a six-hour cooldown between run starts,
and a 50-credit provider reserve. Only one supported region and current `h2h`
odds are requested. Historical odds endpoints are not used.

```powershell
python scripts/collect_odds_api.py --status
python scripts/collect_odds_api.py
```

`--status` makes no API request and does not require the API key. It seeds its
conservative remaining-credit estimate from the latest saved snapshot headers.
`ODDS_API_KEY` remains an environment variable. Request URLs, response error
bodies, API keys and arbitrary exception text are excluded from run logs.
The dashboard Data & results page includes collection status and recent runs.
Reload the page to refresh operational status.

Automatic retries are off by default. For explicitly bounded retries:

```powershell
python scripts/collect_odds_api.py --max-attempts 2
```

Only HTTP 429/502/503/504 responses qualify. Every retry reserves another local
credit, rechecks the budget and obeys Retry-After only when its wait is at most
15 seconds (two seconds if the header is absent). Network errors/timeouts,
authentication errors, invalid JSON and other HTTP statuses stop without retry.
The collector does not follow redirects. Failed or interrupted attempts retain
their reservations because provider charging may be uncertain. A persisted
five-minute lease blocks concurrent runs; an expired run becomes interrupted
when the next eligible run begins. After interruption, inspect status and saved
files before another collection; the cooldown still applies.

The budget covers calls made through this local collector and database. Calls
from another computer, another output folder, or another tool are not tracked;
provider response headers remain the account-level evidence. Do not delete the
operations ledger or switch output directories to evade limits. A stale provider
estimate is not a live quota check; a low estimate may conservatively block
collection until new quota evidence is available. Existing pre-ledger calls are
represented in provider headers, not counted as new local attempts. No billing
upgrade is performed. The ledger is not a replacement for the provider account
portal. Scheduled collection, automatic alerts and background jobs remain off.

Provider reference: https://the-odds-api.com/liveapi/guides/v4/ . The one-region,
one-market current-odds request costs one credit; the free plan currently lists
500 credits/month. Policy limits are intentionally lower than that allowance.

## Docker staging package

Dockerfile and compose.yaml package the dashboard with pinned dashboard-only
requirements, a non-root process, loopback-only host port, read-only application
filesystem, persistent state volume, health probe and rotating logs. No API key
is copied or supplied. The host collection/research workflow remains separate.

```powershell
docker compose up -d --build
python scripts/smoke_dashboard.py
```

See deployment/LOCAL_STAGING.md for prerequisites, persistence, backups,
diagnostics and the exact validation boundary. Docker was unavailable in the
build environment, so the image build/container checks are pending. Real HTTP
and restart checks passed using the container state-directory configuration.
The full smoke script uses only Python's standard library. No cloud app has
been published and no provider requests are made by staging checks.

## Research-first priority: cloud and productization paused

The user requires credible positive-return evidence before deployment or
productization. Model accuracy is not betting profitability. Nothing in the
Docker instructions or earlier roadmap authorizes deployment under this gate.

`diagnose_models.py` creates a timestamped research report on the 2019–2024
chronological development folds, with fixed symmetric logistic/regularized/
rolling/boosted candidates, previous-year-only nested selection, Elo reference,
paired event-bootstrap log-loss intervals, calibration and subgroup diagnostics.
It refuses data from 2025 onward, preserves the original holdout, and does not
replace the live model. Candidate definitions, dataset/code hashes and package
versions are retained. This is development research, not a fresh holdout.

```powershell
python scripts/diagnose_models.py
python scripts/paper_evaluation.py lock
python scripts/paper_evaluation.py cohort
```

The paper protocol uses only DraftKings recorded prices, a 5% model expected
return threshold, one unit per selected fight, one side per fight, and the
first available prediction lock for an event. Choice of DraftKings is a fixed
paper comparison source, not a claim that the user can transact there. Missing
bookmaker coverage is explicit. The initial Oct 10 card has 8 selections from
12 covered fights. The protocol was registered after the saved quotes were
captured, but before event outcomes; prices could already have changed.
No quote is represented as executable at registration or as an actual bet.

After the event and a completed-data refresh, use the existing reconciliation
runner to obtain verified_results.csv, then:

```powershell
python scripts/paper_evaluation.py score PAPER_LOCK_DIRECTORY VERIFIED_RESULTS.csv
python scripts/paper_evaluation.py cohort
```

Scoring refuses until the event-date UTC day ends. It validates IDs, outcome
labels, observation times and recorded UFCStats source URLs. It uses embedded
hash-verified prediction evidence, writes new timestamped scores, and reports
pending/void separately. Raw and 2%-net-payout-stressed returns use settled
nonvoid stake as denominator. Draw/NC/cancellation are void under the paper
rule; actual bookmaker settlement rules and executed prices are not verified.
Cohort reports recompute saved outcome evidence and cluster uncertainty by
event. The current return is undefined: all selections are still pending.

The primary review protocol is saved before outcomes in
reports/paper_evaluation/primary_review_protocol.json with a hash sidecar. It
sets the first 30 chronologically registered cards as the primary horizon,
including zero-selection cards, and requires at least 100 settled selections.
Raw and stressed paper ROI must both be positive with event-bootstrap 95%
lower bounds above zero, with provenance/execution assumptions reviewed.
These are review criteria, not a guarantee of statistical power or automatic
permission to deploy. Interim reports are descriptive; do not extend the same
primary test until it looks profitable. A new model/rule needs a separate
future cohort. Existing paper cohorts reject silent rule/model changes.
A local hash is an integrity check, not an externally trusted timestamp.

See MODEL_RESEARCH.md for the actual findings and next research priorities.

### Opponent-adjusted and symmetry-preserving calibration experiment

```powershell
python scripts/experiment_opponent_adjusted.py
```

This builds encounter-time opponent strength and striking/takedown residual
features from earlier event dates only. Opponent rate references require at
least 15 prior observed statistical minutes; missing coverage is reported.
It compares raw baseline, raw adjusted, calibrated baseline/adjusted, and nested
candidate selection on identical 2019–2024 development folds. A nonnegative
logit slope without intercept preserves swapped probability complements.
Calibration and candidate selection use separate earlier-year windows; neither
sees outer-year labels. Timestamped reports retain predictions, fold metrics,
feature coverage, source/code hashes and library versions. No model is saved
or promoted by this experiment. The original holdout and fixed future paper
strategy remain intact. All candidates in this round failed to improve pooled
log loss over the current baseline; this is not positive-return evidence.

### Sparse-history shrinkage experiment

```powershell
python scripts/experiment_shrinkage.py
```

This reuses the latest opponent-adjusted research profiles and compares fixed
three- and ten-observation shrinkage strengths, with/without adjusted residuals,
against the current baseline on identical chronological development folds.
Training-only common priors, side-wise missing handling and odd missingness
indicators preserve fighter-order consistency. Priors and source/code hashes are
retained; nested candidate selection uses only the preceding year. It does not
train/save a replacement live model or change the fixed future paper cohort.
The three-observation variant has a modest pooled point improvement, but its
uncertainty interval spans zero. This is not a demonstrated betting return.
Next research should separate missing handling from shrinkage in an ablation.

### Missing-data versus shrinkage ablation

```powershell
python scripts/experiment_missingness_ablation.py
```

Eight fixed treatments separately toggle shrinkage, side-wise prior filling and
odd missingness indicators. Original missing differences are retained when
side filling is off, so the imputer reproduces the original missing-data policy.
Zero strength disables shrinkage without divide-by-zero at zero exposure.
All priors are fitted only on training-year rows. Reports retain candidate/fold
metrics, prior-year nested choices, paired contrast intervals and source hashes.
Nominal Bonferroni-adjusted percentile bootstrap intervals for eight contrasts
are reported alongside unadjusted intervals; all corrected intervals span zero.
Point estimates suggest shrinkage drives the modest gain, not filling alone.
No model is promoted and no betting/profitability claim follows from this.
A separate future shadow comparison is the next meaningful validation step.

### Independent prospective shadow study

The registered baseline-versus-shrinkage study and first 12 paired forecasts live in `reports/shadow_evaluation/baseline_shrink3_v1`. The original paper-return strategy is unchanged. `scripts/register_shadow_study.py` refuses to overwrite registration; `scripts/lock_shadow_card.py` uses the reviewed upcoming card and refuses duplicate or past-date locks. Future reviewed cards must be locked before their event day. Paired scoring is available through `scripts/shadow_evaluation.py`; collection and future scoring are not automatically scheduled.

### Paired prospective scoring

`python scripts/shadow_evaluation.py status` verifies the study and reports pending outcomes, paired metrics, and progress toward the first 30 cards / 100 decisive outcomes. Interim comparisons are descriptive; the primary event-bootstrap interval is withheld until all 30 cards reconcile. Extra cards do not extend the primary horizon. Predictive improvement does not demonstrate positive return.

An empty `outcomes_template.csv` is provided alongside the first October 10 card. Each submitted result needs its locked provider and fighter IDs, `result` (`home`, `away`, `draw`, `no_contest`, or `cancelled`), a timezone-aware post-event `result_observed_at`, and a UFCStats fight URL (official UFC news URL allowed for cancellations). Missing outcomes should be omitted from submissions, remaining pending; do not submit empty template rows as results. The scorer cannot independently authenticate a source URL.

After verified outcomes arrive:

```bash
python scripts/shadow_evaluation.py score reports/shadow_evaluation/baseline_shrink3_v1/2026-10-10 results.csv
python scripts/shadow_evaluation.py status
```

Scores append timestamped, hashed evidence snapshots. Each new submission must retain earlier recorded outcomes; conflicting outcomes require separate adjudication. The report checks hashes and recomputes metrics from retained results. No outcome collection or future scoring is scheduled automatically. The original paper-return evaluator and ledger are separate.

### Updated forest research and event readiness

`python scripts/experiment_symmetric_forest.py` compares fixed forests, nonlinear logistic and a fixed equal blend against current logistic/shrinkage on development-only chronological folds. It never overwrites live models or prospective locks. `python scripts/audit_pre_event.py` verifies the October 10 frozen evidence, reports sparse-history/model-disagreement flags and lists outstanding real-world checks. It does not fetch final weigh-ins or new odds. See BENCHMARK_REVIEW.md for source-backed comparisons with reported high-sixties models and remaining hypotheses.

### Richer record experiments and striking coverage

`python scripts/experiment_record_features.py` runs fixed development-only comparisons for decisive streaks and separate KO/submission/decision histories. New features have not improved probability log loss and are not used by live models.

The fight parser now extracts optional significant-strike target/position totals when the HTML contains them. `python scripts/extract_striking_cache.py` extracts those totals from local cached fight pages, records source hashes and reports missing coverage without network requests or overwriting processed datasets. `--cache PATH` selects an existing local cache. This workspace currently has no fight HTML pages; no striking-position model performance is claimed.

### Fixed bookmaker reference

`python scripts/market_benchmark.py status reports/shadow_evaluation/baseline_shrink3_v1/2026-10-10` verifies and reports the separately locked DraftKings no-vig reference. It covers the same 12 fights using original saved quotes. After shadow outcomes are scored, it compares all three probability forecasts on exactly the same covered decisive rows. Missing results remain pending. Market metrics are descriptive; the original primary model comparison and paper-return strategy are unchanged. Benchmark registration refuses overwrites, mismatched identities, quotes collected after model forecasts, and stale prices.

### Selective prediction view

The dashboard defaults to both fighters having at least two observed prior UFC bouts. Its confidence selector filters by the probability of whichever fighter is favored; displayed home probabilities remain labeled explicitly. Coverage shows visible / archived matchups. Turning the filter off restores the full archive; it does not change original paper or shadow evaluation coverage.

`python scripts/experiment_selective_predictions.py` compares filtering versus eligible-only training and tests KO/submission percentages plus streaks on chronological development folds. `python scripts/eligible_shortlist.py --minimum-probability .65 --minimum-quoted-ev .05` creates a separate illustrative view using saved prices. These parameters are user-specified filters, not an optimized or validated betting strategy. Historical selective accuracy does not establish ROI. See SELECTIVE_EVALUATION.md for results and definitions.

### Conditional selective ROI

`python scripts/backtest_selective_roi.py` reproduces the exact >=70% / both-two-prior subset using the existing free price archive. It stakes $10 per positive quoted-EV favorite and exports a complete coverage audit and wager/event/year ledgers. Its +13.28% ROI is hypothetical and incomplete: 81 of 220 confidence-qualified fights lack prices; archived quote timing and same-book execution are unverified. The event-bootstrap interval crosses zero. See RETROSPECTIVE_ROI.md. No current odds are substituted for old prices and no post-event scrape timestamp is relabeled pre-event. Variable sizing is compared once only when the full flat-stake simulation is nonpositive; no adaptive search or live betting.

Broader all-history-eligible flat/Kelly comparisons and the prospective evidence, contextual explanations and prediction-market plan: see `ALL_ELIGIBLE_ROI_AND_INSIGHTS.md`. Reproduce with `PYTHONPATH=src python scripts/backtest_all_eligible_roi.py`. Historical positive point estimates remain unverified; deployment stays paused.

Fight Details now includes sourced descriptive UFC-history evidence (observed decisive streaks and recent KO/submission wins), with unknown weigh-in/notice/injury information shown explicitly. Evidence is stored separately under `reports/fight_insights`, hash-checked by `/api/cards/{card_id}/insights`, and never changes locked probabilities. Generate missing sidecars with `PYTHONPATH=src python scripts/build_fight_insights.py`; existing evidence is preserved. Data & results now shows the frozen prospective paper cohort status via `/api/paper-evaluation`. No LLM/API call or paid service is required for this factual first layer.

For the hardened settlement workflow, readiness diagnostics and optional receipt cash accounting, see `ROI_OPERATING_GUIDE.md`. Run `scripts/audit_roi_readiness.py` to report what is verified and what remains missing; it makes no external requests.

User-confirmed research settings: New York, DraftKings/FanDuel, paper-only, $1,000 hypothetical bankroll. See `config/paper_research_preferences.json` and `PAPER_RECOMMENDATION_PLAN.md`. The future strategy is a draft; existing frozen cohorts remain unchanged.

The nine-scenario probability/price stress test is documented in `POLICY_SENSITIVITY_RESULTS.md`; reproduce with `PYTHONPATH=src python scripts/test_policy_sensitivity.py`. Moderate stress removes the apparent historical flat edge and makes quarter-Kelly returns negative. The future candidate remains experimental and unenrolled.

Kelly exposure diagnostics: `KELLY_EXPOSURE_DIAGNOSIS.md`. Large model/market disagreement shows repeated conditional overprediction; scripts preserve original forecasts and report fixed exposure, probability, EV, disagreement and year groups. This motivates a separately tested market-informed challenger, not an automatically validated disagreement filter.

Market-informed chronological comparison: `MARKET_BLEND_RESULTS.md`. The blend improves baseline probability quality, but incremental value beyond market odds is uncertain. An underround-price audit and stressed rerun prevent interpreting positive archive returns as proven executable profitability. Existing prospective studies remain unchanged.

Fight-day context pipeline and October 10 reaffirmation: see `FIGHT_DAY_RUNBOOK.md`. Sourced weight/replacement flags now appear in Fight Details, and stale prices prevent new recommendations. The local dashboard needs no Docker; Docker users must rebuild to import changed code/reports.

For repeatable fighter-identity matching and the fresh October 10 DraftKings/FanDuel paper comparison, see `MATCHING_ODDS_GUIDE.md`. Run `scripts/match_fight_day_odds.py --snapshot PATH`; it validates timestamps and named outcomes, handles reversed provider ordering, saves matching audits, and exposes a separately labeled comparison in Fight Details.

Eleven predictive-signal research questions, primary sources, seven chronological feature-family ablations and collection requirements: `PREDICTIVE_SIGNAL_RESEARCH.md`. Reproduce with `scripts/research_signal_hypotheses.py` and `scripts/describe_signal_hypotheses.py`. No candidate showed a clear adjusted-interval log-loss gain, and no live model changed. Timestamped collection contract: `data/templates/research_evidence.schema.json`.

## Detailed round research (October 11, 2026)

See [DETAILED_ROUND_RESEARCH.md](DETAILED_ROUND_RESEARCH.md) for both-table collection, coverage gaps, chronological model comparisons, CSV exports and feature-selection notebook. Direct UFCStats access was unavailable in this run; recovered source snapshots are labeled and experimental models were not promoted.

See [UFCSTATS_CHROMIUM_AND_FOREST.md](UFCSTATS_CHROMIUM_AND_FOREST.md) for the new fixed random-forest comparison and a resumable Chromium collection-to-retraining workflow.

## Direct round checkpoints imported

See [DIRECT_ROUND_IMPORT_RESULTS.md](DIRECT_ROUND_IMPORT_RESULTS.md) for the October 11 direct-source rebuild: 7,395 accepted fights, complete round coverage of the audited scope, new CSVs, retrained logistic/forest research comparisons and remaining older-history limitations.

## Main model and feature selection

The user-selected default is now the pooled-breakdown logistic model. See [FEATURE_SELECTION_AND_ROUND_RESEARCH.md](FEATURE_SELECTION_AND_ROUND_RESEARCH.md) for nested forward/backward AIC/BIC selection, all candidate lists, the refreshed October 17 snapshot and the round-data research capability audit. The main 57-feature model remains selected; stepwise candidates did not improve its chronological log loss.

## All-fight research

See `ALL_FIGHT_RESEARCH_RESULTS.md` for the full-population evaluation, including rookies, quantified round-statistics research and pandas exports. The active 57-feature model retains its weights; its primary development benchmark is now the all-fight 60.67% accuracy (2,970 fights). Research candidates remain available for comparison.

## Reviewed fighter careers and dashboard repair

See `DASHBOARD_FIGHTER_CONTEXT_FIX.md` for the repaired profile/evidence joins, all-rookie professional histories, exploratory opponent-record adjustment, CSV exports and update commands. The UI reads `data/external/dashboard_fighter_context.json`; the collector `scripts/collect_dashboard_profiles.py` writes a review queue and does not publish unreviewed values.

## Initial Bayesian pre-fight model

A separate hierarchical Bayesian Bradley-Terry experiment is available in
`src/ufc_predictor/models/bayesian_bradley_terry.py`. It uses signed A-minus-B
feature differences, partially pooled fighter effects, a fixed Gaussian fighter
ability prior scale, and a diagonal Laplace posterior approximation. It is
orientation-invariant by construction. Train and evaluate it with:

```powershell
$env:PYTHONPATH = "src"
python scripts/train_bayesian_model.py
$env:PYTHONPATH = "src;scripts"
python scripts/evaluate_bayesian_prior_sensitivity.py
pytest -q tests/test_bayesian_bradley_terry.py
```

See `reports/BAYESIAN_BRADLEY_TERRY_INITIAL.md` for data provenance, walk-forward
metrics, uncertainty limitations, and the next implementation milestone. This
research model does not replace the dashboard model or change any frozen paper
study.

## Phase 2: Bayesian end-of-round fight-state updates

Phase 2 adds an experimental sequential outcome updater in `src/ufc_predictor/models/bayesian_round_state.py`, trained and evaluated by `scripts/train_bayesian_round_state.py`. It starts with the Phase 1 Bayesian Bradley-Terry probability and, after each completed round, applies a class-conditional Gaussian evidence likelihood ratio to the pre-fight log-odds. A round-specific survival adjustment accounts for the fact that reaching a later round changes the population of fights being evaluated. A/B mirrored training examples enforce orientation symmetry.

The state vector contains cumulative and current-round differentials for significant-strike rate/accuracy, takedowns, control fraction, knockdowns, submission attempts, total-strike rate, and workload change. These are statistical proxies, not direct measurements of damage, fatigue, or judge scoring. Only completed-round states are scored; fights that finish during a round do not receive an end-of-that-round prediction.

Run with `PYTHONPATH=src:. python scripts/train_bayesian_round_state.py`. The script produces walk-forward predictions and metrics under `reports/bayesian_round_state_*` and a separate artifact at `models/bayesian_round_state.joblib`. This is a research artifact only; it does not replace dashboard forecasts, alter frozen predictions, or register paper bets.

Limitations: the historical round collection is retrospective and not historically timestamp-attested; later-round samples are survivor-conditioned and small (especially Rounds 4–5); the Gaussian evidence likelihood is an approximation rather than an MCMC posterior; and round aggregates do not support second-by-second live updates. Calibration and prospective replay remain required before use for betting decisions.

## Phase 9 — canonical live observations and completed-round inference

Phase 9 adds a strict provider-neutral observation boundary and completed-round adapter. Cumulative stats must be explicitly round-scoped and marked complete; both fighters and all required metrics are mandatory. The local pipeline is `replay_live_stream.py ingest` → `create_round_state_snapshot.py` → `predict_round_particles.py` → `evaluate_particle_market.py`. The prospective paper ledger used by `create_research_signal.py` is also present. See `docs/PHASE9_EVENT_ADAPTER.md` and `reports/PHASE9_EVENT_ADAPTER.md`.

This is not yet a Sportradar integration: no provider payload schema or API credentials have been verified. The current inference resolution remains completed-round aggregates, not second-by-second events. Particle intervals remain research approximations pending calibration; all signals are paper-only.

## Phase 10 — historical holdout and prospective shadow evaluation

Evaluate the frozen 2025+ completed-round holdout with per-round proper scoring rules and event-cluster bootstrap intervals:

```bash
PYTHONPATH=src python scripts/evaluate_round_state_holdout.py
```

Report actual prospective paper signals, latest pre-event quote CLV, calibration, and flat-one-unit outcome diagnostics:

```bash
PYTHONPATH=src python scripts/report_prospective.py --db data/prospective/prospective.sqlite3
```

Historical round aggregates are retrospective and must not be represented as timestamp-valid live replay. See `docs/PHASE10_SHADOW_EVALUATION.md`.

### Phase 11 — provider and market shadow-data readiness

Phase 11 adds offline-only provider mapping contracts, a fail-closed live-signal eligibility gate, strict two-way quote validation, append-only quote revisions, and as-of quote replay. No API calls or live provider integrations are enabled. See `docs/PHASE11_PROVIDER_MARKET_READINESS.md` and `reports/PHASE11_SUMMARY.md`.

## UFCalendar free-tier provider integration

A quota-conscious UFCalendar REST client and opt-in probe are available. See [`docs/PHASE12_UFCALENDAR_FREE_TIER.md`](docs/PHASE12_UFCALENDAR_FREE_TIER.md). The probe is offline by default; authenticated requests require `UFCALENDAR_API_KEY` and explicit `--execute`. Free-tier REST data includes historical round statistics, but live fight-night streaming is Pro/Business-only.

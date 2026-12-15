# Current priority: establish credible positive-return evidence

Cloud deployment and productization are on hold by explicit user instruction.
The next work is research, prospective paper evaluation, and evidence review.
The infrastructure roadmap below remains historical planning, not permission
to deploy or monetize. Positive accuracy alone does not satisfy the return gate.

# Infrastructure roadmap (paused)

Current state: normalized 2014+ data, date-safe historical features, exploratory
model experiments, a frozen original holdout evaluation, an order-consistent
candidate, live odds collection, a reviewed upcoming card, and 12 prospectively
locked predictions. The symmetric model is not independently validated yet.

| Stage | Deliverable | Completion check |
|---|---|---|
| 1. Dashboard API | Read-only cards, predictions, odds, model evidence and result status | Typed HTTP endpoints return existing locked artifacts; integrity checks and empty/error states work |
| 2. Repeatable ingestion/inference | Upcoming UFC card parser, reviewed alias registry, incremental completed-event refresh, free-plan quota budget, fresh feature builder and prediction locks | A new card flows from official booking to timestamped prediction without ad hoc code edits; unknown fighters and cancelled bouts handled |
| 3. Prospective scoring | Verified results ingestion and scoring of locked snapshots | All outcomes reconciled, pending/cancelled/NC/draw explicit; no retrospective probability edits |
| 4. Full interface | Event browser; matchup probability cards; bookmaker comparison; fighter history; model performance page; collection/status page | Useful mobile/desktop layouts, visible freshness and model identity, empty/loading/error states; no confusing original/symmetric metrics |
| 5. Durable backend | PostgreSQL for identities/events/odds/predictions/results; S3 for raw snapshots/model artifacts; migrations and model registry | Restart-safe records, backups, provenance, unique keys and append-only prediction snapshots |
| 6. Automation/operations | Scheduled collection/ingestion/inference/scoring with logs, retries, quota limits and alerting | Jobs repeat safely, partial failures recover, secrets stay server-side, odds credits cannot run away |
| 7. Deployment | Docker API + frontend, AWS hosting, HTTPS, authentication if private, controlled CORS, CI checks | Staging smoke test passes end-to-end; health, backups and rollback verified before publication |
| 8. Launch and monitoring | Research dashboard with new-event evaluation; calibration/quality/freshness monitoring | Honest model evidence shown; symmetric future performance tracked; no unsupported profitability claims |

UI implemented: a responsive HTML/CSS/JavaScript dashboard served by FastAPI,
with no separate frontend build. The user verified the dashboard locally. Hosting implementation and
publication will follow the user's chosen platform and access requirements.
Initial launch can show research probabilities while accumulating prospective
evidence; economic claims require a separate locked strategy and executable
price records. Keep API keys off the frontend. Never put the API key in a URL
shown to users or in a repository.

Stages 1 and 4 have local implementations; stages 2 and 3 have guarded pipeline
and reconciliation commands. Independent future scoring and complete ingestion
coverage remain pending. It is local-only and unauthenticated; cloud
exposure requires the deployment access controls in stage 7. No scheduler or
published app is created by this roadmap.


Stage 5 local foundation: SQLite schema version 1, transactional/idempotent
imports, canonical fighter IDs, event provenance, model registry, immutable
snapshots, versioned outcomes and score artifacts, persistent dashboard reads,
and consistent backup/restore checks. This does not complete PostgreSQL/S3 or
managed cloud backups. The local dashboard layout was verified by the user.
The next stage is operational tooling with explicit quota budgets and safe
retries, followed by deployment packaging and the cloud backend migration.


Stage 6 collection foundation: persistent sanitized run/attempt logs, durable
pre-request credit reservations, monthly/daily limits, cooldown/concurrency
controls, bounded opt-in HTTP retries, no timeout retries, and dashboard
operational status. All retry/quota tests use simulated responses; no new
provider request was made during implementation. Scheduling, distributed
execution, automatic alerts and operational logs for other ingestion stages
remain pending. Next is deployment packaging (container configuration and
staging checks) before choosing/publishing a cloud environment.


Stage 7 packaging foundation: Dockerfile, Compose local staging, pinned minimal
dashboard requirements, configurable state paths, non-root/read-only process,
persistent volume, health probe, full HTTP smoke check, backup instructions and
restart validation. Actual Docker build/container startup remains unverified
because the build environment has no Docker. Cloud provider/access selection,
PostgreSQL/S3 completion or equivalent persistent hosting, HTTPS, CI deployment,
container image review and publication remain pending.


Research update, October 8: completed pre-2025 diagnostics and fixed-candidate
annual/nested comparisons. The current baseline retained the best pooled log
loss among tested candidates; none promoted. Original holdout and existing
prediction/model artifacts remain intact. Locked a fixed-bookmaker, EV5%,
flat-unit prospective paper strategy for the earliest Oct 10 prediction snapshot
(8 selections, all pending). Registered a first-30-card primary review protocol,
with at least 100 settled selections and positive raw/stressed uncertainty
bounds as review criteria. Interim reports are descriptive, not repeated tests.
Paper prices are not verified execution; realized return remains unproven.


Second research round: encounter-time opponent-strength and performance
residual features plus nonnegative-slope, no-intercept calibration. Same-date
updates excluded, prior-year-only calibration and nested selection, 70 tests
passing. No convincing development improvement; current model/strategy kept.
Residual feature coverage is sparse (40.4% missing matchup differences), which
is an explicit next research limitation. Cloud/productization gate stays shut.


Third research round: fold-fitted common-prior history shrinkage and odd
missingness/coverage differences. Three-observation variant log loss 0.66193
vs baseline 0.66356, but gain interval spans zero. Improvements are inconsistent
across years and concentrated in sparse-history bouts. No promotion; 74 tests
pass. Next controlled research: ablate missing handling versus shrinkage.
Cloud/productization gate remains blocked pending credible positive return.


Fourth research round: 2x2x2 missingness/shrinkage factorial comparison.
Shrinkage alone retains most of the point gain; side filling alone is worse.
All eight nominal family-adjusted event-bootstrap gain intervals span zero.
77 tests pass; model/strategy unchanged and cloud/productization still blocked.
Next: preregister a separate prospective baseline-versus-simple-shrinkage
shadow comparison; preserve the original paper return cohort independently.

Prospective shadow study registered: frozen baseline versus shrinkage-only challenger, with 12 October 10 paired forecasts locked. Next: reconcile outcomes after the event and implement protocol-bound paired scoring; continue pre-event enrollment without changing models or selecting favorable cards. An updated symmetric random forest remains a separate exploratory option.

Paired shadow scoring is implemented. Current actual status: 12 pending / zero decisive results. Next operational step is post-event verified outcome reconciliation, then continued pre-event enrollment under frozen weights and rules. Primary review remains first 30 cards / at least 100 paired decisive outcomes; extra cards cannot extend the primary test until significant.

Updated forest/nonlinear/blend experiment completed; no reliable probability improvement justifies promotion. Pre-event audit verifies frozen October 10 evidence and flags three sparse-history matchups. Before event: official final-card/weight checks and separate fresh quote snapshots if needed. Next research data priority: richer historical features and a matched timestamped market baseline, with controlled chronological selection. Cloud remains paused.

Richer streak/finish features tested: higher accuracy but worse probability loss, no promotion. Fixed-bookmaker benchmark registered for all 12 October 10 fights using existing prices, with paired scoring implemented. Optional strike-position extraction added; zero source fight-page coverage in this workspace means no experiment yet. Next data work: validate the parser on real cached pages and review historical breakdown coverage before building strictly pre-event aggregates. Continue frozen prospective outcome evaluation; no cloud/productization.

Requested two-prior-bout filter implemented as dashboard default; richer KO/submission rates tested with streaks. Controlled eligible-only training raises accuracy, but paired probability improvements remain inconclusive. Fixed confidence/coverage diagnostics show high subset win accuracy at low coverage without ROI evidence. Next: independently preregister any selected confidence-and-price paper strategy before future outcomes; retain the existing primary cohorts and evaluate against the matched market benchmark. No cloud promotion.

Selective $10 archived-price simulation completed: conditional +13.28% ROI for 90 bets, but missing 81 confidence-qualified prices, unverified timing/execution, nonpositive recent-year combined return and interval crossing zero prevent deployment. Next data priority: fill missing historical price coverage and verify bookmaker/quote provenance; continue prospective fixed-rule evidence. No switch to variable sizing required by the positive full simulated return; no model or strategy promoted.

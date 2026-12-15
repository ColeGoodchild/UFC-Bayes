# October 10 fight-day review and dashboard

Fight-day reaffirmation: `reports/fight_day/20261010T155424075353Z` (11:54:24 a.m. America/New_York). Hash-checked forecast and reviewed context are separate from the original October 8 primary paper study. All 12 original pairings match the current official weigh-in listing. Existing frozen baseline probabilities were reaffirmed, not recomputed from a new trained context model. The trained model has no validated injury/weight/replacement coefficients. Context features are now stored explicitly and shown in the dashboard; they affect review/hold status, not numerical probabilities.

Confirmed sourced flags: Bonfim 163.5 lb against 156 lb allowance; Souza 117 against 116; Ribeiro 208.5 against 206. UFC's preview confirms Bonfim replaced Minev and Ribeiro replaced Poppeck. Exact notice durations and injury explanations are unknown. No additional confirmed current injury was identified in reviewed sources; this is not an exhaustive health assessment. Evidence came from search-indexed official UFC reports, corroborated by weigh-in reporting; direct official article fetches returned access errors. The source access limitation is recorded, not hidden.

Source references:
- https://www.ufc.ru/news/official-weigh-results-ufc-fight-night-allen-vs-duncan-vegas-122
- https://jp.ufc.com/news/ufc-vegas-122-fight-by-fight-preview-allen-vs-duncan
- https://www.mmafighting.com/ufc/514959/ufc-vegas-122-weigh-in-results-fighter-misses-weight-by-over-7-pounds
- https://www.ufc.com/event/ufc-fight-night-october-10-2026

## Run locally without Docker (PowerShell)

Apply this updated project archive to your project code/reports while preserving your existing `.venv`, private credentials and local data. Changes made here do not automatically change the files on your Windows computer.

From `C:\Users\coleg\Documents\python_projects\ML\UFC-fight-predictor\ufc-fight-predictor`:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dashboard.txt
$env:PYTHONPATH = "src"
python -m uvicorn ufc_predictor.api.app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. Fight Details shows Fight-day review; Data & results shows its lock time. If `.venv` does not exist, first run `py -3.12 -m venv .venv`. For research/collection scripts rather than dashboard-only use, install `requirements.txt` into the research environment. If an older server is already running, stop it with Ctrl+C before restarting. Docker is optional.

## Update the Docker dashboard

Start Docker Desktop. From the same project directory after applying the updated files:

```powershell
docker compose up -d --build
docker compose ps
docker compose logs --tail=50 dashboard
```

Open http://127.0.0.1:8000. Rebuilding is necessary because reports and code are copied into the image; `docker compose restart` alone does not import changed local files. The existing named volume retains SQLite state. Do not remove it with `down -v`. Stop the other local server first if port 8000 is in use. Dockerfile/.dockerignore now include fight-day evidence, historical insight sidecars and the paper study. Docker engine was unavailable in this workspace, so the actual image build was not executed; API/context tests and JavaScript syntax were checked.

## News discovery and review pipeline

```powershell
$env:PYTHONPATH = "src"
python scripts/fight_day_pipeline.py discover --query "UFC Allen Duncan October 10 2026"
```

This collects public search leads into a timestamped folder using Bing RSS. Results are unreviewed, do not alter predictions, and may include older events or irrelevant reports. Network/search failure is recorded explicitly. Review original dated sources, fighter IDs and card pairings before adding facts to `data/fight_context/2026-10-10.json`. Missing information stays unknown. The current reviewed file is already populated and its evidence copied inside today's lock. Do not overwrite that lock.

To append a new reviewed lock before the 5 p.m. Eastern prelim start:

```powershell
python scripts/fight_day_pipeline.py lock --context data/fight_context/2026-10-10.json --paper-lock reports/paper_evaluation/45c527aa3b3330f9d87bf4c7edfe805b0dc4cef3ef6fd89807a016a696e0ee5b
```

Changed fighter pairings cause a refusal, requiring remapping and fresh inference. The pipeline refuses locks at/after the verified event start, future-dated facts and unreviewed/unmapped records. Today's lock is a separately labeled fight-day record and does not backdate or alter the existing primary study. Continuous background monitoring is not enabled.

## Fresh odds still needed

This workspace has no Odds API key; the retained prices were collected October 8 and are marked stale. On the user's computer, with the key already configured:

```powershell
python scripts/collect_odds_api.py --region us
```

The budget-limited collector writes a new timestamped JSON snapshot and reports its path. Do not share the API key. Supply that JSON snapshot to continue a new price comparison; the fight-day context lock does not itself ingest or refresh odds. No current-price recommendation or numerical context adjustment has been fabricated. The original eight paper selections remain in their original study; a hold on new recommendations does not erase their eventual settlement results.

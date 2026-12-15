# Refreshing the UFC dashboard

The October 17, 2026 Buckley–Malott card is loaded: 13 official matchups, 11 with saved market quotes. Prices are from October 10, 16:09 UTC (12:09 PM New York), NOT a new live response. Reload the browser after updating the files and starting the app. The corrected raw baseline is a research model; profitability remains unproven and no new stake recommendations or legacy paper selections were created.

## One-time installation

Extract this updated project into a new folder; copy your newer local `data/odds_api/*.json` files into it if needed. Keep the old folder as a backup. Do not overwrite an active SQLite database. Open PowerShell inside the project folder (the folder containing `scripts`, `src`, `reports`, and `compose.yaml`).

If your project environment is already installed, activate it. Otherwise:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The research model was trained with scikit-learn 1.8; reproduce that environment when loading its serialized bundle:

```powershell
python -m pip install scikit-learn==1.8.0
```

Docker is optional. Its dashboard image displays saved predictions; run the updater in your host Python environment.

## Update the next card with one command

Use your existing API key in the terminal (`$env:ODDS_API_KEY`). Then:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/update_dashboard.ps1 -CollectOdds
```

This command:
1. Reads UFC's current events page and chooses the next future card using the New York event date.
2. Fetches that official card, saves its HTML and checks named, unique matchups.
3. Collects one current US win-market snapshot with the existing quota ledger.
4. Matches exact fighter names and reviewed aliases. It does not fuzzy-guess identities. Fighters absent from the dataset get an explicit official-profile identity and zero observed UFC history; Rookie means fewer than two observed bouts, not proof of a complete career record.
5. Computes strictly prior-event features from the corrected audit tables, using the frozen corrected baseline trained through October 10. Missing statistics and ages remain missing and use the model's training-time imputer. DWCS never counts as a UFC bout.
6. Saves a new immutable prediction snapshot and imports it into the dashboard database. Earlier snapshots remain available in the dropdown. Repeated runs do not replace earlier forecasts.

Refresh your browser at http://localhost:8000. The running local API imports new snapshots when it loads the card list, so no process restart is required for new prediction files. After installing changed application code, restart the server once.

Without a new API request, run the same command without `-CollectOdds`; it uses the latest local saved snapshot. Old quotes remain visibly dated. No-price fights are retained, and market differences stay blank.

If automatic event discovery fails or you want a particular future card:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/update_dashboard.ps1 -CollectOdds -EventUrl "https://www.ufc.com/event/ufc-fight-night-october-17-2026"
```

Direct Python equivalent:

```powershell
python scripts/refresh_dashboard.py --collect-odds
```

For an already downloaded response:

```powershell
python scripts/refresh_dashboard.py --event-url "https://www.ufc.com/event/ufc-fight-night-october-17-2026" --snapshot "data/odds_api/YOUR_SNAPSHOT.json"
```

Historical revalidation remains separate. The updater does not silently retrain the model, scrape missing statistics, settle results, search all injury news, or numerically modify predictions for unvalidated context. The current card has no fight-day context lock yet. Run it again after withdrawals/replacements to fetch the revised official card. Unknown/ambiguous identities, duplicate matches, invalid dates, data/model mismatch or quota failures stop the run and preserve earlier predictions. Source/profile changes still deserve human review.

## Start and stop the dashboard

From the project folder with the environment active:

```powershell
$env:PYTHONPATH = "src"
python -m uvicorn ufc_predictor.api.app:app --host 127.0.0.1 --port 8000
```

Open http://localhost:8000. Leave that terminal running. Stop with **Ctrl+C**. Run the updater in a second terminal. An alternative port is `--port 8001` if 8000 is in use.

## Docker workflow

To update the image with these application and prediction files:

```powershell
docker compose up -d --build
```

Open http://localhost:8000. Stop it with:

```powershell
docker compose stop
```

Resume with `docker compose up -d`. `docker compose down` removes containers but keeps the named database volume. Avoid `down -v`, which removes stored dashboard state.

Refresh forecasts and rebuild the Docker dashboard together:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/update_dashboard.ps1 -CollectOdds -Docker
```

Local predictions are copied into the image during the rebuild; the existing database volume imports the new immutable snapshots at startup. Corrected profile history and audit reports are also included in this image. No API key is baked into the image. Docker image building could not be executed in this development environment; the Python/API contracts and offline updater were tested.

## Daily automation on Windows

Once the one-command update succeeds manually, register the provided daily task:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/install_dashboard_schedule.ps1
```

For a Docker dashboard, add `-Docker`. This schedules one refresh at **6 PM local Windows time**, using the project Python interpreter. It runs while you are signed in, and the computer must be awake/online; Docker Desktop must be running when using `-Docker`. Missed runs can start when available. No overlapping task instances are allowed.

The installer uses your Windows-user `ODDS_API_KEY`; if the key currently exists only in your terminal, it saves that existing value as a user environment variable. It never places the key in task arguments or logs. A fresh terminal may be needed for other processes to see a newly set user variable. The task has no administrator requirement and does not send messages or place bets.

Logs: `reports/refresh_logs/`. Latest successful run: `reports/dashboard_refresh_status.json`. View Task Scheduler's result and the log if a card fails to refresh. Run immediately:

```powershell
Start-ScheduledTask -TaskName "UFC Dashboard Daily Refresh"
Get-ScheduledTaskInfo -TaskName "UFC Dashboard Daily Refresh"
```

Disable or remove it:

```powershell
Disable-ScheduledTask -TaskName "UFC Dashboard Daily Refresh"
Unregister-ScheduledTask -TaskName "UFC Dashboard Daily Refresh" -Confirm:$false
```

One region × one win market costs one API credit under the published Odds API formula. Once daily is roughly 30–31 credits/month. The collector additionally enforces 100 local attempts/month, four/day, a six-hour cooldown, and a 50-credit provider reserve; usage elsewhere can affect your remaining quota. Provider response headers remain authoritative. This setup fits within your stated 500-credit plan, with room for deliberate additional fight-day refreshes.

Official sources: https://www.ufc.com/event/ufc-fight-night-october-17-2026 and https://the-odds-api.com/liveapi/guides/v4/ .

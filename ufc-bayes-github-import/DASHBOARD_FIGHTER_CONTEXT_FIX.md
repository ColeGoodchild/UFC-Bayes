# Dashboard fighter context repair — October 12, 2026

The upcoming October 17 card now has profiles for all 26 fighters, including all 10 labelled rookies. Age, height, professional record and professional streak are available for all 26; reach is available for 24. Javad Mahjoub and Joel Faglier remain explicitly unverified for reach rather than borrowing height as a reach estimate.

## What changed

- Debutants' scoped official-profile IDs now join to independently reviewed enrichment records. Exact IDs and names are required; ambiguous or unreviewed entries are not published.
- All current-card fighters have professional MMA ledgers, totalling 436 bouts. The ten rookies contribute 104 bouts. Amateur fights, other sports, cancelled bouts and TUF exhibitions are excluded from professional totals and streaks.
- Model snapshots using pooled round breakdowns now obtain descriptive UFC evidence from the full historical dataset, matching their training history. Missing evidence sidecars were rebuilt for both newer locks. Refreshing a card automatically builds missing evidence, and the API can reconstruct missing sidecars without modifying forecasts.
- Matchup rows show professional record, age, height and reach. Details show both professional and UFC streaks, promotion counts, finish rate, last-five opponents and their pre-bout records, full professional ledger, sources and validation notes. The Prospects tab shows all ten rookies from the selected card.
- Docker now includes the reviewed context and full history required by these endpoints. The build allowlist also includes the active-model metadata.

Professional records were checked against current Tapology ledgers and independent Sherdog records, with official UFC profiles used where appropriate. Ledger outcome totals match the reported professional W/L/D/NC totals. Physical fields use current official measurements where available, with independent career/biographical sources filling gaps. Sources, retrieval times and cached-content hashes are retained. Current enrichment is clearly distinguished from facts frozen at prediction time.

UFC athlete headers can contain DWCS-only or empty records. These are not mistaken for professional career totals. Result badges can also contradict the written results: Mandel Nallo and Julien Leblanc's UFC debut losses are retained, despite misleading win badges and stale streak counters. Kyle Daukaus' professional record is 17-5 with one NC in the current independent ledger; the official header still says 17-4. The discrepancy is displayed. Javad Mahjoub's DOB year is resolved to 1991 using UFC age, Sherdog, Wikipedia and Olympedia; Tapology's 1992 entry is flagged. His 2022 opponent identity differs across ledgers, so that entry is excluded from opposition calculations. Mackenzie Stiller's TUF exhibition loss is displayed separately, leaving her professional streak at three wins.

## Rookie careers

| Fighter | Pro record | Pro streak | Documented earlier competition |
|---|---|---|---|
| Cristian Perez Gonzalez | 15-2 | 2 wins | Combate Global/Americas, EXF, DWCS |
| Louis Jourdain | 9-3 | 4 wins | TKO, UAE Warriors, Unified MMA, Samourai MMA, DWCS |
| Mandel Nallo | 14-4, 1 NC | 1 loss | Bellator, Canadian/regional circuits, DWCS; one UFC bout |
| Julien Leblanc | 10-3 | 1 loss | Samourai MMA, Unified MMA, LFA, TKO; one UFC bout |
| Nick Galanti | 8-1 | 6 wins | CFFC, DWCS |
| Javad Mahjoub | 5-0 | 5 wins | Unified MMA, Samourai MMA, BFC, Korean APEC event, regional circuit |
| Joel Faglier | 6-0 | 6 wins | Fury FC, Conflict MMA, NFC, Impact Promotions |
| Mackenzie Stiller | 6-1 | 3 wins | Bellator, LFA, Elite Fight Night; TUF separately |
| Steven Koslow | 6-1 | 1 loss | Combat Night; one UFC bout |
| Cody Chovancek | 9-0 | 9 wins | BTC, Unified MMA, DWCS |

Rookie still means fewer than two observed prior UFC bouts, not inexperienced in professional MMA. DWCS bouts do not count as UFC appearances.

## Opposition-adjusted comparison

No arbitrary promotion multiplier has been introduced. The dashboard instead displays:

1. Last-five opponents' pre-bout professional records and named promotions.
2. Mean opponent win rate, smoothed with a Jeffreys prior: `(wins + 0.5) / (wins + losses + 1)`.
3. Known opponents with prior UFC appearances, joined to the dataset strictly before each historical bout. Unmatched opponents' UFC history is unknown, not proven zero.
4. A record-adjusted performance index. Expected win rate is `sigmoid(logit(own smoothed rate) - logit(opponent smoothed rate))`; the displayed index is `100 * sum(actual - expected) / (n + 5)`. It requires at least three usable last-five record pairs. Opponents with no decisive prior results or identity conflicts are excluded.

This is an exploratory record proxy, not calibrated skill, promotion strength, a betting edge or a new win probability. It cannot distinguish a padded undefeated record from an undefeated record against strong opposition when those opponents' wider schedules are unknown.

For Mahjoub versus Faglier, coverage is 3/5 versus 5/5. Their mean smoothed opponent win rates are 70.20% versus 63.22%; performance indices are +10.58 versus +13.03 points. Faglier has a documented win over former UFC fighter Cody East. These mixed measures and unequal coverage do not establish a reliable pick. Learning actual promotion/competition effects requires a substantially broader connected pre-UFC opponent graph and chronological validation of UFC debuts.

## Data and future collection

- `data/external/dashboard_fighter_context.json` is the reviewed source used by the UI.
- Its companion CSV contains the numeric fighter fields and provenance.
- `data/external/professional_career_bouts.csv` contains 436 bout rows; `rookie_career_bouts.csv` contains the 104 rookie rows.
- `reports/dashboard_profiles.csv` includes current-card profiles and calculated competition measures.

To collect refreshed ledgers for known identity-linked fighters:

```powershell
python scripts/collect_dashboard_profiles.py
```

If direct access is blocked, save the matching Tapology pages in a directory as `tapology_<fighter-URL-slug>.html`, then run:

```powershell
python scripts/collect_dashboard_profiles.py --source-directory .\saved_profiles
```

The collector rejects incomplete or inconsistent ledgers and writes pending candidates to `data/external/profile_reviews`. Collection alone does not publish pending records. Cross-check changed totals, identities and measurements against independent/official sources before updating the reviewed JSON. New fighters need a reviewed identity-to-source mapping; no fuzzy joins are made.

## Running the update

Apply the updated project files to your existing project folder. Preserve your local `.env`, odds snapshots and SQLite state. Restart a terminal-run dashboard with your usual command:

```powershell
python -m uvicorn ufc_predictor.api.app:app --host 127.0.0.1 --port 8000
```

For Docker:

```powershell
docker compose up -d --build
```

Open `http://localhost:8000` and hard-refresh with Ctrl+F5. Docker is optional. Rebuilding is necessary for its packaged source/data changes; the existing named state volume is retained.

Validation: 12 targeted tests passed; actual HTTP endpoints and dashboard JavaScript initialization/detail/prospect rendering passed smoke checks. No graphical browser was available, so a screenshot-based visual review was not performed. Model files and all frozen prediction artifacts were verified byte-for-byte unchanged. A Docker engine was unavailable, so the container build itself was not executed; required COPY inputs and build allowlist were checked.

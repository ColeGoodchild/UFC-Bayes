# How to match a fresh odds snapshot yourself

Current result: the 2026-10-10 16:09:34 UTC snapshot has 58 provider events. All 12 verified October 10 UFC pairings matched, with one valid DraftKings pair and one valid FanDuel pair per fight (24 paired quotes). Other 46 provider listings are outside this verified card. The MMA endpoint includes other promotions and future cards; never infer membership merely from its presence in the response.

## Repeat the current workflow (PowerShell)

Activate the research environment in the project root and ensure `requirements.txt` is installed. Set the key locally as previously described; never put it in an alias file or report.

```powershell
$env:PYTHONPATH = "src"
python scripts/collect_odds_api.py --region us
python scripts/match_fight_day_odds.py --snapshot data/odds_api/20261010T160934240273Z.json
```

For later collections, replace that filename with the exact saved path printed by the collector. Matching makes no API request. It rejects snapshots older than an hour, timestamps after the review, or review at/after verified card start. The example snapshot will eventually be too old; collect anew rather than changing its timestamp. The collector enforces its existing cooldown and credit budget; do not bypass those to repeatedly poll prices.

Output is a new `reports/price_reviews/<timestamp>/` directory containing:
- `matched_quotes.csv`: one row per verified fight/bookmaker with canonical home/away prices and source timestamps.
- `matching_audit.csv`: included/excluded listings and rejected quote reasons.
- `source_snapshot.json`: exact source bytes, retained with hashes.
- `review.json` and `review.sha256`: probabilities, selected prices, review flags and illustrative paper sizing.

The snapshot is data, not a model file. This command retains the original baseline probabilities, and does not promote the experimental market blend or change the primary study. The rule was not enrolled at the draft prior-day cutoff; today's comparison is exploratory and not the primary prospective test.

## What the matching code does

1. Start with a verified event card, date and stable UFCStats fighter IDs. For this event these are embedded in the existing paper lock and checked against the reviewed fight-day context. For another event use a new verified prediction/paper lock and matching context, supplied with `--paper-lock PATH --context-lock PATH`; defaults are specifically for October 10.
2. Normalize accents, case and punctuation, then apply reviewed aliases. Existing mappings include Lupita Godinez -> Loopy Godinez, Kai Kamaka -> Kai Kamaka III, and Darya Zheleznyakova -> Daria Zhelezniakova. Never fuzzy-match two people merely because their names look similar.
3. Match the unordered pair of fighter IDs and check the date. Provider event IDs are retained for tracing but do not replace fighter identity. Unresolved names and unexpected pairings are excluded, not guessed. A one-day date tolerance handles UTC versus local dates; a verified card is still required.
4. For each named bookmaker, accept only a two-outcome `h2h` market with both named fighters, valid decimal odds and recent quote timestamps. Reject duplicated markets, missing opponents, invalid prices and underround pairs requiring review. Both prices for the market benchmark must come from that same book and snapshot.
5. Assign prices by the outcome's fighter name. The new API snapshot reverses the provider order for Pereira/Zhelezniakova and Frye/Harris, so blindly using `home` or row position would attach the wrong price. For example, FanDuel's 1.77 belongs to Alice Pereira even though she is now listed as the provider away fighter. The saved canonical forecast orientation stays intact.
6. For the original model-favored fighter, compare the valid prices across DraftKings/FanDuel. Higher decimal odds pay more for the same winning outcome. Keep each bookmaker's full pair for the no-vig benchmark; don't combine best prices from different books into a supposedly single-book market.
7. Apply the research gates: both fighters >=2 observed prior UFC bouts; hold fights with recorded weight/replacement context; subtract 2 percentage points from model probability and 2% from winning payout; require stressed expected return >=5%. These haircuts are assumptions, not validated uncertainty bounds. Passing is allowed and often appropriate.

If a name fails, inspect the unmatched listing and verify the fighter's official UFC/UFCStats page and opponent before adding an alias to `reports/reviewed_card_aliases.json`. An alias fixes naming only: it cannot validate a booking or substitute for a changed fighter. If the pairing changed, update/review the card and regenerate forecasts through the inference workflow, then register a separate study as appropriate. Do not edit old lock files.

## Arithmetic and today's paper example

Expected return per dollar = p * decimal_odds - 1. For Pereira, p=0.668234 and decimal price 1.77 gives 18.28% estimated return. This differs from probability edge in percentage points: p - 1/odds = 10.33 pp. Neither is a guaranteed realized return.

Stress uses p'=p-0.02 and d'=1+(d-1)*0.98. Quarter Kelly fraction = 0.25*(p'*d'-1)/(d'-1), capped at 2% per fight. Positive selected fractions are proportionally scaled to at most 5% per card; stakes use the hypothetical $1,000 opening bankroll and are rounded down to cents.

| Paper candidate | Book | Decimal price | Baseline probability | Stressed expected return | Illustrative stake |
|---|---|---:|---:|---:|---:|
| Alice Pereira | FanDuel | 1.77 | 66.82% | 13.74% | $16.66 |
| Kai Kamaka III | FanDuel | 2.28 | 56.22% | 22.24% | $16.66 |
| Matheus Camilo | FanDuel | 1.53 | 75.89% | 12.27% | $16.66 |

Total illustrative exposure $49.98. The separate $10 flat comparator totals $30. Context holds: Franco/Ribeiro, Prado/Bonfim, Godinez/Souza. Experience failures: Frye/Harris, Price/Shahbazyan, Wellmaker/Tanzilovi. Other remaining fights fail the stressed 5% EV threshold. These are paper candidates, not a demonstrated profitable strategy; venue acceptance, limits and actual fees remain unverified.

## Dashboard

Restart the local dashboard after applying updated files. Fight Details now contains `Latest paper price comparison`, with the captured time, best book, pass reasons and illustrative stake. The original matchup board and original bookmaker table remain explicitly tied to the original prediction lock. The new comparison is separately labeled and the Data & results banner points to it.

Docker users: `docker compose up -d --build` after updating files. The image now includes price-review reports. Local users: run the existing uvicorn command. No additional service or paid API is needed for matching.

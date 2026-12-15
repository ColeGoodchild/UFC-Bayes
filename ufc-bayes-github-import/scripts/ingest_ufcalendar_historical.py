#!/usr/bin/env python3
"""Convert saved UFCalendar fight-search + completed-round responses to canonical data.

Offline by default: reads local JSON files and makes zero network requests.
It intentionally does not train/evaluate a model or claim live timestamp validity.
"""
from __future__ import annotations
import argparse, csv, json, sys
from datetime import datetime, timezone
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ufc_predictor.providers.ufcalendar_rounds import adapt_completed_fight_rounds
from ufc_predictor.live.round_state_adapter import build_round_state_features


def load_json(path: str):
    with Path(path).open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def select_fight(payload: dict, fight_id: str | None):
    rows = payload.get("data")
    if not isinstance(rows, list) or not rows:
        raise ValueError("fight search JSON must contain a non-empty data list")
    if fight_id is None:
        if len(rows) != 1:
            raise ValueError("fight search contains multiple fights; specify --fight-id")
        row = rows[0]
    else:
        found = [r for r in rows if str(r.get("id")) == str(fight_id)]
        if len(found) != 1:
            raise ValueError(f"expected exactly one fight with id {fight_id}; found {len(found)}")
        row = found[0]
    for key in ("id", "status", "fighter_a", "fighter_b"):
        if key not in row:
            raise ValueError(f"fight record missing {key}")
    return row


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fight-json", required=True)
    p.add_argument("--rounds-json", required=True)
    p.add_argument("--fight-id")
    p.add_argument("--captured-at", help="timezone-aware import timestamp; defaults to current UTC")
    p.add_argument("--output-dir", default="data/provider/ufcalendar/ingested")
    args = p.parse_args()
    try:
        fight = select_fight(load_json(args.fight_json), args.fight_id)
        if fight["status"] != "completed":
            raise ValueError("only completed fights are eligible for historical round ingestion")
        a, b = fight["fighter_a"], fight["fighter_b"]
        captured = args.captured_at or datetime.now(timezone.utc).isoformat()
        envelope = adapt_completed_fight_rounds(
            load_json(args.rounds_json), fight_id=fight["id"],
            fighter_a_id=a["id"], fighter_b_id=b["id"],
            fight_status=fight["status"], captured_at=captured,
        )
        observations = envelope["observations"]
        rounds = sorted({int(x["round_number"]) for x in observations})
        feature_rows = []
        for rnd in rounds:
            features = build_round_state_features(observations, "A", "B", rnd)
            feature_rows.append({"fight_id": fight["id"], "round_number": rnd,
                                 "fighter_a_id": a["id"], "fighter_a": a["name"],
                                 "fighter_b_id": b["id"], "fighter_b": b["name"],
                                 "winner_fighter_id": (fight.get("result") or {}).get("winner_fighter_id"),
                                 "result_method": (fight.get("result") or {}).get("method"), **features})
        out = ROOT / args.output_dir
        out.mkdir(parents=True, exist_ok=True)
        base = f"ufcalendar_fight_{fight['id']}"
        (out / f"{base}_canonical.json").write_text(json.dumps({
            "fight": fight, "canonical": envelope,
            "feature_rows": feature_rows,
            "evaluation_status": "NOT_EVALUATED_SINGLE_FIGHT_IMPORT_ONLY",
            "timestamp_warning": "captured_at is local import time; provider source event timestamps unavailable",
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        with (out / f"{base}_features.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(feature_rows[0]))
            writer.writeheader(); writer.writerows(feature_rows)
        print(f"Imported completed fight {fight['id']}: {a['name']} vs {b['name']}")
        print(f"Round records: {len(observations)} observations; feature rows: {len(feature_rows)}")
        print("Historical import only. No model scoring, training, or live replay performed.")
        print(f"Output: {out / (base + '_canonical.json')}")
        return 0
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        print(f"Ingestion failed: {exc}", file=sys.stderr); return 2

if __name__ == "__main__":
    raise SystemExit(main())

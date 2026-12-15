"""Status and append-only paired scoring for the frozen shadow study."""
import argparse
import json
from pathlib import Path
import pandas as pd
from ufc_predictor.config import REPORT_DIR
from ufc_predictor.evaluation.shadow import cohort_report, save_score, verify_card, OUTCOME_COLUMNS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--study', type=Path, default=REPORT_DIR / 'shadow_evaluation' / 'baseline_shrink3_v1')
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('status')
    score = sub.add_parser('score')
    score.add_argument('card', type=Path)
    score.add_argument('results_csv', type=Path)
    template = sub.add_parser('template')
    template.add_argument('card', type=Path)
    template.add_argument('output_csv', type=Path)
    args = parser.parse_args()
    if args.action == 'score':
        if args.card.resolve().parent != args.study.resolve():
            raise ValueError('Card is outside the selected study')
        print('Saved paired score:', save_score(args.card, pd.read_csv(args.results_csv)))
    elif args.action == 'template':
        pred, _ = verify_card(args.card)
        rows = pred[['provider_event_id', 'fighter_home_id', 'fighter_away_id']].copy()
        for col in OUTCOME_COLUMNS[3:]:
            rows[col] = ''
        with args.output_csv.open('x', encoding='utf-8', newline='') as file:
            rows.to_csv(file, index=False)
        print('Created empty outcome template:', args.output_csv)
    else:
        print(json.dumps(cohort_report(args.study), indent=2))

if __name__ == '__main__':
    main()

"""Freeze or score a paper strategy; no wagering, collection, or model changes."""
import argparse,json
from datetime import datetime,timezone
from pathlib import Path
import pandas as pd
from ufc_predictor.config import REPORT_DIR
from ufc_predictor.evaluation.paper import create_paper_lock,settle,verify_paper_lock,cohort_report,save_score


def main():
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='action',required=True)
    lock=sub.add_parser('lock');lock.add_argument('--reports',type=Path,default=REPORT_DIR)
    status=sub.add_parser('status');status.add_argument('paper_lock',type=Path)
    score=sub.add_parser('score');score.add_argument('paper_lock',type=Path);score.add_argument('results_csv',type=Path)
    aggregate=sub.add_parser('cohort');aggregate.add_argument('--reports',type=Path,default=REPORT_DIR)
    args=parser.parse_args()
    if args.action=='lock':
        path=create_paper_lock(args.reports);print('Paper strategy locked:',path);print((path/'paper_lock.json').read_text())
    elif args.action=='status':
        bets,policy,_=verify_paper_lock(args.paper_lock);print(json.dumps(dict(selected=len(bets),policy=policy,execution_verified=False),indent=2))
    elif args.action=='cohort':print(json.dumps(cohort_report(args.reports/'paper_evaluation'),indent=2))
    else:
        path=save_score(args.paper_lock,pd.read_csv(args.results_csv));print('Saved verified paper score:',path)

if __name__=='__main__':main()

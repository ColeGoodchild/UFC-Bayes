"""Lock or inspect a fixed-bookmaker prospective probability benchmark."""
import argparse,json
from pathlib import Path
import pandas as pd
from ufc_predictor.evaluation.market import register_benchmark,benchmark_report


def main():
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='action',required=True)
    lock=sub.add_parser('lock');lock.add_argument('card',type=Path);lock.add_argument('quotes_csv',type=Path)
    status=sub.add_parser('status');status.add_argument('card',type=Path)
    args=parser.parse_args()
    if args.action=='lock':print('Locked:',register_benchmark(args.card,pd.read_csv(args.quotes_csv)))
    else:print(json.dumps(benchmark_report(args.card),indent=2))

if __name__=='__main__':main()

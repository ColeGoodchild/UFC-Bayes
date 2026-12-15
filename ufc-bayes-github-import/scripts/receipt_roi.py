"""Calculate cash ROI from redacted settled receipts; never places bets."""
import argparse,json
from pathlib import Path
import pandas as pd
from ufc_predictor.evaluation.execution import cash_returns


def main():
    p=argparse.ArgumentParser();p.add_argument('receipts_csv',type=Path);p.add_argument('output_directory',type=Path);a=p.parse_args()
    rows,summary=cash_returns(pd.read_csv(a.receipts_csv));a.output_directory.mkdir(parents=True,exist_ok=False)
    rows.to_csv(a.output_directory/'cash_ledger.csv',index=False);(a.output_directory/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))

if __name__=='__main__':main()

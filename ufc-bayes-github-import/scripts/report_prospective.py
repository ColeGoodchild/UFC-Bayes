#!/usr/bin/env python3
"""Report prospective paper-ledger calibration, CLV, and flat-unit outcomes."""
import argparse, json
from pathlib import Path
from ufc_predictor.markets.prospective import ProspectiveLedger

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--db',default='data/prospective/prospective.sqlite3')
p.add_argument('--output')
a=p.parse_args()
report=ProspectiveLedger(a.db).report()
text=json.dumps(report,indent=2)
if a.output:
    Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    Path(a.output).write_text(text+'\n')
print(text)

"""Audit existing frozen studies without collecting odds or editing forecasts."""
import json
from datetime import datetime,timezone
from ufc_predictor.config import REPORT_DIR
from ufc_predictor.evaluation.readiness import audit


def main():
    report,template=audit(REPORT_DIR)
    dest=REPORT_DIR/'roi_readiness'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');dest.mkdir(parents=True)
    (dest/'readiness.json').write_text(json.dumps(report,indent=2))
    template.to_csv(dest/'availability_and_execution_checklist.csv',index=False)
    print(json.dumps(report,indent=2));print('Saved:',dest)

if __name__=='__main__':main()

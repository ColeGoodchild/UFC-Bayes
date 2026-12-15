"""Write new explanatory sidecars without modifying locked forecasts."""
import hashlib,json
from datetime import datetime,timezone
import pandas as pd
from ufc_predictor.config import REPORT_DIR,PROCESSED_DIR,DATA_DIR
from ufc_predictor.insights.career import history_source
from ufc_predictor.storage.database import Database
from ufc_predictor.insights.facts import fighter_facts


def main():
    store=Database(REPORT_DIR/'dashboard.sqlite3');store.import_reports(REPORT_DIR)
    for key in store.locks():
        dest=REPORT_DIR/'fight_insights'/key
        if dest.exists():
            print('Existing evidence preserved:',key);continue
        pred,_,cfg=store.snapshot(key)
        source=history_source(DATA_DIR,PROCESSED_DIR,audited=cfg.get('cohort')=='corrected_model_research_v1',detailed=cfg.get('status')=='dashboard_main_research')
        fights=pd.read_parquet(source)
        rows=[]
        for r in pred.to_dict('records'):
            rows.append(dict(provider_event_id=r['provider_event_id'],home=fighter_facts(fights,r['fighter_home_id'],r['ufc_event_date'],r['latest_history_date']),away=fighter_facts(fights,r['fighter_away_id'],r['ufc_event_date'],r['latest_history_date'])))
        data=dict(card_id=key,created_at=datetime.now(timezone.utc).isoformat(),probabilities_modified=False,
            source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),prediction_time=cfg['prediction_time'],
            timestamp_status='Underlying completed-fight dates are known; historical source availability is not independently authenticated.',fights=rows)
        dest.mkdir(parents=True);payload=json.dumps(data,indent=2,sort_keys=True).encode()
        (dest/'facts.json').write_bytes(payload);(dest/'facts.sha256').write_text(hashlib.sha256(payload).hexdigest())
        print('Created evidence for',len(rows),'matchups')

if __name__=='__main__':main()

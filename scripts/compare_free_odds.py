import json,re,unicodedata
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,log_loss,brier_score_loss
from ufc_predictor.config import DATA_DIR,PROCESSED_DIR,REPORT_DIR


def norm(x):return re.sub('[^a-z0-9]','',unicodedata.normalize('NFKD',str(x)).encode('ascii','ignore').decode().lower())


def main():
    odds=pd.read_csv(DATA_DIR/'external/odds_raw.csv')
    odds['date_key']=pd.to_datetime(odds.date.str.replace(r'(\d+)(st|nd|rd|th)',r'\1',regex=True),format='%d %b %y').dt.strftime('%Y-%m-%d')
    fights=pd.read_parquet(PROCESSED_DIR/'fights.parquet');names=pd.read_parquet(PROCESSED_DIR/'fighters.parquet').set_index('fighter_id').fighter_name
    index={}
    for r in fights.to_dict('records'):index.setdefault((str(r['event_date'])[:10],*sorted([norm(names[r['fighter_a_id']]),norm(names[r['fighter_b_id']])])),[]).append(r)
    matched=[];unmatched=[]
    for r in odds.to_dict('records'):
        options=index.get((r['date_key'],*sorted([norm(r['fighter1']),norm(r['fighter2'])])),[])
        if len(options)!=1 or not np.isfinite([r['fighter1_odds'],r['fighter2_odds']]).all() or min(r['fighter1_odds'],r['fighter2_odds'])<=1:
            unmatched.append(r);continue
        f=options[0];a,b=(r['fighter1_odds'],r['fighter2_odds']) if norm(names[f['fighter_a_id']])==norm(r['fighter1']) else (r['fighter2_odds'],r['fighter1_odds'])
        matched.append(dict(fight_id=f['fight_id'],event_date=f['event_date'],odds_a=a,odds_b=b,market_p_a=(1/a)/(1/a+1/b),source_scraped_at=r['timestamp'],source_url=r['link']))
    matched=pd.DataFrame(matched)
    if matched.fight_id.duplicated().any():raise ValueError('Duplicate matches require review')
    pred=pd.read_parquet(REPORT_DIR/'rolling_validation_predictions.parquet');pred=pred[pred.experiment=='baseline_plus_age']
    merged=pred.merge(matched,on='fight_id',validate='one_to_one');rows=[]
    for name,col in [('age_model','probability'),('indicative_market','market_p_a')]:rows.append(dict(name=name,n=len(merged),accuracy=accuracy_score(merged.target,merged[col]>=.5),log_loss=log_loss(merged.target,merged[col]),brier=brier_score_loss(merged.target,merged[col])))
    merged['probability_difference']=merged.probability-merged.market_p_a
    merged.to_csv(REPORT_DIR/'free_odds_comparison.csv',index=False);pd.DataFrame(unmatched).to_csv(REPORT_DIR/'free_odds_unmatched.csv',index=False)
    result=dict(source_rows=len(odds),source_latest_date=str(odds.date_key.max()),matched_fights=len(matched),validation_overlap=len(merged),comparison_start=str(merged.event_date.min()),comparison_end=str(merged.event_date.max()),metrics=rows,limitations=['Timestamp records scraping, not quote availability.','Paired prices are not verified executable same-book odds.','Only exact event date and normalized pair names matched; no fuzzy guessing.','Development predictions selected using validation performance; no final-holdout overlap.','No ROI or timestamp-valid backtest claimed.'])
    (REPORT_DIR/'free_odds_summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()

"""Timestamped benchmark inference; no bets. Reversed order audited separately."""
import argparse
import json,hashlib
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import joblib
from ufc_predictor.config import PROCESSED_DIR,REPORT_DIR,MODEL_DIR
from ufc_predictor.features.asof import build_snapshots,STAT_KEYS


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--symmetric',action='store_true');parser.add_argument('--card',type=__import__('pathlib').Path,default=REPORT_DIR/'verified_upcoming_card.csv');parser.add_argument('--quotes',type=__import__('pathlib').Path,default=REPORT_DIR/'verified_card_odds.csv');args=parser.parse_args()
    alert=REPORT_DIR/'data_integrity_alert.json'
    if alert.exists() and json.loads(alert.read_text()).get('status')=='critical':
        raise SystemExit('New legacy-model forecasts blocked: historical totals failed audit. Rebuild and revalidate a replacement model first. Existing locks remain readable.')
    model_path=MODEL_DIR/('symmetric_age_logistic.joblib' if args.symmetric else 'frozen_age_logistic.joblib')
    now=datetime.now(timezone.utc)
    card=pd.read_csv(args.card);quotes=pd.read_csv(args.quotes)
    f=pd.read_parquet(PROCESSED_DIR/'fights.parquet');s=pd.read_parquet(PROCESSED_DIR/'fight_stats.parquet')
    dob=pd.to_datetime(pd.read_parquet(PROCESSED_DIR/'fighter_attributes.parquet').set_index('fighter_id').dob,errors='coerce')
    # Temporary query rows have no observed result/statistics and are never exported as history.
    pending=[];empty_stats=[]
    for row in card.to_dict('records'):
        fid='query_'+row['provider_event_id']
        pending.append(dict(fight_id=fid,event_date=row['ufc_event_date'],fighter_a_id=row['fighter_home_id'],fighter_b_id=row['fighter_away_id'],winner='no_contest',method=None,duration_seconds=np.nan))
        for fighter in [row['fighter_home_id'],row['fighter_away_id']]:empty_stats.append(dict(fight_id=fid,fighter_id=fighter,**{k:np.nan for k in STAT_KEYS}))
    history=build_snapshots(pd.concat([f,pd.DataFrame(pending)],ignore_index=True),pd.concat([s,pd.DataFrame(empty_stats)],ignore_index=True))
    bundle=joblib.load(model_path);model=bundle['model'];features=bundle['feature_columns']
    def inputs(row,reverse=False):
        fid='query_'+row['provider_event_id'];date=pd.Timestamp(row['ufc_event_date'])
        a,b=row['fighter_home_id'],row['fighter_away_id']
        if reverse:a,b=b,a
        ha=history[(history.fight_id==fid)&(history.fighter_id==a)].iloc[0];hb=history[(history.fight_id==fid)&(history.fighter_id==b)].iloc[0]
        x={c:ha[c[5:]]-hb[c[5:]] for c in features if c.startswith('diff_pre_')}
        aa=(date-dob[a]).days/365.2425 if pd.notna(dob[a]) else np.nan
        ab=(date-dob[b]).days/365.2425 if pd.notna(dob[b]) else np.nan
        # Standard three rounds; non-title five-round main event, as card sources list.
        x.update(a_age=aa,b_age=ab,diff_age=aa-ab,title_bout=False,scheduled_rounds=row.get('scheduled_rounds',3),overtime_rounds=0)
        return pd.DataFrame([x],columns=features),ha,hb
    result=[]
    for row in card.to_dict('records'):
        x,ha,hb=inputs(row);xr,_,_=inputs(row,True)
        p=float(model.predict_proba(x)[0,1]);rev=float(1-model.predict_proba(xr)[0,1])
        result.append(dict(**row,predicted_at=now.isoformat(),p_home=p,p_away=1-p,p_home_from_reversed_order=rev,order_sensitivity_pp=100*abs(p-rev),home_observed_fights=int(ha.pre_observed_fights),away_observed_fights=int(hb.pre_observed_fights),latest_history_date=str(max(ha.history_latest_date,hb.history_latest_date)),model_train_end=bundle['train_end']))
    pred=pd.DataFrame(result)
    merged=quotes.merge(pred[['provider_event_id','p_home','p_away','predicted_at','order_sensitivity_pp']],on='provider_event_id',validate='many_to_one')
    total=1/merged.decimal_odds_home+1/merged.decimal_odds_away
    merged['market_p_home']=(1/merged.decimal_odds_home)/total
    merged['probability_difference_home']=merged.p_home-merged.market_p_home
    merged['quoted_ev_home']=merged.p_home*merged.decimal_odds_home-1
    merged['quoted_ev_away']=merged.p_away*merged.decimal_odds_away-1
    consensus=merged.groupby('provider_event_id').agg(market_p_home_median=('market_p_home','median'),bookmakers=('bookmaker','nunique')).reset_index()
    pred=pred.merge(consensus,on='provider_event_id',validate='one_to_one');pred['difference_pp']=100*(pred.p_home-pred.market_p_home_median)
    stamp=now.strftime('%Y%m%dT%H%M%S%fZ');dest=REPORT_DIR/'live_predictions'/stamp;dest.mkdir(parents=True)
    pred.to_csv(dest/'card_predictions.csv',index=False);merged.to_csv(dest/'bookmaker_comparison.csv',index=False)
    (dest/'manifest.json').write_text(json.dumps(dict(model_name=model_path.name,predicted_at=now.isoformat(),model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),feature_columns=features,history_max_date=str(f.event_date.max()),card_sources=sorted(card.verification_source.unique().tolist()),notes=['Model training cutoff and history maximum are recorded separately.','Provider home is used as model A; reverse-order sensitivity is diagnostic only.','Odds collected before predictions; these are quoted comparisons, not synchronized executable offers.','No wager recommendation or live bet; no future result used.','All inputs/outputs stored with prediction timestamp.']),indent=2))
    print(pred[['fighter_home','fighter_away','p_home','market_p_home_median','difference_pp','order_sensitivity_pp']].to_string(index=False))
    print('Saved:',dest)

if __name__=='__main__':main()

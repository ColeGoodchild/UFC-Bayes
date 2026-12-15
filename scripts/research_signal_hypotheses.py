"""Fixed feature-family ablations and descriptive summaries on development only."""
import hashlib,json
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
from ufc_predictor.config import PROCESSED_DIR,REPORT_DIR
from ufc_predictor.features.signal_research import add_signal_features
from ufc_predictor.evaluation.research import SymmetricCandidate,metrics,event_bootstrap


def main():
    source=PROCESSED_DIR/'development_rolling_dataset.parquet';data=pd.read_parquet(source)
    fights=pd.read_parquet(PROCESSED_DIR/'fights.parquet');fights=fights[pd.to_datetime(fights.event_date)<pd.Timestamp('2025-01-01')]
    stats=pd.read_parquet(PROCESSED_DIR/'fight_stats.parquet');attrs=pd.read_parquet(PROCESSED_DIR/'fighter_attributes.parquet')
    data,groups=add_signal_features(data,fights,stats,attrs)
    base=json.loads((REPORT_DIR/'symmetric_summary.json').read_text())['features'];spec={'baseline':[],**groups}
    dest=REPORT_DIR/'signal_research'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');dest.mkdir(parents=True)
    protocol=dict(feature_groups=groups,years=list(range(2019,2025)),model='Same symmetric logistic C=1 for each family added separately to baseline; no hyperparameter search',
        inputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [source,PROCESSED_DIR/'fights.parquet',PROCESSED_DIR/'fight_stats.parquet',PROCESSED_DIR/'fighter_attributes.parquet']},
        caveats=['Development already inspected; no new holdout.','History starts 2014: observed mileage is not career damage.','Current stance/reach profiles are not proven as-of each historical fight.','Seven family contrasts: Bonferroni intervals control this run only, not all prior experimentation.'])
    (dest/'protocol.json').write_text(json.dumps(protocol,indent=2));frames=[]
    for year in range(2019,2025):
        tr=data.event_date<pd.Timestamp(year,1,1);te=data.event_date.dt.year.eq(year)
        for name,extra in spec.items():
            x=data[base+extra];m=SymmetricCandidate('symmetric_baseline').fit(x.loc[tr],data.loc[tr,'target'])
            p=m.probability(x.loc[te]);assert np.max(abs(p+m.probability(-x.loc[te])-1))<1e-10
            g=data.loc[te,['fight_id','event_id','event_date','target','a_pre_observed_fights','b_pre_observed_fights']].copy();g['candidate']=name;g['probability']=p;frames.append(g)
        print('Completed',year,flush=True)
    pred=pd.concat(frames,ignore_index=True);reference=pred[pred.candidate.eq('baseline')].set_index('fight_id');summaries=[]
    for name,g in pred.groupby('candidate'):
        for population in ['all','both_two_prior']:
            selected=g if population=='all' else g[g.a_pre_observed_fights.ge(2)&g.b_pre_observed_fights.ge(2)]
            q=reference.loc[selected.fight_id,'probability'].to_numpy()
            summaries.append(dict(candidate=name,population=population,**metrics(selected.target,selected.probability),**event_bootstrap(selected,q,draws=10000,alpha=.05/7)))
    pred.to_parquet(dest/'predictions.parquet',index=False);data[['fight_id','event_date']+sum(groups.values(),[])].to_parquet(dest/'candidate_features.parquet',index=False)
    (dest/'summary.json').write_text(json.dumps(summaries,indent=2))
    # One observation per mixed-stance bout, not duplicated fighter rows.
    mixed=data[(data.a_stance.eq('Southpaw')&data.b_stance.eq('Orthodox'))|(data.b_stance.eq('Southpaw')&data.a_stance.eq('Orthodox'))].copy()
    mixed['southpaw_won']=np.where(mixed.a_stance.eq('Southpaw'),mixed.target,1-mixed.target)
    mixed.groupby('weight_class').agg(n=('fight_id','size'),southpaw_win_rate=('southpaw_won','mean')).to_csv(dest/'stance_by_division.csv')
    (dest/'descriptive.json').write_text(json.dumps(dict(mixed_stance_bouts=len(mixed),southpaw_wins=int(mixed.southpaw_won.sum()),southpaw_win_rate=float(mixed.southpaw_won.mean()),profile_missing=attrs[['height_inches','reach_inches','stance','dob']].isna().mean().to_dict()),indent=2))
    print(pd.DataFrame(summaries)[['candidate','population','n','accuracy','log_loss']].to_string(index=False));print('Saved:',dest)

if __name__=='__main__':main()

"""Add readable metadata and derive percentages wherever count denominators exist."""
import json,sys
import pandas as pd
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ufc_predictor.config import DATA_DIR
from ufc_predictor.data.detailed_rounds import BREAKDOWNS

def main():
    directory=DATA_DIR/'notebook/detailed_rounds';r=pd.read_parquet(directory/'fighter_rounds_full.parquet');f=pd.read_parquet(directory/'fight_history_full.parquet')
    for prefix in ['sig_str','td']:r[prefix+'_percentage']=r[prefix+'_landed']/r[prefix+'_attempted'].replace(0,float('nan'))
    raw=pd.read_csv(DATA_DIR/'external/rounds/mma_competitions.csv');names={}
    for row in raw.to_dict('records'):
        for i in [1,2]:names[str(row[f'player{i}_url']).rstrip('/').split('/')[-1]]=row[f'player{i}']
    for file in (DATA_DIR/'external/official_rounds').glob('*.json'):
        for row in json.loads(file.read_text())['fighters']:names[row['fighter_id']]=row['fighter_name']
    names.update(pd.read_csv(DATA_DIR/'notebook/fighters.csv').set_index('fighter_id').fighter_name.to_dict())
    roster=pd.DataFrame([dict(fighter_id=k,fighter_name=v) for k,v in names.items()]).sort_values('fighter_id');roster.to_csv(directory/'fighter_names_all.csv',index=False)
    metadata=['event_date','event_id','fighter_a_id','fighter_b_id','weight_class']
    r=r.drop(columns=[c for c in metadata+['fighter_name','opponent_id','opponent_name'] if c in r]).merge(f[['fight_id']+metadata],on='fight_id',validate='many_to_one')
    r['fighter_name']=r.fighter_id.map(names);r['opponent_id']=r.fighter_b_id.where(r.fighter_id.eq(r.fighter_a_id),r.fighter_a_id);r['opponent_name']=r.opponent_id.map(names);r=r.drop(columns=['fighter_a_id','fighter_b_id'])
    assert not r.fighter_name.isna().any() and not r.opponent_name.isna().any()
    r.to_csv(directory/'fighter_rounds_full.csv',index=False);r.to_parquet(directory/'fighter_rounds_full.parquet',index=False)
    definitions=dict(observed_at='Direct source observation timestamp; retrospective provenance, never a predictor',fight_id='Stable internal bout key; mirror_ prefix is not a UFCStats fight ID',fighter_id='UFCStats fighter identity',round='One-based round number',round_seconds='Actual round duration in seconds; historical nonstandard lengths retained',knockdowns='KD knockdowns scored',sig_str_landed='Significant strikes landed',sig_str_attempted='Significant strikes attempted',total_str_landed='TOTAL STR: all strikes landed, not total significant strikes',total_str_attempted='All strikes attempted',td_landed='Takedowns completed',td_attempted='Takedowns attempted',sub_attempts='Submission attempts',reversals='Positional reversals',control_seconds='Control time in seconds; missing is not zero',sig_str_percentage='Exact significant strike landed/attempted ratio (0 to 1); missing if zero attempts',td_percentage='Exact takedown landed/attempted ratio (0 to 1); missing if zero attempts',sig_str_percentage_reported='Displayed SIG STR % / 100 where separately sourced; rounded and may be missing',td_percentage_reported='Displayed TD % / 100 where separately sourced; undefined/missing remains blank',breakdown_valid='Whether target and position counts passed partition checks',data_source='Direct source, stored mirror, or weaker legacy provenance',source_url='Primary source fight URL or event URL; supplemented mirror IDs are explicit',reported_percentage_source='Source used for displayed rounded percentages',source_record_key='Exact event ID plus paired fighter IDs in wide mirror',event_date='Event date metadata; target-fight context, not a predictor',event_id='Source event identity',fighter_name='Canonical known/source-reported name; join by ID',opponent_id='Opposing fighter identity',opponent_name='Opposing fighter name',weight_class='Source weight class/bout designation')
    for part in BREAKDOWNS:
        for suffix in ['landed','attempted']:definitions[part+'_'+suffix]=f'Significant strikes {suffix} '+('to '+part if part in ['head','body','leg'] else 'at '+part+' position')
    pd.DataFrame([dict(column=c,definition=definitions.get(c,'Source metadata'),missing_rows=int(r[c].isna().sum()),missing_fraction=float(r[c].isna().mean()),role='raw_round_statistic' if c not in metadata+['fight_id','fighter_id','fighter_name','opponent_id','opponent_name','data_source','source_url','source_record_key','reported_percentage_source','breakdown_valid','observed_at'] else 'metadata') for c in r]).to_csv(directory/'round_dictionary.csv',index=False)
    for name,cols in [('source_rejections',['event_id','fighter_a_id','fighter_b_id','existing_fight','reason']),('detail_core_disagreements',['fight_id','reason'])]:
        p=directory/(name+'.csv')
        if p.stat().st_size<=1:pd.DataFrame(columns=cols).to_csv(p,index=False)
    coverage=json.loads((directory/'coverage.json').read_text());coverage['round_columns']=len(r.columns);coverage['available_percentage_rows']={p:int(r[p+'_percentage'].notna().sum()) for p in ['sig_str','td']};(directory/'coverage.json').write_text(json.dumps(coverage,indent=2));print({'rows':len(r),'columns':len(r.columns),'fighter_names':len(roster)})
if __name__=='__main__':main()

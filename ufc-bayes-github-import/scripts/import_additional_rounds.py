"""Extend reconstructed rounds via exact event and fighter IDs from a second mirror."""
import hashlib,json,re
from datetime import datetime,timezone
import pandas as pd
from ufc_predictor.config import DATA_DIR,PROCESSED_DIR,REPORT_DIR
from ufc_predictor.features.asof import STAT_KEYS
from ufc_predictor.data.normalized import seconds

def main():
    path=DATA_DIR/'external'/'rounds'/'mma_competitions.csv';raw=pd.read_csv(path)
    fights=pd.read_parquet(PROCESSED_DIR/'fights.parquet');lookup={}
    for r in fights.to_dict('records'):
        key=(r['event_id'],*sorted([r['fighter_a_id'],r['fighter_b_id']]))
        if key in lookup:raise ValueError('Ambiguous event/fighter key')
        lookup[key]=r
    legacy=pd.read_parquet(PROCESSED_DIR/'fight_stats.parquet').set_index(['fight_id','fighter_id'])
    old=pd.read_parquet(PROCESSED_DIR/'fight_rounds.parquet');new=[];rejected=[];first=[];seen=set();overlap=0
    for r in raw.to_dict('records'):
        ids=[str(r['player1_url']).rstrip('/').split('/')[-1],str(r['player2_url']).rstrip('/').split('/')[-1]]
        key=(str(r['event_url']).rstrip('/').split('/')[-1],*sorted(ids))
        if key not in lookup:continue
        f=lookup[key];fid=f['fight_id']
        try:
            if fid in seen:raise ValueError('Duplicate mirror bout')
            seen.add(fid)
            if pd.Timestamp(r['event_date']).date()!=pd.Timestamp(f['event_date']).date() or int(r['round'])!=f['finish_round'] or seconds(r['time'])!=f['finish_time_seconds']:raise ValueError('Metadata mismatch')
            rows=[]
            for i,fighter in enumerate(ids,1):
                for rnd in range(1,int(f['finish_round'])+1):
                    duration=int(f['finish_time_seconds']) if rnd==f['finish_round'] else 300
                    out=dict(fight_id=fid,fighter_id=fighter,round=rnd,round_seconds=duration)
                    if not 0<duration<=300:raise ValueError('Nonstandard round duration')
                    prefix=f'p{i}_rd{rnd}_'
                    for src,dst in [('Sig_str','sig_str'),('Total_str','total_str'),('Td','td')]:
                        m=re.fullmatch(r'(\d+) of (\d+)',str(r[prefix+src]));a,b=map(int,m.groups())
                        if a>b:raise ValueError('Landed exceeds attempted')
                        out[dst+'_landed']=a;out[dst+'_attempted']=b
                    for src,dst in [('KD','knockdowns'),('Sub_att','sub_attempts'),('Rev','reversals')]:out[dst]=int(r[prefix+src])
                    out['control_seconds']=seconds(r[prefix+'Ctrl'])
                    if out['control_seconds'] is None or not 0<=out['control_seconds']<=duration:raise ValueError('Missing/invalid control')
                    rows.append(out)
            frame=pd.DataFrame(rows)
            total_match=all((frame[frame.fighter_id.eq(fighter)][STAT_KEYS].sum()==legacy.loc[(fid,fighter),STAT_KEYS]).all() for fighter in ids)
            r1_match=all((frame[frame.fighter_id.eq(fighter)&frame['round'].eq(1)][STAT_KEYS].iloc[0]==legacy.loc[(fid,fighter),STAT_KEYS]).all() for fighter in ids)
            if not total_match and not r1_match:raise ValueError('Neither totals nor round-one matches')
            if not total_match:first.append(fid)
            previous=old[old.fight_id.eq(fid)]
            if len(previous):
                a=frame.set_index(['fighter_id','round'])[STAT_KEYS].sort_index();b=previous.set_index(['fighter_id','round'])[STAT_KEYS].sort_index()
                if not a.equals(b.astype(a.dtypes)):raise ValueError('Mirror round disagreement')
                overlap+=1
            else:new.extend(rows)
        except (ValueError,TypeError,AttributeError,KeyError) as e:rejected.append(dict(fight_id=fid,reason=str(e)))
    combined=pd.concat([old,pd.DataFrame(new)],ignore_index=True)
    if combined.duplicated(['fight_id','fighter_id','round']).any():raise ValueError('Duplicate combined rows')
    combined.to_parquet(PROCESSED_DIR/'fight_rounds.parquet',index=False)
    combined.groupby(['fight_id','fighter_id'])[STAT_KEYS].sum().reset_index().to_parquet(PROCESSED_DIR/'round_reconstructed_totals.parquet',index=False)
    report=dict(source='https://github.com/DanMcInerney/mma-ai',source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),retrieved_at=datetime.now(timezone.utc).isoformat(),new_rows=len(new),combined_fights=int(combined.fight_id.nunique()),agreeing_overlap_fights=overlap,rejected=rejected,legacy_first_round_only_fights=first)
    (REPORT_DIR/'additional_round_import.json').write_text(json.dumps(report,indent=2))
    alert=json.loads((REPORT_DIR/'data_integrity_alert.json').read_text());previous=json.loads((REPORT_DIR/'round_import.json').read_text())['legacy_first_round_only_fights'];alert['affected_confirmed_fights']=len(set(first)|set(previous));alert['reconstructed_fights']=report['combined_fights'];(REPORT_DIR/'data_integrity_alert.json').write_text(json.dumps(alert,indent=2))
    print({k:v for k,v in report.items() if k not in ['legacy_first_round_only_fights','rejected']});print('Rejected:',len(rejected))
if __name__=='__main__':main()

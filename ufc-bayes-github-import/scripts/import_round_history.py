"""Import public UFCStats mirror rounds; require exact bout IDs and totals reconciliation."""
import argparse,hashlib,json,re,unicodedata
from datetime import datetime,timezone
from pathlib import Path
import pandas as pd
from ufc_predictor.config import DATA_DIR,PROCESSED_DIR,REPORT_DIR


def clean(x):
    return ' '.join(unicodedata.normalize('NFKD',str(x)).encode('ascii','ignore').decode().lower().split())


def main():
    p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,default=DATA_DIR/'external'/'rounds');p.add_argument('--download',action='store_true',help='Refresh the two public mirror CSVs before importing');args=p.parse_args()
    if args.download:
        import requests
        args.directory.mkdir(parents=True,exist_ok=True)
        for name in ['ufc_fight_stats.csv','ufc_fight_details.csv']:
            response=requests.get('https://raw.githubusercontent.com/Kairo-Angle/ufc/main/'+name,timeout=30);response.raise_for_status()
            if not response.text.startswith('EVENT,BOUT,'):raise ValueError('Unexpected mirror schema')
            (args.directory/name).write_text(response.text,encoding='utf-8')
    raw=pd.read_csv(args.directory/'ufc_fight_stats.csv');links=pd.read_csv(args.directory/'ufc_fight_details.csv')
    for d in [raw,links]:
        for c in ['EVENT','BOUT']:d[c]=d[c].map(clean)
    links['fight_id']=links.URL.str.rstrip('/').str.split('/').str[-1]
    links=links[['EVENT','BOUT','fight_id']].drop_duplicates()
    ambiguous=links.duplicated(['EVENT','BOUT'],keep=False)
    ambiguous_count=int(ambiguous.sum());links=links[~ambiguous]
    raw=raw.merge(links,on=['EVENT','BOUT'],validate='many_to_one')
    fights=pd.read_parquet(PROCESSED_DIR/'fights.parquet').set_index('fight_id')
    totals=pd.read_parquet(PROCESSED_DIR/'fight_stats.parquet').set_index(['fight_id','fighter_id'])
    names=pd.read_parquet(PROCESSED_DIR/'fighters.parquet').set_index('fighter_id').fighter_name.map(clean)
    rows=[];rejected=[];first_round_only=[];corrected=[]
    for fid,g in raw.groupby('fight_id'):
        if fid not in fights.index:continue
        f=fights.loc[fid];ids=[f.fighter_a_id,f.fighter_b_id];mapping={names[i]:i for i in ids}
        try:
            if len(mapping)!=2:raise ValueError('Ambiguous fighter names')
            bout=[]
            for r in g.to_dict('records'):
                fighter=mapping[clean(r['FIGHTER'])];rnd=int(re.fullmatch(r'Round (\d+)',str(r['ROUND']))[1])
                if not 1<=rnd<=f.finish_round:raise ValueError('Invalid round')
                duration=int(f.finish_time_seconds if rnd==f.finish_round else 300)
                if duration<=0 or duration>300:raise ValueError('Non-standard round duration')
                out=dict(fight_id=fid,fighter_id=fighter,round=rnd,round_seconds=duration)
                for src,dst in [('SIG.STR.','sig_str'),('TOTAL STR.','total_str'),('TD','td')]:
                    m=re.fullmatch(r'(\d+) of (\d+)',str(r[src]));a,b=map(int,m.groups())
                    if a>b:raise ValueError('Landed exceeds attempted')
                    out[dst+'_landed']=a;out[dst+'_attempted']=b
                for src,dst in [('KD','knockdowns'),('SUB.ATT','sub_attempts'),('REV.','reversals')]:out[dst]=int(r[src])
                a,b=map(int,str(r['CTRL']).split(':'));out['control_seconds']=a*60+b
                if not 0<=b<60 or not 0<=out['control_seconds']<=duration:raise ValueError('Invalid control time')
                bout.append(out)
            frame=pd.DataFrame(bout)
            if frame.duplicated(['fighter_id','round']).any():raise ValueError('Duplicate rounds')
            columns=['sig_str_landed','sig_str_attempted','total_str_landed','total_str_attempted','td_landed','td_attempted','knockdowns','sub_attempts','reversals','control_seconds']
            aggregate_matches=True;round_one_matches=True
            for fighter in ids:
                sub=frame[frame.fighter_id.eq(fighter)]
                if set(sub['round'])!=set(range(1,int(f.finish_round)+1)):raise ValueError('Incomplete rounds')
                old=totals.loc[(fid,fighter),columns].astype(float)
                aggregate_matches &= bool((sub[columns].sum()==old).all())
                round_one_matches &= bool((sub.set_index('round').loc[1,columns].astype(float)==old).all())
            if not aggregate_matches and not round_one_matches:raise ValueError('Neither totals nor round-one reconciliation matches')
            if not aggregate_matches:first_round_only.append(fid)
            for fighter in ids:
                corrected.append(dict(fight_id=fid,fighter_id=fighter,**frame[frame.fighter_id.eq(fighter)][columns].sum().to_dict()))
            rows.extend(bout)
        except (ValueError,KeyError,TypeError,AttributeError) as e:rejected.append(dict(fight_id=fid,reason=str(e)))
    if not rows:raise SystemExit('No validated rounds; existing outputs preserved')
    pd.DataFrame(corrected).to_parquet(PROCESSED_DIR/'round_reconstructed_totals.parquet',index=False)
    out=pd.DataFrame(rows);out.to_parquet(PROCESSED_DIR/'fight_rounds.parquet',index=False)
    report=dict(retrieved_at=datetime.now(timezone.utc).isoformat(),source='https://github.com/Kairo-Angle/ufc',source_files={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in args.directory.glob('*.csv')},legacy_first_round_only_fights=first_round_only,ambiguous_link_rows_excluded=ambiguous_count,rows=len(out),validated_fights=out.fight_id.nunique(),dataset_fights=len(fights),rejected=rejected,validation='Exact fight IDs/names and complete rounds. Ten statistics must match either legacy totals or legacy round one for BOTH fighters. Reconstructed totals stored separately; originals preserved.',historical_availability='Retrospective mirror; not authenticated historical snapshots')
    (REPORT_DIR/'round_import.json').write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items() if k not in ['rejected','source_files','legacy_first_round_only_fights']});print('Rejected:',len(rejected))

if __name__=='__main__':main()

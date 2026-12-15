"""Recover every stored round field; direct UFCStats observations take precedence."""
import hashlib,json,re,sys
from datetime import datetime,timezone
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ufc_predictor.config import DATA_DIR,REPORT_DIR
from ufc_predictor.data.normalized import seconds
from ufc_predictor.data.detailed_rounds import BREAKDOWNS,counts,validate_rows,round_duration
from ufc_predictor.features.asof import STAT_KEYS


def align_direct_fight(fight, existing):
    """Retain canonical corners/labels while comparing winner fighter identity."""
    def winner_id(row):
        return row['fighter_a_id'] if row['winner']=='A' else row['fighter_b_id'] if row['winner']=='B' else row['winner']
    disagreement=winner_id(fight)!=winner_id(existing)
    result=dict(fight)
    result.update(ufcstats_fight_id=fight['fight_id'],fight_id=existing['fight_id'],fighter_a_id=existing['fighter_a_id'],fighter_b_id=existing['fighter_b_id'],winner=existing['winner'])
    return result,disagreement


def main():
    dest=DATA_DIR/'notebook/detailed_rounds';dest.mkdir(parents=True,exist_ok=True)
    audited=pd.read_parquet(DATA_DIR/'notebook/audited_fights.parquet');basic=pd.read_parquet(DATA_DIR/'notebook/fighter_rounds.parquet')
    lookup={(f['event_id'],*sorted([f['fighter_a_id'],f['fighter_b_id']])):f for f in audited.to_dict('records')}
    frames={};extra=[];rejected=[];source=DATA_DIR/'external/rounds/mma_competitions.csv';raw=pd.read_csv(source);seen=set();metadata_issues=[]
    for row in raw.to_dict('records'):
        ids=[str(row[f'player{i}_url']).rstrip('/').split('/')[-1] for i in [1,2]];eventid=str(row['event_url']).rstrip('/').split('/')[-1];key=(eventid,*sorted(ids));existing=key in lookup
        try:
            if key in seen:raise ValueError('Duplicate event/fighter key')
            seen.add(key);rnd=int(row['round']);clock=seconds(str(row['time']));fmt=str(row['time_format']);scheduled=re.match(r'(\d+) Rnd',fmt);scheduled=int(scheduled[1]) if scheduled else None
            if clock is None or rnd<1:raise ValueError('Missing finish clock/round')
            if existing:
                f=lookup[key]
                if pd.Timestamp(row['event_date']).date()!=pd.Timestamp(f['event_date']).date() or rnd!=f['finish_round'] or clock!=f['finish_time_seconds']:raise ValueError('Mirror/known fight metadata conflict')
            else:
                identity='mirror_'+hashlib.sha256('|'.join(key).encode()).hexdigest()[:32]
                winner=ids[0] if row['result']=='W' else ids[1] if row['result']=='L' else None
                f=dict(fight_id=identity,event_id=eventid,event_date=pd.Timestamp(row['event_date']).date().isoformat(),fighter_a_id=ids[0],fighter_b_id=ids[1],winner='A' if winner==ids[0] else 'B' if winner==ids[1] else 'draw' if row['result']=='D' else 'no_contest',method=row['method'],finish_round=rnd,finish_time_seconds=clock,time_format=fmt,scheduled_rounds=scheduled,title_bout='title' in str(row['weightclass']).lower(),weight_class=row['weightclass'],overtime_rounds=0,fight_url=row['event_url'])
            records=[]
            for i,fighter in enumerate(ids,1):
                for number in range(1,rnd+1):
                    prefix=f'p{i}_rd{number}_';r=dict(fight_id=f['fight_id'],fighter_id=fighter,round=number,round_seconds=round_duration(f,number))
                    for src,dst in [('Sig_str','sig_str'),('Total_str','total_str'),('Td','td')]+[(x.title(),x) for x in BREAKDOWNS]:
                        a,b=counts(row[prefix+src]);r[dst+'_landed']=a if a is not None else np.nan;r[dst+'_attempted']=b if b is not None else np.nan
                    for src,dst in [('KD','knockdowns'),('Sub_att','sub_attempts'),('Rev','reversals')]:
                        x=row[prefix+src];r[dst]=int(x) if pd.notna(x) else np.nan
                    r['control_seconds']=seconds(str(row[prefix+'Ctrl']));r['sig_str_percentage_reported']=np.nan;r['td_percentage_reported']=np.nan
                    # Older UFCStats pages genuinely omit control time. Keep their
                    # available fields and outcome history; do not invent zeros.
                    r['control_seconds']=r['control_seconds'] if r['control_seconds'] is not None else np.nan
                    records.append(r)
            records=validate_rows(records,f);frame=pd.DataFrame(records);frame['data_source']='stored_ufcstats_mma_ai';frame['source_url']=row['event_url'];frame['source_record_key']='|'.join(key);frame['breakdown_valid']=True
            frames[f['fight_id']]=frame
            if not existing:
                f['duration_seconds']=sum(round_duration(f,n) for n in range(1,rnd+1));f['metadata_source']='stored_ufcstats_mma_ai';extra.append(f)
        except (ValueError,KeyError,TypeError) as e:rejected.append(dict(event_id=eventid,fighter_a_id=ids[0],fighter_b_id=ids[1],existing_fight=existing,reason=str(e)))
    known_ids=set(audited.fight_id);basic_groups={fid:g for fid,g in basic.groupby('fight_id')}
    # Align primary breakdowns to the already audited core rows. If a source
    # revision differs, do not silently replace the model's accepted core counts.
    current=basic.copy();current['breakdown_valid']=False
    additions=[]
    for fid,frame in frames.items():
        if fid not in known_ids:continue
        old=basic_groups.get(fid,pd.DataFrame(columns=['fighter_id','round'])).set_index(['fighter_id','round']);new=frame.set_index(['fighter_id','round'])
        if set(old.index)!=set(new.index) or any(not np.allclose(old.loc[ix,STAT_KEYS].astype(float),new.loc[ix,STAT_KEYS].astype(float),equal_nan=True) for ix in old.index):
            metadata_issues.append(dict(fight_id=fid,reason='Stored detail/core audit disagreement; no silent replacement'));continue
        additions.append(frame)
    if additions:
        add=pd.concat(additions);current=pd.concat([current[~current.fight_id.isin(add.fight_id)],add],ignore_index=True)
    # Secondary stored source includes reported percentages and exact fight URLs.
    source2=DATA_DIR/'external/rounds/ufc_fight_stats.csv';links=pd.read_csv(DATA_DIR/'external/rounds/ufc_fight_details.csv');raw2=pd.read_csv(source2)
    from ufc_predictor.data.detailed_rounds import reported_percentage
    from ufc_predictor.insights.rookies import normalize
    for d in [raw2,links]:
        for c in ['EVENT','BOUT']:d[c]=d[c].map(normalize)
    links['fight_id']=links.URL.str.rstrip('/').str.split('/').str[-1];links=links[['EVENT','BOUT','fight_id']].drop_duplicates();links=links[~links.duplicated(['EVENT','BOUT'],keep=False)]
    raw2=raw2.merge(links,on=['EVENT','BOUT'],validate='many_to_one');names=pd.read_csv(DATA_DIR/'notebook/fighters.csv').set_index('fighter_id').fighter_name.map(normalize)
    accepted=set(current[current.breakdown_valid].fight_id);known=audited.set_index('fight_id')
    for fid,g in raw2.groupby('fight_id'):
        if fid not in known.index:continue
        f=known.loc[fid].to_dict();f['fight_id']=fid;mapping={names.get(f[x]):f[x] for x in ['fighter_a_id','fighter_b_id']};records=[]
        try:
            for row in g.to_dict('records'):
                n=int(re.fullmatch(r'Round (\d+)',str(row['ROUND']))[1]);r=dict(fight_id=fid,fighter_id=mapping[normalize(row['FIGHTER'])],round=n,round_seconds=round_duration(f,n))
                for src,dst in [('SIG.STR.','sig_str'),('TOTAL STR.','total_str'),('TD','td')]+[(x.upper(),x) for x in BREAKDOWNS]:
                    a,b=counts(row[src]);r[dst+'_landed']=a if a is not None else np.nan;r[dst+'_attempted']=b if b is not None else np.nan
                for src,dst in [('KD','knockdowns'),('SUB.ATT','sub_attempts'),('REV.','reversals')]:r[dst]=int(row[src])
                r['control_seconds']=seconds(str(row['CTRL']));r['sig_str_percentage_reported']=reported_percentage(row['SIG.STR. %']);r['td_percentage_reported']=reported_percentage(row['TD %']);records.append(r)
            records=validate_rows(records,f);frame=pd.DataFrame(records).set_index(['fighter_id','round']);old=current[current.fight_id.eq(fid)].set_index(['fighter_id','round'])
            if set(old.index)!=set(frame.index):continue
            # Reported percentages are imported only where all corresponding
            # landed/attempted counts agree, independent of fight outcomes.
            for ix in old.index:
                if not np.allclose(old.loc[ix,STAT_KEYS].astype(float),frame.loc[ix,STAT_KEYS].astype(float),equal_nan=True):continue
                mask=current.fight_id.eq(fid)&current.fighter_id.eq(ix[0])&current['round'].eq(ix[1])
                if fid not in accepted:
                    for col in frame.columns:
                        if col not in ['fight_id']:current.loc[mask,col]=frame.loc[ix,col]
                    current.loc[mask,'breakdown_valid']=True;current.loc[mask,'data_source']='stored_ufcstats_kairo_angle'
                for col in ['sig_str_percentage_reported','td_percentage_reported']:current.loc[mask,col]=frame.loc[ix,col]
                current.loc[mask,'reported_percentage_source']='stored_ufcstats_kairo_angle'
                if fid not in accepted:current.loc[mask,'source_url']=f['fight_url']
        except (ValueError,KeyError,TypeError,AttributeError):continue
    # Supplementary source fights are historical inputs only; target labels
    # remain exactly those in the original audited feature table.
    extra_ids={x['fight_id'] for x in extra};allrounds=pd.concat([current]+[frames[x] for x in extra_ids],ignore_index=True)
    allfights=pd.concat([audited,pd.DataFrame(extra)],ignore_index=True);allfights['metadata_source']=allfights.metadata_source.fillna('audited_original_dataset')
    all_lookup={}
    date_pairs={}
    for row in allfights.to_dict('records'):
        key=(row['event_id'],*sorted([row['fighter_a_id'],row['fighter_b_id']]))
        all_lookup.setdefault(key,[]).append(row)
        date_pairs.setdefault((str(row['event_date'])[:10],*sorted([row['fighter_a_id'],row['fighter_b_id']])),[]).append(row)
    direct_count=0;direct_frames=[];direct_fights=[];direct_ids=set()
    for file in sorted((DATA_DIR/'external/official_rounds').glob('*.json')):
        payload=json.loads(file.read_text());f=payload['fight'];records=payload['rounds'];validate_rows(records,f);new=pd.DataFrame(records);new['data_source']='direct_ufcstats';new['source_url']=payload['source_url'];new['observed_at']=payload['observed_at'];new['breakdown_valid']=True
        key=(f['event_id'],*sorted([f['fighter_a_id'],f['fighter_b_id']]))
        candidates=all_lookup.get(key,[]) or date_pairs.get((str(f['event_date'])[:10],*sorted([f['fighter_a_id'],f['fighter_b_id']])),[])
        if len(candidates)>1:raise ValueError('Ambiguous direct fight identity')
        if candidates:
            existing=candidates[0]
            if any(str(f[k])!=str(existing[k]) for k in ['event_date','finish_round','finish_time_seconds']):
                metadata_issues.append(dict(fight_id=f['fight_id'],reason='Direct/source finish metadata disagreement; retained for review, not merged'));continue
            f,outcome_disagrees=align_direct_fight(f,existing)
            if outcome_disagrees:metadata_issues.append(dict(fight_id=existing['fight_id'],reason='Direct/source outcome disagreement; current audited label retained pending review'))
            new.fight_id=f['fight_id']
        f['metadata_source']='direct_ufcstats'
        if f['fight_id'] in direct_ids:raise ValueError('Duplicate direct canonical fight identity: '+f['fight_id'])
        direct_ids.add(f['fight_id']);direct_frames.append(new);direct_fights.append(f);direct_count+=1
    # Replace accepted direct bouts in a single batch, rather than copying
    # the entire historical frame for every checkpoint.
    if direct_frames:
        allrounds=pd.concat([allrounds[~allrounds.fight_id.isin(direct_ids)]]+direct_frames,ignore_index=True)
        allfights=pd.concat([allfights[~allfights.fight_id.isin(direct_ids)],pd.DataFrame(direct_fights)],ignore_index=True)
    allrounds['source_url']=allrounds.source_url.fillna(allrounds.fight_id.map(audited.set_index('fight_id').fight_url))
    allrounds=allrounds.sort_values(['fight_id','fighter_id','round']);allfights=allfights.sort_values(['event_date','fight_id'])
    for name,frame in [('fighter_rounds_full',allrounds),('fight_history_full',allfights),('source_rejections',pd.DataFrame(rejected,columns=['event_id','fighter_a_id','fighter_b_id','existing_fight','reason'])),('detail_core_disagreements',pd.DataFrame(metadata_issues,columns=['fight_id','reason']))]:
        frame.to_csv(dest/(name+'.csv'),index=False);frame.to_parquet(dest/(name+'.parquet'),index=False)
    observed=allrounds[allrounds.breakdown_valid.eq(True)]
    collection_path=REPORT_DIR/'detailed_ufcstats_collection.json'
    collection=json.loads(collection_path.read_text()) if collection_path.exists() else {}
    urls=collection.get('enumerated_fight_urls',[])
    imported_urls=set(allrounds.loc[allrounds.data_source.eq('direct_ufcstats'),'source_url'])
    full_site_complete=bool(collection.get('all_site_collection_complete') and urls and set(urls).issubset(imported_urls) and not metadata_issues)
    summary=dict(created_at=datetime.now(timezone.utc).isoformat(),round_rows=len(allrounds),fights_with_round_rows=allrounds.fight_id.nunique(),core_complete_fights=int(allrounds.groupby('fight_id')[STAT_KEYS].apply(lambda g:g.notna().all().all()).sum()),detailed_round_fights=int(allrounds.groupby('fight_id').breakdown_valid.all().sum()),missing_control_rows=int(allrounds.control_seconds.isna().sum()),fighters_with_rounds=allrounds.fighter_id.nunique(),detailed_rows=len(observed),existing_detailed_fights=len(set(observed.fight_id)&set(audited.fight_id)),additional_historical_fights=len(extra),direct_downloaded_fights=direct_count,stored_mirror_records=len(raw),mirror_rejections=len(rejected),core_disagreements=len(metadata_issues),full_site_collection_complete=full_site_complete,source_sha256={str(p.relative_to(DATA_DIR)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [source,source2]},notes=['Direct checkpoints and stored UFCStats-derived data are labeled separately. Collection completion is independently checked against enumerated URLs; see full_site_collection_complete.','Both per-round tables included. TOTAL STR means all strikes, not total significant strikes.','Percentages derive from count denominators; source-displayed percentages are kept separately where available. Zero attempts produce missing percentages.','Nonstandard historical round lengths use time-format metadata, never a blanket five-minute assumption.','Current outcomes remain audited labels; supplementary historical outcomes are source-derived and not as-of-attested.'])
    summary['missing_enumerated_direct_fights']=len(set(urls)-imported_urls)
    summary['collection_status']=collection.get('status','not_run')
    summary['direct_source_checkpoint_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((DATA_DIR/'external/official_rounds').glob('*.json'))}
    (dest/'coverage.json').write_text(json.dumps(summary,indent=2));print(json.dumps({k:v for k,v in summary.items() if k!='direct_source_checkpoint_sha256'},indent=2))
if __name__=='__main__':main()

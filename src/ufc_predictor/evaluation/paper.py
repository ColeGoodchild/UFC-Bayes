"""Pre-event fixed-rule paper ledger. Saved quotes are not verified execution."""
import hashlib,io,json
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd

RULES=dict(strategy='symmetric_draftkings_ev5_flat_v1',bookmaker='draftkings',min_expected_return=.05,stake_units=1.0,net_payout_stress=.02,max_quote_age_hours=24,selection='At most one side per fight, highest model expected return; deterministic side tie-break.',void_results=['draw','no_contest','cancelled'],snapshot_selection='Earliest available pre-event symmetric lock; later updates excluded for that event.',execution='Paper only; quote availability, bookmaker acceptance, account eligibility and actual execution are not verified.')


def lock_bytes(folder):
    names=['card_predictions.csv','bookmaker_comparison.csv','prediction_manifest.json']
    raw=[(folder/n).read_bytes() for n in names]
    digest=hashlib.sha256(b''.join(raw)).hexdigest()
    cfg=json.loads((folder/'lock.json').read_text())
    if digest!=folder.name or cfg['lock_id']!=digest:raise ValueError('Prediction lock integrity failure')
    return raw,cfg


def select(pred,quotes,policy):
    if pred.provider_event_id.duplicated().any():raise ValueError('Duplicate prediction IDs')
    quotes=quotes[quotes.bookmaker==policy['bookmaker']].copy()
    if quotes.provider_event_id.duplicated().any():raise ValueError('Duplicate bookmaker quote IDs')
    rows=[];coverage=[]
    for p in pred.to_dict('records'):
        available=quotes[quotes.provider_event_id==p['provider_event_id']]
        if available.empty:
            coverage.append(dict(provider_event_id=p['provider_event_id'],status='no_designated_bookmaker'));continue
        q=available.iloc[0]
        if any(p[c]!=q[c] for c in ['fighter_home_id','fighter_away_id']):raise ValueError('Quote fighter identities do not match')
        decision=pd.Timestamp(p['predicted_at']);collected=pd.Timestamp(q['odds_collected_at']);updated=pd.Timestamp(q['market_updated_at'])
        if any(t.tzinfo is None for t in [decision,collected,updated]):raise ValueError('Quote times require timezone')
        if max(collected,updated)>decision or decision-updated>pd.Timedelta(hours=policy['max_quote_age_hours']):raise ValueError('Quote unavailable or stale at prediction time')
        choices=[]
        for side in ['home','away']:
            probability=p['p_'+side];odds=float(q['decimal_odds_'+side])
            if not np.isfinite(probability) or not 0<=probability<=1 or not np.isfinite(odds) or odds<=1:raise ValueError('Invalid probability/price')
            choices.append(dict(provider_event_id=p['provider_event_id'],event_date=p['ufc_event_date'],event_name=p['event_name'],fighter_home=p['fighter_home'],fighter_away=p['fighter_away'],side=side,bookmaker=policy['bookmaker'],probability=probability,decimal_odds=odds,model_expected_return=probability*odds-1,stake_units=policy['stake_units'],predicted_at=p['predicted_at'],odds_collected_at=q['odds_collected_at'],market_updated_at=q['market_updated_at']))
        choice=sorted(choices,key=lambda r:(-r['model_expected_return'],r['side']))[0]
        chosen=choice['model_expected_return']>=policy['min_expected_return']
        coverage.append(dict(provider_event_id=p['provider_event_id'],status='selected' if chosen else 'below_threshold'))
        if chosen:rows.append(choice)
    cols=['provider_event_id','event_date','event_name','fighter_home','fighter_away','side','bookmaker','probability','decimal_odds','model_expected_return','stake_units','predicted_at','odds_collected_at','market_updated_at']
    return pd.DataFrame(rows,columns=cols),pd.DataFrame(coverage)


def create_paper_lock(reports,now=None):
    reports=Path(reports);now=now or datetime.now(timezone.utc)
    candidates=[]
    for file in (reports/'prospective').glob('*/lock.json'):
        raw,cfg=lock_bytes(file.parent);pred=pd.read_csv(io.BytesIO(raw[0]))
        if cfg['candidate']=='symmetric_age_logistic.joblib':candidates.append((cfg['prediction_time'],file.parent,pred,raw,cfg))
    if not candidates:raise ValueError('No symmetric prediction locks')
    root=reports/'paper_evaluation';root.mkdir(parents=True,exist_ok=True)
    existing=list(root.glob('*/paper_lock.json'))
    registered={}
    model_hash=None
    for file in existing:
        _,policy,saved_pred=verify_paper_lock(file.parent)
        if any(policy[key]!=value for key,value in RULES.items()):raise ValueError('Existing paper protocol differs; do not retune this cohort')
        model_hash=model_hash or policy['model_sha256']
        if model_hash!=policy['model_sha256']:raise ValueError('Mixed model versions in strategy cohort')
        registered[(str(saved_pred.ufc_event_date.iloc[0]),saved_pred.event_name.iloc[0])]=file.parent
    earliest={}
    for candidate in sorted(candidates,key=lambda c:(c[0],str(c[1]))):
        pred=candidate[2]
        if pred.ufc_event_date.nunique()!=1 or pred.event_name.nunique()!=1:raise ValueError('One event required')
        event=(str(pred.ufc_event_date.iloc[0]),pred.event_name.iloc[0])
        earliest.setdefault(event,candidate)
    eligible=[]
    for event,candidate in earliest.items():
        if event in registered:continue
        if pd.to_datetime(candidate[2].ufc_event_date,utc=True).min()<=pd.Timestamp(now):continue
        if model_hash and candidate[4]['model_sha256']!=model_hash:raise ValueError('Model changed; register a separate future cohort')
        eligible.append(candidate)
    if not eligible:
        if registered:return sorted(registered.values())[-1]
        raise ValueError('Paper strategy must be locked before event-date midnight UTC')
    _,source,pred,raw,cfg=sorted(eligible,key=lambda c:(c[0],str(c[1])))[0]
    policy=dict(**RULES,registered_at=now.isoformat(),model_sha256=cfg['model_sha256'],prediction_lock_id=source.name,notes=['Protocol selected before future outcomes; not an external trusted timestamp.','Strategy chosen using research judgment; future result must not be used to retune this same test.','Positive point ROI alone does not demonstrate a repeatable positive expected return.'])
    quotes=pd.read_csv(io.BytesIO(raw[1]));bets,coverage=select(pred,quotes,policy)
    policy_raw=json.dumps(policy,sort_keys=True,indent=2).encode();bet_raw=bets.to_csv(index=False).encode();coverage_raw=coverage.to_csv(index=False).encode()
    # Embed the original prediction evidence so scoring survives missing source folders.
    all_raw=[policy_raw,bet_raw,coverage_raw,*raw]
    digest=hashlib.sha256(b''.join(all_raw)).hexdigest();target=root/digest
    target.mkdir(exist_ok=False)
    for name,blob in zip(['policy.json','paper_selections.csv','coverage.csv','source_predictions.csv','source_quotes.csv','source_manifest.json'],all_raw):(target/name).write_bytes(blob)
    (target/'paper_lock.json').write_text(json.dumps(dict(paper_lock_id=digest,prediction_lock_id=source.name,registered_at=now.isoformat(),selected=len(bets),covered_fights=len(coverage),model_sha256=cfg['model_sha256']),indent=2))
    return target


def verify_paper_lock(folder):
    folder=Path(folder)
    names=['policy.json','paper_selections.csv','coverage.csv','source_predictions.csv','source_quotes.csv','source_manifest.json']
    raw=[(folder/n).read_bytes() for n in names];cfg=json.loads((folder/'paper_lock.json').read_text())
    if hashlib.sha256(b''.join(raw)).hexdigest()!=folder.name or cfg['paper_lock_id']!=folder.name:raise ValueError('Paper lock integrity failure')
    policy=json.loads(raw[0]);pred=pd.read_csv(io.BytesIO(raw[3]))
    if hashlib.sha256(b''.join(raw[3:])).hexdigest()!=cfg['prediction_lock_id'] or policy['prediction_lock_id']!=cfg['prediction_lock_id']:raise ValueError('Source lock mismatch')
    if cfg['registered_at']!=policy['registered_at'] or cfg['model_sha256']!=policy['model_sha256'] or cfg['selected']!=len(pd.read_csv(io.BytesIO(raw[1]))):raise ValueError('Paper metadata mismatch')
    if pd.Timestamp(policy['registered_at'])>=pd.to_datetime(pred.ufc_event_date,utc=True).min():raise ValueError('Policy was not registered before event')
    return pd.read_csv(io.BytesIO(raw[1])),policy,pred


def settle(folder,results,now=None):
    now=now or datetime.now(timezone.utc);bets,policy,pred=verify_paper_lock(folder)
    if pd.Timestamp(now)<pd.to_datetime(pred.ufc_event_date,utc=True).max()+pd.Timedelta(days=1):raise ValueError('Event-date UTC day has not ended')
    required=['provider_event_id','result','result_observed_at','result_source_url']
    if not set(required).issubset(results):raise ValueError('Missing outcome provenance')
    if results[required].isna().any().any() or results.provider_event_id.duplicated().any():raise ValueError('Incomplete or duplicate outcomes')
    if not set(results.provider_event_id).issubset(set(pred.provider_event_id)):raise ValueError('Unknown outcome IDs')
    if not results.result.isin(['home','away','draw','no_contest','cancelled']).all():raise ValueError('Invalid outcome')
    if any(pd.Timestamp(t).tzinfo is None for t in results.result_observed_at):raise ValueError('Outcome observations require timezone')
    observed=pd.to_datetime(results.result_observed_at,utc=True)
    cutoff=pd.to_datetime(pred.ufc_event_date,utc=True).max()+pd.Timedelta(days=1)
    if ((observed<cutoff)|(observed>pd.Timestamp(now))).any():raise ValueError('Outcome observation outside valid post-event window')
    from urllib.parse import urlparse
    for r in results.to_dict('records'):
        url=urlparse(str(r['result_source_url']))
        valid=url.scheme in ['http','https'] and url.hostname=='ufcstats.com' and url.path.startswith('/fight-details/')
        # Official UFC editorial results are valid when UFCStats is unavailable.
        valid=valid or (url.scheme=='https' and url.hostname in ['ufc.com','www.ufc.com','jp.ufc.com'] and url.path.startswith(('/news/','/athlete/')))
        if not valid:raise ValueError('Expected official outcome source URL')
    rows=bets.merge(results[required],on='provider_event_id',how='left',validate='one_to_one')
    rows['status']=np.where(rows.result.isna(),'pending',np.where(rows.result.isin(policy['void_results']),'void','settled'))
    decisive=rows.status.eq('settled');won=rows.side.eq(rows.result)
    rows['profit_units']=np.where(decisive,np.where(won,rows.stake_units*(rows.decimal_odds-1),-rows.stake_units),np.where(rows.status.eq('void'),0,np.nan))
    rows['stressed_profit_units']=np.where(decisive,np.where(won,rows.stake_units*(rows.decimal_odds-1)*(1-policy['net_payout_stress']),-rows.stake_units),np.where(rows.status.eq('void'),0,np.nan))
    risked=float(rows.loc[decisive,'stake_units'].sum());profit=float(rows.profit_units.sum());stressed=float(rows.stressed_profit_units.sum())
    summary=dict(paper_lock_id=Path(folder).name,scored_at=now.isoformat(),selected=len(rows),settled=int(decisive.sum()),pending=int(rows.status.eq('pending').sum()),void=int(rows.status.eq('void').sum()),settled_stake_units=risked,net_units=profit,paper_roi=profit/risked if risked else None,stressed_net_units=stressed,stressed_roi=stressed/risked if risked else None,execution_verified=False,demonstrated_positive_return=False,notes=['Paper quote return only, not realized account profit.','Draw/NC/cancellation are void under this paper protocol; actual bookmaker rules must be checked separately.','Pending selections excluded from ROI denominator and reported explicitly.','No single-event positive return establishes repeatable profitability. Source URLs retain provenance but are not independently authenticated.','Cloud deployment/productization remains blocked pending credible prospective positive-return evidence.'])
    return rows,summary


def cohort_report(root):
    """Event-cluster uncertainty; descriptive monitoring, never automatic deployment."""
    root=Path(root)
    review=None
    protocol_path=root/'primary_review_protocol.json'
    if protocol_path.exists():
        if hashlib.sha256(protocol_path.read_bytes()).hexdigest()!=(root/'primary_review_protocol.sha256').read_text().strip():raise ValueError('Primary review protocol changed')
        review=json.loads(protocol_path.read_bytes())
    events=[];pending_total=0;selected_total=0
    for marker in sorted(Path(root).glob('*/paper_lock.json')):
        bets,policy,pred=verify_paper_lock(marker.parent)
        selected_total+=len(bets)
        scores=sorted((marker.parent/'scores').glob('*/summary.json'))
        if not scores:
            pending_total+=len(bets);continue
        score=json.loads(scores[-1].read_text())
        if 'evidence_hashes' in score:load_score(marker.parent,scores[-1].parent)
        if score['paper_lock_id']!=marker.parent.name:raise ValueError('Score belongs to another paper lock')
        # Recompute from retained outcome rows rather than trusting edited summary numbers.
        settled_file=scores[-1].parent/'settled_selections.csv'
        saved=pd.read_csv(settled_file)
        outcomes=saved[saved.result.notna()][['provider_event_id','result','result_observed_at','result_source_url']]
        _,recomputed=settle(marker.parent,outcomes,now=datetime.fromisoformat(score['scored_at']))
        for key in ['settled','pending','void','settled_stake_units','net_units','stressed_net_units']:
            if recomputed[key]!=score[key]:raise ValueError('Paper score does not match retained outcome evidence')
        pending_total+=score['pending']
        if score['settled_stake_units']:
            events.append(dict(event_date=str(pred.ufc_event_date.iloc[0]),event_name=pred.event_name.iloc[0],model_sha256=policy['model_sha256'],stake=score['settled_stake_units'],profit=score['net_units'],stressed=score['stressed_net_units'],settled=score['settled']))
    if len({(e['event_date'],e['event_name']) for e in events})!=len(events):raise ValueError('Duplicate event strategy evaluations')
    if len({e['model_sha256'] for e in events})>1:raise ValueError('Mixed model cohort')
    stake=sum(e['stake'] for e in events);profit=sum(e['profit'] for e in events);stress=sum(e['stressed'] for e in events)
    interval=stress_interval=None
    if len(events)>=2:
        values=np.array([[e['stake'],e['profit'],e['stressed']] for e in events])
        sums=values[np.random.default_rng(42).integers(0,len(values),size=(5000,len(values)))].sum(axis=1)
        interval=np.quantile(sums[:,1]/sums[:,0],[.025,.975]).tolist();stress_interval=np.quantile(sums[:,2]/sums[:,0],[.025,.975]).tolist()
    return dict(primary_review_protocol=review,registered_cards=len(list(root.glob('*/paper_lock.json'))),events_with_settled_selections=len(events),selected=selected_total,settled=sum(e['settled'] for e in events),pending=pending_total,settled_stake_units=stake,net_units=profit,paper_roi=profit/stake if stake else None,stressed_roi=stress/stake if stake else None,event_bootstrap_paper_roi_95ci=interval,event_bootstrap_stressed_roi_95ci=stress_interval,demonstrated_positive_return=False,cloud_productization_gate='blocked pending reviewed positive-return evidence',notes=['Descriptive ongoing monitoring; repeated looks do not constitute a predeclared significance test.','Few event clusters give unreliable intervals; one profitable card proves nothing.','Paper prices are not verified executable prices. Independent source/execution validation and a fixed review horizon are required before claiming demonstrated profitability.','No cloud deployment or productization is triggered by this report.'])


def save_score(folder, results, now=None):
    """Append outcome evidence, refusing dropped results and silent corrections."""
    folder=Path(folder)
    bets,policy,pred=verify_paper_lock(folder)
    required=['provider_event_id','fighter_home_id','fighter_away_id','result','result_observed_at','result_source_url']
    if not set(required).issubset(results):raise ValueError('Outcome fighter identities are required')
    joined=results.merge(pred[['provider_event_id','fighter_home_id','fighter_away_id']],on='provider_event_id',suffixes=('','_locked'),validate='one_to_one')
    if len(joined)!=len(results) or any(not joined[c].eq(joined[c+'_locked']).all() for c in ['fighter_home_id','fighter_away_id']):raise ValueError('Outcome identities differ from locked fighters')
    rows,summary=settle(folder,results,now)
    previous=sorted((folder/'scores').glob('*/summary.json'))
    if previous:
        old_folder=previous[-1].parent;old_summary=json.loads(previous[-1].read_text())
        if (old_folder/'outcomes.csv').exists():
            load_score(folder,old_folder)
            old=pd.read_csv(old_folder/'outcomes.csv')
        else:
            old=pd.read_csv(old_folder/'settled_selections.csv');old=old[old.result.notna()]
        new=results.set_index('provider_event_id');old=old.set_index('provider_event_id')
        if not set(old.index).issubset(new.index):raise ValueError('New score drops recorded outcomes')
        if not old.result.equals(new.loc[old.index,'result']):raise ValueError('Conflicting outcome requires separate correction review')
        if pd.Timestamp(summary['scored_at'])<=pd.Timestamp(old_summary['scored_at']):raise ValueError('Score timestamps must increase')
    stamp=pd.Timestamp(summary['scored_at']).strftime('%Y%m%dT%H%M%S%fZ')
    dest=folder/'scores'/stamp;dest.mkdir(parents=True,exist_ok=False)
    results[required].to_csv(dest/'outcomes.csv',index=False);rows.to_csv(dest/'settled_selections.csv',index=False)
    summary['evidence_hashes']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in dest.glob('*.csv')}
    payload=json.dumps(summary,sort_keys=True,indent=2).encode();(dest/'summary.json').write_bytes(payload)
    (dest/'summary.sha256').write_text(hashlib.sha256(payload).hexdigest())
    return dest


def load_score(folder, score_folder):
    directory=Path(score_folder);payload=(directory/'summary.json').read_bytes()
    if hashlib.sha256(payload).hexdigest()!=(directory/'summary.sha256').read_text().strip():raise ValueError('Score summary integrity failure')
    summary=json.loads(payload)
    if set(summary['evidence_hashes'])!={'outcomes.csv','settled_selections.csv'}:raise ValueError('Incomplete score evidence')
    for name,digest in summary['evidence_hashes'].items():
        if hashlib.sha256((directory/name).read_bytes()).hexdigest()!=digest:raise ValueError('Score evidence integrity failure')
    rows,recomputed=settle(folder,pd.read_csv(directory/'outcomes.csv'),datetime.fromisoformat(summary['scored_at']))
    for key,value in recomputed.items():
        if summary[key]!=value:raise ValueError('Score differs from outcome evidence')
    pd.testing.assert_frame_equal(rows,pd.read_csv(directory/'settled_selections.csv'),check_dtype=False,atol=1e-12,rtol=1e-12)
    return rows,summary

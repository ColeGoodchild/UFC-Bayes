"""Historical performance relative to opponent profiles known before each bout."""
from collections import defaultdict
import numpy as np
import pandas as pd


def build_opponent_adjusted(fights,stats):
    fights=fights.copy();fights['event_date']=pd.to_datetime(fights.event_date).dt.normalize()
    if fights.fight_id.duplicated().any() or stats.duplicated(['fight_id','fighter_id']).any():raise ValueError('Duplicate source keys')
    lookup={(r['fight_id'],r['fighter_id']):r for r in stats.to_dict('records')}
    history=defaultdict(list);totals=defaultdict(lambda:dict(minutes=0.,sig=0.,allowed_sig=0.,td=0.,allowed_td=0.));elo=defaultdict(lambda:1500.)
    rows=[]
    for day,group in fights.sort_values(['event_date','fight_id']).groupby('event_date',sort=True):
        pending=[];elo_updates=defaultdict(float)
        for fight in group.to_dict('records'):
            ids=[fight['fighter_a_id'],fight['fighter_b_id']]
            for i,fid in enumerate(ids):
                opponent=ids[1-i];h=history[fid]
                row=dict(fight_id=fight['fight_id'],fighter_id=fid,event_date=day,opponent_history_latest_date=max((r['date'] for r in h),default=pd.NaT))
                row['pre_opponent_elo_mean']=float(np.mean([r['opponent_elo'] for r in h])) if h else np.nan
                wins=[r for r in h if r['won']]
                row['pre_win_opponent_elo_mean']=float(np.mean([r['opponent_elo'] for r in wins])) if wins else np.nan
                for metric in ['sig_offense_residual','sig_defense_residual','td_offense_residual','td_defense_residual']:
                    valid=[r for r in h if np.isfinite(r[metric])]
                    minutes=sum(r['minutes'] for r in valid)
                    row['pre_adjusted_'+metric]=sum(r[metric]*r['minutes'] for r in valid)/minutes if minutes>0 else np.nan
                row['pre_adjusted_observed_fights']=sum(np.isfinite(r['sig_offense_residual']) for r in h)
                rows.append(row)
                own=lookup.get((fight['fight_id'],fid),{});opp=lookup.get((fight['fight_id'],opponent),{})
                minutes=float(fight.get('duration_seconds',np.nan))/60
                values=[own.get('sig_str_landed',np.nan),opp.get('sig_str_landed',np.nan),own.get('td_landed',np.nan),opp.get('td_landed',np.nan)]
                complete=np.isfinite(minutes) and minutes>0 and all(pd.notna(v) and v>=0 for v in values)
                baseline=totals[opponent]
                record=dict(date=day,opponent_elo=elo[opponent],won=fight['winner']==('A' if i==0 else 'B'),minutes=minutes)
                for metric in ['sig_offense_residual','sig_defense_residual','td_offense_residual','td_defense_residual']:record[metric]=np.nan
                # Require at least 15 earlier observed statistical minutes for the opponent baseline.
                if complete and baseline['minutes']>=15:
                    record.update(sig_offense_residual=values[0]/minutes-baseline['allowed_sig']/baseline['minutes'],sig_defense_residual=baseline['sig']/baseline['minutes']-values[1]/minutes,td_offense_residual=15*(values[2]/minutes-baseline['allowed_td']/baseline['minutes']),td_defense_residual=15*(baseline['td']/baseline['minutes']-values[3]/minutes))
                pending.append((fid,record,dict(minutes=minutes,sig=values[0],allowed_sig=values[1],td=values[2],allowed_td=values[3]) if complete else None))
            if fight['winner'] not in ('A','B','draw','no_contest'):raise ValueError('Unknown outcome')
            if fight['winner']!='no_contest':
                expected=1/(1+10**((elo[ids[1]]-elo[ids[0]])/400));score=1 if fight['winner']=='A' else 0 if fight['winner']=='B' else .5
                delta=32*(score-expected);elo_updates[ids[0]]+=delta;elo_updates[ids[1]]-=delta
        for fid,record,stat in pending:
            history[fid].append(record)
            if stat:
                for key,value in stat.items():totals[fid][key]+=value
        for fid,delta in elo_updates.items():elo[fid]+=delta
    output=pd.DataFrame(rows)
    if (output.opponent_history_latest_date.notna() & (output.opponent_history_latest_date>=output.event_date)).any():raise ValueError('Same-day history leakage')
    return output


def add_adjusted_differences(data,profiles):
    result=data.copy();columns=[c for c in profiles if c.startswith('pre_')]
    for side in ['a','b']:
        part=profiles[['fight_id','fighter_id']+columns].rename(columns={'fighter_id':f'fighter_{side}_id',**{c:f'{side}_{c}' for c in columns}})
        result=result.merge(part,on=['fight_id',f'fighter_{side}_id'],validate='one_to_one')
    for column in columns:result['diff_'+column]=result['a_'+column]-result['b_'+column]
    return result

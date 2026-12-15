"""Descriptive rookie profiles. DWCS appearances never count as UFC bouts."""
import json,unicodedata
from pathlib import Path
import pandas as pd
from ..config import PROCESSED_DIR,DATA_DIR
from .facts import fighter_facts
from .career import history_source,career_context,validate_review


def normalize(name):return ' '.join(unicodedata.normalize('NFKD',str(name)).encode('ascii','ignore').decode().lower().split())

def load_json(path,default):return json.loads(path.read_text()) if path.exists() else default

def matchup_profiles(pred,processed=PROCESSED_DIR,external=None,audited=False,detailed=False):
    processed=Path(processed);external=Path(external or DATA_DIR/'external')
    source=history_source(DATA_DIR,processed,audited,detailed)
    if source is None:return []
    fights=pd.read_parquet(source);fights.loc[fights.method.str.startswith('TKO',na=False),'method']='KO/TKO';attrs=pd.read_parquet(processed/'fighter_attributes.parquet').drop_duplicates('fighter_id',keep='last').set_index('fighter_id')
    career=load_json(external/'career_profiles.json',{'profiles':[]})['profiles'];dwcs=load_json(external/'dwcs_prospects.json',{'prospects':[]})['prospects']
    reviewed=[p for p in load_json(external/'dashboard_fighter_context.json',{'profiles':[]})['profiles'] if validate_review(p)]
    # Require a unique exact normalized name; no fuzzy identity joins.
    def match(rows,name):
        found=[r for r in rows if normalize(r['fighter_name'])==normalize(name)]
        return found[0] if len(found)==1 else None
    output=[]
    for r in pred.to_dict('records'):
        result=dict(provider_event_id=r['provider_event_id'],probabilities_modified=False,profile_context='Descriptive enrichment retrieved after prediction; not part of the frozen model.')
        for side in ['home','away']:
            fid=r.get('fighter_'+side+'_id');name=r['fighter_'+side]
            history_end=r.get('latest_history_date');history_end=history_end if pd.notna(history_end) else None
            fact=fighter_facts(fights,fid,r['ufc_event_date'],history_end) if fid else None
            entries=fact['recent_bouts'] if fact else []
            historical=fights[(pd.to_datetime(fights.event_date)<pd.Timestamp(r['ufc_event_date'])) & (fights.fighter_a_id.eq(fid)|fights.fighter_b_id.eq(fid))]
            if history_end:historical=historical[pd.to_datetime(historical.event_date)<=pd.Timestamp(history_end)]
            wins=historical[((historical.fighter_a_id.eq(fid))&historical.winner.eq('A'))|((historical.fighter_b_id.eq(fid))&historical.winner.eq('B'))]
            n=int(r.get(side+'_observed_fights',len(historical)));a=attrs.loc[fid] if fid in attrs.index else None
            def numeric(key):
                x=a[key] if a is not None else None
                return float(x) if x is not None and pd.notna(x) else None
            birthday=pd.to_datetime(a.dob,errors='coerce') if a is not None else pd.NaT
            profile=dict(fighter_id=fid,fighter_name=name,label='Rookie' if n<2 else 'Experienced',observed_ufc_bouts=n,history_scope='Observed UFC history since dataset start; DWCS excluded',ufc_wins=len(wins),ufc_finish_rate=float(wins.method.isin(['KO/TKO','Submission']).mean()) if len(wins) else None,finish_rate_denominator='wins, not all bouts',decisive_streak=len(fact['streak_evidence']) if fact else 0,streak_outcome=fact['streak_evidence'][-1]['outcome'] if fact and fact['streak_evidence'] else None,streak_rule='Observed decisive UFC bouts; draws/NC skipped',age_years=(pd.Timestamp(r['ufc_event_date'])-birthday).days/365.2425 if pd.notna(birthday) else None,height_inches=numeric('height_inches'),reach_inches=numeric('reach_inches'),recent_bouts=entries,career=match(career,name),dwcs=match(dwcs,name),uncertainty='Limited UFC evidence; probability calibration for rookies is not established.' if n<2 else None)
            candidates=[p for p in reviewed if p.get('fighter_id')==fid and normalize(p['fighter_name'])==normalize(name)]
            review=candidates[0] if len(candidates)==1 else None
            if review:
                profile['career']=career_context(review,r['ufc_event_date'])
                profile['attribute_sources']=dict(review.get('field_sources',{}))
                profile['validation_notes']=review.get('validation_notes',[])
                if review.get('dob'):
                    profile['age_years']=(pd.Timestamp(r['ufc_event_date'])-pd.Timestamp(review['dob'])).days/365.2425
                    profile['age_basis']='Age at event from reviewed date of birth'
                elif review.get('reported_age') is not None:
                    profile['age_years']=review['reported_age'];profile['age_basis']='Reported age at source retrieval; exact DOB unavailable'
                for key in ['height_inches','reach_inches']:
                    if review.get(key) is not None:profile[key]=review[key]
                profile['missing_fields']=[key for key in ['age_years','height_inches','reach_inches'] if profile[key] is None]
            else:
                profile['attribute_sources']={'dataset':a.source_url if a is not None and 'source_url' in a else None}
                profile['validation_notes']=[]
                profile['missing_fields']=[key for key in ['age_years','height_inches','reach_inches'] if profile[key] is None]
            profile['history_evidence']=fact
            profile['history_source']=str(source.relative_to(DATA_DIR)) if source.is_relative_to(DATA_DIR) else source.name
            result[side]=profile
        for side,other in [('home','away'),('away','home')]:
            for k in ['age_years','height_inches','reach_inches']:
                a=result[side][k];b=result[other][k];result[side][k+'_difference']=a-b if a is not None and b is not None else None
        a=result['home'].get('career');b=result['away'].get('career')
        ca=a.get('competition') if a else None;cb=b.get('competition') if b else None
        qa=ca.get('record_adjusted_performance') if ca else None;qb=cb.get('record_adjusted_performance') if cb else None
        result['rookie_comparison']=dict(both_rookies=result['home']['label']=='Rookie' and result['away']['label']=='Rookie',record_adjusted_difference=qa-qb if qa is not None and qb is not None else None,probabilities_modified=False,interpretation='Difference in exploratory recent record-adjusted performance points; not an estimated win-probability edge.')
        output.append(result)
    return output

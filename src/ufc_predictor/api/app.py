"""Read-only dashboard API over locked prediction artifacts."""
import json,re,os,hashlib
from datetime import datetime,timezone
from pathlib import Path
import pandas as pd
from fastapi import FastAPI,HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from ..config import REPORT_DIR, DATA_DIR, DASHBOARD_EV_STAKE
from ..storage.database import Database, IntegrityError
from ..operations.collection import CollectionLedger


def records(frame):
    # JSON-native values, with missing numerics serialized as null.
    return json.loads(frame.to_json(orient='records'))


def create_app(reports_root=REPORT_DIR, database_path=None):
    root=Path(reports_root)
    store=Database(database_path or os.environ.get("UFC_DATABASE_PATH") or root/"dashboard.sqlite3")
    store.import_reports(root)
    app=FastAPI(title='UFC Prediction Dashboard API',version='0.1.0')
    static=Path(__file__).parent/'static'
    app.mount('/static',StaticFiles(directory=static),name='static')
    @app.get('/',include_in_schema=False)
    def dashboard():return FileResponse(static/'index.html')
    def locks():return store.locks()
    def resolve(lock_id):
        if not re.fullmatch('[a-f0-9]{64}',lock_id):raise HTTPException(404,'Card not found')
        try:return store.snapshot(lock_id)
        except KeyError:raise HTTPException(404,'Card not found') from None
        except IntegrityError:raise HTTPException(409,'Prediction record integrity check failed') from None
    def latest_score(lock_id):
        try:return store.latest_score(lock_id)
        except IntegrityError:raise HTTPException(409,'Score integrity check failed') from None
    def age_hours(value):
        return max(0,(pd.Timestamp(datetime.now(timezone.utc))-pd.Timestamp(value)).total_seconds()/3600) if pd.notna(value) else None
    @app.get('/health')
    def health():return {'status':'ok','service':'ufc-predictions','read_only':True,'locked_cards':len(locks()),'storage':'sqlite','schema_version':1}
    @app.get('/api/cards')
    def cards():
        store.import_reports(root)
        items=[]
        for key in locks():
            pred,_,cfg=resolve(key)
            items.append(dict(card_id=key,event_name=pred.event_name.iloc[0],event_date=str(pred.ufc_event_date.iloc[0]),fights=len(pred),prediction_time=cfg['prediction_time'],locked_at=cfg['locked_at'],model=cfg['candidate'],evaluation_status='scored' if latest_score(key) else 'awaiting_results'))
        return {'cards':items}
    @app.get('/api/cards/{card_id}')
    def card(card_id):
        pred,_,cfg=resolve(card_id)
        pred['prediction_age_hours']=pred.predicted_at.map(age_hours)
        pred['odds_age_hours']=pred.odds_collected_at.map(age_hours)
        columns=['provider_event_id','fighter_home','fighter_away','p_home','p_away','market_p_home_median','difference_pp','home_observed_fights','away_observed_fights','latest_history_date','predicted_at','odds_collected_at','prediction_age_hours','odds_age_hours','bookmakers']
        return dict(card_id=card_id,event_name=pred.event_name.iloc[0],event_date=str(pred.ufc_event_date.iloc[0]),model=cfg['candidate'],model_train_end=str(pred.model_train_end.iloc[0]),status=cfg.get('status','locked_benchmark'),fights=records(pred[columns]),context='Probabilities are a research benchmark. Odds are timestamped snapshots, not live offers.')
    @app.get('/api/cards/{card_id}/odds')
    def odds(card_id):
        _,frame,_=resolve(card_id)
        columns=['provider_event_id','fighter_home','fighter_away','bookmaker','decimal_odds_home','decimal_odds_away','market_p_home','probability_difference_home','odds_collected_at','market_updated_at']
        return {'card_id':card_id,'quotes':records(frame[columns])}
    @app.get('/api/cards/{card_id}/evaluation')
    def evaluation(card_id):
        pred,_,_=resolve(card_id);score=latest_score(card_id)
        from ..insights.career import history_source
        from .results import card_results
        source=history_source(DATA_DIR,DATA_DIR/'processed',audited=True,detailed=True)
        results=card_results(pred,pd.read_parquet(source)) if source else []
        return {'card_id':card_id,'status':'scored' if score else 'awaiting_results','latest_score':score,'fights':results}
    @app.get('/api/cards/{card_id}/comparison')
    def comparison(card_id):
        pred,_,cfg=resolve(card_id)
        folder=root/'prospective'/card_id
        if not cfg.get('comparison_available'):
            return {'status':'unavailable','models':[],'fights':[],'reason':'No neural forecast was frozen with this historical snapshot.'}
        try:
            blobs=[(folder/name).read_bytes() for name in ['card_predictions.csv','bookmaker_comparison.csv','prediction_manifest.json']]
            if hashlib.sha256(b''.join(blobs)).hexdigest()!=card_id:raise ValueError('Snapshot mismatch')
            manifest=json.loads(blobs[2]);raw=(folder/'comparison.json').read_bytes()
            if hashlib.sha256(raw).hexdigest()!=manifest['comparison_sha256']:raise ValueError('Comparison mismatch')
            if hashlib.sha256((folder/'pre_fight_features.csv').read_bytes()).hexdigest()!=manifest['feature_inputs_sha256']:raise ValueError('Feature mismatch')
            data=json.loads(raw)
            if data['locked_at']!=cfg['prediction_time'] or data['models']!=manifest['models']:raise ValueError('Model/timestamp mismatch')
            if len(data['fights'])!=len(pred) or {r['provider_event_id'] for r in data['fights']}!=set(pred.provider_event_id):raise ValueError('Matchup mismatch')
        except (OSError,ValueError,KeyError):raise HTTPException(409,'Frozen comparison integrity check failed') from None
        return data
    @app.get('/api/cards/{card_id}/ev')
    def ev(card_id):
        from ..evaluation.expected_value import card_expected_values
        pred,quotes,_=resolve(card_id)
        # Reuse the integrity-checked frozen NN output, never retrospective inference.
        return {'card_id':card_id,**card_expected_values(pred.to_dict('records'),quotes.to_dict('records'),comparison(card_id),DASHBOARD_EV_STAKE)}
    @app.get('/api/cards/{card_id}/insights')
    def insights(card_id):
        pred,_,cfg=resolve(card_id)
        directory=root/'fight_insights'/card_id
        if not (directory/'facts.json').exists():
            from ..insights.rookies import matchup_profiles
            profiles=matchup_profiles(pred,audited=cfg.get('cohort')=='corrected_model_research_v1',detailed=cfg.get('status') in ('dashboard_main_research','dual_model_research'))
            return {'card_id':card_id,'status':'descriptive_history','probabilities_modified':False,'timestamp_status':'Rebuilt descriptive evidence, restricted to the lock history cutoff.', 'fights':[dict(provider_event_id=r['provider_event_id'],home=r['home']['history_evidence'],away=r['away']['history_evidence']) for r in profiles]}
        try:
            payload=(directory/'facts.json').read_bytes()
            if hashlib.sha256(payload).hexdigest()!=(directory/'facts.sha256').read_text().strip():raise ValueError('Hash mismatch')
            data=json.loads(payload)
            if data['card_id']!=card_id or data['probabilities_modified'] is not False:raise ValueError('Invalid evidence')
        except (OSError,ValueError,KeyError):raise HTTPException(409,'Fight evidence integrity check failed') from None
        return {'status':'descriptive_history',**data}
    @app.get('/api/cards/{card_id}/fight-day')
    def fight_day(card_id):
        pred,_,_=resolve(card_id)
        from ..evaluation.fight_day import read_context_lock
        candidates=[]
        for marker in (root/'fight_day').glob('*/forecast.json'):
            try:data=read_context_lock(marker.parent)
            except (ValueError,OSError):raise HTTPException(409,'Fight-day evidence integrity check failed') from None
            if data['event_date']==str(pred.ufc_event_date.iloc[0])[:10] and {r['provider_event_id'] for r in data['fights']}==set(pred.provider_event_id):candidates.append(data)
        return max(candidates,key=lambda d:d['locked_at']) if candidates else {'fights':[],'status':'unavailable'}
    @app.get('/api/cards/{card_id}/price-review')
    def price_review(card_id):
        pred,_,_=resolve(card_id);candidates=[]
        for marker in (root/'price_reviews').glob('*/review.json'):
            try:
                blob=marker.read_bytes()
                if hashlib.sha256(blob).hexdigest()!=(marker.parent/'review.sha256').read_text().strip():raise ValueError('Review hash mismatch')
                data=json.loads(blob)
                for name,digest in data['files'].items():
                    if Path(name).name!=name or hashlib.sha256((marker.parent/name).read_bytes()).hexdigest()!=digest:raise ValueError('Quote evidence mismatch')
            except (ValueError,OSError,KeyError):raise HTTPException(409,'Price review integrity check failed') from None
            if data['event_date']==str(pred.ufc_event_date.iloc[0])[:10] and {r['provider_event_id'] for r in data['fights']}==set(pred.provider_event_id):candidates.append(data)
        return max(candidates,key=lambda d:d['created_at']) if candidates else {'fights':[],'status':'unavailable'}
    @app.get('/api/data-integrity')
    def data_integrity():
        path=root/'data_integrity_alert.json'
        return json.loads(path.read_text()) if path.exists() else {'status':'unknown','message':'No round-level audit available.'}
    @app.get('/api/cards/{card_id}/profiles')
    def profiles(card_id):
        pred,_,_=resolve(card_id)
        from ..insights.rookies import matchup_profiles
        _,_,cfg=resolve(card_id)
        return {'fights':matchup_profiles(pred,audited=cfg.get('cohort')=='corrected_model_research_v1',detailed=cfg.get('status') in ('dashboard_main_research','dual_model_research')),'probabilities_modified':False}
    @app.get('/api/prospects')
    def prospects():
        path=DATA_DIR/'external'/'dwcs_prospects.json'
        return json.loads(path.read_text()) if path.exists() else {'prospects':[],'coverage':'No sourced prospects imported.'}
    @app.get('/api/paper-evaluation')
    def paper_status():
        from ..evaluation.paper import cohort_report
        return cohort_report(root/'paper_evaluation')
    @app.get('/api/audited-evaluation')
    def audited_evaluation():
        marker=root/'audit_revalidation_latest.json'
        if not marker.exists():return {'status':'unavailable'}
        latest=json.loads(marker.read_text());directory=root/latest['report_directory']
        return {'status':'research_only','calibration':records(pd.read_csv(directory/'calibration_summary.csv')),'roi':records(pd.read_csv(directory/'roi_summary.csv'))}
    @app.get('/api/active-model')
    def active_model():
        path=root/'dashboard_main.json'
        data=json.loads(path.read_text()) if path.exists() else {'status':'legacy_default','display_name':'Audited baseline'}
        marker=root/'dashboard_comparison_latest.json'
        if marker.exists():data['comparison']=json.loads(marker.read_text())
        return data
    @app.get('/api/models')
    def models():
        try:output=store.reports()
        except IntegrityError:raise HTTPException(409,'Model report integrity check failed') from None
        return {'reports':output,'context':'Original holdout results apply to the original model. The symmetric candidate has development results only.'}
    @app.get('/api/operations')
    def operations():
        path=DATA_DIR/'odds_api'/'collection.sqlite3'
        if not path.exists():
            return {'scheduler_enabled':False,'initialized':False,'reserved_this_month':0,'reserved_today':0,'quota':None,'runs':[],
                    'policy':{'monthly_limit':100,'daily_limit':4,'provider_reserve':50,'cooldown_hours':6}}
        data=CollectionLedger(path).status()
        # Show operational metadata without local filesystem paths or request URLs.
        return {'scheduler_enabled':False,'initialized':True,**{key:data[key] for key in ['policy','quota','reserved_this_month','reserved_today']},
                'runs':[{key:run[key] for key in ['started_at','finished_at','status','reason','region']} for run in data['runs']]}
    app.state.database=store
    return app

app=create_app()

"""Freeze two existing models on a reverified card using audited pre-fight inputs.

No fitting, outcome lookup, new odds request, or stake sizing is performed.
The reference card must have identical official matchups and unchanged source history.
"""
import argparse, hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from refresh_dashboard import parse_card, fetch, norm, ALIASES
from ufc_predictor.config import DATA_DIR, REPORT_DIR, MODEL_DIR
from ufc_predictor.evaluation.neural import NeuralCandidate
from ufc_predictor.evaluation.lock_timing import first_card_start, validate_fight_day_lock
from ufc_predictor.features.bayesian_skills import build_skill_snapshots, add_skill_differences
from ufc_predictor.storage.database import Database


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def lock(args):
    torch.set_num_threads(1)
    html = args.card_html.read_text() if args.card_html else fetch(args.event_url)
    card = parse_card(html, args.event_url)
    day = card['event_date']
    deadline = first_card_start(html, day)
    if datetime.now(timezone.utc) >= deadline:
        raise ValueError('Card has reached its earliest official start; refusing a prospective lock')
    db = Database(REPORT_DIR/'dashboard.sqlite3')
    db.import_reports(REPORT_DIR)
    reference, quotes, reference_config = db.snapshot(args.reference_card)
    if set(reference.ufc_event_date.astype(str)) != {day}:
        raise ValueError('Reference card date differs from the official card')
    folder = REPORT_DIR/'prospective'/args.reference_card
    reference_manifest = json.loads((folder/'prediction_manifest.json').read_text())
    if reference_manifest['model_sha256'] != sha(MODEL_DIR/'dashboard_main.joblib'):
        raise ValueError('Expected the preserved pooled model reference')
    for relative, digest in reference_manifest['source_sha256'].items():
        if sha(DATA_DIR/relative) != digest:
            raise ValueError('History changed since cached features: rebuild the reference card first')
    # An ID-bearing archived card resolves the official names. Never fuzzy-match or
    # silently carry a replaced opponent into a new lock.
    official_pairs = [(norm(ALIASES.get(r['fighter_home'],r['fighter_home'])),
                       norm(ALIASES.get(r['fighter_away'],r['fighter_away']))) for r in card['rows']]
    saved_pairs = [(norm(r.fighter_home),norm(r.fighter_away)) for r in reference.itertuples()]
    if len(set(official_pairs)) != len(official_pairs) or set(official_pairs) != set(saved_pairs):
        raise ValueError('Official card changed; rebuild and verify fighter identities before forecasting')
    order = {pair:i for i,pair in enumerate(official_pairs)}
    reference = reference.assign(_order=[order[p] for p in saved_pairs]).sort_values('_order').drop(columns='_order').reset_index(drop=True)
    inputs = pd.read_csv(folder/'pre_fight_features.csv').set_index('provider_event_id').loc[reference.provider_event_id].reset_index()
    history_path = DATA_DIR/'notebook/detailed_rounds/fight_history_full.parquet'
    rounds_path = DATA_DIR/'notebook/detailed_rounds/fighter_rounds_full.parquet'
    fights = pd.read_parquet(history_path)
    fights = fights[pd.to_datetime(fights.event_date) < pd.Timestamp(day)].copy()
    rounds = pd.read_parquet(rounds_path)
    rounds = rounds[rounds.fight_id.isin(fights.fight_id)]
    count_columns = ['sig_str_landed','sig_str_attempted','td_landed','td_attempted','sub_attempts']
    stats = rounds.groupby(['fight_id','fighter_id'])[count_columns].agg(lambda x:x.sum(min_count=len(x))).reset_index()
    pending = reference.rename(columns={'fighter_home_id':'fighter_a_id','fighter_away_id':'fighter_b_id'}).copy()
    pending['fight_id'] = 'query_'+pending.provider_event_id
    pending['event_date'] = day
    pending['duration_seconds'] = np.nan
    pending['winner'] = 'no_contest'
    profile,_ = build_skill_snapshots(pd.concat([fights,pending],ignore_index=True),stats,prior_sd=.5)
    skill_data,_ = add_skill_differences(pending,profile,'skills_strong')
    skill_columns = [c for c in skill_data if c.startswith('skills_strong_diff_')]
    inputs = inputs.merge(skill_data[['provider_event_id']+skill_columns],on='provider_event_id',validate='one_to_one')
    blend = REPORT_DIR/json.loads((REPORT_DIR/'blend_skill_research_latest.json').read_text())['report_directory']
    neural = REPORT_DIR/json.loads((REPORT_DIR/'neural_research_latest.json').read_text())['report_directory']
    lr_path,nn_path = blend/'skills_strong_replace_rates.joblib',neural/'nn_small_57.pt'
    lr = joblib.load(lr_path)
    nn = torch.load(nn_path,map_location='cpu',weights_only=False)
    if sha(DATA_DIR/'notebook/all_fight_research/matchup_features.csv') != nn['input_sha256']:
        raise ValueError('Neural training input hash mismatch')
    for bundle in [lr,nn]:
        if pd.Timestamp(bundle['train_end']) >= pd.Timestamp(day):
            raise ValueError('Training cutoff must precede this card')
        if not set(bundle['feature_columns']).issubset(inputs):
            raise ValueError('Missing model input builder')
    xlr = inputs[lr['feature_columns']]
    plr = lr['model'].probability(xlr)
    assert np.allclose(plr+lr['model'].probability(-xlr),1,atol=1e-10)
    members = [NeuralCandidate.from_export(m) for m in nn['members']]
    xnn = inputs[nn['feature_columns']]
    pnn = np.mean([m.probability(xnn) for m in members],axis=0)
    reverse = np.mean([m.probability(-xnn) for m in members],axis=0)
    assert np.allclose(pnn+reverse,1,atol=1e-6)
    if not (np.isfinite(plr).all() and np.isfinite(pnn).all()):
        raise ValueError('Nonfinite predictions')
    # Use the completion time, never a fabricated earlier timestamp.
    now = datetime.now(timezone.utc).isoformat()
    model_info = [dict(key='logistic',candidate='skills_strong_replace_rates',display_name='Skill-adjusted logistic',
                       model_sha256=sha(lr_path),feature_count=len(lr['feature_columns']),train_end=lr['train_end'],
                       development_accuracy=.6117845117845118,development_log_loss=.6570740301),
                  dict(key='neural',candidate='nn_small_57',display_name='Small neural ensemble',
                       model_sha256=sha(nn_path),feature_count=len(nn['feature_columns']),train_end=nn['train_end'],
                       development_accuracy=.6124579124579125,development_log_loss=.6595835455,
                       seeds=[m.seed for m in members])]
    for info, directory in zip(model_info, [blend, neural]):
        scores = pd.read_csv(directory/'model_comparison.csv')
        score = scores[(scores.candidate == info['candidate']) & (scores.period == 'development_2019_2024') & (scores.population == 'all')].iloc[0]
        info['development_accuracy'], info['development_log_loss'] = float(score.accuracy), float(score.log_loss)
    comparison = dict(schema_version=1,status='frozen_research_comparison',locked_at=now,event_date=day,
                      event_lock_deadline=deadline.isoformat(),probability_mode='raw',models=model_info,
                      cohort='2970 annual forward 2019–2024 development fights, including rookies',
                      source_reference_card=args.reference_card,odds_status='Archived reference quotes, not current offers',
                      fights=[dict(provider_event_id=r.provider_event_id,fighter_home=r.fighter_home,fighter_away=r.fighter_away,
                                   p_logistic_home=float(plr[i]),p_logistic_away=float(1-plr[i]),
                                   p_neural_home=float(pnn[i]),p_neural_away=float(1-pnn[i]),
                                   p_original_pooled_home=float(r.p_home)) for i,r in enumerate(reference.itertuples())])
    comparison_bytes = json.dumps(comparison,indent=2).encode()
    input_bytes = inputs.to_csv(index=False).encode()
    reference['p_home'],reference['p_away'] = plr,1-plr
    reference['difference_pp'] = 100*(reference.p_home-reference.market_p_home_median)
    reference['predicted_at'],reference['verified_at'] = now,now
    reference['model_train_end'] = lr['train_end']
    reference['order_sensitivity_pp'] = 0.
    for row in reference.itertuples():
        quotes.loc[quotes.provider_event_id.eq(row.provider_event_id),'probability_difference_home'] = row.p_home-quotes.loc[quotes.provider_event_id.eq(row.provider_event_id),'market_p_home']
    manifest = dict(model_name='skills_strong_replace_rates',model_sha256=sha(lr_path),predicted_at=now,
                    status='dual_model_research',cohort='corrected_model_research_v1',
                    timing_policy='verified_first_card_start',event_lock_deadline=deadline.isoformat(),
                    event_lock_deadline_source_url=args.event_url,official_card_sha256=hashlib.sha256(html.encode()).hexdigest(),
                    comparison_sha256=hashlib.sha256(comparison_bytes).hexdigest(),
                    feature_inputs_sha256=hashlib.sha256(input_bytes).hexdigest(),
                    source_reference_card=args.reference_card,source_reference_manifest_sha256=sha(folder/'prediction_manifest.json'),
                    source_reference_features_sha256=sha(folder/'pre_fight_features.csv'),
                    source_sha256={str(p.relative_to(DATA_DIR)):sha(p) for p in [history_path,rounds_path]},
                    feature_columns=lr['feature_columns'],neural_feature_columns=nn['feature_columns'],
                    models=model_info,notes=['Two existing models; no fitting or probability calibration selection on this card.',
                    'Cached baseline inputs reused only after unchanged historical source hashes and exact official pairs were verified.',
                    'Skill snapshots use only earlier event days; rookie missing inputs retain the original model preprocessing.',
                    'Archived odds retain their real timestamps; no new odds, execution, stakes or profitability claim.'])
    validate_fight_day_lock(manifest,html,day,now)
    pred_bytes,quote_bytes = reference.to_csv(index=False).encode(),quotes.to_csv(index=False).encode()
    manifest_bytes = json.dumps(manifest,indent=2).encode()
    digest = hashlib.sha256(pred_bytes+quote_bytes+manifest_bytes).hexdigest()
    dest = REPORT_DIR/'prospective'/digest
    dest.mkdir(parents=True,exist_ok=False)
    cfg = dict(lock_id=digest,locked_at=now,n=len(reference),candidate=manifest['model_name'],
               model_sha256=manifest['model_sha256'],prediction_time=now,status=manifest['status'],cohort=manifest['cohort'],comparison_available=True)
    for name,blob in [('card_predictions.csv',pred_bytes),('bookmaker_comparison.csv',quote_bytes),
                      ('prediction_manifest.json',manifest_bytes),('comparison.json',comparison_bytes),
                      ('pre_fight_features.csv',input_bytes),('official_card.html',html.encode()),('lock.json',json.dumps(cfg,indent=2).encode())]:
        (dest/name).write_bytes(blob)
    reference[['provider_event_id','fighter_home_id','fighter_away_id','fighter_home','fighter_away']].assign(result='',result_observed_at='',result_source_url='').to_csv(dest/'results_template.csv',index=False)
    from audit_model_comparison import main as audit
    audit(digest)
    db.import_reports(REPORT_DIR)
    (REPORT_DIR/'dashboard_comparison_latest.json').write_text(json.dumps(dict(card_id=digest,**{k:comparison[k] for k in ['locked_at','event_date','models','cohort','probability_mode']}),indent=2))
    print(json.dumps(dict(card_id=digest,locked_at=now,deadline=deadline.isoformat(),fights=len(reference),directory=str(dest)),indent=2))
    print(pd.DataFrame(comparison['fights']).to_string(index=False))
    return dest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--event-url',required=True)
    parser.add_argument('--card-html',type=Path)
    parser.add_argument('--reference-card',required=True)
    lock(parser.parse_args())

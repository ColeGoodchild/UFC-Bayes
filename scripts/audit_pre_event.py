"""Local readiness/risk audit; does not retune forecasts or paper selections."""
import hashlib
import json
from datetime import datetime, timezone
import pandas as pd
from ufc_predictor.config import REPORT_DIR, MODEL_DIR
from ufc_predictor.evaluation.paper import verify_paper_lock
from ufc_predictor.evaluation.shadow import verify_card, cohort_report


def main():
    now = datetime.now(timezone.utc)
    study = REPORT_DIR / 'shadow_evaluation' / 'baseline_shrink3_v1'
    cards = sorted(study.glob('*/manifest.json'))
    if not cards:
        raise ValueError('No frozen shadow cards')
    card = cards[-1].parent
    forecasts, manifest = verify_card(card)
    original = REPORT_DIR / 'paper_evaluation' / '45c527aa3b3330f9d87bf4c7edfe805b0dc4cef3ef6fd89807a016a696e0ee5b'
    bets, policy, pred = verify_paper_lock(original)
    if hashlib.sha256((MODEL_DIR / 'symmetric_age_logistic.joblib').read_bytes()).hexdigest() != policy['model_sha256']:
        raise ValueError('Live model differs from original frozen paper model')
    if set(forecasts.provider_event_id) != set(pred.provider_event_id):
        raise ValueError('Shadow and original card coverage differ')
    audit = forecasts.merge(pred[['provider_event_id', 'p_home', 'home_observed_fights', 'away_observed_fights']], on='provider_event_id', validate='one_to_one')
    if (audit.baseline_p_home-audit.p_home).abs().max()>1e-12:
        raise ValueError('Shadow baseline differs from original forecasts')
    audit['minimum_observed_history'] = audit[['home_observed_fights', 'away_observed_fights']].min(axis=1)
    audit['sparse_history_flag'] = audit.minimum_observed_history < 2
    audit['shrinkage_difference_pp'] = 100*(audit.shrink3_p_home-audit.baseline_p_home)
    audit['material_model_disagreement'] = audit.shrinkage_difference_pp.abs() >= 5
    audit['saved_quote_age_hours'] = (pd.Timestamp(now)-pd.to_datetime(audit.odds_collected_at,utc=True)).dt.total_seconds()/3600
    audit['paper_selected'] = audit.provider_event_id.isin(bets.provider_event_id)
    large = set(bets.loc[bets.model_expected_return>=.5,'provider_event_id'])
    audit['large_apparent_edge_flag'] = audit.provider_event_id.isin(large)
    dest = REPORT_DIR / 'pre_event_audits' / now.strftime('%Y%m%dT%H%M%S%fZ')
    dest.mkdir(parents=True)
    audit.to_csv(dest/'matchup_risks.csv',index=False)
    summary = dict(audited_at=now.isoformat(),event_date=str(audit.ufc_event_date.iloc[0]),
        mapped_fights=len(audit),paper_selections=len(bets),
        sparse_history_matchups=int(audit.sparse_history_flag.sum()),
        large_apparent_edge_matchups=int(audit.large_apparent_edge_flag.sum()),
        material_model_disagreements=int(audit.material_model_disagreement.sum()),
        frozen_forecasts_and_models_verified=True,baseline_matches_original=True,
        prospective_status=cohort_report(study),
        checks_before_event=['Recheck official final card and any replacements/cancellations.',
            'Review official weigh-in results and weight misses when available.',
            'Refresh and timestamp market quotes separately if comparing current prices; never overwrite initial paper snapshot.',
            'Document pre-event news with dated source URLs; do not apply unvalidated manual probability adjustments.'],
        limitations=['This local audit does not fetch or verify late news, final weigh-ins or current executable odds.',
            'Sparse-history and large-edge flags are review prompts, not newly fitted exclusion rules.',
            'No single October 10 card establishes model superiority or profitability.'],
        demonstrated_positive_return=False,cloud_productization_gate='paused')
    (dest/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2));print('Saved:',dest)

if __name__=='__main__':main()

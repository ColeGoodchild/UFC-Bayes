"""Freeze an independent probability study; never modifies the paper strategy."""
import hashlib
import json
from datetime import datetime, timezone
import joblib
import pandas as pd
from ufc_predictor.config import PROCESSED_DIR, REPORT_DIR, MODEL_DIR
from ufc_predictor.features.shrinkage import HistoryShrinkage
from ufc_predictor.evaluation.research import SymmetricCandidate


def main():
    dest = REPORT_DIR / 'shadow_evaluation' / 'baseline_shrink3_v1'
    if dest.exists():
        raise ValueError('Study already registered; never overwrite its frozen artifacts')
    data = pd.read_parquet(PROCESSED_DIR / 'development_rolling_dataset.parquet')
    if pd.to_datetime(data.event_date).max() >= pd.Timestamp('2025-01-01'):
        raise ValueError('Training data exceeds frozen development cutoff')
    features = json.loads((REPORT_DIR / 'symmetric_summary.json').read_text())['features']
    transform = HistoryShrinkage(features, strength=3, fill_sides=False, indicators=False).fit(data)
    candidate = SymmetricCandidate('symmetric_baseline').fit(transform.transform(data), data.target)
    dest.mkdir(parents=True)
    baseline = MODEL_DIR / 'symmetric_age_logistic.joblib'
    (dest / baseline.name).write_bytes(baseline.read_bytes())
    joblib.dump({'transform': transform, 'candidate': candidate, 'features': features}, dest / 'shrink3.joblib')
    protocol = dict(
        study='baseline_shrink3_v1', registered_at=datetime.now(timezone.utc).isoformat(),
        status='registered; awaiting separately locked future forecasts',
        models={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in dest.glob('*.joblib')},
        training_end=str(data.event_date.max()), training_rows=len(data),
        challenger='Symmetric logistic C=1; rate shrinkage strength 3; no side filling or missing flags',
        enrollment='First 30 chronological eligible UFC cards with both forecasts locked before their scheduled start; include every mapped fight on each card. Log skipped cards and mapping failures. No retrospective enrollment.',
        history='Same completed pre-event history and fighter identity mapping for both models; no same-day outcome updates. Freeze model weights and shrinkage priors throughout.',
        primary='Paired mean log-loss improvement (baseline loss minus challenger loss), on identical resolved decisive fights.',
        review='One primary review after all first 30 cards reconcile and at least 100 paired decisive outcomes. Event-cluster bootstrap 10000 draws, seed 42, 95% percentile interval. Positive improvement with lower bound above zero is evidence of predictive improvement only.',
        secondary='Brier score, accuracy, calibration, and experience subgroups are descriptive; draws/no contests/cancellations excluded from binary scoring and reported separately.',
        incomplete='If fewer than 100 paired outcomes or unresolved outcomes remain, report incomplete. Do not extend until significant; any new study requires separate prospective registration.',
        safeguards='Earliest eligible forecast per fight; immutable timestamped forecast hashes and source provenance. Local hashes are tamper evidence, not independent timestamp authentication.',
        separation='No change to original paper-return strategy, bets, model, or ROI cohort. No API requests required for registration. No automatic promotion, cloud deployment, or productization.',
        random_forest='Previously evaluated only in older baseline study. Excluded from this primary two-model comparison; any new RF experiment remains separate and exploratory.'
    )
    payload = json.dumps(protocol, indent=2, sort_keys=True).encode()
    (dest / 'protocol.json').write_bytes(payload)
    (dest / 'protocol.sha256').write_text(hashlib.sha256(payload).hexdigest() + '\n')
    print(json.dumps({'study': str(dest), 'status': protocol['status'], 'training_rows': len(data)}, indent=2))

if __name__ == '__main__':
    main()

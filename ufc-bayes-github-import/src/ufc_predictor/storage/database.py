"""Local append-only ledger. Raw lock bytes remain the integrity authority."""
import hashlib
import io
import json
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

SCHEMA_VERSION = 1


class IntegrityError(ValueError):
    pass


def json_text(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def frame(raw):
    return pd.read_csv(io.BytesIO(raw))


def records(df):
    return json.loads(df.to_json(orient='records'))


class Database:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            version = db.execute('PRAGMA user_version').fetchone()[0]
            if version > SCHEMA_VERSION:
                raise ValueError('Database schema is newer than this application')
            if version == 0:
                db.executescript('''
                BEGIN IMMEDIATE;
                CREATE TABLE models (sha256 TEXT PRIMARY KEY, name TEXT NOT NULL, train_end TEXT NOT NULL);
                CREATE TABLE fighters (fighter_id TEXT PRIMARY KEY, name TEXT NOT NULL);
                CREATE TABLE events (event_id TEXT PRIMARY KEY, name TEXT NOT NULL, event_date TEXT NOT NULL, source_url TEXT NOT NULL);
                CREATE TABLE snapshots (
                  lock_id TEXT PRIMARY KEY, event_id TEXT NOT NULL REFERENCES events(event_id),
                  model_sha256 TEXT NOT NULL REFERENCES models(sha256),
                  predictions BLOB NOT NULL, odds BLOB NOT NULL, manifest BLOB NOT NULL,
                  lock_config TEXT NOT NULL, imported_at TEXT NOT NULL);
                CREATE TABLE predictions (
                  lock_id TEXT NOT NULL REFERENCES snapshots(lock_id), provider_event_id TEXT NOT NULL,
                  home_id TEXT NOT NULL REFERENCES fighters(fighter_id), away_id TEXT NOT NULL REFERENCES fighters(fighter_id),
                  p_home REAL NOT NULL CHECK(p_home>=0 AND p_home<=1),
                  p_away REAL NOT NULL CHECK(p_away>=0 AND p_away<=1),
                  row_json TEXT NOT NULL, PRIMARY KEY(lock_id,provider_event_id),
                  CHECK(home_id<>away_id), CHECK(abs(p_home+p_away-1)<0.00000001));
                CREATE TABLE quotes (
                  lock_id TEXT NOT NULL, provider_event_id TEXT NOT NULL, bookmaker TEXT NOT NULL,
                  row_json TEXT NOT NULL, PRIMARY KEY(lock_id,provider_event_id,bookmaker),
                  FOREIGN KEY(lock_id,provider_event_id) REFERENCES predictions(lock_id,provider_event_id));
                CREATE TABLE artifacts (
                  lock_id TEXT NOT NULL REFERENCES snapshots(lock_id), name TEXT NOT NULL,
                  sha256 TEXT NOT NULL, raw BLOB NOT NULL, kind TEXT NOT NULL,
                  PRIMARY KEY(lock_id,name));
                CREATE TABLE outcomes (
                  lock_id TEXT NOT NULL, artifact_name TEXT NOT NULL, provider_event_id TEXT NOT NULL,
                  row_json TEXT NOT NULL, PRIMARY KEY(lock_id,artifact_name,provider_event_id),
                  FOREIGN KEY(lock_id,artifact_name) REFERENCES artifacts(lock_id,name),
                  FOREIGN KEY(lock_id,provider_event_id) REFERENCES predictions(lock_id,provider_event_id));
                CREATE TABLE model_reports (name TEXT NOT NULL, sha256 TEXT NOT NULL, raw BLOB NOT NULL,
                  imported_at TEXT NOT NULL, PRIMARY KEY(name,sha256));
                PRAGMA user_version=1;
                COMMIT;
                ''')
            # Predictions and supporting evidence can only be appended, never rewritten.
            for table in ['models','fighters','events','snapshots','predictions','quotes','artifacts','outcomes','model_reports']:
                for operation in ['UPDATE','DELETE']:
                    db.execute(f'''CREATE TRIGGER IF NOT EXISTS {table}_no_{operation.lower()}
                      BEFORE {operation} ON {table} BEGIN SELECT RAISE(ABORT,'Ledger records are append-only'); END''')

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON')
        try:
            with db:
                yield db
        finally:
            db.close()

    @staticmethod
    def insert_fact(db, table, keys, values):
        columns = list(values)
        existing = db.execute(f'SELECT * FROM {table} WHERE '+ ' AND '.join(f'{k}=?' for k in keys), [values[k] for k in keys]).fetchone()
        if existing:
            if any(existing[k] != values[k] for k in columns):
                raise IntegrityError(f'Conflicting immutable record in {table}')
            return False
        db.execute(f'INSERT INTO {table} ({",".join(columns)}) VALUES ({",".join("?" for _ in columns)})', list(values.values()))
        return True

    def import_reports(self, root):
        root = Path(root)
        folders = sorted((root/'prospective').glob('*/lock.json'))
        added = 0
        # All cards in this import commit together; a malformed card rolls everything back.
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            for marker in folders:
                folder = marker.parent
                raw = [(folder/name).read_bytes() for name in ['card_predictions.csv','bookmaker_comparison.csv','prediction_manifest.json']]
                digest = hashlib.sha256(b''.join(raw)).hexdigest()
                cfg = json.loads(marker.read_bytes())
                if folder.name != digest or cfg['lock_id'] != digest:
                    raise IntegrityError('Prediction record integrity check failed')
                pred, quotes = frame(raw[0]), frame(raw[1])
                if pred.empty or pred.provider_event_id.duplicated().any():
                    raise IntegrityError('Empty or duplicate prediction IDs')
                if len(pred[['ufc_event_date','event_name','verification_source','model_train_end']].drop_duplicates()) != 1:
                    raise IntegrityError('Mixed event or model metadata')
                manifest = json.loads(raw[2])
                if cfg['model_sha256'] != manifest['model_sha256'] or cfg['candidate'] != manifest['model_name']:
                    raise IntegrityError('Model identity mismatch')
                if cfg['prediction_time'] != manifest['predicted_at'] or not pred.predicted_at.eq(cfg['prediction_time']).all():
                    raise IntegrityError('Prediction timestamp mismatch')
                if manifest.get('timing_policy') == 'verified_first_card_start':
                    from ..evaluation.lock_timing import validate_fight_day_lock
                    try:
                        validate_fight_day_lock(manifest,(folder/'official_card.html').read_bytes(),str(pred.ufc_event_date.iloc[0]),cfg['prediction_time'])
                    except (ValueError,KeyError,OSError) as error:
                        raise IntegrityError(str(error)) from error
                elif (pd.to_datetime(pred.predicted_at,utc=True) >= pd.to_datetime(pred.ufc_event_date,utc=True)).any():
                    raise IntegrityError('Prediction must precede event-date midnight UTC')
                if not re.fullmatch('[a-f0-9]{64}', cfg['model_sha256']):
                    raise IntegrityError('Invalid model hash')
                first = records(pred)[0]
                event_id = hashlib.sha256(json_text([first['ufc_event_date'], first['verification_source']]).encode()).hexdigest()
                self.insert_fact(db,'events',['event_id'],dict(event_id=event_id,name=first['event_name'],event_date=first['ufc_event_date'],source_url=first['verification_source']))
                self.insert_fact(db,'models',['sha256'],dict(sha256=cfg['model_sha256'],name=cfg['candidate'],train_end=first['model_train_end']))
                old = db.execute('SELECT * FROM snapshots WHERE lock_id=?',[digest]).fetchone()
                values = dict(lock_id=digest,event_id=event_id,model_sha256=cfg['model_sha256'],predictions=raw[0],odds=raw[1],manifest=raw[2],lock_config=json_text(cfg),imported_at=old['imported_at'] if old else datetime.now(timezone.utc).isoformat())
                added += self.insert_fact(db,'snapshots',['lock_id'],values)
                for row in records(pred):
                    for side in ['home','away']:
                        self.insert_fact(db,'fighters',['fighter_id'],dict(fighter_id=row[f'fighter_{side}_id'],name=row[f'fighter_{side}']))
                    self.insert_fact(db,'predictions',['lock_id','provider_event_id'],dict(lock_id=digest,provider_event_id=row['provider_event_id'],home_id=row['fighter_home_id'],away_id=row['fighter_away_id'],p_home=row['p_home'],p_away=row['p_away'],row_json=json_text(row)))
                for row in records(quotes):
                    if row['decimal_odds_home'] <= 1 or row['decimal_odds_away'] <= 1:
                        raise IntegrityError('Invalid decimal odds')
                    self.insert_fact(db,'quotes',['lock_id','provider_event_id','bookmaker'],dict(lock_id=digest,provider_event_id=row['provider_event_id'],bookmaker=row['bookmaker'],row_json=json_text(row)))
                for file in sorted(list(folder.glob('*_score.json')) + list(folder.glob('reconciliations/*/verified_results.csv'))):
                    blob = file.read_bytes(); name = file.relative_to(folder).as_posix()
                    kind = 'score' if file.suffix == '.json' else 'outcomes'
                    if kind == 'score' and json.loads(blob)['lock_id'] != digest:
                        raise IntegrityError('Score lock mismatch')
                    self.insert_fact(db,'artifacts',['lock_id','name'],dict(lock_id=digest,name=name,sha256=hashlib.sha256(blob).hexdigest(),raw=blob,kind=kind))
                    if kind == 'outcomes':
                        result = frame(blob)
                        if not result.empty:
                            if result.provider_event_id.duplicated().any() or not result.result.isin(['home','away','draw','no_contest','cancelled']).all():
                                raise IntegrityError('Invalid outcomes')
                            if result[['result_source_url','result_observed_at']].isna().any().any():
                                raise IntegrityError('Missing outcome provenance')
                            if (pd.to_datetime(result.result_observed_at,utc=True) < pd.Timestamp(first['ufc_event_date'],tz='UTC')+pd.Timedelta(days=1)).any():
                                raise IntegrityError('Outcomes precede event completion')
                            for row in records(result):
                                self.insert_fact(db,'outcomes',['lock_id','artifact_name','provider_event_id'],dict(lock_id=digest,artifact_name=name,provider_event_id=row['provider_event_id'],row_json=json_text(row)))
            for name in ['symmetric_summary.json','final_holdout.json','calibration_summary.csv']:
                file = root/name
                if file.exists():
                    blob = file.read_bytes(); digest = hashlib.sha256(blob).hexdigest()
                    existing = db.execute('SELECT imported_at FROM model_reports WHERE name=? AND sha256=?',[name,digest]).fetchone()
                    self.insert_fact(db,'model_reports',['name','sha256'],dict(name=name,sha256=digest,raw=blob,imported_at=existing[0] if existing else datetime.now(timezone.utc).isoformat()))
        return dict(added_snapshots=added, **self.stats())

    def stats(self):
        with self.connect() as db:
            return {table: db.execute(f'SELECT count(*) FROM {table}').fetchone()[0] for table in ['snapshots','events','fighters','models','predictions','quotes','outcomes']}

    def locks(self):
        with self.connect() as db:
            return [row[0] for row in db.execute('SELECT lock_id FROM snapshots ORDER BY lock_id')]

    def snapshot(self, key):
        with self.connect() as db:
            row = db.execute('SELECT * FROM snapshots WHERE lock_id=?',[key]).fetchone()
        if row is None:
            raise KeyError(key)
        if hashlib.sha256(row['predictions']+row['odds']+row['manifest']).hexdigest() != key:
            raise IntegrityError('Stored prediction record integrity check failed')
        return frame(row['predictions']), frame(row['odds']), json.loads(row['lock_config'])

    def latest_score(self, key):
        with self.connect() as db:
            row = db.execute("SELECT * FROM artifacts WHERE lock_id=? AND kind='score' ORDER BY name DESC LIMIT 1",[key]).fetchone()
        if row is None:
            return None
        if hashlib.sha256(row['raw']).hexdigest() != row['sha256']:
            raise IntegrityError('Stored score integrity check failed')
        return json.loads(row['raw'])

    def reports(self):
        with self.connect() as db:
            rows = db.execute('SELECT * FROM model_reports ORDER BY imported_at,sha256').fetchall()
        output = {}
        for row in rows:
            if hashlib.sha256(row['raw']).hexdigest() != row['sha256']:
                raise IntegrityError('Stored model report integrity check failed')
            output[row['name']] = json.loads(row['raw']) if row['name'].endswith('.json') else records(frame(row['raw']))
        return output

    def backup(self, destination):
        destination = Path(destination)
        if destination.exists() or destination.resolve() == self.path.resolve():
            raise ValueError('Backup destination must be a new file')
        destination.parent.mkdir(parents=True, exist_ok=True)
        target = sqlite3.connect(destination)
        try:
            with self.connect() as source:
                source.backup(target)
            if target.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                raise IntegrityError('Backup integrity check failed')
        finally:
            target.close()
        return destination

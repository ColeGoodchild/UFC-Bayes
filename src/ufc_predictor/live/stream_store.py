"""Append-only, as-of replay store for live fight observations and market quotes."""
from __future__ import annotations
import hashlib, json, sqlite3
from pathlib import Path
from datetime import datetime, timezone
from .provider_adapter import validate_canonical_envelope
from .market_quote import validate_quote


def utc(value: str) -> datetime:
    d = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if d.tzinfo is None:
        raise ValueError('timestamp must include timezone')
    return d.astimezone(timezone.utc)

def utc_text(value: str) -> str:
    return utc(value).isoformat().replace('+00:00', 'Z')


class LiveStreamStore:
    def __init__(self, path='data/live_stream/live_stream.sqlite3'):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript('''
            CREATE TABLE IF NOT EXISTS batches(
                batch_id TEXT PRIMARY KEY, provider TEXT NOT NULL, available_at TEXT NOT NULL,
                payload_sha256 TEXT NOT NULL, payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS observations(
                id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id TEXT NOT NULL REFERENCES batches(batch_id),
                provider_fight_id TEXT NOT NULL, round_number INTEGER NOT NULL, elapsed_seconds INTEGER NOT NULL,
                fighter TEXT NOT NULL, kind TEXT NOT NULL, metric TEXT NOT NULL, value REAL NOT NULL,
                source_event_at TEXT, available_at TEXT NOT NULL, source_event_id TEXT,
                scope TEXT NOT NULL DEFAULT 'round', round_complete INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS quotes(
                id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id TEXT NOT NULL REFERENCES batches(batch_id),
                provider_event_id TEXT NOT NULL, book TEXT NOT NULL, fighter_a TEXT NOT NULL,
                fighter_b TEXT NOT NULL, odds_a REAL NOT NULL, odds_b REAL NOT NULL, available_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS market_quotes(
                id INTEGER PRIMARY KEY AUTOINCREMENT, source TEXT NOT NULL, quote_id TEXT NOT NULL,
                event_id TEXT NOT NULL, bookmaker TEXT NOT NULL, fighter_a TEXT NOT NULL, fighter_b TEXT NOT NULL,
                odds_a REAL NOT NULL, odds_b REAL NOT NULL, observed_at TEXT NOT NULL, received_at TEXT NOT NULL,
                status TEXT NOT NULL, correction_of_quote_id TEXT, payload_sha256 TEXT NOT NULL,
                UNIQUE(source, quote_id));
            ''')
            columns = {r[1] for r in db.execute('PRAGMA table_info(observations)')}
            if 'scope' not in columns:
                db.execute("ALTER TABLE observations ADD COLUMN scope TEXT NOT NULL DEFAULT 'round'")
            if 'round_complete' not in columns:
                db.execute('ALTER TABLE observations ADD COLUMN round_complete INTEGER NOT NULL DEFAULT 0')
            for table in ('batches', 'observations', 'quotes', 'market_quotes'):
                for op in ('UPDATE', 'DELETE'):
                    db.execute(f"CREATE TRIGGER IF NOT EXISTS {table}_no_{op.lower()} BEFORE {op} ON {table} BEGIN SELECT RAISE(ABORT,'append-only live store'); END")

    def connect(self):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON')
        return db

    def ingest_observations(self, envelope: dict, available_at: str | None = None) -> str:
        envelope = validate_canonical_envelope(envelope)
        provider = envelope['provider']
        available = utc_text(available_at or envelope['captured_at'])
        available_dt = utc(available)
        for row in envelope.get('observations', []):
            source_at = row.get('source_event_at')
            if source_at and utc(source_at) > available_dt:
                raise ValueError('source_event_at cannot be later than local available_at')
        body = json.dumps(envelope, sort_keys=True, separators=(',', ':'))
        digest = hashlib.sha256(body.encode()).hexdigest()
        bid = hashlib.sha256((provider + available + digest).encode()).hexdigest()
        # Replaying an identical captured batch is idempotent.
        with self.connect() as db:
            exists = db.execute('SELECT 1 FROM batches WHERE batch_id=?', (bid,)).fetchone()
            if exists:
                return bid
            db.execute('INSERT INTO batches VALUES (?,?,?,?,?)', (bid, provider, available, digest, body))
            for r in envelope.get('observations', []):
                db.execute('''INSERT INTO observations(
                    batch_id,provider_fight_id,round_number,elapsed_seconds,fighter,kind,metric,value,
                    source_event_at,available_at,source_event_id,scope,round_complete)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)''',
                    (bid, r['provider_fight_id'], r['round_number'], r['elapsed_seconds'], r['fighter'],
                     r['kind'], r['metric'], r['value'], r.get('source_event_at'), available,
                     r.get('source_event_id'), r.get('scope', 'round'), int(r.get('round_complete') is True)))
        return bid

    def replay_fight(self, fight_id: str, as_of: str) -> list[dict]:
        as_of_dt = utc(as_of)
        with self.connect() as db:
            rows = db.execute('SELECT * FROM observations WHERE provider_fight_id=? ORDER BY round_number,elapsed_seconds,id', (fight_id,)).fetchall()
        latest, events = {}, []
        for row in rows:
            r = dict(row)
            if utc(r['available_at']) > as_of_dt:
                continue
            if r['kind'] == 'cumulative':
                latest[(r['round_number'], r['fighter'], r['metric'])] = r
            else:
                events.append(r)
        return sorted([*latest.values(), *events], key=lambda x: (x['round_number'], x['elapsed_seconds'], x['id']))

    def ingest_market_quote(self, quote: dict, *, expected_event_id: str | None = None,
                            received_at: str | None = None, max_age_seconds: float | None = None) -> int:
        """Append one normalized quote; duplicate quote IDs are idempotent.

        Corrections are new rows and must explicitly reference an earlier quote.
        """
        q = dict(quote)
        if received_at is not None:
            q["received_at"] = received_at
        q = validate_quote(q, expected_event_id=expected_event_id,
                           available_at=received_at, max_age_seconds=max_age_seconds)
        raw = json.dumps(q, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(raw.encode()).hexdigest()
        with self.connect() as db:
            existing = db.execute("SELECT id,payload_sha256 FROM market_quotes WHERE source=? AND quote_id=?",
                                  (q["source"], q["quote_id"])).fetchone()
            if existing:
                if existing["payload_sha256"] != digest:
                    raise ValueError("quote_id already exists with different content; corrections need a new quote_id")
                return int(existing["id"])
            correction = q.get("correction_of_quote_id")
            if correction:
                prior = db.execute("SELECT 1 FROM market_quotes WHERE source=? AND quote_id=?",
                                   (q["source"], correction)).fetchone()
                if not prior:
                    raise ValueError("correction_of_quote_id must reference an existing quote from the same source")
            cur = db.execute("""INSERT INTO market_quotes(
                source,quote_id,event_id,bookmaker,fighter_a,fighter_b,odds_a,odds_b,
                observed_at,received_at,status,correction_of_quote_id,payload_sha256)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (q["source"], q["quote_id"], q["event_id"], q["bookmaker"], q["fighter_a"],
                 q["fighter_b"], q["odds_a"], q["odds_b"], q["observed_at"], q["received_at"],
                 q["status"], correction, digest))
            return int(cur.lastrowid)

    def replay_market_quotes(self, event_id: str, as_of: str) -> list[dict]:
        """Return latest available quote revision per source/book/fight as of local time."""
        cutoff = utc_text(as_of)
        with self.connect() as db:
            rows = db.execute("""SELECT * FROM market_quotes WHERE event_id=? AND received_at<=?
                ORDER BY received_at,id""", (str(event_id), cutoff)).fetchall()
        latest = {}
        for row in rows:
            r = dict(row)
            key = (r["source"], r["bookmaker"], r["fighter_a"], r["fighter_b"])
            latest[key] = r
        return list(latest.values())

    def summary(self):
        with self.connect() as db:
            return {t: db.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0] for t in ('batches', 'observations', 'quotes', 'market_quotes')}

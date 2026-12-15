"""Persistent quota reservations and sanitized run logs for one-region h2h calls."""
import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
from pathlib import Path


class CollectionBlocked(ValueError):
    pass


def utc_now():
    return datetime.now(timezone.utc)


class CollectionLedger:
    def __init__(self,path,monthly_limit=100,daily_limit=4,reserve=50,cooldown_hours=6,clock=utc_now):
        if monthly_limit<1 or daily_limit<1 or reserve<0 or cooldown_hours<0:
            raise ValueError('Invalid collection policy')
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        self.monthly_limit=monthly_limit;self.daily_limit=daily_limit
        self.reserve=reserve;self.cooldown_hours=cooldown_hours;self.clock=clock
        with self.connection() as db:
            db.executescript('''
            CREATE TABLE IF NOT EXISTS runs (
              run_id TEXT PRIMARY KEY, started_at TEXT NOT NULL, finished_at TEXT,
              lease_until TEXT NOT NULL, status TEXT NOT NULL, reason TEXT,
              region TEXT NOT NULL, snapshot TEXT);
            CREATE TABLE IF NOT EXISTS attempts (
              attempt_id INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(run_id),
              reserved_at TEXT NOT NULL, status TEXT NOT NULL, http_status INTEGER,
              remaining INTEGER, used INTEGER, last_cost INTEGER);
            CREATE TABLE IF NOT EXISTS quota (
              singleton INTEGER PRIMARY KEY CHECK(singleton=1), remaining INTEGER NOT NULL,
              observed_at TEXT NOT NULL);
            ''')

    @contextmanager
    def connection(self):
        db=sqlite3.connect(self.path,timeout=30);db.row_factory=sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON')
        try:
            with db:yield db
        finally:db.close()

    def seed_snapshot(self,folder):
        # Reuse observed headers from saved snapshots; this makes no API request.
        candidates=[]
        for path in Path(folder).glob('*.json'):
            try:
                obj=json.loads(path.read_text());timestamp=datetime.fromisoformat(obj['collected_at'].replace('Z','+00:00'))
                remaining=int(obj['quota']['x-requests-remaining'])
                if remaining>=0 and timestamp.tzinfo and timestamp<=self.clock():candidates.append((timestamp,remaining))
            except (KeyError,TypeError,ValueError,OSError):continue
        if not candidates:return
        observed,remaining=max(candidates)
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            old=db.execute('SELECT * FROM quota').fetchone()
            # Never overwrite reservations using an older snapshot/header observation.
            if old is None or observed>datetime.fromisoformat(old['observed_at']):
                db.execute('INSERT OR REPLACE INTO quota VALUES (1,?,?)',[remaining,observed.isoformat()])

    def _check_budget(self,db,now):
        month=now.replace(day=1,hour=0,minute=0,second=0,microsecond=0).isoformat()
        day=now.replace(hour=0,minute=0,second=0,microsecond=0).isoformat()
        count=lambda since:db.execute('SELECT count(*) FROM attempts WHERE reserved_at>=?',[since]).fetchone()[0]
        if count(month)>=self.monthly_limit:raise CollectionBlocked('Local monthly collection limit reached')
        if count(day)>=self.daily_limit:raise CollectionBlocked('Local daily collection limit reached')
        quota=db.execute('SELECT remaining FROM quota').fetchone()
        if quota and quota[0]-1<self.reserve:raise CollectionBlocked('Provider quota reserve would be crossed')

    def begin(self,region):
        if region not in ['us','us2','uk','eu','au']:raise CollectionBlocked('Exactly one supported region is required')
        now=self.clock()
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            active=db.execute("SELECT lease_until FROM runs WHERE status='running' ORDER BY started_at DESC LIMIT 1").fetchone()
            if active and datetime.fromisoformat(active[0])>now:raise CollectionBlocked('Another collection run is active')
            db.execute("UPDATE runs SET status='interrupted',reason='lease expired',finished_at=? WHERE status='running'",[now.isoformat()])
            previous=db.execute('SELECT started_at FROM runs ORDER BY started_at DESC LIMIT 1').fetchone()
            if previous and now-datetime.fromisoformat(previous[0])<timedelta(hours=self.cooldown_hours):
                raise CollectionBlocked('Collection cooldown has not elapsed')
            self._check_budget(db,now)
            run_id=uuid.uuid4().hex
            db.execute('INSERT INTO runs(run_id,started_at,lease_until,status,region) VALUES (?,?,?,?,?)',[run_id,now.isoformat(),(now+timedelta(minutes=5)).isoformat(),'running',region])
        return run_id

    def reserve_attempt(self,run_id):
        now=self.clock()
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            run=db.execute('SELECT * FROM runs WHERE run_id=?',[run_id]).fetchone()
            if not run or run['status']!='running' or datetime.fromisoformat(run['lease_until'])<=now:
                raise CollectionBlocked('Collection lease is not active')
            self._check_budget(db,now)
            attempt=db.execute("INSERT INTO attempts(run_id,reserved_at,status) VALUES (?,?,'reserved')",[run_id,now.isoformat()]).lastrowid
            # Charge locally before network activity, including ambiguous/crashed calls.
            db.execute('UPDATE quota SET remaining=max(0,remaining-1),observed_at=?',[now.isoformat()])
        return attempt

    def response(self,attempt_id,status,headers=None,http_status=None):
        headers=headers or {}
        def integer(name):
            try:
                n=int(headers.get(name));return n if n>=0 else None
            except (TypeError,ValueError):return None
        remaining=integer('x-requests-remaining');used=integer('x-requests-used');cost=integer('x-requests-last')
        now=self.clock().isoformat()
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            db.execute('UPDATE attempts SET status=?,http_status=?,remaining=?,used=?,last_cost=? WHERE attempt_id=?',[status,http_status,remaining,used,cost,attempt_id])
            if remaining is not None:db.execute('INSERT OR REPLACE INTO quota VALUES (1,?,?)',[remaining,now])

    def finish(self,run_id,status,reason=None,snapshot=None):
        with self.connection() as db:
            db.execute('UPDATE runs SET finished_at=?,status=?,reason=?,snapshot=? WHERE run_id=?',[self.clock().isoformat(),status,reason,str(snapshot) if snapshot else None,run_id])

    def status(self):
        now=self.clock()
        month=now.replace(day=1,hour=0,minute=0,second=0,microsecond=0).isoformat()
        day=now.replace(hour=0,minute=0,second=0,microsecond=0).isoformat()
        with self.connection() as db:
            monthly=db.execute('SELECT count(*) FROM attempts WHERE reserved_at>=?',[month]).fetchone()[0]
            daily=db.execute('SELECT count(*) FROM attempts WHERE reserved_at>=?',[day]).fetchone()[0]
            runs=[dict(r) for r in db.execute('SELECT * FROM runs ORDER BY started_at DESC LIMIT 20')]
            attempts=[dict(r) for r in db.execute('SELECT * FROM attempts ORDER BY attempt_id DESC LIMIT 50')]
            quota=db.execute('SELECT * FROM quota').fetchone()
        return dict(reserved_this_month=monthly,reserved_today=daily,policy=dict(monthly_limit=self.monthly_limit,daily_limit=self.daily_limit,provider_reserve=self.reserve,cooldown_hours=self.cooldown_hours),quota=dict(quota) if quota else None,runs=runs,attempts=attempts)

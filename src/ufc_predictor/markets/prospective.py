"""Append-only paper-signal ledger for prospective market evaluation."""
from __future__ import annotations
import hashlib, json, math, sqlite3
from pathlib import Path
from datetime import datetime, timezone


def _utc(value: str) -> datetime:
    d = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    if d.tzinfo is None:
        raise ValueError('timestamps must include a timezone')
    return d.astimezone(timezone.utc)

def _iso(value: str) -> str:
    return _utc(value).isoformat().replace('+00:00', 'Z')

def _fair(a: float, b: float) -> tuple[float, float]:
    if a <= 0 or b <= 0: raise ValueError('raw implied probabilities must be positive')
    total = a + b
    return a / total, b / total

class ProspectiveLedger:
    def __init__(self, path='data/prospective/prospective.sqlite3'):
        self.path = Path(path); self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript('''
            CREATE TABLE IF NOT EXISTS signals(
              signal_id TEXT PRIMARY KEY,event_id TEXT NOT NULL,fight_id TEXT NOT NULL,
              fighter_a TEXT NOT NULL,fighter_b TEXT NOT NULL,selection TEXT NOT NULL,
              p_model REAL NOT NULL,p_lower REAL NOT NULL,entry_book TEXT NOT NULL,
              entry_decimal REAL NOT NULL,market_p_a REAL NOT NULL,market_p_b REAL NOT NULL,
              created_at TEXT NOT NULL,event_start TEXT NOT NULL,model_version TEXT NOT NULL,
              model_sha256 TEXT NOT NULL,edge_pp REAL NOT NULL,ev_lower REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS closing_quotes(
              id INTEGER PRIMARY KEY AUTOINCREMENT,signal_id TEXT NOT NULL REFERENCES signals(signal_id),
              quote_at TEXT NOT NULL,book TEXT NOT NULL,odds_a REAL NOT NULL,odds_b REAL NOT NULL,
              fair_p_a REAL NOT NULL,fair_p_b REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS outcomes(
              fight_id TEXT PRIMARY KEY,winner TEXT NOT NULL,settled_at TEXT NOT NULL);
            ''')
            for table in ('signals','closing_quotes','outcomes'):
                for op in ('UPDATE','DELETE'):
                    db.execute(f"CREATE TRIGGER IF NOT EXISTS {table}_no_{op.lower()} BEFORE {op} ON {table} BEGIN SELECT RAISE(ABORT,'append-only prospective ledger'); END")
    def connect(self):
        db=sqlite3.connect(self.path); db.row_factory=sqlite3.Row; db.execute('PRAGMA foreign_keys=ON'); return db
    def add_signal(self, row: dict) -> str:
        required=('event_id','fight_id','fighter_a','fighter_b','selection','p_model','p_lower','entry_book','entry_decimal','market_p_a','market_p_b','created_at','event_start','model_version','model_sha256')
        missing=[k for k in required if k not in row]
        if missing: raise ValueError(f'missing signal fields: {missing}')
        created,event_start=_iso(row['created_at']),_iso(row['event_start'])
        if _utc(created)>=_utc(event_start): raise ValueError('signal must be created before event start')
        selection=str(row['selection'])
        if selection not in ('A','B'): raise ValueError('selection must be A or B')
        p,lo=float(row['p_model']),float(row['p_lower'])
        if not (0<=lo<=p<=1): raise ValueError('require 0 <= p_lower <= p_model <= 1')
        price=float(row['entry_decimal'])
        if not math.isfinite(price) or price<=1: raise ValueError('entry decimal odds must exceed 1')
        raw_a,raw_b=float(row['market_p_a']),float(row['market_p_b'])
        fair_a,fair_b=_fair(raw_a,raw_b)
        selected_market=fair_a if selection=='A' else fair_b
        edge=(p-selected_market)*100
        ev=lo*price-1
        clean={k:row[k] for k in required}
        clean.update({'created_at':created,'event_start':event_start,'p_model':p,'p_lower':lo,
                      'entry_decimal':price,'market_p_a':raw_a,'market_p_b':raw_b,
                      'edge_pp':edge,'ev_lower':ev})
        sid=hashlib.sha256(json.dumps(clean,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        with self.connect() as db:
            db.execute('INSERT INTO signals VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                (sid,clean['event_id'],clean['fight_id'],clean['fighter_a'],clean['fighter_b'],selection,p,lo,
                 clean['entry_book'],price,raw_a,raw_b,created,event_start,clean['model_version'],clean['model_sha256'],edge,ev))
        return sid
    def add_closing_quote(self, signal_id: str, quote_at: str, book: str, odds_a: float, odds_b: float) -> int:
        q=_iso(quote_at); a,b=float(odds_a),float(odds_b)
        if a<=1 or b<=1: raise ValueError('closing decimal odds must exceed 1')
        fair_a,fair_b=_fair(1/a,1/b)
        with self.connect() as db:
            sig=db.execute('SELECT * FROM signals WHERE signal_id=?',(signal_id,)).fetchone()
            if sig is None: raise KeyError(signal_id)
            if not (_utc(sig['created_at']) < _utc(q) < _utc(sig['event_start'])):
                raise ValueError('closing quote must be after signal and before event start')
            cur=db.execute('INSERT INTO closing_quotes(signal_id,quote_at,book,odds_a,odds_b,fair_p_a,fair_p_b) VALUES (?,?,?,?,?,?,?)',(signal_id,q,book,a,b,fair_a,fair_b))
            return int(cur.lastrowid)
    def settle_outcome(self, fight_id: str, winner: str, settled_at: str) -> None:
        if winner not in ('A','B'): raise ValueError('winner must be A or B')
        settled=_iso(settled_at)
        with self.connect() as db:
            sig=db.execute('SELECT event_start FROM signals WHERE fight_id=? LIMIT 1',(fight_id,)).fetchone()
            if sig is None: raise KeyError(fight_id)
            if _utc(settled)<_utc(sig['event_start']): raise ValueError('outcome cannot predate event start')
            db.execute('INSERT INTO outcomes VALUES (?,?,?)',(fight_id,winner,settled))
    def report(self) -> dict:
        """Return per-signal prospective diagnostics without quote-join duplication.

        The latest timestamped quote per signal is used as the closing proxy.
        Returns are flat one-unit paper returns, not a staking recommendation.
        """
        with self.connect() as db:
            rows=db.execute("""SELECT s.*, c.fair_p_a, c.fair_p_b, c.quote_at,
                    o.winner, o.settled_at
                FROM signals s
                LEFT JOIN closing_quotes c ON c.id=(
                    SELECT c2.id FROM closing_quotes c2 WHERE c2.signal_id=s.signal_id
                    ORDER BY c2.quote_at DESC, c2.id DESC LIMIT 1)
                LEFT JOIN outcomes o ON o.fight_id=s.fight_id
                ORDER BY COALESCE(o.settled_at,s.created_at), s.signal_id""").fetchall()
        clv=[]; settled=[]; buckets={}; pnl=[]; brier=[]; logloss=[]
        for r in rows:
            entry_a,entry_b=_fair(r['market_p_a'],r['market_p_b'])
            selected_entry=entry_a if r['selection']=='A' else entry_b
            if r['fair_p_a'] is not None:
                selected_close=r['fair_p_a'] if r['selection']=='A' else r['fair_p_b']
                clv.append(float(selected_close-selected_entry))
            if r['winner'] is not None:
                won=int(r['winner']==r['selection']); settled.append(won)
                prob=float(r['p_model']); prob=min(max(prob,1e-12),1-1e-12)
                brier.append((prob-won)**2)
                logloss.append(-(won*math.log(prob)+(1-won)*math.log(1-prob)))
                profit=float(r['entry_decimal']-1.0) if won else -1.0
                pnl.append((r['settled_at'],profit))
                bucket='0-2pp' if r['edge_pp']<2 else '2-5pp' if r['edge_pp']<5 else '5pp+'
                buckets.setdefault(bucket,[]).append((prob,won))
        equity=peak=0.0; max_drawdown=0.0
        for _,profit in pnl:
            equity+=profit; peak=max(peak,equity); max_drawdown=max(max_drawdown,peak-equity)
        calibration={}
        for name,items in buckets.items():
            calibration[name]={'n':len(items),'mean_predicted_win_rate':sum(x[0] for x in items)/len(items),
                               'observed_win_rate':sum(x[1] for x in items)/len(items)}
        n=len(settled); total_profit=sum(x[1] for x in pnl)
        return {'signals':len(rows),'closing_quotes':len(clv),
                'clv_rate':sum(x>0 for x in clv)/len(clv) if clv else None,
                'mean_clv_probability_points':100*sum(clv)/len(clv) if clv else None,
                'settled_signals':n,'win_rate':sum(settled)/n if n else None,
                'flat_one_unit_net_profit':total_profit if n else None,
                'flat_one_unit_roi_pct':100*total_profit/n if n else None,
                'flat_one_unit_max_drawdown':max_drawdown if n else None,
                'brier_score':sum(brier)/n if n else None,
                'log_loss':sum(logloss)/n if n else None,
                'edge_bucket_calibration':calibration,'research_only':True}

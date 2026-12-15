"""Import immutable locks or create a consistent SQLite backup; never collect odds."""
import argparse
import json
import os
from pathlib import Path
from ufc_predictor.config import REPORT_DIR
from ufc_predictor.storage.database import Database


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--database',type=Path,default=Path(os.environ.get('UFC_DATABASE_PATH') or REPORT_DIR/'dashboard.sqlite3'))
    sub = parser.add_subparsers(dest='action',required=True)
    sync = sub.add_parser('import')
    sync.add_argument('--reports',type=Path,default=REPORT_DIR)
    sub.add_parser('status')
    backup = sub.add_parser('backup')
    backup.add_argument('destination',type=Path)
    args = parser.parse_args()
    if args.action != 'import' and not args.database.exists():
        parser.error('Database does not exist; run import first')
    store = Database(args.database)
    if args.action == 'import':print(json.dumps(store.import_reports(args.reports),indent=2))
    elif args.action == 'status':print(json.dumps(store.stats(),indent=2))
    else:print('Backup saved:',store.backup(args.destination))


if __name__=='__main__':main()

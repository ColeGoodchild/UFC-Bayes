"""Validate a fight-day lock against saved official broadcast-start evidence."""
import hashlib
from datetime import datetime, timezone
from urllib.parse import urlparse
from zoneinfo import ZoneInfo
from html.parser import HTMLParser


def first_card_start(html, event_date):
    times = []
    # These are fight-card broadcast times, not ticket-sale dates or the hero's main-card time.
    class Starts(HTMLParser):
        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            classes = set((attrs.get('class') or '').split())
            if not classes.intersection({'c-event-fight-card-broadcaster__time', 'c-listing-viewing-option__time'}) or not attrs.get('data-timestamp'):
                return
            when = datetime.fromtimestamp(int(attrs['data-timestamp']), timezone.utc)
            if when.astimezone(ZoneInfo('America/New_York')).date().isoformat() == event_date:
                times.append(when)
    Starts().feed(html)
    if not times:
        raise ValueError('Official earliest card start unavailable; cannot make a fight-day lock')
    return min(times)


def validate_fight_day_lock(manifest, html, event_date, predicted_at):
    # Hash the saved bytes before UTF-8 decoding: Windows' default encoding and
    # universal-newline conversion must not change the evidence being checked.
    raw = html if isinstance(html, bytes) else html.encode('utf-8')
    if hashlib.sha256(raw).hexdigest() != manifest['official_card_sha256']:
        raise ValueError('Official card evidence hash mismatch')
    html = raw.decode('utf-8')
    url = urlparse(manifest['event_lock_deadline_source_url'])
    if url.scheme != 'https' or url.hostname not in ['ufc.com', 'www.ufc.com'] or not url.path.startswith('/event/'):
        raise ValueError('Expected official UFC event evidence')
    deadline = first_card_start(html, event_date)
    if manifest['event_lock_deadline'] != deadline.isoformat():
        raise ValueError('Lock deadline does not match official first card start')
    when = datetime.fromisoformat(predicted_at.replace('Z', '+00:00'))
    if when.tzinfo is None or when >= deadline:
        raise ValueError('Prediction must precede the earliest official card start')
    return deadline

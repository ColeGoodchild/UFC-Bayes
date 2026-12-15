"""Collector scope, resume and failure tests using local cached pages only."""
import hashlib,importlib.util,json,sys
from pathlib import Path
import pytest


def collector():
    path=Path(__file__).parents[1]/'scripts/collect_detailed_ufcstats.py'
    spec=importlib.util.spec_from_file_location('detailed_collector',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def test_index_scope_dates_and_fallback():
    m=collector();html='''<table><tr><td><a href="/event-details/old">Old</a><span class="b-statistics__date">January 01, 2025</span></td></tr><tr><td><a href="http://ufcstats.com/event-details/new">New</a><span class="b-statistics__date">October 10, 2026</span></td></tr><tr><td><a href="/event-details/unknown">Unknown</a></td></tr></table>'''
    assert m.discover_event_urls(html,2026)==['http://ufcstats.com/event-details/new','http://ufcstats.com/event-details/unknown']


def setup_cache(m,tmp_path,monkeypatch):
    data=tmp_path/'data';raw=data/'raw';report=tmp_path/'reports';report.mkdir();cache=raw/'detailed_html';cache.mkdir(parents=True);dest=data/'external/official_rounds';dest.mkdir(parents=True)
    monkeypatch.setattr(m,'DATA_DIR',data);monkeypatch.setattr(m,'RAW_DIR',raw);monkeypatch.setattr(m,'REPORT_DIR',report)
    def page(url,html):(cache/(hashlib.sha256(url.encode()).hexdigest()+'.html')).write_text(html)
    index='http://ufcstats.com/statistics/events/completed?page=all';event='http://ufcstats.com/event-details/e';fight='http://ufcstats.com/fight-details/f'
    page(index,'<a href="'+event+'">Event</a>')
    page(event,'<h2 class="b-content__title-highlight">Test event</h2><li class="b-list__box-list-item">Date: October 10, 2026</li><a href="'+fight+'">Fight</a>')
    return dest,report,fight


def test_offline_resume_skips_valid_checkpoint_and_limits_scope(tmp_path,monkeypatch):
    m=collector();dest,report,link=setup_cache(m,tmp_path,monkeypatch)
    # Validator is independently covered by detailed parser tests. Here check
    # transport/CLI flow: a validated checkpoint must never fetch its fight page.
    monkeypatch.setattr(m,'validate_rows',lambda rows,fight:rows)
    (dest/'f.json').write_text(json.dumps({'source_url':link,'rounds':[],'fight':{}}))
    monkeypatch.setattr(sys,'argv',['collector','--offline','--start-year','2026','--max-fights','1']);m.main()
    r=json.loads((report/'detailed_ufcstats_collection.json').read_text());assert r['status']=='limited_run';assert r['reused_cached_fights']==1;assert r['newly_downloaded_fights']==0;assert not r['all_site_collection_complete']


def test_missing_page_stops_without_destroying_other_checkpoints(tmp_path,monkeypatch):
    m=collector();dest,report,link=setup_cache(m,tmp_path,monkeypatch);keep=dest/'prior.json';keep.write_text('{}')
    monkeypatch.setattr(sys,'argv',['collector','--offline','--start-year','2026'])
    with pytest.raises(SystemExit) as error:m.main()
    assert error.value.code==1 and keep.read_text()=='{}'
    r=json.loads((report/'detailed_ufcstats_collection.json').read_text());assert r['status']=='incomplete';assert r['enumerated_fights']==1;assert r['completed_cached_fights']==0;assert not r['all_site_collection_complete']

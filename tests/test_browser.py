import sys
from types import SimpleNamespace
from ufc_predictor.data.browser import BrowserFetcher


def test_browser_waits_for_data_after_loading_page(monkeypatch):
    monkeypatch.setitem(sys.modules, 'playwright.sync_api', SimpleNamespace(Error=RuntimeError))
    class Page:
        def __init__(self): self.waits = 0
        def goto(self, url, **kwargs): self.url = url
        def content(self):
            if self.waits == 0: return '<html><title>Loading</title></html>'
            return '<a href="http://ufcstats.com/event-details/e1">Event</a>'
        def wait_for_timeout(self, value): self.waits += 1
    fetcher=BrowserFetcher()
    fetcher.page=Page()
    html=fetcher.get('http://ufcstats.com/statistics/events/completed?page=all')
    assert 'event-details/e1' in html
    assert fetcher.page.waits == 1


def test_browser_returns_rejected_html_after_timeout(monkeypatch):
    monkeypatch.setitem(sys.modules, 'playwright.sync_api', SimpleNamespace(Error=RuntimeError))
    page=SimpleNamespace(goto=lambda *a,**k:None, content=lambda:'<html><title>Blocked</title></html>')
    fetcher=BrowserFetcher(timeout_seconds=0)
    fetcher.page=page
    assert 'Blocked' in fetcher.get('http://ufcstats.com/statistics/events/completed?page=all')

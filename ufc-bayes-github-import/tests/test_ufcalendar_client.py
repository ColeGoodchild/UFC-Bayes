import io
import json
import urllib.error
import pytest
from ufc_predictor.providers.ufcalendar import UFCalendarClient, UFCalendarError

class FakeResponse:
    status = 200
    headers = {"X-RateLimit-Remaining": "97", "Content-Type": "application/json"}
    def __init__(self, payload): self.payload = payload
    def read(self): return json.dumps(self.payload).encode()


def test_client_uses_bearer_auth_and_returns_envelope():
    seen = {}
    def opener(req, timeout):
        seen["url"] = req.full_url
        seen["auth"] = req.get_header("Authorization")
        seen["timeout"] = timeout
        return FakeResponse({"data": [{"id": 1}], "meta": {"page": 1}})
    client = UFCalendarClient("secret-test-key", opener=opener)
    response = client.upcoming_ufc_events(limit=5)
    assert seen["auth"] == "Bearer secret-test-key"
    assert "org=ufc" in seen["url"] and "limit=5" in seen["url"]
    assert response.data == [{"id": 1}]
    assert response.headers["x-ratelimit-remaining"] == "97"


def test_client_requires_key_and_https():
    with pytest.raises(ValueError): UFCalendarClient("")
    with pytest.raises(ValueError): UFCalendarClient("key", base_url="http://example.com")


def test_client_rejects_invalid_envelope():
    client = UFCalendarClient("key", opener=lambda *a, **k: FakeResponse({"wrong": []}))
    with pytest.raises(UFCalendarError): client.get("/events")


def test_http_error_does_not_expose_key():
    def opener(*a, **k):
        raise urllib.error.HTTPError("https://api.ufcalendar.com/v1/events", 403, "Forbidden", {},
                                     io.BytesIO(b'{"error":{"code":"tier_required","message":"Pro required"}}'))
    client = UFCalendarClient("secret-test-key", opener=opener)
    with pytest.raises(UFCalendarError) as exc: client.get("/events")
    assert "tier_required" in str(exc.value)
    assert "secret-test-key" not in str(exc.value)

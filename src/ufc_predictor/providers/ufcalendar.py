"""Small, quota-conscious UFCalendar REST client.

The client never reads credentials from files or logs them. Network access only
occurs when a caller explicitly invokes a method. It intentionally does not
implement the Pro-only live WebSocket feed.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable

DEFAULT_BASE_URL = "https://api.ufcalendar.com/v1"


class UFCalendarError(RuntimeError):
    """Provider request failed; messages never include the API key."""


@dataclass(frozen=True)
class UFCalendarResponse:
    data: Any
    meta: dict
    status_code: int
    headers: dict[str, str]
    raw: dict


class UFCalendarClient:
    def __init__(self, api_key: str | None = None, *, base_url: str = DEFAULT_BASE_URL,
                 timeout_seconds: float = 20.0,
                 opener: Callable | None = None):
        self.api_key = (api_key or os.getenv("UFCALENDAR_API_KEY", "")).strip()
        if not self.api_key:
            raise ValueError("Set UFCALENDAR_API_KEY in the local environment; do not paste it into chat.")
        if not base_url.startswith("https://"):
            raise ValueError("UFCalendar base_url must use HTTPS")
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = float(timeout_seconds)
        self._opener = opener or urllib.request.urlopen

    def get(self, path: str, params: dict | None = None) -> UFCalendarResponse:
        if not path.startswith("/") or ".." in path:
            raise ValueError("path must be an absolute API path without traversal")
        query = urllib.parse.urlencode({k: v for k, v in (params or {}).items() if v is not None})
        url = f"{self.base_url}{path}" + (f"?{query}" if query else "")
        request = urllib.request.Request(url, headers={
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "application/json",
            "User-Agent": "ufc-fight-predictor/phase12",
        }, method="GET")
        try:
            response = self._opener(request, timeout=self.timeout_seconds)
            status = getattr(response, "status", 200)
            headers = {str(k).lower(): str(v) for k, v in response.headers.items()}
            body = response.read()
        except urllib.error.HTTPError as exc:
            # Do not echo request URL/headers: authorization must remain secret.
            try:
                payload = json.loads(exc.read().decode("utf-8"))
                detail = payload.get("error", {}).get("message", "") if isinstance(payload, dict) else ""
                code = payload.get("error", {}).get("code", "") if isinstance(payload, dict) else ""
            except Exception:
                detail, code = "", ""
            suffix = f" ({code})" if code else ""
            raise UFCalendarError(f"UFCalendar returned HTTP {exc.code}{suffix}: {detail or 'request rejected'}") from None
        except urllib.error.URLError as exc:
            raise UFCalendarError(f"UFCalendar connection failed: {getattr(exc, 'reason', 'network error')}") from None
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise UFCalendarError("UFCalendar returned a non-JSON response") from None
        if not isinstance(payload, dict) or "data" not in payload:
            raise UFCalendarError("UFCalendar response did not contain the documented data envelope")
        return UFCalendarResponse(data=payload["data"], meta=payload.get("meta") or {},
                                  status_code=status, headers=headers, raw=payload)

    def usage(self) -> UFCalendarResponse:
        return self.get("/usage")

    def upcoming_ufc_events(self, *, limit: int = 10) -> UFCalendarResponse:
        if not 1 <= int(limit) <= 25:
            raise ValueError("limit must be between 1 and 25")
        return self.get("/events", {"org": "ufc", "status": "upcoming", "limit": int(limit)})

    def event(self, event_id_or_slug: str) -> UFCalendarResponse:
        return self.get(f"/events/{urllib.parse.quote(str(event_id_or_slug), safe='')}")

    def fight_rounds(self, fight_id: str | int) -> UFCalendarResponse:
        return self.get(f"/fights/{urllib.parse.quote(str(fight_id), safe='')}/rounds")

    def coverage(self, *, org: str = "ufc") -> UFCalendarResponse:
        return self.get("/coverage", {"org": org})

from __future__ import annotations
import httpx

from app.core import source_gate

_http_client: httpx.AsyncClient | None = None


def get_http_client() -> httpx.AsyncClient:
    global _http_client
    if _http_client is None or _http_client.is_closed:
        _http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(30.0),
            follow_redirects=True,
            headers={"User-Agent": "FinTel/0.1 Research Platform"},
            # called for every request httpx sends, redirect hops included
            event_hooks={"request": [source_gate.httpx_async_request_hook]},
        )
    return _http_client


async def close_http_client() -> None:
    global _http_client
    if _http_client and not _http_client.is_closed:
        await _http_client.aclose()
        _http_client = None

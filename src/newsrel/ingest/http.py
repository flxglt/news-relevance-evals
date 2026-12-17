"""HTTP fetcher: the only place the ingest layer touches the network."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Final

import httpx

from newsrel.reliability.ratelimit import RateLimiter
from newsrel.reliability.retry import (
    RetryDecision,
    RetryPolicy,
    parse_retry_after,
    retry_call,
)

USER_AGENT: Final = "news-relevance-evals/0.1 (+https://github.com/flxglt/news-relevance-evals)"


def classify_http_error(exc: BaseException) -> RetryDecision:
    """429/5xx and transport errors/timeouts retry (honouring Retry-After); other 4xx do not."""
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        if status == 429:
            return RetryDecision(
                True, parse_retry_after(exc.response.headers.get("Retry-After")), True
            )
        if status >= 500:
            return RetryDecision(True, parse_retry_after(exc.response.headers.get("Retry-After")))
        return RetryDecision(False, None)
    if isinstance(exc, httpx.TransportError):  # includes timeouts
        return RetryDecision(True, None)
    return RetryDecision(False, None)


class HttpFetcher:
    def __init__(
        self,
        *,
        limiter: RateLimiter,
        policy: RetryPolicy,
        transport: httpx.BaseTransport | None = None,
        timeout_s: float = 20.0,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        self._limiter = limiter
        self._policy = policy
        self._sleep = sleep
        self._client = httpx.Client(
            transport=transport,
            timeout=timeout_s,
            follow_redirects=True,
            headers={"User-Agent": USER_AGENT, "Accept": "*/*"},
        )

    def _get(self, url: str, params: Mapping[str, str] | None) -> httpx.Response:
        def attempt() -> httpx.Response:
            resp = self._client.get(url, params=dict(params) if params else None)
            resp.raise_for_status()
            return resp

        kwargs: dict[str, Any] = {}
        if self._sleep is not None:
            kwargs["sleep"] = self._sleep
        return retry_call(
            attempt,
            policy=self._policy,
            classify=classify_http_error,
            limiter=self._limiter,
            **kwargs,
        )

    def get_text(self, url: str, params: Mapping[str, str] | None = None) -> str:
        return self._get(url, params).text

    def get_json(self, url: str, params: Mapping[str, str] | None = None) -> Any:
        return self._get(url, params).json()

    def close(self) -> None:
        self._client.close()

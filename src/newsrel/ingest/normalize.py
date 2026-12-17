"""URL canonicalization, ids and description cleaning. Pure functions."""

from __future__ import annotations

import hashlib
import html
import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

_TRACKING_PARAMS = frozenset(
    {"fbclid", "gclid", "mc_cid", "mc_eid", "igshid", "ocid", "cmpid", "ref_src"}
)
_HOST_PREFIXES = ("www.", "m.", "amp.")
_SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b.*?</\1\s*>", re.IGNORECASE | re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_WP_FOOTER_RE = re.compile(r"\s*The post .{0,300}? appeared first on .{0,100}$", re.IGNORECASE)


def _strip_host_prefix(host: str) -> str:
    for prefix in _HOST_PREFIXES:
        if host.startswith(prefix) and host.count(".") >= 2:
            return host[len(prefix) :]
    return host


def canonicalize_url(url: str) -> str:
    """https scheme, lowercase host without www./m./amp., no tracking params, fragment or
    trailing slash; query params sorted so ordering never splits duplicates."""
    parts = urlsplit(url.strip())
    host = _strip_host_prefix((parts.hostname or "").lower())
    if parts.port and parts.port not in (80, 443):
        host = f"{host}:{parts.port}"
    path = parts.path.rstrip("/")
    query = sorted(
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not k.lower().startswith("utm_") and k.lower() not in _TRACKING_PARAMS
    )
    return urlunsplit(("https", host, path, urlencode(query), ""))


def article_id(canonical_url: str) -> str:
    return hashlib.sha256(canonical_url.encode("utf-8")).hexdigest()[:16]


def registrable_domain(url: str) -> str:
    """Host minus a leading ``www.``. No public-suffix list: ``feeds.example.com`` stays as is
    (documented limitation; the source gate matches on suffix so it still works)."""
    host = (urlsplit(url.strip()).hostname or "").lower()
    return host.removeprefix("www.")


def clean_description(raw: str | None, max_chars: int = 300) -> str | None:
    """Strip HTML, unescape, collapse whitespace, truncate at a word boundary (<= max_chars)."""
    if not raw:
        return None
    text = _SCRIPT_STYLE_RE.sub(" ", raw)
    text = _TAG_RE.sub(" ", text)
    text = html.unescape(text)
    text = _WS_RE.sub(" ", text).strip()
    text = _WP_FOOTER_RE.sub("", text).strip()
    if not text:
        return None
    if len(text) <= max_chars:
        return text
    budget = max_chars - 1  # room for the ellipsis
    cut = text[:budget]
    if text[budget] != " " and " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:-") + "…"

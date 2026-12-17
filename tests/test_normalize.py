from __future__ import annotations

from newsrel.ingest.normalize import (
    article_id,
    canonicalize_url,
    clean_description,
    registrable_domain,
)


def test_canonicalize_strips_tracking_fragment_and_trailing_slash() -> None:
    url = "http://WWW.Example.com/a/b/?utm_source=x&utm_medium=y&fbclid=1&gclid=2&id=7#frag"
    assert canonicalize_url(url) == "https://example.com/a/b?id=7"


def test_canonicalize_drops_mobile_and_amp_hosts() -> None:
    assert canonicalize_url("https://m.example.com/x") == "https://example.com/x"
    assert canonicalize_url("https://amp.example.com/x") == "https://example.com/x"


def test_canonicalize_keeps_two_label_hosts_intact() -> None:
    assert canonicalize_url("https://m.com/x") == "https://m.com/x"


def test_canonicalize_sorts_query_so_order_does_not_split_duplicates() -> None:
    a = canonicalize_url("https://example.com/p?b=2&a=1")
    b = canonicalize_url("https://example.com/p?a=1&b=2")
    assert a == b


def test_canonicalize_root_and_default_port() -> None:
    assert canonicalize_url("https://example.com/") == "https://example.com"
    assert canonicalize_url("https://example.com:443/x") == "https://example.com/x"
    assert canonicalize_url("https://example.com:8443/x") == "https://example.com:8443/x"


def test_article_id_is_stable_16_hex() -> None:
    a = article_id("https://example.com/x")
    assert a == article_id("https://example.com/x")
    assert len(a) == 16 and int(a, 16) >= 0
    assert a != article_id("https://example.com/y")


def test_registrable_domain_strips_www_only() -> None:
    assert registrable_domain("https://www.Example.com/x") == "example.com"
    assert registrable_domain("https://feeds.example.com/x") == "feeds.example.com"


def test_clean_description_strips_html_and_unescapes() -> None:
    raw = "<p>Acme &amp; Co <b>won</b></p><script>alert(1)</script><style>p{}</style>  big  deal"
    assert clean_description(raw) == "Acme & Co won big deal"


def test_clean_description_empty_inputs() -> None:
    assert clean_description(None) is None
    assert clean_description("") is None
    assert clean_description("<p> </p>") is None


def test_clean_description_truncates_at_word_boundary() -> None:
    raw = "word " * 200
    out = clean_description(raw, 300)
    assert out is not None
    assert len(out) <= 300
    assert out.endswith("…")
    assert not out.rstrip("…").endswith("wor")  # no mid-word cut


def test_clean_description_short_text_untouched() -> None:
    assert clean_description("Short text.") == "Short text."


def test_clean_description_removes_wordpress_footer() -> None:
    raw = "Real summary. The post Some Title appeared first on Example News."
    assert clean_description(raw) == "Real summary."


def test_clean_description_one_giant_token_still_bounded() -> None:
    out = clean_description("x" * 1000, 300)
    assert out is not None and len(out) <= 300

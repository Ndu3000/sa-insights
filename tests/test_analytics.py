"""Tests for the visitor-analytics layer.

The policies that matter: analytics is a strict no-op without a key (a laptop
run must send nothing), visitor ids are opaque and stable (the raw session key
must never leave the process), and a capture failure can never raise into the
request path.
"""

from __future__ import annotations

import urllib.error

import pytest

from sa_insights import analytics


@pytest.fixture()
def configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(analytics, "API_KEY", "phc_test_key")
    monkeypatch.setattr(analytics, "HOST", "https://eu.i.posthog.com")
    monkeypatch.setattr(analytics, "SURFACE", "chat-api")


def test_disabled_without_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(analytics, "API_KEY", "")
    assert not analytics.enabled()
    assert analytics.capture("chat_asked", distinct_id="x") is False
    assert analytics.browser_snippet(surface="pages") == ""
    assert analytics.status()["reason"] == "POSTHOG_API_KEY not set"


def test_visitor_id_is_stable_and_hides_the_raw_session() -> None:
    a = analytics.visitor_id("web-abc123")
    b = analytics.visitor_id("web-abc123")
    assert a == b
    assert "web-abc123" not in a
    assert analytics.visitor_id("web-other") != a


def test_visitor_id_handles_missing_session() -> None:
    assert analytics.visitor_id(None) == analytics.visitor_id("anonymous")


def test_browser_snippet_contains_key_and_surface(configured: None) -> None:
    snippet = analytics.browser_snippet(surface="pages")
    assert "phc_test_key" in snippet
    assert "https://eu.i.posthog.com" in snippet
    assert "surface: 'pages'" in snippet
    # Anonymous visitors must not get person profiles built for them.
    assert "person_profiles: 'identified_only'" in snippet


def test_capture_posts_expected_payload(
    configured: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: dict = {}

    class FakeResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(request, timeout):
        import json

        sent["url"] = request.full_url
        sent["body"] = json.loads(request.data.decode("utf-8"))
        return FakeResponse()

    monkeypatch.setattr(analytics.urllib.request, "urlopen", fake_urlopen)
    ok = analytics.capture("chat_asked", distinct_id="abc", properties={"kind": "answer"})
    assert ok is True
    assert sent["url"] == "https://eu.i.posthog.com/capture/"
    assert sent["body"]["api_key"] == "phc_test_key"
    assert sent["body"]["event"] == "chat_asked"
    assert sent["body"]["distinct_id"] == "abc"
    assert sent["body"]["properties"]["kind"] == "answer"
    assert sent["body"]["properties"]["$process_person_profile"] is False


def test_capture_failure_never_raises(
    configured: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(request, timeout):
        raise urllib.error.URLError("network down")

    monkeypatch.setattr(analytics.urllib.request, "urlopen", boom)
    assert analytics.capture("chat_asked", distinct_id="abc") is False


def test_log_chat_turn_sends_shape_not_content(
    configured: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict = {}

    def fake_capture(event, *, distinct_id, properties=None, timeout=3.0):
        captured.update(event=event, distinct_id=distinct_id, properties=properties)
        return True

    monkeypatch.setattr(analytics, "capture", fake_capture)
    ok = analytics.log_chat_turn(
        session_id="web-secret-session",
        kind="answer",
        latency_ms=123.456,
        grounded=True,
    )
    assert ok is True
    assert captured["event"] == "chat_asked"
    assert "web-secret-session" not in captured["distinct_id"]
    assert captured["properties"]["kind"] == "answer"
    assert captured["properties"]["latency_ms"] == 123.5
    # No question or answer text may appear anywhere in the payload.
    assert "question" not in captured["properties"]
    assert "text" not in captured["properties"]
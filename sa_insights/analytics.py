"""Optional PostHog product analytics: who is visiting, and from where.

Design
------
Like ``tracking.py``, everything here is **gated**: with no ``POSTHOG_API_KEY``
set, every function is a cheap no-op and the app behaves identically. A laptop
run or a bare container sends nothing; a deployment that sets the key gets
visitor analytics.

Why PostHog
-----------
The question this answers is "is anyone other than me using the site?".
MLflow tracks *model runs*, not *people*: it cannot distinguish one visitor
from ten. PostHog is open source (MIT), has a free cloud tier, and counts
distinct visitors per surface — which is exactly the missing signal.

What is captured
----------------
* ``chat_asked`` — one event per question, with an opaque hashed session id as
  the distinct id. Enough to count unique chatters without profiling anyone.
* Page views on the static site and the Streamlit dashboard are captured by the
  browser snippet (``posthog-js``), not from here.

What is deliberately NOT captured
---------------------------------
No question text, no answers, no IP addresses (``$ip`` is stripped server-side
by PostHog when ``$process_person_profile`` is false and ip capture is off).
The session id is hashed before it leaves this process, so even the analytics
store cannot link events back to a raw client session key.

Never raises: an analytics outage must not break an answer or a page render.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import urllib.error
import urllib.request

LOG = logging.getLogger("sa-insights.analytics")

# The project API key (starts with ``phc_``). Public by design — it is the same
# key the browser snippet uses — but kept in the environment so a checkout
# without analytics configured stays a no-op.
API_KEY = os.getenv("POSTHOG_API_KEY", "").strip()

# EU cloud by default; set to https://us.i.posthog.com for US projects or a
# self-hosted URL.
HOST = os.getenv("POSTHOG_HOST", "https://eu.i.posthog.com").strip().rstrip("/")

# Which surface events are attributed to. Set per deployment surface so the
# PostHog dashboard can break visitors down by site.
SURFACE = os.getenv("POSTHOG_SURFACE", "sa-insights").strip()


def enabled() -> bool:
    return bool(API_KEY)


def status() -> dict:
    """Human-readable analytics state, for logs and diagnostics."""
    return {
        "enabled": enabled(),
        "host": HOST if enabled() else None,
        "surface": SURFACE,
        "reason": None if enabled() else "POSTHOG_API_KEY not set",
    }


def visitor_id(session_id: str | None) -> str:
    """Stable opaque id for a client session.

    Hashed so the analytics store never holds the raw session key, and prefixed
    with the surface so the same browser session on two surfaces is not merged
    into one person by accident.
    """
    raw = (session_id or "anonymous").encode("utf-8")
    return f"{SURFACE}-{hashlib.sha256(raw).hexdigest()[:24]}"


def capture(
    event: str,
    *,
    distinct_id: str,
    properties: dict | None = None,
    timeout: float = 3.0,
) -> bool:
    """Send one event to PostHog. Returns True on success, False otherwise.

    Uses the stdlib HTTP client rather than the posthog SDK: one POST per event
    needs no dependency, no background queue and no flush-on-exit semantics in
    a serverless container that may be frozen at any moment.

    Never raises.
    """
    if not enabled():
        return False

    payload = {
        "api_key": API_KEY,
        "event": event,
        "distinct_id": distinct_id,
        "properties": {
            "surface": SURFACE,
            "$lib": "sa-insights-analytics",
            # Do not build a person profile: this is a public unauthenticated
            # demo, and counting visitors needs no durable identity.
            "$process_person_profile": False,
            **(properties or {}),
        },
    }

    request = urllib.request.Request(
        HOST + "/capture/",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return 200 <= getattr(response, "status", 0) < 300
    except (urllib.error.URLError, OSError, ValueError) as exc:
        LOG.warning("posthog capture failed: %s: %s", type(exc).__name__, exc)
        return False


def log_chat_turn(
    *,
    session_id: str | None,
    kind: str,
    latency_ms: float,
    grounded: bool,
) -> bool:
    """Record one chat turn as a visitor event.

    Only the shape of the turn is captured (answered/refused, grounded or not,
    latency) — never the question or answer text. That is enough to count
    unique chatters and spot usage spikes without storing what anyone asked.
    """
    return capture(
        "chat_asked",
        distinct_id=visitor_id(session_id),
        properties={
            "kind": kind,
            "latency_ms": round(float(latency_ms), 1),
            "grounded": bool(grounded),
        },
    )


def browser_snippet(*, surface: str, autocapture: bool = True) -> str:
    """The posthog-js loader for an HTML page, or "" when analytics is off.

    Loaded from PostHog's own CDN so no bundle step is needed for the static
    site. ``person_profiles=identified_only`` keeps anonymous visitors as
    anonymous counts rather than building profiles of strangers.
    """
    if not enabled():
        return ""
    return (
        "<script>\n"
        "  !function(t,e){var o,n,p,r;e.__SV||(window.posthog=e,e._i=[],e.init=function(i,s,a)"
        "{function g(t,e){var o=e.split('.');2==o.length&&(t=t[o[0]],e=o[1]),t[e]=function()"
        "{t.push([e].concat(Array.prototype.slice.call(arguments,0)))}}(p=t.createElement('script'))"
        ".type='text/javascript',p.async=!0,p.src=s.api_host+'/static/array.js',"
        "(r=t.getElementsByTagName('script')[0]).parentNode.insertBefore(p,r);var u=e;"
        "for(void 0!==a?u=e[a]=[]:a='posthog',u.people=u.people||[],u.toString=function(t)"
        "{var e='posthog';return'posthog'!==a&&(e+='.'+a),t||(e+=' (stub)'),e},u.people.toString="
        "function(){return u.toString(1)+'.people (stub)'},o='init capture register register_once "
        "register_for_session unregister unregister_for_session getFeatureFlag getFeatureFlagPayload "
        "isFeatureEnabled reloadFeatureFlags updateEarlyAccessFeatureEnrollment "
        "getEarlyAccessFeatures getActiveMatchingSurveys getSurveys getNextSurveyStep onSessionId "
        "setPersonProperties groups identify alias people.set people.set_once set_config register "
        "register_once unregister opt_in_capturing opt_out_capturing has_opted_in_capturing "
        "has_opted_out_capturing clear_opt_in_out_capturing debug'.split(' '),n=0;n<o.length;n++)"
        "g(u,o[n]);e._i.push([i,s,a])},e.__SV=1)}(document,window.posthog||[]);\n"
        f"  posthog.init('{API_KEY}', {{\n"
        f"    api_host: '{HOST}',\n"
        "    person_profiles: 'identified_only',\n"
        f"    autocapture: {'true' if autocapture else 'false'},\n"
        "    capture_pageview: true,\n"
        "    capture_pageleave: true,\n"
        f"    loaded: function(ph) {{ ph.register({{ surface: '{surface}' }}); }}\n"
        "  });\n"
        "</script>"
    )
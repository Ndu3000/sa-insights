#!/usr/bin/env python
"""Report who is visiting the site, from PostHog.

Answers the question "is anyone other than me using this?" without opening the
PostHog UI: distinct visitors per surface over a lookback window, plus the
event counts behind them.

Requires a **personal** API key (PostHog -> Settings -> User -> Personal API
keys) with query read access — the project token (phc_...) is write-only and
cannot read events back.

Usage:
    set POSTHOG_PERSONAL_API_KEY=phx_...
    python scripts/visitor_report.py            # last 7 days
    python scripts/visitor_report.py --days 30
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sa_insights import analytics  # noqa: E402

# Project id is not secret; it appears in every PostHog URL. Overridable so a
# different project can be queried without editing this file.
PROJECT_ID = os.getenv("POSTHOG_PROJECT_ID", "373711")


def hogql(query: str, host: str, key: str) -> dict:
    request = urllib.request.Request(
        f"{host}/api/projects/{PROJECT_ID}/query/",
        data=json.dumps({"query": {"kind": "HogQLQuery", "query": query}}).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=7, help="lookback window (default 7)")
    args = parser.parse_args()

    key = os.getenv("POSTHOG_PERSONAL_API_KEY", "").strip()
    if not key:
        print("POSTHOG_PERSONAL_API_KEY is not set.")
        print("Create one at PostHog -> Settings -> User -> Personal API keys")
        print("(needs query read access), then re-run.")
        return 1

    host = analytics.HOST
    # HogQL string literals use single quotes; the window is an int we control.
    days = max(1, min(args.days, 365))
    visitors = hogql(
        "SELECT properties.surface AS surface, count(DISTINCT distinct_id) AS visitors, "
        f"count() AS events FROM events WHERE timestamp > now() - INTERVAL {days} DAY "
        "GROUP BY surface ORDER BY visitors DESC",
        host,
        key,
    )
    recent = hogql(
        "SELECT event, distinct_id, properties.surface, timestamp FROM events "
        f"WHERE timestamp > now() - INTERVAL {days} DAY ORDER BY timestamp DESC LIMIT 20",
        host,
        key,
    )

    print(f"Visitors in the last {days} day(s) — project {PROJECT_ID} ({host})")
    print("-" * 60)
    rows = visitors.get("results") or []
    if not rows:
        print("No events yet. Either nobody has visited, or analytics is not")
        print("configured on the deployed surfaces (POSTHOG_API_KEY).")
    for surface, count, events in rows:
        print(f"  {surface or '(unknown)':<14} {count:>4} distinct visitor(s)   {events:>6} event(s)")

    print("\nMost recent events:")
    for event, distinct_id, surface, timestamp in recent.get("results") or []:
        print(f"  {timestamp}  {event:<22} {surface or '-':<12} {distinct_id}")

    print("\nNote: your own visits count too. Filter your browser out in the")
    print("PostHog UI (Activity -> 'Filter out internal and test users'), or")
    print("compare distinct ids against your own from the events above.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except urllib.error.HTTPError as exc:
        print(f"PostHog API error {exc.code}: {exc.read().decode('utf-8', 'replace')[:300]}")
        raise SystemExit(1) from None
    except (urllib.error.URLError, OSError) as exc:
        print(f"Could not reach PostHog: {exc}")
        raise SystemExit(1) from None
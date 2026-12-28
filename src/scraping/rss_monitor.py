"""Compliant public RSS brand reputation monitor (`feedparser` + `robots.txt`).

Strict rules:
  - Checks `robots.txt` before fetching every RSS feed URL.
  - Polite rate limiting between feed requests (`RSS_RATE_LIMIT_SEC`).
  - Never bypasses CAPTCHA, authentication, or anti-bot protections.
  - Deduplicates strictly by `link`.
  - Stored SEPARATELY from Google Drive dataset in `data/external/brand_rss_items.csv`
    and SQLite tables `brand_mentions` / `scraping_metadata` (`data_layer='external_rss'`).
"""

from __future__ import annotations

import html
import json
import re
import time
import urllib.parse
import urllib.robotparser
from datetime import datetime, timezone

import feedparser
import pandas as pd
import requests

from config.phase5_settings import (
    BRAND_RELEVANCE_KEYWORDS,
    RSS_FEEDS,
    RSS_ITEMS_CSV,
    RSS_RATE_LIMIT_SEC,
    RSS_SUMMARY_JSON,
    RSS_TIMEOUT_SEC,
    RSS_USER_AGENT,
    ensure_phase5_dirs,
)
from src.database.db import init_db, save_brand_mentions, save_scraping_meta

HTML_TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")


def _strip_html(text: str) -> str:
    if not text:
        return ""
    cleaned = HTML_TAG_RE.sub(" ", html.unescape(str(text)))
    return WS_RE.sub(" ", cleaned).strip()


def _check_robots_allowed(url: str, user_agent: str) -> tuple[bool | None, str | None]:
    """Return (allowed, error_note). Strictly treats Disallow as blocked."""
    parsed = urllib.parse.urlparse(url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    rp = urllib.robotparser.RobotFileParser()
    try:
        resp = requests.get(
            robots_url,
            headers={"User-Agent": user_agent},
            timeout=RSS_TIMEOUT_SEC,
        )
        if resp.status_code == 200:
            rp.parse(resp.text.splitlines())
            return bool(rp.can_fetch(user_agent, url)), None
        if resp.status_code in (401, 403):
            return False, f"robots.txt returned HTTP {resp.status_code}; respecting restriction"
        # 404 means no robots.txt restriction published
        return True, f"robots.txt HTTP {resp.status_code} (no restriction file)"
    except Exception as exc:
        return None, f"robots.txt check failed: {type(exc).__name__}: {exc}"


def _match_keywords(title: str, summary: str) -> list[str]:
    blob = f"{title} {summary}".lower()
    hits = []
    for kw in BRAND_RELEVANCE_KEYWORDS:
        if re.search(rf"\b{re.escape(kw)}\b", blob):
            hits.append(kw)
    return sorted(set(hits))


def run(feeds: list[dict] | None = None, rate_limit_sec: float = RSS_RATE_LIMIT_SEC) -> dict:
    ensure_phase5_dirs()
    init_db()
    target_feeds = feeds or RSS_FEEDS

    all_items: list[dict] = []
    seen_links: set[str] = set()
    feed_logs: list[dict] = []
    headers = {"User-Agent": RSS_USER_AGENT}

    for idx, feed_cfg in enumerate(target_feeds):
        source = feed_cfg["source"]
        url = feed_cfg["url"]
        now = datetime.now(timezone.utc).isoformat()

        if idx > 0 and rate_limit_sec > 0:
            time.sleep(rate_limit_sec)

        allowed, robots_note = _check_robots_allowed(url, RSS_USER_AGENT)
        if allowed is False:
            meta = {
                "source_name": source,
                "feed_url": url,
                "robots_allowed": False,
                "http_status": None,
                "fetch_status": "blocked_by_robots",
                "items_fetched": 0,
                "items_new_inserted": 0,
                "items_relevant": 0,
                "error_detail": robots_note,
                "fetched_at": now,
            }
            save_scraping_meta(meta)
            feed_logs.append(meta)
            print(f"[rss] BLOCKED by robots.txt: {source} ({robots_note})")
            continue

        try:
            resp = requests.get(url, headers=headers, timeout=RSS_TIMEOUT_SEC)
            http_status = resp.status_code
            if http_status != 200:
                meta = {
                    "source_name": source,
                    "feed_url": url,
                    "robots_allowed": allowed,
                    "http_status": http_status,
                    "fetch_status": "http_error",
                    "items_fetched": 0,
                    "items_new_inserted": 0,
                    "items_relevant": 0,
                    "error_detail": f"HTTP {http_status} (no bypass attempted)",
                    "fetched_at": now,
                }
                save_scraping_meta(meta)
                feed_logs.append(meta)
                print(f"[rss] HTTP {http_status}: {source}")
                continue

            parsed = feedparser.parse(resp.content)
            feed_items = []
            relevant_in_feed = 0
            for entry in parsed.entries:
                link = str(entry.get("link", "")).strip()
                if not link or link in seen_links:
                    continue
                seen_links.add(link)
                title = _strip_html(entry.get("title", ""))
                summary = _strip_html(entry.get("summary", "") or entry.get("description", ""))
                published = str(entry.get("published", "") or entry.get("updated", "")).strip()
                matched = _match_keywords(title, summary)
                is_rel = len(matched) > 0
                if is_rel:
                    relevant_in_feed += 1
                item = {
                    "title": title,
                    "link": link,
                    "published": published,
                    "source": source,
                    "summary": summary[:600],
                    "is_relevant": is_rel,
                    "matched_keywords": ", ".join(matched),
                    "fetched_at": now,
                }
                feed_items.append(item)
                all_items.append(item)

            new_inserted = save_brand_mentions(feed_items)
            status_str = "ok" if feed_items else "empty_feed"
            meta = {
                "source_name": source,
                "feed_url": url,
                "robots_allowed": allowed,
                "http_status": http_status,
                "fetch_status": status_str,
                "items_fetched": len(feed_items),
                "items_new_inserted": new_inserted,
                "items_relevant": relevant_in_feed,
                "error_detail": robots_note if allowed is None else None,
                "fetched_at": now,
            }
            save_scraping_meta(meta)
            feed_logs.append(meta)
            print(
                f"[rss] {source}: fetched={len(feed_items)}, new={new_inserted}, "
                f"relevant={relevant_in_feed}, robots={allowed}"
            )
        except Exception as exc:
            meta = {
                "source_name": source,
                "feed_url": url,
                "robots_allowed": allowed,
                "http_status": None,
                "fetch_status": "request_error",
                "items_fetched": 0,
                "items_new_inserted": 0,
                "items_relevant": 0,
                "error_detail": f"{type(exc).__name__}: {exc}",
                "fetched_at": now,
            }
            save_scraping_meta(meta)
            feed_logs.append(meta)
            print(f"[rss] ERROR {source}: {type(exc).__name__}: {exc}")

    # Merge deduplicated CSV in data/external/ (separate from data/raw/)
    new_df = pd.DataFrame(
        all_items,
        columns=[
            "title", "link", "published", "source", "summary",
            "is_relevant", "matched_keywords", "fetched_at",
        ],
    )
    if RSS_ITEMS_CSV.exists():
        old_df = pd.read_csv(RSS_ITEMS_CSV, encoding="utf-8")
        merged = pd.concat([old_df, new_df], ignore_index=True).drop_duplicates(subset=["link"], keep="first")
    else:
        merged = new_df.drop_duplicates(subset=["link"], keep="first")
    merged.to_csv(RSS_ITEMS_CSV, index=False, encoding="utf-8")

    summary = {
        "module": "Brand Monitoring (Public RSS)",
        "data_layer": "external_rss",
        "separate_from_drive_dataset": True,
        "robots_txt_checked": True,
        "rate_limit_sec": rate_limit_sec,
        "feeds_attempted": len(feed_logs),
        "feeds_ok": sum(1 for f in feed_logs if f["fetch_status"] == "ok"),
        "total_items_this_run": len(all_items),
        "total_unique_items_stored": int(len(merged)),
        "total_relevant_items_stored": int(merged["is_relevant"].sum()) if not merged.empty else 0,
        "relevance_keywords": BRAND_RELEVANCE_KEYWORDS,
        "feed_logs": feed_logs,
        "artifacts": {
            "csv": str(RSS_ITEMS_CSV),
            "summary_json": str(RSS_SUMMARY_JSON),
        },
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    RSS_SUMMARY_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[rss] Total stored unique={summary['total_unique_items_stored']}, "
        f"relevant={summary['total_relevant_items_stored']} -> {RSS_ITEMS_CSV}"
    )
    return summary


if __name__ == "__main__":
    run()

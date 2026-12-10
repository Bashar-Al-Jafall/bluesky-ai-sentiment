"""Collect public Bluesky posts for one hashtag.

A plain "latest" search only returns the last few hours, so the period is
split into equal time windows (default: 90 days x 4 windows of 6 hours) and
each window gets the same number of posts. This keeps the sample balanced
over days and times of day. Each window needs only a few requests, so no deep
pagination is necessary.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

import pandas as pd
from atproto import Client, models
from atproto.exceptions import (BadRequestError, NetworkError, RateLimitExceededError,
                                RequestException, UnauthorizedError)
from tqdm import tqdm

from . import config

log = logging.getLogger(__name__)

HASHTAG_PATTERN = re.compile(r"(?<![\w#])#(\w+)")
COLUMNS = [
    "uri", "author_handle", "author_did", "created_at", "indexed_at", "text", "langs",
    "hashtags", "labels", "like_count", "repost_count", "reply_count", "quote_count",
]


class CredentialsError(RuntimeError):
    """Raised when the Bluesky login data is missing from the environment."""


@dataclass(frozen=True)
class TimeWindow:
    start: datetime
    end: datetime

    def as_params(self) -> dict[str, str]:
        fmt = "%Y-%m-%dT%H:%M:%SZ"
        return {"since": self.start.strftime(fmt), "until": self.end.strftime(fmt)}


# ---------------------------------------------------------------------------
# Login
# ---------------------------------------------------------------------------
def load_credentials() -> tuple[str, str]:
    """Read handle and app password from the environment (.env)."""
    handle = os.getenv("BLUESKY_HANDLE", "").strip().lstrip("@")
    password = os.getenv("BLUESKY_APP_PASSWORD", "").strip()
    if not handle or not password:
        raise CredentialsError(
            "BLUESKY_HANDLE or BLUESKY_APP_PASSWORD is missing. "
            "Copy .env.example to .env and fill in your data."
        )
    return handle, password


def connect() -> Client:
    """Log in to Bluesky with the app password from .env."""
    handle, password = load_credentials()
    client = Client()
    try:
        profile = client.login(handle, password)
    except (BadRequestError, UnauthorizedError) as err:
        raise CredentialsError(
            f"Login as '{handle}' failed ({err.__class__.__name__}). "
            "Check BLUESKY_HANDLE (e.g. name.bsky.social) and the app password in .env."
        ) from err
    log.info("Logged in as @%s", profile.handle)
    return client


# ---------------------------------------------------------------------------
# Time windows
# ---------------------------------------------------------------------------
def build_windows(days: int, slots_per_day: int, now: datetime | None = None) -> list[TimeWindow]:
    """Split the last `days` full UTC days into equal windows, oldest first."""
    now = now or datetime.now(timezone.utc)
    period_end = now.replace(hour=0, minute=0, second=0, microsecond=0)
    period_start = period_end - timedelta(days=days)
    step = timedelta(hours=24 / slots_per_day)

    windows = []
    start = period_start
    while start < period_end:
        windows.append(TimeWindow(start, min(start + step, period_end)))
        start += step
    return windows


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
def extract_hashtags(record: Any) -> list[str]:
    """Return the lowercase hashtags of a post record without duplicates."""
    tags: list[str] = []
    for facet in getattr(record, "facets", None) or []:
        for feature in getattr(facet, "features", None) or []:
            if isinstance(feature, models.AppBskyRichtextFacet.Tag):
                tags.append(feature.tag)
    tags.extend(getattr(record, "tags", None) or [])

    if not tags:  # fall back to the text if the client set no facets
        tags = HASHTAG_PATTERN.findall(getattr(record, "text", "") or "")

    return list(dict.fromkeys(tag.lower().lstrip("#") for tag in tags))


def extract_labels(post: Any) -> list[str]:
    """Moderation labels of a post: set by Bluesky (post.labels) or by the
    author (record.labels), e.g. "porn", "nudity", "graphic-media"."""
    values = [label.val for label in getattr(post, "labels", None) or []]
    self_labels = getattr(post.record, "labels", None)
    if isinstance(self_labels, models.ComAtprotoLabelDefs.SelfLabels):
        values += [label.val for label in self_labels.values]
    elif self_labels is not None:  # unparsed record: plain dict-like object
        try:
            values += [item["val"] for item in self_labels["values"]]
        except (KeyError, TypeError):
            pass
    return list(dict.fromkeys(values))


def post_to_row(post: Any) -> dict[str, Any]:
    """Flatten one post view from the API into a table row."""
    record = post.record
    return {
        "uri": post.uri,
        "author_handle": post.author.handle,
        "author_did": post.author.did,
        "created_at": getattr(record, "created_at", None),
        "indexed_at": post.indexed_at,
        "text": getattr(record, "text", "") or "",
        "langs": "|".join(getattr(record, "langs", None) or []),
        "hashtags": "|".join(extract_hashtags(record)),
        "labels": "|".join(extract_labels(post)),
        "like_count": post.like_count or 0,
        "repost_count": post.repost_count or 0,
        "reply_count": post.reply_count or 0,
        "quote_count": post.quote_count or 0,
    }


# ---------------------------------------------------------------------------
# API access
# ---------------------------------------------------------------------------
def search_page(client: Client, params: dict[str, Any], retries: int = config.MAX_RETRIES,
                sleep: Callable[[float], None] = time.sleep):
    """One search request. Network errors, rate limits and server errors are
    retried with growing pauses; bad requests and login errors are not."""
    for attempt in range(1, retries + 1):
        try:
            return client.app.bsky.feed.search_posts(params=params)
        except (NetworkError, RequestException) as err:
            if attempt == retries:
                raise
            # Bluesky counts requests per 5 minutes, so after a rate limit wait the maximum.
            wait = config.MAX_WAIT_S if isinstance(err, RateLimitExceededError) \
                else min(config.MAX_WAIT_S, 2 ** attempt)
            log.warning("Request failed (%s), retry %d/%d in %ds", err.__class__.__name__,
                        attempt, retries - 1, wait)
            sleep(wait)
    raise RuntimeError("unreachable")


def iter_window_posts(
    client: Client,
    query: str,
    language: str,
    window: TimeWindow,
    limit: int,
    pause_s: float = config.REQUEST_PAUSE_S,
) -> Iterator[Any]:
    """Yield up to `limit` posts from one time window, following the cursor."""
    cursor = None
    returned = 0
    while returned < limit:
        params = {
            "q": query,
            "lang": language,
            "sort": "latest",
            "limit": min(config.PAGE_SIZE, limit - returned),
            **window.as_params(),
        }
        if cursor:
            params["cursor"] = cursor

        response = search_page(client, params)
        for post in response.posts:
            yield post
            returned += 1
            if returned >= limit:
                return

        cursor = response.cursor
        if not response.posts or not cursor:
            return
        time.sleep(pause_s)


# ---------------------------------------------------------------------------
# Checkpoints: a long run can be stopped (Ctrl+C) and continued later
# ---------------------------------------------------------------------------
def _load_progress(progress_file: Path, run_id: dict[str, Any]) -> set[str]:
    """Windows already collected by an earlier, interrupted run with the same settings."""
    try:
        saved = json.loads(progress_file.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return set()
    return set(saved.get("done", [])) if saved.get("run") == run_id else set()


def _save_progress(progress_file: Path, run_id: dict[str, Any], done: set[str]) -> None:
    progress_file.write_text(json.dumps({"run": run_id, "done": sorted(done)}), encoding="utf-8")


def clear_checkpoint(partial_file: Path = config.PARTIAL_POSTS_FILE,
                     progress_file: Path = config.COLLECT_PROGRESS_FILE) -> None:
    """Delete the intermediate files once the final CSV has been written."""
    for path in (partial_file, progress_file):
        path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Collection
# ---------------------------------------------------------------------------
def collect_posts(
    client: Client,
    hashtag: str = config.DEFAULT_HASHTAG,
    days: int = config.DEFAULT_DAYS,
    total: int = config.DEFAULT_TOTAL_POSTS,
    language: str = config.DEFAULT_LANGUAGE,
    slots_per_day: int = config.SLOTS_PER_DAY,
    now: datetime | None = None,
    pause_s: float = config.REQUEST_PAUSE_S,
    partial_file: Path | None = config.PARTIAL_POSTS_FILE,
    progress_file: Path = config.COLLECT_PROGRESS_FILE,
) -> pd.DataFrame:
    """Collect up to `total` posts with #hashtag, spread evenly over the last
    `days` days. After each time window the posts are appended to
    `partial_file`, so an interrupted run continues where it stopped
    (pass partial_file=None to keep everything in memory)."""
    hashtag = hashtag.lstrip("#")
    windows = build_windows(days, slots_per_day, now)
    per_window = math.ceil(total / len(windows))
    run_id = {"hashtag": hashtag, "language": language, "days": days, "total": total,
              "slots_per_day": slots_per_day, "period_end": windows[-1].as_params()["until"]}

    done: set[str] = set()
    if partial_file is not None:
        partial_file.parent.mkdir(parents=True, exist_ok=True)
        done = _load_progress(progress_file, run_id)
        if not done:
            partial_file.unlink(missing_ok=True)  # left over from a run with other settings

    todo = [w for w in windows if w.as_params()["since"] not in done]
    log.info("Searching #%s (%s): %d windows of %d hours, up to %d posts each",
             hashtag, language, len(windows), 24 // slots_per_day, per_window)
    if done:
        log.info("Continuing an interrupted run: %d of %d windows already done",
                 len(done), len(windows))

    rows: list[dict[str, Any]] = []
    collected = 0
    progress = tqdm(todo, desc="Time windows", unit="window")
    for window in progress:
        window_rows = [post_to_row(post) for post in
                       iter_window_posts(client, f"#{hashtag}", language, window, per_window, pause_s)]
        collected += len(window_rows)
        progress.set_postfix(posts=collected)
        if partial_file is None:
            rows.extend(window_rows)
            continue
        pd.DataFrame(window_rows, columns=COLUMNS).to_csv(
            partial_file, mode="a", header=not partial_file.exists(), index=False)
        done.add(window.as_params()["since"])
        _save_progress(progress_file, run_id, done)

    if partial_file is None:
        df = pd.DataFrame(rows, columns=COLUMNS)
    elif partial_file.exists():
        df = pd.read_csv(partial_file)
    else:
        df = pd.DataFrame(columns=COLUMNS)
    df = df.drop_duplicates(subset="uri").reset_index(drop=True)  # windows can overlap at the edges
    log.info("Collected %d unique posts", len(df))
    return df

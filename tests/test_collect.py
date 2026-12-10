from datetime import datetime, timezone

import pytest

from bluesky_sentiment import collect
from tests.fakes import FakeClient, make_post

NOW = datetime(2026, 12, 10, 15, 30, tzinfo=timezone.utc)


def test_windows_cover_full_days_before_today():
    windows = collect.build_windows(days=2, slots_per_day=4, now=NOW)
    assert len(windows) == 8
    assert windows[0].as_params()["since"] == "2026-12-08T00:00:00Z"
    assert windows[-1].as_params()["until"] == "2026-12-10T00:00:00Z"


def test_hashtags_from_facets_are_lowercase_and_unique():
    post = make_post(1, tags=("AI", "LLM", "ai"))
    assert collect.extract_hashtags(post.record) == ["ai", "llm"]


def test_hashtags_fall_back_to_text():
    post = make_post(1, text="New #GenAI tool, see #AI", tags=())
    assert collect.extract_hashtags(post.record) == ["genai", "ai"]


def test_window_follows_cursor_and_stops_at_limit():
    client = FakeClient([([make_post(1), make_post(2)], "c1"), ([make_post(3), make_post(4)], "c2")])
    window = collect.build_windows(1, 1, NOW)[0]
    posts = list(collect.iter_window_posts(client, "#AI", "en", window, limit=3, pause_s=0))
    assert [p.like_count for p in posts] == [1, 2, 3]
    assert "cursor" not in client.requests[0]
    assert client.requests[1]["cursor"] == "c1"
    assert client.requests[0]["q"] == "#AI" and client.requests[0]["lang"] == "en"


def test_collect_removes_duplicate_uris():
    same = make_post(7)
    client = FakeClient([([same], None), ([same, make_post(8)], None)])
    df = collect.collect_posts(client, "#AI", days=1, total=4, slots_per_day=2,
                               now=NOW, pause_s=0, partial_file=None)
    assert len(df) == 2
    assert list(df.columns) == collect.COLUMNS
    assert df.loc[0, "reply_count"] == 0  # None from the API becomes 0


def test_missing_credentials(monkeypatch):
    monkeypatch.delenv("BLUESKY_HANDLE", raising=False)
    monkeypatch.delenv("BLUESKY_APP_PASSWORD", raising=False)
    with pytest.raises(collect.CredentialsError):
        collect.load_credentials()


def test_handle_with_at_sign_is_accepted(monkeypatch):
    monkeypatch.setenv("BLUESKY_HANDLE", " @name.bsky.social ")
    monkeypatch.setenv("BLUESKY_APP_PASSWORD", "abcd-efgh-ijkl-mnop")
    assert collect.load_credentials()[0] == "name.bsky.social"


def test_interrupted_run_continues_where_it_stopped(tmp_path):
    partial, progress = tmp_path / "partial.csv", tmp_path / "progress.json"
    settings = dict(hashtag="AI", days=1, total=4, slots_per_day=2, now=NOW, pause_s=0,
                    partial_file=partial, progress_file=progress)

    class Interrupt(Exception):
        pass

    # First run: window 1 succeeds, then the run is interrupted in window 2.
    client = FakeClient([([make_post(1), make_post(2)], None)])
    original = client._search
    def search_then_fail(params):
        if len(client.requests) == 1:
            raise Interrupt
        return original(params)
    client.app.bsky.feed.search_posts = search_then_fail
    with pytest.raises(Interrupt):
        collect.collect_posts(client, **settings)
    assert partial.exists() and progress.exists()

    # Second run: only the missing window is requested.
    client = FakeClient([([make_post(3)], None)])
    df = collect.collect_posts(client, **settings)
    assert len(client.requests) == 1
    assert client.requests[0]["since"] == "2026-12-09T12:00:00Z"
    assert sorted(df["like_count"]) == [1, 2, 3]

    collect.clear_checkpoint(partial, progress)
    assert not partial.exists() and not progress.exists()


def test_other_settings_start_a_fresh_run(tmp_path):
    partial, progress = tmp_path / "partial.csv", tmp_path / "progress.json"
    base = dict(days=1, slots_per_day=1, now=NOW, pause_s=0,
                partial_file=partial, progress_file=progress)
    collect.collect_posts(FakeClient([([make_post(1)], None)]), hashtag="AI", total=1, **base)
    client = FakeClient([([make_post(9)], None)])
    df = collect.collect_posts(client, hashtag="LLM", total=1, **base)
    assert len(client.requests) == 1 and df["like_count"].tolist() == [9]


def test_rate_limit_waits_and_retries():
    from atproto.exceptions import RateLimitExceededError
    waits = []
    client = FakeClient([([make_post(1)], None)])
    original = client._search
    calls = {"n": 0}
    def limited(params):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RateLimitExceededError()
        return original(params)
    client.app.bsky.feed.search_posts = limited
    response = collect.search_page(client, {"q": "#AI"}, sleep=waits.append)
    assert len(response.posts) == 1 and waits == [60]

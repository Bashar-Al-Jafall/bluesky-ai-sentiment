import pandas as pd
import pytest

from bluesky_sentiment.preprocess import clean_text, count_words, prepare_posts


@pytest.mark.parametrize("raw, expected", [
    ("Read this https://example.com/a?b=1 now", "Read this http now"),
    ("Story: theverge.com/2026/12/ai-chips...", "Story: http"),
    ("Thanks @bob.bsky.social!", "Thanks @user!"),
    ("I rate it 8.5/10", "I rate it 8.5/10"),
    ("Mail me at a@b.de", "Mail me at a@b.de"),
    ("&quot;AI&quot;   is\n\nhere", '"AI" is here'),
    (None, ""),
    (float("nan"), ""),
])
def test_clean_text(raw, expected):
    assert clean_text(raw) == expected


@pytest.mark.parametrize("text, words", [
    ("Midnight dreams #AIart #AI http", 2),
    ("Every user hates this @user", 4),
    ("It's not great, honestly", 4),
    ("", 0),
])
def test_count_words_ignores_hashtags_and_placeholders(text, words):
    assert count_words(text) == words


def test_prepare_posts_filters_and_counts():
    df = pd.DataFrame({
        "text": [
            "AI tools are changing my daily work #AI",     # kept
            "AI tools are  changing my daily work #AI",    # duplicate after cleaning
            "Neon city #AIart #AI https://x.com/y",           # too short
            "Look at this new picture I made #AI",         # adult hashtag
            "Another picture that I made today #AI",       # adult label
            "Regulators discuss new AI rules today",       # kept
        ],
        "hashtags": ["ai", "ai", "aiart|ai", "ai|nsfw", "ai", ""],
        "labels": ["", "", "", "", "porn", None],
    })
    out = prepare_posts(df)
    assert out["clean_text"].tolist() == ["AI tools are changing my daily work #AI",
                                          "Regulators discuss new AI rules today"]
    assert out.attrs["removed"] == {"adult": 2, "too_short": 1, "duplicates": 1}


def test_prepare_posts_works_without_label_column():
    df = pd.DataFrame({"text": ["Same text with words", "Same text with words"],
                       "hashtags": ["", ""]})
    assert len(prepare_posts(df, drop_duplicate_texts=False)) == 2


def test_limit_per_account_applies_per_day_and_is_reproducible():
    from bluesky_sentiment.preprocess import limit_per_account
    day1, day2 = "2026-12-01T10:00:00Z", "2026-12-02T10:00:00.5Z"
    df = pd.DataFrame({
        "author_handle": ["bot"] * 6 + ["bot"] * 4 + ["alice", "bob", "bob"],
        "indexed_at": [day1] * 6 + [day2] * 4 + [day1, day1, day2],
        "clean_text": [f"post {i}" for i in range(13)],
    })
    first = limit_per_account(df, max_per_day=3, seed=1)
    second = limit_per_account(df, max_per_day=3, seed=1)
    assert first["author_handle"].value_counts().to_dict() == {"bot": 6, "bob": 2, "alice": 1}
    assert first["clean_text"].tolist() == second["clean_text"].tolist()
    assert first.attrs["removed_account_limit"] == 4


def test_limit_per_account_zero_means_no_limit():
    from bluesky_sentiment.preprocess import limit_per_account
    df = pd.DataFrame({"author_handle": ["bot"] * 4, "indexed_at": ["2026-12-01T00:00:00Z"] * 4,
                       "clean_text": list("abcd")})
    assert len(limit_per_account(df, max_per_day=0)) == 4

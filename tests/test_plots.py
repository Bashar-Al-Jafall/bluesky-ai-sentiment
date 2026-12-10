import pandas as pd

from bluesky_sentiment import analysis, plots, sentiment
from tests.fakes import fake_pipeline


def test_caption_handles_mixed_timestamp_formats():
    df = pd.DataFrame({"indexed_at": ["2026-12-03T08:00:00Z", "2026-12-09T12:36:59.123Z"]})
    assert plots.describe_sample(df, "AI") == \
        "English Bluesky posts with #AI, 03 Dec to 09 Dec 2026, n = 2"


def test_all_charts_are_written(tmp_path):
    posts = pd.DataFrame({
        "clean_text": ["This is great", "A terrible idea", "Meeting on Monday", "Great day"] * 3,
        "indexed_at": [f"2026-12-0{d}T10:00:00Z" for d in (3, 4, 5)] * 4,
        "author_handle": list("abcabcabcabc"),
        "hashtags": ["ai|llm", "ai|tech", "ai", "ai|llm"] * 3,
    })
    scored = sentiment.add_sentiment(posts, scorer=sentiment.RobertaScorer(pipe=fake_pipeline))
    paths = plots.create_all(scored, analysis.top_hashtags(scored, "AI"),
                             analysis.top_accounts(scored), "AI", out_dir=tmp_path)
    assert {p.name for p in paths} == {
        "score_distribution.png", "label_shares.png", "sentiment_over_time.png",
        "method_agreement.png", "top_hashtags.png", "top_accounts.png",
    }
    assert all(p.stat().st_size > 10_000 for p in paths)

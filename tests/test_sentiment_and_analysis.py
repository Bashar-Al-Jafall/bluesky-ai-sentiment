import pandas as pd
import pytest

from bluesky_sentiment import analysis, sentiment
from tests.fakes import fake_pipeline


@pytest.fixture
def scored():
    posts = pd.DataFrame({
        "clean_text": ["This is great", "A terrible idea", "The meeting is on Monday",
                       "Great, another outage. Terrible."],
        "author_handle": ["a", "a", "b", "c"],
        "hashtags": ["ai|llm", "ai", "ai|llm|tech", ""],
    })
    scorer = sentiment.RobertaScorer(pipe=fake_pipeline, batch_size=2)
    return sentiment.add_sentiment(posts, scorer=scorer)


@pytest.mark.parametrize("score, label", [(0.3, "positive"), (0.05, "neutral"),
                                          (-0.05, "neutral"), (-0.2, "negative")])
def test_label_from_score(score, label):
    assert sentiment.label_from_score(score) == label


def test_roberta_columns(scored):
    assert scored.loc[0, "roberta_label"] == "positive"
    assert scored.loc[0, "roberta_score"] == pytest.approx(0.75)
    assert scored.loc[1, "roberta_label"] == "negative"
    assert scored.loc[2, "roberta_label"] == "neutral"


def test_textblob_only():
    df = sentiment.add_sentiment(pd.DataFrame({"clean_text": ["good"]}), use_roberta=False)
    assert "roberta_score" not in df.columns
    assert df.loc[0, "textblob_label"] == "positive"


def test_cohens_kappa_perfect_and_chance():
    perfect = pd.DataFrame([[5, 0], [0, 5]])
    assert analysis.cohens_kappa(perfect) == pytest.approx(1.0)
    chance = pd.DataFrame([[25, 25], [25, 25]])
    assert analysis.cohens_kappa(chance) == pytest.approx(0.0)


def test_agreement_and_summary(scored):
    stats = analysis.method_agreement(scored)
    assert stats["posts"] == 4
    assert 0 <= stats["agreement"] <= 1
    summary = analysis.sentiment_summary(scored)
    assert set(summary) == {"textblob", "roberta"}
    assert sum(summary["roberta"][f"share_{l}"] for l in ("negative", "neutral", "positive")) == pytest.approx(1)


def test_top_hashtags_excludes_search_tag(scored):
    top = analysis.top_hashtags(scored, exclude="#AI")
    assert top.to_dict("records") == [{"hashtag": "llm", "posts": 2}, {"hashtag": "tech", "posts": 1}]


def test_top_accounts_are_labelled(scored):
    top = analysis.top_accounts(scored, n=2)
    assert top["label"].tolist() == ["Account 01", "Account 02"]
    assert top.loc[0, "handle"] == "a" and top.loc[0, "share"] == 0.5
    assert analysis.concentration(scored, n=1) == 0.5


def test_sorted_batching_keeps_original_order():
    scorer = sentiment.RobertaScorer(pipe=fake_pipeline, batch_size=2)
    texts = ["a much longer neutral sentence here", "great", "terrible thing", "ok"]
    labels = scorer.score(texts)["roberta_label"].tolist()
    assert labels == ["neutral", "positive", "negative", "neutral"]


def test_cache_scores_only_new_posts(tmp_path):
    calls = []
    def counting_pipe(batch, **kwargs):
        calls.extend(batch)
        return fake_pipeline(batch)
    scorer = sentiment.RobertaScorer(pipe=counting_pipe, batch_size=2)
    cache = tmp_path / "cache.csv"
    posts = pd.DataFrame({"uri": ["u1", "u2"], "clean_text": ["great", "terrible"]})

    first = sentiment.add_sentiment(posts, scorer=scorer, cache_file=cache)
    assert len(calls) == 2

    more = pd.DataFrame({"uri": ["u1", "u2", "u3"], "clean_text": ["great", "terrible", "fine day"]})
    second = sentiment.add_sentiment(more, scorer=scorer, cache_file=cache)
    assert len(calls) == 3  # only u3 was new
    assert second["roberta_label"].tolist() == ["positive", "negative", "neutral"]
    assert second.loc[:1, "roberta_score"].tolist() == first["roberta_score"].tolist()

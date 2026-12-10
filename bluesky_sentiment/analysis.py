"""Summary statistics, method comparison, hashtags and accounts."""

from __future__ import annotations

from collections import Counter
from typing import Any

import pandas as pd

from . import config


# ---------------------------------------------------------------------------
# Sentiment statistics
# ---------------------------------------------------------------------------
def methods_in(df: pd.DataFrame) -> list[str]:
    """Sentiment methods present in the table ("textblob", "roberta")."""
    return [m for m in ("textblob", "roberta") if f"{m}_score" in df.columns]


def sentiment_summary(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Mean, median, spread and label shares for each method."""
    summary = {}
    for method in methods_in(df):
        scores = df[f"{method}_score"]
        shares = (df[f"{method}_label"].value_counts(normalize=True)
                  .reindex(config.LABELS, fill_value=0.0))
        summary[method] = {
            "posts": int(scores.count()),
            "mean": round(float(scores.mean()), 4),
            "median": round(float(scores.median()), 4),
            "std": round(float(scores.std()), 4),
            **{f"share_{label}": round(float(shares[label]), 4) for label in config.LABELS},
        }
    return summary


# ---------------------------------------------------------------------------
# Method comparison
# ---------------------------------------------------------------------------
def confusion_table(df: pd.DataFrame) -> pd.DataFrame:
    """Rows: TextBlob label, columns: RoBERTa label, cells: number of posts."""
    return (pd.crosstab(df["textblob_label"], df["roberta_label"])
            .reindex(index=config.LABELS, columns=config.LABELS, fill_value=0))


def cohens_kappa(table: pd.DataFrame) -> float:
    """Agreement between two raters corrected for chance (1 = perfect, 0 = chance)."""
    total = table.to_numpy().sum()
    if total == 0:
        return float("nan")
    observed = table.to_numpy().trace() / total
    expected = float((table.sum(axis=1) * table.sum(axis=0)).sum()) / total ** 2
    if expected == 1:
        return 1.0
    return (observed - expected) / (1 - expected)


def method_agreement(df: pd.DataFrame) -> dict[str, Any]:
    """Share of identical labels, Cohen's kappa and score correlation."""
    table = confusion_table(df)
    total = int(table.to_numpy().sum())
    return {
        "posts": total,
        "agreement": round(float(table.to_numpy().trace() / total), 4) if total else None,
        "cohens_kappa": round(float(cohens_kappa(table)), 4) if total else None,
        "score_correlation": round(float(df["textblob_score"].corr(df["roberta_score"])), 4),
    }


def disagreement_examples(df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Posts where the two methods disagree most strongly (for the console)."""
    gap = (df["textblob_score"] - df["roberta_score"]).abs()
    columns = ["clean_text", "textblob_score", "roberta_score", "roberta_label"]
    return df.assign(gap=gap).nlargest(n, "gap")[columns]


# ---------------------------------------------------------------------------
# Hashtags and accounts
# ---------------------------------------------------------------------------
def top_hashtags(df: pd.DataFrame, exclude: str, n: int = config.TOP_N) -> pd.DataFrame:
    """Most frequent hashtags, without the hashtag that was searched for."""
    exclude = exclude.lower().lstrip("#")
    counts = Counter(
        tag
        for tags in df["hashtags"].fillna("")
        for tag in str(tags).split("|")
        if tag and tag != exclude
    )
    return pd.DataFrame(counts.most_common(n), columns=["hashtag", "posts"])


def top_accounts(df: pd.DataFrame, n: int = config.TOP_N) -> pd.DataFrame:
    """Most active accounts with a neutral label ("Account 01" ...).

    Handles stay in the local CSV only. Plots show the neutral label unless
    --show-handles is used, so no individual is named in the repository.
    """
    counts = df["author_handle"].value_counts().head(n)
    return pd.DataFrame({
        "label": [f"Account {i:02d}" for i in range(1, len(counts) + 1)],
        "handle": counts.index,
        "posts": counts.to_numpy(),
        "share": (counts / len(df)).round(4).to_numpy(),
    })


def concentration(df: pd.DataFrame, n: int = config.TOP_N) -> float:
    """Share of all posts written by the n most active accounts."""
    if df.empty:
        return 0.0
    return round(float(df["author_handle"].value_counts().head(n).sum() / len(df)), 4)

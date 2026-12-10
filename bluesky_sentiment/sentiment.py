"""Two sentiment methods for the same posts.

* TextBlob: a word list (lexicon) with fixed polarity values. Fast, but it
  knows nothing about context, negation in longer sentences or irony.
* RoBERTa: the transformer model "twitter-roberta-base-sentiment-latest"
  (Cardiff NLP), trained on about 124 million tweets and fine-tuned for
  sentiment on the TweetEval benchmark. It returns probabilities for
  negative, neutral and positive.

Both methods produce a score from -1 (negative) to +1 (positive) and a label,
so the results can be compared post by post.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import pandas as pd
from textblob import TextBlob
from tqdm import tqdm

from . import config

log = logging.getLogger(__name__)

# Older checkpoints name their classes LABEL_0..2 instead of words.
_LABEL_ALIASES = {"label_0": "negative", "label_1": "neutral", "label_2": "positive"}


# ---------------------------------------------------------------------------
# TextBlob
# ---------------------------------------------------------------------------
def label_from_score(score: float, band: float = config.NEUTRAL_BAND) -> str:
    """Map a polarity score to negative / neutral / positive."""
    if score > band:
        return "positive"
    if score < -band:
        return "negative"
    return "neutral"


def textblob_scores(texts: Iterable[str]) -> pd.DataFrame:
    """Polarity (-1..1) and label for each text."""
    scores = [TextBlob(text).sentiment.polarity if text else 0.0 for text in texts]
    return pd.DataFrame({
        "textblob_score": scores,
        "textblob_label": [label_from_score(s) for s in scores],
    })


# ---------------------------------------------------------------------------
# RoBERTa
# ---------------------------------------------------------------------------
class RobertaScorer:
    """Wraps the Hugging Face pipeline. The model (about 500 MB) is downloaded
    on first use and then cached by the transformers library. An NVIDIA GPU
    is used automatically if PyTorch was installed with CUDA support."""

    def __init__(
        self,
        model_name: str = config.ROBERTA_MODEL,
        batch_size: int = config.ROBERTA_BATCH_SIZE,
        max_tokens: int = config.ROBERTA_MAX_TOKENS,
        pipe: Callable[..., Any] | None = None,
    ) -> None:
        self.batch_size = batch_size
        self.max_tokens = max_tokens
        if pipe is None:
            # Imported here so that the rest of the project works without torch.
            import torch
            from huggingface_hub.utils import logging as hub_logging
            from transformers import logging as tf_logging
            from transformers import pipeline

            hub_logging.set_verbosity_error()  # hide download notices and load reports
            tf_logging.set_verbosity_error()
            device = 0 if torch.cuda.is_available() else -1
            log.info("Loading %s on %s (first run downloads about 500 MB)", model_name,
                     torch.cuda.get_device_name(0) if device == 0 else "CPU")
            pipe = pipeline("text-classification", model=model_name, top_k=None, device=device)
        self._pipe = pipe

    def predict_proba(self, texts: Sequence[str], progress: tqdm | None = None) -> pd.DataFrame:
        """Probabilities for negative, neutral and positive, in the order of `texts`.

        Texts are processed sorted by length, so each batch holds texts of
        similar length and little time is spent on padding.
        """
        texts = list(texts)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        rows: list[dict[str, float]] = [{} for _ in texts]
        for start in range(0, len(order), self.batch_size):
            batch_ids = order[start:start + self.batch_size]
            results = self._pipe([texts[i] for i in batch_ids], batch_size=self.batch_size,
                                 truncation=True, max_length=self.max_tokens)
            for i, result in zip(batch_ids, results):
                rows[i] = {_normalise_label(r["label"]): float(r["score"]) for r in result}
            if progress is not None:
                progress.update(len(batch_ids))
        return pd.DataFrame(rows, columns=list(config.LABELS)).fillna(0.0)

    def score(self, texts: Sequence[str]) -> pd.DataFrame:
        """Class probabilities, score (= P(positive) - P(negative)) and label."""
        texts = list(texts)
        with tqdm(total=len(texts), desc="RoBERTa", unit="post") as progress:
            return roberta_columns(self.predict_proba(texts, progress))


def roberta_columns(probs: pd.DataFrame) -> pd.DataFrame:
    """Turn class probabilities into the result columns."""
    probs = probs[list(config.LABELS)].reset_index(drop=True)
    return pd.DataFrame({
        "roberta_negative": probs["negative"],
        "roberta_neutral": probs["neutral"],
        "roberta_positive": probs["positive"],
        "roberta_score": probs["positive"] - probs["negative"],
        "roberta_label": probs.idxmax(axis=1),
    })


def _normalise_label(label: str) -> str:
    label = label.lower()
    return _LABEL_ALIASES.get(label, label)


# ---------------------------------------------------------------------------
# Cache: scoring 50,000 posts takes a while, so results are saved as they come
# ---------------------------------------------------------------------------
def _cache_keys(df: pd.DataFrame) -> pd.Series:
    """Post URI plus a hash of the cleaned text (changes if the cleaning changes)."""
    hashes = df["clean_text"].map(lambda t: hashlib.md5(t.encode("utf-8")).hexdigest()[:12])
    return df["uri"].astype(str) + "|" + hashes


def roberta_scores_cached(df: pd.DataFrame, cache_file: Path,
                          scorer: RobertaScorer | None = None,
                          save_every: int = config.ROBERTA_SAVE_EVERY) -> pd.DataFrame:
    """RoBERTa columns for all posts. Posts already in `cache_file` are not scored
    again; new results are appended every `save_every` posts, so an interrupted
    run continues where it stopped. The model is only loaded if needed."""
    keys = _cache_keys(df)
    cache = pd.read_csv(cache_file, index_col="key") if cache_file.exists() else \
        pd.DataFrame(columns=list(config.LABELS), index=pd.Index([], name="key"))
    cache = cache[~cache.index.duplicated(keep="last")]

    missing = ~keys.isin(cache.index)
    todo = df.loc[missing, "clean_text"]
    log.info("RoBERTa: %d posts from the cache, %d to score", len(df) - len(todo), len(todo))

    if len(todo):
        scorer = scorer or RobertaScorer()
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        todo_keys = keys[missing].tolist()
        with tqdm(total=len(todo), desc="RoBERTa", unit="post") as progress:
            for start in range(0, len(todo), save_every):
                chunk = todo.iloc[start:start + save_every]
                probs = scorer.predict_proba(chunk.tolist(), progress)
                probs.index = pd.Index(todo_keys[start:start + save_every], name="key")
                probs.to_csv(cache_file, mode="a", header=not cache_file.exists())
                cache = pd.concat([cache, probs])

    return roberta_columns(cache.loc[keys.tolist()].astype(float))


# ---------------------------------------------------------------------------
# Both methods
# ---------------------------------------------------------------------------
def add_sentiment(df: pd.DataFrame, scorer: RobertaScorer | None = None,
                  use_roberta: bool = True, cache_file: Path | None = None) -> pd.DataFrame:
    """Append TextBlob and (optionally) RoBERTa columns to the cleaned posts.

    With `cache_file` (and a "uri" column) RoBERTa results are cached on disk.
    """
    df = df.reset_index(drop=True)
    log.info("Scoring %d posts with TextBlob", len(df))
    parts = [df, textblob_scores(df["clean_text"])]

    if use_roberta:
        if cache_file is not None and "uri" in df.columns:
            parts.append(roberta_scores_cached(df, cache_file, scorer))
        else:
            parts.append((scorer or RobertaScorer()).score(df["clean_text"]))

    return pd.concat(parts, axis=1)

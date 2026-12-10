"""Text cleaning and filtering before sentiment scoring.

Links and mentions carry no sentiment, so they are replaced by the
placeholders "http" and "@user". This is also the preprocessing the
RoBERTa model was trained with (see its model card on Hugging Face).

Three kinds of posts are removed:
* adult content (Bluesky moderation labels or hashtags such as #nsfw),
* posts with fewer than MIN_WORDS real words, e.g. AI images posted with
  hashtags only; they contain no opinion that could be scored,
* identical texts, which are usually reposts by automated accounts.

limit_per_account() then keeps at most MAX_POSTS_PER_ACCOUNT_PER_DAY posts per
account and day, so that a single bot cannot dominate the results.
"""

from __future__ import annotations

import html
import logging
import re

import pandas as pd

from . import config

log = logging.getLogger(__name__)

# Full links and the shortened links Bluesky puts into the post text,
# e.g. "theverge.com/2026/12/ai-chip..." (the last domain part must be letters,
# so a rating like "8.5/10" is left alone).
URL_PATTERN = re.compile(
    r"(?:https?://\S+|www\.\S+|\b[\w-]+(?:\.[\w-]+)*\.[a-zA-Z]{2,}/\S*)"
)
MENTION_PATTERN = re.compile(r"(?<!\w)@[\w.-]+")
WHITESPACE_PATTERN = re.compile(r"\s+")
NON_WORDS_PATTERN = re.compile(r"#\w+|(?<!\w)@user\b|\bhttp\b")
WORD_PATTERN = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?")


def clean_text(text: object) -> str:
    """Unescape HTML entities, replace links and mentions, collapse whitespace.

    Posts with an image but no text arrive as an empty value (NaN) from the CSV.
    """
    if not isinstance(text, str) or not text:
        return ""
    text = html.unescape(text)
    text = URL_PATTERN.sub("http", text)
    text = MENTION_PATTERN.sub("@user", text)
    return WHITESPACE_PATTERN.sub(" ", text).strip()


def count_words(clean: str) -> int:
    """Words that are not hashtags, link or mention placeholders."""
    return len(WORD_PATTERN.findall(NON_WORDS_PATTERN.sub(" ", clean)))


def _split(value: object) -> set[str]:
    return {part for part in str(value).lower().split("|") if part} if pd.notna(value) else set()


def is_adult(row: pd.Series) -> bool:
    """True if Bluesky or the author labelled the post as adult content,
    or if it carries one of the adult hashtags from config."""
    return bool(_split(row.get("labels")) & config.ADULT_LABELS
                or _split(row.get("hashtags")) & config.ADULT_HASHTAGS)


def prepare_posts(df: pd.DataFrame, drop_duplicate_texts: bool = True,
                  min_words: int = config.MIN_WORDS) -> pd.DataFrame:
    """Add the column clean_text and remove posts that should not be scored.

    The number of removed posts per reason is stored in df.attrs.
    """
    df = df.copy()
    df["clean_text"] = df["text"].map(clean_text)
    removed = {}

    before = len(df)
    df = df[~df.apply(is_adult, axis=1)] if len(df) else df
    removed["adult"] = before - len(df)

    before = len(df)
    df = df[df["clean_text"].map(count_words) >= min_words]
    removed["too_short"] = before - len(df)

    before = len(df)
    if drop_duplicate_texts:
        df = df.drop_duplicates(subset="clean_text", keep="first")
    removed["duplicates"] = before - len(df)

    log.info("Removed %d adult, %d too short and %d duplicate posts, %d posts left",
             removed["adult"], removed["too_short"], removed["duplicates"], len(df))
    df = df.reset_index(drop=True)
    df.attrs["removed"] = removed
    return df


def limit_per_account(df: pd.DataFrame, max_per_day: int = config.MAX_POSTS_PER_ACCOUNT_PER_DAY,
                      seed: int = config.RANDOM_SEED) -> pd.DataFrame:
    """Keep at most `max_per_day` randomly chosen posts per account and day
    (0 = keep all).

    A limit per day (instead of one for the whole period) keeps regular users
    who post about AI every few days, but stops bots that post dozens of times
    a day. A random choice with a fixed seed avoids preferring early or late
    posts. The number of removed posts is stored in df.attrs.
    """
    if max_per_day <= 0 or df.empty:
        out = df.copy()
        out.attrs["removed_account_limit"] = 0
        return out

    day = pd.to_datetime(df["indexed_at"], utc=True, errors="coerce", format="ISO8601").dt.date
    shuffled = df.assign(_day=day).sample(frac=1, random_state=seed)
    kept = (shuffled.groupby(["author_handle", "_day"], sort=False, dropna=False)
            .head(max_per_day).sort_index().drop(columns="_day"))
    removed = len(df) - len(kept)
    log.info("Kept at most %d posts per account and day: removed %d, %d posts left",
             max_per_day, removed, len(kept))
    kept = kept.reset_index(drop=True)
    kept.attrs["removed_account_limit"] = removed
    return kept

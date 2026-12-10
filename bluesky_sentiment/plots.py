"""Charts for the README and the plots/ folder.

Colour roles: RoBERTa = blue, TextBlob = orange (a colour-blind-safe pair).
TextBlob is also drawn dashed, so the methods differ in more than colour.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to files, no window needed

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import analysis, config  # noqa: E402

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"

METHOD_STYLE = {
    "roberta": {"name": "RoBERTa", "color": "#257de0", "linestyle": "-"},
    "textblob": {"name": "TextBlob", "color": "#f47230", "linestyle": "--"},
}
SINGLE_SERIES = "#257de0"
HEATMAP = ["#f4f8fd", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#0f4a96"]

plt.rcParams.update({
    "figure.dpi": 100,
    "savefig.dpi": 160,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_SECONDARY,
    "axes.titlecolor": INK,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": INK_SECONDARY,
    "ytick.color": INK_SECONDARY,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "lines.linewidth": 2,
    "font.family": "sans-serif",
})


def _subtitle(ax: plt.Axes, text: str) -> None:
    ax.text(0, 1.02, text, transform=ax.transAxes, fontsize=9, color=INK_SECONDARY, va="bottom")


def _save(fig: plt.Figure, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved %s", path)
    return path


def describe_sample(df: pd.DataFrame, hashtag: str, n: int | None = None) -> str:
    """One-line caveat shown under each title, e.g. 'English #AI posts ...'."""
    dates = pd.to_datetime(df["indexed_at"], utc=True, errors="coerce", format="ISO8601").dropna()
    span = f"{dates.min():%d %b} to {dates.max():%d %b %Y}" if not dates.empty else "unknown period"
    return f"English Bluesky posts with #{hashtag}, {span}, n = {len(df) if n is None else n:,}"


# ---------------------------------------------------------------------------
# 1. Score distribution
# ---------------------------------------------------------------------------
def plot_score_distribution(df: pd.DataFrame, caption: str, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = np.linspace(-1, 1, 41)
    for method in reversed(analysis.methods_in(df)):
        style = METHOD_STYLE[method]
        ax.hist(df[f"{method}_score"], bins=bins, histtype="step", linewidth=2,
                color=style["color"], linestyle=style["linestyle"], label=style["name"])
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.set_xlim(-1, 1)
    ax.set_xlabel("Sentiment score (-1 = negative, +1 = positive)")
    ax.set_ylabel("Posts")
    ax.set_title("Distribution of sentiment scores", pad=22)
    _subtitle(ax, caption)
    ax.legend(loc="upper left")
    return _save(fig, out_dir, "score_distribution.png")


# ---------------------------------------------------------------------------
# 2. Label shares per method
# ---------------------------------------------------------------------------
def plot_label_shares(df: pd.DataFrame, caption: str, out_dir: Path) -> Path:
    methods = analysis.methods_in(df)[::-1]  # RoBERTa first
    x = np.arange(len(config.LABELS))
    width = 0.8 / len(methods)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, method in enumerate(methods):
        style = METHOD_STYLE[method]
        shares = (df[f"{method}_label"].value_counts(normalize=True)
                  .reindex(config.LABELS, fill_value=0) * 100)
        offset = (i - (len(methods) - 1) / 2) * width
        bars = ax.bar(x + offset, shares, width=width * 0.92, color=style["color"],
                      label=style["name"], edgecolor=SURFACE, linewidth=1)
        ax.bar_label(bars, labels=[f"{v:.0f}%" for v in shares], padding=3,
                     fontsize=9, color=INK)

    ax.set_xticks(x, [label.capitalize() for label in config.LABELS])
    ax.set_ylabel("Share of posts (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    ax.set_title("Sentiment labels by method", pad=22)
    _subtitle(ax, caption)
    ax.legend(loc="upper right")
    return _save(fig, out_dir, "label_shares.png")


# ---------------------------------------------------------------------------
# 3. Sentiment over time
# ---------------------------------------------------------------------------
def plot_sentiment_over_time(df: pd.DataFrame, caption: str, out_dir: Path) -> Path:
    """Mean score per day, or per week for longer periods (more posts per point)."""
    times = pd.to_datetime(df["indexed_at"], utc=True, errors="coerce", format="ISO8601")
    span_days = (times.max() - times.min()).days if times.notna().any() else 0
    weekly = span_days >= config.WEEKLY_TREND_FROM_DAYS
    period = times.dt.tz_localize(None).dt.to_period("W-SUN").dt.start_time if weekly \
        else times.dt.floor("D")
    data = df.assign(day=period).dropna(subset=["day"])
    unit = "week" if weekly else "day"

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for method in analysis.methods_in(df)[::-1]:
        style = METHOD_STYLE[method]
        daily = data.groupby("day")[f"{method}_score"].agg(["mean", "sem"])
        # 95% confidence interval of the daily mean: how far it could move by chance
        low = daily["mean"] - 1.96 * daily["sem"].fillna(0)
        high = daily["mean"] + 1.96 * daily["sem"].fillna(0)
        ax.fill_between(daily.index, low, high, color=style["color"], alpha=0.12, linewidth=0)
        ax.plot(daily.index, daily["mean"], color=style["color"], linestyle=style["linestyle"],
                marker="o", markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5,
                label=style["name"])
        if not daily.empty:  # direct label at the line end
            ax.annotate(style["name"], (daily.index[-1], daily["mean"].iloc[-1]), xytext=(8, 0),
                        textcoords="offset points", va="center", fontsize=9, color=INK)

    ax.axhline(0, color=AXIS, linewidth=1)
    ax.set_ylabel("Mean sentiment score")
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b" if weekly else "%a %d %b"))
    ax.margins(x=0.08)
    ax.set_title(f"Mean sentiment per {unit}", pad=36)
    detail = "each point is a week starting on Monday" if weekly else "each point is a day"
    _subtitle(ax, f"{caption}\nShaded bands: 95% confidence interval; {detail}")
    return _save(fig, out_dir, "sentiment_over_time.png")


# ---------------------------------------------------------------------------
# 4. Agreement between methods
# ---------------------------------------------------------------------------
def plot_method_agreement(df: pd.DataFrame, caption: str, out_dir: Path) -> Path:
    table = analysis.confusion_table(df)
    stats = analysis.method_agreement(df)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blues", HEATMAP)

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    values = table.to_numpy()
    ax.imshow(values, cmap=cmap, vmin=0, vmax=max(values.max(), 1))
    ax.grid(False)
    ax.set_xticks(np.arange(-0.5, 3), minor=True)  # white gaps between cells
    ax.set_yticks(np.arange(-0.5, 3), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=3)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    names = [label.capitalize() for label in config.LABELS]
    ax.set_xticks(range(3), names)
    ax.set_yticks(range(3), names)
    ax.set_xlabel("RoBERTa label")
    ax.set_ylabel("TextBlob label")
    ax.tick_params(length=0)

    threshold = values.max() * 0.55
    total = values.sum()
    for (row, col), count in np.ndenumerate(values):
        share = count / total * 100 if total else 0
        ax.text(col, row, f"{count:,}\n{share:.0f}%", ha="center", va="center", fontsize=10,
                color=SURFACE if count > threshold else INK)

    ax.set_title("TextBlob vs. RoBERTa labels", pad=36)
    ax.text(0, 1.03, f"{caption}\nSame label: {stats['agreement']:.0%} of posts, "
            f"Cohen's kappa = {stats['cohens_kappa']:.2f}",
            transform=ax.transAxes, fontsize=9, color=INK_SECONDARY, va="bottom")
    return _save(fig, out_dir, "method_agreement.png")


# ---------------------------------------------------------------------------
# 5./6. Ranked bars
# ---------------------------------------------------------------------------
def _ranked_bars(labels: list[str], values: list[float], title: str, caption: str,
                 value_fmt: str, out_dir: Path, name: str) -> Path:
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(labels) + 1.6))
    y = np.arange(len(labels))[::-1]
    bars = ax.barh(y, values, height=0.7, color=SINGLE_SERIES, edgecolor=SURFACE, linewidth=1)
    ax.bar_label(bars, labels=[value_fmt.format(v) for v in values], padding=4,
                 fontsize=9, color=INK)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0, labelcolor=INK, labelsize=10)
    ax.set_xticks([])
    ax.grid(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_xlim(0, max(values) * 1.15 if values else 1)
    ax.set_title(title, pad=22 + 13 * caption.count("\n"))
    _subtitle(ax, caption)
    return _save(fig, out_dir, name)


def plot_top_hashtags(top: pd.DataFrame, caption: str, out_dir: Path, hashtag: str) -> Path | None:
    if top.empty:
        log.warning("No hashtags to plot")
        return None
    return _ranked_bars([f"#{t}" for t in top["hashtag"]], top["posts"].tolist(),
                        f"Most frequent hashtags next to #{hashtag}", caption,
                        "{:,.0f}", out_dir, "top_hashtags.png")


def plot_top_accounts(top: pd.DataFrame, caption: str, out_dir: Path,
                      show_handles: bool = False, account_limit: int | None = None) -> Path | None:
    if top.empty:
        log.warning("No accounts to plot")
        return None
    labels = top["handle" if show_handles else "label"].tolist()
    note = f"Together {top['share'].sum():.0%} of all posts"
    if account_limit:
        note += f"; measured before the limit of {account_limit} posts per account and day"
    caption = f"{caption}\n{note}"
    return _ranked_bars(labels, (top["share"] * 100).tolist(),
                        f"Share of posts by the {len(top)} most active accounts",
                        caption, "{:.1f}%", out_dir, "top_accounts.png")


# ---------------------------------------------------------------------------
# All charts
# ---------------------------------------------------------------------------
def create_all(df: pd.DataFrame, top_tags: pd.DataFrame, top_users: pd.DataFrame, hashtag: str,
               out_dir: Path = config.PLOTS_DIR, show_handles: bool = False,
               accounts_sample: int | None = None, account_limit: int | None = None) -> list[Path]:
    """Create all charts. The account chart describes the sample before the
    per-account limit (accounts_sample posts), all others the analysed posts."""
    caption = describe_sample(df, hashtag)
    paths = [
        plot_score_distribution(df, caption, out_dir),
        plot_label_shares(df, caption, out_dir),
        plot_sentiment_over_time(df, caption, out_dir),
    ]
    if "roberta_score" in df.columns:
        paths.append(plot_method_agreement(df, caption, out_dir))
    paths.append(plot_top_hashtags(top_tags, caption, out_dir, hashtag))
    paths.append(plot_top_accounts(top_users, describe_sample(df, hashtag, accounts_sample),
                                   out_dir, show_handles, account_limit))
    return [p for p in paths if p is not None]

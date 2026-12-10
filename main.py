"""Bluesky #AI sentiment analysis - command line entry point.

Usage:
    python main.py collect      # fetch posts from Bluesky -> data/posts_raw.csv
    python main.py analyze      # clean + score + statistics -> data/*.csv, data/summary.json
    python main.py plot         # charts -> plots/*.png
    python main.py all          # all three steps (also used when no step is given)

Run "python main.py <step> --help" for the options of each step.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import date, timedelta

import pandas as pd
from dotenv import load_dotenv
from tabulate import tabulate

from bluesky_sentiment import analysis, collect, config, plots, preprocess, sentiment

log = logging.getLogger("bluesky_sentiment")


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------
def collect_settings(args: argparse.Namespace) -> dict:
    return {"hashtag": args.hashtag.lstrip("#"), "days": args.days, "total": args.total,
            "lang": args.lang}


def run_collect(args: argparse.Namespace) -> None:
    client = collect.connect()
    df = collect.collect_posts(client, args.hashtag, args.days, args.total, args.lang)
    if df.empty:
        sys.exit("No posts found. Try another hashtag or a longer period.")
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.RAW_POSTS_FILE, index=False)
    config.COLLECT_INFO_FILE.write_text(json.dumps({
        "settings": collect_settings(args), "collected_on": date.today().isoformat(),
        "posts": len(df)}, indent=2), encoding="utf-8")
    collect.clear_checkpoint()
    log.info("Saved %d posts to %s", len(df), config.RAW_POSTS_FILE)


def collected_today(args: argparse.Namespace) -> bool:
    """True if data/posts_raw.csv was collected today with the same settings.

    Then "all" skips the collection, e.g. when an interrupted RoBERTa run is
    started again. Files without info (older versions) count if written today.
    """
    if not config.RAW_POSTS_FILE.exists():
        return False
    try:
        info = json.loads(config.COLLECT_INFO_FILE.read_text(encoding="utf-8"))
        return (info.get("collected_on") == date.today().isoformat()
                and info.get("settings") == collect_settings(args))
    except (FileNotFoundError, json.JSONDecodeError):
        modified = date.fromtimestamp(config.RAW_POSTS_FILE.stat().st_mtime)
        return modified == date.today()


def run_analyze(args: argparse.Namespace) -> None:
    if not config.RAW_POSTS_FILE.exists():
        sys.exit(f"{config.RAW_POSTS_FILE} not found. Run 'python main.py collect' first.")

    raw = pd.read_csv(config.RAW_POSTS_FILE)
    posts = preprocess.prepare_posts(raw, drop_duplicate_texts=not args.keep_duplicates)
    removed = dict(posts.attrs.get("removed", {}))

    # Account activity is measured before the limit, to show why the limit is needed.
    top_users = analysis.top_accounts(posts)
    account_share = analysis.concentration(posts)
    posts_before_limit = len(posts)

    posts = preprocess.limit_per_account(posts, args.max_per_day)
    removed["account_limit"] = posts.attrs["removed_account_limit"]
    scored = sentiment.add_sentiment(posts, use_roberta=not args.no_roberta,
                                     cache_file=config.ROBERTA_CACHE_FILE)
    top_tags = analysis.top_hashtags(scored, exclude=args.hashtag)

    summary = {
        "hashtag": args.hashtag,
        "posts_collected": len(raw),
        "removed": removed,
        "max_posts_per_account_per_day": args.max_per_day,
        "posts_before_account_limit": posts_before_limit,
        "top_10_account_share_before_limit": account_share,
        "posts_analysed": len(scored),
        "sentiment": analysis.sentiment_summary(scored),
    }
    if "roberta_score" in scored.columns:
        summary["method_agreement"] = analysis.method_agreement(scored)

    scored.to_csv(config.SCORED_POSTS_FILE, index=False)
    top_tags.to_csv(config.TOP_HASHTAGS_FILE, index=False)
    top_users.to_csv(config.TOP_ACCOUNTS_FILE, index=False)
    config.SUMMARY_FILE.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print_report(summary, scored, top_tags)


def run_plot(args: argparse.Namespace) -> None:
    if not config.SCORED_POSTS_FILE.exists():
        sys.exit(f"{config.SCORED_POSTS_FILE} not found. Run 'python main.py analyze' first.")
    scored = pd.read_csv(config.SCORED_POSTS_FILE)
    top_tags = pd.read_csv(config.TOP_HASHTAGS_FILE)
    top_users = pd.read_csv(config.TOP_ACCOUNTS_FILE)
    summary = json.loads(config.SUMMARY_FILE.read_text(encoding="utf-8"))
    paths = plots.create_all(scored, top_tags, top_users, args.hashtag,
                             show_handles=args.show_handles,
                             accounts_sample=summary.get("posts_before_account_limit"),
                             account_limit=summary.get("max_posts_per_account_per_day"))
    log.info("Created %d charts in %s", len(paths), config.PLOTS_DIR)


def run_all(args: argparse.Namespace) -> None:
    if not args.fresh and collected_today(args):
        log.info("Using the posts collected today in %s (add --fresh to collect again)",
                 config.RAW_POSTS_FILE.name)
    else:
        run_collect(args)
    run_analyze(args)
    run_plot(args)


# ---------------------------------------------------------------------------
# Console report
# ---------------------------------------------------------------------------
def print_report(summary: dict, scored: pd.DataFrame, top_tags: pd.DataFrame) -> None:
    removed = summary["removed"]
    print(f"\nPosts collected: {summary['posts_collected']:,}  |  removed: "
          f"{removed.get('adult', 0):,} adult, {removed.get('too_short', 0):,} too short, "
          f"{removed.get('duplicates', 0):,} duplicates, {removed.get('account_limit', 0):,} over "
          f"the account limit  |  analysed: {summary['posts_analysed']:,}")

    rows = []
    for method, stats in summary["sentiment"].items():
        rows.append([method, stats["mean"], stats["median"], stats["std"],
                     f"{stats['share_negative']:.0%}", f"{stats['share_neutral']:.0%}",
                     f"{stats['share_positive']:.0%}"])
    print("\n" + tabulate(rows, headers=["Method", "Mean", "Median", "Std", "Negative",
                                         "Neutral", "Positive"], tablefmt="github"))

    if "method_agreement" in summary:
        agreement = summary["method_agreement"]
        print(f"\nSame label: {agreement['agreement']:.0%}  |  Cohen's kappa: "
              f"{agreement['cohens_kappa']:.2f}  |  score correlation: "
              f"{agreement['score_correlation']:.2f}")
        print("\nLargest disagreements:")
        examples = analysis.disagreement_examples(scored)
        examples["clean_text"] = examples["clean_text"].str.slice(0, 70)
        print(tabulate(examples, headers="keys", tablefmt="github", showindex=False,
                       floatfmt=".2f"))

    print(f"\nTop hashtags besides #{summary['hashtag']}:")
    print(tabulate(top_tags, headers="keys", tablefmt="github", showindex=False))
    print(f"\nBefore the account limit, the 10 most active accounts wrote "
          f"{summary['top_10_account_share_before_limit']:.0%} of all posts.\n")


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--hashtag", default=config.DEFAULT_HASHTAG,
                        help="hashtag without # (default: %(default)s)")
    common.add_argument("-v", "--verbose", action="store_true", help="show debug messages")

    collect_opts = argparse.ArgumentParser(add_help=False)
    collect_opts.add_argument("--days", type=int, default=config.DEFAULT_DAYS,
                              help="full days before today (default: %(default)s)")
    collect_opts.add_argument("--total", type=int, default=config.DEFAULT_TOTAL_POSTS,
                              help="posts to collect, spread over all days (default: %(default)s)")
    collect_opts.add_argument("--lang", default=config.DEFAULT_LANGUAGE,
                              help="post language (default: %(default)s)")

    analyze_opts = argparse.ArgumentParser(add_help=False)
    analyze_opts.add_argument("--no-roberta", action="store_true",
                              help="TextBlob only (fast, no model download)")
    analyze_opts.add_argument("--keep-duplicates", action="store_true",
                              help="keep posts with identical text")
    analyze_opts.add_argument("--max-per-day", type=int, default=config.MAX_POSTS_PER_ACCOUNT_PER_DAY,
                              help="posts kept per account and day, 0 = no limit (default: %(default)s)")

    plot_opts = argparse.ArgumentParser(add_help=False)
    plot_opts.add_argument("--show-handles", action="store_true",
                           help="show real account handles instead of 'Account 01' ...")

    parser = argparse.ArgumentParser(description="Sentiment analysis of Bluesky posts for a hashtag.")
    steps = parser.add_subparsers(dest="step", required=True)
    steps.add_parser("collect", parents=[common, collect_opts], help="fetch posts").set_defaults(func=run_collect)
    steps.add_parser("analyze", parents=[common, analyze_opts], help="clean and score posts").set_defaults(func=run_analyze)
    steps.add_parser("plot", parents=[common, plot_opts], help="create charts").set_defaults(func=run_plot)
    all_steps = steps.add_parser("all", parents=[common, collect_opts, analyze_opts, plot_opts],
                                 help="run all steps (reuses posts collected today)")
    all_steps.add_argument("--fresh", action="store_true",
                           help="collect again even if posts were collected today")
    all_steps.set_defaults(func=run_all)
    return parser


def main() -> None:
    # Without a step (e.g. started from the editor's run button) everything runs.
    args = build_parser().parse_args(sys.argv[1:] or ["all"])
    # Only this project's messages are shown; libraries only report warnings.
    if not log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-7s %(message)s", "%H:%M:%S"))
        log.addHandler(handler)
    log.setLevel(logging.DEBUG if args.verbose else logging.INFO)
    log.propagate = False

    load_dotenv()
    start = time.time()
    try:
        args.func(args)
    except collect.CredentialsError as err:
        sys.exit(str(err))
    except KeyboardInterrupt:
        sys.exit("\nStopped. Start the same command again to continue where it stopped.")
    log.info("Finished in %s", timedelta(seconds=int(time.time() - start)))


if __name__ == "__main__":
    main()

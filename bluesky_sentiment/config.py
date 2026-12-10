"""Central settings for the project.

Credentials are read from the .env file (see .env.example). Everything else
can be changed here or overridden on the command line (see main.py).
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PLOTS_DIR = PROJECT_ROOT / "plots"

RAW_POSTS_FILE = DATA_DIR / "posts_raw.csv"
COLLECT_INFO_FILE = DATA_DIR / "collect_info.json"  # settings and date of the collection
SCORED_POSTS_FILE = DATA_DIR / "posts_scored.csv"
TOP_HASHTAGS_FILE = DATA_DIR / "top_hashtags.csv"
TOP_ACCOUNTS_FILE = DATA_DIR / "top_accounts.csv"
SUMMARY_FILE = DATA_DIR / "summary.json"

# Intermediate files that make long runs resumable after an interruption
PARTIAL_POSTS_FILE = DATA_DIR / "posts_partial.csv"
COLLECT_PROGRESS_FILE = DATA_DIR / "collect_progress.json"
ROBERTA_CACHE_FILE = DATA_DIR / "roberta_cache.csv"

# ---------------------------------------------------------------------------
# Data collection
# ---------------------------------------------------------------------------
DEFAULT_HASHTAG = "AI"
DEFAULT_LANGUAGE = "en"
DEFAULT_DAYS = 90             # number of full days (UTC) before today
DEFAULT_TOTAL_POSTS = 100_000 # spread evenly over all time windows
SLOTS_PER_DAY = 4             # each day is split into 4 windows of 6 hours
PAGE_SIZE = 100               # maximum allowed by app.bsky.feed.searchPosts
REQUEST_PAUSE_S = 0.5         # pause between API requests (Bluesky allows 3,000 per 5 min)
MAX_RETRIES = 6               # waits 2, 4, 8, 16, 32 s before giving up
MAX_WAIT_S = 60

# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------
MIN_WORDS = 3                 # posts with fewer words (besides hashtags/links) are dropped
ADULT_LABELS = {"porn", "sexual", "nudity", "graphic-media", "gore"}
ADULT_HASHTAGS = {"nsfw", "nude", "nudity", "porn", "hentai", "lewd", "onlyfans", "sexy"}
MAX_POSTS_PER_ACCOUNT_PER_DAY = 3  # limits the weight of bots (0 = no limit)
RANDOM_SEED = 42              # which posts of an account are kept is random but reproducible

# ---------------------------------------------------------------------------
# Sentiment
# ---------------------------------------------------------------------------
NEUTRAL_BAND = 0.05           # TextBlob: |polarity| <= 0.05 counts as neutral
ROBERTA_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
ROBERTA_BATCH_SIZE = 32
ROBERTA_MAX_TOKENS = 128      # Bluesky posts have at most 300 characters
ROBERTA_SAVE_EVERY = 2_000    # write scores to the cache after this many posts
LABELS = ("negative", "neutral", "positive")

# ---------------------------------------------------------------------------
# Analysis and plots
# ---------------------------------------------------------------------------
TOP_N = 10
WEEKLY_TREND_FROM_DAYS = 22   # longer periods are shown per week instead of per day

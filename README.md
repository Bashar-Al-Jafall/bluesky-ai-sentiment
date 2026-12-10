# Bluesky #AI Sentiment Analysis

How do people on Bluesky talk about AI, and how much does the answer depend on
the sentiment method? This project collects English posts with the hashtag
**#AI** from the Bluesky API, scores every post with a **lexicon method
(TextBlob)** and a **transformer model (RoBERTa)**, and compares both.

## What it does

1. **Collect**: fetches up to 100,000 public posts through the official AT
   Protocol API, spread evenly over the last 90 days (4 time windows per day).
2. **Clean**: replaces links and mentions with placeholders, removes adult
   content, hashtag-only posts and duplicate texts, and keeps at most 3 posts
   per account and day.
3. **Score**: TextBlob polarity and RoBERTa class probabilities for each post.
4. **Compare and visualise**: label shares, weekly trend, agreement between the
   methods (Cohen's kappa), top hashtags and the share of the most active accounts.

## Results

Run on 10 December 2026: 97,544 English posts with #AI from 11 September to
9 December 2026 were collected, 47,429 remained after cleaning.

1. **About half of the posts were filtered out.** 7% were adult content, 8%
   had no real text (mostly AI images with hashtags), 16% were duplicate texts
   and 19% exceeded the limit of 3 posts per account and day. Before this
   limit, the 10 most active accounts wrote 23% of all posts.
2. **#AI posts are mostly neutral.** RoBERTa rates 60% as neutral, 20% as
   negative and 21% as positive. The most frequent co-hashtags (#tech,
   #artificialintelligence, #llm, #news, #cybersecurity) suggest that the
   hashtag is used mainly for news and product updates. Bluesky is often
   described as sceptical of AI; a possible explanation is that critics rarely
   tag their posts with #AI.
3. **The method changes the answer.** TextBlob rates 43% of the posts as
   positive, RoBERTa 21%. Both methods give the same label for only 49% of the
   posts (Cohen's kappa 0.20, slight agreement; score correlation 0.32). The
   largest gaps show why: a post asking why anyone should support AI scores
   +1.0 with TextBlob and -0.88 with RoBERTa, and the slang phrase "absolutely
   insane" scores -1.0 with TextBlob and +0.89 with RoBERTa. The word list
   reacts to single words, the transformer reads the context. When the two
   methods contradict each other, TextBlob is the more positive one in
   3,169 of 3,867 cases.
4. **Only RoBERTa sees a change over time.** With RoBERTa, the weekly mean
   rises from slightly negative in mid-September to its highest value in
   mid-October and then settles lower in November and December; the 95%
   confidence intervals of September and October do not overlap. TextBlob
   stays almost flat at about 0.07 to 0.09 and would have missed this shift.
   What caused it is not part of this analysis.

A pilot run over one week (550 posts) gave almost the same agreement
(kappa 0.17), so the gap between the methods is not a matter of sample size.

| | |
|---|---|
| ![Label shares](plots/label_shares.png) | ![Agreement](plots/method_agreement.png) |
| ![Score distribution](plots/score_distribution.png) | ![Sentiment over time](plots/sentiment_over_time.png) |
| ![Top hashtags](plots/top_hashtags.png) | ![Top accounts](plots/top_accounts.png) |

## Method

**Sampling.** A plain "latest" search returns only the last few hours. The
period is therefore split into windows of 6 hours (360 windows for 90 days),
and each window gets the same number of posts. This avoids a bias towards one
day or one time of day, and each window needs only a few API requests.

**Cleaning.** Links (including the shortened links Bluesky writes into the
text) become `http`, mentions become `@user`. This is the preprocessing the
RoBERTa model was trained with. Three kinds of posts are removed before scoring:

- adult content, recognised by Bluesky's moderation labels or hashtags such as `#nsfw`,
- posts with fewer than 3 words besides hashtags and links (mostly AI images
  posted with hashtags only, which contain no opinion),
- identical texts, which are usually reposts by bots.

After cleaning, each account keeps at most 3 randomly chosen posts per day
(fixed seed). Bots often post dozens of times a day and would otherwise shift
the results (see the account chart, measured before this limit). A limit per
day, rather than one for the whole period, keeps regular users who post about
AI every few days.

**Sentiment.** Both methods return a score from -1 (negative) to +1 (positive).

| | TextBlob | RoBERTa |
|---|---|---|
| Type | Lexicon (word list with polarity values) | Transformer, [`cardiffnlp/twitter-roberta-base-sentiment-latest`](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) |
| Score | Polarity | P(positive) - P(negative) |
| Label | Neutral if \|score\| <= 0.05 | Class with the highest probability |

**Comparison.** Share of posts with the same label, Cohen's kappa (agreement
corrected for chance) and the correlation of the two scores. The console also
lists the posts where the methods disagree most.

## Limitations

- Bluesky search filters on its own timestamp ("sortAt"), which can differ
  slightly from the time a post was written.
- English posts only, so the results describe the English-speaking part of Bluesky.
- Bluesky users are not representative of the general population.
- Automated news accounts post a large share of #AI content (see the top accounts chart).
- RoBERTa was trained on tweets from 2018 to 2021, not on Bluesky posts.
- Neither method reliably detects irony or sarcasm.

## Setup

Requires Python 3.10 or newer and a free Bluesky account.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Create an **app password** in Bluesky (Settings > Privacy and security > App
passwords), copy `.env.example` to `.env` and fill in your handle and the app
password. The `.env` file is excluded from Git.

On the first run with RoBERTa, the model (about 500 MB) is downloaded and cached.
With an NVIDIA GPU, install the CUDA build of PyTorch (see pytorch.org); it is
used automatically.

### Runtime and interruptions

| Step | 100,000 posts, 90 days |
|---|---|
| Collect | about 20 to 30 minutes (Bluesky allows 3,000 requests per 5 minutes) |
| RoBERTa on a laptop CPU | about one hour; on a GPU a few minutes |

Both steps can be stopped with `Ctrl+C` and continued later by starting the
same command again: collected time windows are kept in
`data/posts_partial.csv`, RoBERTa results in `data/roberta_cache.csv`.
Collection restarts from scratch if the settings change or a new day has begun.
`python main.py` reuses posts that were already collected today with the same
settings; add `--fresh` to collect again.

## Usage

```bash
python main.py                      # collect, analyse and plot in one go (same as: all)
python main.py collect --days 7 --total 1000   # small test run
python main.py analyze              # add --no-roberta for a quick TextBlob-only run
python main.py plot
```

| Option | Step | Default | Meaning |
|---|---|---|---|
| `--hashtag` | all | `AI` | Hashtag to analyse (without `#`) |
| `--days` | collect | `90` | Full days before today |
| `--total` | collect | `100000` | Posts to collect, spread over all days |
| `--lang` | collect | `en` | Post language |
| `--no-roberta` | analyze | off | Skip the transformer model |
| `--keep-duplicates` | analyze | off | Keep posts with identical text |
| `--max-per-day` | analyze | `3` | Posts kept per account and day (`0` = no limit) |
| `--show-handles` | plot | off | Show real handles instead of "Account 01" |
| `--fresh` | all | off | Collect again even if posts were collected today |

## Project structure

```
bluesky-ai-sentiment/
├── main.py                  # command line: collect / analyze / plot / all
├── bluesky_sentiment/
│   ├── config.py            # paths and default settings
│   ├── collect.py           # login, time windows, retries, resumable runs
│   ├── preprocess.py        # text cleaning, filters, limit per account
│   ├── sentiment.py         # TextBlob and RoBERTa (with cache)
│   ├── analysis.py          # statistics, agreement, hashtags, accounts
│   └── plots.py             # charts
├── tests/                   # pytest, runs offline with a fake API and fake model
├── data/                    # collected data (not in Git)
└── plots/                   # charts shown above
```

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

The tests use a fake Bluesky client and a fake model, so they need neither an
internet connection nor the RoBERTa download.

## Data and privacy

Only public posts are read, through the official API and with an app password.
The collected data stays local in `data/` and is not part of the repository.
Charts show the most active accounts as "Account 01" to "Account 10" instead of
their handles.
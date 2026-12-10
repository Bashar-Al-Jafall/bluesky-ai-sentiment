"""Stand-ins for the Bluesky API and the RoBERTa model, so tests run offline."""

from __future__ import annotations

from types import SimpleNamespace

from atproto import models


def make_post(n: int, text: str = "Great #AI news", tags: tuple[str, ...] = ("AI",),
              handle: str = "alice.bsky.social", day: str = "2026-12-05") -> SimpleNamespace:
    facets = [
        models.AppBskyRichtextFacet.Main(
            features=[models.AppBskyRichtextFacet.Tag(tag=tag)],
            index=models.AppBskyRichtextFacet.ByteSlice(byte_start=0, byte_end=1),
        )
        for tag in tags
    ]
    record = SimpleNamespace(text=text, facets=facets, tags=None, langs=["en"],
                             created_at=f"{day}T10:00:00Z")
    return SimpleNamespace(
        uri=f"at://did:plc:{handle}/app.bsky.feed.post/{n}",
        author=SimpleNamespace(handle=handle, did=f"did:plc:{handle}"),
        record=record,
        indexed_at=f"{day}T10:00:01Z",
        like_count=n, repost_count=0, reply_count=None, quote_count=0,
    )


class FakeClient:
    """Serves pre-built pages and records every request."""

    def __init__(self, pages: list[tuple[list, str | None]]):
        self._pages = list(pages)
        self.requests: list[dict] = []
        self.app = SimpleNamespace(bsky=SimpleNamespace(feed=SimpleNamespace(search_posts=self._search)))

    def _search(self, params):
        self.requests.append(dict(params))
        posts, cursor = self._pages.pop(0) if self._pages else ([], None)
        return SimpleNamespace(posts=posts, cursor=cursor)


def fake_pipeline(batch, **kwargs):
    """Mimics the Hugging Face pipeline with top_k=None (capitalised labels)."""
    results = []
    for text in batch:
        if "great" in text.lower():
            probs = (0.05, 0.15, 0.80)
        elif "terrible" in text.lower():
            probs = (0.85, 0.10, 0.05)
        else:
            probs = (0.10, 0.80, 0.10)
        results.append([{"label": name, "score": p}
                        for name, p in zip(("Negative", "Neutral", "Positive"), probs)])
    return results

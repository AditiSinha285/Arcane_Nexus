# tier4_newsapi.py — TIER 4: NewsAPI Context Links
# DISPLAY ONLY — never affects the verdict.
# Gives the user real articles to read and judge themselves.

import requests
from config import NEWSAPI_KEY


def fetch_related_articles(claim: str, max_results: int = 3) -> list:
    """
    Fetches related news articles for a claim.
    Returns article links for user-facing transparency only.
    NEVER used to compute fake/real verdict.

    Returns:
        list of {title, url, source, published_at, description}
    """
    if not claim or len(claim.strip()) < 5:
        return []

    try:
        res = requests.get(
            "https://newsapi.org/v2/everything",
            params={
                "q":        claim[:150],
                "language": "en",
                "pageSize": max_results,
                "sortBy":   "relevancy",
                "apiKey":   NEWSAPI_KEY
            },
            timeout=6
        )

        if res.status_code != 200:
            return []

        articles = res.json().get("articles", [])

        return [
            {
                "title":        a.get("title", "No title"),
                "url":          a.get("url", ""),
                "source":       a.get("source", {}).get("name", "Unknown"),
                "published_at": a.get("publishedAt", "")[:10],
                "description":  (a.get("description") or "")[:150]
            }
            for a in articles
            if a.get("title") and a.get("url")
            and "[Removed]" not in a.get("title", "")
        ][:max_results]

    except Exception:
        return []


# ── Quick test ─────────────────────────────────────────────
if __name__ == "__main__":
    results = fetch_related_articles("RBI repo rate India 2024")
    for r in results:
        print(f"\n{r['title']}")
        print(f"Source : {r['source']}  |  {r['published_at']}")
        print(f"URL    : {r['url']}")

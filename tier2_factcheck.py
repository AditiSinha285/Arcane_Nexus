# tier2_factcheck.py — TIER 2: Google Fact Check Tools API
# Returns verified human-checked verdicts from Alt News,
# BOOM, Snopes, PolitiFact, FactChecker.in etc.

import re
import requests
from config import GOOGLE_FACT_CHECK_KEY

# ── Verdict normalization ──────────────────────────────────
# Different fact-checkers use different wordings.
# We normalize all to: TRUE / FALSE / MIXED / NOT_FOUND

FAKE_VERDICTS = [
    "false", "fake", "mostly false", "pants on fire",
    "incorrect", "misleading", "fabricated", "debunked",
    "inaccurate", "wrong", "no evidence", "unverified",
    "satire", "distorted", "manipulated"
]

REAL_VERDICTS = [
    "true", "correct", "accurate", "mostly true",
    "verified", "confirmed", "legit", "legitimate",
    "real", "fact", "supported"
]

MIXED_VERDICTS = [
    "mixed", "half true", "partly false", "partly true",
    "partially", "complicated", "needs context",
    "missing context", "misleading but"
]


def normalize_verdict(raw_verdict: str) -> str:
    """Map any fact-checker wording to TRUE / FALSE / MIXED"""
    v = raw_verdict.lower().strip()
    if any(kw in v for kw in FAKE_VERDICTS):
        return "FALSE"
    elif any(kw in v for kw in REAL_VERDICTS):
        return "TRUE"
    elif any(kw in v for kw in MIXED_VERDICTS):
        return "MIXED"
    return "UNCLEAR"


# ── Main fact-check function ───────────────────────────────
def fact_check(claim: str) -> dict:
    """
    Queries Google Fact Check Tools API.

    Returns:
        {
            "found":          bool,
            "verdict":        "TRUE" | "FALSE" | "MIXED" | "NOT_FOUND",
            "raw_verdict":    str,
            "source":         str,
            "url":            str,
            "matched_claim":  str,
            "fake_score":     float   # 1.0=definitely fake, 0.0=definitely real
        }
    """
    if not claim or len(claim.strip()) < 10:
        return _not_found()

    url    = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
    params = {
        "query":        claim[:200],
        "key":          GOOGLE_FACT_CHECK_KEY,
        "languageCode": "en"
    }

    try:
        res = requests.get(url, params=params, timeout=6)

        if res.status_code == 400:
            return _not_found("API key invalid or quota exceeded")
        if res.status_code != 200:
            return _not_found(f"HTTP {res.status_code}")

        data   = res.json()
        claims = data.get("claims", [])

        if not claims:
            return _not_found()

        # Take highest-confidence result — but only if claim is similar enough
        for item in claims[:3]:
            matched = item.get("text", "")

            # ── Similarity gate ────────────────────────────
            # Extract key words from both claims and check overlap
            # Prevents matching "Modi corruption" when asking "Modi is PM"
            STOPWORDS = {
                "the","a","an","is","are","was","were","be","to","of",
                "and","in","on","at","for","with","that","this","it",
                "he","she","they","we","his","her","its","has","have",
                "had","will","would","could","should","does","did","not"
            }
            def key_words(text):
                return {
                    w.lower() for w in re.findall(r'\b[a-zA-Z]{3,}\b', text)
                    if w.lower() not in STOPWORDS
                }

            claim_words   = key_words(claim)
            matched_words = key_words(matched)

            if claim_words and matched_words:
                overlap = claim_words & matched_words
                similarity = len(overlap) / max(len(claim_words), 1)
                # Require at least 30% word overlap — else skip this result
                if similarity < 0.30:
                    continue

            for review in item.get("claimReview", []):
                raw     = review.get("textualRating", "")
                verdict = normalize_verdict(raw)
                source  = review.get("publisher", {}).get("name", "Unknown")
                link    = review.get("url", "")
                fake_score = _verdict_to_score(verdict)

                return {
                    "found":         True,
                    "verdict":       verdict,
                    "raw_verdict":   raw,
                    "source":        source,
                    "url":           link,
                    "matched_claim": matched[:200],
                    "fake_score":    fake_score
                }

        return _not_found()

    except requests.exceptions.Timeout:
        return _not_found("API timeout")
    except Exception as e:
        return _not_found(str(e))


def _verdict_to_score(verdict: str) -> float:
    """Convert normalized verdict to fake probability"""
    return {
        "FALSE":    1.0,
        "MIXED":    0.6,
        "UNCLEAR":  0.5,
        "TRUE":     0.0,
        "NOT_FOUND": 0.5
    }.get(verdict, 0.5)


def _not_found(reason: str = "") -> dict:
    return {
        "found":         False,
        "verdict":       "NOT_FOUND",
        "raw_verdict":   "",
        "source":        "",
        "url":           "",
        "matched_claim": "",
        "fake_score":    0.5,   # neutral — no signal
        "reason":        reason
    }


# ── Quick test ─────────────────────────────────────────────
if __name__ == "__main__":
    tests = [
        "Bill Gates puts microchips in COVID vaccines",
        "WHO declared COVID-19 a pandemic in March 2020",
        "5G towers spread coronavirus",
    ]
    for t in tests:
        result = fact_check(t)
        print(f"\nClaim   : {t}")
        print(f"Found   : {result['found']}")
        print(f"Verdict : {result['verdict']} ({result['raw_verdict']})")
        print(f"Source  : {result['source']}")
        print(f"Score   : {result['fake_score']}")

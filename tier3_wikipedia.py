# tier3_wikipedia.py — TIER 3: Wikipedia Entity Fact Verification
# Checks if named entities and claims align with Wikipedia knowledge.
# No API key needed — Wikipedia API is fully free.

import re
import requests

WIKI_API = "https://en.wikipedia.org/api/rest_v1/page/summary/"
WIKI_SEARCH = "https://en.wikipedia.org/w/api.php"


# ── Fetch Wikipedia summary for an entity ─────────────────
def fetch_wiki_summary(entity: str, context: str = "") -> dict:
    """
    Fetches Wikipedia summary for a named entity.
    Uses context to find more specific article when entity is ambiguous.
    e.g. "Apple" + context "iPhone" → fetches Apple Inc. not Apple fruit
    """
    # Build smarter search query using entity + key context word
    search_query = entity
    if context:
        # Add most relevant context word to disambiguate
        context_words = [
            w for w in context.lower().split()
            if len(w) > 4 and w not in {
                "the","that","this","with","from","they","their",
                "have","were","been","will","would","could","about"
            }
        ]
        if context_words:
            search_query = f"{entity} {context_words[0]}"
    # Try direct page fetch first
    try:
        clean = entity.strip().replace(" ", "_")
        res   = requests.get(
            WIKI_API + clean,
            headers={"User-Agent": "MisinfoDetector/1.0"},
            timeout=5
        )
        if res.status_code == 200:
            data = res.json()
            if data.get("type") != "disambiguation":
                return {
                    "found":   True,
                    "title":   data.get("title", ""),
                    "extract": data.get("extract", "")[:800],
                    "url":     data.get("content_urls", {})
                               .get("desktop", {}).get("page", "")
                }
    except Exception:
        pass

    # Fall back to search API using smarter query
    try:
        res = requests.get(
            WIKI_SEARCH,
            params={
                "action":   "query",
                "list":     "search",
                "srsearch": search_query,
                "format":   "json",
                "srlimit":  1
            },
            headers={"User-Agent": "MisinfoDetector/1.0"},
            timeout=5
        )
        results = res.json().get("query", {}).get("search", [])
        if results:
            title = results[0]["title"]
            # Recurse without context to avoid infinite loop
            return fetch_wiki_summary(title)
    except Exception:
        pass

    return {"found": False, "title": "", "extract": "", "url": ""}


# ── Cross-check claim against Wikipedia extract ───────────
def cross_check_claim(claim: str, wiki_extract: str) -> str:
    """
    Compares key terms in the claim against Wikipedia text.

    Logic:
    - Extract numbers, dates, key nouns from claim
    - Check if they appear in Wikipedia extract
    - If major terms appear → SUPPORTING
    - If claim has contradicting facts → CONTRADICTING
    - If no overlap → UNRELATED

    Returns: "SUPPORTING" | "CONTRADICTING" | "UNRELATED"
    """
    if not wiki_extract or not claim:
        return "UNRELATED"

    claim_lower = claim.lower()
    wiki_lower  = wiki_extract.lower()

    # Extract numbers and years from claim
    claim_numbers = set(re.findall(r'\b\d{4}\b|\b\d+\.?\d*\s*%?\b', claim))
    wiki_numbers  = set(re.findall(r'\b\d{4}\b|\b\d+\.?\d*\s*%?\b', wiki_extract))

    # Extract meaningful words (ignore stopwords)
    STOPWORDS = {
        "the", "a", "an", "is", "are", "was", "were", "be",
        "to", "of", "and", "in", "on", "at", "for", "with",
        "that", "this", "it", "he", "she", "they", "we"
    }
    claim_words = {
        w for w in re.findall(r'\b[a-z]{4,}\b', claim_lower)
        if w not in STOPWORDS
    }
    wiki_words = {
        w for w in re.findall(r'\b[a-z]{4,}\b', wiki_lower)
        if w not in STOPWORDS
    }

    overlap = claim_words & wiki_words

    # ── Check for numeric contradictions ──────────────────
    # e.g. claim says "2019" but wiki says event was in "2020"
    contradicted_numbers = claim_numbers - wiki_numbers
    supported_numbers    = claim_numbers & wiki_numbers

    # ── Scoring ────────────────────────────────────────────
    overlap_ratio = len(overlap) / max(len(claim_words), 1)

    if overlap_ratio > 0.4 and not contradicted_numbers:
        return "SUPPORTING"
    elif contradicted_numbers and len(contradicted_numbers) >= len(supported_numbers):
        return "CONTRADICTING"
    elif overlap_ratio > 0.2:
        return "SUPPORTING"
    else:
        return "UNRELATED"


# ── Main Wikipedia verification function ──────────────────
def verify_with_wikipedia(claim: str, entities: list) -> dict:
    """
    Runs Wikipedia verification for a claim and its entities.

    Args:
        claim:    the primary claim string
        entities: list of (entity_text, entity_type) from spaCy

    Returns:
        {
            "signal":      "SUPPORTING" | "CONTRADICTING" | "UNRELATED" | "NO_ENTITIES",
            "fake_score":  float,     # contribution to fake probability
            "evidence":    list of dicts with entity, wiki_title, status, url
        }
    """
    if not entities:
        return {
            "signal":     "NO_ENTITIES",
            "fake_score": 0.5,
            "evidence":   []
        }

    evidence        = []
    supporting      = 0
    contradicting   = 0
    checked         = 0

    # Check top 3 entities (speed vs thoroughness balance)
    for entity_text, entity_type in entities[:3]:
        wiki = fetch_wiki_summary(entity_text, context=claim)

        if not wiki["found"]:
            continue

        checked += 1
        status   = cross_check_claim(claim, wiki["extract"])

        if status == "SUPPORTING":
            supporting += 1
        elif status == "CONTRADICTING":
            contradicting += 1

        evidence.append({
            "entity":     entity_text,
            "type":       entity_type,
            "wiki_title": wiki["title"],
            "status":     status,
            "url":        wiki["url"],
            "extract":    wiki["extract"][:200]
        })

    # ── Determine overall signal ───────────────────────────
    if checked == 0:
        signal     = "UNRELATED"
        fake_score = 0.5
    elif contradicting > supporting:
        signal     = "CONTRADICTING"
        fake_score = 0.85
    elif supporting > 0:
        signal     = "SUPPORTING"
        fake_score = 0.15
    else:
        signal     = "UNRELATED"
        fake_score = 0.5

    return {
        "signal":     signal,
        "fake_score": fake_score,
        "evidence":   evidence
    }


# ── Quick test ─────────────────────────────────────────────
if __name__ == "__main__":
    from preprocess import extract_entities

    tests = [
        "Chandrayaan-3 landed on the moon's south pole in 2023",
        "WHO declared COVID pandemic in 2019",
        "Narendra Modi is the Prime Minister of India",
    ]

    for claim in tests:
        entities = extract_entities(claim)
        result   = verify_with_wikipedia(claim, entities)
        print(f"\nClaim      : {claim}")
        print(f"Entities   : {entities}")
        print(f"Signal     : {result['signal']}")
        print(f"Fake Score : {result['fake_score']}")
        for ev in result["evidence"]:
            print(f"  [{ev['status']}] {ev['entity']} → {ev['wiki_title']}")

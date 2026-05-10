# preprocess.py — Leak-free text cleaning

import re
import spacy
from config import LEAK_WORDS

# Load spaCy for entity extraction (used by TIER 3)
# Run: python -m spacy download en_core_web_sm
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    import subprocess
    subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
    nlp = spacy.load("en_core_web_sm")


# ── Core text cleaner ──────────────────────────────────────
def clean_text(text: str) -> str:
    """
    Removes source names, URLs, and noise.
    Keeps semantic content intact — does NOT strip
    emotional words or punctuation style (stylometrics need those).
    """
    text = str(text)
    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", "", text)
    # Remove source names (data leakage prevention)
    text_lower = text.lower()
    for word in LEAK_WORDS:
        text_lower = text_lower.replace(word, "")
    # Remove non-letter characters but keep spaces
    text_lower = re.sub(r"[^a-zA-Z\s]", "", text_lower)
    # Collapse whitespace
    text_lower = re.sub(r"\s+", " ", text_lower).strip()
    return text_lower


# ── Stylometric feature extractor ─────────────────────────
def extract_stylometric_features(raw_text: str) -> dict:
    """
    Extracts writing-style features from RAW (uncleaned) text.
    These capture what a human reader instinctively feels:
      - Is this sensational?
      - Does it have evidence?
      - Does the tone match facts?

    Returns a dict of float scores (all 0.0–1.0 range).
    """
    text = str(raw_text)
    words = text.split()
    sentences = [s.strip() for s in re.split(r'[.!?]', text) if s.strip()]

    # 1. Caps ratio — "SHOCKING TRUTH" → high fake signal
    caps_words = [w for w in words if w.isupper() and len(w) > 2]
    caps_ratio = len(caps_words) / max(len(words), 1)

    # 2. Exclamation density — "!!!" → sensationalism
    exclaim_count = text.count('!')
    exclaim_density = min(exclaim_count / max(len(sentences), 1), 1.0)

    # 3. Emotional word density — alarmist vocabulary
    EMOTIONAL_WORDS = [
        "shocking", "unbelievable", "explosive", "secret", "hidden",
        "exposed", "urgent", "breaking", "alert", "danger", "crisis",
        "conspiracy", "hoax", "cover", "truth", "proof", "wake",
        "must", "share", "viral", "banned", "censored"
    ]
    text_lower = text.lower()
    emotional_count = sum(1 for w in EMOTIONAL_WORDS if w in text_lower)
    emotional_density = min(emotional_count / 10.0, 1.0)

    # 4. Sentence length variance — fake news often uses
    #    very short punchy sentences mixed with run-ons
    if len(sentences) > 1:
        lengths = [len(s.split()) for s in sentences]
        mean_len = sum(lengths) / len(lengths)
        variance = sum((l - mean_len) ** 2 for l in lengths) / len(lengths)
        length_variance = min(variance / 500.0, 1.0)
    else:
        length_variance = 0.0

    # 5. Question mark abuse — "Are they hiding this???"
    question_density = min(text.count('?') / max(len(sentences), 1), 1.0)

    # 6. Citation signal — real news references sources
    CITATION_PATTERNS = [
        r'\bsaid\b', r'\baccording to\b', r'\breported\b',
        r'\bconfirmed\b', r'\bstatement\b', r'\bofficial\b',
        r'\bpercent\b', r'\bstudy\b', r'\bresearch\b'
    ]
    citation_score = sum(
        1 for p in CITATION_PATTERNS if re.search(p, text_lower)
    ) / len(CITATION_PATTERNS)

    # 7. Clickbait headline patterns
    CLICKBAIT = [
        r"you won't believe", r"they don't want you",
        r"what (they|he|she) (is|are) hiding",
        r"the truth about", r"nobody is talking about",
        r"this will shock", r"wake up"
    ]
    clickbait_score = min(
        sum(1 for p in CLICKBAIT if re.search(p, text_lower)) / 3.0, 1.0
    )

    return {
        "caps_ratio":        round(caps_ratio, 4),
        "exclaim_density":   round(exclaim_density, 4),
        "emotional_density": round(emotional_density, 4),
        "length_variance":   round(length_variance, 4),
        "question_density":  round(question_density, 4),
        "citation_score":    round(citation_score, 4),   # high = more real
        "clickbait_score":   round(clickbait_score, 4),
    }


def stylometric_fake_score(features: dict) -> float:
    """
    Converts stylometric features into a single fake probability (0-1).
    High caps, exclamation, emotional, clickbait → fake
    High citation → real
    """
    score = (
        features["caps_ratio"]        * 0.20 +
        features["exclaim_density"]   * 0.20 +
        features["emotional_density"] * 0.25 +
        features["length_variance"]   * 0.10 +
        features["question_density"]  * 0.10 +
        features["clickbait_score"]   * 0.25 -
        features["citation_score"]    * 0.30   # subtracts from fake score
    )
    return max(0.0, min(score, 1.0))   # clamp to [0, 1]


# ── Named entity extractor (for Wikipedia tier) ────────────
def extract_entities(text: str) -> list:
    """
    Extracts named entities using spaCy.
    Returns list of (entity_text, entity_type) tuples.
    Types: PERSON, ORG, GPE, EVENT, DATE, NORP, FAC, LOC
    """
    doc = nlp(text[:1000])   # limit to first 1000 chars for speed
    entities = [
        (ent.text, ent.label_)
        for ent in doc.ents
        if ent.label_ in {"PERSON", "ORG", "GPE", "EVENT",
                          "NORP", "FAC", "LOC", "PRODUCT"}
        and len(ent.text) > 2
    ]
    return list(set(entities))   # deduplicate


# ── Claim extractor (first clean sentence) ────────────────
def extract_claim(text: str) -> str:
    """
    Extracts the primary checkable claim from text.
    Uses the first complete sentence under 200 chars.
    """
    sentences = [s.strip() for s in re.split(r'[.!?\n]', text) if s.strip()]
    for s in sentences:
        if 15 < len(s) < 200:
            return s
    return text[:200].strip()

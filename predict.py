# predict.py — Main Inference Pipeline
# Runs all 4 tiers and produces final verdict via fusion engine.

import torch
from transformers import RobertaTokenizer, RobertaForSequenceClassification

from config       import SAVE_DIR, MAX_LEN
from preprocess   import (clean_text, extract_stylometric_features,
                           stylometric_fake_score, extract_entities,
                           extract_claim)
from tier2_factcheck  import fact_check
from tier3_wikipedia  import verify_with_wikipedia
from tier4_newsapi    import fetch_related_articles
from fusion_engine    import fuse, format_output


# ── Load model (call once at startup) ─────────────────────
def load_model():
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = RobertaTokenizer.from_pretrained(SAVE_DIR)
    model     = RobertaForSequenceClassification.from_pretrained(SAVE_DIR)
    model.to(device)
    model.eval()
    print(f"✅ Model loaded on {device}")
    return model, tokenizer, device


# ── TIER 1: RoBERTa inference ─────────────────────────────
def run_tier1(raw_text: str, model, tokenizer, device) -> tuple:
    """
    Returns (roberta_fake_prob, stylometric_score, stylometric_features)
    """
    # Semantic score via RoBERTa
    cleaned = clean_text(raw_text)
    enc     = tokenizer(
        cleaned,
        max_length     = MAX_LEN,
        padding        = "max_length",
        truncation     = True,
        return_tensors = "pt"
    )
    with torch.no_grad():
        logits = model(
            enc["input_ids"].to(device),
            enc["attention_mask"].to(device)
        ).logits
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    roberta_fake_prob = float(probs[1])   # index 1 = FAKE

    # Stylometric score from raw text (before cleaning)
    features          = extract_stylometric_features(raw_text)
    style_score       = stylometric_fake_score(features)

    return roberta_fake_prob, style_score, features


# ── Full pipeline ──────────────────────────────────────────
def analyze(raw_text: str, model, tokenizer, device) -> dict:
    """
    Runs the full 4-tier pipeline and returns structured result.
    """
    print("\n  Running TIER 1 — RoBERTa + Stylometrics ...", end=" ")
    roberta_prob, style_score, style_feats = run_tier1(
        raw_text, model, tokenizer, device
    )
    print("done")

    # Extract claim and entities for external tiers
    claim    = extract_claim(raw_text)
    entities = extract_entities(raw_text)

    print(f"  Running TIER 2 — Fact Check (claim: '{claim[:60]}') ...", end=" ")
    fc_result = fact_check(claim)
    print(f"{'found' if fc_result['found'] else 'not found'}")

    print(f"  Running TIER 3 — Wikipedia ({len(entities)} entities) ...", end=" ")
    wiki_result = verify_with_wikipedia(claim, entities)
    print(f"{wiki_result['signal']}")

    print("  Running TIER 4 — NewsAPI context ...", end=" ")
    articles = fetch_related_articles(claim)
    print(f"{len(articles)} articles")

    # Fusion
    fusion = fuse(
        roberta_fake_prob  = roberta_prob,
        stylometric_score  = style_score,
        fact_check_result  = fc_result,
        wiki_result        = wiki_result
    )

    return {
        "fusion":           fusion,
        "roberta_fake_prob":roberta_prob,
        "style_score":      style_score,
        "style_features":   style_feats,
        "fact_check":       fc_result,
        "wikipedia":        wiki_result,
        "news_articles":    articles,
        "claim_used":       claim,
        "entities_found":   entities
    }


# ── CLI ────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*58)
    print("  AI MISINFORMATION DETECTOR — 4-Tier Pipeline")
    print("="*58)

    model, tokenizer, device = load_model()
    print("Type 'exit' to quit\n")

    while True:
        print("─"*58)
        raw = input("Enter news text or claim:\n> ").strip()

        if not raw:
            print("⚠️  Please enter some text.\n")
            continue
        if raw.lower() == "exit":
            print("Goodbye!")
            break

        result  = analyze(raw, model, tokenizer, device)
        display = format_output(
            fusion            = result["fusion"],
            raw_text          = raw,
            fact_check_result = result["fact_check"],
            wiki_result       = result["wikipedia"],
            news_articles     = result["news_articles"],
            stylometric_feats = result["style_features"]
        )
        print(display)

# config.py — Central configuration for all modules

# ── Model ──────────────────────────────────────────────────
MODEL_NAME   = "roberta-base"
MAX_LEN      = 256
BATCH_SIZE   = 16
EPOCHS       = 4
LR           = 2e-5
SAMPLE_SIZE  = 50000       # use full balanced dataset
SAVE_DIR     = r"C:\Users\sanvi\Misinformation\misinformation_detector\ml_pipeline\misinfo_model_backup"
RESULTS_DIR  = "results"

# ── API Keys ───────────────────────────────────────────────
GOOGLE_FACT_CHECK_KEY = "YOUR_GOOGLE_API_KEY"
NEWSAPI_KEY           = "YOUR_NEWSAPI_KEY"

# ── Fusion Weights ─────────────────────────────────────────
# These are base weights — dynamically adjusted at runtime
WEIGHT_ROBERTA     = 0.40   # semantic + stylometric score
WEIGHT_FACT_CHECK  = 0.50   # verified human fact-check (jumps to 0.90 if found)
WEIGHT_WIKIPEDIA   = 0.25   # entity fact verification
WEIGHT_STYLOMETRIC = 0.10   # supporting signal only

# ── Thresholds ─────────────────────────────────────────────
CONFIDENCE_THRESHOLD      = 0.60   # below this → manual review flag
FACT_CHECK_OVERRIDE       = 0.90   # weight when fact-check fires
WIKI_CONTRADICTION_BOOST  = 0.25   # added to FAKE score if wiki contradicts
WIKI_CONFIRMATION_BOOST   = 0.25   # added to REAL score if wiki confirms

# ── Source leak words to strip during preprocessing ────────
LEAK_WORDS = [
    "reuters", "associated press", "ap news", " ap ",
    "breitbart", "infowars", "fox news", "cnn",
    "washington post", "new york times", "nytimes", "bbc",
    "the guardian", "politico", "huffington post", "huffpost",
    "ndtv", "the hindu", "times of india", "india today",
    "alt news", "boom", "factchecker", "snopes", "politifact"
]

# ── Label mapping ──────────────────────────────────────────
ID2LABEL = {0: "REAL", 1: "FAKE"}
LABEL2ID = {"REAL": 0, "FAKE": 1}

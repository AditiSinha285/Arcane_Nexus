# AI Misinformation Detection System — 4-Tier Pipeline

## Architecture

```
INPUT CLAIM
     │
     ├──→ TIER 1: RoBERTa + Stylometrics   [always, local]
     │            → linguistic credibility score
     │
     ├──→ TIER 2: Google Fact Check API    [if verifiable claim]
     │            → TRUE / FALSE / NOT_FOUND
     │
     ├──→ TIER 3: Wikipedia                [if entities present]
     │            → supporting / contradicting / unrelated
     │
     ├──→ TIER 4: NewsAPI                  [context only]
     │            → links for user transparency
     │
     └──→ FUSION ENGINE
             → weighted scoring
             → conflict detection
             → confidence estimation
             ↓
        OUTPUT:
        - REAL / FAKE
        - confidence %
        - dominant signal (which tier influenced most)
        - evidence links
        - ⚠ needs manual review (if < 60% OR conflict)
```

## File Structure

```
misinformation_detector/
├── config.py           ← All settings and API keys
├── preprocess.py       ← Text cleaning + stylometrics + entity extraction
├── train_model.py      ← RoBERTa fine-tuning (run once)
├── tier2_factcheck.py  ← Google Fact Check API
├── tier3_wikipedia.py  ← Wikipedia entity verification
├── tier4_newsapi.py    ← NewsAPI context links
├── fusion_engine.py    ← Weighted scoring + conflict detection
├── predict.py          ← Main inference CLI
├── requirements.txt
└── clean_data.csv      ← Your balanced training dataset (place here)
```

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2. Add your API keys in config.py
```python
GOOGLE_FACT_CHECK_KEY = "your_key_here"
NEWSAPI_KEY           = "your_key_here"
```

**Get Google Fact Check API key:**
1. Go to console.cloud.google.com
2. Create a project
3. Search "Fact Check Tools API" → Enable it
4. Go to Credentials → Create API Key

**Get NewsAPI key:**
- Register free at newsapi.org

### 3. Place your dataset
Copy `clean_data.csv` (the balanced dataset) into this folder.
It must have columns: `content`, `label` (0=REAL, 1=FAKE)

### 4. Train the model (run once — takes ~1-2 hours on CPU, ~20 min on GPU)
```bash
python train_model.py
```
Model saves to `./misinfo_model/`

### 5. Run inference
```bash
python predict.py
```

## How the Fusion Weights Work

| Tier | Base Weight | Condition |
|------|-------------|-----------|
| RoBERTa + Style | 0.40 | Always active |
| Fact Check | 0.50 → 0.90 | Jumps to 0.90 when a verdict is found |
| Wikipedia | 0.25 | Only when entities found and signal is clear |
| NewsAPI | 0.00 | Display only — never affects verdict |

When fact-check fires, other weights shrink proportionally so total = 1.0

## Confidence & Manual Review Flag

- Confidence = how far the fused score is from the 0.5 boundary
- < 60% confidence → ⚠️ manual review recommended
- Conflict detected (tiers disagree) → ⚡ conflict flag shown

## Label Mapping
- 0 = REAL
- 1 = FAKE

# Solar Lead Pipeline — Phase 1 MVP

**Generate scored lead lists for roofers and solar installers using satellite imagery and public data.**

Built for **Bespoke by Design** | Target ZIP: 92262 (Palm Springs, CA)

---

## What This Does

Given a ZIP code, this pipeline:

1. **Finds residential addresses** in that ZIP code (via OpenStreetMap + Census data — free)
2. **Downloads satellite imagery** for each rooftop (Google Maps or NAIP — free/cheap)
3. **Detects solar panels** using computer vision (heuristic or deep learning)
4. **Detects roof characteristics** — material, color, condition, vegetation, pools
5. **Enriches with property data** — home value, income, roof age, owner-occupancy (Census ACS — free)
6. **Scores and ranks every address** on a 0-100 scale with letter grades (A through F)
7. **Exports a clean CSV** ready for your sales team

### Two Lead Lists in One

| Lead Type | Who It's For | What It Means |
|-----------|-------------|---------------|
| **Solar Lead** | Solar maintenance, upgrades, battery add-ons | Solar panels detected on roof |
| **Roofing Lead** | Roofers, solar installers (new installs) | No solar + aging roof = opportunity |

---

## Quick Start (15 minutes)

### 1. Prerequisites

- **Python 3.10+** — [Download here](https://www.python.org/downloads/)
- **A Google Maps API key** (free tier) — [Get one here](https://console.cloud.google.com/apis/credentials)
  - Enable "Maps Static API" and "Solar API" in your Google Cloud console
  - Free tier gives you $200/month credit (~28,000 imagery tiles)

### 2. Install

```bash
# Clone or download this folder, then:
cd solar_lead_pipeline

# Install dependencies
pip install -r requirements.txt

# Optional: install OpenCV for better detection accuracy
pip install opencv-python-headless
```

### 3. Configure

Open `config.py` and set:

```python
# Required: your Google Maps API key
GOOGLE_MAPS_API_KEY = "AIza..."

# Your target ZIP codes
TARGET_ZIP_CODES = ["92262"]

# How many addresses to process (start small to test)
MAX_ADDRESSES_PER_ZIP = 50
```

### 4. Run

```bash
# Basic run
python main.py

# Override ZIP code and limit
python main.py --zip 92262 --max 50

# Use your own address list
python main.py --csv my_addresses.csv

# Skip imagery if you've already downloaded it
python main.py --skip-imagery

# Multiple ZIP codes at once
python main.py --zip 92262 92264 92270
```

### 5. Output

Find your leads in `output/leads_92262_YYYYMMDD.csv`:

| rank | address | lead_type | lead_score | lead_grade | solar_detected | solar_confidence | roof_material | est_roof_age | ... |
|------|---------|-----------|------------|------------|----------------|------------------|---------------|-------------|-----|
| 1 | 123 Palm Dr | solar | 87.5 | A | True | 0.82 | tile | 18 | ... |
| 2 | 456 Canyon Rd | roofing | 72.0 | B | False | 0.1 | shingle | 22 | ... |

---

## Architecture Overview

```
┌──────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  ZIP Code(s) │────▶│  Address Fetcher  │────▶│  Imagery Fetch  │
│  (input)     │     │  (OSM + Census)   │     │  (Google/NAIP)  │
└──────────────┘     └──────────────────┘     └────────┬────────┘
                                                        │
                                                        ▼
┌──────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  Scored CSV  │◀────│   Lead Scorer    │◀────│ Solar Detector  │
│  (output)    │     │  (0-100 score)   │     │ (CV analysis)   │
└──────────────┘     └────────┬─────────┘     └─────────────────┘
                              │
                     ┌────────┴─────────┐
                     │ Property Enricher │
                     │ (Census + Sunroof)│
                     └──────────────────┘
```

---

## How Detection Works

### Heuristic Mode (Default — No Model Needed)

The heuristic detector analyzes each satellite tile for:

1. **Color Analysis** — Solar panels have distinctive dark blue/navy signatures in specific HSV ranges. The detector segments the image and measures what percentage matches solar panel colors vs. roof materials.

2. **Texture Analysis** — Solar panels create regular grid patterns with strong, evenly-spaced edges. Edge detection and line analysis identify these patterns.

3. **Geometry Analysis** — Looks for rectangular contours in the dark-region mask that match typical panel array shapes and aspect ratios.

These three signals are weighted and combined into a confidence score (0.0 to 1.0).

**Expected accuracy: ~65-75%** — Good enough for MVP validation. False positives typically come from dark skylights, HVAC units, and dark shingles.

### Deep Learning Mode (Higher Accuracy)

For production use, you can switch to a CNN-based detector:

1. Download pre-trained weights (see below)
2. Set `DETECTION_MODE = "deep_learning"` in config.py
3. The pipeline uses an EfficientNet-B0 fine-tuned on solar panel imagery

**Expected accuracy: ~85-90%** with pre-trained weights.

#### Where to Get Pre-Trained Models

- **DeepSolar** (Stanford): [web.stanford.edu/group/deepsolar](http://web.stanford.edu/group/deepsolar/ds)
- **Kaggle Solar Panel Dataset**: Search "solar panel satellite detection" on Kaggle
- **USGS + Microsoft Building Footprints**: Can be combined with custom training
- **Roboflow**: Pre-trained solar panel YOLO models available

Place the `.pth` weights file in a `models/` directory within this project.

---

## Lead Scoring Explained

Each address gets a **0-100 lead score** based on weighted signals:

| Signal | Weight | What It Measures |
|--------|--------|-----------------|
| Solar detected | 30 pts | Solar panels found on rooftop |
| Roof age 15+ years | 25 pts | Older roof = likely needs work |
| Owner-occupied | 20 pts | Owners (not renters) buy services |
| Property value | 15 pts | Higher-value homes = bigger projects |
| Roof size | 10 pts | Larger roofs = more opportunity |
| Pool (bonus) | +5 pts | Indicates higher-value property |
| Heavy vegetation (penalty) | -5 pts | Harder roof access |

### Grades

- **A (80-100)**: Hot lead — prioritize for outreach
- **B (65-79)**: Strong lead — include in campaigns
- **C (45-64)**: Warm lead — use for volume outreach
- **D (25-44)**: Cool lead — low priority
- **F (0-24)**: Not viable — skip

Adjust weights in `config.py` → `SCORING_WEIGHTS` to match your clients' priorities.

---

## Data Sources & Costs

| Source | What It Provides | Cost | Required? |
|--------|-----------------|------|-----------|
| OpenStreetMap | Addresses, building footprints | Free | Yes (default) |
| Census TIGER | Address ranges, boundaries | Free | Fallback |
| Census ACS | Income, home values, housing age, owner rates | Free | Yes |
| Google Maps Static API | High-res satellite tiles | Free tier ($200/mo) | Recommended |
| Google Solar API | Solar potential, roof area | Free tier ($200/mo) | Optional |
| NAIP (USGS) | Aerial imagery, 0.6m resolution | Free | Alternative to Google |
| ATTOM Data | Year built, lot size, owner name, roof type | Paid (~$0.10-0.50/record) | Optional (Phase 2) |

**Phase 1 cost: $0 to ~$20/month** depending on volume.

---

## Using Your Own Address List

If you already have addresses (from a purchased list, county records, etc.), save them as a CSV:

```csv
address,city,state,zip_code,latitude,longitude
123 Palm Canyon Dr,Palm Springs,CA,92262,33.8234,-116.5453
456 Via Escuela,Palm Springs,CA,92262,33.8301,-116.5512
```

- `latitude` and `longitude` are optional — the pipeline will geocode missing coordinates
- Then run: `python main.py --csv your_addresses.csv`

---

## Improving Accuracy

### Quick Wins
1. **Install OpenCV**: `pip install opencv-python-headless` — improves texture/geometry detection
2. **Use zoom level 20**: Already the default, gives best rooftop detail
3. **Filter results**: Start with Grade A+B leads only for initial outreach

### Medium Effort
4. **Add ATTOM data**: Individual property records (year built, owner name) dramatically improve scoring
5. **Manual review loop**: Have someone spend 30 min reviewing the top 50 leads — flag false positives

### Phase 2 Upgrades
6. **Train a custom model**: Use 200-500 labeled images from your actual results to fine-tune
7. **Add Nearmap/EagleView imagery**: Commercial aerial imagery at much higher resolution
8. **Permit data**: County building permits for confirmed roof replacements and solar installs

---

## Troubleshooting

**"No addresses found"** — OSM coverage varies. Try increasing timeout or use `--csv` with your own list.

**"Google API error"** — Check that your API key is valid and that "Maps Static API" is enabled in Google Cloud Console.

**Low detection accuracy** — Make sure you're using zoom level 20. Install OpenCV for better results. Consider switching to deep_learning mode.

**Rate limiting** — Increase `API_DELAY` in config.py. The pipeline respects rate limits by default.

---

## What's Next (Phase 2 Roadmap)

Once you've validated this pipeline works for 92262:

1. **Scale to more ZIP codes** — Just add them to `TARGET_ZIP_CODES`
2. **Add ATTOM integration** — Get individual property records for much better scoring
3. **Build a simple web UI** — Upload ZIP codes, download lead CSVs
4. **Train a custom model** — Use your validated results as training data
5. **Add permit data** — County records for recent roof work and solar permits
6. **Automate refresh** — Run monthly to catch new properties and changes
7. **Add contact enrichment** — Phone/email lookup for direct outreach (Phase 3)

---

## Project Structure

```
solar_lead_pipeline/
├── main.py                        # Run this — orchestrates everything
├── config.py                      # All settings in one place
├── requirements.txt               # Python dependencies
├── README.md                      # You are here
├── modules/
│   ├── address_fetcher.py         # Gets addresses for a ZIP code
│   ├── imagery_fetcher.py         # Downloads satellite tiles
│   ├── solar_detector.py          # CV-based solar panel detection
│   ├── property_enricher.py       # Census + Sunroof + ATTOM data
│   └── lead_scorer.py             # Scoring engine + CSV export
└── output/                        # Generated lead CSVs land here
    ├── leads_92262_20260214.csv
    └── imagery_92262/             # Downloaded satellite tiles
```

---

## License

Built for Bespoke by Design. For internal business use.

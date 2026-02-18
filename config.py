"""
Configuration for Solar Lead Pipeline
======================================
Update these settings before running the pipeline.
"""

# ── ZIP Codes to Process ──────────────────────────────────────────────
TARGET_ZIP_CODES = ["92262"]  # Palm Springs, CA — add more as needed

# ── API Keys (Free Tiers) ────────────────────────────────────────────
# Google Maps Static API — used for satellite imagery tiles
# Get a free key at: https://console.cloud.google.com/apis/credentials
# Free tier: $200/month credit ≈ ~28,000 static map loads
GOOGLE_MAPS_API_KEY = "YOUR_GOOGLE_MAPS_API_KEY_HERE"

# ── Imagery Settings ─────────────────────────────────────────────────
IMAGE_ZOOM = 20          # Zoom level (20 = ~0.15m/pixel, great for rooftop detail)
IMAGE_SIZE = "640x640"   # Pixels per tile
IMAGE_TYPE = "satellite"

# ── Detection Settings ────────────────────────────────────────────────
# Confidence thresholds for solar panel detection
CONFIDENCE_HIGH = 0.80
CONFIDENCE_MEDIUM = 0.50
CONFIDENCE_LOW = 0.25

# Detection mode: "heuristic" (fast, no model needed) or "deep_learning" (more accurate)
DETECTION_MODE = "heuristic"

# ── NAIP Imagery (Free Alternative to Google) ─────────────────────────
# NAIP imagery is free from USGS/AWS but lower resolution (~0.6m/pixel)
# Set to True to use NAIP instead of Google Maps
USE_NAIP = False
NAIP_YEAR = 2022  # Most recent available year for CA

# ── Output Settings ──────────────────────────────────────────────────
OUTPUT_DIR = "output"
OUTPUT_FILENAME = "leads_{zip_code}_{date}.csv"

# ── Property Data Enrichment ─────────────────────────────────────────
# If you have an ATTOM API key, enter it here for richer property data
# Otherwise the pipeline uses free Census + county data
ATTOM_API_KEY = ""  # Optional — leave blank to skip

# ── Processing Limits ────────────────────────────────────────────────
# Max addresses to process per ZIP (for testing / cost control)
MAX_ADDRESSES_PER_ZIP = 500  # Set to None for no limit
# Delay between API calls (seconds) — be respectful to free APIs
API_DELAY = 0.5

# ── Lead Scoring Weights ─────────────────────────────────────────────
# Adjust these to prioritize what matters for your clients
SCORING_WEIGHTS = {
    "solar_detected": 30,          # Solar panels found on roof
    "roof_age_15plus": 25,         # Roof likely 15+ years old (needs replacement)
    "high_property_value": 15,     # Higher-value homes = bigger jobs
    "owner_occupied": 20,          # Owner-occupied (not rental)
    "roof_size_large": 10,         # Larger roof = bigger project
}

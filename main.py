#!/usr/bin/env python3
"""
Solar Lead Pipeline — Main Orchestrator
=========================================
Generates scored lead lists for roofers and solar installers
from satellite imagery and public property data.

Usage:
    python main.py                          # Run with config.py settings
    python main.py --zip 92262              # Override ZIP code
    python main.py --zip 92262 --max 100    # Process max 100 addresses
    python main.py --csv addresses.csv      # Use your own address list

Author: Built for Bespoke by Design
Target: Palm Springs, CA (92262) — Phase 1 MVP
"""

import argparse
import json
import os
import sys
from datetime import datetime

# Import pipeline modules
from modules.address_fetcher import fetch_addresses
from modules.imagery_fetcher import fetch_imagery_for_addresses
from modules.solar_detector import run_detection_batch
from modules.property_enricher import enrich_addresses
from modules.lead_scorer import score_all_leads, export_leads_csv

# Import config
import config


def print_banner():
    print("""
╔══════════════════════════════════════════════════════════════╗
║           SOLAR LEAD PIPELINE — Phase 1 MVP                 ║
║           Rooftop Intelligence for Home Services            ║
╠══════════════════════════════════════════════════════════════╣
║  Bespoke by Design                                          ║
║  Target: ZIP {zip_codes}
║  Date: {date}
╚══════════════════════════════════════════════════════════════╝
    """.format(
        zip_codes=", ".join(config.TARGET_ZIP_CODES),
        date=datetime.now().strftime("%Y-%m-%d %H:%M"),
    ))


def run_pipeline(
    zip_codes: list[str] = None,
    max_addresses: int = None,
    csv_path: str = None,
    detection_mode: str = None,
    skip_imagery: bool = False,
    skip_enrichment: bool = False,
):
    """
    Run the full lead generation pipeline.

    Steps:
    1. Fetch addresses for ZIP code(s)
    2. Download satellite imagery for each address
    3. Run solar panel detection on each image
    4. Enrich with property/census data
    5. Score and rank all leads
    6. Export to CSV
    """
    zip_codes = zip_codes or config.TARGET_ZIP_CODES
    max_addresses = max_addresses or config.MAX_ADDRESSES_PER_ZIP
    detection_mode = detection_mode or config.DETECTION_MODE

    print_banner()

    all_leads = []

    for zip_code in zip_codes:
        print(f"\n{'#'*60}")
        print(f"#  PROCESSING ZIP CODE: {zip_code}")
        print(f"{'#'*60}")

        # ── Step 1: Get Addresses ────────────────────────────────────
        print("\n📍 STEP 1: Fetching addresses...")
        addresses = fetch_addresses(
            zip_code=zip_code,
            max_results=max_addresses,
            csv_path=csv_path,
        )

        if not addresses:
            print(f"\n  ⚠ No addresses found for {zip_code}. Skipping.")
            continue

        # ── Step 2: Download Imagery ─────────────────────────────────
        if not skip_imagery:
            print("\n🛰️  STEP 2: Downloading satellite imagery...")
            imagery_dir = os.path.join(config.OUTPUT_DIR, f"imagery_{zip_code}")

            addresses = fetch_imagery_for_addresses(
                addresses=addresses,
                output_dir=imagery_dir,
                google_api_key=config.GOOGLE_MAPS_API_KEY,
                use_naip=config.USE_NAIP,
                naip_year=config.NAIP_YEAR,
                zoom=config.IMAGE_ZOOM,
                delay=config.API_DELAY,
            )
        else:
            print("\n🛰️  STEP 2: Skipping imagery (--skip-imagery flag)")

        # ── Step 3: Run Detection ────────────────────────────────────
        print("\n🔍 STEP 3: Running solar panel detection...")
        addresses = run_detection_batch(
            addresses=addresses,
            mode=detection_mode,
        )

        # ── Step 4: Enrich with Property Data ────────────────────────
        if not skip_enrichment:
            print("\n📊 STEP 4: Enriching with property data...")
            addresses = enrich_addresses(
                addresses=addresses,
                google_api_key=config.GOOGLE_MAPS_API_KEY,
                attom_api_key=config.ATTOM_API_KEY,
            )
        else:
            print("\n📊 STEP 4: Skipping enrichment (--skip-enrichment flag)")

        # ── Step 5: Score Leads ──────────────────────────────────────
        print("\n⭐ STEP 5: Scoring and ranking leads...")
        addresses = score_all_leads(
            addresses=addresses,
            weights=config.SCORING_WEIGHTS,
        )

        all_leads.extend(addresses)

        # ── Step 6: Export ───────────────────────────────────────────
        print("\n💾 STEP 6: Exporting leads...")
        date_str = datetime.now().strftime("%Y%m%d")
        output_filename = config.OUTPUT_FILENAME.format(zip_code=zip_code, date=date_str)
        output_path = os.path.join(config.OUTPUT_DIR, output_filename)

        export_leads_csv(addresses, output_path, zip_code=zip_code)

    # ── Combined export if multiple ZIP codes ────────────────────────
    if len(zip_codes) > 1 and all_leads:
        # Re-sort all leads together
        all_leads.sort(key=lambda x: x.get("primary_score", 0), reverse=True)
        combined_path = os.path.join(
            config.OUTPUT_DIR,
            f"leads_combined_{datetime.now().strftime('%Y%m%d')}.csv",
        )
        export_leads_csv(all_leads, combined_path)

    # ── Final Summary ────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  PIPELINE COMPLETE")
    print(f"{'='*60}")
    print(f"  Total addresses processed: {len(all_leads)}")

    solar_count = sum(1 for a in all_leads if a.get("primary_lead_type") == "solar")
    roofing_count = sum(1 for a in all_leads if a.get("primary_lead_type") == "roofing")
    a_count = sum(1 for a in all_leads if a.get("primary_grade") == "A")
    b_count = sum(1 for a in all_leads if a.get("primary_grade") == "B")

    print(f"  Solar leads:    {solar_count}")
    print(f"  Roofing leads:  {roofing_count}")
    print(f"  Grade A:        {a_count}")
    print(f"  Grade B:        {b_count}")
    print(f"\n  Output: {config.OUTPUT_DIR}/")
    print(f"{'='*60}\n")

    return all_leads


def main():
    parser = argparse.ArgumentParser(
        description="Solar Lead Pipeline — Generate scored leads from satellite imagery"
    )
    parser.add_argument(
        "--zip", "-z",
        nargs="+",
        default=None,
        help="ZIP code(s) to process (default: from config.py)",
    )
    parser.add_argument(
        "--max", "-m",
        type=int,
        default=None,
        help="Max addresses per ZIP code",
    )
    parser.add_argument(
        "--csv",
        default=None,
        help="Path to CSV file with addresses (instead of fetching)",
    )
    parser.add_argument(
        "--mode",
        choices=["heuristic", "deep_learning"],
        default=None,
        help="Detection mode (default: from config.py)",
    )
    parser.add_argument(
        "--skip-imagery",
        action="store_true",
        help="Skip imagery download (reuse existing files)",
    )
    parser.add_argument(
        "--skip-enrichment",
        action="store_true",
        help="Skip property data enrichment",
    )

    args = parser.parse_args()

    run_pipeline(
        zip_codes=args.zip,
        max_addresses=args.max,
        csv_path=args.csv,
        detection_mode=args.mode,
        skip_imagery=args.skip_imagery,
        skip_enrichment=args.skip_enrichment,
    )


if __name__ == "__main__":
    main()

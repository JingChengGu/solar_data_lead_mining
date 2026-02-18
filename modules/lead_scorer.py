"""
Lead Scorer
============
Combines all data signals into a single lead score for sales prioritization.

Produces two lead lists:
1. SOLAR LEADS — Homes with detected solar panels (for solar maintenance/upgrade sales)
2. ROOFING LEADS — Homes with aging roofs, no solar (for roofer sales)

Each lead gets a 0-100 score based on configurable weights.
"""

import csv
import json
import os
from datetime import datetime
from dataclasses import dataclass


def score_lead(addr: dict, weights: dict = None, lead_type: str = "solar") -> dict:
    """
    Calculate a lead score (0-100) based on all available signals.

    Args:
        addr: Address dict with detection results and enrichment data
        weights: Scoring weights dict
        lead_type: "solar" or "roofing"

    Returns:
        Dict with score and breakdown
    """
    if weights is None:
        weights = {
            "solar_detected": 30,
            "roof_age_15plus": 25,
            "high_property_value": 15,
            "owner_occupied": 20,
            "roof_size_large": 10,
        }

    score = 0
    breakdown = {}
    detection = addr.get("detection", {})
    census = addr.get("census_data", {})
    attom = addr.get("attom_data", {})
    sunroof = addr.get("sunroof_data", {})

    # ── Signal 1: Solar Panel Detection ──────────────────────────────
    if lead_type == "solar":
        # For solar leads: solar detected = high value (maintenance/upgrade target)
        if detection.get("solar_detected"):
            confidence = detection.get("confidence", 0)
            pts = weights.get("solar_detected", 30) * confidence
            score += pts
            breakdown["solar_detected"] = round(pts, 1)
        else:
            breakdown["solar_detected"] = 0
    else:
        # For roofing leads: NO solar = opportunity (they haven't invested in roof yet)
        if not detection.get("solar_detected"):
            score += weights.get("solar_detected", 30) * 0.5  # Half weight
            breakdown["no_solar_opportunity"] = weights.get("solar_detected", 30) * 0.5
        else:
            breakdown["no_solar_opportunity"] = 0

    # ── Signal 2: Roof Age ───────────────────────────────────────────
    roof_age = None

    # Try ATTOM first (most accurate)
    year_built = attom.get("year_built")
    if year_built and year_built > 1900:
        roof_age = datetime.now().year - year_built

    # Fall back to Census tract median
    if roof_age is None:
        roof_age = census.get("estimated_roof_age")

    if roof_age is not None:
        if roof_age >= 20:
            pts = weights.get("roof_age_15plus", 25)
            breakdown["roof_age"] = f"{pts} (est. {roof_age} years)"
            score += pts
        elif roof_age >= 15:
            pts = weights.get("roof_age_15plus", 25) * 0.7
            breakdown["roof_age"] = f"{round(pts, 1)} (est. {roof_age} years)"
            score += pts
        elif roof_age >= 10:
            pts = weights.get("roof_age_15plus", 25) * 0.3
            breakdown["roof_age"] = f"{round(pts, 1)} (est. {roof_age} years)"
            score += pts
        else:
            breakdown["roof_age"] = f"0 (est. {roof_age} years — too new)"
    else:
        breakdown["roof_age"] = "0 (unknown)"

    # ── Signal 3: Property Value ─────────────────────────────────────
    home_value = attom.get("sqft") or census.get("median_home_value", 0) or 0

    # Use census median home value as proxy
    if census.get("median_home_value", 0) > 400000:
        pts = weights.get("high_property_value", 15)
        score += pts
        breakdown["property_value"] = f"{pts} (high value area)"
    elif census.get("median_home_value", 0) > 250000:
        pts = weights.get("high_property_value", 15) * 0.6
        score += pts
        breakdown["property_value"] = f"{round(pts, 1)} (mid value area)"
    else:
        breakdown["property_value"] = "0 (lower value area or unknown)"

    # ── Signal 4: Owner Occupied ─────────────────────────────────────
    is_owner = attom.get("owner_occupied")
    owner_rate = census.get("owner_occupied_pct", 0)

    if is_owner:
        pts = weights.get("owner_occupied", 20)
        score += pts
        breakdown["owner_occupied"] = f"{pts} (confirmed owner)"
    elif owner_rate > 70:
        pts = weights.get("owner_occupied", 20) * 0.7
        score += pts
        breakdown["owner_occupied"] = f"{round(pts, 1)} ({owner_rate}% owner-occ. area)"
    elif owner_rate > 50:
        pts = weights.get("owner_occupied", 20) * 0.4
        score += pts
        breakdown["owner_occupied"] = f"{round(pts, 1)} ({owner_rate}% owner-occ. area)"
    else:
        breakdown["owner_occupied"] = "0 (likely rental area)"

    # ── Signal 5: Roof Size / Solar Potential ────────────────────────
    max_panels = sunroof.get("max_panels", 0)
    max_area = sunroof.get("max_area_sqft", 0)

    if max_area > 1500 or max_panels > 30:
        pts = weights.get("roof_size_large", 10)
        score += pts
        breakdown["roof_size"] = f"{pts} (large roof — {max_area} sqft)"
    elif max_area > 800 or max_panels > 15:
        pts = weights.get("roof_size_large", 10) * 0.5
        score += pts
        breakdown["roof_size"] = f"{round(pts, 1)} (medium roof)"
    else:
        breakdown["roof_size"] = "0 (small or unknown)"

    # ── Bonus: Pool detected (higher-value property signal) ──────────
    if detection.get("has_pool"):
        bonus = 5
        score += bonus
        breakdown["pool_bonus"] = bonus

    # ── Penalty: Heavy vegetation (harder roof access) ───────────────
    if detection.get("vegetation_coverage") == "heavy":
        penalty = -5
        score += penalty
        breakdown["vegetation_penalty"] = penalty

    # Clamp score
    score = max(0, min(100, round(score, 1)))

    return {
        "score": score,
        "grade": _score_to_grade(score),
        "breakdown": breakdown,
        "lead_type": lead_type,
    }


def _score_to_grade(score: float) -> str:
    """Convert numeric score to letter grade."""
    if score >= 80:
        return "A"
    elif score >= 65:
        return "B"
    elif score >= 45:
        return "C"
    elif score >= 25:
        return "D"
    else:
        return "F"


def score_all_leads(addresses: list[dict], weights: dict = None) -> list[dict]:
    """
    Score all addresses and separate into solar leads and roofing leads.
    """
    print(f"\n{'='*60}")
    print(f"  SCORING {len(addresses)} LEADS")
    print(f"{'='*60}")

    for addr in addresses:
        detection = addr.get("detection", {})

        # Score as solar lead
        addr["solar_score"] = score_lead(addr, weights, lead_type="solar")

        # Score as roofing lead
        addr["roofing_score"] = score_lead(addr, weights, lead_type="roofing")

        # Determine primary lead type
        if detection.get("solar_detected"):
            addr["primary_lead_type"] = "solar"
            addr["primary_score"] = addr["solar_score"]["score"]
            addr["primary_grade"] = addr["solar_score"]["grade"]
        else:
            addr["primary_lead_type"] = "roofing"
            addr["primary_score"] = addr["roofing_score"]["score"]
            addr["primary_grade"] = addr["roofing_score"]["grade"]

    # Sort by primary score
    addresses.sort(key=lambda x: x.get("primary_score", 0), reverse=True)

    # Print summary
    solar_leads = [a for a in addresses if a.get("primary_lead_type") == "solar"]
    roofing_leads = [a for a in addresses if a.get("primary_lead_type") == "roofing"]

    a_leads = sum(1 for a in addresses if a.get("primary_grade") == "A")
    b_leads = sum(1 for a in addresses if a.get("primary_grade") == "B")
    c_leads = sum(1 for a in addresses if a.get("primary_grade") == "C")

    print(f"\n  Results:")
    print(f"    Solar leads (panels detected):  {len(solar_leads)}")
    print(f"    Roofing leads (no panels):      {len(roofing_leads)}")
    print(f"    Grade A leads (score 80+):      {a_leads}")
    print(f"    Grade B leads (score 65-79):    {b_leads}")
    print(f"    Grade C leads (score 45-64):    {c_leads}")

    return addresses


def export_leads_csv(addresses: list[dict], output_path: str, zip_code: str = "") -> str:
    """
    Export scored leads to a clean CSV file.
    """
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)

    fieldnames = [
        "rank",
        "address",
        "city",
        "state",
        "zip_code",
        "latitude",
        "longitude",
        "lead_type",
        "lead_score",
        "lead_grade",
        "solar_detected",
        "solar_confidence",
        "solar_confidence_label",
        "panel_coverage_pct",
        "roof_material",
        "roof_color",
        "roof_condition",
        "has_pool",
        "vegetation",
        "est_roof_age_years",
        "median_home_value",
        "median_income",
        "owner_occupied_pct",
        "detection_method",
        "data_sources",
    ]

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for rank, addr in enumerate(addresses, 1):
            detection = addr.get("detection", {})
            census = addr.get("census_data", {})
            attom = addr.get("attom_data", {})

            # Determine data sources used
            sources = ["imagery"]
            if census:
                sources.append("census")
            if attom:
                sources.append("attom")
            if addr.get("sunroof_data"):
                sources.append("sunroof")

            writer.writerow({
                "rank": rank,
                "address": addr.get("address", ""),
                "city": addr.get("city", ""),
                "state": addr.get("state", ""),
                "zip_code": addr.get("zip_code", zip_code),
                "latitude": addr.get("latitude", ""),
                "longitude": addr.get("longitude", ""),
                "lead_type": addr.get("primary_lead_type", ""),
                "lead_score": addr.get("primary_score", 0),
                "lead_grade": addr.get("primary_grade", ""),
                "solar_detected": detection.get("solar_detected", ""),
                "solar_confidence": detection.get("confidence", ""),
                "solar_confidence_label": detection.get("confidence_label", ""),
                "panel_coverage_pct": detection.get("panel_coverage_pct", ""),
                "roof_material": detection.get("roof_material_guess", ""),
                "roof_color": detection.get("roof_color_dominant", ""),
                "roof_condition": detection.get("roof_condition_flag", ""),
                "has_pool": detection.get("has_pool", ""),
                "vegetation": detection.get("vegetation_coverage", ""),
                "est_roof_age_years": census.get("estimated_roof_age", ""),
                "median_home_value": census.get("median_home_value", ""),
                "median_income": census.get("median_income", ""),
                "owner_occupied_pct": census.get("owner_occupied_pct", ""),
                "detection_method": detection.get("detection_method", ""),
                "data_sources": "|".join(sources),
            })

    print(f"\n  ✓ Exported {len(addresses)} leads to: {output_path}")
    return output_path


if __name__ == "__main__":
    print("Run scoring from main.py pipeline.")

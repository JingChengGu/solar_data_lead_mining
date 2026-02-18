"""
Property Enricher
=================
Enriches address data with property-level signals from free data sources.

Free sources used:
1. Census ACS — income, demographics, housing age by census tract
2. Zillow/Redfin estimates — property value (via web scraping, optional)
3. County assessor data — tax records, year built, lot size
4. Google Sunroof — solar potential data (free API)

Paid sources (optional):
- ATTOM Data — comprehensive property records
"""

import os
import json
import time
import requests
import csv
from datetime import datetime


def enrich_with_census(addresses: list[dict], delay: float = 0.3) -> list[dict]:
    """
    Add Census tract-level data: median income, housing age, owner-occupancy rate.
    Uses the free Census Geocoder + ACS API. No API key required.
    """
    print("  [Census] Enriching with Census ACS data...")

    # Get census tract for each address using the FCC Area API (faster than Census geocoder)
    for i, addr in enumerate(addresses):
        lat = addr.get("latitude")
        lon = addr.get("longitude")

        if not lat or not lon:
            continue

        try:
            # Use FCC API to get census tract FIPS code from coordinates
            fcc_url = "https://geo.fcc.gov/api/census/block/find"
            params = {"latitude": lat, "longitude": lon, "format": "json", "showall": "false"}
            resp = requests.get(fcc_url, params=params, timeout=15)
            data = resp.json()

            block = data.get("Block", {})
            fips = block.get("FIPS", "")

            if len(fips) >= 11:
                state_fips = fips[:2]
                county_fips = fips[2:5]
                tract_fips = fips[5:11]

                addr["census_state_fips"] = state_fips
                addr["census_county_fips"] = county_fips
                addr["census_tract"] = tract_fips
                addr["census_block"] = fips[11:] if len(fips) > 11 else ""

        except Exception as e:
            pass

        if (i + 1) % 100 == 0:
            print(f"    FIPS lookup: {i+1}/{len(addresses)}")
        time.sleep(delay)

    # Now fetch ACS data for unique census tracts
    unique_tracts = set()
    for addr in addresses:
        tract = addr.get("census_tract")
        state = addr.get("census_state_fips")
        county = addr.get("census_county_fips")
        if tract and state and county:
            unique_tracts.add((state, county, tract))

    print(f"  [Census] Fetching ACS data for {len(unique_tracts)} census tracts...")

    tract_data = {}
    acs_base = "https://api.census.gov/data/2022/acs/acs5"

    for state, county, tract in unique_tracts:
        try:
            # ACS variables:
            # B19013_001E = Median household income
            # B25035_001E = Median year structure built
            # B25003_001E = Total tenure
            # B25003_002E = Owner occupied
            # B25077_001E = Median home value
            params = {
                "get": "B19013_001E,B25035_001E,B25003_001E,B25003_002E,B25077_001E",
                "for": f"tract:{tract}",
                "in": f"state:{state} county:{county}",
            }

            resp = requests.get(acs_base, params=params, timeout=15)

            if resp.status_code == 200:
                data = resp.json()
                if len(data) > 1:
                    header, values = data[0], data[1]
                    row = dict(zip(header, values))

                    median_income = int(row.get("B19013_001E", 0) or 0)
                    median_year_built = int(row.get("B25035_001E", 0) or 0)
                    total_tenure = int(row.get("B25003_001E", 0) or 0)
                    owner_occupied = int(row.get("B25003_002E", 0) or 0)
                    median_home_value = int(row.get("B25077_001E", 0) or 0)

                    owner_occ_rate = (owner_occupied / total_tenure * 100) if total_tenure > 0 else 0

                    tract_data[(state, county, tract)] = {
                        "median_income": median_income,
                        "median_year_built": median_year_built,
                        "owner_occupied_pct": round(owner_occ_rate, 1),
                        "median_home_value": median_home_value,
                        "estimated_roof_age": (
                            datetime.now().year - median_year_built
                            if median_year_built > 1900 else None
                        ),
                    }

        except Exception:
            pass

        time.sleep(delay)

    # Apply tract data to addresses
    enriched = 0
    for addr in addresses:
        key = (
            addr.get("census_state_fips"),
            addr.get("census_county_fips"),
            addr.get("census_tract"),
        )
        if key in tract_data:
            addr["census_data"] = tract_data[key]
            enriched += 1
        else:
            addr["census_data"] = {}

    print(f"  [Census] Enriched {enriched}/{len(addresses)} addresses with ACS data")
    return addresses


def enrich_with_sunroof(addresses: list[dict], api_key: str = None, delay: float = 0.5) -> list[dict]:
    """
    Check Google Project Sunroof for solar potential data.
    Note: The Sunroof API has limited coverage and may not be available.
    This uses the Solar API (part of Google Maps Platform).
    
    Free tier: $300/month credit when first signing up.
    """
    if not api_key or api_key == "YOUR_GOOGLE_MAPS_API_KEY_HERE":
        print("  [Sunroof] Skipping — no Google API key configured")
        return addresses

    print("  [Sunroof] Checking Google Solar API for solar potential...")

    for i, addr in enumerate(addresses):
        lat = addr.get("latitude")
        lon = addr.get("longitude")

        if not lat or not lon:
            continue

        try:
            # Google Solar API (part of Maps Platform)
            url = "https://solar.googleapis.com/v1/buildingInsights:findClosest"
            params = {
                "location.latitude": lat,
                "location.longitude": lon,
                "requiredQuality": "MEDIUM",
                "key": api_key,
            }

            resp = requests.get(url, params=params, timeout=15)

            if resp.status_code == 200:
                data = resp.json()
                solar_potential = data.get("solarPotential", {})

                addr["sunroof_data"] = {
                    "max_panels": solar_potential.get("maxArrayPanelsCount", 0),
                    "max_area_sqft": round(solar_potential.get("maxArrayAreaMeters2", 0) * 10.764, 0),
                    "yearly_energy_kwh": solar_potential.get(
                        "maxSunshineHoursPerYear", 0
                    ),
                    "roof_segments": len(solar_potential.get("roofSegmentStats", [])),
                    "whole_roof_sunshine_hours": solar_potential.get(
                        "wholeroofStats", {}
                    ).get("areaMeters2", 0),
                }
            else:
                addr["sunroof_data"] = {}

        except Exception:
            addr["sunroof_data"] = {}

        if (i + 1) % 50 == 0:
            print(f"    Sunroof: {i+1}/{len(addresses)}")

        time.sleep(delay)

    has_sunroof = sum(1 for a in addresses if a.get("sunroof_data"))
    print(f"  [Sunroof] Got solar potential for {has_sunroof}/{len(addresses)} addresses")
    return addresses


def enrich_with_attom(addresses: list[dict], api_key: str = "", delay: float = 0.3) -> list[dict]:
    """
    Enrich with ATTOM property data (paid API — optional).
    Provides: year built, lot size, bedrooms, bathrooms, owner name, etc.
    
    Get an API key at: https://api.gateway.attomdata.com/
    """
    if not api_key:
        print("  [ATTOM] Skipping — no ATTOM API key configured")
        print("  [ATTOM] (This is optional. Census data provides basic coverage.)")
        return addresses

    print("  [ATTOM] Enriching with ATTOM property data...")

    headers = {"apikey": api_key, "Accept": "application/json"}

    for i, addr in enumerate(addresses):
        try:
            # ATTOM property detail endpoint
            url = "https://api.gateway.attomdata.com/propertyapi/v1.0.0/property/detail"
            params = {
                "address1": addr.get("address", ""),
                "address2": f"{addr.get('city', '')}, {addr.get('state', '')} {addr.get('zip_code', '')}",
            }

            resp = requests.get(url, headers=headers, params=params, timeout=15)

            if resp.status_code == 200:
                data = resp.json()
                prop = data.get("property", [{}])[0] if data.get("property") else {}

                building = prop.get("building", {})
                lot = prop.get("lot", {})
                summary = prop.get("summary", {})

                addr["attom_data"] = {
                    "year_built": building.get("summary", {}).get("yearBuilt"),
                    "bedrooms": building.get("rooms", {}).get("beds"),
                    "bathrooms": building.get("rooms", {}).get("bathsFull"),
                    "sqft": building.get("size", {}).get("livingSize"),
                    "lot_sqft": lot.get("lotSize2"),
                    "roof_type": building.get("construction", {}).get("roofCover"),
                    "property_type": summary.get("propType"),
                    "owner_occupied": summary.get("absenteeInd", "") == "O",
                }
            else:
                addr["attom_data"] = {}

        except Exception:
            addr["attom_data"] = {}

        if (i + 1) % 50 == 0:
            print(f"    ATTOM: {i+1}/{len(addresses)}")

        time.sleep(delay)

    has_attom = sum(1 for a in addresses if a.get("attom_data"))
    print(f"  [ATTOM] Enriched {has_attom}/{len(addresses)} addresses")
    return addresses


def enrich_addresses(
    addresses: list[dict],
    google_api_key: str = None,
    attom_api_key: str = None,
) -> list[dict]:
    """
    Main enrichment pipeline. Runs all available enrichment sources.
    """
    print(f"\n{'='*60}")
    print(f"  ENRICHING PROPERTY DATA FOR {len(addresses)} ADDRESSES")
    print(f"{'='*60}")

    # Always run Census (free)
    addresses = enrich_with_census(addresses)

    # Run Sunroof if Google API key available
    addresses = enrich_with_sunroof(addresses, api_key=google_api_key)

    # Run ATTOM if API key available
    addresses = enrich_with_attom(addresses, api_key=attom_api_key)

    print(f"\n  ✓ Property enrichment complete")
    return addresses


if __name__ == "__main__":
    print("Run enrichment from main.py pipeline.")

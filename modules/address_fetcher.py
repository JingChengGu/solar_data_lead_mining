"""
Address Fetcher
===============
Retrieves residential addresses for a given ZIP code using free data sources.

Sources (in priority order):
1. OpenStreetMap Overpass API (free, no key needed)
2. Census TIGER/Line geocoding (free, no key needed)  
3. Local CSV file (if you already have address data)
"""

import csv
import json
import os
import time
import requests
from pathlib import Path


def fetch_addresses_osm(zip_code: str, max_results: int = None) -> list[dict]:
    """
    Fetch residential addresses from OpenStreetMap via Overpass API.
    Free, no API key needed. Good coverage in urban/suburban areas.
    """
    print(f"  [OSM] Querying OpenStreetMap for addresses in {zip_code}...")

    # First, get the ZIP code boundary
    # Overpass query: find all buildings with addresses in the postal code
    query = f"""
    [out:json][timeout:120];
    area["boundary"="postal_code"]["postal_code"="{zip_code}"]->.searchArea;
    (
      way["building"]["addr:housenumber"](area.searchArea);
      relation["building"]["addr:housenumber"](area.searchArea);
    );
    out center body;
    """

    url = "https://overpass-api.de/api/interpreter"
    try:
        response = requests.post(url, data={"data": query}, timeout=180)
        response.raise_for_status()
        data = response.json()
    except requests.exceptions.RequestException as e:
        print(f"  [OSM] Error querying Overpass API: {e}")
        return []

    addresses = []
    for element in data.get("elements", []):
        tags = element.get("tags", {})
        center = element.get("center", {})

        # Skip non-residential buildings
        building_type = tags.get("building", "")
        if building_type in ("commercial", "industrial", "retail", "warehouse", "office"):
            continue

        house_num = tags.get("addr:housenumber", "")
        street = tags.get("addr:street", "")
        city = tags.get("addr:city", "")
        state = tags.get("addr:state", "")

        if house_num and street:
            addr = {
                "address": f"{house_num} {street}",
                "city": city or "",
                "state": state or "CA",
                "zip_code": zip_code,
                "full_address": f"{house_num} {street}, {city}, {state} {zip_code}".strip(", "),
                "latitude": center.get("lat") or element.get("lat"),
                "longitude": center.get("lon") or element.get("lon"),
                "building_type": building_type or "residential",
                "source": "openstreetmap",
            }
            addresses.append(addr)

    if max_results:
        addresses = addresses[:max_results]

    print(f"  [OSM] Found {len(addresses)} residential addresses")
    return addresses


def fetch_addresses_census(zip_code: str, max_results: int = None) -> list[dict]:
    """
    Fetch address data using US Census TIGER/Line files and geocoding.
    This provides address ranges for street segments in a ZIP code.
    Free, no API key needed.
    """
    print(f"  [Census] Querying Census geocoder for {zip_code}...")

    # Use Census geocoder to get geographic info for the ZIP
    url = "https://geocoding.geo.census.gov/geocoder/geographies/onelineaddress"

    # Census doesn't directly list addresses by ZIP, but we can get ZCTA boundaries
    # and cross-reference with TIGER address ranges
    # For MVP, we'll use the benchmark address search as a starting point

    # Alternative: use the TIGERweb REST API to get address features in the ZCTA
    tiger_url = (
        "https://tigerweb.geo.census.gov/arcgis/rest/services/"
        "TIGERweb/tigerWMS_ACS2023/MapServer/8/query"  # Address ranges layer
    )

    params = {
        "where": f"ZCTA5CE20='{zip_code}' OR ZIPL='{zip_code}' OR ZIPR='{zip_code}'",
        "outFields": "FULLNAME,LFROMHN,LTOHN,RFROMHN,RTOHN,ZIPL,ZIPR,STATE",
        "returnGeometry": "true",
        "f": "json",
        "resultRecordCount": max_results or 500,
        "outSR": "4326",  # WGS84 lat/lon
    }

    try:
        response = requests.get(tiger_url, params=params, timeout=60)
        response.raise_for_status()
        data = response.json()
    except requests.exceptions.RequestException as e:
        print(f"  [Census] Error querying TIGER API: {e}")
        return []

    addresses = []
    features = data.get("features", [])

    for feat in features:
        attrs = feat.get("attributes", {})
        geom = feat.get("geometry", {})

        street = attrs.get("FULLNAME", "")
        from_num = attrs.get("LFROMHN") or attrs.get("RFROMHN")
        to_num = attrs.get("LTOHN") or attrs.get("RTOHN")

        if not street or not from_num:
            continue

        # Get centroid of the line geometry for approximate lat/lon
        paths = geom.get("paths", [[]])
        if paths and paths[0]:
            mid_idx = len(paths[0]) // 2
            lon, lat = paths[0][mid_idx]
        else:
            lat, lon = None, None

        # Generate sample addresses from the range
        try:
            start = int(str(from_num).strip())
            end = int(str(to_num).strip()) if to_num else start + 20
            step = 2  # Even/odd numbering
            for num in range(start, min(end + 1, start + 20), step):
                addr = {
                    "address": f"{num} {street}",
                    "city": "",
                    "state": attrs.get("STATE", "CA"),
                    "zip_code": zip_code,
                    "full_address": f"{num} {street}, {zip_code}",
                    "latitude": lat,
                    "longitude": lon,
                    "building_type": "residential",
                    "source": "census_tiger",
                }
                addresses.append(addr)
        except (ValueError, TypeError):
            continue

    if max_results:
        addresses = addresses[:max_results]

    print(f"  [Census] Generated {len(addresses)} addresses from TIGER ranges")
    return addresses


def load_addresses_from_csv(filepath: str) -> list[dict]:
    """
    Load addresses from a local CSV file.
    Expected columns: address, city, state, zip_code, latitude, longitude
    (latitude/longitude are optional — will be geocoded if missing)
    """
    print(f"  [CSV] Loading addresses from {filepath}...")
    addresses = []

    with open(filepath, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            addr = {
                "address": row.get("address", ""),
                "city": row.get("city", ""),
                "state": row.get("state", ""),
                "zip_code": row.get("zip_code", ""),
                "full_address": f"{row.get('address', '')}, {row.get('city', '')}, {row.get('state', '')} {row.get('zip_code', '')}",
                "latitude": float(row["latitude"]) if row.get("latitude") else None,
                "longitude": float(row["longitude"]) if row.get("longitude") else None,
                "building_type": row.get("building_type", "residential"),
                "source": "csv_import",
            }
            addresses.append(addr)

    print(f"  [CSV] Loaded {len(addresses)} addresses")
    return addresses


def geocode_address(address: str) -> tuple:
    """
    Geocode a single address using the free Census geocoder.
    Returns (latitude, longitude) or (None, None) on failure.
    """
    url = "https://geocoding.geo.census.gov/geocoder/locations/onelineaddress"
    params = {
        "address": address,
        "benchmark": "Public_AR_Current",
        "format": "json",
    }

    try:
        response = requests.get(url, params=params, timeout=30)
        data = response.json()
        matches = data.get("result", {}).get("addressMatches", [])
        if matches:
            coords = matches[0]["coordinates"]
            return (coords["y"], coords["x"])  # lat, lon
    except Exception:
        pass

    return (None, None)


def geocode_missing(addresses: list[dict], delay: float = 0.5) -> list[dict]:
    """
    Fill in missing lat/lon for addresses that don't have coordinates.
    Uses the free Census geocoder (rate limited, so we add delays).
    """
    missing = [a for a in addresses if not a.get("latitude") or not a.get("longitude")]

    if not missing:
        return addresses

    print(f"  [Geocode] Geocoding {len(missing)} addresses missing coordinates...")

    for i, addr in enumerate(missing):
        lat, lon = geocode_address(addr["full_address"])
        addr["latitude"] = lat
        addr["longitude"] = lon

        if (i + 1) % 50 == 0:
            print(f"    Geocoded {i + 1}/{len(missing)}...")

        time.sleep(delay)

    # Filter out addresses that couldn't be geocoded
    before = len(addresses)
    addresses = [a for a in addresses if a.get("latitude") and a.get("longitude")]
    dropped = before - len(addresses)

    if dropped:
        print(f"  [Geocode] Dropped {dropped} addresses that couldn't be geocoded")

    return addresses


def fetch_addresses(zip_code: str, max_results: int = None, csv_path: str = None) -> list[dict]:
    """
    Main entry point: fetch addresses for a ZIP code.
    Tries OSM first, falls back to Census, or loads from CSV.
    """
    print(f"\n{'='*60}")
    print(f"  FETCHING ADDRESSES FOR ZIP CODE: {zip_code}")
    print(f"{'='*60}")

    # Option 1: Load from CSV if provided
    if csv_path and os.path.exists(csv_path):
        addresses = load_addresses_from_csv(csv_path)
        if addresses:
            addresses = geocode_missing(addresses)
            return addresses

    # Option 2: Try OpenStreetMap
    addresses = fetch_addresses_osm(zip_code, max_results)

    # Option 3: Fall back to Census TIGER
    if not addresses:
        print("  [Fallback] OSM returned no results, trying Census TIGER...")
        addresses = fetch_addresses_census(zip_code, max_results)

    # Geocode any addresses missing coordinates
    addresses = geocode_missing(addresses)

    # Deduplicate by address string
    seen = set()
    unique = []
    for addr in addresses:
        key = addr["address"].lower().strip()
        if key not in seen:
            seen.add(key)
            unique.append(addr)
    addresses = unique

    print(f"\n  ✓ Total unique addresses with coordinates: {len(addresses)}")
    return addresses


if __name__ == "__main__":
    # Quick test
    results = fetch_addresses("92262", max_results=50)
    for r in results[:5]:
        print(f"  {r['full_address']} ({r['latitude']}, {r['longitude']})")

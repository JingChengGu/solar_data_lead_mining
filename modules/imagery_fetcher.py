"""
Imagery Fetcher
================
Downloads satellite/aerial imagery tiles for each address.

Two sources supported:
1. Google Maps Static API (higher res, free tier ~28k/month, needs API key)
2. NAIP via AWS Open Data (free, no key, ~0.6m resolution)
"""

import io
import os
import time
import requests
import numpy as np
from pathlib import Path

try:
    from PIL import Image
except ImportError:
    print("WARNING: Pillow not installed. Run: pip install Pillow")
    Image = None

try:
    import rasterio
    from rasterio.windows import from_bounds
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False


def fetch_google_tile(
    lat: float,
    lon: float,
    api_key: str,
    zoom: int = 20,
    size: str = "640x640",
    save_path: str = None,
) -> str:
    """
    Download a satellite imagery tile from Google Maps Static API.

    Args:
        lat, lon: Coordinates of the address
        api_key: Google Maps API key
        zoom: Zoom level (20 = rooftop detail, ~0.15m/pixel)
        size: Image dimensions in pixels
        save_path: Where to save the image

    Returns:
        Path to saved image file, or None on failure
    """
    url = "https://maps.googleapis.com/maps/api/staticmap"
    params = {
        "center": f"{lat},{lon}",
        "zoom": zoom,
        "size": size,
        "maptype": "satellite",
        "key": api_key,
    }

    try:
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()

        # Check if we got an actual image (not an error page)
        content_type = response.headers.get("content-type", "")
        if "image" not in content_type:
            print(f"    [Google] Got non-image response for ({lat}, {lon})")
            return None

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, "wb") as f:
                f.write(response.content)
            return save_path
        else:
            return response.content

    except requests.exceptions.RequestException as e:
        print(f"    [Google] Error fetching tile: {e}")
        return None


def fetch_naip_tile(
    lat: float,
    lon: float,
    year: int = 2022,
    buffer_meters: float = 50,
    save_path: str = None,
) -> str:
    """
    Download NAIP imagery tile from AWS Open Data (free, no auth).

    NAIP (National Agriculture Imagery Program) provides ~0.6m resolution
    aerial imagery covering the entire continental US. Updated every 2-3 years.

    Args:
        lat, lon: Coordinates
        year: NAIP year (2018, 2020, 2022 available for most of CA)
        buffer_meters: Area around the point to capture (meters)
        save_path: Where to save

    Returns:
        Path to saved image, or None
    """
    if not HAS_RASTERIO:
        print("    [NAIP] rasterio not installed. Run: pip install rasterio")
        print("    [NAIP] Falling back to Google Maps if available.")
        return None

    # NAIP on AWS is organized by state/year
    # The STAC API lets us find the right tile
    stac_url = "https://planetarycomputer.microsoft.com/api/stac/v1/search"

    # Convert buffer from meters to approximate degrees
    buffer_deg = buffer_meters / 111320

    bbox = [
        lon - buffer_deg,
        lat - buffer_deg,
        lon + buffer_deg,
        lat + buffer_deg,
    ]

    params = {
        "collections": ["naip"],
        "bbox": bbox,
        "datetime": f"{year}-01-01/{year}-12-31",
        "limit": 1,
    }

    try:
        response = requests.post(stac_url, json=params, timeout=30)
        response.raise_for_status()
        data = response.json()

        features = data.get("features", [])
        if not features:
            print(f"    [NAIP] No imagery found for ({lat}, {lon}) in {year}")
            return None

        # Get the image URL
        asset_url = features[0]["assets"]["image"]["href"]

        # Use rasterio to read just the area we need (COG = Cloud Optimized GeoTIFF)
        with rasterio.open(asset_url) as src:
            window = from_bounds(bbox[0], bbox[1], bbox[2], bbox[3], src.transform)
            data = src.read(window=window)

            # Convert to RGB image (NAIP has 4 bands: R, G, B, NIR)
            if data.shape[0] >= 3:
                rgb = np.moveaxis(data[:3], 0, -1)
            else:
                rgb = np.moveaxis(data, 0, -1)

            img = Image.fromarray(rgb.astype(np.uint8))

            if save_path:
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                img.save(save_path)
                return save_path
            else:
                return img

    except Exception as e:
        print(f"    [NAIP] Error fetching tile: {e}")
        return None


def fetch_mapbox_tile(
    lat: float,
    lon: float,
    access_token: str = None,
    zoom: int = 18,
    size: str = "640x640",
    save_path: str = None,
) -> str:
    """
    Alternative: Mapbox Static Images API.
    Free tier: 50,000 requests/month.
    Sign up at https://www.mapbox.com/
    """
    if not access_token:
        return None

    w, h = size.split("x")
    url = (
        f"https://api.mapbox.com/styles/v1/mapbox/satellite-v9/static/"
        f"{lon},{lat},{zoom}/{w}x{h}@2x"
        f"?access_token={access_token}"
    )

    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, "wb") as f:
                f.write(response.content)
            return save_path
        else:
            return response.content

    except requests.exceptions.RequestException as e:
        print(f"    [Mapbox] Error: {e}")
        return None


def fetch_imagery_for_addresses(
    addresses: list[dict],
    output_dir: str = "imagery",
    google_api_key: str = None,
    use_naip: bool = False,
    naip_year: int = 2022,
    zoom: int = 20,
    delay: float = 0.5,
) -> list[dict]:
    """
    Download satellite imagery tiles for a list of addresses.

    Args:
        addresses: List of address dicts with latitude/longitude
        output_dir: Directory to save imagery tiles
        google_api_key: Google Maps API key (optional)
        use_naip: Use free NAIP imagery instead of Google
        naip_year: NAIP year to use
        zoom: Google Maps zoom level
        delay: Delay between requests (seconds)

    Returns:
        Updated addresses list with 'image_path' field added
    """
    os.makedirs(output_dir, exist_ok=True)

    total = len(addresses)
    success = 0
    failed = 0

    print(f"\n{'='*60}")
    print(f"  DOWNLOADING IMAGERY FOR {total} ADDRESSES")
    source = "NAIP (free)" if use_naip else "Google Maps Static API"
    print(f"  Source: {source}")
    print(f"{'='*60}")

    for i, addr in enumerate(addresses):
        lat = addr.get("latitude")
        lon = addr.get("longitude")

        if not lat or not lon:
            addr["image_path"] = None
            failed += 1
            continue

        # Create a safe filename from the address
        safe_name = (
            addr["address"]
            .replace(" ", "_")
            .replace("/", "-")
            .replace(".", "")[:60]
        )
        save_path = os.path.join(output_dir, f"{safe_name}.png")

        # Skip if already downloaded
        if os.path.exists(save_path):
            addr["image_path"] = save_path
            success += 1
            continue

        # Try downloading
        result = None

        if use_naip:
            result = fetch_naip_tile(lat, lon, year=naip_year, save_path=save_path)

        if not result and google_api_key and google_api_key != "YOUR_GOOGLE_MAPS_API_KEY_HERE":
            result = fetch_google_tile(
                lat, lon, api_key=google_api_key, zoom=zoom, save_path=save_path
            )

        if result:
            addr["image_path"] = save_path
            success += 1
        else:
            addr["image_path"] = None
            failed += 1

        # Progress update
        if (i + 1) % 25 == 0 or (i + 1) == total:
            print(f"    Progress: {i + 1}/{total} ({success} success, {failed} failed)")

        time.sleep(delay)

    print(f"\n  ✓ Imagery downloaded: {success}/{total} successful")
    if failed:
        print(f"  ✗ Failed: {failed} (missing coordinates or API errors)")

    return addresses


if __name__ == "__main__":
    # Quick test with a known Palm Springs address
    test_addresses = [
        {
            "address": "100 S Palm Canyon Dr",
            "latitude": 33.8234,
            "longitude": -116.5453,
            "image_path": None,
        }
    ]
    # This will only work with a valid API key
    print("Run from main.py with proper config to test imagery fetching.")

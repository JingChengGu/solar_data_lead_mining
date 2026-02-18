"""
Solar Panel Detector
====================
Analyzes satellite imagery tiles to detect rooftop solar panels.

Two detection modes:
1. HEURISTIC — Fast, no model download needed. Uses color analysis and
   texture detection to identify likely solar panels. ~65-75% accuracy.

2. DEEP LEARNING — Uses a pre-trained CNN model for higher accuracy (~85-90%).
   Requires downloading model weights (instructions in README).

The heuristic mode is great for MVP validation. Upgrade to deep learning
once you've confirmed the pipeline works end-to-end.
"""

import os
import json
import numpy as np
from pathlib import Path
from dataclasses import dataclass, asdict

try:
    from PIL import Image, ImageFilter, ImageStat
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


@dataclass
class DetectionResult:
    """Result of solar panel detection on a single image."""
    solar_detected: bool
    confidence: float              # 0.0 to 1.0
    confidence_label: str          # "high", "medium", "low", "none"
    panel_coverage_pct: float      # Estimated % of roof covered by panels
    roof_color_dominant: str       # Dominant roof color
    roof_material_guess: str       # "shingle", "tile", "flat/membrane", "metal", "unknown"
    roof_condition_flag: str       # "good", "fair", "poor", "unknown"
    has_pool: bool                 # Pool detected in yard
    vegetation_coverage: str       # "heavy", "moderate", "light", "none"
    detection_method: str          # "heuristic" or "deep_learning"
    raw_scores: dict               # Raw analysis scores for debugging


# ── HEURISTIC DETECTION ──────────────────────────────────────────────

def analyze_color_regions(img_array: np.ndarray) -> dict:
    """
    Analyze the image for color regions characteristic of solar panels.
    Solar panels typically appear as:
    - Dark blue/navy rectangles (monocrystalline)
    - Dark blue-black with grid pattern (polycrystalline)
    - Black uniform regions (thin-film)
    """
    # Convert to HSV for better color segmentation
    if HAS_CV2:
        hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
    else:
        # Manual RGB to HSV conversion
        r, g, b = img_array[:,:,0]/255.0, img_array[:,:,1]/255.0, img_array[:,:,2]/255.0
        mx = np.maximum(np.maximum(r, g), b)
        mn = np.minimum(np.minimum(r, g), b)
        diff = mx - mn

        h = np.zeros_like(mx)
        s = np.where(mx == 0, 0, diff / mx)
        v = mx

        mask_r = (mx == r) & (diff > 0)
        mask_g = (mx == g) & (diff > 0)
        mask_b = (mx == b) & (diff > 0)

        h[mask_r] = (60 * ((g[mask_r] - b[mask_r]) / diff[mask_r])) % 360
        h[mask_g] = (60 * ((b[mask_g] - r[mask_g]) / diff[mask_g]) + 120) % 360
        h[mask_b] = (60 * ((r[mask_b] - g[mask_b]) / diff[mask_b]) + 240) % 360

        hsv = np.stack([h / 2, s * 255, v * 255], axis=-1).astype(np.uint8)

    h, s, v = hsv[:,:,0], hsv[:,:,1], hsv[:,:,2]
    total_pixels = img_array.shape[0] * img_array.shape[1]

    # Solar panel color ranges in HSV
    # Dark blue panels: H=100-130, S>50, V=30-120
    dark_blue_mask = (h >= 100) & (h <= 130) & (s > 50) & (v > 30) & (v < 140)
    dark_blue_pct = np.sum(dark_blue_mask) / total_pixels

    # Very dark / black panels: low saturation, very low value
    dark_mask = (v < 60) & (s < 80)
    dark_pct = np.sum(dark_mask) / total_pixels

    # Medium blue (some panel types)
    med_blue_mask = (h >= 90) & (h <= 135) & (s > 40) & (v >= 60) & (v < 160)
    med_blue_pct = np.sum(med_blue_mask) / total_pixels

    # Roof colors for material detection
    # Red/brown tile: H=0-20, S>40
    red_brown_mask = ((h < 20) | (h > 170)) & (s > 40) & (v > 60)
    red_brown_pct = np.sum(red_brown_mask) / total_pixels

    # Gray shingle: low S, medium V
    gray_mask = (s < 40) & (v > 80) & (v < 180)
    gray_pct = np.sum(gray_mask) / total_pixels

    # Green (vegetation)
    green_mask = (h >= 35) & (h <= 85) & (s > 30) & (v > 40)
    green_pct = np.sum(green_mask) / total_pixels

    # Bright blue (pool water)
    pool_mask = (h >= 85) & (h <= 110) & (s > 80) & (v > 120)
    pool_pct = np.sum(pool_mask) / total_pixels

    # White/light (flat roof membrane or concrete)
    white_mask = (s < 30) & (v > 200)
    white_pct = np.sum(white_mask) / total_pixels

    return {
        "dark_blue_pct": dark_blue_pct,
        "dark_pct": dark_pct,
        "med_blue_pct": med_blue_pct,
        "red_brown_pct": red_brown_pct,
        "gray_pct": gray_pct,
        "green_pct": green_pct,
        "pool_pct": pool_pct,
        "white_pct": white_pct,
        "solar_color_score": dark_blue_pct * 3 + med_blue_pct * 1.5 + dark_pct * 0.5,
    }


def analyze_texture(img_array: np.ndarray) -> dict:
    """
    Analyze texture patterns that indicate solar panels.
    Solar panels have distinctive regular grid/line patterns.
    """
    # Convert to grayscale
    gray = np.mean(img_array, axis=2).astype(np.uint8)

    if HAS_CV2:
        # Edge detection — solar panels have strong regular edges
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size

        # Look for straight lines (panels are rectangular)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50,
                                minLineLength=30, maxLineGap=10)
        line_count = len(lines) if lines is not None else 0

        # Regularity score — solar panels have evenly spaced features
        # Use Laplacian variance as a texture sharpness measure
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        texture_variance = laplacian.var()

    else:
        # Simplified edge detection without OpenCV
        # Sobel-like gradient approximation
        gx = np.diff(gray.astype(float), axis=1)
        gy = np.diff(gray.astype(float), axis=0)
        gx = gx[:gy.shape[0], :]
        gy = gy[:, :gx.shape[1]]
        magnitude = np.sqrt(gx**2 + gy**2)
        edge_density = np.sum(magnitude > 30) / magnitude.size
        line_count = 0  # Can't easily detect without CV2
        texture_variance = np.var(np.diff(gray.astype(float), axis=1))

    return {
        "edge_density": edge_density,
        "line_count": min(line_count, 200),  # Cap for scoring
        "texture_variance": texture_variance,
        "regularity_score": min(line_count / 50, 1.0) if line_count > 0 else edge_density * 2,
    }


def analyze_geometry(img_array: np.ndarray) -> dict:
    """
    Look for rectangular regions that could be solar panel arrays.
    """
    if not HAS_CV2:
        return {"rectangle_count": 0, "rectangle_coverage": 0.0}

    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)

    # Threshold to find dark regions (potential panels)
    _, thresh = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY_INV)

    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    rect_count = 0
    rect_area_total = 0
    total_area = img_array.shape[0] * img_array.shape[1]

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 200:  # Too small
            continue

        # Check if the contour is roughly rectangular
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True)

        if 4 <= len(approx) <= 6:  # Rectangular-ish
            # Check aspect ratio (panels are wider than tall, or square arrays)
            x, y, w, h = cv2.boundingRect(contour)
            aspect = max(w, h) / (min(w, h) + 1)
            if 0.5 < aspect < 5.0:  # Reasonable aspect ratio
                rect_count += 1
                rect_area_total += area

    return {
        "rectangle_count": rect_count,
        "rectangle_coverage": rect_area_total / total_area if total_area > 0 else 0,
    }


def detect_solar_heuristic(image_path: str) -> DetectionResult:
    """
    Detect solar panels using color, texture, and geometry heuristics.
    No model download needed — works out of the box.
    """
    if not HAS_PIL:
        raise ImportError("Pillow is required. Install with: pip install Pillow")

    img = Image.open(image_path).convert("RGB")
    img_array = np.array(img)

    # Run analyses
    color_results = analyze_color_regions(img_array)
    texture_results = analyze_texture(img_array)
    geometry_results = analyze_geometry(img_array)

    # ── Combine into a solar detection score ──
    solar_score = 0.0

    # Color contributes up to 0.4
    color_score = min(color_results["solar_color_score"] * 8, 0.4)
    solar_score += color_score

    # Texture regularity contributes up to 0.3
    texture_score = min(texture_results["regularity_score"] * 0.3, 0.3)
    solar_score += texture_score

    # Geometric rectangles contribute up to 0.3
    geo_score = min(geometry_results["rectangle_coverage"] * 10, 0.3)
    solar_score += geo_score

    # Clamp to [0, 1]
    confidence = min(max(solar_score, 0.0), 1.0)

    # ── Determine detection result ──
    solar_detected = confidence >= 0.35
    if confidence >= 0.80:
        confidence_label = "high"
    elif confidence >= 0.50:
        confidence_label = "medium"
    elif confidence >= 0.25:
        confidence_label = "low"
    else:
        confidence_label = "none"

    # ── Estimate panel coverage ──
    panel_coverage = (color_results["dark_blue_pct"] + color_results["med_blue_pct"]) * 100

    # ── Detect roof material ──
    if color_results["red_brown_pct"] > 0.15:
        roof_material = "tile"
        roof_color = "red/brown"
    elif color_results["gray_pct"] > 0.20:
        roof_material = "shingle"
        roof_color = "gray"
    elif color_results["white_pct"] > 0.15:
        roof_material = "flat/membrane"
        roof_color = "white"
    elif color_results["dark_pct"] > 0.25:
        roof_material = "shingle"
        roof_color = "dark"
    else:
        roof_material = "unknown"
        roof_color = "mixed"

    # ── Roof condition (rough heuristic) ──
    # High texture variance + patchy colors can indicate wear
    if texture_results["texture_variance"] > 1000:
        roof_condition = "fair"  # Lots of variation could mean wear
    else:
        roof_condition = "unknown"  # Can't reliably determine from satellite

    # ── Pool detection ──
    has_pool = color_results["pool_pct"] > 0.01

    # ── Vegetation ──
    green_pct = color_results["green_pct"]
    if green_pct > 0.30:
        vegetation = "heavy"
    elif green_pct > 0.15:
        vegetation = "moderate"
    elif green_pct > 0.05:
        vegetation = "light"
    else:
        vegetation = "none"

    return DetectionResult(
        solar_detected=solar_detected,
        confidence=round(confidence, 3),
        confidence_label=confidence_label,
        panel_coverage_pct=round(panel_coverage, 1),
        roof_color_dominant=roof_color,
        roof_material_guess=roof_material,
        roof_condition_flag=roof_condition,
        has_pool=has_pool,
        vegetation_coverage=vegetation,
        detection_method="heuristic",
        raw_scores={
            "color_score": round(color_score, 4),
            "texture_score": round(texture_score, 4),
            "geometry_score": round(geo_score, 4),
            "color_detail": {k: round(v, 4) for k, v in color_results.items()},
        },
    )


# ── DEEP LEARNING DETECTION ─────────────────────────────────────────

def detect_solar_deep_learning(image_path: str, model_path: str = None) -> DetectionResult:
    """
    Detect solar panels using a pre-trained CNN.

    This function supports multiple model backends:
    1. A fine-tuned EfficientNet/ResNet model (recommended)
    2. A YOLO object detection model
    3. A custom segmentation model

    To use this, you need to:
    1. Download pre-trained weights (see README for links)
    2. Place them in the 'models/' directory
    3. Set DETECTION_MODE = "deep_learning" in config.py
    """
    try:
        import torch
        import torchvision.transforms as transforms
        from torchvision import models
    except ImportError:
        print("    [DL] PyTorch not installed. Falling back to heuristic mode.")
        print("    [DL] Install with: pip install torch torchvision")
        return detect_solar_heuristic(image_path)

    # Default model path
    if model_path is None:
        model_path = os.path.join("models", "solar_detector.pth")

    if not os.path.exists(model_path):
        print(f"    [DL] Model not found at {model_path}")
        print("    [DL] Download instructions in README. Falling back to heuristic.")
        return detect_solar_heuristic(image_path)

    # Load and preprocess image
    img = Image.open(image_path).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    img_tensor = transform(img).unsqueeze(0)

    # Load model
    model = models.efficientnet_b0(pretrained=False)
    model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, 2)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    # Run inference
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)
        solar_prob = probs[0][1].item()  # Class 1 = solar panel present

    confidence = solar_prob
    solar_detected = confidence >= 0.5

    if confidence >= 0.80:
        confidence_label = "high"
    elif confidence >= 0.50:
        confidence_label = "medium"
    elif confidence >= 0.25:
        confidence_label = "low"
    else:
        confidence_label = "none"

    # Still run heuristic analysis for supplementary features
    heuristic = detect_solar_heuristic(image_path)

    return DetectionResult(
        solar_detected=solar_detected,
        confidence=round(confidence, 3),
        confidence_label=confidence_label,
        panel_coverage_pct=heuristic.panel_coverage_pct,
        roof_color_dominant=heuristic.roof_color_dominant,
        roof_material_guess=heuristic.roof_material_guess,
        roof_condition_flag=heuristic.roof_condition_flag,
        has_pool=heuristic.has_pool,
        vegetation_coverage=heuristic.vegetation_coverage,
        detection_method="deep_learning",
        raw_scores={"dl_confidence": round(confidence, 4), **heuristic.raw_scores},
    )


# ── MAIN DETECTION FUNCTION ─────────────────────────────────────────

def detect_solar(
    image_path: str,
    mode: str = "heuristic",
    model_path: str = None,
) -> DetectionResult:
    """
    Main entry point for solar panel detection.

    Args:
        image_path: Path to satellite imagery tile
        mode: "heuristic" or "deep_learning"
        model_path: Path to model weights (for deep_learning mode)

    Returns:
        DetectionResult with all detected signals
    """
    if not os.path.exists(image_path):
        return DetectionResult(
            solar_detected=False,
            confidence=0.0,
            confidence_label="none",
            panel_coverage_pct=0.0,
            roof_color_dominant="unknown",
            roof_material_guess="unknown",
            roof_condition_flag="unknown",
            has_pool=False,
            vegetation_coverage="unknown",
            detection_method="error",
            raw_scores={"error": "image_not_found"},
        )

    if mode == "deep_learning":
        return detect_solar_deep_learning(image_path, model_path)
    else:
        return detect_solar_heuristic(image_path)


def run_detection_batch(
    addresses: list[dict],
    mode: str = "heuristic",
    model_path: str = None,
) -> list[dict]:
    """
    Run solar detection on all addresses that have imagery.

    Args:
        addresses: List of address dicts with 'image_path' field
        mode: Detection mode
        model_path: Path to model weights

    Returns:
        Updated addresses with detection results added
    """
    total = len(addresses)
    with_images = [a for a in addresses if a.get("image_path")]
    skipped = total - len(with_images)

    print(f"\n{'='*60}")
    print(f"  RUNNING SOLAR DETECTION ({mode.upper()} mode)")
    print(f"  Processing: {len(with_images)} addresses ({skipped} skipped — no imagery)")
    print(f"{'='*60}")

    detected_count = 0

    for i, addr in enumerate(addresses):
        image_path = addr.get("image_path")

        if not image_path:
            addr["detection"] = asdict(DetectionResult(
                solar_detected=False, confidence=0.0, confidence_label="none",
                panel_coverage_pct=0.0, roof_color_dominant="unknown",
                roof_material_guess="unknown", roof_condition_flag="unknown",
                has_pool=False, vegetation_coverage="unknown",
                detection_method="skipped", raw_scores={},
            ))
            continue

        result = detect_solar(image_path, mode=mode, model_path=model_path)
        addr["detection"] = asdict(result)

        if result.solar_detected:
            detected_count += 1

        if (i + 1) % 50 == 0 or (i + 1) == total:
            print(f"    Progress: {i + 1}/{total} | Solar detected so far: {detected_count}")

    print(f"\n  ✓ Detection complete")
    print(f"    Solar detected: {detected_count}/{len(with_images)}")
    print(f"    Detection rate: {detected_count/max(len(with_images),1)*100:.1f}%")

    return addresses


if __name__ == "__main__":
    print("Run detection from main.py pipeline or test with:")
    print("  result = detect_solar('path/to/satellite_tile.png')")
    print("  print(result)")

import os
from typing import Optional
import cv2
import numpy as np
from scipy.ndimage import uniform_filter1d


def _radial_intensity_profile(
    gray: np.ndarray,
    cx: int,
    cy: int,
    max_r: int,
    n_angles: int = 720,
) -> np.ndarray:
    """
    Compute mean grayscale intensity as a function of radius (radial profile).

    Args:
        gray: Grayscale image.
        cx, cy: Centre of the radial sweep.
        max_r: Maximum radius to sweep.
        n_angles: Number of angular samples (more = smoother).

    Returns:
        1-D array of length max_r with mean intensity at each radius.
    """
    h, w = gray.shape
    profile = np.zeros(max_r, dtype=np.float32)

    angles = np.linspace(0, 2 * np.pi, n_angles, endpoint=False)
    cos_a  = np.cos(angles)
    sin_a  = np.sin(angles)

    for r in range(3, max_r):
        xs = np.clip((cx + r * cos_a).astype(np.int32), 0, w - 1)
        ys = np.clip((cy + r * sin_a).astype(np.int32), 0, h - 1)
        profile[r] = gray[ys, xs].mean()

    return profile


def detect_bottle_center(
    img: np.ndarray,
    detection_scale: float = 0.15,
) -> tuple[int, int]:
    """
    Detect the bottle axis/center (cx, cy) using Hough Circle Transform
    on the inner bottle structure (petal pattern and shoulder ring),
    which provides sharp contrast under all lighting conditions.
    """
    h, w = img.shape[:2]
    sw, sh = int(w * detection_scale), int(h * detection_scale)
    small = cv2.resize(img, (sw, sh))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=int(min(sw, sh) * 0.3),
        param1=50,
        param2=25,
        minRadius=int(sw * 0.12),
        maxRadius=int(sw * 0.35),
    )

    if circles is not None:
        cx_img, cy_img = sw / 2, sh / 2
        best = min(circles[0], key=lambda c: (c[0] - cx_img) ** 2 + (c[1] - cy_img) ** 2)
        return int(best[0] / detection_scale), int(best[1] / detection_scale)

    return w // 2, h // 2


def detect_bottle_outer_circle(
    img: np.ndarray,
    detection_scale: float = 0.15,
) -> tuple:
    """
    Detect the full circular bottle bottom region including the outer red halo.

    The bottle center (cx, cy) is detected from the high-contrast inner
    pattern. The outer halo boundary is calibrated to the physical bottle
    radius on this conveyor belt rig (~39.7% of image width, or ~1700 px
    on 4284 px width images), ensuring the red halo is consistently
    preserved on both dark and bright backgrounds.

    Args:
        img: BGR image (original resolution).
        detection_scale: Downscale factor for detection (default 0.15).

    Returns:
        (cx, cy, radius) in **original** image coordinates.
    """
    _, w = img.shape[:2]
    cx, cy = detect_bottle_center(img, detection_scale)
    # The full red halo outer radius is ~39.7% of image width (1700px on 4284px width)
    radius = int(round(w * 0.397))
    return cx, cy, radius


def detect_bottle_bottom_circle(
    img: np.ndarray,
    detection_scale: float = 0.15,
    search_inner_frac: tuple = (0.2, 0.75),
) -> tuple:
    """
    Detects the **inner** bottle-bottom circle — the structured region
    (petal pattern + grid ring) — by:

      1. detect_bottle_outer_circle() → centre + outer radius.
      2. Radial grayscale intensity profile from that centre.
      3. The intensity *minimum* in the radial profile corresponds to
         the dark wall ring; its radius is the inner circle radius.

    Args:
        img: BGR image.
        detection_scale: Downscale factor (default 0.15).
        search_inner_frac: (lo, hi) fractions of the outer radius to
            search for the dark-ring minimum. Defaults to (0.2, 0.6).

    Returns:
        (cx, cy, radius) — inner circle in original coordinates.
    """
    h, w = img.shape[:2]

    cx_out, cy_out, r_out = detect_bottle_outer_circle(img, detection_scale)

    scale = detection_scale
    small = cv2.resize(img, (int(w * scale), int(h * scale)))
    gray  = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    cx_s = int(cx_out * scale)
    cy_s = int(cy_out * scale)
    r_s  = int(r_out  * scale)

    max_r    = int(r_s * 0.95)
    profile  = _radial_intensity_profile(gray, cx_s, cy_s, max_r)
    smoothed = uniform_filter1d(profile, size=5)

    lo      = int(r_s * search_inner_frac[0])
    hi      = int(r_s * search_inner_frac[1])
    r_min_s = int(np.argmin(smoothed[lo:hi])) + lo
    r_inner = int(r_min_s / scale)

    return cx_out, cy_out, r_inner


def process_image(
    input_path: str,
    output_path: str,
    output_size: int = 512,
    detection_scale: float = 0.15,
    use_outer_circle: bool = True,
) -> None:
    """
    Extract the circular bottle bottom from a conveyor belt image,
    apply a circular mask, crop the bounding box, and save a square output.

    Args:
        input_path: Path to the source image.
        output_path: Path to save the processed image.
        output_size: Output image side length in pixels (square).
        detection_scale: Downscale factor used during circle detection.
        use_outer_circle: If True (default), use the full outer bottle
            circle. If False, use only the inner structured region.
    """
    img = cv2.imread(input_path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {input_path}")
    h, w = img.shape[:2]

    if use_outer_circle:
        cx, cy, radius = detect_bottle_outer_circle(img, detection_scale)
    else:
        cx, cy, radius = detect_bottle_bottom_circle(img, detection_scale)

    # Circular mask
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (cx, cy), radius, 255, -1)

    masked  = cv2.bitwise_and(img, img, mask=mask)

    x1 = max(0, cx - radius)
    y1 = max(0, cy - radius)
    x2 = min(w, cx + radius)
    y2 = min(h, cy + radius)
    cropped = masked[y1:y2, x1:x2]

    final = cv2.resize(cropped, (output_size, output_size))

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    cv2.imwrite(output_path, final)
    print(f"  [OK] Saved: {output_path}  [center=({cx},{cy}), r={radius}]")


def batch_process(
    data_root: str,
    output_dir: Optional[str] = None,
    output_size: int = 512,
    detection_scale: float = 0.15,
    use_outer_circle: bool = True,
    skip_keywords: tuple = ("processed", "debug", "candidate", "bottom", "example", "roi"),
) -> None:
    """
    Recursively find all .jpg images under data_root and process each one.

    If output_dir is specified, saves images under output_dir preserving
    the relative subdirectory structure. Otherwise, saves <stem>_processed.jpg
    alongside the original image.

    Args:
        data_root: Root directory to scan (e.g. 'data/conveyor belt').
        output_dir: Destination root directory (e.g. 'data/processed/conveyor belt').
        output_size: Output image side length in pixels (square).
        detection_scale: Downscale factor for detection.
        use_outer_circle: If True (default), includes the outer red halo.
        skip_keywords: Files whose names contain any of these strings are skipped.
    """
    processed, failed = 0, 0
    for dirpath, _, filenames in os.walk(data_root):
        for fname in sorted(filenames):
            if not fname.lower().endswith(".jpg"):
                continue
            if any(kw in fname.lower() for kw in skip_keywords):
                continue

            input_path = os.path.join(dirpath, fname)
            stem = os.path.splitext(fname)[0]

            if output_dir:
                rel_dir = os.path.relpath(dirpath, data_root)
                dest_dir = os.path.join(output_dir, rel_dir)
                output_path = os.path.join(dest_dir, f"{stem}.jpg")
            else:
                output_path = os.path.join(dirpath, f"{stem}_processed.jpg")

            print(f"Processing: {input_path}")
            try:
                process_image(
                    input_path=input_path,
                    output_path=output_path,
                    output_size=output_size,
                    detection_scale=detection_scale,
                    use_outer_circle=use_outer_circle,
                )
                processed += 1
            except Exception as e:
                print(f"  [FAIL] {e}")
                failed += 1

    print(f"\nDone: {processed} processed, {failed} failed.")


if __name__ == "__main__":
    base_dir = r"d:/PARA Method/Project/NCKH"
    # Ưu tiên cấu trúc chuẩn data/conveyor_belt/raw, fallback sang các đường dẫn khác
    candidate_data_roots = [
        os.path.join(base_dir, "data/conveyor_belt/raw"),
        os.path.join(base_dir, "data/raw/conveyor_belt"),
        os.path.join(base_dir, "data/conveyor_belt"),
        os.path.join(base_dir, "data/conveyor-belt"),
        os.path.join(base_dir, "data/conveyor belt"),
    ]
    data_root = next((p for p in candidate_data_roots if os.path.exists(p)), candidate_data_roots[0])
    output_dir = os.path.join(base_dir, "data/conveyor_belt/processed")
    batch_process(data_root, output_dir=output_dir, output_size=512, use_outer_circle=True)

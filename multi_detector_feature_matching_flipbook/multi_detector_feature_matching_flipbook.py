"""
EX8 – Feature Matching, Image Registration & Flip-Book Animation
=================================================================
Objective :
  1. Detect keypoints & descriptors in consecutive image pairs using
     SIFT, ORB, and GFTT (Good Features To Track / Harris corners)
     feature detectors – all available in OpenCV 5.
  2. Match features between pairs using BFMatcher and FLANN.
  3. Estimate a homography (image registration) to geometrically
     align each image onto the reference frame.
  4. Blend / warp consecutive images to form smooth transitions and
     assemble them into a flip-book animation (GIF + MP4).

Workflow :
  Step 1 – Load (or synthetically generate) a sequence of images
  Step 2 – Detect & match features between consecutive pairs
  Step 3 – Compute homographies & register (warp) images
  Step 4 – Visualise match quality (inliers vs outliers)
  Step 5 – Build a smooth flip-book animation (GIF + MP4)
  Step 6 – Save comparison panels & summary statistics

Detectors used (OpenCV 5 compatible):
  SIFT  – Scale-Invariant Feature Transform  (float descriptors, L2)
  ORB   – Oriented FAST and Rotated BRIEF    (binary descriptors, HAMMING)
  GFTT  – Good Features To Track (Harris) +
           ORB descriptors                   (binary descriptors, HAMMING)
"""

import os
import cv2
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")          # off-screen rendering – no GUI needed
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from typing import List, Tuple, Optional
import imageio                  # for GIF output
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────
# 0.  GLOBAL CONFIGURATION
# ─────────────────────────────────────────────────────────

BASE_DIR    = Path(__file__).resolve().parent
INPUT_DIR   = BASE_DIR / "multi_detector_feature_matching_flipbook_input"
OUT_DIR     = BASE_DIR / "multi_detector_feature_matching_flipbook_output"
OUT_DIR.mkdir(exist_ok=True)

# ── Synthetic sequence parameters ────────────────────────
N_FRAMES        = 10          # number of frames in the sequence
FRAME_H, FRAME_W = 480, 640

# ── Feature-detection parameters ─────────────────────────
DETECTORS       = ["SIFT", "ORB", "GFTT"]   # all available in OpenCV 5
RATIO_THRESH    = 0.75        # Lowe's ratio test threshold
MIN_MATCH_COUNT = 10          # minimum good matches for homography
RANSAC_THRESH   = 5.0         # RANSAC reprojection error (pixels)

# ── Animation parameters ──────────────────────────────────
BLEND_STEPS     = 5           # intermediate blend frames between each pair
GIF_DURATION    = 0.1         # seconds per frame in GIF
MP4_FPS         = 10          # frames per second in MP4


# ─────────────────────────────────────────────────────────
# 1.  IMAGE SEQUENCE GENERATOR / LOADER
# ─────────────────────────────────────────────────────────

def create_synthetic_sequence(n: int = N_FRAMES) -> List[np.ndarray]:
    """
    Generate a meaningful sunrise-to-sunset landscape sequence.
    Each frame shows a sun arcing across the sky, sky colour transitioning
    from dawn pink to noon blue to dusk orange, with a static landscape
    (hills, trees, road, house) that provides rich stable keypoints.
    """
    print("\n" + "=" * 60)
    print("STEP 1 – Generating sunrise-to-sunset landscape sequence")
    print("=" * 60)

    frames: List[np.ndarray] = []

    # Sky colour keyframes (BGR), dawn → noon → dusk
    sky_keys = [
        (130,  80, 240),   # dawn pink-orange
        (200, 140,  90),   # early morning
        (255, 200, 140),   # morning
        (255, 230, 180),   # late morning
        (235, 255, 255),   # noon bright
        (200, 210, 255),   # afternoon
        ( 80, 110, 230),   # golden hour
        ( 40,  50, 200),   # dusk
    ]

    def sky_color(t: float):
        segs = len(sky_keys) - 1
        idx  = min(int(t * segs), segs - 1)
        frac = t * segs - idx
        c0, c1 = np.array(sky_keys[idx], float), np.array(sky_keys[idx + 1], float)
        c = c0 * (1 - frac) + c1 * frac
        return tuple(int(v) for v in c.clip(0, 255))

    def draw_tree(img, cx, base_y, h=80):
        tw = max(4, h // 10)
        cv2.rectangle(img, (cx - tw // 2, base_y - h // 3),
                      (cx + tw // 2, base_y), (30, 80, 100), -1)
        cv2.fillPoly(img, [np.array([[cx, base_y - h],
            [cx - h // 2, base_y - h // 3],
            [cx + h // 2, base_y - h // 3]], np.int32)], (20, 140, 40))
        cv2.fillPoly(img, [np.array([[cx, base_y - int(h * 1.3)],
            [cx - h // 3, base_y - h],
            [cx + h // 3, base_y - h]], np.int32)], (25, 160, 50))

    def draw_house(img, lx, ly, w=90, h=70):
        cv2.rectangle(img, (lx, ly), (lx + w, ly + h), (200, 200, 220), -1)
        cv2.rectangle(img, (lx, ly), (lx + w, ly + h), (100, 100, 130), 2)
        roof = np.array([[lx - 5, ly], [lx + w // 2, ly - h // 2],
                         [lx + w + 5, ly]], np.int32)
        cv2.fillPoly(img, [roof], (50, 70, 180))
        cv2.polylines(img, [roof], True, (30, 50, 140), 2)
        dw, dh = 18, 28
        dx = lx + w // 2 - dw // 2
        cv2.rectangle(img, (dx, ly + h - dh), (dx + dw, ly + h), (100, 60, 30), -1)
        cv2.rectangle(img, (lx + 8, ly + 10), (lx + 30, ly + 32), (200, 240, 255), -1)
        cv2.rectangle(img, (lx + 8, ly + 10), (lx + 30, ly + 32), (120, 120, 160), 2)

    W, H = FRAME_W, FRAME_H
    hy   = int(H * 0.62)          # horizon y

    day_labels = ["Dawn", "Morning", "Morning", "Noon",
                  "Noon", "Afternoon", "Evening", "Dusk", "Dusk", "Dusk"]

    for i in range(n):
        t   = i / max(n - 1, 1)
        img = np.zeros((H, W, 3), dtype=np.uint8)

        # Sky gradient top → horizon
        col_top = np.array(sky_color(t), float)
        col_hor = np.clip(col_top * 1.25, 0, 255)
        for row in range(hy):
            frac = row / hy
            c = (col_top * (1 - frac) + col_hor * frac).astype(np.uint8)
            img[row, :] = c

        # Sun (arcs left→right, peaks at noon)
        sx = int(W * (0.05 + 0.90 * t))
        sy = int(hy * 0.70 - hy * 0.55 * np.sin(np.pi * t))
        for g in range(4, 0, -1):
            a = g / 4
            cv2.circle(img, (sx, sy), 32 + g * 8,
                       (int(255 * a), int(220 * a), int(80 * a)), -1)
        cv2.circle(img, (sx, sy), 32, (60, 230, 255), -1)

        # Far hill
        cv2.fillPoly(img, [np.array([
            [0, hy + 20], [int(W*.25), int(hy*.78)], [int(W*.55), int(hy*.84)],
            [int(W*.80), int(hy*.75)], [W, hy + 10], [W, H], [0, H]], np.int32)],
            (60, 140, 50))
        # Near hill
        cv2.fillPoly(img, [np.array([
            [0, hy + 40], [int(W*.15), int(hy*.90)], [int(W*.40), hy],
            [int(W*.65), int(hy*.92)], [W, hy + 30], [W, H], [0, H]], np.int32)],
            (35, 110, 30))
        # Ground
        cv2.rectangle(img, (0, hy + 40), (W, H), (30, 95, 25), -1)

        # Road
        cv2.fillPoly(img, [np.array([
            [W//2-18, hy+40], [W//2+18, hy+40],
            [W//2+130, H],    [W//2-130, H]], np.int32)], (75, 78, 85))
        # Road dashes
        for seg in range(6):
            y1 = hy + 45 + seg * 38;  y2 = y1 + 18
            hw1 = max(2, int(((y1 - hy - 40) / (H - hy - 40)) * 12))
            hw2 = max(2, int(((y2 - hy - 40) / (H - hy - 40)) * 12))
            cv2.fillPoly(img, [np.array([[W//2-hw1, y1], [W//2+hw1, y1],
                [W//2+hw2, y2], [W//2-hw2, y2]], np.int32)], (210, 215, 70))

        # Trees
        for tx, th in [(75, 100), (160, 82), (430, 95), (540, 78), (612, 92)]:
            draw_tree(img, tx, hy + 52, th)

        # House
        draw_house(img, int(W * 0.60), hy - 20, w=90, h=68)

        # Clouds (only visible during day)
        if 0.1 < t < 0.85:
            bright = int(np.clip(235 * (1 - abs(t - 0.45) * 1.5), 140, 235))
            for (cx_, cy_) in [(115, 58), (308, 43), (498, 68)]:
                for dx, dy, cr in [(-20, 5, 22), (0, 0, 28), (20, 5, 22), (10, 12, 18)]:
                    cv2.circle(img, (cx_ + dx, cy_ + dy), cr,
                               (bright, bright, bright), -1)

        # Frame label
        lbl = day_labels[i] if i < len(day_labels) else f"{t:.2f}"
        cv2.putText(img, f"Frame {i:02d}  [{lbl}]",
                    (10, H - 12), cv2.FONT_HERSHEY_SIMPLEX,
                    0.58, (255, 255, 200), 1, cv2.LINE_AA)

        frames.append(img)
        print(f"  Frame {i + 1:02d}/{n} | t={t:.2f} | sun=({sx},{sy}) | {lbl}")

    print(f"\n  Total frames generated : {len(frames)}")
    return frames


def load_or_generate_sequence() -> List[np.ndarray]:
    """
    Try to load *.jpg / *.png images from multi_detector_feature_matching_flipbook_input/ in BASE_DIR.
    If none found, fall back to synthetic generation.
    """
    input_dir = INPUT_DIR
    if input_dir.exists():
        imgs = sorted(list(input_dir.glob("*.jpg")) +
                      list(input_dir.glob("*.png")))
        if len(imgs) >= 3:
            print(f"\n  Found {len(imgs)} real images in {input_dir}")
            frames = []
            for p in imgs[:N_FRAMES]:
                img = cv2.imread(str(p))
                if img is not None:
                    img = cv2.resize(img, (FRAME_W, FRAME_H))
                    frames.append(img)
            if len(frames) >= 3:
                return frames

    return create_synthetic_sequence(N_FRAMES)


# ─────────────────────────────────────────────────────────
# 2.  FEATURE DETECTOR FACTORY
# ─────────────────────────────────────────────────────────

class GFTTWithORBDescriptor:
    """
    Wrapper that uses cv2.GFTTDetector (Harris corners) to find keypoints
    and cv2.ORB to compute binary descriptors at those locations.
    This is a fully OpenCV-5-compatible alternative to AKAZE.
    """
    def __init__(self, max_corners: int = 2000):
        self._gftt = cv2.GFTTDetector_create(
            maxCorners=max_corners, qualityLevel=0.01,
            minDistance=5, blockSize=5, useHarrisDetector=True, k=0.04
        )
        self._orb  = cv2.ORB_create(nfeatures=max_corners)

    def detectAndCompute(self, gray, mask):
        kps = self._gftt.detect(gray, mask)
        if not kps:
            return [], None
        # ORB needs keypoints with size & angle – assign defaults
        for kp in kps:
            kp.size  = 7.0
            kp.angle = -1.0
        kps, descs = self._orb.compute(gray, kps)
        return kps, descs


def get_detector(name: str):
    """Return a feature detector by name (OpenCV 5 compatible)."""
    name = name.upper()
    if name == "SIFT":
        return cv2.SIFT_create()
    elif name == "ORB":
        return cv2.ORB_create(nfeatures=2000)
    elif name == "GFTT":
        return GFTTWithORBDescriptor(max_corners=2000)
    else:
        raise ValueError(f"Unknown detector: {name}")


def get_matcher(detector_name: str, use_flann: bool = False):
    """
    Return an appropriate matcher.
    • SIFT  → FLANN (KDTree)  or  BFMatcher(L2)
    • ORB / GFTT → BFMatcher(HAMMING)   [binary descriptors]
    """
    name = detector_name.upper()
    if name == "SIFT":
        if use_flann:
            index_params  = dict(algorithm=1, trees=5)   # FLANN_INDEX_KDTREE
            search_params = dict(checks=50)
            return cv2.FlannBasedMatcher(index_params, search_params)
        else:
            return cv2.BFMatcher(cv2.NORM_L2)
    else:
        # ORB and GFTT+ORB both use binary BRIEF descriptors
        return cv2.BFMatcher(cv2.NORM_HAMMING)


# ─────────────────────────────────────────────────────────
# 3.  FEATURE DETECTION & MATCHING
# ─────────────────────────────────────────────────────────

def detect_and_match(
    img1: np.ndarray,
    img2: np.ndarray,
    detector_name: str = "SIFT",
    use_flann: bool = False
) -> Tuple[List, List, List, List, np.ndarray, np.ndarray]:
    """
    Detect keypoints & compute descriptors, then match them.

    Returns
    -------
    kp1, kp2     – keypoints for img1, img2
    good_matches – filtered matches passing Lowe's ratio test
    all_matches  – all raw kNN matches (2 neighbours)
    desc1, desc2 – descriptors
    """
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    detector = get_detector(detector_name)
    kp1, desc1 = detector.detectAndCompute(gray1, None)
    kp2, desc2 = detector.detectAndCompute(gray2, None)

    if desc1 is None or desc2 is None or len(kp1) < 2 or len(kp2) < 2:
        return [], [], [], [], desc1, desc2

    matcher = get_matcher(detector_name, use_flann)

    # kNN match – k=2 for Lowe's ratio test
    try:
        raw_matches = matcher.knnMatch(desc1, desc2, k=2)
    except cv2.error:
        return kp1, kp2, [], [], desc1, desc2

    good = []
    for pair in raw_matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < RATIO_THRESH * n.distance:
                good.append(m)

    return kp1, kp2, good, raw_matches, desc1, desc2


# ─────────────────────────────────────────────────────────
# 4.  HOMOGRAPHY & IMAGE REGISTRATION
# ─────────────────────────────────────────────────────────

def compute_homography(
    kp1: List,
    kp2: List,
    good_matches: List
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """
    Compute homography matrix from matched keypoints using RANSAC.

    Returns
    -------
    H      – 3×3 homography (None if too few matches)
    mask   – inlier Boolean mask
    """
    if len(good_matches) < MIN_MATCH_COUNT:
        return None, np.array([])

    src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(src_pts, dst_pts,
                                 cv2.RANSAC, RANSAC_THRESH)
    return H, mask


def register_image(
    src: np.ndarray,
    ref: np.ndarray,
    H: Optional[np.ndarray]
) -> np.ndarray:
    """
    Warp `src` onto the coordinate system of `ref` using homography H.
    Falls back to identity (no warp) if H is None.
    """
    h, w = ref.shape[:2]
    if H is None:
        return cv2.resize(src, (w, h))
    warped = cv2.warpPerspective(src, H, (w, h),
                                 flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REFLECT_101)
    return warped


# ─────────────────────────────────────────────────────────
# 5.  MATCH VISUALISATION
# ─────────────────────────────────────────────────────────

def draw_matches_panel(
    img1: np.ndarray,
    img2: np.ndarray,
    kp1: List,
    kp2: List,
    good_matches: List,
    mask: np.ndarray,
    detector_name: str,
    pair_idx: int
) -> np.ndarray:
    """
    Draw inlier (green) and outlier (red/blue) matches side-by-side.
    Returns a BGR image of the panel.
    Compatible with OpenCV 4 and 5.
    """
    if mask is None or len(mask) == 0:
        mask_arr = np.ones(len(good_matches), dtype=np.uint8)
    else:
        mask_arr = mask.ravel()

    # Build side-by-side canvas manually (version-agnostic)
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    panel_h = max(h1, h2)
    panel   = np.zeros((panel_h, w1 + w2, 3), dtype=np.uint8)
    panel[:h1, :w1]     = img1
    panel[:h2, w1:w1+w2] = img2

    for i, m in enumerate(good_matches):
        pt1 = tuple(map(int, kp1[m.queryIdx].pt))
        pt2 = (int(kp2[m.trainIdx].pt[0]) + w1,
               int(kp2[m.trainIdx].pt[1]))
        color = (0, 220, 0) if mask_arr[i] else (50, 50, 220)
        cv2.line(panel, pt1, pt2, color, 1, cv2.LINE_AA)

    # Draw keypoint circles
    for i, m in enumerate(good_matches):
        pt1 = tuple(map(int, kp1[m.queryIdx].pt))
        pt2 = (int(kp2[m.trainIdx].pt[0]) + w1,
               int(kp2[m.trainIdx].pt[1]))
        color = (0, 220, 0) if mask_arr[i] else (50, 50, 220)
        cv2.circle(panel, pt1, 4, color, 1, cv2.LINE_AA)
        cv2.circle(panel, pt2, 4, color, 1, cv2.LINE_AA)

    n_in  = int(mask_arr.sum())
    n_out = len(good_matches) - n_in
    label = (f"{detector_name}  |  Pair {pair_idx}  |  "
             f"Inliers: {n_in}  Outliers: {n_out}")
    cv2.putText(panel, label, (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2, cv2.LINE_AA)
    return panel


# ─────────────────────────────────────────────────────────
# 6.  MAIN ANALYSIS – ALL DETECTORS, ALL PAIRS
# ─────────────────────────────────────────────────────────

def run_feature_matching_analysis(frames: List[np.ndarray]) -> dict:
    """
    For each detector × each consecutive pair, compute:
      – Number of raw keypoints
      – Number of good matches (after ratio test)
      – Number of inliers (after RANSAC)
      – Homography & registered frame

    Returns a nested dict of results keyed by detector name.
    """
    print("\n" + "=" * 60)
    print("STEP 2 – Feature Detection & Matching Analysis")
    print("=" * 60)

    results = {}           # results[detector][pair_idx] = {...}
    n_pairs = len(frames) - 1

    for det_name in DETECTORS:
        print(f"\n  ── Detector: {det_name} ──")
        results[det_name] = []

        for i in range(n_pairs):
            img1, img2 = frames[i], frames[i + 1]
            use_flann  = (det_name == "SIFT")

            t0 = time.perf_counter()
            kp1, kp2, good, raw, desc1, desc2 = detect_and_match(
                img1, img2, det_name, use_flann
            )
            elapsed = time.perf_counter() - t0

            H, mask = compute_homography(kp1, kp2, good)

            n_kp1    = len(kp1)
            n_kp2    = len(kp2)
            n_good   = len(good)
            n_inlier = int(mask.sum()) if mask is not None and len(mask) > 0 else 0

            print(f"    Pair {i:02d}→{i+1:02d}  "
                  f"kp1={n_kp1:4d}  kp2={n_kp2:4d}  "
                  f"good={n_good:3d}  inliers={n_inlier:3d}  "
                  f"({elapsed*1000:.1f} ms)")

            # Visualise matches and save
            if len(kp1) > 0 and len(kp2) > 0 and len(good) > 0:
                panel = draw_matches_panel(
                    img1, img2, kp1, kp2, good, mask, det_name, i
                )
                panel_path = OUT_DIR / f"multi_detector_feature_matching_flipbook_output_matches_{det_name}_pair{i:02d}.jpg"
                cv2.imwrite(str(panel_path), panel)

            # Registered frame (img1 aligned to img2's coordinates)
            registered = register_image(img1, img2, H)

            results[det_name].append({
                "pair"       : (i, i + 1),
                "kp1"        : n_kp1,
                "kp2"        : n_kp2,
                "good"       : n_good,
                "inliers"    : n_inlier,
                "elapsed_ms" : elapsed * 1000,
                "H"          : H,
                "mask"       : mask,
                "kp1_obj"    : kp1,
                "kp2_obj"    : kp2,
                "good_matches": good,
                "registered" : registered,
            })

    return results


# ─────────────────────────────────────────────────────────
# 7.  KEYPOINT VISUALISATION GRID
# ─────────────────────────────────────────────────────────

def save_keypoint_grid(frames: List[np.ndarray], results: dict):
    """
    Save a matplotlib grid showing detected keypoints on the first
    frame for each detector, along with keypoint count.
    """
    print("\n  Saving keypoint visualisation grid …")

    fig, axes = plt.subplots(1, len(DETECTORS), figsize=(5 * len(DETECTORS), 5))
    fig.suptitle("Keypoints Detected on Frame 0", fontsize=14, fontweight="bold")

    img0 = frames[0]
    gray0 = cv2.cvtColor(img0, cv2.COLOR_BGR2GRAY)

    for ax, det_name in zip(axes, DETECTORS):
        detector = get_detector(det_name)
        kps, _ = detector.detectAndCompute(gray0, None)

        drawn = cv2.drawKeypoints(
            img0, kps, None,
            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
        )
        ax.imshow(cv2.cvtColor(drawn, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{det_name}\n({len(kps)} keypoints)", fontsize=11)
        ax.axis("off")

    plt.tight_layout()
    save_path = OUT_DIR / "multi_detector_feature_matching_flipbook_output_keypoints_comparison.png"
    plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"  Saved → {save_path}")


# ─────────────────────────────────────────────────────────
# 8.  REGISTRATION QUALITY VISUALISATION
# ─────────────────────────────────────────────────────────

def save_registration_panel(frames: List[np.ndarray], results: dict):
    """
    For the best detector (most inliers on average), show a 3-panel
    comparison: original frame N, registered frame N→N+1, frame N+1.
    """
    print("\n  Saving image registration panel …")

    # Pick detector with highest average inlier count
    avg_inliers = {
        d: np.mean([r["inliers"] for r in results[d]])
        for d in DETECTORS
    }
    best_det = max(avg_inliers, key=avg_inliers.get)
    print(f"  Best detector by avg inliers: {best_det} "
          f"({avg_inliers[best_det]:.1f})")

    pair_data = results[best_det][0]   # use first pair for illustration
    i, j      = pair_data["pair"]
    orig      = frames[i]
    ref       = frames[j]
    reg       = pair_data["registered"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    titles = [
        f"Frame {i}  (source)",
        f"Frame {i} → registered onto Frame {j}",
        f"Frame {j}  (reference)",
    ]
    for ax, img, title in zip(axes, [orig, reg, ref], titles):
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=11)
        ax.axis("off")

    fig.suptitle(f"Image Registration  [{best_det}]", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_path = OUT_DIR / "multi_detector_feature_matching_flipbook_output_registration_panel.png"
    plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"  Saved → {save_path}")

    return best_det


# ─────────────────────────────────────────────────────────
# 9.  PERFORMANCE COMPARISON CHARTS
# ─────────────────────────────────────────────────────────

def save_performance_charts(results: dict):
    """
    Plot bar / line charts comparing detector performance across pairs.
    """
    print("\n  Saving performance charts …")

    pair_labels = [f"P{r['pair'][0]}→{r['pair'][1]}"
                   for r in results[DETECTORS[0]]]

    fig = plt.figure(figsize=(16, 10))
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

    colors = {"SIFT": "#4A90D9", "ORB": "#E05C5C", "GFTT": "#5CBF8A"}

    # ── 1. Number of good matches ────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    for det in DETECTORS:
        vals = [r["good"] for r in results[det]]
        ax1.plot(pair_labels, vals, "o-", label=det,
                 color=colors[det], linewidth=2, markersize=6)
    ax1.set_title("Good Matches per Pair (after ratio test)", fontweight="bold")
    ax1.set_ylabel("Count")
    ax1.legend(); ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.tick_params(axis="x", rotation=45)

    # ── 2. Inlier count ─────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    for det in DETECTORS:
        vals = [r["inliers"] for r in results[det]]
        ax2.plot(pair_labels, vals, "s--", label=det,
                 color=colors[det], linewidth=2, markersize=6)
    ax2.set_title("RANSAC Inliers per Pair", fontweight="bold")
    ax2.set_ylabel("Count")
    ax2.legend(); ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.tick_params(axis="x", rotation=45)

    # ── 3. Inlier ratio (inliers / good) ────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    x = np.arange(len(pair_labels))
    w = 0.25
    for k, det in enumerate(DETECTORS):
        ratios = []
        for r in results[det]:
            if r["good"] > 0:
                ratios.append(r["inliers"] / r["good"])
            else:
                ratios.append(0.0)
        ax3.bar(x + k * w, ratios, w, label=det, color=colors[det],
                edgecolor="black", linewidth=0.5)
    ax3.set_title("Inlier Ratio (inliers / good matches)", fontweight="bold")
    ax3.set_ylabel("Ratio")
    ax3.set_xticks(x + w); ax3.set_xticklabels(pair_labels, rotation=45)
    ax3.set_ylim(0, 1.1)
    ax3.legend(); ax3.grid(True, linestyle="--", alpha=0.4, axis="y")

    # ── 4. Speed (ms per pair) ───────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    for det in DETECTORS:
        vals = [r["elapsed_ms"] for r in results[det]]
        ax4.plot(pair_labels, vals, "^-", label=det,
                 color=colors[det], linewidth=2, markersize=6)
    ax4.set_title("Processing Time per Pair (ms)", fontweight="bold")
    ax4.set_ylabel("Time (ms)")
    ax4.legend(); ax4.grid(True, linestyle="--", alpha=0.4)
    ax4.tick_params(axis="x", rotation=45)

    fig.suptitle("EX8 – Feature Matching & Registration Performance", fontsize=15,
                 fontweight="bold", y=1.01)
    save_path = OUT_DIR / "multi_detector_feature_matching_flipbook_output_performance_charts.png"
    plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"  Saved → {save_path}")


# ─────────────────────────────────────────────────────────
# 10.  FLIP-BOOK ANIMATION BUILDER
# ─────────────────────────────────────────────────────────

def blend_frames(
    imgA: np.ndarray,
    imgB: np.ndarray,
    steps: int = BLEND_STEPS
) -> List[np.ndarray]:
    """
    Generate `steps` linearly blended transition frames from A to B.
    """
    blended = []
    for k in range(steps + 1):
        alpha = k / steps
        frame = cv2.addWeighted(imgA, 1.0 - alpha, imgB, alpha, 0)
        blended.append(frame)
    return blended


def build_flipbook_animation(
    frames: List[np.ndarray],
    results: dict,
    best_detector: str
):
    """
    Build a smooth flip-book animation from the registered image sequences.

    Strategy
    --------
    For each consecutive pair (i, i+1):
      1. Warp frame i onto frame i+1 using the best homography.
      2. Insert BLEND_STEPS smooth alpha-blend frames between them.
    The combined sequence is saved as:
      – GIF  (multi_detector_feature_matching_flipbook_output_animation.gif)
      – MP4  (multi_detector_feature_matching_flipbook_output_animation.mp4)
    """
    print("\n" + "=" * 60)
    print("STEP 3 – Building Flip-Book Animation")
    print("=" * 60)

    animation_frames: List[np.ndarray] = []
    det_data = results[best_detector]

    for idx, pair_res in enumerate(det_data):
        i, j = pair_res["pair"]
        H    = pair_res["H"]

        imgA = frames[i]
        imgB = frames[j]

        # Align A onto B's coordinate system
        alignedA = register_image(imgA, imgB, H)

        # Overlay frame number label
        def add_label(img: np.ndarray, txt: str) -> np.ndarray:
            out = img.copy()
            cv2.putText(out, txt, (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 50), 2,
                        cv2.LINE_AA)
            return out

        # Blend from aligned A → B
        transition = blend_frames(alignedA, imgB, BLEND_STEPS)
        for k, blended in enumerate(transition):
            lbl = f"Frame {i} → {j}  (step {k}/{BLEND_STEPS})"
            animation_frames.append(add_label(blended, lbl))

        print(f"  Pair {i}→{j}: {len(transition)} transition frames added")

    # Append the final frame on its own (last frame of sequence)
    animation_frames.append(add_label(frames[-1], f"Frame {len(frames) - 1} (end)"))

    print(f"\n  Total animation frames : {len(animation_frames)}")

    # ── Save as GIF ──────────────────────────────────────────
    print("  Writing GIF …")
    gif_path = OUT_DIR / "multi_detector_feature_matching_flipbook_output_animation.gif"
    try:
        gif_frames_rgb = [
            cv2.cvtColor(cv2.resize(f, (FRAME_W // 2, FRAME_H // 2)),
                         cv2.COLOR_BGR2RGB)
            for f in animation_frames
        ]
        imageio.mimsave(str(gif_path), gif_frames_rgb, duration=GIF_DURATION)
        print(f"  GIF saved → {gif_path}")
    except Exception as e:
        print(f"  (GIF export failed: {e})")

    # ── Save as MP4 ──────────────────────────────────────────
    print("  Writing MP4 …")
    mp4_path = OUT_DIR / "multi_detector_feature_matching_flipbook_output_animation.mp4"
    try:
        writer = cv2.VideoWriter(
            str(mp4_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            MP4_FPS,
            (FRAME_W, FRAME_H)
        )
        for f in animation_frames:
            writer.write(f)
        writer.release()
        print(f"  MP4 saved → {mp4_path}")
    except Exception as e:
        print(f"  (MP4 export failed: {e})")

    # ── Save a contact sheet of all animation frames ─────────
    save_flipbook_contact_sheet(animation_frames)


def save_flipbook_contact_sheet(animation_frames: List[np.ndarray]):
    """Save a grid PNG showing every animation frame (thumbnail size)."""
    print("  Saving flip-book contact sheet …")

    thumb_h, thumb_w = FRAME_H // 4, FRAME_W // 4
    cols = 8
    rows = (len(animation_frames) + cols - 1) // cols

    canvas = np.full(
        (rows * thumb_h, cols * thumb_w, 3), 30, dtype=np.uint8
    )
    for idx, frame in enumerate(animation_frames):
        r, c = divmod(idx, cols)
        thumb = cv2.resize(frame, (thumb_w, thumb_h))
        canvas[r * thumb_h:(r + 1) * thumb_h,
               c * thumb_w:(c + 1) * thumb_w] = thumb

    fig, ax = plt.subplots(figsize=(16, rows * 2.2))
    ax.imshow(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    ax.set_title("Flip-Book Animation – All Frames Contact Sheet",
                 fontsize=14, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    save_path = OUT_DIR / "multi_detector_feature_matching_flipbook_output_contact_sheet.png"
    plt.savefig(str(save_path), dpi=120, bbox_inches="tight")
    plt.close("all")
    print(f"  Contact sheet saved → {save_path}")


# ─────────────────────────────────────────────────────────
# 11.  SUMMARY TABLE
# ─────────────────────────────────────────────────────────

def print_summary(results: dict):
    """Print a nicely formatted summary table to the console."""
    print("\n" + "=" * 60)
    print("STEP 4 – Summary Table")
    print("=" * 60)

    header = (f"{'Detector':<8}  {'Pair':<8}  "
              f"{'KP1':>5}  {'KP2':>5}  "
              f"{'Good':>5}  {'Inliers':>7}  "
              f"{'Ratio':>6}  {'ms':>6}")
    sep = "-" * len(header)
    print(f"\n  {header}")
    print(f"  {sep}")

    for det in DETECTORS:
        for r in results[det]:
            ratio = (r["inliers"] / r["good"] * 100
                     if r["good"] > 0 else 0.0)
            row = (f"  {det:<8}  "
                   f"{str(r['pair']):<8}  "
                   f"{r['kp1']:>5}  {r['kp2']:>5}  "
                   f"{r['good']:>5}  {r['inliers']:>7}  "
                   f"{ratio:>5.1f}%  {r['elapsed_ms']:>6.1f}")
            print(row)
        print(f"  {sep}")

    # Averages
    print(f"\n  {'Detector':<8}  {'Avg Good':>9}  "
          f"{'Avg Inliers':>11}  {'Avg ms':>8}")
    print(f"  {'-'*45}")
    for det in DETECTORS:
        ag  = np.mean([r["good"]       for r in results[det]])
        ai  = np.mean([r["inliers"]    for r in results[det]])
        ams = np.mean([r["elapsed_ms"] for r in results[det]])
        print(f"  {det:<8}  {ag:>9.1f}  {ai:>11.1f}  {ams:>8.1f}")


# ─────────────────────────────────────────────────────────
# 12.  MAIN
# ─────────────────────────────────────────────────────────

def main():
    print("\n" + "★" * 60)
    print("  EX8 – Feature Matching, Image Registration & Flip-Book")
    print("★" * 60)
    print(f"  Output directory : {OUT_DIR}")
    print(f"  Detectors        : {DETECTORS}")
    print(f"  Frames           : {N_FRAMES}")
    print(f"  Blend steps      : {BLEND_STEPS}")

    # ── Step 1: Load / generate image sequence ───────────────
    frames = load_or_generate_sequence()

    # Save the raw sequence as a contact sheet for reference
    print("\n  Saving raw frame contact sheet …")
    fig, axes = plt.subplots(2, (N_FRAMES + 1) // 2,
                             figsize=(3 * ((N_FRAMES + 1) // 2), 6))
    ax_flat = axes.flatten()
    for idx, (ax, frame) in enumerate(zip(ax_flat, frames)):
        ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        ax.set_title(f"Frame {idx}", fontsize=9)
        ax.axis("off")
    for ax in ax_flat[len(frames):]:
        ax.axis("off")
    plt.suptitle("Input Image Sequence", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(str(OUT_DIR / "multi_detector_feature_matching_flipbook_output_input_sequence.png"), dpi=120,
                bbox_inches="tight")
    plt.close("all")
    print(f"  Saved → {OUT_DIR / 'multi_detector_feature_matching_flipbook_output_input_sequence.png'}")

    # ── Step 2: Feature matching analysis ────────────────────
    results = run_feature_matching_analysis(frames)

    # ── Step 3: Keypoint visualisation grid ──────────────────
    print("\n" + "=" * 60)
    print("STEP 3a – Keypoint Visualisation")
    print("=" * 60)
    save_keypoint_grid(frames, results)

    # ── Step 4: Registration panel ───────────────────────────
    print("\n" + "=" * 60)
    print("STEP 3b – Registration Panel")
    print("=" * 60)
    best_det = save_registration_panel(frames, results)

    # ── Step 5: Performance charts ───────────────────────────
    print("\n" + "=" * 60)
    print("STEP 3c – Performance Charts")
    print("=" * 60)
    save_performance_charts(results)

    # ── Step 6: Build flip-book animation ────────────────────
    build_flipbook_animation(frames, results, best_det)

    # ── Step 7: Print summary ────────────────────────────────
    print_summary(results)

    print("\n" + "★" * 60)
    print("  EX8 Complete! All outputs saved to:")
    print(f"  {OUT_DIR}")
    print("\n  Key outputs:")
    print("    multi_detector_feature_matching_flipbook_output_input_sequence.png       – raw frame contact sheet")
    print("    multi_detector_feature_matching_flipbook_output_keypoints_comparison.png – SIFT / ORB / GFTT keypoints")
    print("    multi_detector_feature_matching_flipbook_output_matches_<DET>_pair*.jpg  – match visualisations")
    print("    multi_detector_feature_matching_flipbook_output_registration_panel.png   – source / registered / reference")
    print("    multi_detector_feature_matching_flipbook_output_performance_charts.png   – match & timing comparison")
    print("    multi_detector_feature_matching_flipbook_output_animation.gif            – flip-book animation (GIF)")
    print("    multi_detector_feature_matching_flipbook_output_animation.mp4            – flip-book animation (MP4)")
    print("    multi_detector_feature_matching_flipbook_output_contact_sheet.png        – all animation frames")
    print("★" * 60)


if __name__ == "__main__":
    main()

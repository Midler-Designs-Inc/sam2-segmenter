"""
SAM 2 Automatic Mask Generator — Armor Layer Segmenter
-------------------------------------------------------
prompts.txt = layer names, one per line:
  metal
  straps_buckles
  padding_lining

Usage:
  python segment.py --input /images/input/ --visualize
  python segment.py --input /images/input/helmet.png
"""

import argparse
import sys
import warnings
warnings.filterwarnings("ignore")

import cv2
import numpy as np
import torch
from pathlib import Path
from PIL import Image

ROOT            = Path("/app")
SAM2_DIR        = ROOT / "sam2"
SAM2_CHECKPOINT = SAM2_DIR / "checkpoints" / "sam2_hiera_large.pt"
SAM2_CONFIG_DIR = SAM2_DIR / "sam2" / "configs" / "sam2"
SAM2_CONFIG     = "sam2_hiera_l.yaml"

sys.path.insert(0, str(SAM2_DIR))

PROMPTS_FILE   = Path("/prompts/prompts.txt")
SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}
DEFAULT_LAYER_NAMES = ["metal", "straps_buckles", "padding_lining"]


def load_layer_names():
    if not PROMPTS_FILE.exists():
        return DEFAULT_LAYER_NAMES
    names = []
    with open(PROMPTS_FILE) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                names.append(line.replace(" ", "_"))
    return names if names else DEFAULT_LAYER_NAMES


def load_model(device):
    print("── Loading SAM 2 …")
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from hydra.utils import instantiate
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(SAM2_CONFIG_DIR), job_name="sam2"):
        cfg = compose(config_name=SAM2_CONFIG)

    sam2_model = instantiate(cfg.model, _recursive_=True)
    state = torch.load(str(SAM2_CHECKPOINT), map_location=device)
    sam2_model.load_state_dict(state["model"], strict=False)
    sam2_model = sam2_model.to(device)
    sam2_model.eval()

    mask_generator = SAM2AutomaticMaskGenerator(
        model=sam2_model,
        points_per_side=48,
        pred_iou_thresh=0.75,
        stability_score_thresh=0.85,
        crop_n_layers=2,
        crop_n_points_downscale_factor=2,
        min_mask_region_area=150,
    )
    return mask_generator


def get_mask_features(mask, image_gray, image_hsv, total_px):
    m = mask.astype(bool)
    n = m.sum()
    if n == 0:
        return None

    # Bounding box
    rows = np.any(m, axis=1)
    cols = np.any(m, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    bh = max(rmax - rmin + 1, 1)
    bw = max(cmax - cmin + 1, 1)

    roi_gray = image_gray[rmin:rmax+1, cmin:cmax+1]
    roi_mask = m[rmin:rmax+1, cmin:cmax+1]

    # ── Shape features ──────────────────────────────────────────
    area_frac = n / total_px
    aspect    = min(bh, bw) / max(bh, bw)       # 1=square 0=thin
    fill      = n / (bh * bw)                   # how solid the bbox is
    compactness = (4 * np.pi * n) / (cv2.arcLength(
        cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL,
                         cv2.CHAIN_APPROX_SIMPLE)[0][0], True) ** 2 + 1e-6)

    # ── Texture: Laplacian variance inside mask ──────────────────
    lap = cv2.Laplacian(roi_gray, cv2.CV_64F)
    texture_var = float(lap[roi_mask].var()) if roi_mask.sum() > 0 else 0.0

    # ── Frequency regularity: FFT peak ratio (repeating pattern = padding) ──
    # Quilted diamond pattern creates strong harmonic peaks
    fft = np.fft.fft2(roi_gray.astype(float) * roi_mask)
    fft_mag = np.abs(np.fft.fftshift(fft))
    fft_mag[fft_mag.shape[0]//2, fft_mag.shape[1]//2] = 0  # kill DC
    # Ratio of top-5 peaks to mean: high = regular repeating pattern
    flat = fft_mag.flatten()
    flat.sort()
    top5_mean  = flat[-5:].mean() if len(flat) >= 5 else 0
    total_mean = flat.mean() + 1e-6
    fft_regularity = top5_mean / total_mean

    # ── Edge density inside mask ─────────────────────────────────
    edges = cv2.Canny(roi_gray, 30, 100)
    edge_density = float(edges[roi_mask].mean())   # 0-255 mean edge response

    # ── Brightness & saturation ──────────────────────────────────
    v_vals = image_hsv[:, :, 2][m]
    s_vals = image_hsv[:, :, 1][m]
    v_mean = float(v_vals.mean())
    v_std  = float(v_vals.std())
    s_mean = float(s_vals.mean())

    return {
        "area_frac":      area_frac,
        "aspect":         aspect,
        "fill":           fill,
        "compactness":    compactness,
        "texture_var":    texture_var,
        "fft_regularity": fft_regularity,
        "edge_density":   edge_density,
        "v_mean":         v_mean,
        "v_std":          v_std,
        "s_mean":         s_mean,
    }


def classify_mask(f, n_layers):
    """
    Classify using structural signals rather than colour:

    Metal plates:
      - Large smooth regions (low internal edge density, low texture)
      - High compactness / fill (solid shapes)
      - No repeating pattern

    Straps / buckles:
      - Small area, thin (low aspect) OR small squarish
      - High edge density relative to size (lots of borders)
      - Low FFT regularity

    Padding / lining:
      - Regular repeating texture → high FFT regularity
      - High Laplacian texture variance
      - Medium-large area, squarish
    """
    area  = f["area_frac"]
    asp   = f["aspect"]
    fill  = f["fill"]
    comp  = f["compactness"]
    tex   = f["texture_var"]
    fft_r = f["fft_regularity"]
    ed    = f["edge_density"]
    v     = f["v_mean"]
    vs    = f["v_std"]

    # Normalise helpers
    tex_n  = min(tex  / 400.0, 1.0)
    fft_n  = min(fft_r / 50.0,  1.0)
    ed_n   = min(ed   / 60.0,   1.0)
    area_n = min(area / 0.15,   1.0)

    scores = []

    # ── Metal ──────────────────────────────────────────────────
    metal = (
        area_n        * 2.5   # larger regions
        + fill        * 1.5   # solid fills
        + comp        * 1.0   # compact shapes
        + (1 - tex_n) * 1.5   # smooth surface
        + (1 - ed_n)  * 1.0   # low internal edges
        + (1 - fft_n) * 0.5   # no repeating pattern
    )
    scores.append(metal)

    if n_layers >= 2:
        # ── Straps / Buckles ───────────────────────────────────
        strap = (
            (1 - area_n)  * 2.0   # small
            + (1 - asp)   * 1.5   # thin OR irregular
            + ed_n        * 2.0   # high edge density (lots of borders)
            + (1 - fill)  * 1.0   # irregular fill
            + (1 - fft_n) * 0.5   # no regular pattern
        )
        scores.append(strap)

    if n_layers >= 3:
        # ── Padding / Lining ──────────────────────────────────
        pad = (
            fft_n         * 3.5   # strong repeating pattern (quilting)
            + tex_n       * 2.0   # high texture
            + asp         * 0.5   # squarish
        )
        scores.append(pad)

    while len(scores) < n_layers:
        scores.append(0.0)

    return int(np.argmax(scores))


def remove_background(image_rgb):
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    fg = (gray > 8).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    fg = cv2.erode(fg, kernel, iterations=1)
    return fg.astype(bool)


def segment_image(image_path, layer_names, mask_generator, output_dir, visualize):
    print(f"\n{'═'*60}")
    print(f"  Image : {image_path.name}")
    print(f"  Layers: {layer_names}")
    print(f"{'═'*60}")

    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        print(f"  [ERROR] Could not read: {image_path}")
        return

    image_rgb  = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_hsv  = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV).astype(float)
    image_gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    h, w       = image_bgr.shape[:2]
    total_px   = h * w
    fg_mask    = remove_background(image_rgb)

    print("  Generating masks …")
    with torch.inference_mode():
        masks_data = mask_generator.generate(image_rgb)

    masks_data.sort(key=lambda x: x["area"], reverse=True)
    print(f"  SAM2 found {len(masks_data)} candidates")

    # Filter to foreground only
    fg_masks = []
    for m in masks_data:
        seg = m["segmentation"].astype(bool)
        if (seg & fg_mask).sum() / max(seg.sum(), 1) > 0.5:
            fg_masks.append(seg)

    print(f"  {len(fg_masks)} foreground masks")

    n_layers    = len(layer_names)
    layer_masks = [np.zeros((h, w), dtype=bool) for _ in range(n_layers)]

    for seg in fg_masks:
        features = get_mask_features(seg, image_gray, image_hsv, total_px)
        if features is None:
            continue
        idx = classify_mask(features, n_layers)
        layer_masks[idx] |= seg

    # Sweep unclaimed foreground into metal
    claimed = np.zeros((h, w), dtype=bool)
    for lm in layer_masks:
        claimed |= lm
    unclaimed = fg_mask & ~claimed
    if unclaimed.sum() > 0:
        layer_masks[0] |= unclaimed
        print(f"  Unclaimed → metal: {100.*unclaimed.sum()/total_px:.1f}%")

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = image_path.stem

    for i, (name, lmask) in enumerate(zip(layer_names, layer_masks)):
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[:, :, :3] = image_rgb
        rgba[:, :, 3]  = (lmask * 255).astype(np.uint8)
        out_path = output_dir / f"{stem}_layer{i+1:02d}_{name}.png"
        Image.fromarray(rgba, "RGBA").save(out_path)
        print(f"  ✓ Layer {i+1} ({name}): {100.*lmask.sum()/total_px:.1f}% → {out_path.name}")

    if visualize:
        colors = [(220,80,80),(80,220,80),(80,80,220),
                  (220,220,80),(220,80,220),(80,220,220)]
        vis = image_rgb.copy()
        for i, lmask in enumerate(layer_masks):
            if lmask.sum() == 0:
                continue
            c = colors[i % len(colors)]
            vis[lmask] = (np.array(vis[lmask], float)*0.45 + np.array(c)*0.55).astype(np.uint8)
        vis_path = output_dir / f"{stem}_debug_layers.png"
        Image.fromarray(vis).save(vis_path)
        print(f"  ✓ Debug → {vis_path.name}")

    print(f"  Done — {n_layers} layers")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",     "-i", required=True)
    parser.add_argument("--output",    "-o", default="/images/output")
    parser.add_argument("--layers",    "-l", type=int, default=None)
    parser.add_argument("--visualize", "-v", action="store_true")
    args = parser.parse_args()

    layer_names = load_layer_names()
    if args.layers:
        base = [f"layer{j+1}" for j in range(args.layers)]
        for j in range(min(args.layers, len(layer_names))):
            base[j] = layer_names[j]
        layer_names = base

    print(f"Layers ({len(layer_names)}): {layer_names}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} — {torch.cuda.get_device_name(0)}")

    mask_generator = load_model(device)

    input_path = Path(args.input)
    if input_path.is_dir():
        image_files = sorted(f for f in input_path.iterdir()
                             if f.suffix.lower() in SUPPORTED_EXTS)
        if not image_files:
            print(f"[ERROR] No images in {input_path}"); sys.exit(1)
    elif input_path.is_file():
        image_files = [input_path]
    else:
        print(f"[ERROR] Not found: {input_path}"); sys.exit(1)

    print(f"Found {len(image_files)} image(s).\n")
    output_dir = Path(args.output)
    for img_path in image_files:
        segment_image(img_path, layer_names, mask_generator, output_dir, args.visualize)

    print("\n✅ All done!")


if __name__ == "__main__":
    main()

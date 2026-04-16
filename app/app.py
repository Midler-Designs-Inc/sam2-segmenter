"""
SAM2 Segmenter — Paint All Then Clean
Paint is the mask. Clean only refines the edges.
"""

import base64
import io
import json
import sys
import warnings
warnings.filterwarnings("ignore")

import cv2
import numpy as np
import torch
from pathlib import Path
from PIL import Image
from flask import Flask, jsonify, request, render_template

ROOT            = Path("/app")
SAM2_DIR        = ROOT / "sam2"
SAM2_CHECKPOINT = SAM2_DIR / "checkpoints" / "sam2_hiera_large.pt"
SAM2_CONFIG_DIR = SAM2_DIR / "sam2" / "configs" / "sam2"
SAM2_CONFIG     = "sam2_hiera_l.yaml"
INPUT_DIR       = Path("/images/input")
OUTPUT_DIR      = Path("/images/output")
PAINT_DIR       = Path("/images/paint")
PROMPTS_FILE    = Path("/prompts/prompts.txt")

sys.path.insert(0, str(SAM2_DIR))

app = Flask(__name__, template_folder="templates", static_folder="static")

predictor     = None
current_image = None
current_file  = None
orig_alpha    = None   # original alpha channel from source PNG
layer_names   = []
paint_masks   = {}
clean_masks   = {}
undo_stack    = []
MAX_UNDO      = 50
cleaned       = False

LAYER_COLORS = [
    [220, 80,  80],
    [80,  180, 255],
    [80,  220, 100],
    [255, 200, 50],
    [200, 80,  255],
    [255, 130, 50],
]


def load_layer_names():
    defaults = ["metal", "straps_buckles", "padding_lining"]
    if not PROMPTS_FILE.exists():
        return defaults
    names = []
    with open(PROMPTS_FILE) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                names.append(line.replace(" ", "_"))
    return names if names else defaults


def init_model():
    global predictor
    print("── Loading SAM 2 …")
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from hydra.utils import instantiate
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"   Device: {device}")

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(SAM2_CONFIG_DIR), job_name="sam2"):
        cfg = compose(config_name=SAM2_CONFIG)

    sam2_model = instantiate(cfg.model, _recursive_=True)
    state = torch.load(str(SAM2_CHECKPOINT), map_location=device)
    sam2_model.load_state_dict(state["model"], strict=False)
    sam2_model = sam2_model.to(device)
    sam2_model.eval()

    predictor = SAM2ImagePredictor(sam2_model)
    print("── SAM2 ready")


def remove_background(image_rgb, threshold=12):
    """Return boolean mask of non-background pixels (black bg images)."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    return gray > threshold


def img_to_b64(img_rgb):
    pil = Image.fromarray(img_rgb.astype(np.uint8))
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def build_paint_composite(image_rgb, paint_masks_dict, active_layer):
    vis = image_rgb.copy().astype(float)
    # Mask out transparent areas using original alpha
    if orig_alpha is not None:
        transparent = orig_alpha < 10
        vis[transparent] = [0, 0, 0]
    for idx in range(len(layer_names)):
        mask = paint_masks_dict.get(idx)
        if mask is None or not mask.any():
            continue
        colour = LAYER_COLORS[idx % len(LAYER_COLORS)]
        alpha  = 0.65 if idx == active_layer else 0.45
        vis[mask] = vis[mask] * (1 - alpha) + np.array(colour) * alpha
    return vis.astype(np.uint8)


def build_clean_composite(image_rgb, clean_masks_dict):
    vis = image_rgb.copy().astype(float)
    if orig_alpha is not None:
        transparent = orig_alpha < 10
        vis[transparent] = [0, 0, 0]
    for idx in range(len(layer_names)):
        mask = clean_masks_dict.get(idx)
        if mask is None or not mask.any():
            continue
        colour = LAYER_COLORS[idx % len(LAYER_COLORS)]
        vis[mask] = vis[mask] * 0.35 + np.array(colour) * 0.65
    return vis.astype(np.uint8)


def push_undo(active_layer):
    undo_stack.append({
        "active_layer": active_layer,
        "paint_masks":  {k: v.copy() for k, v in paint_masks.items()},
    })
    if len(undo_stack) > MAX_UNDO:
        undo_stack.pop(0)


def erode_mask(mask, pixels=10):
    """Shrink a mask inward by N pixels."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pixels*2+1, pixels*2+1))
    return cv2.erode(mask.astype(np.uint8), kernel, iterations=1).astype(bool)


def dilate_mask(mask, pixels=10):
    """Expand a mask outward by N pixels."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pixels*2+1, pixels*2+1))
    return cv2.dilate(mask.astype(np.uint8), kernel, iterations=1).astype(bool)


def refine_edges(paint_mask, image_shape, erode_px=12):
    """
    Edge-refinement strategy:
    
    1. Erode the paint mask inward by erode_px — this gives us a 
       guaranteed-interior region (safe foreground points)
    2. Dilate the paint mask outward by erode_px — this gives us the 
       search region for the true edge
    3. Sample foreground points from the eroded interior
    4. Sample background points from just outside the dilated region
    5. Use the dilated bbox as the box prompt
    6. SAM2 finds the true edge between those fg/bg points
    7. The result can only differ from the paint in the border zone —
       the interior is always kept
    """
    h, w = image_shape[:2]

    # Erode inward for safe interior points
    interior = erode_mask(paint_mask, erode_px)
    # Dilate outward for search region
    exterior_search = dilate_mask(paint_mask, erode_px)
    # The border zone is between eroded and dilated
    border_zone = exterior_search & ~interior

    # Sample foreground points from interior
    ys_fg, xs_fg = np.where(interior)
    n_fg = min(20, len(xs_fg))
    if n_fg == 0:
        # Mask too small to erode — use center points of original
        ys_fg, xs_fg = np.where(paint_mask)
        n_fg = min(20, len(xs_fg))

    fg_idx = np.round(np.linspace(0, len(xs_fg)-1, n_fg)).astype(int)
    fg_pts = [[float(xs_fg[i]), float(ys_fg[i])] for i in fg_idx]

    # Sample background points from just outside the dilated mask
    outside = ~exterior_search
    ys_bg, xs_bg = np.where(outside)
    n_bg = min(10, len(xs_bg))
    bg_pts = []
    if n_bg > 0:
        bg_idx = np.round(np.linspace(0, len(xs_bg)-1, n_bg)).astype(int)
        bg_pts = [[float(xs_bg[i]), float(ys_bg[i])] for i in bg_idx]

    all_pts    = fg_pts + bg_pts
    all_labels = [1]*len(fg_pts) + [0]*len(bg_pts)

    if not all_pts:
        return paint_mask

    # Box from dilated region
    rows = np.any(exterior_search, axis=1)
    cols = np.any(exterior_search, axis=0)
    if not rows.any():
        return paint_mask
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    box = np.array([[
        max(0, cmin - 4), max(0, rmin - 4),
        min(w-1, cmax + 4), min(h-1, rmax + 4),
    ]], dtype=float)

    point_coords = np.array(all_pts, dtype=float)
    point_labels = np.array(all_labels, dtype=int)

    with torch.inference_mode():
        masks_out, scores, _ = predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            box=box,
            multimask_output=True,
        )

    # Pick best scoring mask
    best = masks_out[int(np.argmax(scores))].astype(bool)

    # CRITICAL: The result must contain the interior.
    # If SAM2 missed some interior pixels, add them back.
    # We only let SAM2 change the border zone.
    result = best.copy()
    result[interior] = True   # always keep interior
    # Don't let it claim pixels far outside our painted region
    result = result & exterior_search

    return result


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/images")
def list_images():
    exts  = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    files = sorted(f.name for f in INPUT_DIR.iterdir()
                   if f.suffix.lower() in exts) if INPUT_DIR.exists() else []
    PAINT_DIR.mkdir(parents=True, exist_ok=True)
    paints = sorted(f.name for f in PAINT_DIR.iterdir() if f.suffix == ".paint")
    return jsonify({"images": files, "layers": layer_names, "paints": paints})


@app.route("/api/load", methods=["POST"])
def load_image():
    global current_image, current_file, paint_masks, clean_masks, undo_stack, cleaned

    filename = request.json.get("filename")
    path     = INPUT_DIR / filename
    if not path.exists():
        return jsonify({"error": "File not found"}), 404

    img_bgra = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img_bgra is None:
        return jsonify({"error": "Could not read file"}), 404
    if img_bgra.ndim == 3 and img_bgra.shape[2] == 4:
        global orig_alpha
        orig_alpha    = img_bgra[:, :, 3].copy()
        img_bgr       = img_bgra[:, :, :3]
    else:
        img_bgr       = img_bgra
        orig_alpha    = np.ones((img_bgra.shape[0], img_bgra.shape[1]), dtype=np.uint8) * 255
    current_image  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    current_file   = filename
    h, w           = current_image.shape[:2]

    paint_masks = {i: np.zeros((h, w), dtype=bool) for i in range(len(layer_names))}
    clean_masks = {}
    undo_stack  = []
    cleaned     = False

    predictor.set_image(current_image)
    print(f"Loaded & encoded {filename}")

    return jsonify({
        "image_b64": img_to_b64(current_image),
        "width":     w,
        "height":    h,
    })


@app.route("/api/stroke", methods=["POST"])
def stroke():
    global cleaned

    if current_image is None:
        return jsonify({"error": "No image loaded"}), 400

    data       = request.json
    layer_idx  = int(data["layer_idx"])
    points     = data.get("points", [])
    brush_size = int(data.get("brush_size", 20))
    is_erase   = bool(data.get("erase", False))
    active     = int(data.get("active_layer", layer_idx))

    if not points:
        return jsonify({"error": "No points"}), 400

    h, w = current_image.shape[:2]
    push_undo(active)
    cleaned = False

    stroke_canvas = np.zeros((h, w), dtype=np.uint8)
    pts = np.array(points, dtype=np.int32)
    for i in range(len(pts) - 1):
        cv2.line(stroke_canvas, tuple(pts[i]), tuple(pts[i+1]),
                 255, brush_size, cv2.LINE_AA)
    if len(pts) == 1:
        cv2.circle(stroke_canvas, tuple(pts[0]), brush_size // 2, 255, -1)

    stroke_bool = stroke_canvas > 127

    locked = set(int(x) for x in data.get("locked_layers", []))

    # Build a mask of all pixels occupied by locked layers
    # Nothing can be painted into these pixels
    h2, w2 = current_image.shape[:2]
    locked_territory = np.zeros((h2, w2), dtype=bool)
    for i in locked:
        if i in paint_masks and paint_masks[i] is not None:
            locked_territory |= paint_masks[i]

    # The active stroke cannot touch locked territory
    safe_stroke = stroke_bool & ~locked_territory

    if is_erase:
        for i in range(len(layer_names)):
            if i in paint_masks and i not in locked:
                paint_masks[i][safe_stroke] = False
    else:
        for i in range(len(layer_names)):
            if i not in paint_masks:
                paint_masks[i] = np.zeros((h2, w2), dtype=bool)
            if i == layer_idx:
                if i not in locked:
                    paint_masks[i] |= safe_stroke
            else:
                if i not in locked:
                    paint_masks[i][safe_stroke] = False

    composite = build_paint_composite(current_image, paint_masks, active)
    return jsonify({
        "composite_b64":  img_to_b64(composite),
        "undo_remaining": len(undo_stack),
    })


@app.route("/api/clean", methods=["POST"])
def clean():
    global clean_masks, cleaned

    if current_image is None:
        return jsonify({"error": "No image loaded"}), 400

    h, w        = current_image.shape[:2]
    clean_masks = {}
    results     = []

    # Edge refinement — keep at original safe size
    edge_px = max(8, min(20, int(min(h, w) * 0.02)))

    # Build map of pixels painted by OTHER layers — clean result must never claim these
    other_paint = {}
    for layer_idx in range(len(layer_names)):
        combined = np.zeros((h, w), dtype=bool)
        for other_idx, omask in paint_masks.items():
            if other_idx != layer_idx and omask is not None:
                combined |= omask
        other_paint[layer_idx] = combined

    for layer_idx in range(len(layer_names)):
        pmask = paint_masks.get(layer_idx)
        if pmask is None or not pmask.any():
            clean_masks[layer_idx] = np.zeros((h, w), dtype=bool)
            results.append({"layer": layer_names[layer_idx], "px": 0})
            continue

        num_labels, label_img = cv2.connectedComponents(pmask.astype(np.uint8))
        layer_clean = np.zeros((h, w), dtype=bool)

        for label in range(1, num_labels):
            component = (label_img == label).astype(bool)
            if component.sum() < 50:
                layer_clean |= component
                continue
            refined = refine_edges(component, current_image.shape, erode_px=edge_px)
            layer_clean |= refined

        # Hard rule: never bleed into pixels painted by another layer
        layer_clean = layer_clean & ~other_paint[layer_idx]

        clean_masks[layer_idx] = layer_clean
        results.append({
            "layer": layer_names[layer_idx],
            "px":    int(layer_clean.sum()),
        })
        print(f"  Layer {layer_idx} ({layer_names[layer_idx]}): {layer_clean.sum()} px")

    # Resolve any remaining overlaps — lower index wins
    claimed = np.zeros((h, w), dtype=bool)
    for layer_idx in range(len(layer_names)):
        m = clean_masks.get(layer_idx, np.zeros((h, w), dtype=bool))
        clean_masks[layer_idx] = m & ~claimed
        claimed |= clean_masks[layer_idx]

    cleaned = True

    # Copy clean masks back into paint masks so any further
    # painting starts from the cleaned result, not raw strokes
    for k, v in clean_masks.items():
        paint_masks[k] = v.copy()

    composite = build_clean_composite(current_image, clean_masks)
    return jsonify({
        "composite_b64": img_to_b64(composite),
        "results":       results,
    })


@app.route("/api/undo", methods=["POST"])
def undo():
    global paint_masks, cleaned

    if not undo_stack:
        return jsonify({"error": "Nothing to undo"}), 400

    snapshot    = undo_stack.pop()
    paint_masks = snapshot["paint_masks"]
    active      = int(request.json.get("active_layer", snapshot["active_layer"]))
    cleaned     = False

    composite = build_paint_composite(current_image, paint_masks, active)
    return jsonify({
        "composite_b64":  img_to_b64(composite),
        "undo_remaining": len(undo_stack),
    })


@app.route("/api/clear_layer", methods=["POST"])
def clear_layer():
    global cleaned
    layer_idx = int(request.json.get("layer_idx", 0))
    active    = int(request.json.get("active_layer", layer_idx))
    h, w      = current_image.shape[:2]

    push_undo(active)
    paint_masks[layer_idx] = np.zeros((h, w), dtype=bool)
    if layer_idx in clean_masks:
        clean_masks[layer_idx] = np.zeros((h, w), dtype=bool)
    cleaned = False

    composite = build_paint_composite(current_image, paint_masks, active)
    return jsonify({
        "composite_b64":  img_to_b64(composite),
        "undo_remaining": len(undo_stack),
    })


@app.route("/api/save_paint", methods=["POST"])
def save_paint():
    if current_image is None:
        return jsonify({"error": "No image loaded"}), 400

    filename  = request.json.get("filename") or current_file
    save_name = Path(filename).stem + ".paint"
    PAINT_DIR.mkdir(parents=True, exist_ok=True)
    save_path = PAINT_DIR / save_name

    h, w = current_image.shape[:2]
    data = {
        "source_file": current_file,
        "width":       w,
        "height":      h,
        "layer_names": layer_names,
        "masks":       {str(k): v.flatten().tolist() for k, v in paint_masks.items()},
    }
    with open(save_path, "w") as f:
        json.dump(data, f)

    print(f"  Saved paint → {save_path}")
    return jsonify({"saved": save_name})


@app.route("/api/load_paint", methods=["POST"])
def load_paint():
    global paint_masks, clean_masks, undo_stack, cleaned

    paint_name = request.json.get("paint_name")
    paint_path = PAINT_DIR / paint_name
    if not paint_path.exists():
        return jsonify({"error": "Paint file not found"}), 404

    with open(paint_path) as f:
        data = json.load(f)

    h = data["height"]
    w = data["width"]

    if current_image is not None:
        ch, cw = current_image.shape[:2]
        if ch != h or cw != w:
            return jsonify({"error": f"Size mismatch: paint {w}x{h} vs image {cw}x{ch}"}), 400

    paint_masks = {int(k): np.array(v, dtype=bool).reshape(h, w)
                   for k, v in data["masks"].items()}
    clean_masks = {}
    undo_stack  = []
    cleaned     = False

    composite = build_paint_composite(current_image, paint_masks, 0)
    return jsonify({
        "composite_b64":  img_to_b64(composite),
        "undo_remaining": 0,
        "source_file":    data.get("source_file", ""),
    })


@app.route("/api/export", methods=["POST"])
def export_layers():
    if current_image is None:
        return jsonify({"error": "No image loaded"}), 400

    filename  = request.json.get("filename", "output")
    use_clean = bool(request.json.get("use_clean", True))
    h, w      = current_image.shape[:2]
    stem      = Path(filename).stem
    saved     = []

    masks_to_use = clean_masks if (use_clean and clean_masks) else paint_masks
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for i, name in enumerate(layer_names):
        lmask = masks_to_use.get(i, np.zeros((h, w), dtype=bool)).copy()

        # Start from original RGBA — preserves source transparency exactly
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[:, :, :3] = current_image
        rgba[:, :, 3]  = orig_alpha  # original alpha from source PNG
        # Zero out alpha where this layer has no mask
        rgba[:, :, 3][~lmask] = 0
        out_path = OUTPUT_DIR / f"{stem}_layer{i+1:02d}_{name}.png"
        Image.fromarray(rgba, "RGBA").save(out_path)
        saved.append(str(out_path.name))
        print(f"  Saved {out_path.name} ({100.*lmask.sum()/(h*w):.1f}%)")

    return jsonify({"saved": saved})


if __name__ == "__main__":
    layer_names = load_layer_names()
    print(f"Layers: {layer_names}")
    init_model()
    app.run(host="0.0.0.0", port=5000, debug=False)
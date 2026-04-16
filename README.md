# SAM 2 Armor Layer Segmenter

Segments game asset images into separate RGBA PNG layers using
**Meta SAM 2** (masks) + **Grounding DINO** (text-prompt detection).

Runs fully locally on your GPU — no cloud, no API keys.

---

## Requirements

- Docker + Docker Compose
- NVIDIA GPU (RTX 4080 Super or similar) with drivers installed
- NVIDIA Container Toolkit (for GPU passthrough to Docker)

---

## Quick Start

### 1. Build the image
> ⚠️ First build takes 10–20 minutes (downloads models ~4 GB)

```bash
docker compose build
```

### 2. Drop your images in
```
images/
  input/   ← put your PNGs/JPGs here
  output/  ← segmented layers appear here automatically
```

### 3. Run segmentation

**Default armor prompts** (metal / straps+buckles / fabric padding):
```bash
docker compose run sam2-segmenter python3 segment.py --input /images/input/
```

**Single image:**
```bash
docker compose run sam2-segmenter python3 segment.py --input /images/input/helmet.png
```

**Custom prompts** (comma-separated, one layer per prompt):
```bash
docker compose run sam2-segmenter python3 segment.py \
  --input /images/input/helmet.png \
  --prompts "metal visor and faceplate,leather chin straps,rivets and bolts"
```

**Tune detection sensitivity** (default 0.3 — lower = picks up more):
```bash
docker compose run sam2-segmenter python3 segment.py \
  --input /images/input/ \
  --threshold 0.2
```

---

## Output

For each input image `foo.png` with 3 prompts you get:

```
images/output/
  foo_layer01_metal_armor_plates.png
  foo_layer02_leather_straps.png
  foo_layer03_fabric_padding.png
```

All outputs are **RGBA PNGs** — unmasked pixels are fully transparent,
ready to open as layers in Photoshop, GIMP, Krita, etc.

---

## Tips

| Problem | Fix |
|---|---|
| Layer is blank / nothing detected | Lower `--threshold` (try 0.2 or 0.15) |
| Too much bleed into other layers | Raise `--threshold` (try 0.4) |
| Wrong parts picked up | Refine your prompt — be more specific |
| Out of VRAM | Reduce image size before feeding in |

### Example refined prompts for armor assets
```
"dark metal plate armor, chest and shoulders"
"leather belt straps, side buckles, clasps"  
"quilted fabric lining, padded cloth underlayer"
```

---

## Default Prompts

Edit the `DEFAULT_PROMPTS` list at the top of `segment.py` to change
what layers are produced when you don't pass `--prompts`.

```python
DEFAULT_PROMPTS = [
    "metal armor plates and pauldrons",
    "leather straps and buckles and belts",
    "fabric padding and cloth lining and quilted textile",
]
```

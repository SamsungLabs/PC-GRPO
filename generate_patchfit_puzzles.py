#!/usr/bin/env python3
import os, json, random, argparse
from pathlib import Path
from typing import List, Tuple, Dict, Any
import numpy as np
from PIL import Image, ImageOps, ImageDraw, ImageFilter, ImageEnhance, ImageFont

# ========================= Config =========================
SUPPORTED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
JPEG_QUALITY = 95
SEED = 123

LETTERS = ["A", "B", "C", "D", "E", "F", "G", "H"]

# ========================= Fonts & helpers =========================
def load_font(target_px: int = 32):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", target_px)
    except Exception:
        return ImageFont.load_default()

def choose_patch_rect(w: int, h: int, min_frac: float, max_frac: float, force_square: bool) -> Tuple[int,int,int,int]:
    base = min(w, h)
    side_min = max(64, int(base * min_frac))
    side_max = max(side_min + 1, int(base * max_frac))
    for _ in range(50):
        pw = random.randint(side_min, side_max)
        ph = random.randint(side_min, side_max)
        if force_square:
            pw = ph
        ar = pw / max(1, ph)
        if 0.5 <= ar <= 2 and pw < w and ph < h:
            x0 = random.randint(0, w - pw)
            y0 = random.randint(0, h - ph)
            return x0, y0, x0 + pw, y0 + ph
    s = min(side_max, w - 4, h - 4)
    x0 = (w - s)//2; y0 = (h - s)//2
    return x0, y0, x0 + s, y0 + s

def crop_safe(im: Image.Image, box: Tuple[int,int,int,int]) -> Image.Image:
    x0,y0,x1,y1 = map(int, box)
    x0 = max(0, min(im.width-1, x0));  x1 = max(1, min(im.width, x1))
    y0 = max(0, min(im.height-1, y0)); y1 = max(1, min(im.height, y1))
    return im.crop((x0,y0,x1,y1))

def iou(a: Tuple[int,int,int,int], b: Tuple[int,int,int,int]) -> float:
    ax0,ay0,ax1,ay1 = a; bx0,by0,bx1,by1 = b
    ix0, iy0 = max(ax0,bx0), max(ay0,by0)
    ix1, iy1 = min(ax1,bx1), min(ay1,by1)
    iw, ih = max(0, ix1-ix0), max(0, iy1-iy0)
    inter = iw*ih
    aarea = (ax1-ax0)*(ay1-ay0)
    barea = (bx1-bx0)*(by1-by0)
    return inter / (aarea + barea - inter + 1e-6)

def sample_elsewhere_box(w:int, h:int, pw:int, ph:int, avoid:Tuple[int,int,int,int], max_tries:int=100) -> Tuple[int,int,int,int]:
    cand = (0,0,pw,ph)
    for _ in range(max_tries):
        x0 = random.randint(0, max(0, w - pw))
        y0 = random.randint(0, max(0, h - ph))
        cand = (x0, y0, x0+pw, y0+ph)
        if iou(cand, avoid) < 0.05:
            return cand
    return cand

def resize_to(im: Image.Image, size: Tuple[int,int]) -> Image.Image:
    return im.resize(size, Image.BICUBIC)

# ========================= Appearance jitters =========================
def apply_color_jitter(im: Image.Image, strength=1.0) -> Image.Image:
    br = (max(0.2, 0.85 - 0.35*strength), 1.15 + 0.35*strength)
    cr = (max(0.2, 0.85 - 0.45*strength), 1.15 + 0.45*strength)
    sr = (max(0.1, 0.75 - 0.55*strength), 1.25 + 0.55*strength)
    sh = (max(0.3, 0.9  - 0.6 *strength), 1.1  + 0.6 *strength)
    out = ImageEnhance.Brightness(im).enhance(random.uniform(*br))
    out = ImageEnhance.Contrast(out).enhance(random.uniform(*cr))
    out = ImageEnhance.Color(out).enhance(random.uniform(*sr))
    out = ImageEnhance.Sharpness(out).enhance(random.uniform(*sh))
    return out

def apply_gamma(im: Image.Image, strength=1.0) -> Image.Image:
    gmin = max(0.3, 0.7 - 0.4*strength)
    gmax = 1.4 + 0.8*strength
    gamma = random.uniform(gmin, gmax)
    arr = np.asarray(im).astype(np.float32) / 255.0
    arr = np.clip(arr, 0, 1) ** gamma
    arr = (arr * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(arr)

def apply_hsv_shift(im: Image.Image, strength=1.0) -> Image.Image:
    hsv = im.convert("HSV")
    arr = np.asarray(hsv).astype(np.int16)
    hue_shift = int((30 * strength) * 255 / 360.0)
    hs = random.randint(-hue_shift, hue_shift)
    arr[...,0] = (arr[...,0] + hs) % 256
    for ch in (1,2):
        scale = random.uniform(max(0.4, 0.8 - 0.6*strength), 1.2 + 0.8*strength)
        arr[...,ch] = np.clip(arr[...,ch] * scale, 0, 255)
    out = Image.fromarray(arr.astype(np.uint8), mode="HSV").convert("RGB")
    return out

def apply_rgb_shift(im: Image.Image, shift_range=12) -> Image.Image:
    arr = np.asarray(im).astype(np.int16)
    shifts = np.random.randint(-shift_range, shift_range+1, size=(1,1,3))
    arr = np.clip(arr + shifts, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)

def apply_noise(im: Image.Image, std=6.0) -> Image.Image:
    arr = np.asarray(im).astype(np.float32)
    noise = np.random.normal(0, std, size=arr.shape).astype(np.float32)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)

def apply_blur(im: Image.Image, radius=1.2) -> Image.Image:
    return im.filter(ImageFilter.GaussianBlur(radius=radius))

def strong_appearance_jitter(im: Image.Image, strength=1.0) -> Image.Image:
    out = im
    ops = [
        lambda x: apply_color_jitter(x, strength),
        lambda x: apply_hsv_shift(x, strength),
        lambda x: apply_gamma(x, strength),
        lambda x: apply_rgb_shift(x, shift_range=int(10 + 10*strength)),
        lambda x: apply_noise(x, std=4.0 + 10.0*strength) if random.random()<0.35 else x,
        lambda x: apply_blur(x, radius=random.uniform(0.4, 1.6)*strength) if random.random()<0.35 else x,
    ]
    random.shuffle(ops)
    for op in ops:
        out = op(out)
    return out

def mean_abs_diff(a: Image.Image, b: Image.Image) -> float:
    arr_a = np.asarray(a).astype(np.int16)
    arr_b = np.asarray(b).astype(np.int16)
    return float(np.mean(np.abs(arr_a - arr_b)))

# ========================= Decoy builders =========================
def decoy_elsewhere(im: Image.Image, hole_box: Tuple[int,int,int,int], allow_scale=True) -> Image.Image:
    pw = hole_box[2] - hole_box[0]; ph = hole_box[3] - hole_box[1]
    if allow_scale and random.random() < 0.5:
        s = random.uniform(0.85, 1.2)
        sw, sh = max(8, int(pw*s)), max(8, int(ph*s))
        box = sample_elsewhere_box(im.width, im.height, sw, sh, avoid=hole_box)
        patch = crop_safe(im, box)
        return resize_to(patch, (pw, ph))
    else:
        box = sample_elsewhere_box(im.width, im.height, pw, ph, avoid=hole_box)
        return crop_safe(im, box)

def decoy_samecrop_jitter(true_patch: Image.Image, strength=1.0, diff_thresh=3.0, max_tries=5) -> Image.Image:
    for _ in range(max_tries):
        p = strong_appearance_jitter(true_patch, strength=strength)
        if mean_abs_diff(p, true_patch) >= diff_thresh:
            return p
    return p

def decoy_rotated(true_patch: Image.Image, angle: int) -> Image.Image:
    return true_patch.rotate(angle, expand=False, resample=Image.BICUBIC)

def decoy_mirrored(true_patch: Image.Image, mode: str) -> Image.Image:
    if mode == "h":
        return ImageOps.mirror(true_patch)
    elif mode == "v":
        return ImageOps.flip(true_patch)
    else: # "hv"
        return ImageOps.flip(ImageOps.mirror(true_patch))

# ========================= Composition / drawing =========================
def draw_label_on_patch(patch: Image.Image, label: str, org_img_width: int, pad=12) -> Image.Image:
    img = patch.copy()
    d = ImageDraw.Draw(img)
    if org_img_width > 1600:
        target_font_px = max(16, org_img_width//16)
    elif org_img_width > 800:
        target_font_px = max(16, org_img_width//30)
    elif org_img_width > 600:
        target_font_px = max(16, org_img_width//36)
    else:
        target_font_px = 14
    font = load_font(target_px=target_font_px)
    tw, th = d.textbbox((0,0), label, font=font)[2:]
    bw, bh = tw + pad*2, th + pad*2
    d.rounded_rectangle([0, 0, bw, bh], radius=1, fill=(255,255,255), outline=(0,0,0))
    d.text((pad, pad), label, fill=(0,0,0), font=font)
    return img

def compose_canvas(holed: Image.Image, candidates: List[Image.Image], labels: List[str],
                   col_gap=20, grid_gap=20, bg=(255,255,255)) -> Image.Image:
    cand_labeled = [draw_label_on_patch(c, labels[i], org_img_width=holed.width) for i, c in enumerate(candidates)]
    pw, ph = cand_labeled[0].size

    if len(cand_labeled) > 4:
        for i in range(len(cand_labeled)):
            scale = 0.8 if len(cand_labeled) == 6 else 0.88
            new_w = int(pw * scale)
            new_h = int(ph * scale)
            cand_labeled[i] = resize_to(cand_labeled[i], (new_w, new_h))

    pw, ph = cand_labeled[0].size

    right_w = pw*2 + int(grid_gap * 2.8)
    right_h = ph * (len(cand_labeled) // 2) + grid_gap * (len(cand_labeled)//2 -1)

    W = holed.width + col_gap + right_w
    H = max(holed.height, right_h)
    canvas = Image.new("RGB", (W, H), bg)
    y_left = (H - holed.height)//2
    canvas.paste(holed, (0, y_left))
    x_right = holed.width + col_gap
    y_right = (H - right_h)//2
    positions = [
        (x_right + 20,              y_right + 0),
        (x_right + pw + grid_gap+ 20,  y_right + 0),
        (x_right + 20,              y_right + ph + grid_gap),
        (x_right + pw + grid_gap+ 20,  y_right + ph + grid_gap),
        (x_right + 20,              y_right + ph*2 + grid_gap*2),
        (x_right + pw + grid_gap+ 20,  y_right + ph*2 + grid_gap*2),
        (x_right + 20,              y_right + ph*3 + grid_gap*3),
        (x_right + pw + grid_gap+ 20,  y_right + ph*3 + grid_gap*3),
    ]

    positions = positions[:len(cand_labeled)]

    for img, (x,y) in zip(cand_labeled, positions):
        canvas.paste(img, (x,y))
    return canvas

def add_border(img: Image.Image, b: int = 0, color=(230,230,230)) -> Image.Image:
    if b <= 0: return img
    w,h = img.size
    out = Image.new("RGB", (w+2*b, h+2*b), color)
    out.paste(img, (b,b))
    return out

# ========================= Prompt factory =========================
PROMPT = (
    "<image>Your task is to solve a visual puzzle. In the left side of this image, you see a main picture with a rectangular hole carved out from it. In the right side, {Num_patches} candidate patches labeled {Patches_str} are given.\n"
    "Exactly one of these patches is the original unedited patch that matches the hole location in the main image. The others are decoys which are either selected from other parts of the image or they are editted versions (color perturbation, scaled, mirrored, rotated, etc.) of the original.\n"
    "Your task is to find the the patch that matches the hole location. Select the correct letter ({Patches_str}) that corresponds to the correct patch."
)


ALL_MODES = ["classic", "rotation_trap", "mirror_trap", "color_trap", "elsewhere_trap"]

# ========================= Puzzle builders =========================
def build_decoys_classic(im: Image.Image, hole_box, pw, ph, args) -> Tuple[List[Image.Image], Dict[str, Any]]:
    decoys = []
    for _ in range(3):
        if random.random() < args.same_crop_decoy_prob:
            p = decoy_samecrop_jitter(crop_safe(im, hole_box), strength=args.strong_jitter_strength,
                                      diff_thresh=4.0, max_tries=5)
        else:
            p = decoy_elsewhere(im, hole_box, allow_scale=bool(args.allow_scale_decoys))
            if args.allow_noise_blur_for_elsewhere:
                if random.random() < 0.2: p = apply_color_jitter(p, strength=0.5)
                if random.random() < 0.25: p = apply_hsv_shift(p, strength=0.6)
                if random.random() < 0.2: p = apply_gamma(p, strength=0.6)
                if random.random() < 0.2: p = apply_noise(p, std=random.uniform(3.0, 8.0))
                if random.random() < 0.2: p = apply_blur(p, radius=random.uniform(0.4, 1.2))
        decoys.append(resize_to(p, (pw, ph)))
    meta = {"decoy_types": "mix_elsewhere_or_samecrop_jitter"}
    return decoys, meta

def build_decoys_rotation_trap(true_patch: Image.Image) -> Tuple[List[Image.Image], Dict[str, Any]]:
    angles = [90, 180, 270]
    random.shuffle(angles)
    decoy = decoy_rotated(true_patch, angles[0])
    return decoy

def build_decoys_mirror_trap(true_patch: Image.Image) -> Tuple[List[Image.Image], Dict[str, Any]]:
    modes = ["h", "v", "hv"]
    random.shuffle(modes)
    decoy = decoy_mirrored(true_patch, modes[0])
    return decoy

def build_decoys_color_trap(true_patch: Image.Image, strength=1.0) -> Tuple[List[Image.Image], Dict[str, Any]]:
    decoy = decoy_samecrop_jitter(true_patch, strength=strength, diff_thresh=4.0, max_tries=6)
    return decoy

def build_decoys_elsewhere_trap(im: Image.Image, hole_box, pw, ph) -> Tuple[List[Image.Image], Dict[str, Any]]:

    p = decoy_elsewhere(im, hole_box, allow_scale=True)
    # very light edits to reduce trivial pixel-similarity matching
    if random.random() < 0.2: p = apply_blur(p, radius=random.uniform(0.4, 1.2))
    if random.random() < 0.2: p = apply_gamma(p, strength=0.5)
    return resize_to(p, (pw, ph))

# ========================= Canvas prompt picker =========================
def pick_prompt(mode: str, rng: random.Random) -> str:
    return PROMPT

# ========================= Main generator =========================


def sample_box_with_offset(w:int, h:int, pw:int, ph:int, ref:Tuple[int,int,int,int], max_off_frac=0.8):
    rx0, ry0, rx1, ry1 = ref
    rw, rh = rx1-rx0, ry1-ry0
    max_dx = max(1, int(rw * max_off_frac))
    max_dy = max(1, int(rh * max_off_frac))
    dx = random.randint(-max_dx, max_dx)
    dy = random.randint(-max_dy, max_dy)
    x0 = min(max(0, rx0 + dx), w - pw)
    y0 = min(max(0, ry0 + dy), h - ph)
    return (x0, y0, x0+pw, y0+ph)

def decoy_nearby(im: Image.Image, hole_box: Tuple[int,int,int,int], pw, ph) -> Image.Image:
    box = sample_box_with_offset(im.width, im.height, pw, ph, hole_box, max_off_frac=0.8)
    return crop_safe(im, box)


def build_a_decoy(im, true_patch, hole_box, pw, ph, args):
    chance = random.random()

    if chance < 0.3:
        decoy = decoy_nearby(im, hole_box, pw, ph)
    elif chance < 0.45:
        copy = resize_to(true_patch, (pw, pw))
        decoy = build_decoys_rotation_trap(copy)
        decoy = resize_to(decoy, (pw, ph))
    elif chance < 0.6:
        copy = resize_to(true_patch, (pw, pw))
        decoy = build_decoys_mirror_trap(copy)
        decoy = resize_to(decoy, (pw, ph))
    elif chance < 0.8:
        decoy = build_decoys_color_trap(true_patch, strength=args.strong_jitter_strength)
    else:
        decoy = build_decoys_elsewhere_trap(im, hole_box, pw, ph)

    return decoy


def main():
    ap = argparse.ArgumentParser(description="PatchFit+ generator: multiple puzzle modes & prompts.")
    ap.add_argument("--samples-per-image", type=int, default=1)
    ap.add_argument("--min-patch-frac", type=float, default=0.3)
    ap.add_argument("--max-patch-frac", type=float, default=0.45)

    # decoy controls (used by some modes)
    ap.add_argument("--same-crop-decoy-prob", type=float, default=0.5,
                    help="In classic mode, probability a decoy is same-crop with appearance jitter.")
    ap.add_argument("--strong-jitter-strength", type=float, default=1.0,
                    help="Intensity of appearance jitter for same-crop decoys and color_trap.")
    ap.add_argument("--allow-scale-decoys", type=int, default=1, choices=[0,1],
                    help="When decoy is elsewhere, allow scale mismatch before resizing back.")
    ap.add_argument("--allow-noise-blur-for-elsewhere", type=int, default=1, choices=[0,1],
                    help="Also apply noise/blur occasionally to elsewhere decoys (classic).")

    # visualization / fairness
    ap.add_argument("--edge-fade", type=int, default=1, choices=[0,1],
                    help="Draw white hole with thin outline for visibility.")
    ap.add_argument("--candidate-border-px", type=int, default=4,
                    help="Optional border around candidates (0 keeps boundary cue clean).")

    # mode mix
    ap.add_argument("--puzzle-modes", type=str, default="classic,rotation_trap,mirror_trap,color_trap,elsewhere_trap",
                    help="Comma-separated modes to sample from.")
    ap.add_argument("--mode-weights", type=str, default="",
                    help="Optional comma-separated weights matching --puzzle-modes; defaults to uniform.")
    ap.add_argument("--input-folder", type=str, required=True, help="Folder containing input images (can have subfolders).")
    ap.add_argument("--output-folder", type=str, required=True, help="Folder to save processed images and JSONL file.")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    random.seed(args.seed); np.random.seed(args.seed)

    IN_DIR = Path(args.input_folder)
    OUT_DIR = Path(args.output_folder)
    OUT_JSONL = Path("patchfit_rl.jsonl")

    if not IN_DIR.exists():
        raise FileNotFoundError(f"Input folder not found: {IN_DIR.resolve()}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Collect files recursively
    files = []
    for root, _, filenames in os.walk(IN_DIR):
        for filename in filenames:
            if filename.lower().endswith(SUPPORTED_EXTENSIONS):
                files.append(Path(root) / filename)
    files.sort()
    if not files:
        print(f"No image files found in {IN_DIR.resolve()}")
        return

    # Parse modes and weights
    modes = [m.strip() for m in args.puzzle_modes.split(",") if m.strip()]
    for m in modes:
        if m not in ALL_MODES:
            raise ValueError(f"Unknown mode: {m}. Valid: {list(PROMPTS.keys())}")
    if args.mode_weights:
        weights = [float(x) for x in args.mode_weights.split(",")]
        if len(weights) != len(modes):
            raise ValueError("--mode-weights length must match --puzzle-modes")
    else:
        weights = [1.0] * len(modes)

    # Build a sampler over modes
    def sample_mode() -> str:
        return rng.choices(modes, weights=weights, k=1)[0]

    id_counter = 1
    with OUT_JSONL.open("w", encoding="utf-8") as fjson:
        for src in files:
            with Image.open(src) as im0:
                im = ImageOps.exif_transpose(im0).convert("RGB")
                base = src.stem
                suffix = src.suffix

                for si in range(args.samples_per_image):

                    # 1) pick a mode
                    mode = sample_mode()

                    force_square=False
                    if mode in ['mirror_trap', 'rotation_trap']:
                        force_square=True
                    # 1) choose hole & true patch
                    x0,y0,x1,y1 = choose_patch_rect(im.width, im.height, args.min_patch_frac, args.max_patch_frac, force_square)
                    hole_box = (x0,y0,x1,y1)
                    true_patch = crop_safe(im, hole_box)
                    pw, ph = true_patch.size

                    # 2) draw holed image
                    holed = im.copy()
                    draw = ImageDraw.Draw(holed)

                    if args.edge_fade:
                        draw.rectangle(hole_box, fill=(255,255,255), outline=(0,0,0), width=2)
                    else:
                        draw.rectangle(hole_box, fill=(255,255,255), outline="black", width=5)

                    decoys = []
                    num_decoys = rng.choice([3, 5, 7])
                    for _ in range(num_decoys):
                        decoy = build_a_decoy(im, true_patch, hole_box, pw, ph, args)
                        decoys.append(decoy)


                    # 4) assemble candidates and correct label
                    candidates = [true_patch] + decoys
                    rng.shuffle(candidates)
                    correct_idx = candidates.index(true_patch)
                    correct_letter = LETTERS[correct_idx]

                    # optional border
                    if args.candidate_border_px > 0:
                        candidates = [add_border(c, args.candidate_border_px) for c in candidates]

                    # 5) compose canvas
                    composite = compose_canvas(holed, candidates, LETTERS)

                    # 6) pick an appropriate prompt for this mode
                    prompt_text = pick_prompt(mode, rng)

                    if num_decoys == 3:
                        letters_str = "A, B, C, D"
                    elif num_decoys == 5:
                        letters_str = "A, B, C, D, E, F"
                    elif num_decoys == 7:
                        letters_str = "A, B, C, D, E, F, G, H"

                    prompt_text = prompt_text.format(Num_patches=num_decoys+1, Patches_str=letters_str)

                    # 7) save image
                    tag = f"{mode}_{x0}_{y0}_{x1}_{y1}_{correct_letter}"
                    out_name = f"{base}_patchfit_{tag}{suffix}"
                    out_path = OUT_DIR / out_name
                    composite.save(out_path, quality=JPEG_QUALITY)

                    # 8) write jsonl
                    sample: Dict[str, Any] = {
                        "id": id_counter,
                        "image": str(out_path.as_posix()),
                        "conversations": [
                            {"from": "human", "value": prompt_text},
                            {"from": "gpt",   "value": correct_letter}
                        ],
                    }
                    fjson.write(json.dumps(sample, ensure_ascii=False) + "\n")

                    id_counter += 1
                    if id_counter % 100 == 0:
                        print(f"Processed {id_counter} samples")

    print(f"Done. Wrote PatchFit+ files to {OUT_DIR}/ and dataset to {OUT_JSONL}")

if __name__ == "__main__":
    main()


# python generate_patchfit_puzzles.py --input-folder /sdp-photoagent-n9/PhotoAgent/datasets/COCO/train2014 --output-folder processed-images-patchfit
# python generate_patchfit_puzzles.py --input-folder /home/a.jeddi/projects/S25data/train/images --output-folder processed-images-patchfit 
# python generate_patchfit_puzzles.py --input-folder /netapp/datasets/armen/datasets/transferability_datasets/COCO/train2014/ --output-folder processed-images-patchfit 



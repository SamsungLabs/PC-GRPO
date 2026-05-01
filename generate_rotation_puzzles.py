#!/usr/bin/env python3
import argparse
import json
import random
from pathlib import Path
from typing import Dict, Any, Tuple, Callable, List

from PIL import Image, ImageOps

# ----------------------------
# Utilities / constants
# ----------------------------
ANGLES = [0, 90, 180, 270]  # canonical angles in degrees (counterclockwise from upright)

SUPPORTED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")

# Mapping from CCW angle -> where the ORIGINAL TOP now points on the screen
# (PIL rotates COUNTERCLOCKWISE by default.)
CARDINAL_FOR_CNW_ANGLE = {
    0: "up",
    90: "left",
    180: "down",
    270: "right",
}

COMPASS_FOR_CARDINAL = {
    "up": "north",
    "right": "east",
    "down": "south",
    "left": "west",
}

# ----------------------------
# Prompt schemas
# Each schema returns:
#   prompt_text: str     (human prompt)
#   applied_ccw_angle: int  (what we actually rotate with PIL, CCW-positive)
#   expected_answer: str    (exact token the model should output)
#   meta: dict              (extra info to help with evaluation/debug)
# ----------------------------

def schema_1(angle: int, rng: random.Random) -> Tuple[str, int, str, Dict[str, Any]]:
    """
    Angle with explicit direction word in the prompt.
    We say "rotated clockwise/counterclockwise" and expect a DEGREE answer (0/90/180/270).
    We will rotate accordingly to keep the prompt truthful.
    """
    dir_word = rng.choice(["clockwise", "counterclockwise"])
    # PIL: CCW positive. If we tell user "clockwise", we must rotate CW by 'angle' => CCW by (360-angle) % 360
    applied_ccw = (360 - angle) % 360 if dir_word == "clockwise" else angle

    prompt = (
        "<image>Your task is to solve a visual puzzle. Determine the rotation angle applied to this image relative to its natural upright orientation. "
        "The rotation must be a multiple of 90 degrees (0, 90, 180, or 270).\n"
        f"- Rotation direction: {dir_word} (towards the {'right' if dir_word=='clockwise' else 'left'})\n"
        "- Note: 0 means no rotation was applied.\n"
        "Reply with exactly one of these values: 0, 90, 180, or 270."
    )

    expected = str(angle)

    meta = {
        "schema": "angle_with_dir_word",
        "dir_word": dir_word,
        "answer_space": ["0", "90", "180", "270"],
    }
    return prompt, applied_ccw, expected, meta


def schema_2(angle: int, rng: random.Random) -> Tuple[str, int, str, Dict[str, Any]]:
    """MCQ with angles + direction words."""
    prompt = (
        "<image>Your task is to solve a visual puzzle. Decide which rotation best describes this image relative to its natural upright orientation.\n"
        "A) 0° (no rotation)\nB) 90° counterclockwise (to the left)\nC) 180° (upside-down)\n"
        "D) 90° clockwise (to the right)\nReply with A, B, C, or D."
    )
    applied_ccw = angle
    # angle is CCW; map to correct choice
    # 0 -> A, 90 -> B (90 CCW), 180 -> C, 270 -> D (i.e., 90 CW)
    mapping = {0: "A", 90: "B", 180: "C", 270: "D"}
    expected = mapping[angle]
    meta = {
        "schema": "mcq_angles",
        "choices": {"A": "0°", "B": "90° counterclockwise", "C": "180°", "D": "90° clockwise"},
        "answer_space": ["A", "B", "C", "D"],
    }
    return prompt, applied_ccw, expected, meta


SCHEMAS: List[Callable[[int, random.Random], Tuple[str, int, str, Dict[str, Any]]]] = [
    schema_1, schema_2
]

# ----------------------------
# Core generation
# ----------------------------

def process_image(
    src: Path,
    out_dir: Path,
    samples_per_image: int,
    id_start: int,
    rng: random.Random,
) -> Tuple[List[Dict[str, Any]], int]:
    """
    For a single source image, generate N samples using randomly chosen schemas and angles.
    Returns list of jsonl entries and next id counter.
    """
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")

        entries: List[Dict[str, Any]] = []
        base = src.stem
        suffix = src.suffix.lower()

        for i in range(samples_per_image):
            angle = rng.choice(ANGLES)  # canonical CCW angle for the "state" of the rotated image
            schema_fn = rng.choice(SCHEMAS)

            prompt_text, applied_ccw, expected_answer, meta = schema_fn(angle, rng)

            # Apply rotation in CCW-positive direction
            rot = im.rotate(applied_ccw, expand=True)

            out_name = f"{base}_rot{applied_ccw}_s{meta['schema']}_{i}{suffix}"
            out_path = out_dir / out_name
            # Save (JPEG gets quality; PNG ignores)
            save_kwargs = dict(quality=95) if suffix in (".jpg", ".jpeg") else {}
            rot.save(out_path, **save_kwargs)

            # Build conversation and rich metadata
            sample: Dict[str, Any] = {
                "id": id_start,
                "image": str(out_path.as_posix()),
                "conversations": [
                    {"from": "human", "value": prompt_text},
                    {"from": "gpt", "value": expected_answer},
                ],
                # Helpful fields for training/eval
                "meta": {
                    "schema": meta.get("schema"),
                    "answer_space": meta.get("answer_space"),
                    "choices": meta.get("choices", None),
                    "dir_word": meta.get("dir_word", None),
                    "canonical_ccw_angle_deg": angle,         # angle of the *state* (CCW from upright)
                    "applied_ccw_rotation_deg": applied_ccw,  # what we used to produce the image
                    "expected_answer": expected_answer,
                    "cardinal_label": CARDINAL_FOR_CNW_ANGLE[angle],
                    "compass_label": COMPASS_FOR_CARDINAL[CARDINAL_FOR_CNW_ANGLE[angle]],
                },
            }
            entries.append(sample)
            id_start += 1

        return entries, id_start


def main():
    ap = argparse.ArgumentParser(description="Create rotation puzzle dataset with diverse human-readable prompts.")
    ap.add_argument("--in_dir", type=Path, default=Path("images"), help="Folder containing source images. Can be a single folder with images or a parent folder containing multiple subfolders with images.")
    ap.add_argument("--out_dir", type=Path, default=Path("processed-images-rotation"), help="Output folder for images.")
    ap.add_argument("--out_jsonl", type=Path, default=Path("rotation_rl.jsonl"), help="Output JSONL path.")
    ap.add_argument("--samples-per-image", type=int, default=1, help="How many puzzles to create per input image.")
    ap.add_argument("--seed", type=int, default=1337, help="Random seed.")
    args = ap.parse_args()

    rng = random.Random(args.seed)

    if not args.in_dir.exists():
        raise FileNotFoundError(f"Input folder not found: {args.in_dir.resolve()}")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Collect files - handle both single folder and parent folder with subfolders
    files = []
    
    # First, try to find image files directly in the input directory
    direct_files = [p for p in args.in_dir.iterdir() if p.suffix.lower() in SUPPORTED_EXTENSIONS]
    if direct_files:
        files.extend(direct_files)
        print(f"Found {len(direct_files)} images directly in {args.in_dir}/")
    
    # Then, look for subdirectories and collect images from them
    subdirs = [d for d in args.in_dir.iterdir() if d.is_dir()]
    if subdirs:
        print(f"Found {len(subdirs)} subdirectories to process:")
        for subdir in subdirs:
            subdir_files = [p for p in subdir.iterdir() if p.suffix.lower() in SUPPORTED_EXTENSIONS]
            if subdir_files:
                files.extend(subdir_files)
                print(f"  - {subdir.name}/: {len(subdir_files)} images")
            else:
                print(f"  - {subdir.name}/: no supported images found")
    
    files.sort()
    if not files:
        print(f"No image files found in {args.in_dir}/ or its subdirectories")
        return

    id_counter = 1
    total = 0
    with args.out_jsonl.open("w", encoding="utf-8") as f:
        for src in files:
            entries, id_counter = process_image(
                src=src,
                out_dir=args.out_dir,
                samples_per_image=args.samples_per_image,
                id_start=id_counter,
                rng=rng,
            )
            for e in entries:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
            total += len(entries)

    print(f"Done. Wrote {total} samples.")
    print(f"Images -> {args.out_dir}/")
    print(f"Dataset -> {args.out_jsonl}")

if __name__ == "__main__":
    main()



# python generate_rotation_puzzles.py --in_dir /sdp-photoagent-n9/PhotoAgent/datasets/COCO/train2014  --out_dir processed-images-rotation

# python generate_rotation_puzzles.py --in_dir /netapp/datasets/armen/datasets/transferability_datasets/COCO/train2014/  --out_dir processed-images-rotation

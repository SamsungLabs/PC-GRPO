# jigsaw_gen.py  (array-output version)
import os, json, random, argparse
from pathlib import Path
from typing import List
import numpy as np
from PIL import Image, ImageOps, ImageFilter, ImageDraw, ImageFont

SUPPORTED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")

JPEG_QUALITY  = 95
SEED          = 1234

PROMPT_TPL_N1 = (

    "<image>Your task is to solve a visual jigsaw puzzle. The input image is divided into {M}x{N} patches that have been randomly permuted from their original positions.\n"

    "Your task is to solve this {M}x{N} jigsaw puzzle and reconstruct the original image."

    " Consider a {M}x{N} grid, where each number represents a position index ranging from 1 ({directions[0]}) to {MN} ({directions[1]}):"

    "\n{jigsaw_string}\n"

    "{question}\n"

    "Return a list of indices that solves the puzzle where they range from 1 ({directions[0]}) to {MN} ({directions[1]})."

)


PROMPT_TPL_LIST = [
    PROMPT_TPL_N1
]

def generate_jigsaw_string(m, n, patches):
    jigsaw_string = ""
    for i in range(m):
        for j in range(n):
            index = i * n + j
            patch = patches[index]
            jigsaw_string += f"{patch} "
        jigsaw_string = jigsaw_string[:-1] + "\n"

    jigsaw_string = jigsaw_string[:-1]

    return jigsaw_string

def generate_jigsaw_prompt(m, n, is_forward):

    PROMPT_TPL = random.choice(PROMPT_TPL_LIST)

    jigsaw_grid_string = generate_jigsaw_string(m, n, range(1, m * n + 1))

    if m == 1:
        directions = ["left", "right"]
    elif n == 1:
        directions = ["top", "bottom"]
    else:
        directions = ["top-left", "bottom-right"]

    question_type = "For each patch, determine its correct position index in the original image. If a patch currently is at position X, but should belong at position Y, place X at position Y." # forward

    prompt = PROMPT_TPL.format(M=m, N=n, MN=m*n, directions=directions, jigsaw_string=jigsaw_grid_string, question=question_type)

    return prompt

def crop_image(image, m, n):
    width, height = image.size

    left = 0
    top = 0
    right = (width // n) * n
    bottom = (height // m) * m

    image_cropped = image.crop((left, top, right, bottom))

    return image_cropped



def load_font(target_px: int = 32):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", target_px)
    except Exception:
        return ImageFont.load_default()


def draw_label_on_patch(patch: Image.Image, label: str, pad=12) -> Image.Image:
    img = patch.copy()
    d = ImageDraw.Draw(img)
    target_font_px = 14
    font = load_font(target_px=target_font_px)
    tw, th = d.textbbox((0,0), label, font=font)[2:]
    bw, bh = tw + pad*2, th + pad*2
    d.rounded_rectangle([0, 0, bw, bh], radius=1, fill=(255,255,255), outline=(0,0,0))
    d.text((pad, pad), label, fill=(0,0,0), font=font)
    return img




def create_grid_jigsaw_image(image, m, n, padded=False, padding_size=4):
    width, height = image.size

    if height >= 800 or width >= 800:
        padding_size = 8
    else: 
        padding_size = 4

    assert (width % n == 0) and (height % m == 0), f"width: {width}, height: {height}, m: {m}, n: {n}"

    patch_width = width // n
    patch_height = height // m

    # Extract patches from original image
    patches = []
    for i in range(m):
        for j in range(n):
            left = j * patch_width
            top = i * patch_height
            right = left + patch_width
            bottom = top + patch_height

            index = i * n + j
            patch = image.crop((left, top, right, bottom))
            patches.append((index, patch))

    # Shuffle patches
    random.shuffle(patches)

    # Calculate output image size
    if padded:
        # Add padding between patches (not around edges)
        output_width = width + (n - 1) * padding_size
        output_height = height + (m - 1) * padding_size
        # Create white background
        jigsaw_image = Image.new("RGB", (output_width, output_height), color=(255, 255, 255))
    else:
        output_width = width
        output_height = height
        jigsaw_image = Image.new("RGB", (output_width, output_height))

    patches_forward = [None] * (m * n)
    patches_backward = [None] * (m * n)

    # Paste shuffled patches into new image
    for i in range(m):
        for j in range(n):
            if padded:
                # Calculate position with padding
                left = j * (patch_width + padding_size)
                top = i * (patch_height + padding_size)
            else:
                # Original behavior
                left = j * patch_width
                top = i * patch_height

            index_new = i * n + j
            index_ori, patch = patches.pop()

            patch = draw_label_on_patch(patch, str(index_new+1))

            jigsaw_image.paste(patch, (left, top))

            patches_forward[index_new] = index_ori + 1
            patches_backward[index_ori] = index_new + 1

    return jigsaw_image, patches_forward, patches_backward

def create_jigsaw_image(
    image,
    m,
    n,
    k=0,
    mask_ratio=0,
    width_min=0,
    width_max=0,
    height_min=0,
    height_max=0,
    question_type="full"
):
    
    padded = True
    pad_size = 8

    image_cropped = crop_image(image, m, n)
    jigsaw_image, patches_forward, patches_backward = create_grid_jigsaw_image(image_cropped, m, n, padded, pad_size)

    if mask_ratio > 0:
        jigsaw_image = mask_image(jigsaw_image, m, n, mask_ratio)

    return jigsaw_image, patches_forward, patches_backward


def main():
    ap = argparse.ArgumentParser(description="Jigsaw-N puzzle generator (array JSONL).")
    ap.add_argument("--M", type=int, default=4)
    ap.add_argument("--N", type=int, default=4)
    ap.add_argument("--forward", type=bool, default=False)
    ap.add_argument("--samples-per-image", type=int, default=1)
    ap.add_argument("--min-moved-tiles", type=int, default=0)
    ap.add_argument("--jitter", type=int, default=0, choices=[0,1])
    ap.add_argument("--jitter-px", type=int, default=2)
    ap.add_argument("--gap", type=int, default=1, choices=[0,1])
    ap.add_argument("--gap-px", type=int, default=5)
    ap.add_argument("--seam-blur", type=int, default=0, choices=[0,1])
    ap.add_argument("--seam-blur-width", type=int, default=2)
    ap.add_argument("--seam-blur-radius", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--input-folder", type=str, required=True, help="Folder containing input images (can have subfolders).")
    ap.add_argument("--output-folder", type=str, required=True, help="Folder to save processed images and JSONL file.")
    args = ap.parse_args()

    if args.seed is not None:
        random.seed(args.seed)


    IN_DIR = Path(args.input_folder)
    OUT_DIR = Path(args.output_folder)
    OUT_JSONL = Path("jigsaw_rl_hard.jsonl")
    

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

    with OUT_JSONL.open("w", encoding="utf-8") as f:
        id_counter = 1
        for src in files:
            with Image.open(src) as im0:
                # m, n = random.choice([(1,2), (2,1), (1,3), (3,1), (1,4), (4,1), (2,2), (2,3), (3,2), (2,4), (4,2), (3,3)])
                m, n = random.choice([(1,2), (2,1), (1,3), (3,1), (1,4), (4,1), (2,2), (2,3), (3,2), (2,4), (4,2), (3,3), (3,4), (4,3), (4,4)])
                # m, n = random.choice([(1,2), (2,1), (1,3), (3,1), (1,4), (4,1), (2,2)])

                k = m * n

                im = ImageOps.exif_transpose(im0).convert("RGB")

                base = src.stem
                suffix = src.suffix 

                for _ in range(args.samples_per_image):

                    img_puzzled, patches_forward, patches_backward = create_jigsaw_image(im, m , n)

                    is_forward = True
                    if is_forward:
                        order = patches_forward
                        order_type = "forward"
                    else:
                        order = patches_backward
                        order_type = "backward"

                    prompt = generate_jigsaw_prompt(m, n, is_forward)

                    perm_tag = "-".join(map(str, order))
                    out_name = f"{base}_jig{m}x{n}_{order_type}_{perm_tag}_{suffix}"
                    out_path = OUT_DIR / out_name
                    img_puzzled.save(out_path, quality=JPEG_QUALITY)

                    sample = {
                        "conversations": [
                            {"from": "human", "value": prompt, "order_type": order_type},
                            {
                                "from": "gpt",
                                "value": order
                            }
                        ],
                        "image": str(out_path.as_posix()),
                        "id": id_counter
                    }

                    f.write(json.dumps(sample, ensure_ascii=False) + "\n")

                    id_counter += 1
                    if id_counter % 100 == 0:
                        print(f"Processed {id_counter} samples")


    print(f"Done. Wrote jigsaw files to {OUT_DIR}/ and dataset to {OUT_JSONL}")

if __name__ == "__main__":
    main()




# python generate_jigsaw_puzzles.py --input-folder /sdp-photoagent-n9/PhotoAgent/datasets/COCO/train2014 --output-folder processed-images-jigsaw-hard
# python generate_jigsaw_puzzles.py --input-folder /home/a.jeddi/projects/S25data/train/images --output-folder processed-images-jigsaw 
# python generate_jigsaw_puzzles.py --input-folder /netapp/datasets/armen/datasets/transferability_datasets/COCO/train2014/ --output-folder processed-images-jigsaw 



# 
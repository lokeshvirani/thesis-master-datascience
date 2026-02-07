from diffusers.pipelines.stable_diffusion_xl.pipeline_stable_diffusion_xl_inpaint import (
    StableDiffusionXLInpaintPipeline
)
from diffusers.utils import load_image
import torch
import pandas as pd
import os
import random
import numpy as np
import argparse

# ----------------------------
# Args
# ----------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--src_dir", type=str, required=True)
parser.add_argument("--imgs_per_prompt", type=int, default=50)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

src_dir = os.path.abspath(args.src_dir)
imgs_per_prompt = args.imgs_per_prompt
base_seed = args.seed

# ----------------------------
# Config
# ----------------------------
prompts = ["white marks on the wall", "copper metal scratches"]
negative_prompt = "smooth, plain, black, dark, shadow"
num_inference_steps = 30
guidance_scale = 20.0
strength = 0.99
padding_mask_crop = 2
RES = (900, 900)
TARGET = (256, 256)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float16 if device.type == "cuda" else torch.float32

print("[INFO] Device:", device)

# ----------------------------
# Seed
# ----------------------------
random.seed(base_seed)
np.random.seed(base_seed)
torch.manual_seed(base_seed)

# ----------------------------
# Path resolver (CORE FIX)
# ----------------------------
def resolve_path(cat_root, split, csv_path):
    """
    Ensures train/test appears exactly once.
    Works whether csv_path is:
      - img.png
      - train/img.png
      - transistor/train/img.png
    """
    csv_path = csv_path.lstrip("/")

    parts = csv_path.split(os.sep)
    if split in parts:
        # trim everything before split
        idx = parts.index(split)
        rel = os.path.join(*parts[idx:])
    else:
        rel = os.path.join(split, csv_path)

    return os.path.join(cat_root, rel)

# ----------------------------
# Load model once
# ----------------------------
pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
    "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
    torch_dtype=torch.float16,
    variant="fp16"
).to(device)

pipe.set_progress_bar_config(disable=True)

# ----------------------------
# Categories
# ----------------------------
categories = [
    d for d in os.listdir(src_dir)
    if os.path.isdir(os.path.join(src_dir, d))
]

print(f"[INFO] Found {len(categories)} categories")

# ----------------------------
# Main loop
# ----------------------------
for category in categories:
    print(f"\n[INFO] Category: {category}")

    cat_root = os.path.join(src_dir, category)
    dst_root = os.path.join(cat_root, "augmented")
    os.makedirs(os.path.join(dst_root, "imgs"), exist_ok=True)
    os.makedirs(os.path.join(dst_root, "masks"), exist_ok=True)

    img_idx = 0

    for split in ["train", "test"]:
        csv_path = os.path.join(cat_root, f"{split}.csv")
        if not os.path.exists(csv_path):
            print(f"[WARN] Missing CSV: {csv_path}")
            continue

        df = pd.read_csv(csv_path)

        neg_rows = df[df["label"] == "negative"]["path"].tolist()
        pos_rows = df[df["label"] == "positive"]["path"].tolist()

        if not neg_rows or not pos_rows:
            print(f"[WARN] Empty split: {split}")
            continue

        print(f"[INFO] {split} | Neg={len(neg_rows)} Pos={len(pos_rows)}")

        for prompt in prompts:
            print(f"[INFO] Prompt: {prompt} | {split}")

            for _ in range(imgs_per_prompt):
                neg_csv = random.choice(neg_rows)
                pos_csv = random.choice(pos_rows)

                neg_path = resolve_path(cat_root, split, neg_csv)
                mask_path = resolve_path(
                    cat_root,
                    split,
                    pos_csv.replace(".png", "_GT.png")
                )

                if not (os.path.exists(neg_path) and os.path.exists(mask_path)):
                    continue

                generator = torch.Generator(device=device).manual_seed(
                    base_seed + img_idx
                )

                neg_img = load_image(neg_path).resize(TARGET)
                mask = load_image(mask_path).resize(TARGET)

                out = pipe(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    image=neg_img,
                    mask_image=mask,
                    guidance_scale=guidance_scale,
                    num_inference_steps=num_inference_steps,
                    strength=strength,
                    generator=generator,
                    height=TARGET[1],
                    width=TARGET[0],
                    original_size=TARGET,
                    target_size=TARGET,
                    padding_mask_crop=padding_mask_crop
                ).images[0]

                # out = out.resize(RES)
                # mask_out = mask.resize(RES)

                out.save(os.path.join(dst_root, "imgs", f"{img_idx:05d}.png"))
                mask.save(os.path.join(dst_root, "masks", f"{img_idx:05d}_GT.png"))

                img_idx += 1

print("[INFO] Done.")

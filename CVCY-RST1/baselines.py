"""Baselines (what our number should be compared with).

python baselines.py tune_classical --train data/train --params classical_params.json
python baselines.py classical  --input data/val/degraded --out baselines/classical --params classical_params.json
python baselines.py zeroshot   --input data/val/degraded --out baselines/zeroshot
python baselines.py vae_oracle --input data/val/clean    --out baselines/vae_oracle

  classical  : NL-means denoising + unsharp mask, no learning. Is a learned model needed at all?
  zeroshot   : base instruct-pix2pix, empty prompt, default sampler. What the model does without our LoRA.
  vae_oracle : clean image -> VAE -> back. The best ANY latent-space method can do (upper bound).
"""
import argparse, json, os
import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm


def denoise(img, h):
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return cv2.fastNlMeansDenoisingColored(bgr, None, h, 0.6 * h, 7, 21)


def sharpen(bgr, amount, sigma=1.5):
    blur = cv2.GaussianBlur(bgr.astype(np.float32), (0, 0), sigma)
    out = np.clip(bgr.astype(np.float32) * (1 + amount) - blur * amount, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def psnr(p, g):
    return 10 * np.log10(255.0 ** 2 / np.mean((p.astype(np.float64) - g.astype(np.float64)) ** 2))


def load(path):
    return np.asarray(Image.open(path).convert("RGB"))


ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["tune_classical", "classical", "zeroshot", "vae_oracle"])
ap.add_argument("--input"); ap.add_argument("--out"); ap.add_argument("--train", default="data/train")
ap.add_argument("--params", default="classical_params.json")
args = ap.parse_args()

if args.mode == "tune_classical":
    # Small grid on 50 TRAINING pairs (never on val): pick the setting with the best mean PSNR
    names = sorted(os.listdir(f"{args.train}/clean"))[::50]
    scores = {}
    for h in [6, 10, 14]:
        for n in tqdm(names, desc=f"h={h}"):
            den, gt = denoise(load(f"{args.train}/degraded/{n}"), h), load(f"{args.train}/clean/{n}")
            for amount in [0.0, 0.6, 1.0]:
                scores.setdefault((h, amount), []).append(psnr(sharpen(den, amount), gt))
    for k, v in sorted(scores.items()):
        print(f"h={k[0]:2d} amount={k[1]:.1f}  PSNR={np.mean(v):.3f}")
    h, amount = max(scores, key=lambda k: np.mean(scores[k]))
    json.dump(dict(h=h, amount=amount), open(args.params, "w"))
    print("chosen:", dict(h=h, amount=amount))
    raise SystemExit

os.makedirs(args.out, exist_ok=True)
names = sorted(f for f in os.listdir(args.input) if f.endswith(".png"))

if args.mode == "classical":
    p = json.load(open(args.params))
    for n in tqdm(names, desc="classical"):
        Image.fromarray(sharpen(denoise(load(f"{args.input}/{n}"), p["h"]), p["amount"])).save(f"{args.out}/{n}")
    raise SystemExit

from diffusers import StableDiffusionInstructPix2PixPipeline
pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
    "timbrooks/instruct-pix2pix", torch_dtype=torch.float16, variant="fp16",
    safety_checker=None, requires_safety_checker=False).to("cuda")
pipe.set_progress_bar_config(disable=True)

for n in tqdm(names, desc=args.mode):
    img = Image.open(f"{args.input}/{n}").convert("RGB")
    if args.mode == "zeroshot":   # model defaults, no adapter
        out = pipe("", image=img, num_inference_steps=20, guidance_scale=7.5, image_guidance_scale=1.5,
                   generator=torch.Generator("cuda").manual_seed(0)).images[0]
    else:                         # vae_oracle: encode + decode the CLEAN image
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 127.5 - 1).permute(2, 0, 1)[None]
            z = pipe.vae.encode(x.cuda().half()).latent_dist.mode()
            y = pipe.vae.decode(z).sample[0].float().clamp(-1, 1)
        out = Image.fromarray(((y.permute(1, 2, 0).cpu().numpy() + 1) * 127.5 + 0.5).astype(np.uint8))
    out.save(f"{args.out}/{n}")

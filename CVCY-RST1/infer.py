"""Restore a folder of degraded images with instruct-pix2pix + our LoRA.

python infer.py --lora submission/lora --input data/val/degraded --out val_outputs --seed 0
"""
import argparse, json, os, sys, time
import torch
from PIL import Image
from tqdm import tqdm
from diffusers import StableDiffusionInstructPix2PixPipeline, DDIMScheduler

sys.path.insert(0, "submission/lora")
from postprocess import postprocess

ap = argparse.ArgumentParser()
ap.add_argument("--lora", default="submission/lora")
ap.add_argument("--input", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--post", default="wavelet", choices=["wavelet", "none"])
args = ap.parse_args()

# Base model (original weights) + our adapter
pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
    "timbrooks/instruct-pix2pix", torch_dtype=torch.float16, variant="fp16",
    safety_checker=None, requires_safety_checker=False).to("cuda")
pipe.load_lora_weights(args.lora)
# One DDIM step at t=999 (the same update used in training)
pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")
pipe.set_progress_bar_config(disable=True)

os.makedirs(args.out, exist_ok=True)
names = sorted(f for f in os.listdir(args.input) if f.endswith(".png"))
times = []
for name in tqdm(names, desc="restoring"):
    degraded = Image.open(os.path.join(args.input, name)).convert("RGB")
    torch.cuda.synchronize(); t0 = time.time()
    out = pipe("", image=degraded, num_inference_steps=1, guidance_scale=1.0, image_guidance_scale=1.0,
               generator=torch.Generator("cuda").manual_seed(args.seed)).images[0]
    out = postprocess(out, degraded, args.post)
    torch.cuda.synchronize(); times.append(time.time() - t0)
    out.save(os.path.join(args.out, name))

settings = dict(lora=args.lora, seed=args.seed, prompt="", steps=1, scheduler="DDIM trailing (t=999)",
                guidance_scale=1.0, image_guidance_scale=1.0, postprocess=args.post,
                n_images=len(names), sec_per_image=sum(times[1:]) / max(1, len(times) - 1))  # skip warm-up image
json.dump(settings, open(os.path.join(args.out, "_inference_settings.json"), "w"), indent=2)
print(settings)

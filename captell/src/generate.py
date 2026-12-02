"""Generate AI captions for COCO val2017 images with small open VLMs.

Tiers
  plain : "Describe this image in one sentence."
  style : two human COCO captions of OTHER images are shown as examples, then
          "Write one caption for this image in the same style."
          (Florence-2 is not instruction-following: it only has the plain <CAPTION> task.)

Output: data/gen/<model>_<tier>.jsonl, one line per image
  {"image_id", "caption", "examples" (style tier only)}
The script is resumable: image ids already in the output file are skipped.

Examples
  python src/generate.py --model qwen3vl --tier plain
  python src/generate.py --model smolvlm2 --tier style --limit 20      # quick test
"""
import argparse
import json
import os
import random
import time

import torch
from PIL import Image
from tqdm import tqdm

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
COCO = os.path.join(ROOT, "data", "coco")

MODELS = {
    "florence2": "florence-community/Florence-2-large",
    "smolvlm2": "HuggingFaceTB/SmolVLM2-2.2B-Instruct",
    "qwen3vl": "Qwen/Qwen3-VL-2B-Instruct",
    "internvl3": "OpenGVLab/InternVL3-2B-hf",   # also the scorer; its captions are only for experiment 5
}
PLAIN = "Describe this image in one sentence."
STYLE = ("Here are examples of image captions written by people:\n- {a}\n- {b}\n"
         "Write one caption for this image in the same style. Output only the caption.")


def load_coco():
    ann = json.load(open(os.path.join(COCO, "annotations", "captions_val2017.json")))
    files = {im["id"]: im["file_name"] for im in ann["images"]}
    caps = {}
    for a in ann["annotations"]:
        caps.setdefault(a["image_id"], []).append(a["caption"].strip())
    ids = sorted(files)
    return ids, files, caps


def style_examples(image_id, ids, caps, seed):
    """Two human captions from two other random images (fixed per image)."""
    rng = random.Random(seed * 1_000_003 + image_id)
    others = [i for i in rng.sample(ids, 3) if i != image_id][:2]
    return [rng.choice(caps[i]) for i in others]


class Captioner:
    def __init__(self, key, device, dtype):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        name = MODELS[key]
        self.key, self.device = key, device
        self.proc = AutoProcessor.from_pretrained(name)
        self.model = AutoModelForImageTextToText.from_pretrained(name, dtype=dtype).to(device).eval()
        if hasattr(self.proc, "tokenizer") and self.proc.tokenizer.padding_side != "left":
            self.proc.tokenizer.padding_side = "left"          # decoder-only batching

    @torch.no_grad()
    def __call__(self, images, prompts, max_new_tokens):
        if self.key == "florence2":
            enc = self.proc(text=["<CAPTION>"] * len(images), images=images, return_tensors="pt")
        else:
            msgs = [[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": p}]}] for p in prompts]
            texts = [self.proc.apply_chat_template(m, add_generation_prompt=True) for m in msgs]
            img_arg = [[im] for im in images] if self.key == "smolvlm2" else images
            enc = self.proc(text=texts, images=img_arg, return_tensors="pt", padding=True)
        enc = enc.to(self.device)
        for k, v in enc.items():
            if torch.is_floating_point(v):
                enc[k] = v.to(self.model.dtype)
        out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1)
        new = out[:, enc["input_ids"].shape[1]:] if self.key != "florence2" else out
        return [t.strip() for t in self.proc.batch_decode(new, skip_special_tokens=True)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--tier", choices=["plain", "style"], default="plain")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_new_tokens", type=int, default=48)
    ap.add_argument("--limit", type=int, default=0, help="only the first N images (testing)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else
                    ("cuda" if torch.cuda.is_available() else "cpu"))
    ap.add_argument("--dtype", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    ap.add_argument("--out", default="", help="output path (default data/gen/<model>_<tier>.jsonl)")
    args = ap.parse_args()
    if args.model == "florence2" and args.tier == "style":
        ap.error("Florence-2 has no free-text prompt; only the plain tier exists")

    ids, files, caps = load_coco()
    if args.limit:
        ids = ids[:args.limit]
    out = args.out or os.path.join(ROOT, "data", "gen", f"{args.model}_{args.tier}.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["image_id"] for l in open(out)}
    todo = [i for i in ids if i not in done]
    print(f"{args.model}/{args.tier}: {len(done)} done, {len(todo)} to go -> {out}", flush=True)
    if not todo:
        return

    if args.dtype != "auto":
        dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype]
    elif args.device == "cpu" or (args.model == "florence2" and args.device.startswith("cuda")
                                  and not torch.cuda.is_bf16_supported()):
        # Florence-2's DaViT convs have no fp16 cuDNN kernel on T4 ("unable to find an engine"); 0.8B fits in fp32
        dtype = torch.float32
    elif args.device.startswith("cuda") and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16                                   # A100 / L4 / RTX 30xx+
    else:
        dtype = torch.float16                                    # MPS, T4
    cap = Captioner(args.model, args.device, dtype)
    all_ids = sorted(files)
    t0 = time.time()
    with open(out, "a") as f:
        for s in tqdm(range(0, len(todo), args.batch_size), desc=f"{args.model}/{args.tier}"):
            batch = todo[s:s + args.batch_size]
            images = [Image.open(os.path.join(COCO, "val2017", files[i])).convert("RGB") for i in batch]
            ex = [style_examples(i, all_ids, caps, args.seed) for i in batch] if args.tier == "style" else [None] * len(batch)
            prompts = [PLAIN if e is None else STYLE.format(a=e[0], b=e[1]) for e in ex]
            for i, c, e in zip(batch, cap(images, prompts, args.max_new_tokens), ex):
                rec = {"image_id": i, "caption": c}
                if e:
                    rec["examples"] = e
                f.write(json.dumps(rec) + "\n")
            f.flush()
    n = len(todo)
    print(f"done: {n} captions in {time.time() - t0:.0f}s ({(time.time() - t0) / n:.2f}s/caption)", flush=True)


if __name__ == "__main__":
    main()

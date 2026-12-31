"""One structured Qwen2-VL prediction per reference, shared by initialization and dynamics."""

import argparse
import json
import re
from pathlib import Path

import torch
from PIL import Image

from .data import WEIGHTS, common, read_json, selected, write_json

ATTRS = {
    "lower_garment_type": ["dress", "skirt", "pants", "shorts", "jumpsuit", "unknown"],
    "length": ["short", "knee", "midi", "maxi", "unknown"],
    "fit": ["tight", "regular", "loose", "unknown"],
    "material": ["cotton", "denim", "silk", "wool", "leather", "knit", "synthetic", "unknown"],
    "texture": ["solid", "striped", "floral", "plaid", "printed", "lace", "other", "unknown"],
    "color": [
        "black",
        "white",
        "gray",
        "brown",
        "blue",
        "green",
        "red",
        "pink",
        "yellow",
        "purple",
        "orange",
        "beige",
        "multicolor",
        "unknown",
    ],
}
DIM = sum(map(len, ATTRS.values()))
PROMPT = (
    "Inspect the clothing of the central person. Classify the outer lower garment. "
    "A dress or skirt has one continuous hem. Pants, shorts and jumpsuits have two leg openings. "
    "A dress is a single garment that covers both torso and lower body. "
    "Describe the lower garment, or the whole dress. Return ONLY one JSON object. "
    "For each key select a single lowercase string from its list. " + json.dumps(ATTRS)
)


def policy(profile):
    p = profile.get("policy", profile)
    value = str(p.get("lower_garment_type") or p.get("garment_type") or p.get("category") or "")
    tokens = set(re.findall("[a-z]+", value.lower()))
    # Lower-body evidence takes precedence over fit, length, or an upper garment.
    separate = bool(
        tokens & {"pants", "shorts", "trousers", "jeans", "leggings", "jumpsuit", "skort"}
    )
    skirt = not separate and bool(tokens & {"skirt", "skirts", "dress", "dresses", "gown"})
    long = skirt and (
        p.get("length") in ("midi", "maxi", "long")
        or p.get("fit") == "loose"
        or bool(tokens & {"long", "loose", "maxi", "midi"})
        or p.get("preset") == "long"
    )
    return {"use_seam_close": skirt, "use_diffused_lbs": skirt, "long_garment": long}


def normalize(raw):
    try:
        values = json.loads(raw[raw.index("{") : raw.rindex("}") + 1])
    except ValueError:
        # The independent hem answer can still resolve a malformed attribute response.
        values = {}
    out = {}
    for key, choices in ATTRS.items():
        value = str(values.get(key, "")).lower().strip()
        out[key] = value if value in choices else "unknown"
    return {**out, **policy(out)}


def resolve(raw, check):
    """A confident split-leg answer wins a disagreement. Never infer topology from length."""
    p = normalize(raw)
    answer = check.strip().lower().strip(".")
    if (
        answer in ATTRS["lower_garment_type"]
        and answer != "unknown"
        and (
            not policy({"category": answer})["use_seam_close"]
            or p["use_seam_close"]
            or p["lower_garment_type"] == "unknown"
        )
    ):
        p["lower_garment_type"] = answer
        p.update(policy(p))
    return p


def feature(profile):
    p = profile.get("policy", profile)
    return torch.tensor([float(p.get(k, "unknown") == v) for k, vs in ATTRS.items() for v in vs])


def classify(args):
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

    selected_rows = selected(args)
    rows = [
        r for r in selected_rows if not (args.run / r["id"] / "vlm.json").exists() or args.force
    ]
    if not rows:
        return
    model = (
        Qwen2VLForConditionalGeneration.from_pretrained(
            args.model, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .eval()
        .cuda()
    )
    proc = AutoProcessor.from_pretrained(args.model, max_pixels=512 * 28 * 28)
    proc.tokenizer.padding_side = "left"
    for i in range(0, len(rows), args.batch):
        batch = rows[i : i + args.batch]
        images = [Image.open(args.run / r["id"] / "source.png").convert("RGB") for r in batch]
        message = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}
        ]
        text = proc.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
        inputs = proc(
            text=[text] * len(images), images=images, padding=True, return_tensors="pt"
        ).to("cuda")
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=140, do_sample=False)
        answers = proc.batch_decode(
            output[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
        )
        # A separate topology question avoids anchoring the answer to the first JSON option.
        question = (
            "What is the person wearing below the waist? Look carefully at the hem. "
            "If there are two separate fabric legs answer pants, shorts or jumpsuit. "
            "For a continuous hem answer skirt or dress. Answer with one word only."
        )
        message[0]["content"][1]["text"] = question
        text = proc.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
        inputs = proc(
            text=[text] * len(images), images=images, padding=True, return_tensors="pt"
        ).to("cuda")
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=12, do_sample=False)
        checks = proc.batch_decode(out[:, inputs.input_ids.shape[1] :], skip_special_tokens=True)
        for row, raw, check in zip(batch, answers, checks):
            sid = row["id"]
            p = resolve(raw, check)
            payload = {
                "subject": sid,
                "model": Path(args.model).name,
                "raw": raw,
                "hem_check": check,
                "policy": p,
            }
            write_json(args.run / sid / "vlm.json", payload)
            print(sid, p, flush=True)
    if not getattr(args, "subject", None) and not args.limit:
        profiles = {r["id"]: read_json(args.run / r["id"] / "vlm.json") for r in selected_rows}
        write_json(args.run / f"profiles_{args.split}_{args.shard}.json", {"subjects": profiles})


if __name__ == "__main__":
    parser = common(argparse.ArgumentParser())
    parser.add_argument("--model", default=WEIGHTS / "Qwen2-VL-7B-Instruct")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    classify(parser.parse_args())

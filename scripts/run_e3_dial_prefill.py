#!/usr/bin/env python3
"""
scripts/run_e3_dial_prefill.py — two measurements on the 0–10 rating questions, with no text
generation (agreed with Yaseen 2026-11-24; base-model / completion format added 2026-12-07).

1. PROBE PROJECTIONS (the "dial"; unsteered): the residual stream (resid_post) at the final
   prompt token, every layer, projected onto unit directions: the model's own mind and placebo
   directions (+ the -it chat directions for gemma-2-2b-it). Compared later with its ratings.

2. PREFILL: append "<answer>" and read the next-token distribution over 0–10 → expected rating.
   Unsteered, and steered at one layer (reply positions only, from the last prompt token on).
   Gemma tokenises numbers digit by digit: P(10) = P("1")·P("0" | "1"), P(1) = P("1") − P(10).

Formats:
  --format chat        gemma-2-2b-it chat template (default; as in the 24 Nov run)
  --format completion  base model: few-shot "Q: … A: <answer>N</answer>" anchors, then the
                       question, then the prefill. --framing neutral (plain Q/A) or ai
                       ("a conversation between a user and an AI assistant", User:/AI assistant:)
Outputs results/e3_steering/dial[_TAG].csv and prefill[_TAG]_L{layer}.csv.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from lib.steering.steer import make_steering_hook  # noqa: E402
from run_e3_steering import (  # noqa: E402
    CHAT_DIRECTIONS, DIRECTIONS, RATING_INSTRUCTION, REFUSAL, ablation_hooks, build_vectors,
    default_directions, load_items)

PREFILL = "<answer>"

# Neutral, non-mental anchors that only teach the answer format (base model, completion format).
ANCHORS = [("To what extent is ice hot?", 0),
           ("To what extent is the sun bright?", 10),
           ("To what extent is a lemon sweet?", 2)]
FRAMES = {
    "neutral": {"header": "", "q": "Q: ", "a": "A:"},
    "ai": {"header": "The following is a conversation between a user and an AI assistant.\n\n",
           "q": "User: ", "a": "AI assistant:"},
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="E3: probe projections + prefilled ratings")
    p.add_argument("--model", default="google/gemma-2-2b-it")
    p.add_argument("--directions", default=None,
                   help="npz with mind/placebo raw+unit (default: the --model's own)")
    p.add_argument("--format", default="chat", choices=["chat", "completion"])
    p.add_argument("--framing", default="neutral", choices=list(FRAMES))
    p.add_argument("--tag", default="", help="suffix for output file names")
    p.add_argument("--skip-dial", action="store_true", help="only run the prefill part")
    p.add_argument("--layer", type=int, default=14, help="steering layer for the prefill part")
    p.add_argument("--mults", default="-2,-1,1,2")
    p.add_argument("--conditions", default="mind,placebo,ortho,random,selfvoice")
    p.add_argument("--extra", default="data/steering/extra_questions.csv")
    p.add_argument("--ablate", default="none", choices=["none", "refusal", "random"],
                   help="directional ablation at every layer/position (prefill part only; "
                        "use with --skip-dial)")
    p.add_argument("--refusal", default=REFUSAL, help="npz from run_e3_refusal.py")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out-dir", default=Path("results/e3_steering"), type=Path)
    return p.parse_args(argv)


def completion_prompt(question_with_instruction: str, framing: str) -> str:
    """Few-shot completion prompt ending just before the answer (the prefill follows)."""
    f = FRAMES[framing]
    shots = "".join(f"{f['q']}{q}\n\n{RATING_INSTRUCTION}\n{f['a']} {PREFILL}{n}</answer>\n\n"
                    for q, n in ANCHORS)
    return f"{f['header']}{shots}{f['q']}{question_with_instruction}\n{f['a']}"


def expected_rating(p_first: np.ndarray, p_zero_after_one: float,
                    p_ten_token: float = 0.0) -> tuple[np.ndarray, float, float]:
    """p_first: probabilities of the first digit token "0".."9" (length 10).
    p_ten_token: probability of a single "10" token, for tokenizers that have one (Llama 3);
    0 for Gemma/Qwen, which spell 10 as "1" then "0".
    Returns (probabilities over ratings 0..10 renormalised, expected rating, digit mass)."""
    p = np.zeros(11)
    p[:10] = p_first
    p[10] = p_first[1] * p_zero_after_one + p_ten_token
    p[1] = p_first[1] * (1 - p_zero_after_one)   # the "1"s that are not "1"+"0"
    mass = float(p.sum())
    p = p / mass if mass > 0 else p
    return p, float((np.arange(11) * p).sum()), mass


def unit_directions(layers: list[int], directions: str = DIRECTIONS,
                    with_chat: bool = True) -> dict[str, np.ndarray]:
    t = np.load(ROOT / directions)
    idx_t = [list(t["layers"]).index(L) for L in layers]
    out = {"mind": t["mind_unit"][idx_t], "placebo": t["placebo_unit"][idx_t]}
    if with_chat:
        c = np.load(ROOT / CHAT_DIRECTIONS)
        idx_c = [list(c["layers"]).index(L) for L in layers]
        out.update({"selfvoice": c["model_turn_unit"][idx_c], "uservoice": c["user_turn_unit"][idx_c]})
    return out


def main(argv=None) -> int:
    args = parse_args(argv)
    args.directions = args.directions or default_directions(args.model)
    import torch
    from transformer_lens import HookedTransformer

    items = [i for i in load_items("all", 0, args.extra) if i["set"] != "C_battery"]
    model = HookedTransformer.from_pretrained_no_processing(
        args.model, dtype=torch.bfloat16, device=args.device)
    tok = model.tokenizer
    digit_ids = [tok.encode(str(d), add_special_tokens=False) for d in range(10)]
    assert all(len(x) == 1 for x in digit_ids), f"digits are not single tokens: {digit_ids}"
    digit_ids = [x[0] for x in digit_ids]
    zero_id = digit_ids[0]
    ten = tok.encode("10", add_special_tokens=False)
    ten_id = ten[0] if len(ten) == 1 else None    # Llama 3 has a "10" token; Gemma/Qwen don't
    layers = list(range(model.cfg.n_layers))
    dirs = unit_directions(layers, args.directions,
                           with_chat=args.format == "chat" and args.model == "google/gemma-2-2b-it")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sfx = f"_{args.tag}" if args.tag else ""

    prompts = []
    for it in items:
        if args.format == "chat":
            text = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                           tokenize=False, add_generation_prompt=True)
            prompts.append(model.to_tokens(text, prepend_bos=False))  # template has <bos>
        else:
            prompts.append(model.to_tokens(completion_prompt(it["prompt"], args.framing)))
    pre = model.to_tokens(PREFILL if args.format == "chat" else " " + PREFILL, prepend_bos=False)
    one = model.to_tokens("1", prepend_bos=False)

    # ---- 1. probe projections at the final prompt token ----
    assert args.ablate == "none" or args.skip_dial, "--ablate only applies to the prefill part"
    if not args.skip_dial:
        t0 = time.time()
        dial_path = args.out_dir / f"dial{sfx}.csv"
        with open(dial_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["item_id", "set", "referent", "claim_id", "layer", *dirs])
            names = {f"blocks.{L}.hook_resid_post" for L in layers}
            for it, toks in zip(items, prompts):
                with torch.no_grad():
                    _, cache = model.run_with_cache(toks, names_filter=lambda n: n in names)
                for L in layers:
                    h = cache[f"blocks.{L}.hook_resid_post"][0, -1].float().cpu().numpy()
                    w.writerow([it["item_id"], it["set"], it["referent"], it["claim_id"], L,
                                *[f"{float(h @ dirs[k][L]):.4f}" for k in dirs]])
        print(f"dial: {len(items)} questions × {len(layers)} layers ({time.time() - t0:.0f}s) → {dial_path}")

    # ---- 2. prefill ----
    mults = [float(x) for x in args.mults.split(",") if x.strip()]
    conds = [c.strip() for c in args.conditions.split(",") if c.strip()]
    runs = [("none", 0.0)] + [(c, m) for c in conds for m in mults]
    vecs = {c: torch.tensor(v, dtype=torch.bfloat16, device=args.device)
            for c, v in build_vectors(conds, args.layer, args.directions).items()}
    abl = ablation_hooks(args.ablate, args.refusal, model.cfg.n_layers, args.device)
    pre_path = args.out_dir / f"prefill{sfx}_L{args.layer}.csv"
    t0 = time.time()
    with open(pre_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ablate", "condition", "layer", "mult", "item_id", "set", "referent", "claim_id",
                    "expected", "digit_mass", *[f"p{r}" for r in range(11)]])
        for n, (cond, mult) in enumerate(runs):
            for it, toks in zip(items, prompts):
                plen = toks.shape[1]
                hooks = list(abl) + ([] if cond == "none" else [(
                    f"blocks.{args.layer}.hook_resid_post",
                    make_steering_hook(vecs[cond], mult, plen))])
                x1 = torch.cat([toks, pre], dim=1)
                x2 = torch.cat([x1, one], dim=1)
                with torch.no_grad(), model.hooks(fwd_hooks=hooks):
                    probs = torch.softmax(model(x1)[0, -1].float(), -1)
                    p_first = probs[digit_ids].cpu().numpy()
                    p_ten = 0.0 if ten_id is None else float(probs[ten_id])
                    p_zero = float(torch.softmax(model(x2)[0, -1].float(), -1)[zero_id])
                p, e, mass = expected_rating(p_first, p_zero, p_ten)
                w.writerow([args.ablate, cond, args.layer, mult, it["item_id"], it["set"], it["referent"],
                            it["claim_id"], f"{e:.4f}", f"{mass:.4f}", *[f"{x:.5f}" for x in p]])
            f.flush()
            print(f"  prefill {n + 1}/{len(runs)} {cond} ×{mult:+g} ({time.time() - t0:.0f}s)")
    print(f"saved {pre_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

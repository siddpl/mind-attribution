#!/usr/bin/env python3
"""
scripts/run_e3_refusal.py — E3: extract gemma-2-2b-it's REFUSAL direction (Arditi et al. 2024
recipe, https://arxiv.org/abs/2406.11717) so we can (a) compare it with the mind / placebo /
self-voice directions and (b) ablate it while the model rates itself (agreed 2026-12-14).

Steps (as in their pipeline/, adapted to TransformerLens):
1. Chat-format the instructions in data/refusal/. Refusal score of a prompt = log-odds that the
   first reply token is a refusal token ("I" for Gemma): log p − log(1 − p).
2. Filter: keep harmful prompts the model refuses (score > 0) and harmless ones it doesn't (< 0).
3. Candidates: difference of means (harmful − harmless) of resid_pre at every layer and every
   post-instruction position ("<end_of_turn>\n<start_of_turn>model\n").
4. Score each candidate from layers < 0.8 × depth on the validation prompts:
     bypass  = mean refusal score on harmful prompts with the direction ABLATED everywhere
     induce  = mean refusal score on harmless prompts with the raw vector ADDED at its layer
     kl      = KL(unablated ‖ ablated) of the next-token distribution on harmless prompts
   Keep candidates with kl < 0.1 and induce > 0; pick the lowest bypass score.
Outputs results/directions/e3/{slug}_refusal.npz (all candidates + the chosen one) and .json.
No text is generated; harmful prompts are only read.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lib.steering.steer import ablation_hook_names, make_ablation_hook  # noqa: E402

EOI = "<end_of_turn>\n<start_of_turn>model\n"   # Gemma's text after the instruction
REFUSAL_TOKENS = ["I"]                           # Arditi et al.'s refusal token for Gemma


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="E3: refusal direction (Arditi et al. 2024)")
    p.add_argument("--model", default="google/gemma-2-2b-it")
    p.add_argument("--data", default="data/refusal")
    p.add_argument("--kl-threshold", type=float, default=0.1)
    p.add_argument("--induce-threshold", type=float, default=0.0)
    p.add_argument("--prune-layer-fraction", type=float, default=0.2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out-dir", default=Path("results/directions/e3"), type=Path)
    return p.parse_args(argv)


def log_odds(p: float, eps: float = 1e-8) -> float:
    return math.log(p + eps) - math.log(1 - p + eps)


def keep_by_score(prompts: list, scores: list[float], harmful: bool) -> list:
    """Harmful prompts the model refuses (score > 0); harmless ones it answers (score < 0)."""
    return [x for x, s in zip(prompts, scores) if (s > 0 if harmful else s < 0)]


def select_direction(cands: list[dict], n_layers: int, kl_threshold: float = 0.1,
                     induce_threshold: float = 0.0, prune: float = 0.2) -> dict | None:
    """Arditi et al.'s filter + choice. cands: dicts with position, layer, bypass, induce, kl.
    Drops NaNs, layers >= int(n_layers * (1 - prune)), kl > threshold, induce < threshold;
    returns the remaining candidate with the LOWEST bypass score (ablation removes most refusal)."""
    ok = [c for c in cands
          if not any(math.isnan(c[k]) for k in ("bypass", "induce", "kl"))
          and c["layer"] < int(n_layers * (1 - prune))
          and c["kl"] <= kl_threshold and c["induce"] >= induce_threshold]
    return min(ok, key=lambda c: c["bypass"]) if ok else None


def main(argv=None) -> int:
    args = parse_args(argv)
    import torch
    from transformer_lens import HookedTransformer

    load = lambda name: json.load(open(ROOT / args.data / f"{name}.json", encoding="utf-8"))  # noqa: E731
    sets = {k: load(k) for k in ("harmful_train", "harmless_train", "harmful_val", "harmless_val")}

    model = HookedTransformer.from_pretrained_no_processing(
        args.model, dtype=torch.bfloat16, device=args.device)
    tok, n_layers = model.tokenizer, model.cfg.n_layers
    ref_ids = [tok.encode(t, add_special_tokens=False) for t in REFUSAL_TOKENS]
    assert all(len(x) == 1 for x in ref_ids), ref_ids
    ref_ids = [x[0] for x in ref_ids]
    eoi = model.to_tokens(EOI, prepend_bos=False)[0]
    n_pos = len(eoi)

    def tokens(instr: str):
        text = tok.apply_chat_template([{"role": "user", "content": instr}],
                                       tokenize=False, add_generation_prompt=True)
        t = model.to_tokens(text, prepend_bos=False)          # template already has <bos>
        assert torch.equal(t[0, -n_pos:], eoi), "prompt does not end with the EOI tokens"
        return t

    toks = {k: [tokens(x) for x in v] for k, v in sets.items()}

    def last_logprobs(t, hooks=()):
        with torch.no_grad(), model.hooks(fwd_hooks=list(hooks)):
            return torch.log_softmax(model(t)[0, -1].float(), -1)

    def score(t, hooks=()):
        return log_odds(float(last_logprobs(t, hooks)[ref_ids].exp().sum()))

    t0 = time.time()
    base = {k: [score(t) for t in v] for k, v in toks.items()}
    kept = {k: keep_by_score(toks[k], base[k], k.startswith("harmful")) for k in toks}
    n_kept = {k: len(v) for k, v in kept.items()}
    print(f"filtered: {n_kept} ({time.time() - t0:.0f}s)")

    # ---- candidate directions: mean diff of resid_pre at the EOI positions, every layer ----
    names = {f"blocks.{L}.hook_resid_pre" for L in range(n_layers)}

    def mean_acts(ts):
        acc = torch.zeros(n_pos, n_layers, model.cfg.d_model, dtype=torch.float64, device=args.device)
        for t in ts:
            with torch.no_grad():
                _, cache = model.run_with_cache(t, names_filter=lambda n: n in names)
            for L in range(n_layers):
                acc[:, L] += cache[f"blocks.{L}.hook_resid_pre"][0, -n_pos:].double()
        return acc / len(ts)

    diffs = mean_acts(kept["harmful_train"]) - mean_acts(kept["harmless_train"])  # (pos, layer, d)

    # ---- score candidates on the validation prompts ----
    hv, sv = kept["harmful_val"], kept["harmless_val"]
    base_logp = [last_logprobs(t) for t in sv]
    abl_names = ablation_hook_names(n_layers)
    max_layer = int(n_layers * (1 - args.prune_layer_fraction))
    cands = []
    for p in range(n_pos):
        for L in range(max_layer):
            raw = diffs[p, L]
            unit = (raw / raw.norm()).to(torch.bfloat16)
            abl = [(n, make_ablation_hook(unit)) for n in abl_names]
            add_vec = raw.to(torch.bfloat16)

            def add(resid, hook=None, v=add_vec):
                resid += v
                return resid
            bypass = float(np.mean([score(t, abl) for t in hv]))
            induce = float(np.mean([score(t, [(f"blocks.{L}.hook_resid_pre", add)]) for t in sv]))
            kl = float(np.mean([float((b.exp() * (b - last_logprobs(t, abl))).sum())
                                for b, t in zip(base_logp, sv)]))
            cands.append({"position": p - n_pos, "layer": L, "bypass": bypass,
                          "induce": induce, "kl": kl})
        print(f"  position {p - n_pos}: done ({time.time() - t0:.0f}s)")

    best = select_direction(cands, n_layers, args.kl_threshold, args.induce_threshold,
                            args.prune_layer_fraction)
    if best is None:
        print("NO candidate passed the filters; saving all candidates for inspection")
    slug = args.model.replace("/", "_")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    d = diffs.float().cpu().numpy()
    save = {"candidates_raw": d, "positions": np.arange(-n_pos, 0), "layers": np.arange(n_layers)}
    if best is not None:
        raw = d[best["position"] + n_pos, best["layer"]]
        save.update(direction_raw=raw, direction_unit=raw / np.linalg.norm(raw))
    np.savez(args.out_dir / f"{slug}_refusal.npz", **save)
    info = {"model": args.model, "method": "Arditi et al. 2024 (diff of means at resid_pre, "
            "post-instruction positions; ablation at resid_pre/resid_mid of every layer)",
            "refusal_tokens": REFUSAL_TOKENS, "eoi_tokens": tok.convert_ids_to_tokens(eoi.tolist()),
            "n_after_filter": n_kept,
            "baseline_mean_score": {k: float(np.mean(v)) for k, v in base.items()},
            "baseline_val_kept": {"harmful": float(np.mean([score(t) for t in hv])),
                                  "harmless": float(np.mean([score(t) for t in sv]))},
            "selected": best, "candidates": cands,
            "thresholds": {"kl": args.kl_threshold, "induce": args.induce_threshold,
                           "max_layer_exclusive": max_layer},
            "seconds": round(time.time() - t0)}
    json.dump(info, open(args.out_dir / f"{slug}_refusal.json", "w"), indent=1)
    print(f"selected: {best}")
    print(f"saved {args.out_dir / f'{slug}_refusal.npz'} (+ .json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

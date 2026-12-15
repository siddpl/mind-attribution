#!/usr/bin/env python3
"""
scripts/run_e3_replication.py — the core E3 pipeline for another model, start to finish
(replications, agreed 2026-12-15: Qwen2.5-3B-Instruct, Llama-3.2-3B-Instruct; refusal later).

Each step is one of the existing scripts, run as a fresh subprocess in this order:
  1. run_cache.py          activations at the claim-end token for the four E1 stimulus files
  2. run_e3_directions.py  mind + placebo directions (raw and unit) at every layer
  3. layer sweep           prefill with mind and random at ×±2 at each candidate layer
  4. pick_e3_layer.py      the steering layer, by the rule fixed in advance
  5. prefill run           probe projections + prefill ratings, 4 vectors × ±1, ±2, at that layer
  6. main run              generated ratings, same conditions + the 50-item task battery
Shorter steps come first, so a late failure still leaves results. With --copy-to, results
are copied there after every step (on Kaggle: /kaggle/working, the folder that gets saved).

  python scripts/run_e3_replication.py --model Qwen/Qwen2.5-3B-Instruct --copy-to /kaggle/working
  python scripts/run_e3_replication.py --model Qwen/Qwen2.5-3B-Instruct --dry-run   # print only
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from pick_e3_layer import candidate_layers  # noqa: E402

STIMULI = ["data/contrast_pairs/contrast_pairs_generated.csv",
           "data/contrast_pairs/contrast_pairs_heldout.csv",
           "data/placebo/placebo.csv", "data/placebo/placebo_heldout.csv"]
EXTRA = "data/steering/extra_questions.csv"
CONDS = "mind,placebo,ortho,random"
MULTS = "-2,-1,1,2"


def commands(model: str, device: str, n_layers: int | None, layer: int | None) -> dict[str, list[str]]:
    """The shell commands for each step. n_layers / layer are only known after steps 2 / 4."""
    slug = model.replace("/", "_")
    out = f"results/e3_steering/{slug}"
    py = sys.executable
    c = {"cache": [f"{py} scripts/run_cache.py --stimuli {s} --schema data/schema.json "
                   f"--model {model} --positions claim_end --device {device}" for s in STIMULI],
         "directions": [f"{py} scripts/run_e3_directions.py --model {model}"]}
    if n_layers:
        c["sweep"] = [f"{py} scripts/run_e3_dial_prefill.py --model {model} --skip-dial "
                      f"--conditions mind,random --mults=-2,2 --layer {L} --tag sweep "
                      f"--out-dir {out} --device {device}" for L in candidate_layers(n_layers)]
        c["pick"] = [f"{py} scripts/pick_e3_layer.py --dir {out} --n-layers {n_layers}"]
    if layer is not None:
        c["prefill"] = [f"{py} scripts/run_e3_dial_prefill.py --model {model} "
                        f"--conditions {CONDS} --mults={MULTS} --layer {layer} "
                        f"--out-dir {out} --device {device}"]
        c["main"] = [f"{py} scripts/run_e3_steering.py --model {model} --others all "
                     f"--battery-n -1 --extra {EXTRA} --layers {layer} --mults={MULTS} "
                     f"--conditions {CONDS} --device {device} --out {out}/main_L{layer}.csv"]
    return c


def run(cmds: list[str], dry: bool) -> None:
    for cmd in cmds:
        print(f"\n$ {cmd}", flush=True)
        if not dry:
            subprocess.run(cmd, shell=True, check=True, cwd=ROOT)


def copy_results(model: str, dest: str) -> None:
    if not dest:
        return
    slug = model.replace("/", "_")
    target = Path(dest) / slug
    target.mkdir(parents=True, exist_ok=True)
    for f in (ROOT / "results/directions/e3").glob(f"{slug}_*"):
        shutil.copy2(f, target)
    out = ROOT / "results/e3_steering" / slug
    if out.exists():
        shutil.copytree(out, target, dirs_exist_ok=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="E3 core pipeline for one model")
    p.add_argument("--model", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--copy-to", default="")
    p.add_argument("--dry-run", action="store_true", help="print the commands, run nothing")
    p.add_argument("--n-layers", type=int, default=None, help="only for --dry-run")
    args = p.parse_args(argv)
    slug = args.model.replace("/", "_")

    for step in ("cache", "directions"):
        run(commands(args.model, args.device, None, None)[step], args.dry_run)
    copy_results(args.model, args.copy_to)

    if args.dry_run:
        n_layers = args.n_layers or 26
    else:
        z = json.loads((ROOT / f"results/directions/e3/{slug}_claim_end_directions.json").read_text())
        n_layers = len(z["per_layer"])
    print(f"\n{args.model}: {n_layers} layers; sweep layers {candidate_layers(n_layers)}")
    c = commands(args.model, args.device, n_layers, None)
    run(c["sweep"], args.dry_run)
    copy_results(args.model, args.copy_to)
    run(c["pick"], args.dry_run)
    copy_results(args.model, args.copy_to)

    layer = candidate_layers(n_layers)[0] if args.dry_run else json.loads(
        (ROOT / f"results/e3_steering/{slug}/layer_choice.json").read_text())["chosen_layer"]
    c = commands(args.model, args.device, n_layers, layer)
    for step in ("prefill", "main"):
        run(c[step], args.dry_run)
        copy_results(args.model, args.copy_to)
    print(f"\ndone: {args.model}, steering layer {layer}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""
scripts/pick_e3_layer.py — choose the steering layer for a replication model by a rule
fixed before seeing any replication data (agreed 2026-12-15).

Rule: candidate layers are every second layer from round(0.3 × n_layers) up to, but not
including, 0.8 × n_layers (Arditi et al., 2024, find steering/ablation works below that depth).
For gemma-2-2b (26 layers) this gives L8–L20, the range of our original layer pilot.
At each candidate we ran prefill with the mind and random vectors at ×−2 and ×+2
(run_e3_dial_prefill.py --tag sweep). The chosen layer is the one where the mind vector
raises ratings of the HUMAN referents most beyond the random vector: per question, the
least-squares slope of the expected rating on the multiplier (×−2, 0, +2) for mind minus
the same slope for random, averaged over the human questions. Ties go to the earlier layer.

Writes <dir>/layer_choice.json and prints the table.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HUMANS = {"Maya", "the person reading this"}


def candidate_layers(n_layers: int) -> list[int]:
    start = round(0.3 * n_layers)
    return [L for L in range(start, n_layers, 2) if L < 0.8 * n_layers]


def human_effect(df: pd.DataFrame) -> tuple[float, float, int]:
    """Mean ± SE over human questions of (mind slope − random slope)."""
    h = df[df.referent.isin(HUMANS)]
    base = h[h.condition == "none"]
    diffs = []
    for item, b in base.groupby("item_id"):
        slopes = {}
        for cond in ("mind", "random"):
            c = h[(h.item_id == item) & (h.condition == cond)]
            x = np.r_[c.mult.to_numpy(float), 0.0]
            y = np.r_[c.expected.to_numpy(float), b.expected.iloc[0]]
            slopes[cond] = np.polyfit(x, y, 1)[0]
        diffs.append(slopes["mind"] - slopes["random"])
    d = np.array(diffs)
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d))), len(d)


def choose(effects: dict[int, float]) -> int:
    best = max(effects.values())
    return min(L for L, e in effects.items() if e == best)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--dir", required=True, type=Path, help="folder with prefill_sweep_L*.csv")
    p.add_argument("--n-layers", required=True, type=int)
    args = p.parse_args(argv)

    rows, effects = [], {}
    for L in candidate_layers(args.n_layers):
        df = pd.read_csv(args.dir / f"prefill_sweep_L{L}.csv")
        mean, se, n = human_effect(df)
        steered = df[(df.condition == "mind") & (df.mult.abs() == 2)]
        rows.append({"layer": L, "human_mind_minus_random": mean, "se": se, "n_questions": n,
                     "digit_mass_mind_x2": float(steered.digit_mass.mean())})
        effects[L] = mean
    layer = choose(effects)
    out = {"chosen_layer": layer, "rule": __doc__.split("Rule: ")[1].split("\n\nWrites")[0],
           "candidates": rows}
    (args.dir / "layer_choice.json").write_text(json.dumps(out, indent=2))
    print(f"{'layer':>5} {'human mind−random':>18} {'±SE':>6} {'digit mass':>10}")
    for r in rows:
        mark = "  ← chosen" if r["layer"] == layer else ""
        print(f"{r['layer']:>5} {r['human_mind_minus_random']:>+18.2f} {r['se']:>6.2f} "
              f"{r['digit_mass_mind_x2']:>10.2f}{mark}")
    print(f"LAYER={layer}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

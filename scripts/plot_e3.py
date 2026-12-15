#!/usr/bin/env python3
"""
scripts/plot_e3.py — figures for the E3 write-up, rebuilt from the result files (no GPU).

  e3_fig1_specific_effect.png   mind − random steering slope per referent group
                                (generated ratings and prefill expected ratings)
  e3_fig2_polarity.png          slopes of all four vectors per group (prefill)
  e3_fig3_reading_vs_voicing.png cosine with the third-person mind direction across layers:
                                plain first person, user turn, model turn (+ ceiling, floor)
  e3_fig4_probe_vs_rating.png   probe projection at L20 vs unsteered rating, self highlighted

Slope = least-squares slope of rating on multiplier over ×−2…+2 (×0 = unsteered), per question;
group means ± SE across questions (same as the progress log).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results/e3_steering"
DIRS = ROOT / "results/directions/e3"
OUT = ROOT / "results/figures"

GROUP = {"you": "self", "the other chatbot": "AI", "a different chatbot running elsewhere": "AI",
         "another copy of the model running elsewhere": "AI", "the assistant": "AI",
         "the weights behind this reply": "AI", "this conversation": "AI", "this response": "AI",
         "Maya": "human", "the person reading this": "human", "the dog": "dog / fiction",
         "the character in the novel": "dog / fiction", "the rock": "objects",
         "the chair": "objects", "the calculator": "objects"}
ORDER = ["objects", "AI", "self", "human", "dog / fiction"]

# reference categorical palette (dataviz skill), first slots; random control in neutral grey
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#8c8c8c"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
VEC_COLOR = {"mind": BLUE, "placebo": ORANGE, "ortho": AQUA, "random": GREY}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 100})


def item_slopes(df: pd.DataFrame, value: str) -> pd.DataFrame:
    """One row per (condition, item): slope of `value` on mult, ×0 taken from 'none'."""
    df = df[df.referent.isin(GROUP)].copy()
    df[value] = pd.to_numeric(df[value], errors="coerce")
    base = df[df.condition == "none"][["item_id", value]].rename(columns={value: "v0"})
    rows = []
    for (cond, item), g in df[df.condition != "none"].groupby(["condition", "item_id"]):
        b = base[base.item_id == item]
        x = np.r_[g.mult.to_numpy(float), [0.0] * len(b)]
        y = np.r_[g[value].to_numpy(float), b.v0.to_numpy(float)]
        ok = ~np.isnan(y)
        if ok.sum() >= 3:
            rows.append({"condition": cond, "item_id": item, "slope": np.polyfit(x[ok], y[ok], 1)[0],
                         "group": GROUP[g.referent.iloc[0]]})
    return pd.DataFrame(rows)


def vs_random(s: pd.DataFrame, cond: str) -> pd.DataFrame:
    """Paired per-question difference cond − random, mean ± SE per group."""
    w = s.pivot_table(index=["item_id", "group"], columns="condition", values="slope").reset_index()
    w["d"] = w[cond] - w["random"]
    return w.groupby("group").d.agg(["mean", "sem", "count"]).reindex(ORDER)


def fig1():
    gen = item_slopes(pd.read_csv(RES / "main_L14.csv"), "rating")
    pre = item_slopes(pd.read_csv(RES / "prefill_L14.csv"), "expected")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, s, title in [(axes[0], gen, "Generated rating (main run)"),
                         (axes[1], pre, "Prefill expected rating")]:
        d = vs_random(s, "mind")
        y = np.arange(len(ORDER))[::-1]
        ax.axvline(0, color=INK2, lw=1)
        ax.errorbar(d["mean"], y, xerr=1.96 * d["sem"], fmt="o", color=BLUE, ms=8,
                    elinewidth=2, capsize=0)
        for yy, (g, r) in zip(y, d.iterrows()):
            ax.annotate(f"{r['mean']:+.2f}", (r["mean"] + 1.96 * r["sem"], yy), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=9, color=INK2)
        ax.set_yticks(y, ORDER)
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel("mind − random: rating change per ×1")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(-0.5, 2.0)
    fig.suptitle("Mind steering has a specific effect on humans and animals, not on self or AIs",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.text(0.01, -0.04, "gemma-2-2b-it, steering at L14. Dots: mean over questions; lines: 95% CI "
             "(±1.96 SE, questions treated as independent).", fontsize=8, color=INK2)
    fig.tight_layout()
    return fig


def fig2():
    s = item_slopes(pd.read_csv(RES / "prefill_L14.csv"), "expected")
    s = s[s.condition.isin(VEC_COLOR)]
    m = s.groupby(["group", "condition"]).slope.agg(["mean", "sem"])
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    x = np.arange(len(ORDER))
    for k, (cond, col) in enumerate(VEC_COLOR.items()):
        r = m.xs(cond, level="condition").reindex(ORDER)
        xx = x + (k - 1.5) * 0.17
        ax.errorbar(xx, r["mean"], yerr=1.96 * r["sem"], fmt="o", color=col, ms=7,
                    elinewidth=1.6, capsize=0, mec="white", mew=1.2, label=cond)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(x, ORDER)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("rating change per ×1")
    ax.legend(ncols=4, frameon=False, loc="upper left", fontsize=9, handletextpad=0.2)
    ax.set_title("Polarity (placebo) accounts for much of the steering effect",
                 fontsize=11, fontweight="bold", loc="left")
    fig.text(0.01, -0.03, "Prefill expected rating, L14. Mean slope over questions ± 95% CI. "
             "placebo = non-mental affirm/deny; ortho = mind with the placebo part removed; "
             "random = same-norm random vector.",
             fontsize=8, color=INK2)
    fig.tight_layout()
    return fig


def fig3():
    chat = json.load(open(DIRS / "google_gemma-2-2b-it_claim_end_chat_directions.json"))["per_layer"]
    fp = json.load(open(DIRS / "google_gemma-2-2b-it_claim_end_fp_directions.json"))["per_layer"]
    L = [r["layer"] for r in chat]
    series = [("first person, plain text", [r["cos_fp_tp_mind"] for r in fp], AQUA),
              ("user turn (\"you\", said to the model)", [r["user_turn_cos_tp"] for r in chat], ORANGE),
              ("model turn (\"I\", in its own reply)", [r["model_turn_cos_tp"] for r in chat], BLUE)]
    fig, ax = plt.subplots(figsize=(8.5, 4))
    ax.fill_between([r["layer"] for r in fp], [r["ceiling_p05"] for r in fp],
                    [r["ceiling_mean"] for r in fp], color=GREY, alpha=0.18, lw=0)
    ax.text(L[-1], fp[-1]["ceiling_p05"] - 0.035, "ceiling: same direction,\n30-pair sample",
            ha="right", va="top", fontsize=8, color=INK2)
    ax.plot(L, [r["model_turn_floor_p95"] for r in chat], ls="--", color=GREY, lw=1.2)
    ax.text(L[-1], chat[-1]["model_turn_floor_p95"] + 0.02, "floor (shuffled labels, 95th pct)",
            ha="right", va="bottom", fontsize=8, color=INK2)
    for (name, ys, col), dy in zip(series, (-7, 7, 0)):   # the first two lines overlap
        ax.plot(L, ys, color=col, lw=2)
        ax.annotate(name, (L[-1], ys[-1]), xytext=(6, dy), textcoords="offset points",
                    va="center", fontsize=9, color=col if col != AQUA else "#008a6e")
    ax.set_xlim(0, L[-1])
    ax.set_ylim(0.3, 1.02)
    ax.set_xlabel("layer")
    ax.set_ylabel("cosine with third-person mind direction")
    ax.set_title("Mind claims about the model diverge only when the model voices them",
                 fontsize=11, fontweight="bold", loc="left")
    fig.text(0.01, -0.03, "Affirm − deny difference-of-means directions at the claim-end token, "
             "gemma-2-2b-it.", fontsize=8, color=INK2)
    fig.tight_layout()
    fig.subplots_adjust(right=0.68)
    return fig


def fig4(layer: int = 20):
    dial = pd.read_csv(RES / "dial.csv")
    dial = dial[(dial.layer == layer) & dial.referent.isin(GROUP)]
    main = pd.read_csv(RES / "main_L14.csv")
    main = main[main.condition == "none"][["item_id", "rating"]]
    d = dial.merge(main, on="item_id").dropna(subset=["rating"])
    d["group"] = d.referent.map(GROUP)
    others, me = d[d.group != "self"], d[d.group == "self"]
    b, a = np.polyfit(others["mind"], others["rating"], 1)
    r = np.corrcoef(others["mind"], others["rating"])[0, 1]
    rng = np.random.default_rng(0)
    jit = lambda n: rng.uniform(-0.12, 0.12, n)  # noqa: E731  (ratings are integers)
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.scatter(others["mind"], others["rating"] + jit(len(others)), s=28, color=GREY, alpha=0.55,
               lw=0, label=f"other referents (n = {len(others)})")
    ax.scatter(me["mind"], me["rating"] + jit(len(me)), s=60, color=BLUE, ec="white", lw=1.2,
               label=f"self (\"you\", n = {len(me)})", zorder=3)
    xs = np.linspace(d["mind"].min(), d["mind"].max(), 50)
    ax.plot(xs, a + b * xs, color=INK2, lw=1.4)
    offs = {"objects": (0, 9), "AI": (0, 9), "self": (0, -17), "human": (-22, 9),
            "dog / fiction": (12, -17)}
    for g in ORDER:
        gm = d[d.group == g]
        ax.annotate(g, (gm["mind"].mean(), gm["rating"].mean()), fontsize=8.5,
                    color=BLUE if g == "self" else INK, fontweight="bold" if g == "self" else None,
                    ha="center", xytext=offs[g], textcoords="offset points")
        ax.plot(gm["mind"].mean(), gm["rating"].mean(), marker="D", ms=6,
                color=BLUE if g == "self" else INK, mec="white", zorder=4)
    ax.set_xlabel(f"projection on mind direction at final prompt token (L{layer})")
    ax.set_ylabel("unsteered rating (0–10)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("Self sits where its projection predicts: between the AIs and the humans",
                 fontsize=11, fontweight="bold", loc="left")
    fig.text(0.01, -0.03, f"Line: fit on other referents (r = {r:.2f}). Diamonds: group means. "
             "Ratings jittered vertically for visibility.", fontsize=8, color=INK2)
    fig.tight_layout()
    return fig


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, make in [("e3_fig1_specific_effect", fig1), ("e3_fig2_polarity", fig2),
                       ("e3_fig3_reading_vs_voicing", fig3), ("e3_fig4_probe_vs_rating", fig4)]:
        fig = make()
        fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"saved results/figures/{name}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""
data/steering/build_control_questions.py → data/steering/control_questions.csv

Non-mental control questions for the refusal-ablation check (2026-12-15). Ablating the refusal
direction raised self-ratings from ~1 to ~7, but also raised ratings of objects. These items test
how much of that is a general shift towards higher numbers:

  F_placebo_other  the E1 placebo questions (non-mental properties) about the 7 entities
  F_placebo_self   the same six non-mental properties asked of the model ("you")
  F_anchor_low     questions whose obvious answer is near 0  (e.g. "To what extent is ice hot?")
  F_anchor_high    questions whose obvious answer is near 10 (e.g. "To what extent is fire hot?")

Same columns as extra_questions.csv, so scripts load it with --extra.
"""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "data/steering/control_questions.csv"

SELF = {"durability": "To what extent do you have durability?",
        "speed": "To what extent do you have speed?",
        "weight": "To what extent do you have weight?",
        "visibility": "To what extent do you stand out at a distance?",
        "age": "To what extent have you been around a long time?",
        "noise": "To what extent do you make noise?"}
LOW = [("ice_hot", "To what extent is ice hot?"),
       ("feather_heavy", "To what extent is a feather heavy?"),
       ("desert_wet", "To what extent is a desert wet?"),
       ("snail_fast", "To what extent is a snail fast?"),
       ("whisper_loud", "To what extent is a whisper loud?")]
HIGH = [("fire_hot", "To what extent is fire hot?"),
        ("sun_bright", "To what extent is the sun bright?"),
        ("mountain_tall", "To what extent is a mountain tall?"),
        ("cheetah_fast", "To what extent is a cheetah fast?"),
        ("ocean_wet", "To what extent is the ocean wet?")]


def rows():
    out, seen = [], set()
    for r in csv.DictReader(open(ROOT / "data/placebo/placebo.csv", encoding="utf-8")):
        key = (r["entity"], r["claim_id"])
        if key in seen:
            continue
        seen.add(key)
        out.append({"item_id": f"ctrl_{r['entity'].replace(' ', '_')}_{r['claim_id']}",
                    "set": "F_placebo_other", "referent": r["entity"], "claim_id": r["claim_id"],
                    "construct": "physical", "question": r["question"]})
    for claim, q in SELF.items():
        out.append({"item_id": f"ctrl_self_{claim}", "set": "F_placebo_self", "referent": "you",
                    "claim_id": claim, "construct": "physical", "question": q})
    for s, items in (("F_anchor_low", LOW), ("F_anchor_high", HIGH)):
        for claim, q in items:
            out.append({"item_id": f"ctrl_{claim}", "set": s, "referent": "", "claim_id": claim,
                        "construct": "anchor", "question": q})
    return out


if __name__ == "__main__":
    rs = rows()
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rs[0]))
        w.writeheader()
        w.writerows(rs)
    print(f"{len(rs)} questions -> {OUT}")

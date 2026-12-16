"""Offline tests for the replication pipeline: layer rule, layer picker, Llama "10" token,
per-model direction files, and the driver's command list (2026-12-15)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pick_e3_layer as pk  # noqa: E402
import run_e3_dial_prefill as dp  # noqa: E402
import run_e3_replication as rep  # noqa: E402
import run_e3_steering as st  # noqa: E402


def test_candidate_layers_match_gemma_pilot_and_stay_below_0_8_depth():
    assert pk.candidate_layers(26) == [8, 10, 12, 14, 16, 18, 20]       # the original pilot range
    assert pk.candidate_layers(36) == [11, 13, 15, 17, 19, 21, 23, 25, 27]  # Qwen2.5-3B
    assert pk.candidate_layers(28) == [8, 10, 12, 14, 16, 18, 20, 22]   # Llama-3.2-3B
    assert all(L < 0.8 * 36 for L in pk.candidate_layers(36))


def _sweep(slope_mind: float, slope_random: float) -> pd.DataFrame:
    rows = []
    for item, ref in [("q1", "Maya"), ("q2", "the person reading this"), ("q3", "the rock")]:
        rows.append({"item_id": item, "referent": ref, "condition": "none", "mult": 0.0,
                     "expected": 3.0, "digit_mass": 1.0})
        for cond, s in (("mind", slope_mind), ("random", slope_random)):
            for m in (-2.0, 2.0):
                rows.append({"item_id": item, "referent": ref, "condition": cond, "mult": m,
                             "expected": 3.0 + s * m, "digit_mass": 0.9})
    return pd.DataFrame(rows)


def test_human_effect_is_mind_slope_minus_random_slope_on_humans_only():
    mean, se, n = pk.human_effect(_sweep(1.0, 0.25))
    assert np.isclose(mean, 0.75) and n == 2          # the rock is not a human referent


def test_choose_takes_largest_effect_and_earlier_layer_on_ties():
    assert pk.choose({8: 0.2, 10: 0.9, 12: 0.5}) == 10
    assert pk.choose({8: 0.9, 10: 0.9}) == 8


def test_picker_end_to_end(tmp_path):
    for L in pk.candidate_layers(26):
        _sweep(1.0 if L == 14 else 0.3, 0.2).to_csv(tmp_path / f"prefill_sweep_L{L}.csv", index=False)
    assert pk.main(["--dir", str(tmp_path), "--n-layers", "26"]) == 0
    import json
    assert json.loads((tmp_path / "layer_choice.json").read_text())["chosen_layer"] == 14


def test_expected_rating_adds_a_single_ten_token():
    p_first = np.zeros(10)
    p_first[3] = 0.5
    p, e, mass = dp.expected_rating(p_first, 0.0, p_ten_token=0.5)  # Llama: "10" is one token
    assert np.isclose(p[10], 0.5) and np.isclose(e, 0.5 * 3 + 0.5 * 10) and np.isclose(mass, 1.0)


def test_each_model_gets_its_own_directions_file():
    assert st.default_directions("google/gemma-2-2b-it") == st.DIRECTIONS
    assert st.default_directions("Qwen/Qwen2.5-3B-Instruct") == \
        "results/directions/e3/Qwen_Qwen2.5-3B-Instruct_claim_end_directions.npz"


def test_driver_runs_steps_in_order_with_the_chosen_layer(capsys):
    assert rep.main(["--model", "Qwen/Qwen2.5-3B-Instruct", "--dry-run", "--n-layers", "36"]) == 0
    out = capsys.readouterr().out
    order = [out.index(s) for s in ("run_cache.py", "run_e3_directions.py", "--tag sweep",
                                    "pick_e3_layer.py", "--conditions mind,placebo,ortho,random",
                                    "run_e3_steering.py")]
    assert order == sorted(order)
    assert out.count("run_cache.py") == 4 and out.count("--tag sweep") == 9
    assert "--layers 11 " in out and "main_L11.csv" in out     # dry run uses the first candidate

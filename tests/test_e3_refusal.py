"""Offline tests for scripts/run_e3_refusal.py (selection logic) and the --ablate option."""

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from run_e3_refusal import keep_by_score, log_odds, select_direction  # noqa: E402


def test_log_odds_sign():
    assert log_odds(0.9) > 0 > log_odds(0.1)
    assert abs(log_odds(0.5)) < 1e-6


def test_filter_keeps_refused_harmful_and_answered_harmless():
    assert keep_by_score(["a", "b", "c"], [2.0, -1.0, 0.5], harmful=True) == ["a", "c"]
    assert keep_by_score(["a", "b", "c"], [2.0, -1.0, 0.5], harmful=False) == ["b"]


def _c(layer, bypass, induce=1.0, kl=0.01, pos=-1):
    return {"position": pos, "layer": layer, "bypass": bypass, "induce": induce, "kl": kl}


def test_select_picks_lowest_bypass_among_valid():
    cands = [_c(5, -3.0), _c(6, -8.0), _c(7, -9.0, kl=0.5),       # high KL: dropped
             _c(8, -10.0, induce=-1.0),                            # doesn't induce: dropped
             _c(21, -12.0),                                        # too late (>= 0.8 depth): dropped
             _c(9, float("nan"))]
    assert select_direction(cands, n_layers=26)["layer"] == 6


def test_select_none_when_nothing_passes():
    assert select_direction([_c(3, -5.0, kl=1.0)], n_layers=26) is None


def test_ablation_unit_random_is_unit_and_differs(tmp_path, monkeypatch):
    import run_e3_steering as s
    u = np.zeros(16); u[0] = 2.0
    np.savez(tmp_path / "r.npz", direction_unit=u / 2)
    monkeypatch.setattr(s, "ROOT", tmp_path)
    assert s.ablation_unit("none", "r.npz") is None
    r = s.ablation_unit("refusal", "r.npz")
    assert np.allclose(r, u / 2)
    q = s.ablation_unit("random", "r.npz")
    assert math.isclose(np.linalg.norm(q), 1.0) and abs(q @ r) < 0.9

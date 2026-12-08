"""Checks of scripts/decoder_study_select.py, the decoder study's decision rules (offline)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "decoder_study_select", Path(__file__).resolve().parent.parent / "scripts" / "decoder_study_select.py"
)
sel = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(sel)

SUITES = sel.pc.SUITES
CONFIG = {"policy": "tinker", "starts": "fresh", "action_format": "spaced", "stats_file": "s.json", "stats_sha256": "x",
          "temperature": 1.0, "effort": 0.0, "max_tokens": 160, "run_dir": "runs/libero4_v1", "dataset_dir": None,
          "truncate_steps": 0, "simulator": {"mujoco": "3.3.2"}, "env_per_episode": True,
          "model_path": "ckpt"}  # fmt: skip
DECODERS = {
    "B0": {"samples": 16, "exec_horizon": 4},
    "C1": {"samples": 8, "exec_horizon": 2, "ensemble": "overlap"},
    "C2": {"samples": 16, "exec_horizon": 4, "pool_model_path": "other"},
    "C3": {"samples": 8, "exec_horizon": 2, "ensemble": "overlap", "pool_model_path": "other"},
    "C4": {"samples": 16, "exec_horizon": 4, "temperature": 1.2},
}


def _write(tmp_path, name, trials, wins: int, tokens: int = 100, flip: int = 0, **extra) -> Path:
    keys = [(s, t, k) for s in SUITES for t in range(10) for k in trials]
    won = set(keys[flip : flip + wins])
    rows = [{"suite": s, "task_id": t, "trial": k, "success": (s, t, k) in won, "env_resets_before": 0,
             "source_digest": "d1", "sampled_tokens": tokens} for s, t, k in keys]  # fmt: skip
    path = tmp_path / f"study_{name}_fresh_t{trials[0]}-{trials[-1]}.json"
    config = {**CONFIG, "trial_start": trials[0], **DECODERS[name], **extra}
    path.write_text(json.dumps({"config": config, "episodes": rows}))
    return path


def test_screen_advances_the_top_candidate_with_the_tie_breaks(tmp_path):
    t = sel.SCREEN_TRIALS
    b0 = _write(tmp_path, "B0", t, 180)
    c1, c2, c3 = _write(tmp_path, "C1", t, 185, tokens=90), _write(tmp_path, "C2", t, 185, tokens=80), _write(tmp_path, "C3", t, 170)
    report = sel.screen(b0, [c1, c2, c3])
    assert report["problems"] == [] and report["top"] == "C2" and report["advance"]  # tie on 185: fewer tokens
    assert [r["name"] for r in report["ranked"]] == ["C2", "C1", "C3"]
    c2 = _write(tmp_path, "C2", t, 185, tokens=90)
    assert sel.screen(b0, [c1, c2, c3])["top"] == "C1"  # full tie: the earlier name
    low = sel.screen(_write(tmp_path, "B0", t, 190), [c1, c2, c3])
    assert low["top"] == "C1" and not low["advance"] and low["decision"].startswith("stop")
    level = sel.screen(_write(tmp_path, "B0", t, 185), [c1])
    assert level["advance"]  # a tie with B0 advances


def test_screen_ranks_the_temperature_candidate_c4_like_the_others(tmp_path):
    t = sel.SCREEN_TRIALS
    b0 = _write(tmp_path, "B0", t, 180, tokens=100)
    c1, c2, c3 = (_write(tmp_path, n, t, 182, tokens=100) for n in ("C1", "C2", "C3"))
    c4 = _write(tmp_path, "C4", t, 183, tokens=100)
    report = sel.screen(b0, [c1, c2, c3, c4])
    assert report["problems"] == [] and report["top"] == "C4" and report["advance"]  # most successes
    assert [r["name"] for r in report["ranked"]] == ["C4", "C1", "C2", "C3"]
    c4 = _write(tmp_path, "C4", t, 182, tokens=100)
    assert sel.screen(b0, [c1, c2, c3, c4])["top"] == "C1"  # full tie: the earlier name
    c4 = _write(tmp_path, "C4", t, 182, tokens=90)
    assert sel.screen(b0, [c1, c2, c3, c4])["top"] == "C4"  # tie on successes: fewer sampled tokens
    low = sel.screen(_write(tmp_path, "B0", t, 190), [c1, c2, c3, c4])
    assert low["top"] == "C4" and not low["advance"]  # the gate applies to C4 too
    # C4 may differ from B0 in temperature only; another setting is still refused.
    assert sel.screen(b0, [_write(tmp_path, "C4", t, 183, max_tokens=200)])["problems"]


def test_screen_refuses_runs_that_are_not_paired(tmp_path):
    t = sel.SCREEN_TRIALS
    b0 = _write(tmp_path, "B0", t, 180)
    assert sel.screen(b0, [_write(tmp_path, "C1", t, 185, effort=0.5)])["problems"]
    assert sel.screen(b0, [_write(tmp_path, "C1", list(range(25, 30)), 185)])["problems"]  # other starts


def test_confirm_decides_the_official_run(tmp_path):
    t = sel.CONFIRM_TRIALS
    b0 = _write(tmp_path, "B0", t, 356)
    significant = sel.confirm(b0, _write(tmp_path, "C1", t, 372))  # 16 extra wins, none lost
    assert significant["official_run"] and "significant" in significant["decision"]
    level = sel.confirm(b0, _write(tmp_path, "C1", t, 356, flip=10))  # 10 lost, 10 won
    assert level["official_run"] and "not significant" in level["decision"]
    worse = sel.confirm(b0, _write(tmp_path, "C1", t, 355))
    assert not worse["official_run"] and worse["decision"].startswith("no official run")
    warm = sel.confirm(b0, _write(tmp_path, "C4", t, 372))
    assert warm["official_run"] and warm["decision"].startswith("official run of C4")

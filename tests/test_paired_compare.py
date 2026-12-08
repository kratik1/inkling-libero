"""Checks of scripts/paired_compare.py (offline; no simulator, no API)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "paired_compare", Path(__file__).resolve().parent.parent / "scripts" / "paired_compare.py"
)
pc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(pc)

KEYS = [(s, t, k) for s in pc.SUITES for t in range(10) for k in range(5, 15)]
CONFIG = {"policy": "tinker", "starts": "fresh", "action_format": "spaced", "stats_file": "s.json",
          "stats_sha256": "x", "exec_horizon": 4, "temperature": 1.0, "samples": 16, "effort": 0.0,
          "max_tokens": 160, "run_dir": "runs/libero4_v1", "dataset_dir": None, "truncate_steps": 0,
          "simulator": {"mujoco": "3.3.2"}, "trial_start": 5, "env_per_episode": True}  # fmt: skip


def _write(path: Path, model: str, wins: set, **row_extra) -> Path:
    rows = [{"suite": s, "task_id": t, "trial": k, "success": (s, t, k) in wins, "env_resets_before": 0,
             "source_digest": "79ff", **row_extra} for s, t, k in KEYS]  # fmt: skip
    path.write_text(json.dumps({"config": {**CONFIG, "model_path": model}, "episodes": rows}))
    return path


def test_exact_mcnemar_matches_hand_values():
    assert pc.exact_mcnemar(0, 0) == (1.0, 1.0)
    one, two = pc.exact_mcnemar(3, 12)  # P(X >= 12 | n 15) = (455 + 105 + 15 + 1) / 32768
    assert one == pytest.approx(576 / 32768) and two == pytest.approx(2 * 576 / 32768)
    assert pc.exact_mcnemar(12, 3)[0] == pytest.approx(1 - (1 + 15 + 105) / 32768)  # P(X >= 3 | n 15)
    assert pc.exact_mcnemar(0, 5)[0] == pytest.approx(1 / 32)  # 5 of 5 discordant: p = 1/32 < 0.05


def test_compare_counts_flips_and_decides(tmp_path):
    base = set(KEYS[:300])
    challenger = (base - set(KEYS[:2])) | set(KEYS[300:315])  # loses 2, gains 15
    report = pc.compare(_write(tmp_path / "a.json", "inc", base), _write(tmp_path / "b.json", "chal", challenger),
                        list(range(5, 15)))  # fmt: skip
    assert report["problems"] == []
    assert report["table"] == {"both": 298, "incumbent_only": 2, "challenger_only": 15, "neither": 85}
    assert report["incumbent"]["successes"] == 300 and report["challenger"]["successes"] == 313
    assert sum(r["challenger_only"] for r in report["per_suite"].values()) == 15
    assert report["mcnemar_one_sided_p"] < 0.05 and report["decision"] == "challenger replaces incumbent"
    report = pc.compare(tmp_path / "b.json", tmp_path / "a.json", list(range(5, 15)))  # reversed roles
    assert report["decision"] == "incumbent stays"


def test_compare_refuses_runs_that_are_not_paired(tmp_path):
    a = _write(tmp_path / "a.json", "inc", set())
    assert pc.compare(a, a, list(range(5, 15)))["problems"]  # same checkpoint
    b = _write(tmp_path / "b.json", "chal", set(), env_resets_before=2)
    assert any("env_resets_before" in p for p in pc.compare(a, b, list(range(5, 15)))["problems"])
    b = _write(tmp_path / "b.json", "chal", set(), source_digest="other")
    assert any("source digests differ" in p for p in pc.compare(a, b, list(range(5, 15)))["problems"])
    data = json.loads(a.read_text())
    data["config"]["samples"], data["config"]["model_path"] = 8, "chal"
    (tmp_path / "c.json").write_text(json.dumps(data))
    assert any("samples differs" in p for p in pc.compare(a, tmp_path / "c.json", list(range(5, 15)))["problems"])
    data = json.loads(a.read_text())
    data["episodes"], data["config"]["model_path"] = data["episodes"][:-1], "chal"
    (tmp_path / "d.json").write_text(json.dumps(data))
    assert any("missing" in p for p in pc.compare(a, tmp_path / "d.json", list(range(5, 15)))["problems"])
    assert any("missing" in p for p in pc.compare(a, _write(tmp_path / "e.json", "chal", set()), list(range(0, 10)))["problems"])


def test_decoder_comparison_allows_only_decoder_settings_to_differ(tmp_path):
    a = _write(tmp_path / "a.json", "ckpt", set(KEYS[:300]))
    data = json.loads(a.read_text())
    data["config"].update(ensemble="overlap", exec_horizon=2, samples=8)  # same checkpoint, other decoder
    data["episodes"] = [{**r, "success": r["success"] or i in range(300, 312)} for i, r in enumerate(data["episodes"])]
    (tmp_path / "b.json").write_text(json.dumps(data))
    trials = list(range(5, 15))
    without = pc.compare(a, tmp_path / "b.json", trials)
    assert any("exec_horizon differs" in p for p in without["problems"])
    assert any("same checkpoint" in p for p in without["problems"])
    report = pc.compare(a, tmp_path / "b.json", trials, decoders_may_differ=True)
    assert report["problems"] == [] and report["table"]["challenger_only"] == 12
    assert report["challenger"]["ensemble"] == "overlap" and report["incumbent"]["ensemble"] == "none"  # old file: off
    assert report["decision"] == "challenger replaces incumbent"
    # The sampling temperature is a decoder setting (candidate C4 of the plan).
    warm = json.loads((tmp_path / "b.json").read_text())
    warm["config"].update(ensemble="none", exec_horizon=4, samples=16, temperature=1.2)
    (tmp_path / "w.json").write_text(json.dumps(warm))
    assert pc.compare(a, tmp_path / "w.json", trials)["problems"]
    report = pc.compare(a, tmp_path / "w.json", trials, decoders_may_differ=True)
    assert report["problems"] == [] and report["challenger"]["temperature"] == 1.2
    assert report["incumbent"]["temperature"] == 1.0
    # Still refused: a non-decoder setting, other starts, reused envs, other code, or nothing different.
    for change in ({"effort": 0.5}, {"starts": "official"}, {"max_tokens": 200}):
        bad = json.loads((tmp_path / "b.json").read_text())
        bad["config"].update(change)
        (tmp_path / "c.json").write_text(json.dumps(bad))
        assert pc.compare(a, tmp_path / "c.json", trials, decoders_may_differ=True)["problems"], change
    bad = json.loads((tmp_path / "b.json").read_text())
    bad["episodes"][0]["source_digest"] = "other"
    (tmp_path / "c.json").write_text(json.dumps(bad))
    assert pc.compare(a, tmp_path / "c.json", trials, decoders_may_differ=True)["problems"]
    bad["episodes"][0].update(source_digest="79ff", env_resets_before=1)
    (tmp_path / "c.json").write_text(json.dumps(bad))
    assert pc.compare(a, tmp_path / "c.json", trials, decoders_may_differ=True)["problems"]
    assert any("nothing is compared" in p for p in pc.compare(a, a, trials, decoders_may_differ=True)["problems"])


def test_old_files_read_with_the_decoder_options_off(tmp_path):
    a = _write(tmp_path / "a.json", "inc", set(KEYS[:10]))
    data = json.loads(a.read_text())
    data["config"].update(model_path="chal", **pc.DEFAULTS)  # a new file with every option off
    (tmp_path / "b.json").write_text(json.dumps(data))
    assert pc.compare(a, tmp_path / "b.json", list(range(5, 15)))["problems"] == []

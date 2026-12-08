"""Checks of the LIBERO evaluation runner: summaries, fallbacks, start states, metadata.

    echo N | python -m pytest tests/test_libero_eval.py -s

The test_sim_* tests build LIBERO envs (at most two simulator processes at a
time) and take a few minutes; -k "not sim" skips them, -s shows the numbers.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys

import numpy as np
import pytest

from inkling_libero import libero_eval
from inkling_libero.libero_common import ACTION_DIM, CHUNK
from inkling_libero.libero_env import MAX_STEPS, NOOP_ACTION, LiberoEnv

LIMIT = MAX_STEPS["libero_spatial"]


@pytest.fixture(autouse=True)
def manifest(tmp_path, monkeypatch):
    """No test may append to the repository's real results manifest."""
    path = tmp_path / "results_manifest.jsonl"
    monkeypatch.setattr(libero_eval, "MANIFEST_PATH", path)
    return path


# ------------------------------------------------------------- fakes


class FakeEnv:
    suite_name, instruction = "libero_spatial", "task"

    def __init__(self):
        self.actions = []

    def reset(self, init_state):
        self.actions = []

    def observe(self):
        return {"images": {}}

    def step(self, action):
        self.actions.append(np.asarray(action, dtype=np.float32).copy())
        return False


class ScriptedPolicy:
    """Replies with the given chunks in turn, then garbage (no actions) forever."""

    def __init__(self, chunks=(), truncated=False):
        self.chunks, self.truncated, self.calls = list(chunks), truncated, 0

    def act(self, instruction, images):
        self.calls += 1
        actions = self.chunks.pop(0) if self.chunks else np.zeros((0, ACTION_DIM), dtype=np.float32)
        return actions, {"latency": 0.0, "prompt_tokens": 1, "sampled_tokens": 1,
                         "truncated": self.truncated, "text": "garbage"}  # fmt: skip


def row(task_id: int, trial: int, success: bool = False) -> dict:
    return {
        "suite": "libero_spatial", "task_id": task_id, "trial": trial, "instruction": f"task {task_id}",
        "success": success, "steps": 220, "model_calls": 28, "unparsed_calls": 0, "short_calls": 0,
        "truncated_calls": 0, "latency": 1.0, "prompt_tokens": 1, "sampled_tokens": 1,
    }  # fmt: skip


# ------------------------------------------------------ malformed replies


def test_garbage_replies_hold_still_and_ask_once_per_chunk():
    env, policy = FakeEnv(), ScriptedPolicy()
    result = libero_eval.run_episode(env, None, policy, CHUNK)
    assert result["steps"] == LIMIT
    assert policy.calls == result["model_calls"] == result["unparsed_calls"]
    assert policy.calls <= math.ceil(LIMIT / CHUNK), policy.calls
    arm = np.stack(env.actions)
    assert np.all(arm[:, :-1] == 0.0), "the arm must not move on garbage replies"
    assert np.all(arm[:, -1] == NOOP_ACTION[-1]), "at episode start the gripper stays open"
    print(f"\n{policy.calls} calls for {LIMIT} steps of garbage (ceil = {math.ceil(LIMIT / CHUNK)})")


def test_garbage_after_a_valid_chunk_keeps_the_last_gripper_command():
    moving = np.full((CHUNK, ACTION_DIM), 0.3, dtype=np.float32)
    moving[:, -1] = 1.0  # gripper closed
    env, policy = FakeEnv(), ScriptedPolicy([moving])
    libero_eval.run_episode(env, None, policy, CHUNK)
    after = np.stack(env.actions[CHUNK:])
    assert np.all(after[:, :-1] == 0.0) and np.all(after[:, -1] == 1.0)
    assert policy.calls <= math.ceil(LIMIT / CHUNK)


def test_garbage_with_a_shorter_exec_horizon():
    env, policy = FakeEnv(), ScriptedPolicy()
    libero_eval.run_episode(env, None, policy, 4)
    assert policy.calls <= math.ceil(LIMIT / 4) and len(env.actions) == LIMIT


def test_truncated_and_short_calls_are_counted():
    short = np.zeros((3, ACTION_DIM), dtype=np.float32)
    result = libero_eval.run_episode(FakeEnv(), None, ScriptedPolicy([short], truncated=True), CHUNK)
    assert result["short_calls"] == 1
    assert result["truncated_calls"] == result["model_calls"]
    summary = libero_eval.summarise([{**row(0, 0), **result}], {"starts": "official", "samples": 1, "temperature": 0.0})
    for level in (summary["tasks"]["libero_spatial/0"], summary["suites"]["libero_spatial"], summary["overall"]):
        assert level["truncated_calls"] == result["model_calls"] and level["short_calls"] == 1
        assert level["starts"] == "official"


# ------------------------------------------------------------- summaries


def test_select_episodes_refuses_duplicates_and_missing():
    with pytest.raises(SystemExit, match="twice"):
        libero_eval.select_episodes([row(0, 0), row(0, 0)], [("libero_spatial", 0, 0)])
    with pytest.raises(SystemExit, match="not in the log"):
        libero_eval.select_episodes([row(0, 0)], [("libero_spatial", 0, 1)])
    picked = libero_eval.select_episodes([row(1, 0), row(0, 1), row(0, 0)], [("libero_spatial", 0, 1), ("libero_spatial", 0, 0)])
    assert [(e["task_id"], e["trial"]) for e in picked] == [(0, 0), (0, 1)]


class _NoPool:
    """Stands in for the process pool: the tests below must never start a simulator."""

    def __init__(self, *args, **kwargs):
        raise RuntimeError("no simulator in this test")


def _log_with(tmp_path, monkeypatch, rows: list[dict], *extra: str):
    """Write a real run's log header via main(), then the given rows."""
    out = tmp_path / "run.json"
    monkeypatch.setattr(libero_eval, "ProcessPoolExecutor", _NoPool)
    monkeypatch.setattr(sys, "argv", ["libero_eval", "--policy", "hold", "--suites", "libero_spatial",
                                      "--tasks", "0", "1", "--trials", "2", "--out", str(out), *extra])  # fmt: skip
    with pytest.raises(RuntimeError, match="no simulator"):
        libero_eval.main()
    log = out.with_suffix(".episodes.jsonl")
    with open(log, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return out


def test_resumed_subset_summarises_only_the_request(tmp_path, monkeypatch):
    # The reported case: a log covering tasks 0 and 1, then a request for task 0 only.
    out = _log_with(tmp_path, monkeypatch, [row(0, 0, True), row(0, 1), row(1, 0, True), row(1, 1, True)])
    monkeypatch.setattr(sys, "argv", ["libero_eval", "--policy", "hold", "--suites", "libero_spatial",
                                      "--tasks", "0", "--trials", "2", "--out", str(out)])  # fmt: skip
    libero_eval.main()
    result = json.loads(out.read_text())
    assert list(result["summary"]["tasks"]) == ["libero_spatial/0"]
    assert result["summary"]["overall"]["episodes"] == 2 and result["summary"]["overall"]["successes"] == 1
    assert [(e["task_id"], e["trial"]) for e in result["episodes"]] == [(0, 0), (0, 1)]

    # and a subset of trials
    monkeypatch.setattr(sys, "argv", ["libero_eval", "--policy", "hold", "--suites", "libero_spatial",
                                      "--tasks", "0", "1", "--trials", "1", "--out", str(out)])  # fmt: skip
    libero_eval.main()
    result = json.loads(out.read_text())
    assert [(e["task_id"], e["trial"]) for e in result["episodes"]] == [(0, 0), (1, 0)]
    assert result["summary"]["overall"]["successes"] == 2


def test_duplicate_log_rows_stop_the_run(tmp_path, monkeypatch):
    out = _log_with(tmp_path, monkeypatch, [row(0, 0), row(0, 0)])
    monkeypatch.setattr(sys, "argv", ["libero_eval", "--policy", "hold", "--suites", "libero_spatial",
                                      "--tasks", "0", "--trials", "1", "--out", str(out)])  # fmt: skip
    with pytest.raises(SystemExit, match="twice"):
        libero_eval.main()


def test_official_and_fresh_results_cannot_mix(tmp_path, monkeypatch):
    out = _log_with(tmp_path, monkeypatch, [row(0, 0)])
    header = json.loads(out.with_suffix(".episodes.jsonl").read_text().splitlines()[0])["config"]
    assert header["starts"] == "official"
    monkeypatch.setattr(sys, "argv", ["libero_eval", "--policy", "hold", "--suites", "libero_spatial",
                                      "--tasks", "0", "--trials", "1", "--starts", "fresh", "--out", str(out)])  # fmt: skip
    with pytest.raises(SystemExit, match="different settings"):
        libero_eval.main()


def test_output_records_versions_and_git_state(tmp_path, monkeypatch):
    out = _log_with(tmp_path, monkeypatch, [row(0, 0)])
    monkeypatch.setattr(sys, "argv", ["libero_eval", "--policy", "hold", "--suites", "libero_spatial",
                                      "--tasks", "0", "--trials", "1", "--out", str(out)])  # fmt: skip
    libero_eval.main()
    config = json.loads(out.read_text())["config"]
    env = config["environment"]
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    assert env["git_commit"] == head and isinstance(env["git_dirty"], bool)
    assert env["mujoco"] == "3.3.2" and env["robosuite"] and env["hf_libero"]
    assert config["simulator"] == {k: env[k] for k in ("mujoco", "robosuite", "hf_libero")}
    assert env["episode_git_commits"] == ["not recorded"]  # the hand-written row has none
    print("\nenvironment:", env)


# ------------------------------------------------------ fresh starts (simulator)


def _free_joint_xyz(env: LiberoEnv) -> np.ndarray:
    sim = env._robosuite.sim
    model = sim.model
    return np.stack(
        [sim.data.qpos[model.jnt_qposadr[j] : model.jnt_qposadr[j] + 3] for j in range(model.njnt)
         if model.jnt_type[j] == 0]  # free joints: the loose objects
    )  # fmt: skip


_HASH_SNIPPET = (
    "import hashlib; from inkling_libero.libero_env import LiberoEnv; "
    "from inkling_libero.libero_eval import fresh_start; "
    "env = LiberoEnv('libero_spatial', 0); "
    "print('HASH', hashlib.sha256(fresh_start(env, 3).tobytes()).hexdigest())"
)


def test_sim_fresh_starts_are_deterministic_across_processes():
    import hashlib

    env = LiberoEnv("libero_spatial", 0)
    first = libero_eval.fresh_start(env, 3)
    libero_eval.fresh_start(env, 7)  # something else in between
    again = libero_eval.fresh_start(env, 3)
    env.close()
    assert np.array_equal(first, again)
    other = subprocess.run([sys.executable, "-c", _HASH_SNIPPET], input="N\n", capture_output=True, text=True)
    digest = [line.split()[1] for line in other.stdout.splitlines() if line.startswith("HASH")]
    assert digest == [hashlib.sha256(first.tobytes()).hexdigest()], other.stderr[-2000:]
    print(f"\nfresh start (task 0, trial 3) identical twice in one process and in a new process: {digest[0][:16]}")


@pytest.mark.parametrize("task_id", [0, 1])
def test_sim_fresh_starts_are_not_official_ones(task_id):
    env = LiberoEnv("libero_spatial", task_id)
    fresh = np.stack([libero_eval.fresh_start(env, trial) for trial in range(5)])
    official = env.init_states
    env.close()
    distance = np.abs(fresh[:, None, :] - official[None, :, :]).max(axis=2)  # [5 fresh, 50 official]
    print(f"\ntask {task_id}: smallest max-abs state difference, 5 fresh vs 50 official: {distance.min():.4f}")
    assert distance.min() > 1e-3
    assert len({f.tobytes() for f in fresh}) == 5


@pytest.mark.parametrize("task_id", [0, 5, 7])
def test_sim_fresh_starts_settle_unsolved_and_at_rest(task_id):
    env = LiberoEnv("libero_spatial", task_id)
    for trial in range(3):
        env.reset(libero_eval.fresh_start(env, trial), settle_steps=9)
        before = _free_joint_xyz(env)
        done = env.step(NOOP_ACTION)  # the 10th settle step
        after = _free_joint_xyz(env)
        motion_mm = float(np.abs(after - before).max() * 1000)
        print(f"\ntask {task_id} fresh trial {trial}: solved after settling {done or env.env.check_success()}, "
              f"largest object motion in the last settle step {motion_mm:.4f} mm, lowest object z {after[:, 2].min():.3f} m")  # fmt: skip
        assert not done and not env.env.check_success()
        assert motion_mm < 0.1
        assert after[:, 2].min() > 0.85  # nothing has fallen off the table (top at about 0.9 m)
    env.close()


def test_sim_hold_scores_zero_on_fresh_starts(tmp_path):
    out = tmp_path / "hold_fresh.json"
    run = subprocess.run(
        [sys.executable, "-m", "inkling_libero.libero_eval", "--policy", "hold", "--starts", "fresh",
         "--suites", "libero_spatial", "--tasks", "0", "1", "--trials", "2", "--workers", "2", "--out", str(out)],
        input="N\n", capture_output=True, text=True,
    )  # fmt: skip
    print("\n" + "\n".join(line for line in run.stdout.splitlines() if "libero_spatial" in line or "overall" in line))
    assert run.returncode == 0, run.stderr[-2000:]
    result = json.loads(out.read_text())
    assert result["config"]["starts"] == "fresh"
    assert result["summary"]["overall"]["episodes"] == 4 and result["summary"]["overall"]["successes"] == 0


# ------------------------------------------------ checkpoints of a run directory

RUN = "tinker://bda13cf2-0000-0000-0000-000000000000:train:0"


def real_shaped_run(tmp_path, action_format="spaced", name="run"):
    """A run directory shaped like the cookbook's: rolling state-only rows around the kept ones."""
    from inkling_libero.libero_common import stats_sha256

    run = tmp_path / name
    run.mkdir()
    rows = [
        {"name": "000025", "batch": 25, "epoch": 0, "state_path": f"{RUN}/weights/000025", "elapsed_tokens": 2291305, "rolling": True},
        {"name": "000030", "batch": 30, "epoch": 0, "state_path": f"{RUN}/weights/000030",
         "sampler_path": f"{RUN}/sampler_weights/000030", "elapsed_tokens": 2700000},
        {"name": "000050", "batch": 50, "epoch": 0, "state_path": f"{RUN}/weights/000050", "elapsed_tokens": 4494237, "rolling": True},
        {"name": "final", "batch": 0, "epoch": 2, "state_path": f"{RUN}/weights/final",
         "sampler_path": f"{RUN}/sampler_weights/final", "elapsed_tokens": 5287411},
        {"name": "000075", "batch": 75, "epoch": 1, "state_path": f"{RUN}/weights/000075", "elapsed_tokens": 6000000, "rolling": True},
    ]  # fmt: skip
    (run / "checkpoints.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (run / "config.json").write_text(json.dumps(
        {"dataset_builder": {"action_format": action_format, "stats_sha256": stats_sha256(), "batch_size": 256}}
    ))  # fmt: skip
    return run


def test_checkpoint_lookup_handles_rolling_state_only_rows(tmp_path):
    run = real_shaped_run(tmp_path)
    libero_eval.check_checkpoint_matches_run(f"{RUN}/sampler_weights/final", run, "spaced")
    libero_eval.check_checkpoint_matches_run(f"{RUN}/sampler_weights/000030", run, "spaced")


def test_checkpoint_lookup_explains_a_state_path(tmp_path):
    run = real_shaped_run(tmp_path)
    with pytest.raises(SystemExit, match="training-state checkpoint, pass its sampler path"):
        libero_eval.check_checkpoint_matches_run(f"{RUN}/weights/final", run, "spaced")
    with pytest.raises(SystemExit, match="training-state checkpoint"):
        libero_eval.check_checkpoint_matches_run(f"{RUN}/weights/000050", run, "spaced")
    with pytest.raises(SystemExit, match="not a sampler checkpoint"):
        libero_eval.check_checkpoint_matches_run(f"{RUN}/sampler_weights/000099", run, "spaced")


def test_first_evaluation_binds_and_a_relabelled_run_is_refused(tmp_path):
    run = real_shaped_run(tmp_path)
    final, early = f"{RUN}/sampler_weights/final", f"{RUN}/sampler_weights/000030"
    binding = libero_eval.check_checkpoint_matches_run(final, run, "spaced")
    assert binding["action_format"] == "spaced" and binding["name"] == "final"
    assert binding["epoch"] == 2 and binding["elapsed_tokens"] == 5287411
    assert json.loads((run / "sampler_bindings.json").read_text())[final] == binding

    # The run directory is relaunched with the other format: config.json now says packed.
    config = json.loads((run / "config.json").read_text())
    config["dataset_builder"]["action_format"] = "packed"
    (run / "config.json").write_text(json.dumps(config))
    with pytest.raises(SystemExit, match="was bound to .*spaced.*relaunched or edited"):
        libero_eval.check_checkpoint_matches_run(final, run, "packed")
    with pytest.raises(SystemExit, match="was bound to"):
        libero_eval.check_checkpoint_matches_run(final, run, "spaced")

    # A second sampler binds independently, to what config.json says when it is first evaluated.
    second = libero_eval.check_checkpoint_matches_run(early, run, "packed")
    assert second["action_format"] == "packed" and second["name"] == "000030" and second["batch"] == 30
    bindings = json.loads((run / "sampler_bindings.json").read_text())
    assert bindings[final]["action_format"] == "spaced" and bindings[early]["action_format"] == "packed"
    assert not (run / "sampler_bindings.tmp").exists()


def test_bound_sampler_is_accepted_again_unchanged(tmp_path):
    run = real_shaped_run(tmp_path)
    final = f"{RUN}/sampler_weights/final"
    first = libero_eval.check_checkpoint_matches_run(final, run, "spaced")
    assert libero_eval.check_checkpoint_matches_run(final, run, "spaced") == first
    with pytest.raises(SystemExit, match="not packed"):
        libero_eval.check_checkpoint_matches_run(final, run, "packed")


@pytest.mark.parametrize("bad", ["0", "-1", "9", "x"])
def test_exec_horizon_outside_one_to_chunk_is_refused(bad, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["libero_eval", "--policy", "hold", "--exec-horizon", bad,
                                      "--out", str(tmp_path / "x.json")])  # fmt: skip
    with pytest.raises(SystemExit) as stop:
        libero_eval.main()
    assert stop.value.code == 2 and "--exec-horizon" in capsys.readouterr().err
    assert not (tmp_path / "x.episodes.jsonl").exists()


def test_exec_horizon_accepts_one_to_chunk():
    assert [libero_eval.horizon_arg(str(h)) for h in (1, 4, CHUNK)] == [1, 4, CHUNK]


def _rerun(out, *extra):
    sys.argv = ["libero_eval", "--suites", "libero_spatial", "--tasks", "0", "1", "--trials", "2",
                "--out", str(out), *extra]  # fmt: skip
    libero_eval.main()


ALL_ROWS = [row(0, 0, True), row(0, 1), row(1, 0), row(1, 1, True)]


def test_model_evaluation_appends_exactly_one_manifest_line(tmp_path, monkeypatch, manifest):
    out = _log_with(tmp_path, monkeypatch, ALL_ROWS, "--policy", "tinker")
    assert not manifest.exists()
    _rerun(out, "--policy", "tinker")
    lines = manifest.read_text().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    print("\nmanifest record:", lines[0])
    assert record["policy"] == "tinker" and record["checkpoint"] == "base model"
    assert record["overall"]["successes"] == 2 and record["overall"]["episodes"] == 4
    assert record["per_suite"]["libero_spatial"]["episodes"] == 4
    assert record["tasks"] == [0, 1] and record["trials"] == 2 and record["starts"] == "official"
    assert record["results_file"] == str(out.resolve()) and record["simulator"]["mujoco"] == "3.3.2"
    for key in ("timestamp", "stats_sha256", "exec_horizon", "git_commit", "git_dirty", "action_format",
                "wall_clock_s_this_invocation", "run_dir", "checkpoint_name", "checkpoint_epoch"):
        assert key in record, key
    for key in ("unparsed_calls", "short_calls", "truncated_calls", "mean_latency_s"):
        assert key in record["overall"], key


def test_harness_checks_append_nothing_unless_recorded(tmp_path, monkeypatch, manifest):
    out = _log_with(tmp_path, monkeypatch, ALL_ROWS)
    _rerun(out, "--policy", "hold")
    assert not manifest.exists()
    _rerun(out, "--policy", "hold", "--record")
    assert len(manifest.read_text().splitlines()) == 1
    assert json.loads(manifest.read_text())["policy"] == "hold"


def test_manifest_records_the_checkpoint_binding(tmp_path, monkeypatch, manifest):
    run = real_shaped_run(tmp_path)
    final = f"{RUN}/sampler_weights/final"
    monkeypatch.setattr(libero_eval, "check_checkpoint_is_free", lambda path: None)  # no API call
    extra = ("--policy", "tinker", "--model-path", final, "--run-dir", str(run))
    out = _log_with(tmp_path, monkeypatch, ALL_ROWS, *extra)
    _rerun(out, *extra)
    record = json.loads(manifest.read_text())
    assert record["checkpoint"] == final and record["run_dir"] == str(run)
    assert (record["checkpoint_name"], record["checkpoint_batch"], record["checkpoint_epoch"]) == ("final", 0, 2)
    assert record["checkpoint_elapsed_tokens"] == 5287411
    assert json.loads(out.read_text())["checkpoint_binding"]["name"] == "final"


# ------------------------------------------------------ multi-sample decoding


def _chunk(arm_bins, gripper):
    """A decoded chunk whose arm numbers are the given bins (same for every action) and gripper signs."""
    from inkling_libero.libero_common import ActionCodec

    codec = ActionCodec("spaced")
    bins = np.tile(np.asarray(list(arm_bins) + [999], dtype=int), (CHUNK, 1))
    actions = codec.from_bins(bins).astype(np.float32)
    actions[:, -1] = gripper
    return actions


def test_aggregate_takes_the_per_number_median_bin():
    from inkling_libero.libero_common import ActionCodec

    codec = ActionCodec("spaced")
    chunks = [_chunk([100, 500, 900, 420, 0, 999], 1.0), _chunk([300, 501, 100, 420, 10, 0], 1.0),
              _chunk([200, 499, 500, 421, 5, 500], 1.0)]  # fmt: skip
    result = libero_eval.aggregate_chunks(chunks, codec, -1.0)
    assert codec.to_bins(result)[:, :6].tolist() == [[200, 500, 500, 420, 5, 500]] * CHUNK
    # Even count: the lower of the two middle values, so always a bin some sample chose.
    four = chunks + [_chunk([400, 502, 600, 430, 20, 600], 1.0)]
    assert codec.to_bins(libero_eval.aggregate_chunks(four, codec, -1.0))[0, :6].tolist() == [200, 500, 500, 420, 5, 500]


def test_aggregate_varies_per_action_and_matches_a_single_sample():
    from inkling_libero.libero_common import ActionCodec

    codec = ActionCodec("spaced")
    rng = np.random.default_rng(0)
    single = codec.from_bins(rng.integers(0, 1000, size=(CHUNK, ACTION_DIM))).astype(np.float32)
    single[:, -1] = np.where(single[:, -1] >= 0, 1.0, -1.0)
    assert np.allclose(libero_eval.aggregate_chunks([single], codec, -1.0), single, atol=1e-6)
    many = [codec.from_bins(rng.integers(0, 1000, size=(CHUNK, ACTION_DIM))).astype(np.float32) for _ in range(5)]
    for chunk in many:
        chunk[:, -1] = np.where(chunk[:, -1] >= 0, 1.0, -1.0)
    expected = np.sort(np.stack([codec.to_bins(c) for c in many]), axis=0)[2][:, :6]
    assert (codec.to_bins(libero_eval.aggregate_chunks(many, codec, -1.0))[:, :6] == expected).all()


def test_aggregate_leaves_out_unusable_chunks():
    from inkling_libero.libero_common import ActionCodec

    codec = ActionCodec("spaced")
    good = _chunk([100, 200, 300, 400, 500, 600], -1.0)
    short = good[:3] * 0 + 1.0  # three far-off actions
    empty = np.zeros((0, ACTION_DIM), dtype=np.float32)
    result = libero_eval.aggregate_chunks([good, short, empty], codec, 1.0)
    assert codec.to_bins(result)[:, :6].tolist() == [[100, 200, 300, 400, 500, 600]] * CHUNK
    assert libero_eval.aggregate_chunks([short, empty], codec, 1.0) is None


def test_gripper_majority_and_tie_keeps_the_previous_command():
    from inkling_libero.libero_common import ActionCodec

    codec = ActionCodec("spaced")
    open_, close = _chunk([500] * 6, -1.0), _chunk([500] * 6, 1.0)
    assert (libero_eval.aggregate_chunks([close, close, open_], codec, -1.0)[:, -1] == 1.0).all()
    assert (libero_eval.aggregate_chunks([close, open_], codec, -1.0)[:, -1] == -1.0).all()  # tie: previous
    assert (libero_eval.aggregate_chunks([close, open_], codec, 1.0)[:, -1] == 1.0).all()
    # A tie mid-chunk keeps the command of the action before it.
    mixed_a, mixed_b = close.copy(), open_.copy()
    mixed_a[:3, -1], mixed_b[:3, -1] = 1.0, 1.0  # first three actions: both close; then a tie
    assert libero_eval.aggregate_chunks([mixed_a, mixed_b], codec, -1.0)[:, -1].tolist() == [1.0] * CHUNK


class _FakeResponse:
    def __init__(self, token_lists):
        self.sequences = [type("Sequence", (), {"tokens": tokens}) for tokens in token_lists]

    def result(self):
        return self


class _FakeSampler:
    def __init__(self, token_lists):
        self.token_lists, self.requests = token_lists, []

    def sample(self, prompt, num_samples, sampling_params):
        self.requests.append(num_samples)
        return _FakeResponse(self.token_lists[:num_samples])


def _policy(texts: list[str], samples: int):
    """A TinkerPolicy whose sampler replies with the given texts, rendered as real model turns."""
    import tinker
    from tinker_cookbook.renderers import TrainOnWhat, get_renderer, get_text_content
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    from inkling_libero.libero_common import MODEL_NAME, RENDERER_NAME, ActionCodec

    renderer = get_renderer(RENDERER_NAME, get_tokenizer(MODEL_NAME))
    token_lists = []
    for text in texts:
        messages = [{"role": "user", "content": "x"}, {"role": "assistant", "content": text}]
        model_input, weights = renderer.build_supervised_example(messages, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE)
        tokens = [t for chunk in model_input.chunks for t in chunk.tokens]
        token_lists.append([t for t, w in zip(tokens, weights.tolist()) if w > 0])
    policy = libero_eval.TinkerPolicy.__new__(libero_eval.TinkerPolicy)
    policy._get_text, policy.renderer, policy.codec, policy.effort, policy.samples = (
        get_text_content, renderer, ActionCodec("spaced"), 0.0, samples)
    policy.params = tinker.SamplingParams(max_tokens=160, temperature=1.0, stop=renderer.get_stop_sequences())
    policy.sampler = _FakeSampler(token_lists)
    return policy


IMAGES = {k: np.zeros((256, 256, 3), dtype=np.uint8) for k in ("image", "wrist_image")}


def test_tinker_policy_aggregates_k_samples_in_one_call():
    full = lambda bins, g: " ".join(" ".join(str(b) for b in list(bins) + [g]) for _ in range(CHUNK))  # noqa: E731
    texts = [full([100] * 6, 999), full([300] * 6, 999), "garbage", full([200] * 6, 0), " ".join(["5"] * 20)]
    policy = _policy(texts, samples=5)
    policy.previous_gripper = -1.0
    actions, call = policy.act("task", IMAGES)
    assert policy.sampler.requests == [5]  # one call for all five
    assert call["excluded_samples"] == 2 and len(actions) == CHUNK
    assert (policy.codec.to_bins(actions)[:, :6] == 200).all()
    assert (actions[:, -1] == 1.0).all()  # two close, one open


def test_tinker_policy_with_no_usable_sample_is_unparsed():
    policy = _policy(["garbage", "1 2 3"], samples=2)
    actions, call = policy.act("task", IMAGES)
    assert len(actions) == 0 and call["excluded_samples"] == 2
    result = libero_eval.run_episode(FakeEnv(), None, _AlwaysGarbage(policy), CHUNK)
    assert result["unparsed_calls"] == result["model_calls"] <= math.ceil(LIMIT / CHUNK)


class _AlwaysGarbage:
    """Wraps a policy so every call replies with its (unusable) texts."""

    def __init__(self, policy):
        self.policy, self.previous_gripper = policy, -1.0

    def act(self, instruction, images):
        return self.policy.act(instruction, IMAGES)  # FakeEnv has no camera images


def test_run_episode_tells_the_policy_the_gripper_in_force():
    seen = []

    class Recorder(ScriptedPolicy):
        previous_gripper = None

        def act(self, instruction, images):
            seen.append(self.previous_gripper)
            return super().act(instruction, images)

    closing = np.zeros((CHUNK, ACTION_DIM), dtype=np.float32)
    closing[:, -1] = 1.0
    libero_eval.run_episode(FakeEnv(), None, Recorder([closing]), CHUNK)
    assert seen[0] == -1.0 and seen[1] == 1.0


def test_samples_need_a_temperature_and_cannot_mix(tmp_path, monkeypatch):
    for argv, message in [(["--samples", "4"], "needs --temperature > 0"), (["--samples", "0"], "at least 1")]:
        monkeypatch.setattr(sys, "argv", ["libero_eval", "--policy", "hold", "--out", str(tmp_path / "x.json"), *argv])
        with pytest.raises(SystemExit, match=message):
            libero_eval.main()
    out = _log_with(tmp_path, monkeypatch, ALL_ROWS)
    with pytest.raises(SystemExit, match="different settings"):
        _rerun(out, "--policy", "hold", "--samples", "4", "--temperature", "1.0")
    with pytest.raises(SystemExit, match="different settings"):
        _rerun(out, "--policy", "hold", "--temperature", "1.0")
    _rerun(out, "--policy", "hold")  # the same settings resume


def test_decoding_settings_are_in_every_summary_and_the_manifest(tmp_path, monkeypatch, manifest):
    extra = ("--policy", "tinker", "--samples", "8", "--temperature", "0.7")
    out = _log_with(tmp_path, monkeypatch, ALL_ROWS, *extra)
    _rerun(out, *extra)
    result = json.loads(out.read_text())
    levels = [*result["summary"]["tasks"].values(), *result["summary"]["suites"].values(), result["summary"]["overall"]]
    assert all(level["samples"] == 8 and level["temperature"] == 0.7 for level in levels)
    assert result["config"]["samples"] == 8
    record = json.loads(manifest.read_text())
    assert record["samples"] == 8 and record["temperature"] == 0.7


# ------------------------------------------------------ call audit log


def _full(bins, gripper):
    return " ".join(" ".join(str(b) for b in list(bins) + [gripper]) for _ in range(CHUNK))


# Per call, in turn: a mixed set (used, unparsable, short, over-long and truncated),
# nothing usable (the arm holds), a single complete reply among garbage.
AUDIT_REPLIES = [
    [_full([100] * 6, 999), "garbage", _full([300] * 6, 0), " ".join(["5"] * 20),
     " ".join(str(i % 1000) for i in range(200))],
    ["garbage", "1 2 3", "", "garbage", "7 7"],
    ["x", _full([640, 1, 2, 3, 998, 500], 999), "y", "", "1"],
]  # fmt: skip


class _CyclingSampler:
    def __init__(self, token_sets):
        self.token_sets, self.calls = token_sets, 0

    def sample(self, prompt, num_samples, sampling_params):
        tokens = self.token_sets[self.calls % len(self.token_sets)]
        self.calls += 1
        return _FakeResponse(tokens[:num_samples])


class _Forward:
    """Gives a TinkerPolicy camera images (FakeEnv has none) and the gripper in force."""

    def __init__(self, policy):
        self.policy = policy

    @property
    def previous_gripper(self):
        return self.policy.previous_gripper

    @previous_gripper.setter
    def previous_gripper(self, value):
        self.policy.previous_gripper = value

    def act(self, instruction, images):
        return self.policy.act(instruction, IMAGES)


def _audited_policy(samples=5):
    policy = _policy(AUDIT_REPLIES[0], samples)
    policy.sampler = _CyclingSampler([_policy(texts, samples).sampler.token_lists for texts in AUDIT_REPLIES])
    return _Forward(policy)


def _audited_episode(exec_horizon=4, samples=5, key=("libero_spatial", 0, 0)):
    env = FakeEnv()
    result = libero_eval.run_episode(env, None, _audited_policy(samples), exec_horizon)
    return env, {"suite": key[0], "task_id": key[1], "trial": key[2], "instruction": "task", **result}


@pytest.mark.parametrize("samples,exec_horizon", [(5, 4), (5, CHUNK), (1, 4)])
def test_audit_recomputes_exactly_what_the_policy_executed(samples, exec_horizon):
    from inkling_libero import audit_calls
    from inkling_libero.libero_common import ActionCodec

    env, episode = _audited_episode(exec_horizon, samples)
    calls = episode.pop(libero_eval.AUDIT_KEY)
    codec = ActionCodec("spaced")
    text_of = audit_calls._text_from_tokens()
    settings = {"samples": samples, "temperature": 1.0, "action_format": "spaced",
                "exec_horizon": exec_horizon, "max_tokens": 160}  # fmt: skip
    calls = [{**settings, **c} for c in calls]
    assert len(calls) == episode["model_calls"] and sum(c["executed"] for c in calls) == episode["steps"] == LIMIT
    for call in calls:
        assert audit_calls.check_call(call, codec, text_of) == []
        # The logged chunk is what the env was given (holds: zero motion, gripper kept).
        executed = np.stack(env.actions[call["env_step"] : call["env_step"] + call["executed"]])
        if call["held"]:
            assert (executed[:, :-1] == 0).all() and (executed[:, -1] == call["previous_gripper"]).all()
        else:
            assert np.array_equal(executed, np.asarray(call["actions"], dtype=np.float32)[: call["executed"]])
    assert audit_calls.check_episode(episode, calls, settings) == []
    first = calls[0]
    if samples == 5:
        assert first["sample_status"] == ["used", "excluded:unparsable", "used", "excluded:short:2", "used"]
        assert first["sample_truncated"] == [False, False, False, False, True]
        assert calls[1]["held"] and calls[1]["sample_status"] == ["excluded:unparsable"] * 5  # under 7 numbers: no action
        assert episode["excluded_samples"] > 0 and episode["unparsed_calls"] > 0
    else:
        assert first["sample_status"] == ["used"] and len(first["texts"]) == 1

    # A changed reply, action or gripper input is caught.
    tampered = json.loads(json.dumps(calls[0]))
    tampered["texts"][0] = _full([250] * 6, 999)  # the median sample (the others are 300 and 0-55)
    assert any("actions differ" in p for p in audit_calls.check_call(tampered, codec))
    assert any("differ from their tokens" in p for p in audit_calls.check_call(tampered, codec, text_of))
    tampered = json.loads(json.dumps(calls[0]))
    tampered["actions"][0][0] += 1e-6
    assert audit_calls.check_call(tampered, codec)
    assert audit_calls.check_episode({**episode, "steps": episode["steps"] - 1}, calls, settings)


def test_policies_without_audit_add_nothing_to_the_episode():
    result = libero_eval.run_episode(FakeEnv(), None, ScriptedPolicy(), CHUNK)
    assert libero_eval.AUDIT_KEY not in result


def test_call_log_survives_a_cut_off_member_and_resumes(tmp_path):
    path = tmp_path / "run.calls.jsonl.gz"
    episode = {"suite": "libero_spatial", "task_id": 0, "trial": 0}
    with libero_eval.open_call_log(path) as log:
        a = libero_eval.write_episode_calls(log, episode, [{"decision": 0}, {"decision": 1}], {"samples": 16})
        b = libero_eval.write_episode_calls(log, {**episode, "trial": 1}, [{"decision": 0}], {"samples": 16})
    complete = path.stat().st_size
    with open(path, "ab") as log:  # a crash halfway through writing a third member
        log.write(libero_eval.gzip.compress(b'{"audit_id": "c"}\n' * 50)[:40])
    records, good = libero_eval.read_call_log(path)
    assert good == complete and [r["audit_id"] for r in records] == [a, a, b]
    assert records[0]["trial"] == 0 and records[0]["samples"] == 16 and records[2]["trial"] == 1
    with libero_eval.open_call_log(path) as log:  # resume: cut the partial member, append
        c = libero_eval.write_episode_calls(log, {**episode, "trial": 2}, [{"decision": 0}], {})
    records, good = libero_eval.read_call_log(path)
    assert good == path.stat().st_size and [r["audit_id"] for r in records] == [a, a, b, c]
    import gzip

    assert len(gzip.decompress(path.read_bytes()).splitlines()) == 4  # an ordinary gzip file


class _InlinePool:
    """Runs jobs in this process on FakeEnv with the audited policy, like the real pool's results."""

    def __init__(self, *args, initargs=(), **kwargs):
        self.config = initargs[0]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def submit(self, fn, job):
        from concurrent.futures import Future

        future = Future()
        future.set_result(_audited_episode(self.config["exec_horizon"], self.config["samples"], job)[1])
        return future


def test_evaluation_writes_the_call_log_and_resumes_without_duplicates(tmp_path, monkeypatch, manifest):
    from inkling_libero import audit_calls

    out = tmp_path / "run.json"
    monkeypatch.setattr(libero_eval, "ProcessPoolExecutor", _InlinePool)
    argv = ["libero_eval", "--policy", "tinker", "--suites", "libero_spatial", "--tasks", "0", "--samples", "5",
            "--temperature", "1.0", "--exec-horizon", "4", "--out", str(out)]  # fmt: skip
    monkeypatch.setattr(sys, "argv", [*argv, "--trials", "1"])
    libero_eval.main()
    log = out.with_suffix(".episodes.jsonl")
    header = json.loads(log.read_text().splitlines()[0])["config"]
    assert "audit" not in json.dumps(header)  # the log is not a setting
    first = audit_calls.audit(out)
    assert first["problems"] == [] and first["episodes_logged"] == 1 and first["calls"] == first["calls_exact"] > 0

    # An episode whose calls were written but whose row was not (killed in between).
    with open(libero_eval.calls_log_path(out), "ab") as f:
        libero_eval.write_episode_calls(f, {"suite": "libero_spatial", "task_id": 0, "trial": 1}, [{"decision": 0}], {})
    monkeypatch.setattr(sys, "argv", [*argv, "--trials", "3"])
    libero_eval.main()
    rows = [json.loads(line) for line in log.read_text().splitlines()[1:]]
    assert sorted(r["trial"] for r in rows) == [0, 1, 2] and len({r["audit_id"] for r in rows}) == 3
    assert all(libero_eval.AUDIT_KEY not in r for r in rows)
    result = json.loads(out.read_text())
    assert all(libero_eval.AUDIT_KEY not in e for e in result["episodes"])
    report = audit_calls.audit(out)
    assert report["problems"] == [] and report["episodes_logged"] == 3 and report["orphan_calls"] == 1
    assert report["calls"] == report["calls_exact"] == 3 * first["calls"] == report["episode_rows_model_calls"]
    assert report["excluded_samples"] == report["episode_rows_excluded_samples"]

    # Nothing to do: the log is left as it is.
    size = libero_eval.calls_log_path(out).stat().st_size
    libero_eval.main()
    assert libero_eval.calls_log_path(out).stat().st_size == size

    # A reply edited after the fact is reported.
    records, _ = libero_eval.read_call_log(libero_eval.calls_log_path(out))
    records[0]["texts"][0] = _full([123] * 6, 999)
    with open(libero_eval.calls_log_path(out), "wb") as f:
        f.write(libero_eval.gzip.compress("".join(json.dumps(r) + "\n" for r in records).encode()))
    assert audit_calls.audit(out)["problems"]


def test_hold_runs_write_no_call_log(tmp_path, monkeypatch):
    out = _log_with(tmp_path, monkeypatch, ALL_ROWS)
    _rerun(out, "--policy", "hold")
    assert not libero_eval.calls_log_path(out).exists()


# ------------------------------------------- trial ranges and one env per episode


class _RecordingPool:
    """Stands in for the process pool: records the jobs and returns a plain row for each."""

    jobs: list = []

    def __init__(self, *args, initargs=(), **kwargs):
        _RecordingPool.config = initargs[0]
        _RecordingPool.jobs = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def submit(self, fn, job):
        from concurrent.futures import Future

        _RecordingPool.jobs.append(job)
        future = Future()
        future.set_result({**row(job[1], job[2]), "suite": job[0], "env_resets_before": 0})
        return future


def _run_main(monkeypatch, out, *argv):
    monkeypatch.setattr(libero_eval, "ProcessPoolExecutor", _RecordingPool)
    monkeypatch.setattr(sys, "argv", ["libero_eval", "--suites", "libero_spatial", "--tasks", "0", "1",
                                      "--out", str(out), *argv])  # fmt: skip
    libero_eval.main()
    return json.loads(out.read_text())


def test_trial_start_runs_exactly_that_range_and_records_it(tmp_path, monkeypatch, manifest):
    out = tmp_path / "range.json"
    result = _run_main(monkeypatch, out, "--policy", "tinker", "--starts", "fresh", "--trial-start", "5",
                       "--trials", "10", "--env-per-episode")  # fmt: skip
    assert _RecordingPool.jobs == [("libero_spatial", t, k) for t in (0, 1) for k in range(5, 15)]
    assert [e["trial"] for e in result["episodes"]] == list(range(5, 15)) * 2
    assert result["config"]["trial_start"] == 5 and result["config"]["env_per_episode"] is True
    assert result["config"]["environment"]["episode_env_resets_before"] == {"0": 20}
    levels = [*result["summary"]["tasks"].values(), *result["summary"]["suites"].values(), result["summary"]["overall"]]
    assert all(level["trial_start"] == 5 and level["env_per_episode"] is True for level in levels)
    record = json.loads(manifest.read_text())
    assert (record["trials"], record["trial_start"], record["env_per_episode"]) == (10, 5, True)
    assert record["episode_env_resets_before"] == {"0": 20}

    # Defaults: trials 0..N-1, envs reused, as before.
    out = tmp_path / "default.json"
    result = _run_main(monkeypatch, out, "--policy", "hold", "--starts", "fresh", "--trials", "3")
    assert _RecordingPool.jobs == [("libero_spatial", t, k) for t in (0, 1) for k in range(3)]
    assert result["config"]["trial_start"] == 0 and result["config"]["env_per_episode"] is False


def test_trial_start_and_env_per_episode_cannot_mix_with_other_logs(tmp_path, monkeypatch):
    out = _log_with(tmp_path, monkeypatch, ALL_ROWS, "--starts", "fresh")
    for extra in (["--trial-start", "5"], ["--env-per-episode"]):
        with pytest.raises(SystemExit, match="different settings"):
            _rerun(out, "--policy", "hold", "--starts", "fresh", *extra)
    _rerun(out, "--policy", "hold", "--starts", "fresh", "--trial-start", "0")  # same settings


def test_official_trials_beyond_the_init_states_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(libero_eval, "ProcessPoolExecutor", _NoPool)
    for argv in (["--trial-start", "45", "--trials", "10"], ["--trials", "51"]):
        monkeypatch.setattr(sys, "argv", ["libero_eval", "--policy", "hold", "--suites", "libero_10", "--tasks", "8",
                                          "--out", str(tmp_path / "x.json"), *argv])  # fmt: skip
        with pytest.raises(SystemExit, match="has 50 official start states"):
            libero_eval.main()
    monkeypatch.setattr(sys, "argv", ["libero_eval", "--policy", "hold", "--trial-start", "-1",
                                      "--out", str(tmp_path / "y.json")])  # fmt: skip
    with pytest.raises(SystemExit, match="--trial-start must be 0 or more"):
        libero_eval.main()
    # The last official trials are allowed (the pool stand-in stops the run there).
    monkeypatch.setattr(sys, "argv", ["libero_eval", "--policy", "hold", "--suites", "libero_10", "--tasks", "8",
                                      "--trial-start", "45", "--trials", "5", "--out", str(tmp_path / "z.json")])  # fmt: skip
    with pytest.raises(RuntimeError, match="no simulator"):
        libero_eval.main()


class _FakeInner:
    """The LIBERO env inside _FakeLibero: records seeds and resets; the state is the last seed."""

    def __init__(self, log):
        self.log, self.last_seed = log, None

    def seed(self, seed):
        self.last_seed = seed
        self.log.append(("seed", seed))

    def reset(self):
        self.log.append(("reset", self.last_seed))

    def get_sim_state(self):
        return np.array([float(self.last_seed)])


class _FakeLibero:
    """Stands in for LiberoEnv in _run_job: no physics, every episode ends at once."""

    built: list = []

    def __init__(self, suite, task_id):
        self.suite_name, self.task_id, self.instruction = suite, task_id, f"task {task_id}"
        self.log = []
        self.env = _FakeInner(self.log)
        self.init_states = np.arange(50, dtype=float)[:, None] + 1000 * task_id
        _FakeLibero.built.append(self)

    def reset(self, init_state, settle_steps=10):
        self.env.seed(0)
        self.env.reset()
        self.log.append(("start", float(init_state[0])))

    def observe(self):
        return {"images": {"image": np.zeros((8, 8, 3), dtype=np.uint8)}}

    def step(self, action):
        return True

    def close(self):
        self.log.append(("close",))


def _jobs_in_one_worker(tmp_path, monkeypatch, jobs, starts, env_per_episode):
    monkeypatch.setattr(libero_eval, "LiberoEnv", _FakeLibero)
    _FakeLibero.built = []
    config = {"policy": "hold", "action_format": "spaced", "starts": starts, "exec_horizon": 4,
              "failure_dir": str(tmp_path), "env_per_episode": env_per_episode}  # fmt: skip
    libero_eval._init_worker(config)
    return [libero_eval._run_job(job) for job in jobs]


@pytest.mark.parametrize("starts", ["fresh", "official"])
def test_run_job_start_states_env_reuse_and_reset_counts(tmp_path, monkeypatch, starts):
    jobs = [("libero_10", 8, 5), ("libero_10", 8, 6), ("libero_10", 3, 5), ("libero_10", 8, 7)]
    per_reset = 2 if starts == "fresh" else 1  # fresh: the placement's reset, then the episode's

    rows = _jobs_in_one_worker(tmp_path, monkeypatch, jobs, starts, env_per_episode=False)
    assert len(_FakeLibero.built) == 3  # task 8, task 3, task 8 again: reused only within a run of one task
    assert [r["env_resets_before"] for r in rows] == [0, per_reset, 0, 0]
    assert [r["env_build_s"] is not None for r in rows] == [True, False, True, True]
    assert [r["worker_envs_built"] for r in rows] == [1, 1, 2, 3]
    first = _FakeLibero.built[0].log
    if starts == "fresh":
        # trial k starts from the scene placed with seed 100000 + k, then reseeds 0 for the episode
        assert first == [("seed", 100005), ("reset", 100005), ("seed", 0), ("reset", 0), ("start", 100005.0),
                         ("seed", 100006), ("reset", 100006), ("seed", 0), ("reset", 0), ("start", 100006.0),
                         ("close",)]  # fmt: skip
    else:
        assert [entry for entry in first if entry[0] == "start"] == [("start", 8005.0), ("start", 8006.0)]

    rows = _jobs_in_one_worker(tmp_path, monkeypatch, jobs, starts, env_per_episode=True)
    assert len(_FakeLibero.built) == len(jobs)
    assert [r["env_resets_before"] for r in rows] == [0, 0, 0, 0]
    assert all(r["env_build_s"] is not None for r in rows)
    assert [r["worker_envs_built"] for r in rows] == [1, 2, 3, 4]
    assert all(env.log[-1] == ("close",) for env in _FakeLibero.built[:-1])  # every old env is closed
    starts_seen = [[e for e in env.log if e[0] == "start"] for env in _FakeLibero.built]
    expected = (100005, 100006, 100005, 100007) if starts == "fresh" else (8005, 8006, 3005, 8007)
    assert starts_seen == [[("start", float(v))] for v in expected]


# ------------------------------------- fixture poses with and without --env-per-episode (simulator)


def _poses(env) -> dict:
    """Every body's pose, model (where LIBERO writes fixture placements) and data, and the state."""
    sim = env._robosuite.sim
    return {
        "body_pos": np.array(sim.model.body_pos), "body_quat": np.array(sim.model.body_quat),
        "xpos": np.array(sim.data.xpos), "xquat": np.array(sim.data.xquat), "qpos": np.array(sim.data.qpos),
    }  # fmt: skip


def _episode_start_poses(tmp_path, monkeypatch, jobs, env_per_episode):
    """Runs jobs through the worker's own _run_job (env lifecycle, fresh_start, LiberoEnv.reset with its
    settle steps) in this process, after whatever ran before here; returns each episode's start poses."""
    seen = {}

    def start_only(env, init_state, policy, exec_horizon):
        env.reset(init_state)  # the production reset and restore, settle steps included
        seen.setdefault((env.suite_name, env.task_name), []).append(_poses(env))
        return {"success": True, "steps": 0}

    monkeypatch.setattr(libero_eval, "run_episode", start_only)
    config = {"policy": "hold", "action_format": "spaced", "starts": "fresh", "exec_horizon": 4,
              "failure_dir": str(tmp_path), "env_per_episode": env_per_episode}  # fmt: skip
    libero_eval._init_worker(config)
    poses, resets = {}, {}
    for job in jobs:
        before = len(sum(seen.values(), []))
        result = libero_eval._run_job(job)
        poses.setdefault(job, []).append(sum(seen.values(), [])[before])
        resets.setdefault(job, []).append(result["env_resets_before"])
    if libero_eval._WORKER["env"] is not None:
        libero_eval._WORKER["env"].close()
        libero_eval._WORKER["env"] = None
    return poses, resets


def _largest_difference_mm(a: dict, b: dict) -> float:
    return max(float(np.abs(a[k] - b[k]).max()) for k in ("body_pos", "xpos")) * 1000


@pytest.mark.parametrize("task_id", [8, 3])
def test_sim_env_per_episode_makes_fixture_poses_independent_of_episode_order(tmp_path, monkeypatch, task_id):
    trials = [0, 1, 2]
    other = ("libero_10", 9)  # a fixture task run before, in the same process
    order_a = [(*other, 0)] + [("libero_10", task_id, t) for t in trials]
    order_b = [("libero_10", task_id, t) for t in reversed(trials)] + [(*other, 1)]

    a, resets_a = _episode_start_poses(tmp_path, monkeypatch, order_a, env_per_episode=True)
    b, resets_b = _episode_start_poses(tmp_path, monkeypatch, order_b, env_per_episode=True)
    assert all(r == [0] for r in [*resets_a.values(), *resets_b.values()])
    for t in trials:
        job = ("libero_10", task_id, t)
        for key in a[job][0]:
            assert np.array_equal(a[job][0][key], b[job][0][key]), (job, key)  # bit for bit
    print(f"\nlibero_10/{task_id} with --env-per-episode: trials {trials} identical in both orders (all bodies, bit for bit)")

    # The same without the flag: one env per run of a task, so a trial's scene depends on its position.
    a2, resets_a2 = _episode_start_poses(tmp_path, monkeypatch, order_a, env_per_episode=False)
    b2, resets_b2 = _episode_start_poses(tmp_path, monkeypatch, order_b, env_per_episode=False)
    job0, job2 = ("libero_10", task_id, 0), ("libero_10", task_id, 2)
    assert resets_a2[job0] == [0] and resets_b2[job0] == [4] and resets_a2[job2] == [4] and resets_b2[job2] == [0]
    for job in (job0, job2):
        fresh = resets_a2 if resets_a2[job] == [0] else resets_b2
        same_as_new_env = a2 if fresh is resets_a2 else b2
        assert all(np.array_equal(same_as_new_env[job][0][k], a[job][0][k]) for k in a[job][0])  # first reset = new env
        moved = _largest_difference_mm(a2[job][0], b2[job][0])
        print(f"libero_10/{task_id} trial {job[2]} without the flag: scene after 0 vs 4 earlier resets differs by "
              f"up to {moved:.1f} mm")  # fmt: skip
        assert moved > 1.0  # the hf-libero reset-count dependence (fixture and objects move)


# ------------------------------------------------------------- decoder options
#
# --ensemble overlap / --requery-every and --pool-model-path: aggregation math,
# timeline bookkeeping, labelling, audit reconstruction, and that the defaults
# change nothing.


def _codec():
    from inkling_libero.libero_common import ActionCodec

    return ActionCodec("spaced")


def _random_chunks(rng, n, codec):
    chunks = [codec.from_bins(rng.integers(0, 1000, size=(CHUNK, ACTION_DIM))).astype(np.float32) for _ in range(n)]
    for chunk in chunks:
        chunk[:, -1] = np.where(chunk[:, -1] >= 0, 1.0, -1.0)
    return chunks


def test_aggregate_step_matches_aggregate_chunks_position_by_position():
    codec = _codec()
    rng = np.random.default_rng(2)
    for n in (1, 2, 5, 16):
        chunks = _random_chunks(rng, n, codec)
        for previous in (-1.0, 1.0):
            expected = libero_eval.aggregate_chunks(chunks, codec, previous)
            gripper = previous
            for i in range(CHUNK):
                step = libero_eval.aggregate_step(np.stack([c[i] for c in chunks]), codec, gripper)
                assert np.array_equal(step, expected[i]), (n, i)
                gripper = float(step[-1])


def test_gripper_vote_tie_keeps_the_command_in_force():
    codec = _codec()
    close, open_ = _chunk([500] * 6, 1.0)[0], _chunk([500] * 6, -1.0)[0]
    pair = np.stack([close, open_])
    assert libero_eval.aggregate_step(pair, codec, -1.0)[-1] == -1.0  # tie keeps the command in force
    assert libero_eval.aggregate_step(pair, codec, 1.0)[-1] == 1.0
    assert libero_eval.aggregate_step(np.stack([close, close, open_]), codec, -1.0)[-1] == 1.0  # majority


# --- ensembling timeline


def _ensemble_episode(interval, samples=5, replies=AUDIT_REPLIES, key=("libero_spatial", 0, 0)):
    env = FakeEnv()
    policy = _policy(replies[0], samples)
    policy.sampler = _CyclingSampler([_policy(texts, samples).sampler.token_lists for texts in replies])
    result = libero_eval.run_episode_ensemble(env, None, _Forward(policy), interval, _codec())
    return env, {"suite": key[0], "task_id": key[1], "trial": key[2], "instruction": "task", **result}


def _settings(samples, interval, **decoder):
    return libero_eval.audit_settings({"samples": samples, "temperature": 1.0, "action_format": "spaced",
                                       "exec_horizon": interval, "max_tokens": 160, **decoder})  # fmt: skip


@pytest.mark.parametrize("interval", [1, 2, 4, CHUNK])
def test_ensemble_timeline_covers_each_step_with_every_overlapping_call(interval):
    env, episode = _ensemble_episode(interval)
    calls = episode.pop(libero_eval.AUDIT_KEY)
    assert episode["steps"] == LIMIT == len(env.actions)
    assert [c["env_step"] for c in calls] == list(range(0, LIMIT, interval))
    usable = {c["decision"]: [i for i, s in enumerate(c["sample_status"]) if s == "used"] for c in calls}
    held = 0
    for c in calls:
        assert c["executed"] == min(interval, LIMIT - c["env_step"])
        for record in c["steps"]:
            s = record["step"]
            covering = [d for d in range(len(calls)) if d * interval <= s < d * interval + CHUNK]
            assert len(covering) == min(math.ceil(CHUNK / interval), s // interval + 1)
            assert record["sources"] == [[d, i] for d in covering for i in usable[d]]
            assert record["held"] == (not record["sources"])
            held += record["held"]
            assert np.array_equal(env.actions[s], np.asarray(record["action"], dtype=np.float32))
    assert episode["held_steps"] == held
    # The second reply set (every third call) has no usable sample: unparsed, its steps covered by older calls.
    assert episode["unparsed_calls"] == sum(c["held"] for c in calls) > 0
    if interval < CHUNK:
        assert held == 0  # an older chunk always covers
    else:
        assert held == CHUNK * sum(c["held"] for c in calls[:-1]) + (calls[-1]["held"] and calls[-1]["executed"])
    from inkling_libero import audit_calls

    settings = _settings(5, interval, ensemble="overlap")
    calls = [{**settings, **c} for c in calls]
    for call in calls:
        assert audit_calls.check_call(call, _codec()) == []
    assert audit_calls.check_episode(episode, calls, {**settings, "ensemble": "overlap"}) == []


def test_ensemble_at_interval_chunk_decides_exactly_as_the_default_at_horizon_chunk():
    env_default, default = _audited_episode(CHUNK, 5)
    env_ensemble, ensemble = _ensemble_episode(CHUNK)
    assert len(env_default.actions) == len(env_ensemble.actions) == LIMIT
    assert all(np.array_equal(a, b) for a, b in zip(env_default.actions, env_ensemble.actions))
    calls_default, calls_ensemble = default.pop(libero_eval.AUDIT_KEY), ensemble.pop(libero_eval.AUDIT_KEY)
    assert ensemble.pop("held_steps") == CHUNK * default["unparsed_calls"] - 0  # every unparsed call held its chunk
    assert {k: v for k, v in ensemble.items() if k != "latency"} == {k: v for k, v in default.items() if k != "latency"}
    for a, b in zip(calls_default, calls_ensemble):
        assert {k: v for k, v in b.items() if k not in ("steps", "latency")} == {k: v for k, v in a.items() if k != "latency"}


def test_ensemble_at_interval_4_pools_two_calls_per_step():
    codec = _codec()
    env, episode = _ensemble_episode(4, replies=[AUDIT_REPLIES[0], AUDIT_REPLIES[2]])
    calls = episode.pop(libero_eval.AUDIT_KEY)
    chunks = {c["decision"]: [codec.decode(t) for t in c["texts"]] for c in calls}
    complete = {d: [ch for ch in v if len(ch) == CHUNK] for d, v in chunks.items()}
    gripper = -1.0
    for s in range(LIMIT):
        d = s // 4
        candidates = [ch[s - 4 * d] for ch in complete[d]] + ([ch[s - 4 * (d - 1)] for ch in complete[d - 1]] if d else [])
        expected = libero_eval.aggregate_step(np.stack(candidates), codec, gripper)
        assert np.array_equal(env.actions[s], expected), s
        gripper = float(expected[-1])


def test_ensemble_audit_catches_tampering():
    from inkling_libero import audit_calls

    env, episode = _ensemble_episode(2)
    settings = _settings(5, 2, ensemble="overlap")
    calls = [{**settings, **c} for c in episode.pop(libero_eval.AUDIT_KEY)]
    assert audit_calls.check_episode(episode, calls, settings) == []
    for change in ("action", "sources", "held", "step", "executed", "previous_gripper"):
        tampered = json.loads(json.dumps(calls))
        target = next(c for c in tampered if c["steps"] and c["steps"][0]["sources"])
        if change == "action":
            target["steps"][0]["action"][0] += 0.01
        elif change == "sources":
            target["steps"][0]["sources"] = target["steps"][0]["sources"][1:]
        elif change == "held":
            target["steps"][0]["held"] = True
        elif change == "step":
            target["steps"][0]["step"] += 1
        elif change == "executed":
            target["executed"] -= 1
        else:
            target["previous_gripper"] = -target["previous_gripper"]
        assert audit_calls.check_episode(episode, tampered, settings), change
    assert audit_calls.check_episode({**episode, "held_steps": episode["held_steps"] + 1}, calls, settings)


def test_ensemble_action_covers_and_holds():
    codec = _codec()
    moving = codec.decode(_full([700, 500, 500, 420, 500, 494], 0))
    other = codec.decode(_full([650, 520, 480, 420, 500, 494], 0))
    live = [(0, 0, [(i, other) for i in range(3)]), (1, 2, [(i, moving) for i in range(5)])]
    action, record = libero_eval.ensemble_action(live, 3, -1.0, codec)  # calls 0 and 1 cover step 3
    assert record["sources"] == [[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2], [1, 3], [1, 4]]
    assert np.array_equal(action, moving[1]) and record["held"] is False  # 5 of 8 candidates: the lower median
    assert libero_eval.ensemble_action(live, 9, -1.0, codec)[1]["held"] is False  # call 1 covers steps 2..9
    action, record = libero_eval.ensemble_action(live, 10, 1.0, codec)  # nothing covers step 10: hold
    assert record["held"] is True and record["sources"] == [] and action.tolist() == [0.0] * 6 + [1.0]


# --- two-checkpoint pooling


class _TimedSampler(_FakeSampler):
    """A fake sampler whose futures record when they are waited on (to see both are sent first)."""

    def __init__(self, token_lists, events, name):
        super().__init__(token_lists)
        self.events, self.name = events, name

    def sample(self, prompt, num_samples, sampling_params):
        self.events.append(("sent", self.name, num_samples))
        response = super().sample(prompt, num_samples, sampling_params)
        events, name = self.events, self.name

        class Future:
            def result(self):
                events.append(("waited", name))
                return response

        return Future()


def test_pooling_splits_samples_labels_them_and_aggregates_the_pool():
    from inkling_libero import audit_calls

    a_texts = [_full([100] * 6, 999), _full([300] * 6, 999), "garbage", _full([200] * 6, 0)]
    b_texts = [_full([400] * 6, 0), _full([500] * 6, 0), _full([250] * 6, 999), "1 2 3"]
    policy, events = _policy(a_texts, samples=8), []
    policy.sampler = _TimedSampler(policy.sampler.token_lists, events, "a")
    policy.pool_sampler = _TimedSampler(_policy(b_texts, 4).sampler.token_lists, events, "b")
    policy.previous_gripper = -1.0
    actions, call = policy.act("task", IMAGES)
    assert events == [("sent", "a", 4), ("sent", "b", 4), ("waited", "a"), ("waited", "b")]  # concurrent
    audit = call["audit"]
    assert audit["sample_model"] == [0, 0, 0, 0, 1, 1, 1, 1] and len(audit["model_latency"]) == 2
    assert audit["texts"] == a_texts[:4] + b_texts[:4] and call["excluded_samples"] == 2
    pooled = [policy.codec.decode(t) for t in a_texts + b_texts]
    assert np.array_equal(actions, libero_eval.aggregate_chunks(pooled, policy.codec, -1.0))
    assert (policy.codec.to_bins(actions)[:, :6] == 250).all()  # 100 200 250 300 400 500: lower median 250
    settings = _settings(8, 4, pool_model_path="tinker://other")
    record = {**settings, "decision": 0, "env_step": 0, **audit, "held": False}
    assert audit_calls.check_call(record, policy.codec) == []
    assert audit_calls.check_call({**record, "sample_model": [0, 1] * 4}, policy.codec)
    assert audit_calls.check_call({k: v for k, v in record.items() if k != "pool_model_path"}, policy.codec)


def test_pooling_needs_an_even_split_and_whole_replies():
    policy = _policy([_full([100] * 6, 999)] * 3, samples=6)
    policy.pool_sampler = _FakeSampler(policy.sampler.token_lists[:2])  # returns 2 of the 3 asked for
    with pytest.raises(RuntimeError, match="returned 2 samples, asked for 3"):
        policy.act("task", IMAGES)


# --- defaults unchanged


def test_default_policy_call_is_one_request_with_no_new_audit_keys():
    policy = _policy([_full([100] * 6, 999)] * 4, samples=4)
    actions, call = policy.act("task", IMAGES)
    assert policy.sampler.requests == [4]
    assert set(call["audit"]) == {"previous_gripper", "texts", "tokens", "sample_status", "sample_truncated",
                                  "actions", "bins"}  # fmt: skip
    assert libero_eval.audit_settings({"samples": 4, "temperature": 1.0, "action_format": "spaced",
                                       "exec_horizon": 4, "max_tokens": 160, **libero_eval.DECODER_DEFAULTS}) == \
        {"samples": 4, "temperature": 1.0, "action_format": "spaced", "exec_horizon": 4, "max_tokens": 160}  # fmt: skip


def test_default_rows_have_no_new_keys():
    env, episode = _audited_episode(4, 5)
    assert "held_steps" not in episode


# --- command line, config, resume, summary and manifest


@pytest.mark.parametrize("argv,message", [
    (["--requery-every", "2"], "needs --ensemble overlap"),
    (["--ensemble", "overlap", "--requery-every", "2", "--exec-horizon", "4"], "disagree"),
    (["--ensemble", "overlap", "--samples", "1"], "need --samples 2 or more"),
    (["--pool-model-path", "tinker://x", "--samples", "4", "--temperature", "1"], "needs --model-path"),
    (["--pool-model-path", "tinker://x", "--model-path", "tinker://x", "--samples", "4", "--temperature", "1"], "same checkpoint"),
    (["--pool-model-path", "tinker://y", "--model-path", "tinker://x", "--samples", "5", "--temperature", "1"], "odd"),
])  # fmt: skip
def test_decoder_options_that_do_not_fit_are_refused(argv, message, tmp_path, monkeypatch):
    monkeypatch.setattr(libero_eval, "ProcessPoolExecutor", _NoPool)
    monkeypatch.setattr(sys, "argv", ["libero_eval", "--policy", "tinker", "--out", str(tmp_path / "x.json"), *argv])
    with pytest.raises(SystemExit, match=message):
        libero_eval.main()
    assert not (tmp_path / "x.episodes.jsonl").exists()


def test_decoder_options_only_apply_to_the_tinker_policy(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["libero_eval", "--policy", "hold", "--ensemble", "overlap", "--samples", "4",
                                      "--temperature", "1", "--out", str(tmp_path / "x.json")])  # fmt: skip
    with pytest.raises(SystemExit, match="only apply to --policy tinker"):
        libero_eval.main()


def test_requery_every_is_the_steps_per_call():
    import types

    base = dict(policy="tinker", samples=8, ensemble="overlap", pool_model_path=None, model_path=None)
    check = libero_eval.check_decoder_options
    assert check(types.SimpleNamespace(**base, requery_every=2, exec_horizon=None)) == 2
    assert check(types.SimpleNamespace(**base, requery_every=None, exec_horizon=3)) == 3
    assert check(types.SimpleNamespace(**base, requery_every=2, exec_horizon=2)) == 2
    assert check(types.SimpleNamespace(**{**base, "ensemble": "none"}, requery_every=None, exec_horizon=None)) == CHUNK


class _DecoderPool(_InlinePool):
    """_InlinePool for the decoder options: runs the job as the worker would, on FakeEnv."""

    def submit(self, fn, job):
        from concurrent.futures import Future

        config, samples = self.config, self.config["samples"]
        policy = _policy(AUDIT_REPLIES[0], samples)
        policy.sampler = _CyclingSampler([_policy(t, samples).sampler.token_lists for t in AUDIT_REPLIES])
        if config["pool_model_path"]:
            policy.pool_sampler = _CyclingSampler([_policy(t[::-1], samples).sampler.token_lists for t in AUDIT_REPLIES])
        env = FakeEnv()
        if config["ensemble"] == "overlap":
            result = libero_eval.run_episode_ensemble(env, None, _Forward(policy), config["exec_horizon"], _codec())
        else:
            result = libero_eval.run_episode(env, None, _Forward(policy), config["exec_horizon"])
        future = Future()
        future.set_result({"suite": job[0], "task_id": job[1], "trial": job[2], "instruction": "task", **result})
        return future


@pytest.mark.parametrize("extra", [
    ["--ensemble", "overlap", "--requery-every", "2"],
    ["--exec-horizon", "4", "--pool-model-path", f"{RUN}/sampler_weights/000030"],
    ["--ensemble", "overlap", "--requery-every", "2", "--pool-model-path", f"{RUN}/sampler_weights/000030"],
])  # fmt: skip
def test_decoder_runs_record_their_settings_audit_exactly_and_resume_only_alike(extra, tmp_path, monkeypatch, manifest):
    from inkling_libero import audit_calls

    run = real_shaped_run(tmp_path)
    monkeypatch.setattr(libero_eval, "check_checkpoint_is_free", lambda path: None)  # no API call
    monkeypatch.setattr(libero_eval, "ProcessPoolExecutor", _DecoderPool)
    out = tmp_path / "run.json"
    argv = ["libero_eval", "--policy", "tinker", "--model-path", f"{RUN}/sampler_weights/final", "--run-dir", str(run),
            "--suites", "libero_spatial", "--tasks", "0", "--trials", "2", "--samples", "4", "--temperature", "1.0",
            "--out", str(out), *extra]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    libero_eval.main()
    result = json.loads(out.read_text())
    config = result["config"]
    on = {k: v for k, v in libero_eval.decoder_settings(config).items() if v != libero_eval.DECODER_DEFAULTS[k]}
    assert on and all(result["summary"]["overall"][k] == v for k, v in on.items())
    record = json.loads(manifest.read_text().splitlines()[-1])
    assert all(record[k] == v for k, v in on.items())
    if "--pool-model-path" in extra:
        assert record["pool_checkpoint_name"] == "000030" and result["pool_checkpoint_binding"]["name"] == "000030"
        assert f"{RUN}/sampler_weights/000030" in json.loads((run / "sampler_bindings.json").read_text())
    report = audit_calls.audit(out, tokens=False)
    assert report["problems"] == [] and report["calls"] == report["calls_exact"] > 0
    # The same command resumes (nothing to do); without the options it is refused.
    libero_eval.main()
    plain = argv[: -len(extra)] + (["--exec-horizon", "4"] if "--exec-horizon" in extra else [])
    monkeypatch.setattr(sys, "argv", plain)
    with pytest.raises(SystemExit, match="different settings"):
        libero_eval.main()


def test_old_call_logs_audit_with_the_options_off():
    from inkling_libero import audit_calls

    env, episode = _audited_episode(4, 5)
    calls = episode.pop(libero_eval.AUDIT_KEY)
    old_header = {"samples": 5, "temperature": 1.0, "action_format": "spaced", "exec_horizon": 4, "max_tokens": 160}
    calls = [{**old_header, **c} for c in calls]  # records as the evaluator wrote them before the options
    assert all("ensemble" not in c and "anti_stall_check" not in c for c in calls)
    assert audit_calls.check_episode(episode, calls, {**libero_eval.DECODER_DEFAULTS, **old_header}) == []
    assert audit_calls.check_episode(episode, [{**c, "ensemble": "overlap"} for c in calls],
                                     {**libero_eval.DECODER_DEFAULTS, **old_header})  # fmt: skip


def test_audit_refuses_logs_made_with_options_this_version_does_not_implement(tmp_path, monkeypatch):
    from inkling_libero import audit_calls

    out = _log_with(tmp_path, monkeypatch, ALL_ROWS, "--policy", "tinker", "--samples", "4", "--temperature", "1")
    log = out.with_suffix(".episodes.jsonl")
    header, *rows = log.read_text().splitlines()
    for option in ({"anti_stall": True}, {"ensemble_decay": 0.5}):
        config = {**json.loads(header)["config"], **option}
        log.write_text("\n".join([json.dumps({"config": config}), *rows]) + "\n")
        with pytest.raises(SystemExit, match="does not implement"):
            audit_calls.audit(out, tokens=False)
    config = {**json.loads(header)["config"], "anti_stall": False, "ensemble_decay": 0.0}  # as the original wrote them
    log.write_text("\n".join([json.dumps({"config": config}), *rows]) + "\n")
    assert audit_calls.audit(out, tokens=False)["problems"] == []

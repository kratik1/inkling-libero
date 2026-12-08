"""Offline checks of the LIBERO data, codec, prompt and image path. No API calls.

    echo N | python -m pytest tests/test_libero.py -s

The tests that read episodes need libero_spatial at data/libero/pi_libero
(README, "Data") and are skipped without it. -s shows the measured numbers.
"""

from __future__ import annotations

import io
import json
import shutil
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from inkling_libero import libero_data
from inkling_libero.libero_common import (
    ACTION_DIM,
    CHUNK,
    EFFORT,
    FORMATS,
    MODEL_NAME,
    RENDERER_NAME,
    TOP_BIN,
    ActionCodec,
    chunk_at,
    prepare_image,
)

SUITES = ["libero_spatial"]
needs_dataset = pytest.mark.skipif(
    not (libero_data.DATASET_DIR / "meta" / "info.json").exists(),
    reason=f"the dataset is not at {libero_data.DATASET_DIR}",
)


@pytest.fixture(scope="module")
def episodes():
    if not (libero_data.DATASET_DIR / "meta" / "info.json").exists():
        pytest.skip(f"the dataset is not at {libero_data.DATASET_DIR}")
    return libero_data.load_episodes(libero_data.DATASET_DIR, SUITES)


@pytest.fixture(scope="module")
def renderer():
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    return get_renderer(RENDERER_NAME, get_tokenizer(MODEL_NAME))


def text_tokens(model_input) -> list[int]:
    return [t for chunk in model_input.chunks if hasattr(chunk, "tokens") for t in chunk.tokens]


# ---------------------------------------------------------------------- codec


@pytest.mark.parametrize("action_format", FORMATS)
def test_codec_round_trip_on_dataset_actions(episodes, action_format):
    codec = ActionCodec(action_format)
    half_bin = (codec.high - codec.low) / TOP_BIN / 2
    errors, n = np.zeros(ACTION_DIM), 0
    for episode in episodes:
        for t in range(len(episode["actions"])):
            chunk = chunk_at(episode["actions"], t)
            decoded = codec.decode(codec.encode(chunk))
            assert decoded.shape == (CHUNK, ACTION_DIM)
            errors = np.maximum(errors, np.abs(decoded - chunk).max(axis=0))
            n += 1
    print(f"\n{action_format}: {n} chunks, max abs error per dim {np.round(errors, 6).tolist()}")
    print(f"  half a bin per dim            {np.round(half_bin, 6).tolist()}")
    # float32 output adds at most ~1e-7.
    assert np.all(errors <= half_bin + 1e-6)
    assert errors[-1] == 0.0  # gripper is exactly -1 or +1 in the data


def test_chunk_padding_repeats_last_action():
    actions = np.arange(3 * ACTION_DIM, dtype=np.float32).reshape(3, ACTION_DIM)
    chunk = chunk_at(actions, 1)
    assert np.array_equal(chunk[:2], actions[1:])
    assert all(np.array_equal(row, actions[-1]) for row in chunk[2:])


def test_decode_is_strict_and_truncates_to_whole_actions():
    spaced, packed = ActionCodec("spaced"), ActionCodec("packed")
    full = np.random.default_rng(0).integers(0, 1000, size=CHUNK * ACTION_DIM)
    spaced_text = " ".join(map(str, full))
    packed_text = "".join(f"{b:03d}" for b in full)
    assert spaced.decode(spaced_text).shape == (CHUNK, ACTION_DIM)
    assert packed.decode(packed_text).shape == (CHUNK, ACTION_DIM)
    # 20 integers -> 2 whole actions
    assert spaced.decode(" ".join(map(str, full[:20]))).shape == (2, ACTION_DIM)
    assert packed.decode(packed_text[: 20 * 3]).shape == (2, ACTION_DIM)
    # fewer than 7 -> nothing usable
    assert spaced.decode("1 2 3").shape == (0, ACTION_DIM)
    # anything off-format -> nothing
    for bad in ["1  2", "1,2,3", "0123", "1000", "abc", "", "1 2\n3", spaced_text + " x"]:
        assert spaced.decode(bad).shape == (0, ACTION_DIM), bad
    for bad in [spaced_text, packed_text[:-1], packed_text + "a", "1234", ""]:
        assert packed.decode(bad).shape == (0, ACTION_DIM), bad
    # one format is not accepted as the other
    assert packed.decode(spaced_text).shape == (0, ACTION_DIM)
    # gripper snaps by sign, at the bin nearest zero on either side
    for b, sign in [(0, -1), (499, -1), (500, 1), (999, 1)]:
        assert spaced.decode(" ".join(["500"] * 6 + [str(b)]))[0, -1] == sign


# ------------------------------------------------------------------ tokens


def test_token_counts(renderer):
    tokenizer = renderer.tokenizer
    rng = np.random.default_rng(0)
    counts = {}
    for action_format in FORMATS:
        codec = ActionCodec(action_format)
        lengths = []
        for _ in range(1000):
            bins = rng.integers(0, 1000, size=(CHUNK, ACTION_DIM))
            lengths.append(len(tokenizer.encode(codec.encode(codec.from_bins(bins)))))
        counts[action_format] = lengths
        print(f"\n{action_format}: tokens per chunk over 1000 random chunks: "
              f"min {min(lengths)} max {max(lengths)} mean {np.mean(lengths):.2f}")  # fmt: skip
    assert set(counts["packed"]) == {CHUNK * ACTION_DIM}


# ------------------------------------------------------------------ images


def _assert_same_prompt(eval_prompt, train_input):
    """Every chunk of the generation prompt equals the training input's, the last text one as a prefix."""
    eval_chunks, train_chunks = eval_prompt.chunks, train_input.chunks
    images = 0
    for i, chunk in enumerate(eval_chunks):
        other = train_chunks[i]
        assert type(chunk) is type(other), i
        if hasattr(chunk, "data"):
            assert chunk.data == other.data and chunk.format == other.format
            assert chunk.expected_tokens == other.expected_tokens
            images += 1
        elif i < len(eval_chunks) - 1:
            assert chunk.tokens == other.tokens, i
        else:
            assert other.tokens[: len(chunk.tokens)] == chunk.tokens
    assert images == 2


def _episode_file_with(tmp_path, frames: list[dict[str, np.ndarray]], actions: np.ndarray) -> str:
    def png(array):
        buffer = io.BytesIO()
        Image.fromarray(array).save(buffer, format="PNG")
        return {"bytes": buffer.getvalue(), "path": None}

    table = pa.table(
        {
            "image": [png(f["image"]) for f in frames],
            "wrist_image": [png(f["wrist_image"]) for f in frames],
            "actions": [a.tolist() for a in actions],
            "frame_index": list(range(len(frames))),
        }
    )
    path = tmp_path / "episode.parquet"
    pq.write_table(table, path)
    return str(path)


def test_train_and_eval_paths_give_identical_model_input(episodes, renderer, tmp_path):
    from inkling_libero.libero_eval import build_prompt
    from inkling_libero.libero_train import LiberoChunkDataset

    for action_format in FORMATS:
        # A real dataset frame, and a synthetic image array never seen by the dataset.
        real = episodes[0]
        rng = np.random.default_rng(1)
        synthetic = {k: rng.integers(0, 256, (256, 256, 3), dtype=np.uint8) for k in ("image", "wrist_image")}
        fake = dict(real, path=_episode_file_with(tmp_path, [synthetic], real["actions"][:1]),
                    actions=real["actions"][:1])  # fmt: skip
        for episode, t, images in [(real, 5, libero_data.read_frame(real["path"], 5)), (fake, 0, synthetic)]:
            # The training path reads the frame back from the parquet file itself.
            dataset = LiberoChunkDataset([episode], [(0, t)], 1, action_format, augment=False)
            (datum,) = dataset.get_batch(0)
            train_input = datum.model_input
            codec = ActionCodec(action_format)
            eval_prompt = build_prompt(renderer, codec, episode["instruction"], images, EFFORT)
            _assert_same_prompt(eval_prompt, train_input)

            augmented = LiberoChunkDataset([episode], [(0, t)], 1, action_format, augment=True)
            first = augmented.get_batch(0)[0].model_input
            again = augmented.get_batch(0)[0].model_input
            assert [c.data for c in first.chunks if hasattr(c, "data")] == [
                c.data for c in again.chunks if hasattr(c, "data")
            ], "augmentation is not reproducible for a fixed epoch and frame"
            with pytest.raises(AssertionError):
                _assert_same_prompt(eval_prompt, first)
    print("\ntraining path (augmentation off) and evaluation path: identical image bytes and text tokens")


def test_prepare_image_crop_and_jitter_ranges():
    image = np.random.default_rng(0).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    centre = prepare_image(image)
    assert centre == prepare_image(image)
    decoded = np.asarray(Image.open(io.BytesIO(__import__("base64").b64decode(centre.split(",")[1]))))
    assert decoded.shape == (256, 256, 3)
    seen = {prepare_image(image, np.random.default_rng(s)) for s in range(5)}
    assert len(seen) == 5


# ------------------------------------------------------------------ batch


def test_one_training_batch(episodes, renderer):
    import time

    from inkling_libero.libero_train import LiberoChunkDataset, all_frames, split_episodes

    tokenizer = renderer.tokenizer
    train_episodes, val_episodes = split_episodes(episodes)
    print(f"\n{len(train_episodes)} training episodes, {len(val_episodes)} validation episodes, "
          f"{len(all_frames(train_episodes))} training frames")  # fmt: skip
    assert not {e["episode"] for e in train_episodes} & {e["episode"] for e in val_episodes}
    assert len(val_episodes) == round(0.05 * len(episodes))

    for action_format in FORMATS:
        dataset = LiberoChunkDataset(train_episodes, all_frames(train_episodes), 128, action_format, True)
        dataset.set_epoch(0)
        started = time.time()
        batch = dataset.get_batch(0)
        elapsed = time.time() - started
        assert len(batch) == 128
        lengths = [d.model_input.length + 1 for d in batch]
        weighted = [int(sum(d.loss_fn_inputs["weights"].data)) for d in batch]
        print(f"\n=== {action_format}: get_batch(128) took {elapsed:.1f} s; tokens per example "
              f"min {min(lengths)} max {max(lengths)}; weighted tokens {sorted(set(weighted))}")  # fmt: skip

        datum = batch[0]
        e, t = dataset.frames[dataset.order[0]]
        expected_text = dataset.codec.encode(chunk_at(dataset.episodes[e]["actions"], t))
        chunks = datum.model_input.chunks
        print("chunks:", [(type(c).__name__, c.length) for c in chunks])
        prompt = "".join(
            tokenizer.decode(list(c.tokens)) if hasattr(c, "tokens") else f"<image {c.expected_tokens} tokens>"
            for c in chunks
        )
        targets = datum.loss_fn_inputs["target_tokens"].data
        weights = datum.loss_fn_inputs["weights"].data
        trained = [tok for tok, w in zip(targets, weights) if w > 0]
        print("--- model input (decoded) ---")
        print(prompt)
        print("--- trained target text ---")
        print(repr(tokenizer.decode(trained)))
        print("trained tokens:", trained[-3:], "... last decodes to", repr(tokenizer.decode(trained[-1:])))

        # Weights are one contiguous run at the end: the model turn's two header
        # tokens, the action text, and the two tokens that close the turn. The
        # generation prompt stops before the header, so the model has to emit it.
        first = list(weights).index(1.0)
        assert all(w == 1.0 for w in weights[first:]) and all(w == 0.0 for w in weights[:first])
        header, closing = trained[:2], trained[-2:]
        assert tokenizer.decode(header) == "<|message_model|><|content_text|>"
        assert tokenizer.decode(closing) == "<|end_message|><|content_model_end_sampling|>"
        assert closing[-1] in renderer.get_stop_sequences()
        assert trained[2:-2] == tokenizer.encode(expected_text)
        assert tokenizer.decode(trained[2:-2]) == expected_text
        if action_format == "packed":
            assert len(trained) - 4 == CHUNK * ACTION_DIM


# ------------------------------------------------------------- loud failures


@needs_dataset
def test_missing_episode_file_stops_loading(tmp_path):
    source = libero_data.DATASET_DIR
    shutil.copytree(source / "meta", tmp_path / "meta")
    # Drop a known libero_spatial episode; other suites' files may or may not be on disk.
    dropped = "episode_001261.parquet"
    files = [p for p in sorted((source / "data").glob("chunk-*/*.parquet")) if p.name != dropped]
    assert len(files) == len(list((source / "data").glob("chunk-*/*.parquet"))) - 1
    for path in files:
        target = tmp_path / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(path.resolve())
    with pytest.raises(SystemExit, match="1 of 432 episode files"):
        libero_data.load_episodes(tmp_path, SUITES)


def test_eval_refuses_without_stats_file(tmp_path, monkeypatch):
    from inkling_libero import libero_eval

    monkeypatch.setattr(libero_eval, "STATS_PATH", tmp_path / "missing.json")
    monkeypatch.setattr(sys, "argv", ["libero_eval", "--policy", "hold", "--out", str(tmp_path / "x.json")])
    with pytest.raises(SystemExit, match="missing"):
        libero_eval.main()
    assert not (tmp_path / "x.episodes.jsonl").exists()


def test_codec_refuses_without_stats_file(tmp_path):
    with pytest.raises(SystemExit, match="missing"):
        ActionCodec("spaced", tmp_path / "missing.json")


@needs_dataset
def test_stats_file_matches_dataset_meta():
    from inkling_libero.libero_common import STATS_PATH

    ours = json.loads(STATS_PATH.read_text())
    meta = json.loads((libero_data.DATASET_DIR / "meta" / "stats.json").read_text())["actions"]
    assert ours["min"] == meta["min"] and ours["max"] == meta["max"]


@pytest.mark.parametrize("norm", [None, 1.0, 0.0, 2.5])
def test_grad_clip_reaches_the_cookbook_adam_params(norm):
    import tinker
    from tinker_cookbook.supervised import train

    from inkling_libero import libero_train

    original = train.tinker.AdamParams
    try:
        if norm is None:
            libero_train.enable_grad_clipping()  # the default
        else:
            libero_train.enable_grad_clipping(norm)
        # the call the cookbook loop makes (tinker_cookbook/supervised/train.py)
        params = train.tinker.AdamParams(learning_rate=1e-4, beta1=0.9, beta2=0.95, eps=1e-8)
        print(f"\n--grad-clip {norm}: AdamParams the cookbook loop would send:", params.model_dump())
        assert isinstance(params, tinker.types.AdamParams)
        # 0.0 is Tinker's "no clipping"
        assert params.grad_clip_norm == (1.0 if norm is None else norm)
    finally:
        train.tinker.AdamParams = original
    with pytest.raises(SystemExit, match="must be 0"):
        libero_train.enable_grad_clipping(-1.0)
    assert train.tinker.AdamParams is original


SPATIAL_V1 = ("--suites libero_spatial --name spatial_v1 --batch-size 256 --submit-ahead 2 --epochs 19 "
              "--checkpoints 6 --action-format spaced --lr 5.4e-4 --grad-clip 0").split()  # fmt: skip


def _config(*changes: str):
    from inkling_libero import libero_train

    argv = list(SPATIAL_V1)
    for change in changes:
        flag, value = change.split()
        if flag in argv:
            argv[argv.index(flag) + 1] = value
        else:
            argv += [flag, value]
    return libero_train.build_config(libero_train.parse_args(argv))


@needs_dataset
def test_resume_guard_records_then_refuses_defining_changes(tmp_path):
    from inkling_libero.libero_train import RUN_RECORD, check_run_definition

    run = tmp_path / "run"
    check_run_definition(run, _config())  # new run: records its definition
    recorded = json.loads((run / RUN_RECORD).read_text())
    assert recorded["dataset_builder.grad_clip"] == 0.0 and recorded["save_every"] == 621
    check_run_definition(run, _config())  # the same command resumes
    for change, field in [("--grad-clip 1.0", "dataset_builder.grad_clip"), ("--epochs 20", "num_epochs"),
                          ("--lr 1e-4", "learning_rate"), ("--action-format packed", "dataset_builder.action_format"),
                          ("--batch-size 128", "dataset_builder.batch_size"), ("--checkpoints 5", "save_every"),
                          ("--lora-rank 32", "lora_rank"), ("--val-examples 512", "dataset_builder.max_val_examples"),
                          ("--max-steps 100", "max_steps")]:  # fmt: skip
        with pytest.raises(SystemExit, match=f"{field}: was"):
            check_run_definition(run, _config(change))
    for safe in ("--submit-ahead 3", "--eval-every 100", "--eval-every 0"):
        check_run_definition(run, _config(safe))
    assert json.loads((run / RUN_RECORD).read_text()) == recorded  # never rewritten


@needs_dataset
def test_resume_guard_on_a_run_started_before_it(tmp_path):
    from tinker_cookbook.utils.ml_log import dump_config

    from inkling_libero.libero_train import RUN_RECORD, check_run_definition

    # A run directory as the cookbook leaves it: config.json only, no record.
    run = tmp_path / "old"
    run.mkdir()
    (run / "config.json").write_text(json.dumps(dump_config(_config())))
    with pytest.raises(SystemExit, match="config.json.*dataset_builder.grad_clip: was 0.0, now 1.0"):
        check_run_definition(run, _config("--grad-clip 1.0"))
    assert not (run / RUN_RECORD).exists()  # nothing recorded for a refused launch
    check_run_definition(run, _config())
    assert (run / RUN_RECORD).exists()
    # One from before --grad-clip existed records no grad_clip, so it cannot be continued.
    older = tmp_path / "older"
    older.mkdir()
    config = dump_config(_config())
    del config["dataset_builder"]["grad_clip"]
    (older / "config.json").write_text(json.dumps(config))
    with pytest.raises(SystemExit, match="grad_clip: was '<not recorded>'"):
        check_run_definition(older, _config())


@needs_dataset
def test_checkpoints_zero_keeps_the_final_one_only():
    from inkling_libero import libero_train

    assert _config("--checkpoints 0").save_every == 0  # the cookbook: no periodic saves, final always
    assert _config("--checkpoints 6").save_every == 621
    with pytest.raises(SystemExit, match="--checkpoints must be 0"):
        libero_train.parse_args(["--name", "x", "--checkpoints", "-1"])


@needs_dataset
def test_validation_options_default_to_the_old_values():
    from inkling_libero import libero_train

    config = _config()
    assert config.dataset_builder.max_val_examples == 4 * 256 and config.eval_every == 50
    assert libero_train.parse_args(["--name", "x", "--batch-size", "32"]).val_examples == 128
    assert _config("--val-examples 200").dataset_builder.max_val_examples == 200


# ----------------------------------------------------------- the data split


def test_spatial_split_is_unchanged_by_the_per_task_top_up(episodes):
    from inkling_libero.libero_train import split_by_episode, split_episodes

    # The split as it was before the top-up existed, written out in full.
    keyed = [{"task": e["suite"], "episode": e["episode"], "data": e} for e in episodes]
    old_train, old_val = split_by_episode(keyed, 0.05)
    train_episodes, val_episodes = split_episodes(episodes)
    assert [e["episode"] for e in train_episodes] == [r["episode"] for r in old_train]
    assert [e["episode"] for e in val_episodes] == [r["episode"] for r in old_val]
    print(f"\nlibero_spatial split unchanged: {len(train_episodes)} train, validation episodes "
          f"{sorted(e['episode'] for e in val_episodes)}")  # fmt: skip


@needs_dataset
def test_every_task_is_validated_when_all_suites_are_loaded():
    from inkling_libero.libero_train import split_episodes

    # Metadata only: the four suites' episode files need not be on disk for the split.
    tasks = libero_data.benchmark_tasks()
    entries = [json.loads(line) for line in (libero_data.DATASET_DIR / "meta" / "episodes.jsonl").read_text().splitlines()]
    episodes = [{"episode": e["episode_index"], "suite": tasks[e["tasks"][0]][0], "task_id": tasks[e["tasks"][0]][1]}
                for e in entries]  # fmt: skip
    train_episodes, val_episodes = split_episodes(episodes)
    assert {(e["suite"], e["task_id"]) for e in val_episodes} == set(tasks.values())  # all 40
    assert not {e["episode"] for e in train_episodes} & {e["episode"] for e in val_episodes}
    assert len(train_episodes) + len(val_episodes) == len(episodes) == 1693
    print(f"\nall four suites: {len(val_episodes)} validation episodes (85 drawn + 4 topped up), 40/40 tasks")


# ------------------------------------------------------ parallel batch preparation


def _fingerprint(datum) -> tuple:
    chunks = tuple(
        (type(c).__name__, tuple(c.tokens)) if hasattr(c, "tokens") else (type(c).__name__, c.data, c.format, c.expected_tokens)
        for c in datum.model_input.chunks
    )  # fmt: skip
    inputs = tuple((k, tuple(v.data), tuple(v.shape or ())) for k, v in sorted(datum.loss_fn_inputs.items()))
    return chunks, inputs


def test_parallel_batches_are_byte_identical_to_the_serial_path(episodes):
    from inkling_libero.libero_train import LiberoChunkDataset, all_frames, split_episodes

    train_episodes, val_episodes = split_episodes(episodes)
    frames = all_frames(train_episodes)
    old = LiberoChunkDataset(train_episodes, frames, 64, "spaced", augment=True)
    new = LiberoChunkDataset(train_episodes, frames, 64, "spaced", augment=True)
    last = len(new) - 1
    compared = 0
    for epoch, indices in [(3, [0, 1, 2]), (7, [5, 6, last])]:  # the last batch is short
        old.set_epoch(epoch)
        new.set_epoch(epoch)
        for index in indices:  # consecutive indices are served from the prefetched batches
            serial, parallel = old.get_batch_in_process(index), new.get_batch(index)
            assert len(serial) == len(parallel) > 0
            assert [_fingerprint(d) for d in serial] == [_fingerprint(d) for d in parallel], (epoch, index)
            compared += len(serial)
    # A resumed run starts a fresh dataset in the middle of an epoch.
    resumed = LiberoChunkDataset(train_episodes, frames, 64, "spaced", augment=True)
    resumed.set_epoch(7)
    old.set_epoch(7)
    assert [_fingerprint(d) for d in resumed.get_batch(9)] == [_fingerprint(d) for d in old.get_batch_in_process(9)]
    # Validation: no augmentation.
    val_old = LiberoChunkDataset(val_episodes, all_frames(val_episodes)[:64], 64, "spaced", augment=False)
    val_new = LiberoChunkDataset(val_episodes, all_frames(val_episodes)[:64], 64, "spaced", augment=False)
    assert [_fingerprint(d) for d in val_old.get_batch_in_process(0)] == [_fingerprint(d) for d in val_new.get_batch(0)]
    print(f"\n{compared + 128} examples identical between the serial and the parallel path, augmentation on and off")


# ------------------------------------------------------------- eval runner


def _fake_run(tmp_path, action_format="spaced", stats=None):
    from inkling_libero.libero_common import stats_sha256

    run = tmp_path / "run"
    run.mkdir()
    (run / "config.json").write_text(json.dumps(
        {"dataset_builder": {"action_format": action_format, "stats_sha256": stats or stats_sha256()}}
    ))  # fmt: skip
    (run / "checkpoints.jsonl").write_text(json.dumps({"sampler_path": "tinker://x/sampler_weights/final"}) + "\n")
    return run


def test_checkpoint_must_match_its_run(tmp_path):
    from inkling_libero.libero_eval import check_checkpoint_matches_run

    path = "tinker://x/sampler_weights/final"
    check_checkpoint_matches_run(path, _fake_run(tmp_path), "spaced")  # matches: no error
    with pytest.raises(SystemExit, match="trained with --action-format spaced, not packed"):
        check_checkpoint_matches_run(path, tmp_path / "run", "packed")
    with pytest.raises(SystemExit, match="not a sampler checkpoint"):
        check_checkpoint_matches_run("tinker://y/sampler_weights/final", tmp_path / "run", "spaced")
    with pytest.raises(SystemExit, match="not a libero_train run directory"):
        check_checkpoint_matches_run(path, tmp_path / "nowhere", "spaced")
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(SystemExit, match="different libero_action_stats.json"):
        check_checkpoint_matches_run(path, _fake_run(other, stats="0" * 64), "spaced")


def test_eval_needs_run_dir_with_model_path(tmp_path, monkeypatch):
    from inkling_libero import libero_eval

    monkeypatch.setattr(sys, "argv", ["libero_eval", "--policy", "tinker", "--model-path", "tinker://x",
                                      "--out", str(tmp_path / "x.json")])  # fmt: skip
    with pytest.raises(SystemExit, match="needs --run-dir"):
        libero_eval.main()


class _FakeEnv:
    suite_name, instruction = "libero_spatial", "task"

    def __init__(self):
        self.actions = []

    def reset(self, init_state):
        pass

    def observe(self):
        return {"images": {}}

    def step(self, action):
        self.actions.append(np.asarray(action))
        return False


class _ScriptedPolicy:
    def __init__(self, sizes):
        self.sizes = list(sizes)

    def act(self, instruction, images):
        k = self.sizes.pop(0) if self.sizes else CHUNK
        return np.ones((k, ACTION_DIM), dtype=np.float32), {"latency": 0.0, "prompt_tokens": 1,
                                                           "sampled_tokens": 1, "text": ""}  # fmt: skip


def test_run_episode_counts_unparsed_and_short_calls():
    from inkling_libero.libero_eval import run_episode

    env = _FakeEnv()
    result = run_episode(env, None, _ScriptedPolicy([0, 3, 8, 0, 7]), CHUNK)
    assert result["unparsed_calls"] == 2 and result["short_calls"] == 2
    assert result["steps"] == 220 and len(env.actions) == 220
    # the first unparsed call stays still: no-motion with the gripper open
    assert np.array_equal(env.actions[0], np.asarray([0, 0, 0, 0, 0, 0, -1], dtype=np.float32))


def test_replay_past_the_end_holds_still_with_last_gripper():
    from inkling_libero.libero_eval import ReplayEncodedPolicy

    codec = ActionCodec("spaced")
    actions = np.full((10, ACTION_DIM), 0.1, dtype=np.float32)
    actions[:, -1] = 1.0
    policy = ReplayEncodedPolicy(actions, codec, CHUNK)
    first, _ = policy.act("", {})
    second, _ = policy.act("", {})
    assert np.allclose(first[:, :-1], 0.1, atol=1e-3)
    assert np.allclose(second[:2, :-1], 0.1, atol=1e-3)  # steps 8, 9: the demo's own
    half_bin = (codec.high - codec.low)[:-1] / TOP_BIN / 2
    assert np.all(np.abs(second[2:, :-1]) <= half_bin + 1e-6)  # steps 10-15: no motion
    assert np.all(second[:, -1] == 1.0)

"""LoRA fine-tune Inkling 2 Mini on LIBERO demonstrations to predict action chunks.

    python -m inkling_libero.libero_train --suites libero_spatial --name libero_pilot

Uses the tinker-cookbook supervised loop for checkpointing, resuming and
logging; this file supplies the dataset. Each example is one frame: both
cameras and the task instruction in, the next CHUNK actions out as text. Each
epoch uses every frame of the training episodes once, in a fresh order, with a
fresh random crop and colour jitter. 5% of episodes are held out for
validation loss. Rerunning the same command resumes from the last saved state.
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import json
import math
import multiprocessing as mp
import os
import random
from concurrent.futures import Executor, Future, ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import chz
import numpy as np
import tinker
from tinker_cookbook.renderers import TrainOnWhat, get_renderer
from tinker_cookbook.supervised import train
from tinker_cookbook.supervised.common import datum_from_model_input_weights
from tinker_cookbook.supervised.types import SupervisedDataset, SupervisedDatasetBuilder
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_cookbook.utils.ml_log import dump_config

from inkling_libero import libero_data
from inkling_libero.libero_common import (
    CAMERAS,
    EFFORT,
    FORMATS,
    MODEL_NAME,
    RENDERER_NAME,
    ActionCodec,
    build_messages,
    chunk_at,
    prepare_image,
    require_free,
    stats_sha256,
)
from inkling_libero.libero_env import SUITES

VAL_FRACTION = 0.05
GRAD_CLIP_NORM = 1.0


def split_by_episode(records: list[dict], val_fraction: float) -> tuple[list[dict], list[dict]]:
    """Hold out whole episodes, so validation frames never neighbour training frames."""
    episodes = sorted({(r["task"], r["episode"]) for r in records})
    random.Random(0).shuffle(episodes)
    held_out = set(episodes[: max(1, round(len(episodes) * val_fraction))])
    train_records = [r for r in records if (r["task"], r["episode"]) not in held_out]
    val_records = [r for r in records if (r["task"], r["episode"]) in held_out]
    return train_records, val_records


def split_episodes(episodes: list[dict]) -> tuple[list[dict], list[dict]]:
    """Hold out whole episodes, so validation frames never neighbour training frames.

    5% of episodes are drawn at random over all of them, then any task the draw
    missed gives up its lowest-numbered episode, so every task is validated.
    The draw covers all ten libero_spatial tasks, so a libero_spatial run's
    split is the same as before the top-up existed.
    """
    keyed = [{"task": e["suite"], "episode": e["episode"], "data": e} for e in episodes]
    train_rows, val_rows = split_by_episode(keyed, VAL_FRACTION)
    train_episodes, val_episodes = [r["data"] for r in train_rows], [r["data"] for r in val_rows]
    covered = {(e["suite"], e["task_id"]) for e in val_episodes}
    for task in sorted({(e["suite"], e["task_id"]) for e in train_episodes} - covered):
        first = min((e for e in train_episodes if (e["suite"], e["task_id"]) == task), key=lambda e: e["episode"])
        train_episodes.remove(first)
        val_episodes.append(first)
    return train_episodes, val_episodes


def all_frames(episodes: list[dict]) -> list[tuple[int, int]]:
    return [(i, t) for i, e in enumerate(episodes) for t in range(len(e["actions"]))]


# Batches prepared ahead of the one the training loop asks for, so preparation
# overlaps the wait on Tinker.
PREFETCH_BATCHES = 2
_PREPARE: dict = {}
_POOL: list[Executor] = []


def prepare_datum(job: tuple) -> tinker.Datum:
    """One training example: read the frame, crop, jitter, encode, render. Runs in a worker process.

    Must give exactly what LiberoChunkDataset.datum gives for the same frame;
    tests/test_libero.py checks the two byte for byte.
    """
    path, t, instruction, episode, actions, seed, augment, action_format = job
    if "renderer" not in _PREPARE:
        _PREPARE["renderer"] = get_renderer(RENDERER_NAME, get_tokenizer(MODEL_NAME))
    if action_format not in _PREPARE:
        _PREPARE[action_format] = ActionCodec(action_format)
    codec = _PREPARE[action_format]
    images = libero_data.read_frame(path, t)
    rng = np.random.default_rng([seed, episode, t]) if augment else None
    messages = build_messages(
        instruction,
        [prepare_image(images[camera], rng) for camera in CAMERAS],
        codec.system_prompt,
        codec.encode(actions),
    )
    model_input, weights = _PREPARE["renderer"].build_supervised_example(
        messages, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE, effort=EFFORT
    )
    return datum_from_model_input_weights(model_input, weights)


def preparation_pool() -> Executor:
    """One pool of worker processes per training process, shared by its datasets.

    Processes, not threads: decoding, cropping, jittering and JPEG encoding
    hold the GIL for much of their time.
    """
    if not _POOL:
        _POOL.append(ProcessPoolExecutor(os.cpu_count() or 4, mp_context=mp.get_context("spawn")))
    return _POOL[0]


class LiberoChunkDataset(SupervisedDataset):
    def __init__(self, episodes: list[dict], frames: list[tuple[int, int]], batch_size: int,
                 action_format: str, augment: bool):  # fmt: skip
        self.episodes, self.frames, self.batch_size, self.augment = episodes, frames, batch_size, augment
        self.codec = ActionCodec(action_format)
        self.renderer = get_renderer(RENDERER_NAME, get_tokenizer(MODEL_NAME))
        self.order, self.seed = list(range(len(frames))), 0
        self._ahead: dict[tuple[int, int], list[Future]] = {}

    def messages(self, episode: dict, t: int, images: dict[str, np.ndarray]) -> list[dict]:
        # Seeded by epoch and frame, so a resumed run sees the same augmentation.
        rng = np.random.default_rng([self.seed, episode["episode"], t]) if self.augment else None
        return build_messages(
            episode["instruction"],
            [prepare_image(images[camera], rng) for camera in CAMERAS],
            self.codec.system_prompt,
            self.codec.encode(chunk_at(episode["actions"], t)),
        )

    def datum(self, episode: dict, t: int, images: dict[str, np.ndarray]) -> tinker.Datum:
        model_input, weights = self.renderer.build_supervised_example(
            self.messages(episode, t, images), train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE,
            effort=EFFORT,
        )  # fmt: skip
        return datum_from_model_input_weights(model_input, weights)

    def get_batch_in_process(self, index: int) -> list[tinker.Datum]:
        """The original, serial implementation: the reference the parallel path is tested against."""
        start = index * self.batch_size
        batch = [self.frames[i] for i in self.order[start : start + self.batch_size]]
        # Reading a frame means reading a parquet row group, ~30 ms; threads overlap the I/O.
        with ThreadPoolExecutor(4) as pool:
            images = list(pool.map(lambda f: libero_data.read_frame(self.episodes[f[0]]["path"], f[1]), batch))
        return [self.datum(self.episodes[e], t, frame) for (e, t), frame in zip(batch, images)]

    def _submit(self, index: int) -> list[Future]:
        start = index * self.batch_size
        jobs = []
        for i in self.order[start : start + self.batch_size]:
            e, t = self.frames[i]
            episode = self.episodes[e]
            jobs.append((episode["path"], t, episode["instruction"], episode["episode"],
                         chunk_at(episode["actions"], t), self.seed, self.augment, self.codec.format))  # fmt: skip
        pool = preparation_pool()
        return [pool.submit(prepare_datum, job) for job in jobs]

    def get_batch(self, index: int) -> list[tinker.Datum]:
        # A batch depends only on (epoch seed, index), so one prepared ahead is
        # exactly the batch asked for; anything else waiting is stale and dropped.
        futures = self._ahead.pop((self.seed, index), None) or self._submit(index)
        for stale in [key for key in self._ahead if key[0] != self.seed or key[1] < index]:
            for future in self._ahead.pop(stale):
                future.cancel()
        for ahead in range(index + 1, min(index + 1 + PREFETCH_BATCHES, len(self))):
            if (self.seed, ahead) not in self._ahead:
                self._ahead[(self.seed, ahead)] = self._submit(ahead)
        return [future.result() for future in futures]

    def __len__(self) -> int:
        # The last batch may be short, so every frame is used once per epoch.
        return math.ceil(len(self.frames) / self.batch_size)

    def set_epoch(self, seed: int = 0) -> None:
        self.seed = seed
        self.order = list(range(len(self.frames)))
        random.Random(seed).shuffle(self.order)


@chz.chz
class LiberoChunkDatasetBuilder(SupervisedDatasetBuilder):
    dataset_dir: str
    suites: list[str]
    action_format: str
    # Recorded in the run's config.json, and checked so a resumed run cannot
    # silently train on a different binning.
    stats_sha256: str
    batch_size: int
    max_val_examples: int
    # Not used by the builder: recorded here so config.json holds it, and checked
    # by check_grad_clip_matches_run so a resumed run cannot change it.
    grad_clip: float

    def __call__(self) -> tuple[SupervisedDataset, SupervisedDataset | None]:
        if stats_sha256() != self.stats_sha256:
            raise SystemExit("libero_action_stats.json changed since this run started")
        episodes = libero_data.load_episodes(Path(self.dataset_dir), self.suites)
        train_episodes, val_episodes = split_episodes(episodes)
        val_frames = all_frames(val_episodes)
        random.Random(0).shuffle(val_frames)
        val_frames = val_frames[: self.max_val_examples]
        train_frames = all_frames(train_episodes)
        print(
            f"{len(train_episodes)} training episodes ({len(train_frames)} frames), "
            f"{len(val_episodes)} validation episodes ({len(val_frames)} frames scored)"
        )
        return (
            LiberoChunkDataset(train_episodes, train_frames, self.batch_size, self.action_format, True),
            LiberoChunkDataset(val_episodes, val_frames, self.batch_size, self.action_format, False),
        )


def enable_grad_clipping(norm: float = GRAD_CLIP_NORM) -> None:
    """Make the cookbook loop's optimiser steps clip the global gradient norm at norm.

    The loop builds tinker.AdamParams itself and has no clipping option, but
    Tinker's Adam clips when grad_clip_norm > 0, and 0 means no clipping. This
    rebinds the name the loop calls, for this process only;
    tinker.types.AdamParams is left as it is.
    """
    if norm < 0:
        raise SystemExit(f"--grad-clip must be 0 (no clipping) or positive, got {norm}")
    train.tinker.AdamParams = functools.partial(tinker.types.AdamParams, grad_clip_norm=float(norm))


RUN_RECORD = "libero_run.json"
# What defines a run, as config.json spells it. A relaunch that changes any of
# these would silently continue a different experiment, so it is refused.
# Safe to change between launches: submit_ahead, eval_every, rolling_save_every.
DEFINING_FIELDS = (
    "model_name", "renderer_name", "learning_rate", "lr_schedule", "num_epochs", "lora_rank",
    "max_steps", "save_every", "adam_beta1", "adam_beta2", "adam_eps",
    "dataset_builder.dataset_dir", "dataset_builder.suites", "dataset_builder.action_format",
    "dataset_builder.stats_sha256", "dataset_builder.batch_size", "dataset_builder.max_val_examples",
    "dataset_builder.grad_clip",
)  # fmt: skip
_NOT_RECORDED = "<not recorded>"


def _field(config: dict, field: str):
    for key in field.split("."):
        if not isinstance(config, dict) or key not in config:
            return _NOT_RECORDED
        config = config[key]
    return config


def run_definition(config: dict) -> dict:
    """The defining fields of a config, given as config.json stores it."""
    return {field: _field(config, field) for field in DEFINING_FIELDS}


def check_run_definition(log_path: Path, config: train.Config) -> None:
    """Refuse to continue a run directory with different defining arguments; record them at first launch.

    The cookbook rewrites config.json from the current arguments on every
    launch, so the definition is kept in its own file, which nothing else
    writes. A run directory from before this check has no such file; its
    config.json then still holds the previous launch's arguments, so that is
    compared instead, and the record is written from now on.
    """
    current = run_definition(json.loads(json.dumps(dump_config(config))))
    record_path = log_path / RUN_RECORD
    if record_path.exists():
        recorded, source = json.loads(record_path.read_text()), record_path
    elif (log_path / "config.json").exists():
        recorded, source = run_definition(json.loads((log_path / "config.json").read_text())), log_path / "config.json"
    else:
        recorded, source = None, None
    if recorded is not None:
        differences = {
            field: (recorded.get(field, _NOT_RECORDED), value)
            for field, value in current.items()
            if recorded.get(field, _NOT_RECORDED) != value
        }
        if differences:
            listed = "; ".join(f"{field}: was {old!r}, now {new!r}" for field, (old, new) in differences.items())
            raise SystemExit(f"{log_path} was started with different settings ({source.name}): {listed}. "
                             "Rerun with the same arguments or use another --name")  # fmt: skip
    if not record_path.exists():
        log_path.mkdir(parents=True, exist_ok=True)
        record_path.write_text(json.dumps(current, indent=1) + "\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--name", required=True, help="run directory under runs/")
    parser.add_argument("--suites", nargs="+", default=list(SUITES), choices=SUITES)
    parser.add_argument("--dataset-dir", default=str(libero_data.DATASET_DIR))
    parser.add_argument("--action-format", choices=FORMATS, default="spaced")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=2)
    # 5.4e-4 is tinker_cookbook.hyperparam_utils.get_lr() for this model with LoRA.
    parser.add_argument("--lr", type=float, default=5.4e-4)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--checkpoints", type=int, default=6,
                        help="evenly spaced kept checkpoints, each 2 of the org's 100 free; 0 keeps the final one only")  # fmt: skip
    parser.add_argument("--eval-every", type=int, default=50,
                        help="steps between validation passes; 0 disables validation")  # fmt: skip
    parser.add_argument("--val-examples", type=int, default=None,
                        help="validation frames scored per pass, one sampling call each (default 4 x batch size)")  # fmt: skip
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--submit-ahead", type=int, default=2,
                        help="batches submitted ahead of the one being waited on")  # fmt: skip
    parser.add_argument("--grad-clip", type=float, default=GRAD_CLIP_NORM,
                        help="clip the global gradient norm at this value; 0 disables clipping")  # fmt: skip
    args = parser.parse_args(argv)
    if args.grad_clip < 0:
        raise SystemExit(f"--grad-clip must be 0 (no clipping) or positive, got {args.grad_clip}")
    if args.checkpoints < 0:
        raise SystemExit(f"--checkpoints must be 0 (final only) or positive, got {args.checkpoints}")
    if args.val_examples is None:
        args.val_examples = 4 * args.batch_size
    return args


def build_config(args: argparse.Namespace) -> train.Config:
    ActionCodec(args.action_format)  # stops here if the stats file is missing
    episodes = libero_data.load_episodes(Path(args.dataset_dir), args.suites)
    train_episodes, _ = split_episodes(episodes)
    total_steps = math.ceil(len(all_frames(train_episodes)) / args.batch_size) * args.epochs
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)
    # The cookbook reads save_every 0 as no periodic saves; the final one is always kept.
    save_every = max(1, math.ceil(total_steps / args.checkpoints)) if args.checkpoints else 0
    print(f"{total_steps} steps, " + (f"keeping a checkpoint every {save_every}" if save_every else "keeping the final checkpoint only"))
    return train.Config(
        log_path=str(Path("runs") / args.name),
        model_name=require_free(MODEL_NAME),
        recipe_name="inkling_libero",
        renderer_name=RENDERER_NAME,
        dataset_builder=LiberoChunkDatasetBuilder(
            dataset_dir=args.dataset_dir,
            suites=args.suites,
            action_format=args.action_format,
            stats_sha256=stats_sha256(),
            batch_size=args.batch_size,
            max_val_examples=args.val_examples,
            grad_clip=args.grad_clip,
        ),
        learning_rate=args.lr,
        num_epochs=args.epochs,
        lora_rank=args.lora_rank,
        save_every=save_every,
        # Short-lived state saves between the kept ones, so a restart loses little.
        rolling_save_every=25,
        eval_every=args.eval_every,
        max_steps=args.max_steps,
        submit_ahead=args.submit_ahead,
    )


def main() -> None:
    args = parse_args()
    config = build_config(args)
    check_run_definition(Path(config.log_path), config)
    print(f"gradient clipping: {f'global norm {args.grad_clip}' if args.grad_clip > 0 else 'off'}")
    enable_grad_clipping(args.grad_clip)
    asyncio.run(train.main(config))


if __name__ == "__main__":
    main()

"""The physical-intelligence/libero training data: episodes by suite, actions and frames.

    python -m inkling_libero.libero_data --suites libero_spatial   # check what is on disk
    python -m inkling_libero.libero_data --write-stats              # (re)create libero_action_stats.json

An episode's suite is found by matching its task text to the benchmark's task
language. Every episode that the metadata lists for a selected suite must be
on disk with the length the metadata gives, or loading stops: a missing file
would otherwise silently shrink the training set.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from inkling_libero.libero_common import ACTION_DIM, CAMERAS, STATS_PATH
from inkling_libero.libero_env import SUITES, get_suite

DATASET_DIR = Path("data/libero/pi_libero")


def benchmark_tasks() -> dict[str, tuple[str, int]]:
    """Task language -> (suite, task id) over all four suites."""
    tasks: dict[str, tuple[str, int]] = {}
    for suite in SUITES:
        benchmark = get_suite(suite)
        for task_id in range(benchmark.n_tasks):
            language = benchmark.get_task(task_id).language
            if language in tasks:
                raise SystemExit(f"task language {language!r} is in both {tasks[language][0]} and {suite}")
            tasks[language] = (suite, task_id)
    return tasks


def read_actions(path: str) -> np.ndarray:
    table = pq.read_table(path, columns=["actions", "frame_index"])
    frames = table.column("frame_index").to_numpy()
    if not np.array_equal(frames, np.arange(len(frames))):
        raise SystemExit(f"{path}: rows are not frames 0..{len(frames) - 1} in order")
    return np.stack(table.column("actions").to_numpy(zero_copy_only=False)).astype(np.float32)


def load_episodes(dataset_dir: Path, suites: list[str]) -> list[dict]:
    """Every episode of the selected suites, in episode order, with its actions loaded."""
    meta = dataset_dir / "meta"
    info = json.loads((meta / "info.json").read_text())
    tasks = benchmark_tasks()
    entries = [json.loads(line) for line in (meta / "episodes.jsonl").read_text().splitlines()]
    if len(entries) != info["total_episodes"]:
        raise SystemExit(f"{meta}: episodes.jsonl has {len(entries)} episodes, info.json says {info['total_episodes']}")

    episodes, missing = [], []
    for entry in entries:
        (text,) = entry["tasks"]
        if text not in tasks:
            raise SystemExit(f"episode {entry['episode_index']}: task {text!r} is in no LIBERO suite")
        suite, task_id = tasks[text]
        if suite not in suites:
            continue
        index = entry["episode_index"]
        path = dataset_dir / info["data_path"].format(
            episode_chunk=index // info["chunks_size"], episode_index=index
        )
        if not path.exists():
            missing.append(path)
            continue
        episodes.append(
            {"episode": index, "suite": suite, "task_id": task_id, "instruction": text,
             "length": entry["length"], "path": str(path)}
        )  # fmt: skip
    if missing:
        raise SystemExit(
            f"{len(missing)} of {len(missing) + len(episodes)} episode files that {meta} lists for "
            f"{', '.join(suites)} are missing, e.g. {missing[0]}"
        )
    for suite in suites:
        found = {e["task_id"] for e in episodes if e["suite"] == suite}
        if found != set(range(get_suite(suite).n_tasks)):
            raise SystemExit(f"{suite}: the dataset has episodes for tasks {sorted(found)} only")

    for episode in episodes:
        episode["actions"] = read_actions(episode["path"])
        if len(episode["actions"]) != episode["length"]:
            raise SystemExit(
                f"{episode['path']} has {len(episode['actions'])} frames, the metadata says {episode['length']}"
            )
    return episodes


def read_frame(path: str, t: int) -> dict[str, np.ndarray]:
    """Both camera images of frame t, decoded. Reads one parquet row group, not the file."""
    parquet = pq.ParquetFile(path)
    first = 0
    for group in range(parquet.metadata.num_row_groups):
        rows = parquet.metadata.row_group(group).num_rows
        if t < first + rows:
            table = parquet.read_row_group(group, columns=list(CAMERAS))
            return {
                camera: np.asarray(
                    Image.open(io.BytesIO(table.column(camera)[t - first].as_py()["bytes"])).convert("RGB")
                )
                for camera in CAMERAS
            }
        first += rows
    raise IndexError(f"{path} has no frame {t}")


def write_stats(dataset_dir: Path) -> None:
    stats = json.loads((dataset_dir / "meta" / "stats.json").read_text())["actions"]
    if len(stats["min"]) != ACTION_DIM or len(stats["max"]) != ACTION_DIM:
        raise SystemExit("meta/stats.json does not hold 7-dimensional action stats")
    STATS_PATH.write_text(
        json.dumps(
            {
                "source": "physical-intelligence/libero meta/stats.json, actions, all four suites",
                "min": stats["min"],
                "max": stats["max"],
            },
            indent=1,
        )
        + "\n"
    )
    print(f"wrote {STATS_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--suites", nargs="+", default=list(SUITES), choices=SUITES)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--write-stats", action="store_true")
    args = parser.parse_args()
    if args.write_stats:
        write_stats(args.dataset_dir)
        return
    episodes = load_episodes(args.dataset_dir, args.suites)
    for suite in args.suites:
        rows = [e for e in episodes if e["suite"] == suite]
        print(f"{suite}: {len(rows)} episodes, {sum(len(e['actions']) for e in rows)} frames")


if __name__ == "__main__":
    main()

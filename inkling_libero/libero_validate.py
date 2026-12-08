"""Check that our LIBERO harness and the training dataset agree with each other.

    python -m inkling_libero.libero_validate --task-id 0 --episodes 5

For one task this replays training-dataset episodes through `LiberoEnv` and
reports, per episode, whether the task succeeds, how far our rendered images
and computed robot state are from the ones stored in the dataset, and whether
rendering on demand matches robosuite's own per-step camera observations.

The dataset does not store simulator states, so each dataset episode is first
matched to the original LIBERO demo it was derived from (same actions with the
idle steps removed), and the episode starts from that demo's first state.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import h5py
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

from inkling_libero.libero_env import SUITES, LiberoEnv

DATASET = "physical-intelligence/libero"
RAW_DEMOS = "yifengzhu-hf/LIBERO-datasets"


def is_subsequence(needle: np.ndarray, haystack: np.ndarray) -> bool:
    """Whether the rows of `needle` appear in `haystack` in order."""
    position = 0
    for row in needle:
        while position < len(haystack) and not np.allclose(haystack[position], row, atol=1e-5):
            position += 1
        if position == len(haystack):
            return False
        position += 1
    return True


def decode(cell: dict) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(cell["bytes"])).convert("RGB"))


def on_demand_matches_per_step(env: LiberoEnv) -> float:
    """Largest pixel difference between `observe()` and robosuite's camera observables."""
    robosuite_env = env._robosuite
    names = [name for name in robosuite_env._observables if name.endswith("_image")]
    for name in names:
        robosuite_env._observables[name].set_enabled(True)
        robosuite_env._observables[name].set_active(True)
    reference = robosuite_env._get_observations(force_update=True)
    for name in names:
        robosuite_env._observables[name].set_enabled(False)
        robosuite_env._observables[name].set_active(False)
    ours = env.observe()["images"]
    pairs = [("image", "agentview_image"), ("wrist_image", "robot0_eye_in_hand_image")]
    return max(
        float(np.abs(ours[a].astype(int) - reference[b][::-1, ::-1].astype(int)).max())
        for a, b in pairs
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--suite", default="libero_spatial", choices=SUITES)
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--data-root", type=Path, default=Path("data/libero"))
    parser.add_argument("--save-frames", type=Path, help="write side-by-side frames here")
    args = parser.parse_args()

    dataset_dir = args.data_root / "pi_libero"
    env = LiberoEnv(args.suite, args.task_id)
    fetch = lambda name: hf_hub_download(DATASET, name, repo_type="dataset", local_dir=dataset_dir)  # noqa: E731
    episodes = [json.loads(line) for line in open(fetch("meta/episodes.jsonl"))]
    indices = [e["episode_index"] for e in episodes if e["tasks"][0] == env.instruction]
    raw_path = hf_hub_download(
        RAW_DEMOS,
        f"{args.suite}/{env.task_name}_demo.hdf5",
        repo_type="dataset",
        local_dir=args.data_root / "raw_demos",
    )
    print(f"{args.suite} task {args.task_id}: {env.instruction!r}, {len(indices)} dataset episodes")

    with h5py.File(raw_path) as raw:
        demos = {name: raw[f"data/{name}/actions"][()] for name in raw["data"]}
        results = []
        for index in indices[: args.episodes]:
            table = pq.read_table(
                fetch(f"data/chunk-{index // 1000:03d}/episode_{index:06d}.parquet")
            ).to_pandas()
            actions = np.stack(table["actions"].to_numpy())
            matches = [name for name, raw_actions in demos.items() if is_subsequence(actions, raw_actions)]
            if len(matches) != 1:
                print(f"  episode {index}: matched {len(matches)} original demos, skipping")
                continue
            demo = matches[0]
            env.reset(raw[f"data/{demo}/states"][0])

            image_error, state_error, render_error, success = [], [], 0.0, False
            for t, action in enumerate(actions):
                if t % 20 == 0:
                    observation = env.observe()
                    for key in ("image", "wrist_image"):
                        stored = decode(table.iloc[t][key])
                        ours = observation["images"][key]
                        image_error.append(np.abs(ours.astype(int) - stored.astype(int)).mean())
                        if args.save_frames and t in (0, 40) and index == indices[0]:
                            args.save_frames.mkdir(parents=True, exist_ok=True)
                            Image.fromarray(np.concatenate([ours, stored], axis=1)).save(
                                args.save_frames / f"ep{index}_t{t}_{key}_ours_vs_dataset.png"
                            )
                    state_error.append(np.abs(observation["state"] - np.asarray(table.iloc[t]["state"])))
                    if t == 0:
                        render_error = on_demand_matches_per_step(env)
                success = env.step(action)
                if success:
                    break
            state_error = np.max(state_error, axis=0)
            results.append(success)
            print(
                f"  episode {index} <- {demo} ({len(demos[demo])} raw steps, {len(actions)} kept): "
                f"success={success}, image mean abs diff {np.mean(image_error):.2f}/255, "
                f"state max abs diff pos {state_error[:3].max():.4f} rot {state_error[3:6].max():.4f} "
                f"grip {state_error[6:].max():.4f}, on-demand vs per-step render diff {render_error:.0f}"
            )
    env.close()
    print(f"replayed {len(results)} dataset episodes, {sum(results)} succeeded")


if __name__ == "__main__":
    main()

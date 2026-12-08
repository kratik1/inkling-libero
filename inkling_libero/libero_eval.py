"""Closed-loop evaluation on LIBERO with the standard protocol.

    # Inkling 2 Mini as released, then a fine-tuned checkpoint
    python -m inkling_libero.libero_eval --policy tinker --suites libero_spatial --out results/libero_base.json
    python -m inkling_libero.libero_eval --policy tinker --model-path tinker://... --out results/libero_ft.json

    # harness checks that need no API key
    python -m inkling_libero.libero_eval --policy hold --tasks 0 1 --trials 3 --out results/libero_hold.json
    python -m inkling_libero.libero_eval --policy replay-encoded --suites libero_spatial --trials 2 \
        --out results/libero_replay.json

For each suite, task and trial: reseed, reset to the benchmark's
init_states[trial], take 10 no-op settle steps, then at most MAX_STEPS[suite]
policy steps, executing every predicted action before asking again. Success
means the environment reported the task done.

--starts fresh replaces the benchmark's start states with ones it never
evaluates on (trial i: the scene LIBERO's own reset places with seed
FRESH_SEED_START + i), for choosing between checkpoints without touching the
states the published number comes from. Everything else is unchanged.

--trial-start K with --trials N runs trials K..K+N-1 (default K = 0). With
--env-per-episode every episode runs in a newly constructed env, whose first
reset is that episode's own; without it a worker keeps its env for the next
episode of the same task (see _run_job). Each episode row records
env_resets_before, the number of resets its env had before the episode.

Decoder options (tinker policy, --samples > 1; both off by default):
  --ensemble overlap --requery-every R   ask every R steps and execute, at each
      step, the aggregate of every sample of every call whose 8-action chunk
      covers that step (run_episode_ensemble).
  --pool-model-path P   a second checkpoint of the same run directory; --samples
      is split evenly between the two, both asked with the same prompt, and
      the samples pooled before aggregation.
Every option is a setting (resume refuses a mix) and every executed action
stays recomputable from the call log (python -m inkling_libero.audit_calls).

replay-encoded plays dataset episodes through the action text codec instead of
asking a model: trial i is the task's i-th dataset episode, started from the
original demo it came from (the benchmark's init states are different scenes).
It checks the codec, the gripper handling and the harness together.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
import time
import uuid
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np

from inkling_libero import libero_data
from inkling_libero.libero_common import (
    CAMERAS,
    CHUNK,
    EFFORT,
    FORMATS,
    MODEL_NAME,
    RENDERER_NAME,
    STATS_PATH,
    ActionCodec,
    build_messages,
    chunk_at,
    encode_jpeg,
    prepare_image,
    require_free,
    stats_sha256,
)
from inkling_libero.libero_env import MAX_STEPS, NOOP_ACTION, SUITES, LiberoEnv

FRESH_SEED_START = 100_000
STARTS = ("official", "fresh")
ENSEMBLES = ("none", "overlap")
# The decoder options with the value that means "off". A call record (or a log
# header written before the options existed) without one of them was made with it off.
DECODER_DEFAULTS = {"ensemble": "none", "pool_model_path": None}


class HoldPolicy:
    """Never moves. The floor: any success here is the task succeeding by itself."""

    def act(self, instruction: str, images: dict) -> tuple[np.ndarray, dict]:
        return np.tile(np.asarray(NOOP_ACTION, dtype=np.float32), (CHUNK, 1)), {}


class ReplayEncodedPolicy:
    """Plays back a dataset episode after encoding each chunk to text and decoding it."""

    def __init__(self, actions: np.ndarray, codec: ActionCodec, exec_horizon: int):
        self.actions, self.codec, self.exec_horizon, self.t = actions, codec, exec_horizon, 0

    def act(self, instruction: str, images: dict) -> tuple[np.ndarray, dict]:
        chunk = chunk_at(self.actions, self.t)
        # Past the demo's end, stay still with its last gripper command instead of
        # repeating its last motion, so a truncated demo cannot finish by drifting.
        past_end = np.arange(self.t, self.t + CHUNK) >= len(self.actions)
        chunk[past_end, :-1] = 0.0
        chunk[past_end, -1] = self.actions[-1, -1]
        self.t += self.exec_horizon
        return self.codec.decode(self.codec.encode(chunk)), {}


def build_prompt(renderer, codec: ActionCodec, instruction: str, images: dict, effort: float):
    """The model input for one decision step, images centre-cropped as in training."""
    uris = [prepare_image(images[camera]) for camera in CAMERAS]
    messages = build_messages(instruction, uris, codec.system_prompt)
    return renderer.build_generation_prompt(messages, effort=effort)


def aggregate_chunks(chunks: list[np.ndarray], codec: ActionCodec, previous_gripper: float) -> np.ndarray | None:
    """Combine several sampled action chunks into one; None if none is usable.

    Only complete chunks (all CHUNK actions) count; unparseable and short ones
    are left out. For each of the 6 arm numbers of each of the CHUNK actions,
    the result is the median of the samples' integer bins, taking the lower of
    the two middle values when the count is even, so it is always a bin some
    sample chose; it is then decoded with the training stats as usual. Each
    action's gripper command is the majority vote of the samples' open/close
    commands, and a tie keeps the command before it (for the first action, the
    command in force when the model was asked).
    """
    usable = [chunk for chunk in chunks if len(chunk) == CHUNK]
    if not usable:
        return None
    bins = np.sort(np.stack([codec.to_bins(chunk) for chunk in usable]), axis=0)  # [n, CHUNK, dims]
    median = bins[(len(usable) - 1) // 2]
    actions = codec.from_bins(median).astype(np.float32)
    votes = np.sign(np.stack([chunk[:, -1] for chunk in usable])).sum(axis=0)  # +1 close, -1 open
    gripper = previous_gripper
    for i, vote in enumerate(votes):
        gripper = 1.0 if vote > 0 else -1.0 if vote < 0 else gripper
        actions[i, -1] = gripper
    return actions


def aggregate_step(candidates: np.ndarray, codec: ActionCodec, previous_gripper: float) -> np.ndarray:
    """One action from several candidate actions [n, ACTION_DIM], by aggregate_chunks' rule.

    The candidates are complete samples' predictions for one env step. Each
    number is the lower median of the candidates' 0-999 bins (sorted[(n - 1) // 2]),
    decoded with the training stats; the gripper is the majority of the
    candidates' open/close commands, a tie keeping previous_gripper. With the
    samples of one call this gives exactly aggregate_chunks' action at that
    position (tested).
    """
    candidates = np.asarray(candidates, dtype=np.float32)
    bins = np.sort(codec.to_bins(candidates), axis=0)[(len(candidates) - 1) // 2]
    action = codec.from_bins(bins).astype(np.float32)
    vote = np.sign(candidates[:, -1]).sum()  # +1 close, -1 open
    action[-1] = 1.0 if vote > 0 else -1.0 if vote < 0 else previous_gripper
    return action


def decide(chunks: list[np.ndarray], codec: ActionCodec, previous_gripper: float, samples: int) -> np.ndarray:
    """The chunk one call returns from its decoded samples.

    TinkerPolicy.act and audit_calls both decide through this: a single sample
    is used as is; several are aggregated (aggregate_chunks), and no usable one
    gives no actions.
    """
    if samples == 1:
        return chunks[0]
    aggregate = aggregate_chunks(chunks, codec, previous_gripper)
    return np.zeros((0, len(NOOP_ACTION)), dtype=np.float32) if aggregate is None else aggregate


def sample_status(chunk: np.ndarray, samples: int) -> str:
    """How one sampled reply was used: complete replies are used; with samples > 1
    (aggregate_chunks) the others are left out, with a single sample they are used as is."""
    if len(chunk) == CHUNK:
        return "used"
    reason = "unparsable" if len(chunk) == 0 else f"short:{len(chunk)}"
    return f"excluded:{reason}" if samples > 1 else f"used:{reason}"


def call_audit(tokens: list[list[int]], texts: list[str], chunks: list[np.ndarray], actions: np.ndarray,
               previous_gripper: float, samples: int, max_tokens: int, codec: ActionCodec) -> dict:  # fmt: skip
    """One model call as the audit log keeps it: every sample, its status, and the chunk used.

    actions are float32, so tolist() gives floats that JSON round-trips exactly;
    bins are the same chunk as 0-999 integers (gripper included, as in the text).
    """
    return {
        "previous_gripper": float(previous_gripper),
        "texts": list(texts),
        "tokens": tokens,
        "sample_status": [sample_status(chunk, samples) for chunk in chunks],
        "sample_truncated": [len(t) >= max_tokens for t in tokens],
        "actions": np.asarray(actions, dtype=np.float32).tolist(),
        "bins": codec.to_bins(actions).tolist() if len(actions) else [],
    }


class TinkerPolicy:
    """Samples an action chunk from Inkling 2 Mini, base or fine-tuned.

    With samples > 1 it asks for that many chunks in one call and returns their
    aggregate (aggregate_chunks). run_episode sets previous_gripper before each
    call, for the aggregate's tie rule.

    With pool_model_path, half of the samples come from each checkpoint: both
    are asked at once with the same prompt (two requests in flight), and the
    replies are pooled, the first checkpoint's first, before aggregation.
    """

    previous_gripper = -1.0
    pool_sampler = None  # second checkpoint's sampler, or None

    def __init__(self, model_path: str | None, codec: ActionCodec, temperature: float,
                 effort: float, max_tokens: int, samples: int = 1,
                 pool_model_path: str | None = None):  # fmt: skip
        import tinker
        from tinker_cookbook.renderers import get_renderer, get_text_content
        from tinker_cookbook.tokenizer_utils import get_tokenizer

        self._get_text = get_text_content
        self.renderer = get_renderer(RENDERER_NAME, get_tokenizer(MODEL_NAME))
        service = tinker.ServiceClient()
        if model_path:
            self.sampler = service.create_sampling_client(model_path=model_path).result()
        else:
            self.sampler = service.create_sampling_client(
                base_model=require_free(MODEL_NAME)
            ).result()
        if pool_model_path:
            if samples % 2:
                raise ValueError(f"pooling two checkpoints needs an even --samples, got {samples}")
            self.pool_sampler = service.create_sampling_client(model_path=pool_model_path).result()
        self.codec, self.effort, self.samples = codec, effort, samples
        self.params = tinker.SamplingParams(
            max_tokens=max_tokens, temperature=temperature, stop=self.renderer.get_stop_sequences()
        )

    def act(self, instruction: str, images: dict) -> tuple[np.ndarray, dict]:
        prompt = build_prompt(self.renderer, self.codec, instruction, images, self.effort)
        started = time.time()
        sample_model = model_latency = None
        if self.pool_sampler is None:
            sequences = self.sampler.sample(
                prompt=prompt, num_samples=self.samples, sampling_params=self.params
            ).result().sequences
        else:
            # Both requests are sent before either is waited on, so they run concurrently.
            half = self.samples // 2
            futures = [sampler.sample(prompt=prompt, num_samples=half, sampling_params=self.params)
                       for sampler in (self.sampler, self.pool_sampler)]  # fmt: skip
            sequences, sample_model, model_latency = [], [], []
            for index, future in enumerate(futures):
                replies = list(future.result().sequences)
                model_latency.append(time.time() - started)  # until this checkpoint's replies were in
                if len(replies) != half:
                    raise RuntimeError(f"checkpoint {index} returned {len(replies)} samples, asked for {half}")
                sequences += replies
                sample_model += [index] * half
        texts = []
        for sequence in sequences:
            try:
                texts.append(self._get_text(self.renderer.parse_response(sequence.tokens)[0]))
            except ValueError:
                texts.append("")
        lengths = [len(sequence.tokens) for sequence in sequences]
        chunks = [self.codec.decode(text) for text in texts]
        previous_gripper = self.previous_gripper  # what the aggregate's tie rule was given
        actions = decide(chunks, self.codec, previous_gripper, self.samples)
        excluded = 0 if self.samples == 1 else sum(len(chunk) != CHUNK for chunk in chunks)
        latency = time.time() - started
        # Read-only record of this call for the audit log (call_audit); built from
        # the values above after the actions are fixed, so it cannot change them.
        audit = call_audit(
            [list(sequence.tokens) for sequence in sequences], texts, chunks, actions,
            previous_gripper, self.samples, self.params.max_tokens, self.codec,
        )  # fmt: skip
        if sample_model is not None:  # which checkpoint gave each sample, and when its replies were in
            audit.update(sample_model=sample_model, model_latency=model_latency)
        return actions, {
            "latency": latency,
            "prompt_tokens": prompt.length,
            "sampled_tokens": sum(lengths),
            # Hit the token limit (any sample): a reply was cut off rather than ended by the model.
            "truncated": max(lengths) >= self.params.max_tokens,
            "excluded_samples": excluded,
            "text": texts[0],
            "audit": audit,
            # Every sample decoded, for run_episode_ensemble (not logged: the texts are).
            "chunks": chunks,
        }


AUDIT_KEY = "_audit_calls"


def run_episode(env: LiberoEnv, init_state: np.ndarray, policy, exec_horizon: int) -> dict:
    env.reset(init_state)
    limit = MAX_STEPS[env.suite_name]
    previous = np.asarray(NOOP_ACTION, dtype=np.float32)
    calls, unparsed, short, first_text = [], 0, 0, None
    audits = []  # one per model call of a policy that reports "audit" (TinkerPolicy)
    steps, success = 0, False
    while steps < limit and not success:
        if hasattr(policy, "previous_gripper"):
            policy.previous_gripper = float(previous[-1])
        actions, call = policy.act(env.instruction, env.observe()["images"])
        if call:
            calls.append(call)
            first_text = call["text"] if first_text is None else first_text
        if "audit" in call:
            audits.append({"decision": len(calls) - 1, "env_step": steps, "latency": call["latency"],
                           **call["audit"], "held": len(actions) == 0})  # fmt: skip
        if len(actions) == 0:
            # Nothing usable came back: hold the arm still, keeping the gripper as it
            # was, for a whole chunk before looking and asking again. Repeating the
            # last motion would keep moving the arm, and asking every step would turn
            # a model that never answers properly into one API call per step.
            unparsed += 1
            actions = np.zeros((exec_horizon, len(previous)), dtype=np.float32)
            actions[:, -1] = previous[-1]
        elif len(actions) < CHUNK:
            short += 1
        for action in actions[:exec_horizon]:
            success = env.step(action)
            previous = action
            steps += 1
            if success or steps == limit:
                break
        if audits and "executed" not in audits[-1]:
            audits[-1]["executed"] = steps - audits[-1]["env_step"]  # held steps included
    result = {
        "success": success,
        "steps": steps,
        "model_calls": len(calls),
        "unparsed_calls": unparsed,
        "short_calls": short,
        "truncated_calls": sum(bool(c.get("truncated")) for c in calls),
        "excluded_samples": sum(c.get("excluded_samples", 0) for c in calls),
        "latency": float(np.mean([c["latency"] for c in calls])) if calls else 0.0,
        "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
        "sampled_tokens": sum(c["sampled_tokens"] for c in calls),
        "first_response": first_text,
    }
    if audits:
        result[AUDIT_KEY] = audits  # removed by main() before the row is logged
    return result


def ensemble_action(live: list[tuple[int, int, list]], step: int, previous_gripper: float,
                    codec: ActionCodec) -> tuple[np.ndarray, dict]:  # fmt: skip
    """The action --ensemble overlap executes at env step `step`, and its log record.

    live holds (decision index, env step of that call, [(sample index, chunk)])
    for calls so far, the chunks being complete samples only. The candidates are
    the actions every sample of every call whose chunk covers this step
    predicts for it: call c covers steps c.step .. c.step + CHUNK - 1, so a
    sample of c contributes its action number step - c.step. They are taken in
    call order, then sample order, and aggregated by aggregate_step with equal
    weights. No candidate (every covering call gave nothing usable): hold still
    with previous_gripper, as the evaluator does on an unusable reply.

    The record: the step, the (decision, sample) of every candidate used, held,
    and the action (float32 values) and its bins.
    """
    candidates, sources = [], []
    for decision, start, complete in live:
        offset = step - start
        if 0 <= offset < CHUNK:
            for index, chunk in complete:
                candidates.append(chunk[offset])
                sources.append([decision, index])
    record: dict = {"step": step}
    if not candidates:
        action = np.zeros(len(NOOP_ACTION), dtype=np.float32)
        action[-1] = previous_gripper
        record.update(sources=[], held=True)
    else:
        action = aggregate_step(np.stack(candidates), codec, previous_gripper)
        record.update(sources=sources, held=False)
    record.update(action=action.tolist(), bins=codec.to_bins(action).tolist())
    return action, record


def run_episode_ensemble(env: LiberoEnv, init_state: np.ndarray, policy, interval: int, codec: ActionCodec) -> dict:
    """run_episode with --ensemble overlap: a call every `interval` steps, each step aggregated over calls.

    Call d is made at env step d * interval (the scene observed then) and, as
    always, predicts the CHUNK actions for steps d * interval .. + CHUNK - 1.
    Each executed action comes from ensemble_action over every call covering
    its step: at most ceil(CHUNK / interval) calls. At the start of an episode
    fewer calls exist (steps 0 .. interval - 1 have call 0 only, and so on, until
    step CHUNK - interval). A call with no usable sample adds no candidates and
    counts as unparsed; older calls still cover its steps, and a step that no
    usable sample covers is held (zero motion, gripper kept) on its own, the next
    call still coming `interval` steps after the last. The call's own aggregate
    is computed and logged as usual (actions, bins, held = no usable sample),
    for the audit, but not executed as such. interval CHUNK gives exactly
    run_episode's decisions at exec horizon CHUNK (tested).

    Logged per call: "executed" (steps run before the next call) and "steps",
    one ensemble_action record per executed step. The row adds held_steps.
    """
    env.reset(init_state)
    limit = MAX_STEPS[env.suite_name]
    previous = np.asarray(NOOP_ACTION, dtype=np.float32)
    calls, audits, live = [], [], []
    unparsed = short = held = 0
    first_text = None
    steps, success = 0, False
    while steps < limit and not success:
        policy.previous_gripper = float(previous[-1])
        own, call = policy.act(env.instruction, env.observe()["images"])
        decision = len(calls)
        calls.append(call)
        first_text = call["text"] if first_text is None else first_text
        unparsed += len(own) == 0
        short += 0 < len(own) < CHUNK
        live = [entry for entry in live if entry[1] + CHUNK > steps]  # calls that still cover a step
        live.append((decision, steps, [(i, chunk) for i, chunk in enumerate(call["chunks"]) if len(chunk) == CHUNK]))
        audit = {"decision": decision, "env_step": steps, "latency": call["latency"], **call["audit"],
                 "held": len(own) == 0, "steps": []}  # fmt: skip
        audits.append(audit)
        for _ in range(interval):
            action, record = ensemble_action(live, steps, float(previous[-1]), codec)
            audit["steps"].append(record)
            held += record["held"]
            success = env.step(action)
            previous = action
            steps += 1
            if success or steps == limit:
                break
        audit["executed"] = steps - audit["env_step"]
    result = {
        "success": success,
        "steps": steps,
        "model_calls": len(calls),
        "unparsed_calls": unparsed,
        "short_calls": short,
        "truncated_calls": sum(bool(c.get("truncated")) for c in calls),
        "excluded_samples": sum(c.get("excluded_samples", 0) for c in calls),
        "latency": float(np.mean([c["latency"] for c in calls])) if calls else 0.0,
        "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
        "sampled_tokens": sum(c["sampled_tokens"] for c in calls),
        "first_response": first_text,
        "held_steps": held,
    }
    if audits:
        result[AUDIT_KEY] = audits
    return result


def replay_source(env: LiberoEnv, episode: dict, dataset_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """A dataset episode's actions and the first state of the original demo it came from."""
    import h5py
    from huggingface_hub import hf_hub_download

    from inkling_libero.libero_validate import RAW_DEMOS, is_subsequence

    raw_path = hf_hub_download(
        RAW_DEMOS, f"{env.suite_name}/{env.task_name}_demo.hdf5", repo_type="dataset",
        local_dir=dataset_dir.parent / "raw_demos",
    )  # fmt: skip
    actions = libero_data.read_actions(episode["path"])
    with h5py.File(raw_path) as raw:
        matches = [name for name in raw["data"] if is_subsequence(actions, raw[f"data/{name}/actions"][()])]
        if len(matches) != 1:
            raise RuntimeError(f"episode {episode['episode']} matches {len(matches)} original demos")
        return actions, raw[f"data/{matches[0]}/states"][0]


def fresh_start(env: LiberoEnv, trial: int) -> np.ndarray:
    """A start state outside the benchmark's: the scene LIBERO's reset places with a fixed seed.

    LIBERO's seed() seeds numpy's global generator, which its object placement draws from.
    """
    env.env.seed(FRESH_SEED_START + trial)
    env.env.reset()
    return env.env.get_sim_state()


_WORKER: dict = {}


def _build_env(suite: str, task_id: int) -> LiberoEnv:
    """A new env for one task that counts its resets (env.resets), for the episode rows.

    The count matters because hf-libero's reset is not memoryless on some tasks:
    every hard reset appends one more joint-state sampler to the env's
    object_property_initializers and never clears the list, and each sampler
    draws once from numpy's global generator before fixtures and objects are
    placed. So on those tasks (libero_10 tasks 3, 8, 9; libero_spatial task 4)
    "seed, then reset" gives a scene that depends on how often this env object
    was reset before. The wrapper only counts: it calls LIBERO's reset unchanged.
    """
    env = LiberoEnv(suite, task_id)
    env.resets = 0
    reset = env.env.reset

    def counted_reset(*args, **kwargs):
        env.resets += 1
        return reset(*args, **kwargs)

    env.env.reset = counted_reset
    return env


def _init_worker(config: dict) -> None:
    """Per-process state: one policy, and the env of the task it ran last."""
    codec = ActionCodec(config["action_format"])
    _WORKER.update(config=config, codec=codec, env=None, key=None, policy=None, envs_built=0)
    if config["policy"] == "tinker":
        _WORKER["policy"] = TinkerPolicy(
            config["model_path"], codec, config["temperature"], config["effort"], config["max_tokens"],
            config["samples"], pool_model_path=config.get("pool_model_path"),
        )
    elif config["policy"] == "hold":
        _WORKER["policy"] = HoldPolicy()


def _run_job(job: tuple[str, int, int]) -> dict:
    suite, task_id, trial = job
    config = _WORKER["config"]
    # Without --env-per-episode a worker keeps its env while consecutive jobs it
    # pulls are of the same task. Jobs are queued in task order and each idle
    # worker takes the next one, so whether two trials of a task land on one
    # worker depends on trials per task versus workers and on episode lengths:
    # with 5 trials per task and 24 workers it in practice never happened; with
    # 50 it mostly did. --env-per-episode makes every episode start from a new env.
    build_s = None
    if config.get("env_per_episode") or _WORKER["key"] != (suite, task_id):
        if _WORKER["env"] is not None:
            _WORKER["env"].close()
            _WORKER["env"] = None
        built = time.time()
        _WORKER["env"], _WORKER["key"] = _build_env(suite, task_id), (suite, task_id)
        build_s = round(time.time() - built, 3)
        _WORKER["envs_built"] += 1
    env, policy = _WORKER["env"], _WORKER["policy"]
    resets_before = env.resets
    if config["policy"] == "replay-encoded":
        episode = config["replay"][f"{suite}/{task_id}"][trial]
        actions, init_state = replay_source(env, episode, Path(config["dataset_dir"]))
        if config["truncate_steps"]:
            if config["truncate_steps"] >= len(actions):
                raise RuntimeError(f"episode {episode['episode']} has only {len(actions)} steps")
            actions = actions[: -config["truncate_steps"]]
        policy = ReplayEncodedPolicy(actions, _WORKER["codec"], config["exec_horizon"])
    elif config["starts"] == "fresh":
        init_state = fresh_start(env, trial)
    else:
        init_state = env.init_states[trial]
    result = {"suite": suite, "task_id": task_id, "trial": trial, "instruction": env.instruction}
    if config["policy"] == "replay-encoded":
        result["dataset_episode"] = episode["episode"]
    if config.get("ensemble", "none") == "overlap":
        result.update(run_episode_ensemble(env, init_state, policy, config["exec_horizon"], _WORKER["codec"]))
    else:
        result.update(run_episode(env, init_state, policy, config["exec_horizon"]))
    # Record only, not settings: how fresh this episode's env was. env_resets_before
    # counts resets before the episode's start state was made (0 = a new env);
    # env_build_s is the construction time if the env was built for this episode.
    result.update(env_resets_before=resets_before, env_build_s=build_s,
                  worker_envs_built=_WORKER["envs_built"])  # fmt: skip
    if not result["success"]:
        # One frame per failed episode, to see how it failed without rerunning it.
        frame = env.observe()["images"]["image"]
        name = f"{suite}_task{task_id}_trial{trial}_steps{result['steps']}.jpg"
        (Path(config["failure_dir"]) / name).write_bytes(encode_jpeg(frame))
    return result


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def _rates(rows: list[dict]) -> dict:
    wins = sum(e["success"] for e in rows)
    low, high = wilson_interval(wins, len(rows))
    return {
        "episodes": len(rows),
        "successes": wins,
        "success_rate": wins / len(rows),
        "ci95": [round(low, 3), round(high, 3)],
        "mean_steps": float(np.mean([e["steps"] for e in rows])),
        "model_calls": sum(e["model_calls"] for e in rows),
        "unparsed_calls": sum(e["unparsed_calls"] for e in rows),
        "short_calls": sum(e["short_calls"] for e in rows),
        "truncated_calls": sum(e["truncated_calls"] for e in rows),
        "excluded_samples": sum(e.get("excluded_samples", 0) for e in rows),
        "mean_latency_s": float(np.mean([e["latency"] for e in rows if e["model_calls"]] or [0.0])),
        "prompt_tokens": sum(e["prompt_tokens"] for e in rows),
        "sampled_tokens": sum(e["sampled_tokens"] for e in rows),
    }


def select_episodes(logged: list[dict], keys: list[tuple[str, int, int]]) -> list[dict]:
    """The logged episodes for exactly these (suite, task_id, trial) keys.

    A log can hold more than one request asked for (an earlier, larger run), so
    the summary must not just take everything in it. A key logged twice means
    the log is corrupt, and picking either row would be a guess.
    """
    by_key: dict[tuple[str, int, int], dict] = {}
    for episode in logged:
        key = (episode["suite"], episode["task_id"], episode["trial"])
        if key in by_key:
            raise SystemExit(f"episode {key} is in the log twice; the log is corrupt")
        by_key[key] = episode
    missing = [key for key in keys if key not in by_key]
    if missing:
        raise SystemExit(f"{len(missing)} requested episodes are not in the log, e.g. {missing[0]}")
    return [by_key[key] for key in sorted(set(keys))]


def summarise(episodes: list[dict], labels: dict) -> dict:
    """Rates per task, per suite and overall, each carrying labels (start source, decoding)."""
    tasks = {}
    for suite, task_id in sorted({(e["suite"], e["task_id"]) for e in episodes}):
        rows = [e for e in episodes if (e["suite"], e["task_id"]) == (suite, task_id)]
        tasks[f"{suite}/{task_id}"] = {"instruction": rows[0]["instruction"], **labels, **_rates(rows)}
    suites = {
        suite: {**labels, **_rates([e for e in episodes if e["suite"] == suite])}
        for suite in sorted({e["suite"] for e in episodes})
    }
    return {"tasks": tasks, "suites": suites, "overall": {**labels, **_rates(episodes)}}


# The files an evaluation runs, hashed once when this module is imported (that is,
# when the process starts; spawned workers import their own copy at start too).
# Recorded with every result so the code is identifiable even from a dirty tree.
# Not a setting: it is not in the compared config, so resuming still works.
SOURCE_FILES = ("libero_eval.py", "libero_env.py", "libero_common.py", "libero_data.py",
                "libero_action_stats.json")  # fmt: skip
SOURCE_SHA256 = {name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                 for name in SOURCE_FILES}  # fmt: skip
SOURCE_DIGEST = hashlib.sha256(json.dumps(SOURCE_SHA256, sort_keys=True).encode()).hexdigest()[:16]


def environment() -> dict:
    """Simulator versions and the code's git commit, recorded with every result."""
    import subprocess
    from importlib.metadata import version

    import mujoco

    def git(*command: str) -> str:
        return subprocess.run(["git", *command], capture_output=True, text=True, check=True,
                              cwd=Path(__file__).parent).stdout.strip()  # fmt: skip

    return {
        "mujoco": mujoco.__version__,
        "robosuite": version("robosuite"),
        "hf_libero": version("hf-libero"),
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "git_status": git("status", "--porcelain").splitlines()[:50],  # why it is dirty
        "source_sha256": SOURCE_SHA256,
        "source_digest": SOURCE_DIGEST,
    }


# ------------------------------------------------------------- call audit log
#
# Every model call of the tinker policy is kept in <out>.calls.jsonl.gz: all
# sampled replies (text and tokens), how each was used, and the chunk executed,
# so the actions can be recomputed offline (python -m inkling_libero.audit_calls).
# Only the main process writes it, one complete gzip member per finished
# episode, just before that episode's row goes into <out>.episodes.jsonl; both
# carry the same audit_id. Calls of an episode that never got its row (the run
# was killed between the two writes) keep an audit_id no row has, and are
# ignored. It is not a setting, so it is not in the compared config.


def calls_log_path(out: Path) -> Path:
    return out.with_suffix(".calls.jsonl.gz")


def read_call_log(path: Path) -> tuple[list[dict], int]:
    """The records of every complete gzip member, and the byte length they cover.

    A member cut off by a crash (and anything after it) is not returned; the
    length lets a resumed run truncate it away before appending.
    """
    records: list[dict] = []
    if not path.exists():
        return records, 0
    data = memoryview(path.read_bytes())
    good = 0
    while good < len(data):
        decompressor, text, fed = zlib.decompressobj(wbits=31), [], good
        try:
            while not decompressor.eof and fed < len(data):
                text.append(decompressor.decompress(data[fed : fed + (1 << 20)]))
                fed = min(fed + (1 << 20), len(data))
        except zlib.error:
            break
        if not decompressor.eof:
            break
        try:
            member = [json.loads(line) for line in b"".join(text).decode().splitlines()]
        except ValueError:
            break
        records += member
        good = fed - len(decompressor.unused_data)
    return records, good


def open_call_log(path: Path):
    """Open for appending, after cutting off a member left incomplete by a crash."""
    _, good = read_call_log(path)
    if path.exists() and path.stat().st_size > good:
        print(f"{path}: dropping {path.stat().st_size - good} bytes of an incomplete record")
        with open(path, "r+b") as f:
            f.truncate(good)
    return open(path, "ab")


def write_episode_calls(log, episode: dict, calls: list[dict], settings: dict) -> str:
    """Append one episode's calls as one gzip member, synced to disk; returns its audit_id."""
    audit_id = uuid.uuid4().hex
    key = {k: episode[k] for k in ("suite", "task_id", "trial")}
    lines = [json.dumps({"audit_id": audit_id, **key, **settings, **call}, separators=(",", ":"))
             for call in calls]  # fmt: skip
    log.write(gzip.compress(("\n".join(lines) + "\n").encode(), mtime=0))
    log.flush()
    os.fsync(log.fileno())
    return audit_id


def audit_settings(config: dict) -> dict:
    """The settings every call record carries. A decoder option is included only
    when it is on, so a default run's records are as before (absent means off)."""
    settings = {
        "samples": config["samples"], "temperature": config["temperature"],
        "action_format": config["action_format"], "exec_horizon": config["exec_horizon"],
        "max_tokens": config["max_tokens"],
    }  # fmt: skip
    settings.update({k: config.get(k, off) for k, off in DECODER_DEFAULTS.items() if config.get(k, off) != off})
    return settings


def decoder_settings(config: dict) -> dict:
    """The decoder options of a config, a log header from before they existed reading as off."""
    return {k: config.get(k, off) for k, off in DECODER_DEFAULTS.items()}


BINDINGS_FILE = "sampler_bindings.json"
# Appended to by every evaluation of a model (and harness checks given --record):
# one compact line per result, next to the (untracked) results.
MANIFEST_PATH = Path(__file__).resolve().parent.parent / "results" / "manifest.jsonl"


def check_checkpoint_matches_run(model_path: str, run_dir: Path, action_format: str) -> dict:
    """Refuse a checkpoint unless run_dir trained it, with this action format and stats file.

    The cookbook rewrites config.json every time a run is launched, so config.json
    alone could relabel an older checkpoint. The first evaluation of a sampler
    therefore binds it, in run_dir/sampler_bindings.json, to the format and stats
    hash config.json gives at that moment; later evaluations must agree with that
    binding. Returns the binding.
    """
    try:
        records = [json.loads(line) for line in (run_dir / "checkpoints.jsonl").read_text().splitlines()]
        builder = json.loads((run_dir / "config.json").read_text())["dataset_builder"]
    except (OSError, KeyError) as error:
        raise SystemExit(f"{run_dir} is not a libero_train run directory: {error}")
    # Rolling saves are state-only rows without a sampler path.
    samplers = {r["sampler_path"]: r for r in records if "sampler_path" in r}
    if model_path not in samplers:
        if model_path in {r.get("state_path") for r in records}:
            raise SystemExit(
                f"{model_path} is a training-state checkpoint, pass its sampler path "
                f"(the sampler_path in {run_dir / 'checkpoints.jsonl'})"
            )
        raise SystemExit(f"{model_path} is not a sampler checkpoint in {run_dir / 'checkpoints.jsonl'}")

    labels = {"action_format": builder["action_format"], "stats_sha256": builder["stats_sha256"]}
    bindings_path = run_dir / BINDINGS_FILE
    bindings = json.loads(bindings_path.read_text()) if bindings_path.exists() else {}
    binding = bindings.get(model_path)
    if binding is None:
        row = samplers[model_path]
        binding = {
            **labels,
            # "final" rows carry batch 0 and epoch = the configured number of epochs,
            # whatever step training stopped at; elapsed_tokens says how far it got.
            **{key: row.get(key) for key in ("name", "batch", "epoch", "elapsed_tokens")},
            "bound_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        bindings[model_path] = binding
        temporary = bindings_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(bindings, indent=1) + "\n")
        temporary.replace(bindings_path)
    elif {k: binding[k] for k in labels} != labels:
        raise SystemExit(
            f"{run_dir / 'config.json'} now says {labels}, but {model_path} was bound to "
            f"{ {k: binding[k] for k in labels} } when first evaluated at {binding['bound_at']}: "
            "the run directory was relaunched or edited with different settings"
        )
    if binding["action_format"] != action_format:
        raise SystemExit(
            f"{model_path} was trained with --action-format {binding['action_format']}, "
            f"not {action_format}"
        )
    if binding["stats_sha256"] != stats_sha256():
        raise SystemExit(f"{model_path} was trained with a different {STATS_PATH.name}")
    return binding


def check_checkpoint_is_free(model_path: str) -> None:
    """Refuse to sample from a checkpoint whose base model is a paid ID."""
    import tinker

    rest = tinker.RestClient()
    require_free(rest.get_weights_info_by_tinker_path(model_path).result().base_model)


def append_manifest(record: dict, path: Path | None = None) -> None:
    path = path or MANIFEST_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as manifest:
        manifest.write(json.dumps(record, separators=(",", ":")) + "\n")


def manifest_record(args, config: dict, binding: dict | None, summary: dict, wall_clock_s: float,
                    pool_binding: dict | None = None) -> dict:  # fmt: skip
    """One compact line: what was evaluated, how, and what it scored."""
    counts = ("successes", "episodes", "unparsed_calls", "short_calls", "truncated_calls",
              "excluded_samples", "model_calls")  # fmt: skip
    pick = lambda row: {k: row[k] for k in counts} | {"mean_latency_s": round(row["mean_latency_s"], 3)}  # noqa: E731
    environment = config["environment"]
    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "policy": args.policy,
        "checkpoint": (args.model_path or "base model") if args.policy == "tinker" else None,
        "checkpoint_name": binding and binding["name"],
        "checkpoint_batch": binding and binding["batch"],
        "checkpoint_epoch": binding and binding["epoch"],
        "checkpoint_elapsed_tokens": binding and binding["elapsed_tokens"],
        "run_dir": config["run_dir"],
        "suites": args.suites,
        "tasks": args.tasks,
        "trials": args.trials,
        "trial_start": config["trial_start"],  # trials run: trial_start .. trial_start + trials - 1
        "env_per_episode": config["env_per_episode"],
        "starts": config["starts"],
        "action_format": config["action_format"],
        "stats_sha256": config["stats_sha256"],
        "exec_horizon": config["exec_horizon"],
        "temperature": config["temperature"],
        "samples": config["samples"],
        # Decoder options (off: ensemble "none", no pool checkpoint).
        **decoder_settings(config),
        "pool_checkpoint_name": pool_binding and pool_binding["name"],
        "pool_checkpoint_batch": pool_binding and pool_binding["batch"],
        "per_suite": {suite: pick(row) for suite, row in summary["suites"].items()},
        "overall": pick(summary["overall"]),
        # Only this invocation's time: a resumed evaluation's earlier sessions are not included.
        "wall_clock_s_this_invocation": wall_clock_s,
        "simulator": config["simulator"],
        "git_commit": environment["git_commit"],
        "git_dirty": environment["git_dirty"],
        "git_status": environment["git_status"],
        "source_sha256": environment["source_sha256"],
        "episode_git_commits": environment["episode_git_commits"],
        "episode_source_digests": environment["episode_source_digests"],
        "episode_env_resets_before": environment["episode_env_resets_before"],
        "results_file": str(args.out.resolve()),
    }


def official_start_count(suite: str, task_id: int) -> int:
    """How many benchmark init states a task has (50 for every task of the four suites).

    LIBERO prints a "using task orders" line whenever a suite is built; it is kept
    out of the log, where those lines count the envs the workers built.
    """
    import contextlib
    import io

    from inkling_libero.libero_env import get_suite

    with contextlib.redirect_stdout(io.StringIO()):
        return len(get_suite(suite).get_task_init_states(task_id))


def horizon_arg(text: str) -> int:
    value = int(text)
    if not 1 <= value <= CHUNK:
        raise argparse.ArgumentTypeError(f"must be from 1 to {CHUNK}, got {value}")
    return value


def check_decoder_options(args) -> int:
    """Refuse decoder options that do not fit together; returns the steps executed per call.

    That number is --exec-horizon, or --requery-every (the name that reads
    better with --ensemble overlap, where a call no longer executes its own
    chunk alone); given both, they must agree. Default CHUNK, as before.
    """
    if args.requery_every is not None and args.ensemble != "overlap":
        raise SystemExit("--requery-every needs --ensemble overlap (without it, use --exec-horizon)")
    if None not in (args.requery_every, args.exec_horizon) and args.requery_every != args.exec_horizon:
        raise SystemExit(f"--requery-every {args.requery_every} and --exec-horizon {args.exec_horizon} disagree")
    on = [name for name, value in (("--ensemble overlap", args.ensemble != "none"),
                                   ("--pool-model-path", bool(args.pool_model_path))) if value]  # fmt: skip
    if on and args.policy != "tinker":
        raise SystemExit(f"{', '.join(on)} only apply to --policy tinker")
    if on and args.samples < 2:
        raise SystemExit(f"{', '.join(on)} need --samples 2 or more")
    if args.pool_model_path:
        if not args.model_path:
            raise SystemExit("--pool-model-path needs --model-path (pooling with the base model is not supported)")
        if args.pool_model_path == args.model_path:
            raise SystemExit("--pool-model-path is the same checkpoint as --model-path")
        if args.samples % 2:
            raise SystemExit(f"--pool-model-path splits --samples evenly; {args.samples} is odd")
    return args.requery_every or args.exec_horizon or CHUNK


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--policy", choices=["tinker", "hold", "replay-encoded"], required=True)
    parser.add_argument("--model-path", help="tinker:// sampler checkpoint; omit for the base model")
    parser.add_argument("--run-dir", type=Path,
                        help="the libero_train run directory that saved --model-path")  # fmt: skip
    parser.add_argument("--suites", nargs="+", default=list(SUITES), choices=SUITES)
    parser.add_argument("--tasks", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--trials", type=int, default=50, help="trials per task")
    parser.add_argument("--trial-start", type=int, default=0,
                        help="first trial index: runs trials K .. K + --trials - 1")  # fmt: skip
    parser.add_argument("--env-per-episode", action="store_true",
                        help="build a new simulator for every episode (no reuse within a worker)")  # fmt: skip
    parser.add_argument("--starts", choices=STARTS, default="official",
                        help="official: the benchmark's init states; fresh: seeded states it never uses")  # fmt: skip
    parser.add_argument("--action-format", choices=FORMATS, default="spaced")
    parser.add_argument("--exec-horizon", type=horizon_arg, default=None,
                        help=f"actions executed from each predicted chunk before asking again (default {CHUNK})")  # fmt: skip
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--samples", type=int, default=1,
                        help="chunks sampled per call and aggregated (see aggregate_chunks); needs --temperature > 0")  # fmt: skip
    parser.add_argument("--ensemble", choices=ENSEMBLES, default="none",
                        help="overlap: aggregate each step over every call whose chunk covers it (run_episode_ensemble)")  # fmt: skip
    parser.add_argument("--requery-every", type=horizon_arg, default=None,
                        help="with --ensemble overlap: steps between calls (the same number as --exec-horizon)")  # fmt: skip
    parser.add_argument("--pool-model-path",
                        help="a second sampler checkpoint of --run-dir; --samples is split evenly between the two")  # fmt: skip
    parser.add_argument("--effort", type=float, default=EFFORT)
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--workers", type=int, default=4, help="one simulator per worker")
    parser.add_argument("--dataset-dir", type=Path, default=libero_data.DATASET_DIR,
                        help="for --policy replay-encoded")  # fmt: skip
    parser.add_argument("--truncate-steps", type=int, default=0,
                        help="replay-encoded only: drop this many steps from the end of each demo")  # fmt: skip
    parser.add_argument("--record", action="store_true",
                        help="also append a hold or replay run to results/manifest.jsonl")  # fmt: skip
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if not STATS_PATH.exists():
        raise SystemExit(f"{STATS_PATH} is missing; evaluation needs the training action stats")
    if args.trial_start < 0:
        raise SystemExit(f"--trial-start must be 0 or more, got {args.trial_start}")
    if args.samples < 1:
        raise SystemExit(f"--samples must be at least 1, got {args.samples}")
    if args.samples > 1 and args.temperature == 0:
        raise SystemExit("--samples > 1 needs --temperature > 0: greedy samples are all the same")
    if args.truncate_steps and args.policy != "replay-encoded":
        raise SystemExit("--truncate-steps only applies to --policy replay-encoded")
    if args.starts == "fresh" and args.policy == "replay-encoded":
        raise SystemExit("--policy replay-encoded starts from its demos' own states, not --starts fresh")
    exec_horizon = check_decoder_options(args)
    if args.model_path:
        if args.run_dir is None:
            raise SystemExit("--model-path needs --run-dir, to check the checkpoint's action format")
        binding = check_checkpoint_matches_run(args.model_path, args.run_dir, args.action_format)
    else:
        binding = None
    # The pooled checkpoint passes the same checks: a sampler of the same run, same format and stats.
    pool_binding = (check_checkpoint_matches_run(args.pool_model_path, args.run_dir, args.action_format)
                    if args.pool_model_path else None)  # fmt: skip
    env_info = environment()
    config = {
        "policy": args.policy,
        "starts": "demo" if args.policy == "replay-encoded" else args.starts,
        "model_path": args.model_path,
        "action_format": args.action_format,
        "stats_file": STATS_PATH.name,
        "stats_sha256": stats_sha256(),
        "exec_horizon": exec_horizon,
        "temperature": args.temperature,
        "samples": args.samples,
        "ensemble": args.ensemble,
        "pool_model_path": args.pool_model_path,
        "trial_start": args.trial_start,
        "env_per_episode": args.env_per_episode,
        "effort": args.effort,
        "max_tokens": args.max_tokens,
        "run_dir": str(args.run_dir) if args.run_dir else None,
        "dataset_dir": str(args.dataset_dir) if args.policy == "replay-encoded" else None,
        "truncate_steps": args.truncate_steps,
        "failure_dir": str(args.out.parent / f"{args.out.stem}_failures"),
        # The physics versions are settings: results from two of them must not mix.
        "simulator": {k: env_info[k] for k in ("mujoco", "robosuite", "hf_libero")},
        "replay": {},
    }
    if args.policy == "tinker" and args.model_path:
        check_checkpoint_is_free(args.model_path)
    if args.policy == "tinker" and args.pool_model_path:
        check_checkpoint_is_free(args.pool_model_path)

    jobs: list[tuple[str, int, int]] = []
    if args.policy == "replay-encoded":
        episodes = libero_data.load_episodes(args.dataset_dir, args.suites)
    trial_range = range(args.trial_start, args.trial_start + args.trials)
    for suite in args.suites:
        for task_id in args.tasks:
            trials = list(trial_range)
            if args.policy == "replay-encoded":
                rows = [
                    {"episode": e["episode"], "path": e["path"]}
                    for e in episodes if (e["suite"], e["task_id"]) == (suite, task_id)
                ]  # fmt: skip
                config["replay"][f"{suite}/{task_id}"] = rows
                trials = [trial for trial in trials if trial < len(rows)]
            elif config["starts"] == "official" and trials:
                available = official_start_count(suite, task_id)
                if trials[-1] >= available:
                    raise SystemExit(
                        f"{suite} task {task_id} has {available} official start states (trials 0-{available - 1}); "
                        f"trials {trials[0]}-{trials[-1]} were asked for"
                    )
            jobs += [(suite, task_id, trial) for trial in trials]

    # Finished episodes are appended to a log as they complete, so a run that is
    # interrupted (or throttled for hours and restarted) picks up where it stopped.
    public_config = {k: v for k, v in config.items() if k != "replay"}
    Path(config["failure_dir"]).mkdir(parents=True, exist_ok=True)
    log_path = args.out.with_suffix(".episodes.jsonl")
    episodes_done: list[dict] = []
    if log_path.exists():
        header, *rows = [json.loads(line) for line in log_path.read_text().splitlines()]
        if header["config"] != public_config:
            raise SystemExit(f"{log_path} is from a run with different settings; use another --out")
        episodes_done = rows
    else:
        log_path.write_text(json.dumps({"config": public_config}) + "\n")
    if not jobs:
        raise SystemExit("no episodes selected")
    requested = list(jobs)
    select_episodes(episodes_done, [])  # stops on a corrupt log before any work
    finished = {(e["suite"], e["task_id"], e["trial"]) for e in episodes_done}
    jobs = [job for job in jobs if job not in finished]
    if len(jobs) < len(requested):
        print(f"resuming: {len(requested) - len(jobs)} of the {len(requested)} requested episodes "
              f"are already done, {len(jobs)} to go")  # fmt: skip

    started = time.time()
    if jobs:
        # Not multiprocessing.Pool: when a worker is killed (say by the OOM killer)
        # Pool loses its episode and waits forever. The executor raises instead.
        pool = ProcessPoolExecutor(
            min(args.workers, len(jobs)), mp_context=mp.get_context("spawn"),
            initializer=_init_worker, initargs=(config,),
        )  # fmt: skip
        calls_log = open_call_log(calls_log_path(args.out)) if args.policy == "tinker" else None
        with pool, open(log_path, "a") as log, calls_log or open(os.devnull, "wb"):
            futures = [pool.submit(_run_job, job) for job in jobs]
            try:
                for future in as_completed(futures):
                    episode = future.result()
                    calls = episode.pop(AUDIT_KEY, None)
                    if calls_log is not None and calls is not None:
                        # The calls first, then the row: a row always has its calls.
                        episode["audit_id"] = write_episode_calls(calls_log, episode, calls, audit_settings(config))
                    episode["git_commit"] = env_info["git_commit"]
                    episode["source_digest"] = SOURCE_DIGEST
                    episodes_done.append(episode)
                    log.write(json.dumps(episode) + "\n")
                    log.flush()
            except BrokenProcessPool:
                for future in futures:
                    future.cancel()
                raise SystemExit(
                    f"a simulator worker died; {len(episodes_done)} finished episodes are in {log_path}, "
                    "rerun the same command to finish the rest"
                )
    episodes = select_episodes(episodes_done, requested)
    labels = {k: config[k] for k in ("starts", "samples", "temperature", "trial_start", "env_per_episode",
                                     "exec_horizon", *DECODER_DEFAULTS)}  # fmt: skip
    summary = summarise(episodes, labels)
    commits = sorted({e.get("git_commit", "not recorded") for e in episodes})
    digests = sorted({e.get("source_digest", "not recorded") for e in episodes})
    resets = {}  # how many episodes ran with each env_resets_before value
    for e in episodes:
        value = str(e.get("env_resets_before", "not recorded"))
        resets[value] = resets.get(value, 0) + 1

    # The git state is not a setting (a commit between resumes is allowed),
    # but every commit that produced one of these episodes is listed.
    output_config = {**public_config, "environment": {**env_info, "episode_git_commits": commits,
                                                     "episode_source_digests": digests,
                                                     "episode_env_resets_before": dict(sorted(resets.items()))}}
    wall_clock_s = round(time.time() - started, 1)
    args.out.write_text(
        json.dumps(
            {
                "config": output_config,
                "base_model": MODEL_NAME,
                "checkpoint_binding": binding,
                "pool_checkpoint_binding": pool_binding,
                "wall_clock_s": wall_clock_s,
                "summary": summary,
                "episodes": episodes,
            },
            indent=1,
        )
    )
    if args.policy == "tinker" or args.record:
        append_manifest(manifest_record(args, output_config, binding, summary, wall_clock_s, pool_binding))
    for key, row in {**summary["tasks"], **summary["suites"], "overall": summary["overall"]}.items():
        print(
            f"{key}: {row['successes']}/{row['episodes']} = {row['success_rate']:.1%} "
            f"(95% CI {row['ci95'][0]:.1%}-{row['ci95'][1]:.1%}), mean steps {row['mean_steps']:.0f}, "
            f"unparsed calls {row['unparsed_calls']}/{row['model_calls']}, short calls {row['short_calls']}, "
            f"truncated calls {row['truncated_calls']}, excluded samples {row['excluded_samples']}, "
            f"starts {row['starts']}, samples {row['samples']} at temperature {row['temperature']}"
            + "".join(f", {k} {row[k]}" for k, off in DECODER_DEFAULTS.items() if row[k] != off)
        )
    print(f"wrote {args.out}" + (f" and a line in {MANIFEST_PATH.name}" if args.policy == "tinker" or args.record else ""))


if __name__ == "__main__":
    main()

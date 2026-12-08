"""Offline check of an evaluation's call audit log: recompute every executed chunk.

    python -m inkling_libero.audit_calls results/run.json [--no-tokens]

Reads <out>.episodes.jsonl and <out>.calls.jsonl.gz (see libero_eval, "call
audit log"). For every logged model call it decodes the saved sample texts with
the evaluator's own ActionCodec.decode and aggregate_chunks, and requires the
result to equal the logged chunk exactly (float32 actions and 0-999 bins),
along with the per-sample status. Unless --no-tokens, it also re-derives each
text from the saved tokens with the evaluator's renderer. It then reconciles
each episode row with its calls: call count, steps executed, unparsed, short
and truncated calls, excluded samples, sampled tokens, first reply. Exit status
1 on any mismatch. No API calls.

Decoder options are checked too: with --pool-model-path each sample's
checkpoint label; with --ensemble overlap the episode's timeline is rebuilt
from the calls (which calls cover which step) and every executed action, its
contributing (decision, sample) pairs and held steps recomputed, with the
gripper in force carried from step to step.

It also reads the call logs of the original evaluations; logs
made with options this version does not implement (--anti-stall,
--ensemble-decay; none of the reported runs used them) are refused.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from inkling_libero import libero_eval
from inkling_libero.libero_common import CHUNK, MODEL_NAME, RENDERER_NAME, ActionCodec
from inkling_libero.libero_env import NOOP_ACTION

# Options of the original evaluator that this version does not implement, with their "off" value.
UNSUPPORTED = {"anti_stall": False, "ensemble_decay": 0.0}


def recompute(record: dict, codec: ActionCodec) -> tuple[np.ndarray, list[str]]:
    """The chunk TinkerPolicy.act returns for these sample texts, and each sample's status."""
    chunks = [codec.decode(text) for text in record["texts"]]
    actions = libero_eval.decide(chunks, codec, record["previous_gripper"], record["samples"])
    return actions, [libero_eval.sample_status(chunk, record["samples"]) for chunk in chunks]


def _text_from_tokens():
    from tinker_cookbook.renderers import get_renderer, get_text_content
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    renderer = get_renderer(RENDERER_NAME, get_tokenizer(MODEL_NAME))

    def text(tokens: list[int]) -> str:  # as TinkerPolicy.act does it
        try:
            return get_text_content(renderer.parse_response(tokens)[0])
        except ValueError:
            return ""

    return text


def check_call(record: dict, codec: ActionCodec, text_of=None) -> list[str]:
    """Mismatches between a logged call and its recomputation (empty if exact)."""
    problems = []
    if len(record["texts"]) != record["samples"] or len(record["tokens"]) != record["samples"]:
        problems.append(f"{len(record['texts'])} texts for {record['samples']} samples")
    if text_of is not None:
        bad = [i for i, (t, tok) in enumerate(zip(record["texts"], record["tokens"])) if text_of(tok) != t]
        if bad:
            problems.append(f"texts {bad} differ from their tokens")
    actions, status = recompute(record, codec)
    if "anti_stall_check" in record:
        problems.append("the call carries an anti-stall record (an option this version does not implement)")
    if record.get("pool_model_path"):
        half = record["samples"] // 2
        if record.get("sample_model") != [0] * half + [1] * half:
            problems.append("sample checkpoint labels are not half and half, first checkpoint first")
    elif "sample_model" in record:
        problems.append("sample checkpoint labels on a run without --pool-model-path")
    logged = np.asarray(record["actions"], dtype=np.float32).reshape(-1, actions.shape[1])
    if logged.shape != actions.shape or not np.array_equal(logged, actions):
        problems.append(f"actions differ: logged {logged.shape}, recomputed {actions.shape}")
    bins = codec.to_bins(actions).tolist() if len(actions) else []
    if bins != record["bins"]:
        problems.append("bins differ")
    if status != record["sample_status"]:
        problems.append(f"sample status differs: {record['sample_status']} vs {status}")
    truncated = [len(t) >= record["max_tokens"] for t in record["tokens"]]
    if truncated != record["sample_truncated"]:
        problems.append("truncation flags differ")
    if record["held"] != (len(actions) == 0):
        problems.append("held flag differs")
    return problems


def check_timeline(calls: list[dict], codec: ActionCodec) -> list[str]:
    """--ensemble overlap: recompute every executed step from the calls covering it."""
    problems = []
    live, previous = [], float(NOOP_ACTION[-1])
    for c in calls:
        if c["previous_gripper"] != previous:
            problems.append(f"decision {c['decision']}: previous_gripper {c['previous_gripper']}, in force {previous}")
        chunks = [codec.decode(text) for text in c["texts"]]
        live.append((c["decision"], c["env_step"], [(i, ch) for i, ch in enumerate(chunks) if len(ch) == CHUNK]))
        records = c.get("steps", [])
        if c is not calls[-1] and c["executed"] != c["exec_horizon"]:  # a call every --requery-every steps
            problems.append(f"decision {c['decision']} ran {c['executed']} steps before the next call, not {c['exec_horizon']}")
        if [r["step"] for r in records] != list(range(c["env_step"], c["env_step"] + c["executed"])):
            problems.append(f"decision {c['decision']}: step records do not cover its {c['executed']} executed steps")
        for logged in records:
            action, expected = libero_eval.ensemble_action(live, logged["step"], previous, codec)
            if logged != expected:
                bad = sorted(k for k in set(logged) | set(expected) if logged.get(k) != expected.get(k))
                problems.append(f"decision {c['decision']} step {logged['step']}: {', '.join(bad)} differ")
            if np.asarray(logged["action"], dtype=np.float32).tolist() != logged["action"]:
                problems.append(f"decision {c['decision']} step {logged['step']}: action is not float32")
            previous = float(np.float32(action[-1]))
    return problems


def check_episode(episode: dict, calls: list[dict], header: dict) -> list[str]:
    """Reconcile an episode row with its calls."""
    problems = []
    calls = sorted(calls, key=lambda c: c["decision"])
    settings = libero_eval.audit_settings(header)
    # Absent decoder keys mean off, in the header and in a call record alike.
    expected = {**libero_eval.DECODER_DEFAULTS, **settings}
    if any({k: c.get(k, libero_eval.DECODER_DEFAULTS.get(k)) for k in expected} != expected for c in calls):
        problems.append("call settings differ from the run's header")
    ensemble = header.get("ensemble", "none") == "overlap"
    if ensemble and calls:
        codec = ActionCodec(header["action_format"])
        problems += check_timeline(calls, codec)
    if [c["decision"] for c in calls] != list(range(len(calls))):
        problems.append("decision indices are not 0..n-1")
    step = 0
    for c in calls:
        if c["env_step"] != step:
            problems.append(f"decision {c['decision']} at env step {c['env_step']}, expected {step}")
        step += c["executed"]
        n = len(c["actions"])
        if c["executed"] > (episode_horizon := c["exec_horizon"]) or (n and c["executed"] > n):
            problems.append(f"decision {c['decision']} executed {c['executed']} of {n} (horizon {episode_horizon})")
    lengths = [len(c["actions"]) for c in calls]
    counts = {
        "model_calls": len(calls),
        "steps": step,
        "unparsed_calls": sum(n == 0 for n in lengths),
        "short_calls": sum(0 < n < CHUNK for n in lengths),
        "truncated_calls": sum(any(c["sample_truncated"]) for c in calls),
        "excluded_samples": sum(s.startswith("excluded") for c in calls for s in c["sample_status"]),
        "sampled_tokens": sum(len(t) for c in calls for t in c["tokens"]),
        "first_response": calls[0]["texts"][0] if calls else None,
    }
    if ensemble:
        counts["held_steps"] = sum(r["held"] for c in calls for r in c.get("steps", []))
    for key, value in counts.items():
        if episode.get(key) != value:
            problems.append(f"{key}: row {episode.get(key)!r}, calls {value!r}")
    return problems


def audit(out: Path, tokens: bool = True) -> dict:
    log_path = out.with_suffix(".episodes.jsonl")
    header, *rows = [json.loads(line) for line in log_path.read_text().splitlines()]
    header = {"samples": 1, **libero_eval.DECODER_DEFAULTS, **header["config"]}
    unsupported = {k: header[k] for k, off in UNSUPPORTED.items() if header.get(k, off) != off}
    if unsupported:
        raise SystemExit(f"{log_path} was made with {unsupported}, which this version does not implement")
    records, good = libero_eval.read_call_log(libero_eval.calls_log_path(out))
    size = libero_eval.calls_log_path(out).stat().st_size if libero_eval.calls_log_path(out).exists() else 0
    by_id: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_id[record["audit_id"]].append(record)
    codec = ActionCodec(header["action_format"])
    text_of = _text_from_tokens() if tokens else None

    problems: list[str] = []
    row_ids = [e["audit_id"] for e in rows if "audit_id" in e]
    if len(set(row_ids)) != len(row_ids):
        problems.append("an audit_id appears on two episode rows")
    exact = checked = 0
    for episode in rows:
        name = f"{episode['suite']}/{episode['task_id']}/trial{episode['trial']}"
        calls = by_id.get(episode.get("audit_id"), [])
        if "audit_id" in episode and not calls:
            problems.append(f"{name}: no calls logged for audit_id {episode['audit_id']}")
            continue
        if any((c["suite"], c["task_id"], c["trial"]) != (episode["suite"], episode["task_id"], episode["trial"])
               for c in calls):  # fmt: skip
            problems.append(f"{name}: calls carry another episode's key")
        for call in calls:
            checked += 1
            found = check_call(call, codec, text_of)
            exact += not found
            problems += [f"{name} decision {call['decision']}: {p}" for p in found]
        if calls:
            problems += [f"{name}: {p}" for p in check_episode(episode, calls, header)]
    logged = [e for e in rows if "audit_id" in e]
    orphans = set(by_id) - set(row_ids)
    report = {
        "episodes": len(rows),
        "episodes_logged": len(logged),
        "episodes_not_logged": len(rows) - len(logged),  # finished before the log existed, or not tinker
        "calls": checked,
        "calls_exact": exact,
        "samples": sum(len(c["texts"]) for i in row_ids for c in by_id.get(i, [])),
        "excluded_samples": sum(s.startswith("excluded") for i in row_ids for c in by_id.get(i, [])
                                for s in c["sample_status"]),  # fmt: skip
        "episode_rows_model_calls": sum(e["model_calls"] for e in logged),
        "episode_rows_excluded_samples": sum(e.get("excluded_samples", 0) for e in logged),
        "orphan_calls": sum(len(by_id[i]) for i in orphans),  # an interrupted episode's, ignored
        "log_bytes": size,
        "log_bytes_unreadable_tail": size - good,
        "problems": problems,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out", type=Path, help="the evaluation's --out")
    parser.add_argument("--no-tokens", action="store_true", help="skip re-deriving texts from tokens")
    args = parser.parse_args()
    report = audit(args.out, tokens=not args.no_tokens)
    problems = report.pop("problems")
    print(json.dumps(report, indent=1))
    for problem in problems[:50]:
        print("MISMATCH", problem)
    ok = not problems and report["calls_exact"] == report["calls"]
    print(f"{report['calls_exact']}/{report['calls']} calls reconstructed exactly; "
          f"{len(problems)} problems" + ("" if ok else " -- FAILED"))  # fmt: skip
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

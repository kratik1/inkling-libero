"""Paired comparison of two checkpoints (or two decoders) on the same fresh starts.

    python scripts/paired_compare.py results/confirm_3039_fresh_t5-14.json results/confirm_6078_fresh_t5-14.json
    python scripts/paired_compare.py A.episodes.jsonl B.episodes.jsonl --trials 5-14
    python scripts/paired_compare.py --allow-decoder-difference --trials 25-34 \
        results/study_B0_fresh_t25-34.json results/study_C1_fresh_t25-34.json

The first file is the incumbent, the second the challenger. Each may be an
evaluation's result (.json) or its episode log (.episodes.jsonl). Offline, standard
library only. Before any count is printed it checks that both runs cover exactly
the same (suite, task, trial) keys (by default 4 suites x tasks 0-9 x trials
5-14 = 400), each once; that every episode ran in a new env (env_resets_before
0, --env-per-episode set); that the settings agree (everything but the
checkpoint); and that every episode of both runs has the same evaluator source
digest. Any failed check exits with status 1 and no decision.

--allow-decoder-difference compares two decoders instead of two checkpoints:
the decoder settings (DECODER) may then
differ (the sampling temperature included), and the checkpoint may be the
same, while everything else must still agree, the starts must be identical and
fresh, every episode in a new env, and the source digest one and the same. The two runs must still differ in
something (a checkpoint or a decoder setting). Decoder settings missing from an
older file read as off (DEFAULTS), as the evaluator reads them.

Rule: the challenger replaces the incumbent only if it wins the paired
comparison with one-sided exact McNemar p < 0.05, i.e. among the discordant
pairs (one succeeded, the other failed) the challenger-only wins c satisfy
P(X >= c) < 0.05 for X ~ Binomial(b + c, 1/2).
"""

from __future__ import annotations

import argparse
import json
import sys
from math import comb
from pathlib import Path

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
# Settings that must agree; model_path (the checkpoint) is what differs.
COMPARED = ("policy", "starts", "action_format", "stats_file", "stats_sha256", "exec_horizon", "temperature",
            "samples", "effort", "max_tokens", "run_dir", "dataset_dir", "truncate_steps", "simulator",
            "trial_start", "env_per_episode", "ensemble", "ensemble_decay", "pool_model_path",
            "anti_stall")  # fmt: skip
# The decoder: what may differ with --allow-decoder-difference (the checkpoints included).
DECODER = ("model_path", "pool_model_path", "samples", "exec_horizon", "ensemble", "ensemble_decay", "anti_stall",
           "temperature")  # fmt: skip
# Settings added after the first evaluations, read as off when a file has none (libero_eval.DECODER_DEFAULTS).
DEFAULTS = {"ensemble": "none", "ensemble_decay": 0.0, "pool_model_path": None, "anti_stall": False}
ALPHA = 0.05


def load(path: Path) -> tuple[dict, list[dict]]:
    """(config, episode rows) of a result file or an episode log."""
    if path.name.endswith(".episodes.jsonl"):
        header, *rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        return header["config"], rows
    result = json.loads(path.read_text())
    return result["config"], result["episodes"]


def exact_mcnemar(b: int, c: int) -> tuple[float, float]:
    """(one-sided p that the second is better, two-sided p) for b first-only and c second-only wins."""
    n = b + c
    if n == 0:
        return 1.0, 1.0
    upper = sum(comb(n, k) for k in range(c, n + 1)) / 2**n  # P(X >= c)
    lower = sum(comb(n, k) for k in range(0, c + 1)) / 2**n  # P(X <= c)
    return upper, min(1.0, 2 * min(upper, lower))


def parse_trials(text: str) -> list[int]:
    first, _, last = text.partition("-")
    return list(range(int(first), int(last or first) + 1))


def setting(config: dict, key: str):
    return config.get(key, DEFAULTS.get(key))


def check(configs: list[dict], runs: list[list[dict]], expected: set, decoders_may_differ: bool = False) -> list[str]:
    problems = []
    for name, config, rows in zip(("incumbent", "challenger"), configs, runs):
        keys = [(r["suite"], r["task_id"], r["trial"]) for r in rows]
        if len(keys) != len(set(keys)):
            problems.append(f"{name}: some (suite, task, trial) appears twice")
        if set(keys) != expected:
            problems.append(f"{name}: {len(set(keys) - expected)} keys not asked for, "
                            f"{len(expected - set(keys))} missing (of {len(expected)})")  # fmt: skip
        resets = {r.get("env_resets_before", "not recorded") for r in rows}
        if resets != {0}:
            problems.append(f"{name}: env_resets_before values {sorted(map(str, resets))}, not all 0")
        if config.get("env_per_episode") is not True:
            problems.append(f"{name}: not run with --env-per-episode")
        if config.get("starts") != "fresh":
            problems.append(f"{name}: starts {config.get('starts')!r}, not fresh")
        digests = {r.get("source_digest", "not recorded") for r in rows}
        if len(digests) != 1 or "not recorded" in digests:
            problems.append(f"{name}: evaluator source digests {sorted(digests)}")
    for key in COMPARED:
        if decoders_may_differ and key in DECODER:
            continue
        if setting(configs[0], key) != setting(configs[1], key):
            problems.append(f"setting {key} differs: {setting(configs[0], key)!r} vs {setting(configs[1], key)!r}")
    if decoders_may_differ:
        if all(setting(configs[0], key) == setting(configs[1], key) for key in DECODER):
            problems.append("the two runs have the same checkpoint and decoder: nothing is compared")
    elif configs[0].get("model_path") == configs[1].get("model_path"):
        problems.append(f"both runs are the same checkpoint {configs[0].get('model_path')}")
    digests = [{r.get("source_digest") for r in rows} for rows in runs]
    if digests[0] != digests[1]:
        problems.append(f"source digests differ between the runs: {sorted(digests[0])} vs {sorted(digests[1])}")
    return problems


def compare(incumbent: Path, challenger: Path, trials: list[int], suites=SUITES, tasks=range(10),
            decoders_may_differ: bool = False) -> dict:  # fmt: skip
    configs, runs = zip(*(load(path) for path in (incumbent, challenger)))
    expected = {(s, t, k) for s in suites for t in tasks for k in trials}
    problems = check(list(configs), list(runs), expected, decoders_may_differ)
    if problems:
        return {"problems": problems}
    a = {(r["suite"], r["task_id"], r["trial"]): bool(r["success"]) for r in runs[0]}
    z = {(r["suite"], r["task_id"], r["trial"]): bool(r["success"]) for r in runs[1]}
    table = {"both": 0, "incumbent_only": 0, "challenger_only": 0, "neither": 0}
    per_suite = {s: {"incumbent": 0, "challenger": 0, "incumbent_only": 0, "challenger_only": 0} for s in suites}
    for key in sorted(expected):
        i, c = a[key], z[key]
        table["both" if i and c else "incumbent_only" if i else "challenger_only" if c else "neither"] += 1
        row = per_suite[key[0]]
        row["incumbent"] += i
        row["challenger"] += c
        row["incumbent_only"] += i and not c
        row["challenger_only"] += c and not i
    b, c = table["incumbent_only"], table["challenger_only"]
    one_sided, two_sided = exact_mcnemar(b, c)
    return {
        "problems": [],
        "episodes": len(expected),
        "incumbent": {**{k: setting(configs[0], k) for k in DECODER}, "successes": sum(a.values())},
        "challenger": {**{k: setting(configs[1], k) for k in DECODER}, "successes": sum(z.values())},
        "table": table,
        "per_suite": per_suite,
        "mcnemar_one_sided_p": one_sided,
        "mcnemar_two_sided_p": two_sided,
        "source_digest": sorted({r["source_digest"] for r in runs[0]})[0],
        "decision": "challenger replaces incumbent" if one_sided < ALPHA else "incumbent stays",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("incumbent", type=Path)
    parser.add_argument("challenger", type=Path)
    parser.add_argument("--trials", type=parse_trials, default=parse_trials("5-14"), help="e.g. 5-14")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    parser.add_argument("--allow-decoder-difference", action="store_true",
                        help="compare two decoders (the checkpoint may be the same); starts and code must still match")  # fmt: skip
    args = parser.parse_args()
    report = compare(args.incumbent, args.challenger, args.trials, decoders_may_differ=args.allow_decoder_difference)
    if args.json:
        print(json.dumps(report, indent=1))
    if report["problems"]:
        print("NOT COMPARABLE, no decision:", *report["problems"], sep="\n  ", file=sys.stderr)
        sys.exit(1)
    if args.json:
        return
    t = report["table"]
    print(f"{report['episodes']} paired fresh starts, evaluator source {report['source_digest']}")
    for role in ("incumbent", "challenger"):
        run = report[role]
        decoder = "".join(f", {k} {run[k]}" for k in DECODER[1:] if run[k] != DEFAULTS.get(k, run[k]) or k in ("samples", "exec_horizon", "temperature"))
        print(f"{role:<10} {run['model_path']}{decoder}: {run['successes']}")
    print("                       challenger success  challenger failure")
    print(f"incumbent success      {t['both']:>18}  {t['incumbent_only']:>18}")
    print(f"incumbent failure      {t['challenger_only']:>18}  {t['neither']:>18}")
    print("per suite (incumbent, challenger, incumbent-only, challenger-only):")
    for suite, row in report["per_suite"].items():
        print(f"  {suite:<15} {row['incumbent']:>3} {row['challenger']:>3} "
              f"{row['incumbent_only']:>3} {row['challenger_only']:>3}")  # fmt: skip
    print(f"exact McNemar: one-sided p (challenger better) = {report['mcnemar_one_sided_p']:.4g}, "
          f"two-sided p = {report['mcnemar_two_sided_p']:.4g}")  # fmt: skip
    print(f"decision (one-sided p < {ALPHA}): {report['decision']}")


if __name__ == "__main__":
    main()

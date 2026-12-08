"""The decoder study's two decision rules, applied offline to finished evaluations.

    python scripts/decoder_study_select.py screen results/study_B0_fresh_t20-24.json results/study_C1_fresh_t20-24.json ...
    python scripts/decoder_study_select.py confirm results/study_B0_fresh_t25-34.json results/study_C1_fresh_t25-34.json

screen: the first file is the baseline B0, the others the candidates, each a
finished evaluation of the screening panel S1 (trials 20-24). Every candidate
must be comparable with B0 (scripts/paired_compare.py --allow-decoder-difference:
same 200 fresh starts, one new env per episode, one source digest). The
candidate with the most successes advances; a tie goes to the one with fewer
sampled tokens, then to the earlier name (C1 before C2 before C3 before C4;
C4 is the reported decoder at temperature 1.2, so it may differ from B0 in
temperature, a decoder setting). It advances
only if its total is at least B0's; otherwise the study stops there.

confirm: B0 and the advanced candidate on the confirmation panel S2 (trials
25-34). Paired exact McNemar, one-sided. Official run of the candidate if
p < 0.05 ("significant"), or else if its S2 total is at least B0's
("not worse, not significant"); otherwise no official run.

Prints a report and, last, one line starting "DECISION:". Exit status 1 if a
check fails (no decision), 0 otherwise. Standard library only.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location("paired_compare", Path(__file__).with_name("paired_compare.py"))
pc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(pc)

SCREEN_TRIALS = list(range(20, 25))
CONFIRM_TRIALS = list(range(25, 35))


def name_of(path: Path) -> str:
    """results/study_C1_fresh_t20-24.json -> C1"""
    return path.name.split("_")[1]


def sampled_tokens(path: Path) -> int:
    return sum(e["sampled_tokens"] for e in pc.load(path)[1])


def screen(baseline: Path, candidates: list[Path], trials=SCREEN_TRIALS) -> dict:
    rows, problems = [], []
    for path in candidates:
        report = pc.compare(baseline, path, trials, decoders_may_differ=True)
        if report["problems"]:
            problems += [f"{name_of(path)}: {p}" for p in report["problems"]]
            continue
        rows.append({"name": name_of(path), "successes": report["challenger"]["successes"],
                     "baseline_successes": report["incumbent"]["successes"],
                     "candidate_only": report["table"]["challenger_only"],
                     "baseline_only": report["table"]["incumbent_only"],
                     "sampled_tokens": sampled_tokens(path)})  # fmt: skip
    if problems or not rows:
        return {"problems": problems or ["no candidates"]}
    base = rows[0]["baseline_successes"]
    ranked = sorted(rows, key=lambda r: (-r["successes"], r["sampled_tokens"], r["name"]))
    top = ranked[0]
    advance = top["successes"] >= base
    return {
        "problems": [],
        "baseline_successes": base,
        "baseline_sampled_tokens": sampled_tokens(baseline),
        "ranked": ranked,
        "top": top["name"],
        "advance": advance,
        "decision": f"advance {top['name']} to confirmation" if advance
        else f"stop: the top candidate {top['name']} ({top['successes']}) is below B0 ({base}) on S1",
    }


def confirm(baseline: Path, candidate: Path, trials=CONFIRM_TRIALS) -> dict:
    report = pc.compare(baseline, candidate, trials, decoders_may_differ=True)
    if report["problems"]:
        return report
    b, c = report["incumbent"]["successes"], report["challenger"]["successes"]
    if report["mcnemar_one_sided_p"] < pc.ALPHA:
        decision = f"official run of {name_of(candidate)}: significant (one-sided p {report['mcnemar_one_sided_p']:.4g})"
    elif c >= b:
        decision = f"official run of {name_of(candidate)}: not worse on S2 ({c} vs {b}), not significant"
    else:
        decision = f"no official run: {name_of(candidate)} below B0 on S2 ({c} vs {b})"
    return {**report, "official_run": c >= b or report["mcnemar_one_sided_p"] < pc.ALPHA, "decision": decision}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("stage", choices=["screen", "confirm"])
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidates", type=Path, nargs="+")
    args = parser.parse_args()
    if args.stage == "screen":
        report = screen(args.baseline, args.candidates)
    else:
        if len(args.candidates) != 1:
            raise SystemExit("confirm takes the baseline and exactly one candidate")
        report = confirm(args.baseline, args.candidates[0])
    if report["problems"]:
        print("NOT COMPARABLE, no decision:", *report["problems"], sep="\n  ", file=sys.stderr)
        sys.exit(1)
    print(json.dumps({k: v for k, v in report.items() if k != "problems"}, indent=1))
    print(f"DECISION: {report['decision']}")


if __name__ == "__main__":
    main()

"""Soundness and abstention cost of Abstract TeSSLa on the 10 Dwyer specs.

Punches a gap into one input signal, enumerates every 2^length filling of it, and checks
that wherever the abstract monitor still commits to a verdict, every filling agrees --
answering where the fillings disagree would be unsound. Also reports how much of the
gap-free verdict the abstract monitor gives up.

    python experiments/abstract_soundness.py [--spec NAME ...] [--all-signals]
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "experiments"))

from run_tests import SPECS, TESSLA_JAR, generate_trace  # noqa: E402
from abstract_perfect_abstraction import run_concrete_variants, abstract_input_text  # noqa: E402

GENERATED = ROOT / "specs" / "abstract"
WORK = ROOT / "experiments" / "runs" / "abstract_soundness"
RESULTS = ROOT / "experiments" / "results"

EVENT_RE = re.compile(r"^(\d+): (\w+) = (.+)$")
SOME_RE = re.compile(r"^Some\((.*)\)$")


def read_trace(path: Path) -> list[tuple[int, str, str]]:
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        match = EVENT_RE.match(line.strip())
        if match:
            events.append((int(match.group(1)), match.group(2), match.group(3)))
    return events


def parse_streams(output: str):
    streams = collections.defaultdict(list)
    for line in output.splitlines():
        match = EVENT_RE.match(line.strip())
        if match:
            streams[match.group(2)].append((int(match.group(1)), match.group(3)))
    return streams


def interpret(spec: Path, trace: Path):
    """Run a spec on a trace, keeping the raw verdict next to the trace that produced it."""
    result = subprocess.run(
        ["java", "-jar", str(TESSLA_JAR), "interpreter", str(spec), str(trace)],
        capture_output=True,
        text=True,
    )
    verdict = trace.with_name(trace.name.replace(".input", "") + ".verdict.txt")
    if result.returncode != 0:
        verdict.write_text(f"# FAILED\n{result.stderr}", encoding="utf-8")
        return None, result.stderr.strip()[:300]
    verdict.write_text(result.stdout, encoding="utf-8")
    return parse_streams(result.stdout), None


def signal_at(events: list[tuple[int, str]], time: int, default="true"):
    """Read a str-valued stream as a signal: last value at or before `time`."""
    current = default
    for stamp, value in events:
        if stamp <= time:
            current = value
        else:
            break
    return current


def verdict_at(events: list[tuple[int, bool]], time: int, default=True) -> bool:
    """Read a bool-valued verdict stream as a signal: last value at or before `time`."""
    current = default
    for stamp, value in events:
        if stamp <= time:
            current = value
        else:
            break
    return current


def analyse(spec: dict, signal: str, work: Path, duration: int, gap_length: int) -> dict:
    name = spec["name"]
    concrete_input, error = generate_trace(
        spec, failing=False, label=name, output_dir=work, duration=duration
    )
    if error:
        return {"spec": name, "signal": signal, "status": "TRACE-FAIL", "detail": error}

    events = read_trace(concrete_input)
    horizon = max(t for t, _, _ in events)
    # Absolute length, not a fraction of the trace: what a gap costs depends on its size
    # relative to the property's time bound.
    start = int(horizon * 0.70)
    length = min(gap_length, horizon - start)

    # --- the abstract monitor's own answer ------------------------------------
    abstract_input = concrete_input.with_name(f"{name}_{signal}_gap.input")
    abstract_input.write_text(
        abstract_input_text(events, spec["signals"], signal, start, length), encoding="utf-8"
    )
    abstract, error = interpret(GENERATED / f"{name}A.tessla", abstract_input)
    if error:
        return {"spec": name, "signal": signal, "status": "ABSTRACT-FAIL", "detail": error}

    # --- the concrete monitor over every filling, in one JVM run ---------------
    fillings = run_concrete_variants(name, events, signal, start, length, work, f"{signal}_t{start}")

    decidable = len({f[-1][1] if f else True for f in fillings}) == 1

    # --- pointwise soundness on `verdict` -------------------------------------
    # Wherever the abstract monitor gives a definite answer, every filling must agree.
    verdict_defined = abstract.get("verdict_defined", [])
    verdict_after = [(t, v) for t, v in abstract.get("verdict", []) if t >= start]

    commitments = 0
    violations = []
    for time, value in verdict_after:
        match = SOME_RE.match(value)
        if not match or signal_at(verdict_defined, time) != "true":
            continue  # Top or gap: the monitor abstained here
        commitments += 1
        claimed = match.group(1) == "true"
        disagreeing = [i for i, f in enumerate(fillings) if verdict_at(f, time) != claimed]
        if disagreeing:
            violations.append({"time": time, "claimed": claimed, "fillings": disagreeing[:10]})

    if violations:
        soundness = "UNSOUND"
    elif commitments:
        soundness = "SOUND"
    else:
        soundness = "ABSTAINED"

    # --- cost, measured against the gap-free baseline -------------------------
    baseline_streams, error = interpret(ROOT / "specs" / f"{name}.tessla", concrete_input)
    baseline = (
        len([t for t, _ in baseline_streams.get("verdict", []) if t >= start])
        if baseline_streams
        else 0
    )
    abstention = 1 - commitments / baseline if baseline else None

    unknown_after = sum(
        1 for t, v in verdict_after if v == "None" or signal_at(verdict_defined, t) != "true"
    )

    return {
        "spec": name,
        "signal": signal,
        "status": "OK",
        "gap_window": [start, start + length],
        "n_fillings": len(fillings),
        "gap_decidable": decidable,
        "soundness": soundness,
        "verdict_events_from_gap_onward": len(verdict_after),
        "verdict_events_unknown": unknown_after,
        "concrete_baseline_verdict_events": baseline,
        "abstention_rate": abstention,
        "commitments_checked": commitments,
        "violations": violations[:10],
        "violation_count": len(violations),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", action="append", help="only these specs")
    parser.add_argument(
        "--all-signals", action="store_true", help="gap every input signal, not just one"
    )
    parser.add_argument(
        "--duration", type=int, default=1000, help="trace length passed to timescales"
    )
    parser.add_argument(
        "--gap-length",
        type=int,
        default=10,
        help="gap duration in time units (2^length fillings; keep small)",
    )
    args = parser.parse_args()

    selected = [s for s in SPECS if not args.spec or s["name"] in args.spec]
    tag = f"d{args.duration}_g{args.gap_length}"
    work = WORK / tag
    report = RESULTS / f"abstract_soundness_{tag}.json"
    work.mkdir(parents=True, exist_ok=True)

    results = []
    for spec in selected:
        signals = spec["signals"]
        if not args.all_signals:
            signals = [next((s for s in signals if s != "p"), signals[0])]
        for signal in signals:
            outcome = analyse(spec, signal, work, args.duration, args.gap_length)
            results.append(outcome)
            if outcome["status"] != "OK":
                print(f"{outcome['status']:<14} {spec['name']:<28} {outcome.get('detail','')[:90]}", flush=True)
                continue
            rate = outcome["abstention_rate"]
            share = f"{100 * rate:5.1f}%" if rate is not None else "    n/a"
            print(
                f"{outcome['soundness']:<10} {spec['name']:<28} gap on {signal:<2} "
                f"fillings_agree={str(outcome['gap_decidable']):<5} "
                f"answered={outcome['commitments_checked']:>3}"
                f"/{outcome['concrete_baseline_verdict_events']:<4} "
                f"violations={outcome['violation_count']:<3} "
                f"abstained={share}",
                flush=True,
            )

    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nreport: {report}")

    unsound = [r for r in results if r.get("soundness") == "UNSOUND"]
    print(f"unsound cases: {len(unsound)}")
    return 1 if unsound else 0


if __name__ == "__main__":
    sys.exit(main())

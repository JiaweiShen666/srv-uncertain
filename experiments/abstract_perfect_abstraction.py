"""Perfect ignorance `i` over an exhaustively enumerated interval gap.

For each spec and gapped signal, enumerate every 2^length filling of the gap, run the
concrete spec on each (packed into one JVM run via combine + reset gating), and compare
the join (`i`, the ideal monitor) against what the abstract monitor actually achieves.

    python experiments/abstract_perfect_abstraction.py [--gap-length 10] [--spec NAME]
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "experiments"))

from run_tests import SPECS, TESSLA_JAR, generate_trace, parse_verdict_events  # noqa: E402
import generate_traces  # noqa: E402
import decision_metrics  # noqa: E402

ABSTRACT_DIR = ROOT / "specs" / "abstract"
WORK = ROOT / "experiments" / "runs" / "abstract_perfect_abstraction"
RESULTS = ROOT / "experiments" / "results"

EVENT_RE = re.compile(r"^(\d+): (\w+) = (.+)$")

# Gap positions are spread across the middle-to-late trace. Repeating the measurement at
# several positions on the SAME trace isolates the effect of where the gap falls, which a
# single position cannot distinguish from the trace's own idiosyncrasies.
FIRST_POSITION = 0.30
LAST_POSITION = 0.90


def canonical_args(spec_name: str) -> list[str]:
    """timescales args matching the bounds compiled into specs/<name>.tessla (from generate_traces).

    `run_tests.py` deliberately tightens recurrence_between_q_and_r to --ubound 3, which
    would suppress `i` here; use the spec's own bounds instead.
    """
    config = generate_traces.SPEC_CONFIG[spec_name]
    args: list[str] = []
    for bound in config["bounds"]:
        args += [f"--{bound.replace('_', '-')}", str(generate_traces.DEFAULTS[bound][0])]
    return args


def read_trace(path: Path) -> list[tuple[int, str, str]]:
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        match = EVENT_RE.match(line.strip())
        if match:
            events.append((int(match.group(1)), match.group(2), match.group(3)))
    return events


def value_at(events, signal: str, time: int, default: str = "false") -> str:
    current = default
    for stamp, name, value in events:
        if name == signal and stamp <= time:
            current = value
    return current


def build_variant(events, signal, start, length, bits):
    """Base trace with the signal's history over [start, start+length) replaced by `bits`.

    Change events only: a repeated value is a semantic change for `once0` / `filter(q, q)`.
    """
    end = start + length
    kept = [e for e in events if not (e[1] == signal and start <= e[0] < end)]

    injected = []
    previous = value_at(events, signal, start - 1)
    for offset, bit in enumerate(bits):
        value = "true" if bit else "false"
        if value != previous:
            injected.append((start + offset, signal, value))
            previous = value

    # Restate the value at `end` (the gap close) in every filling, so both sides of the
    # measurement are certain from the same instant. Skipped if an event is already there.
    if not any(t == end and s == signal for t, s, _ in kept):
        injected.append((end, signal, value_at(events, signal, end)))

    return kept + injected


SPEC_DIR = ROOT / "specs"
ABSTRACT_TAG = ""      # set from --spec-dir; keeps candidates off the shipped files


GAP = 30  # inter-segment gap for the combine/split packing, inlined from delay_event_prob_sweep


def combine(segments, gap=GAP):
    """Pack segments onto one timeline with a reset pulse at each boundary.

    Inlined from experiments/delay_event_prob_sweep.py so this script does not depend
    on that sweep. `segments` is a list of (label, event_list); returns (text, manifest).
    """
    lines = []
    manifest = []
    prev_end = 0
    first = True
    for label, events in segments:
        duration = max(t for t, _, _ in events) if events else 0
        reset_t = 0 if first else prev_end + 1
        offset = 0 if first else prev_end + gap
        first = False
        lines.append((reset_t, "reset", "true"))
        lines.append((reset_t + 1, "reset", "false"))
        for t, sig, val in events:
            lines.append((t + offset, sig, val))
        manifest.append({"label": label, "start": offset, "end": offset + duration})
        prev_end = offset + duration
    lines.sort(key=lambda x: x[0])
    text = "\n".join(f"{t}: {sig} = {val}" for t, sig, val in lines) + "\n"
    return text, manifest


def run_concrete_variants(spec_name, events, signal, start, length, work: Path, tag: str):
    """One JVM run for all 2^length fillings, via combine + reset gating."""
    segments = []
    for bits in itertools.product([0, 1], repeat=length):
        segments.append(("".join(map(str, bits)), build_variant(events, signal, start, length, bits)))

    text, manifest = combine(segments)
    combined = work / f"_{spec_name}_{tag}_exhaustive.input"
    combined.write_text(text, encoding="utf-8")

    reset_spec = SPEC_DIR / "reset_poc" / f"{spec_name}.tessla"
    # Not a returncode check alone: runtime errors (duplicate/decreasing timestamps) go to
    # stderr but the interpreter still exits 0, so a truncated output would pass as complete.
    result = subprocess.run(
        ["java", "-jar", str(TESSLA_JAR), "interpreter", str(reset_spec), str(combined)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0 or "Runtime error" in result.stderr:
        raise RuntimeError((result.stderr or "").strip()[:300])
    output = result.stdout
    (work / f"{spec_name}_{tag}_combined.verdict.txt").write_text(output, encoding="utf-8")
    combined.unlink()

    # Read only the segment-local verdict stream; `ok_so_far` in those specs is a global fold.
    all_events = parse_verdict_events(output)

    per_segment = []
    index, total = 0, len(all_events)
    for seg in manifest:
        while index < total and all_events[index][0] < seg["start"]:
            index += 1
        cursor = index
        local = []
        while cursor < total and all_events[cursor][0] <= seg["end"]:
            local.append((all_events[cursor][0] - seg["start"], all_events[cursor][1]))
            cursor += 1
        per_segment.append(local)
    return per_segment


def abstract_input_text(events, signals, signal: str, start: int, length: int) -> str:
    """The gapped trace as the abstract monitor sees it.

    No data events in [start, start+length), `<signal>_defined` false there and true from `end`,
    and the value restated at `end`. Getting any of these wrong reads as *unsoundness* rather
    than imprecision.
    """
    end = start + length
    kept = [e for e in events if not (e[1] == signal and start <= e[0] < end)]

    rows = list(kept)
    rows += [(0, f"{s}_defined", "true") for s in signals]
    if not any(t == end and s == signal for t, s, _ in kept):
        rows.append((end, signal, value_at(events, signal, end)))
    rows += [(start, f"{signal}_defined", "false"), (end, f"{signal}_defined", "true")]

    return "\n".join(f"{t}: {s} = {v}" for t, s, v in sorted(rows, key=lambda e: e[0])) + "\n"


def run_baseline(spec_name: str, trace: Path, work: Path, tag: str):
    """Gap-free concrete run: the reference grid for the decision-point metrics."""
    result = subprocess.run(
        ["java", "-jar", str(TESSLA_JAR), "interpreter",
         str(SPEC_DIR / f"{spec_name}.tessla"), str(trace)],
        capture_output=True, text=True,
    )
    if result.returncode != 0 or "Runtime error" in result.stderr:
        raise RuntimeError((result.stderr or "").strip()[:300])
    (work / f"{spec_name}_{tag}_baseline.verdict.txt").write_text(result.stdout, encoding="utf-8")
    return parse_verdict_events(result.stdout)


def analyse(spec: dict, signal: str, start: int, length: int, horizon: int,
            events: list, work: Path, baseline: list, polarity: str) -> dict:
    name = spec["name"]
    tag = f"{polarity}_{signal}_t{start}"

    try:
        variants = run_concrete_variants(name, events, signal, start, length, work, tag)
    except RuntimeError as failure:
        return {"spec": name, "signal": signal, "gap_start": start,
                "status": "CONCRETE-FAIL", "detail": str(failure)[:300]}

    abstract_input = work / f"{name}_{tag}.input"
    abstract_input.write_text(
        abstract_input_text(events, spec["signals"], signal, start, length), encoding="utf-8"
    )

    # `ABSTRACT_TAG`, not the bare name: a candidate's abstract image lives in a separate
    # file so it cannot overwrite the shipped one.
    result = subprocess.run(
        ["java", "-jar", str(TESSLA_JAR), "interpreter",
         str(ABSTRACT_DIR / f"{name}A{ABSTRACT_TAG}.tessla"), str(abstract_input)],
        capture_output=True, text=True,
    )
    if result.returncode != 0 or "Runtime error" in result.stderr:
        return {"spec": name, "signal": signal, "gap_start": start,
                "status": "ABSTRACT-FAIL", "detail": (result.stderr or "").strip()[:300]}
    (work / f"{name}_{tag}.verdict.txt").write_text(result.stdout, encoding="utf-8")

    streams: dict[str, list[tuple[int, str]]] = {}
    for line in result.stdout.splitlines():
        match = EVENT_RE.match(line.strip())
        if match:
            streams.setdefault(match.group(2), []).append((int(match.group(1)), match.group(3)))

    outcome: dict = {
        "spec": name,
        "signal": signal,
        "polarity": polarity,
        "status": "OK",
        "gap_start": start,
        "gap": [start, start + length],
        "variants": len(variants),
        "horizon": horizon,
    }

    outcome.update(decision_metrics.measure(baseline, variants, streams, start, start + length, horizon))
    outcome["violations"] = decision_metrics.violation_recall(baseline, variants, streams, start, horizon)

    # Soundness is a theorem, so unsoundness here is a pipeline defect to diagnose: copy the
    # inputs and abstract output out of the temp dir (timescales has no seed; the trace is gone).
    if any(outcome[grid]["unsound"] for grid in ("decisions", "scrutiny", "duration")):
        keep = RESULTS / "unsound" / f"{name}_{tag}"
        keep.mkdir(parents=True, exist_ok=True)
        (keep / "gapped.input").write_text(abstract_input.read_text(encoding="utf-8"),
                                           encoding="utf-8")
        (keep / "abstract.verdict.txt").write_text(result.stdout, encoding="utf-8")
        (keep / "base.input").write_text(
            "\n".join(f"{t}: {s} = {v}" for t, s, v in events) + "\n", encoding="utf-8")
        (keep / "outcome.json").write_text(json.dumps(outcome, indent=2), encoding="utf-8")
        print(f"    ! unsound evidence kept in {keep}", flush=True)
    return outcome


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=int, default=500, help="trace length")
    parser.add_argument("--gap-length", type=int, default=10, help="2^length variants")
    parser.add_argument("--positions", type=int, default=5, help="gap positions per signal")
    parser.add_argument("--spec", action="append")
    parser.add_argument("--keep-abstract", action="store_true",
                        help="use the abstract specification already on disk instead of "
                             "regenerating it, so a hand-written one can be measured")
    parser.add_argument("--report-suffix", default="",
                        help="appended to the report filename; use it when measuring a "
                             "candidate rewrite so its rows cannot overwrite the main dataset")
    parser.add_argument("--spec-dir", default=None,
                        help="directory holding <name>.tessla and reset_poc/<name>.tessla; "
                             "lets a candidate rewrite be measured against the same traces")
    parser.add_argument("--polarity", nargs="+", default=["pos", "neg"],
                        choices=["pos", "neg"], help="base trace polarity")
    args = parser.parse_args()

    global SPEC_DIR, ABSTRACT_TAG
    if args.spec_dir:
        SPEC_DIR = Path(args.spec_dir)
        if SPEC_DIR.resolve() != (ROOT / "specs").resolve():
            ABSTRACT_TAG = "_" + SPEC_DIR.name
            if not args.report_suffix:
                raise SystemExit(
                    "--spec-dir outside specs/ needs --report-suffix as well, or the "
                    "candidate's rows would replace the shipped ones in the report")

    # `_atomic` keeps this apart from the Boolean-verdict datasets (the specs now emit violation
    # events rather than an `ok` signal).
    work = WORK / f"d{args.duration}_g{args.gap_length}_p{args.positions}_atomic"
    work.mkdir(parents=True, exist_ok=True)
    selected = [s for s in SPECS if not args.spec or s["name"] in args.spec]

    span = LAST_POSITION - FIRST_POSITION
    fractions = [
        FIRST_POSITION + span * i / max(args.positions - 1, 1) for i in range(args.positions)
    ]

    results = []
    for spec in selected:
        name = spec["name"]
        # A candidate rewrite gets its own filename, so it can never overwrite the shipped
        # abstract image.
        generated = ABSTRACT_DIR / f"{name}A{ABSTRACT_TAG}.tessla"
        if args.keep_abstract:
            # A hand-written abstract monitor is measured against the same SPEC_DIR concrete spec.
            if not generated.exists():
                raise SystemExit(f"--keep-abstract given but {generated} does not exist")
        else:
            subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "abstractify_core.py"),
                 str(SPEC_DIR / f"{name}.tessla"), "-o", str(generated), "--with-ignorance"],
                capture_output=True, text=True,
            )
        aligned = dict(spec, timescales_args=canonical_args(name))

        # Both polarities: only a negative trace can answer "did the abstraction still catch
        # the violation".
        for polarity in args.polarity:
            # One trace per (spec, polarity), so any spread is from gap position, not a new trace.
            label = f"{name}_{polarity}"
            base, error = generate_trace(
                aligned, failing=(polarity == "neg"), label=label,
                output_dir=work, duration=args.duration,
            )
            if error:
                print(f"TRACE-FAIL     {label}: {error[:90]}", flush=True)
                continue
            events = read_trace(base)
            # The trace runs past --duration (--failing-end appends events), so the horizon
            # is the last real event, not the requested duration.
            horizon = max(t for t, _, _ in events)
            try:
                baseline = run_baseline(name, base, work, polarity)
            except RuntimeError as failure:
                print(f"BASELINE-FAIL  {label}: {str(failure)[:90]}", flush=True)
                continue

            for signal in spec["signals"]:
                rows = []
                for fraction in fractions:
                    start = int(args.duration * fraction)
                    outcome = analyse(spec, signal, start, args.gap_length, horizon,
                                      events, work, baseline, polarity)
                    outcome["timescales_args"] = aligned["timescales_args"]
                    results.append(outcome)
                    if outcome["status"] != "OK":
                        print(f"{outcome['status']:<14} {label} gap on {signal} @{start}: "
                              f"{outcome.get('detail','')[:70]}", flush=True)
                        continue
                    rows.append(outcome)
                if not rows:
                    continue
                decisions = decision_metrics.aggregate([r["decisions"] for r in rows])
                duration = decision_metrics.aggregate([r["duration"] for r in rows])
                violations = {key: sum(r["violations"][key] for r in rows)
                              for key in ("violations", "detected", "abstained", "missed")}
                ratio = lambda v: "n/a" if v is None else f"{v:.3f}"
                print(
                    f"{name:<28} {polarity} gap on {signal:<2} x{len(rows)}  "
                    f"D={decisions['total']:<4} unavoid={decisions['unavoidable']:<3} "
                    f"resolution={ratio(decisions['resolution'])} "
                    f"(excess {decisions['excess']}: U{decisions['unknown']}/T{decisions['top']}) "
                    f"unsound={decisions['unsound']} "
                    f"viol={violations['detected']}/{violations['violations']}"
                    f"(abst {violations['abstained']}, missed {violations['missed']}) | "
                    f"blind={duration['blind_units']}u = {ratio(duration['blind_over_gap'])}x gap",
                    flush=True,
                )

    report = RESULTS / (
        f"abstract_perfect_abstraction_d{args.duration}_g{args.gap_length}"
        f"_p{args.positions}_atomic{args.report_suffix}.json"
    )
    # Merge rather than overwrite: a `--spec` run covers only part of the matrix, and
    # replacing the whole file with that subset would discard every other spec's results.
    key = lambda r: (r["spec"], r.get("polarity") or "", r.get("signal") or "", r.get("gap_start") or 0)
    if (args.spec or len(args.polarity) < 2) and report.exists():
        previous = json.loads(report.read_text(encoding="utf-8"))
        fresh = {key(r) for r in results}
        results = [r for r in previous if key(r) not in fresh] + results
        results.sort(key=key)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nreport: {report}")
    ok_rows = [r for r in results if r["status"] == "OK"]
    print(f"configurations: {len(ok_rows)} OK / {len(results)} total")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Combine multiple TeSSLa .input traces onto one timeline and split them back out.

The combine side concatenates traces separated by a gap, with a `reset` pulse injected at
the start of each segment; combined with a reset-aware spec (see specs/reset_poc/) this lets
one JVM invocation verify many traces instead of one-JVM-per-trace. The split side runs the
combined trace through TeSSLa once and recovers per-segment verdicts from the manifest,
classifying each with the same tolerance rules scripts/run_tests.py applies per-trace.
"""

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESSLA_JAR = ROOT / "tools" / "TeSSLa" / "tessla-assembly-2.1.0.jar"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_tests import check_positive, check_negative, parse_verdict_events  # noqa: E402

LINE_RE = re.compile(r"^\s*(\d+)\s*:\s*(\S+)\s*=\s*(\S+)\s*$")


# ------------------------------------------------------------------ combine side

def parse_input(path: Path):
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        m = LINE_RE.match(line)
        if not m:
            raise ValueError(f"{path}: unparseable line: {line!r}")
        t, sig, val = m.groups()
        events.append((int(t), sig, val))
    return events


def guess_label(path: Path):
    name = path.stem
    if "_pos_" in name or name.endswith("_pos"):
        return "positive"
    if "_neg_" in name or name.endswith("_neg"):
        return "negative"
    return "unknown"


def combine(trace_paths, gap):
    # `last(stream, trigger)` returns stream's value *strictly before* the current
    # tick, even when both fire at the same timestamp (see specs/reset_poc notes).
    # So `reset` must never share a timestamp with a segment's own real events, or
    # a segment could see the *previous* segment's reset instead of its own. Each
    # reset pulse fires right after the prior segment ends, leaving the rest of the
    # gap as silence before this segment's real content begins.
    lines = []  # (time, signal, value)
    manifest = []
    prev_end = 0
    first = True

    for path in trace_paths:
        events = parse_input(path)
        duration = max(t for t, _, _ in events)

        reset_t = 0 if first else prev_end + 1
        offset = 0 if first else prev_end + gap
        first = False

        lines.append((reset_t, "reset", "true"))
        lines.append((reset_t + 1, "reset", "false"))
        for t, sig, val in events:
            lines.append((t + offset, sig, val))

        manifest.append({
            "source": str(path),
            "label": guess_label(path),
            "offset": offset,
            "duration": duration,
            "start": offset,
            "end": offset + duration,
        })

        prev_end = offset + duration

    lines.sort(key=lambda x: x[0])
    text = "\n".join(f"{t}: {sig} = {val}" for t, sig, val in lines) + "\n"
    return text, manifest


# -------------------------------------------------------------------- split side

def fold_ok(verdict_events):
    """Derive the `ok` series from `verdict` within a single segment.

    `ok` is the property under the outer "it is always the case": true until the first
    instant `verdict` is false, and never recovering afterwards. The reset-aware specs in
    specs/reset_poc/ deliberately do not compute it -- `once` is unbounded, so a violation in
    one segment would be carried across the reset pulse into the next -- so it is folded here
    instead, from the same `verdict` values the standalone path produces.
    """
    seen_violation = False
    series = []
    for t, v in verdict_events:
        seen_violation = seen_violation or not v
        series.append((t, not seen_violation))
    return series


def run_tessla(spec_path, trace_path):
    result = subprocess.run(
        ["java", "-jar", str(TESSLA_JAR), "interpreter", str(spec_path), str(trace_path)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"TeSSLa failed: {result.stderr.strip()}")
    return result.stdout


def parse_ok_events(output, manifest):
    """Sample the combined run's held `verdict` stream at every instant.

    The horizon has to be the *combined* trace's last instant, not the last verdict change:
    the expansion stops at the horizon, and anything short of it would truncate the final
    segments away.
    """
    horizon = max(seg["end"] for seg in manifest) if manifest else None
    return parse_verdict_events(output, horizon=horizon)


def split_by_segment(ok_events, manifest):
    results = []
    for seg in manifest:
        segment = [(t, v) for t, v in ok_events if seg["start"] <= t <= seg["end"]]
        verdicts = [v for _, v in segment]
        if seg["label"] == "negative":
            ok, msg = check_negative(verdicts, seg["source"])
        else:
            ok, msg = check_positive(verdicts, seg["source"])
        ok_series = fold_ok(segment)
        results.append({
            "source": seg["source"],
            "label": seg["label"],
            "n_verdicts": len(verdicts),
            "status": "PASS" if ok else "FAIL",
            "message": msg,
            "ok": ok_series[-1][1] if ok_series else None,
            "first_violation": next((t for t, v in segment if not v), None),
        })
    return results


# -------------------------------------------------------------------------- CLI

def _combine_main(args):
    trace_paths = [Path(p) for p in args.traces]
    text, manifest = combine(trace_paths, args.gap)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")

    manifest_path = Path(args.manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Combined {len(trace_paths)} traces -> {out_path} (total span {manifest[-1]['end']})")
    print(f"Manifest -> {manifest_path}")
    return 0


def _split_main(args):
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))

    start = time.monotonic()
    output = run_tessla(Path(args.spec), Path(args.trace))
    elapsed = time.monotonic() - start

    ok_events = parse_ok_events(output, manifest)
    results = split_by_segment(ok_events, manifest)

    print(f"Single JVM run: {elapsed:.2f}s for {len(manifest)} segments\n")
    for r in results:
        marker = "+" if r["status"] == "PASS" else "x"
        print(f"  {marker} {r['status']:5s} {r['label']:9s} {r['n_verdicts']:4d} verdicts  {Path(r['source']).name}  -- {r['message']}")

    failed = sum(1 for r in results if r["status"] != "PASS")
    return 0 if failed == 0 else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    c = sub.add_parser("combine", help="Concatenate traces onto one timeline with reset pulses.")
    c.add_argument("traces", nargs="+", help="Input .input traces, one per segment, in order")
    c.add_argument("-o", "--output", required=True, help="Combined .input output path")
    c.add_argument("-m", "--manifest", required=True, help="manifest.json output path")
    c.add_argument("--gap", type=int, default=30,
                   help="Time gap between segments (default 30; must exceed the largest bounded window)")
    c.set_defaults(func=_combine_main)

    s = sub.add_parser("split", help="Run one combined trace and split verdicts back per segment.")
    s.add_argument("spec", help="Path to the reset-aware .tessla spec")
    s.add_argument("trace", help="Path to the combined .input trace")
    s.add_argument("-m", "--manifest", required=True, help="manifest.json from `combine`")
    s.set_defaults(func=_split_main)

    args = parser.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()

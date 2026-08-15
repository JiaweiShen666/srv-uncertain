"""
Generate test traces via Timescales and validate TeSSLa specs.
For each spec: generate positive trace (no --failing-end) and negative trace
(--failing-end), then run TeSSLa and check verdict correctness.
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPECS_DIR = ROOT / "specs"
TESSLA_JAR = ROOT / "tools" / "TeSSLa" / "tessla-assembly-2.1.0.jar"
OUT_DIR = ROOT / "traces" / "test_output"

# Trace length in Timescales time units, as requested from the generator. The horizon the
# verdict is judged over is NOT this -- see trace_horizon().
DURATION = 1000

SPECS = [
    {
        "name": "absence_after_q",
        "timescales_args": ["--ubound", "10"],
        "signals": ["q", "p"],
    },
    {
        "name": "absence_before_r",
        "timescales_args": ["--ubound", "10"],
        "signals": ["p", "r"],
    },
    {
        "name": "absence_between_q_and_r",
        "timescales_args": ["--lbound", "3", "--ubound", "10"],
        "signals": ["q", "p", "r"],
    },
    {
        "name": "always_after_q",
        "timescales_args": ["--ubound", "10"],
        "signals": ["q", "p"],
    },
    {
        "name": "always_before_r",
        "timescales_args": ["--ubound", "10"],
        "signals": ["p", "r"],
    },
    {
        "name": "always_between_q_and_r",
        "timescales_args": ["--lbound", "3", "--ubound", "10"],
        "signals": ["q", "p", "r"],
    },
    {
        "name": "recurrence_globally",
        "timescales_args": ["--ubound", "10"],
        "signals": ["p"],
    },
    {
        "name": "recurrence_between_q_and_r",
        # ubound was 3 here while the spec and generate_traces.DEFAULTS both use 10, so the
        # gap check never fired; aligned on 10.
        "timescales_args": ["--ubound", "10", "--min-recur", "2", "--max-recur", "5"],
        "signals": ["q", "p", "r"],
    },
    {
        "name": "response_globally",
        "timescales_args": ["--lbound", "3", "--ubound", "10"],
        "signals": ["s", "p"],
    },
    {
        "name": "response_between_q_and_r",
        "timescales_args": ["--lbound", "3", "--ubound", "10", "--min-recur", "2", "--max-recur", "5"],
        "signals": ["q", "p", "s", "r"],
    },
]


def run(cmd, **kwargs):
    return subprocess.run(cmd, capture_output=True, text=True, **kwargs)


def generate_trace(spec, failing, label, output_dir, duration=DURATION):
    gendir = output_dir / label
    gendir.mkdir(parents=True, exist_ok=True)

    args = [
        "timescales", spec["name"],
        *spec["timescales_args"],
        "--duration", str(duration),
        "--name", label,
        "--output-dir", str(gendir),
        "--format", "json",
    ]
    if failing:
        args.append("--failing-end")

    result = run(args)
    if result.returncode != 0:
        return None, f"Timescales failed: {result.stderr.strip()}"

    jsonl_path = gendir / f"{label}.jsonl"
    if not jsonl_path.exists():
        return None, f"JSONL not found: {jsonl_path}"

    # Convert to TeSSLa input
    input_path = gendir / f"{label}.input"
    conv_cmd = [
        sys.executable, str(ROOT / "scripts" / "converttrace.py"),
        str(jsonl_path), "-o", str(input_path),
        "-s", *spec["signals"],
    ]
    if spec.get("dense"):
        conv_cmd.append("--dense")
    conv = run(conv_cmd)
    if conv.returncode != 0:
        return None, f"Convert failed: {conv.stderr.strip()}"

    return input_path, None


def run_tessla(spec_name, trace_path, verdict_path=None):
    spec_path = SPECS_DIR / f"{spec_name}.tessla"
    result = run([
        "java", "-jar", str(TESSLA_JAR),
        "interpreter", str(spec_path), str(trace_path),
    ])
    if result.returncode != 0:
        return None, f"TeSSLa failed: {result.stderr.strip()}"
    output = result.stdout.strip()
    if verdict_path:
        verdict_path.parent.mkdir(parents=True, exist_ok=True)
        with open(verdict_path, "w", encoding="utf-8") as f:
            f.write(output + "\n")
    return output, None
 

VERDICT_RE = re.compile(r"^(\d+): verdict = (true|false)$")


def parse_verdict_events(output, horizon=None):
    """Sample the held `verdict` stream at every instant, as (time, bool) pairs.

    `verdict` is `pure`d, so it emits only on change; expanding it back to one entry per
    instant makes index == timestamp, which is what the tolerances assume. Pass `horizon`
    (the trace's last instant), or the expansion stops at the last change event.
    """
    events = []
    for line in output.splitlines():
        match = VERDICT_RE.match(line.strip())
        if match:
            events.append((int(match.group(1)), match.group(2) == "true"))
    if not events:
        return []

    end = events[-1][0] if horizon is None else horizon
    samples, current, i = [], True, 0
    for t in range(end + 1):
        while i < len(events) and events[i][0] == t:
            current = events[i][1]
            i += 1
        samples.append((t, current))
    return samples


def parse_verdicts(output, horizon=None):
    return [v for _, v in parse_verdict_events(output, horizon)]


def trace_horizon(trace_path):
    """Last timestamp in a TeSSLa `.input` file -- the horizon to expand a verdict over.

    Do not use the requested `--duration`: `--failing-end` appends the violating tail after
    it, so a negative trace always runs past it.
    """
    last = 0
    with open(trace_path, encoding="utf-8") as handle:
        for line in handle:
            head = line.split(":", 1)[0].strip()
            if head.isdigit():
                last = max(last, int(head))
    return last


def check_positive(verdicts, spec_name, warmup=0.1):
    """All verdicts after the first `warmup` fraction of the trace must be true.

    The tolerance forgives the bounded past operators, whose window reaches before the start
    of the trace at t < u. Perturbation experiments pass `warmup=0`.
    """
    if not verdicts:
        return False, "No verdicts produced"
    threshold = int(len(verdicts) * warmup)
    failures = [(i, v) for i, v in enumerate(verdicts) if not v and i >= threshold]
    if failures:
        return False, f"{len(failures)} false verdict(s) found (first at index {failures[0][0]})"
    early_false = [i for i, v in enumerate(verdicts) if not v and i < threshold]
    if early_false:
        return True, f"OK ({len(verdicts)} events, {len(early_false)} early false ignored)"
    return True, f"OK ({len(verdicts)} events, all true)"


def check_negative(verdicts, spec_name):
    """At least one false verdict must appear in the last 20% of the trace,
    and all verdicts before the first false must be true."""
    if not verdicts:
        return False, "No verdicts produced"
    false_indices = [i for i, v in enumerate(verdicts) if not v]
    if not false_indices:
        return False, "All verdicts true — expected at least one false"
    threshold = int(len(verdicts) * 0.8)
    first_false = false_indices[0]
    if first_false < threshold:
        return False, f"First false at index {first_false}, before threshold {threshold} (early violation)"
    # All verdicts before the first false must be true
    early = verdicts[:first_false]
    if any(not v for v in early):
        return False, f"False verdict found before first at index {first_false}"
    return True, f"OK (first false at index {first_false})"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    results = []
    for spec in SPECS:
        name = spec["name"]
        print(f"\n{'='*60}")
        print(f"Testing: {name}")
        print(f"{'='*60}")

        # Positive trace
        pos_dir = OUT_DIR / f"{name}_pos"
        trace_path, err = generate_trace(spec, failing=False, label=f"{name}_pos", output_dir=OUT_DIR)
        if err:
            print(f"  POS: ERROR — {err}")
            results.append((name, "positive", "ERROR", err))
        else:
            output, err = run_tessla(name, trace_path, verdict_path=pos_dir / "verdict.txt")
            if err:
                print(f"  POS: ERROR — {err}")
                results.append((name, "positive", "ERROR", err))
            else:
                verdicts = parse_verdicts(output, horizon=trace_horizon(trace_path))
                ok, msg = check_positive(verdicts, name)
                status = "PASS" if ok else "FAIL"
                print(f"  POS: {status} — {msg}")
                results.append((name, "positive", status, msg))

        # Negative trace
        neg_dir = OUT_DIR / f"{name}_neg"
        trace_path, err = generate_trace(spec, failing=True, label=f"{name}_neg", output_dir=OUT_DIR)
        if err:
            print(f"  NEG: ERROR — {err}")
            results.append((name, "negative", "ERROR", err))
        else:
            output, err = run_tessla(name, trace_path, verdict_path=neg_dir / "verdict.txt")
            if err:
                print(f"  NEG: ERROR — {err}")
                results.append((name, "negative", "ERROR", err))
            else:
                verdicts = parse_verdicts(output, horizon=trace_horizon(trace_path))
                ok, msg = check_negative(verdicts, name)
                status = "PASS" if ok else "FAIL"
                print(f"  NEG: {status} — {msg}")
                results.append((name, "negative", status, msg))

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    passed = sum(1 for _, _, s, _ in results if s == "PASS")
    failed = sum(1 for _, _, s, _ in results if s == "FAIL")
    errors = sum(1 for _, _, s, _ in results if s == "ERROR")
    total = len(results)
    print(f"Total: {total} | PASS: {passed} | FAIL: {failed} | ERROR: {errors}")

    for name, kind, status, msg in results:
        marker = "+" if status == "PASS" else "x"
        print(f"  {marker} {name:35s} {kind:10s} {status:5s}  {msg}")

    return 0 if failed == 0 and errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

"""Generate N traces for a spec, combine them onto one timeline, run the reset-aware
spec once, and split the verdicts back out per trace."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_tests import SPECS  # noqa: E402
from combine_traces import combine, run_tessla, parse_ok_events, split_by_segment  # noqa: E402

BOUND_FLAGS = [("--lbound", "lbound"), ("--ubound", "ubound"),
               ("--min-recur", "min_recur"), ("--max-recur", "max_recur")]


def run(cmd):
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"failed: {' '.join(map(str, cmd))}\n{result.stderr.strip()}")
    return result


def parse_bounds(args_list):
    it = iter(args_list)
    return {flag[2:].replace("-", "_"): next(it) for flag in it}


def main():
    by_name = {s["name"]: s for s in SPECS}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", choices=sorted(by_name))
    for flag, dest in BOUND_FLAGS:
        parser.add_argument(flag, dest=dest, type=int)
    parser.add_argument("--count", type=int, default=5, help="number of traces")
    parser.add_argument("--duration", type=int, default=1000)
    parser.add_argument("--failing-end", action="store_true")
    parser.add_argument("--gap", type=int, default=30)
    parser.add_argument("--output-dir", default=".")
    args = parser.parse_args()

    cfg = by_name[args.spec]
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    bounds = parse_bounds(cfg["timescales_args"])
    for _flag, dest in BOUND_FLAGS:
        value = getattr(args, dest)
        if value is not None:
            bounds[dest] = str(value)
    bound_args = []
    for key, value in bounds.items():
        bound_args += ["--" + key.replace("_", "-"), str(value)]

    polarity = "neg" if args.failing_end else "pos"
    inputs = []
    for i in range(args.count):
        label = f"{args.spec}_{polarity}_{i}"
        gen = ["timescales", args.spec, *bound_args, "--duration", str(args.duration),
               "--name", label, "--output-dir", str(out), "--format", "json"]
        if args.failing_end:
            gen.append("--failing-end")
        run(gen)
        jsonl = out / f"{label}.jsonl"
        inp = out / f"{label}.input"
        conv = [sys.executable, str(ROOT / "scripts" / "converttrace.py"), str(jsonl),
                "-o", str(inp), "-s", *cfg["signals"]]
        run(conv)
        inputs.append(inp)

    text, manifest = combine(inputs, args.gap)
    combined = out / f"{args.spec}_combined.input"
    combined.write_text(text, encoding="utf-8")

    spec_path = ROOT / "specs" / "reset_poc" / f"{args.spec}.tessla"
    output = run_tessla(spec_path, combined)
    ok_events = parse_ok_events(output, manifest)
    results = split_by_segment(ok_events, manifest)

    split_verdicts = []
    for seg in manifest:
        events = [(t - seg["start"], v) for t, v in ok_events
                  if seg["start"] <= t <= seg["end"]]
        split_verdicts.append({"source": seg["source"], "verdicts": events})

    for r in results:
        marker = "+" if r["status"] == "PASS" else "x"
        print(f"{marker} {r['status']:5s} {Path(r['source']).name:32s} "
              f"{r['n_verdicts']:4d} verdicts  {r['message']}")

    failed = sum(1 for r in results if r["status"] != "PASS")
    print(f"\n{len(results)} traces: {len(results) - failed} pass, {failed} fail")

    verdicts_path = out / f"{args.spec}_split_verdicts.json"
    verdicts_path.write_text(json.dumps(split_verdicts, indent=2), encoding="utf-8")
    print(f"[split verdicts saved to {verdicts_path}]", file=sys.stderr)

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

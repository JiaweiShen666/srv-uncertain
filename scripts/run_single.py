"""Generate one trace for a spec, convert it, run TeSSLa, and print the verdict."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESSLA_JAR = ROOT / "tools" / "TeSSLa" / "tessla-assembly-2.1.0.jar"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_tests import SPECS  # noqa: E402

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
    parser.add_argument("--duration", type=int, default=1000)
    parser.add_argument("--name", help="trace label (default: the spec name)")
    parser.add_argument("--output-dir", default=".")
    parser.add_argument("--failing-end", action="store_true")
    parser.add_argument("--dense", action="store_true")
    parser.add_argument("--condense", type=int, metavar="N")
    parser.add_argument("--no-run", action="store_true", help="generate and convert only")
    args = parser.parse_args()

    cfg = by_name[args.spec]
    label = args.name or args.spec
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

    # 1. generate
    gen = ["timescales", args.spec, *bound_args, "--duration", str(args.duration),
           "--name", label, "--output-dir", str(out), "--format", "json"]
    if args.failing_end:
        gen.append("--failing-end")
    run(gen)

    # 2. convert
    jsonl = out / f"{label}.jsonl"
    inp = out / f"{label}.input"
    conv = [sys.executable, str(ROOT / "scripts" / "converttrace.py"), str(jsonl),
            "-o", str(inp), "-s", *cfg["signals"]]
    if args.dense:
        conv.append("--dense")
    if args.condense is not None:
        conv += ["--condense", str(args.condense)]
    run(conv)

    if args.no_run:
        print(inp)
        return 0

    # 3. run
    spec_path = ROOT / "specs" / f"{args.spec}.tessla"
    result = run(["java", "-jar", str(TESSLA_JAR), "interpreter", str(spec_path), str(inp)])
    verdict_path = out / f"{label}.verdict.txt"
    verdict_path.write_text(result.stdout, encoding="utf-8")
    sys.stdout.write(result.stdout)
    print(f"[saved {verdict_path}]", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Bulk-generate Timescales traces for a parameter sweep, with a rendered TeSSLa spec per combo.

Layout: <spec>/<param_tag>/d<duration>/<label>.{yaml,jsonl,input}, param_tag = l<LB>_u<UB>_r<MIN>-<MAX>.

    python scripts/generate_traces.py --specs absence_after_q --ubound 10 50 --count 10
"""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = ROOT / "specs" / "templates"

# Keep in sync with scripts/run_tests.py, scripts/test_single.py, scripts/clear_failures.py.
# "bounds" lists which of lbound/ubound/min_recur/max_recur this spec's template uses
# (and therefore which CLI sweep values apply), and "signals" feeds converttrace.py.
SPEC_CONFIG = {
    "absence_after_q":            {"bounds": ["ubound"],                              "signals": ["q", "p"]},
    "absence_before_r":           {"bounds": ["ubound"],                              "signals": ["p", "r"]},
    "absence_between_q_and_r":    {"bounds": ["lbound", "ubound"],                    "signals": ["q", "p", "r"]},
    "always_after_q":             {"bounds": ["ubound"],                              "signals": ["q", "p"]},
    "always_before_r":            {"bounds": ["ubound"],                              "signals": ["p", "r"]},
    "always_between_q_and_r":     {"bounds": ["lbound", "ubound"],                    "signals": ["q", "p", "r"]},
    "recurrence_globally":        {"bounds": ["ubound"],                              "signals": ["p"]},
    "recurrence_between_q_and_r": {"bounds": ["ubound", "min_recur", "max_recur"],    "signals": ["q", "p", "r"]},
    "response_globally":          {"bounds": ["lbound", "ubound"],                    "signals": ["s", "p"]},
    "response_between_q_and_r":   {"bounds": ["lbound", "ubound", "min_recur", "max_recur"], "signals": ["q", "p", "s", "r"]},
}

DEFAULTS = {"lbound": [3], "ubound": [10], "min_recur": [2], "max_recur": [5]}
PLACEHOLDER = {"lbound": "__LBOUND__", "ubound": "__UBOUND__", "min_recur": "__MIN_RECUR__", "max_recur": "__MAX_RECUR__"}


def run(cmd, **kwargs):
    return subprocess.run(cmd, capture_output=True, text=True, **kwargs)


def param_tag(bounds, values):
    """values: dict of bound name -> value, restricted to what the spec uses."""
    parts = []
    if "lbound" in bounds:
        parts.append(f"l{values['lbound']}")
    if "ubound" in bounds:
        parts.append(f"u{values['ubound']}")
    if "min_recur" in bounds and "max_recur" in bounds:
        parts.append(f"r{values['min_recur']}-{values['max_recur']}")
    return "_".join(parts)


def param_combos(bounds, sweep):
    """Cartesian product of the sweep values relevant to this spec's bounds."""
    axes = [sweep[b] for b in bounds]
    for combo in product(*axes):
        yield dict(zip(bounds, combo))


def render_spec(spec_name, values, dest_path):
    tmpl_path = TEMPLATES_DIR / f"{spec_name}.tessla.tmpl"
    text = tmpl_path.read_text(encoding="utf-8")
    for bound, value in values.items():
        text = text.replace(PLACEHOLDER[bound], str(value))
    dest_path.write_text(text, encoding="utf-8")
    # The MITL-using specs include `mitl_fix.tessla`; a rendered spec
    # lands in its own directory, so the include only resolves if the file travels with it.
    fix = ROOT / "specs" / "mitl_fix.tessla"
    (dest_path.parent / fix.name).write_text(fix.read_text(encoding="utf-8"), encoding="utf-8")


def timescales_args(values):
    args = []
    if "lbound" in values:
        args += ["--lbound", str(values["lbound"])]
    if "ubound" in values:
        args += ["--ubound", str(values["ubound"])]
    if "min_recur" in values:
        args += ["--min-recur", str(values["min_recur"])]
    if "max_recur" in values:
        args += ["--max-recur", str(values["max_recur"])]
    return args


def generate_one(spec_name, cfg, values, tag, failing, index, duration, combo_dir):
    label = f"{spec_name}_{tag}_d{duration}_{'neg' if failing else 'pos'}_{index}"
    trace_dir = combo_dir / f"d{duration}"
    trace_dir.mkdir(parents=True, exist_ok=True)

    args = [
        "timescales", spec_name,
        *timescales_args(values),
        "--duration", str(duration),
        "--name", label,
        "--output-dir", str(trace_dir),
        "--format", "json",
    ]
    if failing:
        args.append("--failing-end")

    result = run(args)
    if result.returncode != 0:
        return label, f"Timescales failed: {result.stderr.strip()[:200]}"

    jsonl_path = trace_dir / f"{label}.jsonl"
    if not jsonl_path.exists():
        return label, "JSONL not found"

    input_path = trace_dir / f"{label}.input"
    conv_cmd = [
        sys.executable, str(ROOT / "scripts" / "converttrace.py"),
        str(jsonl_path), "-o", str(input_path),
        "-s", *cfg["signals"],
    ]
    conv = run(conv_cmd)
    if conv.returncode != 0:
        return label, f"Convert failed: {conv.stderr.strip()[:200]}"

    return label, None


def parse_int_list(args, i):
    """Consume args[i+1:] as ints until the next --flag or end of args."""
    values = []
    i += 1
    while i < len(args) and not args[i].startswith("--"):
        values.append(int(args[i])); i += 1
    return values, i


def check_defaults_match_run_tests():
    """Fail loudly if DEFAULTS drifts from the bounds run_tests.SPECS generates with.

    This module renders the templates (the spec thresholds); run_tests.SPECS decides the
    trace-generation bounds. When they disagree the spec is tested against traces it was
    not written for.
    """
    from run_tests import SPECS  # local import: keeps this script usable standalone

    problems = []
    for spec in SPECS:
        name = spec["name"]
        if name not in SPEC_CONFIG:
            continue
        args = spec["timescales_args"]
        for bound in SPEC_CONFIG[name]["bounds"]:
            flag = "--" + bound.replace("_", "-")
            if flag not in args:
                problems.append(f"{name}: run_tests.SPECS is missing {flag}")
                continue
            got = int(args[args.index(flag) + 1])
            want = DEFAULTS[bound][0]
            if got != want:
                problems.append(f"{name}: {bound} is {got} in run_tests.SPECS "
                                f"but {want} in DEFAULTS")
    if problems:
        raise SystemExit("bound configuration has drifted:\n  " + "\n  ".join(problems))


def main():
    check_defaults_match_run_tests()
    specs = list(SPEC_CONFIG.keys())
    count = 20
    durations = [200]
    output_dir = ROOT / "traces" / "generated"
    parallel = 4
    sweep = {k: None for k in DEFAULTS}

    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--specs":
            specs = []
            i += 1
            while i < len(args) and not args[i].startswith("--"):
                specs.append(args[i]); i += 1
        elif args[i] == "--durations":
            durations, i = parse_int_list(args, i)
        elif args[i] == "--lbound":
            sweep["lbound"], i = parse_int_list(args, i)
        elif args[i] == "--ubound":
            sweep["ubound"], i = parse_int_list(args, i)
        elif args[i] == "--min-recur":
            sweep["min_recur"], i = parse_int_list(args, i)
        elif args[i] == "--max-recur":
            sweep["max_recur"], i = parse_int_list(args, i)
        elif args[i] == "--count" and i + 1 < len(args):
            count = int(args[i + 1]); i += 2
        elif args[i] == "--output" and i + 1 < len(args):
            output_dir = Path(args[i + 1]); i += 2
        elif args[i] == "--parallel" and i + 1 < len(args):
            parallel = int(args[i + 1]); i += 2
        elif args[i] in ("-h", "--help"):
            print(__doc__)
            sys.exit(0)
        else:
            print(f"Unknown argument: {args[i]}")
            sys.exit(1)

    for k in DEFAULTS:
        if not sweep[k]:
            sweep[k] = DEFAULTS[k]

    unknown = [s for s in specs if s not in SPEC_CONFIG]
    if unknown:
        print(f"Unknown spec(s): {', '.join(unknown)}")
        print(f"Available specs: {', '.join(SPEC_CONFIG)}")
        sys.exit(1)

    # Build the full task list: (spec, values, tag, duration, failing, index)
    tasks = []
    combo_dirs = {}
    for spec_name in specs:
        cfg = SPEC_CONFIG[spec_name]
        for values in param_combos(cfg["bounds"], sweep):
            tag = param_tag(cfg["bounds"], values)
            combo_dir = output_dir / spec_name / tag
            combo_dirs[(spec_name, tag)] = (combo_dir, values)
            for duration in durations:
                for idx in range(count):
                    tasks.append((spec_name, cfg, values, tag, duration, False, idx))
                    tasks.append((spec_name, cfg, values, tag, duration, True, idx))

    # Render spec + params.json once per combo (not per trace)
    for (spec_name, tag), (combo_dir, values) in combo_dirs.items():
        combo_dir.mkdir(parents=True, exist_ok=True)
        render_spec(spec_name, values, combo_dir / f"{spec_name}.tessla")
        (combo_dir / "params.json").write_text(json.dumps(values, indent=2), encoding="utf-8")

    print(f"Generating {len(tasks)} traces across {len(combo_dirs)} spec/param combo(s), "
          f"{len(durations)} duration(s), into {output_dir}")
    print(f"{'='*60}")

    ok = 0
    errors = []
    completed = 0
    with ThreadPoolExecutor(max_workers=parallel) as executor:
        futures = {
            executor.submit(
                generate_one, spec_name, cfg, values, tag, failing, idx, duration,
                combo_dirs[(spec_name, tag)][0]
            ): None
            for spec_name, cfg, values, tag, duration, failing, idx in tasks
        }
        for future in as_completed(futures):
            label, err = future.result()
            completed += 1
            if err:
                print(f"  [{completed}/{len(tasks)}] {label}: ERROR — {err}")
                errors.append((label, err))
            else:
                ok += 1
                print(f"  [{completed}/{len(tasks)}] {label}: OK")

    print(f"\n{'='*60}")
    print(f"Generated {ok}/{len(tasks)} traces into {output_dir}")
    if errors:
        print(f"{len(errors)} error(s):")
        for label, err in errors:
            print(f"  {label}: {err}")

    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())

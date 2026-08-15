"""Robustness of one trace written down at six densities, under the missing model.

The verdict of a spec is unchanged by how often the trace restates an unchanged value, but
its robustness is not: an event that is never repeated is one whose loss nothing repairs.
The same generated traces are therefore encoded six ways -- from signal pure, through
doubling every event and three `--condense` levels, to dense -- and perturbed identically.

  Events  size of the encoded trace
  eps     time in disagreement: the fraction of the trace on which the perturbed verdict
          differs from the unperturbed one, at a budget of k perturbed events

Every encoding is checked against the signal pure one on the unperturbed trace first, so a
difference in eps is a difference in the encoding and not in what is being monitored.

    python experiments/encoding_tradeoff.py
    python experiments/encoding_tradeoff.py --spec absence_before_r --budget 32
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "experiments"))

from run_tests import SPECS, SPECS_DIR  # noqa: E402
from dense_verdict import agreement, parse_signal  # noqa: E402
from perturbation_sweep import (  # noqa: E402
    DURATION, combine, run_tessla, segment_signal, apply_missing, eligible_missing,
)

RESULTS = ROOT / "experiments" / "results"

# (label, converttrace flag). `doubled` has no flag -- it is built from the signal pure
# encoding by repeating each event one instant later.
ENCODINGS = [
    ("signal pure", []),
    ("doubled", None),
    ("condense 5", ["--condense", "5"]),
    ("condense 3", ["--condense", "3"]),
    ("condense 2", ["--condense", "2"]),
    ("dense", ["--dense"]),
]


def double(lines):
    """Repeat each event one instant later, unless that instant already has one."""
    events = []
    for line in lines:
        t, rest = line.split(":", 1)
        sig, val = rest.split("=")
        events.append((int(t.strip()), sig.strip(), val.strip()))
    taken = {(t, sig) for t, sig, _ in events}
    events += [(t + 1, sig, val) for t, sig, val in events if (t + 1, sig) not in taken]
    events.sort(key=lambda e: e[0])
    return [f"{t}: {sig} = {val}" for t, sig, val in events]


def encode(spec, jsonl: Path, label: str, flags, work: Path):
    out = work / f"{jsonl.stem}_{label.replace(' ', '')}.input"
    cmd = [sys.executable, str(ROOT / "scripts" / "converttrace.py"), str(jsonl),
           "-o", str(out), "-s", *spec["signals"], *(flags or [])]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"convert: {result.stderr.strip()[:200]}")
    lines = [l for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
    return double(lines) if flags is None else lines


def base_traces(spec, n, work: Path):
    """One dense JSONL per trace, so every encoding describes the same behaviour."""
    paths = []
    for i in range(n):
        label = f"{spec['name']}_b{i}"
        result = subprocess.run(
            ["timescales", spec["name"], *spec["timescales_args"],
             "--duration", str(DURATION), "--condense", "0",
             "--name", label, "--output-dir", str(work), "--format", "json"],
            capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"timescales: {result.stderr.strip()[:200]}")
        paths.append(work / f"{label}.jsonl")
    return paths


def run_cell(spec, segments, work: Path, tag: str):
    """Evaluate a batch of segments in a single JVM run; returns their verdict signals."""
    text, manifest = combine(segments)
    path = work / f"{spec['name']}_{tag}.input"
    path.write_text(text, encoding="utf-8")
    events = parse_signal(run_tessla(SPECS_DIR / "reset_poc" / f"{spec['name']}.tessla", path),
                          "verdict")
    return [(segment_signal(events, seg), seg["horizon"]) for seg in manifest]


def measure(spec, encoded, trials, budget, work: Path, seed: int):
    """eps for one encoding: mean disagreement with its own unperturbed verdict."""
    baselines = run_cell(spec, [(f"base{i}", lines) for i, lines in enumerate(encoded)],
                         work, "base")

    segments = []
    for i, lines in enumerate(encoded):
        n_eligible = len(eligible_missing(lines))
        p = min(budget / max(n_eligible, 1), 1.0)
        for t in range(trials):
            rng = random.Random(seed)
            seed += 1
            segments.append((f"b{i}_t{t}", apply_missing(lines, p, rng)))

    disagreements = []
    for index, (signal, _) in enumerate(run_cell(spec, segments, work, f"k{budget}")):
        base_signal, horizon = baselines[index // trials]
        disagreements.append(1.0 - agreement(signal, base_signal, horizon))

    return {
        "events": round(sum(len(l) for l in encoded) / len(encoded), 1),
        "eps": sum(disagreements) / len(disagreements),
        "n_trials": len(disagreements),
    }, baselines, seed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", action="append",
                        default=None, help="default: the two absence properties")
    parser.add_argument("--traces", type=int, default=3)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--budget", type=int, default=32, help="perturbed events per trace")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    names = args.spec or ["absence_before_r", "absence_after_q"]
    chosen = [s for s in SPECS if s["name"] in names]
    seed = 20260812

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for spec in chosen:
            print(f"\n=== {spec['name']}  k={args.budget}  "
                  f"{args.traces} traces x {args.trials} trials ===")
            print(f"{'encoding':<14}{'events':>8}{'eps':>9}{'agrees':>9}")
            jsonls = base_traces(spec, args.traces, work)
            reference = None
            for label, flags in ENCODINGS:
                encoded = [encode(spec, j, label, flags, work) for j in jsonls]
                row, baselines, seed = measure(
                    spec, encoded, args.trials, args.budget, work, seed)
                # The encodings must agree where it matters: on the unperturbed verdict.
                if reference is None:
                    reference = baselines
                    agrees = True
                else:
                    agrees = all(agreement(sig, ref, min(h, ref_h)) >= 1.0
                                 for (sig, h), (ref, ref_h) in zip(baselines, reference))
                row.update(spec=spec["name"], encoding=label, budget=args.budget,
                           agrees_with_signal_pure=agrees)
                rows.append(row)
                print(f"{label:<14}{row['events']:>8.0f}{row['eps']:>9.3f}{str(agrees):>9}")

    out_path = Path(args.out) if args.out else RESULTS / "encoding_tradeoff.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(
        {"duration": DURATION, "budget": args.budget, "traces": args.traces,
         "trials": args.trials, "rows": rows}, indent=2), encoding="utf-8")
    print(f"\n{len(rows)} rows written to {out_path}")
    disagreeing = [r for r in rows if not r["agrees_with_signal_pure"]]
    if disagreeing:
        print(f"WARNING: {len(disagreeing)} encodings disagree on the unperturbed verdict")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Perturbation sweep on a common event budget.

The three uncertainty models are parameterised differently -- a drop probability, a
displacement probability and magnitude, a flip probability -- so their old sweeps could not be
compared with each other, and a fixed probability could not be compared across specs either: a
trace with 250 events loses twice as many events at p=0.05 as one with 125, and a spec reading
four signals loses nearly twice as much per time point as one reading two. Both are exactly
the kind of confound that made the bounds uniform in the first place.

This sweep therefore fixes an *event budget* k -- the expected number of events the
perturbation touches -- and derives each model's own probability from it,
`p = k / n_eligible`, per spec and per model. The x axis then carries a unit, is comparable
across specs, and makes "which uncertainty model costs most at the same budget" a fair
question. It is also decoupled from the trace length, which a probability grid is not: at
duration 500 a trace holds 150-250 events, so a probability of 0.001 would leave three quarters
of the trials perturbed not at all.

Three numbers per cell:

  pass rate            fraction of trials still accepted by run_tests.check_positive. Binary,
                       and kept only for continuity with the earlier sweeps.
  mean disagreement    fraction of the horizon on which the perturbed verdict differs from
                       the unperturbed one. This is the graded measure: a pass/fail count
                       scores "wrong for 5 time units" and "wrong for 200" identically, and
                       that difference is the whole question when asking whether the damage a
                       dropped event does is bounded.
  k50                  the budget at which the pass rate crosses one half, interpolated.
                       One number per spec, in units of events, so the ten properties can be
                       ranked without reference to the grid.

Density is a second axis, but only for the four specs whose verdict is invariant under it.
The six MITL-based specs are not: TeSSLa's MITL operators are documented as expecting a
`pure` input stream, and re-writing an unchanged value re-arms `once0f`'s expiry timer, so
their verdict changes with the encoding rather than with the perturbation (measured: 0/5
traces invariant for all six, 5/5 for all four others). Densities are derived from one dense
JSONL per base trace rather than by re-generating, since the generator is randomised and has
no seed -- re-generating would vary the behaviour along with the density.

Every trial of a cell is packed onto one timeline with reset pulses and evaluated in a single
JVM run against specs/reset_poc/<spec>.tessla; scripts/gate2_combine_equivalence.py
establishes that splitting such a run reproduces standalone runs pointwise.

    python experiments/perturbation_sweep.py --pilot
    python experiments/perturbation_sweep.py --trials 100
    python experiments/perturbation_sweep.py --spec recurrence_globally --model missing
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "experiments"))

from run_tests import SPECS, TESSLA_JAR, SPECS_DIR, check_positive, parse_verdict_events  # noqa: E402
from dense_verdict import agreement, parse_signal  # noqa: E402

RESULTS = ROOT / "experiments" / "results_budget"
DURATION = 500
GAP = 30

# Expected number of events the perturbation touches. Doubling steps: the pass rate falls
# from near one to near zero over roughly one decade, so a linear grid would spend most of
# its points where nothing happens.
BUDGETS = [0.0, 0.5, 1, 2, 4, 8, 16, 32]

# The alternative x axis (`--rates`): a per-event perturbation probability, applied directly
# rather than derived from a budget. It is what the earlier per-model sweeps used, so it keeps
# those tables comparable, and it answers a different question -- the budget axis asks what a
# fixed number of damaged events costs, this one asks what a fixed damage *rate* costs, which
# is the natural parameter when the channel rather than the attacker sets the level. The two
# are related by `k = rate * n_eligible`, and both are recorded on every row.
RATES = [0.0, 0.001, 0.002, 0.003, 0.005, 0.007, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50]

# Encoding densities, as converttrace's --condense cap. None writes value changes only.
DENSITIES = [None, 20, 10, 5]

# Specs whose verdict is invariant under the encoding density, so that a change in the
# measured robustness can be attributed to the perturbation. Measured over five traces each;
# the other six are 0/5 and are run at the default density only.
DENSITY_SAFE = {"recurrence_globally", "recurrence_between_q_and_r",
                "response_globally", "response_between_q_and_r"}

# Displacement magnitude for the delay model, held fixed at the properties' own upper bound.
# A displacement comparable to the deadline is the regime where reordering can actually
# change a verdict; magnitude is a separate axis and is not swept here.
MAX_DELAY = 10


# --------------------------------------------------------------------------- perturbations
# Each returns the perturbed lines, and declares which lines it is allowed to touch so that
# the budget can be converted into that model's own probability.

def eligible_missing(lines):
    return [l for l in lines if not l.startswith("0:")]


def apply_missing(lines, p, rng):
    """Drop each non-initial event independently. The t=0 lines are protected: without them
    a signal has no value at the start and the spec's verdict is not defined."""
    return [l for l in lines if l.startswith("0:") or rng.random() >= p]


def eligible_corrupted(lines):
    return list(lines)


def apply_corrupted(lines, p, rng):
    """Flip a Boolean value, leaving its timestamp alone. t=0 is not protected here: a wrong
    initial value is a corruption like any other, and unlike a missing one it leaves the
    signal defined."""
    out = []
    for l in lines:
        if rng.random() < p:
            t, rest = l.split(":", 1)
            sig, val = rest.split("=")
            flipped = "false" if val.strip() == "true" else "true"
            out.append(f"{t.strip()}: {sig.strip()} = {flipped}")
        else:
            out.append(l)
    return out


def eligible_delay(lines):
    return [l for l in lines if not l.startswith("0:")]


def apply_delay(lines, p, rng):
    """Displace an event forward by 1..MAX_DELAY, clipped to the trace end.

    A signal's own events may end up in a different order from the one they were generated
    in: that is what a reordering channel does to messages from a single source, and the
    monitor reads them in arrival order regardless.

    Two things still have to be enforced, neither of which restores that ordering. A
    displaced event may land past the original end of the trace rather than being clipped to
    it -- clipping made displaced events pile up on the last timestamp, more of them the
    larger the budget, until the trace stopped being a trace at all. And a signal cannot hold
    two values at one instant, so where two of its events come to share a timestamp the
    second is moved on by one. Sorting first means this only ever breaks an exact tie: within
    a signal the sorted order is already non-decreasing, so an event that genuinely overtook
    another keeps its new position. Resolving the tie this way rather than by discarding one
    of the two keeps the count of perturbed events equal to $k$; discarding cost between a
    sixth and a third of the budget at the larger values, which would have turned the model
    into a mixture of displacement and deletion.
    """
    parsed = []
    for l in lines:
        t, rest = l.split(":", 1)
        sig, val = rest.split("=")
        parsed.append((int(t.strip()), sig.strip(), val.strip()))

    out = []
    for t, sig, val in parsed:
        if t > 0 and rng.random() < p:
            t += rng.randint(1, MAX_DELAY)
        out.append((t, sig, val))
    out.sort(key=lambda x: x[0])  # stable: events sharing a timestamp keep their order

    placed, resolved = {}, []
    for t, sig, val in out:
        if sig in placed and t <= placed[sig]:
            t = placed[sig] + 1
        placed[sig] = t
        resolved.append((t, sig, val))
    resolved.sort(key=lambda x: x[0])
    return [f"{t}: {sig} = {val}" for t, sig, val in resolved]


MODELS = {
    "missing":   (eligible_missing, apply_missing),
    "corrupted": (eligible_corrupted, apply_corrupted),
    "delay":     (eligible_delay, apply_delay),
}


# --------------------------------------------------------------------------- batching
def combine(segments, gap=GAP):
    """Pack segments onto one timeline, a reset pulse at each boundary.

    The pulse fires at prev_end+1 and the segment's own content starts at prev_end+gap, so a
    segment never shares a timestamp with the pulse that precedes it -- `last(s, trigger)`
    reads the value strictly before the current tick, and a collision would let a segment see
    the previous segment's reset instead of its own.
    """
    lines, manifest = [], []
    prev_end, first = 0, True
    for label, seg in segments:
        events = []
        for l in seg:
            t, rest = l.split(":", 1)
            sig, val = rest.split("=")
            events.append((int(t.strip()), sig.strip(), val.strip()))
        duration = max(t for t, _, _ in events)
        reset_t = 0 if first else prev_end + 1
        offset = 0 if first else prev_end + gap
        first = False
        lines.append((reset_t, "reset", "true"))
        lines.append((reset_t + 1, "reset", "false"))
        lines.extend((t + offset, sig, val) for t, sig, val in events)
        manifest.append({"label": label, "start": offset, "end": offset + duration,
                         "horizon": duration})
        prev_end = offset + duration
    lines.sort(key=lambda x: x[0])
    return "\n".join(f"{t}: {s} = {v}" for t, s, v in lines) + "\n", manifest


def run_tessla(spec_path: Path, trace: Path) -> str:
    r = subprocess.run(["java", "-jar", str(TESSLA_JAR), "interpreter",
                        str(spec_path), str(trace)], capture_output=True, text=True)
    if r.returncode != 0 or "Runtime error" in r.stdout:
        raise RuntimeError((r.stderr or r.stdout).strip()[:400])
    return r.stdout


def segment_signal(events, seg):
    """A segment's verdict as a held signal re-anchored to local time 0."""
    start, end = seg["start"], seg["end"]
    out = []
    for t, v in events:
        if t < start:
            if out:
                out[0] = (0, v)
            else:
                out.append((0, v))
        elif t <= end:
            local = t - start
            if not out:
                out.append((0, v))
            if local > 0 and out[-1][1] != v:
                out.append((local, v))
            elif local == 0:
                out[0] = (0, v)
    return out or [(0, True)]


# --------------------------------------------------------------------------- traces
def base_traces(spec, n, density, work: Path):
    """n positive traces for `spec`, converted at the given density.

    The JSONL is generated once per trace with --condense 0 (every time point) and the
    density is applied by converttrace, so varying the density does not also vary the
    behaviour -- the generator is randomised and offers no seed.
    """
    out = []
    for i in range(n):
        label = f"{spec['name']}_b{i}"
        r = subprocess.run(["timescales", spec["name"], *spec["timescales_args"],
                            "--duration", str(DURATION), "--condense", "0",
                            "--name", label, "--output-dir", str(work), "--format", "json"],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"timescales: {r.stderr.strip()[:200]}")
        inp = work / f"{label}_d{density}.input"
        cmd = [sys.executable, str(ROOT / "scripts" / "converttrace.py"),
               str(work / f"{label}.jsonl"), "-o", str(inp), "-s", *spec["signals"]]
        if density is not None:
            cmd += ["--condense", str(density)]
        c = subprocess.run(cmd, capture_output=True, text=True)
        if c.returncode != 0:
            raise RuntimeError(f"convert: {c.stderr.strip()[:200]}")
        out.append([l for l in inp.read_text(encoding="utf-8").splitlines() if l.strip()])
    return out


# --------------------------------------------------------------------------- one cell
def run_cell(spec, model, budget, density, bases, trials, work: Path, seed: int, rate=None):
    """Evaluate one (spec, model, budget, density) cell in a single JVM run.

    With `rate` given, the per-event probability is that rate for every base trace and the
    budget is whatever it works out to; otherwise the budget is fixed and the probability is
    derived per base. The difference matters because base traces of the same spec differ in
    event count by up to a third: a fixed budget makes them equally damaged, a fixed rate makes
    the longer ones more so.

    Level 0 is included as a control: it perturbs nothing, so it must come back at a pass rate
    of 1 and a disagreement of 0. Anything else means the harness itself is adding noise.
    """
    eligible_fn, apply_fn = MODELS[model]
    segments, plan = [], []
    for bi, base in enumerate(bases):
        n_elig = len(eligible_fn(base))
        if rate is not None:
            p = rate
        else:
            p = 0.0 if budget == 0 else min(budget / max(n_elig, 1), 1.0)
        for t in range(trials):
            rng = random.Random(seed)
            seed += 1
            label = f"b{bi}_t{t}"
            segments.append((label, apply_fn(base, p, rng) if p else list(base)))
            plan.append((label, bi, p, n_elig))
        # the unperturbed base itself, so the comparison baseline goes through exactly the
        # same combine/split path as the trials rather than a separate standalone run
        segments.append((f"base{bi}", list(base)))
        plan.append((f"base{bi}", bi, 0.0, n_elig))

    text, manifest = combine(segments)
    path = work / f"{spec['name']}_{model}_k{budget}_d{density}.input"
    path.write_text(text, encoding="utf-8")

    out = run_tessla(SPECS_DIR / "reset_poc" / f"{spec['name']}.tessla", path)
    events = parse_signal(out, "verdict")
    by_label = {seg["label"]: seg for seg in manifest}

    baselines = {bi: segment_signal(events, by_label[f"base{bi}"]) for bi in range(len(bases))}
    passes, disagreements = 0, []
    # First and last instant at which a trial's verdict is false, for the trials that have
    # one. `last_false` is the sufficient statistic for re-scoring at any warm-up threshold
    # afterwards -- a trial fails at threshold T exactly when its last false is at or after T
    # -- so the threshold stays a reporting choice and never forces another run.
    first_false, last_false = [], []
    for label, bi, p, n_elig in plan:
        if label.startswith("base"):
            continue
        seg = by_label[label]
        sig = segment_signal(events, seg)
        horizon = seg["horizon"]
        samples = parse_verdict_events(
            "\n".join(f"{t}: verdict = {str(v).lower()}" for t, v in sig), horizon=horizon)
        verdicts = [v for _, v in samples]
        # warmup=0: the tolerance is calibrated for an artefact these traces do not exhibit,
        # so here it would forgive nothing but the perturbation itself. See check_positive.
        passes += check_positive(verdicts, spec["name"], warmup=0.0)[0]
        falses = [t for t, v in samples if not v]
        if falses:
            first_false.append(falses[0])
            last_false.append(falses[-1])
        disagreements.append(1.0 - agreement(sig, baselines[bi], horizon))

    n = len(disagreements)
    mean_dis = sum(disagreements) / n if n else 0.0
    pass_rate = passes / n if n else 1.0
    # normal approximation; adequate at n >= 100 away from the extremes, and the extremes are
    # exactly where the interval does not matter
    half = 1.96 * (pass_rate * (1 - pass_rate) / n) ** 0.5 if n else 0.0
    # Both axes on every row: under --rates the budget is the realised expected event count,
    # averaged over the base traces, so a rate table can still be read in units of events.
    elig = [n_elig for label, _, _, n_elig in plan if label.startswith("base")]
    mean_elig = sum(elig) / len(elig)
    return {
        "spec": spec["name"], "model": model, "density": density,
        "budget": budget if rate is None else round(rate * mean_elig, 2),
        "rate": rate,
        "n_trials": n, "n_eligible": plan[0][3], "mean_eligible": round(mean_elig, 1),
        "p": plan[0][2],
        "pass_rate": pass_rate, "ci95_half": half,
        "correctness_rate": 1.0 - mean_dis,
        "mean_disagreement": mean_dis,
        "max_disagreement": max(disagreements) if disagreements else 0.0,
        "first_false": sorted(first_false), "last_false": sorted(last_false),
    }, seed


def k50(rows, key="budget"):
    """Level at which the pass rate crosses one half, by linear interpolation.

    `key` selects the axis: "budget" for events, "rate" for the per-event probability.
    Returns None when the curve does not cross within the grid: reporting an extrapolated
    threshold would invent a number the sweep did not measure.
    """
    pts = sorted((r[key], r["pass_rate"]) for r in rows)
    for (k0, r0), (k1, r1) in zip(pts, pts[1:]):
        if r0 >= 0.5 > r1:
            return k0 + (k1 - k0) * (r0 - 0.5) / (r0 - r1)
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", action="append")
    ap.add_argument("--model", action="append", choices=sorted(MODELS))
    ap.add_argument("--bases", type=int, default=5, help="base traces per spec")
    ap.add_argument("--trials", type=int, default=100, help="perturbations per base trace")
    ap.add_argument("--pilot", action="store_true",
                    help="2 bases x 10 trials, default density only -- shape check, not a result")
    ap.add_argument("--no-density", action="store_true", help="skip the density axis")
    ap.add_argument("--rates", action="store_true",
                    help="sweep a per-event probability (RATES) instead of an event budget; "
                         "default density only, writes rate_sweep.json")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    bases_n, trials = (2, 10) if args.pilot else (args.bases, args.trials)
    specs = [s for s in SPECS if not args.spec or s["name"] in args.spec]
    models = args.model or sorted(MODELS)
    levels = RATES if args.rates else BUDGETS

    RESULTS.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else RESULTS / (
        "perturbation_sweep_pilot.json" if args.pilot
        else "rate_sweep.json" if args.rates else "perturbation_sweep.json")
    # Re-running a subset must not discard the rest. Rows for the (spec, model) pairs about
    # to be recomputed are dropped; everything else in the file is carried forward.
    rows = []
    if out_path.exists():
        old = json.loads(out_path.read_text(encoding="utf-8")).get("rows", [])
        names = {s["name"] for s in specs}
        rows = [r for r in old if not (r["spec"] in names and r["model"] in models)]
        if len(rows) != len(old):
            print(f"carrying forward {len(rows)} rows, recomputing {len(old) - len(rows)}")
    seed = 20260807

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for spec in specs:
            name = spec["name"]
            densities = [None]
            if not args.pilot and not args.rates and not args.no_density and name in DENSITY_SAFE:
                densities = DENSITIES
            for density in densities:
                bases = base_traces(spec, bases_n, density, work)
                sizes = [len(b) for b in bases]
                print(f"\n=== {name}  density={density}  "
                      f"{bases_n} bases, {sizes} events ===", flush=True)
                for model in models:
                    print(f"{'model':<11}{'k' if not args.rates else 'rate':>7}{'p':>8}"
                          f"{'pass':>8}{'+-':>7}{'correct':>9}{'max err':>9}{'secs':>7}")
                    for level in levels:
                        t0 = time.monotonic()
                        row, seed = run_cell(
                            spec, model, None if args.rates else level, density, bases,
                            trials, work, seed, rate=level if args.rates else None)
                        row["seconds"] = round(time.monotonic() - t0, 1)
                        rows.append(row)
                        print(f"{model:<11}{level:>7g}{row['p']:>8.4f}"
                              f"{row['pass_rate']:>8.3f}{row['ci95_half']:>7.3f}"
                              f"{row['correctness_rate']:>9.4f}"
                              f"{row['max_disagreement']:>9.3f}{row['seconds']:>7.1f}",
                              flush=True)
                        # written after every cell: an earlier sweep lost a completed stage
                        # to a crash in the next one
                        out_path.write_text(json.dumps(
                            {"duration": DURATION, "max_delay": MAX_DELAY,
                             "bases": bases_n, "trials": trials, "rows": rows},
                            indent=2), encoding="utf-8")

    key = "rate" if args.rates else "budget"
    print(f"\n{'spec':<28}{'model':<11}{'density':>8}{key + '50':>10}")
    for spec in specs:
        for model in models:
            for density in DENSITIES:
                group = [r for r in rows if r["spec"] == spec["name"]
                         and r["model"] == model and r["density"] == density]
                if not group:
                    continue
                k = k50(group, key)
                print(f"{spec['name']:<28}{model:<11}{str(density):>8}"
                      f"{'--' if k is None else f'{k:.4g}':>10}")
    print(f"\n{len(rows)} cells written to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

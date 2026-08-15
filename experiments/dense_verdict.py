"""Held-signal utilities for the dense verdict convention.

Every spec emits a `verdict` stream that has a value at every instant, held forward from the
last event. Reading it therefore means holding the last event's value forward, and comparing
two runs means comparing two step functions over a common horizon -- not zipping two lists of
per-decision-point Booleans, which is what the older atomic convention allowed.

`verdict` is the value of the subformula, so true means *satisfied*. This is the opposite
polarity from the `violation` stream this module was first written against; `UNVIOLATED`
below is the neutral value that flip turned from `False` into `True`.

Everything downstream of the rewrite (the perturbation sweep, the abstraction scoring, the
combine/split harness) needs the same three operations, so they live here rather than being
reimplemented per script:

  * parse a `verdict` stream out of interpreter stdout,
  * evaluate it at an arbitrary instant,
  * measure for how much of a horizon two of them agree.

The time-weighted agreement is the metric the sweep reports as "ok fraction": the proportion
of the observed timeline on which the perturbed monitor's verdict equals the baseline's.
"""

from __future__ import annotations

import re
from bisect import bisect_right

EVENT_RE = re.compile(r"^(\d+):\s*(\w+)\s*=\s*(\w+)$")

Signal = list  # list[tuple[int, bool]], strictly increasing in time


# The verdict when nothing has been observed yet. `verdict` is the value of the subformula,
# so true means "satisfied" -- the opposite polarity from the `violation` stream this module
# was originally written against. Anywhere a held signal needs a value for instants that
# precede its first event, it is this one, not `False`.
UNVIOLATED = True


def parse_signal(output: str, stream: str = "verdict") -> Signal:
    """Extract `stream` from interpreter stdout as a list of (time, value) transitions.

    Collapses repeats. The specs no longer apply `pure`, so a held verdict does emit an event
    at every input event, most of them carrying the previous value; on the *concrete* side
    those are pure redundancy and would otherwise inflate every transition count downstream.
    Do not use this for abstract data streams -- see `parse_abstract`, where a repeat after a
    gap is exactly what restores knowledge.
    """
    sig: Signal = []
    for line in output.splitlines():
        m = EVENT_RE.match(line.strip())
        if m and m.group(2) == stream:
            t, v = int(m.group(1)), m.group(3) == "true"
            if sig and sig[-1][1] == v:
                continue
            sig.append((t, v))
    return sig


ABSTRACT_RE = re.compile(r"^(\d+):\s*(\w+)\s*=\s*(.+?)\s*$")


def parse_abstract(output: str, stream: str) -> Signal:
    """Extract an abstract *data* stream as (time, value); `None` means Top.

    Abstract TeSSLa carries values as `Option[T]`, so the interpreter prints `Some(false)`
    and `None` -- neither of which `EVENT_RE` matches, its trailing `(\\w+)` stopping at the
    parenthesis. Reading such a stream with `parse_signal` therefore yields the empty list
    silently, and `value_at` then reports it as a constant `false`.

    Deliberately does NOT collapse repeats the way `parse_signal` does. A repeated value is
    redundant only while the verdict is known; after a gap, an event carrying the same value
    as the last one before the gap is exactly what restores knowledge (see `held_verdict`),
    so dropping it would discard the recovery.
    """
    out: Signal = []
    for line in output.splitlines():
        m = ABSTRACT_RE.match(line.strip())
        if not m or m.group(2) != stream:
            continue
        raw = m.group(3)
        if raw == "None":
            v = None
        elif raw.startswith("Some(") and raw.endswith(")"):
            v = raw[5:-1] == "true"
        else:
            v = raw == "true"
        out.append((int(m.group(1)), v))
    return out


def held_verdict(val: Signal, dfn: Signal, horizon: int) -> Signal:
    """An abstract verdict read as a dense held signal: (t, value), `None` = unknown.

    `defined` is a statement about the *event stream*: `true` after a gap says "no event
    occurs here", which is not the same as "the verdict is known here". Under the dense
    convention the verdict holds its last value, so an event that may have occurred inside
    the gap still determines the value once the gap closes, and keeps determining it until
    something overwrites it.

    Knowledge of a held verdict therefore returns only when a *known event overwrites it*;
    `defined` turning true on its own does not restore it. Scoring against `defined`
    directly is what made a sound abstraction look unsound
    (scratchpad verify: 42 -> 0 once this is applied).
    """
    events = {t: v for t, v in val}
    out: Signal = []
    cur, known = UNVIOLATED, value_at(dfn, 0)
    for t in sorted({0, horizon} | set(events) | {t for t, _ in dfn}):
        if not value_at(dfn, t):
            known = False
        elif t in events:
            cur, known = events[t], events[t] is not None
        v = cur if known else None
        if not out or out[-1][1] != v:
            out.append((t, v))
    return out


def value_at(sig: Signal, t: int, before_first: bool = False) -> bool:
    """Value of the held signal at instant `t`.

    `before_first` is the value ascribed to instants preceding the first transition. The
    specs emit at t=0 so this should not arise; it is a parameter rather than an assertion
    because a gapped or truncated run legitimately can.
    """
    if not sig:
        return before_first
    i = bisect_right([x[0] for x in sig], t)
    return before_first if i == 0 else sig[i - 1][1]


def transitions_in(sig: Signal, lo: int, hi: int) -> Signal:
    """Restrict a signal to [lo, hi], re-anchoring the held value at `lo`."""
    out: Signal = [(lo, value_at(sig, lo))]
    for t, v in sig:
        if lo < t <= hi and v != out[-1][1]:
            out.append((t, v))
    return out


def agreement(a: Signal, b: Signal, horizon: int) -> float:
    """Fraction of [0, horizon] on which two held signals carry the same value.

    Both are step functions, so the integral is exact: split [0, horizon] at every
    transition of either signal and sum the sub-intervals where the values match. There is
    no sampling and therefore no dependence on a grid resolution.
    """
    if horizon <= 0:
        return 1.0
    cuts = sorted({0, horizon} | {t for t, _ in a if 0 < t < horizon}
                  | {t for t, _ in b if 0 < t < horizon})
    same = 0
    for lo, hi in zip(cuts, cuts[1:]):
        if value_at(a, lo) == value_at(b, lo):
            same += hi - lo
    return same / horizon


def ever_differs(a: Signal, b: Signal, horizon: int) -> bool:
    """True if the two verdicts disagree anywhere in [0, horizon].

    This is the second metric the sweep reports: the proportion of traces that survive a
    perturbation without erring even once. `agreement(...) < 1.0` would miss a disagreement
    of zero duration, which cannot occur between two step functions, so the two are
    consistent -- but stating it separately keeps the intent explicit.
    """
    return agreement(a, b, horizon) < 1.0


def split_by_manifest(sig: Signal, manifest, dedup: bool = True) -> dict:
    """Split a combined-run signal back into per-segment signals, shifted to start at 0.

    `manifest` is the list of {"label", "start", "end"} produced by combine(). Each segment
    is re-anchored so that its held value at local time 0 is whatever the combined signal
    held at `start` -- which is what makes the split comparable to a standalone run.

    Single linear pass. The obvious implementation calls `transitions_in` per segment, which
    rescans the whole combined signal each time; that is quadratic and becomes the dominant
    cost once a run packs thousands of segments (the gap-length sweep enumerates 2^12 worlds
    into one run). Segments are disjoint and ordered, so each transition can instead be
    charged to exactly one of them.
    """
    times = [t for t, _ in sig]
    out = {}
    for seg in manifest:
        start, end = seg["start"], seg["end"]
        i = bisect_right(times, start)
        local: Signal = [(0, sig[i - 1][1] if i else UNVIOLATED)]
        j = i
        while j < len(sig) and sig[j][0] <= end:
            t, v = sig[j]
            # `dedup=False` for abstract data streams: a repeat carries no information while
            # the verdict is known, but after a gap it is precisely what restores knowledge.
            if not dedup or v != local[-1][1]:
                local.append((t - start, v))
            j += 1
        out[seg["label"]] = local
    return out

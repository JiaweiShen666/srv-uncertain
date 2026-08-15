"""Abstraction-quality metrics for the `verdict` / `ok` specs.

Compares the abstract monitor's verdict against the ideal monitor (the join over all 2^n
fillings of a gap) on two grids: the gap-free run's decision points, and every instant.
"""

from __future__ import annotations

import bisect
import re

SOME_RE = re.compile(r"^Some\((.*)\)$")
THREE_VALUED = {"true", "false", "unknown"}

# What the abstract monitor says at one instant.
CONCRETE = "concrete"   # a definite answer: violation, or definitely no violation
UNKNOWN = "unknown"     # verdict_defined = false -- "not computable here"
TOP = "top"             # None with verdict_defined = true -- "could be anything"


def violation_times(events) -> set[int]:
    """Instants at which a concrete run reports a violation.

    `events` is the (time, verdict) list rebuilt by `run_tests.parse_verdict_events`, in
    which `False` marks a decision point carrying a violation.
    """
    return {t for t, verdict in events if not verdict}


def prepare_defined(events: list[tuple[int, str]]):
    """Index the `_defined` stream for O(log n) signal lookup (it *is* a signal)."""
    return [t for t, _ in events], [v for _, v in events]


def prepare_recovery(events: list[tuple[int, str]]):
    """When definedness was last *restored*, as a signal (None before the first gap).

    A held value older than the last unknown stretch is not current; reading it is unsound.
    """
    times, values, restored = [], [], None
    was_false = False
    for time, value in events:
        if value == "false":
            was_false = True
        elif was_false:
            restored, was_false = time, False
        times.append(time)
        values.append(restored)
    return times, values


def read_defined(prepared, time: int) -> str:
    times, values = prepared
    index = bisect.bisect_right(times, time) - 1
    return values[index] if index >= 0 else "true"


def read_held(prepared, time: int, default=None):
    """Value of a held signal at `time`: the last event at or before it."""
    times, values = prepared
    index = bisect.bisect_right(times, time) - 1
    return values[index] if index >= 0 else default


def abstract_streams(streams: dict):
    """The abstract monitor's verdict signal and its `_defined` companion, both indexed.

    Reads them as held signals (look back to the last event), never as atomic event streams.
    A missing stream is an error, not an empty default -- that silently read as "no violation".
    """
    verdict = streams.get("verdict")

    # Two encodings accepted: generated `Option[Bool]` (`Some(v)`/`None` + `_defined`), or a
    # hand-written `true`/`false`/`unknown` on one stream, normalised to the option shape.
    if verdict and all(value in THREE_VALUED for _, value in verdict):
        verdict = [(t, "None" if v == "unknown" else f"Some({v})") for t, v in verdict]
        defined = [(t, "false" if v == "None" else "true") for t, v in verdict]
        return prepare_defined(verdict), prepare_defined(defined), prepare_recovery(defined)

    missing = [name for name in ("verdict", "verdict_defined") if not streams.get(name)]
    if missing:
        raise KeyError(
            f"abstract output is missing {missing}; got {sorted(streams)}. "
            "The metric reads the held `verdict` signal and its `_defined` companion, or a "
            "single `verdict` stream carrying true / false / unknown."
        )
    return (prepare_defined(streams["verdict"]),
            prepare_defined(streams["verdict_defined"]),
            prepare_recovery(streams["verdict_defined"]))


def ideal_at(variant_violations: list[set[int]], time: int):
    """Join of the concrete variants at `time`: True / False / None (they disagree)."""
    first = time in variant_violations[0]
    for other in variant_violations:
        if (time in other) != first:
            return None
    return first


def abstract_at(prepared_verdict, prepared_defined, prepared_recovery, time: int):
    """Decode the abstract monitor at `time` into (kind, violation?).

    `defined` false -> Unknown; a held value older than the last unknown stretch -> Unknown;
    `Some(false)` -> violation, `Some(true)` -> none, `None` -> Top.
    """
    if read_defined(prepared_defined, time) == "false":
        return UNKNOWN, None
    restored = read_held(prepared_recovery, time)
    if restored is not None:
        times, _ = prepared_verdict
        index = bisect.bisect_right(times, time) - 1
        if index < 0 or times[index] < restored:
            return UNKNOWN, None
    value = read_held(prepared_verdict, time)
    if value is None:
        return CONCRETE, False        # before the first verdict event: nothing violated yet
    match = SOME_RE.match(value)
    if match is None:
        return TOP, None
    return CONCRETE, match.group(1).strip() == "false"


def score(grid, variant_violations, prepared_verdict, prepared_defined,
          prepared_recovery) -> dict:
    """Classify every instant in `grid` and count the outcomes."""
    counts = {
        "total": 0,
        "unavoidable": 0,   # the ideal monitor is Unknown here -- nobody could answer
        "resolved": 0,      # abstract answered, and agreed with the ideal monitor
        "unknown": 0,       # knowable, but abstract said Unknown
        "top": 0,           # knowable, but abstract said Top
        "unsound": 0,       # abstract claimed a value the ideal monitor contradicts
    }
    unsound_instants: list[dict] = []

    for time in grid:
        counts["total"] += 1
        ideal = ideal_at(variant_violations, time)
        kind, value = abstract_at(prepared_verdict, prepared_defined, prepared_recovery,
                                  time)

        if ideal is None:
            counts["unavoidable"] += 1
            # Committing to a definite answer where the join over every possible filling is
            # Unknown breaks soundness, so it is recorded even though this instant sits
            # outside the resolution denominator.
            if kind == CONCRETE:
                counts["unsound"] += 1
                unsound_instants.append({"t": time, "ideal": "unknown", "abstract": value})
            continue

        if kind == CONCRETE:
            if value == ideal:
                counts["resolved"] += 1
            else:
                counts["unsound"] += 1
                unsound_instants.append({"t": time, "ideal": ideal, "abstract": value})
        elif kind == UNKNOWN:
            counts["unknown"] += 1
        else:
            counts["top"] += 1

    knowable = counts["total"] - counts["unavoidable"]
    counts["knowable"] = knowable
    counts["excess"] = counts["unknown"] + counts["top"]
    # Of the instants that were answerable at all, the fraction the abstraction answered.
    counts["resolution"] = round(counts["resolved"] / knowable, 4) if knowable else None
    counts["unsound_instants"] = unsound_instants[:10]
    return counts


def measure(baseline, variants, streams, gap_start, gap_end, horizon) -> dict:
    """Score one (spec, signal, gap position) configuration on both grids.

    `baseline` -- (time, verdict) events of the gap-free concrete run
    `variants` -- one such list per enumerated filling of the gap
    `streams`  -- the abstract run's output streams, keyed by stream name
    """
    variant_violations = [violation_times(v) for v in variants]
    prepared_verdict, prepared_defined, prepared_recovery = abstract_streams(streams)

    decisions = score(
        [t for t, _ in baseline if gap_start <= t <= horizon],
        variant_violations, prepared_verdict, prepared_defined, prepared_recovery,
    )
    # Every instant the property is evaluated in *some* filling, not just the gap-free one:
    # the variants produce evaluation points the baseline does not, so this grid is stricter.
    scrutiny = score(
        sorted({t for t, _ in baseline if gap_start <= t <= horizon}
               | {t for v in variants for t, _ in v if gap_start <= t <= horizon}),
        variant_violations, prepared_verdict, prepared_defined, prepared_recovery,
    )
    # Every integer instant. Immune to the grid question above, but diluted by the many
    # instants where nothing is under scrutiny at all and "no violation" is trivially right.
    duration = score(
        range(gap_start, horizon + 1),
        variant_violations, prepared_verdict, prepared_defined, prepared_recovery,
    )

    gap_length = gap_end - gap_start
    # How far the blindness spreads beyond the gap that caused it, in time units. 1.0 means
    # the abstraction is blind for exactly the gap and not one instant longer.
    duration["blind_units"] = duration["unavoidable"] + duration["excess"]
    duration["blind_over_gap"] = (
        round(duration["blind_units"] / gap_length, 3) if gap_length else None
    )
    return {"decisions": decisions, "scrutiny": scrutiny, "duration": duration}


def violation_recall(baseline, variants, streams, gap_start, horizon) -> dict:
    """Behaviour at instants where a violation occurs: detected / abstained / missed (must be 0)."""
    variant_violations = [violation_times(v) for v in variants]
    prepared_verdict, prepared_defined, prepared_recovery = abstract_streams(streams)

    result = {"violations": 0, "detected": 0, "abstained": 0, "missed": 0}
    for time, _ in baseline:
        if not (gap_start <= time <= horizon) or ideal_at(variant_violations, time) is not True:
            continue
        result["violations"] += 1
        kind, value = abstract_at(prepared_verdict, prepared_defined, prepared_recovery,
                                  time)
        if kind != CONCRETE:
            result["abstained"] += 1
        elif value:
            result["detected"] += 1
        else:
            result["missed"] += 1
    return result


def aggregate(rows: list[dict]) -> dict:
    """Sum counts across repetitions, then recompute ratios from the sums."""
    keys = ["total", "unavoidable", "knowable", "resolved", "unknown", "top",
            "excess", "unsound"]
    total = {key: sum(r[key] for r in rows) for key in keys}
    total["resolution"] = (
        round(total["resolved"] / total["knowable"], 4) if total["knowable"] else None
    )
    if "blind_units" in rows[0]:
        total["blind_units"] = sum(r["blind_units"] for r in rows)
        ratios = [r["blind_over_gap"] for r in rows if r["blind_over_gap"] is not None]
        total["blind_over_gap"] = round(sum(ratios) / len(ratios), 3) if ratios else None
    total["runs"] = len(rows)
    return total

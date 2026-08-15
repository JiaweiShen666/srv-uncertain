import json
import argparse
from pathlib import Path


def convert(input_file: Path, output_file: Path, signals, dense=False, condense=None):
    """Write a JSONL trace as a TeSSLa event stream.

    `dense` writes every time point, `condense=N` re-writes a signal every N time units
    since it was last written, and the default writes only value changes.
    """
    last = {s: None for s in signals}
    last_emitted_t = {s: None for s in signals}
    lines = []
    last_row = None

    with input_file.open("r", encoding="utf-8") as fin:
        for line in fin:
            if not line.strip():
                continue

            row = json.loads(line)
            last_row = row
            t = row["time"]

            for s in signals:
                v = row[s]
                stale = (condense is not None and last_emitted_t[s] is not None
                         and t - last_emitted_t[s] >= max(condense, 1))

                if last[s] is None:
                    lines.append(f"{t}: {s} = {str(v).lower()}")
                    last[s] = v
                    last_emitted_t[s] = t
                elif dense or stale or v != last[s]:
                    lines.append(f"{t}: {s} = {str(v).lower()}")
                    last[s] = v
                    last_emitted_t[s] = t

    # A change-only encoding can end before the JSONL's final timestamp and shrink the
    # evaluation window, so re-emit the final row. An unchanged `true` is left alone (a
    # re-emitted true would add a spurious rising edge to `filter(s, s)`), so only
    # unchanged `false` values are re-emitted.
    if last_row is not None:
        t = last_row["time"]
        stale = []
        for s in signals:
            if last_emitted_t[s] == t:
                continue
            v = last_row[s]
            if v is False:
                lines.append(f"{t}: {s} = {str(v).lower()}")
                last_emitted_t[s] = t
            else:
                stale.append(s)
        if t not in last_emitted_t.values():
            print(f"warning: evaluation window ends before t={t}; every signal is true and "
                  f"unchanged at the final row ({', '.join(stale)}). Violations whose "
                  f"deadline falls in the dropped tail will not be reported.")

    with output_file.open("w", encoding="utf-8") as fout:
        fout.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Convert Timescales JSONL traces into TeSSLa event streams."
    )
    parser.add_argument(
        "input",
        help="Input trace file in JSON Lines format (e.g. trace.jsonl)",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Output file in TeSSLa format (default: <input>.tessla)",
    )
    parser.add_argument(
        "-s",
        "--signals",
        nargs="+",
        default=["q", "p"],
        help="List of signal names to extract (default: q p)",
    )
    parser.add_argument(
        "--dense",
        action="store_true",
        help="Emit events at every timestamp, not just on value changes",
    )
    parser.add_argument(
        "--condense",
        type=int,
        default=None,
        metavar="N",
        help="Cap how long an unchanged value may go unwritten (Timescales' --condense): "
             "0 writes every time point, N re-writes a signal every N time units, omit for "
             "value changes only (the default)",
    )
    args = parser.parse_args()

    input_file = Path(args.input)
    output_file = (
        Path(args.output)
        if args.output
        else input_file.with_suffix(".tessla")
    )

    convert(input_file, output_file, args.signals, dense=args.dense, condense=args.condense)

    print(f"Saved TeSSLa trace to {output_file}")


if __name__ == "__main__":
    main()

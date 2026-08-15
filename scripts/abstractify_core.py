"""Mechanically translate a TeSSLa spec into its Abstract TeSSLa counterpart.

Lower to TeSSLa Core (`compile-core`), then replace each stream primitive with its abstract
`...A` version from `ported_core/core_ops.tessla`. The core form has only eight stream
operators, all with an abstract counterpart, so the translation is mechanical and trustworthy.

    python scripts/abstractify_core.py specs/<name>.tessla -o <name>A.tessla
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TESSLA_JAR = REPO / "tools" / "TeSSLa" / "tessla-assembly-2.1.0.jar"
CORE_OPS = REPO / "tools" / "abstract-tessla" / "ported_core" / "core_ops.tessla"
IGNORANCE = REPO / "tools" / "abstract-tessla" / "ported_core" / "ignorance.tessla"

# The paper's ignorance metric is typed per element type of the stream being measured.
IGNORANCE_FN = {"Bool": "ignoranceBool", "Int": "ignoranceInt", "Unit": "ignoranceUnit"}

# Stream-level core operators -> abstract counterpart, keyed by (extern name, #args).
# Anything a spec lowers to that is *not* in this table is a hard error rather than a
# silent pass-through: mistranslating a stream operator would quietly produce an
# unsound monitor.
STREAM_OPS: dict[tuple[str, int], str] = {
    ("last", 2): "lastCoreA",
    ("merge", 2): "mergeCoreA",
    ("time", 1): "timeCoreA",
    ("delay", 2): "delayCoreA",
    ("lift", 3): "liftCoreA",
    ("slift", 2): "slift1CoreA",
    ("slift", 3): "slift2CoreA",
    ("slift", 4): "slift3CoreA",
    ("default", 2): "defaultA",
    ("initialize", 1): "initializeA",
    ("nil", 0): "nilA",
}

# Externs that return a stream. Used only to sanity-check that STREAM_OPS is complete.
STREAM_EXTERN_NAMES = {name for name, _ in STREAM_OPS} | {"unit", "const", "filter", "defaultFrom"}


def run_compile_core(spec: Path) -> str:
    """Lower `spec` to TeSSLa Core in language-specification form."""
    proc = subprocess.run(
        ["java", "-jar", str(TESSLA_JAR), "compile-core", "--print-core-lanspec", str(spec)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise SystemExit(f"compile-core failed for {spec}:\n{proc.stderr}")
    return proc.stdout


def split_statements(core: str) -> list[str]:
    """Split core output into top-level statements, keeping brace-delimited bodies intact."""
    statements: list[str] = []
    buffer: list[str] = []
    depth = 0
    for line in core.splitlines():
        if not line.strip():
            continue
        buffer.append(line)
        depth += line.count("{") - line.count("}")
        if depth == 0:
            statements.append("\n".join(buffer))
            buffer = []
    if buffer:
        raise SystemExit("unbalanced braces in compile-core output")
    return statements


def rename(text: str) -> str:
    """`$` is TeSSLa's internal-name marker and is not re-parseable; map it to `__`."""
    text = re.sub(r"([A-Za-z_][A-Za-z0-9_]*)\$(\d+)", r"\1__\2", text)
    text = re.sub(r"\$(\d+)", r"x__\1", text)
    return text


TYPE_APPLICATION_RE = re.compile(r"^([A-Za-z_$][A-Za-z0-9_$]*)\[[^\]]*\]$")


def strip_type_application(arg: str, stream_names: set[str]) -> str:
    """Drop an explicit type argument (`$575[Bool]` -> `$575`) from a value-level function arg.

    The abstract combinators' stream arguments already pin the type; an instantiated value
    extern trips inference. Stream arguments are left alone.
    """
    match = TYPE_APPLICATION_RE.match(arg)
    if match and match.group(1) not in stream_names:
        return match.group(1)
    return arg


def split_args(arg_text: str) -> list[str]:
    """Split a call's argument list on top-level commas."""
    args: list[str] = []
    depth = 0
    current = ""
    for char in arg_text:
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        if char == "," and depth == 0:
            args.append(current.strip())
            current = ""
        else:
            current += char
    if current.strip():
        args.append(current.strip())
    return args


CALL_RE = re.compile(r"^([A-Za-z_$][A-Za-z0-9_$]*)\s*(\[.*?\])?\s*\((.*)\)$", re.S)
EXTERN_RE = re.compile(r'^extern\("([a-zA-Z_]+)"\)$')


def split_def(stmt: str) -> tuple[str, str, str] | None:
    """Split `def NAME: TYPE = BODY` into its three parts.

    Hand-written rather than a regex because a TYPE is frequently a function type
    containing `=>`, so the type/body separator is *not* simply the first `=`.
    """
    if not stmt.startswith("def "):
        return None
    rest = stmt[len("def "):]

    depth = 0
    colon = None
    for index, char in enumerate(rest):
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == ":" and depth == 0:
            colon = index
            break
    if colon is None:
        return None
    name = rest[:colon].strip()

    remainder = rest[colon + 1:]
    depth = 0
    separator = None
    for index, char in enumerate(remainder):
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == "=" and depth == 0 and remainder[index + 1: index + 2] != ">":
            separator = index
            break
    if separator is None:
        return None
    return name, remainder[:separator].strip(), remainder[separator + 1:].strip()


def translate(spec: Path, core: str, output_dir: Path, with_ignorance: bool = False) -> str:
    statements = split_statements(core)

    inputs: list[tuple[str, str]] = []          # (name, element type)
    outputs: list[tuple[str, str]] = []         # (core stream name, public name)
    externs: dict[str, str] = {}                # internal name -> extern op name
    stream_defs: list[tuple[str, str, str]] = []  # (name, element type, body)
    value_defs: list[str] = []

    pending_name: str | None = None
    for stmt in statements:
        head = stmt.strip()

        annotation = re.match(r'^@\$name\("([^"]+)"\)$', head)
        if annotation:
            pending_name = annotation.group(1)
            continue

        if head.startswith("in "):
            name, type_text = re.match(r"^in\s+(\S+)\s*:\s*(.+)$", head).groups()
            element = re.match(r"^Events\[(.+)\]$", type_text.strip()).group(1)
            inputs.append((name, element))
            continue

        if head.startswith("out "):
            stream = head[len("out "):].strip()
            outputs.append((stream, pending_name or stream))
            pending_name = None
            continue

        parsed = split_def(head)
        if not parsed:
            raise SystemExit(f"unparsed statement in core output:\n{head[:200]}")
        name, type_text, body = parsed

        extern = EXTERN_RE.match(body.strip())
        if extern:
            externs[name] = extern.group(1)
            # Stream primitives get rewritten at their call sites, so their binding
            # disappears. Value primitives (sub / leq / and / ...) are still applied
            # inside lifted function bodies and must survive verbatim.
            if extern.group(1) not in STREAM_EXTERN_NAMES:
                value_defs.append(head)
            continue

        stream_type = re.match(r"^Events\[(.+)\]$", type_text.strip())
        if stream_type:
            stream_defs.append((name, stream_type.group(1), body.strip()))
        else:
            value_defs.append(head)

    # --- render ---
    # `include` resolves relative to the generated spec; ignorance.tessla includes core_ops.
    target = IGNORANCE if with_ignorance else CORE_OPS
    include = Path(os.path.relpath(target, output_dir)).as_posix()
    out: list[str] = [
        f"# Abstract TeSSLa version of {spec.name}, generated by scripts/abstractify_core.py.",
        "# Each input stream <s> is paired with a <s>_defined stream saying whether <s> is",
        "# known at that point in time; a `false` stretch on <s>_defined is a gap. Each",
        "# output <o> is reported as <o> (the value, `Some(v)` = certain, `None` = Top,",
        "# i.e. something happened but its value is unknown) and <o>_defined (`false` =",
        "# the verdict itself is unknown here).",
        "",
        f'include "{include}"',
        "",
    ]

    for name, element in inputs:
        out.append(f"in {name}: Events[{element}]")
        out.append(f"in {name}_defined: Events[Bool]")
    out.append("")
    for name, element in inputs:
        out.append(f"def {name}_A: EventsA[{element}] := EventsAT({name}, {name}_defined)")
    out.append("")

    input_names = {name for name, _ in inputs}
    stream_names = input_names | {name for name, _, _ in stream_defs}

    for stmt in value_defs:
        out.append(rename(stmt))
        out.append("")

    for name, element, body in stream_defs:
        call = CALL_RE.match(body)
        if not call:
            # A bare alias (`def x: Events[T] = y`) needs no operator translation.
            target = body.strip()
            target = f"{target}_A" if target in input_names else target
            out.append(f"def {rename(name)}: EventsA[{element}] := {rename(target)}")
            continue

        fn, _type_args, arg_text = call.groups()
        args = split_args(arg_text)

        if fn not in externs:
            raise SystemExit(
                f"stream def {name} calls {fn}, which is not a known core primitive"
            )
        op = externs[fn]
        rendered = [
            rename(f"{a}_A" if a in input_names else a)
            for a in (strip_type_application(a, stream_names) for a in args)
        ]

        if op == "merge" and len(args) > 2:
            # TeSSLa's `merge` is variadic and left-biased (the leftmost stream with
            # an event wins). `mergeA` is binary, so fold right to keep that bias.
            expression = rendered[-1]
            for argument in reversed(rendered[:-1]):
                expression = f"mergeCoreA({argument}, {expression})"
            out.append(f"def {rename(name)}: EventsA[{element}] := {expression}")
            continue

        abstract = STREAM_OPS.get((op, len(args)))
        if abstract is None:
            raise SystemExit(
                f"no abstract counterpart for core operator {op}/{len(args)} "
                f"(in def {name}). Add it to STREAM_OPS and core_ops.tessla."
            )

        if not args:
            # `nil` is a value, not a call, and needs its element type spelled out.
            out.append(f"def {rename(name)}: EventsA[{element}] := {abstract}[{element}]")
            continue

        out.append(
            f"def {rename(name)}: EventsA[{element}] := {abstract}({', '.join(rendered)})"
        )

    out.append("")
    element_of = {name: element for name, element, _ in stream_defs}
    for stream, public in outputs:
        target = f"{stream}_A" if stream in input_names else stream
        out.append(f"out {rename(target)}.data as {public}")
        out.append(f"out {rename(target)}.defined as {public}_defined")
        if with_ignorance:
            element = element_of.get(stream, "Bool")
            fn = IGNORANCE_FN.get(element)
            if fn is None:
                raise SystemExit(f"no ignorance function for element type {element}")
            out.append(
                f"out normalizedIgnorance({rename(target)}, {fn}) as {public}_ignorance"
            )
    out.append("")

    unknown = {op for op in externs.values() if op in STREAM_EXTERN_NAMES} - {
        op for op, _ in STREAM_OPS
    }
    if unknown:
        raise SystemExit(f"unhandled stream operators: {sorted(unknown)}")

    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path, help="the .tessla specification to translate")
    parser.add_argument("-o", "--output", type=Path, help="where to write the abstract spec")
    parser.add_argument(
        "--print-core", action="store_true", help="dump the intermediate TeSSLa Core"
    )
    parser.add_argument(
        "--with-ignorance",
        action="store_true",
        help="also emit the paper's time-weighted ignorance metric per output",
    )
    args = parser.parse_args()

    spec = args.spec if args.spec.is_absolute() else REPO / args.spec
    core = run_compile_core(spec)
    if args.print_core:
        print(core)

    destination = None
    if args.output:
        destination = args.output if args.output.is_absolute() else REPO / args.output

    result = translate(
        spec.relative_to(REPO),
        core,
        destination.parent if destination else REPO,
        with_ignorance=args.with_ignorance,
    )

    if destination:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(result, encoding="utf-8")
        print(f"wrote {destination}")
    else:
        print(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())

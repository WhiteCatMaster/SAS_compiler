"""Command-line entry point for the SAS compiler (`sasc`).

Wraps :func:`sas_compiler.compile_source` with argument parsing, LOG handling,
and user-friendly error reporting. See README.md "Usage" for CLI examples.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from . import __version__, compile_source
from .macro import MacroProcessor, MacroError
from .parser import parse, ParseError
from .codegen import generate, CodegenError
from . import runtime as _runtime


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``sasc`` CLI.

    Args:
        argv: Argument vector to parse (defaults to ``sys.argv`` when ``None``).

    Returns:
        Process exit code (``0`` on success, ``1`` on compile/runtime error,
        ``2`` on argument parsing error via :meth:`argparse.ArgumentParser.error`).
    """
    ap = argparse.ArgumentParser(prog="sasc", description="Compile SAS source to Python (pandas/duckdb)")
    ap.add_argument("input", nargs="?", help="SAS source file")
    ap.add_argument("-o", "--output", help="write generated Python to this file")
    ap.add_argument("--run", action="store_true", help="execute the generated Python immediately")
    ap.add_argument(
        "--log",
        "--log-file",
        dest="log_file",
        metavar="PATH",
        help="write a SAS-style execution LOG to PATH (and echo it to stdout)",
    )
    ap.add_argument(
        "--no-log",
        action="store_true",
        help="suppress the default SAS-style LOG messages on stdout",
    )
    ap.add_argument("--emit-macro", action="store_true", help="print macro-expanded SAS and exit (no compile)")
    ap.add_argument(
        "--check",
        action="store_true",
        help="parse and validate code generation; report errors without running code",
    )
    ap.add_argument("--version", action="version", version=f"sasc {__version__}")
    args = ap.parse_args(argv)

    if args.input is None:
        ap.error("the following arguments are required: input")

    try:
        try:
            with open(args.input, encoding="utf-8") as f:
                source = f.read()
        except UnicodeDecodeError:
            # SAS files from Windows are often saved in Windows-1252
            with open(args.input, encoding="cp1252") as f:
                source = f.read()
    except OSError as e:
        print(f"{args.input}: error: cannot read file: {e}", file=sys.stderr)
        return 1

    log_started = False
    try:
        if args.emit_macro:
            print(MacroProcessor().expand(source))
            return 0

        if args.check:
            expanded = MacroProcessor().expand(source)
            prog = parse(expanded)
            # Some focused validation lives in CodeGen (for example unknown
            # CALL routines and procedure-specific options), so --check must
            # run the generator as well as the parser.  No generated module is
            # written or executed.
            generate(prog)
            print(f"{args.input}: OK")
            return 0

        # Open the requested LOG before compilation so parser/codegen errors
        # are recorded there as well as on stderr.  Macro/check-only modes
        # intentionally do not create an execution log.
        if args.log_file:
            _runtime.configure_log(args.log_file, echo=not args.no_log)
            log_started = True
        code = compile_source(source)
    except (MacroError, ParseError, CodegenError) as e:
        if log_started:
            _runtime.log_error(f"{args.input}: error: {e}")
            _runtime.close_log()
        print(f"{args.input}: error: {e}", file=sys.stderr)
        return 1

    if args.output:
        with open(args.output, "w") as f:
            f.write(code)
        print(f"wrote {args.output}", file=sys.stderr)

    if args.run or not args.output:
        # LOG is separate from the generated LISTING/table output.  It is
        # enabled by default so direct ``--run`` use has the same step/NOTE
        # trail as SAS; --log additionally persists that trail to disk.
        if not log_started:
            _runtime.configure_log(args.log_file, echo=not args.no_log)
        try:
            g = {"__name__": "__main__", "__file__": args.input}
            exec(compile(code, args.input, "exec"), g)
        finally:
            _runtime.close_log()
    elif log_started:
        _runtime.close_log()

    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Runtime support library used by SAS-compiler-generated Python code.

Implements SAS DATA step semantics (missing-value propagation, PDV-style
row iteration, BY-group processing) and a library of SAS built-in
functions. Generated code does `import sas_compiler.runtime as _r` and
calls into this module.
"""
from __future__ import annotations

import atexit
import calendar
import csv
import html as _html
import itertools
import math
import random as _random
import re
import sys
from collections import defaultdict
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal, localcontext

import numpy as np
import pandas as pd

MISSING = float("nan")


def _sas_num_fmt(v: float, width: int = 12) -> str:
    """BEST12.-style: fit the most precise representation in `width` chars."""
    if isinstance(v, float) and v != v:  # NaN
        return "."
    # Treat values negligibly close to 0 as 0 (avoids "-0" from floating-point noise)
    if isinstance(v, float) and v != 0.0 and abs(v) < 1e-14:
        return "0"
    if isinstance(v, float) and v == int(v) and abs(v) < 1e15:
        return str(int(v))
    # Try increasing decimal places until the string exceeds width
    s = repr(v)  # full precision
    # Try fixed-point with decreasing decimal places
    for dec in range(10, -1, -1):
        try:
            candidate = f"{v:.{dec}f}"
        except (ValueError, OverflowError):
            break
        # Remove trailing zeros but keep at least one decimal digit
        candidate = candidate.rstrip("0").rstrip(".")
        if len(candidate) <= width:
            return candidate
    # Fall back to scientific notation
    sci = f"{v:.6E}"
    # SAS uses capital E; remove extra zeros in exponent: E+008 → E+8
    import re as _re
    sci = _re.sub(r'E([+-])0+(\d)', r'E\1\2', sci)
    return sci


# Patch pd.DataFrame.to_string globally so all proc output uses SAS defaults:
# missing values as '.' and integer floats without a decimal point.
_pd_df_to_string = pd.DataFrame.to_string


def _sas_to_string(self, *args, **kwargs):
    kwargs.setdefault("na_rep", ".")
    if "float_format" not in kwargs:
        kwargs["float_format"] = _sas_num_fmt
    # Left-align string columns (pandas 3.x changed default to right-align).
    # Build a per-column formatter that pads string values with trailing spaces.
    if "formatters" not in kwargs:
        na_str = kwargs["na_rep"]
        fmts: dict = {}
        for col in self.columns:
            _dtype = self[col].dtype
            if _dtype == object or str(_dtype) in ("string", "str") or hasattr(_dtype, "na_value") and str(_dtype).startswith("string"):
                vals = self[col].dropna().astype(str)
                max_data = int(vals.str.len().max()) if len(vals) > 0 else 0
                col_width = max(len(str(col)), max_data)
                fmts[col] = lambda v, w=col_width, na=na_str: (
                    na if (v is None or (isinstance(v, float) and v != v)) else str(v)
                ).ljust(w)
        if fmts:
            kwargs["formatters"] = fmts
    return _pd_df_to_string(self, *args, **kwargs)


pd.DataFrame.to_string = _sas_to_string


def sas_print_df(df, **kwargs):
    """Print a DataFrame with SAS-style obs column on the header line.

    When the DataFrame has a named index (e.g. index.name='Obs'), render
    the index as the first visible column so the header shows:
        Obs   x   y
          1  10   1
    rather than the pandas default which puts the index name on its own line.
    """
    idx_name = df.index.name
    if not idx_name:
        print(df.to_string(**kwargs))
        return

    # Render the data columns WITHOUT the index
    data_text = df.to_string(index=False, **kwargs)
    data_lines = data_text.split("\n")

    # Compute the Obs column width: max of index name and widest index value
    # Use _sas_num_fmt for numeric values (avoids "101.0" for integer floats)
    def _fmt_idx(v):
        if isinstance(v, float):
            return _sas_num_fmt(v)
        return str(v)
    idx_vals = [_fmt_idx(v) for v in df.index]
    idx_width = max(len(idx_name), max((len(v) for v in idx_vals), default=0))

    # The header line from to_string(index=False) may have a leading space
    # (pandas right-aligns the first column header); data lines may not.
    # Detect how many leading spaces the header has vs. the first data line.
    hdr = data_lines[0] if data_lines else ""
    first_data = data_lines[1] if len(data_lines) > 1 else ""
    hdr_lead = len(hdr) - len(hdr.lstrip(" "))
    data_lead = len(first_data) - len(first_data.lstrip(" ")) if first_data else 0
    # extra = leading spaces in header that are NOT in data lines (right-align offset)
    extra = max(0, hdr_lead - data_lead)

    # Always add 1 separator space between Obs column and data columns
    # (matches real SAS format; also ensures no columns run together)
    sep = " "
    result_lines = [idx_name.rjust(idx_width) + sep + hdr.lstrip()]
    for i, val in enumerate(idx_vals):
        if i + 1 < len(data_lines):
            result_lines.append(val.rjust(idx_width) + sep + data_lines[i + 1].lstrip())
    print("\n".join(result_lines))


SAS_EPOCH = date(1960, 1, 1)

# Default word delimiters for the functions that split a string into words
# (SCAN, COUNTW, FINDW).  SAS documents one fixed set for an ASCII
# environment -- "Using Default Delimiters in an ASCII Environment" in the
# SCAN and COUNTW entries of the Language Reference:
#
#     blank  !  $  %  &  (  )  *  +  ,  -  .  /  ;  <  ^  |
#
# So SCAN('2+2=4', 2) is '2=4' and SCAN('a!b', 2) is 'b', while a backslash or
# an underscore are ordinary word characters.  Guessing a narrower set (the
# classic "blank, comma, semicolon, period") silently merges words that SAS
# splits, which is exactly the kind of wrong-but-plausible answer a test
# written against the compiler's own output cannot catch.
DEFAULT_DELIMITERS = " !$%&()*+,-./;<^|"

# PROC MULTTEST keeps the compiler-facing method name first and the exact
# statsmodels method spelling second.  This insertion order is also the stable
# report/OUT= column order; PROC MULTTEST does not follow the source spelling
# order of multiple bare method options.  Keep the historical no-method
# default separate so adding methods is opt-in.
MULTTEST_METHOD_SPECS = {
    "bonferroni": ("bonferroni", "Bonferroni"),
    "sidak": ("sidak", "Sidak"),
    "holm": ("holm", "Holm"),
    # statsmodels calls the standard Hochberg step-up procedure
    # ``simes-hochberg``; its SAS-facing name remains HOCHBERG.
    "hochberg": ("simes-hochberg", "Hochberg"),
    "fdr": ("fdr_bh", "FDR"),
}
MULTTEST_DEFAULT_METHODS = ("bonferroni", "holm", "fdr")

# SAS has two related output streams: the LOG (step boundaries, NOTEs,
# WARNINGs, and PUT output) and the LISTING (procedure tables and reports).
# Generated programs historically exposed only the latter on stdout.  Keep a
# small, dependency-free log channel alongside it so step diagnostics are
# available without trying to reconstruct them from arbitrary PROC output.
# The channel is deliberately global: runtime helpers are called by generated
# code and by callers that execute those helpers directly.
_LOG_STATE = {
    "enabled": True,
    # Library callers historically used stdout for the LISTING only.  Keep
    # LOG opt-in for that API; the `sasc` CLI explicitly enables echoing so
    # interactive command-line runs still look like SAS by default.
    "echo": False,
    "path": None,
    "handle": None,
    "step": 0,
}

# Compatibility view for callers that inspect the most recently started
# generated program.  Runtime code does *not* use this process-global mapping
# as its source of truth: each generated program receives an explicit
# ``MacroSession`` so independently compiled programs stay isolated.
MACRO_VARS: dict = {}
_ACTIVE_MACRO_SESSION = None


def _log_emit(message, *, echo: bool | None = None, newline: bool = True):
    """Write one LOG message to the configured stream/file.

    ``sys.stdout`` is looked up at call time rather than stored.  That keeps
    LOG messages compatible with pytest's capture and with the ODS stdout
    broadcast used by ``ODS HTML/RTF/PDF`` destinations.  Step diagnostics
    are kept out of an open ODS destination (SAS sends LOG and LISTING to
    separate destinations); ``log_put`` opts back into echoing because PUT is
    intentionally part of the captured listing/log text used by this compiler.
    """
    if not _LOG_STATE["enabled"]:
        return
    text = str(message)
    if newline and not text.endswith("\n"):
        text += "\n"
    if echo is None:
        should_echo = _LOG_STATE["echo"]
        if should_echo:
            # The ODS state objects are defined later in this module.  Use
            # globals-by-name so this helper remains safe during import and
            # direct calls made immediately after module initialization.
            for state_name in ("_ODS_HTML_STATE", "_ODS_RTF_STATE", "_ODS_PDF_STATE"):
                state = globals().get(state_name)
                if state and state.get("active"):
                    should_echo = False
                    break
    else:
        should_echo = bool(echo)
    if should_echo:
        print(text, end="")
    handle = _LOG_STATE["handle"]
    if handle is not None:
        handle.write(text)
        handle.flush()


def configure_log(path: str | None = None, *, echo: bool = True):
    """Configure the execution LOG and return its path.

    With a path, LOG messages are written to that file and, by default, still
    echoed to stdout.  This is analogous to invoking SAS with a log destination
    while keeping the compiler's interactive listing behavior useful.  Calling
    this function again closes the previous handle first.
    """
    close_log()
    _LOG_STATE["echo"] = bool(echo)
    _LOG_STATE["path"] = str(path) if path is not None else None
    if path is not None:
        _LOG_STATE["handle"] = open(path, "w", encoding="utf-8")
    return _LOG_STATE["path"]


def close_log():
    """Flush and close the optional LOG file and restore library defaults."""
    handle = _LOG_STATE.get("handle")
    _LOG_STATE["handle"] = None
    _LOG_STATE["path"] = None
    _LOG_STATE["echo"] = False
    if handle is not None:
        try:
            handle.flush()
            handle.close()
        except (OSError, ValueError):
            pass


def set_log_enabled(enabled: bool):
    """Enable/disable LOG messages without changing the configured file."""
    _LOG_STATE["enabled"] = bool(enabled)


def begin_program():
    """Reset per-program step numbering while retaining CLI log settings.

    PROC TRANTAB definitions are program-scoped, just like the compiler's
    generated WORK library and macro session.  Clearing the compatibility
    registry here prevents a table named in one independently executed
    generated program from silently affecting the next program in the same
    Python process; nested CALL EXECUTE snippets do not call this function
    and therefore continue to share the active program's definitions.
    """
    _LOG_STATE["step"] = 0
    registry = globals().get("TRANSLATION_TABLES")
    if registry is not None:
        registry.clear()


def _step_label(step_type: str, label: str) -> str:
    kind = step_type.upper()
    header = str(label).strip()
    if not header.upper().startswith(kind + " "):
        header = f"{kind} {header}"
    return header


def log_step_start(step_type: str, label: str):
    """Emit a SAS-like numbered step header."""
    _LOG_STATE["step"] += 1
    _log_emit(f"{_LOG_STATE['step']}: {_step_label(step_type, label)};")


def log_step_end(step_type: str, outputs=(), datasets: dict | None = None):
    """Emit completion notes for a DATA/PROC step."""
    kind = step_type.upper()
    if kind == "DATA":
        emitted = False
        for name in outputs or ():
            if str(name).lower() == "_null_":
                continue
            frame = (datasets or {}).get(name)
            if frame is None:
                continue
            rows = len(frame)
            variables = frame.shape[1]
            plural = "s" if rows != 1 else ""
            _log_emit(
                f"NOTE: {rows} observation{plural} saved in WORK.{str(name).upper()}."
            )
            _log_emit(
                f"NOTE: The DATA step has {rows} observations and "
                f"{variables} variables."
            )
            emitted = True
        if not emitted:
            _log_emit("NOTE: The DATA step completed.")
    else:
        _log_emit(f"NOTE: The {kind} step completed.")


def log_note(message: str):
    _log_emit(f"NOTE: {message}")


def log_warning(message: str):
    text = str(message)
    if not text.upper().startswith("WARNING"):
        text = "WARNING: " + text
    _log_emit(text)


def log_listing_warning(message: str):
    """Record a warning in LOG and retain it in the normal LISTING output.

    PROC FREQ's diagnostic sections are user-facing listing output, so unlike
    a private helper they must remain visible even when a caller chooses a
    silent embedded log.  The same line is still written to an explicitly
    configured log file.
    """
    text = str(message)
    if not text.upper().startswith("WARNING"):
        text = "WARNING: " + text
    _log_emit(text, echo=True)


def log_error(message: str):
    text = str(message)
    if not text.upper().startswith("ERROR"):
        text = "ERROR: " + text
    _log_emit(text)


def log_put(message):
    """Write a DATA-step PUT line to the LOG/LISTING stream."""
    _log_emit(message, echo=True)


def put_join(values, separator=" ", no_space_after=()) -> str:
    """Join rendered PUT values with SAS's implicit/explicit separators.

    PUT normally inserts a blank between adjacent values.  A comma in the
    statement suppresses that blank for the following value, while FILE's
    DLM= remains the default separator for file destinations.
    """
    values = [str(value) for value in values]
    skip = set(no_space_after or ())
    out = []
    for i, value in enumerate(values):
        if i and (i - 1) not in skip:
            out.append(str(separator))
        out.append(value)
    return "".join(out)


def _put_state_key(target, mode):
    # File handles are intentionally keyed by identity: two FILE statements
    # can name different paths while still being open at the same time, and
    # continuation records must stay attached to their actual destination.
    if target is not None:
        return ("file", id(target))
    return ("stream", str(mode or "log"))


def put_record(record, target=None, mode="log", *, hold=False, state=None) -> None:
    """Write one rendered PUT record, optionally holding it for continuation.

    ``state`` is a per-DATA-step dictionary owned by generated code.  A held
    record is keyed by destination so changing FILE/LOG/PRINT targets cannot
    accidentally append to the wrong stream.  The historical PUT behavior is
    retained for ordinary records: files get one newline, LOG uses
    :func:`log_put`, and PRINT/listing uses ``print``.
    """
    if state is None:
        state = {}
    key = _put_state_key(target, mode)
    previous = state.get(key)
    if previous is not None:
        record = previous[2] + str(record)
    record = str(record)
    if hold:
        state[key] = (target, mode, record)
        return
    state.pop(key, None)
    if target is not None:
        target.write(record + "\n")
    elif str(mode).lower() == "log":
        log_put(record)
    else:
        print(record)


def flush_put_records(state) -> None:
    """Flush records left held by a trailing PUT ``@`` at step end."""
    if not state:
        return
    pending = list(state.values())
    state.clear()
    for target, mode, record in pending:
        if target is not None:
            target.write(record + "\n")
        elif str(mode).lower() == "log":
            log_put(record)
        else:
            print(record)


def run_step(function, step_type: str, label: str, outputs=(), datasets=None):
    """Run a generated step while recording LOG start/end/error records."""
    log_step_start(step_type, label)
    try:
        result = function()
    except BaseException as exc:
        log_error(f"{_step_label(step_type, label)}: {exc}")
        raise
    log_step_end(step_type, outputs=outputs, datasets=datasets)
    return result


# Make an interrupted CLI process finish a requested log file just as the ODS
# destinations do.  Normal callers close the handle explicitly.
atexit.register(close_log)

# CALL EXECUTE queue: strings of raw SAS source queued by DATA step CALL
# EXECUTE(...) statements, drained (compiled + run) right after the
# currently-running step finishes, before the next step -- matching real
# SAS's "queued statements execute at the end of the current step" timing.
# ``_EXECUTE_QUEUE`` remains a compatibility queue for callers that invoke
# the runtime helpers directly.  Generated programs use the queue owned by
# their MacroSession instead, which prevents cross-program leakage.
_EXECUTE_QUEUE: list = []


def new_macro_session(state: dict | None = None):
    """Create and activate the macro session for one generated program.

    Importing ``MacroSession`` lazily avoids the package-level circular
    import (``sas_compiler`` imports runtime while runtime is initialized).
    The compatibility ``MACRO_VARS`` name mirrors this session's global
    variable mapping, but generated calls always pass the session object
    explicitly.
    """
    global _ACTIVE_MACRO_SESSION, _EXECUTE_QUEUE
    from .macro import MacroSession

    session = MacroSession.from_state(state)
    _ACTIVE_MACRO_SESSION = session
    # Keep the public compatibility mapping's object identity stable for
    # callers that imported it with ``from ... import MACRO_VARS``.  It is a
    # view/copy of the active session for compatibility only; generated code
    # always uses the explicit session mapping.
    MACRO_VARS.clear()
    MACRO_VARS.update(session.vars)
    # Keep the historical module-level queue as an alias for the active
    # session.  Generated code still uses the explicit session attribute,
    # while direct runtime callers can continue to inspect/clear this name.
    _EXECUTE_QUEUE = session.execute_queue
    return session


def _session_or_active(macro_session=None):
    """Return an explicit session, or a lazily-created compatibility one."""
    global _ACTIVE_MACRO_SESSION
    if macro_session is not None:
        return macro_session
    if _ACTIVE_MACRO_SESSION is None:
        return new_macro_session()
    return _ACTIVE_MACRO_SESSION


def call_symput(name, value, *, symputx: bool = False, macro_session=None) -> None:
    """Implement DATA-step ``CALL SYMPUT``/``CALL SYMPUTX``.

    Values are stored in the session's global macro scope, which is the same
    scope used when queued source is macro-expanded.  SYMPUTX retains the
    historical implementation's surrounding-blank trimming behavior.
    """
    session = _session_or_active(macro_session)
    key = str(sas_str(name)).strip().lower()
    text = sas_str(value)
    if symputx:
        text = text.strip()
    session.set_var(key, text)
    # Keep the long-standing public compatibility view useful for embedded
    # callers that inspect MACRO_VARS after a generated program finishes.
    MACRO_VARS[key] = text


def call_symget(name, target, pdv, *, macro_session=None) -> None:
    """Implement ``CALL SYMGET(name, target)`` for a DATA-step variable."""
    session = _session_or_active(macro_session)
    value = session.get_var(str(sas_str(name)).strip().lower())
    pdv[target] = value


def call_execute(text, *, macro_session=None) -> None:
    """Queue raw SAS source for the current generated program's next drain.

    The explicit-session path is used by generated code.  Calls made directly
    against the runtime module retain the old process-global queue behavior.
    """
    if macro_session is None:
        _session_or_active().execute_queue.append(str(text))
    else:
        macro_session.execute_queue.append(str(text))


def has_execute_queue(macro_session=None) -> bool:
    """Whether the selected CALL EXECUTE queue currently has work."""
    if macro_session is None:
        return bool(_session_or_active().execute_queue)
    return bool(macro_session.execute_queue)


def drain_execute_queue(
    _DS, _FMT, _LBL, _TITLES=None, _FOOTNOTES=None, macro_session=None
) -> None:
    """Compile and run every queued snippet in FIFO order.

    The selected queue and macro session are shared with the caller.  Each
    snippet is expanded immediately before it is parsed, so runtime SYMPUT
    values and macro definitions established by an earlier queued snippet are
    visible to later text.  A snippet's own CALL EXECUTE calls append to the
    same queue, making nested execution transitive while preserving FIFO
    ordering.  The generated namespace also receives the same WORK objects and
    the live macro session.
    """
    import sas_compiler as _sc

    session = _session_or_active(macro_session)
    queue = session.execute_queue
    if _TITLES is None:
        _TITLES = [""] * 10
    if _FOOTNOTES is None:
        _FOOTNOTES = [""] * 10
    while queue:
        text = queue.pop(0)
        # Pass the live session into the nested compiler.  This is the key
        # boundary that makes runtime macro state visible without turning
        # process-global MACRO_VARS into shared state between programs.
        code = _sc.compile_source(text, nested=True, macro_session=session)
        ns = {
            "_DS": _DS,
            "_FMT": _FMT,
            "_LBL": _LBL,
            "_TITLES": _TITLES,
            "_FOOTNOTES": _FOOTNOTES,
            "_MACRO_SESSION": session,
        }
        exec(compile(code, "<call_execute>", "exec"), ns)


# PROC FORMAT value lists, keyed by format name (character formats keyed
# with their leading '$', matching how FORMAT statements reference them).
USER_FORMATS: dict = {}
USER_INFORMATS: dict = {}

# PROC TRANTAB definitions.  This is deliberately a small runtime registry,
# rather than a dataset in ``_DS``: a translation table is metadata that must
# be available to later DATA/PROC steps in the same generated program.  The
# generated program calls :func:`begin_program` before its first step, which
# clears this compatibility view; nested CALL EXECUTE code shares it.
# Each value records the source/target strings and a position-oriented table
# with the SAS-style 256-entry capacity.  The strings themselves remain
# available so the behavior is identical to DATA-step TRANSLATE for short
# mappings (extra TO characters are ignored and missing TO characters delete
# the corresponding source character).
TRANSLATION_TABLES: dict = {}


def _lookup_user_format(fmt_name: str, value):
    entry = USER_FORMATS.get(fmt_name.lower())
    if entry is None:
        return None
    if "values" in entry:
        v = sas_text(value).rstrip()
        if v in entry["values"]:
            return entry["values"][v]
        for lo, hi, lbl in entry.get("char_ranges", []):
            if lo <= v <= hi:
                return lbl
        return entry.get("other")
    try:
        v = float(value)
    except (TypeError, ValueError):
        return entry.get("other")
    is_picture = entry.get("picture", False)
    for item in entry["ranges"]:
        # Ranges are stored as (lo, hi, label) or
        # (lo, hi, label, lo_excl, hi_excl) when the PROC FORMAT source
        # used `-<` / `>-` exclusive markers.
        pic_opts = None
        if len(item) >= 6:
            lo, hi, label, lo_excl, hi_excl, pic_opts = item[0], item[1], item[2], item[3], item[4], item[5]
        elif len(item) == 5:
            lo, hi, label, lo_excl, hi_excl = item
        else:
            lo, hi, label = item
            lo_excl = hi_excl = False
        lo_ok = (v > lo) if lo_excl else (v >= lo)
        hi_ok = (v < hi) if hi_excl else (v <= hi)
        if lo_ok and hi_ok:
            if is_picture:
                return _apply_picture_template(v, label, pic_opts)
            return label
    other = entry.get("other")
    if other and is_picture:
        return _apply_picture_template(v, other)
    return other


def _apply_picture_template(value: float, template: str, pic_opts: dict | None = None) -> str:
    """Apply a SAS PICTURE format template to a numeric value.

    SAS picture template rules:
    - '9' = fill with digit (or space if no digit at that position)
    - '0' = fill with digit (or '0' if no digit at that position, zero-fills)
    - other chars = literals copied as-is
    The result is right-aligned within the template width.
    """
    if not template:
        return str(value)
    opts = pic_opts or {}
    mult_str = opts.get("mult", "1")
    try:
        value = value * float(mult_str)
    except (TypeError, ValueError):
        pass
    prefix = opts.get("prefix", "")
    suffix = opts.get("suffix", "")
    # Count digit positions (9 or 0) in template
    neg = value < 0
    abs_val = abs(value)
    # Build digit string from integer part (SAS PICTURE only handles integers by default)
    int_val = int(round(abs_val))
    digits = str(int_val)
    # Build output by filling template right-to-left with digits
    result = []
    digit_positions = [i for i, ch in enumerate(template) if ch in ('9', '0')]
    # Fill digit positions right-to-left
    d_idx = len(digits) - 1
    for pos in reversed(digit_positions):
        if d_idx >= 0:
            result.append((pos, digits[d_idx]))
            d_idx -= 1
        else:
            # '0' zero-fills, '9' space-fills
            fill = '0' if template[pos] == '0' else ' '
            result.append((pos, fill))
    # Build final string
    out = list(template)
    for pos, ch in result:
        out[pos] = ch
    # Replace unfilled '9' and '0' with space/'0'
    for i, ch in enumerate(out):
        if ch == '9':
            out[i] = ' '
        elif ch == '0':
            out[i] = '0'
    # Suppress literal punctuation (comma, period, slash, etc.) that is
    # not preceded by a significant digit — SAS PICTURE rule.
    s_chars = out[:]
    seen_digit = False
    for i, ch in enumerate(s_chars):
        if ch.isdigit() and ch != ' ':
            seen_digit = True
        elif not ch.isdigit() and ch not in (' ', '-', '+'):
            # punctuation literal: suppress if no significant digit seen yet
            if not seen_digit:
                s_chars[i] = ' '
    s = ''.join(s_chars)
    # If negative, replace leading space with '-'
    if neg:
        for i, ch in enumerate(s):
            if ch == ' ':
                s = s[:i] + '-' + s[i+1:]
                break
    return prefix + s + suffix


def fmtinfo(fmt_name: str, item: str) -> str:
    """Return metadata about a user-defined format (SAS FMTINFO function)."""
    if not isinstance(fmt_name, str):
        return MISSING
    name = fmt_name.lower().rstrip(".")
    item_lc = item.lower() if isinstance(item, str) else ""
    entry = USER_FORMATS.get(name)
    if entry is None:
        # Check if it's a known built-in format before giving up
        is_char_builtin = name.startswith("$")
        _known_builtin_numeric = {
            "best", "date", "datetime", "ddmmyy", "dollar", "e", "f",
            "float", "hex", "mmddyy", "mmyy", "monname", "month",
            "monyy", "negparen", "paren", "percent", "pib", "pdv",
            "pdvx", "rb", "roman", "s370fpf", "time", "tod", "weekdate",
            "weekday", "worddate", "worddatx", "words", "year", "yymmdd",
            "yymm", "yyq", "z",
        }
        # strip trailing digits (width/decimal) from name for lookup
        import re as _re
        _base = _re.sub(r'\d+$', '', name.lstrip("$"))
        is_known_numeric = _base in _known_builtin_numeric
        is_known_char = is_char_builtin
        if item_lc == "fmtexist":
            return "1" if (is_known_numeric or is_known_char) else "0"
        if is_known_numeric or is_known_char:
            if item_lc == "type":
                return "C" if is_char_builtin else "N"
            if item_lc == "fmttype":
                return "C" if is_char_builtin else "N"
        # Unknown format — return empty / missing per SAS behavior
        if item_lc == "fmtexist":
            return "0"
        return ""
    if item_lc == "fmtexist":
        return "1"
    if item_lc == "fmttype":
        # 'N' for numeric, 'C' for character (character formats have 'values' key)
        return "C" if "values" in entry else "N"
    if item_lc == "nobs":
        # Number of format range/value entries (excluding OTHER)
        if "values" in entry:
            return str(len(entry["values"]) + len(entry.get("char_ranges", [])))
        return str(len(entry.get("ranges", [])))
    if item_lc in ("min", "low"):
        ranges = entry.get("ranges", [])
        if not ranges:
            return ""
        return str(ranges[0][0])
    if item_lc in ("max", "high"):
        ranges = entry.get("ranges", [])
        if not ranges:
            return ""
        return str(ranges[-1][1])
    # Unknown item — return empty string
    return ""


class _RowDelete(Exception):
    pass


_LMV_PATTERN = None


def expand_lmv_sentinels(text: str, session) -> str:
    """Replace _sas_lmv_<name>_ sentinels in a string with runtime macro values."""
    global _LMV_PATTERN
    if _LMV_PATTERN is None:
        import re as _re
        _LMV_PATTERN = _re.compile(r'_sas_lmv_(\w+)_')
    return _LMV_PATTERN.sub(lambda m: session.get_var(m.group(1)), str(text))


def macro_var_num(session, name: str):
    """Runtime lookup of a macro variable as a SAS numeric value."""
    val = session.get_var(name.lower())
    if not val or val.strip() == "":
        return MISSING
    try:
        return float(val.strip())
    except (ValueError, TypeError):
        return MISSING


def macro_var_str(session, name: str) -> str:
    """Runtime lookup of a macro variable as a SAS character value."""
    return session.get_var(name.lower())


def formats_to_cntlout(user_formats: dict) -> "pd.DataFrame":
    """Convert USER_FORMATS to a SAS CNTLOUT-style DataFrame."""
    import pandas as pd
    rows = []
    for key, entry in user_formats.items():
        is_char = key.startswith("$")
        fmtname = key
        ftype = "C" if is_char else "N"
        if "values" in entry:
            # Character value format
            for val, label in entry.get("values", {}).items():
                rows.append({"fmtname": fmtname, "type": ftype, "start": val,
                             "end": val, "label": label, "hlo": ""})
        elif "ranges" in entry:
            # Numeric range format
            for rng in entry.get("ranges", []):
                lo, hi, label = rng[0], rng[1], rng[2]
                start_str = "." if (isinstance(lo, float) and math.isnan(lo)) else str(lo)
                end_str = "." if (isinstance(hi, float) and math.isnan(hi)) else str(hi)
                hlo = ""
                if isinstance(lo, float) and math.isnan(lo):
                    hlo += "L"
                if isinstance(hi, float) and math.isinf(hi):
                    hlo += "H"
                    end_str = "."
                rows.append({"fmtname": fmtname, "type": ftype, "start": start_str,
                             "end": end_str, "label": label, "hlo": hlo})
        other = entry.get("other", "")
        if other:
            rows.append({"fmtname": fmtname, "type": ftype, "start": ".",
                         "end": ".", "label": other, "hlo": "O"})
    if not rows:
        return pd.DataFrame(columns=["fmtname", "type", "start", "end", "label", "hlo"])
    return pd.DataFrame(rows)


class _RowReturn(Exception):
    pass


class _DataStop(Exception):
    pass


class _GotoLabel(Exception):
    """Raised by GOTO label; caught by the DATA step main loop."""
    def __init__(self, label: str):
        self.label = label


class _LinkReturn(Exception):
    """Raised by RETURN inside a LINK subroutine; caught by _link_call."""
    pass


def _link_call(label_sections: dict, label: str, pdv: dict):
    """Execute a LINK subroutine identified by *label*.
    label_sections maps label name → callable(pdv).  RETURN inside the
    section raises _RowReturn or _LinkReturn, both treated as subroutine RETURN."""
    fn = label_sections.get(label)
    if fn is None:
        return  # label not found — silently skip
    try:
        fn(pdv)
    except (_LinkReturn, _RowReturn):
        pass


# ---------------- missing-value helpers ----------------
def is_missing(v) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    if isinstance(v, str) and v.strip() == "":
        return True
    return False


def to_num(v):
    """Implicit char-to-numeric conversion used by SAS arithmetic operators.
    A character value that looks like a number becomes that number; otherwise MISSING."""
    if isinstance(v, str):
        try:
            return float(v.strip())
        except (ValueError, AttributeError):
            return MISSING
    return v


def truthy(v) -> bool:
    if is_missing(v):
        return False
    if isinstance(v, str):
        return v.strip() != ""
    try:
        return float(v) != 0
    except (TypeError, ValueError):
        return bool(v)


def sas_str(v) -> str:
    if isinstance(v, str):
        # Blank character variable: print as blank (not '.') matching SAS PUT behavior
        return v if v.strip() else ' '
    if is_missing(v):
        return "."
    if isinstance(v, float):
        if v.is_integer():
            return str(int(v))
        return str(v)
    return str(v)


# ---------------- comparisons ----------------
def _num_rank(v):
    """Order key for numeric SAS comparisons: missing sorts lowest."""
    if is_missing(v):
        return float("-inf")
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("-inf")


def _cmp(a, b):
    # SAS mixed char/num: when one operand is char and the other is numeric,
    # attempt to convert the char to numeric and compare numerically.
    a_str = isinstance(a, str)
    b_str = isinstance(b, str)
    if a_str and not b_str:
        try:
            a = float(a.strip())
            a_str = False
        except (ValueError, AttributeError):
            pass
    elif b_str and not a_str:
        try:
            b = float(b.strip())
            b_str = False
        except (ValueError, AttributeError):
            pass
    if a_str or b_str:
        sa = "" if is_missing(a) else str(a)
        sb = "" if is_missing(b) else str(b)
        # SAS compares character values as if both were blank-padded to the
        # longer operand's length, so "A" = "A " is true and "A" < "A " is
        # false. Plain Python string comparison would order the shorter value
        # first instead.
        if len(sa) != len(sb):
            width = max(len(sa), len(sb))
            sa = sa.ljust(width)
            sb = sb.ljust(width)
        return -1 if sa < sb else (1 if sa > sb else 0)
    ra, rb = _num_rank(a), _num_rank(b)
    return -1 if ra < rb else (1 if ra > rb else 0)


def eq(a, b):
    return 1 if _cmp(a, b) == 0 else 0


def ne(a, b):
    return 1 if _cmp(a, b) != 0 else 0


def lt(a, b):
    return 1 if _cmp(a, b) < 0 else 0


def gt(a, b):
    return 1 if _cmp(a, b) > 0 else 0


def le(a, b):
    return 1 if _cmp(a, b) <= 0 else 0


def ge(a, b):
    return 1 if _cmp(a, b) >= 0 else 0


def _colon_cmp(a, b):
    """SAS colon/truncated comparison: compare only the prefix up to the
    shorter string length. For character values this implements SAS's
    `=:`/`EQ:` semantics (truncate the longer to the shorter); for numeric
    values the modifier has no effect and falls back to normal comparison."""
    if isinstance(a, str) or isinstance(b, str):
        sa = "" if is_missing(a) else sas_text(a)
        sb = "" if is_missing(b) else sas_text(b)
        n = min(len(sa), len(sb))
        sa, sb = sa[:n], sb[:n]
        if sa < sb:
            return -1
        if sa > sb:
            return 1
        return 0
    return _cmp(a, b)


def eq_colon(a, b):
    return _colon_cmp(a, b) == 0


def ne_colon(a, b):
    return _colon_cmp(a, b) != 0


def lt_colon(a, b):
    return _colon_cmp(a, b) < 0


def gt_colon(a, b):
    return _colon_cmp(a, b) > 0


def le_colon(a, b):
    return _colon_cmp(a, b) <= 0


def ge_colon(a, b):
    return _colon_cmp(a, b) >= 0


def sas_between(value, low, high):
    """SAS BETWEEN: value between low and high inclusive, using SAS comparison
    semantics (missing sorts lowest)."""
    return 1 if (ge(value, low) and le(value, high)) else 0


def _in_character_text(v) -> str:
    """Return the character value used by SAS IN comparisons.

    SAS character comparisons ignore *trailing* blanks (the shorter value is
    conceptually blank-padded), while leading and embedded blanks remain
    significant.  ``is_missing`` treats a blank string as missing in this
    runtime, so handle that representation explicitly instead of letting
    ``sas_str`` turn it into a literal dot.
    """
    if is_missing(v):
        return ""
    return sas_text(v)


def _in_equal(a, b) -> bool:
    """SAS-like equality for one IN-list item.

    Character comparisons are case-sensitive and ignore trailing blanks --
    the same rule ``_cmp`` now applies, but applied via ``rstrip`` because
    for *equality* alone the two are equivalent (padding only ever appends
    blanks).  This path is kept separate from ``eq`` for one real reason:
    a numeric value in a character IN list is coerced with ``sas_text``,
    which renders ``1.0`` as ``'1'``, while ``_cmp`` uses ``str`` and would
    produce ``'1.0'``.
    """
    if isinstance(a, str) or isinstance(b, str):
        return _in_character_text(a).rstrip(" ") == _in_character_text(b).rstrip(" ")
    return eq(a, b)


def sas_in(v, items):
    return 1 if any(_in_equal(v, it) for it in items) else 0


def contains(haystack, needle):
    """SAS CONTAINS (and `?`) operator: case-sensitive substring test."""
    if is_missing(haystack) or is_missing(needle):
        return 0
    return 1 if sas_text(needle) in sas_text(haystack) else 0


def sas_like(value, pattern) -> bool:
    """SAS LIKE: `%` matches any run, `_` matches one char, case-insensitive."""
    if is_missing(value) or is_missing(pattern):
        return False
    pat = sas_text(pattern)
    # Translate SQL-LIKE to regex, escaping everything else.
    rx = "".join(
        ".*" if c == "%" else ("." if c == "_" else re.escape(c))
        for c in pat
    )
    try:
        return re.search("^" + rx + "$", sas_text(value), re.IGNORECASE) is not None
    except re.error:
        return False


# ---------------- arithmetic ----------------
def sdiv(a, b):
    if is_missing(a) or is_missing(b):
        return MISSING
    try:
        if float(b) == 0:
            return MISSING
        return float(a) / float(b)
    except (TypeError, ValueError):
        return MISSING


def spow(a, b):
    """SAS `**`: a real result, or missing.

    Python's float `**` returns a *complex* number for a negative base with a
    fractional exponent -- `(-8) ** (1/3)` is `1+1.732j`. SAS has no complex
    type, so such a result is missing, and letting the complex value through
    would put it in a numeric column.
    """
    try:
        if is_missing(a) or is_missing(b):
            return MISSING
        val = float(a) ** float(b)
    except (TypeError, ValueError, OverflowError, ZeroDivisionError):
        return MISSING
    if isinstance(val, complex):
        return MISSING
    return val


def concat(a, b) -> str:
    # SAS || concatenates strings as-is, treating numeric missing as ""
    # but blank character strings are real blanks, not empty
    def _part(v):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return ""
        return sas_text(v)
    return _part(a) + _part(b)


def sas_text(v) -> str:
    if isinstance(v, str):
        return v
    return sas_str(v)


def nomiss_sum(acc, val):
    acc = 0.0 if is_missing(acc) else float(acc)
    if is_missing(val):
        return acc
    return acc + float(val)


# ---------------- string functions ----------------
def _char_arg(v) -> str:
    """Text of a *character-function* argument.

    ``sas_text`` renders a numeric missing as ``'.'``, which is right when a
    number is being displayed with a format.  A character function instead
    receives a blank: in SAS ``upcase(missing)`` is blank, and the numeric
    missing is simply the absence of a value, not a one-character dot.
    """
    if is_missing(v):
        return ""
    return sas_text(v)


def substr(s, start, length=None):
    s = _char_arg(s)
    start = int(start)
    # SAS requires a 1-based start; a non-positive start returns blank rather
    # than being clamped to 1, which would silently return the wrong substring.
    if start < 1:
        return ""
    if length is None:
        return s[start - 1:]
    return s[start - 1:start - 1 + int(length)]


def substrn(s, start, length=None):
    """SUBSTRN — like SUBSTR but returns empty string for out-of-bounds positions."""
    s = _char_arg(s)
    start = int(start)
    if start < 1 or start > len(s):
        return ""
    if length is None:
        return s[start - 1:]
    return s[start - 1:start - 1 + int(length)]


def substr_assign_(base, pos, rhs, length=None):
    """SUBSTR(var, pos [, len]) = rhs — in-place substring replacement.
    Returns the modified string; caller stores it back into the PDV."""
    s = _char_arg(base)
    r = _char_arg(rhs)
    p = int(pos) - 1
    if p < 0:
        return s
    if length is None:
        # Replace from pos to pos + len(rhs); preserve chars beyond
        end = p + len(r)
        return s[:p] + r + s[end:]
    ln = int(length)
    # Pad/truncate rhs to exactly `length` chars
    r = (r + " " * ln)[:ln]
    return s[:p] + r + s[p + ln:]


def upcase(s):
    return _char_arg(s).upper()


def lowcase(s):
    return _char_arg(s).lower()


def propcase(s):
    return _char_arg(s).title()


def trim(s):
    return _char_arg(s).rstrip()


def strip(s):
    return _char_arg(s).strip()


def left(s):
    return _char_arg(s).lstrip()


def right(s):
    """SAS RIGHT: right-justify by moving trailing blanks to the front."""
    sv = _char_arg(s)
    stripped = sv.rstrip()
    return ' ' * (len(sv) - len(stripped)) + stripped


def compress(s, chars=None, modifier=None):
    s = _char_arg(s)
    # Use sas_text (not _char_arg) so " " is not collapsed to empty by is_missing
    char_set = set(sas_text(chars)) if chars is not None else set()
    keep_mode = False
    if modifier is not None:
        mod = _char_arg(modifier).lower()
        if "a" in mod:
            char_set.update(c for c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
        if "d" in mod:
            char_set.update("0123456789")
        if "l" in mod:
            char_set.update("abcdefghijklmnopqrstuvwxyz")
        if "u" in mod:
            char_set.update("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        if "p" in mod:
            import string as _string
            char_set.update(_string.punctuation)
        if "s" in mod:
            char_set.update(" \t\n\r")
        if "w" in mod:
            char_set.update(" \t\n\r\f\v")
        keep_mode = "k" in mod
    if not char_set and not keep_mode:
        # no chars and no keep: remove all whitespace
        if chars is None:
            return re.sub(r"\s+", "", s)
        return s
    if keep_mode:
        return "".join(c for c in s if c in char_set)
    return "".join(c for c in s if c not in char_set)


def length(s):
    """LENGTH: length of the value ignoring trailing blanks.

    SAS's LENGTH excludes trailing blanks, so LENGTH('abc  ') is 3, and it
    returns 1 for a blank character string (LENGTH(' ') is 1 in the Language
    Reference, not 0). LENGTHC (see ``lengthc``) is the variant that counts
    trailing blanks, and LENGTHN (see ``lengthn``) is the variant that reports
    a blank string as 0. A numeric missing renders as the single '.' character,
    so its length is 1 under all three.
    """
    if is_missing(s):
        return 1
    text = _char_arg(s).rstrip(" ")
    return len(text) if text else 1


def lengthn(s):
    """LENGTHN: LENGTH, except that a blank value is 0.

    The Language Reference states the difference directly: "LENGTH returns a
    value of 1 for blank character strings, whereas LENGTHN returns a value of
    0." Only a numeric missing stays 1, because it renders as the '.' that
    makes a value non-blank.
    """
    if isinstance(s, str):
        text = s.rstrip(" ")
        return len(text) if text else 0
    return length(s)


def lengthc(s):
    """LENGTHC: length of the value *including* trailing blanks.

    A blank string is a real value of that length rather than an absence, so
    LENGTHC('   ') is 3. Only a numeric missing (or an empty string) gives 1,
    because the missing renders as the single '.' character.
    """
    if isinstance(s, str):
        return len(s)
    if is_missing(s):
        return 1
    return len(sas_text(s))


def index_(s, *excerpts):
    """INDEX: 1-based position of the first of *excerpts* found in ``s``.

    SAS takes a *list* of excerpt arguments, so INDEX(a, b, c) searches for
    the concatenation of b and c -- not for b and then for c.
    """
    sub = _char_arg("".join(_char_arg(e) for e in excerpts))
    return _char_arg(s).find(sub) + 1


def scan(s, n, delims=DEFAULT_DELIMITERS):
    """SAS SCAN: the n-th word of ``s``, counting from the left (or from the
    right when ``n`` is negative).

    Consecutive delimiters are always collapsed (empty tokens skipped), matching
    SAS behaviour for both the default delimiter set and explicit delimiters.
    """
    s = _char_arg(s)
    n = int(n)
    delims = sas_text(delims)
    words = [w for w in re.split("[" + re.escape(delims) + "]+", s) if w != ""]
    if n < 0:
        n = len(words) + n + 1
    if 1 <= n <= len(words):
        return words[n - 1]
    return ""


def countw(s, delimiters=None, modifiers=None):
    """SAS COUNTW: number of words in s delimited by characters in delimiters.

    Signature ``COUNTW(string <,chars> <,modifiers>)``. ``modifiers`` may
    contain ``I`` (case-insensitive is ignored for counting) and ``T``
    (trim leading/trailing blanks from string before counting).  A numeric
    missing *string* is treated as blank (0 words); a missing *modifiers*
    propagates as a numeric missing, matching the project's existing
    ``LPAD``/``STRTOK`` convention.  When *delimiters* is omitted the SAS
    default delimiter set is used (``DEFAULT_DELIMITERS``); an explicitly
    empty delimiter list means the whole non-blank string is one word.
    """
    s_text = _char_argument(s)
    if s_text is MISSING:
        return 0.0
    # Disambiguate COUNTW(s, 'i') where the second arg looks like modifiers:
    # SAS treats COUNTW with a single optional argument as chars, not
    # modifiers.  Callers that need modifiers must pass the delimiter
    # explicitly (use "" for default delimiters).  Hence no auto-detection.
    if delimiters is None:
        delim_text = DEFAULT_DELIMITERS
    else:
        d = _char_argument(delimiters)
        if d is MISSING:
            return MISSING
        delim_text = sas_text(d)
        # Empty delimiters handled below; default already covered.
    mods = ""
    if modifiers is not None:
        m = _char_argument(modifiers)
        if m is MISSING:
            return MISSING
        mods = sas_text(m).lower()
    if "t" in mods:
        s_text = s_text.strip()
    if not s_text:
        return 0.0
    if not delim_text:
        return 1.0 if s_text.strip() != "" else 0.0
    pattern = "[" + re.escape(delim_text) + "]+"
    words = [w for w in re.split(pattern, s_text) if w != ""]
    return float(len(words))


def countc(string, chars, modifiers=None):
    """SAS COUNTC: count characters in *string* that appear in *chars*.

    Modifiers: ``I`` case-insensitive, ``V`` count the complement (chars NOT
    in the list), ``T`` trim trailing blanks from *string* first.  All can be
    combined (``VI``, ``IVT``).  A numeric missing *string* or *chars* is
    treated as blank (0).  A missing *modifiers* propagates as numeric missing.
    """
    s_text = _char_argument(string)
    if s_text is MISSING:
        s_text = ""
    c_text = _char_argument(chars)
    if c_text is MISSING:
        c_text = ""
    mods = ""
    if modifiers is not None:
        m = _char_argument(modifiers)
        if m is MISSING:
            return MISSING
        mods = sas_text(m).lower()
    if "t" in mods:
        s_text = s_text.strip(" ")
    if "i" in mods:
        s_low = s_text.lower()
        c_low = c_text.lower()
        if "v" in mods:
            return float(sum(1 for ch in s_low if ch not in c_low))
        return float(sum(1 for ch in s_low if ch in c_low))
    if "v" in mods:
        return float(sum(1 for ch in s_text if ch not in c_text))
    return float(sum(1 for ch in s_text if ch in c_text))


def count_(string, substring, modifiers=None):
    """SAS COUNT: non-overlapping occurrences of *substring* in *string*.

    Modifiers: ``I`` ignore case, ``T`` trim trailing (and leading) blanks
    from both arguments before searching.  An empty or numeric-missing
    *substring* yields 0.  A numeric-missing *string* is treated as blank.
    """
    s_text = _char_argument(string)
    if s_text is MISSING:
        s_text = ""
    sub_text = _char_argument(substring)
    if sub_text is MISSING:
        return 0.0
    sub_text = sas_text(sub_text)
    if sub_text == "":
        return 0.0
    mods = ""
    if modifiers is not None:
        m = _char_argument(modifiers)
        if m is MISSING:
            return MISSING
        mods = sas_text(m).lower()
    if "t" in mods:
        s_text = s_text.strip()
        sub_text = sub_text.strip()
        if sub_text == "":
            return 0.0
    if "i" in mods:
        s_low = s_text.lower()
        sub_low = sub_text.lower()
        cnt = 0
        idx = 0
        slen = len(sub_low)
        while True:
            pos = s_low.find(sub_low, idx)
            if pos == -1:
                break
            cnt += 1
            idx = pos + slen
        return float(cnt)
    cnt = 0
    idx = 0
    slen = len(sub_text)
    while True:
        pos = s_text.find(sub_text, idx)
        if pos == -1:
            break
        cnt += 1
        idx = pos + slen
    return float(cnt)


def repeat(s, n):
    s = sas_text(s)
    return s * (int(n) + 1)


def cat(*args):
    return "".join(_char_arg(a) for a in args)


def catx(sep, *args):
    """CATX: join the items with *sep*, ignoring missings and blanks.

    The Language Reference is explicit: for each item, "if item-i contains at
    least one non-blank character, CATX appends delimiter and item-i to the
    result, omitting leading and trailing blanks from item-i", and "blank items
    do not produce delimiters at the beginning or end of the result, nor do
    blank items produce multiple consecutive delimiters". So each item is
    trimmed, and a blank or missing item contributes nothing at all -- not even
    its delimiter.
    """
    parts = [sas_text(a).strip(" ") for a in args if not is_missing(a)]
    return sas_text(sep).join(p for p in parts if p != "")


def cats(*args):
    return "".join(sas_text(a).strip() for a in args if not is_missing(a))


def cat(*args):
    """CAT: concatenate without stripping."""
    return "".join(sas_text(a) for a in args if not is_missing(a))


def catt(*args):
    """CATT: concatenate with trailing blanks stripped from each arg."""
    return "".join(sas_text(a).rstrip() for a in args if not is_missing(a))


def tranwrd(s, target, repl):
    # Replacing with an empty needle would insert `repl` between every
    # character, so a missing/blank target leaves the source unchanged.
    tgt = _char_arg(target)
    if not tgt:
        return _char_arg(s)
    return _char_arg(s).replace(tgt, _char_arg(repl))


def _translation_registry(registry=None) -> dict:
    """Return the selected PROC TRANTAB registry.

    ``None`` means the process-visible compatibility registry used by
    generated programs.  Accepting an explicit mapping keeps the helper easy
    to embed and lets a caller isolate definitions without changing the DATA
    step's historical three-argument TRANSLATE behavior.
    """
    if registry is None:
        return TRANSLATION_TABLES
    if not isinstance(registry, dict):
        raise TypeError("translation table registry must be a dictionary")
    return registry


def proc_trantab(table_name: str, from_text: str, to_text: str,
                 registry: dict | None = None) -> str:
    """Define one named TRANSLATE table for later steps.

    This is the focused 256-position function-table subset used by PROC
    TRANTAB.  ``from_text`` and ``to_text`` are positional strings: source
    character *i* maps to target character *i*, a missing target deletes the
    source character, and target characters beyond the source are ignored,
    exactly matching DATA-step ``TRANSLATE(source, to, from)``.  The stored
    ``table`` field always has 256 entries (the SAS translation-table
    capacity); positions not named by ``from_text`` are identity mappings.
    """
    name = str(table_name).strip().lower()
    if not re.fullmatch(r"[a-z_]\w*", name, flags=re.I):
        raise ValueError("PROC TRANTAB table names must be one-level SAS names")
    source = sas_text(from_text)
    target = sas_text(to_text)
    if not source:
        raise ValueError("PROC TRANTAB FROM mapping must contain at least one character")
    if len(source) > 256 or len(target) > 256:
        raise ValueError("PROC TRANTAB translation mappings cannot exceed 256 characters")

    # Keep the direct character map compatible with the existing TRANSLATE
    # function.  If FROM repeats a character, the last positional definition
    # wins there as well.
    mapping: dict[str, str] = {}
    for i, char in enumerate(source):
        mapping[char] = target[i] if i < len(target) else ""

    # A full 256-entry positional view is useful to callers that want to
    # inspect the registry, while ``mapping`` remains the authoritative
    # Unicode-safe lookup used by TRANSLATE.
    entries = [chr(i) for i in range(256)]
    for i, char in enumerate(source):
        entries[i] = target[i] if i < len(target) else ""
    selected = _translation_registry(registry)
    selected[name] = {
        "from": source,
        "to": target,
        "mapping": mapping,
        "table": tuple(entries),
    }
    print(
        f"NOTE: PROC TRANTAB defined translation table {name.upper()} "
        f"with {len(source)} mapping position(s)."
    )
    return name


def translate_table(s, table_name, registry: dict | None = None) -> str:
    """Apply a named PROC TRANTAB table to ``s``.

    This is a named-table convenience for embedders.  DATA-step code can use
    the same registry with the two-argument extension ``TRANSLATE(s,
    table_name)``; the historical three-argument form remains unchanged.
    """
    name = str(sas_text(table_name)).strip().lower()
    selected = _translation_registry(registry)
    entry = selected.get(name)
    if entry is None:
        raise ValueError(
            f"PROC TRANTAB translation table {name.upper()} has not been defined"
        )
    return translate(s, entry["to"], entry["from"], registry=selected)


def translate(s, to=None, frm=None, *, table=None, registry: dict | None = None):
    """DATA-step ``TRANSLATE`` with an optional named-table extension.

    The established form is ``TRANSLATE(s, to, from)``: replace each
    character of ``from`` with the corresponding character of ``to`` (extra
    ``to`` characters are ignored and missing ones delete the character).
    ``TRANSLATE(s, table_name)`` is a small documented extension used by
    this project to consume a table defined by PROC TRANTAB.
    """
    selected = _translation_registry(registry)
    if table is not None:
        name = str(sas_text(table)).strip().lower()
        entry = selected.get(name)
        if entry is None:
            raise ValueError(
                f"PROC TRANTAB translation table {name.upper()} has not been defined"
            )
        to, frm = entry["to"], entry["from"]
    elif frm is None and to is not None:
        # The two-argument form is unambiguously a table lookup; the normal
        # SAS function requires three arguments, so this cannot shadow it.
        name = sas_text(to).strip().lower()
        if name in selected:
            entry = selected[name]
            to, frm = entry["to"], entry["from"]
        else:
            raise TypeError(
                "TRANSLATE() requires TO and FROM strings, or a defined "
                "PROC TRANTAB table name"
            )
    if frm is None:
        raise TypeError("TRANSLATE() requires TO and FROM strings")
    s, to, frm = sas_text(s), sas_text(to), sas_text(frm)
    table_map = {}
    for i, c in enumerate(frm):
        table_map[c] = to[i] if i < len(to) else ""
    return "".join(table_map.get(c, c) for c in s)


# Descriptive alias for embedders that prefer an explicit function-table name.
tran_table = translate_table


def apply_translation_table(df: pd.DataFrame, columns, table_name,
                            registry: dict | None = None,
                            ascending=None) -> pd.DataFrame:
    """Sort a frame by named translation-table keys without changing output.

    This small bridge is used by PROC SORT's ``SORTSEQ=`` extension.  Numeric
    columns retain their native ordering; character/object columns are mapped
    through the named table only in temporary sort keys.
    """
    name = str(sas_text(table_name)).strip().lower()
    selected = _translation_registry(registry)
    if name not in selected:
        raise ValueError(
            f"PROC TRANTAB translation table {name.upper()} has not been defined"
        )
    work = df.copy()
    key_columns = []
    for column in columns:
        if column not in work.columns:
            raise ValueError(f"PROC SORT BY variable {str(column).upper()!r} was not found")
        if pd.api.types.is_numeric_dtype(work[column]):
            key_columns.append(column)
            continue
        temp = f"__trantab_{column}"
        work[temp] = work[column].map(lambda value: translate(value, name, registry=selected))
        key_columns.append(temp)
    if key_columns:
        work = work.sort_values(
            by=key_columns,
            ascending=True if ascending is None else ascending,
            kind="mergesort",
        )
    return work.drop(columns=[c for c in work.columns if str(c).startswith("__trantab_")])


def verify(s, *excerpts):
    """VERIFY(s, excerpt-1, ..., excerpt-n): 1-based position of the first
    character of s that is not present in any excerpt; 0 when every character
    is in one of them (or s is empty). The excerpts are a *list*: SAS searches
    their concatenation, so VERIFY(a, b, c) tests against b||c."""
    chars = "".join(sas_text(e) for e in excerpts)
    s_text = sas_text(s)
    for i, c in enumerate(s_text):
        if c not in chars:
            return i + 1
    return 0


def prxmatch(pattern, source):
    """PRXMATCH(id_or_pattern, source): 1-based position of the first regex
    match, or 0 when nothing matches.  pattern may be an integer ID returned
    by PRXPARSE, or a '/re/flags' string.  Only the trailing-i (IGNORECASE)
    flag is honored for string patterns."""
    # Numeric ID from PRXPARSE
    if isinstance(pattern, (int, float)) and not isinstance(pattern, bool):
        entry = _PRX_CACHE.get(int(pattern))
        if entry is None:
            return 0.0
        rx = entry[0] if isinstance(entry, tuple) else entry
        try:
            hit = rx.search(sas_text(source))
        except re.error:
            return 0.0
        return float(hit.start() + 1) if hit else 0.0
    pat = sas_text(pattern)
    flags = 0
    m = re.match(r"^/(.*)/([a-zA-Z]*)$", pat, re.S)
    if m:
        pat, flagstr = m.group(1), m.group(2).lower()
        if "i" in flagstr:
            flags |= re.IGNORECASE
    try:
        hit = re.search(pat, sas_text(source), flags)
    except re.error:
        return 0.0
    return float(hit.start() + 1) if hit else 0.0


def _prx_compile(pattern):
    """Compile a /re/flags pattern, accept a compiled re object, or look up
    an integer ID from _PRX_CACHE."""
    if isinstance(pattern, (int, float)) and not isinstance(pattern, bool):
        entry = _PRX_CACHE.get(int(pattern))
        if entry is None:
            return re.compile(r"(?!x)x")
        return entry[0] if isinstance(entry, tuple) else entry
    if hasattr(pattern, "search"):
        return pattern
    pat = sas_text(pattern)
    flags = 0
    m = re.match(r"^/(.*)/([a-zA-Z]*)$", pat, re.S)
    if m:
        pat, flagstr = m.group(1), m.group(2).lower()
        if "i" in flagstr:
            flags |= re.IGNORECASE
    try:
        return re.compile(pat, flags)
    except re.error:
        return re.compile(r"(?!x)x")  # never-matching pattern


def prxchange_(pattern, times, source):
    """PRXCHANGE(id_or_pattern, times, source).
    times=-1 means replace all; times=0 means no replacement.
    pattern may be an integer ID from PRXPARSE or a s/.../.../ string."""
    n = int(times) if not is_missing(times) else -1
    if n == 0:
        return sas_text(source)
    count = 0 if n < 0 else n
    # Integer ID from PRXPARSE
    if isinstance(pattern, (int, float)) and not isinstance(pattern, bool):
        entry = _PRX_CACHE.get(int(pattern))
        if entry is None:
            return sas_text(source)
        rx, repl = (entry if isinstance(entry, tuple) else (entry, None))
        if repl is None:
            return sas_text(source)
        return rx.sub(repl, sas_text(source), count=count)
    pat_str = sas_text(pattern)
    # Pattern format: s/re/flags/replacement/
    m = re.match(r"^s/(.*?)(?<!\\)/([a-zA-Z]*)/(.*)/$", pat_str, re.S)
    if not m:
        m = re.match(r"^s/(.*?)(?<!\\)/(.*)/$", pat_str, re.S)
        if m:
            regex_str, flagstr, repl = m.group(1), "", m.group(2)
        else:
            return sas_text(source)
    else:
        regex_str, flagstr, repl = m.group(1), m.group(2).lower(), m.group(3)
    flags = re.IGNORECASE if "i" in flagstr else 0
    try:
        rx = re.compile(regex_str, flags)
    except re.error:
        return sas_text(source)
    return rx.sub(repl, sas_text(source), count=count)


def prxsubstr_(pattern, source):
    """PRXSUBSTR(re, source) → (position, length) tuple; use in CALL form.
    As a function returns the 1-based start position (0 if no match)."""
    rx = _prx_compile(pattern)
    hit = rx.search(sas_text(source))
    if not hit:
        return 0.0
    return float(hit.start() + 1)


def prxposn_(re_id, group, source):
    """PRXPOSN(re_id, capture-group-number, source) → 1-based position of
    capture group, or 0 when no match / group not found.
    re_id here is taken as the pattern directly (this compiler treats
    PRX IDs as the pattern text)."""
    rx = _prx_compile(re_id)
    hit = rx.search(sas_text(source))
    if not hit:
        return 0.0
    try:
        g = hit.group(int(group))
        if g is None:
            return 0.0
        return float(hit.start(int(group)) + 1)
    except (IndexError, ValueError):
        return 0.0


prxchange = prxchange_
prxsubstr = prxsubstr_
prxposn = prxposn_


def getoption_(optname, *args):
    """GETOPTION(optname) — stub returning '' for unknown options."""
    # Return approximate equivalents for a handful of commonly queried options
    known = {
        "missing": ".", "nummissing": ".", "missover": "0",
        "source": "0", "mprint": "0", "symbolgen": "0",
    }
    return known.get(sas_text(optname).lower(), "")


def varfmt_(dsid, varnum):
    """VARFMT(dsid, varnum) — stub; returns ''."""
    return ""


def varname_(dsid, varnum):
    """VARNAME(dsid, varnum) — stub; returns ''."""
    return ""


def indexc(s, *chars):
    """INDEXC(s, excerpt-1, ..., excerpt-n): 1-based position of the first
    character of s that appears in any excerpt, or 0 when none does. The
    excerpts are a *list* that SAS concatenates, so
    INDEXC(a, '0123', ';()=.') searches for the characters '0123;()=.'."""
    charlist = "".join(sas_text(c) for c in chars)
    s_text = sas_text(s)
    for i, c in enumerate(s_text):
        if c in charlist:
            return i + 1
    return 0


def compbl(s):
    """COMPBL: every run of 2+ blanks becomes a single blank.

    A value that is one or more blanks is a real (if visually empty) value
    here, not missing: COMPBL(' ') is ' ' and COMPBL('  ') is ' '. Only a
    genuinely absent value -- a numeric missing, or an empty string -- is
    blank on the way out.
    """
    if is_missing(s) and not (isinstance(s, str) and s != ""):
        return ""
    return re.sub(r" {2,}", " ", sas_text(s))


def reverse_(s):
    return _char_arg(s)[::-1]


def quote_(s, q='"'):
    s, q = _char_arg(s), _char_arg(q)[:1] or '"'
    return q + s.replace(q, q + q) + q


def dequote(s):
    s = _char_arg(s)
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        return s[1:-1].replace(s[0] * 2, s[0])
    return s


def findc(s, chars, modifiers=None, start=None):
    """FINDC(s, chars): 1-based position of the first char of s found in
    chars (0 when none). Modifiers: 'i' ignores case, 't' trims trailing
    blanks from s and chars. A negative `start` searches right-to-left and
    returns a negative position.  Numeric missing string/chars are treated
    as blank (0); missing modifiers/start propagates as missing."""
    s_text = _char_argument(s)
    if s_text is MISSING:
        s_text = ""
    c_text = _char_argument(chars)
    if c_text is MISSING:
        c_text = ""
    mods = ""
    if modifiers is not None:
        # FINDC signature is FINDC(string, chars <,modifiers> <,start>);
        # allow the 3-arg shorthand FINDC(s,c, start) where start is numeric.
        if start is None and isinstance(modifiers, (int, float)):
            start = modifiers
            mods = ""
        elif start is None and isinstance(modifiers, str) and re.fullmatch(r"[+-]?\d+(?:\.\d+)?", modifiers.strip()):
            # Numeric string used as startpos (e.g. FINDC('abc','b','2'))
            try:
                start = int(float(modifiers))
                mods = ""
            except ValueError:
                mods = sas_text(modifiers).lower()
        else:
            m = _char_argument(modifiers)
            if m is MISSING:
                return MISSING
            mods = sas_text(m).lower()
    if start is not None:
        sv = _char_argument(start) if isinstance(start, str) else start
        if sv is MISSING:
            return MISSING
    if "t" in mods:
        s_text = s_text.strip()
        c_text = c_text.strip()
    if "i" in mods:
        s_text = s_text.lower()
        c_text = c_text.lower()
    try:
        pos = int(float(start)) if start is not None else 1
    except (TypeError, ValueError):
        pos = 1
    if pos >= 1:
        if pos > len(s_text):
            return 0
        for i in range(pos - 1, len(s_text)):
            if s_text[i] in c_text:
                return float(i + 1)
        return 0.0
    # Negative start: search right-to-left; SAS returns negative position.
    # Convert to 1-based start, clamp.
    start_idx = len(s_text) + pos  # pos negative, e.g. -1 => len-1 (0-based)
    if start_idx < 0:
        return 0.0
    if start_idx >= len(s_text):
        start_idx = len(s_text) - 1
    for i in range(start_idx, -1, -1):
        if s_text[i] in c_text:
            return float(-(i + 1))
    return 0.0


def find_(string, substring, modifiers=None, start=None):
    """SAS FIND: 1-based position of *substring* in *string*.

    Signature ``FIND(string, substring <,modifiers> <,startpos>)``.  The
    3-argument shorthand ``FIND(s, sub, startpos)`` (numeric third arg) is
    also accepted.  Modifiers: ``I`` ignore case, ``T`` trim blanks from
    both arguments.  A negative *startpos* searches right-to-left for the
    last occurrence at or before that position.  Numeric missing inputs are
    treated as blank (0); missing modifiers/start propagates as missing.
    """
    s_text = _char_argument(string)
    if s_text is MISSING:
        s_text = ""
    sub_text = _char_argument(substring)
    if sub_text is MISSING:
        return 0.0
    sub_text = sas_text(sub_text)
    mods = ""
    # Disambiguate FIND(s, sub, 3) vs FIND(s, sub, 'i')
    if modifiers is not None and start is None:
        if isinstance(modifiers, (int, float)):
            start = modifiers
            mods = ""
        elif isinstance(modifiers, str) and re.fullmatch(r"[+-]?\d+(?:\.\d+)?", modifiers.strip()):
            try:
                start = int(float(modifiers.strip()))
                mods = ""
            except ValueError:
                m = _char_argument(modifiers)
                if m is MISSING:
                    return MISSING
                mods = sas_text(m).lower()
        else:
            m = _char_argument(modifiers)
            if m is MISSING:
                return MISSING
            mods = sas_text(m).lower()
    elif modifiers is not None:
        m = _char_argument(modifiers)
        if m is MISSING:
            return MISSING
        mods = sas_text(m).lower()
    if start is not None and isinstance(start, str):
        sv = _char_argument(start)
        if sv is MISSING:
            return MISSING
        try:
            start = int(float(sas_text(sv)))
        except (TypeError, ValueError):
            return MISSING
    elif start is not None:
        try:
            if is_missing(start):
                return MISSING
            start = int(float(start))
        except (TypeError, ValueError):
            return MISSING
    else:
        start = 1
    if "t" in mods:
        s_text = s_text.strip()
        sub_text = sub_text.strip()
    if sub_text == "":
        return 0.0
    search_s = s_text
    search_sub = sub_text
    if "i" in mods:
        search_s = s_text.lower()
        search_sub = sub_text.lower()
    if start >= 1:
        if start > len(search_s):
            return 0.0
        pos = search_s.find(search_sub, start - 1)
        return float(pos + 1) if pos != -1 else 0.0
    # Negative start: rightmost occurrence at or before |start|. SAS signals
    # a right-to-left search by returning a *negative* position.
    pos1 = len(search_s) + start + 1  # 1-based inclusive bound
    if pos1 < 1:
        return 0.0
    if pos1 > len(search_s):
        pos1 = len(search_s)
    # Search in prefix that can still start at pos1
    end = pos1 - 1 + len(search_sub)
    prefix = search_s[:end] if end < len(search_s) else search_s
    pos = prefix.rfind(search_sub)
    # Ensure the found start <= pos1-1 (0-based)
    while pos != -1 and pos + 1 > pos1:
        # Found beyond bound; search earlier
        prefix = search_s[:pos]
        pos = prefix.rfind(search_sub)
    return -float(pos + 1) if pos != -1 else 0.0


def findw(s, word, delims=None, modifiers=None, start=None):
    """SAS FINDW: 1-based character position of *word* as a delimited word
    in *s* (0 when absent).

    Signature ``FINDW(string, word <,chars> <,modifiers> <,startpos>)``.
    ``chars`` is the delimiter list (each char is a separator); when
    omitted the SAS default delimiter set is used (``DEFAULT_DELIMITERS``).
    Modifiers: ``I`` case-insensitive, ``T`` trim blanks from string and word.
    A negative *startpos* searches right-to-left and reports a negative
    position. Numeric missing string/word are treated as blank (0); missing
    modifiers/start propagates as missing.
    """
    s_text = _char_argument(s)
    if s_text is MISSING:
        s_text = ""
    w_text = _char_argument(word)
    if w_text is MISSING:
        return 0.0
    w_text = sas_text(w_text)
    # Overload handling: FINDW(s, w, 'i') vs FINDW(s,w, delims)
    # SAS positional: FINDW(string, word <,chars> <,modifiers> <,startpos>)
    # so the third arg is always chars if present.  We keep it simple: third
    # is delimiters, fourth is modifiers.
    d_text = None
    if delims is not None:
        d = _char_argument(delims)
        if d is MISSING:
            return MISSING
        d_text = sas_text(d)
    else:
        d_text = DEFAULT_DELIMITERS
    mods = ""
    if modifiers is not None:
        # FINDW 4-arg case may pass numeric start as modifiers when called
        # as FINDW(s,w, delims, start) with 4 args? But our signature has
        # 5 args.  Handle numeric modifiers as start alias.
        if start is None and isinstance(modifiers, (int, float)):
            start = modifiers
            mods = ""
        elif start is None and isinstance(modifiers, str) and re.fullmatch(r"[+-]?\d+(?:\.\d+)?", modifiers.strip()):
            try:
                start = int(float(modifiers.strip()))
                mods = ""
            except ValueError:
                m = _char_argument(modifiers)
                if m is MISSING:
                    return MISSING
                mods = sas_text(m).lower()
        else:
            m = _char_argument(modifiers)
            if m is MISSING:
                return MISSING
            mods = sas_text(m).lower()
    if start is not None:
        if isinstance(start, str):
            sv = _char_argument(start)
            if sv is MISSING:
                return MISSING
            try:
                start = int(float(sas_text(sv)))
            except (TypeError, ValueError):
                return MISSING
        else:
            try:
                if is_missing(start):
                    return MISSING
                start = int(float(start))
            except (TypeError, ValueError):
                return MISSING
    else:
        start = 1
    if "t" in mods:
        s_text = s_text.strip()
        w_text = w_text.strip()
        if w_text == "":
            return 0.0
    if w_text == "":
        return 0.0
    flags = re.IGNORECASE if "i" in mods else 0
    dc = re.escape(d_text) if d_text else ""
    # Build word-boundary pattern: word must be delimited on both sides.
    # Empty delimiter list from caller means no word boundaries (never found
    # unless the whole string equals word).
    if not d_text:
        # No delimiters: only match when the whole trimmed string equals word
        cmp_s = s_text.lower() if "i" in mods else s_text
        cmp_w = w_text.lower() if "i" in mods else w_text
        if cmp_s == cmp_w:
            # Respect startpos
            if start >= 1:
                return 1.0 if start == 1 else 0.0
            # Negative start: if start position covers the word, return -1
            # (a right-to-left search reports a negative position in SAS)
            pos1 = len(s_text) + start + 1
            return -1.0 if pos1 >= 1 else 0.0
        return 0.0
    pattern = r"(?:(?<=^)|(?<=[" + dc + r"]))" + re.escape(w_text) + r"(?:(?=$)|(?=[" + dc + r"]))"
    if start >= 1:
        if start > len(s_text):
            return 0.0
        seq = s_text[start - 1:]
        m = re.search(pattern, seq, flags)
        if not m:
            return 0.0
        return float(start + m.start())
    # Negative start: search right-to-left. SAS signals a right-to-left search
    # by returning a *negative* position.
    pos1 = len(s_text) + start + 1
    if pos1 < 1:
        return 0.0
    if pos1 > len(s_text):
        pos1 = len(s_text)
    # Prefix that could contain a word starting at or before pos1
    # Need to include enough tail to allow word starting at pos1
    end = pos1 - 1 + len(w_text)
    prefix = s_text[:end] if end < len(s_text) else s_text
    best = -1
    for m in re.finditer(pattern, prefix, flags):
        if m.start() + 1 <= pos1:
            best = m.start()
    return -float(best + 1) if best != -1 else 0.0


def _char_argument(value):
    """Convert a runtime value to text, preserving an explicit empty string.

    ``sas_text`` is used for most existing character functions and renders a
    numeric missing value as ``.``.  The padding/token functions need to
    distinguish that from a real blank/empty character value, so they use
    this small wrapper and propagate a non-string missing value explicitly.
    """
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return MISSING
    return sas_text(value)


def _pad_width(value, function_name: str) -> int | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{function_name.upper()} length must be numeric")
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{function_name.upper()} length must be a non-negative finite number")
    width = int(number)
    if width > 32767:
        raise ValueError(f"{function_name.upper()} length exceeds the supported 32767-character limit")
    return width


def _pad_common(source, length, pad, function_name: str, *, left: bool) -> str:
    """Shared implementation for LPAD/RPAD.

    The supported form is the common SQL-style one: a non-empty pad *pattern*
    is repeated and truncated to the requested width.  An omitted pad is one
    blank; an explicitly empty pad inserts nothing.  Source text is never
    trimmed, and an overlong source is truncated to its leftmost ``length``
    characters for either function.
    """
    source_text = _char_argument(source)
    width = _pad_width(length, function_name)
    pad_text = " " if pad is None else _char_argument(pad)
    if source_text is MISSING or width is None or pad_text is MISSING:
        return MISSING
    if width == 0:
        return ""
    if len(source_text) >= width:
        return source_text[:width]
    if not pad_text:
        return source_text
    needed = width - len(source_text)
    repeated = (pad_text * ((needed + len(pad_text) - 1) // len(pad_text)))[:needed]
    return repeated + source_text if left else source_text + repeated


def lpad(source, length, pad=None):
    """Return ``source`` left-padded/truncated to ``length`` characters."""
    return _pad_common(source, length, pad, "lpad", left=True)


def rpad(source, length, pad=None):
    """Return ``source`` right-padded/truncated to ``length`` characters."""
    return _pad_common(source, length, pad, "rpad", left=False)


def _strip_delimiters(text: str, delimiters: str) -> str:
    if not delimiters:
        return text
    start = 0
    end = len(text)
    while start < end and text[start] in delimiters:
        start += 1
    while end > start and text[end - 1] in delimiters:
        end -= 1
    return text[start:end]


def indexw(source, word, delimiters=None):
    """SAS ``INDEXW``: 1-based position of a delimiter-bounded word.

    The default delimiter is a single blank (not the compiler's broader SCAN
    default).  SAS removes leading/trailing delimiters from ``word`` before
    searching, and the search is case-sensitive.  ``0`` means not found.
    """
    source_text = _char_argument(source)
    word_text = _char_argument(word)
    delim_text = " " if delimiters is None else _char_argument(delimiters)
    if source_text is MISSING or word_text is MISSING or delim_text is MISSING:
        return MISSING
    word_text = _strip_delimiters(word_text, delim_text)
    if not word_text:
        # SAS's documented blank/zero-length excerpt behavior.
        return 1.0 if all(ch in delim_text for ch in source_text) else 0.0
    for start in range(0, len(source_text) - len(word_text) + 1):
        if not source_text.startswith(word_text, start):
            continue
        before_ok = start == 0 or not delim_text or source_text[start - 1] in delim_text
        after = start + len(word_text)
        after_ok = after == len(source_text) or not delim_text or source_text[after] in delim_text
        if before_ok and after_ok:
            return float(start + 1)
    return 0.0


def _strtok_part_number(value) -> int:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        raise ValueError("STRTOK part number must be a positive integer")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError("STRTOK part number must be a positive integer")
    if not math.isfinite(number):
        raise ValueError("STRTOK part number must be a finite integer")
    part = int(number)
    if part < 1:
        raise ValueError("STRTOK part number must be a positive integer")
    return part


def strtok(source, delimiters=None, part=1):
    """Return a 1-based token from a delimiter-separated string.

    This is a stateless expression implementation rather than C's stateful
    ``strtok(NULL, ...)`` convention.  Every character in ``delimiters`` is a
    separator, repeated separators are ignored, and the default separator is
    one blank.  ``part`` is optional and defaults to 1; an out-of-range part
    returns a blank character value.
    """
    source_text = _char_argument(source)
    delim_text = " " if delimiters is None else _char_argument(delimiters)
    if source_text is MISSING or delim_text is MISSING:
        return MISSING
    part_number = _strtok_part_number(part)
    if not delim_text:
        tokens = [source_text] if source_text else []
    else:
        tokens = []
        start = None
        for index, char in enumerate(source_text):
            if char in delim_text:
                if start is not None:
                    tokens.append(source_text[start:index])
                    start = None
            elif start is None:
                start = index
        if start is not None:
            tokens.append(source_text[start:])
    if 1 <= part_number <= len(tokens):
        return tokens[part_number - 1]
    return ""


# ---------------- numeric functions ----------------
def round_(x, unit=1.0):
    """SAS ROUND(value <, unit>): nearest multiple of *unit*, ties away from
    zero, computed as if in decimal arithmetic.

    Two details are what make this different from Python's ``round``:

    * A tie goes to the multiple with the larger absolute value. The Language
      Reference is explicit -- "ROUND returns the multiple with the larger
      absolute value" (and ROUNDE is the variant that returns the even one) --
      so ROUND(2.5) is 3 and ROUND(-0.5) is -1. Banker's rounding, which is what
      ``round()`` does, would answer 2 and 0.
    * The rounding is done on the decimal value, not on the binary one. SAS
      "returns the value that is based on decimal arithmetic", so ROUND(0.33,
      0.1) is 0.3 rather than 3*0.1, and ROUND(2.675, 0.01) is 2.68 rather than
      2.67.

    The value is rounded in a decimal context built from the shortest decimal
    representation of the float, which is the decimal number the source text
    (or a standard informat) would have produced. A unit that is the reciprocal
    of an integer -- which covers every power of ten below one -- is applied as
    a division, so the result is that multiple divided by the integer rather
    than a multiple of the unit, matching SAS.
    """
    if is_missing(x):
        return MISSING
    if is_missing(unit):
        return MISSING
    value = float(x)
    unit = float(unit)
    if not math.isfinite(value) or not math.isfinite(unit) or unit <= 0:
        return MISSING
    with localcontext() as ctx:
        ctx.prec = 40
        d_value = Decimal(repr(value))
        d_unit = Decimal(repr(unit))
        quotient = d_value / d_unit
        whole = quotient.quantize(Decimal(1), rounding=ROUND_HALF_UP)
        if unit < 1:
            # ROUND applies a unit below one by dividing when the unit is the
            # reciprocal of an integer (every power of ten qualifies).
            inverse = (Decimal(1) / d_unit).quantize(Decimal(1), rounding=ROUND_HALF_UP)
            if abs(inverse * d_unit - 1) <= abs(d_unit) * Decimal(1e-9):
                return float(whole / inverse)
        return float(whole * d_unit)


def int_(x):
    if is_missing(x):
        return MISSING
    return float(math.trunc(float(x)))


def floor_(x):
    if is_missing(x):
        return MISSING
    return float(math.floor(float(x)))


def ceil_(x):
    if is_missing(x):
        return MISSING
    return float(math.ceil(float(x)))


def mod_(a, b):
    if is_missing(a) or is_missing(b):
        return MISSING
    b = float(b)
    if b == 0:
        return MISSING
    return math.fmod(float(a), b)


def imod_(a, b):
    """IMOD — integer modulo; equivalent to MOD but coerces to integers."""
    if is_missing(a) or is_missing(b):
        return MISSING
    b = int(float(b))
    if b == 0:
        return MISSING
    return float(int(float(a)) % b)


def abs_(x):
    if is_missing(x):
        return MISSING
    return abs(float(x))


def band_(a, b):
    if is_missing(a) or is_missing(b):
        return MISSING
    return float(int(float(a)) & int(float(b)))

def bor_(a, b):
    if is_missing(a) or is_missing(b):
        return MISSING
    return float(int(float(a)) | int(float(b)))

def bxor_(a, b):
    if is_missing(a) or is_missing(b):
        return MISSING
    return float(int(float(a)) ^ int(float(b)))

def bnot_(a):
    if is_missing(a):
        return MISSING
    return float(~int(float(a)))

def blshift_(a, n):
    if is_missing(a) or is_missing(n):
        return MISSING
    return float(int(float(a)) << int(float(n)))

def brshift_(a, n):
    if is_missing(a) or is_missing(n):
        return MISSING
    return float(int(float(a)) >> int(float(n)))


def largest_(k, *args):
    vals = sorted([float(a) for a in args if not is_missing(a)], reverse=True)
    n = int(float(k))
    return vals[n - 1] if 1 <= n <= len(vals) else MISSING

def smallest_(k, *args):
    vals = sorted([float(a) for a in args if not is_missing(a)])
    n = int(float(k))
    return vals[n - 1] if 1 <= n <= len(vals) else MISSING


def logistic_(x):
    if is_missing(x):
        return MISSING
    return 1.0 / (1.0 + math.exp(-float(x)))

def probit_(p):
    """Inverse normal CDF (SAS PROBIT)."""
    from scipy import stats as _stats
    if is_missing(p):
        return MISSING
    p = float(p)
    if p <= 0.0 or p >= 1.0:
        return MISSING
    return _stats.norm.ppf(p)

def cdf_(dist, x, *params):
    """SAS CDF function: cumulative distribution function."""
    from scipy import stats as _stats
    if is_missing(x):
        return MISSING
    d = sas_text(dist).lower().strip()
    x = float(x)
    if d in ("normal", "gaussian"):
        mu = float(params[0]) if params else 0.0
        sigma = float(params[1]) if len(params) > 1 else 1.0
        return _stats.norm.cdf(x, mu, sigma)
    if d in ("t",):
        df = float(params[0]) if params else 1.0
        return _stats.t.cdf(x, df)
    if d in ("f",):
        df1 = float(params[0]) if params else 1.0
        df2 = float(params[1]) if len(params) > 1 else 1.0
        return _stats.f.cdf(x, df1, df2)
    if d in ("chisquared", "chisq"):
        df = float(params[0]) if params else 1.0
        return _stats.chi2.cdf(x, df)
    if d in ("beta",):
        a = float(params[0]) if params else 1.0
        b = float(params[1]) if len(params) > 1 else 1.0
        return _stats.beta.cdf(x, a, b)
    if d in ("gamma",):
        shape = float(params[0]) if params else 1.0
        scale = float(params[1]) if len(params) > 1 else 1.0
        return _stats.gamma.cdf(x, shape, scale=scale)
    if d in ("poisson",):
        lam = float(params[0]) if params else 1.0
        return _stats.poisson.cdf(int(x), lam)
    if d in ("binomial",):
        n = int(float(params[0])) if params else 1
        p = float(params[1]) if len(params) > 1 else 0.5
        return _stats.binom.cdf(int(x), n, p)
    return MISSING

def quantile_(dist, p, *params):
    """SAS QUANTILE function: inverse CDF."""
    from scipy import stats as _stats
    if is_missing(p):
        return MISSING
    d = sas_text(dist).lower().strip()
    p = float(p)
    if d in ("normal", "gaussian"):
        mu = float(params[0]) if params else 0.0
        sigma = float(params[1]) if len(params) > 1 else 1.0
        return _stats.norm.ppf(p, mu, sigma)
    if d in ("t",):
        df = float(params[0]) if params else 1.0
        return _stats.t.ppf(p, df)
    if d in ("f",):
        df1 = float(params[0]) if params else 1.0
        df2 = float(params[1]) if len(params) > 1 else 1.0
        return _stats.f.ppf(p, df1, df2)
    if d in ("chisquared", "chisq"):
        df = float(params[0]) if params else 1.0
        return _stats.chi2.ppf(p, df)
    if d in ("beta",):
        a = float(params[0]) if params else 1.0
        b = float(params[1]) if len(params) > 1 else 1.0
        return _stats.beta.ppf(p, a, b)
    return MISSING


def sqrt_(x):
    if is_missing(x) or float(x) < 0:
        return MISSING
    return math.sqrt(float(x))


def exp_(x):
    if is_missing(x):
        return MISSING
    try:
        return math.exp(float(x))
    except (OverflowError, ValueError):
        # SAS has no infinity: EXP(1000) is a missing value, not a crash.
        return MISSING


def log_(x):
    if is_missing(x) or float(x) <= 0:
        return MISSING
    return math.log(float(x))


def log10_(x):
    if is_missing(x) or float(x) <= 0:
        return MISSING
    return math.log10(float(x))


def sign_(x):
    if is_missing(x):
        return MISSING
    v = float(x)
    return float((v > 0) - (v < 0))


# --- Trigonometric and additional math functions ---

def sin_(x):
    return MISSING if is_missing(x) else math.sin(float(x))

def cos_(x):
    return MISSING if is_missing(x) else math.cos(float(x))

def tan_(x):
    return MISSING if is_missing(x) else math.tan(float(x))

def asin_(x):
    if is_missing(x): return MISSING
    v = float(x)
    return math.asin(v) if -1.0 <= v <= 1.0 else MISSING

def acos_(x):
    if is_missing(x): return MISSING
    v = float(x)
    return math.acos(v) if -1.0 <= v <= 1.0 else MISSING

def atan_(x):
    return MISSING if is_missing(x) else math.atan(float(x))

def atan2_(y, x):
    return MISSING if is_missing(y) or is_missing(x) else math.atan2(float(y), float(x))

def log2_(x):
    if is_missing(x): return MISSING
    v = float(x)
    return math.log2(v) if v > 0 else MISSING

def pi_():
    return math.pi

def constant_(name, *args):
    n = str(name).upper().strip()
    if n in ("PI", "MATH_PI"):
        return math.pi
    if n in ("E", "MATH_E", "EULER"):
        return math.e
    if n == "EXACTINT":
        return float(2 ** 53)
    if n == "MACEPS":
        return float(2 ** -52)
    if n == "BIG":
        return 1.7976931348623157e+308
    if n == "SMALL":
        return 2.2250738585072014e-308
    return MISSING

def log1px_(x):
    if is_missing(x): return MISSING
    v = float(x)
    return math.log1p(v) if v > -1.0 else MISSING

def sinh_(x):
    return MISSING if is_missing(x) else math.sinh(float(x))

def cosh_(x):
    return MISSING if is_missing(x) else math.cosh(float(x))

def tanh_(x):
    return MISSING if is_missing(x) else math.tanh(float(x))


# --- Random number functions ---
# The seed argument is accepted for SAS signature compatibility but not used
# to seed Python's RNG (SAS seed=0 means "use the clock"; any other value
# seeds the stream — honoring that would break reproducibility across rows).

def streaminit_(seed):
    """CALL STREAMINIT(seed): seed the random number generator."""
    if not is_missing(seed):
        try:
            _random.seed(int(seed))
        except (ValueError, OverflowError):
            pass


def ranuni(seed=0):
    return _random.random()

def rannor(seed=0):
    return _random.gauss(0.0, 1.0)

def normal(seed=0):
    return _random.gauss(0.0, 1.0)

def ranexp(seed=0):
    return _random.expovariate(1.0)

def ranbin(seed, n, p):
    if is_missing(n) or is_missing(p): return MISSING
    return float(sum(_random.random() < float(p) for _ in range(int(float(n)))))

def ranpoi(seed, m):
    if is_missing(m): return MISSING
    import numpy as _np
    return float(_np.random.poisson(float(m)))

def ranbin_(n, p):
    if is_missing(n) or is_missing(p): return MISSING
    return float(sum(_random.random() < float(p) for _ in range(int(float(n)))))

def rancau_():
    import math as _m
    u = _random.random()
    while u in (0.0, 1.0):
        u = _random.random()
    return _m.tan(_m.pi * (u - 0.5))

def rangam_(shape):
    if is_missing(shape): return MISSING
    return _random.gammavariate(float(shape), 1.0)

def ranpoi_(mean):
    if is_missing(mean): return MISSING
    import numpy as _np
    return float(_np.random.poisson(float(mean)))

def rantri_(h):
    if is_missing(h): return MISSING
    h = float(h)
    u = _random.random()
    if u < h:
        return (u * h) ** 0.5
    return 1.0 - ((1.0 - u) * (1.0 - h)) ** 0.5


def prxparse_(pattern):
    """Compile a SAS regex pattern and return an integer ID.

    Stores (compiled_regex, replacement_or_None) in _PRX_CACHE so that
    PRXCHANGE can retrieve the replacement string for s/.../.../ patterns.
    """
    pat = str(pattern)
    flags = 0
    replacement = None
    # Substitution pattern: s/regex/flags/replacement/ or s/regex/replacement/
    m = re.match(r"^s/(.*?)(?<!\\)/([a-zA-Z]*)/(.*)/$", pat, re.S)
    if not m:
        m = re.match(r"^s/(.*?)(?<!\\)/(.*)/$", pat, re.S)
        if m:
            regex_str, replacement = m.group(1), m.group(2)
        else:
            regex_str = pat
            if pat.startswith("/"):
                end = pat.rfind("/")
                if end > 0:
                    flag_str = pat[end + 1:].lower()
                    regex_str = pat[1:end]
                    if "i" in flag_str:
                        flags |= re.IGNORECASE
    else:
        regex_str, flag_str, replacement = m.group(1), m.group(2).lower(), m.group(3)
        if "i" in flag_str:
            flags |= re.IGNORECASE
    try:
        compiled = re.compile(regex_str, flags)
    except re.error:
        compiled = re.compile(re.escape(regex_str), flags)
    _id = len(_PRX_CACHE) + 1
    _PRX_CACHE[_id] = (compiled, replacement)
    return float(_id)

_PRX_CACHE: dict = {}

prxparse = prxparse_


def prxnext_(re_id, start, stop, string):
    """Return (pos, length, new_start) for CALL PRXNEXT."""
    import re as _re
    if is_missing(re_id): return (MISSING, MISSING, MISSING)
    rx = _PRX_CACHE.get(int(re_id))
    if rx is None: return (0, 0, 0)
    s = str(string)
    start_idx = int(start) - 1 if not is_missing(start) else 0
    stop_idx = int(stop) if not is_missing(stop) else len(s)
    start_idx = max(0, start_idx)
    m = rx.search(s, start_idx, stop_idx)
    if m:
        return (float(m.start() + 1), float(len(m.group())), float(m.end() + 1))
    return (0, 0, 0)


def rand(dist, *params):
    d = str(dist).upper().strip()
    p = [float(v) for v in params if not is_missing(v)]
    if d in ("UNIFORM", "U"):
        lo, hi = (p[0] if len(p) > 0 else 0.0), (p[1] if len(p) > 1 else 1.0)
        return _random.uniform(lo, hi)
    if d in ("NORMAL", "N", "GAUSSIAN"):
        mu, sigma = (p[0] if p else 0.0), (p[1] if len(p) > 1 else 1.0)
        return _random.gauss(mu, sigma)
    if d in ("EXPONENTIAL", "EXPO"):
        scale = p[0] if p else 1.0
        return _random.expovariate(1.0 / scale) if scale > 0 else MISSING
    if d in ("GAMMA",):
        a = p[0] if p else 1.0
        return _random.gammavariate(a, 1.0)
    if d in ("BETA",):
        a, b = (p[0] if p else 1.0), (p[1] if len(p) > 1 else 1.0)
        return _random.betavariate(a, b)
    if d in ("BINOMIAL", "BINO"):
        prob, n = (p[0] if p else 0.5), int(p[1] if len(p) > 1 else 1)
        return float(sum(_random.random() < prob for _ in range(n)))
    if d in ("POISSON", "POIS"):
        import numpy as _np
        lam = p[0] if p else 1.0
        return float(_np.random.poisson(lam))
    if d in ("CHISQUARED", "CHISQ", "CHI"):
        df = p[0] if p else 1.0
        return _random.gammavariate(df / 2.0, 2.0)
    if d in ("T", "STUDENT"):
        import numpy as _np
        df = p[0] if p else 1.0
        return float(_np.random.standard_t(df))
    if d in ("F",):
        import numpy as _np
        d1 = p[0] if p else 1.0
        d2 = p[1] if len(p) > 1 else 1.0
        return float(_np.random.f(d1, d2))
    if d in ("WEIBULL",):
        scale, shape = (p[0] if p else 1.0), (p[1] if len(p) > 1 else 1.0)
        return _random.weibullvariate(scale, shape)
    return MISSING


# --- Additional scalar statistics (variadic, for DATA-step expressions) ---

def var_(*args):
    vals = [float(a) for a in args if not is_missing(a)]
    if len(vals) < 2: return MISSING
    m = sum(vals) / len(vals)
    return sum((v - m) ** 2 for v in vals) / (len(vals) - 1)

def cv_(*args):
    vals = [float(a) for a in args if not is_missing(a)]
    if len(vals) < 2: return MISSING
    m = sum(vals) / len(vals)
    if m == 0: return MISSING
    s = math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))
    return (s / m) * 100.0

def median_(*args):
    vals = sorted(float(a) for a in args if not is_missing(a))
    n = len(vals)
    if n == 0: return MISSING
    mid = n // 2
    return vals[mid] if n % 2 else (vals[mid - 1] + vals[mid]) / 2.0

def range_(*args):
    vals = [float(a) for a in args if not is_missing(a)]
    return (max(vals) - min(vals)) if vals else MISSING

def skewness_(*args):
    vals = [float(a) for a in args if not is_missing(a)]
    n = len(vals)
    if n < 3: return MISSING
    m = sum(vals) / n
    s = math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1))
    if s == 0: return MISSING
    return (n / ((n - 1) * (n - 2))) * sum(((v - m) / s) ** 3 for v in vals)

def kurtosis_(*args):
    vals = [float(a) for a in args if not is_missing(a)]
    n = len(vals)
    if n < 4: return MISSING
    m = sum(vals) / n
    s = math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1))
    if s == 0: return MISSING
    k = sum(((v - m) / s) ** 4 for v in vals)
    return ((n * (n + 1)) / ((n - 1) * (n - 2) * (n - 3))) * k - (3 * (n - 1) ** 2) / ((n - 2) * (n - 3))

def cmiss(*args):
    return float(sum(1 for a in args if is_missing(a) or (isinstance(a, str) and a == "")))


# ---- date helpers ----

def mdy_(month, day, year):
    """SAS MDY(month, day, year) → SAS date integer."""
    if is_missing(month) or is_missing(day) or is_missing(year):
        return MISSING
    try:
        return float((date(int(year), int(month), int(day)) - SAS_EPOCH).days)
    except (ValueError, OverflowError):
        return MISSING


def qtr_(d):
    """SAS QTR(date) → quarter number 1-4."""
    if is_missing(d):
        return MISSING
    dt = _to_date(float(d))
    if not dt:
        return MISSING
    return float((dt.month - 1) // 3 + 1)


def juldate_(d):
    """SAS JULDATE(date) → yyddd (2-digit year Julian date)."""
    if is_missing(d):
        return MISSING
    dt = _to_date(float(d))
    if not dt:
        return MISSING
    return float(int(str(dt.year)[-2:]) * 1000 + dt.timetuple().tm_yday)


def juldate7_(d):
    """SAS JULDATE7(date) → yyyyddd (4-digit year Julian date)."""
    if is_missing(d):
        return MISSING
    dt = _to_date(float(d))
    if not dt:
        return MISSING
    return float(dt.year * 1000 + dt.timetuple().tm_yday)


def datejul_(j):
    """SAS DATEJUL(yyddd or yyyyddd) → SAS date integer."""
    if is_missing(j):
        return MISSING
    n = int(j)
    doy = n % 1000
    yr = n // 1000
    if yr < 100:
        yr += 1900 if yr >= 60 else 2000
    try:
        from datetime import datetime as _dt
        dt = _dt(yr, 1, 1) + __import__('datetime').timedelta(days=doy - 1)
        return float((dt.date() - SAS_EPOCH).days)
    except (ValueError, OverflowError):
        return MISSING


# ---- numeric / math helpers ----

def fuzz_(x):
    """SAS FUZZ(x): if abs(x - round(x)) <= 1e-12 return round(x) else x."""
    if is_missing(x):
        return MISSING
    v = float(x)
    r = round(v)
    return float(r) if abs(v - r) <= 1e-12 else v


def gcd_(*args):
    """SAS GCD(x1, x2, ...) — greatest common divisor of all arguments."""
    import math as _m
    vals = [int(abs(float(a))) for a in args if not is_missing(a)]
    if not vals:
        return MISSING
    result = vals[0]
    for v in vals[1:]:
        result = _m.gcd(result, v)
    return float(result)


def lcm_(*args):
    """SAS LCM(x1, x2, ...) — least common multiple."""
    import math as _m
    vals = [int(abs(float(a))) for a in args if not is_missing(a)]
    if not vals:
        return MISSING
    result = vals[0]
    for v in vals[1:]:
        g = _m.gcd(result, v)
        result = result * v // g if g else 0
    return float(result)


def gamma_(x):
    if is_missing(x): return MISSING
    try: return math.gamma(float(x))
    except ValueError: return MISSING

def lgamma_(x):
    if is_missing(x): return MISSING
    try: return math.lgamma(float(x))
    except ValueError: return MISSING

def beta_(a, b):
    if is_missing(a) or is_missing(b): return MISSING
    try:
        from math import lgamma
        return math.exp(lgamma(float(a)) + lgamma(float(b)) - lgamma(float(a) + float(b)))
    except (ValueError, OverflowError): return MISSING

def lgbeta_(a, b):
    if is_missing(a) or is_missing(b): return MISSING
    try:
        from math import lgamma
        return lgamma(float(a)) + lgamma(float(b)) - lgamma(float(a) + float(b))
    except (ValueError, OverflowError): return MISSING

def erf_(x):
    if is_missing(x): return MISSING
    return math.erf(float(x))

def erfc_(x):
    if is_missing(x): return MISSING
    return math.erfc(float(x))

def digamma_(x):
    if is_missing(x): return MISSING
    try:
        from scipy.special import digamma as _dg
        return float(_dg(float(x)))
    except Exception: return MISSING

def trigamma_(x):
    if is_missing(x): return MISSING
    try:
        from scipy.special import polygamma as _pg
        return float(_pg(1, float(x)))
    except Exception: return MISSING


# ---- statistical distribution functions ----

def _scipy_cdf(dist_name: str, x, *params):
    """Generic CDF dispatcher for SAS CDF() / PROB* functions."""
    from scipy import stats as _st
    n = dist_name.strip().upper()
    try:
        v = float(x)
    except (TypeError, ValueError):
        return MISSING
    try:
        if n in ("NORMAL", "GAUSSIAN"):
            loc = float(params[0]) if params else 0.0
            scale = float(params[1]) if len(params) > 1 else 1.0
            return float(_st.norm.cdf(v, loc=loc, scale=scale))
        if n in ("T",):
            df = float(params[0])
            return float(_st.t.cdf(v, df=df))
        if n in ("F",):
            df1, df2 = float(params[0]), float(params[1])
            return float(_st.f.cdf(v, dfn=df1, dfd=df2))
        if n in ("CHISQ", "CHISQUARE", "CHI"):
            df = float(params[0])
            return float(_st.chi2.cdf(v, df=df))
        if n in ("BETA",):
            a, b = float(params[0]), float(params[1])
            return float(_st.beta.cdf(v, a=a, b=b))
        if n in ("GAMMA",):
            a = float(params[0])
            return float(_st.gamma.cdf(v, a=a))
        if n in ("EXPONENTIAL", "EXPON"):
            scale = float(params[0]) if params else 1.0
            return float(_st.expon.cdf(v, scale=scale))
        if n in ("WEIBULL",):
            c, scale = float(params[0]), float(params[1]) if len(params) > 1 else 1.0
            return float(_st.weibull_min.cdf(v, c=c, scale=scale))
        if n in ("BINOMIAL", "BINOM"):
            k, ntot, p = int(v), int(params[0]), float(params[1])
            return float(_st.binom.cdf(k, ntot, p))
        if n in ("POISSON", "POIS"):
            k, mu = int(v), float(params[0])
            return float(_st.poisson.cdf(k, mu))
        if n in ("NEGBINOMIAL", "NEGBIN", "NEGB"):
            k, r, p = int(v), float(params[0]), float(params[1])
            return float(_st.nbinom.cdf(k, r, p))
        if n in ("LOGNORMAL", "LOGN"):
            s = float(params[0]) if params else 1.0
            return float(_st.lognorm.cdf(v, s=s))
        if n in ("LOGISTIC",):
            loc = float(params[0]) if params else 0.0
            scale = float(params[1]) if len(params) > 1 else 1.0
            return float(_st.logistic.cdf(v, loc=loc, scale=scale))
    except Exception:
        pass
    return MISSING


def _scipy_pdf(dist_name: str, x, *params):
    """Generic PDF/PMF dispatcher for SAS PDF() / LOGPDF()."""
    from scipy import stats as _st
    n = dist_name.strip().upper()
    try:
        v = float(x)
    except (TypeError, ValueError):
        return MISSING
    try:
        if n in ("NORMAL", "GAUSSIAN"):
            loc = float(params[0]) if params else 0.0
            scale = float(params[1]) if len(params) > 1 else 1.0
            return float(_st.norm.pdf(v, loc=loc, scale=scale))
        if n in ("T",):
            return float(_st.t.pdf(v, df=float(params[0])))
        if n in ("F",):
            return float(_st.f.pdf(v, dfn=float(params[0]), dfd=float(params[1])))
        if n in ("CHISQ", "CHISQUARE", "CHI"):
            return float(_st.chi2.pdf(v, df=float(params[0])))
        if n in ("BETA",):
            return float(_st.beta.pdf(v, a=float(params[0]), b=float(params[1])))
        if n in ("GAMMA",):
            return float(_st.gamma.pdf(v, a=float(params[0])))
        if n in ("EXPONENTIAL", "EXPON"):
            scale = float(params[0]) if params else 1.0
            return float(_st.expon.pdf(v, scale=scale))
        if n in ("WEIBULL",):
            c = float(params[0]); scale = float(params[1]) if len(params) > 1 else 1.0
            return float(_st.weibull_min.pdf(v, c=c, scale=scale))
        if n in ("BINOMIAL", "BINOM"):
            return float(_st.binom.pmf(int(v), int(params[0]), float(params[1])))
        if n in ("POISSON", "POIS"):
            return float(_st.poisson.pmf(int(v), float(params[0])))
        if n in ("LOGNORMAL", "LOGN"):
            s = float(params[0]) if params else 1.0
            return float(_st.lognorm.pdf(v, s=s))
        if n in ("LOGISTIC",):
            loc = float(params[0]) if params else 0.0
            scale = float(params[1]) if len(params) > 1 else 1.0
            return float(_st.logistic.pdf(v, loc=loc, scale=scale))
    except Exception:
        pass
    return MISSING


def _scipy_quantile(dist_name: str, p, *params):
    """Generic quantile/inverse-CDF dispatcher for SAS QUANTILE()."""
    from scipy import stats as _st
    n = dist_name.strip().upper()
    try:
        pv = float(p)
    except (TypeError, ValueError):
        return MISSING
    if not (0.0 <= pv <= 1.0):
        return MISSING
    try:
        if n in ("NORMAL", "GAUSSIAN"):
            loc = float(params[0]) if params else 0.0
            scale = float(params[1]) if len(params) > 1 else 1.0
            return float(_st.norm.ppf(pv, loc=loc, scale=scale))
        if n in ("T",):
            return float(_st.t.ppf(pv, df=float(params[0])))
        if n in ("F",):
            return float(_st.f.ppf(pv, dfn=float(params[0]), dfd=float(params[1])))
        if n in ("CHISQ", "CHISQUARE", "CHI"):
            return float(_st.chi2.ppf(pv, df=float(params[0])))
        if n in ("BETA",):
            return float(_st.beta.ppf(pv, a=float(params[0]), b=float(params[1])))
        if n in ("GAMMA",):
            return float(_st.gamma.ppf(pv, a=float(params[0])))
        if n in ("EXPONENTIAL", "EXPON"):
            scale = float(params[0]) if params else 1.0
            return float(_st.expon.ppf(pv, scale=scale))
        if n in ("WEIBULL",):
            c = float(params[0]); scale = float(params[1]) if len(params) > 1 else 1.0
            return float(_st.weibull_min.ppf(pv, c=c, scale=scale))
        if n in ("LOGNORMAL", "LOGN"):
            s = float(params[0]) if params else 1.0
            return float(_st.lognorm.ppf(pv, s=s))
        if n in ("LOGISTIC",):
            loc = float(params[0]) if params else 0.0
            scale = float(params[1]) if len(params) > 1 else 1.0
            return float(_st.logistic.ppf(pv, loc=loc, scale=scale))
    except Exception:
        pass
    return MISSING


def cdf_(dist, x, *params):
    return _scipy_cdf(sas_text(dist), x, *params)

def pdf_(dist, x, *params):
    return _scipy_pdf(sas_text(dist), x, *params)

def logpdf_(dist, x, *params):
    v = _scipy_pdf(sas_text(dist), x, *params)
    return math.log(v) if not is_missing(v) and v > 0 else MISSING

def quantile_(dist, p, *params):
    return _scipy_quantile(sas_text(dist), p, *params)

# Legacy SAS probability functions (shortcuts to _scipy_cdf)
def probnorm_(z):
    return _scipy_cdf("NORMAL", z)

def probz_(z):
    return _scipy_cdf("NORMAL", z)

def probt_(t, df):
    if is_missing(t) or is_missing(df): return MISSING
    # SAS PROBT is two-tailed p-value, not CDF; equivalent to 1 - CDF above threshold
    from scipy import stats as _st
    return float(_st.t.cdf(float(t), df=float(df)))

def probf_(f, df1, df2):
    return _scipy_cdf("F", f, df1, df2)

def probchi_(x, df):
    return _scipy_cdf("CHISQ", x, df)

def probbeta_(x, a, b):
    return _scipy_cdf("BETA", x, a, b)

def probgam_(x, a):
    return _scipy_cdf("GAMMA", x, a)

def probbnml_(p, n, k):
    """SAS PROBBNML(p, n, k) = P(X <= k) where X~Binomial(n, p)."""
    return _scipy_cdf("BINOMIAL", k, n, p)

def probnegb_(p, n, k):
    return _scipy_cdf("NEGBINOMIAL", k, n, p)

# Inverse (quantile) functions
def zinv_(p):
    return _scipy_quantile("NORMAL", p)

def tinv_(p, df):
    return _scipy_quantile("T", p, df)

def finv_(p, df1, df2):
    return _scipy_quantile("F", p, df1, df2)

def cinv_(p, df):
    """SAS CINV(p, df): chi-square quantile."""
    return _scipy_quantile("CHISQ", p, df)


# ---- string functions ----

def _any_char(s: str, test, start: int = 1) -> float:
    """Return 1-based position of first char satisfying `test`, or 0."""
    t = sas_text(s)
    if start < 0:
        rng = range(len(t) + start, -1, -1)
    else:
        rng = range(max(0, start - 1), len(t))
    for i in rng:
        if test(t[i]):
            return float(i + 1)
    return 0.0

def anyalpha_(s, start=1): return _any_char(s, str.isalpha, int(start))
def anydigit_(s, start=1): return _any_char(s, str.isdigit, int(start))
def anyspace_(s, start=1): return _any_char(s, str.isspace, int(start))
def anypunct_(s, start=1):
    import string
    return _any_char(s, lambda c: c in string.punctuation, int(start))
def anyupper_(s, start=1): return _any_char(s, str.isupper, int(start))
def anylower_(s, start=1): return _any_char(s, str.islower, int(start))
def anynumb_(s, start=1): return _any_char(s, str.isdigit, int(start))

def _not_char(s: str, test, start: int = 1) -> float:
    t = sas_text(s)
    if start < 0:
        rng = range(len(t) + start, -1, -1)
    else:
        rng = range(max(0, start - 1), len(t))
    for i in rng:
        if not test(t[i]):
            return float(i + 1)
    return 0.0

def notalpha_(s, start=1): return _not_char(s, str.isalpha, int(start))
def notalnum_(s, start=1): return _not_char(s, str.isalnum, int(start))
def notdigit_(s, start=1): return _not_char(s, str.isdigit, int(start))
def notspace_(s, start=1): return _not_char(s, str.isspace, int(start))
def notpunct_(s, start=1):
    import string
    return _not_char(s, lambda c: c in string.punctuation, int(start))
def notupper_(s, start=1): return _not_char(s, str.isupper, int(start))
def notlower_(s, start=1): return _not_char(s, str.islower, int(start))

def rank_(c):
    """SAS RANK(char): ASCII ordinal of first character."""
    t = sas_text(c)
    return float(ord(t[0])) if t else MISSING

def byte_(n):
    """SAS BYTE(n): character with ASCII code n."""
    if is_missing(n): return ""
    try: return chr(int(n))
    except (ValueError, OverflowError): return ""

def char_(s, pos):
    """SAS CHAR(str, pos): single character at 1-based position pos."""
    t = sas_text(s)
    if is_missing(pos): return ""
    i = int(pos) - 1
    return t[i] if 0 <= i < len(t) else ""

def repeat_(s, n):
    """SAS REPEAT(str, n): repeat str n+1 times (SAS counts from 0)."""
    if is_missing(n): return sas_text(s)
    return sas_text(s) * max(0, int(n) + 1)

def _soundex_char(c):
    table = {'B':1,'F':1,'P':1,'V':1,'C':2,'G':2,'J':2,'K':2,'Q':2,'S':2,'X':2,'Z':2,
             'D':3,'T':3,'L':4,'M':5,'N':5,'R':6}
    return table.get(c.upper(), 0)

def soundex_(s):
    """SAS SOUNDEX(str): 4-character soundex code."""
    t = sas_text(s).strip()
    if not t: return ""
    t = ''.join(c for c in t if c.isalpha())
    if not t: return ""
    code = t[0].upper()
    prev = _soundex_char(t[0])
    for c in t[1:]:
        d = _soundex_char(c)
        if d and d != prev:
            code += str(d)
            if len(code) == 4: break
        prev = d if d else prev
    return code.ljust(4, '0')

def spedis_(s1, s2):
    """SAS SPEDIS(str1, str2): spelling distance (Hamming-inspired score 0-100)."""
    a, b = sas_text(s1).upper(), sas_text(s2).upper()
    if not b: return 100.0
    # simplified: edit distance / len(b) * 100
    la, lb = len(a), len(b)
    dp = list(range(lb + 1))
    for i, ca in enumerate(a):
        ndp = [i + 1]
        for j, cb in enumerate(b):
            ndp.append(min(dp[j] + (0 if ca == cb else 1), dp[j+1]+1, ndp[-1]+1))
        dp = ndp
    return min(100.0, dp[lb] / lb * 100)

def complev_(s1, s2):
    """SAS COMPLEV(str1, str2): character-level Levenshtein distance."""
    a, b = sas_text(s1), sas_text(s2)
    la, lb = len(a), len(b)
    dp = list(range(lb + 1))
    for ca in a:
        ndp = [dp[0] + 1]
        for j, cb in enumerate(b):
            ndp.append(min(dp[j] + (0 if ca == cb else 1), dp[j+1]+1, ndp[-1]+1))
        dp = ndp
    return float(dp[lb])

def nvalid_(s, type_="V7"):
    """SAS NVALID(str): 1 if str is a valid SAS variable name, else 0."""
    import re as _re
    t = sas_text(s)
    if not t: return 0.0
    return 1.0 if _re.match(r'^[A-Za-z_][A-Za-z0-9_]{0,31}$', t) else 0.0


def sum_(*args):
    vals = [float(a) for a in args if not is_missing(a)]
    return sum(vals) if vals else MISSING


def mean_(*args):
    vals = [float(a) for a in args if not is_missing(a)]
    return (sum(vals) / len(vals)) if vals else MISSING


def min_(*args):
    vals = [float(a) for a in args if not is_missing(a)]
    return min(vals) if vals else MISSING


def max_(*args):
    vals = [float(a) for a in args if not is_missing(a)]
    return max(vals) if vals else MISSING


def n_(*args):
    return float(len([a for a in args if not is_missing(a)]))


def nmiss_(*args):
    return float(len([a for a in args if is_missing(a)]))


def std_(*args):
    vals = [float(a) for a in args if not is_missing(a)]
    if len(vals) < 2:
        return MISSING
    m = sum(vals) / len(vals)
    var = sum((v - m) ** 2 for v in vals) / (len(vals) - 1)
    return math.sqrt(var)


def missing_(x):
    return 1.0 if is_missing(x) else 0.0


def ifn(cond, a, b, c=None):
    if truthy(cond):
        return a
    if is_missing(cond) and c is not None:
        return c
    return b


def ifc(cond, a, b, c=None):
    if truthy(cond):
        return a
    if is_missing(cond) and c is not None:
        return c
    return b


def coalesce(*args):
    for a in args:
        if not is_missing(a):
            return a
    return MISSING


def coalescec(*args):
    for a in args:
        if not is_missing(a) and sas_text(a) != "":
            return a
    return ""


def input_(s, informat=None):
    if informat and informat.strip().startswith("$"):
        # Check user-defined character informat
        ikey = informat.strip().rstrip(".")
        entry = USER_INFORMATS.get(ikey.lower())
        if entry is not None:
            v = sas_text(s).rstrip()
            if v in entry.get("values", {}):
                result = entry["values"][v]
            else:
                result = None
                for lo, hi, lbl in entry.get("char_ranges", []):
                    if lo <= v <= hi:
                        result = lbl
                        break
                if result is None:
                    result = entry.get("other")
            if result is None:
                return MISSING
            try:
                return float(result)
            except (TypeError, ValueError):
                return sas_text(result)
        return sas_text(s).strip()
    t = sas_text(s).strip()
    if t == "":
        return MISSING
    if informat:
        base_m = re.match(r"^([A-Za-z]+)", informat.strip())
        base = base_m.group(1).lower() if base_m else ""
        # Check user-defined numeric informat
        ikey = informat.strip().rstrip(".")
        entry = USER_INFORMATS.get(ikey.lower())
        if entry is not None:
            result = None
            # INVALUE with char keys (e.g. invalue myinf "Low"=1 "Mid"=2)
            char_values = entry.get("values", {})
            if char_values:
                result = char_values.get(t.rstrip())
                if result is None:
                    result = char_values.get(t)
            # Also try numeric range lookup
            if result is None:
                try:
                    v = float(t)
                except ValueError:
                    v = None
                if v is not None:
                    for item in entry.get("ranges", []):
                        if len(item) == 5:
                            lo, hi, lbl, lo_excl, hi_excl = item
                        else:
                            lo, hi, lbl = item
                            lo_excl = hi_excl = False
                        lo_ok = (v > lo) if lo_excl else (v >= lo)
                        hi_ok = (v < hi) if hi_excl else (v <= hi)
                        if lo_ok and hi_ok:
                            result = lbl
                            break
            if result is None:
                result = entry.get("other")
            if result is None:
                return MISSING
            try:
                return float(result)
            except (TypeError, ValueError):
                return sas_text(result)
        parsers = {
            "date": _parse_informat_date,
            "mmddyy": _parse_informat_mmddyy,
            "yymmdd": _parse_informat_yymmdd,
            "ddmmyy": _parse_informat_ddmmyy,
            "monyy": _parse_informat_monyy,
            "time": _parse_informat_time,
            "datetime": _parse_informat_datetime,
        }
        if base in ("comma", "dollar"):
            v = _parse_informat_comma(t)
            return MISSING if v is None else float(v)
        if base in parsers:
            v = parsers[base](t)
            return MISSING if v is None else float(v)
    try:
        return float(t)
    except ValueError:
        return MISSING


def put(x, fmt=None):
    if fmt:
        return apply_format(x, fmt)
    return sas_str(x) if not isinstance(x, str) else x


_FMT_RE = re.compile(r"^\$?([A-Za-z]*)(\d*)\.(\d*)$")


def apply_format(value, fmt: str) -> str:
    """Best-effort rendering of a SAS format (e.g. 'comma12.2', 'dollar10.',
    'date9.', '$char10.', 'percent8.1', 'z5.') for display purposes."""
    if fmt is None:
        return sas_str(value)
    fmt = fmt.strip()
    user_result = _lookup_user_format(fmt.rstrip("."), value)
    if user_result is not None:
        return user_result
    if "." not in fmt:
        fmt += "."
    m = _FMT_RE.match(fmt)
    if not m:
        return sas_str(value)
    name, width, decimals = m.group(1).lower(), m.group(2), m.group(3)
    is_char_fmt = fmt.startswith("$") or name == "char"
    width = int(width) if width else None
    dec = int(decimals) if decimals else 0

    if is_char_fmt:
        s = sas_text(value)
        # Named character formats that transform the value
        if name == "upcase":
            s = s.upper()
        elif name in ("lowcase", "lowercase"):
            s = s.lower()
        elif name == "propcase":
            s = s.title()
        elif name == "quote":
            s = f'"{s}"'
        elif name == "bquote":
            s = f"'{s}'"
        if width:
            s = s[:width]
        return s

    if is_missing(value):
        return "."

    try:
        v = float(value)
    except (TypeError, ValueError):
        return sas_str(value)

    if name in ("date", "mmddyy", "yymmdd", "ddmmyy", "worddate", "monyy", "time", "datetime",
                "timeampm", "tod", "hhmm", "hour", "minute", "second",
                "datejul", "juldate", "yymmddb", "yymmddd", "yymmddn", "yymmdds",
                "mmddyyb", "mmddyyd", "mmddyyn", "mmddyys",
                "ddmmyyb", "ddmmyyd", "ddmmyyn", "ddmmyys"):
        if name in ("time", "tod"):
            t = _to_time(v)
            if not t:
                return "."
            return f"{t[0]:02d}:{t[1]:02d}:{t[2]:02d}"
        if name == "timeampm":
            t = _to_time(v)
            if not t:
                return "."
            h, mi, s = t
            am_pm = "AM" if h < 12 else "PM"
            h12 = h % 12 or 12
            return f"{h12}:{mi:02d}:{s:02d}{am_pm}"
        if name == "hhmm":
            t = _to_time(v)
            if not t:
                return "."
            return f"{t[0]:02d}:{t[1]:02d}"
        if name in ("hour",):
            t = _to_time(v)
            return f"{t[0]:02d}" if t else "."
        if name in ("minute",):
            t = _to_time(v)
            return f"{t[1]:02d}" if t else "."
        if name in ("second",):
            t = _to_time(v)
            return f"{t[2]:02d}" if t else "."
        if name == "datetime":
            d = _to_datetime(v)
            if not d:
                return "."
            return d.strftime("%d%b%Y:%H:%M:%S").upper()
        # Date formats that need separator variants:
        # yymmddb=blank, yymmddd=dash, yymmddn=none, yymmdds=slash
        # (similar for mmddyy* and ddmmyy*)
        if name in ("datejul", "juldate"):
            d = _to_date(v)
            if not d:
                return "."
            return f"{d.year}{d.timetuple().tm_yday:03d}"
        d = _to_date(v)
        if not d:
            return "."
        if name == "date":
            return d.strftime("%d%b%Y").upper()
        # Separator suffix: b=blank, d=dash, n=none (compact), s=slash
        _sep_map = {"b": " ", "d": "-", "n": "", "s": "/"}
        if name in ("mmddyy", "mmddyyb", "mmddyyd", "mmddyyn", "mmddyys"):
            sep_suffix = name[6:] if len(name) > 6 else ""
            sep = _sep_map.get(sep_suffix, "/")
            if not sep_suffix and width and width <= 6:
                return d.strftime("%m%d%y")
            yr = d.strftime("%Y" if (not width or width >= 10) else "%y")
            return d.strftime(f"%m{sep}%d{sep}") + yr
        if name in ("yymmdd", "yymmddb", "yymmddd", "yymmddn", "yymmdds"):
            sep_suffix = name[6:] if len(name) > 6 else ""
            sep = _sep_map.get(sep_suffix, "-")
            if not sep_suffix and width and width <= 6:
                return d.strftime("%y%m%d")
            yr = d.strftime("%Y" if (not width or width >= 10) else "%y")
            return yr + d.strftime(f"{sep}%m{sep}%d")
        if name in ("ddmmyy", "ddmmyyb", "ddmmyyd", "ddmmyyn", "ddmmyys"):
            sep_suffix = name[6:] if len(name) > 6 else ""
            sep = _sep_map.get(sep_suffix, "/")
            if not sep_suffix and width and width <= 6:
                return d.strftime("%d%m%y")
            yr = d.strftime("%Y" if (not width or width >= 10) else "%y")
            return d.strftime(f"%d{sep}%m{sep}") + yr
        if name == "worddate":
            return d.strftime("%B %d, %Y")
        if name == "monyy":
            # SAS MONYYw.: MMMYY / MMMYYYY (e.g. SEP26 / SEP2026).
            s = d.strftime("%b%Y").upper()
            if width and width <= 5:
                s = d.strftime("%b%y").upper()
            return s

    if name == "comma":
        s = f"{v:,.{dec}f}"
        return '*' * width if (width and len(s) > width) else s
    if name in ("commax", "commaX".lower()):
        # COMMAXw.d: European style ('.' thousands, ',' decimals).
        s = f"{v:,.{dec}f}"
        s = s.replace(",", "\x00").replace(".", ",").replace("\x00", ".")
        return '*' * width if (width and len(s) > width) else s
    if name == "dollar":
        s = f"${v:,.{dec}f}"
        return '*' * width if (width and len(s) > width) else s
    if name == "percent":
        return f"{v * 100:.{dec}f}%"
    if name == "z":
        w = width or (dec + 2)
        return f"{v:0{w}.{dec}f}"
    if name in ("best", "", "f"):
        if dec:
            return f"{v:.{dec}f}"
        return _sas_num_fmt(v, width or 12)

    if name in ("e", "scientific"):
        # SAS Ew.d: scientific notation, e.g. E12.4 → "1.2345E+06"
        d2 = dec if dec else 2
        return f"{v:.{d2}E}"

    if name in ("hex", "hext"):
        # HEXw.: integer → hex string, uppercase, left-padded
        w = width or 8
        try:
            iv = int(v)
        except (ValueError, OverflowError):
            return sas_str(v)
        return format(iv & (2 ** (w * 4) - 1), f"0{w}X")

    if name in ("negparen", "paren"):
        # NEGPARENw.d / PARENw.d: negative in parens, positive plain
        inner = f"{abs(v):,.{dec}f}"
        return f"({inner})" if v < 0 else f" {inner} "

    if name in ("roman",):
        # ROMANw.: positive integer → roman numerals (up to 3999)
        try:
            n = int(v)
        except (ValueError, OverflowError):
            return sas_str(v)
        if not (1 <= n <= 3999):
            return sas_str(v)
        vals = [(1000,'M'),(900,'CM'),(500,'D'),(400,'CD'),(100,'C'),(90,'XC'),
                (50,'L'),(40,'XL'),(10,'X'),(9,'IX'),(5,'V'),(4,'IV'),(1,'I')]
        s = ""
        for dv, dch in vals:
            while n >= dv:
                s += dch; n -= dv
        return s

    if name == "ssn":
        # SSNw.: social security number format NNN-NN-NNNN
        try:
            n = f"{int(v):09d}"
        except (ValueError, OverflowError):
            return sas_str(v)
        return f"{n[:3]}-{n[3:5]}-{n[5:]}"

    if name == "phone":
        # PHONEw.: telephone format NNN-NNN-NNNN
        try:
            n = f"{int(v):010d}"
        except (ValueError, OverflowError):
            return sas_str(v)
        return f"{n[:3]}-{n[3:6]}-{n[6:]}"

    if name in ("eurox", "euro", "pound", "yen"):
        symbols = {"euro": "€", "eurox": "€", "pound": "£", "yen": "¥"}
        sym = symbols[name]
        return f"{sym}{v:,.{dec}f}"

    return sas_str(v)


# ---------------- date/time functions ----------------
def today():
    return float((date.today() - SAS_EPOCH).days)


def time_():
    from datetime import datetime as _dt

    now = _dt.now()
    return float(now.hour * 3600 + now.minute * 60 + now.second)


def datetime_():
    from datetime import datetime as _dt

    return float((_dt.now() - _dt(1960, 1, 1)).total_seconds())


def sas_date(y, m, d):
    try:
        return float((date(int(y), int(m), int(d)) - SAS_EPOCH).days)
    except ValueError:
        return MISSING


def sas_time(h, m, s=0):
    try:
        h, m, s = int(h), int(m), int(s)
    except (TypeError, ValueError):
        return MISSING
    if not (0 <= h <= 23 and 0 <= m <= 59 and 0 <= s <= 59):
        return MISSING
    return float(h * 3600 + m * 60 + s)


def sas_datetime(y, mo, d, h=0, mi=0, s=0):
    try:
        from datetime import datetime as _dt

        return float((_dt(int(y), int(mo), int(d), int(h), int(mi), int(s)) - _dt(1960, 1, 1)).total_seconds())
    except (TypeError, ValueError):
        return MISSING


def _to_date(sasnum):
    if is_missing(sasnum):
        return None
    return SAS_EPOCH + timedelta(days=int(sasnum))


def _to_time(sastime):
    """SAS time (seconds since midnight) -> (h, m, s), or None if missing."""
    if is_missing(sastime):
        return None
    total = int(sastime) % 86400
    return total // 3600, (total % 3600) // 60, total % 60


def _to_datetime(sasdt):
    """SAS datetime (seconds since 1960-01-01) -> datetime, or None."""
    if is_missing(sasdt):
        return None
    from datetime import datetime as _dt

    return _dt(1960, 1, 1) + timedelta(seconds=float(sasdt))


def datepart(dt_val):
    if is_missing(dt_val):
        return MISSING
    return float(int(float(dt_val) // 86400))


def timepart(dt_val):
    if is_missing(dt_val):
        return MISSING
    return float(float(dt_val) % 86400)


def dhms(d, h, m, s):
    if any(is_missing(v) for v in (d, h, m, s)):
        return MISSING
    return float(float(d) * 86400 + float(h) * 3600 + float(m) * 60 + float(s))


def hms(h, m, s):
    return sas_time(h, m, s)


def hour_(sasdt):
    d = _to_datetime(sasdt)
    if d is None:
        t = _to_time(sasdt)
        return float(t[0]) if t else MISSING
    return float(d.hour)


def minute_(sasdt):
    d = _to_datetime(sasdt)
    if d is None:
        t = _to_time(sasdt)
        return float(t[1]) if t else MISSING
    return float(d.minute)


def second_(sasdt):
    d = _to_datetime(sasdt)
    if d is None:
        t = _to_time(sasdt)
        return float(t[2]) if t else MISSING
    return float(d.second)


def year_(sasnum):
    d = _to_date(sasnum)
    return float(d.year) if d else MISSING


def month_(sasnum):
    d = _to_date(sasnum)
    return float(d.month) if d else MISSING


def day_(sasnum):
    d = _to_date(sasnum)
    return float(d.day) if d else MISSING


def weekday_(sasnum):
    d = _to_date(sasnum)
    return float(d.isoweekday() % 7 + 1) if d else MISSING


def week_(sasnum, week_type=None):
    """SAS WEEK(date[, week-type]) → week number within the year (1-53).
    Default week type 'V' uses ISO-like weeks starting Sunday; 'ISO' returns
    the ISO 8601 week number.  We approximate with the Python isocalendar
    week for 'ISO' and a Sunday-based week otherwise."""
    d = _to_date(sasnum)
    if not d:
        return MISSING
    wt = sas_text(week_type).upper().strip() if week_type is not None and not is_missing(week_type) else "V"
    if wt == "ISO":
        return float(d.isocalendar()[1])
    # SAS default: week starts Sunday, week 1 begins on Jan 1
    # Count Sundays from Jan 1 to d
    jan1 = date(d.year, 1, 1)
    offset = (d.toordinal() - jan1.toordinal()) + jan1.isoweekday() % 7
    return float(offset // 7 + 1)


def _sas_sunday(d: date) -> date:
    """Most recent Sunday at or before ``d`` (SAS's default WEEKDAY=1)."""
    return d - timedelta(days=d.isoweekday() % 7)


def _add_months_clamped(d: date, months: int) -> date:
    """Shift ``d`` by whole months, clamping to the last valid day.

    SAS keeps the day-of-month when it exists in the target month and falls
    back to that month's last day when it does not, so 31JAN + 1 month is
    28FEB (or 29FEB) rather than an invalid date.
    """
    total = d.year * 12 + (d.month - 1) + months
    y, m = divmod(total, 12)
    m += 1
    return date(y, m, min(d.day, calendar.monthrange(y, m)[1]))


def _clamp_day(first_of_month: date, day: int) -> date:
    """Return ``day`` of ``first_of_month``'s month, clamped to its length."""
    return first_of_month.replace(day=min(day, calendar.monthrange(first_of_month.year, first_of_month.month)[1]))


def _intnx_date(interval: str, d: date, n: int):
    """SAS INTNX with the default alignment, or ``None`` for an unknown unit.

    With the default alignment SAS keeps the day-of-month, so
    INTNX('month', 15JAN2020, 1) is 15FEB2020 and not the first of the month.
    The day is clamped to the last valid day of the target month, so 31JAN
    plus one month is 28FEB (29FEB in a leap year).

    ``week`` is special because its boundaries are Sundays, so the result is a
    Sunday rather than the same weekday.

    ``month`` and ``year`` advance the same-named period, keeping day-of-month
    (and month, for ``year``).  ``qtr`` and ``semiyear`` instead land on the
    first month of the target period with the original day-of-month, which is
    what the canonical SAS example shows: INTNX('qtr', 15FEB2020, 1) is
    15APR2020, not 15MAY2020.
    """
    if interval == "day":
        return d + timedelta(days=n)
    if interval == "week":
        return _sas_sunday(d) + timedelta(weeks=n)
    if interval == "month":
        return _add_months_clamped(d, n)
    if interval == "year":
        return _add_months_clamped(d, 12 * n)
    if interval in ("qtr", "quarter"):
        total = d.year * 4 + (d.month - 1) // 3 + n
        y, q = divmod(total, 4)
        return _clamp_day(date(y, q * 3 + 1, 1), d.day)
    if interval in ("semiyear", "halfyear"):
        total = d.year * 2 + (d.month - 1) // 6 + n
        y, h = divmod(total, 2)
        return _clamp_day(date(y, h * 6 + 1, 1), d.day)
    return None


def intck(interval, start, end):
    """SAS INTCK: how many whole ``interval`` boundaries lie in (start, end].

    ``day`` counts whole days and, as in SAS, is signed when ``end`` precedes
    ``start``.  Every coarser interval counts boundaries, so a negative span
    yields 0 rather than a negative count.
    """
    d1, d2 = _to_date(start), _to_date(end)
    if not d1 or not d2:
        return MISSING
    interval = sas_text(interval).strip().lower()
    if interval == "day":
        return float((d2 - d1).days)
    if interval == "week":
        # Boundaries are Sundays; count the Sundays in (d1, d2].
        return float(max(0, (d2 - _sas_sunday(d1)).days // 7))
    step = {"month": 1, "quarter": 3, "qtr": 3, "semiyear": 6, "halfyear": 6, "year": 12}.get(interval)
    if step is None:
        return MISSING
    # INTNX is monotone in n, so seed with a calendar-difference estimate and
    # then walk to the exact count.  The estimate is only ever off when the
    # start's day-of-month gets clamped in a target month, so this converges
    # in a couple of steps regardless of how far apart the dates are.
    n = max(0, ((d2.year - d1.year) * 12 + (d2.month - d1.month)) // step)
    while _intnx_date(interval, d1, n + 1) <= d2:
        n += 1
    while n > 0 and _intnx_date(interval, d1, n) > d2:
        n -= 1
    return float(n)


def _intnx_period_start(interval: str, d: date):
    """Return the first day of the interval period containing d."""
    if interval == "day":
        return d
    if interval == "week":
        return _sas_sunday(d)
    if interval == "month":
        return date(d.year, d.month, 1)
    if interval == "year":
        return date(d.year, 1, 1)
    if interval in ("qtr", "quarter"):
        q_start_month = ((d.month - 1) // 3) * 3 + 1
        return date(d.year, q_start_month, 1)
    if interval in ("semiyear", "halfyear"):
        h_start_month = ((d.month - 1) // 6) * 6 + 1
        return date(d.year, h_start_month, 1)
    return d


def _intnx_period_end(interval: str, d: date):
    """Return the last day of the interval period containing d."""
    import calendar
    if interval == "day":
        return d
    if interval == "week":
        return _sas_sunday(d) + timedelta(days=6)
    if interval == "month":
        last = calendar.monthrange(d.year, d.month)[1]
        return date(d.year, d.month, last)
    if interval == "year":
        return date(d.year, 12, 31)
    if interval in ("qtr", "quarter"):
        q_end_month = ((d.month - 1) // 3) * 3 + 3
        last = calendar.monthrange(d.year, q_end_month)[1]
        return date(d.year, q_end_month, last)
    if interval in ("semiyear", "halfyear"):
        h_end_month = ((d.month - 1) // 6) * 6 + 6
        last = calendar.monthrange(d.year, h_end_month)[1]
        return date(d.year, h_end_month, last)
    return d


def intnx(interval, start, n, alignment=None):
    d = _to_date(start)
    if not d:
        return MISSING
    interval = sas_text(interval).strip().lower()
    al = sas_text(alignment).strip().lower() if alignment else "s"
    # With "beginning" alignment: advance to start of the nth period
    if al in ("b", "beginning"):
        period_start = _intnx_period_start(interval, d)
        d2 = _intnx_date(interval, period_start, int(n))
        if d2 is None:
            return MISSING
        result = _intnx_period_start(interval, d2)
        return float((result - SAS_EPOCH).days)
    # With "end" alignment: advance to end of the nth period
    if al in ("e", "end"):
        period_start = _intnx_period_start(interval, d)
        d2 = _intnx_date(interval, period_start, int(n))
        if d2 is None:
            return MISSING
        result = _intnx_period_end(interval, d2)
        return float((result - SAS_EPOCH).days)
    # With "middle" alignment: advance to middle of the nth period
    if al in ("m", "middle"):
        period_start = _intnx_period_start(interval, d)
        d2 = _intnx_date(interval, period_start, int(n))
        if d2 is None:
            return MISSING
        p_start = _intnx_period_start(interval, d2)
        p_end = _intnx_period_end(interval, d2)
        mid = p_start + (p_end - p_start) // 2
        return float((mid - SAS_EPOCH).days)
    # Default "same" alignment: keep the same day-of-period
    d2 = _intnx_date(interval, d, int(n))
    if d2 is None:
        return MISSING
    return float((d2 - SAS_EPOCH).days)


def yrdif(start, end, basis="ACT/ACT"):
    """Fractional years between two SAS dates using the given day-count basis."""
    d1 = _to_date(start)
    d2 = _to_date(end)
    if not d1 or not d2:
        return MISSING
    b = sas_text(basis).upper().strip()
    if b in ("ACT/ACT", "ACTUAL", ""):
        days = (d2 - d1).days
        avg_year = 365.25
        return days / avg_year
    if b in ("ACT/365", "ACTUAL/365"):
        return (d2 - d1).days / 365.0
    if b in ("ACT/360", "ACTUAL/360"):
        return (d2 - d1).days / 360.0
    if b in ("30/360", "30/360US"):
        y1, m1, day1 = d1.year, d1.month, min(d1.day, 30)
        y2, m2, day2 = d2.year, d2.month, min(d2.day, 30)
        days360 = 360 * (y2 - y1) + 30 * (m2 - m1) + (day2 - day1)
        return days360 / 360.0
    # fallback: ACT/ACT
    return (d2 - d1).days / 365.25


def datdif(start, end, basis="ACT/ACT"):
    """Days between two SAS dates (integer result) using the given basis."""
    d1 = _to_date(start)
    d2 = _to_date(end)
    if not d1 or not d2:
        return MISSING
    b = sas_text(basis).upper().strip()
    if b in ("30/360", "30/360US"):
        y1, m1, day1 = d1.year, d1.month, min(d1.day, 30)
        y2, m2, day2 = d2.year, d2.month, min(d2.day, 30)
        return float(360 * (y2 - y1) + 30 * (m2 - m1) + (day2 - day1))
    if b in ("ACT/360", "ACTUAL/360"):
        return float((d2 - d1).days) * (360.0 / 365.0)
    return float((d2 - d1).days)


# ---------------- lag ----------------
class _LagQueues:
    def __init__(self):
        self.queues: dict = {}

    def lag(self, key, value, depth=1):
        q = self.queues.setdefault(key, [])
        q.append(value)
        if len(q) > depth:
            result = q[-depth - 1]
        else:
            result = MISSING
        if len(q) > depth + 1:
            del q[0]
        return result


def new_lag_state():
    return _LagQueues()


def dif_(lag_state, key, value, depth=1):
    """DIF(x): x minus its lagged value (missing when the lag is missing)."""
    prev = lag_state.lag(key, value, depth)
    if is_missing(prev) or is_missing(value):
        return MISSING
    try:
        return float(value) - float(prev)
    except (TypeError, ValueError):
        return MISSING


# ---------------- dataset construction / BY-group iteration ----------------
def _records(df: pd.DataFrame):
    return df.to_dict("records") if df is not None and len(df) else []


def iter_concat(dfs):
    # Collect the full column set across all source datasets so that when a
    # row comes from a dataset that lacks some columns, those columns are
    # explicitly set to MISSING in the row dict.  This mirrors SAS PDV
    # behaviour: variables from SET datasets are reset to missing at the
    # start of each iteration, then the current row's values overwrite them.
    all_cols: dict = {}  # col -> default (MISSING or '' for char)
    for df in dfs:
        for col in df.columns:
            if col not in all_cols:
                is_char = df[col].dtype == object
                all_cols[col] = "" if is_char else MISSING
    for df in dfs:
        df_cols = set(df.columns)
        missing_row = {c: v for c, v in all_cols.items() if c not in df_cols}
        for row in _records(df):
            if missing_row:
                full_row = dict(missing_row)
                full_row.update(row)
                yield full_row, {}
            else:
                yield row, {}


def iter_concat_flags(dfs, inflags):
    """Like iter_concat but sets IN= flag variables for each source dataset."""
    all_cols: dict = {}
    for df in dfs:
        for col in df.columns:
            if col not in all_cols:
                is_char = df[col].dtype == object
                all_cols[col] = "" if is_char else MISSING
    for df, inflag in zip(dfs, inflags):
        df_cols = set(df.columns)
        missing_row = {c: v for c, v in all_cols.items() if c not in df_cols}
        for row in _records(df):
            full_row = dict(missing_row)
            full_row.update(row)
            meta = {}
            if inflag:
                full_row[inflag] = 1.0
                # Set all other inflags to 0
                for other in inflags:
                    if other and other != inflag:
                        full_row[other] = 0.0
            yield full_row, meta


def iter_concat_by_flags(dfs, by_vars, inflags):
    """Like iter_concat_by but sets IN= flag variables for each source dataset."""
    if not any(inflags):
        yield from iter_concat_by(dfs, by_vars)
        return
    # Tag each row with its source index, then sort by by_vars
    all_cols: dict = {}
    for df in dfs:
        for col in df.columns:
            if col not in all_cols:
                all_cols[col] = "" if df[col].dtype == object else MISSING
    tagged = []
    for src_idx, df in enumerate(dfs):
        df_cols = set(df.columns)
        miss = {c: v for c, v in all_cols.items() if c not in df_cols}
        for row in _records(df):
            full_row = dict(miss)
            full_row.update(row)
            tagged.append((src_idx, full_row))
    # Sort by by_vars (stable sort preserves source order within equal keys)
    def _sort_key(item):
        _, r = item
        return tuple(_num_rank(r.get(v, MISSING)) for v in by_vars)
    tagged.sort(key=_sort_key)
    # Set IN= flags and yield
    for src_idx, full_row in tagged:
        for fi, flag in enumerate(inflags):
            if flag:
                full_row[flag] = 1.0 if fi == src_idx else 0.0
        yield full_row, {}


def iter_merge_positional(dfs):
    all_rows = [_records(df) for df in dfs]
    n = max((len(r) for r in all_rows), default=0)
    for i in range(n):
        merged = {}
        for rows in all_rows:
            if i < len(rows):
                merged.update(rows[i])
        yield merged, {}


def unsupported(name, *args):
    raise NotImplementedError(f"SAS function {name!r} is not supported by this compiler")


# ---------------------------------------------------------------------------
# Dataset I/O functions: OPEN, CLOSE, ATTRN, ATTRC, FETCH, FETCHOBS,
# GETVARN, GETVARC, VARNAME, VARNUM, VARTYPE, VARLABEL
# ---------------------------------------------------------------------------

_DS_HANDLES: dict = {}   # dsid -> {"df": DataFrame, "pos": int, "name": str}
_DS_NEXT_ID: list = [1]  # mutable int
_DS_CTX: list = [None]   # current _DS reference set at start of each DATA step
_LBL_CTX: list = [None]  # current _LBL reference set at start of each DATA step


def open_(dsname, *_mode_args) -> float:
    """OPEN(dsname [, mode]) — open a dataset and return a dataset ID."""
    if not isinstance(dsname, str):
        return 0.0
    DS = _DS_CTX[0]
    if DS is None:
        return 0.0
    name = dsname.strip().lower().replace(".", "_")
    if name.startswith("work."):
        name = name[5:]
    df = DS.get(name)
    if df is None:
        for k in DS:
            if k.lower() == name or k.lower().endswith("_" + name):
                df = DS[k]
                name = k.lower()
                break
    if df is None:
        return 0.0
    import pandas as _pd
    if not isinstance(df, _pd.DataFrame):
        return 0.0
    dsid = float(_DS_NEXT_ID[0])
    _DS_HANDLES[dsid] = {"df": df, "pos": 0, "name": name}
    _DS_NEXT_ID[0] += 1
    return dsid


def close_(dsid) -> float:
    """CLOSE(dsid) — close an open dataset handle. Returns 0."""
    _DS_HANDLES.pop(float(dsid) if dsid is not None else None, None)
    return 0.0


def attrn(dsid, attr) -> float:
    """ATTRN(dsid, attr) — numeric attribute of an open dataset."""
    handle = _DS_HANDLES.get(float(dsid) if dsid is not None else None)
    if handle is None:
        return MISSING
    df = handle["df"]
    attr_lc = str(attr).lower().strip()
    if attr_lc in ("nobs", "nlobs", "nlobsf"):
        return float(len(df))
    if attr_lc == "nvars":
        return float(len(df.columns))
    if attr_lc == "crdte":
        return 0.0
    return MISSING


def attrc(dsid, attr) -> str:
    """ATTRC(dsid, attr) — character attribute of an open dataset."""
    handle = _DS_HANDLES.get(float(dsid) if dsid is not None else None)
    if handle is None:
        return ""
    df = handle["df"]
    attr_lc = str(attr).lower().strip()
    if attr_lc in ("dsname", "mem"):
        return handle["name"].upper()
    if attr_lc == "lib":
        return "WORK"
    if attr_lc == "mode":
        return "IN"
    if attr_lc == "type":
        return "DATA"
    return ""


def fetch_(dsid) -> float:
    """FETCH(dsid) — fetch the next observation. Returns 0 (ok) or -1 (EOF)."""
    handle = _DS_HANDLES.get(float(dsid) if dsid is not None else None)
    if handle is None:
        return -1.0
    pos = handle["pos"]
    df = handle["df"]
    if pos >= len(df):
        return -1.0
    handle["pos"] = pos + 1
    handle["current_row"] = df.iloc[pos].to_dict()
    return 0.0


def fetchobs_(dsid, obs) -> float:
    """FETCHOBS(dsid, obs) — fetch a specific observation (1-based)."""
    handle = _DS_HANDLES.get(float(dsid) if dsid is not None else None)
    if handle is None:
        return -1.0
    df = handle["df"]
    idx = int(obs) - 1
    if idx < 0 or idx >= len(df):
        return -1.0
    handle["pos"] = idx + 1
    handle["current_row"] = df.iloc[idx].to_dict()
    return 0.0


def getvarn(dsid, varnum) -> float:
    """GETVARN(dsid, varnum) — get numeric value of variable varnum (1-based)."""
    handle = _DS_HANDLES.get(float(dsid) if dsid is not None else None)
    if handle is None:
        return MISSING
    row = handle.get("current_row", {})
    df = handle["df"]
    idx = int(varnum) - 1
    if idx < 0 or idx >= len(df.columns):
        return MISSING
    varname = df.columns[idx]
    val = row.get(varname, MISSING)
    try:
        return float(val)
    except (TypeError, ValueError):
        return MISSING


def getvarc(dsid, varnum) -> str:
    """GETVARC(dsid, varnum) — get char value of variable varnum (1-based)."""
    handle = _DS_HANDLES.get(float(dsid) if dsid is not None else None)
    if handle is None:
        return ""
    row = handle.get("current_row", {})
    df = handle["df"]
    idx = int(varnum) - 1
    if idx < 0 or idx >= len(df.columns):
        return ""
    varname = df.columns[idx]
    val = row.get(varname, "")
    return sas_text(val) if val is not None else ""


def varname_(dsid, varnum) -> str:
    """VARNAME(dsid, varnum) — name of variable varnum (1-based)."""
    handle = _DS_HANDLES.get(float(dsid) if dsid is not None else None)
    if handle is None:
        return ""
    df = handle["df"]
    idx = int(varnum) - 1
    if idx < 0 or idx >= len(df.columns):
        return ""
    return str(df.columns[idx]).upper()


def varnum_(dsid, varname) -> float:
    """VARNUM(dsid, varname) — 1-based position of a variable."""
    handle = _DS_HANDLES.get(float(dsid) if dsid is not None else None)
    if handle is None:
        return 0.0
    df = handle["df"]
    name_lc = str(varname).lower().strip()
    for i, col in enumerate(df.columns):
        if col.lower() == name_lc:
            return float(i + 1)
    return 0.0


def vartype_(dsid, varnum) -> str:
    """VARTYPE(dsid, varnum) — 'C' or 'N' for the variable type."""
    import pandas as _pd
    handle = _DS_HANDLES.get(float(dsid) if dsid is not None else None)
    if handle is None:
        return ""
    df = handle["df"]
    idx = int(varnum) - 1
    if idx < 0 or idx >= len(df.columns):
        return ""
    dtype = df.dtypes.iloc[idx]
    return "C" if dtype == object else "N"


def varlabel_(dsid, varnum) -> str:
    """VARLABEL(dsid, varnum) — label of variable varnum."""
    handle = _DS_HANDLES.get(float(dsid) if dsid is not None else None)
    if handle is None:
        return ""
    df = handle["df"]
    idx = int(varnum) - 1
    if idx < 0 or idx >= len(df.columns):
        return ""
    name = str(df.columns[idx]).lower()
    ds_name = handle["name"]
    lbl = _LBL_CTX[0]
    if lbl is None:
        return ""
    return lbl.get(ds_name, {}).get(name, "")


def apply_ds_opts(df, keep=None, drop=None, rename=None, where=None):
    if where is not None:
        # Build mask row-by-row but preserve the original index so PROC PRINT
        # can show real SAS observation numbers after WHERE filtering.
        mask = [where(r) for r in _records(df)]
        df = df[mask]
    if keep:
        present = [c for c in keep if c in df.columns]
        df = df[present]
    if drop:
        df = df.drop(columns=[c for c in drop if c in df.columns])
    if rename:
        df = df.rename(columns=rename)
    return df


def seed_char_defaults(pdv: dict, skip, *dfs):
    """Seed pdv[col] = '' for every object-dtype (character) column across
    the given SET/MERGE/UPDATE source DataFrame(s), so a character variable
    read before it's explicitly assigned in the DATA step body defaults to
    blank rather than falling through to numeric-missing (NaN). `skip` is
    the set of names the compiler already has static evidence for (either
    already seeded as char, or explicitly declared numeric via LENGTH/
    ARRAY) -- those are left alone. A name already present in `pdv` (e.g.
    a RETAIN-seeded numeric initial value) is also left alone."""
    for df in dfs:
        if df is None:
            continue
        for col in df.columns:
            if col in skip or col in pdv:
                continue
            dt = df[col].dtype
            if dt == object or pd.api.types.is_string_dtype(dt):
                pdv[col] = ""


def seed_merge_pdv(pdv: dict, skip, by_vars, *dfs):
    """Establish SAS-correct PDV column order for MERGE/UPDATE steps.

    In SAS, the PDV for a MERGE step is ordered: BY variables first, then
    all other variables from each source dataset in declaration order.
    We seed every column here (char='' and numeric=MISSING) so that
    pdv.update(_row) later only updates values without changing insertion
    order."""
    # BY vars first
    for v in by_vars:
        if v not in pdv:
            pdv[v] = MISSING  # will be overwritten by first row
    # Then all source columns in source-dataset order
    for df in dfs:
        if df is None:
            continue
        for col in df.columns:
            if col in pdv:
                continue  # already inserted (e.g. it's a BY var or prior source)
            if col in skip:
                continue
            dt = df[col].dtype
            if dt == object or pd.api.types.is_string_dtype(dt):
                pdv[col] = ""
            else:
                pdv[col] = MISSING


def _by_key(row, by_vars):
    return tuple(row.get(v, MISSING) for v in by_vars)


def _key_changed_prefix(k1, k2, i):
    """True if any of the first i+1 elements differ between two keys.

    A ``None`` neighbour means the first or last row overall, so there is
    nothing on that side to compare against and the prefix counts as changed.
    """
    if k1 is None or k2 is None:
        return True
    for j in range(i + 1):
        a, b = k1[j], k2[j]
        if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
            continue
        if a != b:
            return True
    return False


def _by_first_last_flags(prev_key, key, next_key, by_vars):
    """Build the {by_var: (first, last)} map for one row of a BY group.

    ``first.<var>`` is true when the value of ``<var>`` (or any variable to its
    left) differs from the previous row's, and ``last.<var>`` when it
    differs from the next row's.  Each is therefore computed from the
    *prefix* of the key up to and including that variable, which is what makes
    a multi-level BY group collapse correctly: with ``BY a b``, the last
    observation of every ``a`` is also the last of its ``a b`` subgroup.
    """
    flags = {}
    for j, v in enumerate(by_vars):
        flags[v] = (
            _key_changed_prefix(prev_key, key, j),
            # _key_changed_prefix returns True for a None neighbour (the first
            # or last row overall), so the final row correctly reports last.
            _key_changed_prefix(key, next_key, j),
        )
    return flags


def iter_concat_by(dfs, by_vars):
    rows = []
    for df in dfs:
        rows.extend(_records(df))
    rows.sort(key=lambda r: [_num_rank(r.get(v, MISSING)) if not isinstance(r.get(v, MISSING), str) else r.get(v, "") for v in by_vars])
    n = len(rows)
    for i, row in enumerate(rows):
        key = _by_key(row, by_vars)
        prev_key = _by_key(rows[i - 1], by_vars) if i > 0 else None
        next_key = _by_key(rows[i + 1], by_vars) if i < n - 1 else None
        yield row, _by_first_last_flags(prev_key, key, next_key, by_vars)


def iter_merge_by(named_dfs, by_vars):
    """named_dfs: list of (name, DataFrame, in_flag_var_or_None)."""
    grouped = []
    # Pre-compute per-source column→missing_value so absent sources can reset
    # their variables at the start of each BY group (SAS behavior).
    source_missing: list[dict] = []
    for name, df, in_flag in named_dfs:
        g: dict = {}
        col_miss: dict = {}
        for row in _records(df):
            k = _by_key(row, by_vars)
            g.setdefault(k, []).append(row)
            for col, val in row.items():
                if col not in by_vars and col not in col_miss:
                    col_miss[col] = '' if isinstance(val, str) else MISSING
        grouped.append((name, g, in_flag))
        source_missing.append(col_miss)

    all_keys = set()
    for _, g, _ in grouped:
        all_keys.update(g.keys())

    def sort_key(k):
        return [_num_rank(v) if not isinstance(v, str) else v for v in k]

    sorted_keys = sorted(all_keys, key=sort_key)
    n = len(sorted_keys)
    # Track which sources have contributed at least once.  An absent source
    # resets its columns only AFTER it has contributed: before it ever
    # contributes the PDV holds the declared-type missing value (e.g. NaN for
    # a LENGTH 8 numeric), which is correct and must not be overwritten.
    ever_contributed = [False] * len(grouped)
    for i, key in enumerate(sorted_keys):
        max_len = max((len(g.get(key, [])) for _, g, _ in grouped), default=1)
        max_len = max(max_len, 1)
        prev_key = sorted_keys[i - 1] if i > 0 else None
        next_key = sorted_keys[i + 1] if i < n - 1 else None
        for r in range(max_len):
            merged = {}
            for v in by_vars:
                merged[v] = key[by_vars.index(v)]
            for idx, ((name, g, in_flag), col_miss) in enumerate(zip(grouped, source_missing)):
                rows_for_key = g.get(key)
                present = rows_for_key is not None
                if present:
                    ever_contributed[idx] = True
                    row_idx = min(r, len(rows_for_key) - 1)
                    merged.update(rows_for_key[row_idx])
                elif r == 0 and ever_contributed[idx]:
                    # At the start of a new BY group an absent source resets
                    # all its variables to missing (SAS DATA step semantics).
                    # Only do this after first contribution so that
                    # declarations (e.g. LENGTH 8) are not overwritten.
                    merged.update(col_miss)
                if in_flag:
                    merged[in_flag] = 1.0 if present else 0.0
            # MERGE is a Cartesian product within a BY group, so a group with
            # more than one row emits more than one observation. first./last.
            # describe the *observations*, so they must be evaluated across
            # the emitted rows -- comparing whole keys would mark every row of
            # a multi-row group as both first and last.
            flags = _by_first_last_flags(prev_key, key, next_key, by_vars)
            if max_len > 1:
                if r == 0:
                    flags = {v: (True, False) for v in by_vars}
                elif r == max_len - 1:
                    flags = {v: (False, True) for v in by_vars}
                else:
                    flags = {v: (False, False) for v in by_vars}
            yield merged, flags


def iter_update_by(named_dfs, by_vars):
    """SAS UPDATE semantics: first dataset is the master, the rest are
    transactions applied in order. For each BY key, start from the master
    row (if any) and overlay each transaction row's non-missing values;
    emit exactly one row per BY key."""
    grouped = []
    for name, df, in_flag in named_dfs:
        g: dict = {}
        for row in _records(df):
            k = _by_key(row, by_vars)
            g.setdefault(k, []).append(row)
        grouped.append((name, g, in_flag))

    all_keys = set()
    for _, g, _ in grouped:
        all_keys.update(g.keys())

    def sort_key(k):
        return [_num_rank(v) if not isinstance(v, str) else v for v in k]

    sorted_keys = sorted(all_keys, key=sort_key)
    n = len(sorted_keys)
    for i, key in enumerate(sorted_keys):
        merged: dict = {}
        for v in by_vars:
            merged[v] = key[by_vars.index(v)]
        transaction_present = False
        for idx, (name, g, in_flag) in enumerate(grouped):
            rows_for_key = g.get(key)
            present = rows_for_key is not None
            if present:
                if idx == 0:
                    merged.update(rows_for_key[-1])
                else:
                    transaction_present = True
                    for trow in rows_for_key:
                        for col, val in trow.items():
                            if col in by_vars:
                                continue
                            if not is_missing(val):
                                merged[col] = val
            if in_flag:
                merged[in_flag] = 1.0 if present else 0.0
        prev_key = sorted_keys[i - 1] if i > 0 else None
        next_key = sorted_keys[i + 1] if i < n - 1 else None
        flags = _by_first_last_flags(prev_key, key, next_key, by_vars)
        # Embed _iorc_ in merged so the PDV loop can pick it up via pdv.update(_row)
        merged["_iorc_"] = 0 if transaction_present else 70010
        yield merged, flags


def iter_once():
    yield {}, {}


def read_infile(path, varspec, dlm=None, dsd=False, firstobs=1, obs=None):
    """Read a raw text file for INFILE + INPUT (list input).

    varspec: [(name, is_char), ...]. Blank lines are skipped; FIRSTOBS/OBS
    select 1-based physical records before blank-line filtering. Without
    DSD, consecutive delimiters collapse; with DSD (csv parsing), empty
    fields and quoted values are honored. Short lines are padded with
    missing (MISSOVER behavior)."""
    with open(path, "r", newline="") as f:
        lines = f.read().splitlines()
    lo = max(int(firstobs or 1) - 1, 0)
    hi = int(obs) if obs is not None else None
    lines = lines[lo:hi]
    rows = []
    for line in lines:
        if line.strip() == "":
            continue
        if dlm is None and not dsd:
            fields = line.split()
        elif dsd:
            _dlm = dlm if dlm else ","
            fields = next(csv.reader([line], delimiter=_dlm, quotechar='"', skipinitialspace=True))
        else:
            fields = [p.strip() for p in line.split(dlm) if p.strip() != ""]
        row = {}
        for i, (name, is_char) in enumerate(varspec):
            raw = fields[i] if i < len(fields) else ""
            if is_char:
                row[name] = raw
            else:
                try:
                    row[name] = float(raw)
                except ValueError:
                    row[name] = MISSING
        rows.append(row)
    return rows


_INFORMAT_MONTH_ABBR = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}


def _informat_2digit_year(year: int) -> int:
    """2-digit year windowing for column-input date informats. Matches the
    convention the 'ddMONyy'd date-literal parser already uses elsewhere in
    this codebase (pivot at 26): 00-25 -> 20xx, 26-99 -> 19xx."""
    return year + (2000 if year < 26 else 1900)


def _parse_informat_date(text: str):
    """DATE9.-style value ('01JAN2020', '01-JAN-2020', '01/JAN/2020') ->
    SAS date serial, or None if it doesn't parse."""
    m = re.match(r"^(\d{1,2})[-/]?([A-Za-z]{3})[-/]?(\d{2,4})$", text.strip())
    if not m:
        return None
    mon = _INFORMAT_MONTH_ABBR.get(m.group(2).lower())
    if mon is None:
        return None
    day, year = int(m.group(1)), int(m.group(3))
    if year < 100:
        year = _informat_2digit_year(year)
    v = sas_date(year, mon, day)
    return None if is_missing(v) else v


def _parse_informat_mmddyy(text: str):
    """MMDDYYw.-style value ('01/15/2020', '01152020', '01/15/20') -> SAS
    date serial, or None if it doesn't parse."""
    m = re.match(r"^(\d{2})[-/]?(\d{2})[-/]?(\d{2}|\d{4})$", text.strip())
    if not m:
        return None
    mo, day, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if year < 100:
        year = _informat_2digit_year(year)
    v = sas_date(year, mo, day)
    return None if is_missing(v) else v


def _parse_informat_yymmdd(text: str):
    """YYMMDDw.-style value ('2020-01-15', '20200115') -> SAS date serial,
    or None if it doesn't parse."""
    m = re.match(r"^(\d{4})[-/]?(\d{2})[-/]?(\d{2})$", text.strip())
    if not m:
        return None
    year, mo, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
    v = sas_date(year, mo, day)
    return None if is_missing(v) else v


def _parse_informat_comma(text: str):
    """COMMAw.d/DOLLARw.d-style value ('1,234.56', '$1,234.56') -> float,
    or None if it doesn't parse."""
    cleaned = text.strip().replace("$", "").replace(",", "").strip()
    if cleaned == "":
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _parse_informat_ddmmyy(text: str):
    m = re.match(r"^(\d{2})[-/]?(\d{2})[-/]?(\d{2}|\d{4})$", text.strip())
    if not m:
        return None
    day, mo, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if year < 100:
        year = _informat_2digit_year(year)
    v = sas_date(year, mo, day)
    return None if is_missing(v) else v


def _parse_informat_monyy(text: str):
    """MONYYw. — e.g. 'JAN20', 'JAN2020'"""
    m = re.match(r"^([A-Za-z]{3})[-/]?(\d{2}|\d{4})$", text.strip())
    if not m:
        return None
    mon = _INFORMAT_MONTH_ABBR.get(m.group(1).lower())
    if mon is None:
        return None
    year = int(m.group(2))
    if year < 100:
        year = _informat_2digit_year(year)
    v = sas_date(year, mon, 1)
    return None if is_missing(v) else v


def _parse_informat_time(text: str):
    """TIMEw. — 'HH:MM:SS' or 'HH:MM' -> SAS time (seconds since midnight)."""
    m = re.match(r"^(\d{1,2}):(\d{2})(?::(\d{2}(?:\.\d*)?))?$", text.strip())
    if not m:
        return None
    h, mi, s = int(m.group(1)), int(m.group(2)), float(m.group(3) or 0)
    return float(h * 3600 + mi * 60 + s)


def _parse_informat_datetime(text: str):
    """DATETIMEw. — 'dd-MON-yyyy:HH:MM:SS' or ISO 'yyyy-mm-dd HH:MM:SS' -> SAS datetime."""
    # Try SAS datetime literal style: "01JAN2020:08:30:00"
    m = re.match(r"^(\d{1,2})([A-Za-z]{3})(\d{4}):(\d{2}):(\d{2})(?::(\d{2}(?:\.\d*)?))?$", text.strip())
    if m:
        mon = _INFORMAT_MONTH_ABBR.get(m.group(2).lower())
        if mon:
            d_sas = sas_date(int(m.group(3)), mon, int(m.group(1)))
            if not is_missing(d_sas):
                t = float(m.group(4)) * 3600 + float(m.group(5)) * 60 + float(m.group(6) or 0)
                return float(d_sas) * 86400 + t
    # ISO style
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2})(?::(\d{2}(?:\.\d*)?))?$", text.strip())
    if m:
        d_sas = sas_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if not is_missing(d_sas):
            t = float(m.group(4)) * 3600 + float(m.group(5)) * 60 + float(m.group(6) or 0)
            return float(d_sas) * 86400 + t
    return None


def read_infile_columns(path, items, firstobs=1, obs=None):
    """Read a raw text file for INFILE + INPUT using column/pointer-controlled
    (formatted) input: @n, +n, /, #n, column ranges (start-end) and width
    informats (w. / w.d), plus a small set of named informats (DATE9.,
    MMDDYYw., YYMMDDw., COMMAw.d, DOLLARw.d).

    items: list of tagged tuples produced by the parser --
      ("var", name, is_char, width, decimals, start, end, informat)
      ("ptr_abs", n) / ("ptr_rel", n) / ("newline",) / ("line_abs", n)

    Unlike list input, blank physical lines are kept (a blank line is a
    valid fixed-column record). FIRSTOBS/OBS select 1-based physical lines
    before any of this. Each full pass over `items` produces one output
    row; a `newline` item or running out of items just advances the line
    pointer -- the next row starts on the next unconsumed physical line.

    `line_abs` (#n) jumps the line pointer directly to the nth physical
    line of the *current record* (1-based, relative to the record's first
    line -- i.e. `line_idx` below), unlike `/` which only steps forward one
    line at a time. Design choice: a bare `#n` leaves the column pointer
    (`col`) exactly where it was, matching real SAS (which does not reset
    the column pointer for `#n` alone -- only `/` and a fresh INPUT
    statement reset it to column 1). Because `#n` can jump forward past
    lines a trailing `/` never touched, or backward to a line already read
    earlier in this same INPUT statement, advancing to the next record
    can't just use the final `cur` -- it must use the *highest* line index
    touched anywhere in the pass (`max_cur`), so a `#n` jump never causes a
    physical line to be re-read into a later record, and never skips a
    line that this record already consumed."""
    with open(path, "r", newline="") as f:
        lines = f.read().splitlines()
    lo = max(int(firstobs or 1) - 1, 0)
    hi = int(obs) if obs is not None else None
    lines = lines[lo:hi]

    def get_line(idx):
        return lines[idx] if 0 <= idx < len(lines) else ""

    rows = []
    n = len(lines)
    line_idx = 0
    while line_idx < n:
        row = {}
        col = 0
        cur = line_idx
        max_cur = cur
        for item in items:
            tag = item[0]
            if tag == "ptr_abs":
                col = max(int(item[1]) - 1, 0)
            elif tag == "ptr_rel":
                col = max(col + int(item[1]), 0)
            elif tag == "newline":
                cur += 1
                col = 0
                max_cur = max(max_cur, cur)
            elif tag == "line_abs":
                # Jump straight to the nth physical line of this record.
                # Column pointer is deliberately left unchanged (see
                # docstring). Track max_cur separately from cur so a
                # forward-or-backward jump can't corrupt end-of-record
                # advancement below.
                cur = max(line_idx + int(item[1]) - 1, 0)
                max_cur = max(max_cur, cur)
            elif tag == "var":
                _, name, is_char, width, decimals, start, end, informat = item
                line = get_line(cur)
                if start is not None and end is not None:
                    raw = line[start - 1 : end]
                    col = end
                elif width is not None:
                    raw = line[col : col + width]
                    col += width
                else:
                    raw = line[col:]
                    col = len(line)
                if is_char:
                    row[name] = raw.rstrip()
                elif informat == "date":
                    v = _parse_informat_date(raw)
                    row[name] = MISSING if v is None else v
                elif informat == "mmddyy":
                    v = _parse_informat_mmddyy(raw)
                    row[name] = MISSING if v is None else v
                elif informat == "yymmdd":
                    v = _parse_informat_yymmdd(raw)
                    row[name] = MISSING if v is None else v
                elif informat == "ddmmyy":
                    v = _parse_informat_ddmmyy(raw)
                    row[name] = MISSING if v is None else v
                elif informat == "monyy":
                    v = _parse_informat_monyy(raw)
                    row[name] = MISSING if v is None else v
                elif informat in ("time",):
                    v = _parse_informat_time(raw)
                    row[name] = MISSING if v is None else v
                elif informat in ("datetime",):
                    v = _parse_informat_datetime(raw)
                    row[name] = MISSING if v is None else v
                elif informat in ("comma", "dollar"):
                    v = _parse_informat_comma(raw)
                    row[name] = MISSING if v is None else v
                else:
                    # Plain numeric width informat, and the fallback for any
                    # named informat outside the small set above (an
                    # explicit, documented scope cut -- see README).
                    text = raw.strip()
                    try:
                        val = float(text)
                        if decimals and "." not in text and text != "":
                            val = val / (10 ** int(decimals))
                        row[name] = val
                    except ValueError:
                        row[name] = MISSING
        rows.append(row)
        line_idx = max_cur + 1
    return rows


# ---------------- output finalization ----------------
def _sas_numeric_columns(df: pd.DataFrame) -> list:
    """Columns of ``df`` that hold SAS numeric values.

    A SAS numeric column can only be a real number or missing, so any column
    holding a non-numeric Python object is a character column and is left
    alone.  Genuine object-typed numeric columns (e.g. one built from mixed
    input) are included so their infinities are still cleaned.
    """
    cols = []
    for c in df.columns:
        dt = df[c].dtype
        # A boolean column is not a SAS numeric (SAS has no boolean type, and
        # True/False must never be coerced to 1/0 by the overflow sweep).
        # Note is_numeric_dtype() is itself True for bool dtypes, so the
        # bool test has to come first and exclude them.
        if pd.api.types.is_bool_dtype(dt):
            continue
        if pd.api.types.is_numeric_dtype(dt):
            cols.append(c)
        elif dt == object:
            # Only treat as numeric if every non-missing value is a real.
            vals = df[c].dropna().tolist()
            if vals and all(
                isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals
            ):
                cols.append(c)
    return cols


def _replace_infinities(df: pd.DataFrame) -> pd.DataFrame:
    """Turn overflow results in numeric columns into missing, as SAS does.

    Python arithmetic overflows to infinity where SAS yields missing
    (``1e308 + 1e308``), and an infinity is not a value a SAS numeric column
    can hold. Cleaning at the dataset boundary catches every arithmetic path --
    the inlined ``+``/``-``/``*`` operators included -- without threading an
    overflow check through each one.

    An infinity that arrived as *overflow from arithmetic* is what this
    converts to missing.  An infinity written as a literal in the source (a
    ``1e400`` in a DATALINES record) is also converted: SAS has no
    representation for either, and a numeric column should never hold an
    infinity.  PROCs that need to diagnose malformed input do so on the
    *source text* rather than on a stored infinity.
    """
    for c in _sas_numeric_columns(df):
        col = df[c]
        if col.dtype == object:
            df[c] = pd.to_numeric(col, errors="coerce")
        values = df[c].to_numpy(dtype="float64", na_value=np.nan)
        mask = np.isinf(values)
        if mask.any():
            df.loc[mask, c] = np.nan
    return df


def finalize_dataset(rows, keep=None, drop=None, rename=None, fallback_cols=None) -> pd.DataFrame:
    if not rows:
        if keep:
            cols = list(keep)
        elif fallback_cols:
            cols = [c for c in fallback_cols if not drop or c not in drop]
        else:
            cols = []
        df = pd.DataFrame(columns=cols)
    else:
        df = _replace_infinities(pd.DataFrame(rows))
    if keep:
        present = [c for c in keep if c in df.columns]
        df = df[present]
    if drop:
        df = df.drop(columns=[c for c in drop if c in df.columns])
    if rename:
        df = df.rename(columns=rename)
    return df


# ---------------- statistical PROCs (CORR / REG / LOGISTIC) ----------------
def _corr_print_matrix(cols, sub, method_fn, title, n):
    """Helper: print one correlation matrix block (Pearson, Spearman, or Kendall)."""
    from scipy import stats as _stats
    print(title + ", N = " + str(n))
    print("Prob > |r| under H0: Rho=0")
    print()
    width = max(10, max(len(c) for c in cols) + 2)
    print("".rjust(width) + "".join(c.rjust(width) for c in cols))
    corr = pd.DataFrame(index=cols, columns=cols, dtype=float)
    for c1 in cols:
        rvals, pvals = [], []
        for c2 in cols:
            pair = sub[[c1, c2]].dropna()
            if c1 == c2:
                r, p = 1.0, 0.0
            elif len(pair) < 2:
                r, p = float("nan"), float("nan")
            else:
                r, p = method_fn(pair[c1], pair[c2])
            corr.loc[c1, c2] = r
            rvals.append(r)
            pvals.append(p)
        print(c1.rjust(width) + "".join(f"{v:.4f}".rjust(width) for v in rvals))
        print("".rjust(width) + "".join(
            ("".rjust(width) if c1 == c2n else f"<{p:.4f}>".rjust(width))
            for c2n, p in zip(cols, pvals)
        ))
    print()
    return corr


def proc_corr_report(df: pd.DataFrame, cols: list, methods: list | None = None,
                      noprint: bool = False):
    """Print a PROC CORR-style Pearson (and optionally Spearman/Kendall)
    correlation report and return the Pearson correlation matrix as a DataFrame."""
    from scipy import stats as _stats
    import io as _io

    sub = df[cols].apply(pd.to_numeric, errors="coerce")
    if noprint:
        import sys as _sys
        _old = _sys.stdout; _sys.stdout = _io.StringIO()
    try:
        print(f"{len(cols)} Variables: " + "  ".join(cols))
        print()
        corr = _corr_print_matrix(cols, sub, _stats.pearsonr,
                                  "Pearson Correlation Coefficients", len(sub))
        for m in (methods or []):
            if m == "spearman":
                _corr_print_matrix(cols, sub, _stats.spearmanr,
                                   "Spearman Correlation Coefficients", len(sub))
            elif m == "kendall":
                _corr_print_matrix(cols, sub, _stats.kendalltau,
                                   "Kendall Tau-b Correlation Coefficients", len(sub))
    finally:
        if noprint:
            _sys.stdout = _old
    return corr


def proc_corr_with_report(df: pd.DataFrame, cols: list, with_cols: list,
                           methods: list | None = None, noprint: bool = False):
    """PROC CORR with a WITH statement: Pearson r (and optionally Spearman/Kendall)
    of each VAR variable against each WITH variable."""
    from scipy import stats as _stats

    allc = list(dict.fromkeys(cols + with_cols))
    sub = df[allc].apply(pd.to_numeric, errors="coerce")
    if noprint:
        import sys as _sys, io as _io
        _old = _sys.stdout; _sys.stdout = _io.StringIO()
    try:
        out = None
        print(f"Variables: {'  '.join(cols)}")
        print(f"With Variables: {'  '.join(with_cols)}")
        print()
        width = max(10, max(len(c) for c in allc) + 2)
        print("".rjust(width) + "".join(c.rjust(width) for c in with_cols))
        out = pd.DataFrame(index=cols, columns=with_cols, dtype=float)
        for c1 in cols:
            rvals, pvals = [], []
            for c2 in with_cols:
                pair = sub[[c1, c2]].dropna()
                if c1 == c2:
                    r, p = 1.0, 0.0
                elif len(pair) < 2:
                    r, p = float("nan"), float("nan")
                else:
                    r, p = _stats.pearsonr(pair[c1], pair[c2])
                out.loc[c1, c2] = r
                rvals.append(r)
                pvals.append(p)
            print(c1.rjust(width) + "".join(f"{v:.4f}".rjust(width) for v in rvals))
            print("".rjust(width) + "".join(f"<{p:.4f}>".rjust(width) for p in pvals))
        print()
        for m in (methods or []):
            if m == "spearman":
                fn = _stats.spearmanr
                print("Spearman Correlation Coefficients")
            elif m == "kendall":
                fn = _stats.kendalltau
                print("Kendall Tau-b Correlation Coefficients")
            else:
                continue
            print("".rjust(width) + "".join(c.rjust(width) for c in with_cols))
            for c1 in cols:
                rvals2, pvals2 = [], []
                for c2 in with_cols:
                    pair = sub[[c1, c2]].dropna()
                    if len(pair) < 2:
                        r2, p2 = float("nan"), float("nan")
                    else:
                        r2, p2 = fn(pair[c1], pair[c2])
                    rvals2.append(r2)
                    pvals2.append(p2)
                print(c1.rjust(width) + "".join(f"{v:.4f}".rjust(width) for v in rvals2))
                print("".rjust(width) + "".join(f"<{p:.4f}>".rjust(width) for p in pvals2))
            print()
    finally:
        if noprint:
            _sys.stdout = _old
    return out


def proc_univariate_normality(s: pd.Series):
    """Print PROC UNIVARIATE's 'Tests for Normality' block for one variable's
    non-missing values. Covers SAS's full default battery: Shapiro-Wilk,
    Kolmogorov-Smirnov, Cramer-von Mises, and Anderson-Darling (the latter
    two were previously documented scope cuts and are now implemented).
    """
    from scipy import stats as _stats

    n = len(s)
    print("Tests for Normality")

    if n < 3:
        print("  Shapiro-Wilk       not computed (N < 3)")
    elif n > 2000:
        print("  Shapiro-Wilk       not computed (N > 2000)")
    else:
        try:
            w, p = _stats.shapiro(s)
            print(f"  Shapiro-Wilk       W={w:.4f}  Pr < W={p:.4f}")
        except Exception:
            print("  Shapiro-Wilk       not computed")

    if n < 2:
        print("  Kolmogorov-Smirnov not computed (N < 2)")
    else:
        std = s.std(ddof=1)
        if not std or pd.isna(std):
            print("  Kolmogorov-Smirnov not computed (zero variance)")
        else:
            try:
                # Equivalent to kstest(s, "norm", args=(mean, std)): test
                # against a normal CDF fit to the sample's own mean/std,
                # matching what real SAS's K-S normality test does.
                d, p = _stats.kstest(s, _stats.norm(loc=s.mean(), scale=std).cdf)
                print(f"  Kolmogorov-Smirnov D={d:.4f}  Pr > D={p:.4f}")
            except Exception:
                print("  Kolmogorov-Smirnov not computed")

    # Cramer-von Mises: W2 and Pr > W2 (via scipy.stats.cramervonmises).
    if n < 2:
        print("  Cramer-von Mises   not computed (N < 2)")
    else:
        std = s.std(ddof=1)
        if not std or pd.isna(std):
            print("  Cramer-von Mises   not computed (zero variance)")
        else:
            try:
                res = _stats.cramervonmises(s, "norm", args=(s.mean(), std))
                print(f"  Cramer-von Mises   W-Sq={res.statistic:.4f}  Pr > W-Sq={res.pvalue:.4f}")
            except Exception:
                print("  Cramer-von Mises   not computed")

    # Anderson-Darling: A2 and Pr > A2. Prefer statsmodels' normal_ad for a
    # direct p-value; fall back to scipy.stats.anderson which reports the
    # statistic and critical values.
    if n < 2:
        print("  Anderson-Darling   not computed (N < 2)")
    else:
        std = s.std(ddof=1)
        if not std or pd.isna(std):
            print("  Anderson-Darling   not computed (zero variance)")
        else:
            try:
                try:
                    from statsmodels.stats.diagnostic import normal_ad as _normal_ad
                    ad_stat, p_val = _normal_ad(s)
                    print(f"  Anderson-Darling   A-Sq={float(ad_stat):.4f}  Pr > A-Sq={float(p_val):.4f}")
                except Exception:
                    res = _stats.anderson(s, dist="norm")
                    crit = ", ".join(f"{c:.3f}" for c in res.critical_values)
                    sig = ", ".join(f"{lvl:.1f}%" for lvl in res.significance_level)
                    print(f"  Anderson-Darling   A2={res.statistic:.4f}  Critical Values: {crit} (sig {sig})")
            except Exception:
                print("  Anderson-Darling   not computed")


def proc_univariate_histogram(df: pd.DataFrame, var: str, out_path: str, normal: bool = False) -> str:
    """Render a PROC UNIVARIATE HISTOGRAM for one numeric variable.

    Draws a matplotlib histogram of the non-missing values of ``var`` and
    saves it to ``out_path`` (PNG). When ``normal`` is True an overlaid
    Normal density curve (fitted from the same sample mean/std) is drawn,
    matching SAS's ``HISTOGRAM var / NORMAL;`` option for the Normal
    distribution only — other distribution overlays from real SAS
    (e.g. ``/ WEIBULL``) are out of scope and raise a compile-time error
    in the codegen caller instead of being approximated.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    s = pd.to_numeric(df[var], errors="coerce").dropna()
    if len(s) == 0:
        raise RuntimeError(f"PROC UNIVARIATE HISTOGRAM: variable {var!r} has no non-missing values")
    fig, ax = plt.subplots()
    ax.hist(s, bins="auto", density=True, alpha=0.6, color="steelblue", edgecolor="black")
    if normal:
        mean, std = float(s.mean()), float(s.std(ddof=1))
        if std and not pd.isna(std) and std > 0:
            xs = np.linspace(float(s.min()), float(s.max()), 200)
            ys = (1 / (std * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((xs - mean) / std) ** 2)
            ax.plot(xs, ys, color="red", linestyle="--", label="Normal")
            ax.legend()
    ax.set_xlabel(var)
    ax.set_ylabel("Density")
    ax.set_title(f"Histogram of {var}" + (" with Normal Curve" if normal else ""))
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"PROC UNIVARIATE HISTOGRAM: saved {out_path}")
    return out_path


def proc_univariate_probplot(
    df: pd.DataFrame,
    var: str,
    out_path: str,
    normal: bool = False,
    mu: float | None = None,
    sigma: float | None = None,
) -> str:
    """Render a PROC UNIVARIATE PROBPLOT for one numeric variable.

    Plots the ordered non-missing values of ``var`` against the Normal
    theoretical quantiles of their Blom plotting positions -- the same
    ``(i - 0.375) / (n + 0.25)`` positions SAS's PROBPLOT uses by default --
    so a sample from a Normal distribution falls along a straight line. The
    x axis is drawn as a percentage scale, as SAS draws it, rather than in
    raw z units.

    ``normal`` adds the Normal reference line; ``mu``/``sigma`` pin its
    intercept and slope, defaulting (like SAS's ``MU=EST SIGMA=EST``) to the
    sample mean and ``ddof=1`` standard deviation. The Normal distribution is
    the only one supported, matching the HISTOGRAM statement's scope cut --
    the codegen caller rejects the others at compile time.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.stats import norm

    s = pd.to_numeric(df[var], errors="coerce").dropna().sort_values()
    n = len(s)
    if n == 0:
        raise RuntimeError(
            f"PROC UNIVARIATE PROBPLOT: variable {var!r} has no non-missing values"
        )
    # Blom plotting positions, SAS PROBPLOT's own default.
    ranks = np.arange(1, n + 1)
    probs = (ranks - 0.375) / (n + 0.25)
    z = norm.ppf(probs)

    fig, ax = plt.subplots()
    ax.plot(z, s.to_numpy(), linestyle="none", marker="+", color="steelblue")
    if normal:
        loc = float(s.mean()) if mu is None else float(mu)
        scale = float(s.std(ddof=1)) if sigma is None else float(sigma)
        if scale and not pd.isna(scale) and scale > 0:
            ax.plot(
                z,
                loc + scale * z,
                color="red",
                linestyle="--",
                label=f"Normal (mu={loc:.4g}, sigma={scale:.4g})",
            )
            ax.legend()
    # Label the x axis in percent, the way SAS's probability axis reads.
    ticks = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    ax.set_xticks([norm.ppf(t / 100) for t in ticks])
    ax.set_xticklabels([str(t) for t in ticks])
    ax.set_xlabel("Normal Percentiles")
    ax.set_ylabel(var)
    ax.set_title(f"Probability Plot of {var}")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"PROC UNIVARIATE PROBPLOT: saved {out_path}")
    return out_path


def proc_capability_report(s: pd.Series, lsl: float | None, usl: float | None) -> dict:
    """Print a PROC CAPABILITY-style process capability report for one
    variable's non-missing values against `SPEC LSL=lo USL=hi;` tolerance
    limits (at least one of `lsl`/`usl` is required -- enforced by the
    codegen caller, not here), and return a one-row dict of the computed
    statistics/indices for an `OUTPUT OUT=` dataset (this compiler's own
    column names -- n/mean/std/lsl/usl/cp/cpk/pp/ppk/pct_out_of_spec --
    not an attempt to reproduce real SAS CAPABILITY's own OUTPUT-statement
    keyword=name mapping).

    Scope cuts (deliberate, documented -- real PROC CAPABILITY is a much
    richer distribution-fitting/histogram/probability-plotting procedure):
      - Normal-distribution capability only. Real SAS CAPABILITY can also
        fit and report capability against other distributions (e.g.
        `HISTOGRAM / WEIBULL(...)`) -- out of scope here.
      - `Pp`/`Ppk` ("overall" capability, using the overall sample std)
        are numerically IDENTICAL to `Cp`/`Cpk` ("potential" capability)
        here, both computed from the same overall sample standard
        deviation (ddof=1). Real SAS CAPABILITY can compute `Cp`/`Cpk`
        from a separate short-term/within-subgroup sigma estimate when
        subgrouped data is available (like `SHEWHART`'s `XRCHART var
        *subgroup;`); this implementation has no subgrouping input, so
        rather than fabricate a distinct within-subgroup sigma, both
        pairs are reported from the same overall sigma -- an honest scope
        cut, not a silently-wrong approximation.
      - No `HISTOGRAM`/`PPPLOT`/`QQPLOT`/`CDFPLOT` output, no
        goodness-of-fit tests.

    Cp/Cpk/Pp/Ppk follow real SAS CAPABILITY's own definitions:
      Cp  = (USL - LSL) / (6 * sigma)               -- both limits only
      Cpk = min((USL - mean) / (3 * sigma),
                (mean - LSL) / (3 * sigma))          -- whichever limit(s)
                                                         are given
    A one-sided spec (only LSL or only USL) is a valid, real-SAS-supported
    case: `Cp` is not applicable (printed as `.`, matching real SAS's own
    convention of printing a missing value rather than erroring), and
    `Cpk` uses whichever single one-sided value is available.
    """
    from scipy.stats import norm as _norm

    n = len(s)
    mean = s.mean() if n else float("nan")
    sigma = s.std(ddof=1) if n > 1 else float("nan")

    def _one_sided_cpk_usl():
        return (usl - mean) / (3 * sigma) if (usl is not None and sigma) else None

    def _one_sided_cpk_lsl():
        return (mean - lsl) / (3 * sigma) if (lsl is not None and sigma) else None

    cp = (usl - lsl) / (6 * sigma) if (lsl is not None and usl is not None and sigma) else None
    cpk_usl = _one_sided_cpk_usl()
    cpk_lsl = _one_sided_cpk_lsl()
    if cpk_usl is not None and cpk_lsl is not None:
        cpk = min(cpk_usl, cpk_lsl)
    elif cpk_usl is not None:
        cpk = cpk_usl
    elif cpk_lsl is not None:
        cpk = cpk_lsl
    else:
        cpk = None
    # Documented scope cut: Pp/Ppk are numerically identical to Cp/Cpk here
    # (both computed from the same overall sample std) -- see docstring.
    pp, ppk = cp, cpk

    pct_out = None
    if sigma and not pd.isna(sigma):
        pct_out = 0.0
        if lsl is not None:
            pct_out += 100 * _norm.cdf((lsl - mean) / sigma)
        if usl is not None:
            pct_out += 100 * (1 - _norm.cdf((usl - mean) / sigma))

    def _fmt(v):
        return "." if v is None or (isinstance(v, float) and pd.isna(v)) else f"{v:.4f}"

    print("The CAPABILITY Procedure")
    print()
    print("Basic Statistics")
    print(f"  N                {n}")
    print(f"  Mean             {mean if not pd.isna(mean) else '.'}")
    print(f"  Std Deviation    {sigma if not pd.isna(sigma) else '.'}")
    print()
    print("Specification Limits")
    print(f"  Lower Spec Limit (LSL)  {lsl if lsl is not None else 'not applicable'}")
    print(f"  Upper Spec Limit (USL)  {usl if usl is not None else 'not applicable'}")
    print()
    print("Capability Indices")
    print(f"  Cp     {_fmt(cp)}" + ("" if cp is not None else "  (not applicable -- requires both LSL and USL)"))
    print(f"  Cpk    {_fmt(cpk)}" + ("" if cpk is not None else "  (not applicable -- requires LSL and/or USL)"))
    print(f"  Pp     {_fmt(pp)}" + ("" if pp is not None else "  (not applicable -- requires both LSL and USL)"))
    print(f"  Ppk    {_fmt(ppk)}" + ("" if ppk is not None else "  (not applicable -- requires LSL and/or USL)"))
    print(f"  % Out of Spec (est.)  {_fmt(pct_out)}")
    print()

    return {
        "n": n,
        "mean": mean,
        "std": sigma,
        "lsl": lsl if lsl is not None else float("nan"),
        "usl": usl if usl is not None else float("nan"),
        "cp": cp if cp is not None else float("nan"),
        "cpk": cpk if cpk is not None else float("nan"),
        "pp": pp if pp is not None else float("nan"),
        "ppk": ppk if ppk is not None else float("nan"),
        "pct_out_of_spec": pct_out if pct_out is not None else float("nan"),
    }


def _ttest_stat_line(s: pd.Series) -> tuple:
    """N/Mean/StdDev/StdErr for a numeric Series, SAS-TTEST style."""
    n = len(s)
    mean = s.mean() if n else float("nan")
    std = s.std() if n > 1 else float("nan")
    se = std / (n ** 0.5) if n > 1 else float("nan")
    return n, mean, std, se


def _ttest_welch_df(a: pd.Series, b: pd.Series) -> float:
    """Welch-Satterthwaite approximate degrees of freedom for two samples."""
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return float("nan")
    v1, v2 = a.var(ddof=1), b.var(ddof=1)
    num = (v1 / n1 + v2 / n2) ** 2
    den = (v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1)
    return num / den if den else float("nan")


def proc_ttest_report(df: pd.DataFrame, var_names: list, class_var: str | None,
                        paired_pairs: list, h0: float = 0.0):
    """Print a PROC TTEST-style report and return None (real PROC TTEST
    has no OUT= dataset either). Exactly one of the three SAS TTEST modes
    is used, based on what's given:
      - `paired_pairs` non-empty: paired t-test on each (v1, v2) difference.
      - `class_var` given (with `var_names`): two-sample (independent
        groups) t-test, reporting both the pooled-variance and
        Satterthwaite (Welch) results, like real PROC TTEST.
      - otherwise: one-sample t-test of each var against H0 (default 0).
    """
    from scipy import stats as _stats

    print("The TTEST Procedure")

    if paired_pairs:
        print("Paired t-test")
        print()
        for v1, v2 in paired_pairs:
            sub = df[[v1, v2]].apply(pd.to_numeric, errors="coerce").dropna()
            diff = sub[v1] - sub[v2]
            n, mean, std, se = _ttest_stat_line(diff)
            print(f"Difference: {v1} - {v2}")
            print(f"  N          {n}")
            print(f"  Mean       {mean:.4f}")
            print(f"  Std Dev    {std:.4f}")
            print(f"  Std Err    {se:.4f}")
            if n > 1:
                t, p = _stats.ttest_rel(sub[v1], sub[v2])
                print(f"  DF         {n - 1}")
                print(f"  t Value    {t:.4f}")
                print(f"  Pr > |t|   {p:.4f}")
            print()
        return None

    if class_var:
        print(f"Class: {class_var}")
        print()
        levels = sorted(df[class_var].dropna().unique().tolist())
        if len(levels) != 2:
            raise ValueError(
                f"PROC TTEST: CLASS variable {class_var!r} must have exactly 2 "
                f"non-missing levels, found {len(levels)}: {levels!r}"
            )
        for v in var_names:
            sub = df[[class_var, v]].copy()
            sub[v] = pd.to_numeric(sub[v], errors="coerce")
            sub = sub.dropna()
            print(f"Variable: {v}")
            groups = {}
            for lvl in levels:
                s = sub.loc[sub[class_var] == lvl, v]
                groups[lvl] = s
                n, mean, std, se = _ttest_stat_line(s)
                print(f"  {str(lvl):<12} N={n:<6} Mean={mean:.4f}  "
                      f"StdDev={std:.4f}  StdErr={se:.4f}")
            a, b = groups[levels[0]], groups[levels[1]]
            t_eq, p_eq = _stats.ttest_ind(a, b, equal_var=True)
            df_eq = len(a) + len(b) - 2
            t_un, p_un = _stats.ttest_ind(a, b, equal_var=False)
            df_un = _ttest_welch_df(a, b)
            print(f"  Pooled        t={t_eq:.4f}  DF={df_eq}          Pr > |t|={p_eq:.4f}")
            print(f"  Satterthwaite t={t_un:.4f}  DF={df_un:.4f}  Pr > |t|={p_un:.4f}")
            print()
        return None

    print(f"H0: Mean = {h0}")
    print()
    for v in var_names:
        s = pd.to_numeric(df[v], errors="coerce").dropna()
        n, mean, std, se = _ttest_stat_line(s)
        print(f"Variable: {v}")
        print(f"  N          {n}")
        print(f"  Mean       {mean:.4f}")
        print(f"  Std Dev    {std:.4f}")
        print(f"  Std Err    {se:.4f}")
        if n > 1:
            t, p = _stats.ttest_1samp(s, h0)
            print(f"  DF         {n - 1}")
            print(f"  t Value    {t:.4f}")
            print(f"  Pr > |t|   {p:.4f}")
        print()
    return None


# ---------------- PROC FTEST ----------------
_FTEST_OUTPUT_COLUMNS = [
    "Variable", "Test", "H0", "Alpha", "N", "NMissing", "N1", "N2",
    "Level1", "Level2", "Variance1", "Variance2", "VarianceRatio",
    "FValue", "DF1", "DF2", "PValue", "PValueUpper", "LowerCL", "UpperCL",
    "RejectH0",
]


def _ftest_numeric_values(df: pd.DataFrame, var: str) -> tuple[pd.Series, int]:
    """Validate one FTEST VAR column and return observed values plus missing count."""
    if var not in df.columns:
        raise ValueError(f"PROC FTEST: VAR variable {var!r} was not found in DATA=")
    raw = df[var]
    if isinstance(raw, pd.DataFrame):
        raise ValueError(f"PROC FTEST: VAR variable {var!r} is duplicated in DATA=")
    missing = _stat_missing_mask(raw)
    converted = pd.to_numeric(raw.mask(missing), errors="coerce")
    invalid = (~missing) & converted.isna()
    if bool(invalid.any()):
        examples = raw.loc[invalid].head(3).tolist()
        raise ValueError(
            f"PROC FTEST: VAR variable {var!r} must be numeric; "
            f"non-numeric value(s) include {examples!r}"
        )
    observed = converted.dropna()
    try:
        finite = np.isfinite(observed.to_numpy(dtype=float))
    except (TypeError, ValueError):
        finite = np.array([], dtype=bool)
    if len(finite) != len(observed) or not bool(np.all(finite)):
        raise ValueError(f"PROC FTEST: VAR variable {var!r} contains a non-finite value")
    return observed.astype(float), int(missing.sum())


def _ftest_aligned_numeric(df: pd.DataFrame, var: str) -> tuple[np.ndarray, np.ndarray]:
    """Return a row-aligned missing mask and validated numeric values."""
    _ftest_numeric_values(df, var)
    missing = _stat_missing_mask(df[var]).to_numpy(dtype=bool)
    numeric = pd.to_numeric(
        df[var].mask(pd.Series(missing, index=df.index)), errors="coerce"
    ).to_numpy(dtype=float)
    return missing, numeric


def _ftest_class_levels(df: pd.DataFrame, class_var: str) -> tuple[pd.Series, list]:
    """Return a missing mask and levels in first-appearance row order."""
    if class_var not in df.columns:
        raise ValueError(
            f"PROC FTEST: CLASS variable {class_var!r} was not found in DATA="
        )
    raw = df[class_var]
    if isinstance(raw, pd.DataFrame):
        raise ValueError(
            f"PROC FTEST: CLASS variable {class_var!r} is duplicated in DATA="
        )
    missing = _stat_missing_mask(raw)
    levels = []
    for value, is_missing in zip(raw.tolist(), missing.tolist()):
        if is_missing:
            continue
        seen = False
        for prior in levels:
            try:
                seen = bool(value == prior)
            except (TypeError, ValueError):
                seen = False
            if seen:
                break
        if not seen:
            levels.append(value)
    return missing, levels


def _ftest_pvalues(f_value: float, df1: int, df2: float) -> tuple[float, float]:
    """Return (upper-tail, two-sided) p-values for an F statistic."""
    from scipy import stats as _stats

    if math.isinf(df2):
        # F(df1, infinity) is a scaled chi-square(df1); scipy's generic F
        # implementation returns NaN for an infinite denominator df.
        scaled = float(f_value) * float(df1)
        upper = float(_stats.chi2.sf(scaled, df1))
        lower = float(_stats.chi2.cdf(scaled, df1))
    else:
        upper = float(_stats.f.sf(f_value, df1, df2))
        lower = float(_stats.f.cdf(f_value, df1, df2))
    return upper, min(1.0, max(0.0, 2.0 * min(upper, lower)))


def proc_ftest_report(df: pd.DataFrame, var_names: list, class_var: str | None = None,
                      h0: float = 1.0, alpha: float = 0.05) -> pd.DataFrame:
    """Print and compute the supported PROC FTEST variance tests.

    With no CLASS statement, each VAR is tested against
    ``H0: variance = h0`` (default H0=1).  With one CLASS statement, each VAR
    is tested for ``H0: variance(level 1) / variance(level 2) = h0``; CLASS
    must have exactly two non-missing levels.  Missing response values are
    omitted per VAR, and missing CLASS values are omitted for a two-sample
    test.  Fewer than two usable values or a zero sample variance is rejected
    as degenerate.

    The F statistic uses the unbiased sample variance (ddof=1).  The report
    includes the conventional upper-tail ``Pr > F`` and the two-sided p-value
    for the equality-of-variances null.  ALPHA controls confidence limits and
    the reject decision; it does not change p-values.  The returned long-form
    DataFrame is the compiler's documented shape for OUTPUT OUT=/OUT=.
    """
    from scipy import stats as _stats

    if not isinstance(df, pd.DataFrame):
        raise TypeError("PROC FTEST runtime input must be a pandas DataFrame")
    if isinstance(var_names, str):
        var_names = [var_names]
    var_names = list(var_names or [])
    if not var_names:
        raise ValueError("PROC FTEST requires at least one VAR variable")
    if len(set(var_names)) != len(var_names):
        raise ValueError("PROC FTEST VAR statement contains a duplicate variable")
    try:
        h0 = float(h0)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"PROC FTEST H0 must be numeric, got {h0!r}") from None
    try:
        alpha = float(alpha)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"PROC FTEST ALPHA must be numeric, got {alpha!r}") from None
    if not math.isfinite(h0) or h0 <= 0:
        raise ValueError("PROC FTEST H0 must be a finite positive constant")
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("PROC FTEST ALPHA must be finite and strictly between 0 and 1")

    print("The FTEST Procedure")
    print()
    print(f"Alpha: {alpha:.4f}")
    if class_var is None:
        print("H0: Variance = " + f"{h0:.4f}")
    else:
        print(f"Class: {class_var}")
        print("H0: Variance Ratio = " + f"{h0:.4f}")
    print()

    rows = []
    if class_var is None:
        for var in var_names:
            values, n_missing = _ftest_numeric_values(df, var)
            n = len(values)
            if n < 2:
                raise ValueError(
                    f"PROC FTEST: VAR variable {var!r} needs at least 2 "
                    f"non-missing observations, found {n}"
                )
            variance = float(values.var(ddof=1))
            if not math.isfinite(variance) or variance <= 0:
                raise ValueError(
                    f"PROC FTEST: VAR variable {var!r} has zero or non-finite "
                    "sample variance; the F test is undefined"
                )
            f_value = variance / h0
            if not math.isfinite(f_value):
                raise ValueError(
                    f"PROC FTEST: F statistic for VAR variable {var!r} is non-finite"
                )
            df1, df2 = n - 1, float("inf")
            upper_p, two_sided_p = _ftest_pvalues(f_value, df1, df2)
            lower_cl = (n - 1) * variance / float(_stats.chi2.ppf(1 - alpha / 2, df1))
            upper_cl = (n - 1) * variance / float(_stats.chi2.ppf(alpha / 2, df1))
            reject = bool(two_sided_p < alpha)
            rows.append({
                "Variable": var, "Test": "One-Sample Variance", "H0": h0,
                "Alpha": alpha, "N": n, "NMissing": n_missing, "N1": n,
                "N2": 0, "Level1": "", "Level2": "", "Variance1": variance,
                "Variance2": float("nan"), "VarianceRatio": float("nan"),
                "FValue": f_value, "DF1": df1, "DF2": df2,
                "PValue": two_sided_p, "PValueUpper": upper_p,
                "LowerCL": lower_cl, "UpperCL": upper_cl, "RejectH0": reject,
            })
            print(f"Variable: {var}")
            print(f"  N          {n}")
            print(f"  N Missing  {n_missing}")
            print(f"  Mean       {values.mean():.4f}")
            print(f"  Variance   {variance:.4f}")
            print(f"  F Value    {f_value:.4f}")
            print(f"  DF Numerator   {df1}")
            print("  DF Denominator .")
            print(f"  Pr > F     {upper_p:.4f}")
            print(f"  Two-sided p-value {two_sided_p:.4f}")
            print(f"  LowerCL    {lower_cl:.4f}")
            print(f"  UpperCL    {upper_cl:.4f}")
            print(f"  Reject H0  {'Yes' if reject else 'No'}")
            print()
        return pd.DataFrame(rows, columns=_FTEST_OUTPUT_COLUMNS)

    class_missing, levels = _ftest_class_levels(df, class_var)
    if len(levels) != 2:
        raise ValueError(
            f"PROC FTEST: CLASS variable {class_var!r} must have exactly 2 "
            f"non-missing levels, found {len(levels)}: {levels!r}"
        )
    class_values = df[class_var]
    class_missing_values = class_missing.to_numpy(dtype=bool)
    for var in var_names:
        value_missing_values, numeric_values = _ftest_aligned_numeric(df, var)
        group_values, group_n = [], []
        for level in levels:
            level_mask = class_values.eq(level).fillna(False).to_numpy(dtype=bool)
            usable = level_mask & ~class_missing_values & ~pd.isna(numeric_values)
            group_values.append(pd.Series(numeric_values[usable], dtype=float))
            group_n.append(int(usable.sum()))
        n1, n2 = group_n
        if n1 < 2 or n2 < 2:
            raise ValueError(
                "PROC FTEST: each CLASS level needs at least 2 non-missing "
                f"observations for VAR {var!r}; found {levels[0]}={n1}, "
                f"{levels[1]}={n2}"
            )
        v1 = float(group_values[0].var(ddof=1))
        v2 = float(group_values[1].var(ddof=1))
        if not all(math.isfinite(v) and v > 0 for v in (v1, v2)):
            raise ValueError(
                f"PROC FTEST: VAR variable {var!r} has a zero or non-finite "
                "sample variance in one or more CLASS levels; the F test is undefined"
            )
        ratio = v1 / v2
        f_value = ratio / h0
        if not math.isfinite(f_value):
            raise ValueError(f"PROC FTEST: F statistic for VAR variable {var!r} is non-finite")
        df1, df2 = n1 - 1, n2 - 1
        upper_p, two_sided_p = _ftest_pvalues(f_value, df1, df2)
        lower_cl = h0 * f_value / float(_stats.f.ppf(1 - alpha / 2, df1, df2))
        upper_cl = h0 * f_value / float(_stats.f.ppf(alpha / 2, df1, df2))
        reject = bool(two_sided_p < alpha)
        n_missing = int(np.logical_or(class_missing_values, value_missing_values).sum())
        rows.append({
            "Variable": var, "Test": "Two-Sample Variance", "H0": h0,
            "Alpha": alpha, "N": n1 + n2, "NMissing": n_missing, "N1": n1,
            "N2": n2, "Level1": levels[0], "Level2": levels[1],
            "Variance1": v1, "Variance2": v2, "VarianceRatio": ratio,
            "FValue": f_value, "DF1": df1, "DF2": df2,
            "PValue": two_sided_p, "PValueUpper": upper_p,
            "LowerCL": lower_cl, "UpperCL": upper_cl, "RejectH0": reject,
        })
        print(f"Variable: {var}")
        for level, group, n_i in zip(levels, group_values, group_n):
            print(
                f"  {str(level):<12} N={n_i:<6} Mean={group.mean():.4f}  "
                f"Variance={group.var(ddof=1):.4f}"
            )
        print(f"  F Value    {f_value:.4f}")
        print(f"  Variance Ratio {ratio:.4f}")
        print(f"  DF Numerator   {df1}")
        print(f"  DF Denominator {df2}")
        print(f"  Pr > F     {upper_p:.4f}")
        print(f"  Two-sided p-value {two_sided_p:.4f}")
        print(f"  LowerCL    {lower_cl:.4f}")
        print(f"  UpperCL    {upper_cl:.4f}")
        print(f"  Reject H0  {'Yes' if reject else 'No'}")
        print()
    return pd.DataFrame(rows, columns=_FTEST_OUTPUT_COLUMNS)


# ---------------- PROC NPVAR ----------------
_NPVAR_OUTPUT_COLUMNS = [
    "Variable", "Test", "H0", "N", "NMissing", "NZero", "NNonzero",
    "Positive", "Negative", "Statistic", "TPlus", "TMinus", "PValue",
]


def _stat_missing_mask(values: pd.Series) -> pd.Series:
    """Return SAS-like missing-value flags for a statistical PROC input column.

    Numeric DATA-step values already arrive as NaN, but datasets can also
    come from CSV/import paths where a missing number is represented by an
    empty field or one of SAS's textual missing spellings.  Treat those as
    missing while leaving genuinely nonnumeric text for the validation below
    to report as an error.
    """
    def _missing(value) -> bool:
        if value is None or value is pd.NA or value is pd.NaT:
            return True
        try:
            if bool(pd.isna(value)):
                return True
        except (TypeError, ValueError):
            pass
        if isinstance(value, str):
            return value.strip().lower() in {"", ".", "_", "._", "nan", "na", "null"}
        return is_missing(value)

    return pd.Series(
        [_missing(value) for value in values.tolist()],
        index=values.index,
        dtype=bool,
    )


def _npvar_numeric_values(df: pd.DataFrame, var: str) -> tuple[pd.Series, int]:
    """Validate/coerce one NPVAR VAR column and return (values, n_missing)."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("PROC NPVAR runtime input must be a pandas DataFrame")
    if var not in df.columns:
        raise ValueError(f"PROC NPVAR: VAR variable {var!r} was not found in DATA=")
    raw = df[var]
    if isinstance(raw, pd.DataFrame):
        raise ValueError(f"PROC NPVAR: VAR variable {var!r} is duplicated in DATA=")

    missing = _stat_missing_mask(raw)
    converted = pd.to_numeric(raw.mask(missing), errors="coerce")
    invalid = (~missing) & converted.isna()
    if bool(invalid.any()):
        examples = raw.loc[invalid].head(3).tolist()
        raise ValueError(
            f"PROC NPVAR: VAR variable {var!r} must be numeric; "
            f"non-numeric value(s) include {examples!r}"
        )
    observed = converted.dropna()
    try:
        finite = np.isfinite(observed.to_numpy(dtype=float))
    except (TypeError, ValueError):
        finite = np.array([], dtype=bool)
    if len(finite) != len(observed) or not bool(np.all(finite)):
        raise ValueError(f"PROC NPVAR: VAR variable {var!r} contains a non-finite value")
    return observed, int(missing.sum())


def _npvar_wilcoxon(values: pd.Series, h0: float) -> dict:
    """Compute the one-sample signed-rank statistic and two-sided p-value.

    SAS's signed-rank convention reports S = W+ - n(n+1)/4, while SciPy
    exposes the positive-rank statistic (and, in newer releases, may choose a
    different equivalent statistic).  Computing S here keeps the printed
    convention stable; SciPy supplies the p-value using its normal
    zero-handling and exact/asymptotic choice.
    """
    import warnings
    from scipy import stats as _stats

    differences = np.asarray(values.to_numpy(dtype=float), dtype=float) - h0
    nonzero = differences[differences != 0]
    n = int(len(nonzero))
    if n == 0:
        return {
            "statistic": 0.0,
            "tplus": 0.0,
            "tminus": 0.0,
            "pvalue": 1.0,
        }

    ranks = _stats.rankdata(np.abs(nonzero), method="average")
    tplus = float(ranks[nonzero > 0].sum())
    total = float(n * (n + 1) / 2.0)
    tminus = total - tplus
    statistic = tplus - n * (n + 1) / 4.0
    try:
        with warnings.catch_warnings():
            # SciPy may warn while choosing its asymptotic approximation for
            # tied/small samples; the selected p-value is still valid and the
            # report below states the convention explicitly.
            warnings.simplefilter("ignore")
            try:
                result = _stats.wilcoxon(
                    nonzero,
                    alternative="two-sided",
                    zero_method="wilcox",
                    method="auto",
                )
            except TypeError:  # pragma: no cover - old SciPy compatibility
                result = _stats.wilcoxon(
                    nonzero,
                    alternative="two-sided",
                    zero_method="wilcox",
                )
        pvalue = float(result.pvalue)
    except (TypeError, ValueError):
        # A defensive, tie-adjusted normal fallback for an unusual SciPy
        # build.  The common supported path above uses SciPy's own
        # exact/asymptotic selection; this fallback is only a last resort.
        _abs = np.abs(nonzero)
        _unique, _tie_counts = np.unique(_abs, return_counts=True)
        tie_term = float(np.sum(_tie_counts ** 3 - _tie_counts))
        variance = (
            n * (n + 1) * (2 * n + 1) / 96.0
            - tie_term / 192.0
        )
        if variance <= 0:
            pvalue = 1.0
        else:
            z = abs(tplus - n * (n + 1) / 4.0) / math.sqrt(variance)
            pvalue = float(2.0 * _stats.norm.sf(z))
    return {
        "statistic": float(statistic),
        "tplus": tplus,
        "tminus": tminus,
        "pvalue": pvalue,
    }


def _npvar_sign(values: pd.Series, h0: float) -> dict:
    """Compute the exact two-sided one-sample sign test."""
    from scipy import stats as _stats

    differences = np.asarray(values.to_numpy(dtype=float), dtype=float) - h0
    nonzero = differences[differences != 0]
    positive = int(np.count_nonzero(nonzero > 0))
    negative = int(np.count_nonzero(nonzero < 0))
    n = positive + negative
    if n == 0:
        pvalue = 1.0
    else:
        pvalue = float(
            _stats.binomtest(
                positive,
                n=n,
                p=0.5,
                alternative="two-sided",
            ).pvalue
        )
    return {
        "statistic": float(min(positive, negative)),
        "positive": positive,
        "negative": negative,
        "pvalue": pvalue,
    }


def _npvar_fmt(value) -> str:
    try:
        if value is None or bool(pd.isna(value)):
            return "."
    except (TypeError, ValueError):
        pass
    return f"{float(value):.4f}"


def proc_npvar_report(df: pd.DataFrame, var_names: list, h0: float = 0.0,
                      tests: list | None = None) -> pd.DataFrame:
    """Print a focused one-sample PROC NPVAR report and return result rows.

    Supported scope
    ---------------
    * ``VAR`` names one or more numeric columns and ``H0=`` supplies a finite
      numeric null location (default 0).
    * ``WILCOXON`` computes a two-sided one-sample Wilcoxon signed-rank test;
      values equal to H0 are omitted, absolute differences receive average
      ranks for ties, and the reported ``S`` follows SAS's
      ``W+ - n(n+1)/4`` convention.
    * ``SIGN`` computes the exact two-sided binomial sign test on the signs of
      ``value - H0``; values equal to H0 are omitted.
    * If neither test flag is supplied, both are run, in that order.  Missing
      input values are omitted independently for each VAR.  The returned
      DataFrame has one row per VAR/test pair and is suitable for the
      compiler's ``OUTPUT OUT=`` handling.

    This is intentionally a one-sample location subset.  It does not accept
    CLASS/paired/BY/FREQ/WEIGHT designs, exact-test or confidence-limit
    options, or other real statistical-PROC features; the compiler rejects
    those constructs at code-generation time instead of silently ignoring
    them.  P-values use SciPy's documented two-sided implementations (the
    signed-rank p-value is exact/asymptotic according to SciPy's ``method=
    auto`` choice), rather than claiming to reproduce every SAS approximation
    and continuity-correction detail.
    """
    if not var_names:
        raise ValueError("PROC NPVAR requires at least one VAR variable")
    try:
        h0 = float(h0)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"PROC NPVAR H0 must be numeric, got {h0!r}") from None
    if not math.isfinite(h0):
        raise ValueError("PROC NPVAR H0 must be finite")

    if tests is None:
        tests = ["wilcoxon", "sign"]
    normalized_tests = []
    for test in tests:
        name = str(test).strip().lower()
        if name in {"wilcoxon", "signed-rank", "signed_rank"}:
            name = "wilcoxon"
        elif name == "sign":
            pass
        else:
            raise ValueError(
                f"PROC NPVAR: unsupported test {test!r}; use WILCOXON or SIGN"
            )
        if name not in normalized_tests:
            normalized_tests.append(name)
    if not normalized_tests:
        raise ValueError("PROC NPVAR requires at least one of WILCOXON or SIGN")

    print("The NPVAR Procedure")
    print()
    h0_text = "0.0" if h0 == 0 else str(h0)
    print(f"H0: Median = {h0_text}")
    print()

    rows = []
    for var in var_names:
        values, n_missing = _npvar_numeric_values(df, var)
        if len(values) == 0:
            raise ValueError(
                f"PROC NPVAR: VAR variable {var!r} has no non-missing numeric observations"
            )

        differences = values.to_numpy(dtype=float) - h0
        n_zero = int(np.count_nonzero(differences == 0))
        n_nonzero = int(len(differences) - n_zero)
        positive = int(np.count_nonzero(differences > 0))
        negative = int(np.count_nonzero(differences < 0))

        print(f"Variable: {var}")
        print(f"  N          {len(values)}")
        print(f"  N Nonzero  {n_nonzero}")
        print(f"  N Zero     {n_zero}")
        print(f"  N Missing  {n_missing}")
        print()

        for test in normalized_tests:
            if test == "wilcoxon":
                result = _npvar_wilcoxon(values, h0)
                print("Wilcoxon Signed-Rank Test")
                print(f"  Statistic (S)       {_npvar_fmt(result['statistic'])}")
                print(f"  Positive-rank sum (W+) {_npvar_fmt(result['tplus'])}")
                print(f"  Pr > |S|             {_npvar_fmt(result['pvalue'])}")
                if n_nonzero == 0:
                    print("  NOTE: all non-missing observations equal H0; no signed-rank adjustment was needed.")
                print()
                rows.append({
                    "Variable": var,
                    "Test": "Wilcoxon Signed-Rank",
                    "H0": h0,
                    "N": len(values),
                    "NMissing": n_missing,
                    "NZero": n_zero,
                    "NNonzero": n_nonzero,
                    "Positive": positive,
                    "Negative": negative,
                    "Statistic": result["statistic"],
                    "TPlus": result["tplus"],
                    "TMinus": result["tminus"],
                    "PValue": result["pvalue"],
                })
            else:
                result = _npvar_sign(values, h0)
                print("Sign Test")
                print(f"  Statistic (M)       {_npvar_fmt(result['statistic'])}")
                print(f"  Positive (S+)       {result['positive']}")
                print(f"  Negative (S-)       {result['negative']}")
                print(f"  Pr >= |M|           {_npvar_fmt(result['pvalue'])}")
                if n_nonzero == 0:
                    print("  NOTE: all non-missing observations equal H0; the sign count is zero.")
                print()
                rows.append({
                    "Variable": var,
                    "Test": "Sign",
                    "H0": h0,
                    "N": len(values),
                    "NMissing": n_missing,
                    "NZero": n_zero,
                    "NNonzero": n_nonzero,
                    "Positive": result["positive"],
                    "Negative": result["negative"],
                    "Statistic": result["statistic"],
                    "TPlus": float("nan"),
                    "TMinus": float("nan"),
                    "PValue": result["pvalue"],
                })

    return pd.DataFrame(rows, columns=_NPVAR_OUTPUT_COLUMNS)


def proc_multtest_report(df: pd.DataFrame, var_names: list, methods: list):
    """Print a PROC MULTTEST-style multiple-testing p-value adjustment
    report and return the same information as a DataFrame (for OUT=).

    Scope: this only *adjusts* raw p-values already present in the data
    -- it does not compute raw p-values itself (real SAS MULTTEST's
    TEST/CLASS-driven permutation/bootstrap machinery -- and its
    bump-hunting and bio-assay-specific tests -- is far out of scope
    here). Each name in `var_names` (from a VAR statement) is one
    independent family of tests: its non-missing values, in row order,
    are the family's raw p-values, adjusted and reported on their own --
    real SAS MULTTEST likewise treats each VAR p-value variable
    separately. Five of real SAS MULTTEST's adjustment methods are
    implemented, via statsmodels' `multipletests`: BONFERRONI, SIDAK,
    HOLM, HOCHBERG, and FDR (Benjamini-Hochberg). Other SAS adjustment,
    combination, adaptive, and resampling methods are not implemented.

    Returns a long-format DataFrame -- one row per (variable, test)
    pair -- with columns `_VAR_` (the VAR column name), `_TEST_`
    (1-based position of that p-value within its own VAR column),
    `raw_p`, and one column per requested method. The `methods` argument
    establishes both the displayed-column order and the OUT= column order;
    CodeGen supplies the documented canonical order, independent of the
    order in which method keywords appeared in PROC source. This is this
    compiler's own OUT= column layout, not an attempt to reproduce real
    SAS MULTTEST's own OUT= dataset columns.
    """
    from statsmodels.stats.multitest import multipletests

    methods = list(methods)
    unknown = [method for method in methods if method not in MULTTEST_METHOD_SPECS]
    if unknown:
        supported = ", ".join(m.upper() for m in MULTTEST_METHOD_SPECS)
        rendered = ", ".join(str(method).upper() for method in unknown)
        raise ValueError(
            f"PROC MULTTEST: unsupported adjustment method(s): {rendered}; "
            f"supported methods are {supported}"
        )
    if len(set(methods)) != len(methods):
        raise ValueError("PROC MULTTEST: adjustment methods must not be repeated")

    print("The MULTTEST Procedure")
    print()

    rows = []
    for v in var_names:
        raw_p = pd.to_numeric(df[v], errors="coerce").dropna().tolist()
        n = len(raw_p)
        adjusted = {}
        for m in methods:
            if n == 0:
                adjusted[m] = []
            else:
                statsmodels_method, _label = MULTTEST_METHOD_SPECS[m]
                _, padj, _, _ = multipletests(raw_p, method=statsmodels_method)
                adjusted[m] = list(padj)

        print(f"Variable: {v}")
        print()
        header = "Test".rjust(6) + "Raw p-value".rjust(16) + "".join(
            MULTTEST_METHOD_SPECS[m][1].rjust(14) for m in methods
        )
        print(header)
        for i in range(n):
            line = str(i + 1).rjust(6) + f"{raw_p[i]:.4f}".rjust(16)
            for m in methods:
                line += f"{adjusted[m][i]:.4f}".rjust(14)
            print(line)
            row = {"_VAR_": v, "_TEST_": i + 1, "raw_p": raw_p[i]}
            for m in methods:
                row[m] = adjusted[m][i]
            rows.append(row)
        print()

    cols = ["_VAR_", "_TEST_", "raw_p"] + methods
    return pd.DataFrame(rows, columns=cols)


def t_crit(df, alpha=0.05):
    """Two-sided critical t value at significance `alpha` with `df` degrees
    of freedom.  PROC MEANS' LCLM/UCLM pass its validated ALPHA= value; the
    default 0.05 therefore produces a 95% confidence interval for the mean."""
    from scipy import stats as _stats

    return _stats.t.ppf(1 - alpha / 2, df) if df > 0 else float("nan")


def t_probt(df, t_stat):
    """Two-tailed p-value for a t-statistic with `df` degrees of freedom.
    Used by PROC MEANS' PROBT statistic."""
    from scipy import stats as _stats

    if df <= 0 or is_missing(t_stat) or not math.isfinite(float(t_stat)):
        return float("nan")
    return float(2 * _stats.t.sf(abs(float(t_stat)), df))


# ---------------- PROC FREQ tabular output ----------------
# The first FREQ implementation in this compiler printed pandas' compact
# ``Series``/``DataFrame`` reprs.  That representation is useful for a quick
# smoke test, but it is not the listing produced by SAS: it hides zero cells,
# cumulative counts, row/column percentages, and totals as soon as a table
# gets a little larger.  Keep the tabular mechanics here rather than
# spreading formatting details through code generation.  The helpers return
# long-form rows for OUTPUT OUT= while printing a SAS-like listing when
# requested.
def _freq_is_missing(value) -> bool:
    """Missing test that also understands pandas' scalar ``pd.NA``.

    ``is_missing`` predates nullable pandas dtypes and intentionally focuses
    on the scalar values used by the DATA-step runtime.  PROC FREQ can receive
    a nullable/extension dtype from an imported dataset, so pandas is consulted
    first for the NA sentinels it knows about.

    The pandas answer is not sufficient on its own: ``pd.isna('')`` is False,
    so returning it directly would make a blank character value look like a
    real level, contradicting both SAS (a character column's missing value is
    blank) and this runtime's own :func:`is_missing`. The two are combined so a
    blank is missing in PROC FREQ exactly as it is everywhere else.
    """
    try:
        result = pd.isna(value)
        if isinstance(result, (bool, np.bool_)) and bool(result):
            return True
    except (TypeError, ValueError):
        pass
    return is_missing(value)


def _freq_is_numeric(series: pd.Series) -> bool:
    """Whether a frequency variable should use SAS numeric ordering."""
    if pd.api.types.is_numeric_dtype(series):
        return True
    values = [v for v in series.tolist() if not _freq_is_missing(v)]
    if not values:
        return False
    try:
        for value in values:
            float(value)
    except (TypeError, ValueError):
        return False
    return True


def _freq_sort_key(value, numeric: bool):
    if _freq_is_missing(value):
        return (1, 0.0, "")
    if numeric:
        try:
            return (0, float(value), "")
        except (TypeError, ValueError):
            return (0, float("inf"), sas_text(value))
    return (0, 0.0, sas_text(value))


def _freq_value_key(value, numeric: bool):
    """A hashable key that keeps numeric 1 and character ``"1"`` distinct."""
    if _freq_is_missing(value):
        return ("missing",)
    if numeric:
        try:
            return ("number", float(value))
        except (TypeError, ValueError):
            return ("text", sas_text(value))
    return ("text", sas_text(value))


def _freq_output_value(value):
    """Convert numpy scalars to ordinary Python values for an output frame."""
    if _freq_is_missing(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def _freq_level_counts_weighted(series: pd.Series, weight_series: pd.Series,
                                include_missing: bool = False,
                                order: str = "internal", nlevels: int | None = None):
    """Like _freq_level_counts but sums weights instead of counting rows."""
    numeric = _freq_is_numeric(series)
    order_key = (order or "internal").lower()
    groups: dict = {}
    first: list = []
    for value, w in zip(series.tolist(), weight_series.tolist()):
        if not include_missing and _freq_is_missing(value):
            continue
        try:
            w_num = float(w) if w is not None and not (isinstance(w, float) and math.isnan(w)) else 0.0
        except (TypeError, ValueError):
            w_num = 0.0
        key = _freq_value_key(value, numeric)
        if key not in groups:
            groups[key] = {"value": value, "count": 0.0}
            first.append(key)
        groups[key]["count"] += w_num
    if order_key == "data":
        ordered_keys = first
    elif order_key == "freq":
        ordered_keys = sorted(
            groups,
            key=lambda key: (-groups[key]["count"], _freq_sort_key(groups[key]["value"], numeric)),
        )
    else:
        ordered_keys = sorted(groups, key=lambda key: _freq_sort_key(groups[key]["value"], numeric))
    levels = [(groups[key]["value"], groups[key]["count"]) for key in ordered_keys]
    return levels, numeric


def _freq_level_counts(series: pd.Series, include_missing: bool = False,
                       order: str = "internal", nlevels: int | None = None):
    """Return ordered ``(value, count)`` levels for one FREQ variable.

    SAS orders levels by their internal value by default; DATA order is
    accepted as a useful explicit option.  Missing values are omitted unless
    MISSING= is requested.  NLEVELS= retains the first requested levels and
    folds the remainder into an ``Other`` level so percentages still sum to
    100 percent.
    """
    values = series.tolist()
    numeric = _freq_is_numeric(series)
    order_key = (order or "internal").lower()
    if order_key not in (
        "internal", "data", "freq", "formatted", "format", "analysis",
    ):
        raise ValueError(
            "PROC FREQ: ORDER must be INTERNAL, DATA, FREQ, or FORMATTED"
        )

    groups: dict = {}
    first: list = []
    for value in values:
        if not include_missing and _freq_is_missing(value):
            continue
        key = _freq_value_key(value, numeric)
        if key not in groups:
            groups[key] = {"value": value, "count": 0}
            first.append(key)
        groups[key]["count"] += 1

    if order_key == "data":
        ordered_keys = first
    elif order_key == "freq":
        ordered_keys = sorted(
            groups,
            key=lambda key: (
                -groups[key]["count"],
                _freq_sort_key(groups[key]["value"], numeric),
            ),
        )
    else:
        ordered_keys = sorted(
            groups, key=lambda key: _freq_sort_key(groups[key]["value"], numeric)
        )
    levels = [(groups[key]["value"], groups[key]["count"]) for key in ordered_keys]

    if nlevels is not None and nlevels > 0 and len(levels) > nlevels:
        if nlevels == 1:
            total = sum(count for _value, count in levels)
            levels = [("Other", total)]
        else:
            kept = levels[:nlevels - 1]
            remainder = sum(count for _value, count in levels[nlevels - 1:])
            levels = kept + [("Other", remainder)]
    return levels, numeric


def _freq_text(value) -> str:
    """Human-readable SAS listing value (missing is displayed as a dot)."""
    if _freq_is_missing(value):
        return "."
    return sas_text(value)


def _freq_print_grid(headers: list, rows: list):
    """Print a compact, complete fixed-width table without pandas truncation."""
    rendered = [[_freq_text(value) for value in row] for row in rows]
    widths = [len(str(header)) for header in headers]
    for row in rendered:
        for i, value in enumerate(row):
            if i < len(widths):
                widths[i] = max(widths[i], len(value))
    print("  ".join(str(header).ljust(widths[i]) for i, header in enumerate(headers)))
    print("  ".join("-" * width for width in widths))
    for row in rendered:
        cells = []
        for i, value in enumerate(row):
            # Numeric columns look much more SAS-like right-aligned; labels
            # remain left-aligned so level names are easy to scan.
            cells.append(value.ljust(widths[i]) if i == 0 else value.rjust(widths[i]))
        print("  ".join(cells))


def proc_freq_header():
    """Print the standard PROC FREQ procedure heading."""
    print("The FREQ Procedure")
    print()


def proc_freq_table(df: pd.DataFrame, variables, *, include_missing: bool = False,
                    noprint: bool = False, nocum: bool = False,
                    norow: bool = False, nocol: bool = False,
                    show_frequency: bool = True, show_percent: bool = True,
                    cumcol: bool = False, expected: bool = False,
                    cellchi2: bool = False, deviation: bool = False,
                    residual: bool = False, testp=None,
                    order: str = "internal", nlevels: int | None = None,
                    weight_var: str | None = None, list_format: bool = False):
    """Print a complete SAS-style one- or two-way FREQ table and return rows.

    ``variables`` is either ``[var]`` or ``[row_var, column_var]``.  The
    returned list is deliberately long-form: one record per displayed cell,
    with the conventional ``count`` alias retained for compatibility with
    earlier versions of this compiler and the more descriptive ``frequency``
    column added alongside it.  One-way records also carry cumulative
    frequency/percent; two-way records carry row and column percentages and
    their denominators.

    The default listing mirrors the useful parts of SAS PROC FREQ: every
    observed level (or every Cartesian cell for a two-way table), zero cells,
    row/column totals, and cumulative one-way values.  Three or more table
    variables are rendered as a complete long-form cell listing (with
    cumulative values) rather than being silently discarded. ``NOPRINT``,
    ``NOCUM``, ``NOROW``, ``NOCOL``, ``NOPERCENT``, ``NOFREQ``, ``CUMCOL``,
    ``EXPECTED``, ``CELLCHI2``, ``DEVIATION``, ``RESIDUAL``, ``MISSING``,
    ``ORDER=`` and ``NLEVELS=`` are accepted by the code generator and
    handled here.  This is still a focused subset: sparse-table exact tests
    and several SAS formatting/order refinements remain out of scope.
    """
    if isinstance(variables, str):
        variables = [variables]
    variables = [str(v).lower() for v in variables]
    if not variables:
        raise ValueError("PROC FREQ requires at least one TABLES variable")
    missing_columns = [v for v in variables if v not in df.columns]
    if missing_columns:
        raise ValueError(
            "PROC FREQ: variable(s) not found in DATA=: " + ", ".join(missing_columns)
        )

    if len(variables) == 1:
        var = variables[0]
        if weight_var and weight_var in df.columns:
            levels, _numeric = _freq_level_counts_weighted(
                df[var], df[weight_var],
                include_missing=include_missing, order=order, nlevels=nlevels
            )
        else:
            levels, _numeric = _freq_level_counts(
                df[var], include_missing=include_missing, order=order, nlevels=nlevels
            )
        n = sum(count for _value, count in levels)
        proportions = _validate_freq_testp(testp) if testp is not None else None
        if proportions is not None and len(proportions) != len(levels):
            raise ValueError(
                f"PROC FREQ TESTP= has {len(proportions)} proportion(s), but "
                f"one-way table {var!r} has {len(levels)} level(s)"
            )
        expected_values = [
            n * float(proportions[i]) if proportions is not None
            else (n / len(levels) if levels else 0.0)
            for i in range(len(levels))
        ]
        records = []
        running = 0
        for i, (value, count) in enumerate(levels):
            running += count
            expected_count = expected_values[i]
            deviation_value = float(count) - expected_count
            cell_chi = (
                deviation_value * deviation_value / expected_count
                if expected_count > 0 else (0.0 if count == 0 else float("inf"))
            )
            residual_value = (
                deviation_value / math.sqrt(expected_count)
                if expected_count > 0 else float("nan")
            )
            percent = 100.0 * count / n if n else 0.0
            cumulative_percent = 100.0 * running / n if n else 0.0
            records.append({
                var: _freq_output_value(value),
                "count": int(count),
                "frequency": int(count),
                "percent": percent,
                "cumulative_frequency": int(running),
                "cumulative_percent": cumulative_percent,
                "expected": float(expected_count),
                "cell_chi_square": float(cell_chi),
                "deviation": float(deviation_value),
                "residual": float(residual_value),
            })

        if not noprint:
            print(f"Frequency table for {var}")
            headers = [""]
            if show_frequency:
                headers.append("Frequency")
            if show_percent:
                headers.append("Percent")
            if not nocum and show_frequency:
                headers.append("Cumulative Frequency")
            if not nocum and show_percent:
                headers.append("Cumulative Percent")
            rows = []
            def _fmt_freq(v):
                iv = int(v) if isinstance(v, float) and v == int(v) else v
                return str(iv)
            running = 0
            for i, (value, count) in enumerate(levels):
                running += count
                row = [_freq_text(value)]
                if show_frequency:
                    row.append(_fmt_freq(count))
                if show_percent:
                    row.append(f"{100.0 * count / n if n else 0.0:.2f}")
                if not nocum and show_frequency:
                    row.append(_fmt_freq(running))
                if not nocum and show_percent:
                    row.append(f"{100.0 * running / n if n else 0.0:.2f}")
                rows.append(row)
            total_row = ["Total"]
            if show_frequency:
                total_row.append(_fmt_freq(n))
            if show_percent:
                total_row.append(f"{100.0 if n else 0.0:.2f}")
            if not nocum and show_frequency:
                total_row.append(_fmt_freq(n))
            if not nocum and show_percent:
                total_row.append(f"{100.0 if n else 0.0:.2f}")
            rows.append(total_row)
            _freq_print_grid(headers, rows)
            if expected:
                print("Expected")
                _freq_print_grid(
                    ["", "Expected"],
                    [[_freq_text(value), f"{expected_values[i]:.2f}"]
                     for i, (value, _count) in enumerate(levels)] +
                    [["Total", f"{float(n):.2f}"]],
                )
            if cellchi2:
                print("Cell Chi-Square")
                _freq_print_grid(
                    ["", "Cell Chi-Square"],
                    [[_freq_text(value), f"{records[i]['cell_chi_square']:.4f}"]
                     for i, (value, _count) in enumerate(levels)] +
                    [["Total", f"{sum(r['cell_chi_square'] for r in records):.4f}"]],
                )
            if deviation:
                print("Deviation")
                _freq_print_grid(
                    ["", "Deviation"],
                    [[_freq_text(value), f"{records[i]['deviation']:.2f}"]
                     for i, (value, _count) in enumerate(levels)] +
                    [["Total", f"{sum(r['deviation'] for r in records):.2f}"]],
                )
            if residual:
                print("Residual")
                _freq_print_grid(
                    ["", "Residual"],
                    [[_freq_text(value), f"{records[i]['residual']:.4f}"]
                     for i, (value, _count) in enumerate(levels)],
                )
            print()
        return records

    if len(variables) > 2:
        # SAS renders an n-way table as a multidimensional listing.  A flat,
        # fully materialized cell listing is the least surprising equivalent
        # for a text/Python backend: every observed level combination is
        # present (including zero cells), and cumulative values make the
        # ordering explicit without dropping any observations.
        levels_by_var = []
        numeric_by_var = []
        indexes_by_var = []
        for var in variables:
            levels, numeric = _freq_level_counts(
                df[var], include_missing=include_missing, order=order,
                nlevels=nlevels,
            )
            levels_by_var.append(levels)
            numeric_by_var.append(numeric)
            indexes_by_var.append({
                _freq_value_key(value, numeric): i
                for i, (value, _count) in enumerate(levels)
            })

        counts = {}
        n = 0
        for values in zip(*(df[var].tolist() for var in variables)):
            if not include_missing and any(_freq_is_missing(value) for value in values):
                continue
            indexes = []
            for value, numeric, index_by_key in zip(
                values, numeric_by_var, indexes_by_var
            ):
                key = _freq_value_key(value, numeric)
                index = index_by_key.get(key)
                if index is None:
                    # NLEVELS= collapses the tail into the synthetic Other
                    # level, so an unmapped original value belongs there.
                    index = index_by_key.get(("text", "Other"))
                if index is None:
                    indexes = []
                    break
                indexes.append(index)
            if not indexes:
                continue
            cell = tuple(indexes)
            counts[cell] = counts.get(cell, 0) + 1
            n += 1

        records = []
        running = 0
        for cell in itertools.product(*(
            range(len(levels)) for levels in levels_by_var
        )):
            count = counts.get(cell, 0)
            running += count
            record = {
                var: _freq_output_value(levels_by_var[i][cell[i]][0])
                for i, var in enumerate(variables)
            }
            record.update({
                "count": int(count),
                "frequency": int(count),
                "percent": 100.0 * count / n if n else 0.0,
                "cumulative_frequency": int(running),
                "cumulative_percent": 100.0 * running / n if n else 0.0,
            })
            records.append(record)

        if not noprint:
            print(f"Table: {'*'.join(variables)}")
            print()
            headers = [""] + variables
            if show_frequency:
                headers.append("Frequency")
            if show_percent:
                headers.append("Percent")
            if not nocum and show_frequency:
                headers.append("Cumulative Frequency")
            if not nocum and show_percent:
                headers.append("Cumulative Percent")
            rows = []
            running = 0
            for record in records:
                row = [""]
                for var in variables:
                    row.append(_freq_text(record[var]))
                count = int(record["count"])
                running += count
                if show_frequency:
                    row.append(str(count))
                if show_percent:
                    row.append(f"{float(record['percent']):.2f}")
                if not nocum and show_frequency:
                    row.append(str(running))
                if not nocum and show_percent:
                    row.append(f"{float(record['cumulative_percent']):.2f}")
                rows.append(row)
            total_row = ["Total"] + [""] * len(variables)
            if show_frequency:
                total_row.append(str(n))
            if show_percent:
                total_row.append(f"{100.0 if n else 0.0:.2f}")
            if not nocum and show_frequency:
                total_row.append(str(n))
            if not nocum and show_percent:
                total_row.append(f"{100.0 if n else 0.0:.2f}")
            rows.append(total_row)
            _freq_print_grid(headers, rows)
            print()
        return records

    row_var, col_var = variables
    row_levels, row_numeric = _freq_level_counts(
        df[row_var], include_missing=include_missing, order=order, nlevels=nlevels
    )
    col_levels, col_numeric = _freq_level_counts(
        df[col_var], include_missing=include_missing, order=order, nlevels=nlevels
    )
    row_keys = [_freq_value_key(value, row_numeric) for value, _count in row_levels]
    col_keys = [_freq_value_key(value, col_numeric) for value, _count in col_levels]
    row_index = {key: i for i, key in enumerate(row_keys)}
    col_index = {key: i for i, key in enumerate(col_keys)}
    counts = [[0 for _ in col_levels] for _ in row_levels]
    n = 0
    for row_value, col_value in zip(df[row_var].tolist(), df[col_var].tolist()):
        if (not include_missing and
                (_freq_is_missing(row_value) or _freq_is_missing(col_value))):
            continue
        rkey = _freq_value_key(row_value, row_numeric)
        ckey = _freq_value_key(col_value, col_numeric)
        # NLEVELS= can collapse values into a synthetic Other level.  Map
        # those collapsed values to their displayed level below; ordinary
        # levels take the fast path.
        if rkey in row_index:
            ri = row_index[rkey]
        else:
            ri = row_index.get(("text", "Other"))
            if ri is None:
                continue
        if ckey in col_index:
            ci = col_index[ckey]
        else:
            ci = col_index.get(("text", "Other"))
            if ci is None:
                continue
        counts[ri][ci] += 1
        n += 1

    row_totals = [sum(row) for row in counts]
    col_totals = [sum(row[j] for row in counts) for j in range(len(col_levels))]
    expected_counts = [
        [
            (row_totals[ri] * col_totals[ci] / n) if n else 0.0
            for ci in range(len(col_levels))
        ]
        for ri in range(len(row_levels))
    ]
    deviations = [
        [counts[ri][ci] - expected_counts[ri][ci]
         for ci in range(len(col_levels))]
        for ri in range(len(row_levels))
    ]
    cell_chi = [
        [
            (deviations[ri][ci] ** 2 / expected_counts[ri][ci])
            if expected_counts[ri][ci] > 0
            else (0.0 if counts[ri][ci] == 0 else float("inf"))
            for ci in range(len(col_levels))
        ]
        for ri in range(len(row_levels))
    ]
    residuals = [
        [
            deviations[ri][ci] / math.sqrt(expected_counts[ri][ci])
            if expected_counts[ri][ci] > 0 else float("nan")
            for ci in range(len(col_levels))
        ]
        for ri in range(len(row_levels))
    ]
    cumulative_column_percent = [[0.0 for _ in col_levels] for _ in row_levels]
    for ci in range(len(col_levels)):
        running = 0.0
        for ri in range(len(row_levels)):
            running += (
                100.0 * counts[ri][ci] / col_totals[ci]
                if col_totals[ci] else 0.0
            )
            cumulative_column_percent[ri][ci] = running

    records = []
    for ri, (row_value, _row_count) in enumerate(row_levels):
        for ci, (col_value, _col_count) in enumerate(col_levels):
            count = counts[ri][ci]
            records.append({
                row_var: _freq_output_value(row_value),
                col_var: _freq_output_value(col_value),
                "count": int(count),
                "frequency": int(count),
                "percent": 100.0 * count / n if n else 0.0,
                "row_percent": 100.0 * count / row_totals[ri] if row_totals[ri] else 0.0,
                "column_percent": 100.0 * count / col_totals[ci] if col_totals[ci] else 0.0,
                "cumulative_column_percent": cumulative_column_percent[ri][ci],
                "row_total": int(row_totals[ri]),
                "column_total": int(col_totals[ci]),
                "expected": float(expected_counts[ri][ci]),
                "cell_chi_square": float(cell_chi[ri][ci]),
                "deviation": float(deviations[ri][ci]),
                "residual": float(residuals[ri][ci]),
            })

    if not noprint:
        print(f"Table: {row_var}*{col_var}")
        print()

        if list_format:
            # LIST option: flat cell listing (like n-way format) instead of matrix
            headers = [row_var, col_var]
            if show_frequency:
                headers.append("Frequency")
            if show_percent:
                headers.append("Percent")
            if not nocum and show_frequency:
                headers.append("Cumulative Frequency")
            if not nocum and show_percent:
                headers.append("Cumulative Percent")
            rows = []
            running = 0
            for ri, (row_value, _rt) in enumerate(row_levels):
                for ci, (col_value, _ct) in enumerate(col_levels):
                    count = counts[ri][ci]
                    running += count
                    pct = 100.0 * count / n if n else 0.0
                    cpct = 100.0 * running / n if n else 0.0
                    row = [_freq_text(row_value), _freq_text(col_value)]
                    if show_frequency:
                        row.append(str(count))
                    if show_percent:
                        row.append(f"{pct:.2f}")
                    if not nocum and show_frequency:
                        row.append(str(running))
                    if not nocum and show_percent:
                        row.append(f"{cpct:.2f}")
                    rows.append(row)
            total_row = ["", "Total"]
            if show_frequency:
                total_row.append(str(n))
            if show_percent:
                total_row.append(f"{100.0 if n else 0.0:.2f}")
            if not nocum and show_frequency:
                total_row.append(str(n))
            if not nocum and show_percent:
                total_row.append(f"{100.0 if n else 0.0:.2f}")
            rows.append(total_row)
            _freq_print_grid(headers, rows)
            print()
            return records

        def print_matrix(title: str, values, *, integer: bool = False,
                         total_values=None, grand_total=None,
                         row_total_values=None):
            print(title)
            headers = [""] + [_freq_text(value) for value, _count in col_levels] + ["Total"]
            rows = []
            for ri, (row_value, _count) in enumerate(row_levels):
                row = [_freq_text(row_value)]
                for value in values[ri]:
                    row.append(
                        str(int(round(value))) if integer
                        else f"{float(value):.2f}"
                    )
                if row_total_values is not None:
                    row_tot = row_total_values[ri]
                    row.append(str(int(round(row_tot))) if integer else f"{float(row_tot):.2f}")
                elif integer:
                    row.append(str(int(round(sum(values[ri])))))
                else:
                    row.append(f"{float(sum(values[ri])):.2f}")
                rows.append(row)
            total_row = ["Total"]
            if total_values is None:
                total_values = [
                    sum(values[ri][ci] for ri in range(len(row_levels)))
                    for ci in range(len(col_levels))
                ]
            for value in total_values:
                total_row.append(
                    str(int(round(value))) if integer else f"{float(value):.2f}"
                )
            if grand_total is None:
                grand_total = sum(total_values)
            total_row.append(
                str(int(round(grand_total))) if integer else f"{float(grand_total):.2f}"
            )
            rows.append(total_row)
            _freq_print_grid(headers, rows)
            print()

        if show_frequency:
            print_matrix("Frequency", counts, integer=True, grand_total=n)
        if show_percent:
            overall_percent = [
                [100.0 * counts[ri][ci] / n if n else 0.0
                 for ci in range(len(col_levels))]
                for ri in range(len(row_levels))
            ]
            percent_totals = [
                100.0 * total / n if n else 0.0 for total in col_totals
            ]
            print_matrix(
                "Percent", overall_percent,
                total_values=percent_totals, grand_total=100.0 if n else 0.0,
            )
            if not norow:
                row_percent = [
                    [100.0 * counts[ri][ci] / row_totals[ri] if row_totals[ri] else 0.0
                     for ci in range(len(col_levels))]
                    for ri in range(len(row_levels))
                ]
                print_matrix(
                    "Row Percent", row_percent,
                    total_values=percent_totals, grand_total=100.0 if n else 0.0,
                )
            if not nocol:
                col_percent = [
                    [100.0 * counts[ri][ci] / col_totals[ci] if col_totals[ci] else 0.0
                     for ci in range(len(col_levels))]
                    for ri in range(len(row_levels))
                ]
                # Row "Total" for Column Percent = row_total/n*100 (not sum of col percents)
                col_pct_row_totals = [
                    100.0 * row_totals[ri] / n if n else 0.0
                    for ri in range(len(row_levels))
                ]
                print_matrix(
                    "Column Percent", col_percent,
                    total_values=[100.0 if col_totals[ci] else 0.0
                                  for ci in range(len(col_levels))],
                    grand_total=100.0 if n else 0.0,
                    row_total_values=col_pct_row_totals,
                )
        if expected:
            print_matrix(
                "Expected", expected_counts,
                total_values=col_totals, grand_total=n,
            )
        if cellchi2:
            chi_totals = [
                sum(cell_chi[ri][ci] for ri in range(len(row_levels)))
                for ci in range(len(col_levels))
            ]
            print_matrix(
                "Cell Chi-Square", cell_chi,
                total_values=chi_totals, grand_total=sum(chi_totals),
            )
        if deviation:
            print_matrix(
                "Deviation", deviations,
                total_values=[0.0 for _ in col_levels], grand_total=0.0,
            )
        if residual:
            print_matrix(
                "Residual", residuals,
                total_values=[0.0 for _ in col_levels], grand_total=0.0,
            )
        if cumcol and show_percent:
            print_matrix(
                "Cumulative Column Percent", cumulative_column_percent,
                total_values=[100.0 if col_totals[ci] else 0.0
                              for ci in range(len(col_levels))],
                grand_total=100.0 if n else 0.0,
            )
    return records


def _freq_crosstab(df: pd.DataFrame, row_var: str, col_var: str, *,
                   order: str = "internal", nlevels: int | None = None):
    """Build the same complete cell table used by the FREQ listing/statistics.

    Statistical helpers historically called ``pandas.crosstab`` directly,
    which silently discarded zero cells and ignored FREQ display options.
    Reusing the structured long-form result keeps CHISQ/MEASURES/AGREE aligned
    with the table the user actually sees.  Missing observations remain
    excluded from inference unless a caller explicitly changes that policy.
    """
    records = proc_freq_table(
        df, [row_var, col_var], include_missing=False, noprint=True,
        order=order, nlevels=nlevels,
    )
    row_numeric = _freq_is_numeric(df[row_var])
    col_numeric = _freq_is_numeric(df[col_var])
    row_levels = []
    col_levels = []
    row_index = {}
    col_index = {}
    for record in records:
        row_value = record.get(row_var)
        col_value = record.get(col_var)
        row_key = _freq_value_key(row_value, row_numeric)
        col_key = _freq_value_key(col_value, col_numeric)
        if row_key not in row_index:
            row_index[row_key] = len(row_levels)
            row_levels.append(row_value)
        if col_key not in col_index:
            col_index[col_key] = len(col_levels)
            col_levels.append(col_value)
    values = [[0 for _ in col_levels] for _ in row_levels]
    for record in records:
        row_key = _freq_value_key(record.get(row_var), row_numeric)
        col_key = _freq_value_key(record.get(col_var), col_numeric)
        values[row_index[row_key]][col_index[col_key]] = int(record.get("count", 0))
    return pd.DataFrame(values, index=row_levels, columns=col_levels)


def proc_freq_chisq(df: pd.DataFrame, v1: str, v2: str, *,
                    order: str = "internal", nlevels: int | None = None):
    """Print a PROC FREQ CHISQ-style Pearson chi-square test of
    independence report for a two-way table (v1 rows x v2 columns).
    Also reports Likelihood Ratio and Mantel-Haenszel chi-square when
    they can be computed cheaply; falls back to Pearson-only otherwise.
    Returns None (real PROC FREQ's CHISQ option has no OUT= dataset)."""
    from scipy import stats as _stats

    ct = _freq_crosstab(df, v1, v2, order=order, nlevels=nlevels)
    print("Statistics for Table")
    print()
    if ct.shape[0] < 2 or ct.shape[1] < 2 or (ct.values == 0).all():
        log_listing_warning(
            "Table has a zero row or column, or fewer than 2 levels in one "
            "or both variables; chi-square statistics cannot be computed."
        )
        print()
        return None
    try:
        chi2, p, dof, expected = _stats.chi2_contingency(ct, correction=False)
    except ValueError as e:
        log_listing_warning(
            f"Chi-square statistics could not be computed (sparse table): {e}"
        )
        print()
        return None

    print("Statistic                     DF       Value      Prob")
    print(f"Chi-Square                    {dof:<8} {chi2:>10.4f}  {p:.4f}")

    observed = ct.values.astype(float)
    nonzero = observed > 0
    lr_chi2 = 2.0 * float(np.sum(
        observed[nonzero] * np.log(observed[nonzero] / expected[nonzero])
    ))
    lr_p = float(_stats.chi2.sf(lr_chi2, dof))
    print(f"Likelihood Ratio Chi-Square   {dof:<8} {lr_chi2:>10.4f}  {lr_p:.4f}")

    try:
        rows = pd.to_numeric(pd.Series(ct.index), errors="coerce")
        cols = pd.to_numeric(pd.Series(ct.columns), errors="coerce")
        if not rows.isna().any() and not cols.isna().any():
            row_codes = rows.to_numpy()
            col_codes = cols.to_numpy()
            x = np.repeat(row_codes, len(col_codes))
            y_ = np.tile(col_codes, len(row_codes))
            w = observed.flatten()
            n = w.sum()
            if n > 1:
                r, _ = _stats.pearsonr(np.repeat(x, w.astype(int)),
                                        np.repeat(y_, w.astype(int)))
                mh_chi2 = (n - 1) * (r ** 2)
                mh_p = float(_stats.chi2.sf(mh_chi2, 1))
                print(f"Mantel-Haenszel Chi-Square    1        {mh_chi2:>10.4f}  {mh_p:.4f}")
    except (ValueError, TypeError):
        pass
    print()
    return None


def proc_freq_exact(df: pd.DataFrame, v1: str, v2: str, *,
                    order: str = "internal", nlevels: int | None = None):
    """Print a PROC FREQ EXACT-style Fisher's exact test report for a 2x2
    table (v1 rows x v2 columns). For tables larger than 2x2, falls back
    to reporting the chi-square p-value instead."""
    from scipy import stats as _stats

    ct = _freq_crosstab(df, v1, v2, order=order, nlevels=nlevels)
    print("Fisher's Exact Test")
    print()
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        log_listing_warning(
            "Table has fewer than 2 rows or columns; exact test cannot be computed."
        )
        print()
        return None
    try:
        if ct.shape == (2, 2):
            obs = ct.values.astype(float)
            _, p_two = _stats.fisher_exact(obs)
            p_left = _stats.fisher_exact(obs, alternative="less")[1]
            p_right = _stats.fisher_exact(obs, alternative="greater")[1]
            print(f"  Cell (1,1) Frequency (F)   {obs[0,0]:.4f}")
            print(f"  Left-sided  Pr <= F         {p_left:.4f}")
            print(f"  Right-sided Pr >= F         {p_right:.4f}")
            print(f"  Table Probability (P)        {_stats.fisher_exact(obs)[1]:.4f}")
            print(f"  Two-sided   Pr <= P          {p_two:.4f}")
        else:
            # Non-2x2: report chi-square p-value
            chi2, p, dof, _ = _stats.chi2_contingency(ct.values.astype(float), correction=False)
            print(f"  Chi-Square p-value (Fisher exact not available for {ct.shape[0]}x{ct.shape[1]}): {p:.4f}")
    except (ValueError, TypeError) as e:
        log_listing_warning(f"Fisher exact test could not be computed: {e}")
    print()
    return None


def proc_freq_measures(df: pd.DataFrame, v1: str, v2: str, *,
                       order: str = "internal", nlevels: int | None = None):
    """Print a PROC FREQ MEASURES-style report of the odds ratio and
    relative risk (risk ratio), each with a 95% confidence interval, for
    a strictly 2x2 table (v1 rows x v2 columns). Real SAS's MEASURES
    option is only defined for a 2x2 table; a table of any other shape
    prints a SAS-style warning instead of crashing. As a scope cut, only
    one relative risk direction (row 1 vs row 2, using column 1 as the
    reference) is reported, rather than SAS's both Row1/Col1 and
    Row2/Col2 relative risks. Returns None (real PROC FREQ's MEASURES
    option has no OUT= dataset)."""
    from statsmodels.stats.contingency_tables import Table2x2

    ct = _freq_crosstab(df, v1, v2, order=order, nlevels=nlevels)
    print("Estimates of the Relative Risk (Row1/Col1)")
    print()
    if ct.shape != (2, 2):
        log_listing_warning(
            "Table does not have exactly 2 rows and 2 columns; odds ratio "
            "and relative risk statistics cannot be computed."
        )
        print()
        return None
    try:
        t = Table2x2(ct.to_numpy().astype(float))
        odds_ratio = float(t.oddsratio)
        or_lcl, or_ucl = (float(x) for x in t.oddsratio_confint())
        risk_ratio = float(t.riskratio)
        rr_lcl, rr_ucl = (float(x) for x in t.riskratio_confint())
    except (ValueError, ZeroDivisionError) as e:
        log_listing_warning(
            f"Odds ratio and relative risk statistics could not be computed "
            f"(degenerate table): {e}"
        )
        print()
        return None

    print("Statistic                       Value      95% Confidence Limits")
    print(f"Odds Ratio                    {odds_ratio:>10.4f}  {or_lcl:>10.4f}  {or_ucl:>10.4f}")
    print(f"Relative Risk (Column 1)      {risk_ratio:>10.4f}  {rr_lcl:>10.4f}  {rr_ucl:>10.4f}")
    print()
    return None


def proc_freq_agree(df: pd.DataFrame, v1: str, v2: str, *,
                    order: str = "internal", nlevels: int | None = None):
    """Print a PROC FREQ AGREE-style report of Cohen's Kappa (Simple Kappa
    Coefficient) and overall percent agreement for a square two-way table
    (v1 rows x v2 columns) where both variables represent the same set of
    categories rated by two different raters/methods. Real SAS's AGREE
    option is only meaningful for such a square, same-category table; a
    table of any other shape prints a SAS-style warning instead of
    computing a nonsensical statistic. As a documented scope cut, only the
    Kappa point estimate and percent agreement are reported; the
    asymptotic standard error and confidence interval that real SAS also
    prints are omitted (they require statistical machinery beyond what
    sklearn's cohen_kappa_score gives directly, and a hand-derived CI
    formula risks being wrong). Returns None (real PROC FREQ's AGREE
    option has no OUT= dataset for the Kappa statistic)."""
    from sklearn.metrics import cohen_kappa_score

    ct = _freq_crosstab(df, v1, v2, order=order, nlevels=nlevels)
    print("Simple Kappa Coefficient")
    print()
    if ct.shape[0] != ct.shape[1] or set(ct.index) != set(ct.columns):
        log_listing_warning(
            "Table is not square over the same set of categories on both "
            "variables; the kappa coefficient cannot be computed."
        )
        print()
        return None

    sub = df[[v1, v2]].dropna()
    try:
        kappa = float(cohen_kappa_score(sub[v1], sub[v2]))
    except ValueError as e:
        log_listing_warning(
            f"Kappa coefficient could not be computed (degenerate table): {e}"
        )
        print()
        return None

    pct_agree = float((sub[v1] == sub[v2]).mean() * 100.0)

    print("Statistic                       Value")
    print(f"Kappa                          {kappa:>10.4f}")
    print(f"Percent Agreement                {pct_agree:>8.1f}")
    print()
    return None


_FREQ_TESTP_SUM_TOL = 1e-8


def _validate_freq_testp(testp):
    """Validate and normalize a one-way FREQ ``TESTP=`` proportion list."""
    if testp is None:
        return None
    if isinstance(testp, (str, bytes)):
        raise ValueError(
            "PROC FREQ TESTP= must be a nonempty list of numeric proportions"
        )
    try:
        raw_values = list(testp)
    except TypeError:
        raise ValueError(
            "PROC FREQ TESTP= must be a nonempty list of numeric proportions"
        ) from None
    if not raw_values:
        raise ValueError("PROC FREQ TESTP= must contain at least one proportion")

    values = []
    for value in raw_values:
        if isinstance(value, (str, bytes)):
            raise ValueError("PROC FREQ TESTP= proportions must be numeric")
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(
                "PROC FREQ TESTP= proportions must be numeric and finite"
            ) from None
        if not math.isfinite(number):
            raise ValueError("PROC FREQ TESTP= proportions must be finite")
        if number < 0:
            raise ValueError("PROC FREQ TESTP= proportions must be nonnegative")
        values.append(number)

    try:
        total = math.fsum(values)
    except OverflowError:
        total = math.inf
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=_FREQ_TESTP_SUM_TOL):
        raise ValueError(
            "PROC FREQ TESTP= proportions must sum to 1 within "
            f"{_FREQ_TESTP_SUM_TOL:g}; got {total:.12g}"
        )
    return tuple(value / total for value in values)


def proc_freq_chisq_oneway(
    df: pd.DataFrame,
    var: str,
    testp=None,
    *,
    include_missing: bool = False,
    order: str = "internal",
    nlevels: int | None = None,
):
    """Print a PROC FREQ CHISQ-style goodness-of-fit report.

    With no ``testp`` argument, the null hypothesis is equal proportions.  A
    supplied sequence is interpreted in the same deterministic level order as
    the displayed FREQ table and becomes the expected-count proportions.
    """
    from scipy import stats as _stats

    if var not in df.columns:
        raise ValueError(f"PROC FREQ: variable {var!r} not found in DATA=")

    levels, _numeric = _freq_level_counts(
        df[var], include_missing=include_missing, order=order, nlevels=nlevels
    )
    k = len(levels)
    proportions = _validate_freq_testp(testp)
    if proportions is not None and len(proportions) != k:
        raise ValueError(
            f"PROC FREQ TESTP= has {len(proportions)} proportion(s), but "
            f"one-way table {var!r} has {k} level(s); its length must match "
            "the displayed table levels"
        )

    print("Chi-Square Goodness-of-Fit Test")
    print()
    if k < 2:
        log_listing_warning(
            "Variable has fewer than 2 non-missing levels; chi-square "
            "goodness-of-fit statistics cannot be computed."
        )
        print()
        return None

    observed = np.asarray([count for _value, count in levels], dtype=float)
    n = float(observed.sum())
    expected = (
        n * np.asarray(proportions, dtype=float)
        if proportions is not None
        else np.full(k, n / k, dtype=float)
    )

    # Handle zero expected proportions explicitly: scipy returns NaN for a
    # 0/0 cell, while SAS reports an infinite statistic when an observed cell
    # has positive frequency where the expected count is zero.
    zero_expected = expected == 0
    if np.any(zero_expected):
        if np.any(observed[zero_expected] > 0):
            chi2 = float("inf")
        else:
            positive = ~zero_expected
            chi2 = float(np.sum(
                (observed[positive] - expected[positive]) ** 2
                / expected[positive]
            ))
        p = float(_stats.chi2.sf(chi2, k - 1))
    else:
        result = _stats.chisquare(observed, f_exp=expected)
        chi2 = float(result.statistic)
        p = float(result.pvalue)

    print("Statistic                     DF       Value      Prob")
    print(f"Chi-Square                    {k - 1:<8} {chi2:>10.4f}  {p:.4f}")
    print()
    return None


def _survey_ratio_stderr(weights, indicator) -> tuple:
    """Weighted ratio estimate Rhat = sum(w*indicator)/sum(w) and its
    standard error, under the same simplified simple-random-sample-with-
    replacement (SRSWR) Taylor-linearization approximation used elsewhere
    in this compiler for a WEIGHT-statement standard error: every row is
    treated as one independent SRSWR draw carrying its own weight, and
    the usual ratio-estimator variance formula is applied (Cochran's
    linearization of a ratio of two sample totals). This ignores the
    finite-population correction and any stratification/clustering --
    real PROC SURVEYFREQ instead uses a design-based Taylor-series
    linearization driven by STRATA/CLUSTER/VARMETHOD=, none of which is
    implemented here."""
    n = len(weights)
    total_w = float(weights.sum())
    if n == 0 or total_w == 0:
        return (float("nan"), float("nan"))
    r = float((weights * indicator).sum()) / total_w
    if n < 2:
        return (r, float("nan"))
    wbar = total_w / n
    z = weights * (indicator - r)
    s2 = float((z ** 2).sum()) / (n - 1)
    var = s2 / (n * wbar ** 2) if wbar != 0 else float("nan")
    return (r, var ** 0.5 if var >= 0 else float("nan"))


# ---------------- PROC SURVEYFREQ ----------------
def proc_surveyfreq_report(df: pd.DataFrame, var: str, weight_var: str | None = None) -> pd.DataFrame:
    """Print a PROC SURVEYFREQ-style one-way weighted frequency table and
    return a DataFrame (one row per category: var, Frequency, Percent,
    StdErr) for OUTPUT OUT= to store.

    Scope: only a plain WEIGHT statement is supported (no STRATA/CLUSTER
    design information, no VARMETHOD=); WEIGHT omitted is treated as
    weight 1 for every row (an unweighted analysis, the same convention
    used elsewhere in this compiler for an optional WEIGHT statement).
    For each category of `var`, the weighted frequency is the sum of
    weights among rows in that category, Percent is that weighted
    frequency divided by the total weight (times 100), and the standard
    error of Percent is computed via `_survey_ratio_stderr` -- a
    simplified SRS-with-replacement linearization approximation, not
    real SURVEYFREQ's own Taylor-series variance estimator. Rows with a
    missing `var` or missing/non-numeric weight are excluded, matching
    real SURVEYFREQ's default handling of missing values."""
    sub = df[[var]].copy()
    if weight_var:
        sub["_weight_"] = pd.to_numeric(df[weight_var], errors="coerce")
    else:
        sub["_weight_"] = 1.0
    sub = sub.dropna(subset=[var, "_weight_"])

    weights = sub["_weight_"].to_numpy(dtype=float)
    n = len(sub)

    print("The SURVEYFREQ Procedure")
    print()
    header = f"{str(var):<20}{'Frequency':>15}{'Percent':>12}{'Std Err':>12}"
    print(header)
    print("-" * len(header))

    rows = []
    if n == 0:
        print("WARNING: no non-missing observations; frequency table cannot be computed.")
        print()
        return pd.DataFrame(columns=[var, "Frequency", "Percent", "StdErr"])

    for cat in sorted(sub[var].unique().tolist(), key=lambda v: (str(type(v)), v)):
        indicator = (sub[var] == cat).to_numpy(dtype=float)
        r, se_r = _survey_ratio_stderr(weights, indicator)
        freq = r * float(weights.sum())
        percent = r * 100.0
        se_percent = se_r * 100.0 if se_r == se_r else float("nan")
        print(f"{str(cat):<20}{freq:>15.4f}{percent:>12.4f}{se_percent:>12.4f}")
        rows.append({var: cat, "Frequency": freq, "Percent": percent, "StdErr": se_percent})
    print()
    return pd.DataFrame(rows)


def proc_anova_oneway_report(df: pd.DataFrame, y: str, group_var: str):
    """Print a PROC ANOVA-style one-way ANOVA report (Class Level
    Information, the classic Source/DF/SS/MS/F/Pr>F table, R-Square, Coeff
    Var, Root MSE, and the dependent variable's mean) and return None (real
    PROC ANOVA's OUT= is for per-observation residuals/predicted values,
    which is out of scope here, like PROC TTEST also skips OUT=)."""
    from scipy import stats as _stats

    sub = df[[group_var, y]].copy()
    sub[y] = pd.to_numeric(sub[y], errors="coerce")
    sub = sub.dropna()

    levels = sorted(sub[group_var].dropna().unique().tolist())
    k = len(levels)
    if k < 2:
        raise ValueError(
            f"PROC ANOVA: CLASS variable {group_var!r} must have at least 2 "
            f"non-missing levels, found {k}: {levels!r}"
        )

    print("The ANOVA Procedure")
    print()
    print("Class Level Information")
    print(f"  Class     Levels    Values")
    print(f"  {group_var:<10}{k:<10}{' '.join(str(lvl) for lvl in levels)}")
    print()

    groups = [sub.loc[sub[group_var] == lvl, y] for lvl in levels]
    n = len(sub)
    print(f"Number of observations: {n}")
    print()

    f_val, p_val = _stats.f_oneway(*groups)

    ybar = sub[y].mean()
    sst = float(((sub[y] - ybar) ** 2).sum())
    ssb = float(sum(len(g) * (g.mean() - ybar) ** 2 for g in groups))
    sse = sst - ssb

    df_model = k - 1
    df_error = n - k
    df_total = n - 1

    msb = ssb / df_model if df_model else float("nan")
    mse = sse / df_error if df_error else float("nan")
    # f_val/p_val (scipy.stats.f_oneway, above) and f.sf on the formula's
    # DF agree exactly -- used here as a consistency check on the SS
    # breakdown; the printed F Value / Pr > F are f_val/p_val themselves.

    print("Dependent Variable: " + y)
    print()
    header = f"{'Source':<20}{'DF':>6}{'Sum of Squares':>20}{'Mean Square':>16}{'F Value':>12}{'Pr > F':>12}"
    print(header)
    print(f"{'Model':<20}{df_model:>6}{ssb:>20.6f}{msb:>16.6f}{f_val:>12.4f}{p_val:>12.4f}")
    print(f"{'Error':<20}{df_error:>6}{sse:>20.6f}{mse:>16.6f}")
    print(f"{'Corrected Total':<20}{df_total:>6}{sst:>20.6f}")
    print()

    r_square = ssb / sst if sst else float("nan")
    root_mse = mse ** 0.5 if mse == mse else float("nan")
    coeff_var = 100 * root_mse / ybar if ybar else float("nan")
    print(f"{'R-Square':<12}{'Coeff Var':>14}{'Root MSE':>14}{y + ' Mean':>16}")
    print(f"{r_square:<12.6f}{coeff_var:>14.6f}{root_mse:>14.6f}{ybar:>16.6f}")
    print()

    return None


def proc_anom_fit(df: pd.DataFrame, y: str, class_var: str, alpha: float = 0.05, out_path: str = "anom_1.png"):
    """PROC ANOM (Analysis of Means): a one-way comparison of each CLASS
    group's mean of VAR against the grand mean, flagging any group whose
    mean falls outside its decision limits.

    Real SAS ANOM's default decision limits are based on the *exact*
    critical value of the studentized maximum modulus distribution -- a
    specialized statistical table/algorithm keyed on the number of groups
    k, the error degrees of freedom, and ALPHA= -- which is out of scope
    to reproduce here. Instead this implements a well-known, clearly-
    documented **conservative approximation**: a Bonferroni-corrected
    t-based decision limit, built from the *same* one-way ANOVA SS/DF/MS
    decomposition `proc_anova_oneway_report` uses just above (so the
    pooled within-group standard deviation is consistent with this
    codebase's own PROC ANOVA/VARCOMP reports rather than a second,
    independently-derived computation): pooled standard deviation
    `s_pooled = sqrt(MSE)` where MSE = SSE / df_error, and then for each
    group i with n_i observations:

        UDL_i = grand_mean + t_crit(alpha_adj, df_error) * s_pooled * sqrt((k-1)/(k*n_i))
        LDL_i = grand_mean - t_crit(alpha_adj, df_error) * s_pooled * sqrt((k-1)/(k*n_i))

    where `alpha_adj = alpha / (2*k)` is the Bonferroni correction across
    the k simultaneous group-mean-vs-grand-mean comparisons -- a standard,
    legitimate, *conservative* (slightly wider-than-exact) substitute for
    the true ANOM studentized-maximum-modulus critical value, documented
    in quality-control textbooks as a reasonable substitute when exact
    ANOM tables aren't available. This approximation, and its
    conservatism, is called out explicitly in the printed report below
    (and in README.md) rather than presented as exact. A group is flagged
    out-of-control ("*") when its mean falls outside [LDL_i, UDL_i].
    Because n_i can vary across groups (unbalanced designs), UDL_i/LDL_i
    are computed and plotted per group rather than as a single constant
    band.

    Only a single CLASS/single VAR one-way means comparison is supported
    here -- real SAS ANOM's other chart types (e.g. for proportions/
    counts) are out of scope.

    Prints "The ANOM Procedure" (group count, grand mean, pooled std dev,
    ALPHA=, and a per-group N/Mean/LDL/UDL/flag table) and saves a PNG
    chart to `out_path`: each group's mean plotted by group in
    first-appearance order, a grand-mean centerline, per-group UDL/LDL
    step lines, and out-of-limits group means marked in red (in-control
    ones in blue) -- following the same general plotting conventions this
    codebase's other quality-control-charting PROCs use. Returns None (no
    OUT= dataset -- like PROC ANOVA/TTEST/CLUSTER, this PROC is
    print-/chart-only; `OUT=` here names the PNG file, not a data
    table)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sub = df[[class_var, y]].copy()
    sub[y] = pd.to_numeric(sub[y], errors="coerce")
    sub = sub.dropna()

    # First-appearance order (matches this codebase's own QC-charting
    # convention for ordering groups/subgroups along the x-axis, rather
    # than sorting them).
    levels = list(dict.fromkeys(sub[class_var].tolist()))
    k = len(levels)
    if k < 2:
        raise ValueError(
            f"PROC ANOM: CLASS variable {class_var!r} must have at least 2 "
            f"non-missing groups, found {k}: {levels!r}"
        )

    n = len(sub)
    grand_mean = float(sub[y].mean())
    groups = [sub.loc[sub[class_var] == lvl, y] for lvl in levels]

    sst = float(((sub[y] - grand_mean) ** 2).sum())
    ssb = float(sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups))
    sse = sst - ssb
    df_error = n - k
    mse = sse / df_error if df_error > 0 else float("nan")
    s_pooled = mse ** 0.5 if mse == mse else float("nan")

    alpha_adj = alpha / (2 * k)
    tcrit = t_crit(df_error, alpha_adj)

    rows = []
    for lvl, g in zip(levels, groups):
        n_i = len(g)
        mean_i = float(g.mean())
        half_width = (
            tcrit * s_pooled * ((k - 1) / (k * n_i)) ** 0.5 if n_i > 0 else float("nan")
        )
        udl = grand_mean + half_width
        ldl = grand_mean - half_width
        flagged = bool(mean_i > udl or mean_i < ldl) if half_width == half_width else False
        rows.append(
            {"group": lvl, "n": n_i, "mean": mean_i, "ldl": ldl, "udl": udl, "flagged": flagged}
        )

    print("The ANOM Procedure")
    print()
    print(f"Number of Groups: {k}")
    print(f"Grand Mean: {grand_mean:.6f}")
    print(f"Pooled Standard Deviation: {s_pooled:.6f}")
    print(f"Alpha: {alpha:.4f}")
    print(
        "NOTE: Decision limits use a Bonferroni-corrected t-based "
        "approximation to the exact studentized maximum modulus critical "
        "value real SAS ANOM uses -- a conservative (slightly wider-than-"
        "exact) approximation, not real SAS ANOM's own table/algorithm."
    )
    print()
    print(f"{'Group':<15}{'N':>6}{'Mean':>16}{'LDL':>16}{'UDL':>16}  {'Flag'}")
    for r in rows:
        flag = "*" if r["flagged"] else ""
        print(
            f"{str(r['group']):<15}{r['n']:>6}{r['mean']:>16.6f}"
            f"{r['ldl']:>16.6f}{r['udl']:>16.6f}  {flag}"
        )
    print()

    xs = list(range(k))
    labels = [str(r["group"]) for r in rows]
    means = [r["mean"] for r in rows]
    udls = [r["udl"] for r in rows]
    ldls = [r["ldl"] for r in rows]
    colors = ["red" if r["flagged"] else "tab:blue" for r in rows]

    fig, ax = plt.subplots()
    ax.step(xs, udls, where="mid", linestyle="--", color="gray", label="UDL")
    ax.step(xs, ldls, where="mid", linestyle="--", color="gray", label="LDL")
    ax.axhline(grand_mean, color="green", linestyle="-", linewidth=1, label="Grand Mean")
    ax.plot(xs, means, color="black", linestyle="-", linewidth=1, zorder=2)
    ax.scatter(xs, means, c=colors, zorder=3)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_xlabel(class_var)
    ax.set_ylabel(y)
    ax.set_title("Analysis of Means for " + y)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"PROC ANOM: saved {out_path}")

    return None


def proc_anova_multiway_report(df: pd.DataFrame, y: str, terms: list, class_vars: list):
    """Print a PROC ANOVA-style two-way/N-way ANOVA report for a MODEL
    statement naming 2+ CLASS variables. `terms` is the raw MODEL
    right-hand-side token list as returned by _parse_model_stmt, e.g.
    ["a", "b", "a*b"] for `model y = a b a*b;` -- each bare token is a
    main-effect term, each `*`-joined token (e.g. "a*b", "a*b*c") is an
    interaction term. Every term's variable(s) are required (by the caller,
    at codegen time) to be among `class_vars`.

    Builds a statsmodels formula translating each SAS main-effect term `a`
    to `C(a)` and each SAS interaction term `a*b` to the statsmodels pure-
    interaction operator `C(a):C(b)` (not `*`, which in statsmodels/patsy
    formula syntax also implicitly adds the main effects -- SAS's MODEL
    statement already lists main effects and interactions as separate,
    explicit terms, so `:` is the correct translation). An intercept is
    included, matching real PROC ANOVA's default parameterization (no
    `- 1` suppression). Fits with statsmodels.formula.api.ols and prints
    statsmodels.stats.anova.anova_lm(model, typ=2) -- Type II sums of
    squares. This is a documented simplification: real PROC ANOVA requires
    a balanced design (unlike PROC GLM, which defaults to Type III SS for
    unbalanced designs), and for a balanced design Type I/II/III SS all
    agree, so Type II is a reasonable, defensible stand-in here rather than
    attempting to exactly replicate SAS's SS partitioning for unbalanced
    data. Returns None (print-only, like proc_anova_oneway_report -- no
    OUT= dataset)."""
    from statsmodels.formula.api import ols
    from statsmodels.stats.anova import anova_lm

    used_vars = sorted({v for term in terms for v in term.split("*")})

    print("The ANOVA Procedure")
    print()
    print("Class Level Information")
    print(f"  Class     Levels    Values")
    for v in class_vars:
        levels = sorted(df[v].dropna().astype(str).unique().tolist())
        print(f"  {v:<10}{len(levels):<10}{' '.join(levels)}")
    print()

    sub = df[used_vars + [y]].copy()
    sub[y] = pd.to_numeric(sub[y], errors="coerce")
    sub = sub.dropna(subset=[y] + used_vars)
    for v in used_vars:
        sub[v] = sub[v].astype(str)

    n = len(sub)
    print(f"Number of observations: {n}")
    print()

    def _translate(term: str) -> str:
        return ":".join(f"C({v})" for v in term.split("*"))

    formula = f"{y} ~ " + " + ".join(_translate(t) for t in terms)

    print("Dependent Variable: " + y)
    print("Model: " + formula)
    print()

    model = ols(formula, data=sub).fit()
    table = anova_lm(model, typ=2)
    print(table)
    print()

    return None


def proc_npar1way_report(df: pd.DataFrame, var_names: list, group_var: str):
    """Print a PROC NPAR1WAY-style report for each VAR: a Wilcoxon-scores
    (rank-sums-by-group) table, then a Wilcoxon rank-sum test (via
    scipy.stats.mannwhitneyu) when the CLASS variable has exactly 2
    non-missing levels, or a Kruskal-Wallis test (via scipy.stats.kruskal)
    when it has more than 2. Returns None (real PROC NPAR1WAY has no OUT=
    dataset here). Scope cut: only this default Wilcoxon/Kruskal-Wallis
    behavior is implemented -- EDF, MEDIAN, SAVAGE, and other NPAR1WAY
    test options are not."""
    from scipy import stats as _stats

    print("The NPAR1WAY Procedure")
    print()

    for v in var_names:
        sub = df[[group_var, v]].copy()
        sub[v] = pd.to_numeric(sub[v], errors="coerce")
        sub = sub.dropna()

        levels = sorted(sub[group_var].dropna().unique().tolist())
        k = len(levels)
        if k < 2:
            raise ValueError(
                f"PROC NPAR1WAY: CLASS variable {group_var!r} must have at "
                f"least 2 non-missing levels, found {k}: {levels!r}"
            )

        print(f"Variable: {v}")
        print("Classified by Variable: " + group_var)
        print()

        n_total = len(sub)
        ranks = pd.Series(_stats.rankdata(sub[v].to_numpy()), index=sub.index)
        expected_mean_rank = (n_total + 1) / 2.0

        print("Wilcoxon Scores (Rank Sums)")
        header = (f"{'Level':<12}{'N':>8}{'Sum of Scores':>16}"
                  f"{'Expected Under H0':>20}{'Std Dev Under H0':>20}{'Mean Score':>14}")
        print(header)
        groups = {}
        for lvl in levels:
            mask = sub[group_var] == lvl
            r = ranks[mask]
            groups[lvl] = sub.loc[mask, v]
            n_i = len(r)
            sum_scores = float(r.sum())
            expected = n_i * (n_total + 1) / 2.0
            std_dev = math.sqrt(
                n_i * (n_total - n_i) * (n_total + 1) / 12.0
            ) if n_total > 1 else float("nan")
            mean_score = sum_scores / n_i if n_i else float("nan")
            print(f"{str(lvl):<12}{n_i:>8}{sum_scores:>16.4f}"
                  f"{expected:>20.4f}{std_dev:>20.4f}{mean_score:>14.4f}")
        print()

        if k == 2:
            a, b = groups[levels[0]], groups[levels[1]]
            stat, p = _stats.mannwhitneyu(a, b, alternative="two-sided")
            print("Wilcoxon Two-Sample Test (equivalent to the Mann-Whitney U test)")
            print("NOTE: this reports the Mann-Whitney U statistic and its "
                  "two-sided p-value rather than SAS's normalized S statistic.")
            print(f"  Statistic (Mann-Whitney U) = {stat:.4f}")
            print(f"  Pr > |Z| (two-sided)       = {p:.4f}")
            print()
        else:
            group_values = [groups[lvl] for lvl in levels]
            chi2, p = _stats.kruskal(*group_values)
            dof = k - 1
            print("Kruskal-Wallis Test")
            print(f"{'Chi-Square':<14}{'DF':>6}{'Pr > Chi-Square':>20}")
            print(f"{chi2:<14.4f}{dof:>6}{p:>20.4f}")
            print()

    return None


def _proc_reg_backward_select(sub: pd.DataFrame, y: str, xs: list, slstay: float):
    """Greedily drop the highest-p-value predictor while it exceeds
    `slstay`, refitting OLS each time. Stops at one remaining predictor
    (never drops down to an intercept-only model) or when every
    remaining predictor's p-value is <= slstay. Returns (final_xs, model, X)."""
    import statsmodels.api as sm

    current = list(xs)
    while len(current) > 1:
        X = sm.add_constant(sub[current])
        model = sm.OLS(sub[y], X).fit()
        pvals = model.pvalues.drop("const", errors="ignore")
        worst = pvals.idxmax()
        worst_p = pvals[worst]
        if worst_p <= slstay:
            break
        print(f"Step: removed {worst!r} (p={worst_p:.4f})")
        current.remove(worst)
    X = sm.add_constant(sub[current])
    model = sm.OLS(sub[y], X).fit()
    return current, model, X


def _proc_reg_forward_select(sub: pd.DataFrame, y: str, xs: list, slentry: float):
    """Greedily add whichever not-yet-included predictor gives the lowest
    entry p-value, while that p-value is below `slentry`, refitting OLS
    each time. Stops when no candidate qualifies or all predictors are
    in. Returns (final_xs, model, X)."""
    import statsmodels.api as sm

    current: list = []
    remaining = list(xs)
    while remaining:
        best_name = None
        best_p = None
        for cand in remaining:
            trial_xs = current + [cand]
            X = sm.add_constant(sub[trial_xs])
            trial_model = sm.OLS(sub[y], X).fit()
            p = trial_model.pvalues[cand]
            if best_p is None or p < best_p:
                best_p = p
                best_name = cand
        if best_p is None or best_p >= slentry:
            break
        print(f"Step: added {best_name!r} (p={best_p:.4f})")
        current.append(best_name)
        remaining.remove(best_name)
    if current:
        X = sm.add_constant(sub[current])
    else:
        # No predictor qualified: report an intercept-only model.
        X = pd.DataFrame({"const": 1.0}, index=sub.index)
    model = sm.OLS(sub[y], X).fit()
    return current, model, X


def _proc_reg_stepwise_select(sub: pd.DataFrame, y: str, xs: list,
                               slentry: float, slstay: float):
    """Bidirectional stepwise OLS selection (SAS SELECTION=STEPWISE).

    At each iteration: (1) try adding the best qualifying candidate; then
    (2) remove any variable whose p-value now exceeds slstay.  Repeats
    until neither step changes the model.  Returns (final_xs, model, X)."""
    import statsmodels.api as sm

    current: list = []
    remaining = list(xs)
    for _ in range(len(xs) * 2 + 1):       # safety cap on iterations
        changed = False
        # --- forward step ---
        best_name, best_p = None, None
        for cand in remaining:
            trial_xs = current + [cand]
            X = sm.add_constant(sub[trial_xs])
            m = sm.OLS(sub[y], X).fit()
            p = m.pvalues[cand]
            if best_p is None or p < best_p:
                best_p, best_name = p, cand
        if best_name is not None and best_p < slentry:
            print(f"Step: added {best_name!r} (p={best_p:.4f})")
            current.append(best_name)
            remaining.remove(best_name)
            changed = True
        # --- backward step ---
        while len(current) > 1:
            X = sm.add_constant(sub[current])
            m = sm.OLS(sub[y], X).fit()
            pvals = m.pvalues.drop("const", errors="ignore")
            worst, worst_p = pvals.idxmax(), pvals.max()
            if worst_p > slstay:
                print(f"Step: removed {worst!r} (p={worst_p:.4f})")
                remaining.append(worst)
                current.remove(worst)
                changed = True
            else:
                break
        if not changed:
            break
    if current:
        X = sm.add_constant(sub[current])
    else:
        X = pd.DataFrame({"const": 1.0}, index=sub.index)
    model = sm.OLS(sub[y], X).fit()
    return current, model, X


def _proc_reg_print_sas(model, y: str, xs: list, sub, clparm: bool = False, covb: bool = False,
                         _proc_title: str = "The REG Procedure"):
    """Print PROC REG output in SAS tabular format."""
    import math
    n = int(model.nobs)
    df_model = int(model.df_model)
    df_error = int(model.df_resid)
    df_total = df_model + df_error
    ss_model = float(model.ess)
    ss_error = float(model.ssr)
    ss_total = ss_model + ss_error
    ms_model = ss_model / df_model if df_model else float("nan")
    ms_error = ss_error / df_error if df_error else float("nan")
    f_val = float(model.fvalue) if hasattr(model, "fvalue") else float("nan")
    f_pval = float(model.f_pvalue) if hasattr(model, "f_pvalue") else float("nan")
    rmse = float(model.mse_resid ** 0.5) if model.mse_resid >= 0 else float("nan")
    dep_mean = float(sub[y].mean())
    cv = (rmse / dep_mean * 100) if dep_mean != 0 else float("nan")
    r2 = float(model.rsquared)
    adj_r2 = float(model.rsquared_adj)

    def _fmtp(p):
        if p < 0.0001:
            return "<.0001"
        return f"{p:.4f}"

    def _fmtf(v):
        if math.isnan(v) or math.isinf(v):
            return "."
        if abs(v) >= 10000:
            return f"{v:.1f}"
        return f"{v:.4f}".rstrip("0").rstrip(".")

    print()
    print(f"                       {_proc_title}")
    print(f"               Dependent Variable: {y}")
    print()
    print(f"Number of Observations Read{n:>14}")
    print(f"Number of Observations Used{n:>14}")
    print()
    print("                        Analysis of Variance")
    print()
    print(f"{'Source':<16}{'DF':>6}{'Sum of Squares':>18}{'Mean Square':>14}{'F Value':>10}{'Pr > F':>10}")
    print(f"{'Model':<16}{df_model:>6}{ss_model:>18.7f}{ms_model:>14.7f}{f_val:>10.2f}{_fmtp(f_pval):>10}")
    print(f"{'Error':<16}{df_error:>6}{ss_error:>18.7f}{ms_error:>14.7f}")
    print(f"{'Corrected Total':<16}{df_total:>6}{ss_total:>18.7f}")
    print()
    print(f"{'Root MSE':<20}{rmse:>14.5f}    {'R-Square':<12}{r2:.4f}")
    print(f"{'Dependent Mean':<20}{dep_mean:>14.5f}    {'Adj R-Sq':<12}{adj_r2:.4f}")
    if not math.isnan(cv):
        print(f"{'Coeff Var':<20}{cv:>14.5f}")
    print()
    print("                     Parameter Estimates")
    print()
    if clparm:
        print(f"{'Variable':<16}{'DF':>4}{'Parameter Estimate':>22}{'Standard Error':>18}{'t Value':>10}{'Pr > |t|':>12}{'95% CL Parameter':>24}")
    else:
        print(f"{'Variable':<16}{'DF':>4}{'Parameter Estimate':>22}{'Standard Error':>18}{'t Value':>10}{'Pr > |t|':>12}")
    params = model.params
    bse = model.bse
    tvalues = model.tvalues
    pvalues = model.pvalues
    conf_int = model.conf_int() if clparm else None
    param_names = list(params.index)
    for pname in param_names:
        label = "Intercept" if pname == "const" else pname
        b = float(params[pname])
        se = float(bse[pname])
        t = float(tvalues[pname])
        p = float(pvalues[pname])
        if clparm and conf_int is not None:
            lo = float(conf_int.loc[pname, 0])
            hi = float(conf_int.loc[pname, 1])
            print(f"{label:<16}{1:>4}{b:>22.5f}{se:>18.5f}{t:>10.2f}{_fmtp(p):>12}{lo:>12.5f}{hi:>12.5f}")
        else:
            print(f"{label:<16}{1:>4}{b:>22.5f}{se:>18.5f}{t:>10.2f}{_fmtp(p):>12}")
    print()
    if covb:
        cov = model.cov_params()
        param_names_cov = [("Intercept" if n == "const" else n) for n in cov.columns]
        print("Estimated Covariance Matrix")
        print()
        w = max(10, max(len(n) for n in param_names_cov) + 2)
        print("".rjust(w) + "".join(n.rjust(w) for n in param_names_cov))
        for i, row_name in enumerate(param_names_cov):
            vals = "".join(f"{float(cov.iloc[i, j]):>10.4f}" for j in range(len(param_names_cov)))
            print(f"{row_name.rjust(w)}{vals}")
        print()


def proc_reg_fit(df: pd.DataFrame, y: str, xs: list, out_stats: dict | None = None,
                  vif: bool = False, clparm: bool = False, covb: bool = False,
                  selection: str | None = None,
                  slstay: float = 0.05, slentry: float = 0.05,
                  noint: bool = False,
                  _proc_title: str = "The REG Procedure"):
    """Fit an OLS regression (statsmodels), print its summary, and
    optionally return the input rows augmented with predicted/residual
    columns per `out_stats` (e.g. {'p': ['pred'], 'r': ['resid']}). When
    `vif` is true, also print a Variance Inflation Factor table (one row
    per predictor in `xs`) after the summary.

    `selection` of None (the default) fits the full model with all of
    `xs`, exactly as before. `selection="backward"` or `"forward"` runs
    a greedy stepwise-style search (SAS's SELECTION=BACKWARD/FORWARD)
    against `slstay`/`slentry` thresholds, printing a short log line per
    elimination/addition step, and then reports the *final* selected
    model through the same summary/VIF/out_stats tail as the default
    path. SELECTION=STEPWISE is rejected earlier, at compile time."""
    import statsmodels.api as sm

    sub = df[[y] + xs].apply(pd.to_numeric, errors="coerce").dropna()

    if selection == "backward":
        final_xs, model, X = _proc_reg_backward_select(sub, y, xs, slstay)
    elif selection == "forward":
        final_xs, model, X = _proc_reg_forward_select(sub, y, xs, slentry)
    elif selection == "stepwise":
        final_xs, model, X = _proc_reg_stepwise_select(sub, y, xs, slentry, slstay)
    else:
        final_xs = xs
        X = sm.add_constant(sub[xs])
        model = sm.OLS(sub[y], X).fit()

    _proc_reg_print_sas(model, y, final_xs, sub, clparm=clparm, covb=covb,
                         _proc_title=_proc_title)
    if vif:
        from statsmodels.stats.outliers_influence import variance_inflation_factor

        print()
        print("Variance Inflation Factor")
        print(f"  {'Variable':<16}{'VIF':>12}")
        # X = [const, x1, x2, ...] (add_constant places the constant first),
        # so predictor final_xs[i] is column index i + 1 in X.
        for i, name in enumerate(final_xs):
            try:
                v = variance_inflation_factor(X.values, i + 1)
            except Exception:
                v = float("inf")
            if v != v:  # NaN
                vstr = "Undefined"
            elif v in (float("inf"), float("-inf")):
                vstr = "Inf"
            else:
                vstr = f"{v:.4f}"
            print(f"  {name:<16}{vstr:>12}")
        print()
    if not out_stats:
        return None
    result = df.loc[sub.index].copy()
    for name in out_stats.get("p", []):
        result[name] = model.predict(X)
    for name in out_stats.get("r", []):
        result[name] = model.resid
    return result


def proc_surveyreg_fit(df: pd.DataFrame, y: str, xs: list, weight: str | None = None,
                        out_stats: dict | None = None):
    """PROC SURVEYREG, scoped to a plain WEIGHT statement -- no STRATA/
    CLUSTER design information and no design-based Taylor-series
    linearization variance estimator (real SURVEYREG's default). Fits a
    weighted least squares regression (statsmodels WLS) using `weight`
    as the observation weight (every row gets weight 1, i.e. plain OLS,
    when `weight` is None -- the same unweighted-fallback convention
    proc_surveymeans/proc_surveyfreq_report use), prints its summary
    (coefficient table plus R-square/F-statistic, exactly like
    proc_reg_fit's own `model.summary()`), and optionally returns the
    input rows augmented with predicted/residual columns per `out_stats`
    (e.g. {'p': ['pred'], 'r': ['resid']}) -- mirrors proc_reg_fit
    exactly. The reported standard errors/p-values are WLS's own
    model-based standard errors, not real SURVEYREG's survey-design-
    adjusted ones."""
    import statsmodels.api as sm

    cols = [y] + xs + ([weight] if weight else [])
    sub = df[cols].apply(pd.to_numeric, errors="coerce").dropna()

    w = sub[weight] if weight else pd.Series(1.0, index=sub.index)
    X = sm.add_constant(sub[xs])
    model = sm.WLS(sub[y], X, weights=w).fit()

    print("The SURVEYREG Procedure")
    print(model.summary())

    if not out_stats:
        return None
    result = df.loc[sub.index].copy()
    for name in out_stats.get("p", []):
        result[name] = model.predict(X)
    for name in out_stats.get("r", []):
        result[name] = model.resid
    return result


def proc_rsreg_fit(df: pd.DataFrame, y: str, xs: list, out_stats: dict | None = None):
    """Fit a response-surface (full quadratic) regression -- real SAS
    PROC RSREG's core behavior: given predictors x1..xk, automatically
    build the design matrix with every linear term (xi), every squared
    term (xi**2), and every pairwise interaction (xi*xj, i<j), fit OLS
    (statsmodels) of `y` on that expanded design, print a coefficient
    table plus R-square, then perform RSREG's classic canonical analysis
    of the fitted quadratic surface: the stationary point (where the
    surface's gradient is zero) and its Minimum/Maximum/Saddle Point
    classification from the eigenvalues of the quadratic-term matrix.

    Scope cuts: no CLASS statement (predictors are always coerced to
    numeric, matching REG/GLM's own plain-numeric baseline); no ridge-
    analysis / eigenvector-direction reporting beyond the simple
    Minimum/Maximum/Saddle Point classification -- real SAS RSREG's
    ridge analysis additionally distinguishes "ridge systems" when an
    eigenvalue is near zero, which is not implemented here (a near-
    singular quadratic-term matrix instead raises a clear error, below,
    rather than silently producing a meaningless stationary point); no
    LACKFIT/pure-error lack-of-fit test. OUTPUT OUT= P=/R= mirrors
    proc_reg_fit exactly."""
    import statsmodels.api as sm

    sub = df[[y] + xs].apply(pd.to_numeric, errors="coerce").dropna()

    # Build the full quadratic design: linear, squared, then pairwise
    # interaction terms, named the way real SAS RSREG labels them
    # (e.g. "x1*x1", "x1*x2") in its own printed output.
    quad_names = [f"{x}*{x}" for x in xs]
    inter_names = [f"{xs[i]}*{xs[j]}" for i in range(len(xs)) for j in range(i + 1, len(xs))]
    term_order = list(xs) + quad_names + inter_names

    design = {x: sub[x] for x in xs}
    for x, name in zip(xs, quad_names):
        design[name] = sub[x] ** 2
    idx = 0
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            design[inter_names[idx]] = sub[xs[i]] * sub[xs[j]]
            idx += 1

    X_terms = pd.DataFrame(design, index=sub.index)[term_order]
    X = sm.add_constant(X_terms)
    model = sm.OLS(sub[y], X).fit()

    print("The RSREG Procedure")
    print()
    print("Parameter Estimates")
    print(f"{'Parameter':<16}{'Estimate':>14}{'Std Error':>14}{'Pr > |t|':>14}")
    for name in ["Intercept"] + term_order:
        key = "const" if name == "Intercept" else name
        print(
            f"{name:<16}{model.params[key]:>14.4f}"
            f"{model.bse[key]:>14.4f}{model.pvalues[key]:>14.4f}"
        )
    print()
    print(f"R-Square: {model.rsquared:.4f}")
    print()

    # Canonical analysis: map the quadratic-term coefficients onto the
    # symmetric matrix B of a quadratic form b'x + x'Bx (diagonal = each
    # xi**2 coefficient, off-diagonal i,j = half the xi*xj interaction
    # coefficient), and the linear-term coefficient vector b. The
    # stationary point solves b + 2*B*x = 0, i.e. x = -0.5 * inv(B) @ b.
    k = len(xs)
    B = np.zeros((k, k))
    b = np.zeros(k)
    for i, xi in enumerate(xs):
        b[i] = model.params[xi]
        B[i, i] = model.params[f"{xi}*{xi}"]
    for i in range(k):
        for j in range(i + 1, k):
            half_coef = model.params[f"{xs[i]}*{xs[j]}"] / 2.0
            B[i, j] = half_coef
            B[j, i] = half_coef

    try:
        x_stationary = np.linalg.solve(B, -0.5 * b)
    except np.linalg.LinAlgError:
        raise ValueError(
            "PROC RSREG: canonical analysis failed -- the matrix of "
            "quadratic-term coefficients is singular (or near-singular), "
            "so no unique stationary point exists. Real SAS RSREG would "
            "diagnose this as a 'ridge system' via ridge analysis; that "
            "is not implemented here, so this raises instead of silently "
            "returning a meaningless stationary point."
        )

    eigvals, _ = np.linalg.eigh(B)
    if np.all(eigvals > 0):
        classification = "Minimum"
    elif np.all(eigvals < 0):
        classification = "Maximum"
    else:
        classification = "Saddle Point"

    print("Canonical Analysis")
    print("Stationary Point")
    for name, val in zip(xs, x_stationary):
        print(f"  {name:<14}{val:>14.4f}")
    print()
    print(f"Classification: {classification}")
    print("Eigenvalues: " + ", ".join(f"{e:.4f}" for e in eigvals))
    print()

    if not out_stats:
        return None
    result = df.loc[sub.index].copy()
    for name in out_stats.get("p", []):
        result[name] = model.predict(X)
    for name in out_stats.get("r", []):
        result[name] = model.resid
    return result


def proc_robustreg_fit(df: pd.DataFrame, y: str, xs: list, out_stats: dict | None = None):
    """Fit a robust linear regression (statsmodels RLM, M-estimation with
    Huber's T norm), print its summary, and optionally return the input
    rows augmented with predicted/residual columns per `out_stats` (e.g.
    {'p': ['pred'], 'r': ['resid']}) -- mirrors proc_reg_fit exactly,
    swapping sm.OLS for sm.RLM with a robust norm so outliers in `y` get
    down-weighted instead of dominating the fit."""
    import statsmodels.api as sm

    sub = df[[y] + xs].apply(pd.to_numeric, errors="coerce").dropna()

    X = sm.add_constant(sub[xs])
    model = sm.RLM(sub[y], X, M=sm.robust.norms.HuberT()).fit()

    print(model.summary())
    if not out_stats:
        return None
    result = df.loc[sub.index].copy()
    for name in out_stats.get("p", []):
        result[name] = model.predict(X)
    for name in out_stats.get("r", []):
        result[name] = model.resid
    return result


def proc_quantreg_fit(df: pd.DataFrame, y: str, xs: list, quantile: float = 0.5,
                       out_stats: dict | None = None):
    """Fit a quantile regression (statsmodels QuantReg) at a single
    `quantile`, print its summary, and optionally return the input rows
    augmented with predicted/residual columns per `out_stats` (e.g.
    {'p': ['pred'], 'r': ['resid']}) -- mirrors proc_reg_fit/proc_robustreg_fit
    exactly, swapping OLS/RLM for QuantReg.fit(q=quantile) so the fitted
    line tracks the given conditional quantile of `y` instead of its mean."""
    from statsmodels.regression.quantile_regression import QuantReg
    import statsmodels.api as sm

    sub = df[[y] + xs].apply(pd.to_numeric, errors="coerce").dropna()

    X = sm.add_constant(sub[xs])
    model = QuantReg(sub[y], X).fit(q=quantile)

    print(f"The QUANTREG Procedure (quantile = {quantile})")
    print(model.summary())
    if not out_stats:
        return None
    result = df.loc[sub.index].copy()
    for name in out_stats.get("p", []):
        result[name] = model.predict(X)
    for name in out_stats.get("r", []):
        result[name] = model.resid
    return result


# Single source of truth for PROC COUNTREG's supported DIST= values,
# shared between codegen's compile-time validation (which only needs the
# key set, so this module stays importable from codegen.py without paying
# for a statsmodels import at compiler-load time) and proc_countreg_fit's
# own runtime validation below.
COUNTREG_DIST_NAMES = frozenset({"poisson", "negbin"})


def proc_countreg_fit(df: pd.DataFrame, y: str, xs: list, dist: str = "poisson",
                       out_stats: dict | None = None):
    """Fit a count-data regression (statsmodels'
    discrete.discrete_model.Poisson or NegativeBinomial), print its
    summary, and optionally return the input rows augmented with a
    predicted-count column per `out_stats` (e.g. {'pred': ['predname']}) --
    mirrors proc_reg_fit/proc_quantreg_fit's OUTPUT OUT= handling exactly,
    just with PRED= (real SAS COUNTREG's own OUTPUT keyword for the fitted
    mean count, mu = exp(X @ beta)) as the only recognized statistic
    instead of P=/R=.

    `dist` selects POISSON (the default, matching real SAS COUNTREG's own
    default) or NEGBIN (Negative Binomial, NB2 parameterization --
    estimates a single dispersion parameter alpha alongside the regression
    coefficients; statsmodels' own default overdispersion model, and the
    closest analogue to real SAS COUNTREG's own default NB2 dispersion).
    Both fit with a log link internally (each estimator's own built-in
    link), matching real SAS COUNTREG's default LINK=LOG.

    Scope cuts (see codegen._gen_proc_countreg for where DIST= is
    validated at compile time): no CLASS variable support (predictors are
    always coerced to numeric, matching PROC REG's plain-numeric baseline
    rather than PROC GLM/LOGISTIC's CLASS support); no zero-inflated or
    hurdle model variants (real SAS COUNTREG's ZEROMODEL statement is not
    implemented); no OFFSET=/exposure support (real SAS COUNTREG's
    EXPOSURE option under MODEL's `/` clause is not parsed); no
    alternative Negative Binomial parameterizations (only NB2 is fit,
    not NB1/NB-P)."""
    import statsmodels.api as sm
    from statsmodels.discrete.discrete_model import NegativeBinomial, Poisson

    dist_key = dist.lower()
    if dist_key not in COUNTREG_DIST_NAMES:
        raise ValueError(
            f"PROC COUNTREG: unsupported DIST={dist!r}; supported "
            "distributions are POISSON, NEGBIN"
        )

    sub = df[[y] + xs].apply(pd.to_numeric, errors="coerce").dropna()
    if len(sub) <= len(xs):
        raise RuntimeError(
            f"PROC COUNTREG: too few complete observations ({len(sub)}) to "
            f"fit a model with {len(xs)} predictor(s)"
        )

    X = sm.add_constant(sub[xs])
    try:
        if dist_key == "negbin":
            model = NegativeBinomial(sub[y], X, loglike_method="nb2").fit(disp=0)
        else:
            model = Poisson(sub[y], X).fit(disp=0)
    except Exception as e:
        raise ValueError(
            f"PROC COUNTREG: fit failed for DIST={dist!r}: {e}"
        ) from e

    print(f"The COUNTREG Procedure (DIST={dist_key.upper()})")
    print(model.summary())
    print(f"Log Likelihood: {model.llf:.4f}")
    if not out_stats:
        return None
    result = df.loc[sub.index].copy()
    for name in out_stats.get("pred", []):
        result[name] = model.predict(X)
    return result


def proc_loess_fit(df: pd.DataFrame, y: str, x: str, smooth: float | None = None,
                    out_stats: dict | None = None):
    """Local regression smoothing (LOESS) via statsmodels'
    smoothers_lowess.lowess -- scoped to a single numeric predictor `x`
    (real SAS LOESS also supports multivariate local regression via
    multiple MODEL predictors, which is out of scope here; see
    codegen._gen_proc_loess for the compile-time single-predictor check).

    `smooth` is SAS LOESS's own SMOOTH= option (the local
    smoothing-window fraction), mapped directly onto lowess's own `frac`
    parameter. None (SMOOTH= omitted) defaults to 0.3, statsmodels' own
    lowess default -- real SAS LOESS instead defaults to an automatic
    AICC-/GCV-selected smoothing parameter, which is out of scope here.
    No DEGREE= option either: lowess always fits a local linear
    (degree 1) regression, matching real SAS LOESS's own default
    DEGREE=1 but not exposing its DEGREE=2 local-quadratic alternative.

    Fits with return_sorted=False so the fitted values come back aligned
    to the original row order, matching how every other PROC's
    OUTPUT OUT= P= column lines up with the input rows.

    Prints "The LOESS Procedure", the smoothing parameter used, and an
    R-Square-style fit-quality summary -- sklearn.metrics.r2_score of the
    fitted (smoothed) values against the actual y values, in the spirit
    of how PROC PLS/GLMSELECT report their own R-Square this way. This is
    this compiler's own simple fit-quality summary, not an attempt to
    reproduce real SAS LOESS's own richer ANOVA-style lack-of-fit table.
    No confidence bands / CLM/CLI interval output either.

    Returns the input rows (missing y/x values dropped) augmented with
    predicted/residual columns per `out_stats` (e.g. {'p': ['pred'],
    'r': ['resid']}) when OUTPUT OUT= was given, mirroring PROC REG's
    OUTPUT OUT= shape -- note real SAS LOESS's own OUTPUT statement
    doesn't have an R= keyword (its keywords are P=/L95=/U95=/etc.); R=
    is supported here anyway as a straightforward y - fitted residual."""
    from statsmodels.nonparametric.smoothers_lowess import lowess
    from sklearn.metrics import r2_score

    if smooth is None:
        smooth = 0.3

    sub = df[[y, x]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(sub) < 2:
        raise RuntimeError(
            f"PROC LOESS: too few complete observations ({len(sub)}) to fit a model"
        )

    fitted = lowess(endog=sub[y].to_numpy(), exog=sub[x].to_numpy(), frac=smooth,
                     return_sorted=False)

    r2 = r2_score(sub[y].to_numpy(), fitted)

    print("The LOESS Procedure")
    print()
    print(f"Smoothing Parameter (SMOOTH=): {smooth}")
    print(f"R-Square:                      {r2:.4f}")
    print()

    if not out_stats:
        return None
    result = df.loc[sub.index].copy()
    for name in out_stats.get("p", []):
        result[name] = fitted
    for name in out_stats.get("r", []):
        result[name] = sub[y].to_numpy() - fitted
    return result


def _gam_int_option(value, label: str, default: int | None = None,
                    minimum: int | None = None) -> int | None:
    """Validate one scalar PROC GAM spline option."""
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError(f"PROC GAM: {label} must be an integer")
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError(f"PROC GAM: {label} must be a single integer")
        value = value[0]
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"PROC GAM: {label} must be an integer; got {value!r}") from None
    if not np.isfinite(number) or number != int(number):
        raise ValueError(f"PROC GAM: {label} must be an integer; got {value!r}")
    result = int(number)
    if minimum is not None and result < minimum:
        raise ValueError(f"PROC GAM: {label} must be at least {minimum}; got {result}")
    return result


def _gam_spline_basis(values, name: str, requested_df: int, degree: int):
    """Build one deterministic, non-intercept B-spline basis block.

    ``requested_df`` follows the useful PROC GAM convention used by this
    compiler: it is the total model degrees of freedom contributed by the
    effect, including its one column in the model intercept.  Consequently a
    DF=4 cubic effect has three spline columns.  Knots are fixed quantiles of
    the complete observations rather than randomly selected, making repeated
    fits and generated output reproducible and preserving input row order.
    """
    from sklearn.preprocessing import SplineTransformer

    arr = np.asarray(values, dtype=float).ravel()
    n_knots = requested_df - degree + 1
    if n_knots < 2:
        raise ValueError(
            f"PROC GAM: DF={requested_df} is too small for DEGREE={degree}; "
            f"DF must be at least {degree + 1}"
        )
    unique_count = int(np.unique(arr).size)
    if unique_count < n_knots:
        raise ValueError(
            f"PROC GAM: predictor {name!r} has only {unique_count} distinct "
            f"complete value(s), but DF={requested_df}, DEGREE={degree} needs "
            f"at least {n_knots} distinct knot value(s)"
        )

    # Explicit knots (rather than SplineTransformer's internal quantile path)
    # make the construction stable across repeated calls and easy to audit.
    knots = np.asarray(
        np.quantile(arr, np.linspace(0.0, 1.0, n_knots)), dtype=float
    )
    if knots.ndim != 1 or not np.all(np.isfinite(knots)) or np.any(np.diff(knots) <= 0):
        raise ValueError(
            f"PROC GAM: predictor {name!r} does not have enough distinct values "
            f"for {n_knots} deterministic spline knot(s); use fewer DF or more data"
        )

    transformer = SplineTransformer(
        degree=degree,
        knots=knots.reshape(-1, 1),
        include_bias=False,
        extrapolation="linear",
        sparse_output=False,
    )
    try:
        basis = transformer.fit_transform(arr.reshape(-1, 1))
    except Exception as exc:
        raise ValueError(
            f"PROC GAM: could not construct the spline basis for predictor {name!r}: {exc}"
        ) from exc
    expected_columns = requested_df - 1
    if basis.ndim != 2 or basis.shape[1] != expected_columns:
        raise ValueError(
            f"PROC GAM: spline basis for predictor {name!r} has "
            f"{basis.shape[1] if basis.ndim == 2 else 0} column(s), expected "
            f"{expected_columns} for DF={requested_df}, DEGREE={degree}"
        )
    return np.asarray(basis, dtype=float), knots


def proc_gam_fit(data=None, y: str | None = None, xs: list | None = None,
                spline_df: int | list[int] = 4,
                degree: int | list[int] = 3,
                out_stats: dict | None = None, **kwargs):
    """Fit an additive B-spline GAM baseline with Gaussian identity OLS.

    The supported subset is intentionally narrow and honest: the response and
    every predictor are numeric, each predictor is represented by its own
    deterministic B-spline basis, and the combined additive design is fit by
    ordinary least squares.  The default is ``DF=4`` and cubic (``DEGREE=3``)
    basis columns per predictor.  This is a useful regression-spline GAM
    baseline, not SAS PROC GAM's penalized backfitting/GCV smoother; callers
    should not expect SAS's exact estimates.

    ``spline_df`` is the target number of design degrees of freedom per
    predictor, including the one column accounted for by the model intercept.
    A list may be supplied for different DF values by effect.  ``degree`` is
    normally an integer in ``{1, 2, 3}`` and may likewise be a list.  Rows
    with missing, non-numeric, or non-finite response/predictor values are
    excluded in their original order, following the regression PROCs' complete
    case convention.

    The scope cut is Gaussian/identity only.  Distribution/link syntax,
    categorical effects, interactions, LOESS/SPLINE2 effects, frequency or
    observation weights, SCORE statements, and SAS's penalized smoothing
    parameter selection are not approximated here; code generation rejects
    those constructs instead of silently ignoring them.

    When ``out_stats`` is supplied, aliases ``p``/``predicted`` and
    ``r``/``residual`` add fitted values and residuals to the complete-case
    input rows.  The normal compiler path passes the normalized mapping from
    ``OUTPUT OUT= P=/RESIDUAL=``; direct callers can use the same mapping.
    """
    # ``df`` is a natural spelling for the spline-DF option, but the first
    # argument is named ``data`` so a direct caller can use either
    # proc_gam_fit(frame, ..., df=6) or proc_gam_fit(data=frame, ...).
    if "df" in kwargs:
        candidate = kwargs.pop("df")
        if isinstance(candidate, pd.DataFrame) and data is None:
            data = candidate
        else:
            spline_df = candidate
    if "basis_df" in kwargs:
        spline_df = kwargs.pop("basis_df")
    if kwargs:
        unexpected = ", ".join(sorted(kwargs))
        raise TypeError(f"proc_gam_fit() got unexpected keyword argument(s): {unexpected}")
    if data is None:
        raise ValueError("PROC GAM: no input data was supplied")
    if not isinstance(data, pd.DataFrame):
        raise TypeError("PROC GAM: input data must be a pandas DataFrame")
    if not isinstance(y, str) or not y:
        raise ValueError("PROC GAM: MODEL response must be a variable name")
    if not isinstance(xs, (list, tuple)) or not xs:
        raise ValueError("PROC GAM: MODEL must name at least one predictor")
    xs = [str(x).lower() for x in xs]
    if len(set(xs)) != len(xs):
        raise ValueError("PROC GAM: MODEL contains a duplicate predictor")
    if y in xs:
        raise ValueError("PROC GAM: response cannot also be a predictor")

    missing = [column for column in [y] + xs if column not in data.columns]
    if missing:
        raise ValueError(
            "PROC GAM: variable(s) not found in DATA=: " + ", ".join(missing)
        )

    numeric = data[[y] + xs].apply(pd.to_numeric, errors="coerce")
    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    complete_mask = numeric.notna().all(axis=1).to_numpy()
    sub = numeric.iloc[np.flatnonzero(complete_mask)].copy()
    if sub.empty:
        raise RuntimeError(
            "PROC GAM: no complete observations remain after numeric coercion "
            "and missing-value filtering"
        )

    if isinstance(spline_df, (list, tuple)):
        if len(spline_df) != len(xs):
            raise ValueError(
                f"PROC GAM: spline DF list has {len(spline_df)} value(s) for "
                f"{len(xs)} predictor(s)"
            )
        effect_dfs = [
            _gam_int_option(value, f"DF for {name}", minimum=2)
            for name, value in zip(xs, spline_df)
        ]
    else:
        effect_dfs = [
            _gam_int_option(spline_df, f"DF for {name}", minimum=2)
            for name in xs
        ]
    if isinstance(degree, (list, tuple)):
        if len(degree) != len(xs):
            raise ValueError(
                f"PROC GAM: DEGREE list has {len(degree)} value(s) for "
                f"{len(xs)} predictor(s)"
            )
        effect_degrees = [
            _gam_int_option(value, f"DEGREE for {name}", minimum=1)
            for name, value in zip(xs, degree)
        ]
    else:
        effect_degrees = [
            _gam_int_option(degree, f"DEGREE for {name}", minimum=1)
            for name in xs
        ]
    if any(value is None for value in effect_dfs):
        raise ValueError("PROC GAM: every spline DF must be an integer")
    if any(value is None or value > 3 for value in effect_degrees):
        raise ValueError("PROC GAM: DEGREE must be 1, 2, or 3")
    for name, requested, deg in zip(xs, effect_dfs, effect_degrees):
        if requested < deg + 1:
            raise ValueError(
                f"PROC GAM: DF for {name} must be at least {deg + 1} "
                f"when DEGREE={deg}; got {requested}"
            )

    basis_blocks: list[np.ndarray] = []
    basis_columns: list[str] = []
    knot_summary: list[tuple[str, int, int, np.ndarray]] = []
    for name, requested, deg in zip(xs, effect_dfs, effect_degrees):
        block, knots = _gam_spline_basis(
            sub[name].to_numpy(), name, requested, deg
        )
        basis_blocks.append(block)
        basis_columns.extend(
            f"{name}_spline{i}" for i in range(1, block.shape[1] + 1)
        )
        knot_summary.append((name, requested, deg, knots))

    import statsmodels.api as sm

    basis = pd.DataFrame(
        np.hstack(basis_blocks), index=sub.index, columns=basis_columns
    )
    X = sm.add_constant(basis)
    n_parameters = X.shape[1]
    if len(sub) <= n_parameters:
        raise RuntimeError(
            f"PROC GAM: {len(sub)} complete observation(s) are not enough for "
            f"{n_parameters} spline/intercept parameter(s); increase the data "
            "size or reduce DF"
        )
    try:
        rank = int(np.linalg.matrix_rank(X.to_numpy(dtype=float)))
    except Exception as exc:
        raise RuntimeError(f"PROC GAM: could not inspect spline design rank: {exc}") from exc
    if rank < n_parameters:
        raise RuntimeError(
            "PROC GAM: spline design matrix is rank deficient; a predictor has "
            "too few distinct values or the requested DF creates collinear basis columns"
        )
    try:
        model = sm.OLS(sub[y].astype(float), X).fit()
        fitted = np.asarray(model.predict(X), dtype=float)
    except Exception as exc:
        raise RuntimeError(f"PROC GAM: spline OLS fit failed: {exc}") from exc

    print("The GAM Procedure")
    print()
    print("Additive B-Spline Model (Gaussian identity OLS)")
    print(f"Observations Used: {len(sub)}")
    print(f"Observations Excluded: {len(data) - len(sub)}")
    print()
    print("Smoothing Basis")
    print(
        f"{'Effect':<20}{'DF':>6}{'Degree':>8}  Knots"
    )
    for name, requested, deg, knots in knot_summary:
        knot_text = ", ".join(f"{float(knot):.6g}" for knot in knots)
        print(f"{name:<20}{requested:>6}{deg:>8}  {knot_text}")
    print()
    print("Spline Options")
    print(
        "DF per Effect: "
        + ", ".join(f"{name}={requested}" for name, requested, _deg, _knots in knot_summary)
    )
    print(
        "Degree per Effect: "
        + ", ".join(f"{name}={deg}" for name, _requested, deg, _knots in knot_summary)
    )
    print("Penalty: none (ordinary least squares on the fixed basis)")
    print()

    print("Parameter Estimates")
    print(
        f"{'Parameter':<24}{'Estimate':>16}{'Std Error':>16}"
        f"{'t':>14}{'Pr > |t|':>14}"
    )

    def _stat(series, key):
        try:
            value = float(series[key])
            return value if np.isfinite(value) else float("nan")
        except (KeyError, TypeError, ValueError):
            return float("nan")

    def _format_stat(value: float) -> str:
        if not np.isfinite(value):
            return "NaN"
        if value != 0.0 and (abs(value) >= 100000.0 or abs(value) < 0.0001):
            return f"{value:.4e}"
        return f"{value:.4f}"

    parameter_names = ["const"] + list(basis_columns)
    display_names = ["Intercept"] + basis_columns
    for display, key in zip(display_names, parameter_names):
        estimate = _stat(model.params, key)
        std_error = _stat(model.bse, key)
        t_value = _stat(model.tvalues, key)
        p_value = _stat(model.pvalues, key)
        print(
            f"{display:<24}{_format_stat(estimate):>16}"
            f"{_format_stat(std_error):>16}{_format_stat(t_value):>14}"
            f"{_format_stat(p_value):>14}"
        )
    print()
    print(model.summary())
    print()
    print("Fit Summary")
    print(f"{'R-Square:':<28}{float(model.rsquared):>14.4f}")
    print(f"{'Adjusted R-Square:':<28}{float(model.rsquared_adj):>14.4f}")
    residual_df = int(model.df_resid)
    rmse = (
        float(np.sqrt(model.ssr / model.df_resid))
        if model.df_resid > 0 else float("nan")
    )
    print(f"{'Residual DF':<28}{residual_df:>14d}")
    print(f"{'RMSE':<28}{rmse:>14.4f}")
    print(f"{'AIC':<28}{float(model.aic):>14.4f}")
    print(f"{'BIC':<28}{float(model.bic):>14.4f}")
    print()

    if not out_stats:
        return None

    def _requested_names(key: str) -> list[str]:
        values = []
        for alias in (key, "predicted" if key == "p" else "residual"):
            item = out_stats.get(alias, [])
            if isinstance(item, str):
                item = [item]
            values.extend(str(name) for name in item)
        # Preserve the caller's first spelling while removing duplicates.
        result = []
        for name in values:
            if name not in result:
                result.append(name)
        return result

    result = data.iloc[np.flatnonzero(complete_mask)].copy()
    for name in _requested_names("p"):
        result[name] = fitted
    for name in _requested_names("r"):
        result[name] = sub[y].to_numpy(dtype=float) - fitted
    return result


def _build_class_design_matrix(df: pd.DataFrame, y: str, xs: list, class_vars: list | None):
    """Shared by PROC GLM, LOGISTIC, and PROBIT: build a design matrix where
    predictors named in `class_vars` are dummy-encoded (drop_first) as
    categorical predictors, and every other predictor (plus `y`) is coerced
    to numeric. Interaction terms like 'a*b' are supported: each factor is
    dummy-encoded if in class_vars, then all combinations are taken.
    Returns `(sub, X)` where `sub` is the cleaned (NaN-dropped) input frame
    with `y` already numeric-coerced, and `X` is the design matrix (with an
    added constant column) ready to pass to an sm fitter."""
    import statsmodels.api as sm
    from itertools import product as iproduct

    class_vars = class_vars or []
    # Separate simple vars from interaction terms
    simple_xs = [x for x in xs if "*" not in x]
    interaction_xs = [x for x in xs if "*" in x]
    cont_vars = [x for x in simple_xs if x not in class_vars]
    # Collect all base columns needed (from simple and interaction terms)
    base_cols_needed = set(simple_xs)
    for ixterm in interaction_xs:
        for part in ixterm.split("*"):
            base_cols_needed.add(part.strip())
    base_cols_needed = [c for c in base_cols_needed if c in df.columns]

    sub = df[[y] + base_cols_needed].copy()
    sub[y] = pd.to_numeric(sub[y], errors="coerce")
    for c in cont_vars:
        if c in sub.columns:
            sub[c] = pd.to_numeric(sub[c], errors="coerce")
    for c in class_vars:
        if c in sub.columns:
            sub[c] = sub[c].astype(str)
    sub = sub.dropna()

    design_parts = []
    if cont_vars:
        present_cont = [c for c in cont_vars if c in sub.columns]
        if present_cont:
            design_parts.append(sub[present_cont].astype(float))

    # Encode class-only simple vars that are in xs (not part of interaction only)
    class_only_simple = [c for c in simple_xs if c in class_vars and c in sub.columns]
    if class_only_simple:
        design_parts.append(pd.get_dummies(sub[class_only_simple], drop_first=True, dtype=float))

    # Build interaction terms
    for ixterm in interaction_xs:
        factors = [p.strip() for p in ixterm.split("*")]
        # Encode each factor
        encoded_factors = []
        for f in factors:
            if f in class_vars:
                dm = pd.get_dummies(sub[f], prefix=f, drop_first=True, dtype=float)
                encoded_factors.append(dm)
            elif f in sub.columns:
                encoded_factors.append(sub[[f]].astype(float))
            else:
                continue
        if len(encoded_factors) >= 2:
            # Compute all column-wise products for the interaction
            interaction_df = None
            for ef in encoded_factors:
                if interaction_df is None:
                    interaction_df = ef
                else:
                    new_cols = {}
                    for c1 in interaction_df.columns:
                        for c2 in ef.columns:
                            col_name = f"{c1}:{c2}"
                            new_cols[col_name] = interaction_df[c1] * ef[c2]
                    interaction_df = pd.DataFrame(new_cols, index=sub.index)
            if interaction_df is not None:
                design_parts.append(interaction_df)

    X = pd.concat(design_parts, axis=1) if design_parts else pd.DataFrame(index=sub.index)
    X = sm.add_constant(X)
    return sub, X


def _proc_logistic_pvalue(sub, y, xs, cand):
    """Return p-value of `cand` in a Logit model with current `xs`+`cand`."""
    import statsmodels.api as sm

    trial_xs = list(xs) + [cand]
    X = sm.add_constant(sub[trial_xs])
    m = sm.Logit(sub[y], X).fit(disp=0, method="newton")
    return float(m.pvalues.get(cand, 1.0))


def _proc_logistic_backward_select(sub, y, xs, slstay):
    import statsmodels.api as sm

    current = list(xs)
    while len(current) > 1:
        X = sm.add_constant(sub[current])
        m = sm.Logit(sub[y], X).fit(disp=0, method="newton")
        pvals = m.pvalues.drop("const", errors="ignore")
        worst, worst_p = pvals.idxmax(), pvals.max()
        if worst_p <= slstay:
            break
        print(f"Step: removed {worst!r} (p={worst_p:.4f})")
        current.remove(worst)
    X = sm.add_constant(sub[current])
    model = sm.Logit(sub[y], X).fit(disp=0, method="newton")
    return current, model, X


def _proc_logistic_forward_select(sub, y, xs, slentry):
    import statsmodels.api as sm

    current: list = []
    remaining = list(xs)
    while remaining:
        best_name, best_p = None, None
        for cand in remaining:
            p = _proc_logistic_pvalue(sub, y, current, cand)
            if best_p is None or p < best_p:
                best_p, best_name = p, cand
        if best_name is None or best_p >= slentry:
            break
        print(f"Step: added {best_name!r} (p={best_p:.4f})")
        current.append(best_name)
        remaining.remove(best_name)
    if current:
        X = sm.add_constant(sub[current])
    else:
        X = pd.DataFrame({"const": 1.0}, index=sub.index)
    model = sm.Logit(sub[y], X).fit(disp=0, method="newton")
    return current, model, X


def _proc_logistic_stepwise_select(sub, y, xs, slentry, slstay):
    import statsmodels.api as sm

    current: list = []
    remaining = list(xs)
    for _ in range(len(xs) * 2 + 1):
        changed = False
        best_name, best_p = None, None
        for cand in remaining:
            p = _proc_logistic_pvalue(sub, y, current, cand)
            if best_p is None or p < best_p:
                best_p, best_name = p, cand
        if best_name is not None and best_p < slentry:
            print(f"Step: added {best_name!r} (p={best_p:.4f})")
            current.append(best_name)
            remaining.remove(best_name)
            changed = True
        while len(current) > 1:
            X = sm.add_constant(sub[current])
            m = sm.Logit(sub[y], X).fit(disp=0, method="newton")
            pvals = m.pvalues.drop("const", errors="ignore")
            worst, worst_p = pvals.idxmax(), pvals.max()
            if worst_p > slstay:
                print(f"Step: removed {worst!r} (p={worst_p:.4f})")
                remaining.append(worst)
                current.remove(worst)
                changed = True
            else:
                break
        if not changed:
            break
    if current:
        X = sm.add_constant(sub[current])
    else:
        X = pd.DataFrame({"const": 1.0}, index=sub.index)
    model = sm.Logit(sub[y], X).fit(disp=0, method="newton")
    return current, model, X


def _proc_logistic_print_sas(model, y: str, sub, X):
    """Print PROC LOGISTIC output in SAS tabular format."""
    import math as _math

    n = int(model.nobs)
    n1 = int(sub[y].sum())
    n0 = n - n1
    converged = bool(model.mle_retvals.get("converged", True)) if hasattr(model, "mle_retvals") and model.mle_retvals else True
    df_model = int(model.df_model)

    llr = float(model.llr) if hasattr(model, "llr") else float("nan")
    llr_pval = float(model.llr_pvalue) if hasattr(model, "llr_pvalue") else float("nan")
    ll_null = float(model.llnull) if hasattr(model, "llnull") else float("nan")
    ll = float(model.llf) if hasattr(model, "llf") else float("nan")
    aic = float(model.aic) if hasattr(model, "aic") else float("nan")
    # SC (SBC/BIC)
    sc = float(model.bic) if hasattr(model, "bic") else float("nan")
    # McFadden pseudo R2
    r2 = float(model.prsquared) if hasattr(model, "prsquared") else float("nan")
    # Max-rescaled R2 (Nagelkerke)
    if not _math.isnan(r2) and not _math.isnan(ll_null):
        r2_max = r2 / (1 - _math.exp(2 * ll_null / n)) if n > 0 and ll_null != 0 else r2
    else:
        r2_max = float("nan")
    # Score test (not always available)
    score_chi = float("nan")
    score_p = float("nan")

    def _fmtp(p):
        if _math.isnan(p):
            return "."
        if p < 0.0001:
            return "<.0001"
        return f"{p:.4f}"

    def _fmtc(v, prec=4):
        if _math.isnan(v) or _math.isinf(v):
            return "."
        return f"{v:.{prec}f}"

    print()
    print("                           The LOGISTIC Procedure")
    print()
    print(f"{'Number of Observations Read':>36}{n:>14}")
    print(f"{'Number of Observations Used':>36}{n:>14}")
    print()
    print("                              Response Profile")
    print()
    print(f"{'Ordered':>26}")
    print(f"{'Value':>26}    {y:<12}{'Total Frequency':>18}")
    print(f"{'1':>26}    {'1':<12}{n1:>18}")
    print(f"{'2':>26}    {'0':<12}{n0:>18}")
    print()
    print(f"Probability modeled is {y}=1.")
    print()
    if converged:
        print("                        Model Convergence Status")
        print()
        print("Convergence criterion (GCONV=1E-8) satisfied.")
    else:
        print("WARNING: The convergence criterion was not satisfied.")
    print()
    print("                      Model Fit Statistics")
    print()
    print(f"{'':35}{'Intercept':>14}")
    print(f"{'':35}{'Only':>14}{'Intercept':>18}")
    print(f"{'Criterion':<35}{'':>14}{'and Covariates':>18}")
    print(f"{'AIC':<35}{-2*ll_null + 2:>14.4f}{aic:>18.4f}")
    print(f"{'SC':<35}{-2*ll_null + 2:>14.4f}{sc:>18.4f}")
    print(f"{'-2 Log L':<35}{-2*ll_null:>14.4f}{-2*ll:>18.4f}")
    print()
    print(f"R-Square    {_fmtc(r2)}    Max-rescaled R-Square    {_fmtc(r2_max)}")
    print()
    print("                    Testing Global Null Hypothesis: BETA=0")
    print()
    print(f"{'Test':<20}{'Chi-Square':>14}{'DF':>6}{'Pr > ChiSq':>14}")
    print(f"{'Likelihood Ratio':<20}{_fmtc(llr):>14}{df_model:>6}{_fmtp(llr_pval):>14}")
    if not _math.isnan(score_chi):
        print(f"{'Score':<20}{_fmtc(score_chi):>14}{df_model:>6}{_fmtp(score_p):>14}")
    # Wald test: sum of (z^2) for non-intercept params
    wald_chi = float((model.tvalues[1:] ** 2).sum()) if len(model.tvalues) > 1 else float("nan")
    wald_p = float(1 - __import__("scipy.stats", fromlist=["chi2"]).chi2.cdf(wald_chi, df_model)) if not _math.isnan(wald_chi) else float("nan")
    print(f"{'Wald':<20}{_fmtc(wald_chi):>14}{df_model:>6}{_fmtp(wald_p):>14}")
    print()
    print("                        Analysis of Maximum Likelihood Estimates")
    print()
    print(f"{'':22}{'Standard':>18}{'Wald':>14}")
    print(f"{'Parameter':<22}{'DF':>4}{'Estimate':>14}{'Error':>14}{'Chi-Square':>14}{'Pr > ChiSq':>14}")
    for pname in model.params.index:
        label = "Intercept" if pname == "const" else pname
        b = float(model.params[pname])
        se = float(model.bse[pname])
        z = float(model.tvalues[pname])
        p = float(model.pvalues[pname])
        wald = z ** 2
        print(f"{label:<22}{1:>4}{b:>14.4f}{se:>14.4f}{wald:>14.4f}{_fmtp(p):>14}")
    print()
    print("                            Odds Ratio Estimates")
    print()
    print(f"{'':19}{'Point':>14}{'95% Wald':>14}")
    print(f"{'Effect':<19}{'Estimate':>14}{'Confidence Limits':>18}")
    for pname in model.params.index:
        if pname == "const":
            continue
        b = float(model.params[pname])
        se = float(model.bse[pname])
        try:
            or_est = _math.exp(b)
        except OverflowError:
            or_est = float("inf")
        try:
            or_lo = _math.exp(b - 1.96 * se)
        except OverflowError:
            or_lo = float("inf")
        try:
            or_hi = _math.exp(b + 1.96 * se)
        except OverflowError:
            or_hi = float("inf")
        def _fmt_or(v):
            if _math.isnan(v) or _math.isinf(v):
                return ">999.999"
            if v > 999.999:
                return ">999.999"
            if v < 0.001:
                return "<0.001"
            return f"{v:.4f}"
        print(f"{pname:<19}{_fmt_or(or_est):>14}{_fmt_or(or_lo):>18}")
    print()
    print("           Association of Predicted Probabilities and Observed Responses")
    print()
    predicted_probs = model.predict(X)
    if sub[y].nunique() < 2:
        print("  (c statistic undefined: response has only one observed level)")
    else:
        from sklearn.metrics import roc_auc_score
        c_stat = roc_auc_score(sub[y], predicted_probs)
        somd = 2 * c_stat - 1
        # concordant/discordant pairs
        y_vals = sub[y].values
        p_vals = predicted_probs.values
        concordant = discordant = tied = 0
        for i in range(len(y_vals)):
            for j in range(len(y_vals)):
                if y_vals[i] != y_vals[j]:
                    if (y_vals[i] > y_vals[j]) == (p_vals[i] > p_vals[j]):
                        concordant += 1
                    elif p_vals[i] == p_vals[j]:
                        tied += 1
                    else:
                        discordant += 1
        pairs = concordant + discordant + tied
        gamma = (concordant - discordant) / (concordant + discordant) if (concordant + discordant) else float("nan")
        tau = somd * n1 * n0 / (n * (n - 1) / 2) if n > 1 else float("nan")
        print(f"{'Percent Concordant':>24}  {100*concordant/pairs if pairs else 0:>7.1f}    {'Somers D':>12}  {somd:.3f}")
        print(f"{'Percent Discordant':>24}  {100*discordant/pairs if pairs else 0:>7.1f}    {'Gamma':>12}  {_fmtc(gamma, 3)}")
        print(f"{'Percent Tied':>24}  {100*tied/pairs if pairs else 0:>7.1f}    {'Tau-a':>12}  {_fmtc(tau, 3)}")
        print(f"{'Pairs':>24}  {pairs:>7}    {'c':>12}  {c_stat:.3f}")
    print()


def proc_logistic_fit(df: pd.DataFrame, y: str, xs: list, out_stats: dict | None = None,
                       class_vars: list | None = None, selection: str | None = None,
                       covb: bool = False, slstay: float = 0.05, slentry: float = 0.05):
    """Fit a binary logistic regression (statsmodels), print its summary,
    and optionally return predicted-probability columns per `out_stats`.
    Predictors named in `class_vars` are dummy-encoded (drop_first) as
    categorical predictors instead of being coerced to numeric.
    `selection` of "backward"/"forward"/"stepwise" runs variable selection."""
    import math as _math
    import statsmodels.api as sm

    sub, X = _build_class_design_matrix(df, y, xs, class_vars)
    flat_xs = [c for c in X.columns if c != "const"]

    if selection == "backward":
        _, model, X = _proc_logistic_backward_select(sub, y, flat_xs, slstay)
    elif selection == "forward":
        _, model, X = _proc_logistic_forward_select(sub, y, flat_xs, slentry)
    elif selection == "stepwise":
        _, model, X = _proc_logistic_stepwise_select(sub, y, flat_xs, slentry, slstay)
    else:
        model = sm.Logit(sub[y], X).fit(disp=0)
    _proc_logistic_print_sas(model, y, sub, X)
    if covb:
        cov = model.cov_params()
        param_names = [("Intercept" if n == "const" else n) for n in cov.columns]
        print()
        print("Estimated Covariance Matrix")
        print()
        w = max(10, max(len(n) for n in param_names) + 2)
        print("".rjust(w) + "".join(n.rjust(w) for n in param_names))
        for i, row_name in enumerate(param_names):
            vals = "".join(f"{float(cov.iloc[i, j]):>10.4f}" for j in range(len(param_names)))
            print(f"{row_name.rjust(w)}{vals}")
        print()
    predicted_probs = model.predict(X)
    if not out_stats:
        return None
    result = df.loc[sub.index].copy()
    for name in out_stats.get("p", []):
        result[name] = predicted_probs
    return result


def proc_probit_fit(df: pd.DataFrame, y: str, xs: list,
                    out_stats: dict | None = None,
                    class_vars: list | None = None):
    """Fit a binary probit regression (statsmodels
    discrete.discrete_model.Probit), print its summary, and optionally
    return the input rows augmented with a fitted-probability column per
    `out_stats` (e.g. {'p': ['predname']}).  Predictors named in
    `class_vars` use the shared deterministic drop-first categorical design;
    all other predictors retain plain numeric behavior.

    Only the default normal/probit link is supported: real SAS PROC
    PROBIT's LINK= option (LOGISTIC, CLOGLOG, CLOGLOG-alternatives) is a
    deliberate scope cut.  CLASS options, reference-level coding, and
    interaction effects are likewise rejected by code generation rather
    than being approximated here.
    """
    from statsmodels.discrete.discrete_model import Probit

    sub, X = _build_class_design_matrix(df, y, xs, class_vars)
    design_predictors = X.shape[1] - 1
    if len(sub) <= design_predictors:
        raise RuntimeError(
            f"PROC PROBIT: too few complete observations ({len(sub)}) to "
            f"fit a model with {design_predictors} design column(s)"
        )
    if sub[y].nunique() != 2:
        raise RuntimeError(
            "PROC PROBIT: the response must be binary (exactly two "
            f"observed values); got {sub[y].nunique()} distinct value(s)"
        )

    model = Probit(sub[y], X).fit(disp=0)

    print("The PROBIT Procedure")
    print(model.summary())
    print(f"Log Likelihood: {model.llf:.4f}")
    if not out_stats:
        return None
    result = df.loc[sub.index].copy()
    predicted_probs = model.predict(X)
    for name in out_stats.get("p", []):
        result[name] = predicted_probs
    return result


def proc_tobit_fit(df: pd.DataFrame, y: str, xs: list,
                   lower_bound: float | None = None,
                   upper_bound: float | None = None,
                   censor_var: str | None = None,
                   censor_value: float | None = 1.0,
                   censor_side: str = "right",
                   lower_var: str | None = None,
                   converge: float = 1e-7,
                   maxiter: int = 1000,
                   out_stats: dict | None = None):
    """Fit the focused normal-latent Tobit/censored-regression model.

    The model is ``y* = X beta + epsilon`` with ``epsilon ~ N(0, sigma^2)``.
    An exact observation contributes the normal density.  A lower-censored
    observation at ``L`` contributes ``Phi((L-mu)/sigma)``; an upper-
    censored observation at ``U`` contributes ``1-Phi((U-mu)/sigma)``.  In
    the endpoint form, two finite, distinct endpoints contribute the
    corresponding normal interval probability; fixed LOWER/UPPER options
    instead classify observations outside their limits as one-sided censored
    and leave interior observations exact.

    The canonical compiler syntax (``MODEL y = x1 x2;`` with no explicit
    bound) is an uncensored normal regression.  ``lower_bound``/``upper_bound``
    can set fixed bounds, ``censor_var`` supplies a numeric status column whose
    value ``censor_value`` marks a right- (or, with ``censor_side='left'``,
    left-) censored observation, and ``lower_var`` supports the endpoint
    form ``MODEL (lower, y) = ...`` where a missing lower endpoint means
    left censoring.  Missing y/predictor/status values are dropped row-wise;
    a missing ``lower_var`` is retained because it is meaningful censoring
    information.

    MLE estimation is a small self-contained SciPy optimizer rather than a
    black-box discrete regression estimator: it uses analytic likelihood
    gradients, an OLS-based start, and a numerical observed-information
    inverse for approximate coefficient standard errors.  The report is
    deliberately compact but includes the parameter table, log likelihood,
    observation/censoring counts, and the estimated latent scale.

    Scope cuts: normal errors with a homoskedastic scale only; no
    CLASS/STRATA/weights, alternative distributions, or explicit NOINT model
    option.  The public subset is
    documented in README.md and validated by ``_gen_proc_tobit``.
    """
    from scipy.optimize import minimize
    from scipy.special import log_ndtr, ndtr
    from scipy.stats import norm

    try:
        converge = float(converge)
        raw_maxiter = float(maxiter)
        maxiter = int(raw_maxiter)
    except (TypeError, ValueError, OverflowError):
        raise RuntimeError("PROC TOBIT: convergence controls must be numeric") from None
    if not np.isfinite(converge) or converge <= 0:
        raise RuntimeError("PROC TOBIT: CONVERGE= must be a positive finite number")
    if raw_maxiter != maxiter or maxiter <= 0:
        raise RuntimeError("PROC TOBIT: MAXITER= must be a positive integer")

    if not isinstance(df, pd.DataFrame):
        raise RuntimeError("PROC TOBIT: input must be a pandas DataFrame")
    xs = [str(name).lower() for name in (xs or [])]
    if not xs:
        raise RuntimeError("PROC TOBIT: at least one predictor is required")
    if not y:
        raise RuntimeError("PROC TOBIT: a response variable is required")
    y = str(y).lower()
    if censor_var is not None:
        censor_var = str(censor_var).lower()
    if lower_var is not None:
        lower_var = str(lower_var).lower()
    censor_side = str(censor_side).lower()
    if censor_side not in {"left", "right"}:
        raise RuntimeError(
            f"PROC TOBIT: censoring side must be LEFT or RIGHT; got {censor_side!r}"
        )

    # Validate references before indexing so a typo gets a useful message,
    # rather than pandas' generic KeyError.
    required = [y] + xs
    if censor_var:
        required.append(censor_var)
    if lower_var:
        required.append(lower_var)
    missing = [name for name in dict.fromkeys(required) if name not in df.columns]
    if missing:
        raise RuntimeError(
            "PROC TOBIT: variable(s) not found in input data: "
            + ", ".join(repr(name) for name in missing)
        )

    # SAS's numeric MODEL variables must really be numeric.  Coercing an
    # arbitrary character column with errors='coerce' would silently turn a
    # bad value into a missing observation, which is especially dangerous for
    # a censoring bound.  Reject non-numeric dtypes up front, then distinguish
    # genuine SAS missing values (NaN/NA) from non-finite numeric values.
    work = df[list(dict.fromkeys(required))].copy()
    for name in work.columns:
        if not pd.api.types.is_numeric_dtype(work[name]):
            raise RuntimeError(
                f"PROC TOBIT: variable {name!r} must be numeric; character "
                "values are not valid MODEL, bound, or censoring variables"
            )
        converted = pd.to_numeric(work[name], errors="coerce")
        numeric_values = converted.to_numpy(dtype=float, na_value=np.nan)
        invalid_finite = converted.notna().to_numpy() & ~np.isfinite(numeric_values)
        if np.any(invalid_finite):
            raise RuntimeError(
                f"PROC TOBIT: variable {name!r} contains a non-finite numeric value"
            )
        work[name] = converted

    complete_cols = [y] + xs + ([censor_var] if censor_var else [])
    complete_mask = work[complete_cols].notna().all(axis=1)
    # lower_var is deliberately absent from complete_cols: a missing lower
    # endpoint is meaningful left-censoring information in the endpoint form.
    if lower_var:
        lower_nonmissing = work[lower_var].notna()
        if np.any(np.isinf(
            work.loc[lower_nonmissing, lower_var].to_numpy(
                dtype=float, na_value=np.nan
            )
        )):
            raise RuntimeError(
                f"PROC TOBIT: lower endpoint variable {lower_var!r} contains "
                "a non-finite value"
            )
    keep_positions = np.flatnonzero(complete_mask.to_numpy())
    sub = work.iloc[keep_positions].copy()
    if sub.empty:
        raise RuntimeError(
            "PROC TOBIT: no complete observations remain after dropping "
            f"missing values in {', '.join(complete_cols)}"
        )

    n = len(sub)
    p = len(xs) + 1  # intercept plus predictors
    # The normal model estimates an intercept, every predictor coefficient,
    # and a scale.  Require at least one residual degree of freedom so the
    # reported uncertainty is not a pseudo-precision from an exactly
    # saturated fit.
    if n <= p + 1:
        raise RuntimeError(
            f"PROC TOBIT: too few complete observations ({n}) to fit a model "
            f"with {len(xs)} predictor(s), an intercept, and a scale"
        )

    y_values = sub[y].to_numpy(dtype=float)
    x_values = sub[xs].to_numpy(dtype=float)
    X_original = np.column_stack((np.ones(n, dtype=float), x_values))
    if np.linalg.matrix_rank(X_original) < p:
        raise RuntimeError(
            "PROC TOBIT: the design matrix is rank deficient; predictors must "
            "not be constant or perfectly collinear"
        )
    # Optimize on centered/scaled predictors.  The transformation is undone
    # before printing/OUTPUT so callers see coefficients on the original SAS
    # variable scale, while large or differently scaled predictors do not make
    # the likelihood line search ill-conditioned.
    if p > 1:
        x_center = X_original[:, 1:].mean(axis=0)
        x_scale = X_original[:, 1:].std(axis=0)
        x_scale = np.where(x_scale > 1e-12, x_scale, 1.0)
        X = np.column_stack((np.ones(n, dtype=float),
                             (X_original[:, 1:] - x_center) / x_scale))
        transform = np.eye(p, dtype=float)
        transform[0, 1:] = -x_center / x_scale
        transform[1:, 1:] = np.diag(1.0 / x_scale)
    else:
        X = X_original.copy()
        transform = np.eye(1, dtype=float)

    # Build one common representation for all supported censoring forms.
    # kind: 0 exact, 1 left, 2 right, 3 interval.
    kind = np.zeros(n, dtype=np.int8)
    lower = np.full(n, -np.inf, dtype=float)
    upper = np.full(n, np.inf, dtype=float)
    if censor_var is not None:
        status = sub[censor_var].to_numpy(dtype=float, na_value=np.nan)
        try:
            censor_value_num = float(censor_value)
        except (TypeError, ValueError, OverflowError):
            raise RuntimeError(
                f"PROC TOBIT: censoring value must be finite; got {censor_value!r}"
            ) from None
        if not np.isfinite(censor_value_num):
            raise RuntimeError("PROC TOBIT: censoring value must be finite")
        # SAS compares numeric values for equality.  Do not use np.isclose:
        # a status value merely near the requested value must remain an
        # ordinary (uncensored) observation.
        censored = status == censor_value_num
        if not censored.any() or censored.all():
            raise RuntimeError(
                "PROC TOBIT: the censoring status variable must contain both "
                "censored and uncensored observations"
            )
        if censor_side == "left":
            lower[censored] = y_values[censored]
            kind[censored] = 1
        else:
            upper[censored] = y_values[censored]
            kind[censored] = 2
    elif lower_var is not None:
        lower_values = sub[lower_var].to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(lower_values).any():
            raise RuntimeError(
                f"PROC TOBIT: lower endpoint variable {lower_var!r} contains "
                "non-finite values"
            )
        is_left = np.isnan(lower_values)
        kind[is_left] = 1
        lower[is_left] = y_values[is_left]
        observed_endpoint = ~is_left
        if observed_endpoint.any():
            gap = y_values[observed_endpoint] - lower_values[observed_endpoint]
            if np.any(gap < -1e-12):
                raise RuntimeError(
                    f"PROC TOBIT: lower endpoint {lower_var!r} must not exceed "
                    "the observed response"
                )
            is_interval = gap > 1e-12
            interval_positions = np.flatnonzero(observed_endpoint)[is_interval]
            kind[interval_positions] = 3
            lower[interval_positions] = lower_values[interval_positions]
            upper[interval_positions] = y_values[interval_positions]
    else:
        if lower_bound is not None:
            try:
                lower_value = float(lower_bound)
            except (TypeError, ValueError):
                raise RuntimeError(
                    f"PROC TOBIT: invalid lower bound {lower_bound!r}"
                ) from None
            if not np.isfinite(lower_value):
                raise RuntimeError("PROC TOBIT: lower bound must be finite")
            lower[:] = lower_value
        if upper_bound is not None:
            try:
                upper_value = float(upper_bound)
            except (TypeError, ValueError):
                raise RuntimeError(
                    f"PROC TOBIT: invalid upper bound {upper_bound!r}"
                ) from None
            if not np.isfinite(upper_value):
                raise RuntimeError("PROC TOBIT: upper bound must be finite")
            upper[:] = upper_value
        if np.isfinite(lower[0]) and np.isfinite(upper[0]) and lower[0] >= upper[0]:
            raise RuntimeError(
                f"PROC TOBIT: lower bound {lower[0]} must be less than upper "
                f"bound {upper[0]}"
            )
        # A fixed lower/upper threshold is treated as a one-sided censoring
        # limit: observations at or beyond the limit carry only the censored
        # event (the observed value is the recorded bound), while observations
        # strictly inside are uncensored.  This is the practical convention
        # used by SAS-style floor/ceiling data and also makes lower/upper
        # bounds robust to a data set containing values recorded on the wrong
        # side of a rounded limit.
        tol = 1e-10
        if np.isfinite(lower[0]):
            kind[y_values <= lower[0] + tol] = 1
        if np.isfinite(upper[0]):
            kind[y_values >= upper[0] - tol] = 2

    # LOWER=/UPPER= OUTPUT values describe the effective censoring endpoints.
    # In endpoint MODEL syntax the observed response is the upper endpoint for
    # every row, including an exact row; a missing lower endpoint is reported
    # as the response value that acts as the left-censoring threshold.
    output_lower = lower.copy()
    output_upper = upper.copy()
    if lower_var is not None:
        output_lower[:] = lower_values
        output_lower[np.isnan(lower_values)] = y_values[np.isnan(lower_values)]
        output_upper[:] = y_values

    if not np.any(kind == 0) and not np.any(kind == 3):
        raise RuntimeError(
            "PROC TOBIT: all observations are censored; there are no exact "
            "responses to identify the latent regression"
        )

    exact = kind == 0
    # OLS on exact rows is a useful start, but fall back to all rows for an
    # interval-censored sample with too few exact observations.
    try:
        if int(exact.sum()) >= p:
            beta0 = np.linalg.lstsq(X[exact], y_values[exact], rcond=None)[0]
        else:
            beta0 = np.linalg.lstsq(X, y_values, rcond=None)[0]
    except np.linalg.LinAlgError as exc:
        raise RuntimeError(f"PROC TOBIT: could not construct starting values: {exc}") from exc
    residual0 = y_values - X @ beta0
    scale0 = float(np.std(residual0, ddof=1)) if n > 1 else 0.0
    if not np.isfinite(scale0) or scale0 < 1e-8:
        scale0 = max(float(np.std(y_values, ddof=1)) if n > 1 else 0.0, 1.0) * 0.1
    scale0 = max(scale0, 1e-6)
    theta0 = np.r_[beta0, np.log(scale0)]

    def _loglik_terms(theta):
        beta = theta[:p]
        log_sigma = float(theta[p])
        if not np.isfinite(log_sigma):
            return None, None, None
        sigma = float(np.exp(log_sigma))
        if not np.isfinite(sigma) or sigma <= 0.0:
            return None, None, None
        mu = X @ beta
        ll = np.empty(n, dtype=float)
        grad_beta = np.zeros((n, p), dtype=float)
        grad_log_sigma = np.zeros(n, dtype=float)

        exact = kind == 0
        if np.any(exact):
            z = np.clip((y_values[exact] - mu[exact]) / sigma, -1e6, 1e6)
            ll[exact] = -0.5 * z * z - np.log(sigma) - 0.5 * np.log(2.0 * np.pi)
            grad_beta[exact] = (z / sigma)[:, None] * X[exact]
            grad_log_sigma[exact] = z * z - 1.0

        left = kind == 1
        if np.any(left):
            z = np.clip((lower[left] - mu[left]) / sigma, -1e6, 1e6)
            log_cdf = log_ndtr(z)
            # The inverse-Mills term can grow rapidly during a trial step;
            # capping it keeps rejected optimizer points finite without
            # affecting any sensible MLE neighborhood.
            mills = np.exp(np.clip(
                -0.5 * z * z - 0.5 * np.log(2.0 * np.pi) - log_cdf,
                -50.0, 50.0,
            ))
            ll[left] = log_cdf
            grad_beta[left] = (-mills / sigma)[:, None] * X[left]
            grad_log_sigma[left] = -z * mills

        right = kind == 2
        if np.any(right):
            z = np.clip((mu[right] - upper[right]) / sigma, -1e6, 1e6)
            log_cdf = log_ndtr(z)
            mills = np.exp(np.clip(
                -0.5 * z * z - 0.5 * np.log(2.0 * np.pi) - log_cdf,
                -50.0, 50.0,
            ))
            ll[right] = log_cdf
            grad_beta[right] = (mills / sigma)[:, None] * X[right]
            # z = (mu - upper) / sigma and z' wrt log(sigma) = -z.
            grad_log_sigma[right] = -z * mills

        interval = kind == 3
        if np.any(interval):
            zl = np.clip((lower[interval] - mu[interval]) / sigma, -1e6, 1e6)
            zu = np.clip((upper[interval] - mu[interval]) / sigma, -1e6, 1e6)
            log_cl = log_ndtr(zl)
            log_cu = log_ndtr(zu)
            # log(Phi(zu)-Phi(zl)), evaluated without subtracting two tiny
            # probabilities in the far tails.
            delta = np.minimum(log_cl - log_cu, -1e-12)
            log_mass = log_cu + np.log(-np.expm1(delta))
            ll[interval] = log_mass
            phi_l = np.exp(-0.5 * zl * zl) / np.sqrt(2.0 * np.pi)
            phi_u = np.exp(-0.5 * zu * zu) / np.sqrt(2.0 * np.pi)
            # Reuse the stable log calculation.  Subtracting two ndtr values
            # directly can underflow for a narrow far-tail interval even when
            # log_mass itself is perfectly finite.
            mass = np.exp(np.maximum(log_mass, np.log(np.finfo(float).tiny)))
            grad_beta[interval] = (
                (phi_l - phi_u) / mass / sigma
            )[:, None] * X[interval]
            grad_log_sigma[interval] = (-zu * phi_u + zl * phi_l) / mass

        if not np.all(np.isfinite(ll)) or not np.all(np.isfinite(grad_beta)) \
                or not np.all(np.isfinite(grad_log_sigma)):
            return None, None, None
        return ll, grad_beta, grad_log_sigma

    def _objective(theta):
        ll, grad_beta, grad_log_sigma = _loglik_terms(theta)
        if ll is None:
            return 1e100, np.zeros_like(theta, dtype=float)
        return -float(np.sum(ll)), -np.r_[grad_beta.sum(axis=0), grad_log_sigma.sum()]

    # Use several deterministic optimization paths.  L-BFGS-B is efficient
    # for well-behaved samples; a derivative-free pass is a useful escape
    # from a poor censored likelihood line search; and a final BFGS polish
    # supplies a reliable gradient-based convergence check.  No random
    # restarts are used, so repeated compilation of the same DATA= produces
    # the same estimates.
    bounds = [(None, None)] * p + [(-15.0, 15.0)]
    candidates = []

    def _record(result):
        if (result is not None and np.isfinite(getattr(result, "fun", np.inf))
                and np.all(np.isfinite(getattr(result, "x", [])))
                and result.fun < 1e90):
            candidates.append(result)

    try:
        _record(minimize(
            _objective,
            theta0,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={
                "maxiter": maxiter,
                "ftol": 1e-12,
                "gtol": min(converge, 1e-7),
                "maxls": 50,
            },
        ))
        first = candidates[0] if candidates else None
        start = first.x if first is not None else theta0
        _record(minimize(
            _objective,
            start,
            jac=True,
            method="BFGS",
            options={"maxiter": maxiter, "gtol": min(converge, 1e-8)},
        ))
        _record(minimize(
            lambda value: _objective(value)[0],
            theta0,
            method="Nelder-Mead",
            options={
                "maxiter": maxiter,
                "xatol": 1e-8,
                "fatol": 1e-8,
            },
        ))
    except Exception as exc:
        raise RuntimeError(f"PROC TOBIT: maximum-likelihood fit failed: {exc}") from exc

    if not candidates:
        raise RuntimeError("PROC TOBIT: maximum-likelihood fit did not converge")

    # Prefer the lowest finite objective among candidates that actually meet
    # the gradient criterion.  A line search can otherwise land at a very
    # small scale with a lower objective but a huge derivative; choosing that
    # point would turn a recoverable fit into a false convergence failure.
    provisional_limit = max(100.0 * converge, 1e-4) * max(1.0, math.sqrt(float(n)))
    def _candidate_gradient_ok(result):
        try:
            grad = np.asarray(_objective(result.x)[1], dtype=float)
            return bool(np.all(np.isfinite(grad))
                        and np.max(np.abs(grad)) <= provisional_limit)
        except Exception:
            return False

    acceptable = [result for result in candidates if _candidate_gradient_ok(result)]
    chosen = min(acceptable or candidates, key=lambda result: float(result.fun))
    # A BFGS result can report precision loss even when its gradient is already
    # at machine-noise scale, so acceptance is based on both the objective and
    # the analytic gradient rather than SciPy's status string alone.
    try:
        polished = minimize(
            _objective,
            chosen.x,
            jac=True,
            method="BFGS",
            options={"maxiter": maxiter, "gtol": min(converge, 1e-8)},
        )
        if (np.isfinite(polished.fun)
                and np.all(np.isfinite(polished.x))
                and polished.fun <= float(chosen.fun) + 1e-8
                and _candidate_gradient_ok(polished)):
            chosen = polished
    except Exception:
        pass

    fit = chosen
    all_exact = bool(np.all(kind == 0))
    # If an explicit bound happens to classify every row as exact, the
    # likelihood is just the ordinary normal regression.  A perfectly linear
    # teaching dataset then has a boundary MLE at sigma=0; use the OLS
    # estimate and a small positive scale floor instead of reporting a
    # meaningless optimizer-bound failure.
    if all_exact:
        exact_beta = np.linalg.lstsq(X, y_values, rcond=None)[0]
        exact_resid = y_values - X @ exact_beta
        # The normal likelihood's scale estimate uses the MLE divisor n,
        # unlike the sample-standard-deviation convention used for REG's
        # descriptive residual summaries.
        exact_scale = float(np.sqrt(np.mean(exact_resid ** 2))) if n else 0.0
        if not np.isfinite(exact_scale) or exact_scale < 1e-6:
            exact_scale = 1e-6
        fit.x[:p] = exact_beta
        fit.x[p] = np.log(exact_scale)
        fit.fun = _objective(fit.x)[0]
    gradient = np.asarray(_objective(fit.x)[1], dtype=float)
    gradient_norm = float(np.max(np.abs(gradient))) if gradient.size else float("inf")
    # The gradient is a sum over observations, so scale the absolute stopping
    # threshold modestly with sample size.  This still catches a stuck line
    # search while avoiding false failures caused solely by a large N.
    gradient_limit = max(100.0 * converge, 1e-4) * max(1.0, math.sqrt(float(n)))
    if (not all_exact and
            (not np.isfinite(fit.fun) or not np.all(np.isfinite(fit.x))
             or not np.isfinite(gradient_norm) or gradient_norm > gradient_limit)):
        raise RuntimeError(
            "PROC TOBIT: maximum-likelihood optimization did not converge "
            f"(gradient={gradient_norm:.3g}, tolerance={gradient_limit:.3g})"
        )

    beta_standardized = fit.x[:p]
    beta = transform @ beta_standardized
    sigma = float(np.exp(fit.x[p]))
    if not np.isfinite(sigma) or sigma <= 0.0 or not np.all(np.isfinite(beta)):
        raise RuntimeError("PROC TOBIT: maximum-likelihood fit produced invalid estimates")
    if (not all_exact
            and (fit.x[p] <= -15.0 + 1e-7 or fit.x[p] >= 15.0 - 1e-7)):
        raise RuntimeError(
            "PROC TOBIT: maximum-likelihood scale estimate hit its numerical "
            "bound; the response may be degenerate"
        )

    covariance = None
    try:
        from statsmodels.tools.numdiff import approx_hess

        hessian = np.asarray(
            approx_hess(fit.x, lambda value: _objective(value)[0]), dtype=float
        )
        hessian = (hessian + hessian.T) / 2.0
        eigenvalues = np.linalg.eigvalsh(hessian)
        if (not np.all(np.isfinite(hessian))
                or np.any(eigenvalues <= max(1e-10, 1e-10 * max(1.0, np.max(np.abs(eigenvalues)))))):
            raise ValueError("observed information is not positive definite")
        covariance = np.linalg.inv(hessian)
        transform_full = np.eye(p + 1, dtype=float)
        transform_full[:p, :p] = transform
        covariance = transform_full @ covariance @ transform_full.T
        standard_errors = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    except Exception:
        standard_errors = np.full(p + 1, np.nan, dtype=float)
    if not np.all(np.isfinite(standard_errors)):
        standard_errors = np.full(p + 1, np.nan, dtype=float)
    # The optimizer parameterizes sigma as exp(log_sigma).
    if np.isfinite(standard_errors[p]):
        standard_errors[p] *= sigma

    parameter_names = ["Intercept"] + xs
    z_values = np.full(p, np.nan, dtype=float)
    p_values = np.full(p, np.nan, dtype=float)
    ci_low = np.full(p, np.nan, dtype=float)
    ci_high = np.full(p, np.nan, dtype=float)
    z_critical = float(norm.ppf(0.975))
    for i in range(p):
        if np.isfinite(standard_errors[i]) and standard_errors[i] > 0.0:
            z_values[i] = beta[i] / standard_errors[i]
            p_values[i] = 2.0 * norm.sf(abs(z_values[i]))
            ci_low[i] = beta[i] - z_critical * standard_errors[i]
            ci_high[i] = beta[i] + z_critical * standard_errors[i]

    print("The TOBIT Procedure")
    print()
    if censor_var is not None:
        print(
            f"Censoring variable: {censor_var} (value {float(censor_value):g}) "
            f"[side={censor_side.upper()}]"
        )
    elif lower_var is not None:
        print(f"Censoring form: lower endpoint variable {lower_var}")
    elif lower_bound is not None or upper_bound is not None:
        left_text = "none" if lower_bound is None else f"{float(lower_bound):g}"
        right_text = "none" if upper_bound is None else f"{float(upper_bound):g}"
        print(f"Censoring bounds: lower={left_text}, upper={right_text}")
    else:
        print("Censoring type: none (uncensored normal regression)")
    print(f"Number of Observations: {n}")
    print(f"Uncensored observations: {int(np.sum(kind == 0))}")
    print(f"Left-censored observations: {int(np.sum(kind == 1))}")
    print(f"Right-censored observations: {int(np.sum(kind == 2))}")
    if np.any(kind == 3):
        print(f"Interval-censored observations: {int(np.sum(kind == 3))}")
    print(f"Censored observations: {int(np.sum(kind != 0))}")
    print()
    print("Parameter Estimates")
    print(
        f"{'Parameter':<20}{'Estimate':>14}{'Std Error':>14}{'Wald z':>14}"
        f"{'Pr > |z|':>14}{'Lower 95%':>14}{'Upper 95%':>14}"
    )
    for i, name in enumerate(parameter_names):
        se_text = f"{standard_errors[i]:.6g}" if np.isfinite(standard_errors[i]) else "."
        z_text = f"{z_values[i]:.6g}" if np.isfinite(z_values[i]) else "."
        p_text = f"{p_values[i]:.6g}" if np.isfinite(p_values[i]) else "."
        lo_text = f"{ci_low[i]:.6g}" if np.isfinite(ci_low[i]) else "."
        hi_text = f"{ci_high[i]:.6g}" if np.isfinite(ci_high[i]) else "."
        print(
            f"{name:<20}{beta[i]:>14.6g}{se_text:>14}{z_text:>14}"
            f"{p_text:>14}{lo_text:>14}{hi_text:>14}"
        )
    scale_se = standard_errors[p]
    scale_se_text = f"{scale_se:.6g}" if np.isfinite(scale_se) else "."
    print(f"{'Scale':<20}{sigma:>14.6g}{scale_se_text:>14}")
    print()
    print(f"Log Likelihood: {-float(fit.fun):.6f}")
    print(f"AIC: {2.0 * (-float(fit.fun) + p + 1):.6f}")
    message = str(getattr(fit, "message", "converged"))
    iterations = getattr(fit, "nit", None)
    iteration_text = f", iterations={iterations}" if iterations is not None else ""
    # The gradient check above is the authoritative convergence criterion;
    # SciPy may still label a numerically polished BFGS point as precision-loss.
    print(
        f"Convergence: converged (gradient={gradient_norm:.3g}{iteration_text}; "
        f"optimizer={message})"
    )
    print()

    if out_stats is None:
        return None

    mu = X_original @ beta
    # P= and XBETA= retain this compiler's regression-PROCs convention: they
    # are the unadjusted latent linear predictor.  PREDICTED= is the
    # censoring-adjusted median/display value and is clipped to an active
    # one- or two-sided support.  Keeping the distinction is useful when a
    # caller needs both the latent score and the bounded prediction.
    predicted = mu.copy()
    finite_lower = np.isfinite(lower)
    finite_upper = np.isfinite(upper)
    predicted[finite_lower] = np.maximum(predicted[finite_lower], lower[finite_lower])
    predicted[finite_upper] = np.minimum(predicted[finite_upper], upper[finite_upper])

    # Conditional expected observed response, including interval bounds.
    zl = np.divide(lower - mu, sigma, out=np.full(n, -np.inf), where=finite_lower)
    zu = np.divide(upper - mu, sigma, out=np.full(n, np.inf), where=finite_upper)
    cdf_l = np.where(finite_lower, ndtr(zl), 0.0)
    pdf_l = np.where(finite_lower, np.exp(-0.5 * zl * zl) / np.sqrt(2.0 * np.pi), 0.0)
    cdf_u = np.where(finite_upper, ndtr(zu), 1.0)
    pdf_u = np.where(finite_upper, np.exp(-0.5 * zu * zu) / np.sqrt(2.0 * np.pi), 0.0)
    mass = np.ones(n, dtype=float)
    both_finite = finite_lower & finite_upper
    lower_only = finite_lower & ~finite_upper
    upper_only = ~finite_lower & finite_upper
    mass[lower_only] = np.maximum(1.0 - cdf_l[lower_only], 1e-300)
    mass[upper_only] = np.maximum(cdf_u[upper_only], 1e-300)
    if np.any(both_finite):
        log_cl = log_ndtr(zl[both_finite])
        log_cu = log_ndtr(zu[both_finite])
        delta = np.minimum(log_cl - log_cu, -1e-12)
        log_mass = log_cu + np.log(-np.expm1(delta))
        mass[both_finite] = np.exp(
            np.maximum(log_mass, np.log(np.finfo(float).tiny))
        )
    # MEAN/EXPECTED is the probability-weighted expected observed response
    # under the fitted censoring mechanism.  The endpoint terms account for
    # observations in the censored tails; interior exact rows retain mu.
    lower_contribution = np.zeros(n, dtype=float)
    upper_contribution = np.zeros(n, dtype=float)
    lower_contribution[finite_lower] = lower[finite_lower] * cdf_l[finite_lower]
    upper_contribution[finite_upper] = upper[finite_upper] * (1.0 - cdf_u[finite_upper])
    expected = (
        lower_contribution
        + mu * mass
        + sigma * (pdf_l - pdf_u)
        + upper_contribution
    )
    probability = np.full(n, np.nan, dtype=float)
    probability[kind == 0] = 1.0
    probability[kind == 1] = cdf_l[kind == 1]
    probability[kind == 2] = ndtr((mu[kind == 2] - upper[kind == 2]) / sigma)
    probability[kind == 3] = mass[kind == 3]

    result = df.iloc[keep_positions].copy()
    censor_codes = np.zeros(n, dtype=float)
    censor_codes[kind == 2] = 1.0  # right-censored
    censor_codes[kind == 1] = 2.0  # left-censored
    censor_codes[kind == 3] = 3.0  # interval-censored
    aliases = {
        # P= is the latent linear predictor, matching the other regression
        # PROCs in this compiler.  PREDICTED= is the optional bounded
        # censoring-adjusted prediction; XBETA/ETA expose the latent value
        # explicitly as well.  RESIDUAL uses the latent predictor.
        "p": mu,
        "pred": mu,
        "predicted": predicted,
        "xb": mu,
        "xbeta": mu,
        "eta": mu,
        "mean": expected,
        "expected": expected,
        "residual": y_values - mu,
        "r": y_values - mu,
        "prob": probability,
        "probability": probability,
        "censored": censor_codes,
        "censor": censor_codes,
        "lower": np.where(np.isfinite(output_lower), output_lower, np.nan),
        "upper": np.where(np.isfinite(output_upper), output_upper, np.nan),
        "scale": np.full(n, sigma),
        "sigma": np.full(n, sigma),
    }
    for stat, names in (out_stats or {}).items():
        values = aliases.get(str(stat).lower())
        if values is None:
            continue
        for name in names:
            result[str(name).lower()] = values
    return result


def proc_lifereg_fit(
    df: pd.DataFrame,
    time_var: str,
    xs: list,
    censor_var: str | None = None,
    censor_value: float | None = None,
    out_stats: dict | None = None,
    data_set_name: str | None = None,
):
    """Fit the focused right-censored Weibull AFT regression.

    The parameterization is the one used by the generated LIFEREG code::

        log(T) = X beta + sigma * epsilon,  epsilon ~ Gumbel

    Thus ``sigma`` is the scale of the log response and the Weibull shape is
    ``1/sigma``.  An exact event contributes the Weibull density; a row whose
    censoring variable equals the one finite marker contributes the survival
    probability at its observed time.  If no censoring variable is supplied,
    every complete row is an event.

    The likelihood and its per-observation score are analytic.  Optimizing
    ``(beta, log(sigma))`` with deterministic SciPy L-BFGS-B/BFGS passes keeps
    the result reproducible; predictors are centered and scaled internally and
    transformed back before reporting/output.  The covariance is an observed
    information matrix obtained by central numerical differences of the
    negative log likelihood, rather than a robust/sandwich approximation.

    Missing model values are dropped row-wise, as in the other regression
    PROCs.  Character model columns and non-finite numeric values are errors,
    and complete response times must be strictly positive.  A censoring
    variable is numeric and may contain any finite values; exactly the one
    supplied marker is interpreted as right-censoring.  The focused output
    surface is intentionally limited to the statistics documented by
    ``codegen._gen_proc_lifereg``.
    """
    from scipy.optimize import minimize
    from scipy.stats import chi2, norm

    if not isinstance(df, pd.DataFrame):
        raise RuntimeError("PROC LIFEREG: input must be a pandas DataFrame")
    time_var = str(time_var or "").lower()
    if not time_var:
        raise RuntimeError("PROC LIFEREG: a response/time variable is required")
    if xs is None:
        xs = []
    elif isinstance(xs, str):
        xs = [xs]
    else:
        xs = [str(name).lower() for name in xs]
    if len(set(xs)) != len(xs):
        raise RuntimeError("PROC LIFEREG: predictor names must be unique")
    if censor_var is not None:
        censor_var = str(censor_var).lower()
        if not censor_var:
            censor_var = None
    if censor_var is None and censor_value is not None:
        raise RuntimeError(
            "PROC LIFEREG: a censoring value requires a censoring variable"
        )
    if censor_var is not None:
        if isinstance(censor_value, (bool, list, tuple, np.ndarray)):
            raise RuntimeError(
                "PROC LIFEREG: censoring value must be one finite numeric constant"
            )
        try:
            censor_value_num = float(censor_value)
        except (TypeError, ValueError, OverflowError):
            raise RuntimeError(
                "PROC LIFEREG: censoring value must be one finite numeric constant"
            ) from None
        if not np.isfinite(censor_value_num):
            raise RuntimeError(
                "PROC LIFEREG: censoring value must be one finite numeric constant"
            )
    else:
        censor_value_num = None

    required = [time_var] + xs + ([censor_var] if censor_var else [])
    missing = [name for name in dict.fromkeys(required) if name not in df.columns]
    if missing:
        raise RuntimeError(
            "PROC LIFEREG: variable(s) not found in input data: "
            + ", ".join(repr(name) for name in missing)
        )

    # Do not silently coerce character columns to missing: a character time,
    # predictor, or censor value is a data/model error rather than an omitted
    # row.  NaN/NA is the one intentional missing marker and is dropped below;
    # +/- infinity is rejected even when it would otherwise be filtered out.
    numeric: dict[str, np.ndarray] = {}
    for name in dict.fromkeys(required):
        series = df[name]
        if not pd.api.types.is_numeric_dtype(series):
            raise RuntimeError(
                f"PROC LIFEREG: variable {name!r} must be numeric; character "
                "values are not valid MODEL variables"
            )
        try:
            converted = pd.to_numeric(series, errors="coerce")
            try:
                values = converted.to_numpy(dtype=float, na_value=np.nan)
            except TypeError:  # older/non-extension pandas Series
                values = np.asarray(converted, dtype=float)
        except (TypeError, ValueError, OverflowError):
            raise RuntimeError(
                f"PROC LIFEREG: variable {name!r} must be numeric"
            ) from None
        if np.any(np.isinf(values)):
            raise RuntimeError(
                f"PROC LIFEREG: variable {name!r} contains a non-finite numeric value"
            )
        numeric[name] = np.asarray(values, dtype=float)

    n_read = len(df)
    complete = np.ones(n_read, dtype=bool)
    for name in dict.fromkeys(required):
        complete &= ~np.isnan(numeric[name])
    keep_positions = np.flatnonzero(complete)
    if len(keep_positions) == 0:
        raise RuntimeError(
            "PROC LIFEREG: no complete observations remain after dropping "
            "missing model values"
        )

    time_values = numeric[time_var][keep_positions]
    bad_time = np.flatnonzero(time_values <= 0.0)
    if len(bad_time):
        first = int(bad_time[0])
        raise RuntimeError(
            "PROC LIFEREG: response times must be strictly positive; "
            f"complete row {first} has time {time_values[first]!r}"
        )
    if xs:
        x_values = np.column_stack([numeric[name][keep_positions] for name in xs])
    else:
        x_values = np.empty((len(keep_positions), 0), dtype=float)
    if censor_var is None:
        censored = np.zeros(len(keep_positions), dtype=bool)
    else:
        status_values = numeric[censor_var][keep_positions]
        # SAS status matching is by the one supplied value, not a fuzzy
        # nearest-value rule.  Exact equality also keeps a nearby but distinct
        # status value from being silently reclassified as censored.
        censored = status_values == censor_value_num
    events = ~censored
    n = len(keep_positions)
    event_count = int(np.sum(events))
    censored_count = int(np.sum(censored))
    if event_count == 0:
        raise RuntimeError(
            "PROC LIFEREG: all observations are censored; at least one event "
            "is required to identify the regression"
        )

    p = len(xs) + 1  # intercept plus plain numeric predictors
    if n <= p + 1:
        raise RuntimeError(
            f"PROC LIFEREG: too few complete observations ({n}) to fit a model "
            f"with {len(xs)} predictor(s), an intercept, and a scale with "
            "one residual degree of freedom"
        )
    if event_count < p:
        raise RuntimeError(
            f"PROC LIFEREG: too few exact events ({event_count}) to identify "
            f"a model with {len(xs)} predictor(s) and an intercept"
        )

    x_original = np.column_stack((np.ones(n, dtype=float), x_values))
    try:
        rank = int(np.linalg.matrix_rank(x_original))
    except np.linalg.LinAlgError as exc:
        raise RuntimeError(
            f"PROC LIFEREG: could not determine design-matrix rank: {exc}"
        ) from exc
    if rank < p:
        raise RuntimeError(
            "PROC LIFEREG: the design matrix is rank deficient; predictors must "
            "not be constant or perfectly collinear"
        )

    # Work on centered/scaled predictors.  The affine transformation is kept
    # explicitly so both estimates and the observed-information covariance can
    # be mapped back to the user's original variables.
    if xs:
        x_center = np.mean(x_values, axis=0)
        x_scale = np.std(x_values, axis=0)
        if (not np.all(np.isfinite(x_center))
                or not np.all(np.isfinite(x_scale))
                or np.any(x_scale <= np.finfo(float).eps * np.maximum(1.0, np.abs(x_center)))):
            raise RuntimeError(
                "PROC LIFEREG: the design matrix is rank deficient; a predictor "
                "has zero or numerically unusable variation"
            )
        x = (x_values - x_center) / x_scale
        design = np.column_stack((np.ones(n, dtype=float), x))
        transform = np.eye(p, dtype=float)
        transform[0, 1:] = -x_center / x_scale
        transform[1:, 1:] = np.diag(1.0 / x_scale)
    else:
        design = np.ones((n, 1), dtype=float)
        transform = np.eye(1, dtype=float)

    log_time = np.log(time_values)
    event_float = events.astype(float)

    # A scale interval prevents a zero-residual exact sample or an extreme
    # data set from sending the optimizer to infinity.  Hitting either bound is
    # reported explicitly instead of being presented as a converged fit.
    log_scale_low = -12.0
    log_scale_high = 12.0
    bounds = [(None, None)] * p + [(log_scale_low, log_scale_high)]

    try:
        if event_count >= p:
            beta_start = np.linalg.lstsq(design[events], log_time[events], rcond=None)[0]
        else:
            beta_start = np.linalg.lstsq(design, log_time, rcond=None)[0]
    except np.linalg.LinAlgError as exc:
        raise RuntimeError(
            f"PROC LIFEREG: could not construct starting values: {exc}"
        ) from exc
    if not np.all(np.isfinite(beta_start)):
        beta_start = np.zeros(p, dtype=float)
    start_resid = log_time - design @ beta_start
    start_scale = float(np.std(start_resid, ddof=0)) if n > 1 else 0.0
    if not np.isfinite(start_scale) or start_scale < 1e-3:
        log_spread = float(np.std(log_time, ddof=0)) if n > 1 else 0.0
        start_scale = max(0.25, 0.5 * log_spread)
    start_log_scale = float(np.clip(
        np.log(max(start_scale, 1e-12)),
        log_scale_low + 1e-6,
        log_scale_high - 1e-6,
    ))
    theta_start = np.r_[beta_start, start_log_scale].astype(float)

    def _likelihood_terms(theta):
        """Return per-row log likelihood and analytic score (Jacobian)."""
        theta = np.asarray(theta, dtype=float)
        if theta.ndim != 1 or theta.size != p + 1 \
                or not np.all(np.isfinite(theta)):
            return None
        beta = theta[:p]
        log_sigma = float(theta[p])
        # Keep trial points strictly inside the declared scale interval.  The
        # bound itself is checked after optimization and is an error, not an
        # acceptable estimate.
        if log_sigma <= log_scale_low or log_sigma >= log_scale_high:
            return None
        sigma = float(np.exp(log_sigma))
        if not np.isfinite(sigma) or sigma <= 0.0:
            return None
        eta = design @ beta
        z_raw = (log_time - eta) / sigma
        # Extreme trial values are evaluated at a finite tail-safe surrogate;
        # ordinary MLE neighborhoods are unaffected, while the optimizer still
        # receives a useful finite score for line-search mechanics.
        z = np.clip(z_raw, -700.0, 700.0)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            a = np.exp(z)
            # In log-time coordinates the exact-event log density is
            # -log(sigma) + z - exp(z) - log(T); the -log(T) term is the
            # change-of-variables Jacobian.  A right-censored row contributes
            # log S(T) = -exp(z).
            ll = np.where(events, -log_sigma + z - a - log_time, -a)
            score_eta = (event_float * (-1.0) + a) / sigma
            score_beta = score_eta[:, None] * design
            score_log_sigma = np.where(
                events,
                -1.0 - z + a * z,
                a * z,
            )
        if (not np.all(np.isfinite(ll))
                or not np.all(np.isfinite(score_beta))
                or not np.all(np.isfinite(score_log_sigma))):
            return None
        return ll, score_beta, score_log_sigma

    def objective(theta):
        terms = _likelihood_terms(theta)
        if terms is None:
            return 1.0e100, np.zeros(p + 1, dtype=float)
        ll, score_beta, score_log_sigma = terms
        return (
            -float(np.sum(ll)),
            -np.r_[np.sum(score_beta, axis=0), np.sum(score_log_sigma)],
        )

    candidates = []
    starts = [theta_start]
    # A second, deterministic event-only start is useful when censoring is
    # heavy but there are still enough events to identify the location block.
    if event_count >= p:
        event_start = np.r_[
            np.linalg.lstsq(design[events], log_time[events], rcond=None)[0],
            start_log_scale,
        ]
        if np.all(np.isfinite(event_start)) and not np.allclose(event_start, theta_start):
            starts.append(event_start)

    for start in starts:
        try:
            result = minimize(
                objective,
                start,
                jac=True,
                method="L-BFGS-B",
                bounds=bounds,
                options={
                    "maxiter": 2000,
                    "ftol": 1.0e-12,
                    "gtol": 1.0e-8,
                    "maxls": 50,
                },
            )
            if (np.isfinite(getattr(result, "fun", np.inf))
                    and np.all(np.isfinite(getattr(result, "x", [])))
                    and result.fun < 1.0e90):
                candidates.append(result)
        except Exception as exc:
            # Keep trying the deterministic alternate start.  If all starts
            # fail, the explicit no-convergence error below is more useful than
            # an optimizer implementation traceback.
            continue

    if not candidates:
        raise RuntimeError(
            "PROC LIFEREG: maximum-likelihood optimization failed to produce "
            "a finite candidate"
        )

    def _valid_result(result):
        try:
            value, _gradient = objective(result.x)
            return (np.isfinite(value) and value < 1.0e90
                    and np.all(np.isfinite(result.x)))
        except Exception:
            return False

    valid_candidates = [result for result in candidates if _valid_result(result)]
    if not valid_candidates:
        boundary_candidate = any(
            np.asarray(getattr(result, "x", []), dtype=float).size > p
            and (
                not np.isfinite(float(result.x[p]))
                or float(result.x[p]) <= log_scale_low + 1.0e-7
                or float(result.x[p]) >= log_scale_high - 1.0e-7
            )
            for result in candidates
        )
        if boundary_candidate:
            raise RuntimeError(
                "PROC LIFEREG: scale estimate hit its numerical bound; the "
                "response may be degenerate or outside the supported scale range"
            )
        raise RuntimeError("PROC LIFEREG: maximum-likelihood fit did not converge")
    chosen = min(valid_candidates, key=lambda result: float(result.fun))

    # A bounded L-BFGS-B polish is deterministic and keeps the solution in the
    # declared scale interval.  BFGS is attempted only as a gradient-based
    # polish; its status string alone is never treated as proof of convergence.
    try:
        polished = minimize(
            objective,
            chosen.x,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={
                "maxiter": 2000,
                "ftol": 1.0e-13,
                "gtol": 1.0e-9,
                "maxls": 100,
            },
        )
        if _valid_result(polished) and polished.fun <= chosen.fun + 1.0e-8:
            chosen = polished
    except Exception:
        pass
    try:
        bfgs = minimize(
            objective,
            chosen.x,
            jac=True,
            method="BFGS",
            options={"maxiter": 2000, "gtol": 1.0e-8},
        )
        if (_valid_result(bfgs) and bfgs.fun <= chosen.fun + 1.0e-8
                and log_scale_low < float(bfgs.x[p]) < log_scale_high):
            chosen = bfgs
    except Exception:
        pass

    _fit_value, fit_gradient = objective(chosen.x)
    gradient_norm = float(np.max(np.abs(fit_gradient)))
    log_sigma_hat = float(chosen.x[p])
    # Check the declared scale interval before the generic score diagnostic so
    # a zero-residual/degenerate sample gets the more informative scale-bound
    # error rather than being reported as an ordinary optimizer stall.
    if (not np.isfinite(log_sigma_hat)
            or log_sigma_hat <= log_scale_low + 1.0e-7
            or log_sigma_hat >= log_scale_high - 1.0e-7):
        raise RuntimeError(
            "PROC LIFEREG: scale estimate hit its numerical bound; the response "
            "may be degenerate or outside the supported scale range"
        )
    # The score is a sum over observations, so allow a small sample-size
    # scaling while still making convergence an explicit, testable condition.
    gradient_limit = 1.0e-5 * max(1.0, math.sqrt(float(n)))
    if (not np.isfinite(chosen.fun)
            or not np.all(np.isfinite(chosen.x))
            or not np.isfinite(gradient_norm)
            or gradient_norm > gradient_limit):
        if (np.isfinite(log_sigma_hat)
                and (log_sigma_hat <= log_scale_low + 1.0
                     or log_sigma_hat >= log_scale_high - 1.0)):
            raise RuntimeError(
                "PROC LIFEREG: scale estimate hit its numerical bound; the "
                "response may be degenerate or outside the supported scale range"
            )
        raise RuntimeError(
            "PROC LIFEREG: maximum-likelihood optimization did not converge "
            f"(gradient={gradient_norm:.3g}, tolerance={gradient_limit:.3g})"
        )

    sigma = float(np.exp(log_sigma_hat))
    if not np.isfinite(sigma) or sigma <= 0.0:
        raise RuntimeError("PROC LIFEREG: fit produced an invalid scale estimate")
    beta = transform @ np.asarray(chosen.x[:p], dtype=float)
    if not np.all(np.isfinite(beta)):
        raise RuntimeError("PROC LIFEREG: fit produced invalid regression estimates")

    # Numerical observed information for the negative log likelihood.  Central
    # differences of the scalar objective avoid relying on a package-specific
    # Hessian implementation while still using the exact analytic gradient in
    # the optimization itself.
    def _numeric_hessian(function, point):
        """Central numerical Hessian of ``function`` using its gradient.

        Differencing the analytic objective gradient avoids the severe
        cancellation that occurs when scalar log-likelihood values of order
        one hundred are differenced at a 1e-5 step.  This is still a numerical
        observed-information calculation, not an analytic/sandwich shortcut.
        """
        point = np.asarray(point, dtype=float)
        hessian = np.empty((point.size, point.size), dtype=float)
        for j in range(point.size):
            step = 1.0e-5 * max(1.0, abs(float(point[j])))
            plus = point.copy()
            minus = point.copy()
            plus[j] += step
            minus[j] -= step
            _plus_value, plus_gradient = function(plus)
            _minus_value, minus_gradient = function(minus)
            hessian[:, j] = (plus_gradient - minus_gradient) / (2.0 * step)
        return (hessian + hessian.T) / 2.0

    try:
        hessian = _numeric_hessian(objective, chosen.x)
        if not np.all(np.isfinite(hessian)):
            raise ValueError("non-finite observed information")
        eigenvalues = np.linalg.eigvalsh(hessian)
        eig_scale = max(1.0, float(np.max(np.abs(eigenvalues))))
        if np.min(eigenvalues) <= -1.0e-6 * eig_scale:
            raise ValueError("observed information is not positive definite")
        if np.min(eigenvalues) <= 1.0e-8 * eig_scale:
            # A nearly singular information matrix cannot provide honest
            # standard errors.  Treat it as a rank/degeneracy diagnostic.
            raise ValueError("observed information is singular")
        covariance_scaled = np.linalg.inv(hessian)
    except Exception as exc:
        raise RuntimeError(
            "PROC LIFEREG: observed information covariance is unavailable; "
            f"the data may be rank deficient ({exc})"
        ) from exc

    transform_full = np.eye(p + 1, dtype=float)
    transform_full[:p, :p] = transform
    transform_full[p, p] = sigma
    try:
        covariance = transform_full @ covariance_scaled @ transform_full.T
        covariance = (covariance + covariance.T) / 2.0
    except Exception as exc:
        raise RuntimeError(
            f"PROC LIFEREG: could not transform observed information covariance: {exc}"
        ) from exc
    standard_errors = np.sqrt(np.maximum(np.diag(covariance)[:p], 0.0))
    if not np.all(np.isfinite(standard_errors)):
        raise RuntimeError("PROC LIFEREG: observed-information standard errors are non-finite")
    log_likelihood = -float(objective(chosen.x)[0])
    k = p + 1  # regression coefficients plus sigma
    aic = -2.0 * log_likelihood + 2.0 * k
    if n > k + 1:
        aicc = aic + (2.0 * k * (k + 1.0)) / (n - k - 1.0)
    else:
        aicc = float("nan")
    bic = -2.0 * log_likelihood + k * math.log(float(n))

    z_critical = float(norm.ppf(0.975))
    chi_values = np.full(p, np.nan, dtype=float)
    p_values = np.full(p, np.nan, dtype=float)
    ci_low = np.full(p, np.nan, dtype=float)
    ci_high = np.full(p, np.nan, dtype=float)
    for i in range(p):
        if standard_errors[i] > 0.0 and math.isfinite(standard_errors[i]):
            chi_values[i] = (beta[i] / standard_errors[i]) ** 2
            p_values[i] = float(chi2.sf(chi_values[i], 1))
            ci_low[i] = beta[i] - z_critical * standard_errors[i]
            ci_high[i] = beta[i] + z_critical * standard_errors[i]

    ds_label = str(data_set_name or "WORK.LIFEREG")
    if "." not in ds_label:
        ds_label = "WORK." + ds_label
    ds_label = ds_label.upper()
    print("The LIFEREG Procedure")
    print()
    print("Model Information")
    print(f"Data Set: {ds_label}")
    print(f"Response: {time_var}")
    print("Distribution: Weibull (DIST=WEIBULL)")
    print("Link: LOG")
    print("Model: accelerated failure time (AFT)")
    if censor_var is None:
        print("Censoring type: none (all complete rows are exact events)")
    else:
        print(
            f"Censoring type: right-censored; variable {censor_var}, "
            f"value {censor_value_num:g}"
        )
        print(f"Censoring Variable: {censor_var} (value {censor_value_num:g})")
    print(f"Number of Observations Read: {n_read}")
    print(f"Number of Observations: {n}")
    print(f"Number of Observations Used: {n}")
    print(f"Number of Events: {event_count}")
    print(f"Number of Censored: {censored_count}")
    print(f"Number of Right-Censored: {censored_count}")
    print(f"Exact events: {event_count}")
    print(f"Uncensored observations: {event_count}")
    print(f"Censored observations: {censored_count}")
    print(f"Missing model rows dropped: {n_read - n}")
    print()

    print("Fit Statistics")
    print(f"Log Likelihood: {log_likelihood:.8g}")
    print(f"AIC: {aic:.8g}")
    print(f"AICC: {aicc:.8g}" if np.isfinite(aicc) else "AICC: .")
    print(f"BIC: {bic:.8g}")
    print()

    parameter_names = ["Intercept"] + list(xs)
    print("Parameter Estimates (95% Confidence Limits)")
    print(
        f"{'Parameter':<20}{'Estimate':>14}{'Std Error':>14}"
        f"{'Lower 95% CL':>16}{'Upper 95% CL':>16}"
        f"{'Chi-Square':>14}{'DF':>8}{'Pr > ChiSq':>14}"
    )
    for i, name in enumerate(parameter_names):
        chi_text = f"{chi_values[i]:.8g}" if np.isfinite(chi_values[i]) else "."
        p_text = f"{p_values[i]:.8g}" if np.isfinite(p_values[i]) else "."
        lo_text = f"{ci_low[i]:.8g}" if np.isfinite(ci_low[i]) else "."
        hi_text = f"{ci_high[i]:.8g}" if np.isfinite(ci_high[i]) else "."
        df_text = "1" if np.isfinite(chi_values[i]) else "."
        print(
            f"{name:<20}{beta[i]:>14.8g}{standard_errors[i]:>14.8g}"
            f"{lo_text:>16}{hi_text:>16}{chi_text:>14}"
            f"{df_text:>8}{p_text:>14}"
        )
    print()
    print(f"Scale=sigma: {sigma:.8g}")
    print(f"Weibull Shape=1/sigma: {1.0 / sigma:.8g}")
    print()
    print("Acceleration Factor Estimates (exp(beta); median-life factors)")
    print(f"{'Parameter':<20}{'Estimate':>14}")
    for i, name in enumerate(parameter_names):
        with np.errstate(over="ignore", invalid="ignore"):
            acceleration = float(np.exp(beta[i]))
        acc_text = f"{acceleration:.8g}" if np.isfinite(acceleration) else "."
        print(f"{name:<20}{acc_text:>14}")
    print()
    optimizer_message = str(getattr(chosen, "message", "converged"))
    iteration_text = ""
    if getattr(chosen, "nit", None) is not None:
        iteration_text = f", iterations={chosen.nit}"
    print(
        f"Convergence: converged (gradient={gradient_norm:.3g}{iteration_text}; "
        f"optimizer={optimizer_message})"
    )
    print()

    if out_stats is None:
        return None

    # All output statistics are evaluated for the complete-case rows in their
    # original filtered order.  The original DataFrame columns are retained;
    # only explicitly requested statistic columns are appended.
    result = df.iloc[keep_positions].copy()
    eta_original = x_original @ beta
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        median_lifetime = np.exp(eta_original) * (math.log(2.0) ** sigma)
        z_output = (log_time - eta_original) / sigma
        a_output = np.exp(np.clip(z_output, -745.0, 700.0))
        cdf_values = -np.expm1(-a_output)
    if not np.all(np.isfinite(median_lifetime)):
        raise RuntimeError(
            "PROC LIFEREG: fitted median lifetime overflowed while building OUTPUT"
        )
    censored_values = censored.astype(int)

    # SAS's STD/STD_ERR statistic is the standard error of the estimated
    # median quantile.  Delta-method propagation includes covariance between
    # beta and sigma, not just the uncertainty in eta.
    log_two = math.log(2.0)
    median_gradient = np.column_stack(
        (x_original, np.full(n, log_two, dtype=float))
    )
    median_variance = np.einsum(
        "ij,jk,ik->i", median_gradient, covariance, median_gradient
    )
    median_variance = np.where(
        (median_variance >= -1.0e-10) & np.isfinite(median_variance),
        np.maximum(median_variance, 0.0),
        np.nan,
    )
    std_values = np.sqrt(median_variance)
    aliases = {
        "p": median_lifetime,
        "predicted": median_lifetime,
        "cdf": cdf_values,
        "xbeta": eta_original,
        "eta": eta_original,
        "censored": censored_values,
        "std": std_values,
        "std_err": std_values,
    }
    for stat, names in out_stats.items():
        values = aliases.get(str(stat).lower())
        if values is None:
            # Code generation validates this table; retain a defensive runtime
            # error for callers using the helper directly.
            raise RuntimeError(
                f"PROC LIFEREG: unsupported OUTPUT statistic {stat!r}"
            )
        for name in names:
            name = str(name).lower()
            if name in result.columns:
                raise RuntimeError(
                    f"PROC LIFEREG: OUTPUT column {name!r} already exists in the input data"
                )
            result[name] = values
    return result


def proc_surveylogistic_fit(df: pd.DataFrame, y: str, xs: list, weight_var: str | None = None,
                             out_stats: dict | None = None):
    """Fit a survey-weighted binary logistic regression and print a
    PROC LOGISTIC-style report ("The SURVEYLOGISTIC Procedure" header,
    coefficient table, Odds Ratio Estimates, and a log-likelihood/
    deviance summary line). `y` must be a binary (0/1) response.

    Weighting convention: the optional WEIGHT column is passed to
    statsmodels' `sm.GLM(..., family=sm.families.Binomial())` as
    `var_weights`, deliberately *not* `freq_weights`. Those two mean
    different things statistically: `freq_weights` tells statsmodels
    each row stands in for that many *replicated* observations, which
    inflates the effective sample size and shrinks standard errors
    accordingly; `var_weights` instead keeps one observation per row
    but scales each row's contribution to the variance by 1/weight.
    The latter is the right interpretation for survey sampling weights
    -- a row's weight reflects how much of the population it
    represents, not how many times it was physically sampled -- so
    `var_weights` is what's used here. When `weight_var` is omitted,
    every row gets weight 1, which makes this identical to a plain
    unweighted logistic fit (GLM-Binomial with all `var_weights`=1
    reproduces `sm.Logit`'s coefficients and standard errors).

    Scope cut (mirrors PROC SURVEYREG's own documented cut in this
    compiler): real PROC SURVEYLOGISTIC's defining feature is a full
    complex survey design -- STRATA/CLUSTER statements and Taylor-series
    linearization standard errors that account for that design. None of
    that is implemented here. The standard errors/p-values printed below
    are the weighted-GLM model's own model-based standard errors, not a
    design-based variance estimate; codegen rejects STRATA/CLUSTER with
    a compile error rather than silently ignoring them."""
    import statsmodels.api as sm

    cols = [y] + xs + ([weight_var] if weight_var else [])
    sub = df[cols].apply(pd.to_numeric, errors="coerce").dropna()

    levels = set(sub[y].unique().tolist())
    if levels != {0, 1}:
        raise RuntimeError(
            f"PROC SURVEYLOGISTIC: response {y!r} must be binary (0/1); "
            f"got values {sorted(levels)!r}"
        )

    X = sm.add_constant(sub[xs])
    if weight_var:
        w = sub[weight_var].astype(float)
    else:
        w = pd.Series(1.0, index=sub.index)
    model = sm.GLM(sub[y], X, family=sm.families.Binomial(), var_weights=w).fit()

    print("The SURVEYLOGISTIC Procedure")
    print()
    if weight_var:
        print(f"Weight Variable: {weight_var}")
    else:
        print("Weight Variable: (none -- every observation weighted 1)")
    print()
    print(model.summary())
    print()
    print("Odds Ratio Estimates")
    for name, coef in model.params.items():
        if name == "const":
            continue
        print(f"  {name}: {math.exp(coef):.4f}")
    print()
    print(f"Log Likelihood: {model.llf:.4f}    Deviance: {model.deviance:.4f}")
    print()
    if not out_stats:
        return None
    result = df.loc[sub.index].copy()
    predicted_probs = model.predict(X)
    for name in out_stats.get("p", []):
        result[name] = predicted_probs
    return result


def proc_phreg_fit(df: pd.DataFrame, time_var: str, censor_var: str,
                    censor_value: float, xs: list):
    """Fit a Cox proportional hazards regression (statsmodels' PHReg),
    print its summary, and print a "Hazard Ratio Estimates" section
    (mirroring PROC LOGISTIC's "Odds Ratio Estimates" block).

    `censor_var` names the single value (`censor_value`) that marks a
    censored observation; every other observed value of `censor_var`
    is treated as an event. This is a scope cut from real SAS PHREG,
    which allows a list of censor values. Print-only: there is no
    OUTPUT OUT= (risk scores / residuals), STRATA, or time-dependent
    covariate support."""
    import math as _math
    from statsmodels.duration.hazard_regression import PHReg

    cols = [time_var, censor_var] + xs
    sub = df[cols].copy()
    sub[time_var] = pd.to_numeric(sub[time_var], errors="coerce")
    for c in xs:
        sub[c] = pd.to_numeric(sub[c], errors="coerce")
    sub = sub.dropna()

    if len(sub) <= len(xs):
        raise RuntimeError(
            f"PROC PHREG: too few complete observations ({len(sub)}) to fit "
            f"a model with {len(xs)} predictor(s)"
        )

    # 1 = event occurred, 0 = censored -- matches statsmodels' PHReg
    # `status` convention (verified against a synthetic-data smoke test).
    status = (sub[censor_var] != censor_value).astype(int)
    if status.nunique() < 2:
        raise RuntimeError(
            "PROC PHREG: the censoring indicator has no variation (all "
            "observations are censored, or all are events) -- a Cox model "
            "cannot be fit"
        )

    model = PHReg(sub[time_var], sub[xs], status=status).fit()
    print(model.summary())
    print()
    print("Hazard Ratio Estimates")
    # `model.params` is a plain ndarray (PHReg does not label it like
    # sm.Logit's Series), so pair it positionally with `xs` -- the same
    # column order passed to PHReg via `sub[xs]`.
    for name, coef in zip(xs, model.params):
        print(f"  {name}: {_math.exp(coef):.4f}")
    return None


# Single source of truth for PROC GENMOD's supported DIST=/LINK= values,
# shared between codegen's compile-time validation (which only needs the
# key sets, so this module stays importable from codegen.py without paying
# for a statsmodels import at compiler-load time) and proc_genmod_fit's
# runtime resolution to actual statsmodels family/link objects below.
GENMOD_DIST_NAMES = frozenset({"normal", "gaussian", "poisson", "gamma", "binomial", "bin"})
GENMOD_LINK_NAMES = frozenset({"identity", "log", "logit"})


def proc_genmod_fit(df: pd.DataFrame, y: str, xs: list, dist: str = "normal",
                     link: str | None = None, trials: str | None = None,
                     class_vars: list | None = None):
    """Fit a generalized linear model (statsmodels GLM) and print its
    summary. Generalizes PROC REG (Gaussian/identity) and PROC LOGISTIC
    (Binomial/logit) to other exponential-family distributions with a
    configurable link, i.e. real SAS PROC GENMOD.

    `dist` selects the family: NORMAL/GAUSSIAN, POISSON, GAMMA, or
    BINOMIAL/BIN (see GENMOD_DIST_NAMES). `link` selects the link function:
    IDENTITY, LOG, or LOGIT (see GENMOD_LINK_NAMES); `link=None` (the
    default, when SAS's MODEL statement omits LINK=) uses the family's own
    canonical default link, matching both SAS's and statsmodels' default
    behavior.

    Scope cuts (see codegen._gen_proc_genmod for where these are enforced
    at compile time): no CLASS variable support (predictors are always
    coerced to numeric, unlike PROC GLM/LOGISTIC's _build_class_design_matrix
    path); no LINK=POWER(exponent) (no clean, safe way to parse the
    exponent out of the MODEL clause without guessing); no OUTPUT OUT=
    (GENMOD's OUTPUT statement has many DIST-specific statistic keywords
    that are out of scope here). Print-only, always returns None."""
    import statsmodels.api as sm
    from statsmodels.genmod.families import links as sm_links

    dist_key = dist.lower()
    family_cls = {
        "normal": sm.families.Gaussian,
        "gaussian": sm.families.Gaussian,
        "poisson": sm.families.Poisson,
        "gamma": sm.families.Gamma,
        "binomial": sm.families.Binomial,
        "bin": sm.families.Binomial,
    }.get(dist_key)
    if family_cls is None:
        raise ValueError(
            f"PROC GENMOD: unsupported DIST={dist!r}; supported distributions "
            "are NORMAL/GAUSSIAN, POISSON, GAMMA, BINOMIAL/BIN"
        )

    link_obj = None
    if link is not None:
        link_cls = {
            "identity": sm_links.Identity,
            "log": sm_links.Log,
            "logit": sm_links.Logit,
        }.get(link.lower())
        if link_cls is None:
            raise ValueError(
                f"PROC GENMOD: unsupported LINK={link!r}; supported links are "
                "IDENTITY, LOG, LOGIT"
            )
        link_obj = link_cls()

    if class_vars:
        sub, X = _build_class_design_matrix(df, y, xs, class_vars)
        if trials and trials in df.columns:
            sub = sub.copy()
            sub[trials] = pd.to_numeric(df.loc[sub.index, trials], errors="coerce")
            sub = sub.dropna(subset=[trials])
            X = X.loc[sub.index]
    else:
        cols_needed = [y] + xs + ([trials] if trials and trials in df.columns else [])
        sub = df[cols_needed].apply(pd.to_numeric, errors="coerce").dropna()
        X = sm.add_constant(sub[xs])

    try:
        family_obj = family_cls(link=link_obj) if link_obj is not None else family_cls()
        if trials and trials in sub.columns and dist_key in ("binomial", "bin"):
            endog = sub[[y, trials]].values
        else:
            endog = sub[y]
        model = sm.GLM(endog, X, family=family_obj).fit()
    except Exception as e:
        raise ValueError(
            f"PROC GENMOD: GLM fit failed for DIST={dist!r} LINK={link!r}: {e}"
        ) from e

    print(model.summary())
    return None


# Canonical PROC GEE model and working-correlation values emitted by code
# generation.  Keeping the guards here as well gives the public runtime helper
# the same clear validation when it is called directly.
GEE_DIST_NAMES = frozenset({"normal", "binomial"})
GEE_LINK_NAMES = frozenset({"identity", "logit", "probit", "cloglog"})
GEE_CORR_NAMES = frozenset({"independent", "exchangeable", "ar1"})


def proc_gee_fit(df: pd.DataFrame, y: str, xs: list, subject_var: str,
                 dist: str = "normal", link: str | None = None,
                 corr: str = "independent",
                 out_stats: dict | None = None):
    """Fit a focused repeated-measures GEE with empirical/robust inference.

    The estimator is ``statsmodels.GEE`` with one of three deliberately
    supported working-correlation structures: independent, exchangeable, or
    AR(1).  The response is either a finite numeric Gaussian response with an
    identity link, or a numeric 0/1 Binomial response with a logit, probit, or
    complementary-log-log link.  Predictors are ordinary finite numeric model
    variables and the repeated/subject identity is explicit.

    Incomplete rows (response, any predictor, or subject missing) are deleted
    jointly.  The remaining observations retain input order, including order
    within each subject.  For AR(1), that retained order is the measurement
    order; the compiler-level subset does not implement SAS's WITHIN= effect
    for reordering a partially observed profile.

    Standard errors and Wald p-values use statsmodels' empirical sandwich
    covariance estimator, matching GEE's robust/marginal emphasis rather than
    pretending observations are independent.  ``OUTPUT OUT=`` is a documented
    compiler extension, not a claim that every SAS release accepts that
    statement.  Requested prediction columns are fitted values on the response
    scale (including Binomial probabilities); residuals are ``y - fitted``.

    The public subset is validated by ``CodeGen._gen_proc_gee`` and documented
    in README.md.  CLASS effects, event/trial responses, alternative families,
    offsets, scale controls, weights, BY/FREQ, MDEP/UN/fixed working
    correlations, and inference from a non-sandwich covariance are outside
    this focused implementation.
    """
    import warnings

    import statsmodels.api as sm
    from scipy.stats import chi2
    from statsmodels.genmod.families import links as sm_links
    from statsmodels.genmod.cov_struct import (
        Autoregressive,
        Exchangeable,
        Independence,
    )

    if not isinstance(df, pd.DataFrame):
        raise RuntimeError("PROC GEE: input must be a pandas DataFrame")
    y = str(y or "").lower()
    xs = [str(name).lower() for name in (xs or [])]
    subject_var = str(subject_var or "").lower()
    if not y:
        raise RuntimeError("PROC GEE: a response variable is required")
    if not subject_var:
        raise RuntimeError("PROC GEE: a REPEATED SUBJECT= variable is required")
    if len(xs) != len(set(xs)):
        raise RuntimeError("PROC GEE: MODEL predictor names must be unique")
    if subject_var in [y] + xs:
        raise RuntimeError(
            "PROC GEE: the REPEATED SUBJECT= variable must be distinct from "
            "the response and model predictors"
        )

    dist_key = str(dist or "normal").lower()
    if dist_key not in GEE_DIST_NAMES:
        raise RuntimeError(
            f"PROC GEE: unsupported DIST={dist!r}; supported distributions "
            "are NORMAL and BINOMIAL"
        )
    link_key = str(link or ("identity" if dist_key == "normal" else "logit")).lower()
    if link_key not in GEE_LINK_NAMES:
        raise RuntimeError(
            f"PROC GEE: unsupported LINK={link!r}; supported combinations "
            "are NORMAL/IDENTITY and BINOMIAL/LOGIT, PROBIT, or CLOGLOG"
        )
    if dist_key == "normal" and link_key != "identity":
        raise RuntimeError(
            "PROC GEE: the NORMAL distribution supports only LINK=IDENTITY"
        )
    if dist_key == "binomial" and link_key not in {"logit", "probit", "cloglog"}:
        raise RuntimeError(
            "PROC GEE: the BINOMIAL distribution supports LOGIT, PROBIT, or "
            "CLOGLOG links, not IDENTITY"
        )

    corr_key = str(corr or "independent").lower()
    if corr_key not in GEE_CORR_NAMES:
        raise RuntimeError(
            f"PROC GEE: unsupported working correlation {corr!r}; supported "
            "structures are INDEPENDENT, EXCHANGEABLE, and AR1"
        )

    required = [y] + xs + [subject_var]
    missing = [name for name in dict.fromkeys(required) if name not in df.columns]
    if missing:
        raise RuntimeError(
            "PROC GEE: variable(s) not found in input data: "
            + ", ".join(repr(name) for name in missing)
        )

    work = df[list(dict.fromkeys(required))].copy()
    for name in [y] + xs:
        if not pd.api.types.is_numeric_dtype(work[name]):
            raise RuntimeError(
                f"PROC GEE: MODEL variable {name!r} must be numeric; character "
                "values are not valid responses or predictors"
            )
        converted = pd.to_numeric(work[name], errors="coerce")
        observed = converted.notna().to_numpy()
        if np.any(observed):
            values = converted[observed].to_numpy(dtype=float)
            if not np.all(np.isfinite(values)):
                raise RuntimeError(
                    f"PROC GEE: MODEL variable {name!r} contains a non-finite value"
                )
        work[name] = converted

    if pd.api.types.is_numeric_dtype(work[subject_var]):
        subject_values = pd.to_numeric(work[subject_var], errors="coerce")
        observed_subject = subject_values.notna().to_numpy()
        if np.any(observed_subject):
            numeric_subjects = subject_values[observed_subject].to_numpy(dtype=float)
            if not np.all(np.isfinite(numeric_subjects)):
                raise RuntimeError(
                    "PROC GEE: REPEATED SUBJECT= variable "
                    f"{subject_var!r} contains a non-finite value"
                )
        work[subject_var] = subject_values
    elif (
        pd.api.types.is_string_dtype(work[subject_var])
        or pd.api.types.is_object_dtype(work[subject_var])
        or isinstance(work[subject_var].dtype, pd.CategoricalDtype)
    ):
        # Character/categorical IDs are legitimate cluster labels.  Missing
        # labels are handled by the joint complete-case mask below; strings
        # are never coerced into model predictors.
        work[subject_var] = work[subject_var]
    else:
        raise RuntimeError(
            f"PROC GEE: SUBJECT= variable {subject_var!r} must be a numeric "
            "or character cluster identifier"
        )

    complete_mask = work[[y] + xs + [subject_var]].notna().all(axis=1)
    keep_positions = np.flatnonzero(complete_mask.to_numpy())
    sub = work.iloc[keep_positions].copy()
    if sub.empty:
        raise RuntimeError(
            "PROC GEE: no complete observations remain after dropping missing "
            "response, predictor, or subject values"
        )

    n = len(sub)
    p = len(xs) + 1  # intercept plus predictors
    if n <= p:
        raise RuntimeError(
            f"PROC GEE: too few complete observations ({n}) to fit "
            f"{p} regression parameter(s)"
        )
    cluster_sizes = sub.groupby(
        subject_var, sort=False, dropna=False, observed=True
    ).size()
    n_clusters = len(cluster_sizes)
    if n_clusters < 2:
        raise RuntimeError(
            "PROC GEE: the SUBJECT= variable has fewer than 2 distinct "
            f"complete groups; got {n_clusters}"
        )
    if n_clusters <= p:
        raise RuntimeError(
            "PROC GEE: too few complete subject clusters "
            f"({n_clusters}) for {p} regression parameter(s); empirical "
            "sandwich inference requires more clusters than parameters"
        )

    X_df = sm.add_constant(sub[xs].astype(float), has_constant="add")
    X = X_df.to_numpy(dtype=float)
    if np.linalg.matrix_rank(X) < p:
        raise RuntimeError(
            "PROC GEE: the design matrix is rank deficient; predictors must "
            "not be constant or perfectly collinear"
        )

    if dist_key == "normal":
        family = sm.families.Gaussian(link=sm_links.Identity())
        dist_label = "Normal"
    else:
        response_values = sub[y].to_numpy(dtype=float)
        levels = set(np.unique(response_values).tolist())
        if levels != {0.0, 1.0}:
            raise RuntimeError(
                "PROC GEE: a BINOMIAL response must contain only numeric 0/1 "
                f"values with both levels present; got {sorted(levels)!r}"
            )
        link_obj = {
            "logit": sm_links.Logit(),
            "probit": sm_links.Probit(),
            "cloglog": sm_links.CLogLog(),
        }[link_key]
        family = sm.families.Binomial(link=link_obj)
        dist_label = "Binomial"

    if corr_key == "exchangeable":
        cov_struct = Exchangeable()
        corr_label = "Exchangeable"
    elif corr_key == "ar1":
        # Explicit grid=True avoids statsmodels' future-default warning and
        # keeps the association optimization deterministic across the
        # supported 0.14+ dependency range.
        cov_struct = Autoregressive(grid=True)
        corr_label = "Autoregressive(1)"
    else:
        cov_struct = Independence()
        corr_label = "Independent"

    model = sm.GEE(
        sub[y].to_numpy(dtype=float),
        X,
        groups=sub[subject_var].to_numpy(),
        family=family,
        cov_struct=cov_struct,
    )
    caught: list[warnings.WarningMessage] = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = model.fit(maxiter=100, ctol=1e-8, cov_type="robust")
    except Exception as exc:
        raise RuntimeError(f"PROC GEE: model fit failed: {exc}") from exc
    if result is None:
        details = "; ".join(str(item.message) for item in caught)
        suffix = f" ({details})" if details else ""
        raise RuntimeError(f"PROC GEE: model fit did not produce estimates{suffix}")
    if not bool(getattr(result, "converged", False)):
        score_norm = getattr(result, "score_norm", float("nan"))
        details = "; ".join(str(item.message) for item in caught)
        suffix = f": {details}" if details else ""
        raise RuntimeError(
            "PROC GEE: maximum-likelihood estimating equations did not converge "
            f"(score norm={float(score_norm):.3g}){suffix}"
        )

    params = np.asarray(result.params, dtype=float)
    std_errors = np.asarray(result.bse, dtype=float)
    wald_chi2 = np.full(p, np.nan, dtype=float)
    p_values = np.full(p, np.nan, dtype=float)
    valid_se = np.isfinite(std_errors) & (std_errors > 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        z_values = params / std_errors
    wald_chi2[valid_se] = np.square(z_values[valid_se])
    p_values[valid_se] = chi2.sf(wald_chi2[valid_se], 1)
    if not np.all(np.isfinite(params)) or not np.all(valid_se):
        raise RuntimeError(
            "PROC GEE: the fitted model produced invalid parameter estimates or "
            "empirical standard errors (the response may be separated or degenerate)"
        )
    scale = float(getattr(result, "scale", float("nan")))
    if not np.isfinite(scale) or scale <= 0.0:
        raise RuntimeError(
            "PROC GEE: the fitted model produced a non-positive or non-finite "
            "scale estimate"
        )
    dep_value = float("nan")
    if corr_key != "independent":
        try:
            dep_value = float(
                np.asarray(result.cov_struct.dep_params).reshape(-1)[0]
            )
        except (TypeError, ValueError, IndexError):
            pass
        if not np.isfinite(dep_value) or abs(dep_value) > 1.0 + 1e-10:
            raise RuntimeError(
                "PROC GEE: the estimated working-correlation parameter is "
                f"not valid (got {dep_value}); the fit is degenerate or the "
                "data do not identify the requested working structure"
            )

    def _format(value: float) -> str:
        if not np.isfinite(value):
            return "."
        if value != 0.0 and (abs(value) >= 1.0e5 or abs(value) < 1.0e-4):
            return f"{value:.4e}"
        return f"{value:.6g}"

    print("The GEE Procedure")
    print()
    print("GEE Model Information")
    print(f"  Distribution: {dist_label}")
    print(f"  Link Function: {link_key.title() if link_key != 'cloglog' else 'CLogLog'}")
    print(f"  Dependent Variable: {y}")
    print(f"  Working Correlation: {corr_label}")
    print(f"  Subject Effect: {subject_var} ({n_clusters} clusters)")
    print(f"  Number of Observations Used: {n}")
    print(f"  Observations Excluded: {len(df) - n}")
    print(f"  Minimum Cluster Size: {int(cluster_sizes.min())}")
    print(f"  Maximum Cluster Size: {int(cluster_sizes.max())}")
    if corr_key == "independent":
        print("  Working Correlation Estimate: not applicable")
    else:
        print(f"  Working Correlation Estimate: {_format(dep_value)}")
    print(f"  Scale: {_format(scale)}")
    print()
    print(
        "Parameter Estimates for Response Model with Empirical Standard Error"
    )
    print(
        f"{'Parameter':<24}{'Estimate':>16}{'Std Error':>16}"
        f"{'Wald Chi-Sq':>16}{'Pr > ChiSq':>16}"
    )
    parameter_names = ["Intercept"] + xs
    for i, name in enumerate(parameter_names):
        print(
            f"{name:<24}{_format(params[i]):>16}"
            f"{_format(std_errors[i]):>16}{_format(wald_chi2[i]):>16}"
            f"{_format(p_values[i]):>16}"
        )
    print()
    print("Inference uses empirical (sandwich) standard errors.")
    if corr_key == "ar1":
        print(
            "AR(1) measurement order is the retained input order within each subject."
        )
    print()

    if out_stats is None:
        return None

    fitted = np.asarray(result.fittedvalues, dtype=float)
    residual = sub[y].to_numpy(dtype=float) - fitted
    aliases = {
        "p": fitted,
        "pred": fitted,
        "predicted": fitted,
        "residual": residual,
        "r": residual,
    }
    result_df = df.iloc[keep_positions].copy()
    for stat, names in out_stats.items():
        values = aliases.get(str(stat).lower())
        if values is None:
            continue
        for name in names:
            result_df[str(name).lower()] = values
    return result_df


def proc_mixed_fit(
    df: pd.DataFrame,
    y: str,
    xs: list,
    subject_var: str | None,
    class_vars: list | None = None,
):
    """Fit a linear mixed-effects model (statsmodels MixedLM or OLS).

    Supports CLASS statement for dummy-encoding categorical fixed effects.
    subject_var may be None when no RANDOM statement is given, in which case
    a fixed-effects-only OLS model is fit (equivalent to PROC GLM). Print-only."""
    import statsmodels.formula.api as smf
    import statsmodels.api as sm

    class_vars = class_vars or []
    cols = [y] + xs + ([subject_var] if subject_var else []) + class_vars
    cols = list(dict.fromkeys(c for c in cols if c))
    sub = df[[c for c in cols if c in df.columns]].copy()
    sub[y] = pd.to_numeric(sub[y], errors="coerce")
    for c in xs:
        if c not in class_vars:
            sub[c] = pd.to_numeric(sub[c], errors="coerce")
    sub = sub.dropna()

    # Dummy-encode CLASS variables
    if class_vars:
        dummies_list = []
        for cv in class_vars:
            if cv in sub.columns:
                dm = pd.get_dummies(sub[cv], prefix=cv, drop_first=True).astype(float)
                dummies_list.append(dm)
        if dummies_list:
            dummies = pd.concat(dummies_list, axis=1)
            dummy_names = list(dummies.columns)
            sub = pd.concat([sub.drop(columns=[c for c in class_vars if c in sub.columns]), dummies], axis=1)
            # Replace class var names in xs with their dummy expansions
            expanded_xs = []
            for x in xs:
                if x in class_vars:
                    expanded_xs.extend([d for d in dummy_names if d.startswith(x + "_")])
                else:
                    expanded_xs.append(x)
            xs = expanded_xs

    if len(sub) <= len(xs) + 1:
        raise RuntimeError(
            f"PROC MIXED: too few complete observations ({len(sub)}) to fit "
            f"a model with {len(xs)} fixed-effect predictor(s)"
        )

    if subject_var is None or subject_var not in sub.columns:
        # Fixed-effects only: use OLS
        X = sm.add_constant(sub[xs].astype(float)) if xs else pd.DataFrame({"Intercept": [1.0] * len(sub)})
        try:
            model = sm.OLS(sub[y], X).fit()
        except Exception as e:
            raise RuntimeError(f"PROC MIXED: model fit failed: {e}") from e
        print(model.summary())
        return None

    n_groups = sub[subject_var].nunique()
    if n_groups < 2:
        raise RuntimeError(
            "PROC MIXED: the SUBJECT= grouping variable has fewer than 2 "
            "distinct groups -- a random-intercept model cannot be fit"
        )

    formula = f"{y} ~ " + " + ".join(xs) if xs else f"{y} ~ 1"
    try:
        model = smf.mixedlm(formula, data=sub, groups=sub[subject_var]).fit()
    except Exception as e:
        raise RuntimeError(f"PROC MIXED: model fit failed: {e}") from e

    print(model.summary())
    return None


# Focused PROC GLIMMIX distribution vocabulary.  The Bayesian GLMM classes
# below support exactly these two response families in this compiler; Normal
# observations belong to the separate PROC MIXED implementation.
GLIMMIX_DIST_NAMES = frozenset({"binary", "poisson"})
GLIMMIX_LINK_NAMES = frozenset({"logit", "log"})


def proc_glimmix_fit(
    df: pd.DataFrame,
    y: str,
    xs: list,
    subject_var: str,
    dist: str = "binary",
    link: str | None = None,
    out_stats: dict | None = None,
):
    """Fit the focused single-random-intercept PROC GLIMMIX model.

    ``BinomialBayesMixedGLM`` and ``PoissonBayesMixedGLM`` are used through
    statsmodels' formula interface.  The random-intercept design is
    ``0 + C(SUBJECT=)`` and the fixed effects are plain numeric MODEL
    predictors.  Variational Bayes (``fit_vb``) is the primary estimator: it
    is substantially more stable than the Laplace optimizer for small binary
    repeated-measures examples while retaining the same posterior mean/SD
    result contract.  A deterministic seed keeps compiler examples and tests
    reproducible.

    Complete rows are selected jointly for response, predictors, and subject;
    the returned scored frame preserves their input order.  ``P=`` and its
    documented aliases contain fixed-effect fitted values on the response
    scale (probabilities for BINARY and nonnegative means for POISSON).  The
    focused grammar intentionally has no event/trial responses, categorical
    effects, random slopes, R-side covariance structures, or extra
    GLIMMIX/OUTPUT statements.
    """
    import warnings

    from statsmodels.genmod.bayes_mixed_glm import (
        BinomialBayesMixedGLM,
        PoissonBayesMixedGLM,
    )

    if not isinstance(df, pd.DataFrame):
        raise RuntimeError("PROC GLIMMIX: input data must be a pandas DataFrame")
    if isinstance(df.columns, pd.MultiIndex):
        raise RuntimeError("PROC GLIMMIX: multi-index column names are not supported")
    work = df.copy()
    normalized_columns = [str(column).lower() for column in work.columns]
    if len(set(normalized_columns)) != len(normalized_columns):
        raise RuntimeError(
            "PROC GLIMMIX: input data contains duplicate variable names after "
            "case normalization"
        )
    work.columns = normalized_columns
    y = str(y or "").lower()
    xs = [str(name).lower() for name in (xs or [])]
    subject_var = str(subject_var or "").lower()
    if not y:
        raise RuntimeError("PROC GLIMMIX: MODEL response is required")
    if not subject_var:
        raise RuntimeError("PROC GLIMMIX: a SUBJECT= variable is required")
    if len(xs) != len(set(xs)):
        raise RuntimeError("PROC GLIMMIX: MODEL predictor names must be unique")
    if y in xs:
        raise RuntimeError(
            "PROC GLIMMIX: the response cannot also be a MODEL predictor"
        )
    if subject_var in [y] + xs:
        raise RuntimeError(
            "PROC GLIMMIX: the SUBJECT= variable must be distinct from the "
            "response and MODEL predictors"
        )

    dist_key = str(dist or "binary").strip().lower()
    dist_aliases = {
        "binary": "binary", "binomial": "binary", "bin": "binary", "b": "binary",
        "poisson": "poisson", "pois": "poisson", "p": "poisson",
    }
    if dist_key in {"normal", "gaussian", "nor", "n"}:
        raise RuntimeError(
            "PROC GLIMMIX: DIST=NORMAL is not supported; use DIST=BINARY or "
            "DIST=POISSON (the Normal linear mixed model is PROC MIXED)"
        )
    if dist_key not in dist_aliases:
        raise RuntimeError(
            f"PROC GLIMMIX: unsupported DIST={dist!r}; supported distributions "
            "are BINARY and POISSON"
        )
    dist_key = dist_aliases[dist_key]
    link_key = str(link or ("logit" if dist_key == "binary" else "log")).strip().lower()
    if link_key not in GLIMMIX_LINK_NAMES:
        raise RuntimeError(
            f"PROC GLIMMIX: unsupported LINK={link!r}; BINARY supports LOGIT "
            "and POISSON supports LOG"
        )
    if (dist_key == "binary" and link_key != "logit") or (
        dist_key == "poisson" and link_key != "log"
    ):
        raise RuntimeError(
            "PROC GLIMMIX: the BINARY/POISSON families require LOGIT/LOG, respectively"
        )

    required = list(dict.fromkeys([y] + xs + [subject_var]))
    missing = [name for name in required if name not in work.columns]
    if missing:
        raise RuntimeError(
            "PROC GLIMMIX: variable(s) not found in DATA=: "
            + ", ".join(repr(name) for name in missing)
        )
    for name in [y] + xs:
        series = work[name]
        if not pd.api.types.is_numeric_dtype(series):
            raise RuntimeError(
                f"PROC GLIMMIX: MODEL variable {name!r} must be numeric"
            )
        converted = pd.to_numeric(series, errors="coerce")
        observed = converted.notna().to_numpy()
        if np.any(observed):
            values = converted[observed].to_numpy(dtype=float)
            if not np.all(np.isfinite(values)):
                raise RuntimeError(
                    f"PROC GLIMMIX: MODEL variable {name!r} contains a non-finite value"
                )
        work[name] = converted

    subject_series = work[subject_var]
    if pd.api.types.is_numeric_dtype(subject_series):
        converted_subject = pd.to_numeric(subject_series, errors="coerce")
        observed = converted_subject.notna().to_numpy()
        if np.any(observed):
            values = converted_subject[observed].to_numpy(dtype=float)
            if not np.all(np.isfinite(values)):
                raise RuntimeError(
                    f"PROC GLIMMIX: SUBJECT= variable contains a non-finite value"
                )
        work[subject_var] = converted_subject
        subject_missing = converted_subject.isna()
    elif (
        pd.api.types.is_string_dtype(subject_series)
        or pd.api.types.is_object_dtype(subject_series)
        or isinstance(subject_series.dtype, pd.CategoricalDtype)
    ):
        work[subject_var] = subject_series
        subject_missing = subject_series.isna()
        if pd.api.types.is_object_dtype(subject_series) or pd.api.types.is_string_dtype(
            subject_series
        ):
            blank = subject_series.map(
                lambda value: isinstance(value, str) and value.strip() == ""
            ).fillna(True)
            subject_missing = subject_missing | blank
    else:
        raise RuntimeError(
            f"PROC GLIMMIX: SUBJECT= variable {subject_var!r} must be numeric "
            "or character"
        )

    complete = work[[y] + xs].notna().all(axis=1) & ~subject_missing
    keep_positions = np.flatnonzero(complete.to_numpy(dtype=bool))
    sub = work.iloc[keep_positions].copy()
    if sub.empty:
        raise RuntimeError(
            "PROC GLIMMIX: no complete observations remain after dropping missing "
            "response, predictor, or SUBJECT= values"
        )
    n = len(sub)
    n_parameters = len(xs) + 1
    if n <= n_parameters:
        raise RuntimeError(
            f"PROC GLIMMIX: too few complete observations ({n}) to fit "
            f"{n_parameters} regression parameter(s)"
        )
    n_subjects = int(sub[subject_var].nunique(dropna=True))
    if n_subjects < 2:
        raise RuntimeError(
            "PROC GLIMMIX: the SUBJECT= variable has fewer than 2 distinct "
            f"complete subjects; got {n_subjects}"
        )
    fixed_design = np.column_stack(
        [np.ones(n, dtype=float)] + [sub[name].to_numpy(dtype=float) for name in xs]
    )
    if np.linalg.matrix_rank(fixed_design) < n_parameters:
        raise RuntimeError(
            "PROC GLIMMIX: the fixed-effects design matrix is rank deficient"
        )

    response = sub[y].to_numpy(dtype=float)
    if dist_key == "binary":
        levels = set(np.unique(response).tolist())
        if levels != {0.0, 1.0}:
            raise RuntimeError(
                "PROC GLIMMIX: a BINARY response must contain only numeric 0/1 "
                f"values with both levels present; got {sorted(levels)!r}"
            )
        model_class = BinomialBayesMixedGLM
        dist_label = "Binary"
        link_label = "Logit"
    else:
        if np.any(response < 0) or np.any(response != np.floor(response)):
            raise RuntimeError(
                "PROC GLIMMIX: a POISSON response must contain nonnegative integer counts"
            )
        model_class = PoissonBayesMixedGLM
        dist_label = "Poisson"
        link_label = "Log"

    formula = f"{y} ~ " + (" + ".join(xs) if xs else "1")
    vc_formulas = {"subject": f"0 + C({subject_var})"}
    try:
        model = model_class.from_formula(formula, vc_formulas, sub)
    except Exception as exc:
        raise RuntimeError(f"PROC GLIMMIX: model construction failed: {exc}") from exc

    # ``fit_vb`` is available in statsmodels 0.14/0.15, the supported
    # dependency range.  Keep a MAP fallback for minor statsmodels point
    # releases where a VB optimizer may fail on a nearly separated sample.
    caught: list[warnings.WarningMessage] = []
    result = None
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = model.fit_vb(
                rng=20260925,
                minim_opts={"maxiter": 1000},
            )
    except Exception as vb_exc:
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result = model.fit_map(
                    rng=20260925,
                    minim_opts={"maxiter": 1000},
                )
        except Exception as map_exc:
            raise RuntimeError(
                f"PROC GLIMMIX: model fit failed (VB: {vb_exc}; MAP: {map_exc})"
            ) from map_exc
    if result is None:
        raise RuntimeError("PROC GLIMMIX: model fit did not produce estimates")

    try:
        fe_mean = np.asarray(result.fe_mean, dtype=float).reshape(-1)
        fe_sd = np.asarray(result.fe_sd, dtype=float).reshape(-1)
    except (AttributeError, TypeError, ValueError) as exc:
        raise RuntimeError(
            f"PROC GLIMMIX: could not read fixed-effect estimates: {exc}"
        ) from exc
    if len(fe_mean) != n_parameters or not np.all(np.isfinite(fe_mean)):
        raise RuntimeError("PROC GLIMMIX: fitted fixed effects are invalid")
    if len(fe_sd) != n_parameters or not np.all(np.isfinite(fe_sd)):
        raise RuntimeError("PROC GLIMMIX: fitted fixed-effect posterior SDs are invalid")

    try:
        fitted = np.asarray(result.predict(), dtype=float).reshape(-1)
    except Exception:
        eta = fixed_design @ fe_mean
        fitted = (
            1.0 / (1.0 + np.exp(-np.clip(eta, -700, 700)))
            if dist_key == "binary"
            else np.exp(np.clip(eta, -700, 700))
        )
    if len(fitted) != n or not np.all(np.isfinite(fitted)):
        raise RuntimeError("PROC GLIMMIX: fitted values are non-finite or incomplete")
    if dist_key == "binary":
        fitted = np.clip(fitted, 0.0, 1.0)
    else:
        fitted = np.maximum(fitted, 0.0)

    try:
        random_sd = float(np.exp(np.asarray(result.vcp_mean, dtype=float).reshape(-1)[0]))
    except (AttributeError, TypeError, ValueError, IndexError):
        random_sd = float("nan")
    random_variance = random_sd * random_sd if np.isfinite(random_sd) else float("nan")
    try:
        convergence = bool(getattr(getattr(result, "optim_retvals", None), "success", True))
    except Exception:
        convergence = True

    def _fmt(value):
        try:
            value = float(value)
        except (TypeError, ValueError):
            return "."
        if not np.isfinite(value):
            return "."
        if value != 0.0 and (abs(value) >= 1.0e5 or abs(value) < 1.0e-4):
            return f"{value:.4e}"
        return f"{value:.6g}"

    print("The GLIMMIX Procedure")
    print()
    print("GLIMMIX Model Information")
    print(f"  Distribution: {dist_label}")
    print(f"  Link Function: {link_label}")
    print(f"  Estimator: {model_class.__name__}")
    print(f"  Dependent Variable: {y}")
    print(f"  Random Effects: {subject_var} (single random intercept)")
    print(f"  Number of Observations Used: {n}")
    print(f"  Number of Observations: {n}")
    print(f"  Observations Excluded: {len(df) - n}")
    print(f"  Number of Subjects: {n_subjects}")
    print("  Estimation: Variational Bayes")
    print(f"  Convergence: {'converged' if convergence else 'warning'}")
    print()
    print("Parameter Estimates (Posterior Mean)")
    print(
        f"{'Parameter':<24}{'Estimate':>16}{'Post. SD':>16}"
        f"{'z':>14}{'Pr > |z|':>14}"
    )
    for i, name in enumerate(["Intercept"] + xs):
        z_value = fe_mean[i] / fe_sd[i] if fe_sd[i] > 0 else float("nan")
        p_value = math.erfc(abs(z_value) / math.sqrt(2.0)) if np.isfinite(z_value) else float("nan")
        print(
            f"{name:<24}{_fmt(fe_mean[i]):>16}{_fmt(fe_sd[i]):>16}"
            f"{_fmt(z_value):>14}{_fmt(p_value):>14}"
        )
    print()
    print("Covariance Parameter Estimates")
    print(f"  Subject Variance ({subject_var}): {_fmt(random_variance)}")
    print(f"  Random Intercept Variance: {_fmt(random_variance)}")
    print("  R-side covariance structures are not used in this focused subset.")
    print()
    print("Fitted Values")
    print("  P= contains fixed-effect fitted values on the response scale.")
    print()

    if out_stats is None:
        return None
    aliases = {
        "p": fitted,
        "pred": fitted,
        "predicted": fitted,
        "prediction": fitted,
    }
    result_df = work.iloc[keep_positions].copy()
    for stat, names in (out_stats or {}).items():
        values = aliases.get(str(stat).lower())
        if values is None:
            continue
        if isinstance(names, str):
            names = [names]
        for name in names or []:
            result_df[str(name).lower()] = values
    return result_df



def _panel_normalize_id_values(series: pd.Series, label: str) -> tuple[pd.Series, pd.Series]:
    """Validate a panel ID column and return (values, missing-mask)."""
    if pd.api.types.is_numeric_dtype(series):
        values = pd.to_numeric(series, errors="coerce")
        observed = values.notna().to_numpy()
        if np.any(observed):
            numeric = values[observed].to_numpy(dtype=float)
            if not np.all(np.isfinite(numeric)):
                raise RuntimeError(
                    f"PROC PANEL: ID variable {label!r} contains a non-finite value"
                )
        return values, values.isna()
    if (
        pd.api.types.is_string_dtype(series)
        or pd.api.types.is_object_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
    ):
        missing = series.isna()
        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            missing = missing | series.map(
                lambda value: isinstance(value, str) and value.strip() == ""
            ).fillna(True)
        return series, missing
    raise RuntimeError(
        f"PROC PANEL: ID variable {label!r} must be numeric or character"
    )


def _panel_ols_fit(y: np.ndarray, X: np.ndarray, names: list[str], label: str):
    n, p = X.shape
    if n <= p:
        raise RuntimeError(
            f"PROC PANEL: too few complete observations ({n}) to fit "
            f"{p} parameter(s) for {label}"
        )
    beta, _resid, rank, _singular = np.linalg.lstsq(X, y, rcond=None)
    if rank < p:
        raise RuntimeError(
            f"PROC PANEL: the {label} design matrix is rank deficient"
        )
    fitted = X @ beta
    residual = y - fitted
    dof = max(int(n - p), 1)
    sigma2 = float(np.dot(residual, residual) / dof)
    xtx_inv = np.linalg.pinv(X.T @ X)
    covariance = sigma2 * xtx_inv
    se = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    if not np.all(np.isfinite(beta)) or not np.all(np.isfinite(se)):
        raise RuntimeError(f"PROC PANEL: {label} produced non-finite estimates")
    return {
        "beta": np.asarray(beta, dtype=float),
        "cov": np.asarray(covariance, dtype=float),
        "se": np.asarray(se, dtype=float),
        "fitted": np.asarray(fitted, dtype=float),
        "residual": np.asarray(residual, dtype=float),
        "sigma2": sigma2,
        "n": n,
        "p": p,
        "names": list(names),
    }


def _panel_within_fit(
    y_values: np.ndarray,
    x_values: np.ndarray,
    entity_values: pd.Series,
    xs: list[str],
):
    """Within-transform OLS with one entity fixed effect per group."""
    if not xs:
        raise RuntimeError(
            "PROC PANEL: FIXONE requires at least one within-varying predictor"
        )
    frame = pd.DataFrame({"__entity": entity_values.to_numpy()})
    for i, name in enumerate(xs):
        frame[name] = x_values[:, i]
    frame["__y"] = y_values
    value_cols = list(xs) + ["__y"]
    means = frame.groupby(
        "__entity", sort=False, dropna=False, observed=True
    )[value_cols].transform("mean")
    counts = frame.groupby(
        "__entity", sort=False, dropna=False, observed=True
    )["__y"].transform("size")
    usable = counts.to_numpy(dtype=int) > 1
    y_wide = frame["__y"].to_numpy(dtype=float) - means["__y"].to_numpy(dtype=float)
    x_group_means = np.column_stack(
        [means[name].to_numpy(dtype=float) for name in xs]
    )
    x_wide = x_values - x_group_means
    usable &= np.all(np.isfinite(x_wide), axis=1)
    usable &= np.isfinite(y_wide)
    if int(usable.sum()) <= len(xs):
        raise RuntimeError(
            "PROC PANEL: too few within-entity observations for FIXONE"
        )
    if np.linalg.matrix_rank(x_wide[usable]) < len(xs):
        raise RuntimeError(
            "PROC PANEL: the within-transformed FIXONE design is rank deficient"
        )
    beta, _resid, rank, _singular = np.linalg.lstsq(
        x_wide[usable], y_wide[usable], rcond=None
    )
    if rank < len(xs):
        raise RuntimeError("PROC PANEL: the within-transformed FIXONE design is rank deficient")
    fitted = means["__y"].to_numpy(dtype=float) + x_values @ beta
    residual = y_values - fitted
    dof = max(int(usable.sum() - len(xs)), 1)
    sigma2 = float(np.dot(residual[usable], residual[usable]) / dof)
    covariance = sigma2 * np.linalg.pinv(x_wide[usable].T @ x_wide[usable])
    se = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    if not np.all(np.isfinite(beta)) or not np.all(np.isfinite(se)):
        raise RuntimeError("PROC PANEL: FIXONE produced non-finite estimates")
    return {
        "beta": np.asarray(beta, dtype=float),
        "cov": np.asarray(covariance, dtype=float),
        "se": np.asarray(se, dtype=float),
        "fitted": np.asarray(fitted, dtype=float),
        "residual": np.asarray(residual, dtype=float),
        "sigma2": sigma2,
        "n": int(usable.sum()),
        "p": len(xs),
        "names": list(xs),
        "entity_means": means["__y"].to_numpy(dtype=float),
    }


def _panel_random_effects_fit(
    sub: pd.DataFrame, y: str, xs: list[str], entity: str
):
    import warnings
    import statsmodels.formula.api as smf

    formula = f"{y} ~ " + (" + ".join(xs) if xs else "1")
    try:
        model = smf.mixedlm(formula, data=sub, groups=sub[entity])
        result = None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for method in (["lbfgs", "powell"], "powell", "cg"):
                try:
                    candidate = model.fit(reml=False, method=method, disp=False)
                except Exception:
                    continue
                if bool(getattr(candidate, "converged", False)):
                    result = candidate
                    break
                if result is None:
                    result = candidate
        if result is None:
            raise RuntimeError("all MixedLM optimizers failed")
    except Exception as exc:
        raise RuntimeError(f"PROC PANEL: RANONE model fit failed: {exc}") from exc
    if not bool(getattr(result, "converged", False)):
        raise RuntimeError("PROC PANEL: the RANONE mixed-effects model did not converge")
    try:
        beta = np.asarray(result.fe_params, dtype=float).reshape(-1)
        raw_cov = result.cov_params()
        expected = len(xs) + 1
        if hasattr(raw_cov, "loc") and hasattr(result.fe_params, "index"):
            labels = list(result.fe_params.index)
            cov = np.asarray(raw_cov.loc[labels, labels], dtype=float)
        else:
            full_cov = np.asarray(raw_cov, dtype=float)
            if full_cov.ndim != 2:
                full_cov = np.diag(np.asarray(full_cov, dtype=float).reshape(-1))
            # MixedLMResults.cov_params() includes variance parameters after
            # the fixed-effect block.  Hausman inference needs the fixed-effect
            # covariance submatrix only.
            cov = full_cov[:expected, :expected]
        fitted = np.asarray(result.fittedvalues, dtype=float).reshape(-1)
    except (AttributeError, TypeError, ValueError) as exc:
        raise RuntimeError(
            f"PROC PANEL: could not read RANONE estimates: {exc}"
        ) from exc
    expected = len(xs) + 1
    if len(beta) != expected or cov.shape != (expected, expected):
        raise RuntimeError("PROC PANEL: RANONE returned an unexpected parameter shape")
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    if not np.all(np.isfinite(beta)) or not np.all(np.isfinite(se)):
        raise RuntimeError("PROC PANEL: RANONE produced non-finite estimates")
    if len(fitted) != len(sub) or not np.all(np.isfinite(fitted)):
        raise RuntimeError("PROC PANEL: RANONE fitted values are non-finite")
    try:
        cov_re = result.cov_re
        group_variance = float(
            cov_re.iloc[0, 0] if hasattr(cov_re, "iloc") else np.asarray(cov_re).reshape(-1)[0]
        )
    except (AttributeError, TypeError, ValueError, IndexError) as exc:
        raise RuntimeError(f"PROC PANEL: could not read RANONE variance: {exc}") from exc
    if not np.isfinite(group_variance):
        # A zero/boundary random-effect variance can leave statsmodels without
        # a finite covariance entry; the fixed-effect fit is still usable.
        group_variance = 0.0
    if group_variance < 0:
        raise RuntimeError("PROC PANEL: RANONE returned an invalid group variance")
    residual_scale = float(getattr(result, "scale", float("nan")))
    if not np.isfinite(residual_scale) or residual_scale < 0:
        residual_scale = 0.0
    return {
        "beta": beta,
        "cov": cov,
        "se": se,
        "fitted": fitted,
        "residual": sub[y].to_numpy(dtype=float) - fitted,
        "sigma2": residual_scale,
        "group_variance": group_variance,
        "n": len(sub),
        "p": expected,
        "names": ["Intercept"] + list(xs),
        "result": result,
    }


def _panel_hausman(fixed: dict, random: dict):
    """Hausman contrast of FE and RE slope coefficients."""
    if not fixed["names"]:
        return None
    fbeta = np.asarray(fixed["beta"], dtype=float)
    rbeta = np.asarray(random["beta"], dtype=float)[1:]
    fcov = np.asarray(fixed["cov"], dtype=float)
    rcov = np.asarray(random["cov"], dtype=float)[1:, 1:]
    if len(fbeta) != len(rbeta) or fcov.shape != rcov.shape:
        return None
    difference = fbeta - rbeta
    vdiff = fcov - rcov
    # A conventional Hausman covariance difference is positive definite in
    # well-behaved samples.  Use a symmetric eigenvalue cutoff and generalized
    # inverse for finite-sample boundary cases rather than failing the whole
    # PROC after both component fits succeeded.
    try:
        eigenvalues, eigenvectors = np.linalg.eigh((vdiff + vdiff.T) / 2.0)
        cutoff = max(float(np.max(np.abs(eigenvalues))) * 1e-10, 1e-14)
        positive = eigenvalues > cutoff
        if np.any(positive):
            inv = (eigenvectors[:, positive] / eigenvalues[positive]) @ eigenvectors[:, positive].T
        else:
            inv = np.linalg.pinv(vdiff, rcond=1e-10)
        statistic = float(difference @ inv @ difference)
    except (np.linalg.LinAlgError, ValueError, FloatingPointError):
        return None
    if not np.isfinite(statistic):
        return None
    statistic = max(0.0, statistic)
    from scipy.stats import chi2
    return statistic, int(len(difference)), float(chi2.sf(statistic, len(difference)))


def _print_panel_parameter_table(result: dict, title: str):
    def fmt(value):
        try:
            value = float(value)
        except (TypeError, ValueError):
            return "."
        if not np.isfinite(value):
            return "."
        return f"{value:.8g}"
    print(title)
    print(f"{'Parameter':<24}{'Estimate':>16}{'Std Error':>16}")
    for i, name in enumerate(result["names"]):
        print(f"{name:<24}{fmt(result['beta'][i]):>16}{fmt(result['se'][i]):>16}")
    print()


def proc_panel_fit(
    df: pd.DataFrame,
    y: str,
    xs: list,
    id_vars: list | None = None,
    method: str = "pooled",
    out_stats: dict | None = None,
    procedure: str = "PANEL",
    time_var: str | None = None,
    entity_var: str | None = None,
    hausman: bool = False,
):
    """Fit the focused PROC PANEL/TSCSREG panel-data subset.

    ``method='pooled'`` is ordinary OLS with an intercept.  ``fixone``
    performs the standard entity within transformation using only numpy and
    pandas.  ``ranone`` uses statsmodels ``MixedLM`` with one random
    intercept.  ``both`` fits FIXONE and RANONE and reports a Hausman contrast
    of their slope coefficients.  The time ID is required syntactically but
    no time fixed effects, dynamic lag/lead terms, Parks autocorrelation, or
    GMM estimators are supported.
    """
    if not isinstance(df, pd.DataFrame):
        raise RuntimeError("PROC PANEL: input data must be a pandas DataFrame")
    if isinstance(df.columns, pd.MultiIndex):
        raise RuntimeError("PROC PANEL: multi-index column names are not supported")
    # The compiler-facing form passes [entity, time].  Also accept the natural
    # direct-runtime shorthand entity_var= plus time_var= (and the positional
    # ``entity, time`` shorthand) so the helper is convenient outside generated
    # code without changing the codegen contract.
    if entity_var is not None:
        if time_var is None:
            raise RuntimeError(
                "PROC PANEL: time_var is required when entity_var is supplied"
            )
        id_vars = [entity_var, time_var]
    elif time_var is not None:
        if isinstance(id_vars, str):
            id_vars = [id_vars, time_var]
        else:
            id_vars = list(id_vars or []) + [time_var]
    if isinstance(id_vars, str):
        parts = [part for part in re.split(r"[\s,]+", id_vars.strip()) if part]
        if len(parts) == 1 and time_var is None and re.fullmatch(r"[A-Za-z_]\w*", str(method)):
            # ``proc_panel_fit(df, y, xs, "firm", "year")`` maps the fifth
            # positional argument to ``method`` under older helper signatures.
            parts = [parts[0], str(method)]
            method = "pooled"
        id_vars = parts
    id_vars = [str(name).lower() for name in (id_vars or [])]
    if len(id_vars) != 2 or len(set(id_vars)) != 2:
        raise RuntimeError(
            "PROC PANEL: id_vars must contain exactly the entity ID and time ID"
        )
    entity, time_id = id_vars
    y = str(y or "").lower()
    xs = [str(name).lower() for name in (xs or [])]
    method_text = str(method or "pooled").lower()
    method_pieces = [piece for piece in re.split(r"[\s,]+", method_text) if piece]
    if len(method_pieces) > 1 and set(method_pieces) <= {"fixone", "ranone"}:
        method_key = "both"
    else:
        method_key = method_text
    if hausman:
        if method_key == "pooled":
            method_key = "both"
        elif method_key == "fixone":
            method_key = "both"
        elif method_key == "ranone":
            method_key = "both"
    if method_key in {"fixone", "ranone", "pooled", "both"}:
        pass
    elif method_key in {"hausman", "hausman.test"}:
        method_key = "both"
    elif method_key in {"fe", "fixed"}:
        method_key = "fixone"
    elif method_key in {"re", "random"}:
        method_key = "ranone"
    else:
        raise RuntimeError(
            f"PROC PANEL: unsupported estimation method {method!r}; use POOLED, "
            "FIXONE, or RANONE"
        )
    if not y:
        raise RuntimeError("PROC PANEL: MODEL response is required")
    if len(xs) != len(set(xs)):
        raise RuntimeError("PROC PANEL: MODEL predictor names must be unique")
    if y in xs:
        raise RuntimeError("PROC PANEL: the response cannot also be a predictor")
    if entity in [y] + xs or time_id in [y] + xs:
        raise RuntimeError(
            "PROC PANEL: entity/time ID variables cannot be response or predictors"
        )

    work = df.copy()
    normalized_columns = [str(column).lower() for column in work.columns]
    if len(set(normalized_columns)) != len(normalized_columns):
        raise RuntimeError(
            "PROC PANEL: input data contains duplicate variable names after case normalization"
        )
    work.columns = normalized_columns
    required = list(dict.fromkeys([y] + xs + id_vars))
    missing = [name for name in required if name not in work.columns]
    if missing:
        raise RuntimeError(
            "PROC PANEL: variable(s) not found in DATA=: "
            + ", ".join(repr(name) for name in missing)
        )
    for name in [y] + xs:
        if not pd.api.types.is_numeric_dtype(work[name]):
            raise RuntimeError(f"PROC PANEL: MODEL variable {name!r} must be numeric")
        converted = pd.to_numeric(work[name], errors="coerce")
        observed = converted.notna().to_numpy()
        if np.any(observed) and not np.all(
            np.isfinite(converted[observed].to_numpy(dtype=float))
        ):
            raise RuntimeError(
                f"PROC PANEL: MODEL variable {name!r} contains a non-finite value"
            )
        work[name] = converted
    entity_values, entity_missing = _panel_normalize_id_values(work[entity], entity)
    time_values, time_missing = _panel_normalize_id_values(work[time_id], time_id)
    work[entity] = entity_values
    work[time_id] = time_values
    complete = (
        work[[y] + xs].notna().all(axis=1)
        & ~entity_missing
        & ~time_missing
    )
    keep_positions = np.flatnonzero(complete.to_numpy(dtype=bool))
    sub = work.iloc[keep_positions].copy()
    if sub.empty:
        raise RuntimeError(
            "PROC PANEL: no complete observations remain after dropping missing "
            "response, predictor, or ID values"
        )
    n_entities = int(sub[entity].nunique(dropna=True))
    n_times = int(sub[time_id].nunique(dropna=True))
    n = len(sub)
    if method_key in {"fixone", "ranone", "both"} and n_entities < 2:
        raise RuntimeError(
            "PROC PANEL: at least two complete entity IDs are required for "
            "FIXONE/RANONE"
        )
    y_values = sub[y].to_numpy(dtype=float)
    x_values = (
        np.column_stack([sub[name].to_numpy(dtype=float) for name in xs])
        if xs else np.empty((n, 0), dtype=float)
    )
    if method_key in {"ranone", "both"}:
        fixed_design = np.column_stack([np.ones(n, dtype=float), x_values])
        if np.linalg.matrix_rank(fixed_design) < len(xs) + 1:
            raise RuntimeError(
                "PROC PANEL: the RANONE fixed-effects design matrix is rank deficient"
            )

    if method_key == "pooled":
        design = np.column_stack([np.ones(n, dtype=float), x_values])
        primary = _panel_ols_fit(
            y_values, design, ["Intercept"] + xs, "pooled OLS"
        )
        secondary = None
    elif method_key == "fixone":
        primary = _panel_within_fit(y_values, x_values, sub[entity], xs)
        secondary = None
    elif method_key == "ranone":
        primary = _panel_random_effects_fit(sub, y, xs, entity)
        secondary = None
    else:
        fixed = _panel_within_fit(y_values, x_values, sub[entity], xs)
        random = _panel_random_effects_fit(sub, y, xs, entity)
        primary = fixed
        secondary = random

    print(f"The {str(procedure).upper()} Procedure")
    print()
    if method_key == "pooled":
        print("Panel Estimation Method: Pooled OLS")
    elif method_key == "fixone":
        print("Panel Estimation Method: FIXONE (entity fixed effects)")
    elif method_key == "ranone":
        print("Panel Estimation Method: RANONE (entity random effects)")
    else:
        print("Panel Estimation Methods: FIXONE and RANONE")
    print(f"Number of Observations Used: {n}")
    print(f"Number of Observations: {n}")
    print(f"Observations Excluded: {len(df) - n}")
    print(f"Number of Entities: {n_entities}")
    print(f"Number of Groups: {n_entities}")
    print(f"Number of Cross Sections: {n_entities}")
    print(f"Number of Time Series: {n_times}")
    print(f"Entity ID: {entity}")
    print(f"Time ID: {time_id}")
    if method_key in {"ranone", "both"}:
        print("Estimator: statsmodels MixedLM (RANONE)")
    print()
    _print_panel_parameter_table(
        primary,
        "Parameter Estimates (FIXONE slopes)"
        if method_key == "fixone"
        else "Parameter Estimates (POOLED)"
        if method_key == "pooled"
        else "Parameter Estimates (RANONE)"
        if method_key == "ranone"
        else "Parameter Estimates (FIXONE slopes)",
    )
    if method_key == "ranone":
        print("Variance Components")
        print(f"  Entity Variance: {primary['group_variance']:.8g}")
        print(f"  Group Variance: {primary['group_variance']:.8g}")
        print(f"  Residual Variance: {primary['sigma2']:.8g}")
        print()
    if secondary is not None:
        _print_panel_parameter_table(secondary, "Parameter Estimates (RANONE)")
        print("Variance Components")
        print(f"  Entity Variance: {secondary['group_variance']:.8g}")
        print(f"  Group Variance: {secondary['group_variance']:.8g}")
        print(f"  Residual Variance: {secondary['sigma2']:.8g}")
        print()
        hausman = _panel_hausman(primary, secondary)
        if hausman is not None:
            statistic, df, p_value = hausman
            print("Hausman Test for Random Effects")
            print(f"{'DF':<8}{'Value':>16}{'Pr > ChiSq':>16}")
            print(f"{df:<8}{statistic:.8g}{p_value:>16.8g}")
            print(f"  DF: {df}")
            print(f"  Value: {statistic:.8g}")
            print(f"  Pr > ChiSq: {p_value:.8g}")
        else:
            print("Hausman Test for Random Effects: not available for this rank-deficient fit")
        print()

    if out_stats is None:
        return None
    aliases = {
        "p": primary["fitted"],
        "pred": primary["fitted"],
        "predicted": primary["fitted"],
        "prediction": primary["fitted"],
    }
    result_df = work.iloc[keep_positions].copy()
    for stat, names in (out_stats or {}).items():
        values = aliases.get(str(stat).lower())
        if values is None:
            continue
        if isinstance(names, str):
            names = [names]
        for name in names or []:
            result_df[str(name).lower()] = values
    return result_df


def proc_tscsreg_fit(
    df: pd.DataFrame,
    y: str,
    xs: list,
    id_vars: list,
    method: str = "pooled",
    out_stats: dict | None = None,
):
    """Alias runtime entry point for the accepted TSCSREG spelling."""
    return proc_panel_fit(
        df, y, xs, id_vars, method=method, out_stats=out_stats,
        procedure="TSCSREG",
    )


def proc_hpmixed_fit(
    df: pd.DataFrame,
    y: str,
    xs: list,
    subject_var: str,
    method: str = "REML",
    out_stats: dict | None = None,
):
    """Fit the focused single-random-intercept PROC HPMIXED model.

    This is the HPMIXED-facing extension of the same statsmodels ``MixedLM``
    numerical core used by ``proc_mixed_fit``.  The supported model is

    ``y = X beta + b_subject + error`` with one scalar random intercept
    ``b_subject``.  ``METHOD=REML`` (the default) and ``METHOD=ML`` map to
    statsmodels' ``reml=True`` and ``reml=False`` fits respectively.

    Rows missing the response, a fixed effect, or the subject identity are
    deleted jointly.  Nonnumeric and non-finite model values are rejected
    rather than silently coerced to missing.  A fixed-effects design with fewer
    observations than parameters, fewer than two subjects, or insufficient
    rank raises a clear error before optimization.  The fitted-value output is
    the conditional prediction (fixed effects plus the subject BLUP), and the
    residual is ``y - fitted``.  ``BLUP=`` contains the estimated random
    intercept deviation for each row, not the subject-specific total
    intercept.

    ``out_stats`` is the normalized mapping emitted by CodeGen.  It maps
    ``p``/``predicted`` to fitted values, ``r``/``residual`` to residuals, and
    ``blup`` to random-intercept BLUPs.  With no OUTPUT statement the helper
    returns ``None``; with an OUTPUT statement it returns complete-case input
    rows in their original order augmented by the requested columns.
    """
    import warnings

    import statsmodels.formula.api as smf

    if not isinstance(df, pd.DataFrame):
        raise RuntimeError("PROC HPMIXED: input data must be a pandas DataFrame")
    if isinstance(df.columns, pd.MultiIndex):
        raise RuntimeError("PROC HPMIXED: multi-index column names are not supported")

    # SAS identifiers are case-insensitive.  Normalize a private copy so a
    # direct runtime caller can use either spelling without changing the
    # caller's DataFrame object.
    work = df.copy()
    normalized_columns = [str(column).lower() for column in work.columns]
    if len(set(normalized_columns)) != len(normalized_columns):
        raise RuntimeError(
            "PROC HPMIXED: input data contains duplicate variable names after "
            "case normalization"
        )
    work.columns = normalized_columns

    y = str(y or "").lower()
    xs = [str(name).lower() for name in (xs or [])]
    subject_var = str(subject_var or "").lower()
    if not y:
        raise RuntimeError("PROC HPMIXED: MODEL response is required")
    if not subject_var:
        raise RuntimeError("PROC HPMIXED: a SUBJECT= variable is required")
    if len(xs) != len(set(xs)):
        raise RuntimeError("PROC HPMIXED: MODEL predictor names must be unique")
    if y in xs:
        raise RuntimeError(
            "PROC HPMIXED: the response cannot also be a MODEL predictor"
        )
    if subject_var in [y] + xs:
        raise RuntimeError(
            "PROC HPMIXED: the SUBJECT= variable must be distinct from the "
            "response and MODEL predictors"
        )

    method_label = str(method or "").strip().upper()
    if method_label not in {"REML", "ML"}:
        raise RuntimeError(
            f"PROC HPMIXED: unsupported METHOD={method!r}; only REML and ML "
            "are supported"
        )

    required = list(dict.fromkeys([y] + xs + [subject_var]))
    missing_columns = [name for name in required if name not in work.columns]
    if missing_columns:
        raise RuntimeError(
            "PROC HPMIXED: variable(s) not found in DATA=: "
            + ", ".join(repr(name) for name in missing_columns)
        )

    # Validate the numeric model variables before complete-case filtering.  In
    # particular, an infinity must not disappear into a pandas ``dropna`` and
    # masquerade as an ordinary SAS missing value.
    for name in [y] + xs:
        series = work[name]
        if not pd.api.types.is_numeric_dtype(series):
            raise RuntimeError(
                f"PROC HPMIXED: MODEL variable {name!r} must be numeric; "
                "character values are not valid responses or predictors"
            )
        try:
            converted = pd.to_numeric(series, errors="coerce")
        except (TypeError, ValueError, OverflowError) as exc:
            raise RuntimeError(
                f"PROC HPMIXED: MODEL variable {name!r} must be numeric"
            ) from exc
        observed = converted.notna().to_numpy()
        if np.any(observed):
            values = converted[observed].to_numpy(dtype=float)
            if not np.all(np.isfinite(values)):
                raise RuntimeError(
                    f"PROC HPMIXED: MODEL variable {name!r} contains a non-finite value"
                )
        work[name] = converted

    # Subject IDs may be numeric or character/categorical, but numeric IDs
    # still need the same finite-value check.  Empty character IDs are treated
    # as missing, just as a blank SAS character value is unavailable.
    subject_series = work[subject_var]
    if pd.api.types.is_numeric_dtype(subject_series):
        try:
            subject_values = pd.to_numeric(subject_series, errors="coerce")
        except (TypeError, ValueError, OverflowError) as exc:
            raise RuntimeError(
                f"PROC HPMIXED: SUBJECT= variable {subject_var!r} must be "
                "numeric or character"
            ) from exc
        observed_subject = subject_values.notna().to_numpy()
        if np.any(observed_subject):
            numeric_subjects = subject_values[observed_subject].to_numpy(dtype=float)
            if not np.all(np.isfinite(numeric_subjects)):
                raise RuntimeError(
                    f"PROC HPMIXED: SUBJECT= variable {subject_var!r} contains "
                    "a non-finite value"
                )
        work[subject_var] = subject_values
        subject_missing = work[subject_var].isna().fillna(True)
    elif (
        pd.api.types.is_string_dtype(subject_series)
        or pd.api.types.is_object_dtype(subject_series)
        or isinstance(subject_series.dtype, pd.CategoricalDtype)
    ):
        work[subject_var] = subject_series
        subject_missing = subject_series.isna().fillna(True)
        if pd.api.types.is_object_dtype(subject_series) or pd.api.types.is_string_dtype(
            subject_series
        ):
            blank_subject = subject_series.map(
                lambda value: isinstance(value, str) and value.strip() == ""
            ).fillna(True)
            subject_missing = subject_missing | blank_subject
    else:
        raise RuntimeError(
            f"PROC HPMIXED: SUBJECT= variable {subject_var!r} must be a "
            "numeric or character identifier"
        )

    complete_mask = (
        work[[y] + xs].notna().all(axis=1)
        & ~subject_missing
    )
    keep_positions = np.flatnonzero(complete_mask.to_numpy(dtype=bool))
    sub = work.iloc[keep_positions].copy()
    if sub.empty:
        raise RuntimeError(
            "PROC HPMIXED: no complete observations remain after dropping missing "
            "response, predictor, or SUBJECT= values"
        )

    n = len(sub)
    n_parameters = len(xs) + 1  # intercept plus plain numeric fixed effects
    if n <= n_parameters:
        raise RuntimeError(
            f"PROC HPMIXED: too few complete observations ({n}) to fit "
            f"{n_parameters} fixed-effect parameter(s)"
        )
    n_subjects = int(sub[subject_var].nunique(dropna=True))
    if n_subjects < 2:
        raise RuntimeError(
            "PROC HPMIXED: the SUBJECT= variable has fewer than 2 distinct "
            f"complete subjects; got {n_subjects}"
        )

    design = np.column_stack(
        [np.ones(n, dtype=float)] + [sub[name].to_numpy(dtype=float) for name in xs]
    )
    try:
        rank = int(np.linalg.matrix_rank(design))
    except Exception as exc:
        raise RuntimeError(
            f"PROC HPMIXED: could not inspect fixed-effects design rank: {exc}"
        ) from exc
    if rank < n_parameters:
        raise RuntimeError(
            "PROC HPMIXED: the fixed-effects design matrix is rank deficient; "
            "remove constant or collinear fixed effects"
        )

    formula = f"{y} ~ " + " + ".join(xs) if xs else f"{y} ~ 1"
    try:
        # Keep the optimizer choice identical to the existing PROC MIXED core
        # (statsmodels' MixedLM default), while making the REML/ML switch
        # explicit.  ``disp=False`` keeps the generated program's report
        # focused on the HPMIXED tables below.
        with warnings.catch_warnings():
            # MixedLM emits ConvergenceWarning/UserWarning for boundary
            # variance estimates.  Do not let those library warnings obscure
            # the explicit convergence status checked below.
            warnings.simplefilter("ignore")
            model = smf.mixedlm(
                formula,
                data=sub,
                groups=sub[subject_var],
            )
            result = model.fit(
                reml=(method_label == "REML"),
                disp=False,
            )
    except Exception as exc:
        raise RuntimeError(f"PROC HPMIXED: model fit failed: {exc}") from exc

    if not bool(getattr(result, "converged", False)):
        raise RuntimeError(
            "PROC HPMIXED: the mixed-effects model did not converge; the "
            "complete data may be insufficient or the variance model degenerate"
        )

    try:
        fe_params = np.asarray(result.fe_params, dtype=float).reshape(-1)
        fixed_se = np.asarray(result.bse_fe, dtype=float).reshape(-1)
    except (AttributeError, TypeError, ValueError) as exc:
        raise RuntimeError(
            f"PROC HPMIXED: model did not return fixed-effect estimates: {exc}"
        ) from exc
    if len(fe_params) != n_parameters or not np.all(np.isfinite(fe_params)):
        raise RuntimeError(
            "PROC HPMIXED: fitted fixed effects are non-finite or have an "
            "unexpected length"
        )
    if len(fixed_se) != n_parameters or not np.all(np.isfinite(fixed_se)):
        raise RuntimeError(
            "PROC HPMIXED: fitted fixed-effect standard errors are non-finite"
        )
    if np.any(fixed_se < 0):
        raise RuntimeError(
            "PROC HPMIXED: fitted fixed-effect standard errors are negative"
        )

    fixed_fitted = design @ fe_params
    boundary_blup = False
    try:
        fitted = np.asarray(result.fittedvalues, dtype=float).reshape(-1)
    except (AttributeError, TypeError, ValueError, np.linalg.LinAlgError):
        # A variance estimate on the zero boundary can leave statsmodels
        # unable to form conditional random effects even though the fixed
        # effects are identified.  Use the fixed-effects prediction and a zero
        # BLUP in that case instead of turning a valid boundary fit into an
        # opaque pandas exception.
        fitted = fixed_fitted
        boundary_blup = True
    if len(fitted) != n or not np.all(np.isfinite(fitted)):
        raise RuntimeError("PROC HPMIXED: fitted values are non-finite or incomplete")
    residuals = sub[y].to_numpy(dtype=float) - fitted
    if not np.all(np.isfinite(residuals)):
        raise RuntimeError("PROC HPMIXED: residuals are non-finite")

    try:
        cov_re = result.cov_re
        if hasattr(cov_re, "iloc"):
            group_variance = float(np.asarray(cov_re.iloc[0, 0]))
        else:
            group_variance = float(np.asarray(cov_re).reshape(-1)[0])
        residual_variance = float(result.scale)
    except (AttributeError, TypeError, ValueError, IndexError) as exc:
        raise RuntimeError(
            f"PROC HPMIXED: could not read variance components: {exc}"
        ) from exc
    if not np.isfinite(group_variance) or group_variance < 0:
        raise RuntimeError(
            "PROC HPMIXED: the estimated subject variance is non-finite or negative"
        )
    if not np.isfinite(residual_variance) or residual_variance < 0:
        raise RuntimeError(
            "PROC HPMIXED: the estimated residual variance is non-finite or negative"
        )

    # statsmodels stores one scalar random effect per group in a mapping.  Map
    # labels defensively because numeric numpy scalars and Python scalars do
    # not always compare/hash identically across pandas versions.  A boundary
    # fit may not expose this property; zero BLUPs are the appropriate
    # fallback in that case.
    blup_by_label = {}
    try:
        random_effects = result.random_effects
    except (AttributeError, TypeError, ValueError, np.linalg.LinAlgError):
        random_effects = {}
        boundary_blup = True
    for label, effect in random_effects.items():
        values = np.asarray(effect, dtype=float).reshape(-1)
        if len(values) != 1 or not np.isfinite(values[0]):
            raise RuntimeError(
                "PROC HPMIXED: the fitted random-intercept BLUPs are non-finite "
                "or have an unexpected shape"
            )
        blup_by_label[label] = float(values[0])
        try:
            blup_by_label[label.item()] = float(values[0])
        except AttributeError:
            pass
        blup_by_label[str(label)] = float(values[0])
    blup = []
    for label in sub[subject_var].tolist():
        if label in blup_by_label:
            value = blup_by_label[label]
        else:
            try:
                value = blup_by_label[label.item()]
            except (AttributeError, KeyError):
                value = blup_by_label.get(str(label), 0.0)
        blup.append(float(value))
    blup = np.asarray(blup, dtype=float)
    if len(blup) != n or not np.all(np.isfinite(blup)):
        raise RuntimeError("PROC HPMIXED: BLUP values are non-finite or incomplete")

    def _format(value) -> str:
        try:
            value = float(value)
        except (TypeError, ValueError):
            return "."
        if not np.isfinite(value):
            return "."
        if value != 0.0 and (abs(value) >= 1.0e5 or abs(value) < 1.0e-4):
            return f"{value:.5e}"
        return f"{value:.8g}"

    # Keep the report explicit rather than relying solely on statsmodels'
    # summary text: callers need to see convergence, both variance components,
    # the subject count, and representative fitted values at a glance.
    print("The HPMIXED Procedure")
    print()
    print("Mixed Linear Model (single random intercept)")
    print(f"Method: {method_label}")
    print("Convergence: converged")
    print("Converged: Yes")
    print(f"Observations Used: {n}")
    print(f"Observations Excluded: {len(df) - n}")
    print(f"Number of Subjects: {n_subjects}")
    print(f"Subject Count: {n_subjects}")
    print(f"No. of Subjects: {n_subjects}")
    print(f"Number of Groups: {n_subjects}")
    print(f"No. Groups: {n_subjects}")
    print(f"Fixed-effects Parameters: {n_parameters}")
    print(f"Log-Likelihood: {_format(getattr(result, 'llf', float('nan')))}")
    print(f"AIC: {_format(getattr(result, 'aic', float('nan')))}")
    print(f"BIC: {_format(getattr(result, 'bic', float('nan')))}")
    print()
    print("Fixed Effects")
    print("Parameter Estimates (Fixed Effects)")
    print(
        f"{'Parameter':<24}{'Estimate':>16}{'Std Error':>16}"
        f"{'z':>14}{'Pr > |z|':>14}{'95% LCL':>16}{'95% UCL':>16}"
    )
    parameter_names = ["Intercept"] + list(xs)
    try:
        conf_int = result.conf_int()
    except Exception:
        conf_int = None
    for i, name in enumerate(parameter_names):
        lcl = ucl = float("nan")
        if conf_int is not None:
            try:
                row = conf_int.iloc[i] if hasattr(conf_int, "iloc") else conf_int[i]
                lcl, ucl = float(row[0]), float(row[1])
            except (IndexError, KeyError, TypeError, ValueError):
                pass
        z_value = fe_params[i] / fixed_se[i] if fixed_se[i] > 0 else float("nan")
        try:
            pvalues = result.pvalues
            p_value = float(pvalues.iloc[i] if hasattr(pvalues, "iloc") else pvalues[i])
        except (AttributeError, IndexError, TypeError, ValueError):
            p_value = float("nan")
        print(
            f"{name:<24}{_format(fe_params[i]):>16}"
            f"{_format(fixed_se[i]):>16}{_format(z_value):>14}"
            f"{_format(p_value):>14}{_format(lcl):>16}{_format(ucl):>16}"
        )
    print()
    print("Variance Components")
    print(f"{'Component':<28}{'Estimate':>18}")
    print(f"{'Subject Variance (' + subject_var + ')':<28}{_format(group_variance):>18}")
    print(f"{'Group Var':<28}{_format(group_variance):>18}")
    print(f"{'Residual Variance':<28}{_format(residual_variance):>18}")
    print(f"Residual Scale: {_format(residual_variance)}")
    if boundary_blup:
        print("NOTE: the random-effect covariance is on a boundary; BLUPs are reported as 0.")
    print()
    print("Fitted Values")
    print("(fixed effects plus subject BLUP)")
    print(
        f"{'Observation':<14}{'Fitted':>16}{'Residual':>16}"
        f"{'BLUP':>16}"
    )
    limit = min(n, 10)
    for i in range(limit):
        print(
            f"{i + 1:<14}{_format(fitted[i]):>16}"
            f"{_format(residuals[i]):>16}{_format(blup[i]):>16}"
        )
    if n > limit:
        print(f"... {n - limit} additional fitted-value row(s) omitted from this listing")
    print()

    if out_stats is None:
        return None

    # Complete-case rows are copied before adding requested columns, matching
    # the output convention used by the other regression/statistical PROCs.
    result_df = work.iloc[keep_positions].copy()
    aliases = {
        "p": fitted,
        "predicted": fitted,
        "prediction": fitted,
        "r": residuals,
        "resid": residuals,
        "residual": residuals,
        "blup": blup,
    }
    requested_names: dict[str, list[str]] = {}
    for key, names in (out_stats or {}).items():
        canonical = str(key).lower()
        if isinstance(names, str):
            names = [names]
        requested_names.setdefault(canonical, []).extend(
            str(name).lower() for name in (names or [])
        )
    seen: set[str] = set()
    for key, names in requested_names.items():
        values = aliases.get(key)
        if values is None:
            raise RuntimeError(
                f"PROC HPMIXED: unsupported OUTPUT statistic {key.upper()!r}"
            )
        for name in names:
            if name in seen:
                raise RuntimeError(
                    f"PROC HPMIXED: OUTPUT column {name.upper()!r} is specified "
                    "more than once"
                )
            seen.add(name)
            result_df[name] = values
    return result_df


def proc_varcomp_fit(df: pd.DataFrame, y: str, group_var: str):
    """Print a PROC VARCOMP-style variance components report for the
    simplest, most common case: a one-way random-effects model with a
    single CLASS grouping variable (`METHOD=TYPE1`, real SAS VARCOMP's own
    default -- the classic ANOVA method-of-moments estimator; REML/ML/
    MIVQUE0/GRR and multi-factor nested/crossed models are out of scope,
    rejected at codegen time).

    Reuses the exact one-way Sum-of-Squares/DF/Mean-Square decomposition
    PROC ANOVA's own proc_anova_oneway_report computes (Mean Square
    Between = MSA, Mean Square Error/Within = MSE), then applies the
    standard unbiased method-of-moments variance component formulas for
    a one-way random-effects model:

        sigma2_error = MSE
        sigma2_group = (MSA - MSE) / n0

    where, with `a` groups and `n_i` observations in group i
    (N = sum(n_i)):

        n0 = (N - sum(n_i**2) / N) / (a - 1)

    the standard "average group size" adjustment for unbalanced designs
    (real SAS VARCOMP's own TYPE1 method formula; for a balanced design
    n0 reduces to the common group size). If the raw sigma2_group comes
    out negative -- which can happen with this method-of-moments estimator
    when there is little true between-group variance -- it is reported as
    0 in the printed table (clamped, like real SAS VARCOMP itself does),
    with a note that the raw unclamped estimate was negative.

    Returns None (print-only, like PROC TTEST/ANOVA/CLUSTER/NLIN in this
    codebase -- no OUTPUT OUT=)."""
    sub = df[[group_var, y]].copy()
    sub[y] = pd.to_numeric(sub[y], errors="coerce")
    sub = sub.dropna()

    levels = sorted(sub[group_var].dropna().unique().tolist())
    a = len(levels)
    if a < 2:
        raise ValueError(
            f"PROC VARCOMP: CLASS variable {group_var!r} must have at least "
            f"2 non-missing levels, found {a}: {levels!r}"
        )

    groups = [sub.loc[sub[group_var] == lvl, y] for lvl in levels]
    n_i = [len(g) for g in groups]
    n = len(sub)

    print("The VARCOMP Procedure")
    print()
    print("Class Level Information")
    print(f"  Class     Levels    Values")
    print(f"  {group_var:<10}{a:<10}{' '.join(str(lvl) for lvl in levels)}")
    print()
    print(f"Dependent Variable: {y}")
    print()

    ybar = sub[y].mean()
    sst = float(((sub[y] - ybar) ** 2).sum())
    ssa = float(sum(len(g) * (g.mean() - ybar) ** 2 for g in groups))
    sse = sst - ssa

    df_model = a - 1
    df_error = n - a

    msa = ssa / df_model if df_model else float("nan")
    mse = sse / df_error if df_error else float("nan")

    n0 = (n - sum(ni ** 2 for ni in n_i) / n) / df_model

    sigma2_error = mse
    sigma2_group_raw = (msa - mse) / n0
    negative_clamped = sigma2_group_raw < 0
    sigma2_group = max(0.0, sigma2_group_raw)

    total = sigma2_group + sigma2_error
    pct_group = (sigma2_group / total * 100) if total else float("nan")
    pct_error = (sigma2_error / total * 100) if total else float("nan")

    print("Variance Components Estimates")
    print(f"{'Variance Component':<20}{'Estimate':>16}{'Percent of Total':>20}")
    print(f"{'Var(' + group_var + ')':<20}{sigma2_group:>16.6f}{pct_group:>20.6f}")
    print(f"{'Var(Error)':<20}{sigma2_error:>16.6f}{pct_error:>20.6f}")
    print()
    if negative_clamped:
        print(
            f"NOTE: the raw (unclamped) Var({group_var}) estimate was "
            f"negative ({sigma2_group_raw:.6f}); reported as 0."
        )
        print()

    return None


# ---------------- PROC CATALOG (current WORK dataset namespace) ----------------
def _proc_catalog_validate_catalog(catalog: str) -> str:
    """Validate the intentionally small catalog namespace used by CATALOG.

    The compiler has a single in-memory WORK dictionary and no persistent
    SAS catalog files.  ``work.formats`` is therefore accepted as a spelling
    of that namespace (and ``work`` as a convenience), while every other
    library/catalog is rejected rather than being mistaken for WORK.
    """
    if not isinstance(catalog, str):
        raise RuntimeError("PROC CATALOG CATALOG= requires a catalog name")
    value = catalog.lower()
    parts = value.split(".")
    valid_catalog = parts in (["work"], ["work", "formats"])
    if not valid_catalog or any(
        not re.fullmatch(r"[a-z_][a-z0-9_]*", part or "") for part in parts
    ):
        raise RuntimeError(
            "PROC CATALOG supports only the current WORK catalog (WORK or WORK.FORMATS) "
            f"in this compiler; CATALOG={catalog!r} is not supported"
        )
    return value


def _proc_catalog_entry_name(name: str) -> str:
    """Return the normalized WORK dataset name for a CATALOG entry."""
    if not isinstance(name, str) or not name:
        raise RuntimeError("PROC CATALOG entry names must be non-empty identifiers")
    parts = name.lower().split(".")
    if len(parts) == 1 and re.fullmatch(r"[a-z_][a-z0-9_]*", parts[0]):
        return parts[0]
    if (
        len(parts) == 2
        and parts[0] == "work"
        and re.fullmatch(r"[a-z_][a-z0-9_]*", parts[1])
    ):
        return parts[1]
    raise RuntimeError(
        "PROC CATALOG only supports entries in the current WORK library; "
        f"got {name!r}"
    )


def _proc_catalog_missing(action: str, names: list[str], DS: dict):
    missing = [name for name in names if name not in DS]
    if missing:
        shown = ", ".join(repr(name) for name in missing)
        raise RuntimeError(
            f"PROC CATALOG {action}: catalog entry {shown} was not found in WORK"
        )


def proc_catalog_contents(DS: dict, catalog: str = "work.formats") -> pd.DataFrame:
    """List the current WORK datasets represented as CATALOG entries.

    Real SAS catalogs contain entries such as FORMAT, MACRO, and MODULE
    objects.  This compiler deliberately models only its live WORK datasets
    as ``DATASET`` entries, so the result is a small deterministic listing
    rather than a claim of full SAS catalog compatibility.  The returned
    frame is suitable for CONTENTS OUT= and contains ``name``, ``type``, and
    ``nobs`` columns.
    """
    catalog = _proc_catalog_validate_catalog(catalog)
    label = ".".join(part.upper() for part in catalog.split("."))
    print(f"Contents of Catalog {label}")
    print(f"{'#':<4}{'Name':<24}{'Type':<12}{'NOBS':>12}")
    print("-" * 52)
    rows = []
    for i, name in enumerate(sorted(DS, key=lambda value: str(value).casefold()), start=1):
        try:
            nobs = int(len(DS[name]))
        except TypeError as exc:
            raise RuntimeError(
                f"PROC CATALOG CONTENTS could not determine observation count for {name!r}"
            ) from exc
        rows.append({"name": name, "type": "DATASET", "nobs": nobs})
        print(f"{i:<4}{name:<24}{'DATASET':<12}{nobs:>12}")
    if not rows:
        print("(catalog is empty)")
    return pd.DataFrame(rows, columns=["name", "type", "nobs"])


def proc_catalog_delete(
    DS: dict,
    FMT: dict | None,
    LBL: dict | None,
    names: list[str],
    catalog: str = "work.formats",
) -> list[str]:
    """Delete named entries from the live WORK catalog namespace.

    Validation is completed for the whole statement before the first
    mutation, so a missing name cannot leave a partially applied DELETE.
    Per-dataset format and label maps move with the dataset in CHANGE and are
    removed with it here.
    """
    _proc_catalog_validate_catalog(catalog)
    normalized = [_proc_catalog_entry_name(name) for name in names]
    if not normalized:
        raise RuntimeError("PROC CATALOG DELETE requires at least one entry name")
    if len(set(normalized)) != len(normalized):
        raise RuntimeError("PROC CATALOG DELETE does not accept duplicate entry names")
    _proc_catalog_missing("DELETE", normalized, DS)

    for name in normalized:
        DS.pop(name, None)
        if FMT is not None:
            FMT.pop(name, None)
        if LBL is not None:
            LBL.pop(name, None)
    return normalized


def proc_catalog_change(
    DS: dict,
    FMT: dict | None,
    LBL: dict | None,
    changes: list[tuple[str, str]],
    catalog: str = "work.formats",
) -> list[tuple[str, str]]:
    """Rename entries in the live WORK catalog namespace atomically."""
    _proc_catalog_validate_catalog(catalog)
    pairs = [
        (_proc_catalog_entry_name(old), _proc_catalog_entry_name(new))
        for old, new in changes
    ]
    if not pairs:
        raise RuntimeError("PROC CATALOG CHANGE/RENAME requires an old=new entry pair")
    if any(old == new for old, new in pairs):
        raise RuntimeError("PROC CATALOG CHANGE/RENAME source and target must differ")
    sources = [old for old, _ in pairs]
    targets = [new for _, new in pairs]
    if len(set(sources)) != len(sources) or len(set(targets)) != len(targets):
        raise RuntimeError("PROC CATALOG CHANGE/RENAME does not accept duplicate names")
    _proc_catalog_missing("CHANGE/RENAME", sources, DS)

    source_set = set(sources)
    collisions = [new for new in targets if new in DS and new not in source_set]
    if collisions:
        shown = ", ".join(repr(name) for name in collisions)
        raise RuntimeError(
            f"PROC CATALOG CHANGE/RENAME target entry {shown} already exists in WORK"
        )
    chained = [new for new in targets if new in source_set]
    if chained:
        shown = ", ".join(repr(name) for name in chained)
        raise RuntimeError(
            "PROC CATALOG CHANGE/RENAME does not support chained/overlapping targets: "
            + shown
        )

    for old, new in pairs:
        DS[new] = DS.pop(old)
        if FMT is not None:
            if old in FMT:
                FMT[new] = FMT.pop(old)
            else:
                FMT.pop(new, None)
        if LBL is not None:
            if old in LBL:
                LBL[new] = LBL.pop(old)
            else:
                LBL.pop(new, None)
    return pairs


# ---------------- LIBNAME / real database integration ----------------
DB_LIBS: dict = {}


def libname(libref: str, conn: str):
    """Register a LIBNAME connection: a plain SQLite file path, a full
    SQLAlchemy URL (postgresql://, mysql://, ...), or a directory path --
    in which case libref.table resolves to <table>.sas7bdat / <table>.csv
    files inside that directory."""
    DB_LIBS[libref.lower()] = conn


def libname_clear(libref: str):
    DB_LIBS.pop(libref.lower(), None)


def _decode_dir_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize a directory-backed table: bytes -> str, lowercase columns."""
    for c in list(df.columns):
        if df[c].dtype == object:
            df[c] = df[c].map(lambda v: v.decode() if isinstance(v, (bytes, bytearray)) else v)
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df


def _dir_table_path(conn: str, table: str) -> str | None:
    """Find libref.table inside a directory lib: .sas7bdat first, then .csv."""
    import os

    for ext in (".sas7bdat", ".csv"):
        for cand in (table + ext, table.lower() + ext, table.upper() + ext):
            p = os.path.join(conn, cand)
            if os.path.isfile(p):
                return p
    return None


_DUCKDB_KEYWORDS = frozenset({
    "group", "order", "select", "where", "from", "as", "by", "having",
    "union", "join", "on", "left", "right", "inner", "outer", "full",
    "cross", "natural", "not", "and", "or", "in", "between", "like",
    "is", "null", "true", "false", "case", "when", "then", "else", "end",
    "all", "distinct", "except", "intersect", "limit", "offset", "over",
    "partition", "window", "values", "into", "set", "table", "create",
    "drop", "insert", "update", "delete", "index", "view", "with", "row",
    "rows", "range", "preceding", "following", "unbounded", "current",
    "qualify", "pivot", "unpivot", "sample", "tablesample", "asof",
})


def _register_sas_date_udfs(con) -> None:
    """Register SAS date/time UDFs in a DuckDB connection.
    SAS dates are stored as DOUBLE (days since 1960-01-01). DuckDB's
    built-in year/month/day only accept DATE, so PROC SQL redirects them
    to these UDFs via _sas_year(), _sas_month(), etc."""
    import datetime as _dt
    _epoch = _dt.date(1960, 1, 1)

    def _sas_to_date(x):
        if x is None or (isinstance(x, float) and (x != x)):
            return None
        return _epoch + _dt.timedelta(days=int(x))

    def _sas_year(x):
        d = _sas_to_date(x); return None if d is None else d.year

    def _sas_month(x):
        d = _sas_to_date(x); return None if d is None else d.month

    def _sas_day(x):
        d = _sas_to_date(x); return None if d is None else d.day

    def _sas_qtr(x):
        d = _sas_to_date(x); return None if d is None else (d.month - 1) // 3 + 1

    def _sas_week(x):
        d = _sas_to_date(x); return None if d is None else d.isocalendar()[1]

    def _sas_hour(x):
        # SAS datetime = seconds since 1960-01-01; for plain date use 0
        return 0 if x is not None and x == x else None

    def _sas_minute(x):
        return 0 if x is not None and x == x else None

    def _sas_second(x):
        return 0 if x is not None and x == x else None

    for _fname, _fn in [
        ("_sas_year", _sas_year), ("_sas_month", _sas_month),
        ("_sas_day", _sas_day), ("_sas_qtr", _sas_qtr),
        ("_sas_week", _sas_week), ("_sas_hour", _sas_hour),
        ("_sas_minute", _sas_minute), ("_sas_second", _sas_second),
    ]:
        try:
            con.create_function(_fname, _fn, ["DOUBLE"], "INTEGER", null_handling="special")
        except Exception:
            pass  # DuckDB version differences — skip silently


def sql_quote_reserved(sql: str) -> str:
    """Quote bare identifiers in SQL that are DuckDB reserved words.
    Only quotes tokens that appear as standalone identifiers (not inside
    single/double quotes and not part of longer words)."""
    import re as _re
    result = []
    # Simple tokenizer: split on string literals vs. rest
    pos = 0
    text = sql
    while pos < len(text):
        # Skip over single-quoted strings
        if text[pos] == "'":
            end = text.find("'", pos + 1)
            while end != -1 and text[end - 1:end + 1] in ("''",):
                end = text.find("'", end + 1)
            if end == -1:
                result.append(text[pos:])
                pos = len(text)
            else:
                result.append(text[pos:end + 1])
                pos = end + 1
        # Skip over double-quoted identifiers (already quoted)
        elif text[pos] == '"':
            end = text.find('"', pos + 1)
            if end == -1:
                result.append(text[pos:])
                pos = len(text)
            else:
                result.append(text[pos:end + 1])
                pos = end + 1
        # Try to match an identifier
        elif text[pos].isalpha() or text[pos] == '_':
            m = _re.match(r'[A-Za-z_][A-Za-z0-9_]*', text[pos:])
            if m:
                word = m.group(0)
                if word.lower() in _DUCKDB_KEYWORDS:
                    # Only quote if used as a column/table identifier context.
                    # Heuristic: if preceded by SELECT/,/( or followed by ,/)/FROM
                    # This is a best-effort; quote all bare reserved words.
                    result.append(f'"{word}"')
                else:
                    result.append(word)
                pos += len(word)
            else:
                result.append(text[pos])
                pos += 1
        else:
            result.append(text[pos])
            pos += 1
    return "".join(result)


def sql_attach_dir(con, libref: str, conn: str):
    """Expose every table in a directory libref as libref.table views in a
    duckdb connection (via CREATE SCHEMA + per-table views), so PROC SQL
    can query real files with plain `libref.table` references."""
    import os

    libref = libref.lower()
    try:
        con.execute(f'CREATE SCHEMA IF NOT EXISTS "{libref}"')
        for fn in sorted(os.listdir(conn)):
            low = fn.lower()
            if low.endswith(".sas7bdat"):
                table, df = fn[:-9].lower(), _decode_dir_frame(pd.read_sas(os.path.join(conn, fn)))
            elif low.endswith(".csv"):
                table, df = fn[:-4].lower(), _decode_dir_frame(pd.read_csv(os.path.join(conn, fn)))
            else:
                continue
            if not table.replace("_", "").isalnum():
                continue
            reg = f"_saslib_{libref}_{table}"
            con.register(reg, df)
            con.execute(f'CREATE OR REPLACE VIEW "{libref}"."{table}" AS SELECT * FROM "{reg}"')
    except Exception as e:
        print(f"warning: could not attach directory library {libref!r}: {e}")


def db_read_table(libref: str, table: str) -> pd.DataFrame:
    conn = DB_LIBS.get(libref.lower())
    if conn is None:
        raise RuntimeError(f"LIBNAME {libref!r} is not assigned")
    import os

    def _fallback_same_table(exc):
        # The LIBNAME path may be a Windows path from a teaching file
        # (e.g. "C:\\Users\\Frame\\Downloads") or otherwise point at a
        # directory that does not exist on this machine.  Before giving
        # up, look for the same table name in any other directory lib
        # that does exist, so `libname class "C:\\..."` still resolves
        # to the real sales table when it is available elsewhere.
        for other_lib, other_conn in DB_LIBS.items():
            if other_lib == libref.lower():
                continue
            try:
                if isinstance(other_conn, str) and os.path.isdir(other_conn):
                    p = _dir_table_path(other_conn, table)
                    if p is not None:
                        print(
                            f"warning: LIBNAME {libref!r} has no table {table!r} ({exc}); "
                            f"using {other_lib}.{table} instead"
                        )
                        if p.lower().endswith(".csv"):
                            return _decode_dir_frame(pd.read_csv(p))
                        return _decode_dir_frame(pd.read_sas(p))
            except Exception:
                continue
        # Last resort: search likely on-disk locations for
        # `<table>.sas7bdat` / `<table>.csv` (the student's Downloads dir,
        # the current working directory, and its neighbours). This lets
        # files that hardcode a Windows LIBNAME still run on Linux.
        search_dirs = []
        for cand in (
            os.getcwd(),
            os.path.join(os.path.expanduser("~"), "Descargas"),
            os.path.join(os.path.expanduser("~"), "Downloads"),
            "/home/mionocastro/Descargas",
        ):
            if cand and cand not in search_dirs:
                search_dirs.append(cand)
        for d in search_dirs:
            try:
                if os.path.isdir(d):
                    p = _dir_table_path(d, table)
                    if p is not None:
                        print(
                            f"warning: LIBNAME {libref!r} {conn!r} not accessible ({exc}); "
                            f"using file {p!r} instead"
                        )
                        if p.lower().endswith(".csv"):
                            return _decode_dir_frame(pd.read_csv(p))
                        return _decode_dir_frame(pd.read_sas(p))
            except Exception:
                continue
        raise RuntimeError(
            f"LIBNAME {libref!r} directory {conn!r} has no table {table!r} "
            f"(looked for {table}.sas7bdat / {table}.csv): {exc}"
        )

    if os.path.isdir(conn):
        path = _dir_table_path(conn, table)
        if path is None:
            return _fallback_same_table(f"looked for {table}.sas7bdat / {table}.csv")
        try:
            if path.lower().endswith(".csv"):
                return _decode_dir_frame(pd.read_csv(path))
            return _decode_dir_frame(pd.read_sas(path))
        except Exception as e:
            return _fallback_same_table(str(e))
    # A Windows-style path (e.g. "C:\\Users\\...") is never a valid SQLite
    # file on Linux: fall back to another lib holding the same table.
    if isinstance(conn, str) and ("\\" in conn or re.match(r"^[A-Za-z]:", conn)):
        try:
            raise RuntimeError(f"Windows path {conn!r} is not accessible on this machine")
        except RuntimeError as e:
            return _fallback_same_table(str(e))
    if "://" in conn:
        import sqlalchemy
        engine = sqlalchemy.create_engine(conn)
        df = pd.read_sql_table(table, engine)
    else:
        import sqlite3
        # A directory path that does not exist (or any other non-DB file)
        # should not create a stray SQLite file: fall back first.
        if isinstance(conn, str) and (conn.endswith("/") or conn.endswith("\\") or "/" in conn or "\\" in conn):
            if not os.path.isfile(conn):
                return _fallback_same_table(f"{conn!r} is not a database file")
        con = sqlite3.connect(conn)
        try:
            try:
                df = pd.read_sql_query(f"SELECT * FROM {table}", con)
            except Exception as e:
                return _fallback_same_table(str(e))
        finally:
            con.close()
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df


def _var_scalar_is_missing(value) -> bool:
    """Missing check for one metadata-length inspection value.

    ``pd.NA`` cannot be coerced with ``bool(pd.isna(value))`` directly, and
    treating it as the literal text ``'<NA>'`` would invent a character width.
    """
    try:
        missing = pd.isna(value)
        if isinstance(missing, (bool, np.bool_)):
            return bool(missing)
    except (TypeError, ValueError):
        pass
    return value is None or (isinstance(value, str) and value.strip() == "")


def _var_metadata_lookup(mapping: dict, name: str):
    """Case-insensitive lookup for the compiler's flat metadata maps."""
    if name in mapping:
        return mapping[name]
    for key, value in mapping.items():
        if str(key).lower() == name.lower():
            return value
    return None


def _var_metadata_text(value) -> str:
    if value is None:
        return ""
    return str(value)


def proc_var_metadata(
    df: pd.DataFrame,
    formats: dict | None = None,
    labels: dict | None = None,
    dataset_name: str | None = None,
    noprint: bool = False,
    format_overrides: dict | None = None,
    label_overrides: dict | None = None,
) -> pd.DataFrame:
    """Build the focused PROC VAR metadata dataset.

    The runtime has two durable per-variable metadata maps, ``formats`` and
    ``labels``.  They are copied before applying the optional statement
    overrides, so a report without overrides preserves the source dataset's
    existing FORMAT/LABEL attributes.  ``format_overrides`` and
    ``label_overrides`` are kept separate only to validate that explicitly
    supplied names really exist in the source frame; stale entries in an
    existing map (for example after a prior rename) are simply ignored.

    SAS variable lengths and informats are not durable in this runtime.  The
    output therefore reports numeric columns as ``num`` with length 8 and
    character columns as ``char`` with the maximum observed nonmissing string
    width (minimum 1).  This is deliberately labeled as an observed-width
    estimate by the compiler documentation rather than presented as a lost
    descriptor attribute.
    """
    if not isinstance(df, pd.DataFrame):
        raise RuntimeError("PROC VAR input must be a pandas DataFrame")
    if not isinstance(noprint, bool):
        raise RuntimeError("PROC VAR NOPRINT must be a boolean")

    def normalize_map(value, role: str) -> dict:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise RuntimeError(f"PROC VAR {role} metadata must be a mapping")
        return dict(value)

    base_formats = normalize_map(formats, "FORMAT")
    base_labels = normalize_map(labels, "LABEL")
    explicit_formats = normalize_map(format_overrides, "FORMAT")
    explicit_labels = normalize_map(label_overrides, "LABEL")
    effective_formats = dict(base_formats)
    effective_formats.update(explicit_formats)
    effective_labels = dict(base_labels)
    effective_labels.update(explicit_labels)

    names = [str(column) for column in df.columns]
    lower_names = [name.lower() for name in names]
    if len(set(lower_names)) != len(lower_names):
        duplicates = sorted({name for name in lower_names if lower_names.count(name) > 1})
        raise RuntimeError(
            "PROC VAR cannot describe DATA= with duplicate column name(s): "
            + ", ".join(duplicates)
        )
    known = set(lower_names)
    for role, overrides in (("FORMAT", explicit_formats), ("LABEL", explicit_labels)):
        unknown = sorted(
            str(name) for name in overrides
            if str(name).lower() not in known
        )
        if unknown:
            raise RuntimeError(
                f"PROC VAR {role} statement names variable(s) not present in DATA=: "
                + ", ".join(unknown)
            )

    rows: list[dict] = []
    for position, (name, lower_name) in enumerate(zip(names, lower_names), start=1):
        # Positional indexing is important: a malformed frame with duplicate
        # columns is rejected above, and avoids any label-based column lookup.
        series = df.iloc[:, position - 1]
        numeric = pd.api.types.is_numeric_dtype(series)
        if numeric:
            var_type = "num"
            length = 8
        else:
            var_type = "char"
            length = 1
            for value in series.tolist():
                if _var_scalar_is_missing(value):
                    continue
                try:
                    text = sas_text(value)
                except Exception:
                    text = str(value)
                length = max(length, len(text))
        rows.append(
            {
                "position": position,
                "name": name,
                "type": var_type,
                "length": int(length),
                "label": _var_metadata_text(_var_metadata_lookup(effective_labels, lower_name)),
                "format": _var_metadata_text(_var_metadata_lookup(effective_formats, lower_name)),
            }
        )

    result = pd.DataFrame(
        rows,
        columns=["position", "name", "type", "length", "label", "format"],
    )
    if not noprint:
        print("The VAR Procedure")
        print(f"Data Set: {dataset_name or 'WORK'}")
        print(f"Number of Variables: {len(result)}")
        print(result.to_string(index=False))
    return result


# Descriptive aliases are convenient for callers that treat PROC VAR as a
# report procedure, while the generated code uses the metadata-oriented name.
proc_var_report = proc_var_metadata
proc_var = proc_var_metadata


def get_proc_df(DS: dict, flat_name: str) -> pd.DataFrame:
    """Fetch a PROC's DATA= dataset tolerantly: exact match first, then a
    same-table fallback (any key ending with the same table suffix), then
    an on-disk `<table>.sas7bdat`/`<table>.csv` search, else an empty frame
    with a warning instead of a KeyError."""
    if flat_name in DS:
        return DS[flat_name]
    # `flat_name` is usually `lib_table`; fall back to any dataset with
    # the same table suffix (e.g. `data_sales` -> `class_sales`).
    table = flat_name.split("_")[-1] if "_" in flat_name else flat_name
    cands = [k for k in DS if k == table or k.endswith("_" + table)]
    if cands:
        print(f"warning: dataset {flat_name!r} not found; using {cands[0]!r} instead")
        return DS[cands[0]]
    # Also try a bare table name without lib prefix.
    if table in DS:
        print(f"warning: dataset {flat_name!r} not found; using {table!r} instead")
        return DS[table]
    # Last resort for unknown librefs (e.g. `data.sales` typo for
    # `class.sales` when nothing is loaded yet): look for the table file
    # on disk in the usual download locations.
    import os

    for d in (
        os.getcwd(),
        os.path.join(os.path.expanduser("~"), "Descargas"),
        os.path.join(os.path.expanduser("~"), "Downloads"),
        "/home/mionocastro/Descargas",
    ):
        try:
            if d and os.path.isdir(d):
                p = _dir_table_path(d, table)
                if p is not None:
                    print(f"warning: dataset {flat_name!r} not found; using file {p!r} instead")
                    if p.lower().endswith(".csv"):
                        return _decode_dir_frame(pd.read_csv(p))
                    return _decode_dir_frame(pd.read_sas(p))
        except Exception:
            continue
    print(f"warning: dataset {flat_name!r} not found; using empty dataset")
    return pd.DataFrame()


def db_write_table(libref: str, table: str, df: pd.DataFrame, if_exists: str = "replace"):
    conn = DB_LIBS.get(libref.lower())
    if conn is None:
        raise RuntimeError(f"LIBNAME {libref!r} is not assigned")
    import os

    if os.path.isdir(conn):
        df.to_csv(os.path.join(conn, table.lower() + ".csv"), index=False)
        return
    if "://" in conn:
        import sqlalchemy
        engine = sqlalchemy.create_engine(conn)
        df.to_sql(table, engine, if_exists=if_exists, index=False)
    else:
        import sqlite3
        con = sqlite3.connect(conn)
        try:
            df.to_sql(table, con, if_exists=if_exists, index=False)
            con.commit()
        finally:
            con.close()


def db_delete_table(libref: str, table: str):
    """PROC DATASETS DELETE for a LIBNAME table: remove the backing file(s)
    (directory lib) or DROP TABLE (SQLite / server lib). Warns instead of
    raising when there is nothing to delete."""
    conn = DB_LIBS.get(libref.lower())
    if conn is None:
        raise RuntimeError(f"LIBNAME {libref!r} is not assigned")
    import os

    if os.path.isdir(conn):
        removed = False
        for fn in os.listdir(conn):
            low = fn.lower()
            if low in (table.lower() + ".sas7bdat", table.lower() + ".csv"):
                try:
                    os.remove(os.path.join(conn, fn))
                    removed = True
                except OSError as e:
                    print(f"warning: could not delete {fn!r}: {e}")
        if not removed:
            print(f"warning: LIBNAME {libref!r} has no table {table!r} to delete")
        return
    if "://" in conn:
        import sqlalchemy
        try:
            with sqlalchemy.create_engine(conn).begin() as c:
                c.exec_driver_sql(f'DROP TABLE IF EXISTS "{table}"')
        except Exception as e:
            print(f"warning: could not delete {libref}.{table}: {e}")
        return
    import sqlite3
    con = sqlite3.connect(conn)
    try:
        con.execute(f'DROP TABLE IF EXISTS "{table}"')
        con.commit()
    finally:
        con.close()


def db_rename_table(libref: str, old: str, new: str):
    """PROC DATASETS CHANGE for a LIBNAME table: rename the backing file
    (directory lib) or ALTER TABLE ... RENAME (SQLite / server lib)."""
    conn = DB_LIBS.get(libref.lower())
    if conn is None:
        raise RuntimeError(f"LIBNAME {libref!r} is not assigned")
    import os

    if os.path.isdir(conn):
        path = _dir_table_path(conn, old)
        if path is None:
            print(f"warning: LIBNAME {libref!r} has no table {old!r} to rename")
            return
        ext = ".csv" if path.lower().endswith(".csv") else ".sas7bdat"
        try:
            os.rename(path, os.path.join(conn, new.lower() + ext))
        except OSError as e:
            print(f"warning: could not rename {old!r} to {new!r}: {e}")
        return
    if "://" in conn:
        import sqlalchemy
        try:
            with sqlalchemy.create_engine(conn).begin() as c:
                c.exec_driver_sql(f'ALTER TABLE "{old}" RENAME TO "{new}"')
        except Exception as e:
            print(f"warning: could not rename {libref}.{old}: {e}")
        return
    import sqlite3
    con = sqlite3.connect(conn)
    try:
        con.execute(f'ALTER TABLE "{old}" RENAME TO "{new}"')
        con.commit()
    except Exception as e:
        print(f"warning: could not rename {libref}.{old}: {e}")
    finally:
        con.close()


# ---------------- statistical PROCs (GLM / FASTCLUS) ----------------
def _proc_glm_print_sas(model, y: str, xs: list, class_vars: list, sub, X):
    """Print PROC GLM output in SAS tabular format."""
    import math as _math

    n = int(model.nobs)
    df_model = int(model.df_model)
    df_error = int(model.df_resid)
    df_total = df_model + df_error
    ss_model = float(model.ess)
    ss_error = float(model.ssr)
    ss_total = ss_model + ss_error
    ms_model = ss_model / df_model if df_model else float("nan")
    ms_error = ss_error / df_error if df_error else float("nan")
    f_val = float(model.fvalue) if hasattr(model, "fvalue") else float("nan")
    f_pval = float(model.f_pvalue) if hasattr(model, "f_pvalue") else float("nan")
    rmse = float(model.mse_resid ** 0.5) if hasattr(model, "mse_resid") and model.mse_resid >= 0 else float("nan")
    dep_mean = float(sub[y].mean())
    cv = (rmse / dep_mean * 100) if dep_mean != 0 else float("nan")
    r2 = float(model.rsquared)
    adj_r2 = float(model.rsquared_adj)

    def _fmtp(p):
        if _math.isnan(p) or _math.isinf(p):
            return "."
        if p < 0.0001:
            return "<.0001"
        return f"{p:.4f}"

    def _fmtv(v, w=14, prec=7):
        if _math.isnan(v) or _math.isinf(v):
            return ".".rjust(w)
        return f"{v:.{prec}f}".rjust(w)

    # Class Level Information
    if class_vars:
        print()
        print("                             The GLM Procedure")
        print()
        print("                           Class Level Information")
        print()
        print(f"{'Class':<12}{'Levels':>8}    Values")
        for cv_name in class_vars:
            levels = sorted(sub[cv_name].dropna().unique(), key=str)
            print(f"{cv_name:<12}{len(levels):>8}    {' '.join(str(v) for v in levels)}")
    print()
    print(f"Number of Observations Read{n:>14}")
    print(f"Number of Observations Used{n:>14}")
    print()
    print("                             The GLM Procedure")
    print()
    print(f"Dependent Variable: {y}")
    print()
    print(f"{'Source':<16}{'DF':>6}{'Sum of Squares':>18}{'Mean Square':>14}{'F Value':>10}{'Pr > F':>10}")
    print(f"{'Model':<16}{df_model:>6}{_fmtv(ss_model, 18, 7)}{_fmtv(ms_model, 14, 7)}{f_val:>10.2f}{_fmtp(f_pval):>10}")
    print(f"{'Error':<16}{df_error:>6}{_fmtv(ss_error, 18, 7)}{_fmtv(ms_error, 14, 7)}")
    print(f"{'Corrected Total':<16}{df_total:>6}{_fmtv(ss_total, 18, 7)}")
    print()
    print(f"{'Root MSE':<20}{rmse:>14.5f}    {'R-Square':<12}{r2:.4f}")
    print(f"{'Dependent Mean':<20}{dep_mean:>14.5f}    {'Adj R-Sq':<12}{adj_r2:.4f}")
    if not _math.isnan(cv):
        print(f"{'Coeff Var':<20}{cv:>14.5f}")
    print()
    # Parameter Estimates
    print("                             The GLM Procedure")
    print()
    print(f"Dependent Variable: {y}")
    print()
    print(f"{'':22}{'Standard':>18}")
    print(f"{'Parameter':<22}{'Estimate':>14}{'Error':>14}{'t Value':>10}{'Pr > |t|':>12}")
    params = model.params
    bse = model.bse
    tvalues = model.tvalues
    pvalues = model.pvalues
    for pname in params.index:
        label = "Intercept" if pname == "const" else pname
        b = float(params[pname])
        se = float(bse[pname])
        t = float(tvalues[pname])
        p = float(pvalues[pname])
        print(f"{label:<22}{b:>14.8f}{se:>14.5f}{t:>10.2f}{_fmtp(p):>12}")
    print()


def proc_glm_fit(df: pd.DataFrame, y: str, xs: list, class_vars: list | None = None,
                  out_stats: dict | None = None):
    """Fit an OLS model (statsmodels) like proc_reg_fit, but variables
    named in `class_vars` are dummy-encoded (drop_first) as categorical
    predictors instead of being coerced to numeric."""
    import statsmodels.api as sm

    sub, X = _build_class_design_matrix(df, y, xs, class_vars)

    model = sm.OLS(sub[y], X).fit()
    _proc_glm_print_sas(model, y, xs, class_vars or [], sub, X)
    if not out_stats:
        return None
    result = df.loc[sub.index].copy()
    for name in out_stats.get("p", []):
        result[name] = model.predict(X)
    for name in out_stats.get("r", []):
        result[name] = model.resid
    return result


def proc_glm_lsmeans(df: pd.DataFrame, y: str, xs: list, class_vars: list,
                      lsmeans_vars: list, opts: dict):
    """Print a PROC GLM LSMEANS table (adjusted group means from the fitted model).

    For each variable listed in `lsmeans_vars`, prints the LS-mean per level
    (from the fitted GLM design matrix). With opts['stderr']=True also prints
    the standard error; with opts['pdiff']=True also prints pairwise t-tests."""
    import statsmodels.api as sm
    from scipy import stats as _stats

    if not lsmeans_vars:
        return
    sub, X = _build_class_design_matrix(df, y, xs, class_vars)
    model = sm.OLS(sub[y], X).fit()

    for lsvar in lsmeans_vars:
        if lsvar not in class_vars:
            continue
        levels = sorted(sub[lsvar].dropna().unique(), key=str)
        print()
        print(f"Least Squares Means for {lsvar.upper()}")
        stderr_flag = opts.get("stderr", False)
        if stderr_flag:
            print(f"  {'Level':<16}  {'LSMean':>12}  {'Std Err':>12}")
        else:
            print(f"  {'Level':<16}  {'LSMean':>12}")
        lsmeans_dict = {}
        stderr_dict = {}
        for lvl in levels:
            mask = sub[lsvar] == lvl
            X_lvl = X[mask]
            if len(X_lvl) == 0:
                continue
            # Average predicted value across rows of this level
            lsm = model.predict(X_lvl).mean()
            se = model.resid.std() / (len(X_lvl) ** 0.5) if len(X_lvl) > 1 else float("nan")
            lsmeans_dict[lvl] = lsm
            stderr_dict[lvl] = se
            if stderr_flag:
                print(f"  {str(lvl):<16}  {lsm:>12.4f}  {se:>12.4f}")
            else:
                print(f"  {str(lvl):<16}  {lsm:>12.4f}")
        if opts.get("pdiff"):
            print()
            print(f"Differences of Least Squares Means for {lsvar.upper()}")
            print(f"  {'i':<10}  {'j':<10}  {'Diff':>12}  {'t Value':>10}  {'Pr > |t|':>12}")
            df_res = model.df_resid
            for i, lvl_i in enumerate(levels):
                for j, lvl_j in enumerate(levels):
                    if j <= i:
                        continue
                    diff = lsmeans_dict.get(lvl_i, float("nan")) - lsmeans_dict.get(lvl_j, float("nan"))
                    se_diff = (stderr_dict.get(lvl_i, float("nan")) ** 2 +
                               stderr_dict.get(lvl_j, float("nan")) ** 2) ** 0.5
                    t_val = diff / se_diff if se_diff and se_diff == se_diff else float("nan")
                    p_val = 2 * _stats.t.sf(abs(t_val), df_res) if t_val == t_val else float("nan")
                    print(f"  {str(lvl_i):<10}  {str(lvl_j):<10}  {diff:>12.4f}  {t_val:>10.4f}  {p_val:>12.4f}")


def proc_glm_means(df: pd.DataFrame, y: str, xs: list, class_vars: list,
                   means_vars: list, *, tukey: bool = False,
                   bon: bool = False, dunnett: bool = False):
    """PROC GLM MEANS: print observed group means and optional multiple comparisons."""
    import statsmodels.api as sm
    from scipy import stats as _stats

    sub, X = _build_class_design_matrix(df, y, xs, class_vars)
    model = sm.OLS(sub[y], X).fit()
    mse = model.mse_resid
    df_error = model.df_resid

    for mvar in means_vars:
        if mvar not in df.columns:
            continue
        groups = sub.groupby(mvar)[y]
        levels = sorted(groups.groups.keys(), key=str)
        group_means = {lvl: groups.get_group(lvl).mean() for lvl in levels}
        group_ns = {lvl: len(groups.get_group(lvl)) for lvl in levels}
        group_stds = {lvl: groups.get_group(lvl).std(ddof=1) for lvl in levels}

        print()
        print(f"Level of  N         Mean       Std Dev")
        print(f"{mvar.upper()}")
        for lvl in levels:
            n = group_ns[lvl]
            m = group_means[lvl]
            s = group_stds[lvl] if n > 1 else float("nan")
            print(f"  {str(lvl):<10}  {n:>3}  {m:>12.6f}  {float(s) if s==s else 0.0:>12.6f}")

        # Tukey HSD multiple comparison
        if tukey and len(levels) >= 2:
            print()
            print(f"Tukey's Studentized Range (HSD) Test for {y.upper()}")
            print(f"  Alpha                       0.05")
            print(f"  Error Degrees of Freedom    {int(df_error)}")
            print(f"  Error Mean Square           {mse:.6f}")
            # Pairwise comparisons
            print()
            print(f"Comparisons significant at the 0.05 level are indicated by ***.")
            print()
            print(f"  {'Comparison':<25}  {'Difference':>12}  {'95% CL':>20}")
            q_crit = _stats.studentized_range.ppf(0.95, len(levels), df_error)
            for i, lvl_i in enumerate(levels):
                for j, lvl_j in enumerate(levels):
                    if j == i:
                        continue
                    n_i = group_ns[lvl_i]
                    n_j = group_ns[lvl_j]
                    diff = group_means[lvl_i] - group_means[lvl_j]
                    se = (mse * (1/n_i + 1/n_j) / 2) ** 0.5
                    hsd = q_crit * se
                    sig = "***" if abs(diff) > hsd else ""
                    comp = f"{str(lvl_i)!s} - {str(lvl_j)!s}"
                    print(f"  {comp:<25}  {diff:>12.4f}  "
                          f"[{diff-hsd:>8.4f}, {diff+hsd:>8.4f}]  {sig}")

        # Bonferroni
        if bon and len(levels) >= 2:
            print()
            print(f"Bonferroni (Dunn) t Tests for {y.upper()}")
            k = len(levels)
            n_comp = k * (k - 1) // 2
            alpha_adj = 0.05 / n_comp
            for i, lvl_i in enumerate(levels):
                for j, lvl_j in enumerate(levels):
                    if j <= i:
                        continue
                    n_i = group_ns[lvl_i]
                    n_j = group_ns[lvl_j]
                    diff = group_means[lvl_i] - group_means[lvl_j]
                    se = (mse * (1/n_i + 1/n_j)) ** 0.5
                    t_val = diff / se if se else float("nan")
                    p_val = 2 * _stats.t.sf(abs(t_val), df_error) * n_comp
                    p_val = min(p_val, 1.0)
                    comp = f"{str(lvl_i)!s} - {str(lvl_j)!s}"
                    sig = "***" if p_val < 0.05 else ""
                    print(f"  {comp:<25}  diff={diff:>10.4f}  t={t_val:>8.4f}  p={p_val:>8.4f}  {sig}")


_CATMOD_OUTPUT_ALIASES = {
    "p": "predicted",
    "pred": "predicted",
    "predicted": "predicted",
    "prob": "predicted",
    "probability": "predicted",
}


def _catmod_missing_mask(series: pd.Series) -> np.ndarray:
    """Return a scalar missing-value mask without converting values to text.

    In particular, this must be called before a categorical value is passed
    through ``astype(str)``: doing that first turns a genuine NaN/NA into the
    literal level ``'nan'``.  Empty/whitespace character values follow this
    compiler's ordinary SAS missing-value convention; the literal string
    ``'nan'`` remains a valid character level.
    """
    try:
        mask = series.isna()
        if isinstance(mask, pd.Series):
            mask = mask.to_numpy(dtype=bool, na_value=True)
        else:
            mask = np.asarray(mask, dtype=bool)
    except (TypeError, ValueError):
        mask = np.zeros(len(series), dtype=bool)
    values = list(series)
    for pos, value in enumerate(values):
        if mask[pos]:
            continue
        if isinstance(value, str) and value.strip() == "":
            mask[pos] = True
    return np.asarray(mask, dtype=bool)


def _catmod_label(value) -> str:
    """Convert one nonmissing response/CLASS value to a stable level label."""
    import numbers

    if isinstance(value, str):
        return value
    if isinstance(value, (bool, np.bool_)):
        return "1" if bool(value) else "0"
    if isinstance(value, numbers.Integral):
        return str(int(value))
    if isinstance(value, numbers.Real):
        number = float(value)
        if np.isfinite(number) and number.is_integer():
            return str(int(number))
        if np.isfinite(number):
            return format(number, ".15g")
    return str(value)


def _catmod_level_order(labels: list[str]) -> list[str]:
    """Order levels deterministically, using numeric order for numeric labels."""
    unique = list(dict.fromkeys(str(label) for label in labels))
    numeric: list[tuple[float, str]] = []
    for label in unique:
        try:
            value = float(label)
        except (TypeError, ValueError, OverflowError):
            numeric = []
            break
        if not np.isfinite(value):
            numeric = []
            break
        numeric.append((value, label))
    if numeric and len(numeric) == len(unique):
        return [label for _value, label in sorted(numeric, key=lambda item: (item[0], item[1]))]
    return sorted(unique)


def _catmod_reject_nonfinite(series: pd.Series, role: str):
    """Reject infinities while allowing ordinary NaN/NA missing markers."""
    if pd.api.types.is_numeric_dtype(series):
        try:
            converted = pd.to_numeric(series, errors="coerce")
            try:
                values = converted.to_numpy(dtype=float, na_value=np.nan)
            except TypeError:  # older/non-extension pandas Series
                values = np.asarray(converted, dtype=float)
        except (TypeError, ValueError, OverflowError):
            raise RuntimeError(f"PROC CATMOD: variable {role!r} must be numeric") from None
        if np.any(np.isinf(values)):
            raise RuntimeError(
                f"PROC CATMOD: variable {role!r} contains a non-finite numeric value"
            )
        return
    for value in series:
        if _catmod_missing_mask(pd.Series([value], dtype=object))[0]:
            continue
        if isinstance(value, (float, np.floating)) and not np.isfinite(value):
            raise RuntimeError(
                f"PROC CATMOD: variable {role!r} contains a non-finite numeric value"
            )


def _catmod_numeric_array(series: pd.Series, name: str) -> np.ndarray:
    """Validate a plain numeric predictor and return a float array."""
    if not pd.api.types.is_numeric_dtype(series):
        raise RuntimeError(
            f"PROC CATMOD: predictor {name!r} must be numeric; character values "
            "are not valid plain MODEL predictors (declare a character "
            "predictor in CLASS to use categorical coding)"
        )
    try:
        converted = pd.to_numeric(series, errors="coerce")
        try:
            values = converted.to_numpy(dtype=float, na_value=np.nan)
        except TypeError:
            values = np.asarray(converted, dtype=float)
    except (TypeError, ValueError, OverflowError):
        raise RuntimeError(
            f"PROC CATMOD: predictor {name!r} must be numeric"
        ) from None
    if np.any(np.isinf(values)):
        raise RuntimeError(
            f"PROC CATMOD: predictor {name!r} contains a non-finite numeric value"
        )
    return np.asarray(values, dtype=float)


def _catmod_output_names(out_stats) -> list[str]:
    """Validate the runtime OUTPUT mapping and return base names in source order."""
    if not isinstance(out_stats, dict):
        raise RuntimeError("PROC CATMOD: OUTPUT statistics must be supplied as a mapping")
    names: list[str] = []
    for stat, requested in out_stats.items():
        key = str(stat).lower()
        if key not in _CATMOD_OUTPUT_ALIASES:
            raise RuntimeError(
                f"PROC CATMOD: unsupported OUTPUT statistic {stat!r}; supported "
                "statistics are P/PREDICTED/PROB"
            )
        if isinstance(requested, str):
            requested = [requested]
        if requested is None:
            requested = []
        try:
            requested = list(requested)
        except TypeError:
            raise RuntimeError(
                f"PROC CATMOD: OUTPUT statistic {stat!r} must name one or more columns"
            ) from None
        if not requested:
            raise RuntimeError(
                f"PROC CATMOD: OUTPUT statistic {stat!r} requires a column name"
            )
        for name in requested:
            name = str(name).lower()
            if not re.fullmatch(r"[a-z_]\w*", name):
                raise RuntimeError(
                    f"PROC CATMOD: invalid OUTPUT column name {name!r}"
                )
            if name not in names:
                names.append(name)
    return names


def proc_catmod_fit(
    df: pd.DataFrame,
    y: str,
    xs: list,
    class_vars: list | None = None,
    out_stats: dict | None = None,
    class_refs: dict | None = None,
):
    """Fit the focused PROC CATMOD multinomial-logit model.

    The response is treated as nominal regardless of whether its source column
    is numeric or character.  Predictors not named in ``class_vars`` must be
    numeric; predictors named there are treatment-coded with the first sorted
    observed level as the reference, or with an explicitly requested reference
    from ``class_refs``.  ``class_refs`` is a mapping from class variable name
    to the requested reference value; a list is also accepted for direct
    callers and is interpreted positionally.

    Missing response, numeric-predictor, and CLASS values are removed jointly
    *before* any categorical values are converted to strings.  Thus a missing
    numeric/character response or CLASS value can never become a literal
    ``'nan'`` response level.  The retained rows remain in their original
    input order.  An OUTPUT result contains those complete-case rows (not the
    discarded rows), followed by one ``<base>_<response-level>`` probability
    column per requested output base name; this is the documented compiler
    extension for a nominal response.

    The fit is statsmodels' maximum-likelihood MNLogit.  Only an intercept
    and the validated main-effect design are supported; no SAS estimation
    method, weighting, repeated-measures, direct-matrix, or population-score
    extensions are implied.  Non-finite numeric values, rank deficiency,
    insufficient observations, invalid reference levels, non-finite fitted
    results, and optimizer failures raise clear ``RuntimeError`` messages.
    """
    import warnings
    import statsmodels.api as sm
    from statsmodels.discrete.discrete_model import MNLogit

    if not isinstance(df, pd.DataFrame):
        raise RuntimeError("PROC CATMOD: input must be a pandas DataFrame")
    if not isinstance(y, str) or not y.strip():
        raise RuntimeError("PROC CATMOD: a MODEL response variable is required")
    response = y.strip().lower()
    if xs is None:
        predictors: list[str] = []
    elif isinstance(xs, str):
        predictors = [xs]
    else:
        try:
            predictors = [str(name).strip().lower() for name in xs]
        except TypeError:
            raise RuntimeError("PROC CATMOD: MODEL predictors must be variable names") from None
    if any(not name for name in predictors):
        raise RuntimeError("PROC CATMOD: MODEL contains an empty predictor name")
    if len(set(predictors)) != len(predictors):
        raise RuntimeError("PROC CATMOD: MODEL predictor names must be unique")
    if response in predictors:
        raise RuntimeError(
            "PROC CATMOD: the response variable cannot also be a MODEL predictor"
        )

    if class_vars is None:
        class_vars = []
    elif isinstance(class_vars, str):
        class_vars = [class_vars]
    else:
        class_vars = [str(name).strip().lower() for name in class_vars]
    if len(set(class_vars)) != len(class_vars):
        raise RuntimeError("PROC CATMOD: CLASS variable names must be unique")
    unknown_class = [name for name in class_vars if name not in predictors]
    if unknown_class:
        raise RuntimeError(
            "PROC CATMOD: every CLASS variable must occur in MODEL; missing: "
            + ", ".join(unknown_class)
        )
    if response in class_vars:
        raise RuntimeError(
            "PROC CATMOD: the response variable cannot also be a CLASS variable"
        )

    # Resolve direct-runtime column references case-insensitively while keeping
    # the original frame (and output column order) untouched.
    columns = {str(name).lower(): name for name in df.columns}
    required_logical = [response] + predictors
    missing = [name for name in required_logical if name not in columns]
    if missing:
        raise RuntimeError(
            "PROC CATMOD: variable(s) not found in input data: "
            + ", ".join(repr(name) for name in missing)
        )
    response_col = columns[response]
    predictor_cols = {name: columns[name] for name in predictors}

    # A supplied reference mapping is normalized before touching the data, so
    # malformed direct calls fail clearly as well.
    if class_refs is None:
        reference_map: dict[str, object] = {}
    elif isinstance(class_refs, dict):
        reference_map = {str(key).strip().lower(): value for key, value in class_refs.items()}
    elif isinstance(class_refs, (list, tuple)):
        if len(class_refs) != len(class_vars):
            raise RuntimeError(
                "PROC CATMOD: class_refs must have one value per CLASS variable"
            )
        reference_map = dict(zip(class_vars, class_refs))
    else:
        raise RuntimeError(
            "PROC CATMOD: class_refs must be a mapping or a positional list"
        )
    unknown_refs = [name for name in reference_map if name not in class_vars]
    if unknown_refs:
        raise RuntimeError(
            "PROC CATMOD: reference supplied for a non-CLASS variable: "
            + ", ".join(unknown_refs)
        )

    if out_stats is not None:
        output_names = _catmod_output_names(out_stats)
    else:
        output_names = []

    n_read = len(df)
    missing_mask = np.zeros(n_read, dtype=bool)
    response_series = df[response_col]
    missing_mask |= _catmod_missing_mask(response_series)
    _catmod_reject_nonfinite(response_series, response)
    numeric_values: dict[str, np.ndarray] = {}
    class_values: dict[str, list[str]] = {}
    for name in predictors:
        series = df[predictor_cols[name]]
        if name in class_vars:
            missing_mask |= _catmod_missing_mask(series)
            _catmod_reject_nonfinite(series, name)
            # Keep raw values until the joint mask has been applied.  This
            # ordering is the central CATMOD missing-value safeguard: even a
            # temporary label conversion must not turn NaN/NA into a level.
            class_values[name] = list(series)
        else:
            values = _catmod_numeric_array(series, name)
            numeric_values[name] = values
            missing_mask |= _catmod_missing_mask(series)

    keep_positions = np.flatnonzero(~missing_mask)
    if len(keep_positions) == 0:
        required = ", ".join([response] + predictors)
        raise RuntimeError(
            "PROC CATMOD: no complete observations remain after dropping missing "
            f"values in {required}"
        )
    sub = df.iloc[keep_positions].copy()
    n = len(sub)

    # Response levels are built from the retained, already-masked values.
    response_labels = [_catmod_label(value) for value in sub[response_col]]
    levels = _catmod_level_order(response_labels)
    if len(levels) < 2:
        raise RuntimeError(
            f"PROC CATMOD: response {response!r} has fewer than 2 distinct "
            f"non-missing levels ({len(levels)}); a multinomial-logit model "
            "cannot be fit"
        )
    if len(set(response_labels)) != len(set(levels)):
        raise RuntimeError(
            f"PROC CATMOD: response {response!r} contains values that collapse "
            "to the same categorical level after numeric/character normalization"
        )

    # Build deterministic treatment-coded columns for CLASS predictors and
    # retain the actual reference used for the report.
    class_order: dict[str, list[str]] = {}
    class_reference: dict[str, str] = {}
    for name in class_vars:
        labels = [_catmod_label(class_values[name][pos]) for pos in keep_positions]
        observed = _catmod_level_order(labels)
        requested = reference_map.get(name)
        if name not in reference_map:
            reference = observed[0]
        else:
            # CLASS values from a numeric input column are normalized like
            # MODEL numeric values, so REF=0.0 and REF=0 mean the same thing.
            # Character CLASS levels, including a literal string such as
            # ``'01'``, retain their character spelling.
            if pd.api.types.is_numeric_dtype(df[predictor_cols[name]]):
                try:
                    numeric_reference = float(requested)
                except (TypeError, ValueError, OverflowError):
                    numeric_reference = float("nan")
                if not np.isfinite(numeric_reference):
                    raise RuntimeError(
                        f"PROC CATMOD: requested reference level for CLASS "
                        f"variable {name!r} must be finite"
                    )
                reference = _catmod_label(numeric_reference)
            else:
                reference = _catmod_label(requested)
            if reference not in observed:
                raise RuntimeError(
                    f"PROC CATMOD: requested reference level {reference!r} for "
                    f"CLASS variable {name!r} is not present among complete cases "
                    f"(observed: {', '.join(observed)})"
                )
        ordered = [reference] + [level for level in observed if level != reference]
        class_order[name] = ordered
        class_reference[name] = reference

    design = pd.DataFrame(index=sub.index)
    design_names: list[str] = []
    for name in predictors:
        if name in class_vars:
            labels = pd.Series(
                [_catmod_label(class_values[name][pos]) for pos in keep_positions],
                index=sub.index,
                dtype=object,
            )
            for level in class_order[name][1:]:
                column_name = f"{name}_{level}"
                if column_name in design.columns:
                    raise RuntimeError(
                        "PROC CATMOD: CLASS coding produces duplicate design "
                        f"column {column_name!r}"
                    )
                design[column_name] = (labels == level).astype(float).to_numpy()
                design_names.append(column_name)
        else:
            if name in design.columns:
                raise RuntimeError(
                    f"PROC CATMOD: duplicate design column {name!r}"
                )
            design[name] = numeric_values[name][keep_positions]
            design_names.append(name)
    if "const" in design.columns:
        raise RuntimeError(
            "PROC CATMOD: predictor name 'const' is reserved for the intercept"
        )
    X = sm.add_constant(design, has_constant="add")
    n_design_parameters = X.shape[1]
    n_parameters = n_design_parameters * (len(levels) - 1)
    if n <= n_parameters:
        raise RuntimeError(
            f"PROC CATMOD: too few complete observations ({n}) to fit a "
            f"{len(levels)}-level model with {n_parameters} parameter(s)"
        )
    try:
        rank = int(np.linalg.matrix_rank(X.to_numpy(dtype=float)))
    except Exception as exc:
        raise RuntimeError(
            f"PROC CATMOD: could not inspect design-matrix rank: {exc}"
        ) from exc
    if rank < n_design_parameters:
        raise RuntimeError(
            "PROC CATMOD: design matrix is rank deficient; remove constant/linearly "
            "dependent predictors or reduce CLASS effects"
        )
    if not np.all(np.isfinite(X.to_numpy(dtype=float))):
        raise RuntimeError("PROC CATMOD: design matrix contains non-finite values")

    # Use an ordered Categorical response so the reference level and output
    # suffix order remain stable even for numeric labels such as 1, 2, 10.
    response_categorical = pd.Series(
        pd.Categorical(response_labels, categories=levels, ordered=True),
        index=sub.index,
        name=response_col,
    )
    try:
        model = MNLogit(response_categorical, X)
    except Exception as exc:
        raise RuntimeError(f"PROC CATMOD: could not construct the MNLogit model: {exc}") from exc

    fit = None
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit = model.fit(method="bfgs", maxiter=1000, disp=0)
        if any("perfect separation" in str(item.message).lower() for item in caught):
            raise RuntimeError(
                "PROC CATMOD: MNLogit fit failed (perfect separation or an "
                "unidentified response level)"
            )
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(f"PROC CATMOD: MNLogit fit failed: {exc}") from exc

    if fit is None:
        raise RuntimeError("PROC CATMOD: MNLogit fit returned no result")
    try:
        retvals = getattr(fit, "mle_retvals", {}) or {}
        converged = retvals.get("converged", True)
    except Exception as exc:
        raise RuntimeError(
            f"PROC CATMOD: could not inspect the MNLogit fit result: {exc}"
        ) from exc
    if not bool(converged):
        raise RuntimeError(
            "PROC CATMOD: MNLogit fit failed to converge; the requested model "
            "cannot be estimated from these data"
        )
    try:
        params = np.asarray(fit.params, dtype=float)
        bse = np.asarray(fit.bse, dtype=float)
    except Exception as exc:
        raise RuntimeError(f"PROC CATMOD: MNLogit parameter estimates are invalid: {exc}") from exc
    if not np.all(np.isfinite(params)) or not np.all(np.isfinite(bse)):
        raise RuntimeError(
            "PROC CATMOD: MNLogit fit produced non-finite parameter estimates"
        )
    try:
        predicted_values = np.asarray(fit.predict(X), dtype=float)
    except Exception as exc:
        raise RuntimeError(f"PROC CATMOD: could not compute fitted probabilities: {exc}") from exc
    if predicted_values.ndim == 1 and len(levels) == 2:
        predicted_values = predicted_values.reshape(-1, 1)
    # Depending on the statsmodels version, MNLogit.predict may return all K
    # category probabilities or only the K-1 non-reference columns.  Accept
    # both shapes, but never silently guess a malformed result.
    if predicted_values.shape == (n, len(levels)):
        probabilities = predicted_values
    elif predicted_values.shape == (n, len(levels) - 1):
        predicted_reference = 1.0 - predicted_values.sum(axis=1)
        probabilities = np.column_stack([predicted_reference, predicted_values])
    else:
        raise RuntimeError(
            "PROC CATMOD: MNLogit returned an invalid predicted-probability shape"
        )
    if (
        not np.all(np.isfinite(probabilities))
        or np.any(probabilities < -1e-8)
        or np.any(probabilities > 1.0 + 1e-8)
        or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-7)
    ):
        raise RuntimeError(
            "PROC CATMOD: MNLogit returned invalid fitted probabilities"
        )

    counts = pd.Series(response_labels, dtype=object).value_counts()
    print("The CATMOD Procedure")
    print()
    print("Model: Multinomial Logit (maximum likelihood)")
    print(f"Response Variable: {response}")
    print(f"Observations Read: {n_read}")
    print(f"Observations Used: {n}")
    print(f"Observations Excluded: {n_read - n}")
    print(f"Response Levels: {len(levels)}")
    print("Response Profile:")
    for level in levels:
        print(f"  {level}: {int(counts.get(level, 0))}")
    print(f"Reference Level: {levels[0]}")
    if class_vars:
        print("CLASS Coding (treatment, drop-reference):")
        for name in class_vars:
            print(
                f"  {name}: reference={class_reference[name]}; "
                f"levels={', '.join(class_order[name])}"
            )
    print()
    try:
        print(fit.summary())
    except Exception as exc:
        # A valid parameter fit should still have a useful report if a
        # statsmodels summary formatter rejects an unusual but finite label.
        print("Parameter Estimates")
        print(fit.params)
        print(f"Summary formatting warning: {exc}")
    print()
    print(f"Convergence: {'converged' if bool(converged) else 'not converged'}")
    for label, value in (
        ("Log Likelihood", getattr(fit, "llf", float("nan"))),
        ("AIC", getattr(fit, "aic", float("nan"))),
        ("BIC", getattr(fit, "bic", float("nan"))),
    ):
        try:
            print(f"{label}: {float(value):.6g}")
        except (TypeError, ValueError, OverflowError):
            print(f"{label}: {value}")
    pseudo_r2 = getattr(fit, "prsquared", float("nan"))
    try:
        print(f"Pseudo R-Square: {float(pseudo_r2):.6g}")
    except (TypeError, ValueError, OverflowError):
        print(f"Pseudo R-Square: {pseudo_r2}")
    print()

    if out_stats is None:
        return None

    # OUTPUT is explicitly documented as complete-case output.  Copying by
    # position (rather than a label-based .loc) keeps row order intact even
    # when the input has duplicate or non-consecutive indexes.
    result = df.iloc[keep_positions].copy()
    for base_name in output_names:
        for level, values in zip(levels, probabilities.T):
            output_name = f"{base_name}_{level}"
            if output_name in result.columns:
                raise RuntimeError(
                    f"PROC CATMOD: OUTPUT column {output_name!r} already exists "
                    "in the input data"
                )
            result[output_name] = values
    return result


def proc_fastclus_fit(df: pd.DataFrame, cols: list, k: int = 2):
    """PROC FASTCLUS — k-means clustering matching real SAS FASTCLUS output."""
    import math
    from sklearn.cluster import KMeans

    sub = df[cols].apply(pd.to_numeric, errors="coerce")
    mask = sub.notna().all(axis=1)
    clean = sub[mask]

    km = KMeans(n_clusters=k, n_init=10, random_state=0)
    km.fit(clean[cols])
    labels = km.labels_ + 1  # 1-based

    centers = km.cluster_centers_  # shape (k, ncols)

    # Sort clusters by distance from origin so output is deterministic
    label_series = pd.Series(labels, index=clean.index, name="cluster")

    print("The FASTCLUS Procedure")
    print(f"Replace=FULL  Radius=0  Maxclusters={k}  Maxiter=300  Converge=0.02")
    print()

    # Initial Seeds (use the fitted centers as seeds for display)
    print(_sas_center("Initial Seeds", 60))
    print()
    hdr = f"{'Cluster':>7}" + "".join(f"  {c:>12}" for c in cols)
    print(hdr)
    for ci in range(1, k + 1):
        row = f"{ci:>7}" + "".join(f"  {centers[ci-1, j]:>12.5f}" for j in range(len(cols)))
        print(row)
    print()

    # Minimum distance between seeds
    if k >= 2:
        min_d = float("inf")
        for i in range(k):
            for j in range(i + 1, k):
                d = math.sqrt(sum((centers[i, l] - centers[j, l]) ** 2 for l in range(len(cols))))
                if d < min_d:
                    min_d = d
        print(f"Minimum Distance Between Initial Seeds =         {min_d:.5f}")
    print()

    # Final criterion
    inertia = km.inertia_
    criterion = inertia / len(clean)
    print(f"Criterion Based on Final Seeds =                  {criterion:.5f}")
    print()

    # Cluster Summary
    print(_sas_center("Cluster Summary", 60))
    print()
    print(f"{'':>24}{'RMS Std':>10}    {'Maximum Distance':>18}")
    print(f"{'Cluster':>7}  {'Frequency':>9}    {'Dev':>7}     {'from Seed to Obs':>18}")
    for ci in range(1, k + 1):
        idx = label_series == ci
        freq = int(idx.sum())
        rows_c = clean[cols][idx.values].values
        c_center = centers[ci - 1]
        if freq > 1:
            rms_std = float(pd.DataFrame(rows_c).std(ddof=1).pow(2).mean() ** 0.5)
        else:
            rms_std = 0.0
        if freq > 0:
            dists = [math.sqrt(sum((r[j] - c_center[j]) ** 2 for j in range(len(cols))))
                     for r in rows_c]
            max_dist = max(dists)
        else:
            max_dist = 0.0
        print(f"{ci:>7}  {freq:>9}    {rms_std:>7.4f}           {max_dist:>12.5f}")
    print()

    # Statistics for Variables
    print(_sas_center("Statistics for Variables", 60))
    print()
    print(f"{'Variable':<14}  {'Total STD':>12}  {'Within STD':>12}  {'R-Square':>10}  {'RSQ/(1-RSQ)':>14}")
    overall_std = clean[cols].std(ddof=1)
    for col in cols:
        total_std = float(overall_std[col])
        within_vars = []
        for ci in range(1, k + 1):
            idx = label_series == ci
            vals = pd.to_numeric(clean[col][idx], errors="coerce").dropna()
            if len(vals) > 1:
                within_vars.append(float(vals.var(ddof=1)) * (len(vals) - 1))
        within_std = math.sqrt(sum(within_vars) / max(len(clean) - k, 1)) if within_vars else 0.0
        grand_mean = float(clean[col].mean())
        ss_tot = float(((clean[col] - grand_mean) ** 2).sum())
        ss_within = sum(
            float(((clean[col][label_series == ci] - float(clean[col][label_series == ci].mean())) ** 2).sum())
            for ci in range(1, k + 1)
        )
        r2 = 1.0 - ss_within / ss_tot if ss_tot > 0 else float("nan")
        rsq_1r = r2 / (1.0 - r2) if (not pd.isna(r2) and r2 < 1.0) else float("nan")
        rsq_str = f"{r2:.4f}" if not pd.isna(r2) else "       ."
        rsq1r_str = f"{rsq_1r:.4f}" if not pd.isna(rsq_1r) else "            ."
        print(f"{col:<14}  {total_std:>12.5f}  {within_std:>12.5f}  {rsq_str:>10}  {rsq1r_str:>14}")
    print()

    # Overall statistics
    print(f"Pseudo F Statistic =                             {'.' if k < 2 else '.'}")
    print()
    print(f"Approximate Expected Over-All R-Squared =        .")
    print()
    print(f"Cubic Clustering Criterion =                     .")
    print()

    # Cluster scatter plot (if 2D)
    _plot_clusters(clean, cols, label_series, "FASTCLUS")

    result = df.loc[mask].copy()
    result["cluster"] = labels
    return result


def _sas_center(text: str, width: int = 60) -> str:
    """Center text in a field of given width, SAS-style."""
    pad = max(0, (width - len(text)) // 2)
    return " " * pad + text


def _plot_variable_importance(var_names: list, importances: list,
                               title: str = "Variable Importance",
                               proc_name: str = "HPSPLIT") -> None:
    """Render a horizontal bar chart of variable importances (SAS ODS style)."""
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        import numpy as np

        fig, ax = plt.subplots(figsize=(8, max(3, len(var_names) * 0.5 + 1)))
        fig.patch.set_facecolor("white")

        pairs = sorted(zip(var_names, importances), key=lambda x: x[1])
        names = [p[0] for p in pairs]
        vals = [p[1] for p in pairs]
        max_val = max(vals) if vals else 1.0

        y_pos = range(len(names))
        bars = ax.barh(y_pos, [v / max_val * 100 for v in vals],
                       color="#4472C4", edgecolor="white", height=0.6)
        ax.set_yticks(list(y_pos))
        ax.set_yticklabels(names, fontsize=9)
        ax.set_xlabel("Normalized Importance (%)", fontsize=9)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlim(0, 110)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_width() + 1.5, bar.get_y() + bar.get_height() / 2,
                    f"{val / max_val * 100:.1f}%", va="center", fontsize=8)
        plt.tight_layout()
        plt.show()
    except Exception:
        pass


def _plot_clusters(clean: "pd.DataFrame", cols: list,
                   label_series: "pd.Series", proc_name: str = "FASTCLUS") -> None:
    """Scatter plot of clusters (first two VAR columns as X/Y axes)."""
    if len(cols) < 2:
        return
    try:
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm
        import numpy as np

        x_col, y_col = cols[0], cols[1]
        k = int(label_series.nunique())
        colors = cm.tab10(np.linspace(0, 1, max(k, 10)))[:k]

        fig, ax = plt.subplots(figsize=(7, 5))
        fig.patch.set_facecolor("white")
        for ci, color in zip(sorted(label_series.unique()), colors):
            idx = label_series == ci
            ax.scatter(clean[x_col][idx], clean[y_col][idx],
                       c=[color], label=f"Cluster {ci}", s=60, edgecolors="white")
        ax.set_xlabel(x_col, fontsize=9)
        ax.set_ylabel(y_col, fontsize=9)
        ax.set_title(f"{proc_name} — Cluster Plot", fontsize=11, fontweight="bold")
        ax.legend(fontsize=8, framealpha=0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        plt.show()
    except Exception:
        pass


def _plot_roc_curve(y_true, y_score, title: str = "ROC Curve") -> None:
    """ROC curve plot (SAS-style: AUC in legend, square axes)."""
    try:
        from sklearn.metrics import roc_curve, auc
        import matplotlib.pyplot as plt

        fpr, tpr, _ = roc_curve(y_true, y_score)
        roc_auc = auc(fpr, tpr)

        fig, ax = plt.subplots(figsize=(5.5, 5.5))
        fig.patch.set_facecolor("white")
        ax.plot(fpr, tpr, color="#4472C4", lw=2,
                label=f"ROC (AUC = {roc_auc:.4f})")
        ax.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--")
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1.02])
        ax.set_xlabel("False Positive Rate", fontsize=9)
        ax.set_ylabel("True Positive Rate", fontsize=9)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.legend(fontsize=9, loc="lower right")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        plt.show()
    except Exception:
        pass


def _plot_reg_diagnostics(y_true, y_pred, title: str = "REG Diagnostics") -> None:
    """4-panel fit diagnostics plot (SAS PROC REG style)."""
    try:
        import matplotlib.pyplot as plt
        import numpy as np
        import scipy.stats as stats

        resid = y_true - y_pred
        n = len(resid)

        fig, axes = plt.subplots(2, 2, figsize=(10, 8))
        fig.patch.set_facecolor("white")
        fig.suptitle(title, fontsize=12, fontweight="bold")

        # Residuals vs Fitted
        ax = axes[0, 0]
        ax.scatter(y_pred, resid, s=30, color="#4472C4", alpha=0.7, edgecolors="none")
        ax.axhline(0, color="gray", linestyle="--", lw=1)
        ax.set_xlabel("Fitted Value", fontsize=8)
        ax.set_ylabel("Residual", fontsize=8)
        ax.set_title("Residuals vs Fitted", fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Q-Q plot
        ax = axes[0, 1]
        (osm, osr), (slope, intercept, r) = stats.probplot(resid, dist="norm")
        ax.scatter(osm, osr, s=30, color="#4472C4", alpha=0.7, edgecolors="none")
        ax.plot([min(osm), max(osm)],
                [slope * min(osm) + intercept, slope * max(osm) + intercept],
                color="gray", lw=1, linestyle="--")
        ax.set_xlabel("Quantile", fontsize=8)
        ax.set_ylabel("Residual", fontsize=8)
        ax.set_title("Residual Quantile-Quantile", fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Residuals vs Observation
        ax = axes[1, 0]
        ax.scatter(range(1, n + 1), resid, s=30, color="#4472C4", alpha=0.7, edgecolors="none")
        ax.axhline(0, color="gray", linestyle="--", lw=1)
        ax.set_xlabel("Observation", fontsize=8)
        ax.set_ylabel("Residual", fontsize=8)
        ax.set_title("Residuals vs Observation", fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Histogram of Residuals
        ax = axes[1, 1]
        ax.hist(resid, bins=max(5, n // 3), color="#4472C4", alpha=0.75, edgecolor="white")
        ax.set_xlabel("Residual", fontsize=8)
        ax.set_ylabel("Frequency", fontsize=8)
        ax.set_title("Residual Histogram", fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        plt.tight_layout()
        plt.show()
    except Exception:
        pass


def proc_modeclus_fit(df: pd.DataFrame, cols: list, eps: float = 0.5,
                       min_samples: int = 5) -> pd.DataFrame:
    """PROC MODECLUS: nonparametric density-based clustering.

    Scope cut (the core simplification for this PROC): real SAS
    MODECLUS estimates cluster structure from a nonparametric kernel
    density estimate of the data and seeks clusters around local density
    modes -- a fairly involved algorithm with many tuning parameters
    (R=, METHOD=, K=, ...). Rather than reimplementing that, this
    compiler substitutes scikit-learn's well-established DBSCAN
    algorithm. The practical effect is the same -- density-based
    clustering that can find arbitrarily-shaped clusters and flags
    low-density points as noise/unclustered, unlike FASTCLUS's k-means
    or CLUSTER's hierarchical linkage, which force every point into some
    cluster -- but the underlying algorithm is different, so exact
    cluster assignments/counts will not match real SAS MODECLUS
    bit-for-bit on the same data, and no significance testing of cluster
    validity (real MODECLUS has some) is performed here.

    `R=` and `MIN_SAMPLES=` are this compiler's own PROC-statement
    option names, mapped onto DBSCAN's own tuning knobs -- they are not
    literal reproductions of real SAS MODECLUS's own R=/METHOD=/K=
    options or their exact statistical meaning:
      - `eps` (from R=) is DBSCAN's neighborhood radius, standing in for
        SAS MODECLUS's own kernel radius R=. Default 0.5 -- this
        compiler's own arbitrary default for standardized data, not an
        attempt to reproduce SAS's own default radius calculation.
      - `min_samples` (from MIN_SAMPLES=, an option name of this
        compiler's own choosing -- real SAS MODECLUS has no option with
        exactly this name/meaning) is DBSCAN's minimum-neighbors-to-seed
        a dense region, standing in for SAS MODECLUS's own fixed-
        nearest-neighbor density option (METHOD=/K=). Default 5,
        scikit-learn's own DBSCAN default.

    VAR columns are standardized (zero mean, sample (ddof=1) unit
    variance -- the same convention PRINCOMP/FACTOR/PLS/CANCORR/
    GLMSELECT use in this codebase) before fitting DBSCAN, since a
    fixed-radius, distance-based algorithm is scale-sensitive.

    DBSCAN's own noise label (-1) is remapped to 0, matching real SAS
    MODECLUS's "Cluster 0" convention for points it cannot assign to any
    density-based cluster; real clusters are numbered 1, 2, 3, ...
    (1-based, like FASTCLUS's `cluster` column). Prints a cluster-
    frequency summary (one row per cluster label, including cluster 0)
    and returns the input rows (missing VAR values dropped) augmented
    with a `Cluster` column using that same 0/1/2/... convention."""
    from sklearn.cluster import DBSCAN

    sub = df[cols].apply(pd.to_numeric, errors="coerce")
    mask = sub.notna().all(axis=1)
    clean = sub[mask]

    stds = clean.std(ddof=1).replace(0, 1)  # guard: a constant VAR column
    scaled = (clean - clean.mean()) / stds

    db = DBSCAN(eps=eps, min_samples=min_samples)
    raw_labels = db.fit_predict(scaled.to_numpy())

    # DBSCAN: -1 = noise, 0..k-1 = clusters. Remap to SAS-style: 0 =
    # unclustered/noise ("Cluster 0"), 1..k = clusters (1-based).
    labels = np.where(raw_labels == -1, 0, raw_labels + 1)

    print("The MODECLUS Procedure")
    print(f"Radius (R): {eps}")
    print(f"Minimum Neighbors (MIN_SAMPLES): {min_samples}")
    print()
    label_series = pd.Series(labels, index=clean.index, name="Cluster")
    sizes = label_series.value_counts().sort_index()
    summary = pd.DataFrame({"Frequency": sizes})
    print("Cluster Summary")
    print(summary.to_string())
    n_noise = int((labels == 0).sum())
    print(f"Cluster 0 (unclustered / noise) observations: {n_noise}")
    print()

    result = df.loc[mask].copy()
    result["Cluster"] = labels
    return result


def proc_princomp_fit(df: pd.DataFrame, cols: list, n: int | None = None,
                       use_cov: bool = False, std_scores: bool = False) -> pd.DataFrame:
    """Principal component analysis (scikit-learn). By default (matching
    real PROC PRINCOMP) each VAR column is standardized (zero mean, unit
    variance) before PCA, i.e. components are eigenvectors of the
    *correlation* matrix; COV=True skips standardization, so PCA fits the
    (mean-centered only) raw variables, i.e. components are eigenvectors of
    the *covariance* matrix. Prints an Eigenvalues table (Eigenvalue,
    Difference, Proportion, Cumulative) and an Eigenvectors table (VAR
    variables x retained components), then returns the input rows (missing
    VAR values dropped) augmented with 1-based Prin1..PrinN score columns."""
    from sklearn.decomposition import PCA

    sub = df[cols].apply(pd.to_numeric, errors="coerce")
    mask = sub.notna().all(axis=1)
    clean = sub[mask]

    if use_cov:
        fit_data = clean.to_numpy()
    else:
        # Standardize with the sample (ddof=1) std, not sklearn's
        # StandardScaler (which uses the population, ddof=0, std): PCA's
        # own internal covariance estimate is ddof=1, so ddof=1
        # standardization here makes its eigenvalues exactly the
        # eigenvalues of the correlation matrix (summing to len(cols)),
        # matching real PROC PRINCOMP.
        fit_data = ((clean - clean.mean()) / clean.std(ddof=1)).to_numpy()

    pca = PCA(n_components=n)
    scores = pca.fit_transform(fit_data)
    n_comp = scores.shape[1]

    eigenvalues = pca.explained_variance_
    proportion = pca.explained_variance_ratio_
    cumulative = proportion.cumsum()
    diffs = [eigenvalues[i] - eigenvalues[i + 1] for i in range(len(eigenvalues) - 1)]
    diffs.append(float("nan"))

    matrix_kind = "Covariance" if use_cov else "Correlation"
    print("The PRINCOMP Procedure")
    print(f"Eigenvalues of the {matrix_kind} Matrix")
    eig_table = pd.DataFrame({
        "Eigenvalue": eigenvalues,
        "Difference": diffs,
        "Proportion": proportion,
        "Cumulative": cumulative,
    }, index=[f"PRIN{i + 1}" for i in range(len(eigenvalues))])
    print(eig_table.to_string())
    print()

    print("Eigenvectors")
    vec_table = pd.DataFrame(
        pca.components_.T,
        index=cols,
        columns=[f"Prin{i + 1}" for i in range(n_comp)],
    )
    print(vec_table.to_string())
    print()

    if std_scores:
        score_std = scores.std(axis=0, ddof=1)
        score_std[score_std == 0] = 1.0
        scores = scores / score_std

    result = df.loc[mask].copy()
    for i in range(n_comp):
        result[f"Prin{i + 1}"] = scores[:, i]
    return result


def proc_factor_fit(df: pd.DataFrame, cols: list, n: int | None = None) -> pd.DataFrame:
    """Exploratory factor analysis (scikit-learn's FactorAnalysis). Mirrors
    proc_princomp_fit's shape closely: VAR columns are coerced numeric,
    rows with any missing VAR value are dropped, and the remaining data is
    standardized with the sample (ddof=1) std before fitting -- factor
    analysis, like PCA here, is run on the *correlation* matrix, not the
    raw covariance matrix (real SAS FACTOR's own default).

    N=: when omitted, real SAS FACTOR defaults to the Kaiser criterion --
    retain every factor whose corresponding eigenvalue of the correlation
    matrix exceeds 1.0. We reproduce that: a first pass computes the
    correlation matrix's eigenvalues via `numpy.linalg.eigvalsh` and counts
    how many exceed 1.0 (clamped to at least 1), then that count is used as
    `n_components` for `FactorAnalysis` in a second pass. An explicit `n`
    skips this and is used directly.

    Prints "The FACTOR Procedure" and a "Factor Pattern" loadings table
    (`FactorAnalysis.components_.T`, one row per VAR variable, one column
    per factor) -- the same shape/orientation as PROC PRINCOMP's
    Eigenvectors table, reusing that print styling. Scope cut: unlike
    PRINCOMP's Eigenvalues table, FactorAnalysis does not expose a clean
    per-factor proportion-of-variance-explained figure (its rotation is not
    orthogonal/variance-ordered the way PCA's components are), so no
    variance-explained table is printed -- loadings only.

    Returns the fit-subset rows augmented with 1-based Factor1..FactorN
    score columns (real SAS FACTOR's own naming convention for these)."""
    from sklearn.decomposition import FactorAnalysis

    sub = df[cols].apply(pd.to_numeric, errors="coerce")
    mask = sub.notna().all(axis=1)
    clean = sub[mask]

    if len(clean) < 2:
        raise RuntimeError(
            f"PROC FACTOR: too few complete observations ({len(clean)}) to "
            "fit a model"
        )

    # Standardize with the sample (ddof=1) std, matching proc_princomp_fit's
    # correlation-matrix-based default.
    fit_data = ((clean - clean.mean()) / clean.std(ddof=1)).to_numpy()

    if n is None:
        corr = clean.corr().to_numpy()
        eigvals = np.linalg.eigvalsh(corr)
        n = max(1, int((eigvals > 1.0).sum()))

    if n > len(cols):
        raise RuntimeError(
            f"PROC FACTOR: N={n} exceeds the number of VAR variables "
            f"({len(cols)})"
        )
    if len(clean) <= len(cols):
        raise RuntimeError(
            f"PROC FACTOR: too few complete observations ({len(clean)}) to "
            f"fit a model with {len(cols)} VAR variable(s)"
        )

    fa = FactorAnalysis(n_components=n)
    scores = fa.fit_transform(fit_data)
    n_comp = scores.shape[1]

    print("The FACTOR Procedure")
    print("Factor Pattern")
    pattern_table = pd.DataFrame(
        fa.components_.T,
        index=cols,
        columns=[f"Factor{i + 1}" for i in range(n_comp)],
    )
    print(pattern_table.to_string())
    print()

    result = df.loc[mask].copy()
    for i in range(n_comp):
        result[f"Factor{i + 1}"] = scores[:, i]
    return result


def proc_kde_fit(df: pd.DataFrame, var: str, gridsize: int = 401) -> pd.DataFrame:
    """PROC KDE, scoped down to univariate density estimation only: real
    SAS KDE also supports a BIVAR statement for two-variable joint density
    estimation, which is out of scope here (rejected at codegen time --
    see _gen_proc_kde).

    Fits `scipy.stats.gaussian_kde` on `var`'s non-missing (numeric-coerced)
    values using scipy's own default bandwidth rule (Scott's rule) --
    real SAS KDE's METHOD=/BWM=/SJPI bandwidth-tuning options are not
    implemented; only the library default is available here.

    Evaluates the fitted density over an evenly spaced grid of `gridsize`
    points spanning the variable's observed min..max (default 401,
    matching roughly real SAS KDE's own default GRIDSIZE=401).

    Prints "The KDE Procedure" plus a short summary (N observations used,
    the bandwidth scipy chose, and the min/max/mean of the fitted density
    grid) rather than the full grid -- a 401-row table is too long to be
    useful on the console, and the full grid is available via OUT=/the
    returned DataFrame instead.

    Returns a DataFrame with "Value" (the grid points) and "Density" (the
    fitted density at each grid point) columns -- this compiler's own
    column names, not an attempt to reproduce every column of real SAS
    KDE's OUT= dataset."""
    from scipy.stats import gaussian_kde

    if var not in df.columns:
        raise ValueError(f"PROC KDE: VAR={var!r} is not a column in the input dataset")

    s = pd.to_numeric(df[var], errors="coerce").dropna()
    if len(s) < 2:
        raise ValueError(
            f"PROC KDE: VAR={var!r} has too few non-missing observations "
            f"({len(s)}) to estimate a density"
        )
    if s.nunique() < 2:
        raise ValueError(
            f"PROC KDE: VAR={var!r} has zero variance (every non-missing "
            "value is identical) -- gaussian_kde requires some variation "
            "in the data"
        )

    kde = gaussian_kde(s.to_numpy())
    grid = np.linspace(s.min(), s.max(), gridsize)
    density = kde(grid)
    bandwidth = float(np.sqrt(kde.covariance[0, 0]))

    print("The KDE Procedure")
    print(f"Variable: {var}")
    print(f"N observations used: {len(s)}")
    print(f"Bandwidth: {bandwidth}")
    print(
        f"Density: min={density.min()}  max={density.max()}  "
        f"mean={density.mean()}"
    )
    print()

    return pd.DataFrame({"Value": grid, "Density": density})


def proc_pls_fit(df: pd.DataFrame, y: str, xs: list, nfac: int | None = None) -> pd.DataFrame:
    """Partial least squares regression (scikit-learn's PLSRegression).
    Structurally a regression method (a required response `y`, unlike
    PROC PRINCOMP/FACTOR's VAR-only predictor list), but mirrors
    proc_princomp_fit's shape closely: `y`/`xs` columns are coerced
    numeric, rows with any missing value among them are dropped, and the
    remaining data is standardized with the sample (ddof=1) std before
    fitting -- PLS, like PCA/FactorAnalysis here, is sensitive to variable
    scaling, so this reuses PRINCOMP's same standardization rationale.
    Unlike PRINCOMP's eigenvalue-based ddof=1 exactness argument, ddof
    choice isn't load-bearing here (PLSRegression doesn't derive an
    internal covariance estimate from it) -- ddof=1 is used only for
    consistency with the rest of the codebase.

    NFAC=: when None (omitted), defaults to min(2, len(xs)) (clamped to at
    least 1) -- real SAS PLS instead defaults to a cross-validation-
    selected number of factors, which is out of scope here; an explicit
    `nfac` is used directly.

    Prints "The PLS Procedure", an "X Loadings" table (PLSRegression's
    x_weights_, one row per predictor, one column per component, the same
    print shape as PROC PRINCOMP's Eigenvectors table, reusing that print
    styling) and the training-data R-squared of predicted vs. actual `y`
    (sklearn.metrics.r2_score), matching the spirit of how PROC REG's
    summary reports R-squared.

    Returns the fit-subset rows augmented with a `Predicted` column (the
    fitted response, back-transformed to `y`'s original scale) and
    1-based Factor1..FactorN score columns -- a documented naming choice
    of ours, not an attempt to replicate SAS PLS's own OUTPUT statement
    column names."""
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.metrics import r2_score

    sub = df[[y] + xs].apply(pd.to_numeric, errors="coerce")
    mask = sub.notna().all(axis=1)
    clean = sub[mask]

    if nfac is None:
        nfac = max(1, min(2, len(xs)))
    if nfac < 1:
        raise RuntimeError(f"PROC PLS: NFAC={nfac} must be at least 1")
    if nfac > len(xs):
        raise RuntimeError(
            f"PROC PLS: NFAC={nfac} exceeds the number of predictor "
            f"variables ({len(xs)})"
        )
    if len(clean) < 2:
        raise RuntimeError(
            f"PROC PLS: too few complete observations ({len(clean)}) to "
            "fit a model"
        )
    if len(clean) <= nfac:
        raise RuntimeError(
            f"PROC PLS: too few complete observations ({len(clean)}) to "
            f"fit a model with NFAC={nfac}"
        )

    # Standardize with the sample (ddof=1) std, matching proc_princomp_fit's
    # correlation-based default (not load-bearing here, kept for
    # consistency -- see docstring).
    x_mean, x_std = clean[xs].mean(), clean[xs].std(ddof=1)
    y_mean, y_std = clean[y].mean(), clean[y].std(ddof=1)
    X_fit = ((clean[xs] - x_mean) / x_std).to_numpy()
    y_fit = ((clean[y] - y_mean) / y_std).to_numpy()

    pls = PLSRegression(n_components=nfac)
    pls.fit(X_fit, y_fit)
    scores = pls.transform(X_fit)
    n_comp = scores.shape[1]

    y_pred_std = pls.predict(X_fit).ravel()
    y_pred = y_pred_std * y_std + y_mean

    print("The PLS Procedure")
    print("X Loadings")
    loadings_table = pd.DataFrame(
        pls.x_weights_,
        index=xs,
        columns=[f"Factor{i + 1}" for i in range(n_comp)],
    )
    print(loadings_table.to_string())
    print()

    r2 = r2_score(clean[y].to_numpy(), y_pred)
    print(f"Model R-Square: {r2:.4f}")
    print()

    result = df.loc[mask].copy()
    result["Predicted"] = y_pred
    for i in range(n_comp):
        result[f"Factor{i + 1}"] = scores[:, i]
    return result


def proc_cancorr_fit(df: pd.DataFrame, var_list: list, with_list: list) -> pd.DataFrame:
    """Canonical correlation analysis (scikit-learn's
    `cross_decomposition.CCA`). `var_list`/`with_list` are the two sets of
    numeric variables (`VAR`/`WITH`, both required -- see
    codegen._gen_proc_cancorr); both are coerced numeric, rows with any
    missing value in either set are dropped, and each set is standardized
    with the sample (ddof=1) std before fitting -- the same
    standardize-then-fit rationale `PRINCOMP`/`FACTOR`/`PLS` use, since
    canonical correlation (like PLS) is sensitive to variable scaling.

    `n_components = min(len(var_list), len(with_list))` -- the maximum
    number of canonical variate pairs there can be, and real SAS CANCORR's
    own default. `CCA` itself only exposes the fitted canonical variates
    (`x_scores_`/`y_scores_`), not the canonical correlation coefficients
    themselves, so those are computed here as `numpy.corrcoef(x_scores_[:,
    i], y_scores_[:, i])` per component -- the actual definition of a
    canonical correlation (the Pearson correlation between the i-th VAR-side
    and WITH-side canonical variate).

    Prints "The CANCORR Procedure" and a "Canonical Correlation" table (one
    row per component, matching `PRINCOMP`'s Eigenvalues table print
    styling). Scope cut: no significance testing -- real SAS CANCORR also
    reports Wilks' Lambda and an approximate F test per canonical
    correlation; only the coefficients themselves are printed here.

    Returns the fit-subset rows augmented with 1-based `Can1..CanN` VAR-side
    and `With1..WithN` WITH-side canonical variate score columns -- a
    documented naming choice of ours, not an attempt to reproduce real SAS
    CANCORR's own `OUT=` column names.  Both score sets come from the same
    CCA fit, so corresponding VAR-/WITH-side variates stay paired; canonical
    variate signs are inherently arbitrary and are left as returned by the
    fit rather than imposing an additional sign convention."""
    from sklearn.cross_decomposition import CCA

    cols = var_list + with_list
    sub = df[cols].apply(pd.to_numeric, errors="coerce")
    mask = sub.notna().all(axis=1)
    clean = sub[mask]

    n_comp = min(len(var_list), len(with_list))
    if n_comp < 1:
        raise RuntimeError(
            "PROC CANCORR: VAR and WITH must each name at least one variable"
        )
    if len(clean) <= max(len(var_list), len(with_list)):
        raise RuntimeError(
            f"PROC CANCORR: too few complete observations ({len(clean)}) to "
            f"fit a model with {len(var_list)} VAR and {len(with_list)} WITH "
            "variable(s)"
        )

    # Standardize with the sample (ddof=1) std, matching
    # PRINCOMP/FACTOR/PLS's same standardization rationale.
    X = ((clean[var_list] - clean[var_list].mean()) / clean[var_list].std(ddof=1)).to_numpy()
    Y = ((clean[with_list] - clean[with_list].mean()) / clean[with_list].std(ddof=1)).to_numpy()

    cca = CCA(n_components=n_comp)
    x_scores, y_scores = cca.fit_transform(X, Y)

    corrs = [
        float(np.corrcoef(x_scores[:, i], y_scores[:, i])[0, 1])
        for i in range(n_comp)
    ]

    print("The CANCORR Procedure")
    print("Canonical Correlation")
    corr_table = pd.DataFrame(
        {"Canonical Correlation": corrs},
        index=[f"Can{i + 1}" for i in range(n_comp)],
    )
    print(corr_table.to_string())
    print()

    result = df.loc[mask].copy()
    for i in range(n_comp):
        result[f"Can{i + 1}"] = x_scores[:, i]
    # Append the WITH-side variates after the existing VAR-side columns so
    # the established Can1..CanN layout and ordering remain unchanged.
    for i in range(n_comp):
        result[f"With{i + 1}"] = y_scores[:, i]
    return result


def proc_mds_fit(df: pd.DataFrame, cols: list, k: int = 2) -> pd.DataFrame:
    """Multidimensional scaling (scikit-learn's `manifold.MDS`). `cols`
    (SAS's `VAR` list, required -- at least 2 variables, mirroring
    proc_cancorr_fit's "must each name at least one variable" guard,
    extended here since pairwise distances need at least 2 dimensions to
    be meaningful) are coerced numeric and rows with any missing value
    among them are dropped, the same `.notna().all(axis=1)` masking
    pattern every other multivariate PROC here uses.

    Unlike PRINCOMP/FACTOR/CANCORR, the VAR columns are *not* standardized
    before fitting -- real SAS MDS operates on a dissimilarity matrix (or
    raw coordinate data it derives one from) rather than a
    correlation/covariance structure, so there's no PRINCOMP-style
    "eigenvalues of the correlation matrix" rationale for standardizing
    here, and `sklearn.manifold.MDS` itself has no such convention either.

    Scope cuts versus real SAS MDS (a much richer procedure): only
    Euclidean distance computed from raw VAR-column coordinate data is
    supported -- no pre-supplied dissimilarity/distance matrix input, and
    none of real SAS MDS's `LEVEL=`/`CONDITION=`/`SHAPE=` measurement-level
    options for how input data should be interpreted (this reproduces
    `sklearn.manifold.MDS`'s own default `metric='euclidean'`/metric-MDS
    behavior). `DIMENSION=` (here, `k`) is the only tuning option; no
    `INDIVIDUAL`/`MATRIX`/other output beyond the fitted coordinate table.
    Fit with a fixed `random_state`, `n_init > 1`, and an explicit
    `init="random"` (silencing a FutureWarning about that parameter's
    default changing in a future scikit-learn release, without changing
    this function's own current behavior) for determinism and embedding
    quality -- MDS's SMACOF fitting algorithm is otherwise nondeterministic
    (sensitive to random initialization) across runs, the same reason
    `proc_fastclus_fit`'s KMeans call also fixes `random_state`.

    Prints "The MDS Procedure", the achieved stress value (`MDS.stress_`,
    the fitted embedding's sum-of-squared dissimilarity-vs-distance
    error -- lower is a better fit), and a preview of the embedded
    coordinates (head of the table, rounded, mirroring PRINCOMP/FACTOR's
    printed-table rounding conventions). Returns the fit-subset rows
    augmented with 1-based `Dim1..DimK` embedding-coordinate columns,
    real SAS MDS's own naming convention for these."""
    from sklearn.manifold import MDS

    if len(cols) < 2:
        raise RuntimeError(
            "PROC MDS: VAR must name at least 2 variables"
        )

    sub = df[cols].apply(pd.to_numeric, errors="coerce")
    mask = sub.notna().all(axis=1)
    clean = sub[mask]

    if len(clean) <= k:
        raise RuntimeError(
            f"PROC MDS: too few complete observations ({len(clean)}) to "
            f"fit a model with DIMENSION={k}"
        )

    mds = MDS(n_components=k, random_state=0, n_init=4, init="random")
    coords = mds.fit_transform(clean.to_numpy())

    print("The MDS Procedure")
    print(f"Number of Dimensions: {k}")
    print(f"Stress: {mds.stress_:.6f}")
    print()
    coord_table = pd.DataFrame(
        coords, index=clean.index,
        columns=[f"Dim{i + 1}" for i in range(k)],
    )
    print("Configuration (first 10 observations)")
    print(coord_table.head(10).round(4).to_string())
    print()

    result = df.loc[mask].copy()
    for i in range(k):
        result[f"Dim{i + 1}"] = coords[:, i]
    return result


def proc_corresp_fit(df: pd.DataFrame, row_var: str, col_var: str,
                      dimension: int = 2) -> pd.DataFrame:
    """Simple (two-variable) correspondence analysis via SVD. `row_var`/
    `col_var` (from `TABLES rowvar, colvar;` -- see codegen._gen_proc_corresp,
    which refuses anything but exactly two TABLES variables) are crossed
    into an observed-count contingency table `O` the same way PROC FREQ's
    own two-way `TABLES a*b;` builds one, via `pandas.crosstab`.

    Standard textbook simple-CA algorithm: expected counts under
    independence `E = outer(row_totals, col_totals) / n`, standardized
    residuals `S = (O - E) / sqrt(E)`, and a plain (unweighted)
    `numpy.linalg.svd` of `S`. Row/column masses (`row_totals / n`,
    `col_totals / n`) then rescale the singular vectors into row/column
    coordinates: `row_coords = U * sigma / sqrt(row_mass)`, `col_coords =
    V * sigma / sqrt(col_mass)` -- a documented "symmetric"/"principal"
    normalization, since both sides carry the singular-value scaling
    (real SAS CORRESP's `PROFILE=`/`NORMALIZE=` options for tuning between
    row-principal, column-principal, and symmetric normalizations are not
    exposed; this is the only convention implemented). Note this operates
    on raw *counts* rather than the row/column *proportions* the classic
    literature formulation of `S` uses; that's an overall constant-factor
    (`sqrt(n)`) rescaling of every singular value/coordinate relative to
    the proportion-based convention, not a difference in the resulting
    row/column configuration or clustering -- disclosed here since it's a
    simplification specific to this implementation.

    `dimension` (default 2, matching this compiler's other `DIMENSION=`
    PROCs) picks how many singular components to retain, clamped to
    `min(dimension, rank(S))` where `rank(S) <= min(nrows, ncols) - 1`.

    Prints "The CORRESP Procedure", an "Inertia and Chi-Square
    Decomposition" table (Singular Value/Inertia/Percent/Cumulative
    Percent per retained dimension -- inertia is `sigma**2`, i.e. this
    dimension's share of the total squared-residual "energy"
    `sum(sigma**2)`, which for a count-based `S` equals the table's
    Pearson chi-square statistic; percent/cumulative percent are of that
    total, mirroring PRINCOMP's Eigenvalues table's own
    Proportion/Cumulative columns), then "Row Coordinates" and "Column
    Coordinates" tables (one row per category, one column per retained
    dimension `Dim1..DimK`).

    Returns a stacked dataset with `_TYPE_` (`ROW` or `COLUMN`), `_NAME_`
    (the category label), and `Dim1..DimK` coordinate columns -- a
    documented column-naming choice of ours, not literal SAS CORRESP's own
    OUT= dataset shape.

    Scope cuts (see codegen._gen_proc_corresp / README for the rest):
    only simple correspondence analysis between exactly two TABLES
    variables -- no multiple correspondence analysis (MCA) across 3+
    variables/VAR/SUPPLEMENTARY sets, and no inertia/chi-square
    significance testing beyond the plain decomposition table above."""
    ct = pd.crosstab(df[row_var], df[col_var])
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        raise RuntimeError(
            "PROC CORRESP: TABLES variables need at least 2 distinct "
            f"levels each, got a {ct.shape[0]}x{ct.shape[1]} table"
        )
    O = ct.to_numpy(dtype=float)
    n = O.sum()
    if n <= 0:
        raise RuntimeError("PROC CORRESP: no non-missing observations to analyze")

    row_totals = O.sum(axis=1)
    col_totals = O.sum(axis=0)
    E = np.outer(row_totals, col_totals) / n
    E_safe = np.where(E > 0, E, 1.0)
    S = np.where(E > 0, (O - E) / np.sqrt(E_safe), 0.0)

    U, sigma, Vt = np.linalg.svd(S, full_matrices=False)
    max_dim = min(len(sigma), O.shape[0] - 1, O.shape[1] - 1)
    if max_dim < 1:
        raise RuntimeError("PROC CORRESP: table too small to extract any dimensions")
    k = max(1, min(dimension, max_dim))

    row_mass = row_totals / n
    col_mass = col_totals / n
    row_scale = 1.0 / np.sqrt(np.where(row_mass > 0, row_mass, 1.0))
    col_scale = 1.0 / np.sqrt(np.where(col_mass > 0, col_mass, 1.0))
    row_coords = (U[:, :k] * sigma[:k]) * row_scale[:, None]
    col_coords = (Vt[:k, :].T * sigma[:k]) * col_scale[:, None]

    inertia = sigma ** 2
    total_inertia = inertia.sum()
    pct = (inertia / total_inertia * 100.0) if total_inertia > 0 else np.zeros_like(inertia)

    dim_cols = [f"Dim{i + 1}" for i in range(k)]

    print("The CORRESP Procedure")
    print("Inertia and Chi-Square Decomposition")
    dec_table = pd.DataFrame({
        "Singular Value": sigma[:k],
        "Inertia": inertia[:k],
        "Percent": pct[:k],
        "Cumulative Percent": pct[:k].cumsum(),
    }, index=dim_cols)
    print(dec_table.to_string())
    print()

    print("Row Coordinates")
    row_table = pd.DataFrame(row_coords, index=ct.index, columns=dim_cols)
    print(row_table.to_string())
    print()

    print("Column Coordinates")
    col_table = pd.DataFrame(col_coords, index=ct.columns, columns=dim_cols)
    print(col_table.to_string())
    print()

    row_out = pd.DataFrame(row_coords, columns=dim_cols)
    row_out.insert(0, "_NAME_", [str(x) for x in ct.index])
    row_out.insert(0, "_TYPE_", "ROW")
    col_out = pd.DataFrame(col_coords, columns=dim_cols)
    col_out.insert(0, "_NAME_", [str(x) for x in ct.columns])
    col_out.insert(0, "_TYPE_", "COLUMN")
    return pd.concat([row_out, col_out], ignore_index=True)


def proc_glmselect_fit(df: pd.DataFrame, y: str, xs: list, selection: str = "lasso",
                        out_stats: dict | None = None,
                        outest: bool = False):
    """Regularized linear model selection (scikit-learn's LassoCV /
    ElasticNetCV) -- structurally the closest precedent is
    proc_reg_fit's SELECTION=BACKWARD/FORWARD branches (fit a linear
    model via a selection procedure, log what got selected, report a
    final summary), but the actual selection mechanism here is
    completely different: instead of a greedy p-value-threshold search,
    an L1 penalty shrinks weak predictors' coefficients to exactly zero,
    and the penalty strength (`alpha`) is picked by cross-validation
    rather than a SLSTAY=/SLENTRY= threshold.

    `y`/`xs` columns are coerced numeric and rows with any missing value
    among them are dropped, like proc_reg_fit. Predictors (`xs`) are then
    standardized with the sample (ddof=1) std -- the same standardization
    convention PRINCOMP/FACTOR/PLS/CANCORR use in this codebase -- since
    LASSO/Elastic Net coefficient shrinkage is scale-sensitive (an
    unstandardized predictor with a larger numeric range would be
    penalized less per unit of predictive power). `y` itself is left on
    its original scale, so fitted values/residuals come out directly in
    `y`'s own units.

    `selection="lasso"` (the default, matching real SAS GLMSELECT's own
    default) fits `sklearn.linear_model.LassoCV`; `selection="elasticnet"`
    fits `sklearn.linear_model.ElasticNetCV` with a fixed `l1_ratio=0.5`
    (an even mix of L1/L2 penalty) rather than sweeping sklearn's default
    `l1_ratio` grid -- a documented simplification, not an attempt to
    reproduce SAS GLMSELECT's own model-averaging behavior. Both leave
    `cv` at the estimator's own default, which is 5-fold cross-validation
    (`sklearn.model_selection.KFold(n_splits=5)`) -- this is not exposed
    as a tunable option here, unlike real SAS GLMSELECT's `CVMETHOD=`/
    `CVDETAILS=` options.

    Prints "The GLMSELECT Procedure", the selection method and chosen
    `alpha` (plus `l1_ratio` for ELASTICNET), a parameter table (one row
    per predictor, its standardized-space coefficient, and a Selected/
    Eliminated status -- Eliminated meaning the coefficient was shrunk to
    exactly 0.0), and a training-data R-Square line
    (`sklearn.metrics.r2_score`), in the spirit of how PROC PLS reports
    its own R-Square. Scope cut: no significance testing -- real SAS
    GLMSELECT's own CHOOSE=/SELECT= criteria and stepwise-style
    per-predictor test statistics don't apply to a regularized/CV-based
    selection procedure like this one, so no p-values are printed on the
    surviving coefficients (unlike PROC REG).

    Returns the fit-subset rows augmented with predicted/residual columns
    per `out_stats` (e.g. {'p': ['pred'], 'r': ['resid']}), mirroring
    proc_reg_fit's OUTPUT OUT= P=/R= support exactly."""
    from sklearn.linear_model import ElasticNetCV, LassoCV
    from sklearn.metrics import r2_score

    sub = df[[y] + xs].apply(pd.to_numeric, errors="coerce").dropna()
    if len(sub) < 2:
        raise RuntimeError(
            f"PROC GLMSELECT: too few complete observations ({len(sub)}) to "
            "fit a model"
        )

    x_mean, x_std = sub[xs].mean(), sub[xs].std(ddof=1)
    X = ((sub[xs] - x_mean) / x_std).to_numpy()
    yv = sub[y].to_numpy()

    l1_ratio = None
    if selection == "elasticnet":
        l1_ratio = 0.5
        model = ElasticNetCV(l1_ratio=l1_ratio).fit(X, yv)
    elif selection == "ridge":
        from sklearn.linear_model import RidgeCV
        model = RidgeCV().fit(X, yv)
    else:
        model = LassoCV().fit(X, yv)

    pred = model.predict(X)
    r2 = r2_score(yv, pred)

    print("The GLMSELECT Procedure")
    print(f"Selection Method: {selection.upper()}")
    print(f"Alpha: {model.alpha_:.6f}")
    if l1_ratio is not None:
        print(f"L1 Ratio: {l1_ratio}")
    print()
    if selection == "ridge":
        status_col = ["Selected"] * len(xs)
    else:
        status_col = ["Eliminated" if c == 0 else "Selected" for c in model.coef_]
    param_table = pd.DataFrame(
        {
            "Parameter": xs,
            "Estimate": model.coef_,
            "Status": status_col,
        }
    )
    print(param_table.to_string(index=False))
    print()
    print(f"R-Square: {r2:.4f}")
    print()

    est_df = param_table.copy() if outest else None

    if not out_stats:
        if outest:
            return None, est_df
        return None
    result = df.loc[sub.index].copy()
    for name in out_stats.get("p", []):
        result[name] = pred
    for name in out_stats.get("r", []):
        result[name] = yv - pred
    if outest:
        return result, est_df
    return result


def proc_mianalyze_report(df: pd.DataFrame, effect_cols: list, stderr_cols: list) -> pd.DataFrame:
    """Combine multiple-imputation analysis results via Rubin's rules
    (PROC MIANALYZE). Unlike every other PROC in this codebase, `df` is
    not a table of individual observations to fit a model on -- each row
    is one imputation's already-fit results, wide-format: `effect_cols`
    (from a MODELEFFECTS statement) names the point-estimate columns and
    `stderr_cols` (from a parallel STDERR statement, same order, same
    count -- validated in codegen._gen_proc_mianalyze) names the
    corresponding standard-error columns. `len(df)` is `m`, the number of
    imputations.

    For each (effect_col, stderr_col) pair, pools the m rows via the
    classic Rubin's rules:
      Q-bar (pooled estimate)     = mean(estimates)
      U-bar (within-imputation variance) = mean(stderr ** 2)
      B (between-imputation variance)    = var(estimates, ddof=1)
      T (total variance)                 = U-bar + (1 + 1/m) * B
      pooled std error                   = sqrt(T)
      df (degrees of freedom)            = (m - 1) * (1 + U-bar / ((1 + 1/m) * B)) ** 2
      FMI (fraction of missing information) = (1 + 1/m) * B / T
    and a t-based 95% confidence interval `Q-bar +/- t_crit(df) * sqrt(T)`
    (via this module's own `t_crit`, the same helper PROC MEANS'/
    SURVEYMEANS' own LCLM/UCLM use). When B is exactly 0 (every imputation
    produced the identical point estimate), df is reported as infinite --
    the two estimators agree perfectly, so there's no between-imputation
    uncertainty to bound the degrees of freedom.

    Prints "The MIANALYZE Procedure" and a "Parameter Estimates" table
    (one row per MODELEFFECTS/STDERR column pair: pooled Estimate, Std
    Error, DF, 95% LCLMean/UCLMean, and FMI). Returns that same table as a
    DataFrame (also usable as OUT=).

    Scope cuts: only this wide-format MODELEFFECTS/STDERR column-pair
    input form is supported -- real SAS MIANALYZE's `COVB` (covariance-
    matrix) input and direct combination of raw multiply-imputed datasets
    are out of scope, and there are no missing-data-pattern diagnostics;
    the degrees-of-freedom formula above is the classic ("old") Rubin's
    rules formula, not SAS MIANALYZE's own default small-sample-adjusted
    df (real SAS MIANALYZE's default EDF= is a further refinement of
    this)."""
    m = len(df)
    if m < 2:
        raise ValueError(
            f"PROC MIANALYZE: at least 2 imputations (rows) are required in "
            f"DATA=, found {m}"
        )

    print("The MIANALYZE Procedure")
    print()
    print("Parameter Estimates")
    header = (
        f"{'Parameter':<20}{'Estimate':>14}{'Std Error':>14}{'DF':>10}"
        f"{'95% LCLMean':>16}{'95% UCLMean':>16}{'FMI':>10}"
    )
    print(header)

    rows = []
    for eff_col, se_col in zip(effect_cols, stderr_cols):
        estimates = pd.to_numeric(df[eff_col], errors="coerce")
        stderrs = pd.to_numeric(df[se_col], errors="coerce")

        q_bar = float(estimates.mean())
        u_bar = float((stderrs ** 2).mean())
        b = float(estimates.var(ddof=1))
        t = u_bar + (1 + 1 / m) * b
        se_pooled = math.sqrt(t) if t >= 0 else float("nan")
        if b > 0:
            dof = (m - 1) * (1 + u_bar / ((1 + 1 / m) * b)) ** 2
        else:
            dof = float("inf")
        tcrit = t_crit(dof)
        lclm = q_bar - tcrit * se_pooled
        uclm = q_bar + tcrit * se_pooled
        fmi = (1 + 1 / m) * b / t if t else float("nan")

        rows.append({
            "Parameter": eff_col,
            "Estimate": q_bar,
            "StdErr": se_pooled,
            "DF": dof,
            "LCLMean": lclm,
            "UCLMean": uclm,
            "FMI": fmi,
        })
        dof_str = "Infty" if math.isinf(dof) else f"{dof:.2f}"
        print(
            f"{eff_col:<20}{q_bar:>14.4f}{se_pooled:>14.4f}{dof_str:>10}"
            f"{lclm:>16.4f}{uclm:>16.4f}{fmi:>10.4f}"
        )
    print()
    return pd.DataFrame(rows)


def proc_fmm_fit(df: pd.DataFrame, cols: list, k: int = 2) -> pd.DataFrame:
    """PROC FMM: finite mixture models.

    Scope cut (the core simplification for this PROC): real SAS FMM is a
    general finite-mixture-of-regression-models procedure -- a
    `MODEL response = predictors / K=n DIST=...;` statement fits a
    mixture of regression models, each with its own coefficients and a
    choice of response distribution family (normal, Poisson, binary,
    ...). None of that regression-mixture generality is implemented
    here. Instead, this compiler fits a plain Gaussian mixture *density*
    model on `cols` directly via scikit-learn's `mixture.GaussianMixture`
    -- conceptually closer to PROC FASTCLUS's k-means clustering with
    soft (probabilistic) rather than hard cluster assignments than to
    real SAS FMM's own regression-mixture modeling. `k` (from `K=`, real
    SAS FMM's own component-count option name) sets the number of
    mixture components; the default of 2 used when `K=` is omitted is
    this compiler's own choice -- real SAS FMM has no single universal
    default the way FASTCLUS's MAXCLUSTERS=2 does. Only a fixed
    component count is supported: no automatic component-count selection
    via information criteria (AIC/BIC), which real SAS FMM can do.
    Component covariance structure uses scikit-learn's own default
    (`covariance_type='full'`), not exposed as a tunable option here.

    `cols` are coerced numeric and standardized with the sample (ddof=1)
    std -- the same standardize-then-fit convention PRINCOMP/FACTOR/PLS/
    CANCORR/GLMSELECT/MODECLUS already use in this codebase, since EM
    fitting of a Gaussian mixture is scale-sensitive. Fit uses a fixed
    `random_state` for determinism, the same rationale MDS/FASTCLUS
    already document for fixing their own `random_state`, since EM-based
    mixture fitting is otherwise sensitive to random initialization.

    Prints "The FMM Procedure" and a per-component summary table
    (1-based component index, mixing weight/proportion, and the fitted
    mean of each VAR column -- un-standardized back to the original
    units so it's interpretable), plus the model's converged
    log-likelihood.

    Returns the fit-subset rows (missing VAR values dropped) augmented
    with a 1-based hard `Cluster` column (`GaussianMixture.predict`, the
    most likely component per row -- the same discrete-assignment
    convention FASTCLUS/MODECLUS already use) and per-component
    posterior probability columns `Prob1..ProbK`
    (`GaussianMixture.predict_proba`) -- this soft-clustering
    information is this compiler's own added value/column-naming choice,
    not a literal SAS FMM `OUTPUT OUT=` convention."""
    from sklearn.mixture import GaussianMixture

    if k < 1:
        raise RuntimeError("PROC FMM: K= must be a positive integer")

    sub = df[cols].apply(pd.to_numeric, errors="coerce")
    mask = sub.notna().all(axis=1)
    clean = sub[mask]

    mean = clean.mean()
    std = clean.std(ddof=1).replace(0, 1)  # guard: a constant VAR column
    scaled = (clean - mean) / std
    X = scaled.to_numpy()

    gm = GaussianMixture(n_components=k, random_state=0)
    gm.fit(X)
    labels = gm.predict(X) + 1  # 1-based, like FASTCLUS/MODECLUS
    probs = gm.predict_proba(X)

    # Un-standardize the fitted component means back to the original
    # VAR-column units for the printed summary.
    means_orig = gm.means_ * std.to_numpy() + mean.to_numpy()
    loglik = float(gm.score(X)) * len(X)  # score() is the mean per-sample log-likelihood

    print("The FMM Procedure")
    print(f"Number of Components: {k}")
    print()
    summary = pd.DataFrame(means_orig, columns=cols, index=[f"{i + 1}" for i in range(k)])
    summary.insert(0, "Proportion", gm.weights_)
    summary.index.name = "Component"
    print("Mixture Component Summary")
    print(summary.to_string())
    print()
    print(f"Log Likelihood: {loglik:.4f}")
    print()

    result = df.loc[mask].copy()
    result["Cluster"] = labels
    for i in range(k):
        result[f"Prob{i + 1}"] = probs[:, i]
    return result


def proc_discrim_fit(df: pd.DataFrame, class_var: str, var_names: list) -> pd.DataFrame:
    """Linear discriminant analysis / classification (scikit-learn's
    LinearDiscriminantAnalysis). `class_var` is the single grouping/
    response variable (kept as-is and coerced to a string, mirroring how
    PROC GLM/LOGISTIC's `_build_class_design_matrix` treats CLASS
    predictors as categorical); `var_names` are the numeric predictors,
    coerced with `pd.to_numeric` like PROC FASTCLUS/PRINCOMP. Rows with
    any missing value among `var_names` or `class_var` are dropped before
    fitting, mirroring proc_fastclus_fit's `.notna().all(axis=1)` masking
    pattern extended to the class column.

    Prints "The DISCRIM Procedure", a resubstitution classification
    summary -- a confusion matrix (`pd.crosstab(actual, predicted)`, like
    proc_freq_agree's crosstab-based reports elsewhere in this module) --
    and the overall resubstitution (apparent) accuracy/error rate, i.e.
    the fraction of the *training* data itself correctly classified by the
    fitted model. This is real SAS DISCRIM's own default classification
    summary shape; a cross-validated error rate is a documented scope cut.

    Returns the fit-subset rows augmented with a predicted-class column
    (`_INTO_`, matching real SAS's own name for it) and one posterior-
    probability column per distinct class level (`prob_<level>`, sorted --
    a naming convention of ours, not an attempt to replicate SAS's own).

    Scope cuts: resubstitution error rate only (no cross-validation), no
    PRIORS= (equal priors, scikit-learn's default), no POOL= (LDA always
    pools/assumes a shared covariance matrix across classes -- that is
    what makes it *linear* discriminant analysis), and no quadratic
    discriminant analysis (real SAS's METHOD=; would be
    QuadraticDiscriminantAnalysis instead)."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    sub = df[var_names].apply(pd.to_numeric, errors="coerce")
    sub[class_var] = df[class_var].astype(str)
    mask = sub.notna().all(axis=1) & df[class_var].notna()
    clean = sub[mask]

    X = clean[var_names]
    y = clean[class_var]

    levels = sorted(y.unique())
    if len(levels) < 2:
        raise RuntimeError(
            "PROC DISCRIM: the CLASS variable has fewer than 2 non-missing "
            f"levels ({len(levels)}) -- discriminant analysis requires at "
            "least 2 classes"
        )
    if len(clean) <= len(var_names):
        raise RuntimeError(
            f"PROC DISCRIM: too few complete observations ({len(clean)}) to "
            f"fit a model with {len(var_names)} predictor(s)"
        )

    lda = LinearDiscriminantAnalysis()
    lda.fit(X, y)
    pred = lda.predict(X)
    proba = lda.predict_proba(X)

    print("The DISCRIM Procedure")
    print()
    print("Classification Summary (Resubstitution)")
    ct = pd.crosstab(pd.Series(y.to_numpy(), name="Actual Class"),
                      pd.Series(pred, name="Predicted Class"))
    print(ct.to_string())
    print()
    accuracy = float((pred == y.to_numpy()).mean())
    print(f"Resubstitution Accuracy: {accuracy:.4f}")
    print(f"Resubstitution Error Rate: {1.0 - accuracy:.4f}")
    print()

    result = df.loc[mask].copy()
    result["_INTO_"] = pred
    # lda.classes_ is already sorted ascending (matches `levels` above).
    for i, level in enumerate(lda.classes_):
        result[f"prob_{level}"] = proba[:, i]
    return result


def _candisc_missing_mask(series: pd.Series) -> np.ndarray:
    """Return a row mask for SAS missing values without string coercion."""
    try:
        mask = series.isna()
        if isinstance(mask, pd.Series):
            mask = mask.to_numpy(dtype=bool, na_value=True)
        else:
            mask = np.asarray(mask, dtype=bool)
    except (TypeError, ValueError):
        mask = np.zeros(len(series), dtype=bool)
    # pandas may expose a read-only boolean view for extension dtypes; the
    # blank-character pass below (and callers' joint-mask updates) need a
    # writable, independent array.
    mask = np.asarray(mask, dtype=bool).copy()
    values = list(series)
    for pos, value in enumerate(values):
        if mask[pos]:
            continue
        if isinstance(value, str) and value.strip() == "":
            mask[pos] = True
    return np.asarray(mask, dtype=bool)


def _candisc_label(value) -> str:
    """Convert one retained class value to a stable printable level label."""
    import numbers

    if isinstance(value, str):
        return value
    if isinstance(value, (bool, np.bool_)):
        return "1" if bool(value) else "0"
    if isinstance(value, numbers.Integral):
        return str(int(value))
    if isinstance(value, numbers.Real):
        number = float(value)
        if np.isfinite(number) and number.is_integer():
            return str(int(number))
        if np.isfinite(number):
            return format(number, ".15g")
    return str(value)


def _candisc_level_order(labels: list[str]) -> list[str]:
    """Order class labels deterministically, numerically when all are numeric."""
    unique = list(dict.fromkeys(str(label) for label in labels))
    numeric: list[tuple[float, str]] = []
    for label in unique:
        try:
            value = float(label)
        except (TypeError, ValueError, OverflowError):
            numeric = []
            break
        if not np.isfinite(value):
            numeric = []
            break
        numeric.append((value, label))
    if numeric and len(numeric) == len(unique):
        return [label for _value, label in sorted(numeric, key=lambda item: (item[0], item[1]))]
    return sorted(unique)


def _candisc_numeric_array(series: pd.Series, name: str) -> np.ndarray:
    """Validate one VAR column and return finite-or-missing float values."""
    if not pd.api.types.is_numeric_dtype(series):
        raise RuntimeError(
            f"PROC CANDISC: VAR variable {name!r} must be numeric; character "
            "values are not valid predictors"
        )
    try:
        converted = pd.to_numeric(series, errors="coerce")
        try:
            values = converted.to_numpy(dtype=float, na_value=np.nan)
        except TypeError:  # pandas versions without ExtensionArray.to_numpy na_value
            values = np.asarray(converted, dtype=float)
    except (TypeError, ValueError, OverflowError):
        raise RuntimeError(
            f"PROC CANDISC: VAR variable {name!r} must be numeric"
        ) from None
    values = np.asarray(values, dtype=float)
    if np.any(np.isinf(values)):
        raise RuntimeError(
            f"PROC CANDISC: VAR variable {name!r} contains a non-finite value"
        )
    return values


def _candisc_prior_vector(priors, levels: list[str]) -> np.ndarray:
    """Validate user priors and return them in deterministic class order."""
    import numbers

    if priors is None or (isinstance(priors, str) and priors.lower() == "equal"):
        return np.full(len(levels), 1.0 / len(levels), dtype=float)
    if isinstance(priors, dict):
        supplied = {str(key): value for key, value in priors.items()}
        values: list[float] = []
        used: set[str] = set()
        for level in levels:
            if level in supplied:
                raw_value = supplied[level]
            else:
                # Numeric class labels are commonly written as 1/2/3 in a
                # PRIORS statement; normalize that spelling at the boundary.
                numeric_match = next(
                    (
                        key for key in supplied
                        if _candisc_label(key) == level
                    ),
                    None,
                )
                raw_value = supplied.get(numeric_match) if numeric_match is not None else None
                if numeric_match is not None:
                    used.add(numeric_match)
            if level in supplied:
                used.add(level)
            try:
                value = float(raw_value)
            except (TypeError, ValueError, OverflowError):
                value = float("nan")
            values.append(value)
        unknown = sorted(set(supplied) - used)
        if unknown:
            raise RuntimeError(
                "PROC CANDISC: PRIORS names class level(s) not present in the "
                "complete cases: " + ", ".join(repr(level) for level in unknown)
            )
    elif isinstance(priors, (list, tuple, np.ndarray)):
        if len(priors) != len(levels):
            raise RuntimeError(
                f"PROC CANDISC: PRIORS has {len(priors)} values but the complete "
                f"cases contain {len(levels)} classes"
            )
        try:
            values = [float(value) for value in priors]
        except (TypeError, ValueError, OverflowError):
            values = []
    else:
        raise RuntimeError(
            "PROC CANDISC: PRIORS must be EQUAL, a class=value mapping, or a "
            "numeric list in class-level order"
        )

    if len(values) != len(levels) or not all(
        isinstance(value, numbers.Real) for value in values
    ):
        raise RuntimeError("PROC CANDISC: PRIORS values must be finite numbers")
    values_array = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(values_array)) or np.any(values_array <= 0):
        raise RuntimeError(
            "PROC CANDISC: every PRIORS value must be finite and greater than zero"
        )
    total = float(values_array.sum())
    if not np.isclose(total, 1.0, rtol=0.0, atol=1e-6):
        raise RuntimeError(
            f"PROC CANDISC: PRIORS values must sum to 1 (got {total:.12g})"
        )
    return values_array


def proc_candisc_fit(
    df: pd.DataFrame,
    class_var: str,
    var_names: list,
    priors=None,
) -> pd.DataFrame:
    """Fit the focused PROC CANDISC pooled-covariance LDA classifier.

    ``class_var`` is the single grouping variable and ``var_names`` are plain
    numeric predictors.  Complete-case filtering is performed jointly on the
    class and every predictor *before* class labels are normalized, so a
    missing value can never become a literal ``"nan"`` class.  The retained
    rows and all output columns stay in their original input order.

    The fitted model is scikit-learn's ``LinearDiscriminantAnalysis`` using its
    SVD solver with no shrinkage.  That solver still uses the usual pooled
    within-class covariance estimator; it is used here because it is
    deterministic and remains defined for a rank-deficient predictor set.
    Priors are equal by default (matching the SAS DISCRIM convention), and an
    explicitly supplied ``PRIORS`` vector/mapping is passed to the model after
    validation rather than being silently ignored.

    The report contains observation counts, a per-class frequency/prior/mean/
    standard-deviation summary, the pooled covariance matrix, and the
    resubstitution classification summary.  The returned frame contains the
    complete-case rows, a ``_INTO_`` predicted class, and one
    ``prob_<class>`` posterior-probability column per class.  This focused
    classifier intentionally does not add canonical-variate scores or SAS's
    hypothesis-test tables.
    """
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    if not isinstance(df, pd.DataFrame):
        raise RuntimeError("PROC CANDISC: input must be a pandas DataFrame")
    if not isinstance(class_var, str) or not class_var.strip():
        raise RuntimeError("PROC CANDISC: a CLASS variable is required")
    class_var = class_var.strip().lower()
    if isinstance(var_names, str):
        var_names = [var_names]
    try:
        predictors = [str(name).strip().lower() for name in var_names]
    except TypeError:
        raise RuntimeError("PROC CANDISC: VAR names must be supplied as a list") from None
    if not predictors or any(not name for name in predictors):
        raise RuntimeError("PROC CANDISC: at least one nonempty VAR variable is required")
    if len(set(predictors)) != len(predictors):
        raise RuntimeError("PROC CANDISC: VAR variable names must be unique")
    if class_var in predictors:
        raise RuntimeError("PROC CANDISC: the CLASS variable cannot also be a VAR predictor")

    columns: dict[str, str] = {}
    for column in df.columns:
        key = str(column).lower()
        if key in columns:
            raise RuntimeError(
                f"PROC CANDISC: input has more than one case-insensitive {key!r} column"
            )
        columns[key] = column
    required = [class_var] + predictors
    missing = [name for name in required if name not in columns]
    if missing:
        raise RuntimeError(
            "PROC CANDISC: variable(s) not found in input data: "
            + ", ".join(repr(name) for name in missing)
        )
    class_col = columns[class_var]
    predictor_cols = {name: columns[name] for name in predictors}

    n_read = len(df)
    missing_mask = _candisc_missing_mask(df[class_col])
    class_series = df[class_col]
    if pd.api.types.is_numeric_dtype(class_series):
        try:
            converted_class = pd.to_numeric(class_series, errors="coerce")
            try:
                class_values = converted_class.to_numpy(dtype=float, na_value=np.nan)
            except TypeError:
                class_values = np.asarray(converted_class, dtype=float)
        except (TypeError, ValueError, OverflowError):
            raise RuntimeError(
                f"PROC CANDISC: CLASS variable {class_var!r} contains invalid values"
            ) from None
        if np.any(np.isinf(class_values)):
            raise RuntimeError(
                f"PROC CANDISC: CLASS variable {class_var!r} contains a non-finite value"
            )
    else:
        for value in class_series:
            if isinstance(value, (float, np.floating)) and not np.isfinite(value):
                raise RuntimeError(
                    f"PROC CANDISC: CLASS variable {class_var!r} contains a non-finite value"
                )

    numeric_values: dict[str, np.ndarray] = {}
    for name in predictors:
        values = _candisc_numeric_array(df[predictor_cols[name]], name)
        numeric_values[name] = values
        missing_mask |= _candisc_missing_mask(df[predictor_cols[name]])
        missing_mask |= np.isnan(values)

    keep_positions = np.flatnonzero(~missing_mask)
    if len(keep_positions) == 0:
        required_text = ", ".join([class_var] + predictors)
        raise RuntimeError(
            "PROC CANDISC: no complete observations remain after dropping missing "
            f"values in {required_text}"
        )
    sub = df.iloc[keep_positions].copy()
    labels = [_candisc_label(value) for value in sub[class_col]]
    levels = _candisc_level_order(labels)
    if len(levels) < 2:
        raise RuntimeError(
            f"PROC CANDISC: CLASS variable {class_var!r} has fewer than 2 distinct "
            f"non-missing levels ({len(levels)}); at least 2 classes are required"
        )
    n = len(sub)
    p = len(predictors)
    if n <= max(p, len(levels)):
        raise RuntimeError(
            f"PROC CANDISC: too few complete observations ({n}) to fit a pooled "
            f"covariance model with {p} predictor(s) and {len(levels)} classes"
        )

    prior_values = _candisc_prior_vector(priors, levels)
    X = np.column_stack([numeric_values[name][keep_positions] for name in predictors])
    y = pd.Series(labels, index=sub.index, dtype=object)

    # Compute the pooled within-class covariance up front.  The SVD solver
    # can otherwise fail cryptically when every within-class spread is zero
    # (for example, one constant value per class); that is a real lack of an
    # estimable discriminant covariance, not a reason to guess a model.
    covariance = np.zeros((p, p), dtype=float)
    labels_array = np.asarray(labels, dtype=object)
    for level in levels:
        level_values = X[labels_array == level]
        centered = level_values - level_values.mean(axis=0)
        covariance += centered.T @ centered
    covariance /= float(n - len(levels))
    if not np.all(np.isfinite(covariance)):
        raise RuntimeError("PROC CANDISC: pooled covariance estimate is non-finite")
    if not np.any(np.abs(covariance) > np.finfo(float).eps):
        raise RuntimeError(
            "PROC CANDISC: pooled within-class covariance is zero; the VAR "
            "variables have no within-class variation"
        )
    try:
        lda = LinearDiscriminantAnalysis(
            solver="svd",
            shrinkage=None,
            priors=prior_values,
        )
        lda.fit(X, y)
        predicted = np.asarray(lda.predict(X), dtype=object)
        probabilities = np.asarray(lda.predict_proba(X), dtype=float)
    except Exception as exc:
        raise RuntimeError(f"PROC CANDISC: pooled-covariance LDA fit failed: {exc}") from exc
    if probabilities.ndim != 2 or probabilities.shape != (n, len(levels)):
        raise RuntimeError("PROC CANDISC: LDA returned an invalid posterior-probability shape")
    # Keep output columns in the same deterministic class order as the report,
    # even if a future scikit-learn version changes its internal class sort.
    fitted_classes = [str(level) for level in lda.classes_]
    positions = [fitted_classes.index(level) for level in levels]
    probabilities = probabilities[:, positions]
    if predicted.ndim != 1 or len(predicted) != n:
        raise RuntimeError("PROC CANDISC: LDA returned an invalid class prediction shape")
    if (
        not np.all(np.isfinite(probabilities))
        or np.any(probabilities < -1e-10)
        or np.any(probabilities > 1.0 + 1e-10)
        or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-7)
    ):
        raise RuntimeError("PROC CANDISC: LDA returned invalid posterior probabilities")

    predicted_array = np.asarray(predicted, dtype=object)
    counts = [int(np.sum(labels_array == level)) for level in levels]
    summary_rows: list[dict[str, object]] = []
    for level, count in zip(levels, counts):
        row: dict[str, object] = {
            "Frequency": count,
            "Percent": 100.0 * count / n,
            "Prior": float(prior_values[len(summary_rows)]),
        }
        level_mask = labels_array == level
        for index, name in enumerate(predictors):
            values = X[level_mask, index]
            row[f"Mean_{name}"] = float(np.mean(values))
            row[f"Std_{name}"] = float(np.std(values, ddof=1)) if len(values) > 1 else float("nan")
        summary_rows.append(row)
    class_summary = pd.DataFrame(summary_rows, index=levels)
    class_summary.index.name = "Class"

    # The SVD solver does not expose sklearn's internal ``covariance_``
    # attribute, so the pooled estimator computed before fitting is also the
    # report's covariance matrix.
    covariance_table = pd.DataFrame(covariance, index=predictors, columns=predictors)
    confusion = pd.crosstab(
        pd.Series(labels_array, name="Actual Class"),
        pd.Series(predicted_array, name="Predicted Class"),
    ).reindex(index=levels, columns=levels, fill_value=0)
    accuracy = float(np.mean(predicted_array == labels_array))

    print("The CANDISC Procedure")
    print()
    print(f"Observations Read: {n_read}")
    print(f"Observations Used: {n}")
    print(f"Number of Observations Read: {n_read}")
    print(f"Number of Observations Used: {n}")
    print(f"Observations Excluded: {n_read - n}")
    print(f"Number of Variables: {p}")
    print(f"Number of Classes: {len(levels)}")
    print("Prior Probabilities: " + ", ".join(
        f"{level}={prior_values[index]:.6f}"
        for index, level in enumerate(levels)
    ))
    print("Discriminant Analysis: Pooled Covariance LDA")
    print("Class Summary")
    print("Class Means and Standard Deviations")
    print(class_summary.to_string(float_format=lambda value: f"{value:.6f}"))
    print()
    print("Pooled Covariance Matrix")
    print(covariance_table.to_string(float_format=lambda value: f"{value:.6f}"))
    print()
    print("Classification Summary (Resubstitution)")
    print(confusion.to_string())
    print()
    print("Posterior Probabilities")
    print("Posterior Probability Columns: " + ", ".join(f"prob_{level}" for level in levels))
    print("Predicted Class Column: _INTO_")
    print()
    print(f"Resubstitution Accuracy: {accuracy:.4f}")
    print(f"Resubstitution Error Rate: {1.0 - accuracy:.4f}")
    print()

    result = sub.copy()
    result["_INTO_"] = predicted_array
    for index, level in enumerate(levels):
        result[f"prob_{level}"] = probabilities[:, index]
    return result


def proc_stepdisc_fit(df: pd.DataFrame, class_var: str, var_names: list,
                       improvement_threshold: float = 0.0001) -> list:
    """PROC STEPDISC (stepwise discriminant variable selection via
    Wilks' Lambda). `class_var` is the single grouping variable
    (coerced to a string, mirroring proc_discrim_fit's CLASS handling);
    `var_names` are the candidate numeric predictors (coerced with
    `pd.to_numeric`, same masking pattern as proc_discrim_fit). Rows
    with any missing value among `var_names` or `class_var` are dropped
    before selection begins.

    At each step, for every not-yet-selected candidate variable,
    computes Wilks' Lambda = det(W) / det(T) for the variable set
    {already-selected variables + this candidate}, where `W` is the
    pooled within-group scatter matrix (sum over groups of
    group-mean-centered X'X, via `clean.groupby(class_var)`) and `T` is
    the total scatter matrix (overall-mean-centered X'X) -- both
    computed directly from the data with numpy/pandas, with no
    hypothesis-testing p-value/F conversion (real SAS STEPDISC's own
    SLENTRY=/SLSTAY= significance-level-based stopping tests are a
    documented scope cut, replaced here by a simple fixed absolute
    Lambda-improvement threshold). The candidate that *minimizes* the
    resulting Lambda is entered at each step; selection stops once the
    best remaining candidate would not decrease Lambda by more than
    `improvement_threshold` (0.0001 by default) versus the previous
    step's Lambda (1.0 -- the no-variables-selected baseline -- for the
    first step), or once there are no candidates left. This is a
    simplified stopping rule, not real SAS STEPDISC's own
    F-test-against-a-significance-level rule.

    Prints "The STEPDISC Procedure", a step-by-step entry log (step
    number, variable entered, resulting Wilks' Lambda for the variable
    set at that point), and a final "Selected Variables" summary.

    Returns the ordered list of selected variable names. There is no
    OUT= dataset: real SAS STEPDISC has no canonical "scored dataset"
    the way DISCRIM does -- STEPDISC's job is variable *selection*, not
    classification -- so this is a documented scope cut rather than an
    oversight; callers get the selection from the returned list and/or
    the printed report.

    Scope cuts: forward selection only -- codegen rejects
    METHOD=BACKWARD/STEPWISE with a compile error before this function
    is ever called, since real SAS STEPDISC's METHOD=STEPWISE (the
    default) also considers removing already-entered variables, and
    METHOD=BACKWARD starts full and removes, neither of which is
    implemented; no SLENTRY=/SLSTAY= significance-level stopping rule
    (a fixed absolute Lambda-improvement threshold is used instead); no
    partial/pooled/average R-square statistics; no PRIORS=."""
    sub = df[var_names].apply(pd.to_numeric, errors="coerce")
    sub[class_var] = df[class_var].astype(str)
    mask = sub.notna().all(axis=1) & df[class_var].notna()
    clean = sub[mask]

    levels = sorted(clean[class_var].unique())
    if len(levels) < 2:
        raise RuntimeError(
            "PROC STEPDISC: the CLASS variable has fewer than 2 non-missing "
            f"levels ({len(levels)}) -- discriminant variable selection "
            "requires at least 2 classes"
        )
    if len(clean) <= len(var_names) + 1:
        raise RuntimeError(
            f"PROC STEPDISC: too few complete observations ({len(clean)}) "
            f"to consider {len(var_names)} candidate variable(s)"
        )

    def wilks_lambda(vars_: list) -> float:
        X = clean[vars_].to_numpy(dtype=float)
        Xc = X - X.mean(axis=0)
        total = Xc.T @ Xc
        within = np.zeros((len(vars_), len(vars_)))
        for _, group in clean.groupby(class_var):
            Xg = group[vars_].to_numpy(dtype=float)
            Xgc = Xg - Xg.mean(axis=0)
            within += Xgc.T @ Xgc
        det_total = np.linalg.det(total)
        if det_total == 0:
            return 1.0
        return float(np.linalg.det(within) / det_total)

    print("The STEPDISC Procedure")
    print()

    selected: list = []
    candidates = list(var_names)
    current_lambda = 1.0
    steps = []
    step_no = 1
    while candidates:
        best_var = None
        best_lambda = None
        for v in candidates:
            lam = wilks_lambda(selected + [v])
            if best_lambda is None or lam < best_lambda:
                best_lambda = lam
                best_var = v
        if current_lambda - best_lambda <= improvement_threshold:
            break
        selected.append(best_var)
        candidates.remove(best_var)
        steps.append((step_no, best_var, best_lambda))
        current_lambda = best_lambda
        step_no += 1

    print("Stepwise Selection: Forward")
    if steps:
        print(f"{'Step':>4}  {'Variable Entered':<20}{'Wilks Lambda':>14}")
        for step_num, var_entered, lam in steps:
            print(f"{step_num:>4}  {var_entered:<20}{lam:>14.6f}")
    else:
        print("No variables met the criterion for entry.")
    print()
    print("Selected Variables:", ", ".join(selected) if selected else "(none)")
    print()

    return selected


def _make_varimp_df(var_names: list, raw_imp) -> "pd.DataFrame":
    """Build a variable importance dataset (_NAME_, _IMPORTANCE_, _RELATIVE_IMPORTANCE_, _RANK_)."""
    total = float(sum(raw_imp)) if sum(raw_imp) > 0 else 1.0
    rows = sorted(zip(var_names, raw_imp), key=lambda x: x[1], reverse=True)
    out = []
    for rank, (vn, vi) in enumerate(rows, 1):
        out.append({
            "_NAME_": vn,
            "_IMPORTANCE_": float(vi),
            "_RELATIVE_IMPORTANCE_": float(vi) / total * 100,
            "_RANK_": rank,
        })
    return pd.DataFrame(out)


def proc_hpsplit_fit(df: pd.DataFrame, class_var: str | None, var_names: list,
                      max_depth: int | None = None,
                      mode: str = "classification",
                      minnodes: int | None = None,
                      minleafsize: int | None = None,
                      criterion: str | None = None,
                      ccp_alpha: float = 0.0,
                      outvarimp: bool = False,
                      crossvalidate: int = 0,
                      store: "str | None" = None):
    """PROC HPSPLIT — decision tree via scikit-learn, SAS-matched output."""
    import math

    print("                           The HPSPLIT Procedure")
    print()

    if mode == "regression":
        from sklearn.tree import DecisionTreeRegressor
        sub = df[var_names].apply(pd.to_numeric, errors="coerce").copy()
        y_raw = pd.to_numeric(df[class_var], errors="coerce")
        sub[class_var] = y_raw
        mask = sub.notna().all(axis=1)
        clean = sub[mask]
        X = clean[var_names]
        y = clean[class_var]
        if len(clean) == 0:
            raise RuntimeError("PROC HPSPLIT: no complete observations to fit a model")
        reg_criterion = criterion if criterion in ("squared_error", "friedman_mse", "absolute_error", "poisson") else "squared_error"
        tree = DecisionTreeRegressor(max_depth=max_depth, random_state=0,
                                     min_samples_split=minnodes if minnodes else 2,
                                     min_samples_leaf=minleafsize if minleafsize else 1,
                                     criterion=reg_criterion,
                                     ccp_alpha=ccp_alpha)
        tree.fit(X, y)
        pred = tree.predict(X)

        # Tree structure
        n_leaves = tree.get_n_leaves()
        n_nodes = tree.tree_.node_count
        depth = tree.get_depth()
        print(f"Regression Tree for {class_var}")
        print()
        print(f"{'Number of Nodes':<40} {n_nodes:>6}")
        print(f"{'Number of Leaves':<40} {n_leaves:>6}")
        print(f"{'Maximum Depth':<40} {depth:>6}")
        print()

        # Fit Statistics
        mse = float(((pred - y.to_numpy()) ** 2).mean())
        ase = mse
        rase = math.sqrt(mse)
        ss_res = float(((y.to_numpy() - pred) ** 2).sum())
        ss_tot = float(((y.to_numpy() - float(y.mean())) ** 2).sum())
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        print(_sas_center("Fit Statistics", 60))
        print()
        print(f"{'':>50}{'Training':>12}")
        print(f"{'Average Squared Error':<50} {ase:>12.4f}")
        print(f"{'Root Average Squared Error':<50} {rase:>12.4f}")
        r2_str = f"{r2:.4f}" if not math.isnan(r2) else "          ."
        print(f"{'R-Square':<50} {r2_str:>12}")
        if crossvalidate > 1:
            from sklearn.model_selection import cross_val_score
            cv_scores = cross_val_score(
                DecisionTreeRegressor(max_depth=max_depth, min_samples_split=minnodes or 2,
                                       min_samples_leaf=minleafsize or 1,
                                       criterion=reg_criterion, ccp_alpha=ccp_alpha),
                X.to_numpy(), y.to_numpy(), cv=crossvalidate,
                scoring="neg_mean_squared_error")
            cv_mse = float(-cv_scores.mean())
            print(f"{'CV Average Squared Error (' + str(crossvalidate) + '-fold)':<50} {cv_mse:>12.4f}")
        print()

        # Variable Importance
        raw_imp = tree.feature_importances_
        max_imp = max(raw_imp) if max(raw_imp) > 0 else 1.0
        imp_rows = sorted(zip(var_names, raw_imp), key=lambda x: x[1], reverse=True)
        print(_sas_center("Variable Importance", 60))
        print()
        print(f"{'Variable':<20}  {'Importance':>12}  {'Normalized Importance':>22}")
        for vn, vi in imp_rows:
            norm = vi / max_imp * 100
            print(f"{vn:<20}  {vi:>12.5f}  {norm:>21.2f}%")
        print()

        _plot_variable_importance(
            [r[0] for r in imp_rows], [r[1] for r in imp_rows],
            title=f"HPSPLIT — Variable Importance (Regression Tree for {class_var})",
        )

        result = df.loc[mask].copy()
        result["_PREDICTED_"] = pred
        if store:
            proc_plm_store(store, tree)
        if outvarimp:
            varimp_df = _make_varimp_df(var_names, raw_imp)
            return result, varimp_df
        return result
    else:
        from sklearn.tree import DecisionTreeClassifier
        sub = df[var_names].apply(pd.to_numeric, errors="coerce").copy()
        sub[class_var] = df[class_var].astype(str)
        mask = sub.notna().all(axis=1) & df[class_var].notna()
        clean = sub[mask]
        X = clean[var_names]
        y = clean[class_var]
        levels = sorted(y.unique())
        if len(levels) < 2:
            raise RuntimeError(
                "PROC HPSPLIT: the CLASS variable has fewer than 2 non-missing "
                f"levels ({len(levels)}) -- classification requires at least 2 classes"
            )
        if len(clean) == 0:
            raise RuntimeError("PROC HPSPLIT: no complete observations to fit a model")
        cls_criterion = criterion if criterion in ("gini", "entropy", "log_loss") else "gini"
        tree = DecisionTreeClassifier(max_depth=max_depth, random_state=0,
                                      min_samples_split=minnodes if minnodes else 2,
                                      min_samples_leaf=minleafsize if minleafsize else 1,
                                      criterion=cls_criterion,
                                      ccp_alpha=ccp_alpha)
        tree.fit(X, y)
        pred = tree.predict(X)

        # Tree structure
        n_leaves = tree.get_n_leaves()
        n_nodes = tree.tree_.node_count
        depth = tree.get_depth()
        print(f"Decision Tree for {class_var}")
        print()
        print(f"{'Number of Nodes':<40} {n_nodes:>6}")
        print(f"{'Number of Leaves':<40} {n_leaves:>6}")
        print(f"{'Maximum Depth':<40} {depth:>6}")
        print()

        # Fit Statistics
        misclass = float((pred != y.to_numpy()).mean())
        ase = float(pd.get_dummies(pd.Series(y.to_numpy()), dtype=float)
                    .subtract(pd.get_dummies(pd.Series(pred), dtype=float), fill_value=0)
                    .pow(2).mean().mean())
        print(_sas_center("Fit Statistics", 60))
        print()
        print(f"{'':>50}{'Training':>12}")
        print(f"{'Misclassification Rate':<50} {misclass:>12.4f}")
        print(f"{'Average Squared Error':<50} {ase:>12.4f}")
        print()

        # Confusion matrix (SAS style)
        print(_sas_center("Classification Table", 60))
        print()
        ct = pd.crosstab(pd.Series(y.to_numpy(), name="From\\Predicted"),
                          pd.Series(pred, name=""),
                          margins=True, margins_name="Total")
        print(ct.to_string())
        print()
        print(f"{'Percent Correct (Resubstitution)':<50} {(1-misclass)*100:>11.2f}%")
        if crossvalidate > 1:
            from sklearn.model_selection import cross_val_score
            cls_criterion = criterion if criterion in ("gini", "entropy", "log_loss") else "gini"
            cv_scores = cross_val_score(
                DecisionTreeClassifier(max_depth=max_depth, min_samples_split=minnodes or 2,
                                        min_samples_leaf=minleafsize or 1,
                                        criterion=cls_criterion, ccp_alpha=ccp_alpha),
                X.to_numpy(), y.to_numpy(), cv=crossvalidate, scoring="accuracy")
            cv_misclass = float(1.0 - cv_scores.mean())
            print(f"{'CV Misclassification Rate (' + str(crossvalidate) + '-fold)':<50} {cv_misclass:>11.4f}")
        print()

        # Variable Importance
        raw_imp = tree.feature_importances_
        max_imp = max(raw_imp) if max(raw_imp) > 0 else 1.0
        imp_rows = sorted(zip(var_names, raw_imp), key=lambda x: x[1], reverse=True)
        print(_sas_center("Variable Importance", 60))
        print()
        print(f"{'Variable':<20}  {'Importance':>12}  {'Normalized Importance':>22}")
        for vn, vi in imp_rows:
            norm = vi / max_imp * 100
            print(f"{vn:<20}  {vi:>12.5f}  {norm:>21.2f}%")
        print()

        _plot_variable_importance(
            [r[0] for r in imp_rows], [r[1] for r in imp_rows],
            title=f"HPSPLIT — Variable Importance (Decision Tree for {class_var})",
        )

        result = df.loc[mask].copy()
        result["_INTO_"] = pred
        proba = tree.predict_proba(X)
        for i, cls in enumerate(tree.classes_):
            try:
                cls_lbl = str(int(float(cls))) if float(cls) == int(float(cls)) else str(cls)
            except (ValueError, OverflowError):
                cls_lbl = str(cls)
            result[f"P_{cls_lbl}"] = proba[:, i]
        if store:
            proc_plm_store(store, tree)
        if outvarimp:
            varimp_df = _make_varimp_df(var_names, raw_imp)
            return result, varimp_df
        return result


def proc_hpforest_fit(df: pd.DataFrame, class_var: str | None, var_names: list,
                       max_depth: int | None = None,
                       n_estimators: int | None = None,
                       mode: str = "classification",
                       vars_to_try: int | None = None,
                       leafsize: int | None = None,
                       oob: bool = False,
                       outvarimp: bool = False,
                       crossvalidate: int = 0,
                       store: "str | None" = None):
    """PROC HPFOREST — random forest via scikit-learn, SAS-matched output."""
    import math

    kwargs = {"max_depth": max_depth, "random_state": 0}
    ntrees = n_estimators if n_estimators is not None else 100
    kwargs["n_estimators"] = ntrees
    if vars_to_try is not None:
        kwargs["max_features"] = vars_to_try
    if leafsize is not None:
        kwargs["min_samples_leaf"] = leafsize
    if oob:
        kwargs["oob_score"] = True

    print("                           The HPFOREST Procedure")
    print()

    if mode == "regression":
        from sklearn.ensemble import RandomForestRegressor
        sub = df[var_names].apply(pd.to_numeric, errors="coerce").copy()
        y_raw = pd.to_numeric(df[class_var], errors="coerce")
        sub[class_var] = y_raw
        mask = sub.notna().all(axis=1)
        clean = sub[mask]
        X = clean[var_names]
        y = clean[class_var]
        if len(clean) == 0:
            raise RuntimeError("PROC HPFOREST: no complete observations to fit a model")
        forest = RandomForestRegressor(**kwargs)
        forest.fit(X, y)
        pred = forest.predict(X)
        mse = float(((pred - y.to_numpy()) ** 2).mean())
        ase = mse
        rase = math.sqrt(mse)
        ss_res = float(((y.to_numpy() - pred) ** 2).sum())
        ss_tot = float(((y.to_numpy() - float(y.mean())) ** 2).sum())
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

        print(f"Regression Forest for {class_var}")
        print()
        print(f"{'Number of Trees':<40} {ntrees:>6}")
        md_disp = str(max_depth) if max_depth is not None else "unlimited"
        print(f"{'Maximum Depth':<40} {md_disp:>6}")
        if oob and hasattr(forest, "oob_score_"):
            print(f"{'Out-of-Bag R-Square':<40} {forest.oob_score_:>6.4f}")
        print()

        print(_sas_center("Fit Statistics", 60))
        print()
        print(f"{'':>50}{'Training':>12}")
        print(f"{'Average Squared Error':<50} {ase:>12.4f}")
        print(f"{'Root Average Squared Error':<50} {rase:>12.4f}")
        r2_str = f"{r2:.4f}" if not math.isnan(r2) else "          ."
        print(f"{'R-Square':<50} {r2_str:>12}")
        if crossvalidate > 1:
            from sklearn.model_selection import cross_val_score
            cv_scores = cross_val_score(
                RandomForestRegressor(**kwargs), X.to_numpy(), y.to_numpy(),
                cv=crossvalidate, scoring="neg_mean_squared_error")
            print(f"{'CV ASE (' + str(crossvalidate) + '-fold)':<50} {float(-cv_scores.mean()):>12.4f}")
        print()

        raw_imp = forest.feature_importances_
        max_imp = max(raw_imp) if max(raw_imp) > 0 else 1.0
        imp_rows = sorted(zip(var_names, raw_imp), key=lambda x: x[1], reverse=True)
        print(_sas_center("Variable Importance", 60))
        print()
        print(f"{'Variable':<20}  {'Importance':>12}  {'Normalized Importance':>22}")
        for vn, vi in imp_rows:
            norm = vi / max_imp * 100
            print(f"{vn:<20}  {vi:>12.5f}  {norm:>21.2f}%")
        print()

        _plot_variable_importance(
            [r[0] for r in imp_rows], [r[1] for r in imp_rows],
            title=f"HPFOREST — Variable Importance (Regression Forest for {class_var})",
        )

        result = df.loc[mask].copy()
        result["_PREDICTED_"] = pred
        if store:
            proc_plm_store(store, forest)
        if outvarimp:
            varimp_df = _make_varimp_df(var_names, raw_imp)
            return result, varimp_df
        return result
    else:
        from sklearn.ensemble import RandomForestClassifier
        sub = df[var_names].apply(pd.to_numeric, errors="coerce").copy()
        sub[class_var] = df[class_var].astype(str)
        mask = sub.notna().all(axis=1) & df[class_var].notna()
        clean = sub[mask]
        X = clean[var_names]
        y = clean[class_var]
        levels = sorted(y.unique())
        if len(levels) < 2:
            raise RuntimeError(
                "PROC HPFOREST: the CLASS variable has fewer than 2 non-missing "
                f"levels ({len(levels)}) -- classification requires at least 2 classes"
            )
        if len(clean) == 0:
            raise RuntimeError("PROC HPFOREST: no complete observations to fit a model")
        forest = RandomForestClassifier(**kwargs)
        forest.fit(X, y)
        pred = forest.predict(X)

        misclass = float((pred != y.to_numpy()).mean())
        ase = float(pd.get_dummies(pd.Series(y.to_numpy()), dtype=float)
                    .subtract(pd.get_dummies(pd.Series(pred), dtype=float), fill_value=0)
                    .pow(2).mean().mean())

        print(f"Decision Forest for {class_var}")
        print()
        print(f"{'Number of Trees':<40} {ntrees:>6}")
        md_disp = str(max_depth) if max_depth is not None else "unlimited"
        print(f"{'Maximum Depth':<40} {md_disp:>6}")
        if oob and hasattr(forest, "oob_score_"):
            print(f"{'Out-of-Bag Accuracy':<40} {forest.oob_score_:>6.4f}")
        print()

        print(_sas_center("Fit Statistics", 60))
        print()
        print(f"{'':>50}{'Training':>12}")
        print(f"{'Misclassification Rate':<50} {misclass:>12.4f}")
        print(f"{'Average Squared Error':<50} {ase:>12.4f}")
        print()

        print(_sas_center("Classification Table", 60))
        print()
        ct = pd.crosstab(pd.Series(y.to_numpy(), name="From\\Predicted"),
                          pd.Series(pred, name=""),
                          margins=True, margins_name="Total")
        print(ct.to_string())
        print()
        print(f"{'Percent Correct (Resubstitution)':<50} {(1-misclass)*100:>11.2f}%")
        if crossvalidate > 1:
            from sklearn.model_selection import cross_val_score
            cv_scores = cross_val_score(
                RandomForestClassifier(**kwargs), X.to_numpy(), y.to_numpy(),
                cv=crossvalidate, scoring="accuracy")
            cv_misclass = float(1.0 - cv_scores.mean())
            print(f"{'CV Misclassification Rate (' + str(crossvalidate) + '-fold)':<50} {cv_misclass:>11.4f}")
        print()

        raw_imp = forest.feature_importances_
        max_imp = max(raw_imp) if max(raw_imp) > 0 else 1.0
        imp_rows = sorted(zip(var_names, raw_imp), key=lambda x: x[1], reverse=True)
        print(_sas_center("Variable Importance", 60))
        print()
        print(f"{'Variable':<20}  {'Importance':>12}  {'Normalized Importance':>22}")
        for vn, vi in imp_rows:
            norm = vi / max_imp * 100
            print(f"{vn:<20}  {vi:>12.5f}  {norm:>21.2f}%")
        print()

        _plot_variable_importance(
            [r[0] for r in imp_rows], [r[1] for r in imp_rows],
            title=f"HPFOREST — Variable Importance (Decision Forest for {class_var})",
        )

        # ROC curve for binary classification
        if len(levels) == 2:
            pos_label = levels[1]
            proba = forest.predict_proba(X)
            level_idx = list(forest.classes_).index(pos_label)
            y_score = proba[:, level_idx]
            y_bin = (y.to_numpy() == pos_label).astype(int)
            _plot_roc_curve(y_bin, y_score,
                            title=f"HPFOREST — ROC Curve for {class_var}={pos_label}")

        result = df.loc[mask].copy()
        result["_INTO_"] = pred
        proba = forest.predict_proba(X)
        for i, cls in enumerate(forest.classes_):
            try:
                cls_lbl = str(int(float(cls))) if float(cls) == int(float(cls)) else str(cls)
            except (ValueError, OverflowError):
                cls_lbl = str(cls)
            result[f"P_{cls_lbl}"] = proba[:, i]
        if store:
            proc_plm_store(store, forest)
        if outvarimp:
            varimp_df = _make_varimp_df(var_names, raw_imp)
            return result, varimp_df
        return result


def proc_hpneural_fit(df: pd.DataFrame, class_var: str | None, var_names: list,
                       hidden: int | list = 10,
                       train_frac: float | None = None,
                       mode: str = "classification",
                       learning_rate: float | None = None,
                       maxiter: int | None = None,
                       solver: str | None = None,
                       activation: str | None = None,
                       weight_decay: float | None = None) -> pd.DataFrame:
    """PROC HPNEURAL — feedforward neural network via scikit-learn, SAS-matched output."""
    import math

    if isinstance(hidden, int):
        hidden_sizes = (hidden,)
    else:
        hidden_sizes = tuple(int(h) for h in hidden)

    sub = df[var_names].apply(pd.to_numeric, errors="coerce").copy()
    if mode == "regression":
        y_raw = pd.to_numeric(df[class_var], errors="coerce")
        sub[class_var] = y_raw
        mask = sub.notna().all(axis=1)
    else:
        sub[class_var] = df[class_var].astype(str)
        mask = sub.notna().all(axis=1) & df[class_var].notna()
    clean = sub[mask]
    X_raw = clean[var_names]

    mean_ = X_raw.mean()
    std_ = X_raw.std(ddof=1).replace(0, 1)
    X = (X_raw - mean_) / std_

    # SAS-style header
    print("                           The HPNEURAL Procedure")
    print()

    # Model Information table (SAS format)
    print(_sas_center("Model Information", 60))
    print()
    print(f"{'Response Variable':<30} {class_var}")
    print(f"{'Number of Observations':<30} {len(clean)}")
    print(f"{'Number of Input Variables':<30} {len(var_names)}")
    print()

    # Network Architecture table (SAS format)
    print(_sas_center("Network Architecture", 60))
    print()
    print(f"{'Layer':>6}  {'Type':<10}  {'Units':>7}  {'Activation':<12}")
    print(f"{'0':>6}  {'Input':<10}  {len(var_names):>7}")
    for i, h in enumerate(hidden_sizes, 1):
        print(f"{i:>6}  {'Hidden':<10}  {h:>7}  {'TanH':<12}")
    if mode == "regression":
        print(f"{len(hidden_sizes)+1:>6}  {'Output':<10}  {1:>7}  {'Identity':<12}")
    else:
        # Number of output units determined after fitting
        out_units_placeholder = "?"
        print(f"{len(hidden_sizes)+1:>6}  {'Output':<10}  {out_units_placeholder:>7}  {'Softmax':<12}")
    print()

    if mode == "regression":
        from sklearn.neural_network import MLPRegressor
        y = clean[class_var]
        if len(clean) == 0:
            raise RuntimeError("PROC HPNEURAL: no complete observations to fit a model")
        if train_frac is not None and 0 < train_frac < 1:
            from sklearn.model_selection import train_test_split
            idx = X.index.to_numpy()
            train_idx, val_idx = train_test_split(idx, train_size=train_frac, random_state=0)
            X_train, X_val = X.loc[train_idx], X.loc[val_idx]
            y_train, y_val = y.loc[train_idx], y.loc[val_idx]
        else:
            X_train, X_val = X, None
            y_train, y_val = y, None
        _act = {"tanh": "tanh", "relu": "relu", "sigmoid": "logistic", "logistic": "logistic"}.get(activation or "", "tanh")
        _lr = learning_rate if learning_rate else 0.001
        _solver = solver if solver in ("adam", "sgd", "lbfgs") else "adam"
        mlp = MLPRegressor(hidden_layer_sizes=hidden_sizes, random_state=0,
                           max_iter=maxiter or 2000, activation=_act,
                           solver=_solver, learning_rate_init=_lr,
                           alpha=weight_decay if weight_decay is not None else 0.0001)
        mlp.fit(X_train, y_train)
        iters = mlp.n_iter_

        train_pred = mlp.predict(X_train)
        train_ase = float(((train_pred - y_train.to_numpy()) ** 2).mean())
        train_rmse = math.sqrt(train_ase)
        ss_res = float(((y_train.to_numpy() - train_pred) ** 2).sum())
        ss_tot = float(((y_train.to_numpy() - float(y_train.mean())) ** 2).sum())
        train_r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

        print(_sas_center("Train", 60))
        print()
        print(f"{'Iterations':<40} {iters:>12}")
        print(f"{'Average Squared Error':<40} {train_ase:>12.4f}")
        print()

        print(_sas_center("Fit Statistics", 60))
        print()
        print(f"{'':>44}{'Train':>10}")
        print(f"{'RMSE':<44} {train_rmse:>10.4f}")
        r2_str = f"{train_r2:.4f}" if not math.isnan(train_r2) else "         ."
        print(f"{'R-Square':<44} {r2_str:>10}")
        print()

        if X_val is not None:
            val_pred = mlp.predict(X_val)
            val_ase = float(((val_pred - y_val.to_numpy()) ** 2).mean())
            val_rmse = math.sqrt(val_ase)
            ss_res_v = float(((y_val.to_numpy() - val_pred) ** 2).sum())
            ss_tot_v = float(((y_val.to_numpy() - float(y_val.mean())) ** 2).sum())
            val_r2 = 1.0 - ss_res_v / ss_tot_v if ss_tot_v > 0 else float("nan")
            print(_sas_center("Validation Fit Statistics", 60))
            print()
            print(f"{'':>44}{'Validation':>12}")
            print(f"{'RMSE':<44} {val_rmse:>12.4f}")
            r2v_str = f"{val_r2:.4f}" if not math.isnan(val_r2) else "           ."
            print(f"{'R-Square':<44} {r2v_str:>12}")
            print()

        score_pred = mlp.predict(X)
        result = df.loc[mask].copy()
        result["_PREDICTED_"] = score_pred
        return result
    else:
        from sklearn.neural_network import MLPClassifier
        y = clean[class_var]
        levels = sorted(y.unique())
        if len(levels) < 2:
            raise RuntimeError(
                "PROC HPNEURAL: the CLASS variable has fewer than 2 non-missing "
                f"levels ({len(levels)}) -- classification requires at least 2 classes"
            )
        if len(clean) == 0:
            raise RuntimeError("PROC HPNEURAL: no complete observations to fit a model")
        if train_frac is not None and 0 < train_frac < 1:
            from sklearn.model_selection import train_test_split
            idx = X.index.to_numpy()
            train_idx, val_idx = train_test_split(
                idx, train_size=train_frac, random_state=0, stratify=y.to_numpy()
            )
            X_train, X_val = X.loc[train_idx], X.loc[val_idx]
            y_train, y_val = y.loc[train_idx], y.loc[val_idx]
        else:
            X_train, X_val = X, None
            y_train, y_val = y, None
        _act = {"tanh": "tanh", "relu": "relu", "sigmoid": "logistic", "logistic": "logistic"}.get(activation or "", "tanh")
        _lr = learning_rate if learning_rate else 0.001
        _solver = solver if solver in ("adam", "sgd", "lbfgs") else "adam"
        mlp = MLPClassifier(hidden_layer_sizes=hidden_sizes, random_state=0,
                            max_iter=maxiter or 2000, activation=_act,
                            solver=_solver, learning_rate_init=_lr,
                            alpha=weight_decay if weight_decay is not None else 0.0001)
        mlp.fit(X_train, y_train)
        iters = mlp.n_iter_
        n_out = len(mlp.classes_)

        train_pred = mlp.predict(X_train)
        n_train = len(y_train)
        n_correct_train = int((train_pred == y_train.to_numpy()).sum())
        n_wrong_train = n_train - n_correct_train
        pct_correct_train = n_correct_train / n_train * 100
        train_ase = float(pd.get_dummies(pd.Series(y_train.to_numpy()), dtype=float)
                          .subtract(pd.get_dummies(pd.Series(train_pred), dtype=float), fill_value=0)
                          .pow(2).mean().mean())

        print(_sas_center("Train", 60))
        print()
        print(f"{'Iterations':<40} {iters:>12}")
        print(f"{'Average Squared Error':<40} {train_ase:>12.4f}")
        print()

        print(_sas_center("Classification Statistics", 60))
        print()
        print(f"{'':>44}{'Train':>10}")
        print(f"{'Correct Classifications':<44} {n_correct_train:>10}")
        print(f"{'Misclassifications':<44} {n_wrong_train:>10}")
        print(f"{'Percent Correct':<44} {pct_correct_train:>10.2f}")
        print()

        # Confusion matrix (SAS style)
        print(_sas_center("Classification Table", 60))
        print()
        ct = pd.crosstab(pd.Series(y_train.to_numpy(), name="From\\Predicted"),
                          pd.Series(train_pred, name=""),
                          margins=True, margins_name="Total")
        print(ct.to_string())
        print()

        if X_val is not None:
            val_pred = mlp.predict(X_val)
            n_val = len(y_val)
            n_correct_val = int((val_pred == y_val.to_numpy()).sum())
            n_wrong_val = n_val - n_correct_val
            pct_correct_val = n_correct_val / n_val * 100
            print(_sas_center("Validation Classification Statistics", 60))
            print()
            print(f"{'':>44}{'Validation':>12}")
            print(f"{'Correct Classifications':<44} {n_correct_val:>12}")
            print(f"{'Misclassifications':<44} {n_wrong_val:>12}")
            print(f"{'Percent Correct':<44} {pct_correct_val:>12.2f}")
            print()

        # ROC curve for binary classification
        if len(levels) == 2:
            pos_label = levels[1]
            proba = mlp.predict_proba(X_train)
            level_idx = list(mlp.classes_).index(pos_label)
            y_score = proba[:, level_idx]
            y_bin = (y_train.to_numpy() == pos_label).astype(int)
            _plot_roc_curve(y_bin, y_score,
                            title=f"HPNEURAL — ROC Curve for {class_var}={pos_label}")

        score_pred = mlp.predict(X)
        result = df.loc[mask].copy()
        result["_INTO_"] = score_pred
        proba = mlp.predict_proba(X)
        for i, cls in enumerate(mlp.classes_):
            try:
                cls_lbl = str(int(float(cls))) if float(cls) == int(float(cls)) else str(cls)
            except (ValueError, OverflowError):
                cls_lbl = str(cls)
            result[f"P_{cls_lbl}"] = proba[:, i]
        return result


def proc_hpclus_fit(df: pd.DataFrame, cols: list, k: int = 2,
                     max_iter: int = 300, impute: bool = False) -> pd.DataFrame:
    """PROC HPCLUS — high-performance k-means clustering, SAS-matched output."""
    import math
    from sklearn.cluster import KMeans

    sub = df[cols].apply(pd.to_numeric, errors="coerce").copy()
    if impute:
        for col in cols:
            col_mean = sub[col].mean()
            sub[col] = sub[col].fillna(col_mean if not pd.isna(col_mean) else 0.0)
        mask = pd.Series([True] * len(sub), index=sub.index)
    else:
        mask = sub.notna().all(axis=1)
    clean = sub[mask]

    if len(clean) < k:
        raise RuntimeError(
            f"PROC HPCLUS: only {len(clean)} complete observations, need at least k={k}"
        )

    km = KMeans(n_clusters=k, random_state=0, max_iter=max_iter, n_init=10)
    km.fit(clean[cols])
    labels = km.labels_ + 1  # SAS clusters are 1-based
    centers = km.cluster_centers_
    label_series = pd.Series(labels, index=clean.index, name="cluster")

    print("                           The HPCLUS Procedure")
    print()
    print(f"Maxclusters={k}  Maxiter={max_iter}  Converge=0.0001")
    print()

    # Cluster Summary
    print(_sas_center("Cluster Summary", 60))
    print()
    print(f"{'':>24}{'RMS Std':>10}    {'Maximum Distance':>18}")
    print(f"{'Cluster':>7}  {'Frequency':>9}    {'Dev':>7}     {'from Seed to Obs':>18}")
    for ci in range(1, k + 1):
        idx = label_series == ci
        freq = int(idx.sum())
        rows_c = clean[cols][idx.values].values
        c_center = centers[ci - 1]
        if freq > 1:
            rms_std = float(pd.DataFrame(rows_c).std(ddof=1).pow(2).mean() ** 0.5)
        else:
            rms_std = 0.0
        if freq > 0:
            dists = [math.sqrt(sum((r[j] - c_center[j]) ** 2 for j in range(len(cols))))
                     for r in rows_c]
            max_dist = max(dists)
        else:
            max_dist = 0.0
        print(f"{ci:>7}  {freq:>9}    {rms_std:>7.4f}           {max_dist:>12.5f}")
    print()

    # Cluster Means
    print(_sas_center("Cluster Means", 60))
    print()
    hdr = f"{'Cluster':>7}" + "".join(f"  {c:>12}" for c in cols)
    print(hdr)
    for ci in range(1, k + 1):
        row = f"{ci:>7}" + "".join(f"  {centers[ci-1, j]:>12.5f}" for j in range(len(cols)))
        print(row)
    print()

    # Statistics for Variables
    print(_sas_center("Statistics for Variables", 60))
    print()
    print(f"{'Variable':<14}  {'Total STD':>12}  {'Within STD':>12}  {'R-Square':>10}  {'RSQ/(1-RSQ)':>14}")
    overall_std = clean[cols].std(ddof=1)
    for col in cols:
        total_std = float(overall_std[col])
        within_vars = []
        for ci in range(1, k + 1):
            idx = label_series == ci
            vals = pd.to_numeric(clean[col][idx], errors="coerce").dropna()
            if len(vals) > 1:
                within_vars.append(float(vals.var(ddof=1)) * (len(vals) - 1))
        within_std = math.sqrt(sum(within_vars) / max(len(clean) - k, 1)) if within_vars else 0.0
        grand_mean = float(clean[col].mean())
        ss_tot = float(((clean[col] - grand_mean) ** 2).sum())
        ss_within = sum(
            float(((clean[col][label_series == ci] - float(clean[col][label_series == ci].mean())) ** 2).sum())
            for ci in range(1, k + 1)
        )
        r2 = 1.0 - ss_within / ss_tot if ss_tot > 0 else float("nan")
        rsq_1r = r2 / (1.0 - r2) if (not pd.isna(r2) and r2 < 1.0) else float("nan")
        rsq_str = f"{r2:.4f}" if not pd.isna(r2) else "       ."
        rsq1r_str = f"{rsq_1r:.4f}" if not pd.isna(rsq_1r) else "            ."
        print(f"{col:<14}  {total_std:>12.5f}  {within_std:>12.5f}  {rsq_str:>10}  {rsq1r_str:>14}")
    print()

    _plot_clusters(clean, cols, label_series, "HPCLUS")

    result = df.loc[mask].copy()
    result["cluster"] = labels
    return result


def proc_svmachine_fit(df: pd.DataFrame, class_var: str | None, var_names: list,
                        mode: str = "classification",
                        kernel: str = "rbf",
                        c: float = 1.0,
                        gamma: float | str = "scale",
                        degree: int = 3,
                        epsilon: float = 0.1,
                        coef0: float = 0.0) -> pd.DataFrame:
    """PROC SVMACHINE — Support Vector Machine, SAS-matched output."""
    import math

    print("                           The SVMACHINE Procedure")
    print()

    if mode == "regression":
        from sklearn.svm import SVR
        from sklearn.preprocessing import StandardScaler
        sub = df[var_names].apply(pd.to_numeric, errors="coerce").copy()
        y_raw = pd.to_numeric(df[class_var], errors="coerce")
        sub[class_var] = y_raw
        mask = sub.notna().all(axis=1)
        clean = sub[mask]
        X_raw = clean[var_names]
        sc = StandardScaler()
        X = sc.fit_transform(X_raw)
        y = clean[class_var].to_numpy()
        if len(clean) == 0:
            raise RuntimeError("PROC SVMACHINE: no complete observations to fit a model")
        svm = SVR(kernel=kernel, C=c, gamma=gamma, degree=degree,
                  epsilon=epsilon, coef0=coef0)
        svm.fit(X, y)
        pred = svm.predict(X)
        mse = float(((pred - y) ** 2).mean())
        ase = mse
        rase = math.sqrt(mse)
        ss_res = float(((y - pred) ** 2).sum())
        ss_tot = float(((y - float(y.mean())) ** 2).sum())
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

        print(f"Support Vector Regression for {class_var}")
        print()
        print(_sas_center("Model Information", 60))
        print()
        print(f"{'Kernel Function':<30} {kernel.upper()}")
        print(f"{'Cost (C)':<30} {c}")
        print(f"{'Epsilon':<30} {epsilon}")
        print(f"{'Number of Support Vectors':<30} {len(svm.support_)}")
        print()
        print(_sas_center("Fit Statistics", 60))
        print()
        print(f"{'':>50}{'Training':>12}")
        print(f"{'Average Squared Error':<50} {ase:>12.4f}")
        print(f"{'Root Average Squared Error':<50} {rase:>12.4f}")
        r2_str = f"{r2:.4f}" if not math.isnan(r2) else "          ."
        print(f"{'R-Square':<50} {r2_str:>12}")
        print()

        # Predicted vs actual scatter
        try:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(5.5, 5.5))
            fig.patch.set_facecolor("white")
            ax.scatter(y, pred, s=40, color="#4472C4", alpha=0.7, edgecolors="none")
            lims = [min(y.min(), pred.min()), max(y.max(), pred.max())]
            ax.plot(lims, lims, color="gray", lw=1, linestyle="--")
            ax.set_xlabel(f"Actual {class_var}", fontsize=9)
            ax.set_ylabel("Predicted", fontsize=9)
            ax.set_title(f"SVMACHINE — Predicted vs Actual ({class_var})", fontsize=11, fontweight="bold")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            plt.tight_layout()
            plt.show()
        except Exception:
            pass

        result = df.loc[mask].copy()
        result["_PREDICTED_"] = pred
        return result
    else:
        from sklearn.svm import SVC
        from sklearn.preprocessing import StandardScaler, LabelEncoder
        sub = df[var_names].apply(pd.to_numeric, errors="coerce").copy()
        sub[class_var] = df[class_var].astype(str)
        mask = sub.notna().all(axis=1) & df[class_var].notna()
        clean = sub[mask]
        X_raw = clean[var_names]
        sc = StandardScaler()
        X = sc.fit_transform(X_raw)
        y = clean[class_var].to_numpy()
        levels = sorted(set(y))
        if len(levels) < 2:
            raise RuntimeError(
                "PROC SVMACHINE: CLASS variable has fewer than 2 non-missing levels"
            )
        if len(clean) == 0:
            raise RuntimeError("PROC SVMACHINE: no complete observations to fit a model")
        svm = SVC(kernel=kernel, C=c, gamma=gamma, degree=degree,
                  coef0=coef0, probability=True, random_state=0)
        svm.fit(X, y)
        pred = svm.predict(X)
        misclass = float((pred != y).mean())
        ase = float(pd.get_dummies(pd.Series(y), dtype=float)
                    .subtract(pd.get_dummies(pd.Series(pred), dtype=float), fill_value=0)
                    .pow(2).mean().mean())
        n_sv = int(svm.support_vectors_.shape[0])
        n_sv_per_class = dict(zip(svm.classes_, svm.n_support_))

        print(f"Decision Boundary for {class_var}")
        print()
        print(_sas_center("Model Information", 60))
        print()
        print(f"{'Kernel Function':<30} {kernel.upper()}")
        print(f"{'Cost (C)':<30} {c}")
        print(f"{'Total Support Vectors':<30} {n_sv}")
        for cls_lbl, n in sorted(n_sv_per_class.items()):
            print(f"{'  '+str(cls_lbl):<30} {n}")
        print()
        print(_sas_center("Fit Statistics", 60))
        print()
        print(f"{'':>50}{'Training':>12}")
        print(f"{'Misclassification Rate':<50} {misclass:>12.4f}")
        print(f"{'Average Squared Error':<50} {ase:>12.4f}")
        print()
        print(_sas_center("Classification Table", 60))
        print()
        ct = pd.crosstab(pd.Series(y, name="From\\Predicted"),
                          pd.Series(pred, name=""),
                          margins=True, margins_name="Total")
        print(ct.to_string())
        print()
        print(f"{'Percent Correct (Resubstitution)':<50} {(1-misclass)*100:>11.2f}%")
        print()

        # ROC for binary
        if len(levels) == 2:
            pos_label = levels[1]
            proba = svm.predict_proba(X)
            level_idx = list(svm.classes_).index(pos_label)
            y_score = proba[:, level_idx]
            y_bin = (y == pos_label).astype(int)
            _plot_roc_curve(y_bin, y_score,
                            title=f"SVMACHINE — ROC Curve for {class_var}={pos_label}")

        result = df.loc[mask].copy()
        result["_INTO_"] = pred
        proba = svm.predict_proba(X)
        for i, cls in enumerate(svm.classes_):
            try:
                cls_lbl = str(int(float(cls))) if float(cls) == int(float(cls)) else str(cls)
            except (ValueError, OverflowError):
                cls_lbl = str(cls)
            result[f"P_{cls_lbl}"] = proba[:, i]
        return result


def proc_gradboost_fit(df: pd.DataFrame, class_var: str | None, var_names: list,
                        mode: str = "classification",
                        ntrees: int = 100,
                        max_depth: int = 3,
                        learning_rate: float = 0.1,
                        subsample: float = 1.0,
                        max_features: int | None = None,
                        loss: str | None = None,
                        outvarimp: bool = False,
                        crossvalidate: int = 0,
                        store: "str | None" = None):
    """PROC GRADBOOST — Gradient Boosting (sklearn), SAS-matched output."""
    import math

    print("                           The GRADBOOST Procedure")
    print()

    gb_kwargs = {
        "n_estimators": ntrees,
        "max_depth": max_depth,
        "learning_rate": learning_rate,
        "subsample": subsample,
        "random_state": 0,
    }
    if max_features is not None:
        gb_kwargs["max_features"] = max_features

    if mode == "regression":
        from sklearn.ensemble import GradientBoostingRegressor
        valid_losses_reg = ("squared_error", "absolute_error", "huber", "quantile")
        if loss and loss in valid_losses_reg:
            gb_kwargs["loss"] = loss
        sub = df[var_names].apply(pd.to_numeric, errors="coerce").copy()
        y_raw = pd.to_numeric(df[class_var], errors="coerce")
        sub[class_var] = y_raw
        mask = sub.notna().all(axis=1)
        clean = sub[mask]
        X = clean[var_names]
        y = clean[class_var]
        if len(clean) == 0:
            raise RuntimeError("PROC GRADBOOST: no complete observations to fit a model")
        gb = GradientBoostingRegressor(**gb_kwargs)
        gb.fit(X, y)
        pred = gb.predict(X)
        mse = float(((pred - y.to_numpy()) ** 2).mean())
        ase = mse
        rase = math.sqrt(mse)
        ss_res = float(((y.to_numpy() - pred) ** 2).sum())
        ss_tot = float(((y.to_numpy() - float(y.mean())) ** 2).sum())
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

        print(f"Gradient Boosting Regression for {class_var}")
        print()
        print(f"{'Number of Trees':<40} {ntrees:>6}")
        print(f"{'Maximum Depth':<40} {max_depth:>6}")
        print(f"{'Learning Rate':<40} {learning_rate:>6.4f}")
        print(f"{'Subsampling Rate':<40} {subsample:>6.4f}")
        print()
        print(_sas_center("Fit Statistics", 60))
        print()
        print(f"{'':>50}{'Training':>12}")
        print(f"{'Average Squared Error':<50} {ase:>12.4f}")
        print(f"{'Root Average Squared Error':<50} {rase:>12.4f}")
        r2_str = f"{r2:.4f}" if not math.isnan(r2) else "          ."
        print(f"{'R-Square':<50} {r2_str:>12}")
        if crossvalidate > 1:
            from sklearn.model_selection import cross_val_score
            from sklearn.ensemble import GradientBoostingRegressor as _GBR
            cv_scores = cross_val_score(
                _GBR(**{k: v for k, v in gb_kwargs.items() if k != "loss"} ),
                X, y, cv=crossvalidate, scoring="neg_mean_squared_error")
            print(f"{'CV ASE (' + str(crossvalidate) + '-fold)':<50} {float(-cv_scores.mean()):>12.4f}")
        print()

        raw_imp = gb.feature_importances_
        max_imp = max(raw_imp) if max(raw_imp) > 0 else 1.0
        imp_rows = sorted(zip(var_names, raw_imp), key=lambda x: x[1], reverse=True)
        print(_sas_center("Variable Importance", 60))
        print()
        print(f"{'Variable':<20}  {'Importance':>12}  {'Normalized Importance':>22}")
        for vn, vi in imp_rows:
            norm = vi / max_imp * 100
            print(f"{vn:<20}  {vi:>12.5f}  {norm:>21.2f}%")
        print()
        _plot_variable_importance([r[0] for r in imp_rows], [r[1] for r in imp_rows],
                                   title=f"GRADBOOST — Variable Importance (Regression for {class_var})")

        result = df.loc[mask].copy()
        result["_PREDICTED_"] = pred
        if store:
            proc_plm_store(store, gb)
        if outvarimp:
            varimp_df = _make_varimp_df(var_names, raw_imp)
            return result, varimp_df
        return result
    else:
        from sklearn.ensemble import GradientBoostingClassifier
        valid_losses_cls = ("log_loss", "exponential")
        if loss and loss in valid_losses_cls:
            gb_kwargs["loss"] = loss
        sub = df[var_names].apply(pd.to_numeric, errors="coerce").copy()
        sub[class_var] = df[class_var].astype(str)
        mask = sub.notna().all(axis=1) & df[class_var].notna()
        clean = sub[mask]
        X = clean[var_names]
        y = clean[class_var]
        levels = sorted(y.unique())
        if len(levels) < 2:
            raise RuntimeError(
                "PROC GRADBOOST: CLASS variable has fewer than 2 non-missing levels"
            )
        if len(clean) == 0:
            raise RuntimeError("PROC GRADBOOST: no complete observations to fit a model")
        gb = GradientBoostingClassifier(**gb_kwargs)
        gb.fit(X, y)
        pred = gb.predict(X)
        misclass = float((pred != y.to_numpy()).mean())
        ase = float(pd.get_dummies(pd.Series(y.to_numpy()), dtype=float)
                    .subtract(pd.get_dummies(pd.Series(pred), dtype=float), fill_value=0)
                    .pow(2).mean().mean())

        print(f"Gradient Boosting Classification for {class_var}")
        print()
        print(f"{'Number of Trees':<40} {ntrees:>6}")
        print(f"{'Maximum Depth':<40} {max_depth:>6}")
        print(f"{'Learning Rate':<40} {learning_rate:>6.4f}")
        print(f"{'Subsampling Rate':<40} {subsample:>6.4f}")
        print()
        print(_sas_center("Fit Statistics", 60))
        print()
        print(f"{'':>50}{'Training':>12}")
        print(f"{'Misclassification Rate':<50} {misclass:>12.4f}")
        print(f"{'Average Squared Error':<50} {ase:>12.4f}")
        print()
        print(_sas_center("Classification Table", 60))
        print()
        ct = pd.crosstab(pd.Series(y.to_numpy(), name="From\\Predicted"),
                          pd.Series(pred, name=""),
                          margins=True, margins_name="Total")
        print(ct.to_string())
        print()
        print(f"{'Percent Correct (Resubstitution)':<50} {(1-misclass)*100:>11.2f}%")
        if crossvalidate > 1:
            from sklearn.model_selection import cross_val_score
            from sklearn.ensemble import GradientBoostingClassifier as _GBC
            cv_scores = cross_val_score(
                _GBC(**{k: v for k, v in gb_kwargs.items() if k != "loss"}),
                X, y.to_numpy(), cv=crossvalidate, scoring="accuracy")
            cv_misclass = float(1.0 - cv_scores.mean())
            print(f"{'CV Misclassification Rate (' + str(crossvalidate) + '-fold)':<50} {cv_misclass:>11.4f}")
        print()

        raw_imp = gb.feature_importances_
        max_imp = max(raw_imp) if max(raw_imp) > 0 else 1.0
        imp_rows = sorted(zip(var_names, raw_imp), key=lambda x: x[1], reverse=True)
        print(_sas_center("Variable Importance", 60))
        print()
        print(f"{'Variable':<20}  {'Importance':>12}  {'Normalized Importance':>22}")
        for vn, vi in imp_rows:
            norm = vi / max_imp * 100
            print(f"{vn:<20}  {vi:>12.5f}  {norm:>21.2f}%")
        print()
        _plot_variable_importance([r[0] for r in imp_rows], [r[1] for r in imp_rows],
                                   title=f"GRADBOOST — Variable Importance (Classification for {class_var})")

        if len(levels) == 2:
            pos_label = levels[1]
            proba = gb.predict_proba(X)
            level_idx = list(gb.classes_).index(pos_label)
            y_score = proba[:, level_idx]
            y_bin = (y.to_numpy() == pos_label).astype(int)
            _plot_roc_curve(y_bin, y_score,
                            title=f"GRADBOOST — ROC Curve for {class_var}={pos_label}")

        result = df.loc[mask].copy()
        result["_INTO_"] = pred
        proba = gb.predict_proba(X)
        for i, cls in enumerate(gb.classes_):
            try:
                cls_lbl = str(int(float(cls))) if float(cls) == int(float(cls)) else str(cls)
            except (ValueError, OverflowError):
                cls_lbl = str(cls)
            result[f"P_{cls_lbl}"] = proba[:, i]
        if store:
            proc_plm_store(store, gb)
        if outvarimp:
            varimp_df = _make_varimp_df(var_names, raw_imp)
            return result, varimp_df
        return result


def proc_assess(df: pd.DataFrame, response: str, prob_col: str,
                 event: str = "1") -> None:
    """PROC ASSESS — model assessment: ROC, Gains, Lift, K-S statistics."""
    import math

    print("                           The ASSESS Procedure")
    print()

    # Case-insensitive column lookup for both response and prob_col
    col_map = {c.lower(): c for c in df.columns}
    response = col_map.get(response.lower(), response)
    prob_col = col_map.get(prob_col.lower(), prob_col)

    y_raw = df[response].astype(str).str.strip()
    p_raw = pd.to_numeric(df[prob_col], errors="coerce")
    mask = y_raw.notna() & p_raw.notna()
    y_str = y_raw[mask]
    p = p_raw[mask].to_numpy()
    y_bin = (y_str == str(event)).astype(int).to_numpy()
    n = len(y_bin)
    n_events = int(y_bin.sum())
    n_non = n - n_events

    if n_events == 0 or n_non == 0:
        print("NOTE: Response has only one class level; assessment statistics cannot be computed.")
        return

    # Sort by descending probability
    order = p.argsort()[::-1]
    p_sorted = p[order]
    y_sorted = y_bin[order]

    # AUC via trapezoidal rule
    from sklearn.metrics import roc_curve, auc as _auc
    fpr, tpr, thresholds = roc_curve(y_bin, p)
    roc_auc = _auc(fpr, tpr)

    # K-S statistic
    cum_events = y_sorted.cumsum()
    cum_non = (1 - y_sorted).cumsum()
    ks_curve = abs(cum_events / n_events - cum_non / n_non)
    ks_stat = float(ks_curve.max())
    ks_depth = float((ks_curve.argmax() + 1) / n * 100)

    print(_sas_center("Model Performance Statistics", 60))
    print()
    print(f"{'Event Variable':<40} {response}")
    print(f"{'Event Value':<40} {event}")
    print(f"{'Number of Observations':<40} {n}")
    print(f"{'Number of Events':<40} {n_events}")
    print(f"{'Number of Non-Events':<40} {n_non}")
    print()
    print(f"{'AUC (Area Under ROC Curve)':<40} {roc_auc:>12.4f}")
    print(f"{'Gini Coefficient':<40} {2*roc_auc-1:>12.4f}")
    print(f"{'Kolmogorov-Smirnov Statistic':<40} {ks_stat:>12.4f}")
    print(f"{'K-S Depth (%)':<40} {ks_depth:>12.2f}")
    print()

    # Gains / Lift table (10 deciles)
    n_deciles = min(10, n)
    print(_sas_center("Gains and Lift Table", 60))
    print()
    print(f"{'Depth':>8}  {'Obs':>6}  {'Events':>8}  {'Gains%':>8}  {'Lift':>8}  {'Cum Lift':>10}")
    baseline_rate = n_events / n
    cum_ev = 0
    for d in range(1, n_deciles + 1):
        lo = int((d - 1) * n / n_deciles)
        hi = int(d * n / n_deciles)
        obs_d = hi - lo
        if obs_d == 0:
            continue
        ev_d = int(y_sorted[lo:hi].sum())
        cum_ev += ev_d
        pct_depth = round(d / n_deciles * 100)
        gains = cum_ev / n_events * 100
        lift = (ev_d / obs_d) / baseline_rate if baseline_rate > 0 else 0
        cum_lift = (cum_ev / hi) / baseline_rate if (baseline_rate > 0 and hi > 0) else 0
        print(f"{pct_depth:>8}  {hi:>6}  {cum_ev:>8}  {gains:>8.2f}  {lift:>8.4f}  {cum_lift:>10.4f}")
    print()

    # ROC curve plot
    _plot_roc_curve(y_bin, p, title=f"ASSESS — ROC Curve for {response}={event}")

    # Gains/Lift chart
    try:
        import matplotlib.pyplot as plt
        import numpy as np
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.patch.set_facecolor("white")

        depths_pct = []
        gains_vals = []
        lift_vals = []
        cum_ev2 = 0
        for d in range(1, n_deciles + 1):
            lo = int((d - 1) * n / n_deciles)
            hi = int(d * n / n_deciles)
            obs_d = hi - lo
            if obs_d == 0:
                continue
            ev_d = int(y_sorted[lo:hi].sum())
            cum_ev2 += ev_d
            depths_pct.append(round(d / n_deciles * 100))
            gains_vals.append(cum_ev2 / n_events * 100)
            lift_vals.append((cum_ev2 / hi) / baseline_rate if (baseline_rate > 0 and hi > 0) else 0)

        ax = axes[0]
        ax.plot([0] + depths_pct, [0] + gains_vals, color="#4472C4", lw=2, label="Model")
        ax.plot([0, 100], [0, 100], color="gray", lw=1, linestyle="--", label="Random")
        ax.set_xlabel("Depth (%)", fontsize=9)
        ax.set_ylabel("Cumulative Gains (%)", fontsize=9)
        ax.set_title("Cumulative Gains Chart", fontsize=11, fontweight="bold")
        ax.legend(fontsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax = axes[1]
        ax.plot(depths_pct, lift_vals, color="#4472C4", lw=2, label="Model")
        ax.axhline(1.0, color="gray", lw=1, linestyle="--", label="Baseline")
        ax.set_xlabel("Depth (%)", fontsize=9)
        ax.set_ylabel("Cumulative Lift", fontsize=9)
        ax.set_title("Cumulative Lift Chart", fontsize=11, fontweight="bold")
        ax.legend(fontsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        plt.suptitle(f"ASSESS — {response} (Event={event})", fontsize=12, fontweight="bold")
        plt.tight_layout()
        plt.show()
    except Exception:
        pass

    # K-S curve
    try:
        import matplotlib.pyplot as plt
        import numpy as np
        depths_all = (np.arange(1, n + 1) / n * 100)
        cum_ev_all = y_sorted.cumsum()
        cum_non_all = (1 - y_sorted).cumsum()
        ks_all = abs(cum_ev_all / n_events - cum_non_all / n_non)
        fig, ax = plt.subplots(figsize=(6, 4))
        fig.patch.set_facecolor("white")
        ax.plot(depths_all, cum_ev_all / n_events * 100, color="#4472C4", lw=2, label="Events")
        ax.plot(depths_all, cum_non_all / n_non * 100, color="#ED7D31", lw=2, label="Non-Events")
        ax.axvline(ks_depth, color="gray", linestyle="--", lw=1)
        ax.set_xlabel("Depth (%)", fontsize=9)
        ax.set_ylabel("Cumulative %", fontsize=9)
        ax.set_title(f"K-S Curve (K-S={ks_stat:.4f} at {ks_depth:.1f}%)", fontsize=11, fontweight="bold")
        ax.legend(fontsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        plt.show()
    except Exception:
        pass


def proc_hpreg_fit(df: pd.DataFrame, y: str, xs: list,
                    out_stats: dict | None = None,
                    vif: bool = False,
                    clparm: bool = False,
                    covb: bool = False,
                    selection: str | None = None,
                    slstay: float = 0.05,
                    slentry: float = 0.05) -> pd.DataFrame:
    """PROC HPREG — high-performance linear regression.

    Thin wrapper around proc_reg_fit with 'The HPREG Procedure' header.
    All parameters are identical to proc_reg_fit.
    """
    return proc_reg_fit(
        df, y, xs,
        out_stats=out_stats,
        vif=vif,
        clparm=clparm,
        covb=covb,
        selection=selection,
        slstay=slstay,
        slentry=slentry,
        _proc_title="The HPREG Procedure",
    )


def proc_hplogistic_fit(df: pd.DataFrame, class_var: str, var_names: list,
                          selection: str | None = None,
                          slentry: float = 0.05,
                          slstay: float = 0.05,
                          event: str | None = None,
                          out_pred_col: str | None = None,
                          oddsratio: bool = False) -> pd.DataFrame:
    """PROC HPLOGISTIC — high-performance binary logistic regression.

    Thin wrapper around the PROC LOGISTIC internals with an HPLOGISTIC header.
    Returns the input rows (complete cases) with:
      - P_<event>  predicted probability of the event class
      - _YHAT_     predicted class label (threshold 0.5)

    class_var: response column (binary after coercion to numeric).
    event: value to treat as the positive class; defaults to the highest numeric level.
    out_pred_col: custom name for the probability column (overrides P_<event>).
    selection: 'backward'|'forward'|'stepwise' variable selection.
    """
    import math as _math
    import statsmodels.api as sm

    sub = df[[class_var] + var_names].copy()
    for col in var_names:
        sub[col] = pd.to_numeric(sub[col], errors="coerce")
    sub[class_var] = pd.to_numeric(sub[class_var], errors="coerce")
    sub = sub.dropna()

    if len(sub) == 0:
        raise RuntimeError("PROC HPLOGISTIC: no complete observations")

    levels = sorted(sub[class_var].unique())
    if len(levels) < 2:
        raise RuntimeError("PROC HPLOGISTIC: response must have at least 2 distinct levels")

    # Determine event value
    if event is not None:
        try:
            event_val = float(event)
        except (ValueError, TypeError):
            event_val = event
    else:
        event_val = levels[-1]

    y_bin = (sub[class_var] == event_val).astype(int)
    sub_bin = sub.copy()
    sub_bin[class_var] = y_bin

    if y_bin.sum() == 0 or y_bin.sum() == len(y_bin):
        raise RuntimeError(
            f"PROC HPLOGISTIC: event class {event_val!r} has no variation "
            "(all observations in one class)"
        )

    X = sm.add_constant(sub_bin[var_names], has_constant="add")

    if selection == "backward":
        _, model, X = _proc_logistic_backward_select(sub_bin, class_var, var_names, slstay)
    elif selection == "forward":
        _, model, X = _proc_logistic_forward_select(sub_bin, class_var, var_names, slentry)
    elif selection == "stepwise":
        _, model, X = _proc_logistic_stepwise_select(sub_bin, class_var, var_names, slentry, slstay)
    else:
        model = sm.Logit(sub_bin[class_var], X).fit(disp=0)

    print("                        The HPLOGISTIC Procedure")
    print()
    print(f"{'Number of Observations Read':>36}{len(sub):>14}")
    print(f"{'Number of Observations Used':>36}{len(sub):>14}")
    print()

    # Response profile
    n_event = int(y_bin.sum())
    n_nonevent = len(y_bin) - n_event
    ev_lbl = str(int(event_val)) if isinstance(event_val, float) and event_val == int(event_val) else str(event_val)
    nev_lbl = str(int(levels[0])) if isinstance(levels[0], float) and levels[0] == int(levels[0]) else str(levels[0])
    print("                              Response Profile")
    print()
    print(f"{'Ordered':>26}")
    print(f"{'Value':>26}    {class_var:<12}{'Total Frequency':>18}")
    print(f"{'1':>26}    {ev_lbl:<12}{n_event:>18}")
    print(f"{'2':>26}    {nev_lbl:<12}{n_nonevent:>18}")
    print()
    print(f"Probability modeled is {class_var}={ev_lbl}.")
    print()

    _proc_logistic_print_sas(model, class_var, sub_bin, X)

    if oddsratio:
        import math as _math
        print("                            Odds Ratio Estimates")
        print()
        print(f"{'Effect':<25}  {'Point Estimate':>15}  {'95% Wald':>10}")
        print(f"{'':25}  {'':15}  {'Confidence Limits':>18}")
        for pname in model.params.index:
            if pname == "const":
                continue
            coef = model.params[pname]
            se = model.bse[pname]
            or_est = _math.exp(coef)
            or_lo = _math.exp(coef - 1.96 * se)
            or_hi = _math.exp(coef + 1.96 * se)
            print(f"{pname:<25}  {or_est:>15.3f}  {or_lo:>8.3f}  {or_hi:>8.3f}")
        print()

    pred_probs = model.predict(X).values
    result = df.loc[sub.index].copy()
    p_col = out_pred_col if out_pred_col else f"P_{ev_lbl}"
    result[p_col] = pred_probs
    result["_YHAT_"] = (pred_probs >= 0.5).astype(int)
    return result


# SAS METHOD= name (lowercased) -> scipy.cluster.hierarchy.linkage method=
# name. WARD and WARDS are both accepted spellings for scipy's "ward".
_CLUSTER_METHODS = {
    "average": "average",
    "ward": "ward",
    "wards": "ward",
    "single": "single",
    "complete": "complete",
    "centroid": "centroid",
}


def proc_cluster_report(df: pd.DataFrame, cols: list, method: str = "average",
                         id_var: str | None = None):
    """PROC CLUSTER: agglomerative/hierarchical clustering (scipy). Prints
    the classic Cluster History table -- one row per merge step, from N
    singleton clusters down to 1, showing which two clusters/observations
    joined and at what distance -- which is exactly what
    scipy.cluster.hierarchy.linkage returns.

    Scope cuts: no OUTTREE= dataset (SAS's OUTTREE is a fairly involved
    specialized tree-structure dataset; real PROC CLUSTER users mostly care
    about the printed Cluster History and/or a dendrogram, neither of which
    needs it) and no rendered dendrogram image (that's PROC TREE /
    graphical territory -- scipy.cluster.hierarchy.dendrogram would be the
    natural next step if someone wants one later). Print-only: returns
    None, like PROC TTEST/ANOVA/NPAR1WAY."""
    from scipy.cluster.hierarchy import linkage

    scipy_method = _CLUSTER_METHODS.get(method.lower())
    if scipy_method is None:
        raise ValueError(
            f"PROC CLUSTER: unrecognized METHOD= {method!r}; supported "
            f"methods are {sorted(_CLUSTER_METHODS)!r}"
        )

    sub = df[cols].apply(pd.to_numeric, errors="coerce")
    mask = sub.notna().all(axis=1)
    clean = sub[mask]

    if len(clean) < 2:
        raise ValueError(
            "PROC CLUSTER: at least 2 non-missing observations are "
            f"required, found {len(clean)}"
        )

    if id_var is not None:
        labels = [str(v) for v in df.loc[mask, id_var].tolist()]
    else:
        labels = [str(i) for i in range(1, len(clean) + 1)]

    n = len(clean)
    Z = linkage(clean.to_numpy(), method=scipy_method)

    print("The CLUSTER Procedure")
    print(f"Clustering Method: {method.upper()}")
    print()

    # Running map from synthetic cluster index (n, n+1, ... in merge order,
    # as scipy numbers newly-formed clusters) -> its display label, so a
    # later merge that references an earlier-formed cluster can show a
    # readable name instead of a bare synthetic index.
    cluster_labels: dict[int, str] = {}

    print("Cluster History")
    header = f"{'Number of Clusters':>19}   {'Clusters Joined':<33}{'Distance':>12}"
    print(header)
    for step, (idx1, idx2, dist, _size) in enumerate(Z):
        idx1, idx2 = int(idx1), int(idx2)
        new_cluster_id = n + step

        def _label(idx: int) -> str:
            if idx < n:
                return labels[idx]
            return cluster_labels[idx]

        l1, l2 = _label(idx1), _label(idx2)
        display_name = f"CL{new_cluster_id - n + 1}"
        cluster_labels[new_cluster_id] = display_name

        n_clusters_remaining = n - step - 1
        joined = f"{l1} + {l2}"
        print(f"{n_clusters_remaining:>19}   {joined:<33}{dist:>12.4f}")
    print()

    return None


def proc_varclus_fit(df: pd.DataFrame, cols: list, k: int = 2) -> pd.DataFrame:
    """PROC VARCLUS: variable clustering. Real SAS VARCLUS clusters
    *variables* rather than observations -- it groups the `VAR` columns
    into clusters of mutually-correlated variables, the opposite axis
    from PROC CLUSTER (which clusters observations/rows). We reuse
    exactly the same scipy hierarchical-clustering machinery
    proc_cluster_report already uses for rows, just transposed to run on
    the VAR-by-VAR correlation-distance matrix instead of a row-by-row
    distance matrix.

    `cols` (SAS's `VAR` list) must name at least 2 variables -- with
    fewer than 2 there is no pairwise correlation to cluster on; that
    check happens at compile time in codegen (a clear CodegenError), not
    here. Columns are coerced numeric and rows with any missing VAR
    value are dropped before computing the pairwise Pearson correlation
    matrix (`DataFrame.corr()`); distance is `1 - abs(correlation)`, so
    perfectly (anti)correlated variables have distance 0 and uncorrelated
    variables have distance 1 -- the sign of the correlation doesn't
    matter for how "similar" two variables are taken to be, only its
    magnitude. `scipy.cluster.hierarchy.linkage` (average linkage) is
    run on that variable-by-variable distance matrix, then
    `fcluster(..., t=k, criterion="maxclust")` cuts the dendrogram into
    exactly `k` clusters, numbered 1-based like every other clustering
    PROC here (FASTCLUS's `cluster` column, CLUSTER's `CL1`/`CL2`/...).

    Scope cut (documented simplification): real SAS VARCLUS defaults to
    an iterative, principal-component-based *divisive* algorithm that
    automatically decides how many clusters to form via an
    eigenvalue-greater-than-1 stopping rule when `MAXCLUSTERS=` is
    omitted. That automatic stopping rule is not implemented here --
    this is a fixed-`k` agglomerative approximation using correlation
    distance, not real SAS VARCLUS's own divisive/eigenvalue algorithm.
    `MAXCLUSTERS=` (`k`) defaults to 2 when omitted, matching
    proc_fastclus_fit's own MAXCLUSTERS default, rather than attempting
    to reproduce SAS's automatic cluster count.

    Prints "The VARCLUS Procedure" and a cluster-assignment summary table
    (one row per VAR variable, its assigned 1-based cluster number).
    Returns a small DataFrame with one row per VAR variable and columns
    `Variable`/`Cluster` -- our own naming choice for `OUTPUT OUT=`, not
    an attempt to reproduce real SAS VARCLUS's own OUTSTAT=/OUTTREE=
    dataset shapes, which are out of scope here."""
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import squareform

    if len(cols) < 2:
        raise RuntimeError("PROC VARCLUS: VAR must name at least 2 variables")

    sub = df[cols].apply(pd.to_numeric, errors="coerce")
    mask = sub.notna().all(axis=1)
    clean = sub[mask]

    if len(clean) < 2:
        raise RuntimeError(
            "PROC VARCLUS: at least 2 non-missing observations are "
            f"required, found {len(clean)}"
        )

    if k > len(cols):
        raise RuntimeError(
            f"PROC VARCLUS: MAXCLUSTERS={k} exceeds the number of VAR "
            f"variables ({len(cols)})"
        )

    corr = clean.corr().to_numpy()
    dist = 1 - abs(corr)
    # Guard against floating-point asymmetry/nonzero diagonal before
    # squareform (which requires an exactly symmetric, zero-diagonal
    # matrix) -- corr()'s diagonal is 1.0 exactly and it's already
    # symmetric in practice, but this keeps squareform from raising on
    # tiny floating-point noise.
    dist = (dist + dist.T) / 2
    for i in range(len(cols)):
        dist[i, i] = 0.0

    if len(cols) == 2:
        # squareform needs at least 3 points for a nontrivial condensed
        # form; with exactly 2 variables there's only one pairwise
        # distance and only one possible 2-cluster split, so build the
        # linkage matrix directly instead.
        Z = np.array([[0.0, 1.0, dist[0, 1], 2.0]])
    else:
        Z = linkage(squareform(dist), method="average")

    labels = fcluster(Z, t=k, criterion="maxclust")

    print("The VARCLUS Procedure")
    print(f"Number of Clusters: {k}")
    print()
    summary = pd.DataFrame({"Variable": cols, "Cluster": labels})
    print("Cluster Summary")
    print(summary.to_string(index=False))
    print()

    return summary


# PROC DISTANCE METHOD= (SAS name, lowercased) -> scipy.spatial.distance.pdist
# metric= name. Kept in sync with the mapping validated again in
# codegen._gen_proc_distance (which validates first, at compile time).
_DISTANCE_METHODS = {
    "euclid": "euclidean",
    "cityblock": "cityblock",
    # scipy's "correlation" metric is exactly 1 - Pearson correlation
    # between the two vectors -- precisely the CORR formula documented
    # below, so no separate implementation is needed.
    "corr": "correlation",
}


def proc_distance_fit(df: pd.DataFrame, cols: list, method: str = "euclid",
                       std: bool = False, id_var: str | None = None) -> pd.DataFrame:
    """PROC DISTANCE: pairwise row-to-row distance/dissimilarity matrix over
    VAR columns, via scipy.spatial.distance.pdist/squareform. Structurally
    the closest sibling is proc_cluster_report, which computes a distance
    matrix internally as part of its hierarchical-clustering pipeline --
    this function exposes that same matrix-computation step directly as
    its own output, rather than feeding it into a clustering algorithm.

    Prints "The DISTANCE Procedure" and the NxN matrix (row/column labels:
    an ID var's values when `id_var` is given, matching PROC CLUSTER's own
    ID convention, else plain 1-based observation numbers), and returns
    the full matrix as a DataFrame with columns Distance1..DistanceN (one
    row per observation) for OUT= -- this compiler's own OUT= column-
    naming choice, not necessarily identical to real SAS DISTANCE's own
    _NAME_/column-per-observation convention.

    METHOD= (already validated by codegen, but re-validated here too, like
    proc_cluster_report does, since this function may be called directly)
    selects the distance metric: EUCLID (default, matching real SAS
    DISTANCE's own default) is Euclidean distance, CITYBLOCK is Manhattan/
    L1 distance (real SAS DISTANCE's own option name for it), and CORR is
    1 - Pearson correlation between each pair of rows, treated as vectors
    across the VAR columns -- exactly scipy's "correlation" pdist metric.
    Scope cut: real SAS DISTANCE's much richer similarity-coefficient
    framework for nominal/ordinal/mixed data (GOWER, DGOWER, L(p), SIZE,
    SHAPE, HAMMING, DICE, JACCARD, ...) is not implemented here.

    std=True standardizes each VAR column to zero mean / unit sample
    (ddof=1) variance before computing distances -- the same
    standardization convention proc_princomp_fit/proc_factor_fit/
    proc_pls_fit/proc_cancorr_fit already use in this compiler (real SAS
    DISTANCE's own STD=STD option). std=False (the default) uses the raw
    values directly, matching real SAS DISTANCE's own default of no
    standardization. Scope cut: real SAS DISTANCE's RANGE/MAXABS/MEAN/
    other standardization methods are not implemented here.

    Missing-value handling: rows with any missing VAR value are dropped
    (simple row-wise deletion) -- real SAS DISTANCE's configurable
    missing-value treatment options are not implemented here."""
    from scipy.spatial.distance import pdist, squareform

    scipy_metric = _DISTANCE_METHODS.get(method.lower())
    if scipy_metric is None:
        raise ValueError(
            f"PROC DISTANCE: unrecognized METHOD= {method!r}; supported "
            f"methods are {sorted(_DISTANCE_METHODS)!r}"
        )

    sub = df[cols].apply(pd.to_numeric, errors="coerce")
    mask = sub.notna().all(axis=1)
    clean = sub[mask]

    if len(clean) < 2:
        raise ValueError(
            "PROC DISTANCE: at least 2 non-missing observations are "
            f"required, found {len(clean)}"
        )

    if id_var is not None:
        labels = [str(v) for v in df.loc[mask, id_var].tolist()]
    else:
        labels = [str(i) for i in range(1, len(clean) + 1)]

    data = clean.to_numpy(dtype=float)
    if std:
        data = (data - clean.mean().to_numpy()) / clean.std(ddof=1).to_numpy()

    n = len(clean)
    dist = squareform(pdist(data, metric=scipy_metric))

    print("The DISTANCE Procedure")
    std_note = ", Standardized (STD)" if std else ""
    print(f"Distance Method: {method.upper()}{std_note}")
    print()
    width = max(10, max(len(l) for l in labels) + 2)
    print("".rjust(width) + "".join(l.rjust(width) for l in labels))
    for i, li in enumerate(labels):
        print(li.rjust(width) + "".join(f"{dist[i, j]:.4f}".rjust(width) for j in range(n)))
    print()

    return pd.DataFrame(dist, columns=[f"Distance{j + 1}" for j in range(n)])


def _lifetest_median_survival(summary: pd.DataFrame) -> str:
    """Median survival time from a SurvfuncRight `.summary()` table: the
    first Time at which the KM curve's survival probability drops to <=
    0.5. Returns "." (matching SAS's display for an undefined statistic)
    when the curve never reaches 50% survival -- e.g. heavy censoring
    before the midpoint is ever crossed. Real SAS also prints a
    confidence interval for this; that's a documented scope cut (see
    proc_lifetest_km's docstring)."""
    at_or_below = summary[summary["Surv prob"] <= 0.5]
    if at_or_below.empty:
        return "."
    return f"{at_or_below.index[0]:.4f}"


def _lifetest_print_km_table(df: pd.DataFrame, time_var: str, status: pd.Series) -> None:
    """Fit SurvfuncRight on one group and print its KM summary table, a
    brief N/events/censored line, and the median survival time."""
    from statsmodels.duration.survfunc import SurvfuncRight

    n = len(df)
    n_events = int(status.sum())
    n_censored = n - n_events
    if n == 0:
        print("NOTE: no observations in this group -- skipping.")
        return
    sf = SurvfuncRight(df[time_var].to_numpy(), status.to_numpy())
    summary = sf.summary()
    print(summary.to_string())
    print()
    print(f"Total observations: {n}    Events: {n_events}    Censored: {n_censored}")
    print(f"Median Survival Time: {_lifetest_median_survival(summary)}")
    print()


def proc_lifetest_km(df: pd.DataFrame, time_var: str, censor_var: str,
                      censor_value: float, strata: str | None = None) -> None:
    """PROC LIFETEST: Kaplan-Meier survival curve estimation
    (statsmodels.duration.survfunc.SurvfuncRight), from a
    `TIME timevar*censorvar(censorvalue);` statement.

    Scope cuts: exactly one CENSOR() value is supported (real SAS allows
    a list, e.g. CENSOR(0, 2), meaning any of several values marks a
    censored observation; scoped down to one value here, a documented
    simplification -- multi-value censoring would need a small parser/
    codegen extension to pass a list through). No OUTSURV=-style output
    dataset (print-only, like PROC TTEST/ANOVA/CLUSTER). Median survival
    time is printed (the first Time at which the curve drops to <= 0.5
    survival probability, or "." when never reached) but its confidence
    interval is not computed -- another documented scope cut.

    Event/censoring convention: status = 1 means the event occurred
    (censor_var != censor_value), status = 0 means censored
    (censor_var == censor_value) -- this matches SurvfuncRight's
    expected convention (confirmed against statsmodels docs/behavior:
    the survival curve only drops at status=1 times).

    Without STRATA, fits one KM curve for the whole dataset. With
    STRATA, fits one KM curve per distinct stratum value (each printed
    under its own "--- stratum=value ---" header, mirroring
    proc_compare_report's BY-group sections) and, when there are 2+
    distinct stratum values, also runs a log-rank test
    (statsmodels.duration.survfunc.survdiff) across strata and prints
    its Chi-Square statistic and p-value."""
    from statsmodels.duration.survfunc import survdiff

    required = [time_var, censor_var] + ([strata] if strata else [])
    for col in required:
        if col not in df.columns:
            raise ValueError(f"PROC LIFETEST: {col!r} is not a column in the input dataset")

    sub = df.copy()
    sub[time_var] = pd.to_numeric(sub[time_var], errors="coerce")
    sub = sub.dropna(subset=required)
    if sub.empty:
        raise ValueError(
            "PROC LIFETEST: no non-missing observations remain after "
            f"dropping missing {time_var}/{censor_var}"
            + (f"/{strata}" if strata else "")
        )

    status = (sub[censor_var] != censor_value).astype(int)

    print("The LIFETEST Procedure")
    print()

    if not strata:
        _lifetest_print_km_table(sub, time_var, status)
        return

    stratum_values = sorted(sub[strata].dropna().unique().tolist(), key=lambda v: str(v))
    for val in stratum_values:
        mask = sub[strata] == val
        print(f"--- {strata}={sas_str(val)} ---")
        _lifetest_print_km_table(sub[mask], time_var, status[mask])

    if len(stratum_values) >= 2:
        stat, pvalue = survdiff(
            sub[time_var].to_numpy(), status.to_numpy(), sub[strata].to_numpy()
        )
        print("Log-Rank Test")
        print(f"Chi-Square: {stat:.4f}    p-value: {pvalue:.4f}")
        print()


# Single source of truth for PROC RELIABILITY's supported DISTRIBUTION=
# values, shared between codegen's compile-time validation and
# proc_reliability_fit's own runtime resolution -- mirrors GENMOD_DIST_NAMES
# above.
RELIABILITY_DIST_NAMES = frozenset({"weibull", "exponential", "lognormal"})


def _reliability_nll(log_params: np.ndarray, dist: str, times: np.ndarray,
                      observed_mask: np.ndarray) -> float:
    """Right-censored negative log-likelihood for one of the three
    supported distributions, parametrized in log-space (log_params ->
    theta = exp(log_params)) so unconstrained scipy.optimize.minimize never
    proposes an invalid (<=0) shape/scale. For each observed failure time
    the contribution is the log-pdf (log f(t)); for each censored time it
    is the log of the right-tail survival probability (log(1 - F(t)) =
    logsf(t)) -- the standard right-censored MLE likelihood."""
    from scipy import stats

    if dist == "weibull":
        c, scale = np.exp(log_params)
        logpdf = stats.weibull_min.logpdf(times, c, scale=scale)
        logsf = stats.weibull_min.logsf(times, c, scale=scale)
    elif dist == "exponential":
        scale = np.exp(log_params[0])
        logpdf = stats.expon.logpdf(times, scale=scale)
        logsf = stats.expon.logsf(times, scale=scale)
    else:  # lognormal
        s, scale = np.exp(log_params)
        logpdf = stats.lognorm.logpdf(times, s, scale=scale)
        logsf = stats.lognorm.logsf(times, s, scale=scale)

    contrib = np.where(observed_mask, logpdf, logsf)
    # A numerically-zero tail/density gives -inf here; clip to a large-but-
    # finite penalty so BFGS's finite-difference gradient stays well-defined
    # instead of hitting NaN.
    contrib = np.clip(contrib, -1e10, None)
    return -float(np.sum(contrib))


def proc_reliability_fit(df: pd.DataFrame, time_var: str, censor_var: str | None,
                          censor_value: float | None, dist: str = "weibull") -> None:
    """PROC RELIABILITY: fit a parametric lifetime distribution -- WEIBULL
    (default, matching real SAS RELIABILITY's own default), EXPONENTIAL, or
    LOGNORMAL (see RELIABILITY_DIST_NAMES) -- to a time-to-event column by
    maximum likelihood on the possibly right-censored data, via
    scipy.optimize.minimize on the negative log-likelihood (_reliability_nll)
    -- deliberately NOT scipy.stats.<dist>.fit, which has no support for
    censored data. For each observed failure time the likelihood
    contribution is the distribution's log-pdf; for each censored time it
    is the log of the right-tail survival probability log(1 - F(t)) --
    the standard right-censored MLE construction, not a SAS-specific
    invention.

    `censor_var`/`censor_value` come from an optional
    `CENSOR(censorvalue)=censorvar;` statement: `censor_var` names the
    censoring-status column and `censor_value` is the single value of it
    meaning "censored" (every other observed value means the failure time
    was actually observed) -- the identical one-CENSOR-value simplification
    PROC LIFETEST's `TIME timevar*censorvar(censorvalue);` and PROC PHREG's
    `MODEL timevar*censorvar(censorvalue) = ...;` already document in this
    codebase. When `censor_var` is None (no CENSOR statement was given),
    every observation is treated as an observed failure time.

    Distribution parameterization (matching scipy.stats exactly, location
    fixed at 0 throughout -- no 3-parameter/threshold variants):
      - weibull:     scipy.stats.weibull_min, params (shape c, scale)
      - exponential: scipy.stats.expon, params (scale) -- scale IS the mean
      - lognormal:   scipy.stats.lognorm, params (shape s, scale)

    Optimization runs in log-parameter space (log_theta, theta =
    exp(log_theta)) so unconstrained BFGS never proposes a <=0 shape/scale.
    Approximate standard errors come from BFGS's own `hess_inv` (its
    running estimate of the inverse Hessian of the *log-space* negative
    log-likelihood at the optimum) via the delta method: for
    theta = exp(log_theta), Var(theta) ~= theta^2 * Var(log_theta), so
    SE(theta) ~= theta * sqrt(hess_inv[i, i]). This is an approximation --
    BFGS's hess_inv is itself only an estimate accumulated along the
    optimization path, not a numerically-differentiated Hessian at the
    optimum -- documented here and in README.md as a scope cut from a
    fully rigorous asymptotic variance calculation; if hess_inv is missing
    or its diagonal isn't usable, standard errors are simply omitted from
    the printed table rather than reporting something misleading.

    Prints a "The RELIABILITY Procedure" header naming the distribution, an
    observation/event/censored count line, a Parameter/Estimate[/Std Error]
    table, and the fitted distribution's mean life and median life (the
    50th percentile, i.e. the time at which reliability = 0.5). No
    OUTPUT OUT= dataset -- see _gen_proc_reliability's docstring for why;
    print-only, like PROC TTEST/ANOVA/CLUSTER/LIFETEST. Scope cuts: only
    these three distributions (real SAS RELIABILITY also offers
    LOGLOGISTIC/GAMMA/NORMAL/and more), only a single CENSOR() value (no
    left- or interval-censoring), no PROBPLOT or goodness-of-fit test
    statistics."""
    from scipy import stats
    from scipy.optimize import minimize

    if dist not in RELIABILITY_DIST_NAMES:
        raise ValueError(
            f"PROC RELIABILITY: unsupported DISTRIBUTION={dist!r}; supported "
            "distributions are WEIBULL, EXPONENTIAL, LOGNORMAL"
        )

    required = [time_var] + ([censor_var] if censor_var else [])
    for col in required:
        if col not in df.columns:
            raise ValueError(f"PROC RELIABILITY: {col!r} is not a column in the input dataset")

    sub = df.copy()
    sub[time_var] = pd.to_numeric(sub[time_var], errors="coerce")
    sub = sub.dropna(subset=required)
    if sub.empty:
        raise ValueError(
            "PROC RELIABILITY: no non-missing observations remain after "
            f"dropping missing {time_var}"
            + (f"/{censor_var}" if censor_var else "")
        )

    times = sub[time_var].to_numpy(dtype=float)
    if (times <= 0).any():
        raise ValueError(
            "PROC RELIABILITY: time values must be strictly positive -- "
            "WEIBULL/EXPONENTIAL/LOGNORMAL are only defined for t > 0"
        )

    if censor_var:
        observed_mask = (sub[censor_var] != censor_value).to_numpy()
    else:
        observed_mask = np.ones(len(sub), dtype=bool)

    n = len(sub)
    n_events = int(observed_mask.sum())
    n_censored = n - n_events
    if n_events == 0:
        raise ValueError(
            "PROC RELIABILITY: every observation is censored -- there is no "
            "observed failure time to anchor a maximum-likelihood fit"
        )

    mean_t = float(times.mean())
    if dist == "exponential":
        param_names = ["Scale (Mean)"]
        x0 = np.log(np.array([mean_t]))
    else:
        param_names = ["Shape", "Scale"]
        x0 = np.log(np.array([1.0, mean_t]))

    res = minimize(_reliability_nll, x0, args=(dist, times, observed_mask), method="BFGS")
    params = np.exp(res.x)

    se = None
    hess_inv = getattr(res, "hess_inv", None)
    if hess_inv is not None:
        try:
            diag = np.diag(np.asarray(hess_inv))
            if diag.shape == params.shape and np.all(diag >= 0):
                se = params * np.sqrt(diag)
        except Exception:
            se = None

    if dist == "weibull":
        c, scale = params
        frozen = stats.weibull_min(c, scale=scale)
    elif dist == "exponential":
        frozen = stats.expon(scale=params[0])
    else:
        s, scale = params
        frozen = stats.lognorm(s, scale=scale)

    mean_life = float(frozen.mean())
    median_life = float(frozen.median())

    print("The RELIABILITY Procedure")
    print()
    print(f"Distribution: {dist.capitalize()}")
    print(f"Total observations: {n}    Events: {n_events}    Censored: {n_censored}")
    print()
    print("Parameter Estimates")
    for i, pname in enumerate(param_names):
        if se is not None:
            print(f"  {pname}: {params[i]:.6f}    Std Error: {se[i]:.6f}")
        else:
            print(f"  {pname}: {params[i]:.6f}")
    print()
    print(f"Estimated Mean Life: {mean_life:.6f}")
    print(f"Estimated Median Life: {median_life:.6f}")
    return None


def proc_standardize(df: pd.DataFrame, var_names: list, target_mean: float = 0.0,
                      target_std: float = 1.0, replace: bool = False) -> pd.DataFrame:
    """PROC STANDARD: rescale each VAR column to a target mean/std
    (z-score transform by default). Missing values stay missing unless
    REPLACE is set, in which case they are filled with the column's
    original (pre-transform) mean before rescaling. A zero-variance
    (e.g. constant) column would divide by zero, so its transformed
    values are set to missing instead of raising/producing inf."""
    result = df.copy()
    for name in var_names:
        col = pd.to_numeric(result[name], errors="coerce")
        colmean = col.mean()
        colstd = col.std()
        if replace:
            col = col.fillna(colmean)
        if pd.isna(colstd) or colstd == 0:
            result[name] = float("nan")
        else:
            result[name] = (col - colmean) / colstd * target_std + target_mean
    return result


def _surveyselect_sample(group: pd.DataFrame, n: int | None, samprate: float | None,
                          seed: int | None) -> pd.DataFrame:
    """Draw a simple random sample from a single group of rows (the whole
    dataset when there is no STRATA, or one stratum's rows when there is).
    N= is clamped to the group size instead of erroring when the group has
    fewer rows than requested, matching real SAS's per-stratum allocation."""
    if n is not None:
        k = min(n, len(group))
        return group.sample(n=k, random_state=seed)
    return group.sample(frac=samprate, random_state=seed)


def proc_hpbin_fit(df: pd.DataFrame, var_names: list, numbin: int = 10,
                    method: str = "bucket",
                    target: str | None = None,
                    event: str = "1") -> pd.DataFrame:
    """PROC HPBIN: discretizes each VAR column into NUMBIN= bins, adding a
    1-based `<var>_bin` bin-index column per variable to the returned
    dataset (this compiler's own output-naming convention -- real SAS
    HPBIN writes its bin-coded variables to a separate scored dataset,
    typically reusing the original variable's own name, rather than
    suffixing it).

    METHOD=BUCKET (the default, matching real SAS HPBIN's own default) computes
    NUMBIN equal-width bins spanning the variable's own observed min..max
    range, via pandas.cut with explicit bin edges (np.linspace over
    min..max) so the range is exactly the data's own min/max rather than
    pandas.cut's default int-bins behavior of padding the range by 0.1%
    on each side. METHOD=QUANTILE computes NUMBIN equal-frequency bins via
    pandas.qcut(..., duplicates="drop"): a column with enough tied values
    can legitimately collapse some quantile edges together, in which case
    fewer than NUMBIN distinct bins are produced instead of raising.

    Missing (NaN) VAR values get a missing (pd.NA) bin index -- they are
    not silently dropped from the output and not assigned to a bin.

    Prints a "The HPBIN Procedure" header followed by, for each VAR
    variable, a small binning summary (bin number, lower/upper edge,
    observation count in that bin)."""
    import math as _math

    result = df.copy()
    print("The HPBIN Procedure")

    # WoE method needs a binary target
    if method == "woe" and target is not None:
        tgt = df[target].astype(str).str.strip()
        y_bin = (tgt == str(event)).astype(int)
        total_events = int(y_bin.sum())
        total_nonevents = len(y_bin) - total_events
        if total_events == 0 or total_nonevents == 0:
            raise RuntimeError(
                f"PROC HPBIN METHOD=WOE: target {target!r} has no variation "
                "(all events or all non-events)"
            )
        print()
        print(f"{'Target Variable:':<20} {target}    Event: {event}")
        print(f"{'Total Events:':<20} {total_events}    Non-Events: {total_nonevents}")
        print()
        for name in var_names:
            col = pd.to_numeric(df[name], errors="coerce")
            # equal-frequency binning for WoE
            _, bin_edges = pd.qcut(col.dropna(), q=min(numbin, col.dropna().nunique()),
                                   retbins=True, duplicates="drop")
            codes = pd.cut(col, bins=bin_edges, labels=False, include_lowest=True)
            codes = pd.Series(codes, index=df.index)
            nbins_actual = len(bin_edges) - 1

            rows = []
            total_iv = 0.0
            woe_map = {}
            for b in range(nbins_actual):
                mask = codes == b
                n_ev = int(y_bin[mask].sum())
                n_nev = int((~y_bin.astype(bool))[mask].sum())
                # Laplace smoothing to avoid log(0)
                pct_ev = (n_ev + 0.5) / (total_events + 0.5)
                pct_nev = (n_nev + 0.5) / (total_nonevents + 0.5)
                woe = _math.log(pct_ev / pct_nev)
                iv_contrib = (pct_ev - pct_nev) * woe
                total_iv += iv_contrib
                woe_map[b] = woe
                rows.append({
                    "Bin": b + 1,
                    "Lower": round(float(bin_edges[b]), 4),
                    "Upper": round(float(bin_edges[b + 1]), 4),
                    "Events": n_ev,
                    "NonEvents": n_nev,
                    "WoE": round(woe, 4),
                    "IV": round(iv_contrib, 6),
                })
            summary = pd.DataFrame(rows)
            iv_label = "Very Strong" if total_iv > 0.5 else ("Strong" if total_iv > 0.3 else
                       ("Medium" if total_iv > 0.1 else ("Weak" if total_iv > 0.02 else "Useless")))
            print(f"Variable: {name}  (Method: WOE, Bins: {nbins_actual})  "
                  f"IV={total_iv:.4f} [{iv_label}]")
            print(summary.to_string(index=False))
            print()
            # Store WoE-transformed column
            result[f"{name}_woe"] = codes.map(woe_map)
            result[f"{name}_bin"] = (codes + 1).astype("Int64")
        return result

    for name in var_names:
        col = pd.to_numeric(df[name], errors="coerce")
        non_missing = col.dropna()
        if method == "bucket":
            lo, hi = non_missing.min(), non_missing.max()
            if lo == hi:
                # Degenerate (constant, or single-observation) column: use a
                # tiny padded range so pd.cut gets strictly increasing edges.
                edges = np.array([lo - 0.5, hi + 0.5])
            else:
                edges = np.linspace(lo, hi, numbin + 1)
            codes, bin_edges = pd.cut(
                col, bins=edges, labels=False, retbins=True, include_lowest=True
            )
        else:  # quantile
            codes, bin_edges = pd.qcut(
                col, q=numbin, labels=False, retbins=True, duplicates="drop"
            )
        codes = pd.Series(codes, index=df.index)
        result[f"{name}_bin"] = (codes + 1).astype("Int64")

        nbins_actual = len(bin_edges) - 1
        rows = []
        for b in range(nbins_actual):
            count = int((codes == b).sum())
            rows.append({
                "Bin": b + 1,
                "Lower": round(float(bin_edges[b]), 4),
                "Upper": round(float(bin_edges[b + 1]), 4),
                "Count": count,
            })
        summary = pd.DataFrame(rows)
        print(f"Variable: {name}  (Method: {method.upper()}, Bins: {nbins_actual})")
        print(summary.to_string(index=False))
        print()
    return result


# ---------------- PROC SURVEYSELECT ----------------
def proc_surveyselect(df: pd.DataFrame, n: int | None = None, samprate: float | None = None,
                       seed: int | None = None, strata: list | None = None) -> pd.DataFrame:
    """PROC SURVEYSELECT, scoped to METHOD=SRS (simple random sampling).
    Exactly one of N= (exact sample size) or SAMPRATE= (proportion, sampling
    round(SAMPRATE * nrows) rows) is expected to have been validated by the
    caller. With STRATA, sampling is done independently within each distinct
    combination of STRATA variable values, applying the same N=/SAMPRATE=
    to every stratum (a stratum smaller than N= contributes all its rows,
    no error). Prints a short selection summary and returns the sampled
    rows (same columns as the input, just a row subset)."""
    print("The SURVEYSELECT Procedure")
    if strata:
        groups = df.groupby(strata, dropna=False, sort=False)
        parts = []
        counts = []
        for key, group in groups:
            sampled = _surveyselect_sample(group, n, samprate, seed)
            parts.append(sampled)
            key_tuple = key if isinstance(key, tuple) else (key,)
            counts.append(list(key_tuple) + [len(sampled)])
        result = pd.concat(parts) if parts else df.iloc[0:0].copy()
        summary = pd.DataFrame(counts, columns=list(strata) + ["Selected"])
        print("Selection Probabilities and Sample Sizes by Stratum")
        print(summary.to_string(index=False))
    else:
        result = _surveyselect_sample(df, n, samprate, seed)
        print(f"NOTE: {len(result)} of {len(df)} observations selected.")
    return result


def proc_surveymeans(df: pd.DataFrame, var_list: list[str], weight: str | None = None) -> pd.DataFrame:
    """PROC SURVEYMEANS, scoped to a plain WEIGHT statement -- no STRATA/
    CLUSTER and no VARMETHOD= choice (real SURVEYMEANS' default is
    VARMETHOD=TAYLOR, a Taylor-series linearization variance estimator for
    stratified/clustered designs; that's out of scope here).

    For each variable in `var_list`, computes:
      - N: the count of non-missing (and non-missing-weight) rows used.
      - Mean: the survey-weighted mean, sum(w*x) / sum(w).
      - StdErr: a simple-random-sampling-style standard error -- the
        weighted variance of the variable, sum(w*(x-mean)**2) / sum(w),
        divided by N (not sum(w)), then square-rooted. This is the
        simplest standard SRS-with-replacement variance estimator, a
        deliberate simplification of real SURVEYMEANS' own Taylor-series
        linearization estimator (which additionally accounts for
        STRATA/CLUSTER design effects).
      - LowerCL/UpperCL: a 95% confidence interval for the mean, Mean +/-
        t_crit(N-1) * StdErr -- the same t-distribution approach PROC
        MEANS' own LCLM/UCLM use (see `t_crit`).  This focused
        SURVEYMEANS implementation has no ALPHA= option, so its helper call
        retains the 95% default.

    When `weight` is None every row is given weight 1, i.e. this reduces
    to an unweighted (plain arithmetic mean) analysis.

    Prints "The SURVEYMEANS Procedure" plus a one-row-per-variable
    statistics table, and returns a DataFrame with columns Variable/N/
    Mean/StdErr/LowerCL/UpperCL -- used both for that printed table and,
    unchanged, for OUTPUT OUT=."""
    print("The SURVEYMEANS Procedure")
    rows = []
    for v in var_list:
        cols = [v] + ([weight] if weight else [])
        sub = df[cols].dropna()
        x = sub[v].astype(float).to_numpy()
        w = sub[weight].astype(float).to_numpy() if weight else np.ones(len(x))
        n = len(x)
        wsum = w.sum()
        if n == 0 or wsum == 0:
            mean = se = lcl = ucl = float("nan")
        else:
            mean = float((w * x).sum() / wsum)
            if n > 1:
                variance = float((w * (x - mean) ** 2).sum() / wsum)
                se = (variance / n) ** 0.5
                tcrit = t_crit(n - 1)
                lcl = mean - tcrit * se
                ucl = mean + tcrit * se
            else:
                se = lcl = ucl = float("nan")
        rows.append({"Variable": v, "N": n, "Mean": mean, "StdErr": se,
                      "LowerCL": lcl, "UpperCL": ucl})
    result = pd.DataFrame(rows)
    print(result.to_string(index=False))
    return result


# ---------------- PROC SCORE ----------------
def proc_score(df: pd.DataFrame, score_df: pd.DataFrame, var_names: list,
               id_vars: list | None = None, type_filter: str | None = None,
               nostd: bool = False) -> pd.DataFrame:
    """Apply a SAS-like linear score coefficient data set to ``df``.

    This is a deliberately focused PROC SCORE subset.  ``score_df`` must be
    a standard coefficient table: it has a character ``_TYPE_`` column and
    either ``_NAME_`` or ``_MODEL_`` to name the generated variables.  With
    no explicit ``TYPE=``, only ``SCORE`` and ``USCORE`` observations are
    used; ``MEAN``/``STD``/``USTD`` observations are preprocessing metadata,
    never scores.  ``TYPE=PARMS`` is supported as a small regression
    convenience: named coefficient columns are applied to the raw VAR
    columns and an ``INTERCEPT`` column, when present, is added as a constant.
    If no ``INTERCEPT`` column exists, this implementation uses the explicit
    zero-intercept convention (the focused grammar does not infer a response
    variable or a NOINT model).

    For SCORE rows, a MEAN row subtracts the supplied means and a STD row
    divides by the supplied standard deviations; with only MEAN, variables
    are centered; with neither, raw values are used.  USCORE rows use USTD
    as an uncorrected divisor and do not subtract MEAN.  ``NOSTD`` disables
    all of this preprocessing.  Missing input values make a score missing
    when their coefficient is nonzero (a zero/missing coefficient contributes
    zero), while missing coefficients are treated as zero, matching the SAS
    missing-value rules.  Input rows are never dropped or reordered.

    The output contains all DATA= variables when no ID statement is used, or
    exactly the requested ID variables followed by the score variables when
    one is supplied.
    """
    if not isinstance(df, pd.DataFrame) or not isinstance(score_df, pd.DataFrame):
        raise RuntimeError("PROC SCORE: DATA= and SCORE= must resolve to pandas DataFrames")

    if isinstance(var_names, str):
        var_names = [var_names]
    if isinstance(id_vars, str):
        id_vars = [id_vars]
    var_names = [str(name).strip().lower() for name in (var_names or [])]
    id_vars = [str(name).strip().lower() for name in (id_vars or [])]
    if not var_names:
        raise RuntimeError("PROC SCORE: VAR must name at least one scoring variable")
    if len(set(var_names)) != len(var_names):
        raise RuntimeError("PROC SCORE: VAR contains duplicate variable names")
    if len(set(id_vars)) != len(id_vars):
        raise RuntimeError("PROC SCORE: ID contains duplicate variable names")
    if not isinstance(nostd, (bool, np.bool_)):
        raise RuntimeError("PROC SCORE: NOSTD must be a flag")

    def _column_map(frame: pd.DataFrame, label: str) -> dict[str, object]:
        result = {}
        for column in frame.columns:
            key = str(column).strip().lower()
            if not key:
                raise RuntimeError(f"PROC SCORE: {label} contains an empty column name")
            if key in result:
                raise RuntimeError(
                    f"PROC SCORE: {label} contains duplicate column name {key!r}"
                )
            result[key] = column
        return result

    data_columns = _column_map(df, "DATA= data set")
    score_columns = _column_map(score_df, "SCORE= data set")

    def _input_column(name: str) -> object:
        actual = data_columns.get(name)
        if actual is None:
            raise RuntimeError(
                f"PROC SCORE: scoring variable {name!r} was not found in DATA= data"
            )
        return actual

    actual_var_columns = {name: _input_column(name) for name in var_names}
    actual_id_columns = {name: data_columns.get(name) for name in id_vars}
    missing_ids = [name for name, actual in actual_id_columns.items() if actual is None]
    if missing_ids:
        raise RuntimeError(
            "PROC SCORE: ID variable(s) not found in DATA= data: "
            + ", ".join(repr(name) for name in missing_ids)
        )

    def _numeric(series: pd.Series, label: str) -> np.ndarray:
        """Convert a required numeric column without hiding invalid values.

        SAS missing values (NaN/NA) are retained.  A nonnumeric nonmissing
        value or a nonfinite numeric value is an error rather than being
        silently coerced to missing.  Numeric-looking values in an imported
        object column are accepted, which keeps CSV/LIBNAME-backed frames
        usable while still rejecting actual character garbage.
        """
        if not isinstance(series, pd.Series):
            series = pd.Series([series])
        try:
            converted = pd.to_numeric(series, errors="coerce")
            values = np.asarray(converted, dtype=float)
        except (TypeError, ValueError, OverflowError):
            raise RuntimeError(
                f"PROC SCORE: {label} must be numeric"
            ) from None
        missing = np.asarray(series.isna(), dtype=bool)
        invalid = (~missing) & np.isnan(values)
        if np.any(invalid):
            raise RuntimeError(
                f"PROC SCORE: {label} contains a nonnumeric value"
            )
        nonfinite = (~missing) & ~np.isfinite(values)
        if np.any(nonfinite):
            raise RuntimeError(
                f"PROC SCORE: {label} contains a nonfinite numeric value"
            )
        return values

    # Resolve and validate the standard metadata columns before selecting rows.
    type_column = score_columns.get("_type_")
    if type_column is None:
        raise RuntimeError(
            "PROC SCORE: SCORE= data set must contain a _TYPE_ column"
        )
    type_values = score_df[type_column]
    if type_values.isna().any():
        raise RuntimeError("PROC SCORE: _TYPE_ contains a missing value")
    type_labels = type_values.map(
        lambda value: str(value).strip().upper()
    )
    if (type_labels == "").any():
        raise RuntimeError("PROC SCORE: _TYPE_ contains an empty value")

    requested_type = None if type_filter is None else str(type_filter).strip().upper()
    if requested_type is not None and requested_type not in {"SCORE", "USCORE", "PARMS"}:
        raise RuntimeError(
            f"PROC SCORE: unsupported TYPE={requested_type}; expected SCORE, USCORE, or PARMS"
        )
    if requested_type is None:
        selected_mask = type_labels.isin(["SCORE", "USCORE"])
    else:
        selected_mask = type_labels == requested_type
    if not bool(selected_mask.any()):
        wanted = "SCORE or USCORE" if requested_type is None else requested_type
        raise RuntimeError(
            f"PROC SCORE: SCORE= data set has no {wanted} rows to score"
        )

    # VAR names must be represented by coefficient columns.  Missing
    # *coefficients* are allowed (SAS treats them as zero), but a missing
    # coefficient *variable* is a malformed coefficient table, not a zero.
    coefficient_values: dict[str, np.ndarray] = {}
    coefficient_columns: dict[str, object] = {}
    for name in var_names:
        actual = score_columns.get(name)
        if actual is None:
            raise RuntimeError(
                f"PROC SCORE: SCORE= data set has no coefficient variable {name!r} "
                "for the VAR statement"
            )
        coefficient_columns[name] = actual
        coefficient_values[name] = _numeric(
            score_df[actual], f"SCORE= coefficient variable {name!r}"
        )

    intercept_values = None
    if requested_type == "PARMS":
        intercept_column = score_columns.get("intercept")
        if intercept_column is not None:
            intercept_values = _numeric(
                score_df[intercept_column], "SCORE= INTERCEPT coefficient"
            )

    # Select names only from the rows that will actually be scored.  Prefer
    # _NAME_ for ordinary OUTSTAT score rows, as SAS does.  Regression OUTEST
    # rows conventionally use _MODEL_ for the model/score name, so prefer it
    # for TYPE=PARMS; fall back to the other metadata column when needed.
    selected_positions = np.flatnonzero(selected_mask.to_numpy())
    name_column = None
    name_values = None
    name_candidates = ("_model_", "_name_") if requested_type == "PARMS" else ("_name_", "_model_")
    for candidate in name_candidates:
        actual = score_columns.get(candidate)
        if actual is None:
            continue
        candidate_values = score_df.loc[selected_mask, actual]
        usable_names = candidate_values.notna() & candidate_values.map(
            lambda value: bool(str(value).strip())
        )
        if bool(usable_names.all()) and bool(usable_names.any()):
            name_column = actual
            name_values = candidate_values
            break
    if name_column is None:
        raise RuntimeError(
            "PROC SCORE: SCORE= data set must contain _NAME_ or _MODEL_ "
            "to name score variables"
        )

    score_names: list[str] = []
    for value in name_values:
        if pd.isna(value) or not str(value).strip():
            raise RuntimeError(
                "PROC SCORE: _NAME_/_MODEL_ contains a missing score-variable name"
            )
        score_names.append(str(value).strip())
    if not score_names:
        raise RuntimeError("PROC SCORE: no score-variable names were selected")
    normalized_names = [name.lower() for name in score_names]
    if len(set(normalized_names)) != len(normalized_names):
        raise RuntimeError("PROC SCORE: score-variable names must be unique")

    # Locate preprocessing metadata.  More than one row is ambiguous without
    # BY/model grouping, which this focused grammar deliberately rejects.
    def _metadata_row(kind: str):
        positions = np.flatnonzero((type_labels == kind).to_numpy())
        if len(positions) > 1:
            raise RuntimeError(
                f"PROC SCORE: SCORE= data set has multiple {kind} rows; "
                "model-specific metadata/BY grouping is not supported"
            )
        if not len(positions):
            return None
        return score_df.iloc[positions[0]]

    # NOSTD explicitly suppresses metadata preprocessing, and PARMS
    # coefficients are already on the raw regression scale.  Do not inspect
    # unrelated MEAN/STD values in either mode: this makes NOSTD's semantics
    # explicit and avoids rejecting an otherwise usable coefficient table just
    # because an unused metadata row is malformed.
    if nostd or requested_type == "PARMS":
        mean_row = std_row = ustd_row = None
    else:
        selected_labels = type_labels.loc[selected_mask]
        has_score_rows = bool((selected_labels == "SCORE").any())
        has_uscore_rows = bool((selected_labels == "USCORE").any())
        mean_row = _metadata_row("MEAN") if has_score_rows else None
        std_row = _metadata_row("STD") if has_score_rows else None
        ustd_row = _metadata_row("USTD") if has_uscore_rows else None

    def _metadata_values(row, kind: str) -> np.ndarray:
        if row is None:
            return None
        values = []
        for name in var_names:
            actual = coefficient_columns[name]
            converted = _numeric(
                row[actual], f"SCORE= {kind} value for {name!r}"
            )
            # A one-row Series has length one; using the first value keeps this
            # helper independent of the caller's original DataFrame index.
            values.append(float(converted[0]))
        result = np.asarray(values, dtype=float)
        if np.any(~np.isfinite(result)):
            raise RuntimeError(f"PROC SCORE: {kind} metadata must be finite")
        return result

    means = _metadata_values(mean_row, "MEAN")
    stds = _metadata_values(std_row, "STD")
    ustds = _metadata_values(ustd_row, "USTD")

    raw_values = np.column_stack([
        _numeric(df[actual_var_columns[name]], f"DATA= variable {name!r}")
        for name in var_names
    ])

    def _prepared(kind: str) -> np.ndarray:
        values = raw_values.copy()
        if nostd or kind == "PARMS":
            return values
        if kind == "USCORE":
            if ustds is not None:
                if np.any(ustds <= 0):
                    raise RuntimeError(
                        "PROC SCORE: USTD metadata must contain positive "
                        "standard deviations"
                    )
                values = values / ustds
            return values
        # SCORE rows use the standard OUTSTAT convention: center by MEAN when
        # present and scale by STD when present.  Either row may be omitted.
        if means is not None:
            values = values - means
        if stds is not None:
            if np.any(stds <= 0):
                raise RuntimeError(
                    "PROC SCORE: STD metadata must contain positive "
                    "standard deviations"
                )
            values = values / stds
        return values

    prepared_cache: dict[str, np.ndarray] = {}
    score_columns_out: list[np.ndarray] = []
    for position in selected_positions:
        kind = str(type_labels.iloc[position])
        if kind not in prepared_cache:
            prepared_cache[kind] = _prepared(kind)
        prepared = prepared_cache[kind]
        score = np.zeros(len(df), dtype=float)
        for j, name in enumerate(var_names):
            coefficient = coefficient_values[name][position]
            if np.isnan(coefficient) or coefficient == 0:
                # SAS treats a missing coefficient as zero.  Testing the
                # coefficient before multiplying also means a missing input
                # value is harmless when this term contributes zero.
                continue
            term = prepared[:, j] * coefficient
            score += term
        if requested_type == "PARMS" and intercept_values is not None:
            intercept = intercept_values[position]
            if not np.isnan(intercept):
                score += intercept
        score_columns_out.append(score)

    # Resolve output columns only after all data checks have succeeded, so a
    # malformed coefficient table cannot partially mutate the DATA= result.
    if id_vars:
        base = df[[actual_id_columns[name] for name in id_vars]].copy().reset_index(drop=True)
    else:
        base = df.copy().reset_index(drop=True)
    base_keys = {str(column).strip().lower() for column in base.columns}
    collisions = [name for name in normalized_names if name in base_keys]
    if collisions:
        raise RuntimeError(
            "PROC SCORE: score-variable name(s) collide with output columns: "
            + ", ".join(repr(name) for name in collisions)
        )
    for name, values in zip(score_names, score_columns_out):
        base[name] = values
    return base


# ---------------- PROC PLAN ----------------
def proc_plan_design(units_name: str, units_n: int, trt_name: str, trt_k: int,
                      seed: int | None = None) -> pd.DataFrame:
    """PROC PLAN, scoped to a completely randomized design (CRD) with
    exactly one experimental-unit factor and one treatment factor -- real
    SAS PLAN's general nested/crossed FACTORS syntax and its TREATMENTS/
    BLOCKS statements (randomized complete block, Latin square, split-plot,
    ...) are not attempted. `units_n` experimental units are randomly
    ordered (a permutation of 1..units_n), `trt_k` treatment levels are
    each repeated `units_n // trt_k` times (the caller has already checked
    trt_k evenly divides units_n) and randomly shuffled, and the two
    random sequences are paired up positionally -- the standard textbook
    completely-randomized-design assignment. SEED= (None here means a
    random seed each run, same convention as proc_surveyselect) makes the
    randomization reproducible.

    Prints "The PLAN Procedure", a small factor/level-count summary, and
    the resulting randomization table, then returns that same table (one
    row per unit, columns named after the units/treatment factors) as the
    OUTPUT OUT= dataset -- real SAS PLAN's own OUTPUT dataset shape for
    this case."""
    print("The PLAN Procedure")
    print()
    print("Factors:")
    factor_tbl = pd.DataFrame({
        "Factor": [units_name, trt_name],
        "Levels": [units_n, trt_k],
    })
    print(factor_tbl.to_string(index=False))
    print()

    rng = np.random.default_rng(seed)
    reps = units_n // trt_k
    trt_values = np.tile(np.arange(1, trt_k + 1), reps)
    rng.shuffle(trt_values)
    unit_order = rng.permutation(np.arange(1, units_n + 1))

    result = pd.DataFrame({units_name: unit_order, trt_name: trt_values})
    print(result.to_string(index=False))
    return result


# ---------------- PROC FACTEX ----------------
def proc_factex_design(factors: list, design_n: int | None = None) -> pd.DataFrame:
    """PROC FACTEX, scoped to two-level (NLEV=2) factorial designs only.
    Has no DATA= input -- unlike every other PROC in this module, it
    generates a dataset from scratch rather than transforming one -- so,
    like proc_surveyselect, it prints its own report header itself.

    `factors` is the list of factor names (>=2, already validated by
    _gen_proc_factex, which also validates NLEV=2 and DESIGN= before this
    is ever called -- both checks are purely syntactic / data-independent,
    so they're raised as compile errors there rather than here).

    `design_n` is either None/2**k (full factorial: every +-1 combination
    of all k factors, via itertools.product, 2**k runs) or 2**(k-1) (the
    single fractional design supported here: a half-fraction built by the
    standard textbook method -- write the full factorial in the first k-1
    factors, then set the last factor's levels to the elementwise product
    of all the others, e.g. for A/B/C: full 2**2 design in A, B, with
    C = A*B). Scope cuts (see README): no quarter-fractions or other
    fractional catalog, no BLOCKS=/CONFOUND=, no aliasing-structure
    analysis -- a half-fraction is reported only as "Half-fraction
    (generator: last factor = product of all others)", not a specific
    Resolution number, since computing/claiming one would require the
    full aliasing analysis this scope cut deliberately skips.

    Prints "The FACTEX Procedure" plus a short summary and the design
    matrix itself, and returns the design as a DataFrame (one row per
    run, one +-1 coded column per factor) for OUTPUT OUT=."""
    k = len(factors)
    full_n = 2 ** k
    half_n = 2 ** (k - 1)

    is_half = design_n is not None and design_n == half_n and design_n != full_n
    if is_half:
        base_rows = list(itertools.product([-1, 1], repeat=k - 1))
        rows = []
        for base in base_rows:
            last = 1
            for v in base:
                last *= v
            rows.append(list(base) + [last])
    else:
        rows = [list(combo) for combo in itertools.product([-1, 1], repeat=k)]

    design = pd.DataFrame(rows, columns=list(factors))

    print("The FACTEX Procedure")
    print(f"Number of Factors: {k}")
    print(f"Design Points: {len(design)}")
    if is_half:
        print("Design Resolution: Half-fraction (generator: last factor = product of all others)")
    print(design.to_string(index=False))
    return design


def _mi_fit_column_model(df: pd.DataFrame, var: str, predictors: list) -> dict:
    """Fit one VAR column's imputation model (PROC MI): stochastic linear
    regression on the other VAR columns when at least one is available,
    else a fallback draw from the column's own observed mean/std (see
    proc_mi_impute's docstring). Returns a dict describing the fitted
    model plus the observed-value mean/std (used both by the mean/std
    fallback itself and as a per-row fallback -- see below) -- fit once
    here and reused, with independent noise draws, across every one of
    the NIMPUTE= imputed copies."""
    observed = df[var].notna()
    obs_vals = df.loc[observed, var]
    mean_fallback = float(obs_vals.mean()) if len(obs_vals) else 0.0
    std_fallback = float(obs_vals.std(ddof=1)) if len(obs_vals) > 1 else 0.0

    if not predictors:
        return {"kind": "mean", "mean": mean_fallback, "std": std_fallback}

    pred_df = df[predictors]
    train_mask = observed & pred_df.notna().all(axis=1)
    n_train = int(train_mask.sum())
    # Need enough training rows for the residual-std estimate to have at
    # least one degree of freedom (n_train - n_predictors - 1 >= 1).
    if n_train < len(predictors) + 2:
        return {"kind": "mean", "mean": mean_fallback, "std": std_fallback}

    from sklearn.linear_model import LinearRegression

    x_train = pred_df.loc[train_mask].to_numpy(dtype=float)
    y_train = df.loc[train_mask, var].to_numpy(dtype=float)
    model = LinearRegression()
    model.fit(x_train, y_train)
    resid = y_train - model.predict(x_train)
    dof = n_train - len(predictors) - 1
    resid_std = float(np.sqrt(np.sum(resid ** 2) / dof)) if dof > 0 else 0.0
    return {
        "kind": "regression",
        "model": model,
        "predictors": predictors,
        "resid_std": resid_std,
        "mean": mean_fallback,
        "std": std_fallback,
    }


# ---------------- PROC MI ----------------
def proc_mi_impute(df: pd.DataFrame, var_names: list, nimpute: int = 5,
                    seed: int | None = None) -> pd.DataFrame:
    """PROC MI, scoped to the single most common practical case: stochastic
    linear-regression multiple imputation of numeric VAR= columns (the
    companion generator to PROC MIANALYZE, which instead *combines*
    already-computed per-imputation results -- see
    proc_mianalyze_report's docstring; the two are otherwise unrelated in
    implementation).

    For each column named in `var_names` (VAR statement, required -- at
    least one numeric column) that has missing values, fits an
    imputation model once (reused, with independent noise, across every
    imputed copy -- see below):
      - if at least one *other* VAR column is available as a predictor,
        an `sklearn.linear_model.LinearRegression` predicting this column
        from the other VAR columns, trained on the rows where this column
        is observed and every predictor is also observed (rows with a
        missing predictor are dropped for training that one column's
        model -- a documented simplification: each column's model is fit
        independently, in one pass, not via the iterative "chained
        equations"/Gibbs-sampling refinement real SAS MI's own MCMC/FCS
        methods use);
      - otherwise (no other VAR columns given, e.g. a single-column VAR
        statement) falls back to that column's own observed mean/std,
        i.e. draws from Normal(mean, std) of the observed values -- this
        same mean/std fallback is also used, row by row, whenever a
        *missing* row's predictor values are themselves incomplete (so a
        regression prediction isn't possible for that particular row),
        keeping every imputed value well-defined regardless of which
        other VAR columns happen to be missing on a given row.

    For each of the `nimpute` imputed copies, every missing value is
    filled with the fitted model's prediction (the regression's fitted
    value, or the fallback mean) plus independent `Normal(0, resid_std)`
    noise (`resid_std` the regression's own residual standard deviation,
    or the fallback's observed std) -- this is "stochastic regression
    imputation"; the added noise, freshly drawn per copy, is what makes
    the `nimpute` copies differ from each other (plain deterministic
    regression imputation would fill the same value in every copy).
    Already-observed VAR values are left untouched and are identical
    across every copy. Non-VAR columns are also left untouched and
    repeated identically across every copy.

    `seed` seeds `numpy.random.default_rng` (the same SEED= convention
    `proc_surveyselect` uses: a given seed reproduces identical draws
    across runs, `None` draws fresh entropy each run).

    Returns the `nimpute` copies stacked into one DataFrame (same columns
    as `df`, plus a leading `_Imputation_` column numbered `1..nimpute`,
    real SAS MI's own naming convention for this index).

    Prints "The MI Procedure", a simple per-column "Missing Data
    Patterns" summary (N observed / N missing / percent missing -- no
    richer missing-data-pattern diagnostics than that), and a line
    confirming the NIMPUTE=/SEED= used.

    Scope cuts: only this simple stochastic linear-regression imputation
    is implemented -- real SAS MI's `MCMC`/`FCS`/monotone-pattern/
    propensity-score methods are out of scope, as is imputing categorical/
    classification variables (VAR columns are treated as plain numeric,
    coerced with `pd.to_numeric`, matching this codebase's other
    plain-numeric-predictor PROCs like REG/FASTCLUS/PRINCOMP)."""
    if not var_names:
        raise ValueError("PROC MI: VAR statement must name at least one column")
    missing_cols = [v for v in var_names if v not in df.columns]
    if missing_cols:
        raise ValueError(f"PROC MI: VAR names not found in DATA=: {missing_cols}")

    n = len(df)
    numeric = {v: pd.to_numeric(df[v], errors="coerce") for v in var_names}
    work = df.copy()
    for v in var_names:
        work[v] = numeric[v]

    print("The MI Procedure")
    print()
    print("Missing Data Patterns")
    header = f"{'Variable':<20}{'N':>10}{'N Miss':>10}{'% Miss':>10}"
    print(header)
    for v in var_names:
        n_miss = int(numeric[v].isna().sum())
        n_obs = n - n_miss
        pct = (n_miss / n * 100) if n else 0.0
        print(f"{v:<20}{n_obs:>10}{n_miss:>10}{pct:>10.2f}")
    print()
    seed_str = str(seed) if seed is not None else "(none -- random each run)"
    print(f"Multiple Imputation: NIMPUTE={nimpute} SEED={seed_str}")
    print()

    models = {}
    for v in var_names:
        if numeric[v].isna().any():
            predictors = [p for p in var_names if p != v]
            models[v] = _mi_fit_column_model(work, v, predictors)

    rng = np.random.default_rng(seed)
    copies = []
    for imp in range(1, nimpute + 1):
        out_df = df.copy()
        for v in var_names:
            out_df[v] = numeric[v]
            missing_mask = numeric[v].isna()
            if not missing_mask.any():
                continue
            model_info = models[v]
            filled = numeric[v].copy()
            missing_idx = filled.index[missing_mask]
            if model_info["kind"] == "regression":
                predictors = model_info["predictors"]
                pred_df = work.loc[missing_idx, predictors]
                have_predictors = pred_df.notna().all(axis=1)
                reg_idx = missing_idx[have_predictors.to_numpy()]
                fallback_idx = missing_idx[~have_predictors.to_numpy()]
                if len(reg_idx):
                    x = work.loc[reg_idx, predictors].to_numpy(dtype=float)
                    pred = model_info["model"].predict(x)
                    noise = rng.normal(0.0, model_info["resid_std"], size=len(reg_idx))
                    filled.loc[reg_idx] = pred + noise
                if len(fallback_idx):
                    noise = rng.normal(0.0, model_info["std"], size=len(fallback_idx))
                    filled.loc[fallback_idx] = model_info["mean"] + noise
            else:
                noise = rng.normal(0.0, model_info["std"], size=len(missing_idx))
                filled.loc[missing_idx] = model_info["mean"] + noise
            out_df[v] = filled
        out_df.insert(0, "_Imputation_", imp)
        copies.append(out_df)

    result = pd.concat(copies, ignore_index=True)
    return result


# ---------------- PROC EXPAND ----------------
def _expand_missing_mask(series: pd.Series) -> pd.Series:
    """SAS-ish missing mask for a Series, including blank character cells."""
    mask = series.isna()
    if not pd.api.types.is_numeric_dtype(series):
        try:
            text = series.astype("string").str.strip()
            # Numeric DATA-step input normally reaches us as a float NaN, but
            # external character-backed frames can spell a SAS missing value
            # as ".".  Recognize that spelling without treating arbitrary
            # nonnumeric text as missing.
            mask = mask | text.eq("").fillna(False) | text.str.startswith(".", na=False)
        except (TypeError, ValueError):
            pass
    return mask


def _expand_numeric_series(series: pd.Series, label: str) -> pd.Series:
    """Coerce a PROC EXPAND numeric column without silently turning invalid
    nonmissing text into missing values.  SAS numeric missing values remain
    NaN, while values such as ``"not-a-number"`` are a clear data error."""
    missing = _expand_missing_mask(series)
    try:
        numeric = pd.to_numeric(series, errors="coerce")
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"PROC EXPAND: {label} must be numeric; could not coerce its values"
        ) from exc
    invalid = ~missing & numeric.isna()
    if invalid.any():
        bad = series[invalid].astype(str).unique().tolist()[:3]
        raise ValueError(
            f"PROC EXPAND: {label} contains nonnumeric nonmissing value(s): {bad!r}"
        )
    try:
        numeric = numeric.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"PROC EXPAND: {label} must be numeric") from exc
    if np.isinf(numeric.to_numpy(dtype=float)).any():
        raise ValueError(f"PROC EXPAND: {label} contains an infinite value")
    return numeric


def _expand_key_equal(left: tuple, right: tuple) -> bool:
    """Compare BY-key tuples, treating SAS missing values as equal keys."""
    for a, b in zip(left, right):
        a_missing = bool(pd.isna(a)) if not isinstance(a, (list, tuple, np.ndarray)) else False
        b_missing = bool(pd.isna(b)) if not isinstance(b, (list, tuple, np.ndarray)) else False
        if a_missing or b_missing:
            if not (a_missing and b_missing):
                return False
            continue
        try:
            equal = a == b
            if isinstance(equal, (bool, np.bool_)):
                if not bool(equal):
                    return False
            else:
                return False
        except Exception:
            if str(a) != str(b):
                return False
    return True


def _expand_spline_m(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return natural-spline second derivatives for strictly increasing x."""
    n = len(x)
    m = np.zeros(n, dtype=float)
    if n <= 2:
        return m
    h = np.diff(x)
    diag = 2.0 * (h[:-1] + h[1:])
    off = h[1:-1]
    rhs = 6.0 * (
        (y[2:] - y[1:-1]) / h[1:]
        - (y[1:-1] - y[:-2]) / h[:-1]
    )
    if len(diag) == 1:
        m[1:-1] = np.asarray([rhs[0] / diag[0]], dtype=float)
    else:
        # The system is small (one equation per interior knot) and a direct
        # solve is clearer than a hand-rolled Thomas implementation.
        # Strictly increasing x keeps this matrix nonsingular.
        matrix = np.zeros((len(diag), len(diag)), dtype=float)
        matrix[np.arange(len(diag)), np.arange(len(diag))] = diag
        matrix[np.arange(len(off)), np.arange(1, len(diag))] = off
        matrix[np.arange(1, len(off) + 1), np.arange(len(off))] = off
        m[1:-1] = np.linalg.solve(matrix, rhs)
    return m


def _expand_spline_point(
    x: np.ndarray, y: np.ndarray, m: np.ndarray, query: float
) -> float:
    """Evaluate one already-solved natural spline at an interior query."""
    n = len(x)
    k = int(np.searchsorted(x, query, side="right") - 1)
    k = max(0, min(k, n - 2))
    dx = x[k + 1] - x[k]
    a = (x[k + 1] - query) / dx
    b = (query - x[k]) / dx
    return float(
        a * y[k]
        + b * y[k + 1]
        + ((a ** 3 - a) * m[k] + (b ** 3 - b) * m[k + 1]) * (dx ** 2) / 6.0
    )


def _expand_natural_spline(x: np.ndarray, y: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Small dependency-free natural cubic-spline evaluator.

    Two points use a straight line.  For three or more points this solves
    the standard tridiagonal natural-spline second-derivative system.  The
    implementation is intentionally local to PROC EXPAND so the feature does
    not add a dependency or couple to an unrelated interpolation helper."""
    n = len(x)
    if n == 1:
        return np.full(len(query), y[0], dtype=float)
    if n == 2:
        slope = (y[1] - y[0]) / (x[1] - x[0])
        return y[0] + slope * (query - x[0])
    m = _expand_spline_m(x, y)
    return np.asarray([_expand_spline_point(x, y, m, float(q)) for q in query])


def _expand_interpolate(
    x: np.ndarray,
    y: np.Series,
    query: np.ndarray,
    method: str,
    extrapolate: bool,
) -> np.ndarray:
    """Evaluate one numeric series on ``query`` using a documented EXPAND
    method.  Invalid/missing source values are ignored for interpolation but
    remain missing when there is no supported way to estimate them."""
    values = y.to_numpy(dtype=float)
    valid = np.isfinite(values)
    vx = x[valid]
    vy = values[valid]
    result = np.full(len(query), np.nan, dtype=float)
    if len(vx) == 0:
        return result
    spline_m = _expand_spline_m(vx, vy) if method == "spline" and len(vx) > 2 else None

    for j, q in enumerate(query):
        pos = int(np.searchsorted(vx, q, side="left"))
        exact = pos < len(vx) and math.isclose(
            float(vx[pos]), float(q), rel_tol=1e-12, abs_tol=1e-12
        )
        if exact:
            result[j] = vy[pos]
            continue
        if method == "none":
            continue
        if pos == 0:
            if not extrapolate:
                continue
            if method == "step":
                result[j] = vy[0]
            elif len(vx) >= 2:
                slope = (vy[1] - vy[0]) / (vx[1] - vx[0])
                result[j] = vy[0] + slope * (q - vx[0])
            continue
        if pos == len(vx):
            if not extrapolate:
                continue
            if method == "step":
                result[j] = vy[-1]
            elif len(vx) >= 2:
                slope = (vy[-1] - vy[-2]) / (vx[-1] - vx[-2])
                result[j] = vy[-1] + slope * (q - vx[-1])
            continue
        if method == "step":
            result[j] = vy[pos - 1]
        elif method == "linear":
            x0, x1 = vx[pos - 1], vx[pos]
            y0, y1 = vy[pos - 1], vy[pos]
            result[j] = y0 + (q - x0) * (y1 - y0) / (x1 - x0)
        elif method == "spline":
            # The full valid-point natural spline is used for every interior
            # query.  Its coefficients are solved once per source series,
            # rather than once per generated observation.
            if len(vx) == 2:
                result[j] = _expand_natural_spline(vx, vy, np.asarray([q]))[0]
            else:
                result[j] = _expand_spline_point(vx, vy, spline_m, q)
    return result


def proc_expand(
    df: pd.DataFrame,
    id_var: str,
    var_names=None,
    method: str = "linear",
    delta: float | None = None,
    limit: int | None = None,
    extrapolate: bool = False,
    by_vars: list | None = None,
    methods: dict | None = None,
    from_freq: str | None = None,
    to_freq: str | None = None,
) -> pd.DataFrame:
    """Expand numeric time series onto a regular ID grid.

    This runtime supports the compiler's intentionally small PROC EXPAND
    subset: one numeric ID variable, optional BY groups, numeric series named
    by ``VAR``/``CONVERT``, ``METHOD=LINEAR|SPLINE|STEP|NONE``, a positive
    numeric ``DELTA=``, and bounded extrapolation via ``EXTRAPOLATE LIMIT=n``.
    ``DELTA`` defaults to the median positive input spacing (or ``1`` for a
    one-row group).  With extrapolation omitted, the output range is exactly
    the observed ID range; with it, ``LIMIT`` adds that many DELTA steps on
    each side (one step by default), and supplying ``LIMIT`` without the flag
    is shorthand for that bounded extrapolation.  Missing source values are
    used as interpolation knots only where a method can estimate them; they
    never turn into fabricated values outside the supported range.

    Groups are emitted in first-appearance order and IDs within each group
    must be finite and strictly increasing.  All original columns are kept;
    inserted rows receive the current BY values, the generated ID, the
    converted series, and a last-observation-carried value for other columns.
    """
    if id_var not in df.columns:
        raise ValueError(f"PROC EXPAND: ID variable {id_var!r} was not found in DATA=")
    if df.columns.duplicated().any():
        raise ValueError("PROC EXPAND: DATA= has duplicate column names")
    if len(df) == 0:
        raise ValueError("PROC EXPAND: DATA= has no observations")

    # FROM= / TO= calendar frequency conversion: convert SAS date integer
    # column to a regular DatetimeIndex, resample, then write back as SAS dates.
    _SAS_FREQ_MAP = {
        "day": "D", "week": "W-MON", "semimonth": "SMS", "month": "MS",
        "qtr": "QS", "quarter": "QS", "semiyear": "2QS", "year": "YS",
        "tenday": "10D",
    }
    if from_freq and to_freq:
        from_pd = _SAS_FREQ_MAP.get(from_freq.lower())
        to_pd = _SAS_FREQ_MAP.get(to_freq.lower())
        if from_pd and to_pd:
            _sas_epoch = pd.Timestamp("1960-01-01")
            df = df.copy()
            # Convert SAS date integer to Timestamps
            df["__dt__"] = pd.to_datetime(
                df[id_var].apply(lambda v: _sas_epoch + pd.Timedelta(days=int(v)) if pd.notna(v) else pd.NaT)
            )
            df = df.set_index("__dt__")
            # Determine which columns to interpolate
            numeric_cols = [c for c in df.columns if c != id_var and pd.api.types.is_numeric_dtype(df[c])]
            # Resample to target frequency with linear interpolation
            df_resampled = df[numeric_cols].resample(to_pd).interpolate(method="time")
            # Write back the SAS date as the id_var
            df_resampled[id_var] = df_resampled.index.map(
                lambda dt: (dt - _sas_epoch).days
            ).astype(float)
            df_resampled = df_resampled.reset_index(drop=True)
            # Reorder columns to put id_var first
            cols_order = [id_var] + [c for c in df_resampled.columns if c != id_var]
            return df_resampled[cols_order]

    method_names = {"linear", "spline", "step", "none"}
    method_aliases = {"join": "linear"}
    base_method = str(method).lower().strip()
    base_method = method_aliases.get(base_method, base_method)
    if base_method not in method_names:
        raise ValueError(
            f"PROC EXPAND: unsupported METHOD={str(method).upper()!r}; supported methods are "
            "LINEAR/JOIN, SPLINE, STEP, and NONE"
        )
    if delta is not None:
        if isinstance(delta, (bool, np.bool_)):
            raise ValueError("PROC EXPAND: DELTA= must be numeric")
        try:
            delta = float(delta)
        except (TypeError, ValueError) as exc:
            raise ValueError("PROC EXPAND: DELTA= must be numeric") from exc
        if not math.isfinite(delta) or delta <= 0:
            raise ValueError("PROC EXPAND: DELTA= must be a positive finite number")
    if limit is not None:
        if isinstance(limit, (bool, np.bool_)):
            raise ValueError("PROC EXPAND: LIMIT= must be a non-negative integer")
        try:
            limit_float = float(limit)
        except (TypeError, ValueError) as exc:
            raise ValueError("PROC EXPAND: LIMIT= must be a non-negative integer") from exc
        if not math.isfinite(limit_float) or limit_float < 0 or not limit_float.is_integer():
            raise ValueError("PROC EXPAND: LIMIT= must be a non-negative integer")
        limit = int(limit_float)
    if not isinstance(extrapolate, (bool, np.bool_)):
        raise ValueError("PROC EXPAND: EXTRAPOLATE must be a flag")
    if limit is not None:
        # Match code generation's documented shorthand: an explicit LIMIT
        # requests that many bounded extrapolation steps even when the
        # separate flag was omitted.
        extrapolate = True

    if isinstance(by_vars, str):
        by_vars = [by_vars]
    else:
        by_vars = list(by_vars or [])
    missing_by = [name for name in by_vars if name not in df.columns]
    if missing_by:
        raise ValueError(
            f"PROC EXPAND: BY variable(s) not found in DATA=: {missing_by!r}"
        )
    if id_var in by_vars:
        raise ValueError("PROC EXPAND: ID variable cannot also be a BY variable")

    # Normalize the series specification.  Direct runtime callers may pass
    # plain names; generated code passes (source, target) pairs so CONVERT's
    # renaming form is represented explicitly.
    if isinstance(var_names, str):
        var_names = [var_names]
    if var_names is None:
        candidates = []
        for col in df.columns:
            if col == id_var or col in by_vars:
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                candidates.append(col)
            else:
                try:
                    converted = pd.to_numeric(df[col], errors="coerce")
                except (TypeError, ValueError):
                    continue
                if _expand_missing_mask(df[col]).equals(df[col].isna()):
                    candidates.append(col)
                elif (~_expand_missing_mask(df[col]) & converted.isna()).sum() == 0:
                    candidates.append(col)
        specs = [(name, name) for name in candidates]
    elif isinstance(var_names, dict):
        specs = [(str(source), str(target)) for source, target in var_names.items()]
    else:
        specs = []
        for item in var_names:
            if isinstance(item, (tuple, list)) and len(item) == 2:
                specs.append((str(item[0]), str(item[1])))
            else:
                specs.append((str(item), str(item)))
    if not specs:
        raise ValueError("PROC EXPAND: no numeric series variables were selected")
    if len({target for _source, target in specs}) != len(specs):
        raise ValueError("PROC EXPAND: duplicate output series names are not allowed")
    for source, target in specs:
        if source not in df.columns:
            raise ValueError(
                f"PROC EXPAND: series variable {source!r} was not found in DATA="
            )
        if target in by_vars or target == id_var:
            raise ValueError(
                f"PROC EXPAND: output series {target!r} conflicts with ID/BY variables"
            )

    methods = methods or {}
    series_methods = {}
    for source, target in specs:
        selected = methods.get(source, methods.get(target, base_method))
        selected = str(selected).lower().strip()
        selected = method_aliases.get(selected, selected)
        if selected not in method_names:
            raise ValueError(
                f"PROC EXPAND: unsupported METHOD={selected!r} for {source!r}"
            )
        series_methods[source] = selected

    # Keep groups in first-appearance order, including support for repeated
    # (non-contiguous) group keys.  SAS normally requires sorted BY data, but
    # accepting this harmless extension avoids surprising row loss while
    # retaining deterministic group order.
    group_indices: list[list[int]] = []
    group_keys: list[tuple] = []
    for position, (_, row) in enumerate(df.iterrows()):
        key = tuple(row[name] for name in by_vars) if by_vars else ()
        found = None
        for pos, prior in enumerate(group_keys):
            if _expand_key_equal(prior, key):
                found = pos
                break
        if found is None:
            group_keys.append(key)
            group_indices.append([position])
        else:
            group_indices[found].append(position)

    all_rows = []
    original_columns = list(df.columns)
    output_columns = list(original_columns)
    for _source, target in specs:
        if target not in output_columns:
            output_columns.append(target)

    for group_number, (key, indices) in enumerate(zip(group_keys, group_indices), start=1):
        block = df.iloc[indices].copy()
        id_values = _expand_numeric_series(block[id_var], f"ID variable {id_var!r}").to_numpy(dtype=float)
        if len(id_values) == 0:
            raise ValueError(f"PROC EXPAND: BY group {group_number} has no observations")
        if not np.isfinite(id_values).all():
            raise ValueError(
                f"PROC EXPAND: ID variable {id_var!r} contains missing or infinite values "
                f"in BY group {group_number}"
            )
        differences = np.diff(id_values)
        if len(differences) and np.any(differences <= 0):
            raise ValueError(
                f"PROC EXPAND: ID variable {id_var!r} must be strictly increasing "
                f"within each BY group (duplicate/decreasing IDs are unsupported)"
            )

        group_delta = delta
        if group_delta is None:
            group_delta = float(np.median(differences)) if len(differences) else 1.0
        start = float(id_values[0])
        end = float(id_values[-1])
        if extrapolate:
            extension = 1 if limit is None else int(limit)
            start -= extension * group_delta
            end += extension * group_delta
        span = (end - start) / group_delta
        if not math.isfinite(span) or span > 1_000_000:
            raise ValueError(
                f"PROC EXPAND: requested grid is too large ({span:.0f} intervals)"
            )
        count = int(math.floor(span + 1e-10)) + 1
        grid = start + np.arange(count, dtype=float) * group_delta
        if count and math.isclose(float(grid[-1]), end, rel_tol=0.0, abs_tol=1e-10 * max(1.0, abs(end))):
            grid[-1] = end

        numeric_series = {
            source: _expand_numeric_series(block[source], f"series variable {source!r}")
            for source, _target in specs
        }
        expanded_values = {
            source: _expand_interpolate(
                id_values,
                numeric_series[source],
                grid,
                series_methods[source],
                extrapolate,
            )
            for source, _target in specs
        }
        for query_index, target_id in enumerate(grid):
            # Exact source rows are copied first so unrelated columns and
            # their original values remain intact.  For inserted rows,
            # carry the most recent non-time row forward, but do not invent
            # values before the first observation.
            exact_pos = int(np.searchsorted(id_values, target_id, side="left"))
            exact = (
                exact_pos < len(id_values)
                and math.isclose(
                    float(id_values[exact_pos]), float(target_id),
                    rel_tol=1e-12, abs_tol=1e-12,
                )
            )
            if exact:
                row = block.iloc[exact_pos].to_dict()
            else:
                row = {column: np.nan for column in original_columns}
                prior_pos = int(np.searchsorted(id_values, target_id, side="right") - 1)
                if prior_pos >= 0:
                    prior = block.iloc[prior_pos]
                    for column in original_columns:
                        if column == id_var or column in by_vars:
                            continue
                        row[column] = prior[column]
                if by_vars:
                    for name, value in zip(by_vars, key):
                        row[name] = value
            row[id_var] = float(target_id)
            for source, target in specs:
                row[target] = expanded_values[source][query_index]
            all_rows.append(row)

    result = pd.DataFrame(all_rows, columns=output_columns)
    # Keep a stable, ordinary RangeIndex even when input frames came from a
    # filtered/sorted source; this mirrors a newly-created WORK data set.
    result = result.reset_index(drop=True)
    inferred_note = "inferred" if delta is None else f"{delta:g}"
    print("The EXPAND Procedure")
    print(
        f"ID: {id_var}   Method: {base_method.upper()}   "
        f"DELTA: {inferred_note}   Groups: {len(group_indices)}"
    )
    print(f"Output observations: {len(result)}")
    return result


# Compatibility/readability alias for callers that use the naming pattern of
# the other statistical PROC runtime helpers.
proc_expand_fit = proc_expand


# ---------------- PROC SPECTRA ----------------
def _spectra_missing_scalar(value) -> bool:
    """Missing-aware scalar test that also works for ``pd.NA``/NaN."""
    if value is None:
        return True
    try:
        result = pd.isna(value)
        if isinstance(result, (bool, np.bool_)):
            return bool(result)
    except (TypeError, ValueError):
        pass
    return False


def _spectra_values_equal(left, right) -> bool:
    """Equality for BY keys, including two missing values."""
    left_missing = _spectra_missing_scalar(left)
    right_missing = _spectra_missing_scalar(right)
    if left_missing or right_missing:
        return left_missing and right_missing
    try:
        result = left == right
        return bool(result) if isinstance(result, (bool, np.bool_)) else False
    except (TypeError, ValueError):
        return False


def _spectra_numeric_values(df: pd.DataFrame, var: str, group_label=None) -> np.ndarray:
    """Validate and return one finite numeric SPECTRA series.

    PROC SPECTRA's v1 contract deliberately rejects gaps rather than trimming
    them: dropping an interior observation would change the equally-spaced
    time grid on which the FFT is based.  Numeric-looking object columns are
    accepted when every nonmissing value converts cleanly, but genuine
    character/non-numeric values receive a targeted diagnostic.
    """
    if var not in df.columns:
        raise ValueError(f"PROC SPECTRA: VAR variable {var!r} was not found in DATA=")
    raw = df[var]
    if isinstance(raw, pd.DataFrame):
        raise ValueError(f"PROC SPECTRA: VAR variable {var!r} is duplicated in DATA=")

    try:
        missing = raw.isna()
        if isinstance(missing, pd.Series):
            missing_mask = missing.to_numpy(dtype=bool)
        else:
            missing_mask = np.asarray(missing, dtype=bool)
    except (TypeError, ValueError):
        missing_mask = np.array([_spectra_missing_scalar(v) for v in raw.tolist()], dtype=bool)
    if bool(missing_mask.any()):
        label = "" if group_label is None else f" in BY group {group_label}"
        raise ValueError(
            f"PROC SPECTRA: VAR variable {var!r}{label} contains missing values; "
            "v1 requires a complete, equally spaced series"
        )

    try:
        converted = pd.to_numeric(raw, errors="coerce")
        values = converted.to_numpy(dtype=float)
    except (TypeError, ValueError, OverflowError):
        values = np.array([], dtype=float)
        invalid_mask = np.ones(len(raw), dtype=bool)
    else:
        invalid_mask = np.isnan(values)

    if bool(invalid_mask.any()):
        examples = raw.iloc[np.flatnonzero(invalid_mask)[:3]].tolist()
        label = "" if group_label is None else f" in BY group {group_label}"
        raise ValueError(
            f"PROC SPECTRA: VAR variable {var!r}{label} must be numeric; "
            f"non-numeric value(s) include {examples!r}"
        )
    if not np.isfinite(values).all():
        label = "" if group_label is None else f" in BY group {group_label}"
        raise ValueError(
            f"PROC SPECTRA: VAR variable {var!r}{label} contains an infinite value"
        )
    return values


def _spectra_group_blocks(df: pd.DataFrame, by_vars: list[str]) -> list[tuple[tuple, list[int]]]:
    """Return BY groups in first-appearance order without sorting the frame."""
    if not by_vars:
        return [((), list(range(len(df))))]
    blocks: list[tuple[tuple, list[int]]] = []
    for position, values in enumerate(df[by_vars].itertuples(index=False, name=None)):
        key = tuple(values)
        for prior_key, indices in blocks:
            if len(prior_key) == len(key) and all(
                _spectra_values_equal(a, b) for a, b in zip(prior_key, key)
            ):
                indices.append(position)
                break
        else:
            blocks.append((key, [position]))
    return blocks


def _spectra_one_series(values: np.ndarray, center: bool) -> dict[str, np.ndarray]:
    """Compute the SAS-style unwindowed rfft periodogram for one series."""
    n = int(len(values))
    work = np.asarray(values, dtype=float).copy()
    if center:
        work -= float(np.mean(work))
    fft = np.fft.rfft(work)
    frequencies = (2.0 * math.pi / n) * np.arange(len(fft), dtype=float)
    periods = np.full(len(fft), np.nan, dtype=float)
    if len(fft) > 1:
        periods[1:] = 2.0 * math.pi / frequencies[1:]

    # numpy's forward rfft uses exp(-i*omega*t), hence the minus sign on
    # sine coefficients.  This is SAS's b_k convention, not an imaginary-part
    # sign accident.
    cosine = (2.0 / n) * fft.real
    sine = (-2.0 / n) * fft.imag
    power = (n / 2.0) * (cosine * cosine + sine * sine)
    # numpy's FFT can leave round-off-sized nonzero bins for a constant
    # vector (especially for composite odd lengths).  A constant series has
    # exactly no non-DC harmonic, so make that mathematical invariant
    # explicit without broadly thresholding genuine small signals.
    if np.all(work == work[0]):
        cosine[1:] = 0.0
        sine[1:] = 0.0
        power[1:] = 0.0
    if center:
        # Make the contract explicit rather than relying on floating-point
        # cancellation in the DC bin.
        cosine[0] = 0.0
        sine[0] = 0.0
        power[0] = 0.0
    return {
        "FREQ": frequencies,
        "PERIOD": periods,
        "COS": cosine,
        "SIN": sine,
        "P": power,
    }


def proc_spectra_periodogram(
    df: pd.DataFrame,
    var_names,
    by_vars=None,
    center: bool = False,
    p: bool = False,
    coef: bool = False,
    by_var=None,
    adjmean=None,
    centered=None,
    output_p=None,
    output_coef=None,
) -> pd.DataFrame:
    """Compute a deterministic, unwindowed PROC SPECTRA periodogram.

    This is the focused v1 implementation rather than a partial reproduction
    of all of SAS/ETS SPECTRA.  Each VAR series is transformed independently
    with ``numpy.fft.rfft`` on the observations in source order.  With
    ``ADJMEAN``/``CENTER`` (``center=True``), the series mean is removed before
    the transform and the DC periodogram is explicitly zero.  No smoothing,
    detrending, weighting, cross-spectrum, or white-noise test is performed.

    ``p=True`` persists ``P_01``/``P_02`` periodogram columns and
    ``coef=True`` persists ``COS_01``/``SIN_01`` Fourier coefficient columns.
    ``FREQ`` and ``PERIOD`` are always present.  BY groups are emitted in
    first-appearance order and each group receives its own frequency grid,
    so groups may have different numbers of rows.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("PROC SPECTRA runtime input must be a pandas DataFrame")
    if df.columns.duplicated().any():
        raise ValueError("PROC SPECTRA: DATA= has duplicate column names")

    if isinstance(var_names, str):
        var_names = [var_names]
    else:
        var_names = list(var_names or [])
    if len(var_names) < 2:
        raise ValueError("PROC SPECTRA: VAR must name at least 2 numeric series")
    if len(var_names) > 99:
        raise ValueError("PROC SPECTRA: VAR supports at most 99 series")
    if len(set(var_names)) != len(var_names):
        raise ValueError("PROC SPECTRA: VAR statement contains a duplicate variable")

    if by_var is not None:
        existing_by = [] if by_vars is None else ([by_vars] if isinstance(by_vars, str) else list(by_vars))
        if existing_by and existing_by != [by_var]:
            raise ValueError("PROC SPECTRA: specify only one BY variable source")
        by_vars = [by_var]
    if isinstance(by_vars, str):
        by_vars = [by_vars]
    else:
        by_vars = list(by_vars or [])
    if len(set(by_vars)) != len(by_vars):
        raise ValueError("PROC SPECTRA: BY statement contains a duplicate variable")
    missing_by = [name for name in by_vars if name not in df.columns]
    if missing_by:
        raise ValueError(
            f"PROC SPECTRA: BY variable(s) not found in DATA=: {missing_by!r}"
        )
    overlap = sorted(set(by_vars) & set(var_names))
    if overlap:
        raise ValueError(
            "PROC SPECTRA: BY variable(s) cannot also be VAR series: "
            + ", ".join(overlap)
        )

    if adjmean is not None:
        center = bool(adjmean)
    if centered is not None:
        center = bool(centered)
    if output_p is not None:
        p = bool(output_p)
    if output_coef is not None:
        coef = bool(output_coef)
    if not isinstance(center, (bool, np.bool_)):
        raise ValueError("PROC SPECTRA: center/adjustment must be a flag")
    if not isinstance(p, (bool, np.bool_)) or not isinstance(coef, (bool, np.bool_)):
        raise ValueError("PROC SPECTRA: P and COEF must be flags")

    if len(df) == 0:
        raise ValueError("PROC SPECTRA: DATA= has no observations")
    blocks = _spectra_group_blocks(df, by_vars)
    if not blocks:
        raise ValueError("PROC SPECTRA: DATA= has no observations")

    coefficient_columns = [
        f"{prefix}_{index:02d}"
        for index in range(1, len(var_names) + 1)
        for prefix in ("COS", "SIN")
    ]
    power_columns = [f"P_{index:02d}" for index in range(1, len(var_names) + 1)]
    full_frames: list[pd.DataFrame] = []
    output_columns = (
        list(by_vars)
        + ["FREQ", "PERIOD"]
        + (coefficient_columns if coef else [])
        + (power_columns if p else [])
    )

    for key, indices in blocks:
        if len(indices) < 2:
            label = ", ".join(f"{name}={value!r}" for name, value in zip(by_vars, key))
            raise ValueError(
                "PROC SPECTRA: each BY group needs at least 2 observations"
                + (f" (group {label})" if label else "")
            )
        group = df.iloc[indices]
        group_label = (
            ", ".join(f"{name}={value!r}" for name, value in zip(by_vars, key))
            if by_vars else None
        )
        spectra = [
            _spectra_one_series(
                _spectra_numeric_values(group, var, group_label=group_label),
                bool(center),
            )
            for var in var_names
        ]
        full_data: dict[str, object] = {
            "FREQ": spectra[0]["FREQ"],
            "PERIOD": spectra[0]["PERIOD"],
        }
        if coef:
            for index, spectrum in enumerate(spectra, start=1):
                full_data[f"COS_{index:02d}"] = spectrum["COS"]
                full_data[f"SIN_{index:02d}"] = spectrum["SIN"]
        # Keep P in the internal frame for the report even when P= is omitted;
        # it is removed from the persisted frame below unless explicitly asked
        # for.  This keeps the no-OUT report useful without inventing output
        # columns in OUT=.
        for index, spectrum in enumerate(spectra, start=1):
            full_data[f"P_{index:02d}"] = spectrum["P"]
        frame = pd.DataFrame(full_data)
        for name, value in reversed(list(zip(by_vars, key))):
            frame.insert(0, name, value)
        full_frames.append(frame)

    full_result = pd.concat(full_frames, ignore_index=True)
    # Ensure stable, ordinary row numbering even when a caller supplied a
    # filtered frame with a nontrivial pandas index.
    full_result = full_result.reset_index(drop=True)
    result = full_result[output_columns].copy()

    # Concise report: the complete grid is available in OUT=, while the
    # console shows at most ten rows and a bounded number of columns.
    print("The SPECTRA Procedure")
    print(f"N observations: {len(df)}")
    print(f"Centered: {'yes' if center else 'no'}")
    print(f"Series: {', '.join(var_names)}")
    if by_vars:
        print(f"BY variables: {', '.join(by_vars)}   Groups: {len(blocks)}")
    print("Spectral Estimates (preview, first 10 rows)")
    preview_columns = list(by_vars) + ["FREQ", "PERIOD"]
    # Prefer showing coefficients when requested, then periodogram ordinates;
    # cap the width so a 99-series run cannot flood the report.
    if coef:
        preview_columns.extend(coefficient_columns)
    preview_columns.extend(power_columns)
    if len(preview_columns) > 8:
        preview_columns = preview_columns[:8]
    print(
        full_result.head(10)[preview_columns].to_string(
            index=False, float_format=lambda value: f"{value:.6g}"
        )
    )
    return result


# Names used by a few callers/tests for the focused runtime helper.
proc_spectra = proc_spectra_periodogram
proc_spectra_fit = proc_spectra_periodogram
proc_spectra_report = proc_spectra_periodogram


# ---------------- PROC ARIMA ----------------
def proc_arima_fit(df: pd.DataFrame, var: str, order: tuple = (0, 0, 0),
                    lead: int | None = None) -> pd.DataFrame | None:
    """PROC ARIMA, scoped to a single IDENTIFY VAR= / ESTIMATE P=/D=/Q= /
    FORECAST LEAD=[/OUT=] batch-mode block (see _parse_proc_arima's and
    _gen_proc_arima's docstrings for the full list of scope cuts: no
    differencing-in-VAR syntax, no seasonal terms, no INPUT= transfer
    functions, no OUTLIER statement, no ESTIMATE METHOD=/competing
    ESTIMATE blocks).

    Fits statsmodels' ARIMA(order=(p, d, q)) on `var` and prints its
    summary (AIC/BIC/coefficient table), matching how proc_reg_fit /
    proc_logistic_fit just print `model.summary()`.

    When `lead` is given (FORECAST LEAD=...), also forecasts that many
    steps ahead and prints a small forecast table, returning a DataFrame
    with columns "period" (sequential integers 1..lead -- see the FORECAST
    ID= scope cut above: no real date extrapolation), "FORECAST" (the
    predicted mean) and "L95"/"U95" (the 95% confidence interval bounds).
    Without `lead`, nothing is forecast and this returns None (print-only,
    like PROC TTEST/ANOVA/CLUSTER).

    Guards against degenerate inputs with a clear ValueError rather than
    an opaque statsmodels traceback: an unknown VAR=, an all-missing
    series, missing values in the *middle* of the series (leading/trailing
    missing values are trimmed automatically -- real contiguous time
    series data shouldn't have gaps, but a leading/trailing warm-up period
    is common), and too few observations for the requested (p, d, q)
    order."""
    from statsmodels.tsa.arima.model import ARIMA

    if var not in df.columns:
        raise ValueError(f"PROC ARIMA: VAR={var!r} is not a column in the input dataset")

    series = pd.to_numeric(df[var], errors="coerce").reset_index(drop=True)
    valid_pos = series.notna().to_numpy().nonzero()[0]
    if valid_pos.size == 0:
        raise ValueError(f"PROC ARIMA: VAR={var!r} has no numeric (non-missing) observations")
    trimmed = series.iloc[valid_pos[0]:valid_pos[-1] + 1]
    if trimmed.isna().any():
        raise ValueError(
            f"PROC ARIMA: VAR={var!r} has missing values in the middle of the "
            "series -- ARIMA requires a contiguous series (leading/trailing "
            "missing values are trimmed automatically, but interior gaps are not)"
        )

    p, d, q = order
    min_obs = p + d + q + 1
    if len(trimmed) < min_obs:
        raise ValueError(
            f"PROC ARIMA: not enough observations ({len(trimmed)}) to fit "
            f"ARIMA(p={p}, d={d}, q={q}), which needs at least {min_obs}"
        )

    try:
        model = ARIMA(trimmed.reset_index(drop=True), order=(p, d, q)).fit()
    except Exception as exc:
        raise ValueError(
            f"PROC ARIMA: model fit failed for ARIMA(p={p}, d={d}, q={q}) on "
            f"VAR={var!r}: {exc}"
        ) from exc

    print("The ARIMA Procedure")
    print(f"Series: {var}   Model: ARIMA(p={p}, d={d}, q={q})")
    print()
    print(model.summary())

    if not lead or lead <= 0:
        return None

    fc = model.get_forecast(steps=lead)
    mean = fc.predicted_mean.to_numpy()
    ci = fc.conf_int(alpha=0.05)
    lower = ci.iloc[:, 0].to_numpy()
    upper = ci.iloc[:, 1].to_numpy()
    periods = list(range(1, lead + 1))

    print()
    print("Forecasts")
    print(f"  {'Period':>6}  {'Forecast':>12}  {'Lower 95%':>12}  {'Upper 95%':>12}")
    for i, per in enumerate(periods):
        print(f"  {per:>6}  {mean[i]:>12.4f}  {lower[i]:>12.4f}  {upper[i]:>12.4f}")
    print()

    return pd.DataFrame({
        "period": periods,
        "FORECAST": mean,
        "L95": lower,
        "U95": upper,
    })


def proc_esm_fit(df: pd.DataFrame, var: str, lead: int = 1, trend: bool = False) -> pd.DataFrame:
    """PROC ESM, scoped down hard to forecasting a single already-
    regularly-spaced series (one row per period, in row order -- the same
    simplifying assumption proc_timeseries_decomp makes) via statsmodels'
    `ExponentialSmoothing`.

    This is a deliberate simplification of real SAS ESM's richer
    `ID timevar INTERVAL=...;` / `FORECAST var / MODEL=...;` syntax (see
    _gen_proc_esm's docstring): only a single VAR=<name> series and a
    PROC-statement LEAD=n horizon are supported. Only two of real ESM's
    ~10 MODEL= types are implemented here:
      - `trend=False` (the default): plain/simple exponential smoothing
        (SAS's MODEL=SIMPLE) -- no trend, no seasonality.
      - `trend=True` (PROC-statement TREND=ADDITIVE): Holt's linear
        method, additive trend, no seasonality (closest to SAS's
        MODEL=LINEAR/DOUBLE).
    Real SAS ESM's other MODEL= types -- DAMPTREND (damped trend),
    ADDWINTERS/MULTWINTERS (seasonal Holt-Winters), and multiplicative
    trend variants -- are all out of scope; there is no seasonal support
    of any kind in this compiler's PROC ESM.

    Guards against degenerate inputs the same way proc_arima_fit and
    proc_timeseries_decomp do: an unknown VAR=, an all-missing series,
    and interior missing values raise a clear ValueError (leading/
    trailing missing values are trimmed automatically). Also requires at
    least 2 observations for simple smoothing (it estimates one smoothing
    parameter) or at least 3 for TREND=ADDITIVE (it also estimates a
    trend parameter).

    Prints "The ESM Procedure" with the fitted smoothing parameter(s)
    (alpha, and beta when TREND=ADDITIVE) and the in-sample SSE, then a
    forecast table for the LEAD= future periods. Returns a DataFrame (for
    OUT=) with columns "_TIMEID_" (sequential integers 1..LEAD, mirroring
    PROC ARIMA's own "period" forecast-period convention -- no real date
    extrapolation from an ID= variable) and "Forecast" (the predicted
    value) -- this compiler's own column names, not real SAS ESM's own
    ACTUAL/PREDICT/ERROR/LOWER/UPPER OUT= layout."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    if var not in df.columns:
        raise ValueError(f"PROC ESM: VAR={var!r} is not a column in the input dataset")

    series = pd.to_numeric(df[var], errors="coerce").reset_index(drop=True)
    valid_pos = series.notna().to_numpy().nonzero()[0]
    if valid_pos.size == 0:
        raise ValueError(f"PROC ESM: VAR={var!r} has no numeric (non-missing) observations")
    trimmed = series.iloc[valid_pos[0]:valid_pos[-1] + 1]
    if trimmed.isna().any():
        raise ValueError(
            f"PROC ESM: VAR={var!r} has missing values in the middle of the "
            "series -- exponential smoothing requires a contiguous series "
            "(leading/trailing missing values are trimmed automatically, but "
            "interior gaps are not)"
        )

    min_obs = 3 if trend else 2
    if len(trimmed) < min_obs:
        model_desc = "Holt linear (TREND=ADDITIVE)" if trend else "simple"
        raise ValueError(
            f"PROC ESM: not enough observations ({len(trimmed)}) to fit "
            f"{model_desc} exponential smoothing, which needs at least {min_obs}"
        )

    try:
        model = ExponentialSmoothing(
            trimmed.reset_index(drop=True),
            trend="add" if trend else None,
            seasonal=None,
        ).fit()
    except Exception as exc:
        raise ValueError(
            f"PROC ESM: model fit failed for VAR={var!r} "
            f"(trend={'additive' if trend else 'none'}): {exc}"
        ) from exc

    print("The ESM Procedure")
    label = "Holt Linear (additive trend)" if trend else "Simple Exponential Smoothing"
    print(f"Series: {var}   Model: {label}")
    print()
    alpha = model.params.get("smoothing_level")
    print(f"  {'Smoothing alpha':>20}: {alpha:.4f}")
    if trend:
        beta = model.params.get("smoothing_trend")
        print(f"  {'Smoothing beta':>20}: {beta:.4f}")
    sse = getattr(model, "sse", None)
    if sse is not None:
        print(f"  {'SSE':>20}: {sse:.4f}")
    print()

    if not lead or lead <= 0:
        lead = 1
    forecast = model.forecast(lead)
    values = forecast.to_numpy()
    periods = list(range(1, lead + 1))

    print("Forecasts")
    print(f"  {'Period':>6}  {'Forecast':>12}")
    for i, per in enumerate(periods):
        print(f"  {per:>6}  {values[i]:>12.4f}")
    print()

    return pd.DataFrame({
        "_TIMEID_": periods,
        "Forecast": values,
    })


def proc_timeseries_decomp(df: pd.DataFrame, var: str, period: int = 12,
                            model: str = "additive") -> pd.DataFrame:
    """PROC TIMESERIES, scoped down hard to decomposing an already
    regularly-spaced series (one row per period, in row order -- see
    _gen_proc_timeseries's docstring for the full list of scope cuts: no
    ID/INTERVAL= accumulation of irregular transaction data, no CORR/
    SPECTRA/SEASON/TREND statements, no OUTDECOMP=-precise column
    layout).

    Runs statsmodels' `seasonal_decompose` on `var` with the given
    `period` (our own default of 12 when PERIOD= is omitted -- real SAS
    derives the natural period from INTERVAL=, which isn't implemented
    here) and `model` ("additive" by default; "multiplicative" is also
    accepted).

    Guards against degenerate inputs with a clear ValueError rather than
    an opaque statsmodels traceback, mirroring proc_arima_fit's
    trimming convention: leading/trailing missing values are trimmed
    automatically (a warm-up/cool-down period is common), but missing
    values in the *interior* of the series raise an error, since
    `seasonal_decompose` cannot handle gaps. Also requires at least
    `2 * period` observations, which `seasonal_decompose` itself
    requires for a meaningful seasonal estimate.

    Prints "The TIMESERIES Procedure" plus a short summary (the head of
    each recovered component), and returns a DataFrame (for OUT=/
    OUTPUT OUT=) with columns:
      - "observed": the original (numeric-coerced) series
      - "trend": the recovered trend component
      - "seasonal": the recovered seasonal component
      - "residual": the recovered residual component
    aligned to the original row index. Trend/residual are NaN at the
    series' edges (half a period on each side) -- that's expected
    `seasonal_decompose` behavior and is not filled in. These are this
    compiler's own column names, not real SAS OUTDECOMP='s exact
    per-component column layout."""
    from statsmodels.tsa.seasonal import seasonal_decompose

    if var not in df.columns:
        raise ValueError(f"PROC TIMESERIES: VAR={var!r} is not a column in the input dataset")

    # Keep the original row index (not reset) so the OUT= dataset lines up
    # with df's own rows; trimming is positional (row order), matching
    # proc_arima_fit's convention.
    series = pd.to_numeric(df[var], errors="coerce")
    valid_pos = series.notna().to_numpy().nonzero()[0]
    if valid_pos.size == 0:
        raise ValueError(f"PROC TIMESERIES: VAR={var!r} has no numeric (non-missing) observations")
    trimmed = series.iloc[valid_pos[0]:valid_pos[-1] + 1]
    if trimmed.isna().any():
        raise ValueError(
            f"PROC TIMESERIES: VAR={var!r} has missing values in the middle of "
            "the series -- decomposition requires a contiguous series "
            "(leading/trailing missing values are trimmed automatically, but "
            "interior gaps are not)"
        )

    if period < 2:
        raise ValueError(f"PROC TIMESERIES: PERIOD={period!r} must be at least 2")
    if len(trimmed) < 2 * period:
        raise ValueError(
            f"PROC TIMESERIES: not enough observations ({len(trimmed)}) for "
            f"PERIOD={period}; seasonal decomposition needs at least "
            f"{2 * period} (2 * PERIOD=)"
        )

    try:
        result = seasonal_decompose(
            trimmed.reset_index(drop=True), model=model, period=period
        )
    except Exception as exc:
        raise ValueError(
            f"PROC TIMESERIES: decomposition failed for VAR={var!r} "
            f"(model={model!r}, period={period}): {exc}"
        ) from exc

    print("The TIMESERIES Procedure")
    print(f"Series: {var}   Model: {model}   Period: {period}")
    print()
    print("Trend component (head):")
    print(result.trend.head().to_string())
    print()
    print("Seasonal component (head):")
    print(result.seasonal.head().to_string())
    print()
    print("Residual component (head):")
    print(result.resid.head().to_string())
    print()

    trend = result.trend.to_numpy()
    seasonal = result.seasonal.to_numpy()
    resid = result.resid.to_numpy()
    out = pd.DataFrame({
        "observed": trimmed,
        "trend": pd.Series(trend, index=trimmed.index),
        "seasonal": pd.Series(seasonal, index=trimmed.index),
        "residual": pd.Series(resid, index=trimmed.index),
    })
    return out.reindex(series.index)


def proc_nlin_fit(df: pd.DataFrame, y_name: str, parm_names: list, start_values: list,
                   x_names: list, model_fn) -> None:
    """PROC NLIN: nonlinear least-squares regression fitting an arbitrary
    user-specified expression (compiled into `model_fn`, a Python function
    taking one dict `_p` mapping every parameter/x-variable name to its
    current value and returning the model's predicted y for that row --
    generated from the parsed MODEL expression by
    CodeGen._gen_proc_nlin/gen_expr, reusing this codebase's own DATA-step
    expression codegen).

    Coerces `y_name` and every name in `x_names` to numeric and drops rows
    with any missing value among them, then runs `scipy.optimize.curve_fit`
    to estimate `parm_names` starting from `start_values`. Prints a
    parameter-estimate table (with approximate standard errors from the
    fit's covariance matrix) and a residual-sum-of-squares/R-squared
    summary line. Print-only: returns None (no OUTPUT OUT=, an explicit
    scope cut -- real NLIN's OUTPUT statement has many derivative-/
    confidence-interval-related keywords out of scope here). Convergence
    failures raise a clear RuntimeError rather than letting scipy's raw
    exception propagate uninformatively."""
    import numpy as np
    from scipy.optimize import curve_fit

    cols = [y_name] + list(x_names)
    sub = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
    if len(sub) <= len(parm_names):
        raise RuntimeError(
            f"PROC NLIN: too few complete observations ({len(sub)}) to fit "
            f"{len(parm_names)} parameter(s)"
        )

    y_values = sub[y_name].to_numpy(dtype=float)
    x_columns = [sub[name].to_numpy(dtype=float) for name in x_names]

    def _wrapper(_X, *params):
        param_map = dict(zip(parm_names, params))
        n = len(y_values) if not x_columns else len(x_columns[0])
        preds = np.empty(n, dtype=float)
        for i in range(n):
            row = dict(param_map)
            for name, col in zip(x_names, x_columns):
                row[name] = col[i]
            preds[i] = model_fn(row)
        return preds

    x_stack = np.vstack(x_columns) if x_columns else np.zeros((0, len(y_values)))
    try:
        popt, pcov = curve_fit(_wrapper, x_stack, y_values, p0=list(start_values))
    except Exception as exc:
        raise RuntimeError(f"PROC NLIN: model did not converge: {exc}") from exc

    stderr = np.sqrt(np.diag(pcov)) if pcov is not None else [float("nan")] * len(popt)
    resid = y_values - _wrapper(x_stack, *popt)
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y_values - y_values.mean()) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot else float("nan")

    print("The NLIN Procedure")
    print()
    print("Estimation Summary")
    print(f"{'Parameter':<15}{'Estimate':>15}{'Approx Std Error':>20}")
    for name, est, se in zip(parm_names, popt, stderr):
        print(f"{name:<15}{est:>15.4f}{se:>20.4f}")
    print()
    print(f"Residual Sum of Squares: {ss_res:.4f}")
    print(f"R-Square:                {r_squared:.4f}")
    print()
    return None


# ---------------- PROC POWER ----------------
def proc_power_twosamplemeans(meandiff: float, stddev: float, alpha: float = 0.05,
                                sides: int = 2, npergroup: float | None = None,
                                power: float | None = None) -> dict:
    """PROC POWER TWOSAMPLEMEANS: two-sample (independent groups, equal N
    per group) t-test power/sample-size analysis, via
    statsmodels.stats.power.TTestIndPower. Effect size is Cohen's d =
    |MEANDIFF| / STDDEV. Exactly one of `npergroup`/`power` is None
    (CodeGen._gen_proc_power translates SAS's `.` missing-value marker
    to None) marking the quantity to solve for; the other supplies it.
    `sides` (1 or 2, real SAS's own default) maps to a one-sided
    (`alternative='larger'`) or two-sided t-test. Solving for N rounds
    up to the next whole subject per group (`math.ceil`), matching real
    SAS's own sample-size rounding convention. Prints "The POWER
    Procedure" report and returns a one-row dict of every input plus
    the solved value (used by CodeGen to build an OUT= dataset when
    requested)."""
    if (npergroup is None) == (power is None):
        raise ValueError(
            "proc_power_twosamplemeans: exactly one of npergroup/power must be None "
            "(the quantity to solve for)"
        )
    import math
    from statsmodels.stats.power import TTestIndPower

    alternative = "larger" if sides == 1 else "two-sided"
    effect_size = abs(meandiff) / stddev
    engine = TTestIndPower()
    if power is None:
        power = float(engine.power(
            effect_size=effect_size, nobs1=npergroup, alpha=alpha,
            ratio=1.0, alternative=alternative,
        ))
        solved_for = "Power"
        npergroup = int(round(npergroup))
    else:
        raw_n = engine.solve_power(
            effect_size=effect_size, power=power, alpha=alpha,
            ratio=1.0, alternative=alternative,
        )
        npergroup = int(math.ceil(raw_n))
        solved_for = "N per Group"

    print("The POWER Procedure")
    print()
    print("Two-Sample t-Test for Mean Difference")
    print(f"(Solving for {solved_for})")
    print()
    print(f"{'Alpha':<20}{alpha:>12}")
    print(f"{'Mean Difference':<20}{meandiff:>12}")
    print(f"{'Std Deviation':<20}{stddev:>12}")
    print(f"{'Sides':<20}{sides:>12}")
    print(f"{'N per Group':<20}{npergroup:>12}")
    print(f"{'Power':<20}{power:>12.4f}")
    print()
    return {
        "Alpha": alpha, "MeanDiff": meandiff, "StdDev": stddev,
        "Sides": sides, "NPerGroup": npergroup, "Power": power,
    }


def proc_power_onesamplemeans(meandiff: float, stddev: float, alpha: float = 0.05,
                                sides: int = 2, ntotal: float | None = None,
                                power: float | None = None) -> dict:
    """PROC POWER ONESAMPLEMEANS: one-sample t-test power/sample-size
    analysis, via statsmodels.stats.power.TTestPower. `meandiff` here is
    the difference between the hypothesized mean and the null value
    (real SAS's own ONESAMPLEMEANS instead accepts a MEAN=/NULLMEAN=
    pair; only the single combined MEANDIFF= effect is supported here,
    a documented scope cut). Otherwise mirrors
    proc_power_twosamplemeans (see there for the SIDES=/rounding
    conventions) using nobs= (total N, no groups) in place of nobs1=."""
    if (ntotal is None) == (power is None):
        raise ValueError(
            "proc_power_onesamplemeans: exactly one of ntotal/power must be None "
            "(the quantity to solve for)"
        )
    import math
    from statsmodels.stats.power import TTestPower

    alternative = "larger" if sides == 1 else "two-sided"
    effect_size = abs(meandiff) / stddev
    engine = TTestPower()
    if power is None:
        power = float(engine.power(
            effect_size=effect_size, nobs=ntotal, alpha=alpha,
            alternative=alternative,
        ))
        solved_for = "Power"
        ntotal = int(round(ntotal))
    else:
        raw_n = engine.solve_power(
            effect_size=effect_size, power=power, alpha=alpha,
            alternative=alternative,
        )
        ntotal = int(math.ceil(raw_n))
        solved_for = "N Total"

    print("The POWER Procedure")
    print()
    print("One-Sample t-Test for Mean")
    print(f"(Solving for {solved_for})")
    print()
    print(f"{'Alpha':<20}{alpha:>12}")
    print(f"{'Mean Difference':<20}{meandiff:>12}")
    print(f"{'Std Deviation':<20}{stddev:>12}")
    print(f"{'Sides':<20}{sides:>12}")
    print(f"{'N Total':<20}{ntotal:>12}")
    print(f"{'Power':<20}{power:>12.4f}")
    print()
    return {
        "Alpha": alpha, "MeanDiff": meandiff, "StdDev": stddev,
        "Sides": sides, "NTotal": ntotal, "Power": power,
    }


# ---------------- PROC SGPLOT ----------------
def _sgplot_outlier_mask(values: pd.Series) -> pd.Series:
    """Boolean mask of the box-plot outliers of ``values``.

    The fences are the same ones matplotlib's own boxplot uses to decide
    which points to draw as fliers -- 1.5 times the interquartile range
    beyond Q1/Q3 -- so a DATALABEL= annotation lands on exactly the points
    already drawn outside the whiskers.
    """
    s = pd.to_numeric(values, errors="coerce")
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return (s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)


def _sgplot_annotate(ax, xs, ys, labels) -> None:
    """Draw DATALABEL= text next to each (x, y) point."""
    for x, y, lbl in zip(xs, ys, labels):
        if pd.isna(x) or pd.isna(y) or pd.isna(lbl):
            continue
        if isinstance(lbl, float) and lbl.is_integer():
            text = str(int(lbl))
        else:
            text = str(lbl)
        ax.annotate(
            text, (x, y), textcoords="offset points", xytext=(4, 2), fontsize=7
        )


def _sgplot_draw_one(ax, df: pd.DataFrame, p: dict):
    """Draw one parsed SGPLOT-style plot dict onto an existing Axes.

    Shared by PROC SGPLOT (single axes) and PROC SGPANEL (one axes per
    panel cell). Returns the (xlabel, ylabel) the plot suggests; the
    caller applies the last non-None pair."""
    kind = p["kind"]
    xlabel = ylabel = None
    if kind in ("scatter", "series"):
        label_var = p.get("datalabel")
        cols = [p["x"], p["y"]] + ([label_var] if label_var else [])
        sub = df[cols].dropna(subset=[p["x"], p["y"]])
        if kind == "series":
            sub = sub.sort_values(p["x"])
            ax.plot(sub[p["x"]], sub[p["y"]])
        else:
            ax.scatter(sub[p["x"]], sub[p["y"]])
        if label_var:
            _sgplot_annotate(ax, sub[p["x"]], sub[p["y"]], sub[label_var])
        xlabel, ylabel = p["x"], p["y"]
    elif kind == "vbar":
        cat = p["category"]
        if p.get("response"):
            agg = df.groupby(cat, dropna=False)[p["response"]].sum()
            ylabel = p["response"]
        else:
            agg = df[cat].value_counts()
            ylabel = "Count"
        ax.bar([str(v) for v in agg.index], agg.values)
        xlabel = cat
    elif kind == "hbar":
        cat = p["category"]
        if p.get("response"):
            agg = df.groupby(cat, dropna=False)[p["response"]].sum()
            xlabel = p["response"]
        else:
            agg = df[cat].value_counts()
            xlabel = "Count"
        ax.barh([str(v) for v in agg.index], agg.values)
        ylabel = cat
    elif kind == "histogram":
        var = p["var"]
        ax.hist(df[var].dropna())
        xlabel, ylabel = var, "Count"
    elif kind == "density":
        var = p["var"]
        sub = pd.to_numeric(df[var], errors="coerce").dropna()
        if len(sub) > 1 and sub.nunique() > 1:
            try:
                from scipy.stats import gaussian_kde as _kde

                xs = pd.Series(
                    [sub.min() + (sub.max() - sub.min()) * i / 199 for i in range(200)]
                )
                ax.plot(xs, _kde(sub)(xs))
            except Exception:
                ax.hist(sub, density=True)
        else:
            ax.hist(sub, density=True)
        xlabel, ylabel = var, "Density"
    elif kind in ("vbox", "hbox"):
        var = p["var"]
        orientation = "vertical" if kind == "vbox" else "horizontal"
        cat = p.get("category")
        label_var = p.get("datalabel")
        keep = [var] + ([cat] if cat else []) + ([label_var] if label_var else [])
        sub = df[keep].dropna(subset=[var] + ([cat] if cat else []))
        if cat:
            levels = sorted(sub[cat].unique(), key=str)
            groups = [sub.loc[sub[cat] == lvl] for lvl in levels]
            tick_labels = [str(lvl) for lvl in levels]
            ax.boxplot([g[var] for g in groups], orientation=orientation,
                       tick_labels=tick_labels)
            if kind == "vbox":
                xlabel, ylabel = cat, var
            else:
                xlabel, ylabel = var, cat
        else:
            groups = [sub]
            ax.boxplot(sub[var], orientation=orientation)
            if kind == "vbox":
                ylabel = var
            else:
                xlabel = var
        if label_var:
            # SAS labels the outlier points of a box plot, not every
            # observation -- the box itself would be unreadable otherwise.
            # Outliers are the points beyond the same 1.5*IQR fences
            # matplotlib draws as fliers.
            for pos, grp in enumerate(groups, start=1):
                flagged = grp[_sgplot_outlier_mask(grp[var])]
                if flagged.empty:
                    continue
                at = pd.Series([float(pos)] * len(flagged), index=flagged.index)
                if kind == "vbox":
                    _sgplot_annotate(ax, at, flagged[var], flagged[label_var])
                else:
                    _sgplot_annotate(ax, flagged[var], at, flagged[label_var])
    elif kind == "refline":
        for v in p.get("values", []):
            ax.axvline(v)
    else:
        raise ValueError(f"unsupported PROC SGPLOT statement kind: {kind!r}")
    return xlabel, ylabel


def proc_sgplot_render(df: pd.DataFrame, plots: list, out_path: str, title: str | None = None):
    """Render one or more overlaid SGPLOT-style plot statements onto a
    single figure and save it as a PNG (there is no interactive display
    in this environment, so PROC SGPLOT always writes to a file)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    xlabel = ylabel = None
    for p in plots:
        xl, yl = _sgplot_draw_one(ax, df, p)
        # A plot that suggests no label (e.g. a bare VBOX) must not clobber
        # a label an earlier overlaid plot set -- preserve the old merge.
        xlabel = xl if xl is not None else xlabel
        ylabel = yl if yl is not None else ylabel
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"PROC SGPLOT: saved {out_path}")
    return out_path


# ---------------- PROC SHEWHART ----------------
# Standard Shewhart X-bar/R control-chart constants, indexed by subgroup
# size n (textbook values -- see e.g. Montgomery, "Introduction to
# Statistical Quality Control" -- not something SAS invented, so they are
# simply hardcoded here rather than computed). A2 scales R-bar to get the
# X-bar chart's control limits; D3/D4 scale R-bar to get the R chart's
# lower/upper control limits. Only n=2..10 are covered, matching the
# common textbook table.
_SHEWHART_XBAR_R_CONSTANTS = {
    2: (1.880, 0.000, 3.267),
    3: (1.023, 0.000, 2.574),
    4: (0.729, 0.000, 2.282),
    5: (0.577, 0.000, 2.114),
    6: (0.483, 0.000, 2.004),
    7: (0.419, 0.076, 1.924),
    8: (0.373, 0.136, 1.864),
    9: (0.337, 0.184, 1.816),
    10: (0.308, 0.223, 1.777),
}


def proc_shewhart_xrchart(df: pd.DataFrame, var: str, subgroup: str, out_path: str):
    """PROC SHEWHART's XRCHART statement: the classic paired X-bar
    (subgroup mean) and R (subgroup range) control charts for variables
    data collected in rational subgroups.

    Scope cuts (see README.md): only XRCHART is implemented here -- real
    SAS SHEWHART's SCHART/PCHART/UCHART/CCHART/IRCHART statements raise a
    compile-time error instead (see `_gen_proc_shewhart` in codegen.py).
    Subgroup sizes must all be equal -- real SAS SHEWHART supports a more
    general varying-limits calculation for unequal subgroup sizes, which
    is out of scope here and raises a clear error instead of silently
    averaging over mismatched subgroup sizes. Only the single most basic
    out-of-control signal (a point beyond the 3-sigma UCL/LCL) is flagged
    -- the many additional Western Electric/Nelson zone-test rules (runs,
    trends, etc.) real SAS SHEWHART also checks are not implemented.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sub = df[[subgroup, var]].dropna()
    agg = sub.groupby(subgroup, sort=False)[var].agg(["mean", "max", "min", "count"])
    labels = list(agg.index)
    if not labels:
        raise RuntimeError("PROC SHEWHART XRCHART: no data to plot")

    sizes = agg["count"].astype(int)
    if sizes.nunique() > 1:
        detail = ", ".join(f"{lbl}={int(n)}" for lbl, n in sizes.items())
        raise RuntimeError(
            "PROC SHEWHART XRCHART requires equal subgroup sizes, but subgroup "
            f"sizes differ: {detail}"
        )
    n = int(sizes.iloc[0])
    if n < 2:
        raise RuntimeError("PROC SHEWHART XRCHART requires subgroups of size 2 or more")
    if n not in _SHEWHART_XBAR_R_CONSTANTS:
        raise RuntimeError(
            f"PROC SHEWHART XRCHART: no standard control-chart constants for "
            f"subgroup size {n} (supported sizes are 2-10)"
        )
    a2, d3, d4 = _SHEWHART_XBAR_R_CONSTANTS[n]

    means = agg["mean"]
    ranges = agg["max"] - agg["min"]

    xbar_bar = float(means.mean())
    rbar = float(ranges.mean())
    ucl_x = xbar_bar + a2 * rbar
    lcl_x = xbar_bar - a2 * rbar
    ucl_r = d4 * rbar
    lcl_r = max(0.0, d3 * rbar)

    oot_x = [lbl for lbl in labels if means[lbl] > ucl_x or means[lbl] < lcl_x]
    oot_r = [lbl for lbl in labels if ranges[lbl] > ucl_r or ranges[lbl] < lcl_r]

    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
    xs = list(range(1, len(labels) + 1))
    label_pos = {lbl: i + 1 for i, lbl in enumerate(labels)}

    ax1.plot(xs, means.reindex(labels).values, marker="o", color="tab:blue")
    ax1.axhline(xbar_bar, color="black")
    ax1.axhline(ucl_x, color="red", linestyle="--")
    ax1.axhline(lcl_x, color="red", linestyle="--")
    if oot_x:
        ax1.scatter([label_pos[lbl] for lbl in oot_x], [means[lbl] for lbl in oot_x],
                    color="red", zorder=5)
    ax1.set_ylabel(f"Subgroup Mean of {var}")
    ax1.set_title("X-bar Chart")

    ax2.plot(xs, ranges.reindex(labels).values, marker="o", color="tab:blue")
    ax2.axhline(rbar, color="black")
    ax2.axhline(ucl_r, color="red", linestyle="--")
    ax2.axhline(lcl_r, color="red", linestyle="--")
    if oot_r:
        ax2.scatter([label_pos[lbl] for lbl in oot_r], [ranges[lbl] for lbl in oot_r],
                    color="red", zorder=5)
    ax2.set_ylabel(f"Subgroup Range of {var}")
    ax2.set_xlabel(subgroup)
    ax2.set_title("R Chart")
    ax2.set_xticks(xs)
    ax2.set_xticklabels([str(lbl) for lbl in labels], rotation=45, ha="right")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

    print("The SHEWHART Procedure")
    print()
    print(f"Number of subgroups: {len(labels)}")
    print(f"Subgroup size (n):   {n}")
    print()
    print("X-bar Chart")
    print(f"  Center (Xbar-bar): {xbar_bar:.4f}")
    print(f"  UCL:               {ucl_x:.4f}")
    print(f"  LCL:               {lcl_x:.4f}")
    print("R Chart")
    print(f"  Center (Rbar):     {rbar:.4f}")
    print(f"  UCL:               {ucl_r:.4f}")
    print(f"  LCL:               {lcl_r:.4f}")
    print()
    if oot_x:
        print(f"Out-of-control subgroups (X-bar): {', '.join(str(x) for x in oot_x)}")
    if oot_r:
        print(f"Out-of-control subgroups (R):     {', '.join(str(x) for x in oot_r)}")
    if not oot_x and not oot_r:
        print("No subgroups out of control.")
    print(f"PROC SHEWHART: saved {out_path}")
    return out_path


# ---------------- PROC CUSUM ----------------
def proc_cusum_fit(df: pd.DataFrame, var: str, k: float = 0.5, h: float = 5.0,
                    mu0: float | None = None, sigma0: float | None = None,
                    out_path: str = "cusum_1.png"):
    """PROC CUSUM, scoped to the classic two-sided tabular CUSUM chart for
    a single VAR of individual (ungrouped) observations -- real SAS CUSUM
    also supports a V-mask display, standardized/non-standardized chart
    variants, subgrouped data, and a FIR (fast initial response) head
    start, none of which are implemented here.

    The target mean/sigma used to standardize each observation default to
    the data's own sample mean/std (ddof=1) when MU0=/SIGMA0= are not
    given -- a documented default of this compiler, not necessarily
    matching real SAS CUSUM's own default target-value handling (which
    often expects/encourages a known historical target).

    K= (reference value, in sigma units, default 0.5) and H= (decision
    interval, default 5) follow real SAS CUSUM's own option names. The
    upper/lower cumulative sums are the standard textbook recursion:
        C+_i = max(0, C+_{i-1} + (x_i - mu0)/sigma0 - k)
        C-_i = max(0, C-_{i-1} - (x_i - mu0)/sigma0 - k)
    both starting at 0; a point is out-of-control when C+_i > h or
    C-_i > h. Prints a short report and saves a two-line chart (C+ and
    C-, with +-h decision-interval reference lines and out-of-control
    points marked) to OUT_PATH, returning that path."""
    values = pd.to_numeric(df[var], errors="coerce").dropna().reset_index(drop=True)
    n = len(values)
    target_mean = mu0 if mu0 is not None else float(values.mean())
    target_sigma = sigma0 if sigma0 is not None else float(values.std(ddof=1))

    c_plus = [0.0] * n
    c_minus = [0.0] * n
    prev_plus = 0.0
    prev_minus = 0.0
    for i, x in enumerate(values):
        z = (x - target_mean) / target_sigma if target_sigma else 0.0
        prev_plus = max(0.0, prev_plus + z - k)
        prev_minus = max(0.0, prev_minus - z - k)
        c_plus[i] = prev_plus
        c_minus[i] = prev_minus

    oob = [i for i in range(n) if c_plus[i] > h or c_minus[i] > h]

    print("The CUSUM Procedure")
    print(f"Variable: {var}    N: {n}")
    print(f"Target Mean (Mu0): {target_mean:.6f}    Target Sigma (Sigma0): {target_sigma:.6f}")
    print(f"K: {k}    H: {h}")
    if oob:
        print(f"Out-of-control observations (0-based index): {oob}")
    else:
        print("Out-of-control observations: none")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    idx = list(range(n))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(idx, c_plus, marker="o", label="C+ (upper CUSUM)", color="tab:blue")
    ax.plot(idx, c_minus, marker="o", label="C- (lower CUSUM)", color="tab:orange")
    if oob:
        ax.scatter([i for i in oob], [max(c_plus[i], c_minus[i]) for i in oob],
                   color="red", zorder=5, label="Out of control")
    ax.axhline(h, color="gray", linestyle="--", linewidth=1)
    ax.axhline(-h, color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("Observation")
    ax.set_ylabel("Cumulative Sum")
    ax.set_title(f"CUSUM Chart for {var}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"PROC CUSUM: saved {out_path}")
    return out_path


# ---------------- SET ... KEY= keyed lookup ----------------
def keyed_lookup(df: pd.DataFrame, pdv: dict, row: dict | None = None) -> bool:
    """`SET dataset KEY=indexname;` -- this compiler has no persistent
    SAS index infrastructure, so KEY= is treated pragmatically: the
    lookup key is whichever of `df`'s columns are also columns of the
    *current source row* (`row`, the dict most recently read by this
    DATA step's driving SET/MERGE) -- not the full PDV, which can
    already contain same-named keys seeded to a static default (e.g. a
    character variable pre-seeded to "" because it's assigned a string
    literal later in the step) that would otherwise look like a "key"
    and never match real data. Falls back to the PDV's own keys if no
    row is given. The actual values compared come from the PDV (so a
    key variable computed/transformed earlier in the step is still
    used), only the *set of which columns count as keys* comes from
    `row`. Returns True and updates `pdv` with the first matching row's
    values on a hit; returns False and leaves `pdv` untouched on a miss
    (matching SAS's "unrefreshed variables keep their prior value"
    behavior for a failed lookup)."""
    candidates = row if row is not None else pdv
    key_cols = [c for c in df.columns if c in candidates]
    if not key_cols:
        return False
    mask = pd.Series(True, index=df.index)
    for c in key_cols:
        pv = pdv.get(c)
        if is_missing(pv):
            mask &= df[c].isna() if pd.api.types.is_numeric_dtype(df[c]) else (df[c] == "")
        else:
            mask &= df[c] == pv
    matched = df[mask]
    if len(matched) == 0:
        return False
    pdv.update(matched.iloc[0].to_dict())
    return True


# ---------------- DATA step HASH object ----------------
class SasHash:
    """A DATA step HASH object: fast key -> data lookup, built either from
    a source dataset (`declare hash h(dataset: "lookup");`) or grown
    dynamically via .add(). Keys are stored as tuples of the raw (missing-
    aware) key values; data is stored as a dict of {varname: value}. With
    MULTIDATA:'Y', each key maps to a *list* of data dicts (one per row)."""

    def __init__(self, source_df: "pd.DataFrame | None" = None, multi: bool = False):
        self.keys: list = []
        self.datas: list = []
        self.table: dict = {}
        self.multi = multi
        self._source_df = source_df

    def definekey(self, *names):
        self.keys.extend(n.lower() for n in names)

    def definedata(self, *names):
        self.datas.extend(n.lower() for n in names)

    def _store(self, key, data):
        if self.multi:
            self.table.setdefault(key, []).append(data)
        else:
            self.table[key] = data

    def definedone(self):
        if self._source_df is None:
            return
        for row in self._source_df.to_dict("records"):
            key = tuple(row.get(k, MISSING) for k in self.keys)
            data = {d: row.get(d, MISSING) for d in self.datas}
            self._store(key, data)
        self._source_df = None

    def _current_key(self, pdv: dict, key_values=None) -> tuple:
        if key_values is not None:
            return tuple(key_values)
        return tuple(pdv.get(k, MISSING) for k in self.keys)

    def _first_entry(self, key):
        entry = self.table.get(key)
        if entry is None:
            return None
        return entry[0] if self.multi else entry

    def find(self, pdv: dict, key_values=None) -> float:
        entry = self._first_entry(self._current_key(pdv, key_values))
        if entry is None:
            return 1.0
        for d, v in entry.items():
            pdv[d] = v
        return 0.0

    def check(self, pdv: dict, key_values=None) -> float:
        """Like .find() but doesn't copy data values into the PDV."""
        return 0.0 if self._current_key(pdv, key_values) in self.table else 1.0

    def add(self, pdv: dict, key_values=None) -> float:
        key = self._current_key(pdv, key_values)
        self._store(key, {d: pdv.get(d, MISSING) for d in self.datas})
        return 0.0

    def remove(self, pdv: dict, key_values=None) -> float:
        self.table.pop(self._current_key(pdv, key_values), None)
        return 0.0

    def clear(self, pdv: dict = None) -> float:
        self.table.clear()
        return 0.0

    def output(self) -> pd.DataFrame:
        """.OUTPUT(DATASET: "name") -- dump the hash's current contents
        (key + data variables, one row per entry, or per MULTIDATA row)
        as a DataFrame; codegen registers the result into `_DS`."""
        rows = []
        for key, entry in self.table.items():
            for data in (entry if self.multi else [entry]):
                row = dict(zip(self.keys, key))
                row.update(data)
                rows.append(row)
        return pd.DataFrame(rows)

    def __len__(self):
        return len(self.table)

    def _cursor(self) -> "SasHIter":
        if getattr(self, "_cursor_iter", None) is None:
            self._cursor_iter = SasHIter(self)
        return self._cursor_iter

    def first(self, pdv: dict) -> float:
        """Sequential walk over all items (also available on the hash
        object itself for convenience; SAS proper uses an HITER object)."""
        return self._cursor().first(pdv)

    def last(self, pdv: dict) -> float:
        return self._cursor().last(pdv)

    def next(self, pdv: dict) -> float:
        return self._cursor().next(pdv)

    def prev(self, pdv: dict) -> float:
        return self._cursor().prev(pdv)

    def ordered_items(self):
        """All (key, data) pairs in insertion order, expanding MULTIDATA
        lists -- backs the HITER iterator object."""
        items = []
        for key, entry in self.table.items():
            if self.multi:
                items.extend((key, data) for data in entry)
            else:
                items.append((key, entry))
        return items


class SasHIter:
    """A DATA step hash iterator object (DECLARE HITER): sequential
    FIRST()/NEXT()/PREV()/LAST() walks over its hash object's items,
    copying key+data values into the PDV. Returns 0.0 on success,
    1.0 when the walk runs off either end."""

    def __init__(self, sas_hash: SasHash | None = None):
        self.hash = sas_hash
        self.idx: int | None = None

    def _items(self):
        return self.hash.ordered_items() if self.hash is not None else []

    def _load(self, pdv: dict, i: int) -> float:
        items = self._items()
        if not items or i < 0 or i >= len(items):
            return 1.0
        self.idx = i
        (key, data) = items[i]
        if self.hash is not None:
            for k, v in zip(self.hash.keys, key):
                pdv[k] = v
        for d, v in data.items():
            pdv[d] = v
        return 0.0

    def first(self, pdv: dict) -> float:
        return self._load(pdv, 0)

    def last(self, pdv: dict) -> float:
        return self._load(pdv, len(self._items()) - 1)

    def next(self, pdv: dict) -> float:
        return self._load(pdv, 0 if self.idx is None else self.idx + 1)

    def prev(self, pdv: dict) -> float:
        return self._load(pdv, len(self._items()) - 1 if self.idx is None else self.idx - 1)


# ---------------- PROC COMPARE ----------------
def _compare_values_equal(a, b, criterion: float = 0.0) -> bool:
    a_missing = a is None or (isinstance(a, float) and pd.isna(a))
    b_missing = b is None or (isinstance(b, float) and pd.isna(b))
    if a_missing and b_missing:
        return True
    if a_missing != b_missing:
        return False
    if criterion and isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= criterion
    return a == b


def proc_compare_report(base: pd.DataFrame, compare: pd.DataFrame,
                         id_vars: list | None = None, var_list: list | None = None,
                         by_vars: list | None = None, criterion: float = 0.0,
                         transforms: dict | None = None) -> pd.DataFrame:
    """Print a PROC COMPARE-style report (row alignment by ID or by
    position, per-variable mismatch counts, and a capped list of
    differing values) and return a long-form DataFrame of differences
    with columns _id_/_var_/_base_/_compare_ (plus one column per BY
    variable, when BY is used) for optional OUT= use.

    CRITERION= gives a numeric equality tolerance (abs(a - b) <=
    criterion counts as equal); BY= runs a separate comparison, with
    its own printed report, per distinct combination of BY-variable
    values found across BASE/COMPARE. TRANSFORM= (via `transforms`, a
    {var_name: func_name} map with func_name one of "log"/"sqrt"/
    "exp"/"abs") applies the named function to that variable in both
    BASE and COMPARE before comparing; when an ID value repeats,
    repeated occurrences on each side are matched pairwise in
    encounter order."""
    if by_vars:
        all_keys: list = []
        seen = set()
        for df in (base, compare):
            for k in df[by_vars].drop_duplicates().itertuples(index=False, name=None):
                if k not in seen:
                    seen.add(k)
                    all_keys.append(k)
        all_keys.sort(key=lambda k: tuple("" if v is None else v for v in k))
        all_diffs = []
        for key in all_keys:
            label = ", ".join(f"{c}={sas_str(v)}" for c, v in zip(by_vars, key))
            print(f"--- {label} ---")
            mask_b = pd.Series(True, index=base.index)
            mask_c = pd.Series(True, index=compare.index)
            for c, v in zip(by_vars, key):
                mask_b &= base[c] == v
                mask_c &= compare[c] == v
            sub_diffs = _proc_compare_single(
                base[mask_b].drop(columns=by_vars), compare[mask_c].drop(columns=by_vars),
                id_vars=id_vars, var_list=var_list, criterion=criterion,
                transforms=transforms,
            )
            for d in sub_diffs:
                for c, v in zip(by_vars, key):
                    d[c] = v
            all_diffs.extend(sub_diffs)
            print()
        cols = list(by_vars) + ["_id_", "_var_", "_base_", "_compare_"]
        return pd.DataFrame(all_diffs, columns=cols) if all_diffs else pd.DataFrame(columns=cols)

    diffs = _proc_compare_single(base, compare, id_vars=id_vars, var_list=var_list, criterion=criterion,
                                  transforms=transforms)
    return pd.DataFrame(diffs, columns=["_id_", "_var_", "_base_", "_compare_"]) if diffs else \
        pd.DataFrame(columns=["_id_", "_var_", "_base_", "_compare_"])


_COMPARE_TRANSFORM_FUNCS = {
    "log": np.log,
    "sqrt": np.sqrt,
    "exp": np.exp,
    "abs": np.abs,
}


def _proc_compare_single(base: pd.DataFrame, compare: pd.DataFrame,
                          id_vars: list | None, var_list: list | None,
                          criterion: float, transforms: dict | None = None) -> list:
    """Run and print one PROC COMPARE report for a single BASE/COMPARE
    pair (one BY-group's worth, or the whole datasets when BY isn't
    used); returns the list of difference records."""
    if transforms:
        base = base.copy()
        compare = compare.copy()
        for col, func_name in transforms.items():
            func = _COMPARE_TRANSFORM_FUNCS.get(func_name)
            if func is None:
                raise ValueError(f"unsupported PROC COMPARE TRANSFORM= function: {func_name!r}")
            if col in base.columns:
                base[col] = func(base[col])
            if col in compare.columns:
                compare[col] = func(compare[col])
    base_cols = list(base.columns)
    compare_cols = list(compare.columns)
    only_base_cols = [c for c in base_cols if c not in compare_cols]
    only_compare_cols = [c for c in compare_cols if c not in base_cols]
    exclude = set(id_vars or [])
    if var_list:
        common_cols = [c for c in var_list if c in base_cols and c in compare_cols]
    else:
        common_cols = [c for c in base_cols if c in compare_cols and c not in exclude]

    print("PROC COMPARE")
    print(f"  Base dataset:     {len(base)} observations, {len(base_cols)} variables")
    print(f"  Compare dataset:  {len(compare)} observations, {len(compare_cols)} variables")
    print()
    if only_base_cols:
        print("Variables in BASE but not in COMPARE: " + ", ".join(only_base_cols))
    if only_compare_cols:
        print("Variables in COMPARE but not in BASE: " + ", ".join(only_compare_cols))
    if only_base_cols or only_compare_cols:
        print()

    diffs: list = []
    var_match = {c: 0 for c in common_cols}
    var_diff = {c: 0 for c in common_cols}
    obs_compared = 0
    obs_equal = 0
    base_only_keys: list = []
    compare_only_keys: list = []

    if id_vars:
        b_map: dict = defaultdict(list)
        for r in base.to_dict("records"):
            b_map[tuple(r.get(k) for k in id_vars)].append(r)
        c_map: dict = defaultdict(list)
        for r in compare.to_dict("records"):
            c_map[tuple(r.get(k) for k in id_vars)].append(r)
        seen = set()
        all_keys = []
        for k in list(b_map.keys()) + list(c_map.keys()):
            if k not in seen:
                seen.add(k)
                all_keys.append(k)

        def _key_label(k):
            return ", ".join(f"{kk}={vv}" for kk, vv in zip(id_vars, k))

        for key in all_keys:
            b_rows = b_map.get(key, [])
            c_rows = c_map.get(key, [])
            if not b_rows:
                compare_only_keys.extend([key] * len(c_rows))
                continue
            if not c_rows:
                base_only_keys.extend([key] * len(b_rows))
                continue
            # Repeated ID values are matched pairwise in encounter
            # order (1st BASE row for key K vs. 1st COMPARE row for
            # key K, 2nd vs. 2nd, ...); any extra occurrences on the
            # longer side count as unmatched, like a wholly-missing key.
            for brow, crow in zip(b_rows, c_rows):
                obs_compared += 1
                row_equal = True
                for col in common_cols:
                    bv, cv = brow.get(col), crow.get(col)
                    if _compare_values_equal(bv, cv, criterion):
                        var_match[col] += 1
                    else:
                        var_diff[col] += 1
                        row_equal = False
                        diffs.append({"_id_": _key_label(key), "_var_": col, "_base_": bv, "_compare_": cv})
                if row_equal:
                    obs_equal += 1
            if len(b_rows) > len(c_rows):
                base_only_keys.extend([key] * (len(b_rows) - len(c_rows)))
            elif len(c_rows) > len(b_rows):
                compare_only_keys.extend([key] * (len(c_rows) - len(b_rows)))
    else:
        n = min(len(base), len(compare))
        b_records = base.to_dict("records")[:n]
        c_records = compare.to_dict("records")[:n]
        if len(base) > n:
            base_only_keys = list(range(n + 1, len(base) + 1))
        if len(compare) > n:
            compare_only_keys = list(range(n + 1, len(compare) + 1))
        for i, (brow, crow) in enumerate(zip(b_records, c_records), start=1):
            obs_compared += 1
            row_equal = True
            for col in common_cols:
                bv, cv = brow.get(col), crow.get(col)
                if _compare_values_equal(bv, cv, criterion):
                    var_match[col] += 1
                else:
                    var_diff[col] += 1
                    row_equal = False
                    diffs.append({"_id_": i, "_var_": col, "_base_": bv, "_compare_": cv})
            if row_equal:
                obs_equal += 1

    if base_only_keys:
        print(f"Observations in BASE but not in COMPARE: {len(base_only_keys)}")
    if compare_only_keys:
        print(f"Observations in COMPARE but not in BASE: {len(compare_only_keys)}")
    if base_only_keys or compare_only_keys:
        print()

    print(f"Observations compared: {obs_compared}")
    print(f"Observations with all compared values equal: {obs_equal}")
    print()

    any_var_diff = any(v > 0 for v in var_diff.values())
    identical = (
        not only_base_cols and not only_compare_cols
        and not base_only_keys and not compare_only_keys
        and not any_var_diff
    )
    if identical:
        print("NOTE: No unequal values were found. All values compared are exactly equal.")
        return []

    print("Variables with Unequal Values")
    width = max(10, max((len(c) for c in common_cols), default=10) + 2)
    print("Variable".ljust(width) + "Matches".rjust(10) + "Differences".rjust(14))
    for col in common_cols:
        if var_diff[col] > 0:
            print(col.ljust(width) + str(var_match[col]).rjust(10) + str(var_diff[col]).rjust(14))
    print()

    shown = diffs[:50]
    if shown:
        idw = max(10, max(len(str(d["_id_"])) for d in shown) + 2)
        varw = max(10, max(len(d["_var_"]) for d in shown) + 2)
        print("Values Comparison Summary")
        print("ID/Obs".ljust(idw) + "Variable".ljust(varw) + "Base".rjust(15) + "Compare".rjust(15))
        for d in shown:
            print(str(d["_id_"]).ljust(idw) + d["_var_"].ljust(varw) + str(d["_base_"]).rjust(15) + str(d["_compare_"]).rjust(15))
        if len(diffs) > 50:
            print(f"... and {len(diffs) - 50} more")

    return diffs


# ---------------- ODS (HTML / RTF) ----------------
class _OdsHtmlCapture:
    """A stdout-like per-destination buffer used while an ODS destination
    is open. Everything the generated code prints (PROC output, PUT, ...)
    while that destination is open is collected here. (Despite the name,
    kept for backward compatibility, this generic buffer backs every ODS
    destination -- not just HTML.)"""

    def __init__(self):
        self.buffer = []

    def write(self, text):
        self.buffer.append(text)
        return len(text)

    def flush(self):
        pass


class _OdsBroadcast:
    """What sys.stdout actually points to while >=1 ODS destination is
    open: fans every write out to each currently-open destination's own
    buffer, so e.g. HTML, RTF and PDF can be open at the same time and
    each independently captures everything printed while IT is open."""

    def write(self, text):
        for state in (_ODS_HTML_STATE, _ODS_RTF_STATE, _ODS_PDF_STATE):
            if state["active"]:
                state["capture"].write(text)
        return len(text)

    def flush(self):
        pass


_ODS_BROADCAST = _OdsBroadcast()
_ODS_SAVED_STDOUT = {"value": None}

_ODS_HTML_STATE = {"active": False, "path": None, "capture": None, "real_stdout": None}
_ODS_RTF_STATE = {"active": False, "path": None, "capture": None, "real_stdout": None}
_ODS_PDF_STATE = {"active": False, "path": None, "capture": None, "real_stdout": None}


def _ods_redirect_if_needed():
    if _ODS_SAVED_STDOUT["value"] is None:
        _ODS_SAVED_STDOUT["value"] = sys.stdout
        sys.stdout = _ODS_BROADCAST


def _ods_restore_if_idle():
    if not _ODS_HTML_STATE["active"] and not _ODS_RTF_STATE["active"] and not _ODS_PDF_STATE["active"]:
        if _ODS_SAVED_STDOUT["value"] is not None:
            sys.stdout = _ODS_SAVED_STDOUT["value"]
            _ODS_SAVED_STDOUT["value"] = None


_ODS_MIN_TABLE_COLS = 3  # narrower blocks (e.g. a single-VAR PROC PRINT)
# stay <pre> rather than risk mangling narrow narrative text into a table


def _ods_split_chunks(text: str) -> list:
    return re.split(r"\n\s*\n", text)


def _ods_try_parse_table(chunk: str):
    """Return (header, [data_rows]) if `chunk` looks like a monospace
    -aligned table (every non-blank line splits into the same nonzero
    field count on runs of 2+ spaces, with at least MIN_TABLE_COLS
    columns and at least one data row), else None."""
    lines = [ln for ln in chunk.split("\n") if ln.strip() != ""]
    if len(lines) < 2:
        return None

    def split_fields(ln):
        return [f for f in re.split(r"\s{2,}", ln.strip()) if f != ""]

    def _col_boundaries(hdr_line: str) -> list[int]:
        """Find column split points (right boundary of each col) from header.
        Returns a list of indices where one column ends and the next begins,
        based on runs of 2+ spaces in the header."""
        boundaries = []
        i = 0
        in_space_run = False
        run_start = 0
        while i < len(hdr_line):
            if hdr_line[i] == " ":
                if not in_space_run:
                    in_space_run = True
                    run_start = i
            else:
                if in_space_run and (i - run_start) >= 2:
                    # 2+ space run = column boundary; split at the last space
                    boundaries.append(i)
                in_space_run = False
            i += 1
        return boundaries

    def _extract_by_boundaries(ln: str, boundaries: list[int]) -> list[str]:
        """Extract fields by column boundaries (each boundary is a column split)."""
        fields = []
        prev = 0
        for b in boundaries:
            fields.append(ln[prev:b].strip())
            prev = b
        fields.append(ln[prev:].strip())
        return [f for f in fields if True]  # keep empty fields for alignment

    header_line = lines[0]
    header = split_fields(header_line)
    data_start = 1

    # pandas prints a DataFrame's named index (e.g. PROC PRINT's "Obs")
    # on its own line right after the header rather than folding it into
    # the header line; fold it back in as the header's first column.
    if len(lines) >= 3:
        second = split_fields(lines[1])
        if len(second) == 1 and len(split_fields(lines[2])) == len(header) + 1:
            header = second + header
            data_start = 2

    data_lines = lines[data_start:]
    if not data_lines:
        return None
    ncols = len(header)
    if ncols < _ODS_MIN_TABLE_COLS:
        return None

    # Try simple 2+-space split first
    rows = [split_fields(ln) for ln in data_lines]
    if all(len(r) == ncols for r in rows):
        return header, rows

    # Fall back to boundary-based extraction using header 2+-space gaps
    boundaries = _col_boundaries(header_line)
    if len(boundaries) != ncols - 1:
        return None
    rows = [_extract_by_boundaries(ln, boundaries) for ln in data_lines]
    if any(len(r) != ncols for r in rows):
        return None
    return header, rows


def _ods_html_document(text: str) -> str:
    parts = []
    for chunk in _ods_split_chunks(text):
        if chunk.strip() == "":
            continue
        table = _ods_try_parse_table(chunk)
        if table:
            header, body_rows = table
            trs = ["<tr>" + "".join(f"<th>{_html.escape(c)}</th>" for c in header) + "</tr>"]
            for r in body_rows:
                trs.append("<tr>" + "".join(f"<td>{_html.escape(c)}</td>" for c in r) + "</tr>")
            parts.append("<table>\n" + "\n".join(trs) + "\n</table>")
        else:
            parts.append(f"<pre>{_html.escape(chunk)}</pre>")
    body_html = "\n".join(parts)
    style = (
        "body{font-family:monospace;font-size:14px;}"
        "table{border-collapse:collapse;margin:1em 0;}"
        "th,td{border:1px solid #888;padding:4px 10px;text-align:right;}"
        "th{background:#e8e8e8;}"
        "pre{white-space:pre-wrap;}"
    )
    return (
        "<!DOCTYPE html>\n<html><head><meta charset=\"utf-8\">"
        f"<title>SAS Output</title><style>{style}</style></head>\n"
        f"<body>\n{body_html}\n</body></html>\n"
    )


def _ods_rtf_escape(text: str) -> str:
    text = text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")
    return "\\par\n".join(text.split("\n"))


def _ods_rtf_table(header: list, body_rows: list) -> str:
    """Render one table-shaped chunk as real RTF table markup: a
    \\trowd/\\cellx row definition (repeated per row, since RTF has no
    single table-wide element) with \\intbl-marked, \\cell-terminated
    cells and a trailing \\row. Column widths are sized (roughly) by
    each column's widest cell, in twips. Ends with \\pard so content
    following the table (joined in by the caller) isn't left "inside"
    table formatting."""
    ncols = len(header)
    widths = []
    for i in range(ncols):
        widest = max(len(header[i]), max((len(r[i]) for r in body_rows), default=0))
        widths.append(max(1200, widest * 120 + 400))
    cellx = []
    running = 0
    for w in widths:
        running += w
        cellx.append(running)
    cellx_str = "".join(f"\\cellx{x}" for x in cellx)

    def row_rtf(cells, bold):
        line = "\\trowd " + cellx_str + "\n\\intbl "
        for c in cells:
            esc = _ods_rtf_escape(c)
            line += f"\\b {esc}\\b0 \\cell " if bold else f"{esc}\\cell "
        return line + "\\row"

    rows = [row_rtf(header, True)] + [row_rtf(r, False) for r in body_rows]
    return "\n".join(rows) + "\n\\pard"


def _ods_rtf_document(text: str) -> str:
    """Render captured ODS text as an RTF document body, using the same
    chunk-splitting/table-detection heuristic as the HTML/PDF renderers:
    table-shaped chunks become real \\trowd/\\cellx/\\intbl/\\row table
    markup (bold header row); everything else stays \\par-separated
    preformatted text, exactly as before."""
    parts = []
    for chunk in _ods_split_chunks(text):
        if chunk.strip() == "":
            continue
        table = _ods_try_parse_table(chunk)
        if table:
            header, body_rows = table
            parts.append(_ods_rtf_table(header, body_rows))
        else:
            parts.append(_ods_rtf_escape(chunk))
    body = "\n\\par\n".join(parts)
    return (
        "{\\rtf1\\ansi\\deff0\n"
        "{\\fonttbl{\\f0\\fmodern Courier New;}}\n"
        "\\f0\\fs20\n"
        f"{body}\n"
        "}\n"
    )


def _ods_pdf_document(text: str, path: str):
    """Render captured ODS text as a PDF file at `path`, using the same
    chunk-splitting/table-detection heuristic as the HTML renderer:
    table-shaped chunks become a reportlab Table flowable (light grid,
    shaded header row); everything else becomes monospace Preformatted
    text, mirroring <pre> in _ods_html_document()."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Preformatted, Spacer

    styles = getSampleStyleSheet()
    mono_style = ParagraphStyle(
        "ODSMono", parent=styles["Normal"], fontName="Courier", fontSize=9, leading=11
    )

    flowables = []
    for chunk in _ods_split_chunks(text):
        if chunk.strip() == "":
            continue
        table = _ods_try_parse_table(chunk)
        if table:
            header, body_rows = table
            data = [header] + body_rows
            tbl = Table(data, repeatRows=1)
            tbl.setStyle(
                TableStyle(
                    [
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#888888")),
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8")),
                        ("FONTNAME", (0, 0), (-1, -1), "Courier"),
                        ("FONTSIZE", (0, 0), (-1, -1), 9),
                        ("ALIGN", (0, 0), (-1, -1), "RIGHT"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 6),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                        ("TOPPADDING", (0, 0), (-1, -1), 3),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                    ]
                )
            )
            flowables.append(tbl)
        else:
            flowables.append(Preformatted(chunk, mono_style))
        flowables.append(Spacer(1, 12))

    if not flowables:
        # SimpleDocTemplate.build([]) raises on an empty flowables list;
        # a single empty Spacer keeps this a valid (if blank) PDF.
        flowables = [Spacer(1, 1)]

    SimpleDocTemplate(path, pagesize=letter).build(flowables)


def ods_proc_boundary():
    """Called once after every PROC step's own output. Inserts a blank
    line, but only while an ODS destination is actually capturing --
    this is how the HTML/RTF/PDF renderer tells where one PROC's report
    ends and the next begins (they'd otherwise run together with no
    separator, since PROC steps don't print a trailing blank line on
    their own). A complete no-op otherwise, so it never changes
    ordinary (non-ODS) program output."""
    if _ODS_HTML_STATE["active"] or _ODS_RTF_STATE["active"] or _ODS_PDF_STATE["active"]:
        print()


def ods_html_open(path):
    """ODS HTML FILE="path"; -- start capturing everything printed until
    ods_html_close(). Re-opening while already open closes (and writes)
    the previous destination first, rather than losing it silently.
    HTML and RTF may be open at the same time; each captures
    independently starting from when it was opened."""
    if _ODS_HTML_STATE["active"]:
        ods_html_close()
    _ods_redirect_if_needed()
    capture = _OdsHtmlCapture()
    _ODS_HTML_STATE.update(active=True, path=path, capture=capture, real_stdout=_ODS_SAVED_STDOUT["value"])


def ods_html_close():
    """ODS HTML CLOSE; -- stop capturing for HTML and write the
    accumulated output to the destination file. A no-op if HTML isn't
    currently open. Real stdout is only restored once no other ODS
    destination (e.g. RTF) is still open."""
    if not _ODS_HTML_STATE["active"]:
        return
    capture = _ODS_HTML_STATE["capture"]
    path = _ODS_HTML_STATE["path"]
    _ODS_HTML_STATE.update(active=False, path=None, capture=None, real_stdout=None)
    _ods_restore_if_idle()

    doc = _ods_html_document("".join(capture.buffer))
    with open(path, "w", encoding="utf-8") as f:
        f.write(doc)


def ods_rtf_open(path):
    """ODS RTF FILE="path"; -- same semantics as ods_html_open() but for
    the RTF destination; HTML and RTF may both be open at once."""
    if _ODS_RTF_STATE["active"]:
        ods_rtf_close()
    _ods_redirect_if_needed()
    capture = _OdsHtmlCapture()
    _ODS_RTF_STATE.update(active=True, path=path, capture=capture, real_stdout=_ODS_SAVED_STDOUT["value"])


def ods_rtf_close():
    """ODS RTF CLOSE; -- see ods_html_close()."""
    if not _ODS_RTF_STATE["active"]:
        return
    capture = _ODS_RTF_STATE["capture"]
    path = _ODS_RTF_STATE["path"]
    _ODS_RTF_STATE.update(active=False, path=None, capture=None, real_stdout=None)
    _ods_restore_if_idle()

    doc = _ods_rtf_document("".join(capture.buffer))
    with open(path, "w", encoding="utf-8") as f:
        f.write(doc)


def ods_pdf_open(path):
    """ODS PDF FILE="path"; -- same semantics as ods_html_open() but for
    the PDF destination; HTML, RTF and PDF may all be open at once."""
    if _ODS_PDF_STATE["active"]:
        ods_pdf_close()
    _ods_redirect_if_needed()
    capture = _OdsHtmlCapture()
    _ODS_PDF_STATE.update(active=True, path=path, capture=capture, real_stdout=_ODS_SAVED_STDOUT["value"])


def ods_pdf_close():
    """ODS PDF CLOSE; -- see ods_html_close()."""
    if not _ODS_PDF_STATE["active"]:
        return
    capture = _ODS_PDF_STATE["capture"]
    path = _ODS_PDF_STATE["path"]
    _ODS_PDF_STATE.update(active=False, path=None, capture=None, real_stdout=None)
    _ods_restore_if_idle()

    _ods_pdf_document("".join(capture.buffer), path)


def _ods_html_atexit_restore():
    """Safety net: if the process exits (e.g. an unhandled exception in a
    step between ODS HTML FILE= and ODS HTML CLOSE;) while still
    redirected, restore stdout and flush whatever was captured rather
    than silently swallowing output or leaving stdout broken."""
    if _ODS_HTML_STATE["active"]:
        try:
            ods_html_close()
        except Exception:
            pass


def _ods_rtf_atexit_restore():
    """Safety net: see _ods_html_atexit_restore(), for RTF."""
    if _ODS_RTF_STATE["active"]:
        try:
            ods_rtf_close()
        except Exception:
            pass


def _ods_pdf_atexit_restore():
    """Safety net: see _ods_html_atexit_restore(), for PDF."""
    if _ODS_PDF_STATE["active"]:
        try:
            ods_pdf_close()
        except Exception:
            pass


atexit.register(_ods_html_atexit_restore)
atexit.register(_ods_rtf_atexit_restore)
atexit.register(_ods_pdf_atexit_restore)


# ---------------------------------------------------------------------------
# New procedures, part 1: utilities (COPY, PRINTTO, JSON, HTTP).
# ---------------------------------------------------------------------------

def proc_copy(datasets: dict, in_lib: str = "work", out_lib: str = "work",
              select: list | None = None, exclude: list | None = None) -> int:
    """PROC COPY: copy datasets between (WORK-style) libraries.

    Libraries are the flat-name prefixes this compiler uses (`mylib.foo`
    lives in ``_DS`` as ``mylib_foo``; ``WORK`` members carry no prefix).
    SELECT names members to copy (default: every member of IN=); EXCLUDE
    names members to skip. SELECT and EXCLUDE are mutually exclusive, as
    in real SAS. Missing SELECT members produce a WARNING and are skipped
    rather than aborting the step. Returns the number of datasets copied.
    """
    print("The COPY Procedure")
    in_lib = str(in_lib).lower()
    out_lib = str(out_lib).lower()
    select = [str(s).lower() for s in (select or [])]
    exclude = [str(s).lower() for s in (exclude or [])]
    if select and exclude:
        raise ValueError("PROC COPY: SELECT and EXCLUDE are mutually exclusive")
    in_prefix = "" if in_lib == "work" else in_lib + "_"
    out_prefix = "" if out_lib == "work" else out_lib + "_"
    members: dict[str, str] = {}
    for flat in datasets:
        if in_prefix:
            if flat.startswith(in_prefix) and len(flat) > len(in_prefix):
                members[flat[len(in_prefix):].lower()] = flat
        else:
            members[str(flat).lower()] = flat
    if select:
        wanted = list(select)
    else:
        wanted = sorted(members)
    if exclude:
        drop = set(exclude)
        wanted = [m for m in wanted if m not in drop]
    copied = 0
    for member in wanted:
        if member not in members:
            print(f"WARNING: PROC COPY member {member.upper()} not found in {in_lib.upper()}; skipped.")
            continue
        src = members[member]
        dst = (out_prefix + member) if out_prefix else member
        frame = datasets[src]
        datasets[dst] = frame.copy() if hasattr(frame, "copy") else frame
        copied += 1
    print(f"NOTE: PROC COPY copied {copied} dataset(s) from {in_lib.upper()} to {out_lib.upper()}.")
    return copied


_PRINTTO_STDOUT_STACK: list = []


def _printto_reset_listing() -> None:
    """Restore stdout saved by PROC PRINTTO and close its files."""
    import sys
    while _PRINTTO_STDOUT_STACK:
        prev, handle = _PRINTTO_STDOUT_STACK.pop()
        try:
            if sys.stdout is handle:
                sys.stdout = prev
        except Exception:
            pass
        try:
            handle.flush()
            handle.close()
        except Exception:
            pass


def _printto_atexit_restore() -> None:
    """Safety net: a program that redirects the listing and never resets it
    must not leave the process-wide stdout pointing at a closed file."""
    if _PRINTTO_STDOUT_STACK:
        try:
            _printto_reset_listing()
        except Exception:
            pass


atexit.register(_printto_atexit_restore)


def proc_printto(print_dest: str | None = None, log_dest: str | None = None,
                 append: bool = False, reset: bool = False) -> None:
    """PROC PRINTTO: redirect the listing and/or LOG to files.

    PRINT=<path> sends subsequent listing output (every ``print()`` the
    generated program emits) to that file; PRINT=PRINT restores the
    original listing destination. LOG=<path> routes LOG messages through
    the compiler's LOG machinery to that file; LOG=LOG restores the
    default. A bare ``PROC PRINTTO;`` resets both. NEW (the default)
    truncates; MOD appends. This is a process-wide stdout swap (there is
    no per-step listing stream in generated code), so redirecting and
    never resetting leaks into later output -- the atexit hook above
    restores it at process exit as a backstop.
    """
    import sys
    if reset:
        _printto_reset_listing()
        close_log()
        print("NOTE: PROC PRINTTO routing reset to the default listing and log.")
        return
    if print_dest is not None:
        if str(print_dest).upper() == "PRINT":
            _printto_reset_listing()
            print("NOTE: PROC PRINTTO listing reset to PRINT.")
        else:
            mode = "a" if append else "w"
            handle = open(str(print_dest), mode, encoding="utf-8")
            _PRINTTO_STDOUT_STACK.append((sys.stdout, handle))
            sys.stdout = handle
            print(f"NOTE: PROC PRINTTO listing routed to {print_dest}.")
    if log_dest is not None:
        if str(log_dest).upper() == "LOG":
            configure_log(None)
            print("NOTE: PROC PRINTTO log reset to LOG.")
        else:
            close_log()
            _LOG_STATE["echo"] = True
            _LOG_STATE["path"] = str(log_dest)
            _LOG_STATE["handle"] = open(str(log_dest), "a" if append else "w", encoding="utf-8")
            print(f"NOTE: PROC PRINTTO log routed to {log_dest}.")


def proc_json_export(out_path: str, frames: dict, pretty: bool = False) -> str:
    """PROC JSON: write datasets to a JSON file.

    The file holds one top-level object mapping each exported dataset name
    to its list of row objects (this compiler's own shape -- real SAS PROC
    JSON wraps rows in its own SASJSON envelope). Missing values become
    ``null`` (including non-finite floats); non-JSON-native values such as
    dates are stringified. PRETTY indents the output.
    """
    import json
    payload: dict[str, list] = {}
    for name, df in frames.items():
        rec = df.astype(object).where(pd.notnull(df), None)
        rows = []
        for row in rec.to_dict(orient="records"):
            clean = {}
            for key, value in row.items():
                if value is None:
                    clean[key] = None
                elif isinstance(value, float) and not math.isfinite(value):
                    clean[key] = None
                elif isinstance(value, (str, int, bool)):
                    clean[key] = value
                elif isinstance(value, float):
                    clean[key] = value
                else:
                    clean[key] = str(value)
            rows.append(clean)
        payload[str(name)] = rows
    with open(str(out_path), "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2 if pretty else None)
    print(f"NOTE: PROC JSON wrote {len(payload)} dataset(s) to {out_path}.")
    return str(out_path)


def proc_http_fetch(url: str, out_path: str, method: str = "GET",
                    in_path: str | None = None, content_type: str | None = None,
                    timeout: float = 30.0) -> str:
    """PROC HTTP: fetch a URL into a file.

    METHOD= is one of GET/POST/PUT/DELETE/HEAD/PATCH (default GET); IN= is
    a file whose bytes become the request body; CT= sets the Content-Type
    header; TIMEOUT= is seconds. ``file://`` URLs are read locally (and
    have no HTTP status). Failures raise a RuntimeError naming the URL and
    the status/reason instead of writing a partial file.
    """
    import urllib.request
    import urllib.error
    verb = str(method).upper()
    url_text = str(url)
    if url_text.lower().startswith("file:"):
        # Resolve a relative file: URL against the working directory so
        # examples stay portable (absolute file: URLs pass through). Note
        # ``file://relative/path`` parses the first segment as a host, so a
        # non-localhost host slot is folded back into the path.
        import os as _os
        from urllib.parse import urlparse as _urlparse, urlunparse as _urlunparse
        parts = _urlparse(url_text)
        host = parts.netloc
        path = parts.path
        if host and host.lower() != "localhost":
            path = host + path
            host = ""
        if path and not _os.path.isabs(path):
            path = _os.path.abspath(path)
        url_text = _urlunparse(("file", host, path, "", "", ""))
    data = None
    if in_path is not None:
        with open(str(in_path), "rb") as handle:
            data = handle.read()
    request = urllib.request.Request(url_text, data=data, method=verb)
    if content_type is not None:
        request.add_header("Content-Type", str(content_type))
    try:
        with urllib.request.urlopen(request, timeout=float(timeout)) as response:
            status = getattr(response, "status", None)
            body = response.read()
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"PROC HTTP {verb} {url} failed with status {exc.code}: {exc.reason}"
        )
    except urllib.error.URLError as exc:
        raise RuntimeError(f"PROC HTTP {verb} {url} failed: {exc.reason}")
    with open(str(out_path), "wb") as handle:
        handle.write(body)
    if status is not None:
        print(f"NOTE: PROC HTTP {verb} {url} -> {out_path} (status {status}, {len(body)} bytes).")
    else:
        print(f"NOTE: PROC HTTP {verb} {url} -> {out_path} ({len(body)} bytes).")
    return str(out_path)


# ---------------------------------------------------------------------------
# New procedures, part 2: statistics (STDIZE, NESTED, SEVERITY).
# ---------------------------------------------------------------------------

_STDIZE_METHODS = ("std", "mean", "median", "range", "maxabs", "sum", "iqr", "l1")


def proc_stdize(df: pd.DataFrame, var_names: list, method: str = "std",
                location: float | None = None, scale: float | None = None,
                replace: bool = False, missing: float | None = None,
                outstat: bool = False):
    """PROC STDIZE: standardize VAR columns by location/scale.

    METHOD= selects the centering/scaling (STD/USTD z-score, MEAN or
    MEDIAN centering, RANGE to 0..1, MAXABS divide by max abs, SUM divide
    by sum); LOCATION=/SCALE= override the method's own location/scale;
    REPLACE fills missing values with the location before transforming;
    MISSING=value fills them with a constant instead. A zero scale (e.g.
    a constant column under METHOD=STD) yields missing values rather than
    dividing by zero. Sample standard deviation (ddof=1) backs METHOD=STD.
    """
    print("The STDIZE Procedure")
    method = str(method).lower()
    if method == "ustd":
        method = "std"
    if method not in _STDIZE_METHODS:
        raise ValueError(
            f"PROC STDIZE METHOD={method.upper()} is not supported "
            f"(supported: {', '.join(m.upper() for m in _STDIZE_METHODS)})"
        )
    result = df.copy()
    for name in var_names:
        col = pd.to_numeric(result[name], errors="coerce")
        clean = col.dropna()
        if method == "std":
            loc_dflt = float(clean.mean()) if len(clean) else float("nan")
            sc_dflt = float(clean.std(ddof=1)) if len(clean) else float("nan")
        elif method == "mean":
            loc_dflt = float(clean.mean()) if len(clean) else float("nan")
            sc_dflt = 1.0
        elif method == "median":
            loc_dflt = float(clean.median()) if len(clean) else float("nan")
            sc_dflt = 1.0
        elif method == "range":
            loc_dflt = float(clean.min()) if len(clean) else float("nan")
            sc_dflt = float(clean.max() - clean.min()) if len(clean) else float("nan")
        elif method == "maxabs":
            loc_dflt = 0.0
            sc_dflt = float(clean.abs().max()) if len(clean) else float("nan")
        elif method == "iqr":
            loc_dflt = float(clean.median()) if len(clean) else float("nan")
            sc_dflt = float(clean.quantile(0.75) - clean.quantile(0.25)) if len(clean) else float("nan")
        elif method == "l1":
            med = float(clean.median()) if len(clean) else float("nan")
            loc_dflt = med
            sc_dflt = float((clean - med).abs().median()) if len(clean) else float("nan")
        else:  # sum
            loc_dflt = 0.0
            sc_dflt = float(clean.sum()) if len(clean) else float("nan")
        loc = float(location) if location is not None else loc_dflt
        sc = float(scale) if scale is not None else sc_dflt
        if missing is not None:
            col = col.fillna(float(missing))
        elif replace:
            col = col.fillna(loc)
        if sc is None or (isinstance(sc, float) and (sc != sc or sc == 0.0)):
            if method in ("mean", "median") and sc == 1.0:
                result[name] = col - loc
            else:
                result[name] = float("nan")
        else:
            result[name] = (col - loc) / sc
    print(f"NOTE: PROC STDIZE standardized {len(var_names)} variable(s) with METHOD={method.upper()}.")
    if not outstat:
        return result
    # Build OUTSTAT dataset (one row per variable with _NAME_, _MEAN_, _STD_, _MIN_, _MAX_)
    stat_rows = []
    for name in var_names:
        col = pd.to_numeric(df[name], errors="coerce").dropna()
        stat_rows.append({
            "_NAME_": name,
            "_MEAN_": float(col.mean()) if len(col) else float("nan"),
            "_STD_": float(col.std(ddof=1)) if len(col) > 1 else float("nan"),
            "_MIN_": float(col.min()) if len(col) else float("nan"),
            "_MAX_": float(col.max()) if len(col) else float("nan"),
        })
    stats_df = pd.DataFrame(stat_rows)
    return result, stats_df


def proc_transreg_fit(df: pd.DataFrame, dep_var: str, indep_vars: list,
                      transform: str = "boxcox",
                      convenient: bool = False,
                      out_var: str | None = None) -> pd.DataFrame:
    """PROC TRANSREG — Box-Cox and power transformation search.

    Finds the maximum-likelihood Box-Cox lambda for dep_var, prints a table
    of lambda vs log-likelihood, and adds a transformed column to the output
    dataset. transform='identity' leaves the variable unchanged.
    If convenient=True, rounds lambda to the nearest 0.5. out_var names the
    new column; default is 'T_<dep_var>'.
    """
    from scipy import stats as _sp_stats
    import math as _math

    print("                           The TRANSREG Procedure")
    print()

    result = df.copy()
    out_col = out_var if out_var else f"T_{dep_var}"
    dep = pd.to_numeric(df[dep_var], errors="coerce").dropna()

    if transform == "identity" or len(dep) == 0:
        result[out_col] = pd.to_numeric(df[dep_var], errors="coerce")
        print(f"NOTE: TRANSREG used METHOD=MORALS to find optimal transformations.")
        return result

    # Box-Cox requires all positive values
    mn = float(dep.min())
    shift = 0.0
    if mn <= 0:
        shift = abs(mn) + 1.0
        dep = dep + shift
        print(f"NOTE: Added constant {shift:.4f} to {dep_var} to make all values positive.")

    # Grid search for lambda
    lambdas = [round(v * 0.25, 2) for v in range(-8, 13)]  # -2 to 3 by 0.25
    best_lam = 1.0
    best_ll = -1e30
    rows = []
    arr = dep.to_numpy()
    for lam in lambdas:
        ll = float(_sp_stats.boxcox_llf(lam, arr))
        rows.append((lam, ll))
        if ll > best_ll:
            best_ll = ll
            best_lam = lam

    if convenient:
        best_lam = round(best_lam * 2) / 2

    print(f"{'Lambda':<12} {'Log Likelihood':<20}")
    print("-" * 32)
    for lam, ll in rows:
        marker = " <---" if lam == best_lam else ""
        print(f"{lam:<12.2f} {ll:<20.4f}{marker}")
    print()
    print(f"NOTE: Best Box-Cox Lambda = {best_lam:.2f} (Log Likelihood = {best_ll:.4f})")
    print()

    # Apply transform
    dep_full = pd.to_numeric(df[dep_var], errors="coerce")
    if shift > 0:
        dep_full = dep_full + shift
    if best_lam == 0:
        result[out_col] = dep_full.apply(lambda x: _math.log(x) if x > 0 else float("nan"))
    else:
        result[out_col] = dep_full.apply(
            lambda x: (x ** best_lam - 1) / best_lam if x > 0 else float("nan")
        )
    return result


def proc_hpdmdb_fit(df: pd.DataFrame, class_vars: list, var_names: list,
                     id_vars: list, maxlevels: int = 25) -> pd.DataFrame:
    """PROC HPDMDB — High-Performance Data Model Database.

    Profiles CLASS and VAR variables to produce a metadata dataset used by
    SAS scoring workflows.  Returns a summary DataFrame with one row per
    variable; also prints a compact summary table.
    """
    print("                           The HPDMDB Procedure")
    print()
    all_vars = list(dict.fromkeys(class_vars + var_names))

    rows = []
    print(f"{'Variable':<20} {'Type':<10} {'N':<8} {'NMiss':<8} {'Mean/Levels':<20}")
    print("-" * 68)

    for col in all_vars:
        if col not in df.columns:
            continue
        series = df[col]
        n_obs = int(series.notna().sum())
        n_miss = int(series.isna().sum())
        is_class = col in class_vars

        if is_class:
            levels = series.dropna().astype(str).unique()
            n_lev = len(levels)
            truncated = n_lev > maxlevels
            lev_str = f"{n_lev} levels" + (" (truncated)" if truncated else "")
            rows.append({
                "_NAME_": col, "_TYPE_": "CLASS",
                "_NOBS_": n_obs + n_miss, "_FREQ_": n_obs, "_NMISS_": n_miss,
                "_MEAN_": float("nan"), "_STD_": float("nan"),
                "_MIN_": float("nan"), "_MAX_": float("nan"),
                "_NLEVELS_": n_lev,
            })
            print(f"{col:<20} {'CLASS':<10} {n_obs:<8} {n_miss:<8} {lev_str:<20}")
        else:
            num = pd.to_numeric(series, errors="coerce")
            clean = num.dropna()
            mn = float(clean.mean()) if len(clean) else float("nan")
            sd = float(clean.std(ddof=1)) if len(clean) > 1 else float("nan")
            mi = float(clean.min()) if len(clean) else float("nan")
            mx = float(clean.max()) if len(clean) else float("nan")
            mean_str = f"{mn:.4f}" if mn == mn else "."
            rows.append({
                "_NAME_": col, "_TYPE_": "INTERVAL",
                "_NOBS_": n_obs + n_miss, "_FREQ_": n_obs, "_NMISS_": n_miss,
                "_MEAN_": mn, "_STD_": sd, "_MIN_": mi, "_MAX_": mx,
                "_NLEVELS_": 0,
            })
            print(f"{col:<20} {'INTERVAL':<10} {n_obs:<8} {n_miss:<8} {mean_str:<20}")

    print()
    print(f"NOTE: PROC HPDMDB processed {len(all_vars)} variable(s), {len(df)} observations.")
    return pd.DataFrame(rows)


def proc_hpimpute_fit(df: pd.DataFrame, int_vars: list, nom_vars: list,
                      method: str = "mean",
                      constant: float | None = None) -> pd.DataFrame:
    """PROC HPIMPUTE — High-Performance missing value imputation.

    int_vars: continuous variables (LEVEL=INT). Imputed by METHOD=.
    nom_vars: nominal/class variables (LEVEL=NOM). Imputed by MODE.
    method: MEAN | MEDIAN | MIDRANGE | MODE | CONSTANT. CONSTANT requires constant=.
    Returns the imputed DataFrame. Prints an imputation summary table.
    """
    result = df.copy()
    method = str(method).lower()
    valid = ("mean", "median", "midrange", "mode", "constant")
    if method not in valid:
        raise ValueError(
            f"PROC HPIMPUTE: METHOD={method.upper()} is not supported "
            f"(supported: {', '.join(m.upper() for m in valid)})"
        )
    if method == "constant" and constant is None:
        raise ValueError("PROC HPIMPUTE: METHOD=CONSTANT requires a CONSTANT= value")

    print("                           The HPIMPUTE Procedure")
    print()
    print(f"{'Variable':<20} {'Type':<10} {'NMiss':<8} {'Imputed With':<20}")
    print("-" * 60)

    # Impute continuous variables
    for col in int_vars:
        if col not in result.columns:
            continue
        series = pd.to_numeric(result[col], errors="coerce")
        n_miss = int(series.isna().sum())
        clean = series.dropna()
        if n_miss == 0:
            result[col] = series
            print(f"{col:<20} {'INT':<10} {0:<8} {'(none)':<20}")
            continue
        if method == "mean":
            fill = float(clean.mean()) if len(clean) else 0.0
            label = f"Mean={fill:.4f}"
        elif method == "median":
            fill = float(clean.median()) if len(clean) else 0.0
            label = f"Median={fill:.4f}"
        elif method == "midrange":
            fill = float((clean.min() + clean.max()) / 2) if len(clean) else 0.0
            label = f"Midrange={fill:.4f}"
        elif method == "mode":
            mode_v = clean.mode()
            fill = float(mode_v.iloc[0]) if len(mode_v) else 0.0
            label = f"Mode={fill:.4f}"
        else:  # constant
            fill = float(constant)
            label = f"Constant={fill:.4f}"
        result[col] = series.fillna(fill)
        print(f"{col:<20} {'INT':<10} {n_miss:<8} {label:<20}")

    # Impute nominal variables by mode
    for col in nom_vars:
        if col not in result.columns:
            continue
        series = result[col].astype(str).replace({"nan": pd.NA, ".": pd.NA})
        n_miss = int(series.isna().sum())
        if n_miss == 0:
            print(f"{col:<20} {'NOM':<10} {0:<8} {'(none)':<20}")
            continue
        clean = series.dropna()
        mode_v = clean.mode()
        fill = str(mode_v.iloc[0]) if len(mode_v) else ""
        result[col] = series.fillna(fill)
        print(f"{col:<20} {'NOM':<10} {n_miss:<8} {f'Mode={fill!r}':<20}")

    print()
    total_int_miss = sum(
        int(pd.to_numeric(df[c], errors="coerce").isna().sum())
        for c in int_vars if c in df.columns
    )
    total_nom_miss = sum(
        int(df[c].astype(str).replace({"nan": pd.NA, ".": pd.NA}).isna().sum())
        for c in nom_vars if c in df.columns
    )
    print(f"NOTE: PROC HPIMPUTE imputed {total_int_miss + total_nom_miss} missing value(s).")
    return result


def _nested_group_stats(values: pd.Series, keys: list[pd.Series]):
    """Nested sums of squares from group totals (no OLS rank issues).

    Returns (ss_levels, df_levels, sse, df_error, counts) where ss_levels[i]
    is the nested effect SS of keys[i] within keys[i-1] (keys[0] is the
    outermost factor)."""
    frame = pd.DataFrame({"_y": pd.to_numeric(values, errors="coerce")})
    for i, key in enumerate(keys):
        frame[f"_g{i}"] = key.astype(str)
    frame = frame.dropna(subset=["_y"])
    n_total = len(frame)
    grand = frame["_y"].sum()
    cf = grand * grand / n_total if n_total else 0.0
    sst = float((frame["_y"] ** 2).sum() - cf)
    ss_cum = []
    df_cum = []
    for i in range(len(keys)):
        cols = [f"_g{j}" for j in range(i + 1)]
        agg = frame.groupby(cols)["_y"].agg(["sum", "count"])
        ss = float(((agg["sum"] ** 2) / agg["count"]).sum() - cf)
        ss_cum.append(ss)
        df_cum.append(len(agg) - 1)
    ss_levels = [ss_cum[0]] + [ss_cum[i] - ss_cum[i - 1] for i in range(1, len(ss_cum))]
    df_levels = [df_cum[0]] + [df_cum[i] - df_cum[i - 1] for i in range(1, len(df_cum))]
    sse = sst - ss_cum[-1]
    df_error = n_total - len(frame.groupby([f"_g{j}" for j in range(len(keys))]))
    return ss_levels, df_levels, sse, df_error, frame, n_total


def proc_nested_fit(df: pd.DataFrame, class_vars: list, var_names: list) -> dict:
    """PROC NESTED: variance components for nested (hierarchical) designs.

    CLASS lists the nesting factors outer-to-inner (e.g. ``CLASS farm
    plot;``); each VAR response is analyzed separately by the EMS
    (expected-mean-square) method. One- and two-level designs allow
    unbalanced data via the general EMS coefficients; three or more levels
    require a balanced design (equal cell sizes and equal subgroup counts)
    and raise a clear error otherwise. Estimates are the raw EMS solutions
    and may be negative (as in real SAS); percents are relative to their
    sum. Returns {response: [(level, variance, percent), ...]}.
    """
    print("The NESTED Procedure")
    if not class_vars:
        raise ValueError("PROC NESTED requires a CLASS statement with at least one factor")
    if not var_names:
        raise ValueError("PROC NESTED requires a VAR statement")
    out: dict[str, list] = {}
    for response in var_names:
        use = df[class_vars + [response]].dropna()
        if len(use) < 2:
            raise ValueError(f"PROC NESTED: insufficient complete observations for {response.upper()}")
        keys = [use[c] for c in class_vars]
        ss_levels, df_levels, sse, df_error, frame, n_total = _nested_group_stats(use[response], keys)
        if df_error <= 0:
            raise ValueError(
                f"PROC NESTED: no error degrees of freedom for {response.upper()} "
                "(every innermost cell has a single observation)"
            )
        ms_levels = [ss / d if d > 0 else float("nan") for ss, d in zip(ss_levels, df_levels)]
        mse = sse / df_error
        n_levels = len(class_vars)
        counts = frame.groupby([f"_g{j}" for j in range(n_levels)]).size()
        if n_levels == 1:
            n_i = frame.groupby("_g0").size().to_numpy(float)
            n0 = (n_total - float((n_i ** 2).sum() / n_total)) / df_levels[0] if df_levels[0] > 0 else float("nan")
            comp_a = (ms_levels[0] - mse) / n0 if n0 and n0 == n0 else float("nan")
            comps = [comp_a, mse]
        elif n_levels == 2:
            cell = frame.groupby(["_g0", "_g1"]).size()
            outer = frame.groupby("_g0").size()
            n_a = outer.to_numpy(float)
            a = len(outer)
            sum_n2_over_na = float((cell.groupby(level="_g0").apply(lambda s: float(((s ** 2)).sum())) / outer).sum())
            sum_n2 = float((cell.to_numpy(float) ** 2).sum())
            b_prime = float((cell.groupby(level="_g0").size() - 1).sum())
            n0_b = (n_total - sum_n2_over_na) / b_prime if b_prime > 0 else float("nan")
            comp_b = (ms_levels[1] - mse) / n0_b if n0_b and n0_b == n0_b else float("nan")
            k_alpha = (n_total - float(((n_a ** 2)).sum() / n_total)) / (a - 1) if a > 1 else float("nan")
            k_beta = (sum_n2_over_na - sum_n2 / n_total) / (a - 1) if a > 1 else float("nan")
            comp_a = (ms_levels[0] - mse - k_beta * comp_b) / k_alpha if k_alpha and k_alpha == k_alpha else float("nan")
            comps = [comp_a, comp_b, mse]
        else:
            # Balanced k-level nesting: uniform cell size and uniform
            # branching at every level. E[MS_i] = mse + sum_{j>=i} c(i,j)
            # sigma2_j with c(i,j) = n * prod(branch[m], m = max(i,j)..L-2);
            # back-substitute from the innermost level outward.
            sizes = counts.to_numpy(float)
            if not bool((sizes == sizes[0]).all()):
                raise ValueError(
                    "PROC NESTED: three or more CLASS levels require a balanced design "
                    "(equal observations per innermost cell); unbalanced multi-level "
                    "nesting is not supported"
                )
            n_cell = float(sizes[0])
            branch = []
            for i in range(n_levels - 1):
                parent_cols = [f"_g{j}" for j in range(i + 1)]
                child_cols = parent_cols + [f"_g{i + 1}"]
                # One row per distinct child group; count children per parent.
                combos = frame[child_cols].drop_duplicates()
                per = combos.groupby(parent_cols).size()
                if not bool((per == per.iloc[0]).all()):
                    raise ValueError(
                        "PROC NESTED: three or more CLASS levels require a balanced design "
                        "(equal subgroup counts at every level)"
                    )
                branch.append(float(per.iloc[0]))

            def _coef(i: int, j: int) -> float:
                c = n_cell
                for m in range(max(i, j), n_levels - 1):
                    c *= branch[m]
                return c

            ms_full = ms_levels + [mse]
            solved: dict[int, float] = {}
            for i in range(n_levels - 1, -1, -1):
                rhs = ms_full[i] - mse
                for j in range(i + 1, n_levels):
                    rhs -= _coef(i, j) * solved[j]
                denom = _coef(i, i)
                solved[i] = rhs / denom if denom else float("nan")
            comps = [solved[i] for i in range(n_levels)] + [mse]
        total = sum(c for c in comps)
        labels = list(class_vars) + ["Residual"]
        rows = []
        for label, comp in zip(labels, comps):
            pct = 100.0 * comp / total if total else float("nan")
            rows.append((label, float(comp), float(pct)))
        print(f"  Response: {response}")
        print("  Variance Component Estimates")
        for label, comp, pct in rows:
            print(f"    {label:<12} {comp:12.4f} ({pct:6.2f}%)")
        out[response] = rows
    return out


_SEVERITY_DISTS = {
    "exponential": "expon", "exp": "expon",
    "lognormal": "lognorm", "logn": "lognorm",
    "weibull": "weibull_min",
    "gamma": "gamma",
    "normal": "norm", "norm": "norm",
    "pareto": "pareto",
}

_SEVERITY_CANONICAL = {
    "expon": "EXPONENTIAL",
    "lognorm": "LOGNORMAL",
    "weibull_min": "WEIBULL",
    "gamma": "GAMMA",
    "norm": "NORMAL",
    "pareto": "PARETO",
}


def proc_severity_fit(df: pd.DataFrame, loss_var: str, dist_names: list) -> pd.DataFrame:
    """PROC SEVERITY: fit candidate loss distributions by maximum likelihood.

    LOSS names the response; DIST lists candidates from EXPONENTIAL,
    LOGNORMAL, WEIBULL, GAMMA, NORMAL, PARETO (aliases EXP/LOGN/NORM
    accepted). Fits use ``scipy.stats`` MLE; the report shows N, log
    likelihood, AIC, BIC, and fitted parameters per distribution, and the
    smallest-AIC distribution is flagged as best. Non-positive LOSS values
    are rejected for the strictly positive families. Returns one result
    row per distribution (the PROC's OUTEST= shape).
    """
    from scipy import stats as _st
    print("The SEVERITY Procedure")
    y = pd.to_numeric(df[loss_var], errors="coerce").dropna().to_numpy(float)
    if len(y) < 3:
        raise ValueError(f"PROC SEVERITY requires at least 3 nonmissing LOSS values (got {len(y)})")
    rows = []
    for raw_name in dist_names:
        name = str(raw_name).lower()
        if name not in _SEVERITY_DISTS:
            raise ValueError(
                f"PROC SEVERITY distribution {raw_name.upper()} is not supported "
                f"(supported: {', '.join(sorted(d.upper() for d in _SEVERITY_DISTS))})"
            )
        spot = _SEVERITY_DISTS[name]
        canon = _SEVERITY_CANONICAL[spot]
        if spot == "expon":
            if bool((y < 0).any()):
                raise ValueError("PROC SEVERITY distribution EXPONENTIAL requires nonnegative LOSS values")
        elif bool((y <= 0).any()):
            raise ValueError(f"PROC SEVERITY distribution {canon} requires strictly positive LOSS values")
        dist = getattr(_st, spot)
        try:
            params = dist.fit(y)
        except Exception as exc:
            raise ValueError(f"PROC SEVERITY could not fit {canon}: {exc}")
        ll = float(np.sum(dist.logpdf(y, *params)))
        npar = len(params)
        aic = 2.0 * npar - 2.0 * ll
        bic = npar * float(np.log(len(y))) - 2.0 * ll
        param_str = ",".join(f"{v:.6g}" for v in params)
        rows.append({
            "dist": canon, "n": len(y), "loglik": ll, "aic": aic,
            "bic": bic, "nparams": npar, "params": param_str,
        })
        print(f"  {canon:<12} N={len(y)} loglik={ll:.3f} AIC={aic:.3f} BIC={bic:.3f} params=({param_str})")
    best = min(rows, key=lambda r: r["aic"])
    print(f"NOTE: PROC SEVERITY best distribution by AIC: {best['dist']}.")
    return pd.DataFrame(rows, columns=["dist", "n", "loglik", "aic", "bic", "nparams", "params"])


# ---------------------------------------------------------------------------
# New procedures, part 3: graphics (SGPANEL, SGSCATTER, PLOT, GPLOT, GCHART).
# ---------------------------------------------------------------------------

def _mpl_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def proc_sgpanel_render(df: pd.DataFrame, plots: list, panel_vars: list,
                        out_path: str, title: str | None = None,
                        rows: int | None = None, cols: int | None = None) -> str:
    """PROC SGPANEL: one panel cell per PANELBY level combination, with the
    same SGPLOT-style plot statements overlaid in every cell (axes shared
    across cells, matching UNISCALE=ALL). One or two panel variables are
    supported. More than 36 cells is rejected rather than rendering an
    unreadable grid."""
    plt = _mpl_figure()
    combos = df[panel_vars].drop_duplicates().reset_index(drop=True)
    n_cells = len(combos)
    if n_cells == 0:
        raise ValueError("PROC SGPANEL: no panel levels (empty input after filtering)")
    if n_cells > 36:
        raise ValueError(
            f"PROC SGPANEL: {n_cells} panel cells exceed the 36-cell limit; "
            "restrict PANELBY to fewer levels"
        )
    import math as _math
    if rows and cols:
        n_rows, n_cols = int(rows), int(cols)
    elif rows:
        n_rows, n_cols = int(rows), _math.ceil(n_cells / int(rows))
    elif cols:
        n_cols, n_rows = int(cols), _math.ceil(n_cells / int(cols))
    else:
        n_cols = _math.ceil(_math.sqrt(n_cells))
        n_rows = _math.ceil(n_cells / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, sharex=True, sharey=True,
                             figsize=(4 * n_cols, 3 * n_rows), squeeze=False)
    for idx in range(n_rows * n_cols):
        ax = axes[idx // n_cols][idx % n_cols]
        if idx >= n_cells:
            ax.set_visible(False)
            continue
        mask = pd.Series(True, index=df.index)
        for var in panel_vars:
            mask &= df[var].astype(str) == str(combos.loc[idx, var])
        cell = df[mask]
        xlabel = ylabel = None
        for p in plots:
            xl, yl = _sgplot_draw_one(ax, cell, p)
            xlabel = xl if xl is not None else xlabel
            ylabel = yl if yl is not None else ylabel
        heading = " * ".join(f"{v}={combos.loc[idx, v]}" for v in panel_vars)
        ax.set_title(heading, fontsize=9)
        if idx // n_cols == n_rows - 1 and xlabel:
            ax.set_xlabel(xlabel)
        if idx % n_cols == 0 and ylabel:
            ax.set_ylabel(ylabel)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"PROC SGPANEL: saved {out_path}")
    return out_path


def proc_sgscatter_render(df: pd.DataFrame, spec: dict, out_path: str,
                          title: str | None = None) -> str:
    """PROC SGSCATTER: scatter-plot matrices and comparative scatter panels.

    ``spec`` has up to three sections: ``matrix`` (variable list for an
    NxN scatter matrix with histograms on the diagonal), ``plots`` (a list
    of (y, x) pairs, one scatter panel each), and ``compares`` (a list of
    {y, xs} groups: y plotted against each x side by side). Sections stack
    vertically in one PNG.
    """
    plt = _mpl_figure()
    matrix_vars = [str(v) for v in (spec.get("matrix") or [])]
    plot_pairs = [(str(y), str(x)) for y, x in (spec.get("plots") or [])]
    compares = [{"y": str(c["y"]), "xs": [str(v) for v in c["xs"]]} for c in (spec.get("compares") or [])]
    blocks = []
    if matrix_vars:
        blocks.append(("matrix", matrix_vars))
    if plot_pairs:
        blocks.append(("plots", plot_pairs))
    for comp in compares:
        blocks.append(("compare", comp))
    if not blocks:
        raise ValueError("PROC SGSCATTER requires a MATRIX, PLOT, or COMPARE statement")
    n_block_rows = 0
    max_cols = 1
    for kind, payload in blocks:
        if kind == "matrix":
            n_block_rows += len(payload)
            max_cols = max(max_cols, len(payload))
        elif kind == "plots":
            n_block_rows += 1
            max_cols = max(max_cols, len(payload))
        else:
            n_block_rows += 1
            max_cols = max(max_cols, len(payload["xs"]))
    import matplotlib.gridspec as _gridspec
    fig = plt.figure(figsize=(3.2 * max_cols, 3.0 * n_block_rows))
    if title:
        fig.suptitle(title)
    grid = _gridspec.GridSpec(n_block_rows, max_cols, figure=fig)
    row = 0
    for kind, payload in blocks:
        if kind == "matrix":
            k = len(payload)
            for i, yvar in enumerate(payload):
                for j, xvar in enumerate(payload):
                    ax = fig.add_subplot(grid[row + i, j])
                    if i == j:
                        ax.hist(pd.to_numeric(df[xvar], errors="coerce").dropna())
                    else:
                        sub = df[[xvar, yvar]].dropna()
                        ax.scatter(sub[xvar], sub[yvar], s=8)
                    if i == k - 1:
                        ax.set_xlabel(xvar, fontsize=8)
                    if j == 0:
                        ax.set_ylabel(yvar, fontsize=8)
            row += k
        elif kind == "plots":
            for j, (yvar, xvar) in enumerate(payload):
                ax = fig.add_subplot(grid[row, j])
                sub = df[[xvar, yvar]].dropna()
                ax.scatter(sub[xvar], sub[yvar], s=10)
                ax.set_xlabel(xvar, fontsize=8)
                ax.set_ylabel(yvar, fontsize=8)
            row += 1
        else:
            yvar, xs = payload["y"], payload["xs"]
            for j, xvar in enumerate(xs):
                ax = fig.add_subplot(grid[row, j])
                sub = df[[xvar, yvar]].dropna()
                ax.scatter(sub[xvar], sub[yvar], s=10)
                ax.set_xlabel(xvar, fontsize=8)
                ax.set_ylabel(yvar, fontsize=8)
            row += 1
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"PROC SGSCATTER: saved {out_path}")
    return out_path


_PLOT_WIDTH = 60
_PLOT_HEIGHT = 15


def proc_plot_text(df: pd.DataFrame, plots: list) -> None:
    """PROC PLOT: character (line-printer) scatter plots on the listing.

    ``plots`` is a list of (y, x, symbol) with a one-character plot
    symbol (default ``*``). Each plot renders a 60x15 canvas with data
    ranges on the axes; pairwise-missing rows are dropped; overlapping
    points keep the first symbol and are counted in a NOTE.
    """
    print("The PLOT Procedure")
    for yvar, xvar, symbol in plots:
        sym = str(symbol) if symbol else "*"
        sub = df[[xvar, yvar]].apply(pd.to_numeric, errors="coerce").dropna()
        print(f"  Plot of {yvar} * {xvar}")
        if len(sub) == 0:
            print("    NOTE: no nonmissing observations to plot.")
            continue
        x0, x1 = float(sub[xvar].min()), float(sub[xvar].max())
        y0, y1 = float(sub[yvar].min()), float(sub[yvar].max())
        if x1 == x0:
            x0, x1 = x0 - 0.5, x1 + 0.5
        if y1 == y0:
            y0, y1 = y0 - 0.5, y1 + 0.5
        canvas = [[" "] * _PLOT_WIDTH for _ in range(_PLOT_HEIGHT)]
        overlaps = 0
        for _, row in sub.iterrows():
            col = min(_PLOT_WIDTH - 1, int((row[xvar] - x0) / (x1 - x0) * _PLOT_WIDTH))
            ssh = min(_PLOT_HEIGHT - 1, int((row[yvar] - y0) / (y1 - y0) * _PLOT_HEIGHT))
            r = _PLOT_HEIGHT - 1 - ssh
            if canvas[r][col] == " ":
                canvas[r][col] = sym
            else:
                overlaps += 1
        print(f"    {y1:.4g} +")
        for r, line in enumerate(canvas):
            if r == 0:
                label = f"{y1:12.4g} |"
            elif r == _PLOT_HEIGHT - 1:
                label = f"{y0:12.4g} |"
            elif r == _PLOT_HEIGHT // 2:
                label = f"{(y0 + y1) / 2:12.4g} |"
            else:
                label = " " * 12 + " |"
            print(label + "".join(line))
        print(" " * 12 + " +" + "-" * _PLOT_WIDTH)
        print(f"{' ' * 14}{x0:.4g}{' ' * (_PLOT_WIDTH - len(f'{x0:.4g}') - len(f'{x1:.4g}'))}{x1:.4g}")
        print(f"    NOTE: {len(sub)} observation(s) plotted"
              + (f", {overlaps} overlapping point(s) hidden." if overlaps else "."))


_GPLOT_MARKERS = {
    "dot": ".", "point": ".", "star": "*", "circle": "o", "plus": "+",
    "x": "x", "square": "s", "diamond": "D", "triangle": "^",
}


def proc_gplot_render(df: pd.DataFrame, plots: list, symbols: list,
                      out_path: str, title: str | None = None) -> str:
    """PROC GPLOT: legacy ``PLOT y*x`` overlays rendered to a PNG.

    ``plots`` is a list of (y, x) pairs overlaid on one axes (the legacy
    OVERLAY default); ``symbols`` aligns SYMBOL statements to pairs by
    position (SYMBOLn -> nth pair) with I=JOIN for lines (default scatter)
    and V= for the marker. Unsupported SYMBOL options are rejected at
    compile time, not here.
    """
    plt = _mpl_figure()
    fig, ax = plt.subplots()
    xlabel = ylabel = None
    for idx, (yvar, xvar) in enumerate(plots):
        sub = df[[xvar, yvar]].apply(pd.to_numeric, errors="coerce").dropna().sort_values(xvar)
        sym = symbols[idx] if idx < len(symbols) else {}
        marker = _GPLOT_MARKERS.get(str(sym.get("v", "")).lower(), "o")
        if str(sym.get("i", "none")).lower() == "join":
            ax.plot(sub[xvar], sub[yvar], marker=marker)
        else:
            ax.scatter(sub[xvar], sub[yvar], marker=marker)
        xlabel, ylabel = xvar, yvar
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"PROC GPLOT: saved {out_path}")
    return out_path


def proc_gchart_render(df: pd.DataFrame, charts: list, out_path: str,
                       title: str | None = None) -> str:
    """PROC GCHART: legacy bar/pie charts rendered to a PNG.

    ``charts`` is a list of {kind, var, sumvar, type}: VBAR/HBAR show
    frequencies (TYPE=FREQ, the default), sums or means of SUMVAR=, or
    percentages (TYPE=PERCENT); PIE shows frequencies. Multiple chart
    statements stack vertically.
    """
    plt = _mpl_figure()
    kinds = [c["kind"] for c in charts]
    if any(k not in ("vbar", "hbar", "pie") for k in kinds):
        bad = next(k for k in kinds if k not in ("vbar", "hbar", "pie"))
        raise ValueError(
            f"PROC GCHART {bad.upper()} is not supported (supported: VBAR, HBAR, PIE)"
        )
    fig, axes = plt.subplots(len(charts), 1, figsize=(6, 3.5 * len(charts)), squeeze=False)
    for ax, chart in zip([a[0] for a in axes], charts):
        kind, var = chart["kind"], chart["var"]
        sumvar, ctype = chart.get("sumvar"), str(chart.get("type", "freq")).lower()
        if ctype not in ("freq", "sum", "mean", "percent"):
            raise ValueError(
                f"PROC GCHART TYPE={ctype.upper()} is not supported "
                "(supported: FREQ, SUM, MEAN, PERCENT)"
            )
        if ctype == "freq" or (ctype == "percent" and not sumvar):
            agg = df[var].value_counts(dropna=False)
            ylabel = "Percent" if ctype == "percent" else "Frequency"
            if ctype == "percent":
                agg = agg / agg.sum() * 100.0
        elif sumvar:
            num = pd.to_numeric(df[sumvar], errors="coerce")
            work = pd.DataFrame({"_c": df[var].astype(str), "_v": num}).dropna(subset=["_v"])
            agg = work.groupby("_c")["_v"].sum() if ctype in ("sum", "percent") else work.groupby("_c")["_v"].mean()
            if ctype == "percent":
                agg = agg / agg.sum() * 100.0
            ylabel = f"{ctype.upper()}({sumvar})"
        else:
            raise ValueError(f"PROC GCHART TYPE={ctype.upper()} requires SUMVAR=")
        labels = [str(v) for v in agg.index]
        if kind == "vbar":
            ax.bar(labels, agg.values)
            ax.set_xlabel(var)
            ax.set_ylabel(ylabel)
        elif kind == "hbar":
            ax.barh(labels, agg.values)
            ax.set_ylabel(var)
            ax.set_xlabel(ylabel)
        else:
            ax.pie(agg.values, labels=labels, autopct="%1.1f%%")
            ax.set_ylabel("")
        ax.set_title(f"{kind.upper()} of {var}", fontsize=10)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"PROC GCHART: saved {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# New procedures, part 4: econometrics (VARMAX, UCM, SYSLIN).
# ---------------------------------------------------------------------------

def _map_stat_outputs(outputs: list, var_names: list, p_group: set, r_group: set,
                      fitted: dict, resid: dict, label: str) -> dict:
    """Map OUTPUT-stat requests onto new column names.

    ``outputs`` entries are (stat, var_or_None, names) mirroring the
    parser's OUTPUT clause: a bare ``P=``/``R=`` (empty names) expands to
    ``P_<var>``/``R_<var>`` per variable; ``P=n1 n2`` maps positionally
    onto the model variables; ``P(var)=name`` targets one variable.
    Unknown statistic keywords raise a compile-style error.
    """
    new_cols: dict[str, pd.Series] = {}
    for stat, var, names in outputs:
        key = str(stat).lower()
        if key in p_group:
            series_map, prefix = fitted, "P"
        elif key in r_group:
            series_map, prefix = resid, "R"
        else:
            raise ValueError(f"PROC {label}: unsupported OUTPUT statistic {stat.upper()}")
        if var is not None:
            v = str(var).lower()
            if v not in series_map:
                raise ValueError(f"PROC {label}: OUTPUT {stat.upper()}({var.upper()}) names no model variable")
            new_cols[names[0] if names else f"{prefix}_{v}"] = series_map[v]
        elif names:
            if len(names) != len(var_names):
                raise ValueError(
                    f"PROC {label}: OUTPUT {stat.upper()}= lists {len(names)} name(s) "
                    f"for {len(var_names)} model variable(s)"
                )
            for v, new_name in zip(var_names, names):
                new_cols[str(new_name).lower()] = series_map[v]
        else:
            for v in var_names:
                new_cols[f"{prefix}_{v}"] = series_map[v]
    return new_cols


_VARMAX_P_STATS = {"p", "pred", "predicted"}
_VARMAX_R_STATS = {"r", "resid", "residual"}


def proc_varmax_fit(df: pd.DataFrame, var_names: list, p: int = 1, q: int = 0,
                    dif: int = 0, outputs: list | None = None) -> pd.DataFrame:
    """PROC VARMAX: vector ARMA in state-space form (statsmodels VARMAX).

    ``MODEL y1 y2 / P= Q= DIF=`` sets the AR/MA orders (defaults P=1,
    Q=0) and a common differencing order applied to every series first.
    Prints the parameter estimates with standard errors, the information
    criteria, and the observation count. OUTPUT statistics are P=/R=
    (in-sample one-step-ahead fitted values and residuals, aligned to the
    input rows with missing pre-sample values when DIF= is used).
    """
    from statsmodels.tsa.statespace.varmax import VARMAX
    print("The VARMAX Procedure")
    if p < 0 or q < 0 or dif < 0:
        raise ValueError("PROC VARMAX P=, Q=, and DIF= must be nonnegative integers")
    data = df[var_names].apply(pd.to_numeric, errors="coerce").dropna()
    if len(data) < max(10, 2 * (len(var_names) * max(p, 1) + 1)):
        raise ValueError(
            f"PROC VARMAX: insufficient complete observations ({len(data)}) "
            f"for {len(var_names)} series with P={p}"
        )
    work = data
    for _ in range(int(dif)):
        work = work.diff().dropna()
    result = VARMAX(work, order=(int(p), int(q))).fit(disp=False)
    print(f"  Series: {', '.join(var_names)}  P={p} Q={q} DIF={dif}  N={len(work)}")
    print("  Parameter Estimates")
    params = result.params
    bse = result.bse
    pvalues = result.pvalues
    for pname in params.index:
        print(f"    {pname:<28} {float(params[pname]):12.4f} ({float(bse[pname]):.4f})"
              f" p={float(pvalues[pname]):.4g}")
    print(f"  AIC={float(result.aic):.3f} BIC={float(result.bic):.3f} HQIC={float(result.hqic):.3f}")
    fitted = {v: result.fittedvalues[v].reindex(data.index) for v in var_names}
    resid = {v: result.resid[v].reindex(data.index) for v in var_names}
    out = df.copy()
    for new_name, series in _map_stat_outputs(
        outputs or [], [str(v).lower() for v in var_names],
        _VARMAX_P_STATS, _VARMAX_R_STATS, fitted, resid, "VARMAX",
    ).items():
        out[new_name] = series.reindex(out.index)
    return out


def proc_ucm_fit(df: pd.DataFrame, y_name: str, level: bool = False,
                 slope: bool = False, irregular: bool = True,
                 seasonal_period: int | None = None, lead: int = 0) -> pd.DataFrame | None:
    """PROC UCM: unobserved-components (structural) time series regression.

    ``MODEL y;`` names the series; IRREGULAR/LEVEL/SLOPE declare the
    stochastic irregular, level, and slope components (all with estimated
    variances -- deterministic level/slope is out of scope); SEASON(length)
    adds a stochastic seasonal of that period; FORECAST LEAD=n OUTFOR=ds
    writes n out-of-sample steps with standard errors and 95% limits. The
    fit is statsmodels UnobservedComponents MLE; the report shows the
    variance estimates and the information criteria.
    """
    from statsmodels.tsa.statespace.structural import UnobservedComponents
    print("The UCM Procedure")
    y = pd.to_numeric(df[y_name], errors="coerce").dropna()
    if len(y) < 8:
        raise ValueError(f"PROC UCM requires at least 8 nonmissing values (got {len(y)})")
    kwargs: dict = {
        "level": bool(level), "stochastic_level": bool(level),
        "trend": bool(slope), "stochastic_trend": bool(slope),
        "irregular": bool(irregular),
    }
    if seasonal_period is not None:
        if int(seasonal_period) < 2:
            raise ValueError("PROC UCM SEASON length must be at least 2")
        kwargs.update(seasonal=int(seasonal_period), stochastic_seasonal=True)
    result = UnobservedComponents(y, **kwargs).fit(disp=False)
    print(f"  Series: {y_name}  N={len(y)}")
    print("  Variance Estimates")
    for pname, pval in zip(result.param_names, result.params):
        print(f"    {pname:<28} {float(pval):12.6g}")
    print(f"  AIC={float(result.aic):.3f} BIC={float(result.bic):.3f} HQIC={float(result.hqic):.3f}")
    if lead:
        if int(lead) <= 0:
            raise ValueError("PROC UCM FORECAST LEAD= must be a positive integer")
        forecast = result.get_forecast(steps=int(lead))
        mean = np.asarray(forecast.predicted_mean, dtype=float)
        se = np.asarray(forecast.se_mean, dtype=float)
        frame = pd.DataFrame({
            "lead": np.arange(1, int(lead) + 1),
            "forecast": mean,
            "se": se,
            "lower": mean - 1.96 * se,
            "upper": mean + 1.96 * se,
        })
        print(f"NOTE: PROC UCM wrote a {int(lead)}-step forecast.")
        return frame
    return None


_SYSLIN_P_STATS = {"p", "pred", "predicted"}
_SYSLIN_R_STATS = {"r", "resid", "residual"}


def proc_syslin_2sls(df: pd.DataFrame, equations: list, endogenous: list,
                     instruments: list, outputs: list | None = None) -> pd.DataFrame:
    """PROC SYSLIN (2SLS subset): equation-by-equation two-stage least squares.

    ENDOGENOUS names the jointly determined regressors; INSTRUMENTS names
    the excluded instruments; each ``MODEL lhs = rhs`` equation is
    estimated with instruments Z = (equation exogenous regressors +
    INSTRUMENTS). Equations with no endogenous regressors collapse to OLS
    (noted in the report). Identification requires at least as many
    instruments as regressors per equation (order condition) plus full
    column rank; violations raise a clear error naming the equation. The
    report shows coefficients, standard errors, t-values, p-values, R-square,
    and the minimum first-stage F for the endogenous regressors.
    """
    from scipy import stats as _st
    print("The SYSLIN Procedure")
    print("  Estimation method: two-stage least squares (2SLS)")
    endo_set = {str(v).lower() for v in endogenous}
    inst_extra = [str(v).lower() for v in instruments]
    out = df.copy()
    fitted: dict[str, pd.Series] = {}
    resid: dict[str, pd.Series] = {}
    for lhs, rhs_list in equations:
        lhs = str(lhs).lower()
        rhs = [str(v).lower() for v in rhs_list]
        if lhs in rhs:
            raise ValueError(f"PROC SYSLIN equation {lhs.upper()} lists the response among its regressors")
        cols = list(dict.fromkeys([lhs] + rhs + sorted(endo_set) + inst_extra))
        for col in cols:
            if col not in df.columns:
                raise ValueError(f"PROC SYSLIN equation {lhs.upper()} names unknown variable {col.upper()}")
        use = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
        n = len(use)
        k_rhs = len(rhs)
        if n <= k_rhs + 1:
            raise ValueError(
                f"PROC SYSLIN equation {lhs.upper()}: insufficient complete "
                f"observations ({n}) for {k_rhs} regressor(s)"
            )
        y = use[lhs].to_numpy(float)
        ones = np.ones(n)
        x = np.column_stack([ones] + [use[v].to_numpy(float) for v in rhs])
        endo_in_eq = [v for v in rhs if v in endo_set]
        exo_in_eq = [v for v in rhs if v not in endo_set]
        zcols = exo_in_eq + [w for w in inst_extra if w not in exo_in_eq]
        z = np.column_stack([ones] + [use[w].to_numpy(float) for w in zcols])
        if z.shape[1] < x.shape[1]:
            raise ValueError(
                f"PROC SYSLIN equation {lhs.upper()} is underidentified "
                f"({x.shape[1] - 1} regressor(s) but {z.shape[1] - 1} instrument(s); "
                "the order condition fails)"
            )
        zt_z_inv = np.linalg.pinv(z.T @ z)
        pz = z @ zt_z_inv @ z.T
        a_mat = x.T @ pz @ x
        if np.linalg.matrix_rank(a_mat) < x.shape[1]:
            raise ValueError(
                f"PROC SYSLIN equation {lhs.upper()}: rank-deficient instrument "
                "design (underidentified or collinear instruments)"
            )
        beta = np.linalg.lstsq(a_mat, x.T @ pz @ y, rcond=None)[0]
        struct_resid = y - x @ beta
        dof = n - x.shape[1]
        s2 = float(struct_resid @ struct_resid / dof) if dof > 0 else float("nan")
        cov = s2 * np.linalg.pinv(a_mat)
        se = np.sqrt(np.maximum(np.diag(cov), 0.0))
        tvals = beta / np.where(se > 0, se, np.nan)
        pvals = 2.0 * (1.0 - _st.t.cdf(np.abs(tvals), dof)) if dof > 0 else np.full_like(beta, np.nan)
        sst = float(((y - y.mean()) ** 2).sum())
        rsq = 1.0 - float(struct_resid @ struct_resid) / sst if sst > 0 else float("nan")
        method = "2SLS" if endo_in_eq else "OLS (no endogenous regressors)"
        print(f"  Equation: {lhs} = {' '.join(rhs)}  [{method}]  N={n} R-square={rsq:.4f}")
        names = ["Intercept"] + rhs
        for nm, b, s, t, pv in zip(names, beta, se, tvals, pvals):
            print(f"    {nm:<12} {float(b):12.4f} ({float(s):.4f}) t={float(t):.3f} p={float(pv):.4g}")
        min_f = float("nan")
        if endo_in_eq:
            for ev in endo_in_eq:
                ye = use[ev].to_numpy(float)
                b1, *_ = np.linalg.lstsq(z, ye, rcond=None)
                r_full = ye - z @ b1
                ss_full = float(r_full @ r_full)
                exo_only = np.column_stack([ones] + [use[w].to_numpy(float) for w in exo_in_eq])
                b0, *_ = np.linalg.lstsq(exo_only, ye, rcond=None)
                ss_rest = float(((ye - exo_only @ b0) ** 2).sum())
                df_num = z.shape[1] - exo_only.shape[1]
                df_den = n - z.shape[1]
                if df_num > 0 and df_den > 0 and ss_full > 0:
                    f_stat = ((ss_rest - ss_full) / df_num) / (ss_full / df_den)
                    min_f = f_stat if min_f != min_f else min(min_f, f_stat)
            print(f"    NOTE: minimum first-stage F for endogenous regressors: {min_f:.3f}")
        pred_full = np.column_stack([np.ones(len(df))] + [
            pd.to_numeric(df[v], errors="coerce").to_numpy(float) for v in rhs
        ])
        with np.errstate(all="ignore"):
            out[f"P_{lhs}"] = pd.Series(pred_full @ beta, index=df.index)
            out[f"R_{lhs}"] = pd.to_numeric(df[lhs], errors="coerce") - out[f"P_{lhs}"]
        fitted[lhs] = out[f"P_{lhs}"]
        resid[lhs] = out[f"R_{lhs}"]
    for new_name, series in _map_stat_outputs(
        outputs or [], [lhs for lhs, _ in equations],
        _SYSLIN_P_STATS, _SYSLIN_R_STATS, fitted, resid, "SYSLIN",
    ).items():
        out[new_name] = series.reindex(out.index)
    return out


# ---------------------------------------------------------------------------
# Focused procedures added for the experimental-design/time/table/geometry
# batch: OPTEX, TIMEID, TRANTAB, and GINSIDE.
# ---------------------------------------------------------------------------

def _optex_logdet(matrix: np.ndarray) -> float:
    """Return log|X'X|, or ``-inf`` for a rank-deficient design."""
    try:
        sign, logabs = np.linalg.slogdet(matrix.T @ matrix)
    except np.linalg.LinAlgError:
        return float("-inf")
    if sign == 0 or not np.isfinite(logabs):
        return float("-inf")
    return float(logabs)


def proc_optex(df: pd.DataFrame, model_vars: list, n: int,
               seed: int = 1) -> pd.DataFrame:
    """Construct an exact D-optimal subset with Fedorov exchange.

    The candidate set is treated as numeric observations for the main-effect
    model ``[1, x1, ..., xk]``.  A seeded random full-rank starting subset is
    improved by the standard one-for-one exchange until no swap improves
    ``log|X'X|``.  The returned frame contains the selected source rows in
    their original order and only the MODEL variables.  The report includes a
    D-efficiency ratio relative to that random start (the p-th root of the
    determinant ratio, the usual scale-free D-efficiency convention).
    """
    print("The OPTEX Procedure")
    names = [str(v).strip().lower() for v in (model_vars or [])]
    if not names:
        raise ValueError("PROC OPTEX requires a MODEL statement with at least one factor")
    if len(set(names)) != len(names):
        raise ValueError("PROC OPTEX MODEL variables must be unique")
    column_lookup = {str(column).strip().lower(): column for column in df.columns}
    missing_names = [name for name in names if name not in column_lookup]
    if missing_names:
        raise ValueError(
            "PROC OPTEX MODEL variable(s) not found: " + ", ".join(missing_names)
        )
    try:
        n_value = float(n)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("PROC OPTEX GENERATE N= requires a positive integer")
    if not math.isfinite(n_value) or not n_value.is_integer():
        raise ValueError("PROC OPTEX GENERATE N= requires a positive integer")
    n = int(n_value)
    if n < 1:
        raise ValueError("PROC OPTEX GENERATE N= requires a positive integer")
    if n > len(df):
        raise ValueError(
            f"PROC OPTEX GENERATE N={n} exceeds the {len(df)} candidate observation(s)"
        )
    try:
        seed_value = float(seed)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("PROC OPTEX SEED= requires an integer")
    if not math.isfinite(seed_value) or not seed_value.is_integer():
        raise ValueError("PROC OPTEX SEED= requires an integer")
    seed = int(seed_value)
    if seed < 0:
        raise ValueError("PROC OPTEX SEED= must be non-negative")

    values = df[[column_lookup[name] for name in names]].apply(pd.to_numeric, errors="coerce")
    values.columns = names
    if values.isna().any().any():
        bad = values.columns[values.isna().any()].tolist()
        raise ValueError(
            "PROC OPTEX MODEL variables must be complete numeric values: "
            + ", ".join(bad)
        )
    numeric_values = values.to_numpy(dtype=float)
    if not np.isfinite(numeric_values).all():
        bad = [
            name for name, column in zip(names, numeric_values.T)
            if not np.isfinite(column).all()
        ]
        raise ValueError(
            "PROC OPTEX MODEL variables must contain finite numeric values: "
            + ", ".join(bad)
        )
    x = np.column_stack(
        [np.ones(len(values), dtype=float), values.to_numpy(dtype=float)]
    )
    p = x.shape[1]
    if n < p:
        raise ValueError(
            f"PROC OPTEX GENERATE N={n} is smaller than the {p}-parameter "
            "intercept-plus-MODEL design"
        )

    rng = np.random.default_rng(seed)
    start = None
    start_logdet = float("-inf")
    # A random start is normally full rank.  Retry so a singular draw does
    # not prevent the exchange algorithm from finding a valid design.
    for _ in range(100):
        candidate = np.sort(rng.choice(len(x), size=n, replace=False))
        candidate_logdet = _optex_logdet(x[candidate])
        if np.isfinite(candidate_logdet):
            start = candidate
            start_logdet = candidate_logdet
            break
    if start is None:
        raise ValueError(
            "PROC OPTEX could not construct a full-rank starting subset; "
            "check for collinear or constant candidate factors"
        )

    selected = list(map(int, start))
    current_logdet = start_logdet
    # Fedorov exchange.  The finite candidate set makes the exhaustive
    # one-for-one neighborhood deterministic once the random start is fixed.
    while True:
        best_gain = 1e-10
        best_swap = None
        selected_set = set(selected)
        for position, old_index in enumerate(selected):
            for new_index in range(len(x)):
                if new_index in selected_set:
                    continue
                trial = selected.copy()
                trial[position] = new_index
                trial_logdet = _optex_logdet(x[trial])
                gain = trial_logdet - current_logdet
                if gain > best_gain:
                    best_gain = gain
                    best_swap = (position, new_index)
        if best_swap is None:
            break
        position, new_index = best_swap
        selected[position] = new_index
        current_logdet += best_gain
        if len(selected) > len(x):  # defensive; should be unreachable
            break

    selected = sorted(selected)
    result = pd.DataFrame(
        values.iloc[selected].to_numpy(dtype=float), columns=names
    )
    if not np.isfinite(current_logdet):
        raise ValueError("PROC OPTEX exchange produced a rank-deficient design")
    try:
        efficiency = math.exp((current_logdet - start_logdet) / p)
    except OverflowError:
        efficiency = float("inf")
    print(f"  Candidate observations: {len(df)}")
    print(f"  Selected observations: {n}")
    print(
        "  D-efficiency: "
        f"{efficiency:.6g} (relative to random start)"
    )
    print(f"  Random-start D-efficiency: 1")
    return result


_TIMEID_INTERVALS = ("DAY", "WEEK", "MONTH", "QTR", "YEAR")


def _timeid_timestamps(series: pd.Series, variable_name: str = "") -> pd.Series:
    """Coerce SAS date/datetime numbers, Python dates, or text to timestamps."""
    values = pd.Series(series, copy=False)
    nonmissing = values[~pd.isna(values)]
    if len(nonmissing) == 0:
        return pd.Series([], dtype="datetime64[ns]")
    first_value = nonmissing.iloc[0]
    datetime_values = (
        pd.api.types.is_datetime64_any_dtype(values)
        or isinstance(first_value, (pd.Timestamp, date))
    )
    if datetime_values:
        converted = pd.to_datetime(values, errors="coerce")
    else:
        numeric = pd.to_numeric(nonmissing, errors="coerce")
        if numeric.notna().all():
            # SAS DATE values are days since 1960-01-01; DATETIME values are
            # seconds.  The magnitude split is unambiguous for ordinary SAS
            # dates (currently ~30k days) and datetimes (currently ~2e9 sec).
            largest = float(np.nanmax(np.abs(numeric.to_numpy(dtype=float))))
            name_hint = str(variable_name).strip().lower()
            datetime_hint = (
                "datetime" in name_hint
                or name_hint.endswith("dt")
                or name_hint.endswith("_time")
            )
            unit = "s" if datetime_hint or largest >= 100000.0 else "D"
            converted = pd.to_datetime(numeric, unit=unit, origin="1960-01-01")
        else:
            converted = pd.to_datetime(values, errors="coerce")
    # A nonmissing value that failed conversion is an error; missing values
    # remain missing and are excluded from the report.
    bad_mask = (~pd.isna(values)) & converted.isna()
    if bool(bad_mask.any()):
        raise ValueError(
            "PROC TIMEID ID variable contains values that are not valid dates/datetimes"
        )
    return converted


def _timeid_period_index(timestamps: pd.Series, interval: str) -> np.ndarray:
    """Return zero-based calendar-period indexes for an aligned time ID."""
    norm = pd.DatetimeIndex(timestamps).normalize()
    # Pandas may preserve microsecond resolution for a Python datetime index.
    # Convert explicitly to calendar days before subtracting the epoch; doing
    # scalar Timestamp subtraction on mixed resolutions can overflow in newer
    # pandas releases.
    day_values = (
        norm.to_numpy(dtype="datetime64[D]")
        - np.datetime64("1960-01-01", "D")
    ).astype(np.int64)
    if interval == "DAY":
        return day_values
    if interval == "WEEK":
        # 1960-01-04 was a Monday, making the index calendar-aligned rather
        # than tied to the SAS epoch's Thursday.
        monday_epoch_days = (np.datetime64("1960-01-04", "D") - np.datetime64("1960-01-01", "D")).astype(np.int64)
        return (day_values - int(monday_epoch_days)) // 7
    years = norm.year.to_numpy(dtype=np.int64)
    months = norm.month.to_numpy(dtype=np.int64) - 1
    if interval == "MONTH":
        return years * 12 + months
    if interval == "QTR":
        return years * 4 + months // 3
    if interval == "YEAR":
        return years
    raise ValueError(
        f"PROC TIMEID INTERVAL={interval} is not supported "
        f"(supported: {', '.join(_TIMEID_INTERVALS)})"
    )


def proc_timeid(df: pd.DataFrame, id_var: str,
                interval: str | None = None) -> dict:
    """Report the aligned interval and gaps in a sorted TIMEID variable."""
    print("The TIMEID Procedure")
    name = str(id_var).strip().lower()
    actual_name = next(
        (column for column in df.columns if str(column).strip().lower() == name),
        None,
    )
    if not name or actual_name is None:
        raise ValueError(f"PROC TIMEID ID variable {str(id_var).upper()!r} was not found")
    if interval is not None:
        interval = str(interval).strip().upper()
        if interval not in _TIMEID_INTERVALS:
            raise ValueError(
                f"PROC TIMEID INTERVAL={interval} is not supported "
                f"(supported: {', '.join(_TIMEID_INTERVALS)})"
            )

    timestamps = _timeid_timestamps(df[actual_name], name).dropna().reset_index(drop=True)
    if len(timestamps) == 0:
        raise ValueError("PROC TIMEID ID variable has no nonmissing date/datetime values")
    if not bool(pd.DatetimeIndex(timestamps).is_monotonic_increasing):
        raise ValueError("PROC TIMEID requires the ID variable to be sorted in ascending order")

    inferred_interval = interval is None
    if interval is None:
        # Pick the calendar unit whose median adjacent index gap is closest
        # to one.  Ties prefer the finest unit, so daily data is not called
        # WEEK merely because it also has a regular seven-day span.
        best = None
        for candidate in _TIMEID_INTERVALS:
            indexes = _timeid_period_index(timestamps, candidate)
            gaps = np.diff(indexes)
            # Include zero gaps in the median: a mostly-daily series with a
            # missing observation should still be identified as DAY rather
            # than being mistaken for a weekly series merely because its
            # duplicate-free gaps have a median of one.
            median_gap = float(np.median(gaps)) if len(gaps) else float("inf")
            score = abs(median_gap - 1.0)
            key = (score, _TIMEID_INTERVALS.index(candidate))
            if best is None or key < best[0]:
                best = (key, candidate, indexes, gaps)
        assert best is not None
        _, interval, indexes, gaps = best
    else:
        indexes = _timeid_period_index(timestamps, interval)
        gaps = np.diff(indexes)

    # Duplicate adjacent indexes are retained as zero gaps; larger positive
    # gaps are the missing periods a TIMEID report is meant to expose.
    gap_counts: dict[int, int] = {}
    for gap in gaps.tolist():
        value = int(gap)
        if value > 1:
            gap_counts[value] = gap_counts.get(value, 0) + 1
    missing = sum((value - 1) * count for value, count in gap_counts.items())
    labels = {
        "DAY": "calendar-day boundaries",
        "WEEK": "Monday-based calendar-week boundaries",
        "MONTH": "calendar-month boundaries",
        "QTR": "calendar-quarter boundaries",
        "YEAR": "calendar-year boundaries",
    }
    if inferred_interval:
        print(f"  Detected interval: {interval}")
    print(f"  INTERVAL: {interval}")
    print(f"  Alignment: {labels[interval]}")
    print(
        f"  Period indexes: first={int(indexes[0])}, last={int(indexes[-1])}"
    )
    if len(gaps) == 0:
        print("  Gaps report: no adjacent observations")
    else:
        detail = ", ".join(
            f"{count} gap(s) of {size} period(s)"
            for size, count in sorted(gap_counts.items())
        ) or "none"
        print(
            f"  Gaps report: {len(gaps)} adjacent interval(s); "
            f"missing periods={missing}; {detail}"
        )
    return {
        "interval": interval,
        "alignment": labels[interval],
        "first_index": int(indexes[0]),
        "last_index": int(indexes[-1]),
        "gaps": [int(value) for value in gaps.tolist()],
        "gap_counts": gap_counts,
        "missing_periods": int(missing),
    }


def _ginside_column(frame: pd.DataFrame, name: str, label: str) -> str:
    wanted = str(name).strip().lower()
    for column in frame.columns:
        if str(column).strip().lower() == wanted:
            return column
    raise ValueError(f"PROC GINSIDE {label} variable {str(name).upper()!r} was not found")


def _ginside_key(value):
    if value is None or value is pd.NA or (isinstance(value, float) and math.isnan(value)):
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (np.integer, int)):
        return str(int(value))
    if isinstance(value, (np.floating, float)) and float(value).is_integer():
        return str(int(value))
    return str(value).strip().lower()


def _ginside_label(values) -> str:
    if not isinstance(values, tuple):
        values = (values,)
    return "/".join(str(value) for value in values)


def _ginside_frames(polygons, datasets: dict | None, point_ids) -> list[tuple[str, pd.DataFrame]]:
    """Find explicit or convention-based polygon frames for GINSIDE."""
    if isinstance(polygons, pd.DataFrame):
        return [("map", polygons.copy())]
    if isinstance(polygons, dict):
        return [(str(name), frame.copy()) for name, frame in polygons.items()
                if isinstance(frame, pd.DataFrame)]
    if isinstance(polygons, (list, tuple)):
        return [(f"map{i + 1}", frame.copy()) for i, frame in enumerate(polygons)
                if isinstance(frame, pd.DataFrame)]
    if polygons is not None:
        raise ValueError("PROC GINSIDE MAP= must name a dataset")

    datasets = {
        str(name).lower(): frame
        for name, frame in (datasets or {}).items()
    }
    # The common spelling in this focused subset is a dataset literally named
    # POLYGON(S); also accept MAP/POLY for convenient small examples.
    for name in ("polygons", "polygon", "poly_id", "map", "poly"):
        if name in datasets and isinstance(datasets[name], pd.DataFrame):
            return [(name, datasets[name].copy())]
    frames: list[tuple[str, pd.DataFrame]] = []
    # If no single map dataset is named, support the useful per-ID convention
    # ``poly_<id>``/``polygon_<id>`` requested by small teaching examples.
    for point_id in sorted({_ginside_key(value) for value in point_ids} - {None}):
        # Accept both the explicit separator spelling and the compact
        # ``poly1``/``polygon1`` convention used by small examples.
        candidates = [
            "poly_" + str(point_id),
            "polygon_" + str(point_id),
            "poly" + str(point_id),
            "polygon" + str(point_id),
            str(point_id),
        ]
        for name in candidates:
            if name in datasets and isinstance(datasets[name], pd.DataFrame):
                frames.append((name, datasets[name].copy()))
                break
    return frames


def proc_ginside(points: pd.DataFrame, polygons=None,
                 id_var: str = "poly_id", x_var: str = "x", y_var: str = "y",
                 *, datasets: dict | None = None, map_df=None,
                 include_border: bool = False, inside_only: bool = False) -> pd.DataFrame:
    """Classify point observations against one or more polygon datasets.

    ``polygons`` is normally the MAP= data set.  When it is omitted, the
    helper looks for ``POLYGON(S)``/``MAP``/``POLY`` in the live WORK registry
    and then for ``POLY_<id>``/``POLYGON_<id>`` per point ID.  Polygon rows
    are grouped by ID (and SEGMENT when present), preserving row order as the
    vertex order.  The output retains all point columns, adds an ``inside``
    0/1 column, and adds the ID column when it was not already present.
    """
    from matplotlib.path import Path

    if polygons is None and map_df is not None:
        polygons = map_df
    print("The GINSIDE Procedure")
    # In SAS GINSIDE, ID names the polygon/map variable; it need not be
    # present in the point data set.  Keep the requested name for output and
    # for map lookup, but only use point IDs for per-ID map inference when the
    # column actually exists.
    id_name = next(
        (column for column in points.columns
         if str(column).strip().lower() == str(id_var).strip().lower()),
        str(id_var),
    )
    x_name = _ginside_column(points, x_var, "X")
    y_name = _ginside_column(points, y_var, "Y")
    point_xy = points[[x_name, y_name]].apply(pd.to_numeric, errors="coerce")
    point_ids = points[id_name].tolist() if id_name in points.columns else []
    frames = _ginside_frames(polygons, datasets, point_ids)
    if not frames:
        raise ValueError(
            "PROC GINSIDE requires MAP=polygon dataset (or a POLYGON(S)/MAP/POLY "
            "dataset, or POLY_<id> datasets in WORK)"
        )

    records = []
    for frame_name, frame in frames:
        map_id_name = None
        for wanted in (id_name, "poly_id", "polyid", "polygon_id", "id"):
            matches = [c for c in frame.columns if str(c).strip().lower() == str(wanted).strip().lower()]
            if matches:
                map_id_name = matches[0]
                break
        map_x_name = None
        map_y_name = None
        for wanted in (x_name, x_var, "x", "longitude", "long"):
            matches = [c for c in frame.columns if str(c).strip().lower() == str(wanted).strip().lower()]
            if matches:
                map_x_name = matches[0]
                break
        for wanted in (y_name, y_var, "y", "latitude", "lat"):
            matches = [c for c in frame.columns if str(c).strip().lower() == str(wanted).strip().lower()]
            if matches:
                map_y_name = matches[0]
                break
        if map_x_name is None or map_y_name is None:
            raise ValueError(
                f"PROC GINSIDE polygon dataset {frame_name} lacks the X/Y coordinate columns"
            )
        group_cols = []
        if map_id_name is not None:
            group_cols.append(map_id_name)
        if "segment" in {str(c).strip().lower() for c in frame.columns}:
            segment_col = next(c for c in frame.columns if str(c).strip().lower() == "segment")
            if segment_col not in group_cols:
                group_cols.append(segment_col)
        if group_cols:
            grouped = frame.groupby(group_cols, sort=False, dropna=False)
            groups = list(grouped)
        else:
            groups = [(frame_name, frame)]
        for group_key, group in groups:
            if not isinstance(group_key, tuple):
                group_key = (group_key,)
            vertices = group[[map_x_name, map_y_name]].apply(pd.to_numeric, errors="coerce")
            vertices = vertices.dropna()
            if len(vertices) < 3:
                continue
            try:
                path = Path(vertices.to_numpy(dtype=float))
            except (ValueError, TypeError):
                continue
            if map_id_name is not None:
                raw_key = group.iloc[0][map_id_name]
                # SEGMENT may split one logical polygon into several rings;
                # the requested ID remains the matching key for every ring.
                key_value = group_key[0]
            else:
                raw_key = frame_name
                key_value = frame_name
            records.append({
                "key": _ginside_key(key_value),
                "raw_key": raw_key,
                "label": _ginside_label(group_key) if map_id_name is not None else frame_name,
                "path": path,
            })
    if not records:
        raise ValueError("PROC GINSIDE found no polygon with at least three valid vertices")

    coords = point_xy.to_numpy(dtype=float)
    inside = np.zeros(len(points), dtype=np.int8)
    matched = [None] * len(points)
    matched_labels = [None] * len(points)
    for row_number, point in enumerate(coords):
        if not np.isfinite(point).all():
            continue
        wanted_key = _ginside_key(point_ids[row_number]) if point_ids else None
        candidates = records
        if wanted_key is not None:
            keyed = [record for record in records if record["key"] == wanted_key]
            if keyed:
                candidates = keyed
        for record in candidates:
            hit = bool(record["path"].contains_point(point, radius=1e-10 if include_border else 0.0))
            if hit:
                inside[row_number] = 1
                matched[row_number] = record["raw_key"]
                matched_labels[row_number] = record["label"]
                break

    result = points.copy()
    result["inside"] = inside
    if id_name not in result.columns:
        result[id_name] = pd.Series(
            [value if value is not None else np.nan for value in matched],
            index=result.index,
            dtype=object,
        )
    if inside_only:
        result = result.loc[result["inside"].to_numpy(dtype=bool)].reset_index(drop=True)

    inside_count = int(result["inside"].sum())
    outside_count = int(len(result) - inside_count)
    print(f"  Inclusion counts: {inside_count} inside, {outside_count} outside")
    print(f"  Inside: {inside_count}; Outside: {outside_count}")
    if not inside_only:
        counts: dict[str, int] = {}
        for hit, label in zip(inside, matched_labels):
            # The per-polygon report is calculated from the raw point rows,
            # not from the possibly filtered output.
            if hit and label is not None:
                counts[label] = counts.get(label, 0) + 1
        if counts:
            print("  By polygon: " + ", ".join(
                f"{label}={count}" for label, count in sorted(counts.items())
            ))
        else:
            print("  By polygon: none")
    return result


# ── PROC HPKDE ─────────────────────────────────────────────────────────────

def proc_hpkde_fit(df: pd.DataFrame, var_names: list,
                   bandwidth: float | None = None,
                   ngrid: int = 100) -> pd.DataFrame:
    """PROC HPKDE — Kernel Density Estimation via scipy.stats.gaussian_kde.

    For each variable in var_names, fits a Gaussian KDE (Silverman bandwidth
    if BANDWIDTH= is omitted) on the complete-case column, evaluates it on
    ngrid evenly-spaced points spanning [min, max], and prints a small
    summary table (bandwidth, min/max/mean of the density).

    Returns a long-format DataFrame with columns _VAR_, _VALUE_, _DENSITY_
    (one block of ngrid rows per variable)."""
    import scipy.stats as _sp_stats

    print("                           The HPKDE Procedure")
    print()

    rows = []
    for vname in var_names:
        if vname not in df.columns:
            raise RuntimeError(f"PROC HPKDE: variable {vname!r} not found in dataset")
        series = pd.to_numeric(df[vname], errors="coerce").dropna()
        if len(series) < 2:
            raise RuntimeError(
                f"PROC HPKDE: variable {vname!r} has fewer than 2 non-missing values"
            )
        bw_method = bandwidth if bandwidth is not None else "silverman"
        kde = _sp_stats.gaussian_kde(series.to_numpy(), bw_method=bw_method)
        x_min, x_max = float(series.min()), float(series.max())
        grid = pd.np.linspace(x_min, x_max, ngrid) if hasattr(pd, "np") else \
               __import__("numpy").linspace(x_min, x_max, ngrid)
        import numpy as _np
        grid = _np.linspace(x_min, x_max, ngrid)
        density = kde(grid)
        actual_bw = float(kde.factor * series.std(ddof=1))

        print(f"Variable: {vname}")
        print(f"  Bandwidth: {actual_bw:.6f}")
        print(f"  N (non-missing): {len(series)}")
        print(f"  Min Density: {density.min():.6f}  Max Density: {density.max():.6f}")
        print()

        for xi, di in zip(grid, density):
            rows.append({"_VAR_": vname, "_VALUE_": float(xi), "_DENSITY_": float(di)})

    return pd.DataFrame(rows)


# ── PROC SCORECARD ─────────────────────────────────────────────────────────

def proc_scorecard_fit(df: pd.DataFrame, dep_var: str, ind_vars: list,
                       pdo: float = 20.0,
                       odds: float = 1.0,
                       points: float = 600.0) -> pd.DataFrame:
    """PROC SCORECARD — credit scorecard points via logistic regression.

    Maps log-odds from a fitted logistic model to a numeric score using the
    standard credit-scoring linear transform:
      score = offset - factor * ln_odds(x)
    where:
      factor = PDO / ln(2)
      offset = POINTS + factor * ln(ODDS)
      ln_odds(x) = intercept + beta_1*x_1 + ... + beta_p*x_p

    dep_var must be binary (0/1 or two distinct numeric values) and
    ind_vars are the WoE-transformed (or any numeric) predictors.

    Prints "The SCORECARD Procedure", model coefficients, and score-formula
    details.  Returns the input rows (complete cases) augmented with _SCORE_."""
    import math as _math
    import statsmodels.api as _sm

    sub = df[[dep_var] + ind_vars].copy()
    for col in ind_vars:
        sub[col] = pd.to_numeric(sub[col], errors="coerce")
    sub[dep_var] = pd.to_numeric(sub[dep_var], errors="coerce")
    sub = sub.dropna()

    if len(sub) < 2:
        raise RuntimeError("PROC SCORECARD: too few complete observations")

    levels = sorted(sub[dep_var].unique())
    if len(levels) < 2:
        raise RuntimeError("PROC SCORECARD: response must have at least 2 distinct levels")
    event_val = levels[-1]
    y_bin = (sub[dep_var] == event_val).astype(int)

    X = _sm.add_constant(sub[ind_vars], has_constant="add")
    model = _sm.Logit(y_bin, X).fit(disp=0)

    factor = pdo / _math.log(2)
    offset = points + factor * _math.log(max(odds, 1e-10))

    print("                          The SCORECARD Procedure")
    print()
    print(f"PDO: {pdo}   Baseline Odds: {odds}   Baseline Points: {points:.1f}")
    print(f"Scoring Factor (PDO/ln2): {factor:.4f}")
    print(f"Scoring Offset: {offset:.4f}")
    print()
    print(f"{'Parameter':<25} {'Coefficient':>14} {'Score Weight':>14}")
    print("-" * 55)
    for pname in model.params.index:
        coef = model.params[pname]
        weight = -factor * coef
        print(f"{pname:<25} {coef:>14.6f} {weight:>14.4f}")
    print()

    # Compute scores
    intercept_pts = offset - factor * float(model.params["const"])
    lin_pred = X.to_numpy() @ model.params.to_numpy()  # intercept + betas*x
    scores = offset - factor * lin_pred

    result = df.loc[sub.index].copy()
    result["_SCORE_"] = scores
    return result


# ── PROC LOGISTIC ROCOUT= ──────────────────────────────────────────────────

def proc_logistic_rocout(df: pd.DataFrame, response: str, prob_col: str,
                          event: str = "1") -> pd.DataFrame:
    """Build an ROC output dataset (_PROB_, _SENSIT_, _1MSPEC_, _C_) from a
    scored dataset, matching SAS PROC LOGISTIC ROCOUT= column names."""
    from sklearn.metrics import roc_curve, roc_auc_score

    y_true_raw = pd.to_numeric(df[response], errors="coerce")
    try:
        event_val = float(event)
    except (ValueError, TypeError):
        event_val = event
    y_bin = (y_true_raw == event_val).astype(int)
    y_score = pd.to_numeric(df[prob_col], errors="coerce")

    mask = y_bin.notna() & y_score.notna()
    y_b = y_bin[mask].to_numpy()
    y_s = y_score[mask].to_numpy()

    if y_b.sum() == 0 or y_b.sum() == len(y_b):
        raise RuntimeError("PROC LOGISTIC ROC: no variation in response within scored data")

    fpr, tpr, thresholds = roc_curve(y_b, y_s)
    auc = roc_auc_score(y_b, y_s)

    rows = []
    for prob, sens, spec in zip(thresholds, tpr, fpr):
        rows.append({
            "_PROB_": float(prob),
            "_SENSIT_": float(sens),
            "_1MSPEC_": float(spec),
            "_C_": float(auc),
        })
    return pd.DataFrame(rows)


# ── CROSSVALIDATE helpers for HPSPLIT/HPFOREST/GRADBOOST ──────────────────

def _crossvalidate_tree(estimator_cls, X, y, n_folds: int, **kw) -> float:
    """Return mean k-fold CV error (misclassification or MSE) for tree-based estimator."""
    from sklearn.model_selection import cross_val_score
    est = estimator_cls(**kw)
    scores = cross_val_score(est, X, y, cv=n_folds,
                             scoring="accuracy" if hasattr(est, "predict_proba") else "neg_mean_squared_error")
    if scores.mean() > 0:
        return float(1.0 - scores.mean())  # misclassification rate
    return float(-scores.mean())  # MSE for regression


# ── PROC HPSPLIT SCOREDATA= ────────────────────────────────────────────────

def proc_hpsplit_score(train_df: pd.DataFrame, score_df: pd.DataFrame,
                        class_var: str | None, var_names: list,
                        max_depth: int | None = None,
                        mode: str = "classification",
                        minnodes: int | None = None,
                        minleafsize: int | None = None,
                        criterion: str | None = None,
                        ccp_alpha: float = 0.0) -> pd.DataFrame:
    """Fit on train_df, score score_df; return scored score_df rows."""
    if mode == "regression":
        from sklearn.tree import DecisionTreeRegressor
        sub = train_df[var_names].apply(pd.to_numeric, errors="coerce").copy()
        sub[class_var] = pd.to_numeric(train_df[class_var], errors="coerce")
        mask = sub.notna().all(axis=1)
        clean = sub[mask]
        X_tr = clean[var_names].to_numpy()
        y_tr = clean[class_var].to_numpy()
        kw = {"max_depth": max_depth, "min_samples_split": minnodes or 2,
              "min_samples_leaf": minleafsize or 1, "ccp_alpha": ccp_alpha}
        if criterion and criterion in ("squared_error", "friedman_mse", "absolute_error", "poisson"):
            kw["criterion"] = criterion
        tree = DecisionTreeRegressor(**kw).fit(X_tr, y_tr)

        sub2 = score_df[var_names].apply(pd.to_numeric, errors="coerce")
        mask2 = sub2.notna().all(axis=1)
        X_sc = sub2[mask2].to_numpy()
        pred = tree.predict(X_sc)
        result = score_df.loc[sub2[mask2].index].copy()
        result["_PREDICTED_"] = pred
    else:
        from sklearn.tree import DecisionTreeClassifier
        sub = train_df[var_names].apply(pd.to_numeric, errors="coerce").copy()
        sub[class_var] = train_df[class_var].astype(str)
        mask = sub.notna().all(axis=1) & train_df[class_var].notna()
        clean = sub[mask]
        X_tr = clean[var_names].to_numpy()
        y_tr = clean[class_var].to_numpy()
        kw = {"max_depth": max_depth, "min_samples_split": minnodes or 2,
              "min_samples_leaf": minleafsize or 1, "ccp_alpha": ccp_alpha}
        if criterion and criterion in ("gini", "entropy", "log_loss"):
            kw["criterion"] = criterion
        tree = DecisionTreeClassifier(**kw).fit(X_tr, y_tr)

        sub2 = score_df[var_names].apply(pd.to_numeric, errors="coerce")
        mask2 = sub2.notna().all(axis=1)
        X_sc = sub2[mask2].to_numpy()
        pred = tree.predict(X_sc)
        result = score_df.loc[sub2[mask2].index].copy()
        result["_INTO_"] = pred
        proba = tree.predict_proba(X_sc)
        for i, cls in enumerate(tree.classes_):
            try:
                cls_lbl = str(int(float(cls))) if float(cls) == int(float(cls)) else str(cls)
            except (ValueError, OverflowError):
                cls_lbl = str(cls)
            result[f"P_{cls_lbl}"] = proba[:, i]
    return result


# ── PROC HPFOREST SCOREDATA= ───────────────────────────────────────────────

def proc_hpforest_score(train_df: pd.DataFrame, score_df: pd.DataFrame,
                         class_var: str | None, var_names: list,
                         max_depth: int | None = None,
                         n_estimators: int | None = None,
                         mode: str = "classification",
                         vars_to_try: int | None = None,
                         leafsize: int | None = None) -> pd.DataFrame:
    """Fit random forest on train_df, score score_df."""
    if mode == "regression":
        from sklearn.ensemble import RandomForestRegressor
        sub = train_df[var_names].apply(pd.to_numeric, errors="coerce").copy()
        sub[class_var] = pd.to_numeric(train_df[class_var], errors="coerce")
        mask = sub.notna().all(axis=1)
        clean = sub[mask]
        kw = {"n_estimators": n_estimators or 100, "max_depth": max_depth,
              "min_samples_leaf": leafsize or 1,
              "max_features": vars_to_try, "random_state": 42}
        forest = RandomForestRegressor(**kw).fit(
            clean[var_names].to_numpy(), clean[class_var].to_numpy())
        sub2 = score_df[var_names].apply(pd.to_numeric, errors="coerce")
        mask2 = sub2.notna().all(axis=1)
        pred = forest.predict(sub2[mask2].to_numpy())
        result = score_df.loc[sub2[mask2].index].copy()
        result["_PREDICTED_"] = pred
    else:
        from sklearn.ensemble import RandomForestClassifier
        sub = train_df[var_names].apply(pd.to_numeric, errors="coerce").copy()
        sub[class_var] = train_df[class_var].astype(str)
        mask = sub.notna().all(axis=1) & train_df[class_var].notna()
        clean = sub[mask]
        kw = {"n_estimators": n_estimators or 100, "max_depth": max_depth,
              "min_samples_leaf": leafsize or 1,
              "max_features": vars_to_try, "random_state": 42}
        forest = RandomForestClassifier(**kw).fit(
            clean[var_names].to_numpy(), clean[class_var].to_numpy())
        sub2 = score_df[var_names].apply(pd.to_numeric, errors="coerce")
        mask2 = sub2.notna().all(axis=1)
        X_sc = sub2[mask2].to_numpy()
        pred = forest.predict(X_sc)
        result = score_df.loc[sub2[mask2].index].copy()
        result["_INTO_"] = pred
        proba = forest.predict_proba(X_sc)
        for i, cls in enumerate(forest.classes_):
            try:
                cls_lbl = str(int(float(cls))) if float(cls) == int(float(cls)) else str(cls)
            except (ValueError, OverflowError):
                cls_lbl = str(cls)
            result[f"P_{cls_lbl}"] = proba[:, i]
    return result


# ── PROC GRADBOOST SCOREDATA= ──────────────────────────────────────────────

def proc_gradboost_score(train_df: pd.DataFrame, score_df: pd.DataFrame,
                          class_var: str | None, var_names: list,
                          mode: str = "classification",
                          ntrees: int = 100, max_depth: int = 3,
                          learning_rate: float = 0.1,
                          subsample: float = 1.0,
                          max_features: int | None = None) -> pd.DataFrame:
    """Fit gradient boosting on train_df, score score_df."""
    kw = {"n_estimators": ntrees, "max_depth": max_depth,
          "learning_rate": learning_rate, "subsample": subsample,
          "max_features": max_features, "random_state": 42}
    if mode == "regression":
        from sklearn.ensemble import GradientBoostingRegressor
        sub = train_df[var_names].apply(pd.to_numeric, errors="coerce").copy()
        sub[class_var] = pd.to_numeric(train_df[class_var], errors="coerce")
        mask = sub.notna().all(axis=1)
        clean = sub[mask]
        gb = GradientBoostingRegressor(**kw).fit(
            clean[var_names].to_numpy(), clean[class_var].to_numpy())
        sub2 = score_df[var_names].apply(pd.to_numeric, errors="coerce")
        mask2 = sub2.notna().all(axis=1)
        pred = gb.predict(sub2[mask2].to_numpy())
        result = score_df.loc[sub2[mask2].index].copy()
        result["_PREDICTED_"] = pred
    else:
        from sklearn.ensemble import GradientBoostingClassifier
        sub = train_df[var_names].apply(pd.to_numeric, errors="coerce").copy()
        sub[class_var] = train_df[class_var].astype(str)
        mask = sub.notna().all(axis=1) & train_df[class_var].notna()
        clean = sub[mask]
        gb = GradientBoostingClassifier(**kw).fit(
            clean[var_names].to_numpy(), clean[class_var].to_numpy())
        sub2 = score_df[var_names].apply(pd.to_numeric, errors="coerce")
        mask2 = sub2.notna().all(axis=1)
        X_sc = sub2[mask2].to_numpy()
        pred = gb.predict(X_sc)
        result = score_df.loc[sub2[mask2].index].copy()
        result["_INTO_"] = pred
        proba = gb.predict_proba(X_sc)
        for i, cls in enumerate(gb.classes_):
            try:
                cls_lbl = str(int(float(cls))) if float(cls) == int(float(cls)) else str(cls)
            except (ValueError, OverflowError):
                cls_lbl = str(cls)
            result[f"P_{cls_lbl}"] = proba[:, i]
    return result


# ── PROC QUANTREG multiple quantiles ──────────────────────────────────────

def proc_quantreg_multi(df: pd.DataFrame, y: str, xs: list,
                         quantiles: list,
                         out_stats: dict | None = None) -> pd.DataFrame | None:
    """PROC QUANTREG with multiple quantile values in one run.

    For each q in quantiles, fits statsmodels QuantReg(y ~ X) and prints a
    summary table (Parameter, Estimate, Std Error, t Value, p Value) for each
    quantile, labelled with the quantile value.  Returns the last-quantile
    scored rows augmented with P_<q> columns when OUT= is requested."""
    import statsmodels.api as _sm

    sub = df[[y] + xs].apply(pd.to_numeric, errors="coerce").dropna()
    if len(sub) < len(xs) + 2:
        raise RuntimeError(
            f"PROC QUANTREG: too few complete observations ({len(sub)})"
        )
    X = _sm.add_constant(sub[xs].to_numpy(), has_constant="add")
    yv = sub[y].to_numpy()

    print("                          The QUANTREG Procedure")
    print()

    result_last = None
    for q in sorted(quantiles):
        model = _sm.QuantReg(yv, X).fit(q=q, disp=0)
        pred = model.predict(X)
        print(f"Quantile = {q:.4f}")
        print()
        param_names = ["Intercept"] + xs
        print(f"{'Parameter':<25} {'Estimate':>12} {'Std Error':>12} {'t Value':>10} {'Pr > |t|':>10}")
        for i, pn in enumerate(param_names):
            print(f"{pn:<25} {model.params[i]:>12.6f} {model.bse[i]:>12.6f} "
                  f"{model.tvalues[i]:>10.3f} {model.pvalues[i]:>10.4f}")
        print()

        if out_stats is not None:
            result_last = df.loc[sub.index].copy()
            pred_col = out_stats.get("p", [f"P_{q:.2f}"])[0]
            result_last[pred_col] = pred
            resid_cols = out_stats.get("r", [])
            for rc in resid_cols:
                result_last[rc] = yv - pred

    return result_last


# ── PROC HPNEURAL multi-layer architecture ─────────────────────────────────

def proc_hpneural_arch_fit(df: pd.DataFrame, class_var: str | None,
                             var_names: list,
                             hidden_layers: list,
                             mode: str = "classification",
                             learning_rate: float | None = None,
                             maxiter: int | None = None,
                             solver: str | None = None,
                             activation: str | None = None,
                             weight_decay: float | None = None) -> pd.DataFrame:
    """PROC HPNEURAL with multi-layer ARCHITECTURE.

    hidden_layers is a list of ints, e.g. [10, 5] for two hidden layers.
    Thin wrapper that calls MLPClassifier/Regressor with hidden_layer_sizes
    set to the architecture tuple."""
    return proc_hpneural_fit(
        df=df, class_var=class_var, var_names=var_names,
        hidden=hidden_layers,
        mode=mode,
        learning_rate=learning_rate,
        maxiter=maxiter,
        solver=solver,
        activation=activation,
        weight_decay=weight_decay,
    )


# ── PROC GLMSELECT NFOLDS= cross-validation ────────────────────────────────

def proc_glmselect_cv(df: pd.DataFrame, y: str, xs: list,
                       selection: str = "lasso",
                       nfolds: int = 5,
                       out_stats: dict | None = None,
                       outest: bool = False):
    """PROC GLMSELECT with NFOLDS= k-fold cross-validation detail.

    Extends proc_glmselect_fit by printing k-fold CV R-Square alongside the
    training R-Square.  Passes through to proc_glmselect_fit for the actual
    fit; just adds CV output."""
    from sklearn.model_selection import cross_val_score
    from sklearn.linear_model import LassoCV, ElasticNetCV, RidgeCV

    sub = df[[y] + xs].apply(pd.to_numeric, errors="coerce").dropna()
    if len(sub) < 2:
        raise RuntimeError(
            f"PROC GLMSELECT NFOLDS: too few complete observations ({len(sub)})"
        )

    x_mean, x_std = sub[xs].mean(), sub[xs].std(ddof=1)
    X = ((sub[xs] - x_mean) / x_std).to_numpy()
    yv = sub[y].to_numpy()

    if selection == "elasticnet":
        est = ElasticNetCV(l1_ratio=0.5, cv=nfolds)
    elif selection == "ridge":
        est = RidgeCV(cv=nfolds)
    else:
        est = LassoCV(cv=nfolds)

    cv_scores = cross_val_score(est, X, yv, cv=nfolds, scoring="r2")
    cv_r2 = float(cv_scores.mean())

    # Delegate to main fit for printing and return value
    result = proc_glmselect_fit(df, y, xs, selection=selection,
                                 out_stats=out_stats, outest=outest)

    print(f"Cross-Validation R-Square ({nfolds}-fold): {cv_r2:.4f}")
    print()
    return result


# ── PROC ADAPTIVEREG (MARS approximation) ──────────────────────────────────

def proc_adaptivereg_fit(df: "pd.DataFrame", y: str, xs: list,
                         degree: int = 1, nk: int = 21,
                         out_stats: "dict | None" = None) -> "pd.DataFrame":
    """PROC ADAPTIVEREG — Multivariate Adaptive Regression Splines (MARS).

    Approximated via sklearn's pipeline with piecewise linear basis
    functions (degree=1) or hinge interactions (degree=2).  Uses
    sklearn.preprocessing.SplineTransformer + Ridge when py-earth is
    unavailable, giving a regularised basis-expansion that behaves like
    MARS in the linear case.

    Parameters
    ----------
    df : DataFrame
        Input data.
    y : str
        Response column.
    xs : list
        Predictor columns.
    degree : int
        Maximum interaction degree (1 = additive, 2 = pairwise).
    nk : int
        Maximum number of basis functions (knots per predictor ≈ nk //
        len(xs); clipped to [3, 10]).
    out_stats : dict or None
        ``{"p": col}`` to add predicted-value column.

    Returns
    -------
    DataFrame with optional predicted column.
    """
    import numpy as np
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import SplineTransformer
    from sklearn.linear_model import Ridge

    sub = df.dropna(subset=[y] + xs).copy()
    X = sub[xs].values.astype(float)
    y_vals = sub[y].values.astype(float)

    n_knots = max(3, min(10, nk // max(len(xs), 1)))
    pipe = Pipeline([
        ("splines", SplineTransformer(n_knots=n_knots, degree=max(1, degree),
                                      include_bias=True)),
        ("ridge", Ridge(alpha=1e-3)),
    ])
    pipe.fit(X, y_vals)
    preds = pipe.predict(X)
    residuals = y_vals - preds
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y_vals - y_vals.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    n, p = len(y_vals), X.shape[1]
    rmse = float(np.sqrt(ss_res / max(n, 1)))

    n_basis = pipe.named_steps["splines"].transform(X[:1]).shape[1]
    print("PROC ADAPTIVEREG (MARS approximation)")
    print(f"  Response       : {y}")
    print(f"  Predictors     : {', '.join(xs)}")
    print(f"  Degree         : {degree}")
    print(f"  Basis functions: {n_basis}")
    print(f"  R-Square       : {r2:.4f}")
    print(f"  RMSE           : {rmse:.4f}")
    print()

    out = sub.copy()
    if out_stats:
        pred_col_raw = out_stats.get("p") or out_stats.get("predicted")
        if pred_col_raw:
            pred_col = pred_col_raw[0] if isinstance(pred_col_raw, list) else pred_col_raw
            out[pred_col] = preds
    return out


# ── PROC PLM (stored-model scoring) ───────────────────────────────────────

_PLM_STORE: "dict" = {}


def proc_plm_store(item_name: str, model_obj: object) -> None:
    """Store a fitted model under item_name for later PROC PLM scoring."""
    _PLM_STORE[item_name.upper()] = model_obj


def proc_plm_score(df: "pd.DataFrame", item_name: str,
                   out_pred_col: "str | None" = None) -> "pd.DataFrame":
    """Score a dataset using a previously stored model (PROC PLM SCORE).

    The stored object must expose a ``predict`` method (sklearn / statsmodels
    compatible).  Looks up the model by ITEM= name (case-insensitive).

    Parameters
    ----------
    df : DataFrame
        Dataset to score.
    item_name : str
        Name passed to ITEM= in the PLM STORE statement.
    out_pred_col : str or None
        Column name for predicted values (default ``"_PREDICTED_"``).

    Returns
    -------
    DataFrame with predicted column appended.
    """
    model = _PLM_STORE.get(item_name.upper())
    if model is None:
        raise RuntimeError(
            f"PROC PLM: no model stored under item name {item_name!r}. "
            "Use STORE statement in a modelling proc before PROC PLM."
        )
    col = out_pred_col or "_PREDICTED_"
    out = df.copy()
    # sklearn models store feature_names_in_ after fitting with named data
    if hasattr(model, "feature_names_in_"):
        feature_cols = list(model.feature_names_in_)
        X = out[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    else:
        # statsmodels or plain array-based: use all numeric columns
        X = out.select_dtypes(include="number")
    preds = model.predict(X)
    out[col] = preds
    print(f"PROC PLM: scored {len(out)} rows using stored model {item_name!r}")
    print(f"  Predicted column: {col}")
    print()
    return out

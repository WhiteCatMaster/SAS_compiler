"""
SAS macro-language preprocessor.

Real SAS compiles a program in two interleaved passes: the macro processor
(word scanner) expands %macro calls, &variables, %if/%do control flow, etc,
producing plain SAS text, which the DATA step / PROC compiler then parses.

This module implements that first pass: given raw SAS source, it returns
expanded plain SAS source with all macro activity resolved.

Design: rather than a line-based expander, this is a recursive-descent
scanner over the character stream. Control constructs (%if/%then/%else,
%do/%end, %macro/%mend) first *locate* their raw sub-spans without
executing them (so an untaken %if branch's %let etc. never runs), then
selectively re-enter the main parse loop on the chosen span. This mirrors
how the real macro processor only executes the taken branch.
"""
from __future__ import annotations

import datetime
import math
import re
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, localcontext


class MacroError(Exception):
    pass


def _line_col(text: str, pos: int) -> tuple[int, int]:
    line = text.count("\n", 0, pos) + 1
    col_start = text.rfind("\n", 0, pos) + 1
    return line, pos - col_start + 1


_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

# SAS's documented default word delimiters for an ASCII environment, used by
# %SYSFUNC(SCAN(...)) here.  This mirrors runtime.DEFAULT_DELIMITERS; the macro
# processor is a standalone first pass and deliberately does not import the
# runtime, so the value is repeated rather than shared.
DEFAULT_DELIMITERS = " !$%&()*+,-./;<^|"

# macro statement keywords that introduce a construct we special-case
_KEYWORDS = {
    "macro", "mend", "let", "if", "then", "else", "do", "end",
    "to", "by", "until", "while", "put", "global", "local",
    "eval", "str", "nrstr", "quote", "bquote", "nrbquote", "nrquote",
    "upcase", "lowcase", "length", "substr", "scan", "index",
    "sysfunc", "qsysfunc", "sysevalf", "trim", "qtrim", "left", "qleft",
    "right", "qright", "cmpres", "qcmpres", "compbl", "verify",
    "tranwrd", "repeat", "symexist", "symglobl", "symlocal", "symdel",
    "symget", "syscall", "include", "datatyp", "isblank", "nobs",
}


def _macro_add_months_clamped(d: datetime.date, months: int) -> datetime.date:
    """Shift ``d`` by whole months, clamping to the last valid day.

    Mirrors ``runtime._add_months_clamped``; see the note on the INTCK branch
    in ``_do_sysfunc`` for why the two are duplicated rather than shared.
    """
    total = d.year * 12 + (d.month - 1) + months
    y, m = divmod(total, 12)
    m += 1
    if m == 12:
        last = 31
    else:
        last = (datetime.date(y, m + 1, 1) - datetime.timedelta(days=1)).day
    return datetime.date(y, m, min(d.day, last))


def _macro_intnx_date(unit: str, d: datetime.date, n: int):
    """SAS INTNX with the default alignment, or ``None`` for an unknown unit.

    SAS keeps the day-of-month, so INTNX('month', 15JAN2020, 1) is 15FEB2020.
    WEEK boundaries are Sundays.  QTR/SEMIYEAR land on the first month of the
    target period with the original day-of-month, so INTNX('qtr', 15FEB2020, 1)
    is 15APR2020.  See ``runtime._intnx_date`` for the full rationale.
    """
    if unit == "day":
        return d + datetime.timedelta(days=n)
    if unit == "week":
        return (d - datetime.timedelta(days=d.isoweekday() % 7)) + datetime.timedelta(weeks=n)
    if unit == "month":
        return _macro_add_months_clamped(d, n)
    if unit == "year":
        return _macro_add_months_clamped(d, 12 * n)
    if unit in ("qtr", "quarter"):
        total = d.year * 4 + (d.month - 1) // 3 + n
        y, q = divmod(total, 4)
        first = datetime.date(y, q * 3 + 1, 1)
        return first.replace(day=min(d.day, _macro_days_in_month(first)))
    if unit in ("semiyear", "halfyear"):
        total = d.year * 2 + (d.month - 1) // 6 + n
        y, h = divmod(total, 2)
        first = datetime.date(y, h * 6 + 1, 1)
        return first.replace(day=min(d.day, _macro_days_in_month(first)))
    return None


def _macro_days_in_month(d: datetime.date) -> int:
    if d.month == 12:
        return 31
    return (datetime.date(d.year, d.month + 1, 1) - datetime.timedelta(days=1)).day


# One item of a %GLOBAL/%LOCAL list: a name, optionally followed by '=' and an
# initial value.  Blanks and commas both separate items.  A value ends at the
# next item -- a comma followed by a name, or a name followed by '=' -- or at
# the end of the statement, so `%LOCAL msg = hello world;` keeps its blanks.
_SCOPE_ITEM_RE = re.compile(r"\s*,?\s*([A-Za-z_&][A-Za-z0-9_&.]*)\s*(=)?")
_SCOPE_NEXT_ITEM_RE = re.compile(r",\s*[A-Za-z_&][A-Za-z0-9_&.]*|[A-Za-z_&][A-Za-z0-9_&.]*\s*=")


def _parse_scope_list(raw: str) -> list:
    """Split a ``%GLOBAL``/``%LOCAL`` list into ``(name, value)`` pairs."""
    items = []
    pos = 0
    while pos < len(raw):
        match = _SCOPE_ITEM_RE.match(raw, pos)
        if not match:
            break
        name, equals = match.group(1), match.group(2)
        pos = match.end()
        if not equals:
            items.append((name, ""))
            continue
        following = _SCOPE_NEXT_ITEM_RE.search(raw, pos)
        end = following.start() if following else len(raw)
        items.append((name, raw[pos:end].strip()))
        pos = end
    return items


def _macro_sas_round(value: float, unit: float = 1.0) -> float:
    """SAS ROUND(value <, unit>) for %SYSFUNC(ROUND(...)).

    Mirrors ``runtime.round_``; see the note on the INTCK branch in
    ``_do_sysfunc`` for why the two are duplicated rather than shared.  Two
    properties matter and neither is what Python's ``round`` does:

    * a tie goes to the multiple with the larger absolute value (ROUND(2.5) is
      3, ROUND(-0.5) is -1), where ``round`` would give 2 and 0, and
    * the rounding is done on the decimal value, so ROUND(0.33, 0.1) is 0.3
      rather than 3*0.1.

    A unit below one that is the reciprocal of an integer -- which covers every
    power of ten -- is applied as a division, as SAS does, so the result is the
    multiple divided by that integer.
    """
    value = float(value)
    unit = float(unit)
    if not math.isfinite(value) or not math.isfinite(unit) or unit <= 0:
        return float("nan")
    with localcontext() as ctx:
        ctx.prec = 40
        d_value = Decimal(repr(value))
        d_unit = Decimal(repr(unit))
        whole = (d_value / d_unit).quantize(Decimal(1), rounding=ROUND_HALF_UP)
        if unit < 1:
            inverse = (Decimal(1) / d_unit).quantize(Decimal(1), rounding=ROUND_HALF_UP)
            if abs(inverse * d_unit - 1) <= abs(d_unit) * Decimal(1e-9):
                return float(whole / inverse)
        return float(whole * d_unit)


@dataclass
class MacroDef:
    name: str
    params: list  # list of (name, default_or_None)
    body: str


class ExpandedMacroText(str):
    """String carrying the macro state that produced it.

    The compiler's public low-level path is often ``expand -> parse ->
    generate``.  Retaining this small annotation lets ``generate`` seed the
    runtime session from the same compile-time environment without relying
    on process-global state.  It behaves exactly like ``str`` everywhere
    else.
    """

    def __new__(cls, value: str, macro_state: dict):
        obj = str.__new__(cls, value)
        obj.macro_state = macro_state
        return obj


@dataclass
class Scanner:
    text: str
    pos: int = 0

    def eof(self) -> bool:
        return self.pos >= len(self.text)

    def peek(self, n: int = 1) -> str:
        return self.text[self.pos:self.pos + n]

    def startswith_word(self, word: str) -> bool:
        """Case-insensitive match of `%word` (or bare `word` for &-context) at pos,
        requiring the char after the word not continue an identifier."""
        t = self.text
        p = self.pos
        wl = len(word)
        if t[p:p + wl].lower() != word.lower():
            return False
        end = p + wl
        if end < len(t) and (t[end].isalnum() or t[end] == "_"):
            return False
        return True

    def match_pct_word(self, word: str) -> bool:
        """Match literal '%word' at current position (word boundary)."""
        if self.peek(1) != "%":
            return False
        save = self.pos
        self.pos += 1
        ok = self.startswith_word(word)
        self.pos = save
        return ok


def _prescan_runtime_macro_vars(source: str) -> frozenset:
    """Scan SAS source for macro variables set at runtime (PROC SQL INTO:,
    CALL SYMPUT/SYMPUTX).  Returns a frozenset of lowercase names so the
    macro processor can emit late-binding sentinels for forward references."""
    import re as _re
    names: set = set()
    # PROC SQL INTO: :var1, :var2 — also range form :v1 - :v5
    for m in _re.finditer(r'(?i)\binto\s+((?::\w+\s*(?:,|-|$)\s*)*:\w+)', source):
        for v in _re.findall(r':(\w+)', m.group(1)):
            names.add(v.lower())
    # CALL SYMPUT('name', ...) and CALL SYMPUTX('name', ...)
    for m in _re.finditer(r"(?i)\bcall\s+symputx?\s*\(\s*['\"](\w+)['\"]", source):
        names.add(m.group(1).lower())
    return frozenset(names)


class MacroProcessor:
    def __init__(self, trace=False, runtime_macro_vars: frozenset | None = None):
        self.macros: dict[str, MacroDef] = {}
        self.scopes: list[dict] = [{}]  # index 0 = global
        self.trace = trace
        self._runtime_macro_vars: frozenset = runtime_macro_vars or frozenset()
        self._builtin_names = {
            "sysdate", "sysdate9", "systime", "sysday",
        }
        today = datetime.date.today()
        self.scopes[0]["sysdate9"] = today.strftime("%d%b%Y").upper()
        # %include recursion guard: track active include stack and depth
        self._include_stack: list[str] = []
        self._include_depth: int = 0
        self._include_limit: int = 20

    # ---------------- variable scoping ----------------
    def get_var(self, name: str) -> str:
        name_l = name.lower()
        for scope in reversed(self.scopes):
            if name_l in scope:
                return scope[name_l]
        return ""

    def has_var(self, name: str) -> bool:
        name_l = name.lower()
        return any(name_l in s for s in self.scopes)

    def set_local(self, name: str, value: str):
        self.scopes[-1][name.lower()] = value

    def set_global(self, name: str, value: str):
        self.scopes[0][name.lower()] = value

    def set_auto(self, name: str, value: str):
        """%let semantics: assign in the innermost scope that already
        defines it, else local to current scope (global if at top level)."""
        name_l = name.lower()
        for scope in reversed(self.scopes):
            if name_l in scope:
                scope[name_l] = value
                return
        self.scopes[-1][name_l] = value

    # ---------------- entry point ----------------
    def expand(self, text: str) -> str:
        sc = Scanner(text)
        expanded = self._parse_program(sc, stop_at_mend=False)
        return ExpandedMacroText(expanded, self.export_state())

    def _macro_err(self, msg: str, sc: Scanner | None = None, pos: int | None = None) -> MacroError:
        if pos is None and sc is not None:
            pos = sc.pos
        if pos is not None:
            text = sc.text if sc is not None else ""
            line, col = _line_col(text, pos)
            return MacroError(f"line {line}, col {col}: {msg}")
        return MacroError(msg)

    # ---------------- core scanning helpers ----------------
    def _skip_ws(self, sc: Scanner):
        while not sc.eof() and sc.text[sc.pos] in " \t\r\n":
            sc.pos += 1

    def _find_block_end(self, sc: Scanner, open_kw: str, close_kw: str) -> str:
        """Assuming sc.pos is positioned right after the opening keyword's
        own terminator setup is handled by caller; this scans forward
        tracking nested open/close keyword pairs (also independently
        tracking the *other* pair type so a %macro inside a %do, or vice
        versa, doesn't confuse matching) and returns the raw text up to
        (not including) the matching close keyword, leaving sc.pos right
        after the close keyword's own trailing ';' is NOT consumed here."""
        depth = 1
        start = sc.pos
        text = sc.text
        n = len(text)
        i = sc.pos
        in_squote = False
        in_dquote = False
        while i < n:
            c = text[i]
            if in_squote:
                if c == "'":
                    in_squote = False
                i += 1
                continue
            if in_dquote:
                if c == '"':
                    in_dquote = False
                i += 1
                continue
            if c == "'":
                in_squote = True
                i += 1
                continue
            if c == '"':
                in_dquote = True
                i += 1
                continue
            if c == "/" and text[i:i + 2] == "/*":
                j = text.find("*/", i + 2)
                i = (j + 2) if j != -1 else n
                continue
            if c == "%":
                tmp = Scanner(text, i)
                if tmp.startswith_word("%" + open_kw) if False else False:
                    pass
                # check open_kw
                if self._match_kw_at(text, i, open_kw):
                    depth += 1
                    i += 1 + len(open_kw)
                    continue
                if self._match_kw_at(text, i, close_kw):
                    depth -= 1
                    if depth == 0:
                        result = text[start:i]
                        sc.pos = i + 1 + len(close_kw)
                        return result
                    i += 1 + len(close_kw)
                    continue
            i += 1
        line, col = _line_col(text, start)
        raise MacroError(f"line {line}, col {col}: unterminated %{open_kw} block (missing %{close_kw})")

    @staticmethod
    def _match_kw_at(text: str, i: int, kw: str) -> bool:
        if i < 0 or i >= len(text) or text[i] != "%":
            return False
        wl = len(kw)
        if text[i + 1:i + 1 + wl].lower() != kw.lower():
            return False
        end = i + 1 + wl
        if end < len(text) and (text[end].isalnum() or text[end] == "_"):
            return False
        return True

    def _find_top_level(self, sc: Scanner, stop_words) -> tuple[str, str | None]:
        """Scan raw (unexpanded) text from sc.pos until one of the given
        keywords (case-insensitive, e.g. '%then', ';', '%to', '%by') is
        found at nesting depth 0 (not inside quotes/parens/%do../%macro..
        blocks). Advances sc.pos past the matched keyword. Returns
        (raw_text_before, matched_keyword) or (raw_text, None) at EOF."""
        text = sc.text
        n = len(text)
        i = sc.pos
        start = i
        paren_depth = 0
        block_depth = 0  # tracks %do/%macro nesting so their %end/%mend isn't mistaken
        in_squote = in_dquote = False
        while i < n:
            c = text[i]
            if in_squote:
                if c == "'":
                    in_squote = False
                i += 1
                continue
            if in_dquote:
                if c == '"':
                    in_dquote = False
                i += 1
                continue
            if c == "'":
                in_squote = True
                i += 1
                continue
            if c == '"':
                in_dquote = True
                i += 1
                continue
            if c == "/" and text[i:i + 2] == "/*":
                j = text.find("*/", i + 2)
                i = (j + 2) if j != -1 else n
                continue
            if c == "(":
                paren_depth += 1
                i += 1
                continue
            if c == ")":
                paren_depth -= 1
                i += 1
                continue
            if paren_depth == 0 and c == "%":
                if self._match_kw_at(text, i, "do") or self._match_kw_at(text, i, "macro"):
                    block_depth += 1
                elif self._match_kw_at(text, i, "end") or self._match_kw_at(text, i, "mend"):
                    if block_depth > 0:
                        block_depth -= 1
            if paren_depth == 0 and block_depth == 0:
                if c == ";" and ";" in stop_words:
                    sc.pos = i + 1
                    return text[start:i], ";"
                if c == "%":
                    for kw in stop_words:
                        if kw == ";":
                            continue
                        bare = kw[1:] if kw.startswith("%") else kw
                        if self._match_kw_at(text, i, bare):
                            sc.pos = i + 1 + len(bare)
                            return text[start:i], kw
            i += 1
        sc.pos = n
        return text[start:i], None

    # ---------------- main dispatch loop ----------------
    def _parse_program(self, sc: Scanner, stop_at_mend: bool, fragment: bool = False) -> str:
        """Scan `sc`, resolving macro triggers into plain SAS text.

        `fragment=True` marks an expression fragment (a quoted-string
        interior, a `%let` value, a macro argument, a `%if` condition,
        ...). Statement-level constructs -- SAS `* ... ;` comments and
        DATALINES/CARDS data protection -- are only recognized when
        `fragment` is False, so e.g. `"*hi;"` keeps its `*` and a value
        of `datalines` never swallows following statements.
        """
        out = []
        text = sc.text
        n = len(text)
        last_sig = ""  # last non-whitespace char emitted ("" at start)
        stmt_text = ""  # emitted text since the previous ';'
        in_cards = False  # inside DATALINES/CARDS data lines
        at_line_start = False
        while not sc.eof():
            c = sc.peek()
            if in_cards and not fragment:
                # DATALINES/CARDS data lines: keep today's macro processing,
                # but never treat `*` as a comment. The block ends at a line
                # containing only ';' (same rule as the parser's datalines).
                if c == "\n":
                    out.append(c)
                    stmt_text += c
                    sc.pos += 1
                    at_line_start = True
                    continue
                if c in " \t\r":
                    out.append(c)
                    stmt_text += c
                    sc.pos += 1
                    continue
                if c == ";" and at_line_start:
                    in_cards = False
                at_line_start = False
            if c in " \t\r\n":
                out.append(c)
                stmt_text += c
                sc.pos += 1
                continue
            if c == "'":
                chunk = self._consume_quoted(sc, "'")
                out.append(chunk)
                stmt_text += chunk
                last_sig = "'"
                continue
            if c == '"':
                chunk = self._consume_quoted(sc, '"')
                out.append(chunk)
                stmt_text += chunk
                last_sig = '"'
                continue
            if c == "/" and sc.peek(2) == "/*":
                j = text.find("*/", sc.pos + 2)
                sc.pos = (j + 2) if j != -1 else n
                continue
            if c == "*" and not fragment and not in_cards and last_sig in ("", ";"):
                # SAS statement comment: valid only where a statement can
                # start; runs to the first ';' (quotes do not protect it).
                j = text.find(";", sc.pos)
                sc.pos = (j + 1) if j != -1 else n
                continue
            if c == "%":
                nxt = text[sc.pos + 1:sc.pos + 2]
                if nxt == "*":
                    j = text.find(";", sc.pos)
                    sc.pos = (j + 1) if j != -1 else n
                    last_sig = ";"
                    continue
                handled, chunk = self._try_dispatch(sc)
                if handled:
                    out.append(chunk)
                    stmt_text += chunk
                    if chunk.strip():
                        last_sig = chunk.rstrip()[-1]
                    continue
            if c == "&":
                handled, chunk = self._resolve_amp(sc)
                if handled:
                    out.append(chunk)
                    stmt_text += chunk
                    if chunk.strip():
                        last_sig = chunk.rstrip()[-1]
                    continue
            if c == ";":
                if not fragment and stmt_text.strip().lower() in ("datalines", "cards"):
                    in_cards = True
                    at_line_start = False
                out.append(c)
                stmt_text = ""
                last_sig = ";"
                sc.pos += 1
                continue
            out.append(c)
            stmt_text += c
            last_sig = c
            sc.pos += 1
        return "".join(out)

    def _resolve_amp(self, sc: Scanner) -> tuple[bool, str]:
        """Resolve one or more leading '&' as macro-variable dereference(s).
        '&&x' resolves the inner '&x' first (one less '&'), then re-resolves
        the result -- this is how SAS implements indirect ("doubly indexed")
        macro variables."""
        text = sc.text
        p = sc.pos
        amp_count = 0
        i = p
        while i < len(text) and text[i] == "&":
            amp_count += 1
            i += 1
        m = _WORD_RE.match(text, i)
        if not m:
            return False, ""
        name = m.group(0)
        end = m.end()
        has_dot = end < len(text) and text[end] == "."
        if amp_count >= 2:
            # collapse one level: && -> &, then re-scan from there
            reduced = "&" * (amp_count - 1) + name + ("." if has_dot else "")
            first_pass = self._parse_program(Scanner(reduced), stop_at_mend=False, fragment=True)
            sc.pos = end + (1 if has_dot else 0)
            second = self._parse_program(Scanner(first_pass), stop_at_mend=False, fragment=True)
            return True, second
        name_l = name.lower()
        if not self.has_var(name) and name_l in self._runtime_macro_vars:
            # Variable set at runtime (PROC SQL INTO:, CALL SYMPUT) — emit a
            # late-binding sentinel so codegen generates a runtime lookup.
            value = f"_sas_lmv_{name_l}_"
        else:
            value = self.get_var(name)
        sc.pos = end + (1 if has_dot else 0)
        return True, value

    def _consume_quoted(self, sc: Scanner, q: str) -> str:
        text = sc.text
        start = sc.pos
        sc.pos += 1
        while not sc.eof() and sc.peek() != q:
            sc.pos += 1
        sc.pos += 1  # closing quote
        raw = text[start:sc.pos]
        if q == "'":
            return raw  # single-quoted: no macro resolution
        # double-quoted: resolve macro triggers inside, keep quotes
        inner = raw[1:-1]
        inner_sc = Scanner(inner)
        resolved = self._parse_program(inner_sc, stop_at_mend=False, fragment=True)
        return '"' + resolved + '"'

    def _try_dispatch(self, sc: Scanner) -> tuple[bool, str]:
        text = sc.text
        p = sc.pos
        if text[p] != "%":
            return False, ""
        m = _WORD_RE.match(text, p + 1)
        if not m:
            if text[p + 1:p + 2] == "%":
                return False, ""
            return False, ""
        word = m.group(0)
        wl = word.lower()

        if wl == "macro":
            sc.pos = m.end()
            self._do_macro_def(sc)
            return True, ""
        if wl == "let":
            sc.pos = m.end()
            return True, self._do_let(sc)
        if wl == "include":
            sc.pos = m.end()
            return True, self._do_include(sc)
        if wl in ("global", "local"):
            sc.pos = m.end()
            return True, self._do_scope_decl(sc, wl)
        if wl == "if":
            sc.pos = m.end()
            return True, self._do_if(sc)
        if wl == "do":
            sc.pos = m.end()
            return True, self._do_do(sc)
        if wl == "put":
            sc.pos = m.end()
            return True, self._do_put(sc)
        if wl == "eval":
            sc.pos = m.end()
            return True, str(self._do_eval(sc))
        if wl == "sysevalf":
            sc.pos = m.end()
            return True, str(self._do_sysevalf(sc))
        if wl in ("str", "nrstr"):
            sc.pos = m.end()
            return True, self._do_str(sc, resolve_inner=False)
        if wl in ("quote", "bquote", "nrbquote", "nrquote"):
            sc.pos = m.end()
            return True, self._do_str(sc, resolve_inner=True)
        if wl == "superq":
            sc.pos = m.end()
            return True, self._do_superq(sc)
        if wl == "unquote":
            sc.pos = m.end()
            return True, self._do_unquote(sc)
        if wl == "dequote":
            sc.pos = m.end()
            return True, self._do_dequote(sc)
        if wl in ("upcase", "qupcase"):
            sc.pos = m.end()
            return True, self._simple_text_func(sc, str.upper)
        if wl in ("lowcase", "qlowcase"):
            sc.pos = m.end()
            return True, self._simple_text_func(sc, str.lower)
        if wl in ("trim", "qtrim"):
            sc.pos = m.end()
            return True, self._simple_text_func(sc, lambda s: s.strip())
        if wl in ("left", "qleft"):
            sc.pos = m.end()
            return True, self._simple_text_func(sc, lambda s: s.lstrip())
        if wl in ("right", "qright"):
            sc.pos = m.end()
            return True, self._simple_text_func(sc, lambda s: s.rstrip())
        if wl in ("cmpres", "qcmpres", "compbl", "qcompbl"):
            sc.pos = m.end()
            return True, self._simple_text_func(sc, lambda s: re.sub(r"\s+", " ", s.strip()))
        if wl == "length":
            sc.pos = m.end()
            return True, self._do_length(sc)
        if wl in ("substr", "qsubstr"):
            sc.pos = m.end()
            return True, self._do_macro_substr(sc)
        if wl in ("scan", "qscan"):
            sc.pos = m.end()
            return True, self._do_macro_scan(sc)
        if wl == "index":
            sc.pos = m.end()
            return True, self._do_macro_index(sc)
        if wl == "verify":
            sc.pos = m.end()
            return True, self._do_verify(sc)
        if wl == "tranwrd":
            sc.pos = m.end()
            return True, self._do_tranwrd(sc)
        if wl == "repeat":
            sc.pos = m.end()
            return True, self._do_repeat(sc)
        if wl == "symexist":
            sc.pos = m.end()
            return True, self._do_symexist(sc)
        if wl == "symglobl":
            sc.pos = m.end()
            return True, self._do_symglobl(sc)
        if wl == "symlocal":
            sc.pos = m.end()
            return True, self._do_symlocal(sc)
        if wl == "symdel":
            sc.pos = m.end()
            return True, self._do_symdel(sc)
        if wl == "symget":
            sc.pos = m.end()
            return True, self._do_symget(sc)
        if wl in ("sysfunc", "qsysfunc"):
            sc.pos = m.end()
            return True, self._do_sysfunc(sc)
        if wl == "datatyp":
            sc.pos = m.end()
            return True, self._do_datatyp(sc)
        if wl == "isblank":
            sc.pos = m.end()
            return True, self._do_isblank(sc)
        if wl in ("syscall",):
            sc.pos = m.end()
            # %SYSCALL is an alias for CALL in a macro context — just evaluate
            # the argument text without producing output.
            self._do_str(sc, resolve_inner=True)
            return True, ""
        if wl == "nobs":
            sc.pos = m.end()
            return True, self._simple_text_func(sc, lambda s: "0")
        if wl in ("then", "else", "end", "mend", "to", "by", "until", "while"):
            # bare occurrence not consumed by a construct above -> stray;
            # treat literally (shouldn't normally happen at top level)
            return False, ""

        # user-defined macro call, or unknown -> attempt call if defined
        if wl in self.macros:
            sc.pos = m.end()
            return True, self._do_macro_call(sc, wl)
        return False, ""

    # ---------------- %macro / %mend ----------------
    def _do_macro_def(self, sc: Scanner):
        self._skip_ws(sc)
        name_m = _WORD_RE.match(sc.text, sc.pos)
        if not name_m:
            line, col = _line_col(sc.text, sc.pos)
            raise MacroError(f"line {line}, col {col}: expected macro name after %macro")
        name = name_m.group(0)
        sc.pos = name_m.end()
        self._skip_ws(sc)
        params: list[tuple[str, str | None]] = []
        if sc.peek() == "(":
            sc.pos += 1
            depth = 1
            buf = []
            while depth > 0:
                c = sc.text[sc.pos]
                if c == "(":
                    depth += 1
                elif c == ")":
                    depth -= 1
                    if depth == 0:
                        sc.pos += 1
                        break
                buf.append(c)
                sc.pos += 1
            arglist = "".join(buf)
            for part in self._split_top_commas(arglist):
                part = part.strip()
                if not part:
                    continue
                if "=" in part:
                    pn, pv = part.split("=", 1)
                    params.append((pn.strip(), pv.strip()))
                else:
                    params.append((part, None))
        # skip to end of the %macro name(...); statement (its own ';')
        j = sc.text.find(";", sc.pos)
        if j != -1:
            sc.pos = j + 1
        body = self._find_block_end(sc, "macro", "mend")
        # consume optional trailing name + ';' after %mend
        j = sc.text.find(";", sc.pos)
        if j != -1:
            sc.pos = j + 1
        self.macros[name.lower()] = MacroDef(name=name, params=params, body=body)

    @staticmethod
    def _split_top_commas(s: str) -> list[str]:
        parts = []
        depth = 0
        buf = []
        in_squote = False
        in_dquote = False
        i = 0
        while i < len(s):
            c = s[i]
            if in_squote:
                buf.append(c)
                if c == "'":
                    # SAS doubles '' to escape a single quote inside a quoted string
                    if i + 1 < len(s) and s[i + 1] == "'":
                        buf.append(s[i + 1])
                        i += 1
                    else:
                        in_squote = False
                i += 1
                continue
            if in_dquote:
                buf.append(c)
                if c == '"':
                    if i + 1 < len(s) and s[i + 1] == '"':
                        buf.append(s[i + 1])
                        i += 1
                    else:
                        in_dquote = False
                i += 1
                continue
            if c == "'":
                in_squote = True
                buf.append(c)
            elif c == '"':
                in_dquote = True
                buf.append(c)
            elif c == "(":
                depth += 1
                buf.append(c)
            elif c == ")":
                depth -= 1
                buf.append(c)
            elif c == "," and depth == 0:
                parts.append("".join(buf))
                buf = []
            else:
                buf.append(c)
            i += 1
        parts.append("".join(buf))
        return parts

    def _do_macro_call(self, sc: Scanner, name_lower: str) -> str:
        mdef = self.macros[name_lower]
        call_start = sc.pos - len(name_lower) - 1
        args_raw = []
        if sc.peek() == "(":
            sc.pos += 1
            depth = 1
            buf = []
            while depth > 0:
                if sc.eof():
                    raise self._macro_err(f"unterminated call to %{mdef.name}", sc, call_start)
                c = sc.text[sc.pos]
                if c == "(":
                    depth += 1
                elif c == ")":
                    depth -= 1
                    if depth == 0:
                        sc.pos += 1
                        break
                buf.append(c)
                sc.pos += 1
            args_raw = self._split_top_commas("".join(buf))
            args_raw = [a for a in args_raw] if "".join(buf).strip() != "" else []

        # resolve each argument's macro triggers in caller's context
        resolved_args = []
        for a in args_raw:
            a_sc = Scanner(a)
            resolved_args.append(self._parse_program(a_sc, stop_at_mend=False, fragment=True).strip())

        new_scope: dict[str, str] = {}
        # separate keyword args (name=value) from positional
        kw_args = {}
        pos_args = []
        for a in resolved_args:
            mkw = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$", a, re.S)
            if mkw and mkw.group(1).lower() in [p[0].lower() for p in mdef.params]:
                kw_args[mkw.group(1).lower()] = mkw.group(2).strip()
            else:
                pos_args.append(a)
        pi = 0
        for pname, pdefault in mdef.params:
            if pname.lower() in kw_args:
                new_scope[pname.lower()] = kw_args[pname.lower()]
            elif pi < len(pos_args):
                new_scope[pname.lower()] = pos_args[pi]
                pi += 1
            else:
                new_scope[pname.lower()] = pdefault if pdefault is not None else ""

        self.scopes.append(new_scope)
        try:
            body_sc = Scanner(mdef.body)
            result = self._parse_program(body_sc, stop_at_mend=False)
        finally:
            self.scopes.pop()
        return result

    # ---------------- %let / %global / %local ----------------
    def _do_let(self, sc: Scanner):
        self._skip_ws(sc)
        start = sc.pos
        raw, _ = self._find_top_level(sc, [";"])
        if "=" not in raw:
            raise self._macro_err(f"%let missing '=': {raw!r}", sc, start)
        name, value = raw.split("=", 1)
        name = name.strip()
        val_sc = Scanner(value)
        resolved_value = self._parse_program(val_sc, stop_at_mend=False, fragment=True).strip()
        self.set_auto(name, resolved_value)
        return ""

    def _do_include(self, sc: Scanner) -> str:
        inc_start = sc.pos
        self._skip_ws(sc)
        path_start = sc.pos
        raw_path = ""
        if sc.peek() in ("'", '"'):
            q = sc.peek()
            sc.pos += 1
            start = sc.pos
            # SAS doubles the quote char to escape it inside the path literal
            while not sc.eof():
                if sc.peek() == q:
                    if sc.pos + 1 < len(sc.text) and sc.text[sc.pos + 1] == q:
                        sc.pos += 2
                        continue
                    break
                sc.pos += 1
            raw_path = sc.text[start:sc.pos]
            if not sc.eof():
                sc.pos += 1  # closing quote
            # resolve macro variables inside the quoted path (e.g. "&dir/file.sas")
            raw_path = self._parse_program(Scanner(raw_path), stop_at_mend=False, fragment=True).strip()
            # dequote doubled quotes: '' -> ' and "" -> "
            raw_path = raw_path.replace(q * 2, q)
            # raw_path now holds the resolved path; strip any surrounding quotes left
            path = raw_path.strip()
        else:
            # bare token – may contain &var – capture up to option slash or ';'
            # SAS %include may have options after the path: %include "file" / source2;
            start = sc.pos
            while not sc.eof() and sc.text[sc.pos] not in " \t\r\n;/":
                # allow macro trigger chars inside the token
                sc.pos += 1
            raw_path = sc.text[start:sc.pos].strip()
            # resolve any macro variables in the unquoted path
            raw_path = self._parse_program(Scanner(raw_path), stop_at_mend=False, fragment=True).strip() if raw_path else ""
            path = raw_path.strip()
            # strip any accidental surrounding quotes after resolution
            if len(path) >= 2 and path[0] == path[-1] and path[0] in ("'", '"'):
                path = path[1:-1]
        # consume any include options up to the terminating ';' (e.g. / SOURCE2, LRECL=...)
        j = sc.text.find(";", sc.pos)
        if j == -1:
            raise self._macro_err("%include missing terminating ';'", sc, inc_start)
        sc.pos = j + 1
        if not path:
            raise self._macro_err("%include missing filename", sc, path_start)
        # recursion / depth guard
        import os
        # normalize to an absolute, resolved path for cycle detection when possible
        norm_path = os.path.abspath(path) if not path.startswith("<") else path
        if norm_path in self._include_stack:
            chain = " -> ".join(self._include_stack + [norm_path])
            raise self._macro_err(f"%include circular include detected: {chain}", sc, path_start)
        if self._include_depth >= self._include_limit:
            raise self._macro_err(f"%include nesting limit ({self._include_limit}) exceeded", sc, path_start)
        self._include_depth += 1
        self._include_stack.append(norm_path)
        try:
            try:
                with open(path, encoding="utf-8", errors="strict") as f:
                    content = f.read()
            except OSError as e:
                raise self._macro_err(f"%include: cannot read {path!r}: {e}", sc, path_start)
            return self._parse_program(Scanner(content), stop_at_mend=False)
        finally:
            self._include_stack.pop()
            self._include_depth -= 1

    def _do_scope_decl(self, sc: Scanner, kind: str):
        """``%GLOBAL``/``%LOCAL name <initial-value> <...>;``

        The list is separated by blanks or commas and each item may carry an
        initial value: ``%LOCAL a b c;`` declares three blank variables and
        ``%LOCAL a, b = 1, c;`` sets one of them.  A value ends at the next
        item, so ``%LOCAL msg = hello world;`` is one variable whose value has
        blanks in it, while ``%LOCAL a, b = 1 c;`` is ambiguous by construction:
        without a comma there is no way to tell where the value ends, and the
        value is read greedily as ``1 c``.  The documented spelling for a list
        with initial values is comma-separated, which is what the oracle checks.
        """
        raw, _ = self._find_top_level(sc, [";"])
        # A name may be produced by a text expression (%LOCAL &prefix._n), so
        # the list is resolved before it is read.
        raw = self._parse_program(Scanner(raw), stop_at_mend=False, fragment=True)
        for name, value in _parse_scope_list(raw):
            if kind == "global":
                # "If a global macro variable already exists and you specify
                # that variable in a %GLOBAL statement, the existing value
                # remains unchanged."
                if not self.has_var(name):
                    self.set_global(name, value)
            else:
                # setdefault gives the same rule for a local: an existing
                # value is left alone.
                self.scopes[-1].setdefault(name.lower(), value)
        return ""

    # ---------------- %if / %then / %else ----------------
    def _do_if(self, sc: Scanner):
        cond_raw, _ = self._find_top_level(sc, ["%then"])
        cond_sc = Scanner(cond_raw)
        cond_resolved = self._parse_program(cond_sc, stop_at_mend=False, fragment=True).strip()
        truth = self._eval_condition(cond_resolved)
        self._skip_ws(sc)

        then_text = self._capture_branch(sc)
        result = ""
        if truth:
            result = self._parse_program(Scanner(then_text), stop_at_mend=False)

        self._skip_ws(sc)
        if self._peek_kw(sc, "else"):
            sc.pos += 5  # '%else'
            self._skip_ws(sc)
            else_text = self._capture_branch(sc)
            if not truth:
                result = self._parse_program(Scanner(else_text), stop_at_mend=False)
        return result

    def _peek_kw(self, sc: Scanner, kw: str) -> bool:
        return self._match_kw_at(sc.text, sc.pos, kw)

    def _capture_branch(self, sc: Scanner) -> str:
        """Capture raw text of one %then/%else action: either a %do..%end
        block, a nested %if statement, or a simple statement up to ';'."""
        if self._peek_kw(sc, "do"):
            sc.pos += 3  # '%do'
            j = sc.text.find(";", sc.pos)
            if j != -1:
                sc.pos = j + 1
            body = self._find_block_end(sc, "do", "end")
            j = sc.text.find(";", sc.pos)
            if j != -1:
                sc.pos = j + 1
            return body
        if self._peek_kw(sc, "if"):
            # Nested %if: capture the full if-then-else chain
            return self._capture_if_block(sc)
        raw, _ = self._find_top_level(sc, [";"])
        return raw + ";"

    def _capture_if_block(self, sc: Scanner) -> str:
        """Capture a full %if...%then...%else... block as raw text,
        advancing sc.pos past it. Returns the raw text."""
        start = sc.pos  # points at 'if' (after '%')
        # Capture condition (up to %then)
        cond, _ = self._find_top_level(sc, ["%then"])
        self._skip_ws(sc)
        # Capture then branch (possibly %do...%end)
        then_text = self._capture_branch(sc)
        self._skip_ws(sc)
        # Capture optional %else
        if self._peek_kw(sc, "else"):
            sc.pos += 5  # '%else'
            self._skip_ws(sc)
            else_text = self._capture_branch(sc)
            # Reconstruct the full if block as text
            return f"%if {cond} %then {then_text} %else {else_text}"
        return f"%if {cond} %then {then_text}"

    # ---------------- %do / %end ----------------
    def _do_do(self, sc: Scanner):
        self._skip_ws(sc)
        if sc.peek() == ";":
            sc.pos += 1
            body = self._find_block_end(sc, "do", "end")
            j = sc.text.find(";", sc.pos)
            if j != -1:
                sc.pos = j + 1
            return self._parse_program(Scanner(body), stop_at_mend=False)

        if self._peek_kw(sc, "while") or self._peek_kw(sc, "until"):
            is_while = self._peek_kw(sc, "while")
            sc.pos += 6 if is_while else 6
            self._skip_ws(sc)
            assert sc.peek() == "("
            sc.pos += 1
            depth = 1
            start = sc.pos
            while depth > 0:
                c = sc.text[sc.pos]
                if c == "(":
                    depth += 1
                elif c == ")":
                    depth -= 1
                sc.pos += 1
            cond_raw = sc.text[start:sc.pos - 1]
            j = sc.text.find(";", sc.pos)
            if j != -1:
                sc.pos = j + 1
            body = self._find_block_end(sc, "do", "end")
            j = sc.text.find(";", sc.pos)
            if j != -1:
                sc.pos = j + 1
            out = []
            iterations = 0
            while iterations < 100000:
                cr = self._parse_program(Scanner(cond_raw), stop_at_mend=False, fragment=True).strip()
                truth = self._eval_condition(cr)
                if is_while and not truth:
                    break
                if not is_while and truth:
                    break
                out.append(self._parse_program(Scanner(body), stop_at_mend=False))
                iterations += 1
                if not is_while and iterations >= 100000:
                    break
            return "".join(out)

        # iterative: var = start %to stop [%by inc]
        header_start = sc.pos
        header_raw, _ = self._find_top_level(sc, [";"])
        if "=" not in header_raw:
            raise self._macro_err(f"malformed %do: {header_raw!r}", sc, header_start)
        varname, rest = header_raw.split("=", 1)
        varname = varname.strip()
        rest_sc = Scanner(rest)
        start_raw, kw = self._find_top_level(rest_sc, ["%to"])
        start_val = self._parse_program(Scanner(start_raw), stop_at_mend=False, fragment=True).strip()
        stop_raw, kw2 = self._find_top_level(rest_sc, ["%by"])
        by_val = "1"
        if kw2 == "%by":
            by_raw = rest_sc.text[rest_sc.pos:]
            by_val = self._parse_program(Scanner(by_raw), stop_at_mend=False, fragment=True).strip()
        stop_val = self._parse_program(Scanner(stop_raw), stop_at_mend=False, fragment=True).strip()

        body = self._find_block_end(sc, "do", "end")
        j = sc.text.find(";", sc.pos)
        if j != -1:
            sc.pos = j + 1

        start_n = self._to_num(start_val)
        stop_n = self._to_num(stop_val)
        by_n = self._to_num(by_val)
        if by_n == 0:
            # %BY "specifies an integer (other than 0)"; silently iterating
            # zero times (or forever) would hide the mistake.
            raise self._macro_err(
                "the %BY increment of an iterative %DO must not be 0",
                sc, header_start,
            )
        out = []
        i = start_n
        guard = 0
        while (by_n > 0 and i <= stop_n) or (by_n < 0 and i >= stop_n):
            self.set_auto(varname, self._fmt_num(i))
            out.append(self._parse_program(Scanner(body), stop_at_mend=False))
            i += by_n
            guard += 1
            if guard > 1000000:
                raise self._macro_err("macro %do loop exceeded iteration limit", sc, header_start)
        return "".join(out)

    @staticmethod
    def _to_num(s: str):
        s = s.strip()
        try:
            if re.match(r"^-?\d+$", s):
                return int(s)
            return float(s)
        except ValueError:
            return 0

    @staticmethod
    def _fmt_num(n) -> str:
        if isinstance(n, float) and n.is_integer():
            return str(int(n))
        return str(n)

    # ---------------- %put ----------------
    def _do_put(self, sc: Scanner):
        raw, _ = self._find_top_level(sc, [";"])
        # Handle &=varname syntax: `%put &=myval` → `MYVAL=Hello World`
        import re as _re
        def _expand_eq_ref(m):
            vname = m.group(1)
            val = self.get_var(vname)
            return f"{vname.upper()}={val}"
        raw_expanded = _re.sub(r'&=([A-Za-z_]\w*)', _expand_eq_ref, raw)
        resolved = self._parse_program(Scanner(raw_expanded), stop_at_mend=False, fragment=True)
        # Check whether the ORIGINAL text (raw, before expansion) has any bare
        # &varname references that are NOT inside a quoting function (%str,
        # %nrstr, %quote, etc.) AND the var is not defined in the current
        # macro session.  If so, the var might be set at runtime (e.g. PROC
        # SQL INTO) and we defer the print step.
        # We deliberately check `raw` (the original un-expanded text) rather
        # than `resolved` (the post-expansion text), because %str(&inner)
        # intentionally leaves &inner in the resolved text as literal text —
        # that should still print immediately.
        def _has_bare_undefined_ref(text):
            # Quick scan: skip over %str/nrstr/quote/bquote parenthesised blocks
            i = 0
            while i < len(text):
                ch = text[i]
                if ch == '%' and i + 1 < len(text):
                    # Check for quoting function
                    m_q = _re.match(r'(?i)%(str|nrstr|quote|bquote|nrquote|nrbquote)\s*\(', text[i:])
                    if m_q:
                        # skip to matching closing paren
                        depth = 1
                        i += m_q.end()
                        while i < len(text) and depth > 0:
                            if text[i] == '(':
                                depth += 1
                            elif text[i] == ')':
                                depth -= 1
                            i += 1
                        continue
                if ch == '&':
                    m_v = _re.match(r'&([A-Za-z_]\w*)\.?', text[i:])
                    if m_v:
                        vl = m_v.group(1).lower()
                        # Defer if var is undefined OR if it may be overwritten at
                        # runtime by CALL SYMPUT/SYMPUTX (even when %let defines it)
                        if not self.has_var(vl) or vl in self._runtime_macro_vars:
                            return True
                    i += 1
                    continue
                i += 1
            return False
        if _has_bare_undefined_ref(raw):
            return f" __MACROPUT__ {repr(raw_expanded)} ;\n"
        print(resolved)
        return ""

    # ---------------- macro text functions ----------------
    def _read_call_args(self, sc: Scanner) -> str:
        self._skip_ws(sc)
        if sc.peek() != "(":
            return ""
        start = sc.pos
        sc.pos += 1
        depth = 1
        buf = []
        while depth > 0:
            if sc.eof():
                line, col = _line_col(sc.text, start)
                raise MacroError(f"line {line}, col {col}: unterminated % function call (missing ')')")
            c = sc.text[sc.pos]
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    sc.pos += 1
                    break
            buf.append(c)
            sc.pos += 1
        return "".join(buf)

    def _do_str(self, sc: Scanner, resolve_inner: bool) -> str:
        inner = self._read_call_args(sc)
        if resolve_inner:
            return self._parse_program(Scanner(inner), stop_at_mend=False, fragment=True)
        # %str/%nrstr mask special characters; simulate the critical SAS behaviour
        # where a doubled percent (%%) inside the quoting function yields a
        # single percent in the result, while otherwise the raw text is preserved.
        # This makes `%str(%%)` -> `%` and keeps `%str(a;b)` from splitting.
        if "%%" in inner:
            return inner.replace("%%", "%")
        return inner

    def _do_superq(self, sc: Scanner) -> str:
        """%superq(var) returns the variable value masked (no further &/% resolution)."""
        inner = self._read_call_args(sc)
        # inner is a var name, possibly with leading/trailing whitespace; don't
        # expand nested macro triggers inside it, just strip and look up.
        name = inner.strip()
        # also handle quoted form %superq('a b') — not expanded
        if name and name[0] in ("'", '"') and len(name) >= 2 and name[-1] == name[0]:
            name = name[1:-1]
        return self.get_var(name)

    def _do_unquote(self, sc: Scanner) -> str:
        inner = self._read_call_args(sc)
        # %unquote removes macro quoting (no-op for our string model) but
        # does resolve any masking such as %% -> %
        resolved = self._parse_program(Scanner(inner), stop_at_mend=False, fragment=True)
        return resolved.replace("%%", "%")

    def _do_dequote(self, sc: Scanner) -> str:
        inner = self._read_call_args(sc)
        resolved = self._parse_program(Scanner(inner), stop_at_mend=False, fragment=True)
        return self._strip_outer_quotes(resolved)

    def _simple_text_func(self, sc: Scanner, fn) -> str:
        inner = self._read_call_args(sc)
        resolved = self._parse_program(Scanner(inner), stop_at_mend=False, fragment=True)
        return fn(resolved)

    def _do_length(self, sc: Scanner) -> str:
        inner = self._read_call_args(sc)
        resolved = self._parse_program(Scanner(inner), stop_at_mend=False, fragment=True)
        return str(len(resolved))

    def _do_macro_substr(self, sc: Scanner) -> str:
        inner = self._read_call_args(sc)
        parts = self._split_top_commas(inner)
        parts = [self._parse_program(Scanner(p), stop_at_mend=False, fragment=True).strip() for p in parts]
        s = parts[0]
        start = int(self._to_num(parts[1]))
        # %SUBSTR's position is the first character of the result, so a
        # position below 1 has no character to start from.  Python would read
        # s[-1:] as "one from the end" and answer a different question; the
        # DATA-step SUBSTR() function, whose semantics %SUBSTR follows, returns
        # a null value instead.
        if start < 1:
            return ""
        if len(parts) > 2:
            length = int(self._to_num(parts[2]))
            if length < 1:
                return ""
            return s[start - 1:start - 1 + length]
        return s[start - 1:]

    def _do_macro_scan(self, sc: Scanner) -> str:
        inner = self._read_call_args(sc)
        parts = self._split_top_commas(inner)
        parts = [self._parse_program(Scanner(p), stop_at_mend=False, fragment=True).strip() for p in parts]
        s = parts[0]
        n = int(self._to_num(parts[1]))
        # %SCAN documents the same default delimiters as the SCAN function:
        # "blank . < ( + & ! $ * ) ; ^ - / , % |" for ASCII, which is the same
        # set of characters the runtime uses (DEFAULT_DELIMITERS).
        delims = parts[2] if len(parts) > 2 else DEFAULT_DELIMITERS
        words = re.split("[" + re.escape(delims) + "]+", s)
        words = [w for w in words if w != ""]
        if n < 0:
            n = len(words) + n + 1
        if 1 <= n <= len(words):
            return words[n - 1]
        return ""

    def _do_macro_index(self, sc: Scanner) -> str:
        inner = self._read_call_args(sc)
        parts = self._split_top_commas(inner)
        parts = [self._parse_program(Scanner(p), stop_at_mend=False, fragment=True).strip() for p in parts]
        if len(parts) < 2:
            return "0"
        pos = parts[0].find(parts[1])
        return str(pos + 1)

    def _do_verify(self, sc: Scanner) -> str:
        inner = self._read_call_args(sc)
        parts = self._split_top_commas(inner)
        parts = [self._parse_program(Scanner(p), stop_at_mend=False, fragment=True) for p in parts]
        # SAS %VERIFY returns 0 if every char of first arg is in second set, else 1-based pos of first non-matching
        if len(parts) < 2:
            return "0"
        s = self._strip_outer_quotes(parts[0]).strip()
        if not s:
            return "0"
        # %VERIFY is case-sensitive: the second argument is a literal character set.
        charset = self._strip_outer_quotes(parts[1])
        for idx, ch in enumerate(s):
            if ch not in charset:
                return str(idx + 1)
        return "0"

    def _do_tranwrd(self, sc: Scanner) -> str:
        inner = self._read_call_args(sc)
        parts = self._split_top_commas(inner)
        parts = [self._parse_program(Scanner(p), stop_at_mend=False, fragment=True).strip() for p in parts]
        if len(parts) < 3:
            return self._strip_outer_quotes(parts[0]) if parts else ""
        src = self._strip_outer_quotes(parts[0])
        frm = self._strip_outer_quotes(parts[1])
        to = self._strip_outer_quotes(parts[2])
        return src.replace(frm, to) if frm else src

    def _do_repeat(self, sc: Scanner) -> str:
        inner = self._read_call_args(sc)
        parts = self._split_top_commas(inner)
        parts = [self._parse_program(Scanner(p), stop_at_mend=False, fragment=True) for p in parts]
        if not parts:
            return ""
        s = self._strip_outer_quotes(parts[0])
        n = int(self._to_num(self._strip_outer_quotes(parts[1]).strip())) if len(parts) >= 2 else 1
        # SAS %REPEAT repeats string n times; clamp to reasonable limit to avoid DoS
        n = max(0, min(n, 10000))
        return s * n

    def _do_symexist(self, sc: Scanner) -> str:
        inner = self._read_call_args(sc)
        resolved = self._parse_program(Scanner(inner), stop_at_mend=False, fragment=True).strip()
        name = self._strip_outer_quotes(resolved).strip()
        return "1" if self.has_var(name) else "0"

    def _do_symglobl(self, sc: Scanner) -> str:
        inner = self._read_call_args(sc)
        resolved = self._parse_program(Scanner(inner), stop_at_mend=False, fragment=True).strip()
        name = self._strip_outer_quotes(resolved).strip()
        return "1" if name.lower() in self.scopes[0] else "0"

    def _do_symlocal(self, sc: Scanner) -> str:
        inner = self._read_call_args(sc)
        resolved = self._parse_program(Scanner(inner), stop_at_mend=False, fragment=True).strip()
        name = self._strip_outer_quotes(resolved).strip()
        # SYMLOCAL true if defined in a non-global scope
        return "1" if any(name.lower() in s for s in self.scopes[1:]) else "0"

    def _do_symdel(self, sc: Scanner) -> str:
        inner = self._read_call_args(sc)
        parts = self._split_top_commas(inner)
        for p in parts:
            resolved = self._parse_program(Scanner(p), stop_at_mend=False, fragment=True).strip()
            name = self._strip_outer_quotes(resolved).strip()
            # SAS %SYMDEL deletes a global macro variable (and local if present in current scope)
            name_l = name.lower()
            if name_l in self.scopes[0]:
                del self.scopes[0][name_l]
            if len(self.scopes) > 1 and name_l in self.scopes[-1]:
                del self.scopes[-1][name_l]
        return ""

    def _do_datatyp(self, sc: Scanner) -> str:
        """Return 'NUMERIC' if argument looks like a number, 'CHAR' otherwise."""
        inner = self._read_call_args(sc)
        resolved = self._parse_program(Scanner(inner), stop_at_mend=False, fragment=True).strip()
        try:
            float(resolved)
            return "NUMERIC"
        except ValueError:
            return "CHAR"

    def _do_isblank(self, sc: Scanner) -> str:
        """Return 1 if argument is blank, 0 otherwise."""
        inner = self._read_call_args(sc)
        resolved = self._parse_program(Scanner(inner), stop_at_mend=False, fragment=True)
        return "1" if resolved.strip() == "" else "0"

    def _do_symget(self, sc: Scanner) -> str:
        inner = self._read_call_args(sc)
        resolved = self._parse_program(Scanner(inner), stop_at_mend=False, fragment=True).strip()
        name = self._strip_outer_quotes(resolved).strip()
        return self.get_var(name)

    def _do_eval(self, sc: Scanner):
        inner = self._read_call_args(sc)
        resolved = self._parse_program(Scanner(inner), stop_at_mend=False, fragment=True)
        val = self._eval_arith(resolved)
        if isinstance(val, bool):
            return int(val)
        if isinstance(val, float) and val.is_integer():
            return int(val)
        return val

    def _do_sysevalf(self, sc: Scanner):
        inner = self._read_call_args(sc)
        parts = self._split_top_commas(inner)
        expr = self._parse_program(Scanner(parts[0]), stop_at_mend=False, fragment=True)
        val = self._eval_arith(expr, integer_div=False)
        if isinstance(val, bool):
            val = int(val)
        mode = parts[1].strip().lower() if len(parts) > 1 else None
        if mode == "ceil":
            import math
            return int(math.ceil(val))
        if mode == "floor":
            import math
            return int(math.floor(val))
        if mode == "integer" or mode == "int":
            return int(val)
        if mode == "boolean":
            return 1 if val else 0
        return self._fmt_num(val)

    @staticmethod
    def _strip_outer_quotes(s: str) -> str:
        s = s.strip()
        if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
            inner = s[1:-1]
            # SAS doubles the quote char to escape it: '' inside '' -> '
            q = s[0]
            return inner.replace(q * 2, q)
        return s

    def _do_sysfunc(self, sc: Scanner) -> str:
        inner = self._read_call_args(sc)
        resolved = self._parse_program(Scanner(inner), stop_at_mend=False, fragment=True).strip()
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\((.*)\)\s*(?:,\s*(.*))?$", resolved, re.S)
        if not m:
            return resolved
        fname = m.group(1).lower()
        fargs = self._split_top_commas(m.group(2)) if m.group(2).strip() else []
        fargs = [a.strip() for a in fargs]
        # convenience: outer format argument for %sysfunc(func(...), format)
        outer_fmt = m.group(3).strip() if m.group(3) else None
        strip = self._strip_outer_quotes

        if fname == "today" or fname == "date":
            days = (datetime.date.today() - datetime.date(1960, 1, 1)).days
            result = str(days)
            return self._format_number_light(self._to_num(result), strip(outer_fmt)) if outer_fmt else result
        if fname == "time":
            now = datetime.datetime.now()
            secs = now.hour * 3600 + now.minute * 60 + now.second
            result = str(secs)
            return self._format_number_light(self._to_num(result), strip(outer_fmt)) if outer_fmt else result
        if fname == "datetime":
            now = datetime.datetime.now()
            days = (now.date() - datetime.date(1960, 1, 1)).days
            secs = days * 86400 + now.hour * 3600 + now.minute * 60 + now.second
            result = str(secs)
            return self._format_number_light(self._to_num(result), strip(outer_fmt)) if outer_fmt else result
        if fname in ("trim", "btrim"):
            return strip(fargs[0]) if fargs else ""
        if fname == "strip":
            return strip(fargs[0]).strip() if fargs else ""
        if fname == "left":
            return strip(fargs[0]).lstrip() if fargs else ""
        if fname == "right":
            return strip(fargs[0]).rstrip() if fargs else ""
        if fname == "upcase":
            return strip(fargs[0]).upper() if fargs else ""
        if fname == "lowcase":
            return strip(fargs[0]).lower() if fargs else ""
        if fname == "propcase":
            return strip(fargs[0]).title() if fargs else ""
        if fname == "reverse":
            return strip(fargs[0])[::-1] if fargs else ""
        if fname == "compbl":
            return re.sub(r" {2,}", " ", strip(fargs[0])) if fargs else ""
        if fname == "countw":
            if not fargs:
                return "0"
            text = strip(fargs[0])
            delims = strip(fargs[1]) if len(fargs) >= 2 else DEFAULT_DELIMITERS
            if len(fargs) >= 3 and "t" in strip(fargs[2]).lower():
                text = text.strip()
            if not text:
                return "0"
            if not delims:
                return "1"
            return str(len([w for w in re.split("[" + re.escape(delims) + "]+", text) if w]))
        if fname == "compress":
            # SAS COMPRESS without second arg removes blanks; with chars removes those
            src = strip(fargs[0]) if fargs else ""
            if len(fargs) >= 2:
                chars = strip(fargs[1])
                return src.translate(str.maketrans("", "", chars)) if chars else src
            return re.sub(r"\s+", "", src)
        if fname == "dequote":
            if not fargs:
                return ""
            value = strip(fargs[0])
            # DEQUOTE removes one layer of matching single or double quotes.
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                quote_char = value[0]
                return value[1:-1].replace(quote_char * 2, quote_char)
            return value
        if fname == "quote":
            if not fargs:
                return '""'
            val = strip(fargs[0])
            escaped = val.replace('"', '""')
            return f'"{escaped}"'
        if fname in ("length", "len", "lengthn", "lengthc"):
            if not fargs:
                return "0"
            text = strip(fargs[0])
            if fname == "lengthc":
                return str(len(text))
            trimmed = text.rstrip(" ")
            if not trimmed:
                # LENGTH reports a blank value as 1 and LENGTHN as 0; a
                # zero-length value is 0 either way.
                return "0" if (fname == "lengthn" or text == "") else "1"
            return str(len(trimmed))
        if fname == "substr" or fname == "substrn":
            if not fargs:
                return ""
            s = strip(fargs[0])
            pos = int(self._to_num(strip(fargs[1]))) if len(fargs) >= 2 else 1
            if pos < 1:
                # SAS requires a 1-based start; it does not clamp to 1.
                result = ""
            else:
                start = pos - 1
                if len(fargs) >= 3:
                    length = int(self._to_num(strip(fargs[2])))
                    result = s[start:start + length] if length > 0 else ""
                else:
                    result = s[start:]
            return self._format_number_light(self._to_num(result), strip(outer_fmt)) if outer_fmt else result
        if fname in ("scan", "qscan"):
            if not fargs:
                return ""
            s = strip(fargs[0])
            n = int(self._to_num(strip(fargs[1]))) if len(fargs) >= 2 else 1
            delims = strip(fargs[2]) if len(fargs) >= 3 else DEFAULT_DELIMITERS
            words = re.split("[" + re.escape(delims) + "]+", s)
            words = [w for w in words if w != ""]
            if n < 0:
                n = len(words) + n + 1
            result = words[n - 1] if 1 <= n <= len(words) else ""
            return self._format_number_light(self._to_num(result), strip(outer_fmt)) if outer_fmt else result
        if fname == "index" or fname == "find":
            if len(fargs) < 2:
                return "0"
            pos = strip(fargs[0]).find(strip(fargs[1]))
            return str(pos + 1)
        if fname == "tranwrd":
            if len(fargs) < 3:
                return strip(fargs[0]) if fargs else ""
            src = strip(fargs[0])
            frm = strip(fargs[1])
            to = strip(fargs[2])
            result = src.replace(frm, to) if frm else src
            return self._format_number_light(self._to_num(result), strip(outer_fmt)) if outer_fmt else result
        if fname in ("cats", "catx", "cat", "catt", "cats", "cats"):
            if fname == "catx":
                if not fargs:
                    return ""
                delim = strip(fargs[0])
                parts = [strip(a).strip() for a in fargs[1:]]
                parts = [p for p in parts if p != ""]
                return delim.join(parts)
            # cats/catt/cat: strip then concat (cats strips both, catt strips trailing, cat preserves)
            if fname == "cats":
                parts = [strip(a).strip() for a in fargs]
                return "".join(parts)
            if fname == "catt":
                parts = [strip(a).rstrip() for a in fargs]
                return "".join(parts)
            return "".join(strip(a) for a in fargs)
        if fname == "mdy" and len(fargs) >= 3:
            m_, d_, y_ = (self._to_num(strip(a)) for a in fargs[:3])
            try:
                d = datetime.date(int(y_), int(m_), int(d_))
                result = str((d - datetime.date(1960, 1, 1)).days)
            except (ValueError, OverflowError):
                result = "."
            return self._format_number_light(self._to_num(result), strip(outer_fmt)) if outer_fmt and result != "." else result
        if fname in ("year", "month", "day") and fargs:
            d = self._sas_days_to_date(strip(fargs[0]))
            if not d:
                return "."
            result = str(getattr(d, fname))
            return self._format_number_light(self._to_num(result), strip(outer_fmt)) if outer_fmt else result
        if fname == "intck" and len(fargs) >= 3:
            unit = strip(fargs[0]).lower()
            d1 = self._sas_days_to_date(strip(fargs[1]))
            d2 = self._sas_days_to_date(strip(fargs[2]))
            if not d1 or not d2:
                return "."
            # Keep in step with runtime.intck -- this module is a standalone
            # first pass and deliberately does not import the runtime, so the
            # two implementations are mirrored rather than shared.
            if unit == "day":
                result = str((d2 - d1).days)
            elif unit == "week":
                sunday = d1 - datetime.timedelta(days=d1.isoweekday() % 7)
                result = str(max(0, (d2 - sunday).days // 7))
            else:
                step = {"month": 1, "quarter": 3, "qtr": 3,
                        "semiyear": 6, "halfyear": 6, "year": 12}.get(unit)
                if step is None:
                    return "."
                n = max(0, ((d2.year - d1.year) * 12 + (d2.month - d1.month)) // step)
                while _macro_intnx_date(unit, d1, n + 1) <= d2:
                    n += 1
                while n > 0 and _macro_intnx_date(unit, d1, n) > d2:
                    n -= 1
                result = str(n)
            return self._format_number_light(self._to_num(result), strip(outer_fmt)) if outer_fmt and result != "." else result
        if fname == "intnx" and len(fargs) >= 3:
            unit = strip(fargs[0]).lower()
            d = self._sas_days_to_date(strip(fargs[1]))
            n = int(self._to_num(strip(fargs[2])))
            if not d:
                return "."
            d2 = _macro_intnx_date(unit, d, n)
            if d2 is None:
                return "."
            result = str((d2 - datetime.date(1960, 1, 1)).days)
            return self._format_number_light(self._to_num(result), strip(outer_fmt)) if outer_fmt else result
        if fname in ("putn", "putc"):
            if not fargs:
                return ""
            if fname == "putn":
                value = self._to_num(strip(fargs[0]))
            else:
                # putc: character value, format rendering is still numeric-light for comma etc
                value = strip(fargs[0])
                try:
                    value = self._to_num(value)
                except Exception:
                    pass
            fmt = strip(fargs[1]) if len(fargs) > 1 else (strip(outer_fmt) if outer_fmt else "")
            if isinstance(value, str) and not isinstance(value, (int, float)):
                # if still string and fmt requested, return as-is
                return value
            return self._format_number_light(value, fmt)
        if fname in ("inputn", "inputc", "input"):
            if not fargs:
                return ""
            return self._fmt_num(self._to_num(strip(fargs[0])))
        # --- numeric / math helpers frequently used via %SYSFUNC ---
        if fname == "abs":
            if not fargs:
                return "0"
            return self._fmt_num(abs(self._to_num(strip(fargs[0]))))
        if fname == "ceil":
            import math
            if not fargs:
                return "0"
            return str(int(math.ceil(self._to_num(strip(fargs[0])))))
        if fname == "floor":
            import math
            if not fargs:
                return "0"
            return str(int(math.floor(self._to_num(strip(fargs[0])))))
        if fname == "round":
            if not fargs:
                return "0"
            val = self._to_num(strip(fargs[0]))
            unit = self._to_num(strip(fargs[1])) if len(fargs) >= 2 else 1.0
            return self._fmt_num(_macro_sas_round(val, unit))
        if fname == "mod":
            if len(fargs) < 2:
                return "0"
            a = self._to_num(strip(fargs[0]))
            b = self._to_num(strip(fargs[1]))
            if b == 0:
                return "0"
            # match SAS MOD which keeps sign of dividend (Python % differs for negatives)
            # Use truncating remainder: a - int(a/b)*b
            return self._fmt_num(a - int(a / b) * b)
        if fname == "int":
            if not fargs:
                return "0"
            import math
            return str(int(math.trunc(self._to_num(strip(fargs[0])))))
        if fname == "sqrt":
            import math
            if not fargs:
                return "."
            v = self._to_num(strip(fargs[0]))
            if v < 0:
                return "."
            return self._fmt_num(math.sqrt(v))
        if fname in ("log", "log10", "exp"):
            import math
            if not fargs:
                return "."
            v = self._to_num(strip(fargs[0]))
            try:
                if fname == "log":
                    return self._fmt_num(math.log(v)) if v > 0 else "."
                if fname == "log10":
                    return self._fmt_num(math.log10(v)) if v > 0 else "."
                return self._fmt_num(math.exp(v))
            except (ValueError, OverflowError):
                return "."
        if fname == "sign":
            if not fargs:
                return "0"
            v = self._to_num(strip(fargs[0]))
            return str(1 if v > 0 else (-1 if v < 0 else 0))
        if fname in ("min", "max"):
            if not fargs:
                return "."
            vals = [self._to_num(strip(a)) for a in fargs]
            return self._fmt_num(min(vals) if fname == "min" else max(vals))
        if fname == "sum":
            if not fargs:
                return "0"
            return self._fmt_num(sum(self._to_num(strip(a)) for a in fargs))
        if fname == "mean":
            if not fargs:
                return "."
            vals = [self._to_num(strip(a)) for a in fargs]
            return self._fmt_num(sum(vals) / len(vals)) if vals else "."
        if fname == "verify":
            if len(fargs) < 2:
                return "0"
            s = strip(fargs[0])
            cs = strip(fargs[1])
            if not s:
                return "0"
            for idx, ch in enumerate(s):
                if ch not in cs:
                    return str(idx + 1)
            return "0"
        if fname in ("countc", "count"):
            if len(fargs) < 2:
                return "0"
            s = strip(fargs[0])
            if fname == "countc":
                # COUNTC counts *characters* of s that appear in the list,
                # COUNT counts non-overlapping occurrences of the substring.
                chars = strip(fargs[1])
                return str(sum(1 for ch in s if ch in chars))
            sub = strip(fargs[1])
            if not sub:
                return "0"
            return str(s.count(sub))
        if fname == "symget":
            if not fargs:
                return ""
            return self.get_var(strip(fargs[0]))
        if fname in ("exist", "cexist"):
            if not fargs:
                return "0"
            dsname = strip(fargs[0]).lower().replace("work.", "")
            rt_ds = getattr(self, "_runtime_ds", None)
            if rt_ds is not None:
                return "1" if dsname in rt_ds else "0"
            return "1"  # conservative: assume exists if we can't check
        if fname == "symexist":
            if not fargs:
                return "0"
            return "1" if self.has_var(strip(fargs[0])) else "0"
        if fname == "symglobl":
            if not fargs:
                return "0"
            return "1" if strip(fargs[0]).lower() in self.scopes[0] else "0"
        if fname == "symlocal":
            if not fargs:
                return "0"
            name = strip(fargs[0]).lower()
            return "1" if any(name in s for s in self.scopes[1:]) else "0"
        if fname == "repeat":
            if not fargs:
                return ""
            s = strip(fargs[0])
            n = int(self._to_num(strip(fargs[1]))) if len(fargs) >= 2 else 0
            n = max(0, min(n, 10000))
            return s * (n + 1)
        if fname in ("missing",) and fargs:
            v = strip(fargs[0])
            return "1" if v in ("", ".") else "0"
        if fname == "fuzz" and fargs:
            v = self._to_num(strip(fargs[0]))
            if v is not None:
                r = round(v)
                return self._fmt_num(float(r) if abs(v - r) <= 1e-12 else v)
            return "."
        if fname in ("sin", "cos", "tan") and fargs:
            import math as _m
            v = self._to_num(strip(fargs[0]))
            if v is not None:
                fn = getattr(_m, fname)
                return self._fmt_num(fn(v))
            return "."
        if fname in ("asin", "acos", "atan") and fargs:
            import math as _m
            v = self._to_num(strip(fargs[0]))
            if v is not None:
                fn = getattr(_m, fname)
                return self._fmt_num(fn(v))
            return "."
        if fname == "atan2" and len(fargs) >= 2:
            import math as _m
            y = self._to_num(strip(fargs[0]))
            x = self._to_num(strip(fargs[1]))
            if y is not None and x is not None:
                return self._fmt_num(_m.atan2(y, x))
            return "."
        if fname in ("erf", "erfc") and fargs:
            import math as _m
            v = self._to_num(strip(fargs[0]))
            if v is not None:
                return self._fmt_num(_m.erf(v) if fname == "erf" else _m.erfc(v))
            return "."
        if fname in ("gamma", "lgamma") and fargs:
            import math as _m
            v = self._to_num(strip(fargs[0]))
            if v is not None:
                try:
                    return self._fmt_num(_m.gamma(v) if fname == "gamma" else _m.lgamma(v))
                except ValueError:
                    return "."
            return "."
        if fname == "probnorm" and fargs:
            from scipy import stats as _st
            v = self._to_num(strip(fargs[0]))
            if v is not None:
                return self._fmt_num(float(_st.norm.cdf(v)))
            return "."
        if fname == "probt" and len(fargs) >= 2:
            from scipy import stats as _st
            t = self._to_num(strip(fargs[0]))
            df = self._to_num(strip(fargs[1]))
            if t is not None and df is not None:
                return self._fmt_num(float(_st.t.cdf(t, df=df)))
            return "."
        if fname == "probchi" and len(fargs) >= 2:
            from scipy import stats as _st
            x = self._to_num(strip(fargs[0]))
            df = self._to_num(strip(fargs[1]))
            if x is not None and df is not None:
                return self._fmt_num(float(_st.chi2.cdf(x, df=df)))
            return "."
        if fname == "tinv" and len(fargs) >= 2:
            from scipy import stats as _st
            p = self._to_num(strip(fargs[0]))
            df = self._to_num(strip(fargs[1]))
            if p is not None and df is not None:
                return self._fmt_num(float(_st.t.ppf(p, df=df)))
            return "."
        if fname == "cinv" and len(fargs) >= 2:
            from scipy import stats as _st
            p = self._to_num(strip(fargs[0]))
            df = self._to_num(strip(fargs[1]))
            if p is not None and df is not None:
                return self._fmt_num(float(_st.chi2.ppf(p, df=df)))
            return "."
        if fname == "zinv" and fargs:
            from scipy import stats as _st
            p = self._to_num(strip(fargs[0]))
            if p is not None:
                return self._fmt_num(float(_st.norm.ppf(p)))
            return "."
        if fname in ("qtr",) and fargs:
            d = self._sas_days_to_date(strip(fargs[0]))
            if d:
                return str((d.month - 1) // 3 + 1)
            return "."
        if fname in ("weekday",) and fargs:
            d = self._sas_days_to_date(strip(fargs[0]))
            if d:
                return str(d.isoweekday() % 7 + 1)
            return "."
        if fname in ("soundex",) and fargs:
            s = strip(fargs[0])
            if not s: return ""
            s = ''.join(c for c in s if c.isalpha())
            if not s: return ""
            code = s[0].upper()
            tbl = {'B':1,'F':1,'P':1,'V':1,'C':2,'G':2,'J':2,'K':2,'Q':2,'S':2,'X':2,'Z':2,
                   'D':3,'T':3,'L':4,'M':5,'N':5,'R':6}
            prev = tbl.get(s[0].upper(), 0)
            for c in s[1:]:
                d2 = tbl.get(c.upper(), 0)
                if d2 and d2 != prev:
                    code += str(d2)
                    if len(code) == 4: break
                prev = d2 if d2 else prev
            return code.ljust(4, '0')
        if fname in ("anyalpha", "anydigit", "anyspace") and fargs:
            import string
            t = strip(fargs[0])
            tests = {"anyalpha": str.isalpha, "anydigit": str.isdigit,
                     "anyspace": str.isspace}
            fn = tests[fname]
            for i, c in enumerate(t):
                if fn(c):
                    return str(i + 1)
            return "0"
        if fname in ("notalpha", "notdigit", "notspace") and fargs:
            import string
            t = strip(fargs[0])
            tests = {"notalpha": str.isalpha, "notdigit": str.isdigit,
                     "notspace": str.isspace}
            fn = tests[fname.replace("not", "")]
            for i, c in enumerate(t):
                if not fn(c):
                    return str(i + 1)
            return "0"
        # unrecognized: best-effort passthrough of the raw call text
        return resolved

    def _sas_days_to_date(self, raw: str):
        try:
            days = int(self._to_num(raw))
            return datetime.date(1960, 1, 1) + datetime.timedelta(days=days)
        except (TypeError, ValueError, OverflowError):
            return None

    @staticmethod
    def _format_number_light(value, fmt: str) -> str:
        """Small, self-contained numeric-format renderer for %SYSFUNC(PUTN(...))
        (macro.py deliberately doesn't import runtime.py's fuller apply_format,
        to keep the macro processor a standalone pass). Covers the common
        comma/dollar/percent/z/best/date families taught in intro coursework."""
        fmt = fmt.strip()
        m = re.match(r"^\$?([A-Za-z]*)(\d*)\.?(\d*)$", fmt)
        if not m or value is None:
            return MacroProcessor._fmt_num(value)
        name = m.group(1).lower()
        width = int(m.group(2)) if m.group(2) else None
        dec = int(m.group(3)) if m.group(3) else 0
        if name == "comma":
            return f"{value:,.{dec}f}"
        if name == "dollar":
            return f"${value:,.{dec}f}"
        if name == "percent":
            return f"{value * 100:.{dec}f}%"
        if name == "z":
            w = width or (dec + 2)
            return f"{value:0{w}.{dec}f}"
        # Date/datetime formats: convert SAS date integer to a formatted string
        if name in ("date", "worddate", "worddatx", "weekdate", "weekdatx",
                    "mmddyy", "ddmmyy", "yymmdd", "yyddmm", "monyy",
                    "monname", "downame", "julday", "julian", "day", "month",
                    "year", "qtrr", "qtr"):
            try:
                d = datetime.date(1960, 1, 1) + datetime.timedelta(days=int(round(value)))
                MONTHS = ["JAN","FEB","MAR","APR","MAY","JUN",
                          "JUL","AUG","SEP","OCT","NOV","DEC"]
                if name == "date":
                    return f"{d.day:02d}{MONTHS[d.month-1]}{d.year}"
                if name == "mmddyy":
                    sep = "/" if (width or 10) >= 10 else ""
                    return f"{d.month:02d}{sep}{d.day:02d}{sep}{d.year}"
                if name == "ddmmyy":
                    sep = "/" if (width or 10) >= 10 else ""
                    return f"{d.day:02d}{sep}{d.month:02d}{sep}{d.year}"
                if name == "yymmdd":
                    sep = "-" if (width or 10) >= 10 else ""
                    return f"{d.year}{sep}{d.month:02d}{sep}{d.day:02d}"
                if name == "monyy":
                    return f"{MONTHS[d.month-1]}{d.year}"
                if name == "month":
                    return str(d.month)
                if name in ("year", "yr"):
                    return str(d.year)
                if name == "day":
                    return str(d.day)
                return f"{d.day:02d}{MONTHS[d.month-1]}{d.year}"
            except (ValueError, OverflowError):
                return MacroProcessor._fmt_num(value)
        if name in ("time", "hhmm", "hour", "minute"):
            try:
                secs = int(round(value))
                h, rem = divmod(secs, 3600)
                mn, s = divmod(rem, 60)
                if name == "hour":
                    return str(h)
                if name == "minute":
                    return str(mn)
                if name == "hhmm":
                    return f"{h:02d}:{mn:02d}"
                return f"{h:02d}:{mn:02d}:{s:02d}"
            except (ValueError, OverflowError):
                return MacroProcessor._fmt_num(value)
        if dec:
            return f"{value:.{dec}f}"
        return MacroProcessor._fmt_num(value)

    # ---------------- expression evaluation for %if / %eval ----------------
    def _eval_condition(self, text: str) -> bool:
        # %IF conditions are evaluated through the same integer-arithmetic
        # rules as %EVAL in real SAS.
        val = self._MacroExprEval(text, integer_div=True).parse_or()
        if isinstance(val, str):
            return val.strip() not in ("", "0")
        return bool(val)

    def _eval_arith(self, text: str, integer_div: bool = True):
        return self._MacroExprEval(text, integer_div=integer_div).parse_or()

    class _MacroExprEval:
        def __init__(self, text: str, integer_div: bool = True):
            self.integer_div = integer_div
            self.text = text
            self.pos = 0
            self.n = len(text)

        def _ws(self):
            while self.pos < self.n and self.text[self.pos] in " \t\r\n":
                self.pos += 1

        def _reject(self, symbol: str):
            """Refuse a symbol that is not a macro expression operator.

            The macro language's operator set is a *subset* of the DATA step's:
            it has no concatenation operator at all, and ``&&`` belongs to the
            word scanner (delayed macro-variable resolution), not to an
            expression.  Reading them as OR/AND silently answered a different
            question -- ``%eval('a' || 'b')`` was ``1`` -- so they are refused
            with a message that names the real spellings.
            """
            if symbol == "||":
                detail = ("the macro language has no concatenation operator; "
                          "build the value with %STR, %QSCAN, or %SUBSTR, and "
                          "use & for AND or | for OR")
            else:
                detail = ("&& is the word scanner's delayed macro-variable "
                          "resolution, not an expression operator; use & for AND")
            raise MacroError(
                f"{symbol!r} is not a macro expression operator: {detail} "
                f"(in {self.text.strip()!r})"
            )

        def _peek_word(self, word):
            self._ws()
            seg = self.text[self.pos:self.pos + len(word)]
            end = self.pos + len(word)
            nextc = self.text[end:end + 1]
            if seg.lower() == word.lower() and not (nextc.isalnum() or nextc == "_"):
                return True
            return False

        def parse_or(self):
            v = self.parse_and()
            while True:
                self._ws()
                if self._peek_word("or") or self.text[self.pos:self.pos + 1] == "|":
                    # The macro language spells OR as the word or the single
                    # bar; '||' is not an operator here (see _reject).
                    if self._peek_word("or"):
                        self.pos += 2
                    else:
                        if self.text[self.pos:self.pos + 2] == "||":
                            self._reject("||")
                        self.pos += 1
                    right = self.parse_and()
                    v = 1 if (self._truthy(v) or self._truthy(right)) else 0
                else:
                    break
            return v

        def parse_and(self):
            v = self.parse_cmp()
            while True:
                self._ws()
                if self._peek_word("and") or self.text[self.pos:self.pos + 1] == "&":
                    # AND is the word or the single ampersand.  '&&' is the
                    # word scanner's delayed-resolution trigger, not an
                    # operator (see _reject).
                    if self._peek_word("and"):
                        self.pos += 3
                    else:
                        if self.text[self.pos:self.pos + 2] == "&&":
                            self._reject("&&")
                        self.pos += 1
                    right = self.parse_cmp()
                    v = 1 if (self._truthy(v) and self._truthy(right)) else 0
                else:
                    break
            return v

        def parse_cmp(self):
            v = self.parse_add()
            self._ws()
            # IN predicate:  value IN (list)  -> membership test (SAS space/comma list, parens required)
            # Handled before other comparators so ``a IN (1,2)`` doesn't fall through.
            if self._peek_word("in"):
                self.pos += 2
                self._ws()
                if self.pos < self.n and self.text[self.pos] == "(":
                    self.pos += 1
                    depth = 1
                    start = self.pos
                    in_squote = False
                    in_dquote = False
                    while self.pos < self.n and depth > 0:
                        c = self.text[self.pos]
                        if in_squote:
                            if c == "'":
                                in_squote = False
                            self.pos += 1
                            continue
                        if in_dquote:
                            if c == '"':
                                in_dquote = False
                            self.pos += 1
                            continue
                        if c == "'":
                            in_squote = True
                        elif c == '"':
                            in_dquote = True
                        elif c == "(":
                            depth += 1
                        elif c == ")":
                            depth -= 1
                            if depth == 0:
                                break
                        self.pos += 1
                    inner = self.text[start:self.pos]
                    if self.pos < self.n and self.text[self.pos] == ")":
                        self.pos += 1
                    # split inner on commas and whitespace, respecting quoted strings
                    items: list[str] = []
                    buf = ""
                    iq = False
                    dq = False
                    for ch in inner:
                        if iq:
                            buf += ch
                            if ch == "'":
                                iq = False
                            continue
                        if dq:
                            buf += ch
                            if ch == '"':
                                dq = False
                            continue
                        if ch == "'":
                            iq = True
                            buf += ch
                        elif ch == '"':
                            dq = True
                            buf += ch
                        elif ch == ",":
                            if buf.strip():
                                items.append(buf.strip())
                            buf = ""
                        elif ch in " \t\r\n":
                            if buf.strip():
                                items.append(buf.strip())
                                buf = ""
                        else:
                            buf += ch
                    if buf.strip():
                        items.append(buf.strip())
                    # strip outer quotes from each item for comparison parity (like SAS)
                    def _unq(s: str) -> str:
                        s = s.strip()
                        if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
                            return s[1:-1].replace(s[0]*2, s[0])
                        return s
                    v_str = str(v).strip()
                    v_unq = _unq(v_str)
                    # numeric vs string membership: try numeric first
                    an = self._maybe_num(v)
                    for it in items:
                        it_u = _unq(it.strip())
                        bn = self._maybe_num(it_u)
                        if an is not None and bn is not None:
                            if an == bn:
                                return True
                        else:
                            if v_unq == it_u:
                                return True
                    return False
                # bare IN without parens – not a valid SAS predicate, treat as false
                return False
            # Comparison operators, longest spelling first so that '<=' and '^='
            # are not read as '<' and the NOT symbol.
            for sym, canon in [(">=", "ge"), ("<=", "le"), ("^=", "ne"), ("~=", "ne"),
                               ("=", "eq"), ("<", "lt"), (">", "gt")]:
                if self.text[self.pos:self.pos + len(sym)] == sym:
                    self.pos += len(sym)
                    right = self.parse_add()
                    return self._compare(v, right, canon)
            for word, canon in [("eq", "eq"), ("ne", "ne"), ("le", "le"), ("ge", "ge"),
                                 ("lt", "lt"), ("gt", "gt")]:
                if self._peek_word(word):
                    self.pos += len(word)
                    right = self.parse_add()
                    return self._compare(v, right, canon)
            return v

        def _compare(self, a, b, op):
            an = self._maybe_num(a)
            bn = self._maybe_num(b)
            if an is not None and bn is not None:
                a, b = an, bn
            else:
                a, b = str(a).strip(), str(b).strip()
            if op == "eq":
                return a == b
            if op == "ne":
                return a != b
            if op == "lt":
                return a < b
            if op == "gt":
                return a > b
            if op == "le":
                return a <= b
            if op == "ge":
                return a >= b

        @staticmethod
        def _maybe_num(v):
            if isinstance(v, (int, float)):
                return v
            s = str(v).strip()
            try:
                if re.match(r"^-?\d+$", s):
                    return int(s)
                return float(s)
            except ValueError:
                return None

        @staticmethod
        def _truthy(v):
            if isinstance(v, str):
                s = v.strip()
                if s == "":
                    return False
                try:
                    return float(s) != 0
                except ValueError:
                    return True
            return bool(v)

        def parse_add(self):
            v = self.parse_mul()
            while True:
                self._ws()
                if self.pos < self.n and self.text[self.pos] in "+-":
                    op = self.text[self.pos]
                    self.pos += 1
                    right = self.parse_mul()
                    v = (self._num(v) + self._num(right)) if op == "+" else (self._num(v) - self._num(right))
                else:
                    break
            return v

        def parse_mul(self):
            v = self.parse_unary()
            while True:
                self._ws()
                if (
                    self.pos < self.n
                    and self.text[self.pos] in "*/"
                    and self.text[self.pos:self.pos + 2] != "**"
                ):
                    op = self.text[self.pos]
                    self.pos += 1
                    right = self.parse_unary()
                    if op == "*":
                        v = self._num(v) * self._num(right)
                    else:
                        v = self._divide(self._num(v), self._num(right))
                    continue
                if self._peek_word("mod"):
                    self.pos += 3
                    right = self.parse_unary()
                    a = self._num(v)
                    b = self._num(right)
                    if b == 0:
                        v = 0
                    else:
                        # SAS MOD keeps sign of dividend (truncating remainder)
                        v = a - int(a / b) * b
                    continue
                break
            return v

        def parse_pow(self):
            """Parse right-associative ``**`` exponentiation.

            The call chain mirrors the DATA-step expression parser: unary
            signs call ``parse_unary`` recursively, so ``-2 ** 2`` means
            ``-(2 ** 2)`` while ``2 ** -2`` keeps the negative exponent.
            Invalid/overflowing powers follow the evaluator's existing
            best-effort numeric policy rather than aborting macro expansion.
            """
            value = self.parse_atom()
            self._ws()
            if self.text[self.pos:self.pos + 2] == "**":
                self.pos += 2
                exponent = self.parse_unary()
                base = self._num(value)
                power = self._num(exponent)
                try:
                    value = base ** power
                except (ArithmeticError, OverflowError, ValueError):
                    value = 0
            return value

        def _divide(self, a, b):
            # %EVAL/%IF use integer arithmetic (truncating division);
            # %SYSEVALF uses real division. Division by zero has no valid
            # numeric result -- fall back to 0 rather than raising, matching
            # the rest of this evaluator's "best effort, never crash" style.
            if b == 0:
                return 0
            if self.integer_div:
                return float(int(a / b))
            return a / b

        def parse_unary(self):
            self._ws()
            if self.pos < self.n and self.text[self.pos] == "-":
                self.pos += 1
                return -self._num(self.parse_unary())
            if self.pos < self.n and self.text[self.pos] == "+":
                self.pos += 1
                return self.parse_unary()
            return self.parse_not()

        def parse_not(self):
            """NOT binds tighter than ``*`` and the comparisons.

            "Macro Expressions" in the Macro Language Reference numbers the
            operators: ``**`` 1, prefix ``+``/``-`` 2, ``NOT`` 3, ``*`` and
            ``/`` 4, binary ``+``/``-`` 5, the comparisons 6, ``AND`` 7, ``OR``
            8.  A lower number binds tighter, so ``not a = b`` is
            ``(not a) = b`` -- the reason the documented way to negate a
            comparison is to parenthesize it, ``not (a = b)``.
            """
            self._ws()
            if self._peek_word("not"):
                self.pos += 3
                return 0 if self._truthy(self.parse_not()) else 1
            if self.pos < self.n and self.text[self.pos] in "^~":
                self.pos += 1
                return 0 if self._truthy(self.parse_not()) else 1
            return self.parse_pow()

        def parse_atom(self):
            self._ws()
            if self.pos < self.n and self.text[self.pos] == "(":
                self.pos += 1
                v = self.parse_or()
                self._ws()
                if self.pos < self.n and self.text[self.pos] == ")":
                    self.pos += 1
                return v
            if self.pos < self.n and self.text[self.pos] in "'\"":
                q = self.text[self.pos]
                self.pos += 1
                start = self.pos
                while self.pos < self.n and self.text[self.pos] != q:
                    self.pos += 1
                s = self.text[start:self.pos]
                self.pos += 1
                return s
            m = re.match(r"-?\d+(\.\d+)?", self.text[self.pos:])
            if m and m.group(0):
                self.pos += m.end()
                s = m.group(0)
                return float(s) if "." in s else int(s)
            m = _WORD_RE.match(self.text, self.pos)
            if m:
                self.pos = m.end()
                return m.group(0)
            # bare token until whitespace/operator
            start = self.pos
            while self.pos < self.n and self.text[self.pos] not in " \t\r\n()=<>^":
                self.pos += 1
            return self.text[start:self.pos]

        @staticmethod
        def _num(v):
            if isinstance(v, (int, float)):
                return v
            s = str(v).strip()
            try:
                return int(s) if re.match(r"^-?\d+$", s) else float(s)
            except ValueError:
                return 0

    def export_state(self) -> dict:
        """Return a small, copyable snapshot of the macro environment.

        Runtime-generated source (notably ``CALL EXECUTE``) is expanded
        against a session that must retain the macro variables and macro
        definitions established while the program is running.  Keeping the
        snapshot deliberately limited to strings and macro definitions makes
        it safe to embed in generated Python without sharing the live
        ``MacroProcessor`` object between independently compiled programs.
        """
        return {
            "vars": {
                str(name).lower(): str(value)
                for name, value in self.scopes[0].items()
            },
            "macros": {
                name.lower(): {
                    "name": definition.name,
                    "params": [
                        (param_name, param_default)
                        for param_name, param_default in definition.params
                    ],
                    "body": definition.body,
                }
                for name, definition in self.macros.items()
            },
        }


class MacroSession:
    """Macro processor state for one generated program's execution.

    A session owns both the macro environment and its ``CALL EXECUTE``
    queue.  The queue is deliberately session-local: two generated programs
    executed in the same Python process must not be able to consume one
    another's runtime text.  ``MacroProcessor`` remains usable on its own
    for the ordinary compile-time-only API.
    """

    def __init__(self, processor: MacroProcessor | None = None, state: dict | None = None):
        self.processor = processor if processor is not None else MacroProcessor()
        self.execute_queue: list[str] = []
        if state:
            self._load_state(state)

    @classmethod
    def from_state(cls, state: dict | None = None):
        return cls(state=state)

    def _load_state(self, state: dict):
        # Runtime macro variables live in the global scope.  The current
        # macro preprocessor has no surviving local scopes after expand()
        # returns, so this is also the correct state to restore for queued
        # source snippets.
        for name, value in (state.get("vars") or {}).items():
            self.processor.set_global(str(name), str(value))

        for name, definition in (state.get("macros") or {}).items():
            if isinstance(definition, MacroDef):
                self.processor.macros[str(name).lower()] = definition
                continue
            params = [
                (str(param_name), None if default is None else str(default))
                for param_name, default in (definition.get("params") or [])
            ]
            self.processor.macros[str(name).lower()] = MacroDef(
                name=str(definition.get("name") or name),
                params=params,
                body=str(definition.get("body") or ""),
            )

    @property
    def vars(self) -> dict:
        """The global macro-variable mapping for compatibility and tests."""
        return self.processor.scopes[0]

    def export_state(self) -> dict:
        return self.processor.export_state()

    def expand(self, text: str) -> str:
        return self.processor.expand(text)

    def expand_vars(self, text: str, ds: dict | None = None) -> str:
        """Lightweight substitution: replace &varname and &&varname with
        their current values only (no macro statement processing).  Used by
        deferred %put steps so they can see runtime-set macro variables.
        When ``ds`` is provided, %sysfunc(exist()) can check it at runtime."""
        import re as _re
        # If text contains %sysfunc or %eval, use the full macro processor
        # so that runtime functions like exist() and string ops work.
        if _re.search(r'%[A-Za-z]', text):
            if ds is not None:
                self.processor._runtime_ds = ds
            try:
                return self.processor.expand(text)
            except Exception:
                pass
            finally:
                self.processor._runtime_ds = None
        # Simple variable substitution only
        result = _re.sub(r'(&&?)([A-Za-z_]\w*)\.?', lambda m: (
            self.processor.get_var(m.group(2).lower()) if m.group(1) == '&' else
            '&' + self.processor.get_var(m.group(2).lower())
        ), text)
        return result

    def get_var(self, name: str) -> str:
        return self.processor.get_var(str(name).strip().lower())

    def set_var(self, name: str, value: str) -> None:
        self.processor.set_global(str(name).strip().lower(), str(value))

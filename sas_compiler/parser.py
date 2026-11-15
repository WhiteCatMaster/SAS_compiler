"""Recursive-descent parser: tokens -> AST (Program of DataStep/ProcStep)."""
from __future__ import annotations

import re
from datetime import date as _date

from .lexer import Lexer, Token, TokType
from . import ast_nodes as A


class ParseError(Exception):
    pass


def _expand_var_range(first: str, last: str) -> list[str]:
    """Expand a SAS numbered variable range like x1-x5 to ['x1','x2','x3','x4','x5'].
    Also handles 2D array shorthand like g11-g33 → g11,g12,g13,g21,g22,g23,g31,g32,g33.
    If the range can't be parsed as numbered vars, return [first, last]."""
    import re as _re
    m1 = _re.match(r'^(.*?)(\d+)$', first)
    m2 = _re.match(r'^(.*?)(\d+)$', last)
    if m1 and m2 and m1.group(1) == m2.group(1):
        prefix = m1.group(1)
        s1, s2 = m1.group(2), m2.group(2)
        # Detect 2D range: same digit count >= 2, first digits differ
        # e.g. g11-g33: prefix=g, s1=11, s2=33, len=2
        # Generates: g11,g12,g13,g21,g22,g23,g31,g32,g33
        if len(s1) == len(s2) and len(s1) >= 2:
            half = len(s1) // 2
            row1, col1 = int(s1[:half]), int(s1[half:])
            row2, col2 = int(s2[:half]), int(s2[half:])
            if row1 != row2 and col1 <= col2:
                result = []
                for r in range(row1, row2 + 1):
                    for c in range(col1, col2 + 1):
                        result.append(f"{prefix}{r:0{half}d}{c:0{half}d}")
                return result
        lo, hi = int(s1), int(s2)
        step = 1 if lo <= hi else -1
        return [f"{prefix}{i}" for i in range(lo, hi + step, step)]
    return [first, last]


_CMP_WORDS = {"eq": "=", "ne": "^=", "lt": "<", "gt": ">", "le": "<=", "ge": ">="}

# The parser is intentionally strict at the DATA-step boundary: an option
# which is not in one of these small grammars must not disappear during
# tokenization.  The PROC-specific parsers have their own focused option
# validation, so they pass ``strict=False`` where a CodegenError is the
# established convention.
_DATA_OUTPUT_OPTIONS = frozenset({"drop", "keep", "rename", "where", "in"})
_SET_DATASET_OPTIONS = frozenset(
    _DATA_OUTPUT_OPTIONS | {"point", "nobs", "firstobs", "obs", "end", "key"}
)
_SET_STATEMENT_OPTIONS = frozenset({"point", "nobs", "end", "firstobs", "obs", "key"})
_INFILE_OPTIONS = frozenset(
    {"dlm", "delimiter", "firstobs", "obs", "lastobs"}
)
_INFILE_FLAGS = frozenset({"dsd", "truncover", "missover"})

# ``OPTIONS CMPLIB=...`` is a documented, deliberately harmless global used by
# the PROC FCMP examples.  It is consumed by the parser and has no run-time
# effect; other OPTIONS names are not silently accepted.
_GLOBAL_OPTIONS = frozenset({"cmplib"})

# Common SAS OPTIONS that are silently accepted (not implemented but not errors)
_KNOWN_IGNORED_OPTIONS = frozenset({
    "missing", "nodate", "date", "nonumber", "number", "nocenter", "center",
    "pagesize", "ps", "linesize", "ls", "noprint", "print",
    "notes", "nonotes", "source", "nosource", "source2", "nosource2",
    "label", "nolabel", "formchar", "symbolgen", "nosymbolgen",
    "mprint", "nomprint", "mlogic", "nomlogic", "mfile", "nomfile",
    "obs", "firstobs", "errors", "pageno",
    "compress", "nocompress", "remerge", "noremerge", "dkricond", "dkrocond",
    "msglevel", "fmterr", "nofmterr", "varinitchk", "novarinitchk",
    "cleanup", "nocleanup", "emailsys", "emailhost", "emailport",
    "xsync", "noxsync", "xwait", "noxwait", "xcmd", "noxcmd",
    "locale", "encoding", "datastmtchk",
})

# SAS epoch: date literals ('01JAN2010'd) count days since 1960-01-01.
_SAS_EPOCH_ORD = _date(1960, 1, 1).toordinal()
_MONTH_ABBR = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}


def parse_sas_date_literal(text: str) -> float | None:
    """Parse a DATE9-style literal body ('01JAN2010', '1Jan60') into a SAS
    date number (days since 1960-01-01). Returns None if it doesn't match."""
    m = re.match(r"^(\d{1,2})([A-Za-z]{3})(\d{2,4})$", text.strip())
    if not m:
        return None
    day, mon, year = int(m.group(1)), _MONTH_ABBR.get(m.group(2).lower()), m.group(3)
    if mon is None:
        return None
    year = int(year)
    if year < 100:
        # SAS YEARCUTOFF sliding window equivalent (default cutoff 1926).
        year += 2000 if year < 26 else 1900
    try:
        return float(_date(year, mon, day).toordinal() - _SAS_EPOCH_ORD)
    except ValueError:
        return None


def parse_sas_time_literal(text: str) -> float | None:
    """Parse a TIME literal body ('12:34', '12:34:56') into SAS time
    (seconds since midnight). Returns None if it doesn't match."""
    m = re.match(r"^(\d{1,2}):(\d{2})(?::(\d{2})(?:\.\d+)?)?$", text.strip())
    if not m:
        return None
    h, mi, s = int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)
    if h > 23 or mi > 59 or s > 59:
        return None
    return float(h * 3600 + mi * 60 + s)


def parse_sas_datetime_literal(text: str) -> float | None:
    """Parse a DATETIME literal body ('01JAN2010:12:34:56') into SAS
    datetime (seconds since 1960-01-01 00:00). Returns None if no match."""
    m = re.match(
        r"^(\d{1,2})([A-Za-z]{3})(\d{2,4}):(\d{1,2}):(\d{2})(?::(\d{2})(?:\.\d+)?)?$",
        text.strip(),
    )
    if not m:
        return None
    day, mon = int(m.group(1)), _MONTH_ABBR.get(m.group(2).lower())
    if mon is None:
        return None
    year = int(m.group(3))
    if year < 100:
        year += 2000 if year < 26 else 1900
    h, mi, s = int(m.group(4)), int(m.group(5)), int(m.group(6) or 0)
    try:
        days = _date(year, mon, day).toordinal() - _SAS_EPOCH_ORD
    except ValueError:
        return None
    if h > 23 or mi > 59 or s > 59:
        return None
    return float(days * 86400 + h * 3600 + mi * 60 + s)


def normalize_dsname(name: str) -> str:
    # Strip any dataset options like (rename=...) before normalizing.
    base = re.sub(r"\(.*\)\s*$", "", name, flags=re.DOTALL).strip()
    parts = base.split(".")
    if len(parts) == 2 and parts[0].lower() in ("work",):
        return parts[1].lower()
    return "_".join(p.lower() for p in parts)


def parse_ds_options(name: str) -> dict:
    """Extract dataset options from a name like 'work.ds(rename=(a=b) drop=c)'."""
    opts: dict = {"rename": {}, "drop": [], "keep": []}
    m = re.search(r"\((.*)\)\s*$", name, re.DOTALL)
    if not m:
        return opts
    text = m.group(1)
    # Parse rename=(old=new ...)
    rm = re.search(r"\brename\s*=\s*\(([^)]*)\)", text, re.IGNORECASE)
    if rm:
        for pair in re.findall(r"(\w+)\s*=\s*(\w+)", rm.group(1)):
            opts["rename"][pair[0].lower()] = pair[1].lower()
    # Parse drop= and keep=
    for key in ("drop", "keep"):
        km = re.search(rf"\b{key}\s*=\s*([^)]+?)(?=\s+\w+=|\s*\))", text, re.IGNORECASE)
        if km:
            opts[key] = [v.lower() for v in km.group(1).split()]
    return opts


class Parser:
    def __init__(self, source: str):
        # The lexer strips a leading BOM for tokenizing; source slices
        # (error snippets, DATALINES bodies, PROC SQL raw text, date-literal
        # adjacency checks) must use the same stripped text so token
        # positions line up.
        _lexer = Lexer(source)
        self.source = _lexer.text
        self.toks = _lexer.tokenize()
        self.i = 0
        self.db_librefs: set = set()  # librefs registered via LIBNAME, tracked
        # in parse order so later SET/MERGE/DATA-step-output references to
        # libref.table can be flagged for real-database read/write-through.

    def _line_col(self, pos: int) -> tuple[int, int]:
        line = self.source.count("\n", 0, pos) + 1
        col_start = self.source.rfind("\n", 0, pos) + 1
        return line, pos - col_start + 1

    def _err(self, msg: str, pos: int | None = None) -> "ParseError":
        if pos is None:
            pos = self.peek().pos
        line, col = self._line_col(pos)
        snippet = self.source.splitlines()[line - 1] if line - 1 < len(self.source.splitlines()) else ""
        return ParseError(f"line {line}, col {col}: {msg}\n    {snippet.strip()}")

    # ------------- token cursor helpers -------------
    def peek(self, off: int = 0) -> Token:
        j = self.i + off
        if j >= len(self.toks):
            return self.toks[-1]
        return self.toks[j]

    def advance(self) -> Token:
        t = self.toks[self.i]
        if self.i < len(self.toks) - 1:
            self.i += 1
        return t

    def at_eof(self) -> bool:
        return self.peek().type == TokType.EOF

    def is_kw(self, word: str, off: int = 0) -> bool:
        t = self.peek(off)
        return t.type == TokType.IDENT and t.value.lower() == word.lower()

    def is_kw_any(self, words, off: int = 0) -> bool:
        t = self.peek(off)
        return t.type == TokType.IDENT and t.value.lower() in words

    def expect(self, ttype: TokType) -> Token:
        t = self.peek()
        if t.type != ttype:
            raise self._err(f"expected {ttype.name} but found {t.value!r}", t.pos)
        return self.advance()

    def eat_kw(self, word: str) -> bool:
        if self.is_kw(word):
            self.advance()
            return True
        return False

    def skip_semis(self):
        while self.peek().type == TokType.SEMI:
            self.advance()

    def skip_to_semi(self):
        while self.peek().type not in (TokType.SEMI, TokType.EOF):
            self.advance()
        if self.peek().type == TokType.SEMI:
            self.advance()

    # ------------- top level -------------
    def parse_program(self) -> A.Program:
        steps = []
        self.skip_semis()
        while not self.at_eof():
            if self.is_kw("data"):
                steps.append(self.parse_data_step())
            elif self.is_kw("proc"):
                steps.append(self.parse_proc_step())
            elif self.is_kw("libname"):
                steps.append(self.parse_libname())
            elif self.is_kw("filename"):
                steps.append(self.parse_filename())
            elif self.is_kw("ods"):
                stmt = self.parse_ods()
                if stmt is not None:
                    steps.append(stmt)
            elif self.is_kw("options"):
                # OPTIONS CMPLIB= is a documented no-op needed by the FCMP
                # examples.  Parse it explicitly instead of falling through
                # to the old "skip an unknown statement" path, and reject
                # every other global option rather than losing it.
                self.parse_global_options()
            elif self.is_kw_any({"run", "quit"}):
                # Batch SAS files sometimes carry a standalone RUN/QUIT
                # terminator after an interactive-style PROC (notably PROC
                # DATASETS).  It is a harmless global boundary, not an
                # unknown statement to silently discard.
                terminator = self.advance()
                if self.peek().type not in (TokType.SEMI, TokType.EOF):
                    raise self._err(
                        f"unexpected token {self.peek().value!r} after global "
                        f"{terminator.value.upper()}",
                        self.peek().pos,
                    )
                self.skip_to_semi()
            elif self.peek().type == TokType.IDENT and self.peek().value == "__MACROPUT__":
                # Deferred %put emitted by the macro processor; the token
                # after __MACROPUT__ is a quoted string holding the raw text
                # with &varname references still intact; skip the final semicolon.
                self.advance()  # consume __MACROPUT__
                raw_text = ""
                if self.peek().type == TokType.STRING:
                    raw_text = self.advance().value
                self.skip_to_semi()
                steps.append(A.MacroPutStep(raw_text=raw_text))
            elif self.peek().type == TokType.IDENT and re.match(
                r"^(title|footnote)\d*$", self.peek().value.lower()
            ):
                steps.append(self.parse_title())
            elif self.peek().type == TokType.SEMI:
                self.advance()
            elif self.peek().type == TokType.OP and self.peek().value == "*":
                # Belt-and-braces: the lexer already strips `* ... ;`
                # statement comments, so a stray `*` here only arises from
                # an unusual path -- skip it like any comment.
                self.skip_to_semi()
            else:
                token = self.peek()
                raise self._err(
                    f"unsupported top-level statement {token.value.upper()}; "
                    "only DATA, PROC, LIBNAME, FILENAME, ODS, TITLE/FOOTNOTE, and "
                    "OPTIONS CMPLIB= globals are supported",
                    token.pos,
                )
            self.skip_semis()
        return A.Program(steps=steps, source=self.source)

    def parse_global_options(self) -> None:
        """Consume the small documented set of harmless global OPTIONS.

        ``OPTIONS CMPLIB=...`` is intentionally a no-op: PROC FCMP routines
        live in the generated program namespace and do not require a SAS
        CMPLIB library.  Keeping the no-op explicit preserves that documented
        syntax while making misspelled/unsupported global options fail closed.
        """
        self.advance()  # OPTIONS
        while self.peek().type not in (TokType.SEMI, TokType.EOF):
            token = self.peek()
            if token.type != TokType.IDENT:
                # Skip unknown token
                self.advance()
                continue
            if self.peek(1).type != TokType.OP or self.peek(1).value != "=":
                # Boolean option like NODATE/NONOTES — skip known, reject unknown
                opt_name = token.value.lower()
                # Strip leading NO prefix to check base name
                base = opt_name[2:] if opt_name.startswith("no") else opt_name
                if base not in _KNOWN_IGNORED_OPTIONS and opt_name not in _KNOWN_IGNORED_OPTIONS:
                    raise self._err(
                        f"unsupported global option {opt_name.upper()}; "
                        "only OPTIONS CMPLIB= is supported",
                        token.pos,
                    )
                self.advance()
                continue
            key = self.advance().value.lower()
            self.advance()  # '='
            if key not in _GLOBAL_OPTIONS:
                if key not in _KNOWN_IGNORED_OPTIONS:
                    raise self._err(
                        f"unsupported global option {key.upper()}=; "
                        "only OPTIONS CMPLIB= is supported",
                        token.pos,
                    )
                # Known-but-ignored option — consume its value and skip
                if self.peek().type not in (TokType.SEMI, TokType.EOF):
                    if self.peek().type == TokType.IDENT:
                        self._read_dotted_name()
                    else:
                        self.advance()
                continue
            if self.peek().type in (TokType.SEMI, TokType.EOF):
                raise self._err(
                    f"global option {key.upper()}= requires a value", token.pos
                )
            if self.peek().type == TokType.IDENT:
                self._read_dotted_name()
            else:
                self.advance()
        self.skip_to_semi()

    def parse_title(self) -> A.TitleStmt:
        raw = self.advance().value.lower()
        m = re.match(r"^(title|footnote)(\d*)$", raw)
        kind = m.group(1)
        number = int(m.group(2)) if m.group(2) else 1
        number = max(1, min(number, 10))  # SAS supports TITLE1..TITLE10
        text = ""
        if self.peek().type == TokType.STRING:
            text = self.advance().value
        else:
            parts = []
            while self.peek().type not in (TokType.SEMI, TokType.EOF):
                parts.append(self.advance().value)
            text = " ".join(parts)
        self.skip_to_semi()
        return A.TitleStmt(text=text, kind=kind, number=number)

    def parse_ods(self):
        self.advance()  # 'ods'
        dest = None
        if self.peek().type == TokType.IDENT:
            dest = self.advance().value.lower()
        is_close = False
        path = None
        while self.peek().type not in (TokType.SEMI, TokType.EOF):
            if self.is_kw("close"):
                is_close = True
                self.advance()
            elif self.is_kw("file") or self.is_kw("body"):
                self.advance()
                if self.peek().type == TokType.OP and self.peek().value == "=":
                    self.advance()
                if self.peek().type == TokType.STRING:
                    path = self.advance().value
            elif self.peek().type == TokType.IDENT and self.peek(1).type == TokType.OP and self.peek(1).value == "=":
                # unrecognized key=value option (e.g. STYLE=...): skip it
                self.advance()
                self.advance()
                if self.peek().type not in (TokType.SEMI, TokType.EOF):
                    self.advance()
            else:
                self.advance()
        self.skip_to_semi()

        if dest not in ("html", "rtf", "pdf"):
            # only HTML, RTF and PDF are implemented; every other ODS
            # destination/form (LISTING, _ALL_, SELECT/EXCLUDE, ...) is
            # safely ignored rather than raising a parse error.
            return None
        if is_close:
            return A.OdsStmt(action="close", destination=dest)
        if path is not None:
            return A.OdsStmt(action="open", destination=dest, path=path)
        return None  # bare "ods html;"/"ods rtf;" with no FILE=: no-op

    def parse_libname(self) -> A.LibnameStmt:
        self.advance()  # 'libname'
        libref = self.advance().value.lower()
        conn = None
        while self.peek().type not in (TokType.SEMI, TokType.EOF):
            if self.peek().type == TokType.STRING:
                conn = self.advance().value
            else:
                self.advance()
        self.skip_to_semi()
        if conn is not None:
            self.db_librefs.add(libref)
        else:
            self.db_librefs.discard(libref)
        return A.LibnameStmt(libref=libref, conn=conn)

    def parse_filename(self) -> A.FilenameStmt:
        """Parse: FILENAME fileref 'path'; or FILENAME fileref TEMP; / CLEAR;"""
        self.advance()  # 'filename'
        fileref = self.advance().value.lower()
        path = None
        if self.peek().type == TokType.STRING:
            path = self.advance().value
        # Consume rest (TEMP, CLEAR, pipe specs, etc.) up to semicolon
        self.skip_to_semi()
        return A.FilenameStmt(fileref=fileref, path=path)

    def _resolve_ds_ref(self, dotted_name: str):
        """Split a dotted dataset reference into (flat_name, db_info),
        where db_info is (libref, table) if the libref was registered via
        a preceding LIBNAME with a real connection, else None."""
        parts = dotted_name.split(".")
        flat = normalize_dsname(dotted_name)
        if len(parts) == 2 and parts[0].lower() in self.db_librefs:
            return flat, (parts[0].lower(), parts[1].lower())
        return flat, None

    # ------------- DATA step -------------
    def parse_data_step(self):
        self.advance()  # 'data'
        outputs = []
        is_null = False
        while True:
            t = self.peek()
            if t.type == TokType.IDENT:
                name_parts = [self.advance().value]
                while self.peek().type == TokType.OP and self.peek().value == "." and self.peek(1).type == TokType.IDENT:
                    self.advance()
                    name_parts.append(self.advance().value)
                dsname, db_info = self._resolve_ds_ref(".".join(name_parts))
                if dsname == "_null_":
                    is_null = True
                options = {}
                if self.peek().type == TokType.LPAREN:
                    options = self._parse_dataset_options(
                        strict=True,
                        context="DATA output",
                        allowed=_DATA_OUTPUT_OPTIONS,
                    )
                if (
                    self.peek().type == TokType.IDENT
                    and self.peek(1).type == TokType.OP
                    and self.peek(1).value == "="
                ):
                    key_token = self.peek()
                    raise self._err(
                        f"unsupported DATA output option {key_token.value.upper()}=; "
                        "dataset options must be parenthesized",
                        key_token.pos,
                    )
                outputs.append((dsname, options, db_info))
                if self.peek().type == TokType.COMMA:
                    self.advance()
                    continue
                continue
            break
        self.skip_to_semi()
        statements = self._parse_stmt_list(stop_kws={"run"})
        if self.is_kw("run"):
            self.advance()
            self.skip_to_semi()
        return A.DataStep(outputs=outputs, statements=statements, is_null=is_null)

    def _parse_dataset_options(
        self,
        *,
        strict: bool = False,
        context: str = "dataset",
        allowed: set[str] | frozenset[str] | None = None,
    ) -> dict:
        """Parse dataset options without losing unsupported names.

        ``strict`` is used for DATA-step source/output options, where the
        parser has enough information to reject an unknown option at compile
        time.  PROC-specific parsers deliberately retain their historical
        permissive behavior here because their CodeGen paths issue the
        established procedure-specific diagnostics.
        """
        self.expect(TokType.LPAREN)
        opts = {"drop": [], "keep": [], "rename": {}, "where": None, "in_flag": None}
        allowed_set = set(allowed) if allowed is not None else None
        while self.peek().type != TokType.RPAREN and self.peek().type != TokType.EOF:
            if self.peek().type == TokType.IDENT and self.peek(1).type == TokType.OP and self.peek(1).value == "=":
                key_token = self.advance()
                key = key_token.value.lower()
                if strict and allowed_set is not None and key not in allowed_set:
                    raise self._err(
                        f"unsupported {context} option {key.upper()}=; "
                        f"supported options are {', '.join(sorted(x.upper() for x in allowed_set))}",
                        key_token.pos,
                    )
                self.advance()  # '='
                if key in ("drop", "keep"):
                    names = []
                    while self.peek().type == TokType.IDENT:
                        names.append(self.advance().value.lower())
                    opts[key].extend(names)
                elif key == "rename":
                    if self.peek().type == TokType.LPAREN:
                        self.advance()
                        while self.peek().type != TokType.RPAREN and self.peek().type != TokType.EOF:
                            old_token = self.advance()
                            old = old_token.value.lower()
                            if self.peek().type == TokType.OP and self.peek().value == "=":
                                self.advance()
                            if self.peek().type in (TokType.RPAREN, TokType.EOF) and strict:
                                raise self._err(
                                    f"{context} option RENAME= requires a new name for {old!r}",
                                    old_token.pos,
                                )
                            new = self.advance().value.lower()
                            opts["rename"][old] = new
                        if self.peek().type == TokType.RPAREN:
                            self.advance()
                    elif strict:
                        raise self._err(
                            f"{context} option RENAME= requires a parenthesized name list",
                            key_token.pos,
                        )
                elif key == "where":
                    if self.peek().type == TokType.LPAREN:
                        self.advance()
                        if self.peek().type == TokType.RPAREN and strict:
                            raise self._err(
                                f"{context} option WHERE= requires an expression",
                                key_token.pos,
                            )
                        cond = self.parse_expr()
                        if self.peek().type == TokType.RPAREN:
                            self.advance()
                        opts["where"] = cond
                    else:
                        if self.peek().type in (TokType.RPAREN, TokType.EOF) and strict:
                            raise self._err(
                                f"{context} option WHERE= requires an expression",
                                key_token.pos,
                            )
                        opts["where"] = self.parse_expr()
                elif key == "in":
                    if self.peek().type in (TokType.RPAREN, TokType.EOF) and strict:
                        raise self._err(
                            f"{context} option IN= requires a variable name",
                            key_token.pos,
                        )
                    opts["in_flag"] = self.advance().value.lower()
                elif key in ("point", "nobs", "firstobs", "obs"):
                    if self.peek().type in (TokType.RPAREN, TokType.EOF) and strict:
                        raise self._err(
                            f"{context} option {key.upper()}= requires a value",
                            key_token.pos,
                        )
                    opts[key] = self.advance().value
                else:
                    # Non-strict PROC paths retain the old behavior: consume
                    # one value token and let the procedure's CodeGen report
                    # its own focused diagnostic.
                    if self.peek().type not in (TokType.RPAREN,):
                        self.advance()
            elif self.peek().type == TokType.COMMA:
                # Commas are harmless separators in a few teaching-file
                # spellings; retain them in both modes.
                self.advance()
            else:
                if strict:
                    raise self._err(
                        f"unexpected token {self.peek().value!r} in {context} options",
                        self.peek().pos,
                    )
                self.advance()
        if self.peek().type == TokType.RPAREN:
            self.advance()
        return opts

    def _parse_stmt_list(self, stop_kws, nested=False) -> list:
        stmts = []
        while not self.at_eof():
            self.skip_semis()
            if self.at_eof():
                break
            if self.is_kw_any(stop_kws):
                break
            if self.is_kw("data") or self.is_kw("proc"):
                break
            # datalines/cards always terminates program statements when nested
            # inside a DO/IF block — they belong to the top-level DATA step
            if nested and (self.is_kw("datalines") or self.is_kw("cards")
                           or self.is_kw("datalines4") or self.is_kw("cards4")):
                break
            stmt = self._parse_statement()
            if stmt is not None:
                if isinstance(stmt, list):
                    stmts.extend(stmt)
                else:
                    stmts.append(stmt)
        return stmts

    def _parse_statement(self):
        t = self.peek()
        if t.type != TokType.IDENT:
            self.skip_to_semi()
            return None
        kw = t.value.lower()

        # A bare HASH-object method call used as its own statement, e.g.
        # `h.definekey("id");` or `h.add();` (as opposed to `rc = h.find();`,
        # which is an ordinary assignment whose RHS is parsed as an
        # expression -- see parse_atom's matching check).
        if (self.peek(1).type == TokType.OP and self.peek(1).value == "."
                and self.peek(2).type == TokType.IDENT and self.peek(3).type == TokType.LPAREN):
            hashname = self.advance().value.lower()
            call = self._parse_hash_call_tail(hashname)
            self.skip_to_semi()
            return A.ExprStmt(expr=call)

        dispatch = {
            "set": self._parse_set,
            "merge": self._parse_merge,
            "update": self._parse_update,
            "modify": self._parse_update,  # MODIFY is semantically similar to UPDATE
            "by": self._parse_by,
            "array": self._parse_array,
            "retain": self._parse_retain,
            "rename": self._parse_rename,
            "drop": self._parse_drop,
            "keep": self._parse_keep,
            "length": self._parse_length,
            "format": self._parse_format,
            "informat": self._parse_informat,
            "label": self._parse_label,
            "attrib": self._parse_attrib,
            "attribute": self._parse_attrib,
            "output": self._parse_output,
            "if": self._parse_if,
            "do": self._parse_do,
            "select": self._parse_select,
            "stop": self._parse_stop,
            "leave": self._parse_leave,
            "continue": self._parse_continue,
            "where": self._parse_where,
            "put": self._parse_put,
            "putlog": self._parse_put,
            "call": self._parse_call,
            "input": self._parse_input,
            "infile": self._parse_infile,
            "file": self._parse_file,
            "abort": self._parse_abort,
            "datalines": self._parse_datalines,
            "cards": self._parse_datalines,
            "delete": self._parse_delete,
            "remove": self._parse_delete,  # REMOVE is DELETE in MODIFY context
            "return": self._parse_return,
            "declare": self._parse_declare_hash,
            "goto": self._parse_goto,
            "go": self._parse_goto_to,  # GO TO label
            "link": self._parse_link,
        }
        if kw in dispatch:
            # Disambiguate: if the next token after the keyword is `=`, this
            # is an assignment to a variable whose name happens to be a keyword
            # (e.g. `label = 'one'` or `format = x`). Fall through to
            # assignment parsing instead of the keyword handler.
            if (self.peek(1).type == TokType.OP and self.peek(1).value == "="
                    and kw in ("label", "format", "input", "output", "length",
                               "retain", "drop", "keep", "by", "where", "stop",
                               "leave", "continue", "delete", "return",
                               "goto", "link")):
                return self._parse_assignment_or_sum()
            return dispatch[kw]()

        # Detect bare label `name:` -- a code label for GOTO/LINK
        if (self.peek(1).type == TokType.OP and self.peek(1).value == ":"
                and not (self.peek(2).type == TokType.OP and self.peek(2).value == ":")):
            label = self.advance().value.lower()
            self.advance()  # consume ':'
            return A.CodeLabel(name=label)

        return self._parse_assignment_or_sum()

    def _parse_named_arg_list(self) -> list:
        """Parse a parenthesized argument list where each argument is
        either `name: expr` or a bare `expr` -- used for HASH object
        constructor/method calls, e.g. `(dataset: "lookup")` or
        `(key: id, key: region)`. Returns [(argname_or_None, Expr), ...]."""
        self.advance()  # '('
        args = []
        while self.peek().type != TokType.RPAREN and self.peek().type != TokType.EOF:
            argname = None
            if (self.peek().type == TokType.IDENT and self.peek(1).type == TokType.OP
                    and self.peek(1).value == ":"):
                argname = self.advance().value.lower()
                self.advance()  # ':'
            expr = self.parse_expr()
            args.append((argname, expr))
            if self.peek().type == TokType.COMMA:
                self.advance()
        if self.peek().type == TokType.RPAREN:
            self.advance()
        return args

    def _parse_hash_call_tail(self, hashname: str) -> A.HashMethodCall:
        """Assumes `hashname` (the leading IDENT) is already consumed and
        the cursor sits at the following '.': parses `.method(args)`."""
        self.advance()  # '.'
        method = self.advance().value.lower()
        args = []
        if self.peek().type == TokType.LPAREN:
            args = self._parse_named_arg_list()
        return A.HashMethodCall(hashname=hashname, method=method, args=args)

    def _parse_declare_hash(self):
        self.advance()  # 'declare'
        if self.is_kw("hash"):
            self.advance()
            hashname = self.advance().value.lower()
            args = []
            if self.peek().type == TokType.LPAREN:
                args = self._parse_named_arg_list()
            self.skip_to_semi()
            return A.DeclareHashStmt(hashname=hashname, args=args)
        if self.is_kw("hiter"):
            self.advance()
            itername = self.advance().value.lower() if self.peek().type == TokType.IDENT else ""
            hashname = ""
            if self.peek().type == TokType.LPAREN:
                self.advance()
                if self.peek().type == TokType.STRING:
                    hashname = self.advance().value.lower()
                elif self.peek().type == TokType.IDENT:
                    hashname = self.advance().value.lower()
                while self.peek().type not in (TokType.RPAREN, TokType.EOF):
                    self.advance()
                if self.peek().type == TokType.RPAREN:
                    self.advance()
            self.skip_to_semi()
            return A.DeclareHiterStmt(itername=itername, hashname=hashname)
        hashname = self.advance().value.lower()
        args = []
        if self.peek().type == TokType.LPAREN:
            args = self._parse_named_arg_list()
        self.skip_to_semi()
        return A.DeclareHashStmt(hashname=hashname, args=args)

    # ---- individual statement parsers ----
    # SET-statement-level options (valid with or without parens, e.g.
    # `set s point=p nobs=n end=eof`); other key= tokens are rejected rather
    # than making the rest of the statement disappear.
    _SET_STMT_OPTS = tuple(sorted(_SET_STATEMENT_OPTIONS))

    def _parse_set(self):
        self.advance()
        datasets = []
        while self.peek().type == TokType.IDENT and not (
            self.peek(1).type == TokType.OP and self.peek(1).value == "="
        ):
            name = self._read_dotted_name()
            opts = {}
            if self.peek().type == TokType.LPAREN:
                opts = self._parse_dataset_options(
                    strict=True,
                    context="SET",
                    allowed=_SET_DATASET_OPTIONS,
                )
            flat, db_info = self._resolve_ds_ref(name)
            datasets.append((flat, opts, db_info))
        if not datasets:
            if (
                self.peek().type == TokType.IDENT
                and self.peek(1).type == TokType.OP
                and self.peek(1).value == "="
            ):
                key_token = self.peek()
                raise self._err(
                    f"unsupported SET option {key_token.value.upper()}=; "
                    "SET requires a dataset name before its options",
                    key_token.pos,
                )
            raise self._err("SET requires at least one dataset name")

        # Bare SET-statement options attach to the last dataset read.
        while (
            self.peek().type == TokType.IDENT
            and self.peek(1).type == TokType.OP
            and self.peek(1).value == "="
        ):
            key_token = self.peek()
            key = key_token.value.lower()
            if key not in _SET_STATEMENT_OPTIONS:
                raise self._err(
                    f"unsupported SET option {key.upper()}=; "
                    "supported SET options are "
                    + ", ".join(x.upper() for x in self._SET_STMT_OPTS),
                    key_token.pos,
                )
            self.advance()
            self.advance()  # '='
            if self.peek().type in (TokType.SEMI, TokType.EOF):
                raise self._err(
                    f"SET option {key.upper()}= requires a value", key_token.pos
                )
            datasets[-1][1][key] = self.advance().value

        if self.peek().type not in (TokType.SEMI, TokType.EOF) and not self.is_kw_any(
            {"run", "data", "proc"}
        ):
            raise self._err(
                f"unexpected token {self.peek().value!r} in SET statement",
                self.peek().pos,
            )
        if self.peek().type == TokType.SEMI:
            self.advance()
        return A.SetStmt(datasets=datasets)

    def _parse_merge(self):
        self.advance()
        datasets = []
        while self.peek().type == TokType.IDENT and not (
            self.peek(1).type == TokType.OP and self.peek(1).value == "="
        ):
            name = self._read_dotted_name()
            opts = {}
            if self.peek().type == TokType.LPAREN:
                opts = self._parse_dataset_options(
                    strict=True,
                    context="MERGE",
                    allowed=_SET_DATASET_OPTIONS,
                )
            flat, db_info = self._resolve_ds_ref(name)
            datasets.append((flat, opts, db_info))
        if not datasets:
            raise self._err("MERGE requires at least one dataset name")
        if self.peek().type == TokType.IDENT and self.peek(1).type == TokType.OP and self.peek(1).value == "=":
            key_token = self.peek()
            raise self._err(
                f"unsupported MERGE option {key_token.value.upper()}=; "
                "dataset options must be parenthesized",
                key_token.pos,
            )
        if self.peek().type not in (TokType.SEMI, TokType.EOF) and not self.is_kw_any(
            {"run", "data", "proc"}
        ):
            raise self._err(
                f"unexpected token {self.peek().value!r} in MERGE statement",
                self.peek().pos,
            )
        if self.peek().type == TokType.SEMI:
            self.advance()
        return A.MergeStmt(datasets=datasets, by=[])

    def _parse_update(self):
        self.advance()
        datasets = []
        while self.peek().type == TokType.IDENT and not (
            self.peek(1).type == TokType.OP and self.peek(1).value == "="
        ):
            name = self._read_dotted_name()
            opts = {}
            if self.peek().type == TokType.LPAREN:
                opts = self._parse_dataset_options(
                    strict=True,
                    context="UPDATE",
                    allowed=_SET_DATASET_OPTIONS,
                )
            flat, db_info = self._resolve_ds_ref(name)
            datasets.append((flat, opts, db_info))
        if not datasets:
            raise self._err("UPDATE requires at least one dataset name")
        if self.peek().type == TokType.IDENT and self.peek(1).type == TokType.OP and self.peek(1).value == "=":
            key_token = self.peek()
            raise self._err(
                f"unsupported UPDATE option {key_token.value.upper()}=; "
                "dataset options must be parenthesized",
                key_token.pos,
            )
        if self.peek().type not in (TokType.SEMI, TokType.EOF) and not self.is_kw_any(
            {"run", "data", "proc"}
        ):
            raise self._err(
                f"unexpected token {self.peek().value!r} in UPDATE statement",
                self.peek().pos,
            )
        if self.peek().type == TokType.SEMI:
            self.advance()
        return A.UpdateStmt(datasets=datasets, by=[])

    def _parse_stop(self):
        self.advance()
        self.skip_to_semi()
        return A.StopStmt()

    def _parse_leave(self):
        self.advance()
        self.skip_to_semi()
        return A.LeaveStmt()

    def _parse_continue(self):
        self.advance()
        self.skip_to_semi()
        return A.ContinueStmt()

    def _read_dotted_name(self) -> str:
        parts = [self.advance().value]
        while self.peek().type == TokType.OP and self.peek().value == "." and self.peek(1).type == TokType.IDENT:
            self.advance()
            parts.append(self.advance().value)
        return ".".join(parts)

    def _parse_by(self):
        self.advance()
        varnames = []
        while self.peek().type == TokType.IDENT:
            desc = False
            if self.is_kw("descending"):
                self.advance()
                desc = True
            name = self.advance().value.lower()
            varnames.append((name, desc))
        self.skip_to_semi()
        return A.ByStmt(vars=varnames)

    def _parse_array(self):
        self.advance()
        name = self.advance().value.lower()
        dim = None
        lo_bound = 1
        dims = None
        if self.peek().type == TokType.OP and self.peek().value in ("{", "["):
            self.advance()

            def _read_signed_int():
                sign = -1 if self.peek().type == TokType.OP and self.peek().value == "-" else 1
                if sign == -1:
                    self.advance()
                if self.peek().type == TokType.NUMBER:
                    return sign * int(float(self.advance().value))
                return None

            dims_list = []
            if self.peek().type == TokType.OP and self.peek().value == "*":
                self.advance()
                dim = None
            else:
                while True:
                    n1 = _read_signed_int()
                    if n1 is None:
                        break
                    this_lo, this_dim = 1, n1
                    if self.peek().type == TokType.OP and self.peek().value == ":":
                        self.advance()
                        n2 = _read_signed_int()
                        if n2 is not None:
                            this_lo, this_dim = n1, n2 - n1 + 1
                    dims_list.append((this_dim, this_lo))
                    if self.peek().type == TokType.COMMA:
                        self.advance()
                        continue
                    break
                if len(dims_list) >= 2:
                    dims = dims_list
                    dim = 1
                    for (sz, _lo) in dims_list:
                        dim *= sz
                    lo_bound = 1
                elif len(dims_list) == 1:
                    dim, lo_bound = dims_list[0]
            while not (self.peek().type == TokType.OP and self.peek().value in ("}", "]")) and self.peek().type != TokType.EOF:
                self.advance()
            if self.peek().type == TokType.OP and self.peek().value in ("}", "]"):
                self.advance()
        is_char = False
        length = None
        if self.peek().type == TokType.OP and self.peek().value == "$":
            is_char = True
            self.advance()
            if self.peek().type == TokType.NUMBER:
                length = int(float(self.advance().value))

        is_temporary = False
        if self.is_kw("_temporary_"):
            self.advance()
            is_temporary = True

        elements = []
        if is_temporary:
            pass
        elif self.peek().type == TokType.IDENT:
            while self.peek().type == TokType.IDENT:
                elt = self.advance().value.lower()
                if self.peek().type == TokType.OP and self.peek().value == "-" and self.peek(1).type == TokType.IDENT:
                    nxt = self.peek(1).value.lower()
                    expanded = self._expand_dash_range(elt, nxt)
                    if expanded is not None:
                        self.advance()
                        self.advance()
                        elements.extend(expanded)
                        continue
                    # Unrecognized dash: consume '-' so init list still parses;
                    # nxt is picked up next loop iteration.
                    self.advance()
                    elements.append(elt)
                    continue
                elements.append(elt)

        init_values = []
        while self.peek().type == TokType.LPAREN:
            init_values.extend(self._parse_array_init_values())

        if dim is None:
            dim = len(elements) if elements else len(init_values)
        if not elements:
            prefix = f"__tmp_{name}_" if is_temporary else name
            elements = [f"{prefix}{i}" for i in range(1, dim + 1)]

        self.skip_to_semi()
        return A.ArrayStmt(name=name, dim=dim, elements=elements, is_char=is_char,
                            length=length, init_values=init_values, lo_bound=lo_bound,
                            is_temporary=is_temporary, dims=dims)

    @staticmethod
    def _expand_dash_range(elt: str, nxt: str):
        """Expand a SAS name-range like 'h1-h3' -> ['h1','h2','h3'], or
        'a-c' / 'xa-xc' -> ['a','b','c'] / ['xa','xb','xc']. Returns None
        if elt/nxt don't form a recognized range pattern."""
        m1 = re.match(r"^([a-zA-Z_]+)(\d+)$", elt)
        m2 = re.match(r"^([a-zA-Z_]+)(\d+)$", nxt)
        if m1 and m2 and m1.group(1) == m2.group(1):
            # Delegate to _expand_var_range which handles 2D names (g11-g33)
            return _expand_var_range(elt, nxt)
        if len(elt) == 1 and len(nxt) == 1 and elt.isalpha() and nxt.isalpha():
            lo_c, hi_c = ord(elt), ord(nxt)
            step = 1 if hi_c >= lo_c else -1
            return [chr(c) for c in range(lo_c, hi_c + step, step)]
        if (len(elt) > 1 and len(nxt) > 1 and elt[:-1] == nxt[:-1]
                and elt[-1].isalpha() and nxt[-1].isalpha()):
            prefix = elt[:-1]
            lo_c, hi_c = ord(elt[-1]), ord(nxt[-1])
            step = 1 if hi_c >= lo_c else -1
            return [f"{prefix}{chr(c)}" for c in range(lo_c, hi_c + step, step)]
        return None

    def _parse_array_init_values(self) -> list:
        self.advance()  # '('
        values = []
        while self.peek().type != TokType.RPAREN and self.peek().type != TokType.EOF:
            if self.peek().type == TokType.LPAREN:
                values.extend(self._parse_array_init_values())
                continue
            neg = False
            if self.peek().type == TokType.OP and self.peek().value == "-":
                neg = True
                self.advance()
            if self.peek().type == TokType.NUMBER:
                v = float(self.advance().value)
                values.append(-v if neg else v)
            elif self.peek().type == TokType.STRING:
                values.append(self.advance().value)
            else:
                self.advance()
            if self.peek().type == TokType.COMMA:
                self.advance()
        if self.peek().type == TokType.RPAREN:
            self.advance()
        return values

    def _parse_retain(self):
        self.advance()
        entries = []
        while self.peek().type == TokType.IDENT or self.peek().type == TokType.NUMBER:
            if self.peek().type == TokType.IDENT:
                name = self.advance().value.lower()
                if self.peek().type == TokType.OP and self.peek().value == "-" and self.peek(1).type == TokType.IDENT:
                    nxt = self.peek(1).value.lower()
                    expanded = self._expand_dash_range(name, nxt)
                    if expanded is not None:
                        self.advance()
                        self.advance()
                        val = None
                        if self.peek().type == TokType.NUMBER:
                            val = float(self.advance().value)
                        elif self.peek().type == TokType.STRING:
                            val = self.advance().value
                        entries.extend((n, val) for n in expanded)
                        continue
                    # Unrecognized dash pattern: consume it so the loop
                    # doesn't stall on a token neither IDENT nor NUMBER.
                    self.advance()
                val = None
                if self.peek().type == TokType.NUMBER:
                    val = float(self.advance().value)
                elif self.peek().type == TokType.STRING:
                    val = self.advance().value
                entries.append((name, val))
            else:
                self.advance()
        self.skip_to_semi()
        return A.RetainStmt(entries=entries)

    def _parse_rename(self):
        self.advance()  # consume 'rename'
        pairs = []
        while self.peek().type == TokType.IDENT:
            old = self.advance().value.lower()
            if self.peek().type == TokType.OP and self.peek().value == "=":
                self.advance()  # consume '='
                if self.peek().type == TokType.IDENT:
                    new = self.advance().value.lower()
                    pairs.append((old, new))
            else:
                break
        self.skip_to_semi()
        return A.RenameStmt(pairs=pairs)

    def _parse_drop(self):
        self.advance()
        return A.DropStmt(vars=self._namelist_until_semi())

    def _parse_keep(self):
        self.advance()
        return A.KeepStmt(vars=self._namelist_until_semi())

    def _namelist_until_semi(self) -> list:
        names = []
        while self.peek().type == TokType.IDENT:
            names.append(self.advance().value.lower())
        self.skip_to_semi()
        return names

    def _parse_length(self):
        self.advance()
        entries = []
        while self.peek().type == TokType.IDENT:
            name = self.advance().value.lower()
            is_char = False
            length = 8
            if self.peek().type == TokType.OP and self.peek().value == "$":
                is_char = True
                self.advance()
            if self.peek().type == TokType.NUMBER:
                length = int(float(self.advance().value))
            entries.append((name, is_char, length))
        self.skip_to_semi()
        return A.LengthStmt(entries=entries)

    def _consume_format_suffix(self, fmt: str) -> str:
        """Consume the '.' / '.N' that follows a format name. The lexer fuses
        '.N' (dot immediately followed by a digit) into one NUMBER token, so
        both 'name.' (OP '.') and 'name.2' (NUMBER '.2') must be handled."""
        if self.peek().type == TokType.NUMBER and self.peek().value.startswith("."):
            fmt += self.advance().value
        elif self.peek().type == TokType.OP and self.peek().value == ".":
            self.advance()
            # Preserve the bare dot as part of the SAS format spelling.  The
            # old path consumed it without appending anything, turning
            # ``best.`` into ``best`` and making metadata reports lossy.
            fmt += "."
            if self.peek().type == TokType.NUMBER:
                fmt += self.advance().value
        return fmt

    def _looks_like_format_entry(self) -> bool:
        if self.peek().type != TokType.IDENT:
            return False
        off = 1
        if self.peek(off).type == TokType.OP and self.peek(off).value == "$":
            off += 1
        return self.peek(off).type == TokType.IDENT

    def _parse_format(self):
        self.advance()
        entries = self._parse_format_entries()
        self.skip_to_semi()
        return A.FormatStmt(entries=entries)

    def _parse_informat(self):
        self.advance()
        entries = self._parse_format_entries()
        self.skip_to_semi()
        return A.InformatStmt(entries=entries)

    def _parse_format_entries(self):
        """Parse `var [var ...] fmt. [var ... fmt. ...]` where several
        variables can share one format (`format a b monyy7.;`). A token is
        a format name iff it is followed by a '.' suffix (or is `$name`
        with a suffix); otherwise it is a variable name."""
        entries = []
        pending: list[str] = []
        def _is_numeric_fmt_start() -> bool:
            """Return True when current token is a NUMBER that starts a numeric w[.d] format."""
            if not pending:
                return False  # no variables waiting for a format
            tok = self.peek()
            if tok.type != TokType.NUMBER:
                return False
            # '6.2' is a single NUMBER token with embedded decimal
            if '.' in tok.value:
                return True
            # '8.' is NUMBER '8' followed by OP '.'
            if self.peek(1).type == TokType.OP and self.peek(1).value == '.':
                return True
            return False
        while self.peek().type == TokType.IDENT or (
            self.peek().type == TokType.OP and self.peek().value == "$"
        ) or _is_numeric_fmt_start():
            if _is_numeric_fmt_start():
                # Numeric w.d format token(s): consume and apply to pending vars
                num_val = self.advance().value  # e.g. '6.2' or '8'
                if '.' not in num_val:
                    # consume trailing '.'
                    if self.peek().type == TokType.OP and self.peek().value == '.':
                        self.advance()
                        # optional decimal digits fused onto next NUMBER
                        if self.peek().type == TokType.NUMBER and not self.peek().value.startswith('.'):
                            dec = self.advance().value
                            fmt = f"{num_val}.{dec}"
                        else:
                            fmt = f"{num_val}."
                    else:
                        fmt = num_val
                else:
                    fmt = num_val  # already includes decimal, e.g. '6.2'
                for v in pending:
                    entries.append((v, fmt))
                pending = []
                continue
            if self.peek().type == TokType.OP and self.peek().value == "$":
                # `$fmt.` applying to all pending vars (e.g. `a b $fmt.`).
                self.advance()
                if self.peek().type != TokType.IDENT:
                    break
                fmt = "$" + self.advance().value
                fmt = self._consume_format_suffix(fmt)
                for v in pending:
                    entries.append((v, fmt))
                pending = []
                continue
            name = self.advance().value.lower()
            # `$` immediately after a var means `var $fmt.` (or the
            # common character width form `var $8.`).  Keep the width
            # form in the per-dataset FORMAT map as well; silently dropping
            # it would make a later metadata report lose a representable
            # character format.
            if self.peek().type == TokType.OP and self.peek().value == "$":
                self.advance()
                if self.peek().type == TokType.IDENT:
                    fmt = "$" + self.advance().value
                elif self.peek().type == TokType.NUMBER:
                    fmt = "$" + self.advance().value
                else:
                    pending.append(name)
                    continue
                fmt = self._consume_format_suffix(fmt)
                pending.append(name)
                for v in pending:
                    entries.append((v, fmt))
                pending = []
                continue
            # A '.' suffix (or fused '.N') marks this token as a format
            # name applying to all pending vars.
            if self._peek_format_suffix():
                fmt = name + self._consume_format_suffix("")
                if pending:
                    for v in pending:
                        entries.append((v, fmt))
                    pending = []
                else:
                    # Stray format with no variable (e.g. leftover `monyy7.`
                    # after a multi-var group was already closed): skip it.
                    pass
                continue
            pending.append(name)
        # Any trailing vars without a format are dropped (SAS would error;
        # we stay tolerant and ignore them).
        return entries

    def _peek_format_suffix(self) -> bool:
        if self.peek().type == TokType.NUMBER and self.peek().value.startswith("."):
            return True
        return self.peek().type == TokType.OP and self.peek().value == "."

    def _parse_label(self):
        self.advance()
        entries = []
        while self.peek().type == TokType.IDENT:
            name = self.advance().value.lower()
            if self.peek().type == TokType.OP and self.peek().value == "=":
                self.advance()
            label = self.advance().value if self.peek().type == TokType.STRING else ""
            entries.append((name, label))
        self.skip_to_semi()
        return A.LabelStmt(entries=entries)

    def _parse_attrib(self):
        """ATTRIB var1 [var2 ...] LABEL='...' FORMAT=fmt. INFORMAT=ifmt. LENGTH=$n | n;"""
        self.advance()
        entries = []
        while self.peek().type == TokType.IDENT and self.peek().value.lower() not in (
            "label", "format", "informat", "length"
        ):
            var_names = []
            while self.peek().type == TokType.IDENT and self.peek().value.lower() not in (
                "label", "format", "informat", "length"
            ):
                var_names.append(self.advance().value.lower())
                if self.peek().type == TokType.OP and self.peek().value == ";":
                    break
            attrs: dict = {}
            while self.peek().type == TokType.IDENT and self.peek().value.lower() in (
                "label", "format", "informat", "length"
            ):
                attr_kw = self.advance().value.lower()
                if self.peek().type == TokType.OP and self.peek().value == "=":
                    self.advance()
                if attr_kw == "label":
                    attrs["label"] = self.advance().value if self.peek().type == TokType.STRING else ""
                elif attr_kw in ("format", "informat"):
                    # read format name + optional width.dec
                    if self.peek().type == TokType.IDENT:
                        fmt = self.advance().value
                        if self.peek().type == TokType.NUM:
                            fmt += self.advance().value
                        if self.peek().type == TokType.OP and self.peek().value == ".":
                            self.advance()
                            fmt += "."
                            if self.peek().type == TokType.NUM:
                                fmt += self.advance().value
                        attrs[attr_kw] = fmt
                    elif self.peek().type == TokType.OP and self.peek().value == "$":
                        self.advance()
                        fmt = "$"
                        if self.peek().type == TokType.IDENT:
                            fmt += self.advance().value
                        if self.peek().type == TokType.NUM:
                            fmt += self.advance().value
                        if self.peek().type == TokType.OP and self.peek().value == ".":
                            self.advance()
                            fmt += "."
                        attrs[attr_kw] = fmt
                elif attr_kw == "length":
                    is_char = False
                    if self.peek().type == TokType.OP and self.peek().value == "$":
                        self.advance()
                        is_char = True
                    n = self.advance().value if self.peek().type == TokType.NUMBER else "8"
                    attrs["length"] = ("$" if is_char else "") + n
            for vn in var_names:
                entries.append((vn, dict(attrs)))
        self.skip_to_semi()
        return A.AttribStmt(entries=entries)

    def _parse_output(self):
        self.advance()
        ds = None
        if self.peek().type == TokType.IDENT:
            ds = normalize_dsname(self._read_dotted_name())
        self.skip_to_semi()
        return A.Output(dataset=ds)

    def _parse_if(self):
        self.advance()
        cond = self.parse_expr()
        if self.is_kw("then"):
            self.advance()
            then_stmts = self._parse_branch_body()
            else_stmts = []
            if self.is_kw("else"):
                self.advance()
                else_stmts = self._parse_branch_body()
            return A.If(cond=cond, then=then_stmts, orelse=else_stmts)
        else:
            # subsetting IF: keep row only if cond true
            self.skip_semis_single()
            return A.If(cond=A.UnaryOp("not", cond), then=[A.DeleteStmt()], orelse=[])

    def skip_semis_single(self):
        if self.peek().type == TokType.SEMI:
            self.advance()

    def _parse_branch_body(self) -> list:
        if self.is_kw("do"):
            do = self._parse_do()
            return do.body if isinstance(do, A.DoBlock) else [do]
        stmt = self._parse_statement()
        return [stmt] if stmt is not None else []

    def _parse_do(self):
        self.advance()  # 'do'
        if self.peek().type == TokType.SEMI:
            self.advance()
            body = self._parse_stmt_list(stop_kws={"end"}, nested=True)
            if self.is_kw("end"):
                self.advance()
                self.skip_to_semi()
            return A.DoBlock(kind="block", var=None, start=None, stop=None, by=None, cond=None, body=body)

        if self.is_kw("over"):
            self.advance()
            arrname = self.advance().value.lower()
            self.skip_to_semi()
            body = self._parse_stmt_list(stop_kws={"end"}, nested=True)
            if self.is_kw("end"):
                self.advance()
                self.skip_to_semi()
            return A.DoBlock(kind="over", var=None, start=None, stop=None, by=None, cond=None,
                              body=body, over_array=arrname)

        if self.is_kw("while"):
            self.advance()
            self.expect(TokType.LPAREN)
            cond = self.parse_expr()
            if self.peek().type == TokType.RPAREN:
                self.advance()
            self.skip_to_semi()
            body = self._parse_stmt_list(stop_kws={"end"}, nested=True)
            if self.is_kw("end"):
                self.advance()
                self.skip_to_semi()
            return A.DoBlock(kind="while", var=None, start=None, stop=None, by=None, cond=cond, body=body)

        if self.is_kw("until"):
            self.advance()
            self.expect(TokType.LPAREN)
            cond = self.parse_expr()
            if self.peek().type == TokType.RPAREN:
                self.advance()
            self.skip_to_semi()
            body = self._parse_stmt_list(stop_kws={"end"}, nested=True)
            if self.is_kw("end"):
                self.advance()
                self.skip_to_semi()
            return A.DoBlock(kind="until", var=None, start=None, stop=None, by=None, cond=cond, body=body)

        if self.peek().type == TokType.IDENT and self.peek(1).type == TokType.OP and self.peek(1).value == "=":
            var = self.advance().value.lower()
            self.advance()  # '='
            start = self.parse_expr()
            # Check for discrete value list: DO i = 1, 2, 5;
            if self.peek().type == TokType.COMMA:
                values = [start]
                while self.peek().type == TokType.COMMA:
                    self.advance()  # ','
                    values.append(self.parse_expr())
                self.skip_to_semi()
                body = self._parse_stmt_list(stop_kws={"end"}, nested=True)
                if self.is_kw("end"):
                    self.advance()
                    self.skip_to_semi()
                return A.DoBlock(kind="iterative", var=var, start=None, stop=None, by=None, cond=None,
                                 body=body, values=values)
            self.eat_kw("to")
            stop = self.parse_expr()
            by = None
            until_cond = None
            while_cond = None
            if self.eat_kw("by"):
                by = self.parse_expr()
            # Indexed DO may have UNTIL/WHILE after the range spec
            if self.is_kw("until"):
                self.advance()
                self.expect(TokType.LPAREN)
                until_cond = self.parse_expr()
                if self.peek().type == TokType.RPAREN:
                    self.advance()
            elif self.is_kw("while"):
                self.advance()
                self.expect(TokType.LPAREN)
                while_cond = self.parse_expr()
                if self.peek().type == TokType.RPAREN:
                    self.advance()
            self.skip_to_semi()
            body = self._parse_stmt_list(stop_kws={"end"}, nested=True)
            if self.is_kw("end"):
                self.advance()
                self.skip_to_semi()
            return A.DoBlock(kind="iterative", var=var, start=start, stop=stop, by=by, cond=None,
                             body=body, until_cond=until_cond, while_cond=while_cond)

        # fallback: treat as block
        body = self._parse_stmt_list(stop_kws={"end"}, nested=True)
        if self.is_kw("end"):
            self.advance()
            self.skip_to_semi()
        return A.DoBlock(kind="block", var=None, start=None, stop=None, by=None, cond=None, body=body)

    def _parse_select(self):
        self.advance()  # 'select'
        select_expr = None
        if self.peek().type == TokType.LPAREN:
            self.advance()
            select_expr = self.parse_expr()
            if self.peek().type == TokType.RPAREN:
                self.advance()
        self.skip_to_semi()
        whens = []
        otherwise: list = []
        while not self.at_eof():
            self.skip_semis()
            if self.is_kw("end"):
                self.advance()
                self.skip_to_semi()
                break
            if self.is_kw("when"):
                self.advance()
                conds: list = []
                if self.peek().type == TokType.LPAREN:
                    self.advance()
                    while self.peek().type != TokType.RPAREN and self.peek().type != TokType.EOF:
                        conds.append(self.parse_expr())
                        if self.peek().type == TokType.COMMA:
                            self.advance()
                    if self.peek().type == TokType.RPAREN:
                        self.advance()
                # a WHEN body is a single statement (usually DO...END)
                body = self._parse_branch_body()
                # consume the ';' terminating that statement if still pending
                if self.peek().type == TokType.SEMI:
                    self.advance()
                whens.append((conds, body))
                continue
            if self.is_kw("otherwise"):
                self.advance()
                otherwise = self._parse_branch_body()
                if self.peek().type == TokType.SEMI:
                    self.advance()
                continue
            break
        return A.SelectStmt(select_expr=select_expr, whens=whens, otherwise=otherwise)

    def _parse_where(self):
        self.advance()
        cond = self.parse_expr()
        if self.peek().type == TokType.SEMI:
            self.advance()
        elif self.is_kw_any({"run", "quit", "data", "proc"}):
            pass
        else:
            self.skip_to_semi()
        return A.WhereStmt(cond=cond)

    def _put_control_error(self, token: Token, detail: str | None = None):
        control = detail or repr(token.value)
        return self._err(
            f"PUT control {control} is not supported; the supported PUT control "
            "is a trailing @ record continuation",
            token.pos,
        )

    def _put_named_format_ahead(self) -> bool:
        """Whether the cursor is on a named format such as COMMA10.2."""
        if self.peek().type != TokType.IDENT:
            return False
        nxt = self.peek(1)
        return (
            (nxt.type == TokType.OP and nxt.value == ".")
            or (nxt.type == TokType.NUMBER and nxt.value.startswith("."))
        )

    def _put_width_format_ahead(self, previous: Token | None = None) -> bool:
        """Whether the cursor is on a numeric width format (``w.d``).

        The lexer fuses ``10.2`` into one NUMBER token, while ``10.`` is a
        NUMBER followed by a dot.  For the fused form, require whitespace
        before the token so a value such as ``x 1.5`` is still usable as a
        separate literal in the small PUT grammar.
        """
        t = self.peek()
        if t.type != TokType.NUMBER:
            return False
        if self.peek(1).type == TokType.OP and self.peek(1).value == ".":
            return True
        if "." not in t.value or t.value.startswith("."):
            return False
        if previous is None:
            return False
        return t.pos > previous.pos + len(previous.value)

    def _put_control_in_expr(
        self, start: int, end: int, *, has_prior_item: bool = False
    ) -> Token | None:
        """Find a SAS PUT control accidentally consumed as an expression.

        The normal expression grammar quite reasonably treats ``/`` and
        ``+`` as arithmetic operators.  In a PUT list, however, a spaced
        ``/`` is the line-advance control and a spaced ``+5`` is the
        relative-pointer control.  Keep unspaced arithmetic (notably
        ``x+1``) available while diagnosing the control-shaped spellings.
        Parenthesized arithmetic remains ordinary expression syntax.
        """
        depth = 0
        prior = self.toks[start - 1] if start > 0 else None
        after_separator = prior is not None and prior.type == TokType.COMMA
        for j in range(start, end):
            tok = self.toks[j]
            if (
                j == start
                and has_prior_item
                and not after_separator
                and prior is not None
                and tok.type == TokType.NUMBER
                and tok.pos > prior.pos + len(prior.value)
                and j + 2 < end
                and self.toks[j + 1].type == TokType.OP
                and self.toks[j + 1].value == "-"
                and self.toks[j + 2].type == TokType.NUMBER
            ):
                return tok
            if tok.type == TokType.LPAREN or (
                tok.type == TokType.OP and tok.value in ("{", "[")
            ):
                depth += 1
                continue
            if tok.type == TokType.RPAREN or (
                tok.type == TokType.OP and tok.value in ("}", "]")
            ):
                depth = max(0, depth - 1)
                continue
            if depth or tok.type != TokType.OP:
                continue
            if tok.value in ("@", "#", "~", ":"):
                return tok
            if tok.value == "/":
                prev = self.toks[j - 1] if j > start else None
                nxt = self.toks[j + 1] if j + 1 < end else self.peek()
                spaced = prev is not None and tok.pos > prev.pos + len(prev.value)
                no_operand = nxt.type in (TokType.SEMI, TokType.EOF, TokType.COMMA) or (
                    nxt.type == TokType.OP and nxt.value in ("@", "#", "/")
                )
                if spaced or no_operand:
                    return tok
            elif tok.value == "+":
                if j == start and after_separator:
                    continue
                prev = self.toks[j - 1] if j > start else None
                nxt = self.toks[j + 1] if j + 1 < end else self.peek()
                if prev is None or tok.pos <= prev.pos + len(prev.value):
                    continue
                if nxt.type in (TokType.LPAREN, TokType.IDENT):
                    return tok
                if (
                    nxt.type == TokType.NUMBER
                    and nxt.pos == tok.pos + len(tok.value)
                ):
                    return tok
        return None

    def _parse_put_format(self, previous: Token | None = None) -> str | None:
        """Parse an optional PUT format/edit suffix after one expression."""
        t = self.peek()
        if t.type == TokType.OP and t.value == ":":
            # Modified list output uses ``value : format``.  The compiler
            # keeps the same rendered-value model as ordinary PUT items, but
            # accepts the edit marker so common SAS list syntax composes with
            # the format support below.
            self.advance()
            fmt = self._parse_put_format(previous)
            if fmt is None:
                raise self._err("PUT ':' edit requires a format", self.peek().pos)
            return fmt

        if t.type == TokType.OP and t.value == "$":
            self.advance()
            fmt = "$"
            nxt = self.peek()
            if nxt.type == TokType.IDENT and (
                (self.peek(1).type == TokType.OP and self.peek(1).value == ".")
                or (self.peek(1).type == TokType.NUMBER and self.peek(1).value.startswith("."))
            ):
                fmt += self.advance().value
                fmt = self._consume_format_suffix(fmt)
            elif nxt.type == TokType.NUMBER:
                # The lexer may already have fused ``10.2``; otherwise the
                # width and optional decimal suffix follow as separate tokens.
                fmt += self.advance().value
                if "." not in fmt:
                    fmt = self._consume_format_suffix(fmt)
            else:
                fmt = self._consume_format_suffix(fmt)
            return fmt

        if self._put_named_format_ahead():
            return self._consume_format_suffix(self.advance().value)

        if self._put_width_format_ahead(previous):
            raw = self.advance().value
            if "." in raw:
                return raw
            fmt = raw
            if self.peek().type == TokType.OP and self.peek().value == ".":
                self.advance()
                fmt += "."
                if self.peek().type == TokType.NUMBER:
                    fmt += self.advance().value
            return fmt

        return None

    def _parse_put(self):
        """Parse expressions, formats, separators, and trailing ``@`` PUTs.

        PUT has historically been parsed as a loose list of identifiers and
        literals.  Parse each value with the normal expression parser, then
        consume only the format suffix belonging to that value.  This keeps
        operators in expressions (for example ``x+1``) while retaining a
        clear boundary for the SAS-specific format and control tokens.
        """
        self.advance()  # PUT
        args = []
        formats = []
        separators = []
        hold = False

        while self.peek().type not in (TokType.SEMI, TokType.EOF):
            t = self.peek()
            if t.type == TokType.IDENT and t.value.lower() in (
                "overprint", "_page_", "_blankpage_"
            ):
                raise self._put_control_error(t, f"{t.value} control")
            if t.type == TokType.OP and t.value in ("@", "#", "/"):
                if t.value == "@" and args:
                    self.advance()
                    if self.peek().type not in (TokType.SEMI, TokType.EOF):
                        raise self._put_control_error(t, "@/@@/@n pointer controls")
                    hold = True
                    break
                if t.value == "@":
                    detail = "@/@@/@n pointer controls"
                elif t.value == "#":
                    detail = "#n line pointer controls"
                else:
                    detail = "'/' line advance"
                raise self._put_control_error(t, detail)
            if t.type == TokType.COMMA:
                raise self._err("PUT separator ',' must follow a PUT value", t.pos)
            # Detect SAS name=value shorthand: `put x= y= z=;`
            # Pattern: IDENT followed by '=' and then SEMI/EOF/another IDENT '='/format
            def _is_name_eq_shorthand(self_obj):
                """Return (is_shorthand, has_format, format_str) for name= pattern."""
                # peek(0)=IDENT, peek(1)='='
                if not (t.type == TokType.IDENT
                        and self_obj.peek(1).type == TokType.OP
                        and self_obj.peek(1).value == "="):
                    return False, False, None
                p2 = self_obj.peek(2)
                # name= at end of statement
                if p2.type in (TokType.SEMI, TokType.EOF):
                    return True, False, None
                # name= followed by another name= (chain)
                if (p2.type == TokType.IDENT
                        and self_obj.peek(3).type == TokType.OP
                        and self_obj.peek(3).value == "="):
                    return True, False, None
                # name= followed by a format spec: IDENT followed by '.' or '.N'
                # e.g. put x= date9.; or put x= comma12.2;
                # The lexer may tokenize 'comma12.2' as IDENT 'comma12' + NUMBER '.2'
                if p2.type == TokType.IDENT:
                    p3 = self_obj.peek(3)
                    if (p3.type == TokType.OP and p3.value == ".") or (
                        p3.type == TokType.NUMBER and str(p3.value).startswith(".")
                    ):
                        return True, True, None  # format will be parsed after consuming name=
                # name= followed by NUMBER format like 8.2 or 8.
                if p2.type == TokType.NUMBER:
                    return True, True, None
                # name= followed by $ format like $10.
                if p2.type == TokType.OP and p2.value == "$":
                    return True, True, None
                # name= followed by a string literal or @/COMMA/'/' — these
                # cannot be a format spec, so x= is a name= shorthand and
                # the next token is a separate PUT item
                if p2.type in (TokType.STRING,):
                    return True, False, None
                # name= followed by LP '(' — cannot be a format spec
                if p2.type == TokType.OP and p2.value == "(":
                    return True, False, None
                return False, False, None

            _is_sh, _has_fmt, _ = _is_name_eq_shorthand(self)
            if _is_sh:
                # name= shorthand: emit a string 'name=' followed by the variable
                vname = self.advance().value  # IDENT
                self.advance()  # '='
                args.append(A.Str(vname + "="))
                formats.append(None)
                separators.append(False)
                args.append(A.Var(vname.lower()))
                # parse optional explicit format after the =
                if _has_fmt:
                    previous = self.toks[self.i - 1] if self.i else None
                    fmt = self._parse_put_format(previous)
                else:
                    fmt = None
                formats.append(fmt)
                separators.append(False)
                continue
            before = self.i
            expr = self.parse_expr()
            if self.i == before:
                raise self._err("PUT expected an expression", t.pos)
            control = self._put_control_in_expr(
                before, self.i, has_prior_item=bool(args)
            )
            if control is not None:
                if control.value == "+":
                    detail = "+n relative pointer"
                elif control.value == "/":
                    detail = "'/' line advance"
                elif control.type == TokType.NUMBER:
                    detail = "column-range controls"
                elif control.value == "~":
                    detail = "'~' DSD edit"
                elif control.value == ":":
                    detail = "':' modified-list edit"
                else:
                    detail = repr(control.value)
                raise self._put_control_error(control, detail)
            args.append(expr)

            previous = self.toks[self.i - 1] if self.i else None
            fmt = self._parse_put_format(previous)
            formats.append(fmt)
            separators.append(False)

            if self.peek().type == TokType.COMMA:
                self.advance()
                separators[-1] = True
                if self.peek().type in (TokType.SEMI, TokType.EOF):
                    raise self._err("PUT separator ',' must be followed by a value", self.peek().pos)
                continue

            # A control at this point was not consumed as an expression
            # operator.  Reject it rather than silently changing the record.
            nxt = self.peek()
            if nxt.type == TokType.OP:
                if nxt.value == "~":
                    raise self._put_control_error(nxt, "'~' DSD edit")
                if nxt.value == "@":
                    if args:
                        self.advance()
                        if self.peek().type not in (TokType.SEMI, TokType.EOF):
                            raise self._put_control_error(nxt, "@/@@/@n pointer controls")
                        hold = True
                        break
                    raise self._put_control_error(nxt, "@/@@/@n pointer controls")
                if nxt.value == "#":
                    raise self._put_control_error(nxt, "#n line pointer controls")
                if nxt.value == "/":
                    raise self._put_control_error(nxt, "'/' line advance")

        self.skip_to_semi()
        return A.PutStmt(args=args, formats=formats, separators=separators, hold=hold)

    def _parse_call(self):
        call_token = self.peek()
        self.advance()  # 'call'
        if self.peek().type != TokType.IDENT:
            raise self._err(
                "CALL requires a routine name", call_token.pos
            )
        routine_token = self.peek()
        name = self.advance().value.lower()
        args = []
        if self.peek().type == TokType.LPAREN:
            self.advance()
            while self.peek().type != TokType.RPAREN and self.peek().type != TokType.EOF:
                args.append(self.parse_expr())
                if self.peek().type == TokType.COMMA:
                    self.advance()
            if self.peek().type == TokType.RPAREN:
                self.advance()
        self.skip_to_semi()
        return A.CallStmt(name=name, args=args, pos=routine_token.pos)

    def _parse_input(self):
        self.advance()
        varlist = []
        items = []
        has_control = False
        while self.peek().type not in (TokType.SEMI, TokType.EOF):
            tok = self.peek()
            if tok.type == TokType.OP and tok.value == "@":
                self.advance()
                if self.peek().type == TokType.OP and self.peek().value == "@":
                    # @@ — hold the input line across multiple OUTPUT iterations
                    self.advance()
                    items.append(("hold_all",))
                    has_control = True
                elif self.peek().type == TokType.NUMBER:
                    n = int(float(self.advance().value))
                    items.append(("ptr_abs", n))
                    has_control = True
                # `@var`/trailing single `@` (hold line for next INPUT) not
                # fully supported; skip silently to avoid stalling the loop.
                continue
            if tok.type == TokType.OP and tok.value == "+":
                self.advance()
                if self.peek().type == TokType.NUMBER:
                    n = int(float(self.advance().value))
                    items.append(("ptr_rel", n))
                    has_control = True
                continue
            if tok.type == TokType.OP and tok.value == "/":
                self.advance()
                items.append(("newline",))
                has_control = True
                continue
            if tok.type == TokType.OP and tok.value == "#":
                self.advance()
                if self.peek().type == TokType.NUMBER:
                    n = int(float(self.advance().value))
                    items.append(("line_abs", n))
                    has_control = True
                continue
            if tok.type == TokType.IDENT:
                name = self.advance().value.lower()
                is_char = False
                if self.peek().type == TokType.OP and self.peek().value == "$":
                    is_char = True
                    self.advance()
                width = None
                decimals = None
                start = None
                end = None
                informat = None
                # Colon-modified informat: `var :informat.` — reads a free-form
                # token (like a date literal) and converts via the informat.
                if self.peek().type == TokType.OP and self.peek().value == ":":
                    self.advance()  # consume ':'
                    if (
                        self.peek().type == TokType.IDENT
                        and (
                            (self.peek(1).type == TokType.OP and self.peek(1).value == ".")
                            or (
                                self.peek(1).type == TokType.NUMBER
                                and self.peek(1).value.startswith(".")
                            )
                        )
                    ):
                        raw_name = self.advance().value
                        full = self._consume_format_suffix(raw_name)
                        base, _, dec_part = full.partition(".")
                        m = re.match(r"^([a-zA-Z]+)(\d*)$", base)
                        if m:
                            informat = m.group(1).lower()
                            if m.group(2):
                                width = int(m.group(2))
                        else:
                            informat = base.lower()
                        if dec_part:
                            decimals = int(dec_part)
                        has_control = True
                    # else: lone ':' with no informat — ignore
                elif self.peek().type == TokType.NUMBER:
                    nxt1 = self.peek(1)
                    if nxt1.type == TokType.OP and nxt1.value == "-":
                        # column range: var start-end
                        start = int(float(self.advance().value))
                        self.advance()  # '-'
                        if self.peek().type == TokType.NUMBER:
                            end = int(float(self.advance().value))
                        has_control = True
                    else:
                        raw = self.peek().value
                        if "." in raw:
                            # fused width.decimals, e.g. NUMBER '6.2'
                            self.advance()
                            w_part, d_part = raw.split(".", 1)
                            width = int(w_part) if w_part else None
                            decimals = int(d_part) if d_part else None
                            has_control = True
                        elif nxt1.type == TokType.OP and nxt1.value == ".":
                            # width followed by a bare '.' (optionally '.N')
                            width = int(self.advance().value)
                            self.advance()  # '.'
                            if self.peek().type == TokType.NUMBER:
                                decimals = int(float(self.advance().value))
                            has_control = True
                        # else: a bare trailing number with no '.' isn't a
                        # recognized width informat; leave it unconsumed.
                elif self.peek().type == TokType.IDENT and (
                    (self.peek(1).type == TokType.OP and self.peek(1).value == ".")
                    or (
                        self.peek(1).type == TokType.NUMBER
                        and self.peek(1).value.startswith(".")
                    )
                ):
                    # Named informat, e.g. `dt date9.` / `amt comma8.2` --
                    # tokenizes as IDENT(name) then a '.' suffix (bare OP '.'
                    # or a fused NUMBER '.N' when decimals follow). A genuine
                    # next variable name is never immediately followed by
                    # '.' here, so this can't be confused with `input a b;`.
                    # Reuse the same fused-suffix consumption FORMAT/PUT
                    # format specs already use (_consume_format_suffix)
                    # rather than reinventing it.
                    raw_name = self.advance().value
                    full = self._consume_format_suffix(raw_name)
                    base, _, dec_part = full.partition(".")
                    m = re.match(r"^([a-zA-Z]+)(\d*)$", base)
                    if m:
                        informat = m.group(1).lower()
                        if m.group(2):
                            width = int(m.group(2))
                    else:
                        informat = base.lower()
                    if dec_part:
                        decimals = int(dec_part)
                    has_control = True
                # Detect numbered variable range: s1-s5 (name immediately
                # followed by OP '-' and another IDENT, e.g. s1-s5)
                if (not has_control and not width and not start
                        and self.peek().type == TokType.OP and self.peek().value == "-"
                        and self.peek(1).type == TokType.IDENT):
                    self.advance()  # consume '-'
                    last_name = self.advance().value.lower()
                    for expanded_name in _expand_var_range(name, last_name):
                        varlist.append((expanded_name, is_char))
                        items.append(("var", expanded_name, is_char, None, None, None, None, None))
                    continue
                varlist.append((name, is_char))
                items.append(
                    ("var", name, is_char, width, decimals, start, end, informat)
                )
                continue
            # unrecognized token (e.g. stray punctuation): skip it, mirroring
            # the old skip-to-semi tolerance.
            self.advance()
        self.skip_to_semi()
        return A.InputStmt(vars=varlist, items=items if has_control else None)

    def _parse_infile(self):
        infile_token = self.peek()
        self.advance()  # 'infile'
        if self.peek().type == TokType.STRING:
            path = self.advance().value
        elif self.peek().type == TokType.IDENT:
            path = self.advance().value
        else:
            raise self._err("INFILE requires a file name or fileref", infile_token.pos)
        dlm = None
        dsd = False
        firstobs = 1
        obs = None
        truncover = False
        while self.peek().type not in (TokType.SEMI, TokType.EOF):
            key_token = self.peek()
            if key_token.type != TokType.IDENT:
                raise self._err(
                    f"unexpected token {key_token.value!r} in INFILE statement",
                    key_token.pos,
                )
            key = self.advance().value.lower()
            if self.peek().type == TokType.OP and self.peek().value == "=":
                self.advance()
                if key not in _INFILE_OPTIONS:
                    raise self._err(
                        f"unsupported INFILE option {key.upper()}=; "
                        "supported options are DLM/DELIMITER=, FIRSTOBS=, "
                        "OBS=/LASTOBS=",
                        key_token.pos,
                    )
                if self.peek().type in (TokType.SEMI, TokType.EOF):
                    raise self._err(
                        f"INFILE option {key.upper()}= requires a value",
                        key_token.pos,
                    )
                value_token = self.advance()
                if key in ("dlm", "delimiter"):
                    if value_token.type not in (TokType.STRING, TokType.IDENT, TokType.NUMBER):
                        raise self._err(
                            f"INFILE option {key.upper()}= requires a delimiter value",
                            key_token.pos,
                        )
                    value = value_token.value
                    dlm = value[0] if value else None
                elif key == "firstobs":
                    if value_token.type != TokType.NUMBER:
                        raise self._err(
                            "INFILE option FIRSTOBS= requires a numeric value",
                            key_token.pos,
                        )
                    firstobs = max(int(float(value_token.value)), 1)
                elif key in ("obs", "lastobs"):
                    if value_token.type != TokType.NUMBER:
                        raise self._err(
                            f"INFILE option {key.upper()}= requires a numeric value",
                            key_token.pos,
                        )
                    obs = int(float(value_token.value))
            elif key in _INFILE_FLAGS:
                if key == "dsd":
                    dsd = True
                else:
                    # Both spellings are accepted; the runtime pads short
                    # records in the same documented MISSOVER-style way.
                    truncover = True
            else:
                raise self._err(
                    f"unsupported INFILE option {key.upper()}; "
                    "supported options are DLM/DELIMITER=, DSD, FIRSTOBS=, "
                    "OBS=/LASTOBS=, TRUNCOVER, and MISSOVER",
                    key_token.pos,
                )
        self.skip_to_semi()
        return A.InfileStmt(path=path, dlm=dlm, dsd=dsd, firstobs=firstobs,
                            obs=obs, truncover=truncover)

    def _parse_file(self):
        self.advance()  # 'file'
        if self.peek().type == TokType.STRING:
            path = self.advance().value
        elif self.peek().type == TokType.IDENT:
            path = self.advance().value
        else:
            path = ""
        mod = False
        dlm = None
        while self.peek().type not in (TokType.SEMI, TokType.EOF):
            if self.peek().type == TokType.IDENT:
                key = self.advance().value.lower()
                if self.peek().type == TokType.OP and self.peek().value == "=":
                    self.advance()
                    if key in ("dlm", "delimiter"):
                        if self.peek().type == TokType.STRING:
                            v = self.advance().value
                            dlm = v[0] if v else None
                        elif self.peek().type != TokType.SEMI:
                            v = self.advance().value
                            dlm = v[0] if v else None
                    elif self.peek().type not in (TokType.SEMI,):
                        self.advance()
                else:
                    if key == "mod":
                        mod = True
            else:
                self.advance()
        self.skip_to_semi()
        return A.FileStmt(path=path, mod=mod, dlm=dlm)

    def _parse_abort(self):
        self.advance()  # 'abort'
        msg = None
        # ABORT CANCEL "msg"; / ABORT RETURN ... / ABORT "msg";
        while self.peek().type not in (TokType.SEMI, TokType.EOF):
            if self.peek().type == TokType.STRING:
                msg = self.advance().value
            else:
                self.advance()
        self.skip_to_semi()
        return A.AbortStmt(message=msg)

    def _parse_datalines(self):
        # find raw text from current token's source position up to a line
        # containing only ';' (or 'run;') and treat each line as one record.
        kw_pos = self.peek().pos
        self.advance()  # 'datalines' / 'cards'
        # find the ';' that terminates the DATALINES statement itself
        j = self.source.find(";", kw_pos)
        body_start = j + 1
        m = re.search(r"\n[ \t]*;", self.source[body_start:])
        if m is None:
            # SAS requires the DATALINES block to be terminated by a line
            # containing only ';'.  Without one there is no way to tell data
            # from the steps that follow, and guessing used to swallow the
            # rest of the program as data records -- silently dropping every
            # later step.  Fail with the source position instead.
            raise self._err(
                "unterminated DATALINES block: expected a line containing only ';' "
                "after the data records",
                kw_pos,
            )
        end = body_start + m.start()
        terminator_end = body_start + m.end()
        lines = [ln for ln in self.source[body_start:end].split("\n") if ln.strip() != ""]
        # resync token cursor past the consumed raw region and the terminator ';'
        while self.peek().pos < terminator_end and self.peek().type != TokType.EOF:
            self.advance()
        return A.DatalinesStmt(lines=lines)

    def _parse_delete(self):
        self.advance()
        self.skip_to_semi()
        return A.DeleteStmt()

    def _parse_goto(self):
        self.advance()  # consume 'goto'
        t = self.peek()
        if t.type == TokType.IDENT:
            label = self.advance().value.lower()
        else:
            label = "unknown"
        self.skip_to_semi()
        return A.GotoStmt(label=label)

    def _parse_goto_to(self):
        """Handle 'GO TO label' (two-word form)."""
        self.advance()  # consume 'go'
        t = self.peek()
        if t.type == TokType.IDENT and t.value.lower() == "to":
            self.advance()  # consume 'to'
        t = self.peek()
        if t.type == TokType.IDENT:
            label = self.advance().value.lower()
        else:
            label = "unknown"
        self.skip_to_semi()
        return A.GotoStmt(label=label)

    def _parse_link(self):
        self.advance()  # consume 'link'
        t = self.peek()
        if t.type == TokType.IDENT:
            label = self.advance().value.lower()
        else:
            label = "unknown"
        self.skip_to_semi()
        return A.LinkStmt(label=label)

    def _parse_return(self):
        self.advance()
        if self.peek().type == TokType.LPAREN:
            # RETURN(expr); -- only meaningful inside a PROC FCMP function
            # body; the DATA step's bare RETURN; keeps its own meaning.
            self.advance()
            expr = A.Missing()
            if self.peek().type != TokType.RPAREN:
                expr = self.parse_expr()
            if self.peek().type == TokType.RPAREN:
                self.advance()
            self.skip_to_semi()
            return A.FcmpReturnStmt(expr=expr)
        self.skip_to_semi()
        return A.ReturnStmt()

    def _parse_assignment_or_sum(self):
        target = self._parse_lvalue()
        if self.peek().type == TokType.OP and self.peek().value == "+":
            self.advance()
            expr = self.parse_expr()
            self.skip_to_semi()
            return A.CallStmt(name="__sum__", args=[target, expr])
        if self.peek().type == TokType.OP and self.peek().value == "=":
            self.advance()
            expr = self.parse_expr()
            self.skip_to_semi()
            return A.Assign(target=target, expr=expr)
        # unrecognized statement shape; skip it
        self.skip_to_semi()
        return None

    def _parse_lvalue(self):
        name = self.advance().value.lower()
        _next = self.peek()
        _is_lparen = (_next.type == TokType.LPAREN or
                      (_next.type == TokType.OP and _next.value == "("))
        if name == "substr" and _is_lparen:
            # SUBSTR(var, pos [, len]) = value -- substring replacement target
            self.advance()  # consume '('
            args = [self.parse_expr()]
            while self.peek().type == TokType.COMMA:
                self.advance()
                args.append(self.parse_expr())
            _rp = self.peek()
            if _rp.type == TokType.RPAREN or (_rp.type == TokType.OP and _rp.value == ")"):
                self.advance()
            return A.Call(name="substr", args=args)
        if self.peek().type == TokType.OP and self.peek().value in ("{", "["):
            self.advance()
            indices = [self.parse_expr()]
            while self.peek().type == TokType.COMMA:
                self.advance()
                indices.append(self.parse_expr())
            if self.peek().type == TokType.OP and self.peek().value in ("}", "]"):
                self.advance()
            if len(indices) == 1:
                return A.ArrayRef(name=name, index=indices[0])
            return A.ArrayRef(name=name, indices=indices)
        return A.Var(name=name)

    # ------------- expressions -------------
    def parse_expr(self):
        return self.parse_or()

    def parse_or(self):
        left = self.parse_and()
        while self.is_kw("or") or (self.peek().type == TokType.OP and self.peek().value == "|" and not (self.peek(1).type == TokType.OP and self.peek(1).value == "|")):
            self.advance()
            right = self.parse_and()
            left = A.BinOp("or", left, right)
        return left

    def parse_and(self):
        left = self.parse_not()
        while self.is_kw("and") or self.is_kw("snd"):
            # `snd` is accepted as a typo-tolerant alias for AND so that
            # teaching files with `where a='x' snd b contains 'y'` still run.
            self.advance()
            right = self.parse_not()
            left = A.BinOp("and", left, right)
        return left

    def parse_not(self):
        if self.is_kw("not"):
            self.advance()
            return A.UnaryOp("not", self.parse_not())
        return self.parse_cmp()

    def _in_value_can_start(self, tok: Token) -> bool:
        """Whether ``tok`` can begin another value in an IN list.

        SAS permits both commas and whitespace as IN-list separators.  The
        expression parser deliberately stops before the next value, so this
        small predicate lets us accept the common whitespace-separated form
        without accidentally swallowing an operator or a statement keyword.
        """
        if tok.type in (TokType.NUMBER, TokType.STRING, TokType.LPAREN):
            return True
        if tok.type == TokType.OP:
            return tok.value in {".", "+", "-"}
        if tok.type != TokType.IDENT:
            return False
        return tok.value.lower() not in {
            "and", "or", "in", "not", "contains", "like", "then", "else",
            "do", "end", "run",
        }

    def _parse_in_list(self, operator_name: str) -> A.Call:
        """Parse and validate the parenthesized value list for IN/NOT IN.

        The AST uses a private ``__list__`` call for this node.  Keeping the
        list construction in one place is important: the old parser accepted
        an empty/malformed list and then silently discarded the remainder of
        a statement.  This subset intentionally rejects SAS range/prefix
        forms (``:``) and nested IN predicates rather than approximating them.
        """
        self.expect(TokType.LPAREN)
        if self.peek().type == TokType.RPAREN:
            raise self._err(f"{operator_name.upper()} list must contain at least one value")

        items = []
        while True:
            if self.peek().type in (TokType.RPAREN, TokType.EOF):
                raise self._err(f"{operator_name.upper()} list is missing a value or closing ')'")
            if not self._in_value_can_start(self.peek()):
                raise self._err(
                    f"expected a value in {operator_name.upper()} list, found "
                    f"{self.peek().value!r}"
                )
            before = self.i
            item = self.parse_expr()
            if self.i == before:
                raise self._err(f"expected a value in {operator_name.upper()} list")
            if isinstance(item, A.BinOp) and item.op in ("in", "not in"):
                raise self._err(
                    f"nested {item.op.upper()} expressions are not supported inside an "
                    f"{operator_name.upper()} list"
                )
            items.append(item)

            nxt = self.peek()
            if nxt.type == TokType.COMMA:
                self.advance()
                if self.peek().type == TokType.RPAREN:
                    raise self._err(
                        f"trailing comma in {operator_name.upper()} list; remove it or add a value"
                    )
                continue
            if nxt.type == TokType.RPAREN:
                self.advance()
                break
            if nxt.type == TokType.OP and nxt.value == ":":
                raise self._err(
                    f"{operator_name.upper()} range/prefix syntax (':') is not supported; "
                    "list each value explicitly"
                )
            if not self._in_value_can_start(nxt):
                raise self._err(
                    f"expected ',' or ')' after a value in {operator_name.upper()} list, "
                    f"found {nxt.value!r}"
                )
            # No comma: SAS also accepts whitespace-separated IN values.  The
            # next loop parses the following value as a separate item.

        return A.Call("__list__", items)

    def _validate_in_follow_token(self, operator_name: str):
        """Reject a stray token after a complete IN predicate.

        Statement parsing is intentionally permissive for legacy teaching
        syntax, but silently accepting ``x in (1, 2) junk`` would make a
        malformed membership test look valid.  Keep the allow-list limited to
        operators/delimiters that can actually continue an expression.
        """
        tok = self.peek()
        if tok.type in {
            TokType.EOF, TokType.SEMI, TokType.RPAREN, TokType.COMMA,
        }:
            return
        if tok.type == TokType.OP:
            if tok.value in {
                "+", "-", "*", "/", "**", "||", "!!", "=", "^=", "~=",
                "<", ">", "<=", ">=", "?", "|", "]", "}",
            }:
                return
            if tok.value == ":":
                raise self._err(
                    f"{operator_name.upper()} prefix/range modifier ':' is not supported"
                )
            raise self._err(
                f"unexpected token {tok.value!r} after {operator_name.upper()} list"
            )
        if tok.type == TokType.IDENT and tok.value.lower() in {
            "and", "or", "snd", "not", "in", "contains", "like", "eq", "ne",
            "lt", "gt", "le", "ge", "then", "else", "do", "end", "run",
        }:
            return
        raise self._err(
            f"unexpected token {tok.value!r} after {operator_name.upper()} list"
        )

    def _consume_colon_suffix(self) -> bool:
        """Consume a trailing ':' after a comparison operator if present."""
        if self.peek().type == TokType.OP and self.peek().value == ":":
            self.advance()
            return True
        return False

    def parse_cmp(self):
        left = self.parse_concat()
        while True:
            t = self.peek()
            op = None
            has_colon = False
            # BETWEEN / NOT BETWEEN have lower visual priority than IN but are
            # still comparison-level predicates. Detect them before ordinary
            # operators so `a not between 1 and 5` parses as one predicate
            # instead of `a not` + `between`.
            if (
                t.type == TokType.IDENT
                and t.value.lower() == "not"
                and self.peek(1).type == TokType.IDENT
                and self.peek(1).value.lower() == "between"
            ):
                self.advance()  # NOT
                self.advance()  # BETWEEN
                low = self.parse_concat()
                if not self.is_kw("and"):
                    raise self._err("BETWEEN requires 'low AND high'; missing AND", self.peek().pos)
                self.advance()  # AND
                high = self.parse_concat()
                left = A.Between(expr=left, low=low, high=high, negated=True)
                continue
            if t.type == TokType.IDENT and t.value.lower() == "between":
                self.advance()
                low = self.parse_concat()
                if not self.is_kw("and"):
                    raise self._err("BETWEEN requires 'low AND high'; missing AND", self.peek().pos)
                self.advance()  # AND
                high = self.parse_concat()
                left = A.Between(expr=left, low=low, high=high, negated=False)
                continue
            if t.type == TokType.OP and t.value in ("=", "^=", "~=", "<", ">", "<=", ">="):
                op = t.value
                self.advance()
                has_colon = self._consume_colon_suffix()
                if has_colon:
                    op = op + ":"
            elif t.type == TokType.OP and t.value == "?":
                # SAS `?` operator is an alias for CONTAINS. The colon prefix
                # modifier applies only to comparison operators; CONTAINS is not
                # a comparison in that sense and `?:` is rejected rather than
                # approximated.
                if self.peek(1).type == TokType.OP and self.peek(1).value == ":":
                    raise self._err("colon modifier ':' is not supported for CONTAINS/? operator")
                op = "contains"
                self.advance()
            elif t.type == TokType.IDENT and t.value.lower() in _CMP_WORDS:
                op = _CMP_WORDS[t.value.lower()]
                self.advance()
                has_colon = self._consume_colon_suffix()
                if has_colon:
                    op = op + ":"
            elif t.type == TokType.IDENT and t.value.lower() in ("contains", "like"):
                if self.peek(1).type == TokType.OP and self.peek(1).value == ":":
                    raise self._err(f"colon modifier ':' is not supported for {t.value.upper()} operator")
                op = t.value.lower()
                self.advance()
            elif t.type == TokType.IDENT and t.value.lower() == "in":
                self.advance()
                right = self._parse_in_list("IN")
                self._validate_in_follow_token("IN")
                left = A.BinOp("in", left, right)
                continue
            elif (
                t.type == TokType.IDENT
                and t.value.lower() == "not"
                and self.peek(1).type == TokType.IDENT
                and self.peek(1).value.lower() == "in"
            ):
                self.advance()  # NOT
                self.advance()  # IN
                right = self._parse_in_list("NOT IN")
                self._validate_in_follow_token("NOT IN")
                left = A.BinOp("not in", left, right)
                continue
            else:
                break
            right = self.parse_concat()
            left = A.BinOp(op, left, right)
        return left

    def parse_concat(self):
        left = self.parse_add()
        while self.peek().type == TokType.OP and self.peek().value in ("||", "!!"):
            self.advance()
            right = self.parse_add()
            left = A.BinOp("||", left, right)
        return left

    def parse_add(self):
        left = self.parse_mul()
        while self.peek().type == TokType.OP and self.peek().value in ("+", "-"):
            op = self.advance().value
            right = self.parse_mul()
            left = A.BinOp(op, left, right)
        return left

    def parse_mul(self):
        left = self.parse_unary()
        while self.peek().type == TokType.OP and self.peek().value in ("*", "/"):
            op = self.advance().value
            right = self.parse_unary()
            left = A.BinOp(op, left, right)
        return left

    def parse_unary(self):
        if self.peek().type == TokType.OP and self.peek().value == "-":
            self.advance()
            return A.UnaryOp("-", self.parse_unary())
        if self.peek().type == TokType.OP and self.peek().value == "+":
            self.advance()
            return self.parse_unary()
        return self.parse_pow()

    def parse_pow(self):
        left = self.parse_atom()
        if self.peek().type == TokType.OP and self.peek().value == "**":
            self.advance()
            right = self.parse_unary()
            return A.BinOp("**", left, right)
        return left

    def _parse_strict_expression_call(self, name: str, pos: int | None = None) -> A.Call:
        """Parse a comma-separated call while preserving malformed syntax.

        The focused expression functions have fixed signatures, so silently
        accepting a trailing comma or an unterminated call would make the
        generated Python differ from the source.  The legacy generic call
        parser remains permissive for compatibility with older teaching
        syntax; these functions use this stricter path.
        """
        self.advance()  # '('
        args = []
        while True:
            if self.peek().type == TokType.EOF:
                raise self._err(f"unterminated call to {name.upper()}(); expected ')'")
            if self.peek().type == TokType.RPAREN:
                if args:
                    raise self._err(f"trailing comma in call to {name.upper()}()")
                self.advance()
                return A.Call(name=name, args=args, pos=pos)
            args.append(self.parse_expr())
            if self.peek().type == TokType.COMMA:
                self.advance()
                if self.peek().type == TokType.RPAREN:
                    raise self._err(f"trailing comma in call to {name.upper()}()")
                continue
            if self.peek().type == TokType.RPAREN:
                self.advance()
                return A.Call(name=name, args=args, pos=pos)
            raise self._err(
                f"expected ',' or ')' in call to {name.upper()}(), "
                f"found {self.peek().value!r}"
            )

    def parse_atom(self):
        t = self.peek()
        if t.type == TokType.LPAREN:
            self.advance()
            e = self.parse_expr()
            if self.peek().type == TokType.RPAREN:
                self.advance()
            return e
        if t.type == TokType.NUMBER:
            self.advance()
            return A.Num(float(t.value))
        if t.type == TokType.STRING:
            self.advance()
            # SAS date/time/datetime literals: '01JAN2010'd, '12:34't,
            # '01JAN2010:12:34:56'dt -- the suffix must immediately follow
            # the closing quote (char right before it is the quote itself).
            nxt = self.peek()
            if nxt.type == TokType.IDENT and nxt.pos > 0 and self.source[nxt.pos - 1] in ("'", '"'):
                suffix = nxt.value.lower()
                sasnum = None
                if suffix == "d":
                    sasnum = parse_sas_date_literal(t.value)
                elif suffix == "t":
                    sasnum = parse_sas_time_literal(t.value)
                elif suffix == "dt":
                    sasnum = parse_sas_datetime_literal(t.value)
                if sasnum is not None:
                    self.advance()
                    return A.Num(sasnum)
            return A.Str(t.value)
        if t.type == TokType.OP and t.value == ".":
            self.advance()
            # .a through .z and ._ are SAS "special missing" values; treat as Missing
            if (self.peek().type == TokType.IDENT
                    and len(self.peek().value) == 1
                    and self.peek().value.lower() in "abcdefghijklmnopqrstuvwxyz_"):
                self.advance()
            return A.Missing()
        if t.type == TokType.IDENT:
            name = t.value
            name_l = name.lower()
            if name_l in ("first", "last") and self.peek(1).type == TokType.OP and self.peek(1).value == "." and self.peek(2).type == TokType.IDENT:
                self.advance()
                self.advance()
                var = self.advance().value.lower()
                return A.DotVar(kind=name_l, var=var)
            self.advance()
            if (self.peek().type == TokType.OP and self.peek().value == "."
                    and self.peek(1).type == TokType.IDENT and self.peek(2).type == TokType.LPAREN):
                return self._parse_hash_call_tail(name_l)
            if self.peek().type == TokType.LPAREN:
                if name_l in ("lpad", "rpad", "indexw", "strtok", "inputn", "putn"):
                    return self._parse_strict_expression_call(name_l, t.pos)
                self.advance()
                if name_l in ("put", "input"):
                    if self.peek().type == TokType.RPAREN:
                        # No value at all: keep the call empty so the argument
                        # count is reported during code generation.
                        args = []
                    else:
                        args = [self.parse_expr()]
                        if self.peek().type == TokType.COMMA:
                            self.advance()
                            args.append(A.Str(self._parse_format_spec()))
                        # PUT and INPUT take at most two arguments.  Anything
                        # beyond that is collected (so code generation can name
                        # it) instead of being dropped, which would silently
                        # answer a different question than the one asked.
                        while self.peek().type == TokType.COMMA:
                            self.advance()
                            args.append(self.parse_expr())
                    if self.peek().type != TokType.RPAREN:
                        raise self._err(
                            f"unexpected {self.peek().value!r} in call to "
                            f"{name.upper()}(); expected ')'"
                        )
                    self.advance()
                    return A.Call(name=name_l, args=args, pos=t.pos)
                args = []
                while self.peek().type != TokType.RPAREN and self.peek().type != TokType.EOF:
                    # Handle SAS `OF varlist` syntax inside function calls:
                    # sum(of x1-x3) = sum(x1, x2, x3)
                    # sum(of x:) = sum(all vars starting with x)
                    if (self.peek().type == TokType.IDENT
                            and self.peek().value.lower() == "of"
                            and self.peek(1).type == TokType.IDENT):
                        self.advance()  # consume 'of'
                        of_vars = self._parse_of_varlist()
                        args.extend(of_vars)
                        if self.peek().type == TokType.COMMA:
                            self.advance()
                        continue
                    args.append(self.parse_expr())
                    if self.peek().type == TokType.COMMA:
                        self.advance()
                if self.peek().type == TokType.RPAREN:
                    self.advance()
                return A.Call(name=name_l, args=args, pos=t.pos)
            if self.peek().type == TokType.OP and self.peek().value in ("{", "["):
                self.advance()
                indices = [self.parse_expr()]
                while self.peek().type == TokType.COMMA:
                    self.advance()
                    indices.append(self.parse_expr())
                if self.peek().type == TokType.OP and self.peek().value in ("}", "]"):
                    self.advance()
                if len(indices) == 1:
                    return A.ArrayRef(name=name_l, index=indices[0])
                return A.ArrayRef(name=name_l, indices=indices)
            return A.Var(name=name_l)
        # fallback: consume token, return missing
        self.advance()
        return A.Missing()

    def _parse_of_varlist(self) -> list:
        """Parse an `OF varlist` after the OF keyword has been consumed.
        Returns a list of Var or ArrayRef AST nodes.
        Supported forms:
          x1-x3    => Var(x1), Var(x2), Var(x3)
          x1--x3   => Var(x1), Var(x2), Var(x3)  (double dash = numbered range)
          x:       => kept as Var(x:) but noted for special handling
          x1, x2   => Var(x1), Var(x2)
        """
        result = []
        while True:
            if self.peek().type != TokType.IDENT:
                break
            first_name = self.advance().value.lower()
            # x: prefix expansion: collect all vars starting with the prefix
            # (we can't expand at parse time, record as a special Call node)
            if self.peek().type == TokType.OP and self.peek().value == ":":
                self.advance()  # consume ':'
                prefix = first_name
                result.append(A.Call(name="__of_prefix__", args=[A.Str(prefix)]))
            elif (self.peek().type == TokType.OP and self.peek().value in ("-", "--")):
                self.advance()  # consume '-' or '--'
                if self.peek().type == TokType.IDENT:
                    last_name = self.advance().value.lower()
                    # Expand numbered range: x1-x5 → x1, x2, x3, x4, x5
                    vars_in_range = _expand_var_range(first_name, last_name)
                    result.extend(A.Var(v) for v in vars_in_range)
                else:
                    result.append(A.Var(first_name))
            elif (self.peek().type == TokType.OP and self.peek().value in ("[", "{")):
                # array[*] or array{*} wildcard: all elements of that array
                self.advance()  # consume '[' or '{'
                if self.peek().type == TokType.OP and self.peek().value == "*":
                    self.advance()  # consume '*'
                    # consume ']' or '}'
                    if self.peek().type == TokType.OP and self.peek().value in ("]", "}"):
                        self.advance()
                    result.append(A.ArrayRef(name=first_name, index=A.Var("*")))
                else:
                    # normal index: not a wildcard, just add as var and move on
                    result.append(A.Var(first_name))
            else:
                result.append(A.Var(first_name))
            if self.peek().type == TokType.COMMA:
                # consume comma only if next is another var (not ')' or end)
                if self.peek(1).type == TokType.IDENT:
                    self.advance()
                    continue
            break
        return result

    def _parse_format_spec(self) -> str:
        if self.peek().type == TokType.STRING:
            return self.advance().value
        parts = []
        if self.peek().type == TokType.OP and self.peek().value == "$":
            parts.append("$")
            self.advance()
        if self.peek().type == TokType.IDENT:
            parts.append(self.advance().value)
        elif self.peek().type == TokType.NUMBER:
            # A width-only format written without quotes, as in PUT(x, 8.1).
            # Accepting it keeps the unquoted spelling working; the format
            # itself is still checked by the format layer.
            parts.append(self.advance().value)
        return self._consume_format_suffix("".join(parts))

    # ------------- PROC step -------------
    def _split_gam_top_level(self, text: str, delimiter: str) -> list[str]:
        """Split a PROC GAM lexical fragment at *delimiter* outside parens.

        GAM model text is intentionally kept as a small structured fragment:
        ``/`` separates the effect list from MODEL options, but it also occurs
        in response syntax (``event/trials``) and in constrained option values
        such as ``LINK=POWER(-1)``.  A parenthesis-aware split keeps those
        cases from corrupting the clause before code generation validates the
        supported subset.
        """
        parts = []
        start = 0
        depth = 0
        for i, ch in enumerate(text):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth < 0:
                    raise self._err(
                        f"unbalanced ')' in PROC GAM MODEL statement: {text!r}"
                    )
            elif ch == delimiter and depth == 0:
                parts.append(text[start:i])
                start = i + 1
        if depth != 0:
            raise self._err(
                f"unterminated parenthesized value in PROC GAM MODEL statement: {text!r}"
            )
        parts.append(text[start:])
        return parts

    def _parse_proc_gam_model(self, raw: str, pos: int | None = None) -> A.ProcGamModel:
        """Parse the structural pieces of ``PROC GAM ... MODEL``.

        Effect functions themselves are validated by code generation (the
        same place other PROC-specific semantic checks live).  This method
        only separates the response, the balanced effect text, and the
        slash-suffixed MODEL options so those functions never get parsed as
        ordinary DATA-step expressions.
        """
        text = raw.strip()
        # Only the first top-level '=' separates the response from the effect
        # list.  MODEL options such as ``/ DF=6`` contain additional equals
        # signs, so splitting on every '=' would incorrectly reject valid
        # option-bearing statements before code generation can validate them.
        equal_at = None
        depth = 0
        for i, ch in enumerate(text):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth < 0:
                    raise self._err(
                        f"unbalanced ')' in PROC GAM MODEL statement: {text!r}",
                        pos,
                    )
            elif ch == "=" and depth == 0:
                equal_at = i
                break
        if depth != 0:
            raise self._err(
                f"unterminated parenthesized value in PROC GAM MODEL statement: {text!r}",
                pos,
            )
        if equal_at is None:
            raise self._err(
                "PROC GAM MODEL must have the form 'response = effects'",
                pos,
            )

        lhs = text[:equal_at].strip()
        # The response may be ``event/trials`` and may carry SAS's usual
        # parenthesized response options.  The focused GAM implementation
        # validates/rejects those options later, but retaining them here
        # gives code generation a precise diagnostic instead of dropping
        # them during tokenization.
        response_match = re.match(
            r"^\s*([A-Za-z_]\w*)\s*(?:/\s*([A-Za-z_]\w*))?"
            r"\s*(?:\((.*)\))?\s*$",
            lhs,
            re.S,
        )
        if not response_match:
            raise self._err(
                f"could not parse PROC GAM MODEL response {lhs!r}", pos
            )
        response = response_match.group(1).lower()
        trials = response_match.group(2)
        if trials:
            trials = trials.lower()
        response_options = (response_match.group(3) or "").strip()

        rhs = text[equal_at + 1:].strip()
        rhs_parts = self._split_gam_top_level(rhs, "/")
        effects = rhs_parts[0].strip()
        options = "/".join(rhs_parts[1:]).strip() if len(rhs_parts) > 1 else ""
        return A.ProcGamModel(
            response=response,
            trials=trials,
            response_options=response_options,
            effects=effects,
            options=options,
            raw=text,
        )

    def _parse_proc_gam_class(self) -> str:
        """Capture a PROC GAM CLASS statement verbatim for codegen checks."""
        start = self.peek().pos
        self.skip_to_semi()
        return self.source[start:self.peek().pos].strip().rstrip(";").strip()

    def _read_expand_balanced_value(self) -> str:
        """Read a parenthesized PROC EXPAND option value as one token string.

        The constrained real-SAS form ``METHOD=SPLINE(NOTAKNOT)`` is outside
        the implemented subset, but it still needs to survive tokenization as
        one option value so code generation can name that exact unsupported
        form instead of leaking NOTAKNOT into unrelated clauses."""
        self.expect(TokType.LPAREN)
        parts = []
        depth = 1
        while not self.at_eof():
            tok = self.advance()
            if tok.type == TokType.LPAREN:
                depth += 1
            elif tok.type == TokType.RPAREN:
                depth -= 1
                if depth == 0:
                    break
            parts.append(str(tok.value))
        if depth != 0:
            raise self._err("unterminated parenthesized PROC EXPAND option value", tok.pos)
        return "(" + "".join(parts) + ")"

    def _read_proc_option_value(self, proc_name: str, key: str):
        """Read the value of a generic PROC option.

        Most options are a single token, but several name a file and so are
        written unquoted: ``OUTFILE=/tmp/out.csv`` or ``URL=http://x/y``. The
        lexer splits those on the separators, so a single-token read truncated
        the path at the first '/' and produced nonsense like '/' as the
        filename. Reassemble the span up to whitespace or the statement
        terminator for those options.
        """
        path_keys = {
            "outfile", "datafile", "file", "url", "log", "print",
            "htmlfile", "html", "path", "filename", "dest", "location",
            "directory", "source", "out",
        }
        if key.lower() not in path_keys:
            if self.peek().type == TokType.IDENT:
                return self._read_dotted_name()
            return self.advance().value

        # A quoted value is already a single STRING token and must be taken
        # whole -- consuming it and then continuing would glue the next
        # option onto it.
        if self.peek().type == TokType.STRING:
            return self.advance().value

        # Unquoted paths and URLs contain characters the lexer splits on, and
        # the lexer drops the whitespace that separates one option from the
        # next, so there is no reliable token-level way to find the value's
        # end. Read the raw source instead: the value runs from just after
        # the '=' to the next whitespace, which is exactly SAS's rule for an
        # unquoted option value.
        tok = self.peek()
        if tok.type in (TokType.SEMI, TokType.EOF):
            return ""
        # The '=' is the token before this one.
        eq_pos = self.toks[self.i - 1].pos if self.i > 0 else tok.pos
        if self.toks[self.i - 1].value != "=":
            if tok.type == TokType.IDENT:
                return self._read_dotted_name()
            return self.advance().value
        start = eq_pos + 1
        m = re.compile(r"\S+").search(self.source, start)
        if not m:
            return ""
        raw = m.group(0)
        # An unquoted value may abut the statement terminator (`out=r;`), so
        # drop it here rather than reading a dataset name as "r;".
        raw = raw.rstrip(";").rstrip()
        if not raw:
            return ""
        # If the value starts a parenthesized dataset-options block
        # (e.g. out=work.long(rename=(x=y))) the first \S+ stops at the first
        # space inside the parens.  Extend to the matching close paren.
        if "(" in raw:
            depth = raw.count("(") - raw.count(")")
            if depth > 0:
                pos = m.start() + len(raw)
                while pos < len(self.source) and depth > 0:
                    ch = self.source[pos]
                    if ch == "(":
                        depth += 1
                    elif ch == ")":
                        depth -= 1
                    pos += 1
                raw = self.source[m.start():pos].rstrip(";").rstrip()
        # Resync past the consumed value, but never past the terminator: the
        # caller's loop relies on still seeing the ';'.
        target = m.start() + len(raw)
        while not self.at_eof() and self.peek().pos < target:
            self.advance()
        return raw

    def _read_expand_option_value(self, key: str):
        """Read the value token(s) for one PROC EXPAND PROC-statement option."""
        if self.peek().type == TokType.LPAREN:
            return self._read_expand_balanced_value()
        if (
            key == "method"
            and self.peek().type == TokType.IDENT
            and self.peek(1).type == TokType.LPAREN
        ):
            base = self.advance().value
            return base + self._read_expand_balanced_value()
        if self.peek().type == TokType.OP and self.peek().value in ("-", "+"):
            sign = self.advance().value
            if self.peek().type == TokType.NUMBER:
                return sign + self.advance().value
            return sign
        if self.peek().type == TokType.IDENT:
            return self._read_dotted_name()
        return self.advance().value

    def _read_expand_tokens(self) -> list[str]:
        """Tokenize the rest of an unsupported EXPAND clause without letting
        it consume RUN/QUIT or the next top-level DATA/PROC step."""
        parts = []
        while not self.at_eof():
            if self.peek().type == TokType.SEMI:
                self.advance()
                break
            if self.is_kw_any({"run", "quit", "data", "proc"}):
                break
            parts.append(str(self.advance().value))
        return parts

    def _parse_proc_expand_var_or_by(self, keyword: str):
        self.advance()
        names = []
        extra = []
        while not self.at_eof():
            if self.peek().type == TokType.SEMI:
                self.advance()
                break
            if self.is_kw_any({"run", "quit", "data", "proc"}):
                break
            if self.peek().type == TokType.COMMA:
                self.advance()
                continue
            if self.peek().type != TokType.IDENT:
                extra.append(str(self.advance().value))
                continue
            if keyword == "by" and self.is_kw("descending"):
                self.advance()
                extra.append("descending")
                continue
            names.append(self.advance().value.lower())
        return names, extra

    def _parse_proc_expand_id(self):
        self.advance()  # ID
        names = []
        options = {}
        extra = []
        while not self.at_eof():
            if self.peek().type == TokType.SEMI:
                self.advance()
                break
            if self.is_kw_any({"run", "quit", "data", "proc"}):
                break
            if (
                self.peek().type == TokType.IDENT
                and self.peek(1).type == TokType.OP
                and self.peek(1).value == "="
            ):
                key = self.advance().value.lower()
                self.advance()
                options[key] = self._read_expand_option_value(key)
                continue
            if self.peek().type == TokType.IDENT:
                names.append(self.advance().value.lower())
                continue
            extra.append(str(self.advance().value))
        interval = options.get("interval")
        if extra or len(names) > 1:
            options["_extra"] = list(names[1:]) + extra
        variable = names[0] if names else ""
        return A.ProcExpandId(
            variable=variable,
            interval=str(interval) if interval is not None else None,
            options=options,
        )

    def _parse_proc_expand_convert(self, keyword: str):
        """Parse the supported CONVERT/EXPAND statement shape.

        Supported source syntax is ``name``, ``source=target``, or several
        space/comma-separated pairs, optionally followed by slash options.
        Per-series METHOD= is retained; every other slash option is retained
        for code generation to reject by name rather than silently ignore."""
        self.advance()
        specs = []
        while not self.at_eof() and not (
            self.peek().type == TokType.OP and self.peek().value == "/"
        ):
            if self.peek().type == TokType.SEMI:
                self.advance()
                return specs
            if self.is_kw_any({"run", "quit", "data", "proc"}):
                return specs
            if self.peek().type == TokType.COMMA:
                self.advance()
                continue
            if self.peek().type != TokType.IDENT:
                # Keep malformed token content attached to the first series;
                # code generation will reject it with the statement context.
                if specs:
                    specs[0].options.setdefault("_tokens", []).append(str(self.advance().value))
                else:
                    specs.append(A.ProcExpandConvert(
                        source="", target="",
                        options={"_tokens": [str(self.advance().value)]},
                    ))
                continue
            source = self.advance().value.lower()
            target = source
            if self.peek().type == TokType.OP and self.peek().value == "=":
                self.advance()
                if self.peek().type == TokType.IDENT:
                    target = self.advance().value.lower()
                else:
                    target = ""
            specs.append(A.ProcExpandConvert(source=source, target=target))

        slash_options = {}
        if self.peek().type == TokType.OP and self.peek().value == "/":
            self.advance()
            extra = []
            while not self.at_eof():
                if self.peek().type == TokType.SEMI:
                    self.advance()
                    break
                if self.is_kw_any({"run", "quit", "data", "proc"}):
                    break
                if (
                    self.peek().type == TokType.IDENT
                    and self.peek(1).type == TokType.OP
                    and self.peek(1).value == "="
                ):
                    key = self.advance().value.lower()
                    self.advance()
                    slash_options[key] = self._read_expand_option_value(key)
                else:
                    extra.append(str(self.advance().value))
            if extra:
                slash_options["_extra"] = extra
        for spec in specs:
            spec.options.update(slash_options)
            method = spec.options.get("method")
            spec.method = str(method) if method is not None else None
        return specs

    def _parse_proc_expand(self, options: dict) -> A.ProcStep:
        """Token-based parser for the deliberately small PROC EXPAND subset.

        Supported structural statements are ID, BY, VAR, CONVERT (plus the
        intuitive EXPAND alias), OUTPUT OUT=, and WHERE. Unknown statements
        are retained as explicit unsupported clauses for code generation to
        reject; they are never silently dropped."""
        clauses = []
        while not self.at_eof() and not self.is_kw_any({"run", "quit", "data", "proc"}):
            if self.peek().type != TokType.IDENT:
                extra = self._read_expand_tokens()
                if extra:
                    clauses.append(("unsupported", extra))
                continue
            keyword = self.peek().value.lower()
            if keyword == "id":
                clauses.append(("id", self._parse_proc_expand_id()))
            elif keyword == "by":
                clauses.append(("by", self._parse_proc_expand_var_or_by("by")))
            elif keyword == "var":
                clauses.append(("var", self._parse_proc_expand_var_or_by("var")))
            elif keyword in ("convert", "expand"):
                clauses.append((keyword, self._parse_proc_expand_convert(keyword)))
            elif keyword == "output":
                clauses.append(("output", self._parse_output_clause()))
            elif keyword == "where":
                self.advance()
                cond = self.parse_expr()
                clauses.append(("where", cond))
                if self.peek().type == TokType.SEMI:
                    self.advance()
                elif not self.is_kw_any({"run", "quit", "data", "proc"}):
                    self._read_expand_tokens()
            else:
                self.advance()
                extra = self._read_expand_tokens()
                clauses.append(("unsupported", [keyword] + extra))
        if self.is_kw_any({"run", "quit"}):
            self.advance()
            self.skip_to_semi()
        return A.ProcStep(name="expand", options=options, clauses=clauses)

    def _read_gam_proc_option(self, key: str):
        """Read a PROC GAM option, retaining parenthesized option lists.

        The generic PROC-option parser intentionally keeps only one token for
        most procedures.  ``PROC GAM ... SPLINE=(DF=4 DEGREE=3)`` needs the
        complete list so code generation can validate it instead of silently
        mistaking ``DF``/``4`` for bare PROC flags.
        """
        if self.peek().type == TokType.LPAREN:
            self.advance()
            values: dict = {}
            while self.peek().type not in (TokType.RPAREN, TokType.SEMI, TokType.EOF):
                if (self.peek().type == TokType.IDENT
                        and self.peek(1).type == TokType.OP
                        and self.peek(1).value == "="):
                    option_key = self.advance().value.lower()
                    self.advance()  # '='
                    if self.peek().type == TokType.NUMBER:
                        value = float(self.advance().value)
                    elif self.peek().type == TokType.IDENT:
                        value = self._read_dotted_name()
                    elif self.peek().type not in (TokType.SEMI, TokType.EOF, TokType.RPAREN):
                        value = self.advance().value
                    else:
                        value = ""
                    values[option_key] = value
                elif self.peek().type == TokType.IDENT:
                    values[self.advance().value.lower()] = True
                else:
                    self.advance()
            if self.peek().type == TokType.RPAREN:
                self.advance()
            return values
        if self.peek().type == TokType.IDENT:
            return self._read_dotted_name()
        if self.peek().type in (TokType.SEMI, TokType.EOF):
            return True
        return self.advance().value

    def parse_proc_step(self) -> A.ProcStep:
        self.advance()  # 'proc'
        name = self.advance().value.lower()
        options = {}
        score_seen_options: set[str] = set()
        var_seen_options: set[str] = set()
        hpmixed_seen_options: set[str] = set()
        glimmix_seen_options: set[str] = set()
        panel_seen_options: set[str] = set()
        candisc_seen_options: set[str] = set()
        # Focused statistical PROCs have deliberately small option grammars.
        # Keep unexpected option tokens for those procedures so code generation
        # can reject malformed input instead of silently discarding it. Other
        # PROCs retain their historical permissive option parsing.
        proc_option_extras = []
        while self.peek().type not in (TokType.SEMI, TokType.EOF):
            if self.peek().type == TokType.IDENT and self.peek(1).type == TokType.OP and self.peek(1).value == "=":
                key = self.advance().value.lower()
                self.advance()
                if name == "score":
                    if key in score_seen_options:
                        options.setdefault("_duplicate_options", []).append(key)
                    else:
                        score_seen_options.add(key)
                if name == "var":
                    if key in var_seen_options:
                        options.setdefault("_duplicate_options", []).append(key)
                    else:
                        var_seen_options.add(key)
                if name == "hpmixed":
                    if key in hpmixed_seen_options:
                        options.setdefault("_duplicate_options", []).append(key)
                    else:
                        hpmixed_seen_options.add(key)
                if name == "glimmix":
                    if key in glimmix_seen_options:
                        options.setdefault("_duplicate_options", []).append(key)
                    else:
                        glimmix_seen_options.add(key)
                if name in {"panel", "tscsreg"}:
                    if key in panel_seen_options:
                        options.setdefault("_duplicate_options", []).append(key)
                    else:
                        panel_seen_options.add(key)
                if name == "candisc":
                    if key in candisc_seen_options:
                        options.setdefault("_duplicate_options", []).append(key)
                    else:
                        candisc_seen_options.add(key)
                if name in {"means", "summary"} and key == "alpha":
                    # ALPHA= is a signed numeric constant. Keep the sign with
                    # the number and leave a missing value for CodeGen to
                    # diagnose rather than consuming the PROC terminator.
                    sign = 1.0
                    if (self.peek().type == TokType.OP
                            and self.peek().value in ("-", "+")):
                        if self.advance().value == "-":
                            sign = -1.0
                    if self.peek().type == TokType.NUMBER:
                        options[key] = sign * float(self.advance().value)
                    elif (self.peek().type == TokType.OP
                          and self.peek().value == "."):
                        options[key] = self.advance().value
                    elif self.peek().type == TokType.IDENT:
                        options[key] = self._read_dotted_name()
                    elif self.peek().type not in (TokType.SEMI, TokType.EOF):
                        options[key] = self.advance().value
                    else:
                        options[key] = ""
                elif name == "var" and key == "data":
                    # PROC VAR accepts a plain DATA= member only. Consume a
                    # parenthesized dataset-option span so its tokens cannot
                    # masquerade as later PROC options; CodeGen gives the
                    # focused unsupported-option diagnostic.
                    if self.peek().type == TokType.LPAREN:
                        options[key] = None
                        options["_data_options"] = self._consume_var_parenthesized()
                    elif self.peek().type == TokType.IDENT:
                        options[key] = self._read_dotted_name()
                        if self.peek().type == TokType.LPAREN:
                            options["_data_options"] = self._consume_var_parenthesized()
                    elif self.peek().type not in (TokType.SEMI, TokType.EOF):
                        options[key] = self.advance().value
                    else:
                        options[key] = ""
                elif name == "ftest" and key in ("h0", "alpha"):
                    if key in options:
                        raise self._err(
                            f"PROC FTEST {key.upper()}= may be specified only once"
                        )
                    # Keep a signed numeric value together.  The generic PROC
                    # option parser would otherwise consume '-' as the value
                    # and leave the NUMBER token to be mistaken for another
                    # option, silently losing a valid negative constant.
                    sign = 1.0
                    if self.peek().type == TokType.OP and self.peek().value in ("-", "+"):
                        if self.advance().value == "-":
                            sign = -1.0
                    if self.peek().type == TokType.NUMBER:
                        options[key] = sign * float(self.advance().value)
                    elif self.peek().type == TokType.IDENT:
                        options[key] = self._read_dotted_name()
                    elif self.peek().type not in (TokType.SEMI, TokType.EOF):
                        options[key] = self.advance().value
                    else:
                        options[key] = ""
                elif name in {"ftest", "gam", "tobit", "gee", "score", "spectra", "lifereg", "catmod", "hpmixed", "glimmix", "panel", "tscsreg", "candisc"} and key == "data":
                    # Parse DATA= observation options explicitly for the
                    # focused statistical PROCs so their contents cannot
                    # masquerade as PROC options. Code generation applies
                    # WHERE/OBS/FIRSTOBS and rejects other dataset options.
                    # LIFEREG, CATMOD, HPMIXED, and CANDISC also permit
                    # DATA=(WHERE=...): the omitted dataset defaults to the
                    # prior WORK dataset.
                    if name in {"lifereg", "catmod", "hpmixed", "glimmix", "panel", "tscsreg", "candisc"} and self.peek().type == TokType.LPAREN:
                        options[key] = None
                    elif name in {"lifereg", "catmod", "hpmixed", "glimmix", "panel", "tscsreg", "candisc"} and self.peek().type != TokType.IDENT:
                        raise self._err(
                            f"PROC {name.upper()} DATA= requires a dataset name or "
                            "dataset options"
                        )
                    else:
                        raw = (
                            self._read_dotted_name()
                            if self.peek().type == TokType.IDENT else ""
                        )
                        options[key] = raw
                    if self.peek().type == TokType.LPAREN:
                        if name in {"spectra", "hpmixed"}:
                            # HPMIXED has the same small, strict dataset-option
                            # surface as SPECTRA: retain unknown options and
                            # malformed values so CodeGen can reject them by
                            # name instead of silently dropping them.
                            data_opts = self._parse_spectra_dataset_options()
                        else:
                            data_opts = self._parse_dataset_options()
                        for opt_key in ("obs", "firstobs"):
                            if opt_key in data_opts:
                                options[opt_key] = data_opts[opt_key]
                        if data_opts.get("where") is not None:
                            options["_data_where"] = data_opts["where"]
                        unsupported_data = {
                            k: v
                            for k, v in data_opts.items()
                            if k not in {"obs", "firstobs", "where"}
                            and (v is not None and v != [] and v != {} and v != "")
                        }
                        if unsupported_data:
                            options["_data_options"] = unsupported_data
                elif name == "npvar" and key == "h0":
                    if key in options:
                        raise self._err("PROC NPVAR H0= may be specified only once")
                    # H0= is a numeric constant for PROC NPVAR.  Keep the
                    # sign attached to the value (the generic PROC-option
                    # parser below otherwise consumes '-' as the value and
                    # leaves the number to be mistaken for another option),
                    # and retain non-numeric text so codegen can issue a
                    # clear compile-time error rather than silently guessing.
                    sign = 1.0
                    if (self.peek().type == TokType.OP
                            and self.peek().value in ("-", "+")):
                        if self.advance().value == "-":
                            sign = -1.0
                    if self.peek().type == TokType.NUMBER:
                        options[key] = sign * float(self.advance().value)
                    elif self.peek().type == TokType.IDENT:
                        options[key] = self._read_dotted_name()
                    else:
                        options[key] = (self.advance().value
                                        if self.peek().type not in (TokType.SEMI, TokType.EOF)
                                        else "")
                elif name == "quantreg" and key == "quantile":
                    # QUANTILE= may be given as a single value or (out of
                    # scope here) a space-separated / parenthesized list of
                    # several quantiles, e.g. QUANTILE=0.25 0.5 0.75 or
                    # QUANTILE=(0.25 0.5 0.75). Collect every value so
                    # codegen can raise a clear error for the multi-value
                    # case instead of silently keeping only the first.
                    vals = []
                    paren = self.peek().type == TokType.LPAREN
                    if paren:
                        self.advance()
                    while self.peek().type == TokType.NUMBER:
                        vals.append(self.advance().value)
                    if paren and self.peek().type == TokType.RPAREN:
                        self.advance()
                    options[key] = vals
                elif name == "tobit" and key in ("lower", "upper"):
                    # Keep a signed numeric PROC-level bound together.  The
                    # generic option parser would otherwise consume '-' as
                    # the value and leave the number looking like a second
                    # bare option (codegen still validates/rejects malformed
                    # values with a useful diagnostic).
                    sign = 1.0
                    if (self.peek().type == TokType.OP
                            and self.peek().value in ("-", "+")):
                        if self.advance().value == "-":
                            sign = -1.0
                    if self.peek().type == TokType.NUMBER:
                        options[key] = sign * float(self.advance().value)
                    elif self.peek().type == TokType.IDENT:
                        options[key] = self._read_dotted_name()
                    else:
                        options[key] = (self.advance().value
                                        if self.peek().type not in (TokType.SEMI, TokType.EOF)
                                        else "")
                elif name == "lifereg" and key in ("d", "dist", "distribution"):
                    if key in options:
                        raise self._err(
                            f"PROC LIFEREG {key.upper()}= may be specified only once"
                        )
                    if self.peek().type == TokType.IDENT:
                        options[key] = self._read_dotted_name()
                    elif self.peek().type not in (TokType.SEMI, TokType.EOF):
                        options[key] = self.advance().value
                    else:
                        options[key] = None
                elif name == "expand":
                    # Keep parenthesized METHOD= values (for example
                    # METHOD=SPLINE(NOTAKNOT)) together.  Code generation
                    # rejects the constrained form explicitly, but the
                    # parser must not let its tokens masquerade as bare PROC
                    # options or as a later statement.
                    options[key] = self._read_expand_option_value(key)
                elif name == "spectra":
                    # PROC SPECTRA has a deliberately small option grammar.
                    # Retain values (including parenthesized/list values) so
                    # code generation can reject malformed or unsupported
                    # forms instead of silently losing tokens.
                    options[key] = self._read_spectra_option_value(key)
                elif name == "hpmixed" and key == "where":
                    # WHERE is normally a PROC statement, but accepting the
                    # familiar ``proc hpmixed ... where=(condition)`` spelling
                    # as a small compiler convenience keeps the focused filter
                    # surface consistent with DATA=(WHERE=...).
                    if self.peek().type == TokType.LPAREN:
                        self.advance()
                        expr = self.parse_expr()
                        if self.peek().type == TokType.RPAREN:
                            self.advance()
                        options["_proc_where"] = expr
                    elif self.peek().type not in (TokType.SEMI, TokType.EOF):
                        options["_proc_where"] = self.parse_expr()
                    else:
                        options["_proc_where"] = True
                elif name == "gam":
                    options[key] = self._read_gam_proc_option(key)
                elif name == "score" and self.peek().type in (TokType.SEMI, TokType.EOF):
                    # Do not consume the PROC terminator for a malformed
                    # `SCORE=;`/`OUT=;`/`TYPE=;`; CodeGen will issue the
                    # focused required-value diagnostic below.
                    options[key] = ""
                else:
                    val = self._read_proc_option_value(name, key)
                    options[key] = val
                    # For the general DATA= option, also parse any
                    # parenthesized dataset options (WHERE=, KEEP=, OBS=, etc.)
                    if key == "data" and self.peek().type == TokType.LPAREN:
                        data_opts = self._parse_dataset_options()
                        if data_opts.get("where") is not None:
                            options["_data_where"] = data_opts["where"]
                        if data_opts.get("keep"):
                            options["_data_keep"] = data_opts["keep"]
                        if data_opts.get("drop"):
                            options["_data_drop"] = data_opts["drop"]
                        if data_opts.get("rename"):
                            options["_data_rename"] = data_opts["rename"]
                        for _opt_key in ("obs", "firstobs"):
                            if _opt_key in data_opts:
                                options[_opt_key] = data_opts[_opt_key]
            elif self.peek().type == TokType.IDENT:
                flag = self.advance().value
                if name == "score":
                    flag_key = flag.lower()
                    if flag_key in score_seen_options:
                        options.setdefault("_duplicate_options", []).append(flag_key)
                    else:
                        score_seen_options.add(flag_key)
                if name == "var":
                    flag_key = flag.lower()
                    if flag_key in var_seen_options:
                        options.setdefault("_duplicate_options", []).append(flag_key)
                    else:
                        var_seen_options.add(flag_key)
                if name == "candisc":
                    flag_key = flag.lower()
                    if flag_key in candisc_seen_options:
                        options.setdefault("_duplicate_options", []).append(flag_key)
                    else:
                        candisc_seen_options.add(flag_key)
                if flag.lower() == "data":
                    raise self._err(
                        f"PROC {name.upper()} has bare 'DATA' with no '=' "
                        f"(did you mean DATA=...? e.g. 'DATA+...' is not valid SAS)"
                    )
                # Tolerance for `OUT dataset` without '=' (teaching files
                # sometimes write `proc sort ... out work.sales;`).
                if (
                    flag.lower() == "out"
                    and name != "spectra"
                    and self.peek().type == TokType.IDENT
                ):
                    options["out"] = self._read_dotted_name()
                else:
                    options[flag.lower()] = True
            else:
                extra_tok = self.advance()
                if name in {"score", "spectra", "catmod", "var", "hpmixed", "glimmix", "panel", "tscsreg", "optex", "timeid", "trantab", "ginside", "candisc", "multtest"} or (
                    name == "ftest" and extra_tok.value not in ("(", ")", ",")
                ):
                    proc_option_extras.append(str(extra_tok.value))
        if name in {"ftest", "score", "spectra", "var", "hpmixed", "candisc", "multtest", "optex", "timeid", "trantab", "ginside"} and proc_option_extras:
            options["_extra"] = proc_option_extras
        self.skip_to_semi()

        if name == "var":
            return self._parse_proc_var(options)
        if name == "sql":
            return self._parse_proc_sql(options)
        if name == "format":
            return self._parse_proc_format(options)
        if name == "fcmp":
            return self._parse_proc_fcmp(options)
        if name == "arima":
            return self._parse_proc_arima(options)
        if name == "spectra":
            return self._parse_proc_spectra(options)
        if name == "expand":
            return self._parse_proc_expand(options)
        if name == "catalog":
            return self._parse_proc_catalog(options)

        clauses = []
        while not self.at_eof() and not self.is_kw("run") and not self.is_kw("quit") and not self.is_kw("data") and not self.is_kw("proc"):
            if self.peek().type != TokType.IDENT:
                if name == "candisc" or name in {"optex", "timeid", "trantab", "ginside"}:
                    start = self.peek().pos
                    self.skip_to_semi()
                    raw = self.source[start:self.peek().pos].strip()
                    if raw:
                        if name == "candisc":
                            clauses.append(("unsupported", raw))
                        else:
                            clauses.append(("unsupported", raw.rstrip(";").strip()))
                else:
                    self.skip_to_semi()
                continue
            ckw = self.peek().value.lower()
            if name == "datasets" and ckw == "modify":
                # PROC DATASETS MODIFY dsname; rename/label ...; run;
                self.advance()  # consume 'modify'
                mod_ds = None
                if self.peek().type == TokType.IDENT:
                    mod_ds = normalize_dsname(self._read_dotted_name())
                self.skip_to_semi()
                mod_clauses: list = []
                while (not self.at_eof()
                       and not self.is_kw("run")
                       and not self.is_kw("quit")
                       and not self.is_kw("modify")
                       and not self.is_kw("data")
                       and not self.is_kw("proc")):
                    if self.peek().type != TokType.IDENT:
                        self.skip_to_semi()
                        continue
                    sub_kw = self.peek().value.lower()
                    if sub_kw == "rename":
                        self.advance()
                        rename_pairs: list = []
                        while self.peek().type == TokType.IDENT:
                            old_v = self.advance().value.lower()
                            if self.peek().type == TokType.OP and self.peek().value == "=":
                                self.advance()
                            if self.peek().type == TokType.IDENT:
                                new_v = self.advance().value.lower()
                                rename_pairs.append((old_v, new_v))
                        mod_clauses.append(("rename", rename_pairs))
                        self.skip_to_semi()
                    elif sub_kw == "label":
                        self.advance()
                        label_pairs: list = []
                        while self.peek().type == TokType.IDENT:
                            var_n = self.advance().value.lower()
                            if self.peek().type == TokType.OP and self.peek().value == "=":
                                self.advance()
                            if self.peek().type == TokType.STRING:
                                lbl_v = self.advance().value
                                label_pairs.append((var_n, lbl_v))
                        mod_clauses.append(("label", label_pairs))
                        self.skip_to_semi()
                    else:
                        self.skip_to_semi()
                if mod_ds:
                    clauses.append(("modify", (mod_ds, mod_clauses)))
            elif name == "datasets" and ckw == "delete":
                self.advance()
                names = []
                while self.peek().type == TokType.IDENT:
                    raw = self._read_dotted_name()
                    names.append((normalize_dsname(raw), raw))
                clauses.append(("delete", names))
                self.skip_to_semi()
            elif name == "datasets" and ckw in ("change", "rename"):
                self.advance()
                pairs = []
                while self.peek().type == TokType.IDENT:
                    old_raw = self._read_dotted_name()
                    if self.peek().type == TokType.OP and self.peek().value == "=":
                        self.advance()
                    if self.peek().type == TokType.IDENT:
                        new_raw = self._read_dotted_name()
                    else:
                        new_raw = old_raw
                    pairs.append((normalize_dsname(old_raw), normalize_dsname(new_raw),
                                  old_raw, new_raw))
                clauses.append(("change", pairs))
                self.skip_to_semi()
            elif ckw == "paired":
                self.advance()
                pairs = []
                while self.peek().type == TokType.IDENT:
                    v1 = self.advance().value.lower()
                    if self.peek().type == TokType.OP and self.peek().value == "*":
                        self.advance()
                    v2 = self.advance().value.lower() if self.peek().type == TokType.IDENT else ""
                    pairs.append((v1, v2))
                clauses.append(("paired", pairs))
                self.skip_to_semi()
            elif ckw == "censor" and name == "reliability":
                # CENSOR(censorvalue)=censorvar; -- names the single value of
                # censorvar meaning "censored" (same one-value simplification
                # LIFETEST's TIME timevar*censorvar(censorvalue) and PHREG's
                # MODEL timevar*censorvar(censorvalue) = ...; already use,
                # just spelled as its own statement here since RELIABILITY's
                # VAR statement carries only the time variable).
                self.advance()
                censorvalue = 0.0
                censorvar = ""
                if self.peek().type == TokType.LPAREN:
                    self.advance()
                    if self.peek().type == TokType.NUMBER:
                        censorvalue = float(self.advance().value)
                    if self.peek().type == TokType.RPAREN:
                        self.advance()
                if self.peek().type == TokType.OP and self.peek().value == "=":
                    self.advance()
                if self.peek().type == TokType.IDENT:
                    censorvar = self.advance().value.lower()
                clauses.append(("censor", (censorvar, censorvalue)))
                self.skip_to_semi()
            elif ckw in ("censor", "censored") and name == "tobit":
                # TOBIT accepts both a small statement-level CENSOR/CENSORED
                # form and a few standard-looking MODEL/ENDOGENOUS forms.  The
                # payload is intentionally kept as raw text, like MODEL and
                # the other statistical PROCs; CodeGen validates and parses
                # it at compile time so malformed options fail before any
                # generated Python is executed.
                self.advance()
                start = self.peek().pos
                while (self.peek().type not in (TokType.SEMI, TokType.EOF)
                       and not self.is_kw_any({"run", "quit", "data", "proc"})):
                    self.advance()
                end_tok_pos = self.peek().pos
                raw = self.source[start:end_tok_pos].strip()
                clauses.append((ckw, raw))
                if self.peek().type == TokType.SEMI:
                    self.advance()
            elif ckw in ("endogenous", "outcome") and name == "tobit":
                # ENDOGENOUS response ~ censored(lb=... ub=...); and the old
                # OUTCOME response; spelling are retained as raw clause text
                # and interpreted by _gen_proc_tobit.  Keeping these explicit
                # prevents a future parser change from silently treating the
                # response/censoring syntax as an unrelated generic clause.
                self.advance()
                start = self.peek().pos
                while (self.peek().type not in (TokType.SEMI, TokType.EOF)
                       and not self.is_kw_any({"run", "quit", "data", "proc"})):
                    self.advance()
                end_tok_pos = self.peek().pos
                raw = self.source[start:end_tok_pos].strip()
                if raw.endswith(";"):
                    raw = raw[:-1]
                clauses.append((ckw, raw.strip()))
                if self.peek().type == TokType.SEMI:
                    self.advance()
            elif ckw == "time" and name == "lifetest":
                # TIME timevar*censorvar(censorvalue);
                self.advance()
                timevar = ""
                censorvar = ""
                censorvalue = 0.0
                if self.peek().type == TokType.IDENT:
                    timevar = self.advance().value.lower()
                if self.peek().type == TokType.OP and self.peek().value == "*":
                    self.advance()
                if self.peek().type == TokType.IDENT:
                    censorvar = self.advance().value.lower()
                if self.peek().type == TokType.LPAREN:
                    self.advance()
                    if self.peek().type == TokType.NUMBER:
                        censorvalue = float(self.advance().value)
                    if self.peek().type == TokType.RPAREN:
                        self.advance()
                clauses.append(("time", (timevar, censorvar, censorvalue)))
                self.skip_to_semi()
            elif ckw == "class" and name == "hpmixed":
                # HPMIXED's focused CLASS statement declares exactly one
                # subject identity.  Keep the complete statement text so
                # CodeGen can reject CLASS options/effect syntax instead of
                # allowing the generic bare-name parser to discard them.
                self.advance()
                start = self.peek().pos
                while (
                    not self.at_eof()
                    and self.peek().type != TokType.SEMI
                    and not self.is_kw_any({"run", "quit", "data", "proc"})
                ):
                    self.advance()
                end = self.peek().pos
                raw = self.source[start:end].strip().rstrip(";").strip()
                raw = re.sub(r"/\*.*?\*/", " ", raw, flags=re.S).strip()
                if self.peek().type == TokType.SEMI:
                    self.advance()
                clauses.append(("class", raw))
            elif ckw == "random" and name == "hpmixed":
                # Keep RANDOM INTERCEPT / SUBJECT=... as raw text.  In
                # particular, do not discard random slopes or malformed
                # subjects: the focused HPMIXED codegen path reports those
                # forms explicitly.
                self.advance()
                start = self.peek().pos
                while (
                    not self.at_eof()
                    and self.peek().type != TokType.SEMI
                    and not self.is_kw_any({"run", "quit", "data", "proc"})
                ):
                    self.advance()
                end = self.peek().pos
                raw = self.source[start:end].strip().rstrip(";").strip()
                raw = re.sub(r"/\*.*?\*/", " ", raw, flags=re.S).strip()
                if self.peek().type == TokType.SEMI:
                    self.advance()
                clauses.append(("random", raw))
            elif ckw == "random" and name == "mixed":
                # RANDOM INTERCEPT / SUBJECT=subjectvar;
                # This is the only RANDOM shape PROC MIXED supports here
                # (single random intercept, no random slopes, no multiple
                # RANDOM statements).  Keep the complete raw statement when
                # it has any other shape instead of dropping it: otherwise a
                # second, unsupported RANDOM statement could be silently
                # ignored while a later supported one was used instead.
                self.advance()
                start = self.peek().pos
                self.skip_to_semi()
                end_tok_pos = self.peek().pos
                raw = self.source[start:end_tok_pos].strip()
                # The lexer ignores block comments, so remove them from the
                # raw slice before applying the strict shape check as well.
                raw = re.sub(r"/\*.*?\*/", " ", raw, flags=re.S).strip()
                raw = raw.rstrip(";").strip()
                match = re.fullmatch(
                    r"(?is)intercept\s*/\s*subject\s*=\s*([A-Za-z_]\w*)",
                    raw,
                )
                if match:
                    clauses.append(("random", match.group(1).lower()))
                else:
                    clauses.append(("random_unsupported", raw))
            elif ckw == "parms" and name == "nlin":
                # PARMS name1=start1 name2=start2 ...;
                # Declares the parameters PROC NLIN estimates, each with a
                # starting value for the iterative least-squares search.
                self.advance()
                pairs = []
                while self.peek().type == TokType.IDENT:
                    pname = self.advance().value.lower()
                    if self.peek().type == TokType.OP and self.peek().value == "=":
                        self.advance()
                    neg = False
                    if self.peek().type == TokType.OP and self.peek().value == "-":
                        neg = True
                        self.advance()
                    start = 0.0
                    if self.peek().type == TokType.NUMBER:
                        start = float(self.advance().value)
                    pairs.append((pname, -start if neg else start))
                    if self.peek().type == TokType.COMMA:
                        self.advance()
                clauses.append(("parms", pairs))
                self.skip_to_semi()
            elif ckw == "factors" and name == "plan":
                # FACTORS name1=n1 [ORDERED] name2=n2 [ORDERED] ...;
                # Scoped to exactly two factors (an experimental-unit factor
                # followed by a treatment factor) -- codegen enforces that
                # count, not the parser, so a wrong count still gets a clear
                # CodegenError instead of a parse error. ORDERED is real SAS
                # PLAN syntax; it's accepted here for compatibility but has
                # no effect (see _gen_proc_plan/proc_plan_design: this
                # compiler always randomizes both factors, matching the
                # completely-randomized-design scope cut).
                self.advance()
                entries = []
                while self.peek().type == TokType.IDENT and self.peek(1).type == TokType.OP and self.peek(1).value == "=":
                    fname = self.advance().value.lower()
                    self.advance()  # '='
                    neg = False
                    if self.peek().type == TokType.OP and self.peek().value == "-":
                        neg = True
                        self.advance()
                    n = 0
                    if self.peek().type == TokType.NUMBER:
                        n = int(float(self.advance().value))
                    entries.append((fname, -n if neg else n))
                    if self.is_kw("ordered"):
                        self.advance()
                clauses.append(("factors", entries))
                self.skip_to_semi()
            elif ckw == "var" and name == "npvar":
                # NPVAR's VAR statement is intentionally numeric-only.  The
                # generic clause parser below tolerates trailing punctuation
                # (which is useful for other PROC grammars); parsing this one
                # strictly prevents `VAR x $;` or a stray slash/operator from
                # being silently discarded before codegen sees it.
                self.advance()
                names = []
                while self.peek().type not in (TokType.SEMI, TokType.EOF):
                    if self.peek().type != TokType.IDENT:
                        raise self._err(
                            "PROC NPVAR VAR accepts numeric variable names only"
                        )
                    names.append((self.advance().value.lower(), False))
                clauses.append(("var", names))
                self.skip_to_semi()
            elif name == "ftest" and ckw in ("var", "class"):
                # FTEST's VAR/CLASS statements are intentionally strict: a
                # stray ``$``/operator must not disappear through the generic
                # clause parser and turn malformed source into a different
                # analysis.  Keep valid names in the normal payload and carry
                # any rejected tokens as an explicit unsupported clause.
                self.advance()
                names = []
                invalid = []
                while self.peek().type not in (TokType.SEMI, TokType.EOF) and not self.is_kw_any(
                    {"run", "quit", "data", "proc"}
                ):
                    if self.peek().type == TokType.IDENT and not self.is_kw("descending"):
                        names.append((self.advance().value.lower(), False))
                    else:
                        if self.is_kw("descending"):
                            invalid.append("descending")
                            self.advance()
                        else:
                            invalid.append(str(self.advance().value))
                clauses.append((ckw, names))
                if invalid:
                    clauses.append(("unsupported", invalid))
                self.skip_to_semi()
            elif ckw == "class" and name == "catmod":
                # CATMOD's focused CLASS grammar is parsed as raw text so
                # reference-coding options remain visible to code generation.
                # The generic CLASS parser intentionally keeps only bare names;
                # silently dropping ``/ REF=...`` here would make an
                # unsupported or invalid reference look like a valid
                # drop-first model.
                self.advance()
                start = self.peek().pos
                self.skip_to_semi()
                raw = self.source[start:self.peek().pos].strip().rstrip(";").strip()
                # The raw slice is used only to retain REF= spelling; discard
                # block comments so an otherwise valid CLASS statement does
                # not acquire comment text as if it were a variable/option.
                raw = re.sub(r"/\*.*?\*/", " ", raw, flags=re.S).strip()
                clauses.append(("class", raw))
            elif ckw == "class" and name == "probit":
                # PROC PROBIT's focused subset accepts only a bare list of
                # class variables.  Keep the raw payload so codegen can reject
                # CLASS options, effect parentheses, and interaction/reference
                # syntax instead of the generic parser silently discarding
                # everything after the first non-name token.
                self.advance()
                start = self.peek().pos
                self.skip_to_semi()
                raw = self.source[start:self.peek().pos].strip().rstrip(";").strip()
                raw = re.sub(r"/\*.*?\*/", " ", raw, flags=re.S).strip()
                clauses.append(("class", raw))
            elif ckw == "class" and name == "gam":
                # Keep CLASS options in the AST payload.  The generic
                # VAR/CLASS parser intentionally accepts only bare names for
                # most PROCs; silently discarding GAM's CLASS(...) options
                # would make an unsupported model look supported.
                clauses.append(("class", self._parse_proc_gam_class()))
            elif ckw == "class" and name == "glimmix":
                # GLIMMIX's focused subset uses CLASS only for the one random
                # intercept SUBJECT= identity.  Retain a strict bare-name list
                # so CLASS options/effect expressions cannot disappear into
                # the historical generic clause parser.
                self.advance()
                names = []
                while (self.peek().type not in (TokType.SEMI, TokType.EOF)
                       and not self.is_kw_any({"run", "quit", "data", "proc"})):
                    if self.peek().type != TokType.IDENT:
                        raise self._err(
                            "PROC GLIMMIX CLASS accepts only the bare subject "
                            "variable; categorical effects and CLASS options are "
                            "not supported"
                        )
                    names.append((self.advance().value.lower(), False))
                clauses.append(("class", names))
                if self.peek().type == TokType.SEMI:
                    self.advance()
                elif not self.is_kw_any({"run", "quit", "data", "proc"}):
                    self.skip_to_semi()
            elif ckw == "class" and name == "gee":
                # PROC GEE's focused subset uses CLASS only to declare the
                # single SUBJECT= identity variable.  Parse this statement
                # strictly so CLASS options/effect expressions cannot be
                # discarded by the generic bare-name parser and then mistaken
                # for a supported subject declaration at codegen time.
                self.advance()
                names = []
                while (self.peek().type not in (TokType.SEMI, TokType.EOF)
                       and not self.is_kw_any({"run", "quit", "data", "proc"})):
                    if self.peek().type != TokType.IDENT:
                        raise self._err(
                            "PROC GEE CLASS accepts only the bare subject variable; "
                            "categorical model effects and CLASS options are not supported"
                        )
                    names.append((self.advance().value.lower(), False))
                clauses.append(("class", names))
                if self.peek().type == TokType.SEMI:
                    self.advance()
                elif not self.is_kw_any({"run", "quit", "data", "proc"}):
                    self.skip_to_semi()
            elif ckw == "var" and name == "tobit":
                # Legacy PROC TOBIT used VAR for the predictor list.  Accept
                # both whitespace- and comma-separated names so no predictor
                # is silently discarded before codegen sees the clause.
                self.advance()
                names = []
                while (self.peek().type not in (TokType.SEMI, TokType.EOF)
                       and not self.is_kw_any({"run", "quit", "data", "proc"})):
                    if self.peek().type == TokType.COMMA:
                        self.advance()
                        continue
                    if self.is_kw("descending"):
                        raise self._err(
                            "PROC TOBIT VAR does not support the DESCENDING option"
                        )
                    if self.peek().type != TokType.IDENT:
                        raise self._err(
                            "PROC TOBIT VAR accepts numeric variable names only"
                        )
                    names.append((self.advance().value.lower(), False))
                clauses.append(("var", names))
                if self.peek().type == TokType.SEMI:
                    self.advance()
            elif name == "score" and ckw in ("var", "id"):
                # PROC SCORE's focused grammar accepts a bare, comma- or
                # whitespace-separated list of variable names.  Keep malformed
                # tokens ($, DESCENDING, operators, ...) visible to CodeGen
                # instead of letting the permissive generic clause parser
                # discard them and change the requested score variables.
                self.advance()
                names = []
                invalid = []
                while (self.peek().type not in (TokType.SEMI, TokType.EOF)
                       and not self.is_kw_any({"run", "quit", "data", "proc"})):
                    if self.peek().type == TokType.COMMA:
                        self.advance()
                        continue
                    if self.peek().type == TokType.IDENT:
                        if self.is_kw("descending"):
                            invalid.append("DESCENDING")
                            self.advance()
                            continue
                        names.append((self.advance().value.lower(), False))
                        continue
                    invalid.append(str(self.advance().value))
                clauses.append((ckw, names))
                if invalid:
                    clauses.append(("unsupported", invalid))
                self.skip_to_semi()
            elif name == "candisc" and ckw in ("class", "var", "priors"):
                # CANDISC has a deliberately small statement grammar.  Keep
                # the complete payload (rather than using the historical bare
                # name-list parser) so CLASS/VAR options, malformed tokens,
                # and PRIORS assignments are visible to code generation and
                # can be rejected explicitly instead of silently disappearing.
                clauses.append((ckw, self._parse_candisc_raw_clause(ckw)))
            elif ckw == "id" and name in {"panel", "tscsreg"}:
                # PANEL/TSCSREG need exactly one cross-section ID and one
                # time-series ID.  Preserve the complete statement text so
                # options, duplicate names, and malformed punctuation are
                # diagnosed by the focused codegen path rather than discarded
                # by the generic name-list parser.
                self.advance()
                start = self.peek().pos
                self.skip_to_semi()
                end = self.peek().pos
                raw = self.source[start:end].strip().rstrip(";").strip()
                raw = re.sub(r"/\*.*?\*/", " ", raw, flags=re.S).strip()
                clauses.append(("id", raw))
            elif name in ("timeid", "ginside") and ckw == "id":
                # TIMEID's ID statement has a PROC-specific option attached to
                # the variable (``ID datevar INTERVAL=DAY``).  GINSIDE uses
                # the same raw path so malformed/effect-like ID tails cannot
                # disappear through the historical generic bare-name parser.
                # Preserve the complete payload so CodeGen can validate the
                # focused grammar and distinguish an omitted TIMEID interval
                # from an explicitly invalid one.
                self.advance()
                start = self.peek().pos
                while (
                    not self.at_eof()
                    and self.peek().type != TokType.SEMI
                    and not self.is_kw_any({"run", "quit", "data", "proc"})
                ):
                    self.advance()
                raw = self.source[start:self.peek().pos].strip()
                if self.peek().type == TokType.SEMI:
                    self.advance()
                elif not self.is_kw_any({"run", "quit", "data", "proc"}):
                    self.skip_to_semi()
                # Block comments are not part of the focused grammar.
                raw = re.sub(r"/\*.*?\*/", " ", raw, flags=re.S).strip()
                clauses.append(("id", raw))
            elif ckw in ("var", "by", "class", "id", "freq", "with", "strata", "weight",
                         "modeleffects", "stderr"):
                self.advance()
                names = []
                while self.peek().type == TokType.IDENT:
                    desc = False
                    if self.is_kw("descending"):
                        self.advance()
                        desc = True
                    first_name = self.advance().value.lower()
                    # Detect numbered range: name1 - name2 (e.g. s1-s5)
                    if (self.peek().type == TokType.OP and self.peek().value == "-"
                            and self.peek(1).type == TokType.IDENT):
                        self.advance()  # consume '-'
                        last_name = self.advance().value.lower()
                        for vn in _expand_var_range(first_name, last_name):
                            names.append((vn, desc))
                    else:
                        names.append((first_name, desc))
                clauses.append((ckw, names))
                self.skip_to_semi()
            elif ckw == "output":
                self.advance()
                # SAS permits bare OUTPUT statistics (for example
                # ``OUTPUT OUT=ds PREDICTED;``) as well as the usual
                # ``STAT=name`` spelling.  The generic parser historically
                # retained bare tokens as unsupported; TOBIT's practical
                # output surface uses several such aliases, so allow a small
                # explicit allow-list for this PROC while preserving the
                # historical behavior for every other PROC.
                bare = ({"p", "pred", "predicted", "xb", "xbeta", "eta",
                         "mean", "expected", "residual", "r", "prob",
                         "probability", "censored", "censor", "lower", "upper",
                         "scale", "sigma"}
                        if name == "tobit" else set())
                if name == "gee":
                    # OUTPUT is a documented compiler extension for GEE.
                    bare = {"p", "pred", "predicted", "residual", "r"}
                elif name == "lifereg":
                    bare = {"p", "predicted", "cdf", "xbeta", "eta",
                            "censored", "std", "std_err"}
                elif name == "catmod":
                    bare = {"p", "pred", "predicted", "prob", "probability"}
                elif name == "hpmixed":
                    bare = {
                        "p", "pred", "predicted", "prediction",
                        "r", "resid", "residual", "blup",
                    }
                elif name in {"glimmix", "panel", "tscsreg"}:
                    bare = {"p", "pred", "predicted", "prediction"}
                elif name == "varmax":
                    bare = {"p", "pred", "predicted", "r", "resid", "residual"}
                elif name == "syslin":
                    bare = {"p", "pred", "predicted", "r", "resid", "residual"}
                clauses.append(("output", self._parse_output_clause(bare_stats=bare)))
            elif ckw == "tables":
                self.advance()
                start = self.peek().pos
                self.skip_to_semi()
                end_tok_pos = self.peek().pos
                raw = self.source[start:end_tok_pos]
                clauses.append(("tables", raw.strip().rstrip(";")))
            elif ckw == "where":
                self.advance()
                cond = self.parse_expr()
                clauses.append(("where", cond))
                # Be tolerant of a missing ';' before RUN/QUIT/DATA/PROC:
                # don't swallow the terminator into this clause.
                if self.peek().type == TokType.SEMI:
                    self.advance()
                elif self.is_kw_any({"run", "quit", "data", "proc"}):
                    pass
                else:
                    self.skip_to_semi()
            elif ckw == "format":
                self.advance()
                entries = self._parse_format_entries()
                clauses.append(("format", entries))
                if self.peek().type == TokType.SEMI:
                    self.advance()
                elif self.is_kw_any({"run", "quit", "data", "proc"}):
                    pass
                else:
                    self.skip_to_semi()
            elif ckw == "ranks":
                self.advance()
                names = []
                while self.peek().type == TokType.IDENT:
                    names.append(self.advance().value.lower())
                clauses.append(("ranks", names))
                self.skip_to_semi()
            elif ckw == "transform":
                self.advance()
                var_names = []
                while self.peek().type == TokType.IDENT:
                    var_names.append(self.advance().value.lower())
                if self.peek().type == TokType.OP and self.peek().value == "=":
                    self.advance()
                func_name = self.advance().value.lower() if self.peek().type == TokType.IDENT else ""
                clauses.append(("transform", (var_names, func_name)))
                self.skip_to_semi()
            elif ckw == "model":
                self.advance()
                start = self.peek().pos
                self.skip_to_semi()
                end_tok_pos = self.peek().pos
                raw = self.source[start:end_tok_pos].strip()
                if raw.endswith(";"):
                    raw = raw[:-1]
                if name == "gam":
                    clauses.append(("model", self._parse_proc_gam_model(raw.strip(), start)))
                else:
                    clauses.append(("model", raw.strip()))
            elif name == "factex" and ckw in ("factors", "size"):
                # FACTORS f1 f2 ... / NLEV=2; and SIZE DESIGN=n; -- captured
                # as raw text (like MODEL above) and parsed at codegen time
                # in _gen_proc_factex.
                self.advance()
                start = self.peek().pos
                self.skip_to_semi()
                end_tok_pos = self.peek().pos
                raw = self.source[start:end_tok_pos].strip()
                if raw.endswith(";"):
                    raw = raw[:-1]
                clauses.append((ckw, raw.strip()))
            elif name == "report" and ckw == "compute":
                self.advance()
                start = self.peek().pos
                self.skip_to_semi()
                end_tok_pos = self.peek().pos
                target = self.source[start:end_tok_pos].strip()
                if target.endswith(";"):
                    target = target[:-1]
                body = self._parse_stmt_list(stop_kws={"endcomp"})
                if self.is_kw("endcomp"):
                    self.advance()
                    self.skip_to_semi()
                clauses.append(("compute", (target.strip(), body)))
            elif name == "report" and ckw in ("column", "columns"):
                self.advance()
                names = []
                while self.peek().type == TokType.IDENT:
                    names.append(self.advance().value.lower())
                clauses.append(("column", names))
                self.skip_to_semi()
            elif name == "report" and ckw == "define":
                self.advance()
                var = self.advance().value.lower() if self.peek().type == TokType.IDENT else ""
                mods = []
                if self.peek().type == TokType.OP and self.peek().value == "/":
                    self.advance()
                    while self.peek().type == TokType.IDENT:
                        mods.append(self.advance().value.lower())
                clauses.append(("define", (var, mods)))
                self.skip_to_semi()
            elif name == "tabulate" and ckw in ("table", "tables"):
                self.advance()
                start = self.peek().pos
                self.skip_to_semi()
                end_tok_pos = self.peek().pos
                raw = self.source[start:end_tok_pos].strip()
                if raw.endswith(";"):
                    raw = raw[:-1]
                clauses.append(("table", raw.strip()))
            else:
                start = self.peek().pos
                self.skip_to_semi()
                end_tok_pos = self.peek().pos
                raw = self.source[start:end_tok_pos]
                clauses.append((ckw, raw.strip()))
        if self.is_kw("run") or self.is_kw("quit"):
            self.advance()
            self.skip_to_semi()
        return A.ProcStep(name=name, options=options, clauses=clauses)

    def _parse_candisc_raw_clause(self, keyword: str) -> str:
        """Capture one focused CANDISC statement without losing its options.

        The generic PROC-clause parser intentionally accepts only a permissive
        subset of variable names for older procedures.  CANDISC uses strict
        validation in code generation, so retain the source text between the
        statement keyword and its semicolon.  Stop before ``RUN``/``QUIT`` or
        the next top-level step when a semicolon is omitted, just as the
        other tolerant PROC parsers do.
        """
        self.advance()  # statement keyword
        start = self.peek().pos
        while (
            self.peek().type not in (TokType.SEMI, TokType.EOF)
            and not self.is_kw_any({"run", "quit", "data", "proc"})
        ):
            self.advance()
        end = self.peek().pos
        raw = self.source[start:end].strip()
        if self.peek().type == TokType.SEMI:
            self.advance()
        elif not self.is_kw_any({"run", "quit", "data", "proc"}):
            self.skip_to_semi()
        # Comments are not part of the focused grammar.  Removing block
        # comments here mirrors the CATMOD raw-clause path and prevents a
        # comment between names from becoming part of a value/option.
        raw = re.sub(r"/\*.*?\*/", " ", raw, flags=re.S).strip()
        return raw

    def _parse_output_clause(self, bare_stats=()) -> dict:
        # info["stats"]: list of (statkw, var_or_None, newname_or_None)
        # var_or_None is set only for the stat(var)=name form; the more common
        # stat=name1 name2 ... form maps positionally onto the VAR list at
        # codegen time (var left None, names collected in "names").
        info = {"out": None, "stats": []}
        while (
            self.peek().type not in (TokType.SEMI, TokType.EOF)
            and not self.is_kw_any({"run", "quit", "data", "proc"})
        ):
            # Match stat(var)=name form: IDENT LPAREN IDENT RPAREN OP=
            _is_stat_paren_form = (
                self.peek().type == TokType.IDENT
                and self.peek(1).type == TokType.LPAREN
                and self.peek(2).type == TokType.IDENT
                and self.peek(3).type == TokType.RPAREN
                and self.peek(4).type == TokType.OP and self.peek(4).value == "="
            )
            if _is_stat_paren_form:
                key = self.advance().value.lower()       # stat keyword (e.g. "mean")
                self.advance()                            # consume LPAREN
                var = self.advance().value.lower()        # variable name
                self.advance()                            # consume RPAREN
                self.advance()                            # consume "="
                newname = self.advance().value if self.peek().type == TokType.IDENT else key
                info["stats"].append((key, var, newname))
            elif self.peek().type == TokType.IDENT and self.peek(1).type == TokType.OP and self.peek(1).value == "=":
                key = self.advance().value.lower()
                self.advance()
                if key == "out":
                    raw = self._read_dotted_name()
                    if self.peek().type == TokType.LPAREN:
                        raw = raw + self._consume_var_parenthesized()
                    info["out"] = normalize_dsname(raw)
                    info["out_raw"] = raw
                    continue
                var = None
                if self.peek().type == TokType.LPAREN:
                    self.advance()
                    var = self.advance().value.lower() if self.peek().type == TokType.IDENT else None
                    if self.peek().type == TokType.RPAREN:
                        self.advance()
                names = []
                while self.peek().type == TokType.IDENT and not (
                    self.peek(1).type == TokType.OP and self.peek(1).value == "="
                ):
                    names.append(self.advance().value)  # preserve case of user-specified column alias
                if var is not None:
                    newname = names[0] if names else key
                    info["stats"].append((key, var, newname))
                else:
                    info["stats"].append((key, None, names))
            else:
                token = self.advance()
                bare_key = token.value.lower()
                if bare_key in bare_stats:
                    # A bare statistic uses its own keyword as the default
                    # output column name, matching SAS's OUTPUT statement.
                    info["stats"].append((bare_key, None, [bare_key]))
                else:
                    info.setdefault("unsupported_tokens", []).append(token.value)
        if self.peek().type == TokType.SEMI:
            self.advance()
        elif not self.is_kw_any({"run", "quit", "data", "proc"}):
            self.skip_to_semi()
        return info

    def _parse_format_bound(self):
        # Consume optional exclusive markers '<' / '>' that SAS allows
        # adjacent to a bound (e.g. `low -< 50000`, `50000 <- 100000`).
        # Returns (value, exclusive_flag).
        excl = False
        if self.peek().type == TokType.OP and self.peek().value in ("<", ">"):
            excl = True
            self.advance()
        neg = False
        if self.peek().type == TokType.OP and self.peek().value == "-":
            neg = True
            self.advance()
            if self.peek().type == TokType.OP and self.peek().value in ("<", ">"):
                excl = True
                self.advance()
        if self.is_kw("low"):
            self.advance()
            return (float("-inf"), excl)
        if self.is_kw("high"):
            self.advance()
            return (float("inf"), excl)
        if self.peek().type == TokType.NUMBER:
            v = float(self.advance().value)
            return (-v if neg else v, excl)
        # Unknown token where a bound was expected: consume one token so
        # the caller's `while peek not in (SEMI, EOF)` loop always makes
        # progress (prevents an infinite loop on inputs like `-<`).
        if self.peek().type not in (TokType.SEMI, TokType.EOF):
            self.advance()
        return (0.0, excl)

    # ------------- focused PROC VAR metadata grammar -------------
    #
    # PROC VAR is intentionally handled separately from the historical generic
    # PROC-clause parser.  The generic parser is permissive by design for
    # many statistical procedures, but silently dropping a misspelled metadata
    # statement would make a metadata report look authoritative when it is
    # not.  Keep the supported statement payloads structured and retain an
    # ``unsupported`` clause for everything else so CodeGen can issue a
    # procedure-specific diagnostic before emitting Python.
    def _parse_var_length_entries(self) -> list:
        """Parse the small LENGTH statement surface used by PROC VAR.

        The parser keeps entries even when a name is repeated.  Duplicate
        names are a semantic error and are diagnosed by CodeGen, where the
        same validation is also applied to hand-built ASTs.
        """
        entries: list = []
        pending: list[str] = []
        is_char = False
        length: int | None = None

        def flush():
            nonlocal pending, is_char, length
            for name in pending:
                entries.append((name, bool(is_char), 8 if length is None else length))
            pending = []
            is_char = False
            length = None

        while not self._var_statement_end():
            if self.peek().type == TokType.COMMA:
                self.advance()
                continue
            if self.peek().type == TokType.IDENT:
                # ``a 8 b 10`` starts a new declaration after a complete
                # numeric length.  Grouped names (``a b 8``) remain pending.
                if pending and length is not None:
                    flush()
                pending.append(self.advance().value.lower())
                continue
            if self.peek().type == TokType.OP and self.peek().value == "$":
                self.advance()
                is_char = True
                continue
            if self.peek().type == TokType.NUMBER:
                if not pending:
                    raise self._err(
                        "PROC VAR LENGTH length must follow at least one variable name"
                    )
                raw = self.advance().value
                try:
                    value = float(raw)
                except (TypeError, ValueError, OverflowError):
                    value = float("nan")
                if not value.is_integer() or value < 1:
                    raise self._err(
                        f"PROC VAR LENGTH length must be a positive integer; got {raw!r}"
                    )
                length = int(value)
                continue
            raise self._err(
                "PROC VAR LENGTH accepts variable names, an optional '$', and a "
                f"positive integer length; found {self.peek().value!r}"
            )

        if pending:
            flush()
        elif not entries:
            raise self._err("PROC VAR LENGTH statement names no variables")
        self._consume_var_statement_semicolon()
        return entries

    def _parse_var_label_entries(self) -> list:
        """Parse strict ``LABEL variable="text"`` entries."""
        entries: list = []
        saw_entry = False
        while not self._var_statement_end():
            if self.peek().type == TokType.COMMA:
                self.advance()
                continue
            if self.peek().type != TokType.IDENT:
                raise self._err(
                    "PROC VAR LABEL expects a variable name followed by '=' and a "
                    f"quoted label; found {self.peek().value!r}"
                )
            name = self.advance().value.lower()
            if not (self.peek().type == TokType.OP and self.peek().value == "="):
                raise self._err(
                    f"PROC VAR LABEL variable {name!r} must be followed by '=' and a quoted label"
                )
            self.advance()
            if self.peek().type != TokType.STRING:
                raise self._err(
                    f"PROC VAR LABEL variable {name!r} requires a quoted label; "
                    f"found {self.peek().value!r}"
                )
            entries.append((name, self.advance().value))
            saw_entry = True
        if not saw_entry:
            raise self._err("PROC VAR LABEL statement names no variables")
        self._consume_var_statement_semicolon()
        return entries

    def _parse_var_format_entries(self, statement: str) -> list:
        """Parse a strict FORMAT/INFORMAT assignment list.

        A format token is an identifier (optionally preceded by ``$``)
        followed by a dot suffix.  Names before that token are the variables
        receiving the format, which permits both ``FORMAT a b best.;`` and
        ``FORMAT a b $gender.;`` without relying on the permissive DATA-step
        FORMAT parser.
        """
        pending: list[str] = []
        entries: list = []

        def assign(fmt: str):
            if not pending:
                raise self._err(
                    f"PROC VAR {statement.upper()} format {fmt!r} has no variable name"
                )
            for name in pending:
                entries.append((name, fmt))
            pending.clear()

        while not self._var_statement_end():
            if self.peek().type == TokType.COMMA:
                self.advance()
                continue
            if self.peek().type == TokType.OP and self.peek().value == "$":
                self.advance()
                if self.peek().type == TokType.IDENT:
                    fmt_name = self.advance().value.lower()
                elif self.peek().type == TokType.NUMBER:
                    # Character width formats such as `$8.` are represented
                    # by the existing FORMAT runtime and are safe metadata.
                    fmt_name = self.advance().value
                else:
                    raise self._err(
                        f"PROC VAR {statement.upper()} '$' must be followed by a format name or width"
                    )
                if not self._peek_format_suffix():
                    raise self._err(
                        f"PROC VAR {statement.upper()} format '${fmt_name}' requires a "
                        "dot suffix (for example $8. or $gender.)"
                    )
                assign("$" + fmt_name + self._consume_format_suffix(""))
                continue
            if self.peek().type == TokType.NUMBER:
                # A width-only numeric format (``8.``/``8.2``) is a valid
                # format spelling understood by the existing runtime.  It is
                # unambiguous here because variable names cannot begin with a
                # number.
                raw = self.advance().value
                if "." in raw:
                    assign(raw)
                elif self._peek_format_suffix():
                    assign(raw + self._consume_format_suffix(""))
                else:
                    raise self._err(
                        f"PROC VAR {statement.upper()} numeric format {raw!r} requires a dot suffix"
                    )
                continue
            if self.peek().type != TokType.IDENT:
                raise self._err(
                    f"PROC VAR {statement.upper()} expects variable names followed by "
                    f"a format name; found {self.peek().value!r}"
                )
            name = self.advance().value.lower()
            if self._peek_format_suffix():
                assign(name + self._consume_format_suffix(""))
            else:
                pending.append(name)

        if pending:
            raise self._err(
                f"PROC VAR {statement.upper()} statement has variables without a format: "
                + ", ".join(pending)
            )
        if not entries:
            raise self._err(f"PROC VAR {statement.upper()} statement names no variables")
        self._consume_var_statement_semicolon()
        return entries

    def _parse_var_output_clause(self) -> dict:
        """Parse ``OUTPUT OUT=metadata`` for PROC VAR.

        No result-statistic keywords belong in this focused metadata output.
        Keep them in ``unsupported`` rather than silently dropping them.
        """
        out_raw: str | None = None
        unsupported: list[str] = []
        duplicate_out = False
        while not self._var_statement_end():
            if self.peek().type == TokType.COMMA:
                self.advance()
                continue
            if (
                self.peek().type == TokType.IDENT
                and self.peek(1).type == TokType.OP
                and self.peek(1).value == "="
            ):
                key = self.advance().value.lower()
                self.advance()
                if key == "out":
                    if out_raw is not None:
                        duplicate_out = True
                    if self.peek().type != TokType.IDENT:
                        raise self._err(
                            "PROC VAR OUTPUT OUT= requires a dataset name"
                        )
                    out_raw = self._read_dotted_name()
                    if self.peek().type == TokType.LPAREN:
                        # Preserve the parenthesized dataset options (DROP=, KEEP=, etc.)
                        # so _store_out can apply them; append them to out_raw.
                        out_raw = out_raw + self._consume_var_parenthesized()
                    continue
                # Consume a value token for a useful diagnostic, while never
                # treating an unknown OUTPUT keyword as an assignment.
                if not self._var_statement_end():
                    value = str(self.advance().value)
                    unsupported.append(f"{key}={value}")
                else:
                    unsupported.append(f"{key}=")
                continue
            if self.peek().type == TokType.IDENT:
                unsupported.append(str(self.advance().value))
                continue
            unsupported.append(str(self.advance().value))
        self._consume_var_statement_semicolon()
        return {
            "out": normalize_dsname(out_raw) if out_raw else None,
            "out_raw": out_raw,
            "unsupported": unsupported,
            "duplicate_out": duplicate_out,
        }

    def _var_statement_end(self) -> bool:
        """Whether the cursor is at a PROC VAR statement terminator."""
        return (
            self.peek().type in (TokType.SEMI, TokType.EOF)
            or self.is_kw_any({"run", "quit", "data", "proc"})
        )

    def _consume_var_statement_semicolon(self):
        if self.peek().type == TokType.SEMI:
            self.advance()

    def _consume_var_parenthesized(self) -> str:
        """Consume one parenthesized token span and return its raw spelling."""
        if self.peek().type != TokType.LPAREN:
            return ""
        start = self.peek().pos
        depth = 0
        while not self.at_eof():
            if self.peek().type == TokType.LPAREN:
                depth += 1
            elif self.peek().type == TokType.RPAREN:
                depth -= 1
                self.advance()
                if depth == 0:
                    return self.source[start:self.peek().pos]
                continue
            self.advance()
        return self.source[start:]

    def _parse_var_unknown_tail(self) -> str:
        parts: list[str] = []
        while not self._var_statement_end():
            parts.append(str(self.advance().value))
        self._consume_var_statement_semicolon()
        return " ".join(parts).strip()

    def _parse_proc_var(self, options: dict) -> A.ProcStep:
        """Parse the deliberately focused PROC VAR metadata grammar."""
        clauses: list = []
        while True:
            self.skip_semis()
            if self._var_statement_end():
                break
            if self.peek().type != TokType.IDENT:
                raise self._err(
                    "PROC VAR expected a metadata statement (LENGTH, LABEL, "
                    "FORMAT, INFORMAT, or OUTPUT); "
                    f"found {self.peek().value!r}"
                )
            keyword = self.advance().value.lower()
            if keyword == "length":
                clauses.append(("length", self._parse_var_length_entries()))
            elif keyword == "label":
                clauses.append(("label", self._parse_var_label_entries()))
            elif keyword in ("format", "informat"):
                clauses.append((keyword, self._parse_var_format_entries(keyword)))
            elif keyword == "output":
                clauses.append(("output", self._parse_var_output_clause()))
            else:
                clauses.append((
                    "unsupported",
                    {"name": keyword, "raw": self._parse_var_unknown_tail()},
                ))

        if self.is_kw("run") or self.is_kw("quit"):
            self.advance()
            self._consume_var_statement_semicolon()
        return A.ProcStep(name="var", options=options, clauses=clauses)

    def _parse_proc_format(self, options) -> A.ProcStep:
        clauses = []
        while not self.at_eof() and not self.is_kw("run") and not self.is_kw("quit") and not self.is_kw("data") and not self.is_kw("proc"):
            is_invalue = self.is_kw("invalue")
            is_picture = self.is_kw("picture")
            if not self.is_kw("value") and not is_invalue and not is_picture:
                self.skip_to_semi()
                continue
            self.advance()
            is_char = False
            if self.peek().type == TokType.OP and self.peek().value == "$":
                is_char = True
                self.advance()
            fmtname = self.advance().value.lower()
            # Skip format options in parentheses: (multilabel), (notsorted), etc.
            if self.peek().type == TokType.LPAREN:
                depth = 1
                self.advance()  # consume '('
                while depth > 0 and self.peek().type != TokType.EOF:
                    if self.peek().type == TokType.LPAREN:
                        depth += 1
                    elif self.peek().type == TokType.RPAREN:
                        depth -= 1
                    self.advance()
            entries = []
            other_label = None
            while self.peek().type not in (TokType.SEMI, TokType.EOF):
                if self.is_kw("other"):
                    self.advance()
                    if self.peek().type == TokType.OP and self.peek().value == "=":
                        self.advance()
                    if self.peek().type in (TokType.STRING, TokType.NUMBER):
                        other_label = self.advance().value
                    else:
                        other_label = ""
                    continue
                # INVALUE with char keys but no $ prefix: "Low"=1 "Mid"=2
                if is_invalue and not is_char and self.peek().type == TokType.STRING:
                    lo_str = self.advance().value
                    if self.peek().type == TokType.OP and self.peek().value == "=":
                        self.advance()
                    if self.peek().type in (TokType.NUMBER, TokType.STRING):
                        label = self.advance().value
                    else:
                        label = ""
                    entries.append((lo_str, label))
                elif is_char:
                    if self.peek().type == TokType.STRING:
                        lo_str = self.advance().value
                        # Check for range: 'lo'-'hi'
                        if (self.peek().type == TokType.OP and self.peek().value == "-"
                                and self.peek(1).type == TokType.STRING):
                            self.advance()  # consume '-'
                            hi_str = self.advance().value
                            if self.peek().type == TokType.OP and self.peek().value == "=":
                                self.advance()
                            label = self.advance().value if self.peek().type == TokType.STRING else ""
                            entries.append(("__char_range__", lo_str, hi_str, label))
                        else:
                            # Collect all comma-separated values before '='
                            vals = [lo_str]
                            while (self.peek().type == TokType.COMMA
                                   and self.peek(1).type == TokType.STRING):
                                self.advance()  # consume ','
                                vals.append(self.advance().value)
                            if self.peek().type == TokType.OP and self.peek().value == "=":
                                self.advance()
                            label = self.advance().value if self.peek().type == TokType.STRING else ""
                            for val in vals:
                                entries.append((val, label))
                    else:
                        self.advance()
                else:
                    # Collect comma-separated ranges: 1,2,3 = 'x' or 1-3,5 = 'x'
                    bounds = []
                    while True:
                        lo, lo_excl = self._parse_format_bound()
                        hi, hi_excl = lo, lo_excl
                        if self.peek().type == TokType.OP and self.peek().value == "-":
                            self.advance()
                            if self.peek().type == TokType.OP and self.peek().value in ("<", ">"):
                                hi_excl = True
                                self.advance()
                            hi, hi_excl2 = self._parse_format_bound()
                            hi_excl = hi_excl or hi_excl2
                        bounds.append((lo, hi, lo_excl, hi_excl))
                        if self.peek().type == TokType.COMMA:
                            self.advance()  # consume ',' and loop for next value
                        else:
                            break
                    if self.peek().type == TokType.OP and self.peek().value == "=":
                        self.advance()
                    if self.peek().type == TokType.STRING:
                        label = self.advance().value
                    elif self.peek().type == TokType.NUMBER:
                        label = self.advance().value
                    else:
                        label = ""
                    if label == "" and self.peek().type not in (TokType.SEMI, TokType.EOF):
                        # No label found: consume one token to avoid spinning.
                        self.advance()
                    # PICTURE: parse optional (prefix=... mult=... suffix=...) opts
                    pic_opts: dict = {}
                    if is_picture and self.peek().type == TokType.LPAREN:
                        self.advance()  # consume '('
                        while self.peek().type not in (TokType.RPAREN, TokType.SEMI, TokType.EOF):
                            if self.peek().type == TokType.IDENT and self.peek(1).type == TokType.OP and self.peek(1).value == "=":
                                opt_key = self.advance().value.lower()
                                self.advance()  # '='
                                if self.peek().type in (TokType.STRING, TokType.NUMBER):
                                    pic_opts[opt_key] = self.advance().value
                                else:
                                    self.advance()
                            else:
                                self.advance()
                        if self.peek().type == TokType.RPAREN:
                            self.advance()
                    for lo, hi, lo_excl, hi_excl in bounds:
                        if is_picture and pic_opts:
                            entries.append((lo, hi, label, lo_excl, hi_excl, pic_opts))
                        else:
                            entries.append((lo, hi, label, lo_excl, hi_excl))
            self.skip_to_semi()
            kind = "invalue" if is_invalue else ("picture" if is_picture else "value")
            clauses.append((kind, is_char, fmtname, entries, other_label))
        if self.is_kw("run") or self.is_kw("quit"):
            self.advance()
            self.skip_to_semi()
        return A.ProcStep(name="format", options=options, clauses=clauses)

    def _parse_proc_fcmp(self, options) -> A.ProcStep:
        """PROC FCMP outlib=libref.ds.package;
        FUNCTION name(arg1, arg2) [$]; <DATA-step-flavored statements>
        ENDSUB; ... RUN;
        OUTLIB= is parsed (into `options`, already captured generically by
        the caller) but not used -- functions become callable from any
        later DATA step in the same compiled program regardless of
        OUTLIB=/CMPLIB=, since everything lives in one Python process."""
        clauses = []
        while not self.at_eof() and not self.is_kw("run") and not self.is_kw("quit") and not self.is_kw("data") and not self.is_kw("proc"):
            if not self.is_kw("function") and not self.is_kw("subroutine"):
                self.skip_to_semi()
                continue
            kind = self.peek().value.lower()  # 'function' / 'subroutine'
            self.advance()
            fname = self.advance().value.lower() if self.peek().type == TokType.IDENT else ""
            params = []  # list of (name, is_array) -- is_array True for `arr[*]` / `arr{*}`
            if self.peek().type == TokType.LPAREN:
                self.advance()
                while self.peek().type != TokType.RPAREN and self.peek().type != TokType.EOF:
                    if self.peek().type == TokType.IDENT:
                        pname = self.advance().value.lower()
                        is_array = False
                        if self.peek().type == TokType.OP and self.peek().value in ("{", "["):
                            self.advance()
                            if self.peek().type == TokType.OP and self.peek().value == "*":
                                self.advance()
                                is_array = True
                            # Skip anything else up to the closing bracket
                            # (e.g. a fixed size like arr[10]) -- only the
                            # `[*]`/`{*}` 1-D form is supported as an array
                            # parameter; other forms are parsed but treated
                            # as an (unsupported) scalar.
                            while not (self.peek().type == TokType.OP and self.peek().value in ("}", "]")) and self.peek().type not in (TokType.EOF, TokType.RPAREN):
                                self.advance()
                            if self.peek().type == TokType.OP and self.peek().value in ("}", "]"):
                                self.advance()
                        params.append((pname, is_array))
                    else:
                        self.advance()
                    if self.peek().type == TokType.COMMA:
                        self.advance()
                if self.peek().type == TokType.RPAREN:
                    self.advance()
            is_char = False
            if self.peek().type == TokType.OP and self.peek().value == "$":
                is_char = True
                self.advance()
            self.skip_to_semi()
            outargs: list = []
            if self.is_kw("outargs"):
                scalar_param_names = {p for p, is_arr in params if not is_arr}
                self.advance()  # 'outargs'
                while self.peek().type == TokType.IDENT:
                    oname = self.advance().value.lower()
                    if oname not in scalar_param_names:
                        raise self._err(
                            f"OUTARGS {oname!r} in {kind.upper()} {fname!r} must name one of its "
                            f"own scalar parameters -- OUTARGS only designates pass-by-reference "
                            f"output among the routine's own (non-ARRAY) parameters"
                        )
                    outargs.append(oname)
                    if self.peek().type == TokType.COMMA:
                        self.advance()
                self.skip_to_semi()
            body = self._parse_stmt_list(stop_kws={"endsub"})
            if self.is_kw("endsub"):
                self.advance()
                self.skip_to_semi()
            clauses.append(("function", fname, params, is_char, body, kind, outargs))
        if self.is_kw("run") or self.is_kw("quit"):
            self.advance()
            self.skip_to_semi()
        return A.ProcStep(name="fcmp", options=options, clauses=clauses)

    def _read_spectra_option_value(self, key: str):
        """Read one PROC SPECTRA option value without losing syntax.

        The focused procedure accepts only scalar dataset names and integer
        observation windows, but retaining parenthesized and otherwise
        malformed values here lets code generation issue a useful
        ``CodegenError`` instead of silently accepting a truncated option.
        """
        if self.peek().type == TokType.LPAREN:
            self.advance()
            parts = []
            depth = 1
            while not self.at_eof():
                tok = self.advance()
                if tok.type == TokType.LPAREN:
                    depth += 1
                elif tok.type == TokType.RPAREN:
                    depth -= 1
                    if depth == 0:
                        break
                parts.append(str(tok.value))
            if depth:
                # Keep the malformed value visible to the caller.  The
                # surrounding PROC parser will still stop at the semicolon.
                return "(" + "".join(parts)
            return "(" + "".join(parts) + ")"

        if self.peek().type == TokType.OP and self.peek().value in ("-", "+"):
            sign = str(self.advance().value)
            if self.peek().type == TokType.NUMBER:
                return sign + str(self.advance().value)
            return sign
        if self.peek().type == TokType.IDENT:
            return self._read_dotted_name()
        if self.peek().type in (TokType.SEMI, TokType.EOF):
            # The caller reached this helper only after seeing ``key=``.
            # Keep an explicit empty value distinct from a valid bare flag so
            # code generation can reject malformed ``P=``/``COEF=`` forms.
            return ""
        return str(self.advance().value)

    def _parse_spectra_dataset_options(self) -> dict:
        """Parse the small DATA=(...) subset used by PROC SPECTRA.

        ``WHERE=`` is parsed as an expression so generated code can apply it
        before FIRSTOBS/OBS.  Other dataset options are retained by name (and
        with their token values) for strict code-generation validation.
        """
        self.expect(TokType.LPAREN)
        options: dict = {}
        duplicates: list[str] = []
        extra: list[str] = []
        while not self.at_eof() and self.peek().type not in (TokType.RPAREN,):
            if self.peek().type == TokType.COMMA:
                self.advance()
                continue
            if (
                self.peek().type == TokType.IDENT
                and self.peek(1).type == TokType.OP
                and self.peek(1).value == "="
            ):
                key = str(self.advance().value).lower()
                self.advance()  # '='
                if key in options:
                    duplicates.append(key)
                if key == "where":
                    if self.peek().type == TokType.LPAREN:
                        self.advance()
                        expr = self.parse_expr()
                        if self.peek().type == TokType.RPAREN:
                            self.advance()
                        options[key] = expr
                    elif self.peek().type not in (TokType.RPAREN, TokType.EOF):
                        options[key] = self.parse_expr()
                    else:
                        options[key] = True
                elif key in ("obs", "firstobs"):
                    sign = ""
                    if self.peek().type == TokType.OP and self.peek().value in ("-", "+"):
                        sign = str(self.advance().value)
                    if self.peek().type == TokType.NUMBER:
                        options[key] = sign + str(self.advance().value)
                    else:
                        options[key] = True
                else:
                    # Consume the complete unknown value, including nested
                    # parenthesized lists.  The option is rejected later, so
                    # preserving token spelling is more useful than trying to
                    # guess its semantics here; balancing the value prevents
                    # its closing parenthesis from leaking into PROC options.
                    values: list[str] = []
                    nested = 0
                    while not self.at_eof():
                        if self.peek().type == TokType.LPAREN:
                            nested += 1
                            values.append(str(self.advance().value))
                            continue
                        if self.peek().type == TokType.RPAREN:
                            if nested == 0:
                                break
                            nested -= 1
                            values.append(str(self.advance().value))
                            continue
                        if self.peek().type == TokType.COMMA and nested == 0:
                            self.advance()
                            continue
                        values.append(str(self.advance().value))
                    options[key] = values or True
            else:
                extra.append(str(self.advance().value))
        if self.peek().type == TokType.RPAREN:
            self.advance()
        if duplicates:
            options["_duplicates"] = duplicates
        if extra:
            options["_extra"] = extra
        return options

    def _parse_proc_spectra(self, options: dict) -> A.ProcStep:
        """Parse the deliberately small, strict PROC SPECTRA grammar.

        Supported clauses are VAR, BY, and WHERE.  Every other clause is
        retained as an explicit unsupported clause; in particular WEIGHTS and
        OUTPUT are not mistaken for harmless output controls.
        """
        clauses = []
        while not self.at_eof() and not self.is_kw_any({"run", "quit", "data", "proc"}):
            if self.peek().type != TokType.IDENT:
                start = self.peek().pos
                self.skip_to_semi()
                end = self.peek().pos
                raw = self.source[start:end].strip().rstrip(";").strip()
                if raw:
                    clauses.append(("unsupported", raw))
                continue

            keyword = str(self.advance().value).lower()
            if keyword in ("var", "by"):
                names: list[str] = []
                extra: list[str] = []
                descending = False
                while not self.at_eof() and self.peek().type not in (
                    TokType.SEMI,
                ) and not self.is_kw_any({"run", "quit", "data", "proc"}):
                    if self.peek().type == TokType.COMMA:
                        self.advance()
                        continue
                    if self.peek().type != TokType.IDENT:
                        extra.append(str(self.advance().value))
                        continue
                    if keyword == "by" and self.is_kw("descending"):
                        self.advance()
                        descending = True
                        continue
                    names.append(str(self.advance().value).lower())
                if self.peek().type == TokType.SEMI:
                    self.advance()
                clauses.append((keyword, {
                    "names": names,
                    "extra": extra,
                    "descending": descending,
                }))
                continue

            if keyword == "where":
                if self.peek().type in (TokType.SEMI,) or self.is_kw_any(
                    {"run", "quit", "data", "proc"}
                ):
                    expr = None
                else:
                    expr = self.parse_expr()
                extra = []
                while not self.at_eof() and self.peek().type != TokType.SEMI:
                    if self.is_kw_any({"run", "quit", "data", "proc"}):
                        break
                    extra.append(str(self.advance().value))
                if self.peek().type == TokType.SEMI:
                    self.advance()
                clauses.append(("where", {"expr": expr, "extra": extra}))
                continue

            # Preserve the complete unsupported statement, including its
            # keyword, so diagnostics can name OUTPUT/WEIGHTS/etc. exactly.
            start = self.peek().pos
            while not self.at_eof() and self.peek().type != TokType.SEMI:
                if self.is_kw_any({"run", "quit", "data", "proc"}):
                    break
                self.advance()
            end = self.peek().pos
            raw = self.source[start:end].strip().rstrip(";").strip()
            clauses.append((keyword, raw))
            if self.peek().type == TokType.SEMI:
                self.advance()

        if self.is_kw_any({"run", "quit"}):
            self.advance()
            self.skip_to_semi()
        return A.ProcStep(name="spectra", options=options, clauses=clauses)

    def _parse_proc_arima(self, options) -> A.ProcStep:
        """PROC ARIMA, scoped hard to the single most common batch-mode
        pattern:
            proc arima data=in;
              identify var=y;
              estimate p=1 q=1 d=0;
              forecast lead=10 out=fcst;
            run;

        Scope cuts (deliberately out of scope -- real PROC ARIMA's grammar
        is much larger and often used interactively/iteratively):
          * IDENTIFY VAR=y(1) differencing-in-VAR syntax is not parsed --
            only a bare VAR=<name>. Use ESTIMATE D= for differencing order.
          * No seasonal P=(...)(...) multi-factor / SEASONAL= syntax.
          * No INPUT=/transfer-function (ARIMAX) terms.
          * No OUTLIER statement.
          * No ESTIMATE METHOD= (statsmodels' default fit method is used)
            and no multiple competing ESTIMATE blocks -- only the last
            ESTIMATE statement in the PROC step is kept.
          * FORECAST ID= is parsed (so it doesn't error) but real
            date-arithmetic extrapolation of that variable is NOT
            implemented -- the OUT= dataset always gets sequential integer
            forecast-period numbers 1..LEAD, never real ID= is not used to
            derive the codegen (see _gen_proc_arima / proc_arima_fit).

        Any other statement keyword inside the PROC ARIMA block is skipped
        to its semicolon and ignored (tolerant, matching this parser's
        general philosophy elsewhere)."""
        clauses = []
        while not self.at_eof() and not self.is_kw("run") and not self.is_kw("quit") and not self.is_kw("data") and not self.is_kw("proc"):
            if self.is_kw("identify"):
                self.advance()
                info = {"var": None}
                while self.peek().type not in (TokType.SEMI, TokType.EOF):
                    if self.peek().type == TokType.IDENT and self.peek(1).type == TokType.OP and self.peek(1).value == "=":
                        key = self.advance().value.lower()
                        self.advance()  # '='
                        if key == "var" and self.peek().type == TokType.IDENT:
                            info["var"] = self.advance().value.lower()
                        elif self.peek().type not in (TokType.SEMI, TokType.EOF):
                            self.advance()
                    else:
                        self.advance()
                clauses.append(("identify", info))
                self.skip_to_semi()
            elif self.is_kw("estimate"):
                self.advance()
                info = {"p": 0, "d": 0, "q": 0}
                while self.peek().type not in (TokType.SEMI, TokType.EOF):
                    if self.peek().type == TokType.IDENT and self.peek(1).type == TokType.OP and self.peek(1).value == "=":
                        key = self.advance().value.lower()
                        self.advance()  # '='
                        if key in ("p", "d", "q") and self.peek().type == TokType.NUMBER:
                            info[key] = int(float(self.advance().value))
                        elif self.peek().type not in (TokType.SEMI, TokType.EOF):
                            self.advance()
                    else:
                        self.advance()
                clauses.append(("estimate", info))
                self.skip_to_semi()
            elif self.is_kw("forecast"):
                self.advance()
                info = {"lead": 1, "out": None, "out_raw": None, "id": None}
                while self.peek().type not in (TokType.SEMI, TokType.EOF):
                    if self.peek().type == TokType.IDENT and self.peek(1).type == TokType.OP and self.peek(1).value == "=":
                        key = self.advance().value.lower()
                        self.advance()  # '='
                        if key == "lead" and self.peek().type == TokType.NUMBER:
                            info["lead"] = int(float(self.advance().value))
                        elif key == "out" and self.peek().type == TokType.IDENT:
                            raw = self._read_dotted_name()
                            info["out"] = normalize_dsname(raw)
                            info["out_raw"] = raw
                        elif key == "id" and self.peek().type == TokType.IDENT:
                            info["id"] = self.advance().value.lower()
                        elif self.peek().type not in (TokType.SEMI, TokType.EOF):
                            self.advance()
                    else:
                        self.advance()
                clauses.append(("forecast", info))
                self.skip_to_semi()
            else:
                self.skip_to_semi()
        if self.is_kw("run") or self.is_kw("quit"):
            self.advance()
            self.skip_to_semi()
        return A.ProcStep(name="arima", options=options, clauses=clauses)

    def _parse_proc_catalog(self, options) -> A.ProcStep:
        """Parse the supported PROC CATALOG action grammar.

        CATALOG is statement-driven rather than a normal data-processing
        PROC.  Keep its entries as structured AST data so code generation
        can validate the action at compile time and emit one runtime call
        per action, in source order.  Unsupported actions are retained as
        structured ``unsupported`` clauses and are rejected by code
        generation instead of being silently skipped.
        """
        clauses = []
        terminators = {"run", "quit", "data", "proc", "libname", "ods", "title", "footnote"}

        while True:
            self.skip_semis()
            if self._catalog_step_boundary():
                break
            if self.is_kw("run"):
                # A CATALOG step may contain several interactive RUN groups;
                # retain all actions in this one AST step so their generated
                # calls remain in source order.
                self.advance()
                if self.peek().type == TokType.SEMI:
                    self.advance()
                continue
            if self.is_kw("quit"):
                self.advance()
                if self.peek().type == TokType.SEMI:
                    self.advance()
                break
            if self.peek().type != TokType.IDENT:
                raise self._err(
                    f"expected a PROC CATALOG action, found {self.peek().value!r}"
                )

            action_kw = self.peek().value.lower()
            self.advance()

            if action_kw == "contents":
                action_options = {}
                positional = []
                while not self._catalog_clause_end(terminators):
                    if (
                        self.peek().type == TokType.IDENT
                        and self.peek(1).type == TokType.OP
                        and self.peek(1).value == "="
                    ):
                        key = self.advance().value.lower()
                        self.advance()  # '='
                        value = self._parse_catalog_option_value()
                        action_options[key] = value
                        if key == "out":
                            action_options["out_raw"] = value
                    elif self.peek().type == TokType.IDENT:
                        positional.append(self._read_dotted_name())
                    elif (
                        self.peek().type == TokType.OP and self.peek().value == "/"
                    ) or self.peek().type == TokType.LPAREN:
                        self._parse_catalog_inline_options(action_options)
                    else:
                        raise self._err(
                            f"unsupported syntax in PROC CATALOG CONTENTS: {self.peek().value!r}"
                        )
                if positional:
                    action_options["positional"] = positional
                self._consume_catalog_semicolon(terminators, "CONTENTS")
                clauses.append(
                    ("contents", A.CatalogAction(kind="contents", options=action_options))
                )

            elif action_kw == "delete":
                entries = []
                action_options = {}
                while not self._catalog_clause_end(terminators):
                    if self.peek().type == TokType.IDENT:
                        raw = self._read_dotted_name()
                        entries.append((normalize_dsname(raw), raw))
                        self._parse_catalog_inline_options(action_options, allow_bare=True)
                        if self.peek().type == TokType.COMMA:
                            self.advance()
                    elif (
                        self.peek().type == TokType.OP and self.peek().value == "/"
                    ) or self.peek().type == TokType.LPAREN:
                        self._parse_catalog_inline_options(action_options)
                    else:
                        raise self._err(
                            f"expected a WORK catalog entry name in DELETE, "
                            f"found {self.peek().value!r}"
                        )
                self._consume_catalog_semicolon(terminators, "DELETE")
                clauses.append(
                    (
                        "delete",
                        A.CatalogAction(kind="delete", entries=entries, options=action_options),
                    )
                )

            elif action_kw in ("change", "rename"):
                changes = []
                action_options = {}
                while not self._catalog_clause_end(terminators):
                    if self.peek().type == TokType.IDENT:
                        old_raw = self._read_dotted_name()
                        old_options = {}
                        self._parse_catalog_inline_options(old_options, allow_bare=True)
                        if old_options:
                            raise self._err(
                                "ENTRYTYPE= is not allowed before the '=' in "
                                "PROC CATALOG CHANGE/RENAME"
                            )
                        if not (self.peek().type == TokType.OP and self.peek().value == "="):
                            raise self._err(
                                f"expected '=' after catalog entry {old_raw!r} in "
                                f"{action_kw.upper()}"
                            )
                        self.advance()  # '='
                        if self.peek().type != TokType.IDENT:
                            raise self._err(
                                f"expected a new WORK catalog entry name after {old_raw!r}="
                            )
                        new_raw = self._read_dotted_name()
                        changes.append(
                            (
                                normalize_dsname(old_raw),
                                normalize_dsname(new_raw),
                                old_raw,
                                new_raw,
                            )
                        )
                        self._parse_catalog_inline_options(action_options, allow_bare=True)
                        if self.peek().type == TokType.COMMA:
                            self.advance()
                    elif (
                        self.peek().type == TokType.OP and self.peek().value == "/"
                    ) or self.peek().type == TokType.LPAREN:
                        self._parse_catalog_inline_options(action_options)
                    else:
                        raise self._err(
                            f"expected an old=new catalog entry pair in "
                            f"{action_kw.upper()}, found {self.peek().value!r}"
                        )
                self._consume_catalog_semicolon(terminators, action_kw.upper())
                clauses.append(
                    (
                        "change" if action_kw == "change" else "rename",
                        A.CatalogAction(
                            kind=action_kw, changes=changes, options=action_options
                        ),
                    )
                )

            else:
                # Keep the action name and tokenized remainder for a precise
                # compile-time diagnostic (COPY/SAVE/MODIFY/EXCHANGE/etc.).
                parts = []
                while not self._catalog_clause_end(terminators):
                    parts.append(self.advance().value)
                self._consume_catalog_semicolon(terminators, action_kw.upper())
                clauses.append(
                    (
                        "unsupported",
                        A.CatalogAction(
                            kind="unsupported",
                            options={"action": action_kw},
                            raw=" ".join(parts).strip(),
                        ),
                    )
                )

        return A.ProcStep(name="catalog", options=options, clauses=clauses)

    def _catalog_step_boundary(self) -> bool:
        if self.at_eof() or self.is_kw_any({"data", "proc", "libname", "ods"}):
            return True
        return (
            self.peek().type == TokType.IDENT
            and re.match(r"^(?:title|footnote)\d*$", self.peek().value, re.I) is not None
        )

    def _catalog_clause_end(self, terminators: set[str]) -> bool:
        return (
            self.peek().type in (TokType.SEMI, TokType.EOF)
            or self.is_kw_any(terminators)
            or (
                self.peek().type == TokType.IDENT
                and re.match(r"^(?:title|footnote)\d*$", self.peek().value, re.I) is not None
            )
        )

    def _consume_catalog_semicolon(self, terminators: set[str], action_name: str):
        if self.peek().type == TokType.SEMI:
            self.advance()
            return
        if self._catalog_clause_end(terminators):
            raise self._err(f"expected ';' after PROC CATALOG {action_name}")

    def _parse_catalog_option_value(self) -> str:
        if self.peek().type == TokType.IDENT:
            return self._read_dotted_name()
        if self.peek().type in (TokType.STRING, TokType.NUMBER):
            return self.advance().value
        raise self._err(
            f"expected a catalog option value, found {self.peek().value!r}"
        )

    def _parse_catalog_inline_options(self, options: dict, allow_bare: bool = False):
        """Parse slash/parenthesized options following a CATALOG action.

        A bare ``ENTRYTYPE=``/``ET=`` after an entry is accepted as a
        small convenience, but an arbitrary ``name=value`` is not consumed
        here: in ``CHANGE a=b c=d`` the latter is the next rename pair, not
        an option on the first pair.
        """
        while True:
            if self.peek().type == TokType.OP and self.peek().value == "/":
                self.advance()
                if self.peek().type in (TokType.SEMI, TokType.EOF) or self.is_kw_any(
                    {"run", "quit", "data", "proc"}
                ):
                    raise self._err("expected an option after '/' in PROC CATALOG")
                continue
            if self.peek().type == TokType.LPAREN:
                self.advance()
                if self.peek().type == TokType.RPAREN:
                    raise self._err("empty parenthesized PROC CATALOG option")
                while self.peek().type != TokType.RPAREN:
                    if self.peek().type == TokType.EOF:
                        raise self._err("unterminated parenthesized PROC CATALOG option")
                    if not (
                        self.peek().type == TokType.IDENT
                        and self.peek(1).type == TokType.OP
                        and self.peek(1).value == "="
                    ):
                        raise self._err(
                            f"expected KEY=VALUE in parenthesized PROC CATALOG option, "
                            f"found {self.peek().value!r}"
                        )
                    key = self.advance().value.lower()
                    self.advance()  # '='
                    options[key] = self._parse_catalog_option_value()
                self.advance()  # ')'
                continue
            if (
                allow_bare
                and self.peek().type == TokType.IDENT
                and self.peek().value.lower() in ("entrytype", "et")
                and self.peek(1).type == TokType.OP
                and self.peek(1).value == "="
            ):
                key = self.advance().value.lower()
                self.advance()  # '='
                options[key] = self._parse_catalog_option_value()
                continue
            return

    def _parse_proc_sql(self, options) -> A.ProcStep:
        start = self.peek().pos
        m = re.search(r"\bquit\s*;", self.source[start:], re.I)
        if m:
            end = start + m.start()
            after = start + m.end()
        else:
            end = len(self.source)
            after = end
        raw = self.source[start:end]
        stmts = self._split_top_level_semi(raw)
        while self.peek().pos < after and self.peek().type != TokType.EOF:
            self.advance()
        if self.is_kw("quit"):
            self.advance()
            self.skip_to_semi()
        return A.ProcStep(name="sql", options=options, clauses=[("sql_stmt", s.strip()) for s in stmts if s.strip() and not s.strip().startswith("*")])

    @staticmethod
    def _split_top_level_semi(text: str) -> list:
        parts = []
        depth = 0
        buf = []
        in_s = in_d = False
        for c in text:
            if in_s:
                buf.append(c)
                if c == "'":
                    in_s = False
                continue
            if in_d:
                buf.append(c)
                if c == '"':
                    in_d = False
                continue
            if c == "'":
                in_s = True
                buf.append(c)
                continue
            if c == '"':
                in_d = True
                buf.append(c)
                continue
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
            if c == ";" and depth == 0:
                parts.append("".join(buf))
                buf = []
                continue
            buf.append(c)
        if "".join(buf).strip():
            parts.append("".join(buf))
        return parts


def parse(source: str) -> A.Program:
    program = Parser(source).parse_program()
    # ``MacroProcessor.expand`` returns an ``ExpandedMacroText`` subclass
    # carrying a copyable macro snapshot.  Preserve it on the AST so the
    # low-level expand -> parse -> generate workflow gets the same runtime
    # session initialization as compile_source(), without any global state.
    macro_state = getattr(source, "macro_state", None)
    if macro_state is not None:
        program.macro_state = macro_state
    return program

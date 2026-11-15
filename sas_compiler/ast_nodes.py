"""AST node definitions for the SAS DATA step / PROC step language."""
from __future__ import annotations

from dataclasses import dataclass, field


# ---------------- expressions ----------------
class Expr:
    pass


@dataclass
class Num(Expr):
    value: float


@dataclass
class Str(Expr):
    value: str


@dataclass
class Missing(Expr):
    pass


@dataclass
class Var(Expr):
    name: str


@dataclass
class ArrayRef(Expr):
    name: str
    index: Expr | None = None
    indices: list | None = None  # multi-dimensional subscripts, e.g. grid{i,j}


@dataclass
class BinOp(Expr):
    op: str
    left: Expr
    right: Expr


@dataclass
class Between(Expr):
    """SAS BETWEEN predicate: expr [NOT] BETWEEN low AND high."""
    expr: Expr
    low: Expr
    high: Expr
    negated: bool = False


@dataclass
class UnaryOp(Expr):
    op: str
    operand: Expr


@dataclass
class Call(Expr):
    name: str
    args: list
    # Source offset of the function name when parsed from source, so that a
    # call rejected during code generation can report its line the way
    # CallStmt.pos does.  Optional, and excluded from equality, so hand-built
    # ASTs and AST comparisons keep working.
    pos: int | None = field(default=None, compare=False, repr=False)


@dataclass
class DotVar(Expr):
    """first.var / last.var by-group markers."""
    kind: str  # 'first' or 'last'
    var: str


@dataclass
class HashMethodCall(Expr):
    """<hashname>.<method>(args) -- a DATA step HASH object method call,
    usable either as an expression (e.g. `rc = h.find();`) or, wrapped in
    ExprStmt, as a standalone statement (e.g. `h.add();`)."""
    hashname: str
    method: str
    args: list  # [(argname_or_None, Expr)]


# ---------------- statements ----------------
class Stmt:
    pass


@dataclass
class Assign(Stmt):
    target: Expr
    expr: Expr


@dataclass
class If(Stmt):
    cond: Expr
    then: list
    orelse: list


@dataclass
class DoBlock(Stmt):
    kind: str  # 'block' | 'iterative' | 'while' | 'until'
    var: str | None
    start: Expr | None
    stop: Expr | None
    by: Expr | None
    cond: Expr | None
    body: list
    over_array: str | None = None
    values: list | None = None  # discrete value list: DO i = 1, 2, 5;
    until_cond: "Expr | None" = None  # UNTIL cond on an indexed DO
    while_cond: "Expr | None" = None  # WHILE cond on an indexed DO


@dataclass
class Output(Stmt):
    dataset: str | None


@dataclass
class SetStmt(Stmt):
    datasets: list  # [(name, options_dict)]


@dataclass
class MergeStmt(Stmt):
    datasets: list
    by: list


@dataclass
class ByStmt(Stmt):
    vars: list  # list of (name, descending: bool)


@dataclass
class ArrayStmt(Stmt):
    name: str
    dim: int | None
    elements: list
    is_char: bool
    length: int | None
    init_values: list = field(default_factory=list)
    lo_bound: int = 1
    is_temporary: bool = False
    dims: list | None = None  # multi-dim: [(size, lo_bound), ...] per dimension; dim = product


@dataclass
class RetainStmt(Stmt):
    entries: list  # [(name, initial_or_None)]


@dataclass
class RenameStmt(Stmt):
    pairs: list  # [(old_name, new_name)]


@dataclass
class DropStmt(Stmt):
    vars: list


@dataclass
class KeepStmt(Stmt):
    vars: list


@dataclass
class LengthStmt(Stmt):
    entries: list  # [(name, is_char, length)]


@dataclass
class FormatStmt(Stmt):
    entries: list  # [(var, fmt)]


@dataclass
class InformatStmt(Stmt):
    entries: list  # [(var, informat)]


@dataclass
class LabelStmt(Stmt):
    entries: list  # [(var, label)]


@dataclass
class AttribStmt(Stmt):
    """ATTRIB var1 ... varn LABEL='...' FORMAT=fmt. INFORMAT=ifmt. LENGTH=$n;
    Each entry is (varname, {label, format, informat, length})."""
    entries: list  # [(varname, {attr: value, ...})]


@dataclass
class PutStmt(Stmt):
    """A DATA-step ``PUT`` statement.

    ``args`` remains a list of ordinary expressions for compatibility with
    the original PUT implementation.  ``formats`` and ``separators`` carry
    the optional per-item PUT edit information: a format string (for example
    ``comma10.`` or ``$10.``) and whether an explicit comma followed the
    item.  ``hold`` is the trailing ``@`` record-continuation control.
    """
    args: list
    formats: list | None = None
    separators: list | None = None
    hold: bool = False


@dataclass
class CallStmt(Stmt):
    name: str
    args: list
    # Source offset of the CALL keyword (or routine name) when parsed from
    # source.  Kept optional so hand-built ASTs remain compatible while code
    # generation can report a useful source line for unsupported routines.
    pos: int | None = field(default=None, compare=False, repr=False)


@dataclass
class WhereStmt(Stmt):
    cond: Expr


@dataclass
class InputStmt(Stmt):
    vars: list  # [(name, is_char)]
    # Populated only when column/pointer-controlled input is used (@n, +n,
    # /, #n, column ranges, or width informats). Each entry is one of:
    #   ("var", name, is_char, width_or_None, decimals_or_None, start_or_None, end_or_None, informat_or_None)
    #   informat is a lowercased named-informat prefix (e.g. "date",
    #   "mmddyy", "yymmdd", "comma", "dollar") when the var was declared with
    #   a named informat (`dt date9.`), else None for plain numeric/char
    #   width informats.
    #   ("ptr_abs", n)
    #   ("ptr_rel", n)
    #   ("newline",)
    #   ("line_abs", n)
    # None means plain list input: codegen keeps calling _r.read_infile
    # exactly as before.
    items: list | None = None


@dataclass
class DatalinesStmt(Stmt):
    lines: list


@dataclass
class RawStmt(Stmt):
    text: str


@dataclass
class GotoStmt(Stmt):
    """GOTO label_name; — unconditional jump to a DATA step label."""
    label: str


@dataclass
class LinkStmt(Stmt):
    """LINK label_name; — call a labeled subroutine; RETURN; pops back."""
    label: str


@dataclass
class CodeLabel(Stmt):
    """label_name: — a code label for GOTO/LINK targets."""
    name: str


@dataclass
class DeleteStmt(Stmt):
    pass


@dataclass
class ReturnStmt(Stmt):
    pass


@dataclass
class ExprStmt(Stmt):
    """An expression used as a standalone statement (currently only
    produced for a bare HASH object method call, e.g. `h.add();`)."""
    expr: Expr


@dataclass
class SelectStmt(Stmt):
    """SELECT [expr]; WHEN (v1, ...) stmt; ... [OTHERWISE stmt;] END;"""
    select_expr: Expr | None  # None means bare SELECT (WHEN holds conditions)
    whens: list  # [(conds: list[Expr], body: list)]
    otherwise: list = field(default_factory=list)


@dataclass
class StopStmt(Stmt):
    pass


@dataclass
class LeaveStmt(Stmt):
    pass


@dataclass
class ContinueStmt(Stmt):
    pass


@dataclass
class UpdateStmt(Stmt):
    datasets: list
    by: list = field(default_factory=list)


@dataclass
class InfileStmt(Stmt):
    """INFILE "path" [DLM=..] [DSD] [FIRSTOBS=n] [OBS=n] [TRUNCOVER/MISSOVER]."""
    path: str
    dlm: str | None = None
    dsd: bool = False
    firstobs: int = 1
    obs: int | None = None
    truncover: bool = False


@dataclass
class FileStmt(Stmt):
    """FILE "path" [MOD] [DLM=..] -- redirects PUT output for the DATA step.
    The reserved filerefs LOG/PRINT write to stdout."""
    path: str
    mod: bool = False
    dlm: str | None = None


@dataclass
class AbortStmt(Stmt):
    message: str | None = None


@dataclass
class DeclareHashStmt(Stmt):
    """declare hash <name>(args); -- args e.g. [("dataset", Str("lookup"))]."""
    hashname: str
    args: list  # [(argname_or_None, Expr)]


@dataclass
class DeclareHiterStmt(Stmt):
    """declare hiter <itername>("hashname"); -- hash iterator object."""
    itername: str
    hashname: str


@dataclass
class FcmpReturnStmt(Stmt):
    """RETURN(expr); inside a PROC FCMP function body (distinct from the
    DATA step's bare RETURN;, which just jumps to the end of the step)."""
    expr: Expr


@dataclass
class TitleStmt(Stmt):
    """TITLEn/FOOTNOTEn statement: printed atop/below PROC PRINT output.
    Setting slot n clears every slot numbered higher than n (matching real
    SAS), so a bare TITLE;/FOOTNOTE; (n=1, blank text) clears them all."""
    text: str
    kind: str  # 'title' or 'footnote'
    number: int = 1


# ---------------- top-level steps ----------------
@dataclass
class DataStep:
    outputs: list  # [(dataset_name, options_dict)]
    statements: list
    is_null: bool = False


@dataclass
class ProcExpandId:
    """PROC EXPAND ``ID timevar [INTERVAL=...]`` clause.

    ``interval`` is retained when present so code generation can reject the
    unsupported interval forms with a useful message instead of silently
    dropping the option while tokenizing the PROC step.
    """
    variable: str
    interval: str | None = None
    options: dict = field(default_factory=dict)


@dataclass
class ProcExpandConvert:
    """One PROC EXPAND CONVERT/EXPAND series specification."""
    source: str
    target: str
    method: str | None = None
    options: dict = field(default_factory=dict)


@dataclass
class ProcGamModel:
    """Structured lexical pieces of a PROC GAM ``MODEL`` statement.

    PROC GAM's model right-hand side is not the flat predictor list used by
    REG/GLM: it contains effect functions such as ``SPLINE(x, DF=4)`` and
    ``PARAM(x)``.  The parser keeps the response and the balanced effect/option
    text here; code generation performs the semantic validation and builds
    the runtime term representation.  Keeping this small node separate from
    :class:`ProcStep` prevents GAM's parenthesized effect grammar from being
    mistaken for ordinary expression syntax.
    """
    response: str
    trials: str | None = None
    response_options: str = ""
    effects: str = ""
    options: str = ""
    raw: str = ""


@dataclass
class ProcStep:
    name: str
    options: dict
    clauses: list  # list of (clause_name, raw_text or structured)
    body_statements: list = field(default_factory=list)


@dataclass
class CatalogAction:
    """One structured action inside ``PROC CATALOG``.

    The other PROC implementations in this compiler generally keep their
    clause payloads in the historical ``(name, payload)`` form.  CATALOG
    actions have a few different payload shapes (entry names, rename pairs,
    and options), so giving them a small AST node avoids smuggling source
    text through code generation while preserving that outer clause form.

    ``entries`` contains ``(normalized_name, raw_name)`` pairs for DELETE;
    ``changes`` contains ``(old_normalized, new_normalized, old_raw,
    new_raw)`` tuples for CHANGE/RENAME.  ``options`` holds parsed action
    options such as ``entrytype`` and CONTENTS ``out=``.
    """
    kind: str
    entries: list = field(default_factory=list)
    changes: list = field(default_factory=list)
    options: dict = field(default_factory=dict)
    raw: str = ""


@dataclass
class LibnameStmt:
    libref: str
    conn: str | None  # None means "libname libref clear;"


@dataclass
class FilenameStmt:
    fileref: str
    path: str | None  # None means "filename fileref clear;" or TEMP


@dataclass
class OdsStmt:
    """ODS HTML FILE="path"; / ODS HTML CLOSE; / bare ODS HTML;"""
    action: str  # 'open' or 'close'
    destination: str  # 'html'
    path: str | None = None


@dataclass
class MacroPutStep:
    """A %put statement deferred to runtime so it can see macro variables
    set by preceding PROC SQL INTO or CALL EXECUTE statements."""
    raw_text: str  # original text with &varname references intact


@dataclass
class Program:
    steps: list
    # The macro-expanded source is retained for source-aware diagnostics
    # raised during code generation (for example an unknown CALL routine).
    source: str | None = field(default=None, compare=False, repr=False)

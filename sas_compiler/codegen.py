"""AST -> Python (pandas/duckdb) code generator."""
from __future__ import annotations

import dataclasses
import itertools
import math
import os
import re

from . import ast_nodes as A
from . import runtime as _rt
from .parser import normalize_dsname, parse_ds_options, Parser


class CodegenError(Exception):
    pass


# PROC CLUSTER METHOD= (SAS name, lowercased) -> scipy.cluster.hierarchy.linkage
# method= name. Kept in sync with the mapping validated again in
# runtime.proc_cluster_report (which may be called directly).
_CLUSTER_METHODS = {
    "average": "average",
    "ward": "ward",
    "wards": "ward",
    "single": "single",
    "complete": "complete",
    "centroid": "centroid",
}

# PROC DISTANCE METHOD= (SAS name, lowercased) -> supported set. Kept in
# sync with the mapping validated again in runtime.proc_distance_fit
# (which may be called directly).
_DISTANCE_METHODS = {"euclid", "cityblock", "corr"}
# PROC DISTANCE STD= (SAS name, lowercased) -> supported set. Only STD=STD
# is implemented; STD= omitted means no standardization at all.
_DISTANCE_STD_METHODS = {"std"}


CHAR_FUNCS = {
    "upcase", "lowcase", "propcase", "substr", "substrn", "scan", "put", "strip", "trim",
    "left", "compress", "cats", "catx", "cat", "catt", "tranwrd", "ifc", "coalescec",
    "lpad", "rpad", "strtok", "translate_table", "tran_table",
}

_FUNC_MAP = {
    "int": "int_", "floor": "floor_", "ceil": "ceil_", "mod": "mod_", "imod": "imod_",
    "band": "band_", "bor": "bor_", "bxor": "bxor_", "bnot": "bnot_",
    "blshift": "blshift_", "brshift": "brshift_",
    "largest": "largest_", "smallest": "smallest_",
    "logistic": "logistic_", "probit": "probit_",
    "cdf": "cdf_", "quantile": "quantile_",
    "abs": "abs_", "sqrt": "sqrt_", "exp": "exp_", "log": "log_",
    "log10": "log10_", "sign": "sign_", "sum": "sum_", "mean": "mean_",
    "min": "min_", "max": "max_", "n": "n_", "nmiss": "nmiss_",
    "missing": "missing_", "round": "round_", "year": "year_",
    "month": "month_", "day": "day_", "weekday": "weekday_",
    "index": "index_", "input": "input_", "std": "std_",
    "time": "time_", "datetime": "datetime_",
    "hour": "hour_", "minute": "minute_", "second": "second_",
    "reverse": "reverse_", "quote": "quote_",
    "find": "find_", "count": "count_",
    # trig / extra math
    "sin": "sin_", "cos": "cos_", "tan": "tan_",
    "asin": "asin_", "acos": "acos_", "atan": "atan_", "atan2": "atan2_",
    "log2": "log2_", "log1p": "log1px_",
    "sinh": "sinh_", "cosh": "cosh_", "tanh": "tanh_",
    # extra stats
    "var": "var_", "cv": "cv_", "median": "median_",
    "range": "range_", "skewness": "skewness_", "kurtosis": "kurtosis_",
    # random
    "ranuni": "ranuni", "rannor": "rannor", "normal": "normal",
    "ranexp": "ranexp", "ranbin": "ranbin", "ranpoi": "ranpoi",
    "constant": "constant_",
    # date extras
    "qtr": "qtr_", "juldate": "juldate_", "week": "week_",
    "juldate7": "juldate7_", "datejul": "datejul_",
    # math extras
    "fuzz": "fuzz_", "gcd": "gcd_", "lcm": "lcm_",
    "gamma": "gamma_", "lgamma": "lgamma_", "beta": "beta_", "lgbeta": "lgbeta_",
    "erf": "erf_", "erfc": "erfc_", "digamma": "digamma_", "trigamma": "trigamma_",
    # distributions
    "cdf": "cdf_", "pdf": "pdf_", "logpdf": "logpdf_", "quantile": "quantile_",
    "probnorm": "probnorm_", "probz": "probz_", "probt": "probt_", "probf": "probf_",
    "probchi": "probchi_", "probbeta": "probbeta_", "probgam": "probgam_",
    "probbnml": "probbnml_", "probnegb": "probnegb_",
    "zinv": "zinv_", "tinv": "tinv_", "finv": "finv_", "cinv": "cinv_",
    # string extras
    "anyalpha": "anyalpha_", "anydigit": "anydigit_", "anyspace": "anyspace_",
    "anypunct": "anypunct_", "anyupper": "anyupper_", "anylower": "anylower_",
    "anynumb": "anynumb_",
    "notalpha": "notalpha_", "notdigit": "notdigit_", "notspace": "notspace_",
    "notpunct": "notpunct_", "notupper": "notupper_", "notlower": "notlower_",
    "notletter": "notalpha_", "notalnum": "notalnum_",
    "rank": "rank_", "byte": "byte_", "char": "char_",
    "repeat": "repeat_", "soundex": "soundex_", "spedis": "spedis_",
    "complev": "complev_", "nvalid": "nvalid_",
    # PRX regex extras
    "prxchange": "prxchange_", "prxsubstr": "prxsubstr_", "prxposn": "prxposn_",
    # utility stubs
    "getoption": "getoption_", "varfmt": "varfmt_", "varname": "varname_",
    # dataset I/O
    "open": "open_", "close": "close_",
    "fetch": "fetch_", "fetchobs": "fetchobs_",
    "getvarn": "getvarn", "getvarc": "getvarc",
    "varnum": "varnum_", "vartype": "vartype_", "varlabel": "varlabel_",
}

_DIRECT_FUNCS = {
    "substr", "substrn", "upcase", "lowcase", "propcase", "trim", "strip", "left", "right",
    "compress", "length", "lengthn", "lengthc", "scan", "countw", "countc", "cat", "catt", "catx",
    "cats", "tranwrd", "translate", "translate_table", "tran_table", "verify", "prxmatch", "prxparse",
    "prxchange", "prxsubstr", "prxposn",
    "compbl", "findc", "findw", "dequote",
    "indexc", "indexw", "lpad", "rpad", "strtok", "today", "intck",
    "intnx", "coalesce", "coalescec", "ifn", "ifc", "put", "sas_date",
    "sas_time", "sas_datetime", "datepart", "timepart", "dhms", "hms",
    "pi", "constant", "rand", "cmiss", "yrdif", "datdif",
    "fmtinfo", "attrn", "attrc",
}

# Argument counts the supported function surface accepts, as (min, max) with
# ``None`` for an open upper bound.  These are checked while generating code so
# a call the runtime cannot accept is a compile-time error with the offending
# expression, rather than a ``TypeError`` raised later, once per row, while the
# generated program is already running.  The bounds follow the documented SAS
# signature of each function, narrowed to the forms the runtime implements: the
# functions whose SAS signature is wider than what is implemented here (SCAN's
# modifier argument, COMPRESS's character-class modifiers, INDEXW's modifiers)
# stop at the implemented arity on purpose.
_FUNC_ARITY = {
    # character
    "substr": (2, 3), "substrn": (2, 3), "upcase": (1, 1), "lowcase": (1, 1),
    "propcase": (1, 1), "trim": (1, 1), "strip": (1, 1), "left": (1, 1), "right": (1, 1),
    "compress": (1, 3), "length": (1, 1), "lengthn": (1, 1), "lengthc": (1, 1),
    "scan": (2, 3), "countw": (1, 3), "countc": (2, 3), "count": (2, 3),
    "cat": (1, None), "catt": (1, None), "cats": (1, None), "catx": (2, None), "dequote": (1, 1),
    "tranwrd": (3, 3), "translate": (2, 3), "translate_table": (2, 2),
    "tran_table": (2, 2), "verify": (2, None), "index": (2, None),
    "indexc": (2, None), "indexw": (2, 3), "quote": (1, 2),
    "lpad": (2, 3), "rpad": (2, 3), "strtok": (1, 3), "compbl": (1, 1),
    "coalescec": (1, None), "ifc": (3, 4), "prxmatch": (2, 2), "prxparse": (1, 1),
    "prxchange": (3, 3), "prxsubstr": (2, 2), "prxposn": (3, 3),
    "find": (2, 4), "findc": (2, 4), "findw": (2, 5), "reverse": (1, 1),
    # numeric
    "int": (1, 1), "floor": (1, 1), "ceil": (1, 1), "mod": (2, 2), "imod": (2, 2),
    "band": (2, 2), "bor": (2, 2), "bxor": (2, 2), "bnot": (1, 1),
    "blshift": (2, 2), "brshift": (2, 2),
    "largest": (2, None), "smallest": (2, None),
    "logistic": (1, 1), "probit": (1, 1),
    "cdf": (2, None), "quantile": (2, None),
    "abs": (1, 1), "sqrt": (1, 1), "exp": (1, 1), "log": (1, 1),
    "log10": (1, 1), "sign": (1, 1), "sum": (1, None), "mean": (1, None),
    "min": (1, None), "max": (1, None), "n": (1, None), "nmiss": (1, None),
    "std": (1, None), "missing": (1, 1), "round": (1, 2), "coalesce": (1, None),
    "ifn": (3, 4), "input": (1, 2), "put": (1, 2), "putn": (2, 2), "putc": (2, 2),
    # date and time
    "year": (1, 1), "month": (1, 1), "day": (1, 1), "weekday": (1, 1),
    "today": (0, 0), "time": (0, 0), "datetime": (0, 0), "hour": (1, 1),
    "minute": (1, 1), "second": (1, 1), "datepart": (1, 1), "timepart": (1, 1),
    "dhms": (4, 4), "hms": (3, 3), "sas_date": (3, 3), "sas_time": (2, 3),
    "sas_datetime": (3, 6), "intck": (3, 3), "intnx": (3, 4),
    "yrdif": (2, 3), "datdif": (2, 3),
    # trig / extra math
    "sin": (1, 1), "cos": (1, 1), "tan": (1, 1),
    "asin": (1, 1), "acos": (1, 1), "atan": (1, 1), "atan2": (2, 2),
    "log2": (1, 1), "log1p": (1, 1),
    "sinh": (1, 1), "cosh": (1, 1), "tanh": (1, 1),
    "pi": (0, 0), "constant": (1, 1),
    # extra stats
    "var": (1, None), "cv": (1, None), "median": (1, None),
    "range": (1, None), "skewness": (1, None), "kurtosis": (1, None),
    # random
    "ranuni": (0, 1), "rannor": (0, 1), "normal": (0, 1),
    "ranexp": (0, 1), "ranbin": (3, 3), "ranpoi": (2, 2),
    "rand": (1, None),
    # misc
    "cmiss": (1, None),
    # PRX regex extras
    "prxchange": (3, 3), "prxsubstr": (2, 2), "prxposn": (3, 3),
    # utility stubs
    "getoption": (1, 2), "varfmt": (2, 2), "varname": (2, 2), "fmtinfo": (2, 2),
    # dataset I/O
    "open": (1, 2), "close": (1, 1), "fetch": (1, 1), "fetchobs": (2, 2),
    "attrn": (2, 2), "attrc": (2, 2),
    "getvarn": (2, 2), "getvarc": (2, 2),
    "varnum": (2, 2), "vartype": (2, 2), "varlabel": (2, 2),
    # date extras
    "qtr": (1, 1), "juldate": (1, 1), "juldate7": (1, 1), "datejul": (1, 1), "week": (1, 2),
    # math extras
    "fuzz": (1, 1), "gcd": (2, None), "lcm": (2, None),
    "gamma": (1, 1), "lgamma": (1, 1), "beta": (2, 2), "lgbeta": (2, 2),
    "erf": (1, 1), "erfc": (1, 1), "digamma": (1, 1), "trigamma": (1, 1),
    # distributions
    "cdf": (2, None), "pdf": (2, None), "logpdf": (2, None), "quantile": (2, None),
    "probnorm": (1, 1), "probz": (1, 1), "probt": (2, 2), "probf": (3, 3),
    "probchi": (2, 2), "probbeta": (3, 3), "probgam": (2, 2),
    "probbnml": (3, 3), "probnegb": (3, 3),
    "zinv": (1, 1), "tinv": (2, 2), "finv": (3, 3), "cinv": (2, 2),
    # string extras
    "anyalpha": (1, 2), "anydigit": (1, 2), "anyspace": (1, 2), "anypunct": (1, 2),
    "anyupper": (1, 2), "anylower": (1, 2), "anynumb": (1, 2),
    "notalpha": (1, 2), "notdigit": (1, 2), "notspace": (1, 2), "notpunct": (1, 2),
    "notletter": (1, 2), "notalnum": (1, 2),
    "notupper": (1, 2), "notlower": (1, 2),
    "rank": (1, 1), "byte": (1, 1), "char": (2, 2),
    "repeat": (2, 2), "soundex": (1, 1), "spedis": (2, 2),
    "complev": (2, 2), "nvalid": (1, 2),
}

# SAS display label for each PROC MEANS statistic keyword
_STAT_LABEL: dict[str, str] = {
    "n": "N", "mean": "Mean", "std": "Std Dev", "stddev": "Std Dev",
    "min": "Minimum", "max": "Maximum", "sum": "Sum", "median": "Median",
    "q1": "1st Qrt", "q3": "3rd Qrt", "qrange": "Q-Range",
    "var": "Variance", "range": "Range",
    "skewness": "Skewness", "skew": "Skewness",
    "kurtosis": "Kurtosis", "kurt": "Kurtosis",
    "nmiss": "N Miss", "nobs": "N Obs", "stderr": "Std Error",
    "cv": "CV", "uss": "USS", "css": "CSS",
    "t": "T", "probt": "Prob>|t|", "prt": "Pr > |t|",
    "lclm": "Lower 95% CL Mean", "uclm": "Upper 95% CL Mean",
}
for _p in (1, 5, 10, 25, 50, 75, 90, 95, 99):
    _STAT_LABEL[f"p{_p}"] = f"P{_p}"

# PROC MEANS/SUMMARY statistic keyword -> Python expression computing it
# from `_s` (the analysis variable's non-missing values as a pandas Series),
# for "nmiss" only the ungrouped `_grp[_v]`, and for "lclm"/"uclm" the
# runtime module `_r` plus the validated `_means_alpha` emitted by
# `_gen_proc_means`.
_STAT_EXPR = {
    "n": "float(len(_s))",
    "mean": "_s.mean() if len(_s) else float('nan')",
    "std": "_s.std() if len(_s) > 1 else float('nan')",
    "stddev": "_s.std() if len(_s) > 1 else float('nan')",
    "min": "_s.min() if len(_s) else float('nan')",
    "max": "_s.max() if len(_s) else float('nan')",
    "sum": "_s.sum() if len(_s) else float('nan')",
    "median": "_s.median() if len(_s) else float('nan')",
    "q1": "_s.quantile(0.25) if len(_s) else float('nan')",
    "q3": "_s.quantile(0.75) if len(_s) else float('nan')",
    "qrange": "(_s.quantile(0.75) - _s.quantile(0.25)) if len(_s) else float('nan')",
    "var": "_s.var() if len(_s) > 1 else float('nan')",
    "range": "(_s.max() - _s.min()) if len(_s) else float('nan')",
    # SAS's SKEWNESS/KURTOSIS are the bias-corrected sample statistics G1 and
    # G2 (kurtosis reported as *excess* kurtosis, 0 for a Normal), which are
    # exactly what pandas' .skew()/.kurt() compute -- the same pair PROC
    # UNIVARIATE's Moments block already prints here. SKEW/KURT are SAS's own
    # short spellings of the same keywords.
    "skewness": "_s.skew() if len(_s) > 2 else float('nan')",
    "skew": "_s.skew() if len(_s) > 2 else float('nan')",
    "kurtosis": "_s.kurt() if len(_s) > 3 else float('nan')",
    "kurt": "_s.kurt() if len(_s) > 3 else float('nan')",
    "nmiss": "float(len(_grp[_v]) - len(_s))",
    "nobs":  "float(len(_grp[_v]))",
    "sumwgt": "float(len(_s))",  # unweighted: sum of implied weights = n
    "stderr": "(_s.std() / len(_s) ** 0.5) if len(_s) > 1 else float('nan')",
    "cv":    "((_s.std() / _s.mean()) * 100.0) if len(_s) > 1 and _s.mean() != 0 else float('nan')",
    "uss":   "float((_s ** 2).sum()) if len(_s) else float('nan')",
    "css":   "float((((_s - _s.mean()) ** 2).sum())) if len(_s) else float('nan')",
    "t":     "(_s.mean() / (_s.std() / len(_s) ** 0.5)) if len(_s) > 1 and _s.std() > 0 else float('nan')",
    "probt": "_r.t_probt(len(_s) - 1, _s.mean() / (_s.std() / len(_s) ** 0.5)) if len(_s) > 1 and _s.std() > 0 else float('nan')",
    "prt":   "_r.t_probt(len(_s) - 1, _s.mean() / (_s.std() / len(_s) ** 0.5)) if len(_s) > 1 and _s.std() > 0 else float('nan')",
    "lclm": "_s.mean() - _r.t_crit(len(_s) - 1, alpha=_means_alpha) * (_s.std() / len(_s) ** 0.5) if len(_s) > 1 else float('nan')",
    "uclm": "_s.mean() + _r.t_crit(len(_s) - 1, alpha=_means_alpha) * (_s.std() / len(_s) ** 0.5) if len(_s) > 1 else float('nan')",
}
for _p in (1, 5, 10, 25, 50, 75, 90, 95, 99):
    _STAT_EXPR[f"p{_p}"] = f"_s.quantile({_p / 100}) if len(_s) else float('nan')"

_DEFAULT_MEANS_STATS = ["n", "mean", "std", "min", "max"]


def _expand_varlist_range(start: str, end: str) -> list:
    """Expand a SAS variable list range like n1-n5 into ['n1','n2','n3','n4','n5'].
    Returns [start] if the pattern cannot be parsed."""
    import re
    m1 = re.match(r'^([A-Za-z_]\w*?)(\d+)$', start)
    m2 = re.match(r'^([A-Za-z_]\w*?)(\d+)$', end)
    if m1 and m2 and m1.group(1).lower() == m2.group(1).lower():
        prefix = m1.group(1)
        lo, hi = int(m1.group(2)), int(m2.group(2))
        step = 1 if hi >= lo else -1
        return [f"{prefix}{i}" for i in range(lo, hi + step, step)]
    return [start] if start == end else [start, end]


def _walk_stmts_flat(stmts):
    """Yield all statements at any nesting depth without recursing into
    If/Do/Select bodies (used to detect GOTO/LINK/CodeLabel anywhere)."""
    for s in stmts:
        yield s
        if isinstance(s, A.If):
            yield from _walk_stmts_flat(s.then)
            yield from _walk_stmts_flat(s.orelse)
        elif isinstance(s, A.DoBlock):
            yield from _walk_stmts_flat(s.body)
        elif isinstance(s, A.SelectStmt):
            for (_, b) in s.whens:
                yield from _walk_stmts_flat(b)
            yield from _walk_stmts_flat(s.otherwise)


def walk_stmts(stmts):
    for s in stmts:
        yield s
        if isinstance(s, A.If):
            yield from walk_stmts(s.then)
            yield from walk_stmts(s.orelse)
        elif isinstance(s, A.DoBlock):
            yield from walk_stmts(s.body)
        elif isinstance(s, A.SelectStmt):
            for (_, body) in s.whens:
                yield from walk_stmts(body)
            yield from walk_stmts(s.otherwise)


def _rewrite_expr(e: A.Expr, arrname: str, idxvar: str, all_arrays: set | None = None) -> A.Expr:
    """Return a copy of expr `e` with every bare reference to array
    `arrname` replaced by an indexed reference using `idxvar` -- used to
    implement DO OVER, where the array name alone means "current element".
    If `all_arrays` is given, any bare reference to those array names is also
    rewritten with the same implicit index (parallel array idiom)."""
    if isinstance(e, A.Var):
        if e.name == arrname:
            return A.ArrayRef(name=arrname, index=A.Var(idxvar))
        if all_arrays and e.name in all_arrays:
            return A.ArrayRef(name=e.name, index=A.Var(idxvar))
        return e
    if isinstance(e, A.ArrayRef):
        if e.indices is not None:
            return A.ArrayRef(name=e.name, indices=[_rewrite_expr(i, arrname, idxvar, all_arrays) for i in e.indices])
        return A.ArrayRef(name=e.name, index=_rewrite_expr(e.index, arrname, idxvar, all_arrays))
    if isinstance(e, A.BinOp):
        return A.BinOp(e.op, _rewrite_expr(e.left, arrname, idxvar, all_arrays), _rewrite_expr(e.right, arrname, idxvar, all_arrays))
    if isinstance(e, A.UnaryOp):
        return A.UnaryOp(e.op, _rewrite_expr(e.operand, arrname, idxvar, all_arrays))
    if isinstance(e, A.Between):
        return A.Between(expr=_rewrite_expr(e.expr, arrname, idxvar, all_arrays),
                         low=_rewrite_expr(e.low, arrname, idxvar, all_arrays),
                         high=_rewrite_expr(e.high, arrname, idxvar, all_arrays),
                         negated=e.negated)
    if isinstance(e, A.Call):
        return A.Call(e.name, [_rewrite_expr(a, arrname, idxvar, all_arrays) for a in e.args])
    return e


def _rewrite_stmt(s, arrname: str, idxvar: str, all_arrays: set | None = None):
    if isinstance(s, A.Assign):
        target = s.target
        if isinstance(target, A.Var) and (target.name == arrname or (all_arrays and target.name in all_arrays)):
            target = A.ArrayRef(name=target.name, index=A.Var(idxvar))
        else:
            target = _rewrite_expr(target, arrname, idxvar, all_arrays)
        return A.Assign(target=target, expr=_rewrite_expr(s.expr, arrname, idxvar, all_arrays))
    if isinstance(s, A.If):
        return A.If(
            cond=_rewrite_expr(s.cond, arrname, idxvar, all_arrays),
            then=[_rewrite_stmt(st, arrname, idxvar, all_arrays) for st in s.then],
            orelse=[_rewrite_stmt(st, arrname, idxvar, all_arrays) for st in s.orelse],
        )
    if isinstance(s, A.DoBlock):
        return A.DoBlock(
            kind=s.kind, var=s.var,
            start=_rewrite_expr(s.start, arrname, idxvar, all_arrays) if s.start else None,
            stop=_rewrite_expr(s.stop, arrname, idxvar, all_arrays) if s.stop else None,
            by=_rewrite_expr(s.by, arrname, idxvar, all_arrays) if s.by else None,
            cond=_rewrite_expr(s.cond, arrname, idxvar, all_arrays) if s.cond else None,
            body=[_rewrite_stmt(st, arrname, idxvar, all_arrays) for st in s.body],
            over_array=s.over_array,
        )
    if isinstance(s, A.SelectStmt):
        return A.SelectStmt(
            select_expr=_rewrite_expr(s.select_expr, arrname, idxvar, all_arrays) if s.select_expr is not None else None,
            whens=[([_rewrite_expr(c, arrname, idxvar, all_arrays) for c in conds],
                    [_rewrite_stmt(st, arrname, idxvar, all_arrays) for st in body])
                   for (conds, body) in s.whens],
            otherwise=[_rewrite_stmt(st, arrname, idxvar, all_arrays) for st in s.otherwise],
        )
    if isinstance(s, A.PutStmt):
        return A.PutStmt(
            args=[_rewrite_expr(a, arrname, idxvar, all_arrays) for a in s.args],
            formats=list(s.formats) if s.formats is not None else None,
            separators=list(s.separators) if s.separators is not None else None,
            hold=s.hold,
        )
    if isinstance(s, A.CallStmt):
        return A.CallStmt(
            name=s.name,
            args=[_rewrite_expr(a, arrname, idxvar, all_arrays) for a in s.args],
            pos=getattr(s, "pos", None),
        )
    if isinstance(s, A.Output):
        return s
    return s


class CodeGen:
    def __init__(self, macro_state: dict | None = None):
        self.lines: list[str] = []
        # A copyable macro environment snapshot for a top-level generated
        # program.  Nested CALL EXECUTE snippets deliberately inherit the
        # caller's live ``_MACRO_SESSION`` instead of reinitializing it.
        self.macro_state = macro_state or {}
        self.indent = 0
        self.step_idx = 0
        self.tmp = 0
        self.lag_ids: dict[int, str] = {}
        self.last_ds_name: str | None = None
        self.current_arrays: dict = {}
        self.hidden_vars: set = set()
        self._step_var_formats: dict = {}  # format-stmt assignments for current DATA step
        self._step_var_labels: dict = {}   # label-stmt assignments for current DATA step
        self.db_libs: dict = {}  # libref -> conn string, in program order
        self.filerefs: dict = {}  # fileref -> physical path, from FILENAME statements
        self.sgplot_counter = 0  # for default OUT= filenames (sgplot_1.png, ...)
        self.shewhart_counter = 0  # for default OUT= filenames (shewhart_1.png, ...)
        self.cusum_counter = 0  # for default OUT= filenames (cusum_1.png, ...)
        self.anom_counter = 0  # for default OUT= filenames (anom_1.png, ...)
        self.sgpanel_counter = 0  # for default OUT= filenames (sgpanel_1.png, ...)
        self.sgscatter_counter = 0  # for default OUT= filenames (sgscatter_1.png, ...)
        self.gplot_counter = 0  # for default OUT= filenames (gplot_1.png, ...)
        self.gchart_counter = 0  # for default OUT= filenames (gchart_1.png, ...)
        self.univariate_counter = 0  # for default HISTOGRAM filenames (univariate_1.png, ...)
        self.loop_stack: list = []
        self.fcmp_functions: set = set()  # PROC FCMP function names, callable by name
        self.fcmp_char_functions: set = set()  # ...and which of those return character
        self.fcmp_array_param_positions: dict = {}  # fname -> set of 0-based ARRAY-param arg positions
        self.fcmp_array_params: set = set()  # names of array params of the FCMP function body currently being generated
        self.fcmp_outargs: dict = {}  # fname -> list of OUTARGS parameter names (in order), for routines that have any
        self.source: str | None = None  # macro-expanded source for diagnostics

    def w(self, line: str):
        self.lines.append(("    " * self.indent) + line)

    def newtmp(self, prefix="t") -> str:
        self.tmp += 1
        return f"_{prefix}{self.tmp}"

    def _arr_lo(self, name: str) -> int:
        arrstmt = self.current_arrays.get(name)
        return arrstmt.lo_bound if arrstmt is not None else 1

    def _arr_offset_expr(self, name: str, index_exprs: list, varmap: str = "pdv") -> str:
        """Python expr computing a flat 0-based offset into _ARR_<name> from
        one or more SAS subscripts, using row-major layout for multi-dim
        arrays: offset = sum((idx_k - lo_k) * product(sizes after dim k))."""
        arrstmt = self.current_arrays.get(name)
        dims = arrstmt.dims if arrstmt is not None else None
        if dims is None or len(index_exprs) == 1:
            # A single subscript: either a genuinely one-dimensional array,
            # or a flat offset into a multi-dim array's underlying storage
            # (used internally by DO OVER, which iterates the flat elements
            # list rather than per-dimension subscripts).
            if len(index_exprs) != 1:
                raise CodegenError(f"array {name!r} is one-dimensional but was given {len(index_exprs)} subscripts")
            ix = self.gen_expr(index_exprs[0], varmap)
            lo = self._arr_lo(name)
            return f"int({ix}) - {lo}"
        if len(index_exprs) != len(dims):
            raise CodegenError(f"array {name!r} has {len(dims)} dimension(s) but was given {len(index_exprs)} subscripts")
        parts = []
        for i, (idx_expr, (_size, lo)) in enumerate(zip(index_exprs, dims)):
            ix = self.gen_expr(idx_expr, varmap)
            mult = 1
            for (sz2, _lo2) in dims[i + 1:]:
                mult *= sz2
            term = f"(int({ix}) - {lo})"
            parts.append(f"{term} * {mult}" if mult != 1 else term)
        return " + ".join(parts)

    def _fcmp_array_index_code(self, name: str, indices, index, varmap: str) -> str:
        """Python expr for the single SAS subscript of a PROC FCMP `arr[*]`
        array parameter -- these are plain 1-based Python lists with no
        bounds info, so only a single dimension is supported."""
        idxs = indices if indices is not None else [index]
        if len(idxs) != 1:
            raise CodegenError(f"PROC FCMP array parameter {name!r} only supports 1-D indexing (arr[*])")
        return self.gen_expr(idxs[0], varmap)

    def _register_fcmp_names(self, prog: A.Program) -> None:
        """Register FCMP names before generating any step.

        A DATA step (or an earlier FCMP function) may call a routine defined
        later in the source.  The old lazy registration happened while
        emitting each FCMP function, which made a CALL statement appear to
        be an unknown no-op.  Pre-registering names keeps forward calls
        working while allowing all other CALL routines to fail closed.
        """
        for step in prog.steps:
            if not isinstance(step, A.ProcStep) or step.name.lower() != "fcmp":
                continue
            for clause in step.clauses:
                if clause and clause[0] == "function":
                    fname = clause[1]
                    if fname:
                        self.fcmp_functions.add(fname)

    def generate(self, prog: A.Program, nested: bool = False) -> str:
        self.source = getattr(prog, "source", None)
        self._register_fcmp_names(prog)
        self.w("import sas_compiler.runtime as _r")
        self.w("import pandas as pd")
        self.w("import duckdb")
        if not nested:
            # A generated top-level program owns a fresh macro session.  The
            # snapshot is embedded rather than referring to the compile-time
            # MacroProcessor, so running the generated file later cannot
            # accidentally share state with another compiled program.
            self.w(f"_MACRO_SESSION = _r.new_macro_session({self.macro_state!r})")
            # `nested=True` (used by CALL EXECUTE's runtime drain) skips
            # these: the caller injects the SAME dict/list objects into
            # the exec() namespace so the queued snippet shares the
            # outer program's WORK library instead of getting a fresh one.
            self.w("_DS = {}")
            self.w("_FMT = {}")
            self.w("_LBL = {}")
            self.w("_LEN = {}")
            self.w("_TITLES = [''] * 10")
            self.w("_FOOTNOTES = [''] * 10")
            # Reset the per-program LOG step counter.  Runtime log file
            # configuration is intentionally retained because the CLI sets it
            # before executing this generated module.
            self.w("_r.begin_program()")
        else:
            # Runtime drains inject the outer session explicitly.  Keep a
            # small fallback for callers that execute a nested-generated
            # module directly, preserving the old standalone nested API.
            self.w("if '_MACRO_SESSION' not in globals():")
            self.indent += 1
            self.w(f"_MACRO_SESSION = _r.new_macro_session({self.macro_state!r})")
            self.indent -= 1
        self.w("")
        runnable_steps = []
        for step in prog.steps:
            if isinstance(step, A.DataStep):
                fname = self.gen_data_step(step)
                names = [name for name, _opts, _db_info in step.outputs]
                if names:
                    label = "DATA " + " ".join(
                        ("_NULL_" if name.lower() == "_null_" else f"WORK.{name.upper()}")
                        for name in names
                    )
                else:
                    label = "DATA"
                runnable_steps.append((fname, "DATA", label, names))
            elif isinstance(step, A.ProcStep) and step.name.lower() == "fcmp":
                # Function defs, not a runnable step: emitted directly at
                # module level (not wrapped in a _step_N() to call later)
                # so later DATA steps can call them by name.
                self.gen_proc_fcmp(step)
            elif isinstance(step, A.ProcStep):
                fname = self.gen_proc_step(step)
                proc_data = step.options.get("data")
                label = f"PROC {step.name.upper()}"
                if isinstance(proc_data, str):
                    # SAS spells a WORK data set as WORK.NAME in the LOG even
                    # when the source omitted the library qualifier.  Keep
                    # external library references readable without pretending
                    # they are WORK datasets.
                    raw_data = proc_data.strip()
                    if "." in raw_data and not raw_data.lower().startswith("work."):
                        display_data = raw_data.upper()
                    else:
                        display_data = "WORK." + normalize_dsname(raw_data).upper()
                    label += f" DATA={display_data}"
                runnable_steps.append((fname, "PROC", label, ()))
            elif isinstance(step, A.LibnameStmt):
                fname = self.gen_libname_step(step)
                runnable_steps.append((fname, "LIBNAME", f"LIBNAME {step.libref}", ()))
            elif isinstance(step, A.FilenameStmt):
                # Register fileref in codegen state; emit no-op step
                if step.path is not None:
                    self.filerefs[step.fileref] = step.path
                else:
                    self.filerefs.pop(step.fileref, None)
                fname = self._gen_noop_step()
                runnable_steps.append((fname, "FILENAME", f"FILENAME {step.fileref}", ()))
            elif isinstance(step, A.TitleStmt):
                fname = self.gen_title_step(step)
                runnable_steps.append((fname, "TITLE", f"TITLE {step.number}", ()))
            elif isinstance(step, A.OdsStmt):
                fname = self.gen_ods_step(step)
                runnable_steps.append((fname, "ODS", f"ODS {step.destination.upper()}", ()))
            elif isinstance(step, A.MacroPutStep):
                fname = self._gen_macro_put_step(step)
                runnable_steps.append((fname, "PUT", "%PUT", ()))
        self.w("")
        for fname, step_type, label, outputs in runnable_steps:
            self.w(
                f"_r.run_step({fname}, {step_type!r}, {label!r}, "
                f"{tuple(outputs)!r}, _DS)"
            )
            # CALL EXECUTE queues raw SAS text to run after the current
            # step finishes and before the next one; drain this program's
            # session-local queue here.
            self.w("if _r.has_execute_queue(_MACRO_SESSION):")
            self.indent += 1
            self.w("_r.drain_execute_queue(_DS, _FMT, _LBL, _TITLES, _FOOTNOTES, _MACRO_SESSION)")
            self.indent -= 1
        return "\n".join(self.lines) + "\n"

    # ---------------- expressions ----------------
    def gen_expr(self, e: A.Expr, varmap: str = "pdv") -> str:
        if isinstance(e, A.Num):
            return repr(float(e.value))
        if isinstance(e, A.Str):
            if "_sas_lmv_" in e.value:
                return f"_r.expand_lmv_sentinels({e.value!r}, _MACRO_SESSION)"
            return repr(e.value)
        if isinstance(e, A.Missing):
            return "_r.MISSING"
        if isinstance(e, A.Var):
            # Late-binding macro variable reference: _sas_lmv_<name>_
            # emitted by the macro processor for undefined-at-compile-time vars
            if e.name.startswith("_sas_lmv_") and e.name.endswith("_"):
                mname = e.name[9:-1]  # strip prefix/suffix
                return f"_r.macro_var_num(_MACRO_SESSION, {mname!r})"
            return f"{varmap}.get({e.name!r}, _r.MISSING)"
        if isinstance(e, A.DotVar):
            return f"{varmap}.get({e.kind + '_' + e.var!r}, False)"
        if isinstance(e, A.ArrayRef):
            if e.name in self.fcmp_array_params:
                idx_code = self._fcmp_array_index_code(e.name, e.indices, e.index, varmap)
                return f"{e.name}[int({idx_code})-1]"
            idx = self._arr_offset_expr(e.name, e.indices if e.indices is not None else [e.index], varmap)
            return f"{varmap}.get(_ARR_{e.name}[{idx}], _r.MISSING)"
        if isinstance(e, A.UnaryOp):
            operand = self.gen_expr(e.operand, varmap)
            if e.op == "not":
                # NOT BETWEEN is represented as Between(negated=True); a
                # leading NOT in front of a BETWEEN predicate arrives here as
                # UnaryOp(not, Between(...)). Keep the same between helper and
                # negate the result rather than generating a separate truthy
                # wrapper.
                if isinstance(e.operand, A.Between):
                    inner = self._gen_between(e.operand, varmap)
                    return f"(not {inner})"
                return f"(not _r.truthy({operand}))"
            if e.op == "-":
                return f"(-({operand}))"
            return operand
        if isinstance(e, A.BinOp):
            return self._gen_binop(e, varmap)
        if isinstance(e, A.Between):
            return self._gen_between(e, varmap)
        if isinstance(e, A.Call):
            return self._gen_call(e, varmap)
        if isinstance(e, A.HashMethodCall):
            return self._gen_hash_method(e, varmap)
        raise CodegenError(f"cannot generate expression for {e!r}")

    def _gen_hash_method(self, e: A.HashMethodCall, varmap: str) -> str:
        hashref = f"_hashes[{e.hashname!r}]"
        method = e.method.lower()
        if method in ("definekey", "definedata"):
            names = []
            for (_, expr) in e.args:
                if not isinstance(expr, A.Str):
                    raise CodegenError(f"hash .{method}() expects string literal argument(s)")
                names.append(repr(expr.value.lower()))
            return f"{hashref}.{method}({', '.join(names)})"
        if method == "definedone":
            return f"{hashref}.definedone()"
        if method in ("find", "check", "remove"):
            key_exprs = [self.gen_expr(v, varmap) for (k, v) in e.args if (k or "").lower() == "key"]
            if key_exprs:
                return f"{hashref}.{method}({varmap}, key_values=[{', '.join(key_exprs)}])"
            return f"{hashref}.{method}({varmap})"
        if method == "add":
            return f"{hashref}.add({varmap})"
        if method == "clear":
            return f"{hashref}.clear()"
        if method in ("first", "last", "next", "prev"):
            return f"{hashref}.{method}({varmap})"
        if method == "output":
            raise CodegenError(
                "hash .OUTPUT(dataset: \"name\") must be used as a standalone "
                "statement, not assigned to a variable"
            )
        raise CodegenError(f"unsupported hash object method .{e.method}()")

    def _gen_hash_output(self, e: A.HashMethodCall):
        ds_arg = None
        for (argname, expr) in e.args:
            if (argname or "").lower() == "dataset":
                if not isinstance(expr, A.Str):
                    raise CodegenError('hash .output() expects dataset: "name"')
                ds_arg = normalize_dsname(expr.value)
        if not ds_arg:
            raise CodegenError('hash .output() requires dataset: "name"')
        self.w(f"_DS[{ds_arg!r}] = _hashes[{e.hashname!r}].output()")
        self.last_ds_name = ds_arg

    def _gen_binop(self, e: A.BinOp, varmap: str) -> str:
        if e.op in ("in", "not in"):
            if (
                not isinstance(e.right, A.Call)
                or e.right.name.lower() != "__list__"
                or not e.right.args
            ):
                raise CodegenError(
                    f"{e.op.upper()} requires a non-empty parenthesized value list"
                )
            items = e.right.args
            for item in items:
                if isinstance(item, A.BinOp) and item.op in ("in", "not in"):
                    raise CodegenError(
                        f"nested {item.op.upper()} expressions are not supported in an "
                        f"{e.op.upper()} list"
                    )
            item_codes = ", ".join(self.gen_expr(it, varmap) for it in items)
            left = self.gen_expr(e.left, varmap)
            result = f"_r.sas_in({left}, [{item_codes}])"
            return f"(not {result})" if e.op == "not in" else result
        left = self.gen_expr(e.left, varmap)
        right = self.gen_expr(e.right, varmap)
        if e.op in ("+", "-", "*"):
            return f"(_r.to_num({left}) {e.op} _r.to_num({right}))"
        if e.op == "/":
            return f"_r.sdiv(_r.to_num({left}), _r.to_num({right}))"
        if e.op == "**":
            return f"_r.spow(_r.to_num({left}), _r.to_num({right}))"
        if e.op == "||":
            return f"_r.concat({left}, {right})"
        if e.op == "and":
            return f"(_r.truthy({left}) and _r.truthy({right}))"
        if e.op == "or":
            return f"(_r.truthy({left}) or _r.truthy({right}))"
        if e.op == "contains":
            return f"_r.contains({left}, {right})"
        if e.op == "like":
            return f"_r.sas_like({left}, {right})"
        cmp_map = {"=": "eq", "^=": "ne", "~=": "ne", "<": "lt", ">": "gt", "<=": "le", ">=": "ge"}
        if e.op in cmp_map:
            return f"_r.{cmp_map[e.op]}({left}, {right})"
        colon_map = {"=:": "eq_colon", "^=:": "ne_colon", "~=:": "ne_colon",
                     "<:": "lt_colon", ">:": "gt_colon", "<=:": "le_colon", ">=:": "ge_colon"}
        if e.op in colon_map:
            return f"_r.{colon_map[e.op]}({left}, {right})"
        raise CodegenError(f"unsupported operator {e.op!r}")

    def _gen_between(self, e: A.Between, varmap: str) -> str:
        val = self.gen_expr(e.expr, varmap)
        lo = self.gen_expr(e.low, varmap)
        hi = self.gen_expr(e.high, varmap)
        inner = f"_r.sas_between({val}, {lo}, {hi})"
        return f"(not {inner})" if e.negated else inner

    def _fcmp_call_args_code(self, name: str, args: list, varmap: str) -> str:
        """Build the comma-joined Python argument-expression list for a call
        to PROC FCMP function/subroutine `name`, handling ARRAY-parameter
        positions (which require a bare declared-ARRAY name at the call
        site and pass a copied-in list of its current element values)
        exactly like the plain-scalar-argument case. Shared by both the
        expression call site (_gen_call) and the CALL-statement call site
        (_gen_call_stmt) so the two never drift apart."""
        array_positions = self.fcmp_array_param_positions.get(name)
        if not array_positions:
            return ", ".join(self.gen_expr(a, varmap) for a in args)
        arg_parts = []
        for i, a in enumerate(args):
            if i in array_positions:
                if not (isinstance(a, A.Var) and a.name in self.current_arrays):
                    raise CodegenError(
                        f"call to {name}(): argument {i + 1} must be a bare ARRAY name "
                        f"declared with ARRAY in this DATA step -- PROC FCMP array "
                        f"parameters only accept a previously declared SAS ARRAY, "
                        f"passed by value (its current element values are copied in; "
                        f"mutations inside the function do not propagate back)"
                    )
                arg_parts.append(f"[{varmap}.get(v, _r.MISSING) for v in _ARR_{a.name}]")
            else:
                arg_parts.append(self.gen_expr(a, varmap))
        return ", ".join(arg_parts)

    def _gen_call(self, e: A.Call, varmap: str) -> str:
        name = e.name.lower()
        # __of_prefix__('x') placeholder from `OF x:` expansion in function args.
        # Expand to all variables matching the prefix; can only be a no-arg call here.
        if name == "__of_prefix__":
            prefix = e.args[0].value.lower() if e.args and isinstance(e.args[0], A.Str) else ""
            # At codegen time, we know the PDV keys from retained/declared vars.
            # For a prefix expansion we emit a runtime helper that filters pdv keys.
            return f"_r.MISSING"  # placeholder; real expansion happens in variadic callers
        m = re.match(r"^dif(\d*)$", name)
        if m:
            depth = int(m.group(1)) if m.group(1) else 1
            if not e.args:
                raise CodegenError("dif() requires an argument")
            key = f"_dif_{id(e)}"  # each call site gets its own queue
            argcode = self.gen_expr(e.args[0], varmap)
            return f"_r.dif_(_lag, {key!r}, {argcode}, {depth})"
        if name in ("lag",) or re.match(r"^lag(\d+)$", name):
            m = re.match(r"^lag(\d+)$", name)
            depth = int(m.group(1)) if m else 1
            if not e.args:
                raise CodegenError("lag() requires an argument")
            key = f"_lag_{id(e)}"  # each call site gets its own queue
            argcode = self.gen_expr(e.args[0], varmap)
            return f"_lag.lag({key!r}, {argcode}, {depth})"
        if name == "mdy":
            if len(e.args) != 3:
                raise self._source_error(
                    f"MDY() takes 3 arguments (month, day, year); got {len(e.args)}",
                    getattr(e, "pos", None),
                )
            m_, d_, y_ = (self.gen_expr(a, varmap) for a in e.args)
            return f"_r.sas_date({y_}, {m_}, {d_})"
        if name in ("dim", "hbound", "lbound") and e.args and isinstance(e.args[0], A.Var):
            arrname = e.args[0].name
            if arrname in self.fcmp_array_params:
                if name == "dim":
                    return f"float(len({arrname}))"
                raise CodegenError(
                    f"{name}({arrname}): bounds are unknown for a PROC FCMP array parameter "
                    f"(passed by value, with no bounds info) -- use DIM() instead"
                )
            arrstmt = self.current_arrays.get(arrname)
            if arrstmt is not None:
                dim_arg = None
                if len(e.args) >= 2:
                    if not isinstance(e.args[1], A.Num):
                        raise CodegenError(f"{name}(): dimension-number argument must be a constant")
                    dim_arg = int(e.args[1].value)
                if arrstmt.dims is not None:
                    if dim_arg is None:
                        if name == "dim":
                            return repr(float(arrstmt.dim))
                        raise CodegenError(
                            f"{name}({arrname}) needs an explicit dimension number for "
                            f"multi-dimensional array {arrname!r}, e.g. {name}({arrname}, 1)"
                        )
                    if not (1 <= dim_arg <= len(arrstmt.dims)):
                        raise CodegenError(f"array {arrname!r} has no dimension {dim_arg}")
                    size, lo = arrstmt.dims[dim_arg - 1]
                    if name == "lbound":
                        return repr(float(lo))
                    if name == "hbound":
                        return repr(float(lo + size - 1))
                    return repr(float(size))
                # Dynamic arrays (_NUMERIC_, _CHARACTER_, _ALL_) have runtime length
                _auto_kws = ("_numeric_", "_character_", "_char_", "_all_")
                if any(e in _auto_kws for e in arrstmt.elements):
                    if name == "lbound":
                        return "1.0"
                    return f"float(len(_ARR_{arrname}))"
                if name == "lbound":
                    return repr(float(arrstmt.lo_bound))
                if name == "hbound":
                    return repr(float(arrstmt.lo_bound + arrstmt.dim - 1))
                return repr(float(arrstmt.dim))
        if name in self.fcmp_functions:
            if self.fcmp_outargs.get(name):
                raise CodegenError(
                    f"PROC FCMP subroutine {name!r} has OUTARGS and must be invoked via "
                    f"CALL {name}(...), not used as an expression"
                )
            args_code = self._fcmp_call_args_code(name, e.args, varmap)
            return f"_fcmp_{name}({args_code})"

        # INPUTN() requires an informat at runtime that may not exist; keep
        # the compile-time error.
        if name == "inputn":
            raise CodegenError(
                "INPUTN() is not supported in DATA-step expressions: "
                "this compiler has no persistent informat/format registry"
            )
        if name == "symget":
            # SYMGET(name): return value of macro variable as a string
            if e.args:
                return f"_r.sas_text(_MACRO_SESSION.get_var(str(_r.sas_text({self.gen_expr(e.args[0], varmap)})).strip().lower()))"
            return "''"
        if name == "translate" and len(e.args) == 2 and isinstance(e.args[1], A.BinOp):
            keyword = e.args[1]
            if keyword.op == "=" and isinstance(keyword.left, A.Var) and keyword.left.name.lower() == "table":
                source_code = self.gen_expr(e.args[0], varmap)
                return f"_r.translate({source_code}, table={self.gen_expr(keyword.right, varmap)})"
        if name == "vname":
            # VNAME(var) → the name of the variable as a string literal
            if e.args:
                arg = e.args[0]
                if isinstance(arg, A.Var):
                    return repr(arg.name)
                if isinstance(arg, A.ArrayRef):
                    # vname(arr{i}) → runtime lookup from array elements list
                    arr = self.current_arrays.get(arg.name.lower())
                    if arr and arr.elements:
                        elems = arr.elements
                        idx_code = self.gen_expr(arg.index, varmap) if arg.index else "1"
                        lo = arr.lo_bound
                        return f"[{', '.join(repr(e2) for e2 in elems)}][int({idx_code}) - {lo}]"
            return repr("")
        if name == "vtype":
            # VTYPE(var) → 'N' for numeric, 'C' for character
            if e.args:
                arg = e.args[0]
                if isinstance(arg, A.Var):
                    # Check compile-time char_vars set (exposed from DATA step context)
                    return f"('C' if isinstance(pdv.get({arg.name!r}, _r.MISSING), str) else 'N')"
            return "'N'"
        if name == "vlabel":
            # VLABEL(var) → the label of the variable, or the variable name if no label
            if e.args:
                arg = e.args[0]
                if isinstance(arg, A.Var):
                    return f"_var_lbl_meta.get({arg.name!r}, {arg.name!r})"
            return repr("")
        if name == "vvalue":
            # VVALUE(var) → formatted string value of the variable
            if e.args:
                arg = e.args[0]
                if isinstance(arg, A.Var):
                    vn = arg.name
                    fmt = self._step_var_formats.get(vn.lower(), "")
                    if fmt:
                        return (f"(_r.sas_str(pdv.get({vn!r}, _r.MISSING)) if isinstance(pdv.get({vn!r}, _r.MISSING), str) else "
                                f"_r.sas_str(_r.put(pdv.get({vn!r}, _r.MISSING), {fmt!r})))")
                    return (f"(_r.sas_str(pdv.get({vn!r}, _r.MISSING)) if isinstance(pdv.get({vn!r}, _r.MISSING), str) else "
                            f"_r._sas_num_fmt(pdv.get({vn!r}, _r.MISSING)))")
                if isinstance(arg, A.ArrayRef):
                    arr = self.current_arrays.get(arg.name.lower())
                    if arr and arr.elements:
                        elems = arr.elements
                        idx_code = self.gen_expr(arg.index, varmap) if arg.index else "1"
                        lo = arr.lo_bound
                        vn_expr = f"[{', '.join(repr(e2) for e2 in elems)}][int({idx_code}) - {lo}]"
                        return (f"(_r.sas_str(pdv.get({vn_expr}, _r.MISSING)) if isinstance(pdv.get({vn_expr}, _r.MISSING), str) else "
                                f"_r._sas_num_fmt(pdv.get({vn_expr}, _r.MISSING)))")
            return repr("")
        if name in ("vlength", "vsize"):
            # VLENGTH(var) → storage length in bytes: 8 for numeric, declared length for char
            if e.args:
                arg = e.args[0]
                if isinstance(arg, A.Var):
                    var_len = self._step_var_formats.get(arg.name.lower())  # not ideal but skip for now
                    return f"(len(pdv.get({arg.name!r}, '')) if isinstance(pdv.get({arg.name!r}, _r.MISSING), str) else 8)"
            return "8"
        if name in _FUNC_ARITY:
            # Every supported function is bounded by the same table, so a call
            # the runtime cannot accept is reported here, with the line and the
            # offending statement, instead of raising a TypeError from
            # generated code once per row of a running program.
            lo, hi = _FUNC_ARITY[name]
            given = len(e.args)
            if given < lo or (hi is not None and given > hi):
                wanted = f"at least {lo}" if hi is None else (
                    f"{lo}" if lo == hi else f"{lo} to {hi}"
                )
                raise self._source_error(
                    f"{name.upper()}() takes {wanted} argument"
                    f"{'' if wanted == '1' else 's'}; got {given}",
                    getattr(e, "pos", None),
                )

        if name == "pi":
            return "_r.pi_()"
        # Expand array[*] wildcard arguments: sum(of c[*]) → all elements of array c
        expanded_args = []
        for a in e.args:
            if (isinstance(a, A.ArrayRef)
                    and isinstance(a.index, A.Var) and a.index.name == "*"):
                arr = self.current_arrays.get(a.name.lower())
                if arr is not None:
                    expanded_args.extend(A.Var(elt) for elt in arr.elements)
                else:
                    expanded_args.append(a)
            else:
                expanded_args.append(a)
        args_code = ", ".join(self.gen_expr(a, varmap) for a in expanded_args)
        if name in ("nlobs", "nobs"):
            # NLOBS('dataset')/NOBS('dataset'): number of observations in a dataset
            # Reconstruct dataset name from args (handles both 'work.sample' and work.sample forms)
            if e.args:
                # Unquoted libref.table: Var('work'), Missing(), Var('table')
                if len(e.args) >= 3 and isinstance(e.args[0], A.Var) and isinstance(e.args[2], A.Var):
                    ds_name = f"{e.args[0].name}.{e.args[2].name}".lower()
                    flat_name = ds_name.replace(".", "_").replace("work_", "")
                elif len(e.args) == 1 and isinstance(e.args[0], A.Str):
                    ds_name = e.args[0].value.lower()
                    flat_name = ds_name.replace(".", "_").replace("work_", "")
                elif len(e.args) == 1 and isinstance(e.args[0], A.Var):
                    flat_name = e.args[0].name.lower()
                else:
                    return "_r.MISSING"
                return f"float(len(_DS.get({flat_name!r}, _DS.get({flat_name.replace('work_', '')!r}, pd.DataFrame()))))"
            return "_r.MISSING"
        # PUTN / PUTC are PUT with explicit numeric/char typing
        if name in ("putn", "putc"):
            return f"_r.put({args_code})"
        if name in _FUNC_MAP:
            return f"_r.{_FUNC_MAP[name]}({args_code})"
        if name in _DIRECT_FUNCS:
            return f"_r.{name}({args_code})"
        return f"_r.unsupported({name!r}, {args_code})"

    def _input_var_names(self, set_stmt, merge_stmt, update_stmt, input_stmt) -> set:
        """Names supplied by an incoming SET/MERGE/UPDATE/INPUT row.

        These arrive via ``pdv.update(_row)`` on every iteration, so the
        per-row program-variable re-init must leave them alone.
        """
        names: set = set()
        for stmt in (set_stmt, merge_stmt, update_stmt):
            if stmt is None:
                continue
            for _name, _opts, db in getattr(stmt, "datasets", []) or []:
                info = db if isinstance(db, dict) else {}
                cols = info.get("columns")
                if cols:
                    names.update(cols)
        if input_stmt is not None:
            items = getattr(input_stmt, "items", None)
            if items:
                for item in items:
                    if isinstance(item, (list, tuple)) and item:
                        names.add(item[0])
                    elif isinstance(item, str):
                        names.add(item)
            elif getattr(input_stmt, "vars", None):
                for n, _is_char in input_stmt.vars:
                    names.add(n)
        return names

    def _is_static_char_expr(self, e: A.Expr) -> bool:
        if isinstance(e, A.Str):
            return True
        if isinstance(e, A.BinOp) and e.op == "||":
            return True
        if isinstance(e, A.Call) and (e.name.lower() in CHAR_FUNCS or e.name.lower() in self.fcmp_char_functions):
            return True
        return False

    # ---------------- statements ----------------
    def gen_stmt(self, s):
        if isinstance(s, A.Assign):
            self._gen_assign(s)
        elif isinstance(s, A.If):
            self._gen_if(s)
        elif isinstance(s, A.SelectStmt):
            self._gen_select(s)
        elif isinstance(s, A.DoBlock):
            self._gen_do(s)
        elif isinstance(s, A.Output):
            self._gen_output(s)
        elif isinstance(s, A.PutStmt):
            self._gen_put(s)
        elif isinstance(s, A.CallStmt):
            self._gen_call_stmt(s)
        elif isinstance(s, A.DeleteStmt):
            self.w("raise _r._RowDelete()")
        elif isinstance(s, A.ReturnStmt):
            self.w("raise _r._RowReturn()")
        elif isinstance(s, A.FcmpReturnStmt):
            self.w(f"pdv['__ret__'] = {self.gen_expr(s.expr)}")
            self.w("raise _r._RowReturn()")
        elif isinstance(s, A.StopStmt):
            self.w("raise _r._DataStop()")
        elif isinstance(s, A.AbortStmt):
            msg = f": {s.message}" if s.message else ""
            self.w(f"raise RuntimeError('DATA step ABORT{msg}')")
        elif isinstance(s, A.LeaveStmt):
            if not self.loop_stack:
                raise CodegenError("LEAVE outside a DO loop")
            self.w("break")
        elif isinstance(s, A.ContinueStmt):
            self._gen_continue()
        elif isinstance(s, A.ExprStmt):
            if isinstance(s.expr, A.HashMethodCall) and s.expr.method.lower() == "output":
                self._gen_hash_output(s.expr)
            else:
                self.w(self.gen_expr(s.expr))
        elif isinstance(s, A.DeclareHashStmt):
            self._gen_declare_hash(s)
        elif isinstance(s, A.DeclareHiterStmt):
            self.w(f"_hashes[{s.itername!r}] = _r.SasHIter(_hashes.get({s.hashname!r}))")
        elif isinstance(s, A.FileStmt):
            self._gen_file(s)
        elif isinstance(s, (A.MergeStmt, A.UpdateStmt, A.WhereStmt, A.InputStmt,
                              A.InfileStmt, A.DatalinesStmt)):
            raise CodegenError(
                f"{type(s).__name__} may only appear at the top level of a DATA step, "
                "not nested inside IF/DO"
            )
        elif isinstance(s, A.SetStmt):
            self._gen_nested_set(s)
        elif isinstance(s, (A.ArrayStmt, A.RetainStmt, A.DropStmt, A.KeepStmt,
                             A.RenameStmt, A.LengthStmt, A.FormatStmt, A.InformatStmt,
                             A.LabelStmt, A.AttribStmt, A.ByStmt)):
            pass  # declarative; only meaningful at top level, already handled there
        elif isinstance(s, A.GotoStmt):
            self.w(f"raise _r._GotoLabel({s.label!r})")
        elif isinstance(s, A.LinkStmt):
            # LINK: call the labeled section as a "subroutine" using exceptions.
            # _run_label_section is defined per-DATA-step and handles _LinkReturn.
            self.w(f"_r._link_call(_label_sections, {s.label!r}, pdv)")
        elif isinstance(s, A.CodeLabel):
            # Labels are handled in the DATA step loop via _label_sections dict;
            # at the point of declaration they're a no-op.
            pass
        else:
            raise CodegenError(f"cannot generate statement for {s!r}")

    def _gen_goto_link_body(self, body: list):
        """Generate a DATA step body that contains GOTO/LINK/CodeLabel nodes.
        Splits the body at CodeLabel boundaries into sections and runs them
        through a state-machine dispatcher that handles GOTO jumps."""
        # Split body at CodeLabel boundaries.
        # sections = [("__start__", [stmt, ...]), ("label1", [stmt, ...]), ...]
        sections = []
        cur_name = "__start__"
        cur_stmts: list = []
        for s in body:
            if isinstance(s, A.CodeLabel):
                sections.append((cur_name, cur_stmts))
                cur_name = s.name
                cur_stmts = []
            else:
                cur_stmts.append(s)
        sections.append((cur_name, cur_stmts))

        section_names = [n for n, _ in sections]
        # Build a "next section" map (fall-through order)
        next_section = {section_names[i]: section_names[i + 1] for i in range(len(section_names) - 1)}
        next_section[section_names[-1]] = "__done__"

        # Emit each section as a local function
        for sname, sstmts in sections:
            func_name = f"_sas_sec_{sname}"
            self.w(f"def {func_name}(pdv):")
            self.indent += 1
            if sstmts:
                for st in sstmts:
                    self.gen_stmt(st)
            else:
                self.w("pass")
            self.indent -= 1

        # Build dicts for the dispatcher
        sec_fn_dict = "{" + ", ".join(f"{n!r}: _sas_sec_{n}" for n in section_names) + "}"
        sec_next_dict = "{" + ", ".join(f"{n!r}: {v!r}" for n, v in next_section.items()) + "}"
        self.w(f"_label_sections = {sec_fn_dict}")
        self.w(f"_sec_next = {sec_next_dict}")
        self.w("_sas_pc = '__start__'")
        self.w("_sas_delete = _sas_stop = False")
        self.w("while _sas_pc not in (None, '__done__'):")
        self.indent += 1
        self.w("_sas_fn = _label_sections.get(_sas_pc)")
        self.w("_sas_fallthrough = _sec_next.get(_sas_pc, '__done__')")
        self.w("try:")
        self.indent += 1
        self.w("if _sas_fn: _sas_fn(pdv)")
        self.w("_sas_pc = _sas_fallthrough")
        self.indent -= 1
        self.w("except _r._GotoLabel as _sas_g:")
        self.indent += 1
        self.w("_sas_pc = _sas_g.label")
        self.indent -= 1
        self.w("except _r._RowReturn:")
        self.indent += 1
        self.w("break")
        self.indent -= 1
        self.w("except _r._RowDelete:")
        self.indent += 1
        self.w("_sas_delete = True")
        self.w("break")
        self.indent -= 1
        self.w("except _r._DataStop:")
        self.indent += 1
        self.w("_sas_stop = True")
        self.w("break")
        self.indent -= 1
        self.indent -= 1  # end while
        self.w("if _sas_delete: continue")
        self.w("if _sas_stop: break")

    def _gen_declare_hash(self, s: A.DeclareHashStmt):
        ds_arg = None
        multi = False
        for (argname, expr) in s.args:
            if (argname or "").lower() == "dataset":
                if not isinstance(expr, A.Str):
                    raise CodegenError("declare hash: dataset: expects a string literal")
                ds_arg = normalize_dsname(expr.value)
            elif (argname or "").lower() == "multidata":
                multi = isinstance(expr, A.Str) and expr.value.lower().startswith("y")
        if ds_arg:
            self.w(f"_hashes[{s.hashname!r}] = _r.SasHash(_DS.get({ds_arg!r}), multi={multi!r})")
        else:
            self.w(f"_hashes[{s.hashname!r}] = _r.SasHash(multi={multi!r})")

    def _gen_assign(self, s: A.Assign):
        expr_code = self.gen_expr(s.expr)
        if isinstance(s.target, A.Var):
            self.w(f"pdv[{s.target.name!r}] = {expr_code}")
        elif isinstance(s.target, A.ArrayRef):
            if s.target.name in self.fcmp_array_params:
                idx_code = self._fcmp_array_index_code(s.target.name, s.target.indices, s.target.index, "pdv")
                self.w(f"{s.target.name}[int({idx_code})-1] = {expr_code}")
            else:
                idx = self._arr_offset_expr(s.target.name, s.target.indices if s.target.indices is not None else [s.target.index])
                self.w(f"pdv[_ARR_{s.target.name}[{idx}]] = {expr_code}")
        elif isinstance(s.target, A.Call) and s.target.name == "substr":
            # SUBSTR(var, pos [, len]) = rhs — substring replacement
            args = s.target.args
            if not args or not isinstance(args[0], A.Var):
                raise CodegenError("SUBSTR assignment: first argument must be a bare variable name")
            vname = args[0].name
            pos_code = self.gen_expr(args[1]) if len(args) > 1 else "1"
            rhs_code = expr_code
            if len(args) >= 3:
                len_code = self.gen_expr(args[2])
                self.w(f"pdv[{vname!r}] = _r.substr_assign_(pdv.get({vname!r}, ''), {pos_code}, {rhs_code}, {len_code})")
            else:
                self.w(f"pdv[{vname!r}] = _r.substr_assign_(pdv.get({vname!r}, ''), {pos_code}, {rhs_code})")
        else:
            raise CodegenError(f"invalid assignment target {s.target!r}")

    def _gen_if(self, s: A.If):
        self.w(f"if _r.truthy({self.gen_expr(s.cond)}):")
        self.indent += 1
        if s.then:
            for st in s.then:
                self.gen_stmt(st)
        else:
            self.w("pass")
        self.indent -= 1
        if s.orelse:
            self.w("else:")
            self.indent += 1
            for st in s.orelse:
                self.gen_stmt(st)
            self.indent -= 1

    def _gen_select(self, s: A.SelectStmt):
        selvar = None
        if s.select_expr is not None:
            selvar = self.newtmp("sel")
            self.w(f"{selvar} = {self.gen_expr(s.select_expr)}")
        first = True
        for (conds, body) in s.whens:
            if selvar is not None:
                tests = " or ".join(
                    f"_r.truthy(_r.eq({selvar}, {self.gen_expr(c)}))" for c in conds
                ) or "False"
            else:
                tests = " or ".join(
                    f"_r.truthy({self.gen_expr(c)})" for c in conds
                ) or "False"
            self.w(f"{'if' if first else 'elif'} {tests}:")
            first = False
            self.indent += 1
            if body:
                for st in body:
                    self.gen_stmt(st)
            else:
                self.w("pass")
            self.indent -= 1
        if s.otherwise:
            self.w("else:" if not first else "if True:")
            self.indent += 1
            for st in s.otherwise:
                self.gen_stmt(st)
            self.indent -= 1

    def _gen_continue(self):
        if not self.loop_stack:
            raise CodegenError("CONTINUE outside a DO loop")
        top = self.loop_stack[-1]
        kind = top["kind"]
        if kind == "iterative":
            self.w(f"{top['v']} = {top['v']} + {top['by']}")
            self.w("continue")
        elif kind == "until":
            self.w(f"if _r.truthy({top['cond']}):")
            self.indent += 1
            self.w("break")
            self.indent -= 1
            self.w("continue")
        else:
            self.w("continue")

    def _gen_do(self, s: A.DoBlock):
        if s.kind == "block":
            for st in s.body:
                self.gen_stmt(st)
            return
        if s.kind == "over":
            arrname = s.over_array
            arrstmt = self.current_arrays.get(arrname)
            if arrstmt is None:
                raise CodegenError(f"DO OVER {arrname}: no ARRAY statement declares {arrname!r}")
            v = self.newtmp("ov")
            idxkey = f"__ovidx_{v}__"
            self.hidden_vars.add(idxkey)
            _auto_kws2 = ("_numeric_", "_character_", "_char_", "_all_")
            _is_dyn = any(e in _auto_kws2 for e in arrstmt.elements)
            dim_expr = f"len(_ARR_{arrname})" if _is_dyn else str(arrstmt.dim)
            self.w(f"{v} = 0")
            self.w(f"while {v} < {dim_expr}:")
            self.indent += 1
            self.w(f"{v} = {v} + 1")
            self.w(f"pdv[{idxkey!r}] = float({v} + {arrstmt.lo_bound - 1})")
            # All known arrays of the same dimension are rewritten with the
            # implicit index too (parallel array idiom: do over x; y = x*2; end).
            same_dim_arrays = {
                nm for nm, arr in self.current_arrays.items()
                if nm != arrname and arr.dim == arrstmt.dim and arr.lo_bound == arrstmt.lo_bound
            }
            self.loop_stack.append({"kind": "over"})
            try:
                for st in s.body:
                    self.gen_stmt(_rewrite_stmt(st, arrname, idxkey, same_dim_arrays))
            finally:
                self.loop_stack.pop()
            self.indent -= 1
            return
        if s.kind == "iterative":
            if s.values is not None:
                # Discrete value list: DO i = 1, 2, 5;
                vals_code = ", ".join(self.gen_expr(val) for val in s.values)
                v = self.newtmp("v")
                self.w(f"for {v} in [{vals_code}]:")
                self.indent += 1
                self.w(f"pdv[{s.var!r}] = {v}")
                self.loop_stack.append({"kind": "iterative_list"})
                try:
                    for st in s.body:
                        self.gen_stmt(st)
                finally:
                    self.loop_stack.pop()
                self.indent -= 1
                return
            lo, hi, by, v = (self.newtmp(p) for p in ("lo", "hi", "by", "v"))
            self.w(f"{lo} = {self.gen_expr(s.start)}")
            self.w(f"{hi} = {self.gen_expr(s.stop)}")
            self.w(f"{by} = {self.gen_expr(s.by) if s.by else '1.0'}")
            self.w(f"{v} = {lo}")
            self.w(f"while ({by} > 0 and {v} <= {hi}) or ({by} < 0 and {v} >= {hi}):")
            self.indent += 1
            self.w(f"pdv[{s.var!r}] = {v}")
            # WHILE condition: check after updating pdv, before body
            if s.while_cond:
                while_cond_code = self.gen_expr(s.while_cond)
                self.w(f"if not _r.truthy({while_cond_code}): break")
            self.loop_stack.append({"kind": "iterative", "v": v, "by": by})
            try:
                for st in s.body:
                    self.gen_stmt(st)
            finally:
                self.loop_stack.pop()
            # UNTIL condition: check after body (before increment)
            if s.until_cond:
                until_post = self.gen_expr(s.until_cond)
                self.w(f"if _r.truthy({until_post}): break")
            self.w(f"{v} = {v} + {by}")
            self.indent -= 1
            # After the loop, SAS sets the index variable to the value that
            # failed the condition (one step past the last executed value).
            self.w(f"pdv[{s.var!r}] = {v}")
            return
        if s.kind == "while":
            self.w(f"while _r.truthy({self.gen_expr(s.cond)}):")
            self.indent += 1
            self.loop_stack.append({"kind": "while"})
            try:
                for st in s.body:
                    self.gen_stmt(st)
            finally:
                self.loop_stack.pop()
            self.indent -= 1
            return
        if s.kind == "until":
            cond_code = self.gen_expr(s.cond)
            self.w("while True:")
            self.indent += 1
            self.loop_stack.append({"kind": "until", "cond": cond_code})
            try:
                for st in s.body:
                    self.gen_stmt(st)
            finally:
                self.loop_stack.pop()
            self.w(f"if _r.truthy({cond_code}):")
            self.indent += 1
            self.w("break")
            self.indent -= 1
            self.indent -= 1
            return
        raise CodegenError(f"unknown DO kind {s.kind!r}")

    def _gen_output(self, s: A.Output):
        if s.dataset:
            self.w(f"_out_rows[{s.dataset!r}].append(dict(pdv))")
        else:
            self.w("for _dsname in _out_rows:")
            self.indent += 1
            self.w("_out_rows[_dsname].append(dict(pdv))")
            self.indent -= 1

    def _gen_file(self, s: A.FileStmt):
        if s.path.lower() in ("log", "print"):
            self.w("_put_target = None")
            mode = "log" if s.path.lower() == "log" else "listing"
            self.w(f"_put_mode = {mode!r}")
            return
        # Resolve fileref to actual path; fall back to raw name if not registered
        file_path = self.filerefs.get(s.path.lower(), s.path)
        self.w(f"if {file_path!r} not in _file_handles:")
        self.indent += 1
        mode = "a" if s.mod else "w"
        self.w(f"_file_handles[{file_path!r}] = open({file_path!r}, {mode!r})")
        self.indent -= 1
        self.w(f"_put_target = _file_handles[{file_path!r}]")
        self.w("_put_mode = 'file'")
        self.w(f"_put_sep = {(s.dlm or ' ')!r}")

    def _gen_put(self, s: A.PutStmt):
        formats = s.formats if s.formats is not None else [None] * len(s.args)
        separators = s.separators if s.separators is not None else [False] * len(s.args)
        if len(formats) != len(s.args) or len(separators) != len(s.args):
            raise CodegenError("PUT format/separator metadata does not match its value list")

        parts = []
        for expr, fmt in zip(s.args, formats):
            expr_code = self.gen_expr(expr)
            if fmt is not None:
                parts.append(f"_r.apply_format({expr_code}, {fmt!r})")
            elif isinstance(expr, A.Str):
                # Preserve the historic behavior of a quoted PUT literal:
                # emit it verbatim rather than routing it through a format or
                # treating an empty string as a missing value.
                # But still run gen_expr so LMV sentinels are resolved at runtime.
                parts.append(self.gen_expr(expr))
            else:
                # If this variable has an assigned FORMAT statement, apply it
                # (real SAS PUT uses the variable's current format when none
                # is given inline).
                var_name = None
                if isinstance(expr, A.Var):
                    var_name = expr.name.lower()
                elif isinstance(expr, A.ArrayRef):
                    var_name = expr.name.lower()
                var_fmt = self._step_var_formats.get(var_name) if var_name else None
                if var_fmt:
                    parts.append(f"_r.apply_format({expr_code}, {var_fmt!r})")
                else:
                    parts.append(f"_r.sas_str({expr_code})")

        no_space_after = tuple(
            i for i, separated in enumerate(separators) if separated and i < len(s.args) - 1
        )
        values = ", ".join(parts)
        self.w(f"_put_parts = [{values}]")
        self.w(f"_put_record = _r.put_join(_put_parts, _put_sep, {no_space_after!r})")
        self.w(
            f"_r.put_record(_put_record, _put_target, _put_mode, "
            f"hold={bool(s.hold)!r}, state=_put_state)"
        )

    def _source_error(self, message: str, pos: int | None = None) -> CodegenError:
        """Build a CodegenError with the same location shape as ParseError."""
        if pos is None or not isinstance(self.source, str):
            return CodegenError(message)
        pos = max(0, min(int(pos), len(self.source)))
        line = self.source.count("\n", 0, pos) + 1
        line_start = self.source.rfind("\n", 0, pos) + 1
        line_end = self.source.find("\n", pos)
        if line_end < 0:
            line_end = len(self.source)
        snippet = self.source[line_start:line_end].strip()
        col = pos - line_start + 1
        return CodegenError(
            f"line {line}, col {col}: {message}\n    {snippet}"
        )

    def _gen_call_stmt(self, s: A.CallStmt):
        name = s.name.lower()
        if name == "__sum__":
            target, expr = s.args
            expr_code = self.gen_expr(expr)
            if isinstance(target, A.Var):
                self.w(f"pdv[{target.name!r}] = _r.nomiss_sum(pdv.get({target.name!r}, 0.0), {expr_code})")
            elif isinstance(target, A.ArrayRef):
                if target.name in self.fcmp_array_params:
                    idx_code = self._fcmp_array_index_code(target.name, target.indices, target.index, "pdv")
                    self.w(f"_k = int({idx_code}) - 1")
                    self.w(f"{target.name}[_k] = _r.nomiss_sum({target.name}[_k], {expr_code})")
                else:
                    idx = self._arr_offset_expr(target.name, target.indices if target.indices is not None else [target.index])
                    self.w(f"_k = _ARR_{target.name}[{idx}]")
                    self.w(f"pdv[_k] = _r.nomiss_sum(pdv.get(_k, 0.0), {expr_code})")
            return
        if name == "symput":
            a0, a1 = s.args
            self.w(
                f"_r.call_symput({self.gen_expr(a0)}, {self.gen_expr(a1)}, "
                "macro_session=_MACRO_SESSION)"
            )
            return
        if name == "symputx":
            a0, a1 = s.args[0], s.args[1]
            self.w(
                f"_r.call_symput({self.gen_expr(a0)}, {self.gen_expr(a1)}, "
                "symputx=True, macro_session=_MACRO_SESSION)"
            )
            return
        if name == "symget":
            if len(s.args) != 2 or not isinstance(s.args[1], A.Var):
                raise CodegenError(
                    "CALL SYMGET requires a macro-variable name and a bare "
                    "DATA-step variable target"
                )
            a0, target = s.args
            self.w(
                f"_r.call_symget({self.gen_expr(a0)}, {target.name!r}, pdv, "
                "macro_session=_MACRO_SESSION)"
            )
            return
        if name == "missing":
            for a in s.args:
                if isinstance(a, A.Var):
                    # Char vars get '' (blank), numeric vars get MISSING
                    vname = a.name
                    self.w(f"pdv[{vname!r}] = ('' if isinstance(pdv.get({vname!r}, _r.MISSING), str) else _r.MISSING)")
            return
        if name in ("ranuni", "rannor", "normal", "ranexp"):
            # CALL RANUNI(seed, x) / CALL RANNOR(seed, x) —
            # stores a random number in the second argument.
            if len(s.args) >= 2 and isinstance(s.args[1], A.Var):
                fn = {"ranuni": "ranuni", "rannor": "rannor",
                      "normal": "normal", "ranexp": "ranexp"}[name]
                # When the seed is a numeric literal, seed the RNG first
                if isinstance(s.args[0], A.Num) and s.args[0].value != 0:
                    self.w(f"_r.streaminit_(int({s.args[0].value!r}))")
                self.w(f"pdv[{s.args[1].name!r}] = _r.{fn}()")
            return
        if name == "streaminit":
            # CALL STREAMINIT(seed) -- seeds the random number generator
            if s.args:
                self.w(f"_r.streaminit_({self.gen_expr(s.args[0])})")
            return
        if name in ("sortc", "sortn"):
            # CALL SORTC(var1, var2, ...) / CALL SORTN — sort array elements
            # Handle "of n1-n5" syntax: expand variable range
            args = s.args
            var_names: list = []
            i = 0
            while i < len(args):
                a = args[i]
                if isinstance(a, A.Var) and a.name.lower() == "of" and i + 1 < len(args):
                    # Next arg should be a BinOp('-', start, end) or array ref
                    nxt = args[i + 1]
                    if isinstance(nxt, A.BinOp) and nxt.op == "-" and isinstance(nxt.left, A.Var) and isinstance(nxt.right, A.Var):
                        # Expand n1-n5 range
                        expanded = _expand_varlist_range(nxt.left.name, nxt.right.name)
                        var_names.extend(expanded)
                        i += 2
                        continue
                    elif isinstance(nxt, A.Var):
                        var_names.append(nxt.name)
                        i += 2
                        continue
                elif isinstance(a, A.Var):
                    var_names.append(a.name)
                i += 1
            if var_names:
                is_char = name == "sortc"
                self.w(f"_sort_vals = [{', '.join('pdv.get(' + repr(n) + ', ' + ('\"\"' if is_char else '_r.MISSING') + ')' for n in var_names)}]")
                self.w(f"_sort_vals.sort(key=lambda x: (isinstance(x, float) and x != x, x))")
                for i, vn in enumerate(var_names):
                    self.w(f"pdv[{vn!r}] = _sort_vals[{i}]")
            return
        if name == "label":
            # CALL LABEL(var, label_target) — write variable label to a char var
            if len(s.args) == 2 and isinstance(s.args[0], A.Var) and isinstance(s.args[1], A.Var):
                varname = s.args[0].name.lower()
                # Look up label from step-local labels dict or _LBL catalog
                lbl = self._step_var_labels.get(varname, "")
                if lbl:
                    self.w(f"pdv[{s.args[1].name!r}] = {lbl!r}")
                else:
                    # Fall back to runtime LBL catalog
                    self.w(f"pdv[{s.args[1].name!r}] = _LBL.get(_dsname, {{}}).get({varname!r}, '')")
            return
        if name == "vname":
            # CALL VNAME(var, name_target) — write variable name to a char var
            if len(s.args) == 2 and isinstance(s.args[0], A.Var) and isinstance(s.args[1], A.Var):
                self.w(f"pdv[{s.args[1].name!r}] = {s.args[0].name!r}")
            return
        if name == "execute":
            a0 = s.args[0]
            self.w(f"_r.call_execute({self.gen_expr(a0)}, macro_session=_MACRO_SESSION)")
            return
        if name in ("ranbin", "rancau", "rangam", "ranpoi", "rantri"):
            # CALL RANBIN(seed, n, p, result) / CALL RANGAM(seed, shape, result) etc.
            # Store result in last arg.
            if len(s.args) >= 2 and isinstance(s.args[-1], A.Var):
                fn_map = {
                    "ranbin": "ranbin_", "rancau": "rancau_", "rangam": "rangam_",
                    "ranpoi": "ranpoi_", "rantri": "rantri_",
                }
                # args: seed, [params...], result_var — pass params (skip seed=args[0])
                param_args = s.args[1:-1]
                params_code = ", ".join(self.gen_expr(a) for a in param_args)
                result_var = s.args[-1].name
                self.w(f"pdv[{result_var!r}] = _r.{fn_map[name]}({params_code})")
            return
        if name == "prxparse":
            # CALL PRXPARSE(pattern, regex_id_var)
            if len(s.args) >= 2 and isinstance(s.args[1], A.Var):
                pat_code = self.gen_expr(s.args[0])
                id_var = s.args[1].name
                self.w(f"pdv[{id_var!r}] = _r.prxparse_({pat_code})")
            return
        if name == "prxfree":
            # CALL PRXFREE(regex_id) — no-op in our implementation
            return
        if name == "prxnext":
            # CALL PRXNEXT(re_id, start, stop, string, pos_var, len_var)
            if len(s.args) >= 6:
                re_id_code = self.gen_expr(s.args[0])
                start_code = self.gen_expr(s.args[1])
                stop_code = self.gen_expr(s.args[2])
                str_code = self.gen_expr(s.args[3])
                pos_var = s.args[4].name if isinstance(s.args[4], A.Var) else None
                len_var = s.args[5].name if isinstance(s.args[5], A.Var) else None
                if pos_var and len_var:
                    self.w(f"_prxnext_res = _r.prxnext_({re_id_code}, {start_code}, {stop_code}, {str_code})")
                    self.w(f"pdv[{pos_var!r}] = _prxnext_res[0]")
                    self.w(f"pdv[{len_var!r}] = _prxnext_res[1]")
                    # update start for iteration
                    if isinstance(s.args[1], A.Var):
                        self.w(f"pdv[{s.args[1].name!r}] = _prxnext_res[2]")
            return
        if name == "scan":
            # CALL SCAN(string, n, result_var [, delimiters])
            if len(s.args) >= 3 and isinstance(s.args[2], A.Var):
                str_code = self.gen_expr(s.args[0])
                n_code = self.gen_expr(s.args[1])
                result_var = s.args[2].name
                dlm_code = self.gen_expr(s.args[3]) if len(s.args) >= 4 else "''"
                self.w(f"pdv[{result_var!r}] = _r.scan_({str_code}, {n_code}, {dlm_code})")
            return
        if name == "input":
            # CALL INPUT(string, format, result_var) — read a value using an informat
            if len(s.args) >= 3 and isinstance(s.args[2], A.Var):
                str_code = self.gen_expr(s.args[0])
                fmt_code = self.gen_expr(s.args[1])
                result_var = s.args[2].name
                self.w(f"pdv[{result_var!r}] = _r.input_({str_code}, {fmt_code})")
            return
        if name == "cats":
            # CALL CATS(result_var, str1, str2, ...) — concatenate stripping blanks
            if len(s.args) >= 1 and isinstance(s.args[0], A.Var):
                result_var = s.args[0].name
                parts = ", ".join(self.gen_expr(a) for a in s.args[1:])
                self.w(f"pdv[{result_var!r}] = _r.cats_({parts})")
            return
        if name == "tanh":
            # CALL TANH(x, result_var) — store hyperbolic tangent
            if len(s.args) >= 2 and isinstance(s.args[1], A.Var):
                x_code = self.gen_expr(s.args[0])
                result_var = s.args[1].name
                self.w(f"import math as _math")
                self.w(f"pdv[{result_var!r}] = _math.tanh({x_code})")
            return
        if name in self.fcmp_functions:
            args_code = self._fcmp_call_args_code(name, s.args, "pdv")
            outarg_positions = self.fcmp_outargs.get(name)
            if not outarg_positions:
                self.w(f"_fcmp_{name}({args_code})")
                return
            call_site_names = []
            for pos, oname in outarg_positions:
                arg = s.args[pos] if pos < len(s.args) else None
                if not isinstance(arg, A.Var):
                    raise CodegenError(
                        f"call to {name}(): argument {pos + 1} corresponds to OUTARGS "
                        f"parameter {oname!r} and must be a bare variable name -- PROC "
                        f"FCMP OUTARGS parameters are pass-by-reference and only accept "
                        f"a bare variable at the call site"
                    )
                call_site_names.append(arg.name)
            self.w(f"_ret_tuple = _fcmp_{name}({args_code})")
            for i, call_site_name in enumerate(call_site_names, start=1):
                self.w(f"pdv[{call_site_name!r}] = _ret_tuple[{i}]")
            return
        raise self._source_error(
            f"unsupported CALL routine {name.upper()}; "
            f"CALL {name.upper()}(...) is not supported",
            getattr(s, "pos", None),
        )

    # ---------------- DATA step ----------------
    def _gen_macro_put_step(self, stmt: A.MacroPutStep) -> str:
        self.step_idx += 1
        fname = f"_step_{self.step_idx}"
        self.w(f"def {fname}():")
        self.indent += 1
        self.w(f"print(_MACRO_SESSION.expand_vars({stmt.raw_text!r}, ds=_DS))")
        self.indent -= 1
        return fname

    def gen_title_step(self, stmt: A.TitleStmt) -> str:
        self.step_idx += 1
        fname = f"_step_{self.step_idx}"
        self.w(f"def {fname}():")
        self.indent += 1
        var = "_FOOTNOTES" if stmt.kind == "footnote" else "_TITLES"
        slot = stmt.number - 1
        # Setting slot n clears every slot numbered higher than n first,
        # matching real SAS -- a bare TITLE;/FOOTNOTE; (slot 0, blank
        # text) therefore clears all of them.
        self.w(f"for _i in range({slot}, 10): {var}[_i] = ''")
        self.w(f"{var}[{slot}] = {stmt.text!r}")
        self.indent -= 1
        return fname

    def gen_ods_step(self, stmt: A.OdsStmt) -> str:
        self.step_idx += 1
        fname = f"_step_{self.step_idx}"
        self.w(f"def {fname}():")
        self.indent += 1
        if stmt.action == "open":
            self.w(f"_r.ods_{stmt.destination}_open({stmt.path!r})")
        else:
            self.w(f"_r.ods_{stmt.destination}_close()")
        self.indent -= 1
        return fname

    def _gen_noop_step(self) -> str:
        self.step_idx += 1
        fname = f"_step_{self.step_idx}"
        self.w(f"def {fname}():")
        self.indent += 1
        self.w("pass")
        self.indent -= 1
        return fname

    def gen_libname_step(self, stmt: A.LibnameStmt) -> str:
        self.step_idx += 1
        fname = f"_step_{self.step_idx}"
        self.w(f"def {fname}():")
        self.indent += 1
        if stmt.conn is not None:
            self.w(f"_r.libname({stmt.libref!r}, {stmt.conn!r})")
            self.db_libs[stmt.libref] = stmt.conn
        else:
            self.w(f"_r.libname_clear({stmt.libref!r})")
            self.db_libs.pop(stmt.libref, None)
        self.indent -= 1
        return fname

    def gen_data_step(self, ds: A.DataStep) -> str:
        self.step_idx += 1
        fname = f"_step_{self.step_idx}"

        set_stmt = merge_stmt = update_stmt = by_stmt = input_stmt = datalines_stmt = None
        infile_stmt = None
        arrays: dict[str, A.ArrayStmt] = {}
        retains: list = []
        drops: set = set()
        keeps: set = set()
        renames: dict = {}  # {old_name: new_name} from RENAME statement
        lengths: dict = {}
        formats: dict = {}
        labels: dict = {}
        informats: dict = {}  # from INFORMAT statement
        body = []

        for s in ds.statements:
            if isinstance(s, A.SetStmt) and set_stmt is None and merge_stmt is None and update_stmt is None:
                set_stmt = s
            elif isinstance(s, A.MergeStmt) and merge_stmt is None and update_stmt is None:
                merge_stmt = s
            elif isinstance(s, A.UpdateStmt) and update_stmt is None and merge_stmt is None:
                update_stmt = s
            elif isinstance(s, A.ByStmt) and by_stmt is None:
                by_stmt = s
            elif isinstance(s, A.ArrayStmt):
                arrays[s.name] = s
            elif isinstance(s, A.RetainStmt):
                retains.extend(s.entries)
            elif isinstance(s, A.RenameStmt):
                renames.update(dict(s.pairs))
            elif isinstance(s, A.DropStmt):
                drops.update(s.vars)
            elif isinstance(s, A.KeepStmt):
                keeps.update(s.vars)
            elif isinstance(s, A.LengthStmt):
                for (n, is_char, ln) in s.entries:
                    lengths[n] = (is_char, ln)
            elif isinstance(s, A.FormatStmt):
                formats.update(dict(s.entries))
            elif isinstance(s, A.InformatStmt):
                informats.update(dict(s.entries))
            elif isinstance(s, A.LabelStmt):
                labels.update(dict(s.entries))
            elif isinstance(s, A.AttribStmt):
                for varname, attrs in s.entries:
                    if "label" in attrs:
                        labels[varname] = attrs["label"]
                    if "format" in attrs:
                        formats[varname] = attrs["format"]
                    if "length" in attrs:
                        ln = attrs["length"]
                        is_char = ln.startswith("$")
                        try:
                            lval = int(ln.lstrip("$"))
                        except ValueError:
                            lval = 8
                        lengths[varname] = (is_char, lval)
            elif isinstance(s, A.InputStmt) and input_stmt is None:
                input_stmt = s
            elif isinstance(s, A.InfileStmt) and infile_stmt is None:
                infile_stmt = s
            elif isinstance(s, A.DatalinesStmt) and datalines_stmt is None:
                datalines_stmt = s
            elif isinstance(s, A.WhereStmt):
                body.append(A.If(cond=A.UnaryOp("not", s.cond), then=[A.DeleteStmt()], orelse=[]))
            else:
                body.append(s)

        # Expose per-variable formats and labels to _gen_put and CALL LABEL
        self._step_var_formats = formats
        self._step_var_labels = labels

        char_vars = set()
        for n, (is_char, _) in lengths.items():
            if is_char:
                char_vars.add(n)
        _auto_arr_kws = frozenset(("_numeric_", "_character_", "_char_", "_all_"))
        for arrstmt in arrays.values():
            if arrstmt.is_char:
                char_vars.update(e for e in arrstmt.elements if e not in _auto_arr_kws)
        for (n, val) in retains:
            if isinstance(val, str):
                char_vars.add(n)
        for s in walk_stmts(ds.statements):
            if isinstance(s, A.Assign) and isinstance(s.target, A.Var):
                if self._is_static_char_expr(s.expr):
                    char_vars.add(s.target.name)

        # Names with an explicit *numeric* static declaration: a live
        # SET/MERGE/UPDATE source's object dtype must not override these
        # (see seed_char_defaults below).
        declared_numeric = set()
        for n, (is_char, _) in lengths.items():
            if not is_char:
                declared_numeric.add(n)
        for arrstmt in arrays.values():
            if not arrstmt.is_char:
                declared_numeric.update(e for e in arrstmt.elements if e not in _auto_arr_kws)

        has_explicit_output = any(isinstance(s, A.Output) for s in walk_stmts(ds.statements))
        # Keep the compiler's existing per-dataset FORMAT/LABEL metadata
        # alive across ordinary SET/MERGE/UPDATE copies.  PROC VAR relies on
        # these maps to report attributes that were not overridden, and SAS
        # users reasonably expect a plain DATA-step copy to retain them.
        metadata_sources: list[str] = []
        if set_stmt is not None:
            metadata_sources.extend(name for name, _opts, _db in set_stmt.datasets)
        if merge_stmt is not None:
            metadata_sources.extend(name for name, _opts, _db in merge_stmt.datasets)
        if update_stmt is not None:
            metadata_sources.extend(name for name, _opts, _db in update_stmt.datasets)
        self.current_arrays = arrays
        self.hidden_vars = set()
        self.loop_stack = []

        self.w(f"def {fname}():")
        self.indent += 1
        self.w("_lag = _r.new_lag_state()")
        self.w("_hashes = {}")
        self.w("_put_target = None")
        self.w("_put_mode = 'log'")
        self.w("_put_sep = ' '")
        self.w("_put_state = {}")
        self.w("_file_handles = {}")
        self.w("pdv = {}")
        # Emit compile-time labels so VLABEL() can reference _var_lbl_meta
        # inside the DATA step loop (must be initialized before first use)
        if labels:
            self.w(f"_var_lbl_meta = {dict(labels)!r}")
        else:
            self.w("_var_lbl_meta = {}")
        # Seed PDV in SAS declaration order: INPUT vars first (preserving their
        # declaration order so PROC PRINT columns match the INPUT statement),
        # then remaining character variables.
        _input_vars_ordered: list[tuple[str, bool]] = []
        if input_stmt is not None:
            items = getattr(input_stmt, "items", None)
            if items:
                for item in items:
                    # column-controlled items: ("var", name, is_char, ...)
                    # pointer/newline items: ("ptr_abs", n) / ("newline",) etc.
                    if isinstance(item, (list, tuple)) and len(item) >= 2 and item[0] == "var":
                        n = item[1]
                        _input_vars_ordered.append((n, n in char_vars))
            elif getattr(input_stmt, "vars", None):
                for n, is_c in input_stmt.vars:
                    _input_vars_ordered.append((n, is_c))
        _input_var_set = {n for n, _ in _input_vars_ordered}
        for n, is_c in _input_vars_ordered:
            self.w(f"pdv[{n!r}] = {repr('') if is_c else '_r.MISSING'}")
        # Collect body-assigned variables in code order (char and numeric).
        # DoBlock iteration vars come before their body, mirroring SAS PDV order.
        def _collect_body_vars(stmts, _seen, _order):
            for _s in stmts:
                if isinstance(_s, A.DoBlock):
                    if _s.var and _s.var not in _seen:
                        _seen.add(_s.var)
                        _order.append(_s.var)
                    _collect_body_vars(_s.body, _seen, _order)
                elif isinstance(_s, A.Assign) and isinstance(_s.target, A.Var):
                    _n = _s.target.name
                    if _n not in _seen:
                        _order.append(_n)
                        _seen.add(_n)
                elif hasattr(_s, 'body') and isinstance(getattr(_s, 'body', None), list):
                    _collect_body_vars(_s.body, _seen, _order)
                elif hasattr(_s, 'then'):
                    _collect_body_vars(getattr(_s, 'then', []), _seen, _order)
                    _collect_body_vars(getattr(_s, 'orelse', []), _seen, _order)
        _body_assign_order: list[str] = []
        _body_assign_seen: set[str] = set()
        _collect_body_vars(ds.statements, _body_assign_seen, _body_assign_order)
        # Seed PDV from body assignments in code order (mixing char and numeric)
        # so PROC PRINT columns appear in the same order as in the DATA step.
        # Only do this when there is no SET/MERGE/UPDATE source: with a source,
        # source columns arrive first via pdv.update(_row) and must precede any
        # body-computed vars; char vars still get seeded first to match SAS.
        _has_source = set_stmt is not None or merge_stmt is not None or update_stmt is not None
        _char_no_input = char_vars - _input_var_set
        _arrays_set = set(arrays)
        _retains_set = {n for n, _ in retains}
        if not _has_source:
            # Seed all body vars in declaration order (char '' or numeric MISSING)
            _body_seen_set: set[str] = set()
            for v in _body_assign_order:
                if v in _input_var_set or v in _arrays_set or v in _retains_set:
                    continue
                _body_seen_set.add(v)
                if v in _char_no_input:
                    self.w(f"pdv[{v!r}] = ''")
                else:
                    self.w(f"pdv[{v!r}] = _r.MISSING")
            # Remaining char vars (from LENGTH/ATTRIB/ARRAY, not in body order)
            for v in sorted(_char_no_input - _body_seen_set):
                self.w(f"pdv[{v!r}] = ''")
        else:
            # With a source, only seed char vars (source cols come via update)
            for v in [v for v in _body_assign_order if v in _char_no_input]:
                self.w(f"pdv[{v!r}] = ''")
            for v in sorted(_char_no_input - {v for v in _body_assign_order if v in _char_no_input}):
                self.w(f"pdv[{v!r}] = ''")
        for name, arrstmt in arrays.items():
            if arrstmt.is_temporary:
                continue
            for elt, val in zip(arrstmt.elements, arrstmt.init_values):
                lit = repr(val) if isinstance(val, str) else repr(float(val))
                self.w(f"pdv[{elt!r}] = {lit}")
        for (n, val) in retains:
            if val is not None:
                lit = repr(val) if isinstance(val, str) else repr(float(val))
                self.w(f"pdv[{n!r}] = {lit}")
        for name, arrstmt in arrays.items():
            # Expand _NUMERIC_, _CHARACTER_, _ALL_ special element lists
            raw_elts = arrstmt.elements
            if any(e in ("_numeric_", "_character_", "_all_", "_char_") for e in raw_elts):
                # Build runtime expansion after PDV is seeded
                exprs = []
                for e in raw_elts:
                    if e == "_numeric_":
                        exprs.append(
                            "[k for k in pdv if not isinstance(pdv[k], str) "
                            "and k not in ('_n_','_error_','_iorc_','_infile_')]"
                        )
                    elif e in ("_character_", "_char_"):
                        exprs.append(
                            "[k for k in pdv if isinstance(pdv[k], str)]"
                        )
                    elif e == "_all_":
                        exprs.append(
                            "[k for k in pdv if k not in ('_n_','_error_','_iorc_','_infile_')]"
                        )
                    else:
                        exprs.append(f"[{e!r}]")
                combined = " + ".join(exprs)
                self.w(f"_ARR_{name} = {combined}")
            else:
                elts = ", ".join(repr(x) for x in raw_elts)
                self.w(f"_ARR_{name} = [{elts}]")

        out_init = ", ".join(f"{name!r}: []" for name, _, _ in ds.outputs)
        self.w(f"_out_rows = {{{out_init}}}")
        self.w("_r._DS_CTX[0] = _DS")
        self.w("_r._LBL_CTX[0] = _LBL")

        by_vars = [v for v, _ in (by_stmt.vars if by_stmt else [])]
        char_skip = char_vars | declared_numeric
        set_end_var = None  # END= variable name from SET statement
        if merge_stmt is not None:
            self.w("_m_sources = []")
            for (name, opts, db_info) in merge_stmt.datasets:
                dfcode = self._gen_ds_opts_expr(name, opts, db_info)
                inflag = opts.get("in_flag")
                inflag_lit = repr(inflag) if inflag else "None"
                self.w(f"_m_sources.append(({name!r}, {dfcode}, {inflag_lit}))")
            if by_vars:
                byvars_lit = ", ".join(repr(v) for v in by_vars)
                self.w(f"_r.seed_merge_pdv(pdv, {char_skip!r}, [{byvars_lit}], *[_s for _, _s, _f in _m_sources])")
                self.w(f"_iter = _r.iter_merge_by(_m_sources, [{byvars_lit}])")
            else:
                self.w(f"_r.seed_char_defaults(pdv, {char_skip!r}, *[_s for _, _s, _f in _m_sources])")
                self.w("_iter = _r.iter_merge_positional([_s for _, _s, _f in _m_sources])")
        elif update_stmt is not None:
            self.w("_m_sources = []")
            for (name, opts, db_info) in update_stmt.datasets:
                dfcode = self._gen_ds_opts_expr(name, opts, db_info)
                inflag = opts.get("in_flag")
                inflag_lit = repr(inflag) if inflag else "None"
                self.w(f"_m_sources.append(({name!r}, {dfcode}, {inflag_lit}))")
            if by_vars:
                byvars_lit = ", ".join(repr(v) for v in by_vars)
                self.w(f"_r.seed_merge_pdv(pdv, {char_skip!r}, [{byvars_lit}], *[_s for _, _s, _f in _m_sources])")
                self.w(f"_iter = _r.iter_update_by(_m_sources, [{byvars_lit}])")
            else:
                self.w(f"_r.seed_char_defaults(pdv, {char_skip!r}, *[_s for _, _s, _f in _m_sources])")
                self.w("_iter = _r.iter_merge_positional([_s for _, _s, _f in _m_sources])")
        elif set_stmt is not None:
            self.w("_s_dfs = []")
            self.w("_s_inflags = []")
            for (name, opts, db_info) in set_stmt.datasets:
                dfcode = self._gen_ds_opts_expr(name, opts, db_info)
                self.w(f"_s_dfs.append({dfcode})")
                inflag = opts.get("in_flag")
                self.w(f"_s_inflags.append({repr(inflag)})")
                if opts.get("end") and not set_end_var:
                    set_end_var = opts["end"].lower()
            self.w(f"_r.seed_char_defaults(pdv, {char_skip!r}, *_s_dfs)")
            if by_vars:
                byvars_lit = ", ".join(repr(v) for v in by_vars)
                self.w(f"_iter = _r.iter_concat_by_flags(_s_dfs, [{byvars_lit}], _s_inflags)")
            else:
                self.w("_iter = _r.iter_concat_flags(_s_dfs, _s_inflags)")
            if set_end_var:
                self.w(f"_set_total_rows = sum(len(_df) for _df in _s_dfs)")
        elif datalines_stmt is not None and input_stmt is not None:
            dlm = infile_stmt.dlm if infile_stmt else None
            dsd = infile_stmt.dsd if infile_stmt else False
            rows = self._parse_datalines_rows(datalines_stmt, input_stmt, informats, dlm=dlm, dsd=dsd)
            rows_src = "[" + ", ".join(self._dict_literal(r) for r in rows) + "]"
            self.w(f"_iter = [(row, {{}}) for row in {rows_src}]")
        elif infile_stmt is not None and input_stmt is not None:
            # Resolve fileref to actual path; fall back to raw name if not registered
            infile_path = self.filerefs.get(infile_stmt.path.lower(), infile_stmt.path)
            if input_stmt.items is not None:
                self.w(
                    f"_iter = [(row, {{}}) for row in _r.read_infile_columns("
                    f"{infile_path!r}, {input_stmt.items!r}, "
                    f"firstobs={infile_stmt.firstobs!r}, obs={infile_stmt.obs!r})]"
                )
            else:
                varspec = [(n, c) for (n, c) in input_stmt.vars]
                self.w(
                    f"_iter = [(row, {{}}) for row in _r.read_infile("
                    f"{infile_path!r}, {varspec!r}, dlm={infile_stmt.dlm!r}, "
                    f"dsd={infile_stmt.dsd!r}, firstobs={infile_stmt.firstobs!r}, "
                    f"obs={infile_stmt.obs!r})]"
                )
        else:
            self.w("_iter = _r.iter_once()")

        # SAS re-initialises a DATA-step-created variable to missing at the
        # top of every iteration, so `if last.g then flag = 1;` leaves `flag`
        # missing on rows where the condition is false instead of carrying the
        # previous row's value forward.  RETAIN variables and non-_TEMPORARY_
        # arrays are deliberately excluded: those are exactly the mechanisms
        # for carrying a value across rows.
        retained_names = {n for n, _v in retains}
        carried_array_elts = {
            elt for arrstmt in arrays.values() if not arrstmt.is_temporary
            for elt in arrstmt.elements
        }
        # A _TEMPORARY_ array is re-initialised at the top of every iteration
        # (to its init list when one is given, otherwise to missing), so its
        # elements are neither carried forward nor part of the plain
        # program-variable reset below -- they get their own per-row clear.
        temp_array_reinit: dict = {}
        temp_char_elts: set = set()
        for arrstmt in arrays.values():
            if not arrstmt.is_temporary:
                continue
            if arrstmt.is_char:
                temp_char_elts.update(e for e in arrstmt.elements if e not in _auto_arr_kws)
            for elt, val in zip(arrstmt.elements, arrstmt.init_values):
                # Store the *value*, not a repr() of it: the dict is emitted
                # with !r, so a pre-quoted literal would be double-quoted and
                # every numeric init would arrive as a string.
                temp_array_reinit[elt] = val if isinstance(val, str) else float(val)
        # Every plain variable the step assigns to is program-created and must
        # be re-initialised each row, whether the assigned value is character
        # or numeric.  _TEMPORARY_ array elements are excluded because SAS
        # clears them at the top of each iteration, which is already handled
        # by their own per-row clear.
        assigned_vars: set = set()
        # Sum-statement targets (var + expr; => implicit RETAIN) must be treated
        # as retained, not reset each row.  They appear in the AST as CallStmt
        # with name "__sum__" and the target variable as args[0].
        sum_retain_vars: set = set()
        # DO OVER array names are implicit index pointers, not data variables.
        do_over_array_names: set = set()
        for s in walk_stmts(ds.statements):
            if isinstance(s, A.Assign) and isinstance(s.target, A.Var):
                assigned_vars.add(s.target.name)
            if isinstance(s, A.CallStmt) and s.name == "__sum__":
                if s.args and isinstance(s.args[0], A.Var):
                    sum_retain_vars.add(s.args[0].name)
            if isinstance(s, A.DoBlock) and s.kind == "over" and s.over_array:
                do_over_array_names.add(s.over_array)
        retained_names |= sum_retain_vars
        # Exclude DO OVER array names from assigned_vars so they don't become
        # phantom PDV variables (they are implicit loop pointers, not columns).
        assigned_vars -= do_over_array_names
        self.hidden_vars |= do_over_array_names
        reset_names = (
            char_vars | declared_numeric | assigned_vars
        ) - retained_names - carried_array_elts
        # _TEMPORARY_ elements get their own per-row initialisation above, so
        # they must not also be swept up by the plain program-variable reset.
        reset_names -= set(temp_array_reinit) | {
            elt for arrstmt in arrays.values() if arrstmt.is_temporary
            for elt in arrstmt.elements
        }
        reset_names -= self._input_var_names(set_stmt, merge_stmt, update_stmt, input_stmt)

        self.w(f"_CHAR_RESET = {sorted(char_vars - retained_names - carried_array_elts)!r}")
        temp_elts = [elt for arrstmt in arrays.values() if arrstmt.is_temporary for elt in arrstmt.elements]
        self.w(f"_TEMP_REINIT = {temp_array_reinit!r}")
        self.w(f"_TEMP_ELTS = {temp_elts!r}")
        self.w(f"_TEMP_CHAR = {sorted(temp_char_elts)!r}")
        self.w("_rownum = 0")
        self.w("for _row, _flags in _iter:")
        self.indent += 1
        self.w("_rownum += 1")
        self.w("pdv['_n_'] = float(_rownum)")
        self.w("pdv['_error_'] = 0")
        self.w("pdv.update(_row)")
        if set_end_var:
            self.w(f"pdv[{set_end_var!r}] = 1.0 if _rownum >= _set_total_rows else 0.0")
        if temp_elts:
            # _TEMPORARY_ elements start each row at their init value, or
            # missing when the declaration carried no explicit list.
            self.w("for _te in _TEMP_ELTS:")
            self.indent += 1
            self.w("pdv[_te] = _TEMP_REINIT.get(_te, '' if _te in _TEMP_CHAR else _r.MISSING)")
            self.indent -= 1
        if reset_names:
            # A variable supplied by the incoming row keeps that row's value;
            # anything else is program-created and starts the row missing.
            reset_list = ", ".join(repr(n) for n in sorted(reset_names))
            self.w(f"for _rv in ({reset_list},):")
            self.indent += 1
            self.w("if _rv not in _row:")
            self.indent += 1
            self.w("pdv[_rv] = '' if _rv in _CHAR_RESET else _r.MISSING")
            self.indent -= 2
        self.w("for _byv, (_isf, _isl) in _flags.items():")
        self.indent += 1
        self.w("pdv['first_' + _byv] = _isf")
        self.w("pdv['last_' + _byv] = _isl")
        self.indent -= 1
        # Check if the top-level body (not nested DO/IF) uses GOTO/LINK/labels.
        has_goto_link = any(isinstance(s, (A.GotoStmt, A.LinkStmt, A.CodeLabel)) for s in body)
        if has_goto_link:
            self._gen_goto_link_body(body)
        else:
            self.w("try:")
            self.indent += 1
            if body:
                for st in body:
                    self.gen_stmt(st)
            else:
                self.w("pass")
            self.indent -= 1
            self.w("except _r._RowReturn:")
            self.indent += 1
            self.w("pass")
            self.indent -= 1
            self.w("except _r._RowDelete:")
            self.indent += 1
            self.w("continue")
            self.indent -= 1
            self.w("except _r._DataStop:")
            self.indent += 1
            self.w("break")
            self.indent -= 1
            self.w("except _r._GotoLabel:")
            self.indent += 1
            self.w("pass  # GOTO inside a DO loop: best-effort skip to end of body")
            self.indent -= 1
        if not has_explicit_output:
            self.w("for _dsname in _out_rows:")
            self.indent += 1
            self.w("_out_rows[_dsname].append(dict(pdv))")
            self.indent -= 1
        self.indent -= 1  # end for _row
        # A trailing @ is flushed at DATA-step end if no later PUT continues
        # the record.  Do this before closing file handles so held output is
        # delivered to the same destination as ordinary PUT records.
        self.w("_r.flush_put_records(_put_state)")
        self.w("for _fh in _file_handles.values():")
        self.indent += 1
        self.w("_fh.close()")
        self.indent -= 1

        temp_array_vars = {e for arrstmt in arrays.values() if arrstmt.is_temporary for e in arrstmt.elements}
        in_flag_vars: set = set()
        for src in (merge_stmt, update_stmt):
            if src is not None:
                for _, opts, _ in src.datasets:
                    flag = opts.get("in_flag")
                    if flag:
                        in_flag_vars.add(flag)
        auto_drop = (
            {f"first_{v}" for v in by_vars} | {f"last_{v}" for v in by_vars}
            | self.hidden_vars | temp_array_vars | {"_n_", "_iorc_", "_infile_", "_error_"}
            | in_flag_vars
        )
        last_name = None
        for (name, opts, db_info) in ds.outputs:
            keep_list = sorted(keeps | set(opts.get("keep") or []))
            drop_list = sorted(drops | set(opts.get("drop") or []) | (auto_drop - keeps))
            rename_map = {**renames, **(opts.get("rename") or {})}
            self.w(
                f"_df = _r.finalize_dataset(_out_rows[{name!r}], "
                f"keep={keep_list!r} or None, drop={drop_list!r} or None, "
                f"rename={rename_map!r} or None, fallback_cols=list(pdv.keys()))"
            )
            out_where = opts.get("where")
            if out_where is not None:
                # Generate where expression using row dict as the variable source
                where_code = self.gen_expr(out_where, varmap="row")
                self.w(f"_df = _df[_df.apply(lambda row: _r.truthy({where_code}), axis=1)].reset_index(drop=True)")
            if name != "_null_":
                self.w(f"_DS[{name!r}] = _df")
                last_name = name
                if metadata_sources or formats or labels:
                    self.w("_var_fmt_meta = {}")
                    self.w("_var_lbl_meta = {}")
                    for source_name in metadata_sources:
                        self.w(f"if {source_name!r} in _FMT:")
                        self.indent += 1
                        self.w(
                            f"_var_fmt_meta.update({{{rename_map!r}.get(k, k): v for k, v in _FMT[{source_name!r}].items() if {rename_map!r}.get(k, k) in _df.columns}})"
                        )
                        self.indent -= 1
                        self.w(f"if {source_name!r} in _LBL:")
                        self.indent += 1
                        self.w(
                            f"_var_lbl_meta.update({{{rename_map!r}.get(k, k): v for k, v in _LBL[{source_name!r}].items() if {rename_map!r}.get(k, k) in _df.columns}})"
                        )
                        self.indent -= 1
                    if formats:
                        ds_formats = {rename_map.get(k, k): v for k, v in formats.items()}
                        self.w(f"_var_fmt_meta.update({ds_formats!r})")
                    if labels:
                        ds_labels = {rename_map.get(k, k): v for k, v in labels.items()}
                        self.w(f"_var_lbl_meta.update({ds_labels!r})")
                    self.w("_var_fmt_meta = {k: v for k, v in _var_fmt_meta.items() if k in _df.columns}")
                    self.w("_var_lbl_meta = {k: v for k, v in _var_lbl_meta.items() if k in _df.columns}")
                    self.w(f"if _var_fmt_meta: _FMT[{name!r}] = _var_fmt_meta")
                    self.w(f"if _var_lbl_meta: _LBL[{name!r}] = _var_lbl_meta")
                # Store declared variable lengths from LENGTH/ATTRIB statements
                _len_meta = {
                    rename_map.get(n, n): lv
                    for n, (_, lv) in lengths.items()
                    if rename_map.get(n, n) is not None
                }
                if _len_meta:
                    self.w(f"_LEN[{name!r}] = {_len_meta!r}")
                if db_info:
                    libref, table = db_info
                    self.w(f"_r.db_write_table({libref!r}, {table!r}, _df)")
        self.indent -= 1  # end def
        if last_name:
            self.last_ds_name = last_name
        return fname

    def _gen_ds_opts_expr(self, name: str, opts: dict, db_info=None) -> str:
        if db_info:
            libref, table = db_info
            src_expr = f"_r.db_read_table({libref!r}, {table!r})"
        else:
            src_expr = f"_r.get_proc_df(_DS, {name!r})"
        keep = opts.get("keep") or []
        drop = opts.get("drop") or []
        rename = opts.get("rename") or {}
        where = opts.get("where")
        wherecode = "None"
        if where is not None:
            wherecode = f"(lambda row: _r.truthy({self.gen_expr(where, varmap='row')}))"
        expr = (
            f"_r.apply_ds_opts({src_expr}, keep={keep!r} or None, "
            f"drop={drop!r} or None, rename={rename!r} or None, where={wherecode})"
        )
        firstobs = opts.get("firstobs")
        obs = opts.get("obs")
        fo = int(firstobs) if isinstance(firstobs, (int, float)) or (isinstance(firstobs, str) and str(firstobs).isdigit()) else 1
        ob = int(obs) if isinstance(obs, (int, float)) or (isinstance(obs, str) and str(obs).isdigit()) else None
        # OBS= is an absolute row number in the original dataset (1-based), not a count.
        # FIRSTOBS= starts reading at this 1-based row number.
        if fo > 1 or ob is not None:
            lo = fo - 1  # 0-based start
            hi = ob  # None means no upper bound; ob is 1-based end (inclusive)
            if hi is not None:
                expr = f"({expr}).iloc[{lo}:{hi}].reset_index(drop=True)"
            else:
                expr = f"({expr}).iloc[{lo}:].reset_index(drop=True)"
        return expr

    @staticmethod
    def _point_expr(tok: str) -> str:
        """Python expression for a POINT= option token: a numeric literal
        or a PDV variable reference (1-based SAS observation number)."""
        try:
            return repr(float(tok))
        except (TypeError, ValueError):
            return f"_r.nomiss_sum(pdv.get({tok.lower()!r}, _r.MISSING), 0.0)"

    def _gen_nested_set(self, s) -> None:
        """A SET statement nested inside IF/DO: single dataset, sequential
        cursor or POINT= random access, optional NOBS= size variable."""
        if len(s.datasets) != 1:
            raise CodegenError("nested SET supports a single dataset (use POINT= for random access)")
        (name, opts, db_info) = s.datasets[0]
        if opts.get("in_flag"):
            raise CodegenError("nested SET does not support IN=")
        base = self._gen_ds_opts_expr(name, opts, db_info)
        dfvar = self.newtmp("sdf")
        self.w(f"{dfvar} = {base}")
        nobs = opts.get("nobs")
        if isinstance(nobs, str) and nobs:
            self.w(f"pdv[{nobs.lower()!r}] = float(len({dfvar}))")
        key = opts.get("key")
        if key:
            # No persistent SAS index infrastructure: KEY= matches on
            # whichever of the target dataset's columns are already
            # present as keys in the current PDV. See keyed_lookup().
            self.w(f"pdv['_iorc_'] = 0.0 if _r.keyed_lookup({dfvar}, pdv, _row) else 1.0")
            return
        point = opts.get("point")
        endvar = opts.get("end")
        if point:
            self.w(f"_pidx = int({self._point_expr(point)}) - 1")
            self.w(f"if 0 <= _pidx < len({dfvar}):")
            self.indent += 1
            self.w(f"pdv.update({dfvar}.iloc[_pidx].to_dict())")
            self.indent -= 1
            self.w("else:")
            self.indent += 1
            if isinstance(endvar, str) and endvar:
                self.w(f"pdv[{endvar.lower()!r}] = True")
            self.w("raise _r._DataStop()")
            self.indent -= 1
        else:
            curvar = f"_setcur_{name}"
            self.hidden_vars.add(curvar)
            self.w(f"_cur = int(pdv.get({curvar!r}, 0.0))")
            self.w(f"if _cur < len({dfvar}):")
            self.indent += 1
            self.w(f"pdv.update({dfvar}.iloc[_cur].to_dict())")
            self.w(f"pdv[{curvar!r}] = float(_cur + 1)")
            if isinstance(endvar, str) and endvar:
                self.w(f"pdv[{endvar.lower()!r}] = 1.0 if _cur + 1 >= len({dfvar}) else 0.0")
            self.indent -= 1
            self.w("else:")
            self.indent += 1
            self.w("raise _r._DataStop()")
            self.indent -= 1

    @staticmethod
    def _dict_literal(row: dict) -> str:
        def lit(v):
            if isinstance(v, float):
                if v != v:
                    return "float('nan')"
                if v == float("inf"):
                    return "float('inf')"
                if v == float("-inf"):
                    return "float('-inf')"
            return repr(v)
        return "{" + ", ".join(f"{k!r}: {lit(v)}" for k, v in row.items()) + "}"

    @staticmethod
    def _parse_datalines_rows(datalines: A.DatalinesStmt, inp: A.InputStmt,
                               extra_informats: dict | None = None,
                               dlm: str | None = None,
                               dsd: bool = False) -> list:
        import sas_compiler.runtime as _rt
        rows = []
        # Build informat map and detect special modes from inp.items
        informat_map: dict = dict(extra_informats or {})
        hold_all = False
        lines_per_row = 1
        if inp.items:
            newline_count = sum(1 for item in inp.items if item[0] == "newline")
            lines_per_row = 1 + newline_count
            for item in inp.items:
                if item[0] == "var" and len(item) > 7 and item[7]:
                    informat_map[item[1].lower()] = item[7]
                if item[0] == "hold_all":
                    hold_all = True

        _error_flag = [0]  # mutable so inner func can set it

        def _parse_field(raw, name, is_char):
            if is_char:
                return raw
            informat = informat_map.get(name.lower())
            if informat:
                return _rt.input_(raw, informat + "9.")
            if raw == "" or raw == ".":
                return float("nan")
            try:
                val = float(raw)
            except ValueError:
                _error_flag[0] = 1
                val = float("nan")
            if val in (float("inf"), float("-inf")):
                val = float("nan")
            return val

        # Detect column-pointer input: any ptr_abs or ptr_rel items
        has_col_ptr = inp.items and any(
            item[0] in ("ptr_abs", "ptr_rel") for item in inp.items
        )

        if has_col_ptr:
            # Column-pointer mode: use column positions from ptr_abs/ptr_rel items
            for line in datalines.lines:
                _error_flag[0] = 0
                row = {"_infile_": line}
                col = 0
                cur_lines = [line]
                cur = 0
                for item in inp.items:
                    tag = item[0]
                    if tag == "ptr_abs":
                        col = max(int(item[1]) - 1, 0)
                    elif tag == "ptr_rel":
                        col = max(col + int(item[1]), 0)
                    elif tag == "newline":
                        cur += 1
                        col = 0
                    elif tag == "var":
                        _, name, is_char, width, decimals, start, end, informat = item
                        cur_line = cur_lines[cur] if cur < len(cur_lines) else ""
                        if start is not None and end is not None:
                            raw = cur_line[start - 1 : end]
                            col = end
                        elif width is not None:
                            raw = cur_line[col : col + width]
                            col += width
                        else:
                            # List input fallback: read next token
                            raw = cur_line[col:].lstrip()
                            end_pos = len(raw.split()[0]) if raw.split() else 0
                            raw = raw[:end_pos] if raw else ""
                            col += len(cur_line[col:]) - len(cur_line[col:].lstrip()) + end_pos
                        raw_stripped = raw.strip()
                        if not is_char and decimals and raw_stripped and raw_stripped.lstrip('-').replace('.', '', 1).isdigit() and '.' not in raw_stripped:
                            try:
                                row[name] = float(raw_stripped) / (10 ** decimals)
                            except (ValueError, TypeError):
                                row[name] = _parse_field(raw_stripped, name, is_char)
                        else:
                            row[name] = _parse_field(raw_stripped, name, is_char)
                row["_error_"] = _error_flag[0]
                rows.append(row)
        elif hold_all:
            # @@ mode: flatten all tokens, produce one row per INPUT call
            all_tokens = []
            for line in datalines.lines:
                all_tokens.extend(line.split())
            pos = 0
            while pos < len(all_tokens):
                _error_flag[0] = 0
                row = {}
                for name, is_char in inp.vars:
                    raw = all_tokens[pos] if pos < len(all_tokens) else ""
                    pos += 1
                    row[name] = _parse_field(raw, name, is_char)
                row["_error_"] = _error_flag[0]
                rows.append(row)
        elif lines_per_row > 1:
            # Multi-line input: group lines N at a time
            line_groups = [datalines.lines[i:i + lines_per_row]
                           for i in range(0, len(datalines.lines), lines_per_row)]
            for group in line_groups:
                # Build a flattened token list split at line boundaries
                group_lines = [g.split() for g in group]
                # Match vars to their line group based on newline markers
                _error_flag[0] = 0
                row = {"_infile_": group[0] if group else ""}
                line_idx = 0
                field_idx = 0
                for item in (inp.items or []):
                    if item[0] == "newline":
                        line_idx += 1
                        field_idx = 0
                    elif item[0] == "var":
                        name, is_char = item[1], item[2]
                        fields_on_line = group_lines[line_idx] if line_idx < len(group_lines) else []
                        raw = fields_on_line[field_idx] if field_idx < len(fields_on_line) else ""
                        field_idx += 1
                        row[name] = _parse_field(raw, name, is_char)
                row["_error_"] = _error_flag[0]
                rows.append(row)
        else:
            for line in datalines.lines:
                if dlm or dsd:
                    import csv as _csv_m
                    _dlm = dlm if dlm else ","
                    if dsd:
                        fields = next(_csv_m.reader([line], delimiter=_dlm, quotechar='"', skipinitialspace=True))
                    else:
                        fields = line.split(_dlm)
                else:
                    fields = line.split()
                _error_flag[0] = 0
                row = {"_infile_": line}
                for i, (name, is_char) in enumerate(inp.vars):
                    raw = fields[i].strip() if i < len(fields) else ""
                    row[name] = _parse_field(raw, name, is_char)
                row["_error_"] = _error_flag[0]
                rows.append(row)
        return rows

    # ---------------- PROC steps ----------------
    def gen_proc_fcmp(self, proc: A.ProcStep):
        """Emit one plain Python `def` per PROC FCMP FUNCTION, directly at
        module level (not wrapped in a callable _step_N()), and register
        each name so _gen_call() routes calls to it. Each function body
        reuses the ordinary DATA-step statement codegen (gen_stmt) by
        giving it a local dict literally named `pdv` -- every existing
        statement (IF/DO/SELECT/assignment/...) already targets that name,
        so nothing there needs to change for this to work. RETURN(expr)
        (FcmpReturnStmt) stores the result at pdv['__ret__'] and raises the
        same _RowReturn used by the ordinary DATA step RETURN, caught right
        here instead of by a row loop.

        `params` is a list of (name, is_array) pairs -- `is_array` marks a
        1-D `arr[*]`/`arr{*}` parameter. Such a parameter is passed as a
        plain Python list (the generated `def` takes it positionally, no
        pdv indirection); `arr{i}`/`arr[i]` references inside the body are
        rewritten straight to `arr[int(i)-1]` via self.fcmp_array_params,
        which is populated for the duration of this function's body only."""
        for clause in proc.clauses:
            if clause[0] != "function":
                continue
            _, fname, params, is_char, body, kind, outargs = clause
            if not fname:
                continue
            self.fcmp_functions.add(fname)
            if is_char:
                self.fcmp_char_functions.add(fname)
            if outargs:
                param_positions = {p: i for i, (p, _is_arr) in enumerate(params)}
                self.fcmp_outargs[fname] = [(param_positions[o], o) for o in outargs]
            array_param_names = {p for p, is_arr in params if is_arr}
            if array_param_names:
                self.fcmp_array_param_positions[fname] = {i for i, (_, is_arr) in enumerate(params) if is_arr}
            char_locals: set = set()
            for st in body:
                if isinstance(st, A.LengthStmt):
                    for (n, ischar, _length) in st.entries:
                        if ischar:
                            char_locals.add(n)

            self.w(f"def _fcmp_{fname}({', '.join(p for p, _ in params)}):")
            self.indent += 1
            self.w("pdv = {}")
            for n in sorted(char_locals):
                self.w(f"pdv[{n!r}] = ''")
            for p, is_arr in params:
                if not is_arr:
                    self.w(f"pdv[{p!r}] = {p}")
            self.fcmp_array_params = array_param_names
            self.w("try:")
            self.indent += 1
            if body:
                for st in body:
                    self.gen_stmt(st)
            else:
                self.w("pass")
            self.indent -= 1
            self.w("except _r._RowReturn:")
            self.indent += 1
            self.w("pass")
            self.indent -= 1
            self.fcmp_array_params = set()
            default = "''" if is_char else "_r.MISSING"
            if outargs:
                outarg_parts = ", ".join(f"pdv[{o!r}]" for o in outargs)
                self.w(f"return (pdv.get('__ret__', {default}), {outarg_parts})")
            else:
                self.w(f"return pdv.get('__ret__', {default})")
            self.indent -= 1
        self.w("")

    def gen_proc_step(self, proc: A.ProcStep) -> str:
        self.step_idx += 1
        fname = f"_step_{self.step_idx}"
        self.w(f"def {fname}():")
        self.indent += 1
        name = proc.name.lower()
        if name == "sql":
            self._gen_proc_sql(proc)
        elif name == "print":
            self._gen_proc_print(proc)
        elif name == "contents":
            self._gen_proc_contents(proc)
        elif name == "var":
            self._gen_proc_var(proc)
        elif name == "sort":
            self._gen_proc_sort(proc)
        elif name in ("means", "summary"):
            self._gen_proc_means(proc)
        elif name == "freq":
            self._gen_proc_freq(proc)
        elif name == "append":
            self._gen_proc_append(proc)
        elif name == "copy":
            self._gen_proc_copy(proc)
        elif name == "printto":
            self._gen_proc_printto(proc)
        elif name == "format":
            self._gen_proc_format(proc)
        elif name == "transpose":
            self._gen_proc_transpose(proc)
        elif name == "import":
            self._gen_proc_import(proc)
        elif name == "export":
            self._gen_proc_export(proc)
        elif name == "json":
            self._gen_proc_json(proc)
        elif name == "http":
            self._gen_proc_http(proc)
        elif name == "datasets":
            self._gen_proc_datasets(proc)
        elif name == "catalog":
            self._gen_proc_catalog(proc)
        elif name == "univariate":
            self._gen_proc_univariate(proc)
        elif name == "rank":
            self._gen_proc_rank(proc)
        elif name == "corr":
            self._gen_proc_corr(proc)
        elif name == "reg":
            self._gen_proc_reg(proc)
        elif name == "logistic":
            self._gen_proc_logistic(proc)
        elif name == "glm":
            self._gen_proc_glm(proc)
        elif name == "gam":
            self._gen_proc_gam(proc)
        elif name == "phreg":
            self._gen_proc_phreg(proc)
        elif name == "fastclus":
            self._gen_proc_fastclus(proc)
        elif name == "report":
            self._gen_proc_report(proc)
        elif name == "tabulate":
            self._gen_proc_tabulate(proc)
        elif name == "sgplot":
            self._gen_proc_sgplot(proc)
        elif name == "sgpanel":
            self._gen_proc_sgpanel(proc)
        elif name == "sgscatter":
            self._gen_proc_sgscatter(proc)
        elif name == "plot":
            self._gen_proc_plot(proc)
        elif name == "gplot":
            self._gen_proc_gplot(proc)
        elif name == "gchart":
            self._gen_proc_gchart(proc)
        elif name == "compare":
            self._gen_proc_compare(proc)
        elif name == "ttest":
            self._gen_proc_ttest(proc)
        elif name == "ftest":
            self._gen_proc_ftest(proc)
        elif name == "anova":
            self._gen_proc_anova(proc)
        elif name == "nested":
            self._gen_proc_nested(proc)
        elif name == "standard":
            self._gen_proc_standard(proc)
        elif name == "stdize":
            self._gen_proc_stdize(proc)
        elif name == "transreg":
            self._gen_proc_transreg(proc)
        elif name == "hpdmdb":
            self._gen_proc_hpdmdb(proc)
        elif name == "hpimpute":
            self._gen_proc_hpimpute(proc)
        elif name == "hpkde":
            self._gen_proc_hpkde(proc)
        elif name == "scorecard":
            self._gen_proc_scorecard(proc)
        elif name == "optex":
            self._gen_proc_optex(proc)
        elif name == "timeid":
            self._gen_proc_timeid(proc)
        elif name == "trantab":
            self._gen_proc_trantab(proc)
        elif name == "ginside":
            self._gen_proc_ginside(proc)
        elif name == "npar1way":
            self._gen_proc_npar1way(proc)
        elif name == "npvar":
            self._gen_proc_npvar(proc)
        elif name == "princomp":
            self._gen_proc_princomp(proc)
        elif name == "factor":
            self._gen_proc_factor(proc)
        elif name == "cluster":
            self._gen_proc_cluster(proc)
        elif name == "surveyselect":
            self._gen_proc_surveyselect(proc)
        elif name == "arima":
            self._gen_proc_arima(proc)
        elif name == "lifetest":
            self._gen_proc_lifetest(proc)
        elif name == "genmod":
            self._gen_proc_genmod(proc)
        elif name == "gee":
            self._gen_proc_gee(proc)
        elif name == "glimmix":
            self._gen_proc_glimmix(proc)
        elif name in ("panel", "tscsreg"):
            self._gen_proc_panel(proc)
        elif name == "discrim":
            self._gen_proc_discrim(proc)
        elif name == "candisc":
            self._gen_proc_candisc(proc)
        elif name == "hpsplit":
            self._gen_proc_hpsplit(proc)
        elif name == "hpforest":
            self._gen_proc_hpforest(proc)
        elif name == "hpclus":
            self._gen_proc_hpclus(proc)
        elif name == "hpreg":
            self._gen_proc_hpreg(proc)
        elif name == "hplogistic":
            self._gen_proc_hplogistic(proc)
        elif name == "svmachine":
            self._gen_proc_svmachine(proc)
        elif name == "gradboost":
            self._gen_proc_gradboost(proc)
        elif name == "assess":
            self._gen_proc_assess(proc)
        elif name == "robustreg":
            self._gen_proc_robustreg(proc)
        elif name == "quantreg":
            self._gen_proc_quantreg(proc)
        elif name == "mixed":
            self._gen_proc_mixed(proc)
        elif name == "hpmixed":
            self._gen_proc_hpmixed(proc)
        elif name == "timeseries":
            self._gen_proc_timeseries(proc)
        elif name == "spectra":
            self._gen_proc_spectra(proc)
        elif name == "expand":
            self._gen_proc_expand(proc)
        elif name == "varmax":
            self._gen_proc_varmax(proc)
        elif name == "ucm":
            self._gen_proc_ucm(proc)
        elif name == "syslin":
            self._gen_proc_syslin(proc)
        elif name == "pls":
            self._gen_proc_pls(proc)
        elif name == "nlin":
            self._gen_proc_nlin(proc)
        elif name == "cancorr":
            self._gen_proc_cancorr(proc)
        elif name == "mds":
            self._gen_proc_mds(proc)
        elif name == "countreg":
            self._gen_proc_countreg(proc)
        elif name == "probit":
            self._gen_proc_probit(proc)
        elif name == "tobit":
            self._gen_proc_tobit(proc)
        elif name == "lifereg":
            self._gen_proc_lifereg(proc)
        elif name == "varclus":
            self._gen_proc_varclus(proc)
        elif name == "kde":
            self._gen_proc_kde(proc)
        elif name == "surveymeans":
            self._gen_proc_surveymeans(proc)
        elif name == "esm":
            self._gen_proc_esm(proc)
        elif name == "corresp":
            self._gen_proc_corresp(proc)
        elif name == "surveyfreq":
            self._gen_proc_surveyfreq(proc)
        elif name == "multtest":
            self._gen_proc_multtest(proc)
        elif name == "power":
            self._gen_proc_power(proc)
        elif name == "surveyreg":
            self._gen_proc_surveyreg(proc)
        elif name == "glmselect":
            self._gen_proc_glmselect(proc)
        elif name == "shewhart":
            self._gen_proc_shewhart(proc)
        elif name == "rsreg":
            self._gen_proc_rsreg(proc)
        elif name == "modeclus":
            self._gen_proc_modeclus(proc)
        elif name == "stepdisc":
            self._gen_proc_stepdisc(proc)
        elif name == "reliability":
            self._gen_proc_reliability(proc)
        elif name == "mianalyze":
            self._gen_proc_mianalyze(proc)
        elif name == "fmm":
            self._gen_proc_fmm(proc)
        elif name == "capability":
            self._gen_proc_capability(proc)
        elif name == "loess":
            self._gen_proc_loess(proc)
        elif name == "varcomp":
            self._gen_proc_varcomp(proc)
        elif name == "hpneural":
            self._gen_proc_hpneural(proc)
        elif name == "cusum":
            self._gen_proc_cusum(proc)
        elif name == "distance":
            self._gen_proc_distance(proc)
        elif name == "hpbin":
            self._gen_proc_hpbin(proc)
        elif name == "factex":
            self._gen_proc_factex(proc)
        elif name == "anom":
            self._gen_proc_anom(proc)
        elif name == "surveylogistic":
            self._gen_proc_surveylogistic(proc)
        elif name == "mi":
            self._gen_proc_mi(proc)
        elif name == "plan":
            self._gen_proc_plan(proc)
        elif name == "score":
            self._gen_proc_score(proc)
        elif name in ("adaptivereg", "mars"):
            self._gen_proc_adaptivereg(proc)
        elif name == "plm":
            self._gen_proc_plm(proc)
        elif name == "catmod":
            self._gen_proc_catmod(proc)
        elif name == "reliability":
            self._gen_proc_reliability(proc)
        elif name == "severity":
            self._gen_proc_severity(proc)
        else:
            # Raise at compile time, not by emitting a runtime
            # NotImplementedError. `--check` is documented to report problems
            # without running anything, so an unsupported PROC must be a
            # CodegenError here; a misspelled name like `PROC PRINTO` would
            # otherwise compile cleanly and only fail once the program ran.
            # A name that merely looks like a supported one (`printo` for
            # `printto`) is exactly the case worth catching early.
            raise CodegenError(
                f"PROC {name.upper()} is not supported by this compiler"
            )
        self.w("_r.ods_proc_boundary()")
        self.indent -= 1
        return fname

    def _resolve_ds(self, proc: A.ProcStep) -> str:
        if "data" in proc.options and isinstance(proc.options["data"], str):
            return normalize_dsname(proc.options["data"])
        if self.last_ds_name:
            return self.last_ds_name
        raise CodegenError(f"PROC {proc.name.upper()} has no DATA= and no prior dataset to default to")

    def _proc_src(self, proc: A.ProcStep, dsname: str) -> str:
        """Python expression loading a PROC's DATA= dataset: real-database
        read-through when it names a libref registered via LIBNAME
        (SQLite file, server URL, or a directory of .sas7bdat/.csv files),
        else the in-memory _DS entry (via a tolerant lookup that warns
        and falls back instead of raising KeyError)."""
        raw = proc.options.get("data")
        if isinstance(raw, str) and "." in raw:
            lib, tbl = raw.split(".", 1)
            if lib.lower() in self.db_libs and lib.lower() != "work":
                return f"_r.db_read_table({lib.lower()!r}, {tbl.lower()!r})"
        return f"_r.get_proc_df(_DS, {dsname!r})"

    def _store_out(self, raw: str | None, flat: str, df_var: str):
        """Store a PROC OUT= result into _DS[flat] (and last_ds_name), with
        write-through via db_write_table when OUT= names a LIBNAME table.
        Dataset options DROP=/KEEP= in parentheses after the name are applied."""
        # Extract DROP= / KEEP= from parenthesized dataset options in raw name
        ds_opts: dict = {}
        if raw:
            m_opts = re.search(r"\(([^)]*)\)", raw)
            if m_opts:
                opts_str = m_opts.group(1)
                m_drop = re.search(r"(?i)\bdrop\s*=\s*([\w\s]+?)(?:\s+\w+=|\s*$)", opts_str + " ")
                if m_drop:
                    ds_opts["drop"] = m_drop.group(1).split()
                m_keep = re.search(r"(?i)\bkeep\s*=\s*([\w\s]+?)(?:\s+\w+=|\s*$)", opts_str + " ")
                if m_keep:
                    ds_opts["keep"] = m_keep.group(1).split()
        if ds_opts.get("drop"):
            drop_cols = [c.lower() for c in ds_opts["drop"]]
            self.w(f"_DS[{flat!r}] = {df_var}.drop(columns=[c for c in {drop_cols!r} if c in {df_var}.columns], errors='ignore')")
        elif ds_opts.get("keep"):
            keep_cols = [c.lower() for c in ds_opts["keep"]]
            self.w(f"_DS[{flat!r}] = {df_var}[[c for c in {df_var}.columns if c.lower() in {keep_cols!r}]]")
        else:
            self.w(f"_DS[{flat!r}] = {df_var}")
        if isinstance(raw, str) and "." in raw:
            lib, tbl = raw.split(".", 1)
            if lib.lower() in self.db_libs and lib.lower() != "work":
                self.w(f"_r.db_write_table({lib.lower()!r}, {tbl.lower()!r}, {df_var})")
        self.last_ds_name = flat

    def _clause(self, proc: A.ProcStep, key: str):
        for k, v in proc.clauses:
            if k == key:
                return v
        return None

    @staticmethod
    def _validate_proc_options(
        proc: A.ProcStep, allowed: tuple[str, ...], label: str
    ):
        """Reject PROC-statement options outside a procedure's small grammar.

        The generic PROC parser intentionally remains permissive so older
        procedures can keep their historical option handling.  Focused
        procedures use this guard before resolving DATA= so an option that
        would otherwise be silently ignored cannot change the apparent
        analysis without a diagnostic.
        """
        unknown = sorted(set(proc.options) - set(allowed))
        if not unknown:
            return
        rendered = []
        for key in unknown:
            value = proc.options[key]
            rendered.append(
                key.upper() if value is True else f"{key.upper()}={value!r}"
            )
        supported = ", ".join(
            f"{key.upper()}=" for key in allowed if not key.startswith("_")
        )
        detail = "; supported options are " + supported if supported else ""
        raise CodegenError(
            f"PROC {label}: unsupported PROC option(s): "
            + ", ".join(rendered)
            + detail
        )

    @staticmethod
    def _validate_proc_clauses(
        proc: A.ProcStep,
        allowed: tuple[str, ...],
        label: str,
        supported: str,
    ):
        """Reject statements outside a focused PROC's supported surface."""
        for key, _payload in proc.clauses:
            if key not in allowed:
                raise CodegenError(
                    f"PROC {label}: unsupported {str(key).upper()} statement; "
                    f"supported statements are {supported}"
                )
        for key in allowed:
            if sum(kind == key for kind, _payload in proc.clauses) > 1:
                raise CodegenError(
                    f"PROC {label}: specify at most one {key.upper()} statement"
                )

    @staticmethod
    def _reject_unsupported_model_options(label: str, raw: str):
        """Reject a MODEL ``/`` suffix for a procedure with no MODEL options.

        A few historical model parsers intentionally strip everything after
        ``/`` before tokenizing predictors.  That is useful for PROCs with
        real supported options, but unsafe for a focused procedure whose
        documented grammar has none: doing so would make (for example)
        ``NOINT`` or ``LINK=`` look like the default analysis.
        """
        if "/" not in raw:
            return
        option_text = raw.split("/", 1)[1].strip()
        if label == "PROBIT" and re.search(r"\blink\b", option_text, re.I):
            raise CodegenError(
                "PROC PROBIT: unsupported LINK= option; only the default "
                "normal/probit link is available"
            )
        words = re.findall(r"[A-Za-z_]\w*", option_text)
        detail = ", ".join(word.upper() for word in words) or repr(option_text)
        raise CodegenError(
            f"PROC {label}: unsupported MODEL option(s) ({detail}); "
            "the focused procedure accepts only the plain MODEL form"
        )

    def _gen_proc_filters(self, proc: A.ProcStep, obs_by_index: bool = False):
        """Emit WHERE-statement and OBS=/FIRSTOBS= filtering lines for a
        PROC's already-loaded _df (dataset options flattened into PROC
        options by the parser, e.g. DATA=x(OBS=5) -> options['obs']).

        When obs_by_index=True (PROC PRINT), the _df index already holds the
        1-based obs numbers so OBS= filters by index label instead of count.
        """
        # Apply WHERE= from the dataset option (DATA=dsname(WHERE=...))
        data_where = proc.options.get("_data_where")
        if data_where is not None:
            self.w(f"_df = _r.apply_ds_opts(_df, where=(lambda row: _r.truthy({self.gen_expr(data_where, varmap='row')})))")
        where_cond = self._clause(proc, "where")
        # A few focused PROC parsers retain a small dictionary around the
        # expression so they can also report trailing malformed tokens.  The
        # common filter helper accepts either that shape or a bare AST node.
        if isinstance(where_cond, dict):
            where_cond = where_cond.get("expr")
        if where_cond is not None:
            self.w(f"_df = _r.apply_ds_opts(_df, where=(lambda row: _r.truthy({self.gen_expr(where_cond, varmap='row')})))")
        firstobs = proc.options.get("firstobs")
        obs = proc.options.get("obs")
        fo = int(firstobs) if isinstance(firstobs, (int, float)) or (isinstance(firstobs, str) and str(firstobs).isdigit()) else None
        ob = int(obs) if isinstance(obs, (int, float)) or (isinstance(obs, str) and str(obs).isdigit()) else None
        if obs_by_index:
            # OBS= caps at the observation number (index label, 1-based original row numbers).
            if fo is not None:
                self.w(f"_df = _df[_df.index >= {fo}]")
            if ob is not None:
                self.w(f"_df = _df[_df.index <= {ob}]")
        else:
            # PROC-level FIRSTOBS/OBS: skip to firstobs row then read up to OBS rows.
            if fo is not None:
                self.w(f"_df = _df.iloc[{fo - 1}:]")
            if ob is not None:
                self.w(f"_df = _df.head({ob})")

    @staticmethod
    def _num_lit(v: float) -> str:
        if v == float("inf"):
            return "float('inf')"
        if v == float("-inf"):
            return "float('-inf')"
        return repr(float(v))

    def _gen_proc_format(self, proc: A.ProcStep):
        # CNTLIN= option: build formats from a dataset
        cntlin = proc.options.get("cntlin")
        if cntlin:
            cntlin_name = normalize_dsname(cntlin)
            self.w(f"_cntlin_df = _r.get_proc_df(_DS, {cntlin_name!r})")
            self.w("for _, _crow in _cntlin_df.iterrows():")
            self.indent += 1
            self.w("_cfmt = str(_crow.get('fmtname', '')).strip()")
            self.w("if not _cfmt: continue")
            self.w("_cstart = str(_crow.get('start', '')).strip()")
            self.w("_cend = str(_crow.get('end', _cstart)).strip()")
            self.w("_clabel = str(_crow.get('label', '')).strip()")
            self.w("_ctype = str(_crow.get('type', '')).strip().upper()")
            # Determine is_char from fmtname prefix or explicit type column;
            # when type is absent, infer from fmtname prefix ('$' → char)
            self.w("_is_char = _cfmt.startswith('$') or _ctype == 'C'")
            # Lowercase the key to match the case-insensitive lookup in _lookup_user_format
            self.w("_fkey = ('$' + _cfmt.lstrip('$').lower()) if _is_char else _cfmt.lstrip('$').lower()")
            self.w("_chlo = str(_crow.get('hlo', '')).strip().upper()")
            self.w("if _fkey not in _r.USER_FORMATS:")
            self.indent += 1
            self.w("_r.USER_FORMATS[_fkey] = {'values': {}, 'other': ''} if _is_char else {'ranges': [], 'other': ''}")
            self.indent -= 1
            self.w("if _is_char:")
            self.indent += 1
            self.w("if 'O' in _chlo or _cstart.upper() == 'OTHER':")
            self.indent += 1
            self.w("_r.USER_FORMATS[_fkey]['other'] = _clabel")
            self.indent -= 1
            self.w("elif _cstart != _cend:")
            self.indent += 1
            # Character range: store in char_ranges list for range lookup
            self.w("_r.USER_FORMATS[_fkey].setdefault('char_ranges', []).append((_cstart, _cend, _clabel))")
            self.indent -= 1
            self.w("else:")
            self.indent += 1
            self.w("_r.USER_FORMATS[_fkey]['values'][_cstart] = _clabel")
            self.indent -= 2
            self.w("else:")
            self.indent += 1
            self.w("if 'O' in _chlo or _cstart.upper() == 'OTHER':")
            self.indent += 1
            self.w("_r.USER_FORMATS[_fkey]['other'] = _clabel")
            self.indent -= 1
            self.w("else:")
            self.indent += 1
            self.w("try:")
            self.indent += 1
            self.w("_lo = _r.MISSING if not _cstart or _cstart == '.' else float(_cstart)")
            self.w("_hi = _r.MISSING if not _cend or _cend == '.' else float(_cend)")
            self.w("if 'L' in _chlo: _lo = _r.MISSING")
            self.w("if 'H' in _chlo: _hi = float('inf')")
            self.w("_r.USER_FORMATS[_fkey]['ranges'].append((_lo, _hi, _clabel))")
            self.indent -= 1
            self.w("except (ValueError, TypeError): pass")
            self.indent -= 3  # exit else+else block and for-loop body
            return
        # CNTLOUT= option: write USER_FORMATS to a dataset
        cntlout = proc.options.get("cntlout")
        if cntlout:
            cntlout_name = normalize_dsname(cntlout)
            self.w(f"_DS[{cntlout_name!r}] = _r.formats_to_cntlout(_r.USER_FORMATS)")
        for clause in proc.clauses:
            (kind, is_char, fmtname, entries, other_label) = clause
            key = ("$" if is_char else "") + fmtname
            store = "USER_INFORMATS" if kind == "invalue" else "USER_FORMATS"
            if kind == "picture":
                parts = []
                for item in entries:
                    pic_opts = item[5] if len(item) > 5 else None
                    lo, hi, lbl = item[0], item[1], item[2]
                    lo_excl = item[3] if len(item) > 3 else False
                    hi_excl = item[4] if len(item) > 4 else False
                    if pic_opts:
                        parts.append(
                            f"({self._num_lit(lo)}, {self._num_lit(hi)}, {lbl!r}, {bool(lo_excl)!r}, {bool(hi_excl)!r}, {pic_opts!r})"
                        )
                    else:
                        parts.append(
                            f"({self._num_lit(lo)}, {self._num_lit(hi)}, {lbl!r}, {bool(lo_excl)!r}, {bool(hi_excl)!r})"
                        )
                ranges = ", ".join(parts)
                self.w(f"_r.USER_FORMATS[{key!r}] = {{'ranges': [{ranges}], 'other': {other_label!r}, 'picture': True}}")
                continue
            if is_char:
                exact_entries = [(v, lbl) for e in entries
                                 if e[0] != "__char_range__"
                                 for v, lbl in [(e[0], e[1])]]
                range_entries = [e for e in entries if e[0] == "__char_range__"]
                pairs = ", ".join(f"{v!r}: {lbl!r}" for v, lbl in exact_entries)
                char_ranges = ", ".join(
                    f"({lo!r}, {hi!r}, {lbl!r})"
                    for _, lo, hi, lbl in range_entries
                )
                self.w(f"_r.{store}[{key!r}] = {{'values': {{{pairs}}}, 'char_ranges': [{char_ranges}], 'other': {other_label!r}}}")
            else:
                # INVALUE with char keys: ("Low", "1") → values dict
                char_vals = {item[0]: item[1] for item in entries if len(item) == 2 and isinstance(item[0], str)}
                range_items = [item for item in entries if not (len(item) == 2 and isinstance(item[0], str))]
                if char_vals and not range_items:
                    pairs = ", ".join(f"{k!r}: {v!r}" for k, v in char_vals.items())
                    self.w(f"_r.{store}[{key!r}] = {{'values': {{{pairs}}}, 'other': {other_label!r}}}")
                else:
                    parts = []
                    for item in range_items:
                        if len(item) == 5:
                            lo, hi, lbl, lo_excl, hi_excl = item
                            parts.append(
                                f"({self._num_lit(lo)}, {self._num_lit(hi)}, {lbl!r}, {bool(lo_excl)!r}, {bool(hi_excl)!r})"
                            )
                        else:
                            lo, hi, lbl = item
                            parts.append(f"({self._num_lit(lo)}, {self._num_lit(hi)}, {lbl!r})")
                    ranges = ", ".join(parts)
                    if char_vals:
                        char_pairs = ", ".join(f"{k!r}: {v!r}" for k, v in char_vals.items())
                        self.w(f"_r.{store}[{key!r}] = {{'ranges': [{ranges}], 'values': {{{char_pairs}}}, 'other': {other_label!r}}}")
                    else:
                        self.w(f"_r.{store}[{key!r}] = {{'ranges': [{ranges}], 'other': {other_label!r}}}")

    # DuckDB SQL keywords that conflict with SAS variable/dataset names
    _DUCKDB_RESERVED = frozenset({
        "group", "order", "select", "where", "from", "as", "by", "having",
        "union", "join", "on", "left", "right", "inner", "outer", "full",
        "cross", "natural", "not", "and", "or", "in", "between", "like",
        "is", "null", "true", "false", "case", "when", "then", "else", "end",
        "all", "distinct", "except", "intersect", "limit", "offset", "over",
        "partition", "window", "values", "into", "set", "table", "create",
        "drop", "insert", "update", "delete", "index", "view", "with",
    })

    def _gen_proc_sql(self, proc: A.ProcStep):
        # Pre-pass: find tables that DML statements will mutate so we can
        # create them as actual DuckDB tables (not read-only views).
        dml_tables: set = set()
        for _, stmt in proc.clauses:
            m2 = re.match(r"(?is)^\s*insert\s+into\s+(?:work\.)?([A-Za-z_]\w*)", stmt)
            if m2:
                dml_tables.add(m2.group(1).lower())
            m2 = re.match(r"(?is)^\s*update\s+(?:work\.)?([A-Za-z_]\w*)", stmt)
            if m2:
                dml_tables.add(m2.group(1).lower())
            m2 = re.match(r"(?is)^\s*delete\s+from\s+(?:work\.)?([A-Za-z_]\w*)", stmt)
            if m2:
                dml_tables.add(m2.group(1).lower())
            m2 = re.match(r"(?is)^\s*alter\s+table\s+(?:work\.)?([A-Za-z_]\w*)", stmt)
            if m2:
                dml_tables.add(m2.group(1).lower())
        self.w("_con = duckdb.connect()")
        # Register SAS date/time UDFs for PROC SQL: SAS dates are DOUBLE (days
        # since 1960-01-01). DuckDB's built-in year/month/day only accept DATE.
        self.w("_r._register_sas_date_udfs(_con)")
        self.w("_dml_tables = " + repr(dml_tables))
        # Register all DataFrames under a private name, then expose them either
        # as a table (DML target) or a view (read-only).
        self.w("for _n, _d in list(_DS.items()):")
        self.indent += 1
        self.w("_con.register('_pgdf_' + _n, _d)")
        self.w("if _n in _dml_tables:")
        self.indent += 1
        self.w("_con.execute(f'CREATE TABLE \"{_n}\" AS SELECT * FROM \"_pgdf_{_n}\"')")
        self.indent -= 1
        self.w("else:")
        self.indent += 1
        self.w("_con.execute(f'CREATE OR REPLACE VIEW \"{_n}\" AS SELECT * FROM \"_pgdf_{_n}\"')")
        self.indent -= 1
        self.indent -= 1
        # Build a SQL clause quoting helper: wraps bare identifiers that are
        # DuckDB reserved words.  This runs at code-gen time only on literal
        # SQL clause strings extracted from the parsed PROC SQL block.
        sqlite_libs = {
            lr: c for lr, c in self.db_libs.items()
            if "://" not in c and not os.path.isdir(c)
        }
        dir_libs = {
            lr: c for lr, c in self.db_libs.items()
            if "://" not in c and os.path.isdir(c)
        }
        if sqlite_libs:
            self.w("try:")
            self.indent += 1
            self.w("_con.execute('INSTALL sqlite; LOAD sqlite;')")
            for libref, conn in sqlite_libs.items():
                attach_sql = f"ATTACH {conn!r} AS {libref} (TYPE sqlite);"
                self.w(f"_con.execute({attach_sql!r})")
            self.indent -= 1
            self.w("except Exception as _e:")
            self.indent += 1
            self.w("print(f'warning: could not attach SQLite library: {_e}')")
            self.indent -= 1
        for libref, conn in dir_libs.items():
            self.w(f"_r.sql_attach_dir(_con, {libref!r}, {conn!r})")
        url_libs = [lr for lr, c in self.db_libs.items() if "://" in c]
        if url_libs:
            # Server-backed libraries can't be ATTACHed: scan the SQL text
            # for libref.table references and stage those tables as views.
            # Each read is guarded -- a libref-shaped table alias in the
            # query must not break it.
            seen: set = set()
            for _, stmt in proc.clauses:
                for m in re.finditer(r"(?i)(?<![\w$])([A-Za-z_]\w*)\.([A-Za-z_]\w*)", stmt):
                    lib, tbl = m.group(1).lower(), m.group(2).lower()
                    if lib in url_libs and (lib, tbl) not in seen:
                        seen.add((lib, tbl))
                        reg = f"_saslib_{lib}_{tbl}"
                        self.w("try:")
                        self.indent += 1
                        self.w(f"_con.execute('CREATE SCHEMA IF NOT EXISTS \"{lib}\"')")
                        self.w(f"_con.register({reg!r}, _r.db_read_table({lib!r}, {tbl!r}))")
                        self.w(f"_con.execute('CREATE OR REPLACE VIEW \"{lib}\".\"{tbl}\" AS SELECT * FROM \"{reg}\"')")
                        self.indent -= 1
                        self.w("except Exception as _e:")
                        self.indent += 1
                        self.w(f"print(f'warning: could not stage {lib}.{tbl}: ' + str(_e))")
                        self.indent -= 1
        for _, stmt in proc.clauses:
            # Skip SAS-only display statements that aren't SQL
            if re.match(r"(?i)\s*(title|footnote)\b", stmt):
                continue
            # Strip work. prefix so DuckDB finds tables registered without it
            clean_stmt = re.sub(r"(?i)\bwork\.", "", stmt)
            # Convert double-quoted string literals to single-quoted (SAS allows
            # both; DuckDB treats double quotes as identifiers)
            def _dq_to_sq(m):
                inner = m.group(1).replace("'", "''")
                return f"'{inner}'"
            clean_stmt = re.sub(r'"([^"]*)"', _dq_to_sq, clean_stmt)
            # Translate SAS type names to DuckDB types in ALTER TABLE ADD
            clean_stmt = re.sub(r"(?i)\bnum\b", "DOUBLE", clean_stmt)
            clean_stmt = re.sub(r"(?i)\bchar\b(?!\s*\()", "VARCHAR", clean_stmt)
            # Translate SAS SQL functions to DuckDB equivalents
            clean_stmt = re.sub(r"(?i)\bupcase\s*\(", "upper(", clean_stmt)
            clean_stmt = re.sub(r"(?i)\blowcase\s*\(", "lower(", clean_stmt)
            clean_stmt = re.sub(r"(?i)\bpropcase\s*\(", "initcap(", clean_stmt)
            clean_stmt = re.sub(r"(?i)\btrim\s*\(", "rtrim(", clean_stmt)
            clean_stmt = re.sub(r"(?i)\bstrip\s*\(", "trim(", clean_stmt)
            clean_stmt = re.sub(r"(?i)\bcompbl\s*\(", "regexp_replace(", clean_stmt)
            clean_stmt = re.sub(r"(?i)\bindex\s*\(", "instr(", clean_stmt)
            # SAS date/datetime functions called on DOUBLE (SAS date = days
            # since 1960-01-01) → redirect to registered SAS UDFs
            for _sas_dfn in ("year", "month", "day", "qtr", "week",
                              "hour", "minute", "second"):
                clean_stmt = re.sub(
                    r"(?i)\b" + _sas_dfn + r"\s*\(",
                    f"_sas_{_sas_dfn}(",
                    clean_stmt,
                )
            # Translate SAS comparison operators to SQL equivalents
            # (ne/lt/gt/le/ge/eq are SAS-only; DuckDB uses <>/</>/<=/>=/=)
            clean_stmt = re.sub(r"(?i)\bne\b", "<>", clean_stmt)
            clean_stmt = re.sub(r"(?i)\blt\b", "<", clean_stmt)
            clean_stmt = re.sub(r"(?i)\bgt\b", ">", clean_stmt)
            clean_stmt = re.sub(r"(?i)\ble\b", "<=", clean_stmt)
            clean_stmt = re.sub(r"(?i)\bge\b", ">=", clean_stmt)
            clean_stmt = re.sub(r"(?i)\beq\b", "=", clean_stmt)
            # Translate SAS logical operators to SQL equivalents
            clean_stmt = re.sub(r"(?i)\bnot\s+in\b", "NOT IN", clean_stmt)
            # SAS-specific CALCULATED keyword (references a column alias
            # in WHERE/HAVING) is not supported by DuckDB; strip it
            clean_stmt = re.sub(r"(?i)\bcalculated\b\s*", "", clean_stmt)
            # SAS column-alias FORMAT=, LABEL=, LENGTH= annotations in SELECT
            # are not SQL-standard and DuckDB rejects them; strip them
            # \S+? matches non-whitespace non-comma to avoid consuming ','
            clean_stmt = re.sub(
                r"(?i)\b(format|label|length)\s*=\s*[^\s,)]+",
                "",
                clean_stmt,
            )
            # SAS OUTER UNION CORR → DuckDB UNION ALL BY NAME
            # (aligns by column name, pads missing cols with NULL)
            clean_stmt = re.sub(
                r"(?i)\bouter\s+union\s+corr(?:esponding)?\b",
                "UNION ALL BY NAME",
                clean_stmt,
            )
            # SAS MONOTONIC() → DuckDB row_number() window function
            clean_stmt = re.sub(
                r"(?i)\bmonotonic\s*\(\s*\)",
                "row_number() OVER ()",
                clean_stmt,
            )
            # Quote unquoted table names that are DuckDB reserved keywords
            # (e.g. dataset named 'left' in FROM left → FROM "left")
            _duckdb_reserved = {
                "left", "right", "full", "cross", "inner", "outer",
                "natural", "join", "on", "where", "order", "group",
                "having", "select", "from", "table", "view", "index",
                "union", "intersect", "except", "values", "null",
                "true", "false", "case", "when", "then", "else", "end",
                "interval", "not", "and", "or", "is", "in", "between",
                "like", "exists", "distinct", "all", "as", "by",
                "limit", "offset", "over", "partition", "row",
                "rows", "range", "current", "primary", "key",
            }
            def _quote_reserved_table(m):
                kw, tbl, rest = m.group(1), m.group(2), m.group(3) or ""
                if tbl.lower() in _duckdb_reserved and not tbl.startswith('"'):
                    return f'{kw}"{tbl}"{rest}'
                return m.group(0)
            clean_stmt = re.sub(
                r"(?i)\b(from|join)\s+([A-Za-z_]\w*)(\s+(?:as\s+\w+|where\b|on\b|\w+))?",
                _quote_reserved_table,
                clean_stmt,
            )
            clean_stmt = re.sub(r"(?i)\blength\s*\(", "length(", clean_stmt)
            clean_stmt = re.sub(r"(?i)\bsubstr\s*\(", "substr(", clean_stmt)
            clean_stmt = re.sub(r"(?i)\bint\s*\(", "floor(", clean_stmt)
            clean_stmt = re.sub(r"(?i)\binput\s*\((.+?),\s*\w+\.\s*\)", r"try_cast(\1 AS DOUBLE)", clean_stmt)
            # Detect SELECT ... INTO :var[, :var2, ...] or :v1 - :vN
            m_into = re.match(
                r"(?is)^(\s*select\s+.+?)\s+into\s+(:.+?)\s+(from\s+.*)$",
                clean_stmt,
            )
            if m_into:
                select_part = m_into.group(1)
                into_clause = m_into.group(2)
                from_part = m_into.group(3)
                clean_stmt = f"{select_part} {from_part}"
                # Range form: :v1 - :v5
                m_range = re.match(r"(?i):([A-Za-z_]\w*)\s*-\s*:([A-Za-z_]\w*)\s*$", into_clause)
                # Comma list: :v1, :v2, :v3
                var_list = [v.strip().lstrip(':').lower()
                            for v in re.findall(r":([A-Za-z_]\w*)", into_clause)]
                if m_range:
                    var1 = m_range.group(1).lower()
                    var2 = m_range.group(2).lower()
                    num1 = re.search(r"\d+$", var1)
                    num2 = re.search(r"\d+$", var2)
                    if num1 and num2:
                        prefix = var1[:num1.start()]
                        range_code = f"range({num1.group()}, {int(num2.group()) + 1})"
                        self.w(f"_into_res = _con.execute({clean_stmt!r}).fetchall()")
                        self.w(f"for _into_i, _into_row in zip({range_code}, _into_res):")
                        self.indent += 1
                        self.w(f"_MACRO_SESSION.set_var({prefix!r} + str(_into_i), _r.sas_str(_into_row[0]).strip())")
                        self.indent -= 1
                        self.w("_res = None")
                    else:
                        self.w(f"_into_res = _con.execute({clean_stmt!r}).fetchone()")
                        self.w(f"if _into_res: _MACRO_SESSION.set_var({var_list[0]!r}, _r.sas_str(_into_res[0]).strip())")
                        self.w("_res = None")
                elif len(var_list) > 1:
                    # Comma-separated: each var gets one column from the single row
                    self.w(f"_into_res = _con.execute({clean_stmt!r}).fetchone()")
                    self.w("if _into_res:")
                    self.indent += 1
                    for _ci, _vname in enumerate(var_list):
                        self.w(f"_MACRO_SESSION.set_var({_vname!r}, _r.sas_str(_into_res[{_ci}] if len(_into_res) > {_ci} else _r.MISSING).strip())")
                    self.indent -= 1
                    self.w("_res = None")
                else:
                    # Single value — check for SEPARATED BY
                    var1 = var_list[0] if var_list else "tmp"
                    m_sep = re.search(r"(?i)\bseparated\s+by\s+(\"[^\"]*\"|'[^']*'|\S+)", into_clause)
                    if m_sep:
                        sep_raw = m_sep.group(1).strip("\"'")
                        self.w(f"_into_res = _con.execute({clean_stmt!r}).fetchall()")
                        self.w(f"_MACRO_SESSION.set_var({var1!r}, {sep_raw!r}.join(_r.sas_str(r[0]).strip() for r in _into_res))")
                    else:
                        self.w(f"_into_res = _con.execute({clean_stmt!r}).fetchone()")
                        self.w(f"if _into_res: _MACRO_SESSION.set_var({var1!r}, _r.sas_str(_into_res[0]).strip())")
                    self.w("_res = None")
                continue  # skip the default _res = _con.execute(...)
            m = re.match(r"(?is)^\s*create\s+table\s+([A-Za-z_][A-Za-z0-9_.]*)\s+as\s+(select.*)$", stmt)
            # DROP TABLE: our non-DML tables are DuckDB views, so try both
            m_drop = re.match(r"(?is)^\s*drop\s+table\s+([A-Za-z_][A-Za-z0-9_.]*)\s*;?$", stmt)
            if m_drop:
                tbl = normalize_dsname(m_drop.group(1))
                self.w("try:")
                self.indent += 1
                self.w(f"_con.execute('DROP TABLE IF EXISTS \"{tbl}\"')")
                self.indent -= 1
                self.w("except Exception: pass")
                self.w("try:")
                self.indent += 1
                self.w(f"_con.execute('DROP VIEW IF EXISTS \"{tbl}\"')")
                self.indent -= 1
                self.w("except Exception: pass")
                self.w(f"_DS.pop({tbl!r}, None)")
                self.w("_res = None")
            else:
                self.w(f"_res = _con.execute({clean_stmt!r})")
            if m:
                tbl = normalize_dsname(m.group(1))
                self.w(f"_DS[{tbl!r}] = _con.execute('select * from \"{tbl}\"').df()")
                self.last_ds_name = tbl
            elif re.match(r"(?is)^\s*(select|with\s)", stmt):
                self.w("if _res is not None: print(_res.df().to_string(index=False, na_rep='.', float_format=_r._sas_num_fmt))")
        # Write back any tables mutated by DML
        self.w("for _dml_tbl in _dml_tables:")
        self.indent += 1
        self.w("try:")
        self.indent += 1
        self.w("_DS[_dml_tbl] = _con.execute(f'SELECT * FROM \"{_dml_tbl}\"').df()")
        self.indent -= 1
        self.w("except Exception: pass")
        self.indent -= 1

    def _gen_proc_contents(self, proc: A.ProcStep):
        dsname = self._resolve_ds(proc)
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self.w(f"_cont_fmts = _FMT.get({dsname!r}, {{}})")
        self.w(f"_cont_lbls = _LBL.get({dsname!r}, {{}})")
        self.w(f"_cont_lens = _LEN.get({dsname!r}, {{}})")
        self.w(f"print()")
        self.w(f"print('The CONTENTS Procedure')")
        self.w(f"print()")
        self.w(f"print(f'Data Set Name   WORK.{dsname.upper():<30} Observations  {{len(_df)}}')")
        self.w(f"print(f'Member Type     DATA')")
        self.w(f"print()")
        self.w("print('  #   Variable   Type   Len   Format   Label')")
        self.w("print('  -   --------   ----   ---   ------   -----')")
        self.w("for _i, _c in enumerate(_df.columns, start=1):")
        self.indent += 1
        self.w("_dt = _df[_c].dtype")
        self.w("_typ = 'Char' if (_dt == object or str(_dt) in ('string','str')) else 'Num'")
        self.w("if _c in _cont_lens:")
        self.indent += 1
        self.w("_dlen = _cont_lens[_c]")
        self.indent -= 1
        self.w("elif _typ == 'Char' and len(_df) > 0:")
        self.indent += 1
        self.w("_dlen = int(_df[_c].dropna().astype(str).str.len().max()) if _df[_c].dropna().shape[0] > 0 else 1")
        self.indent -= 1
        self.w("else:")
        self.indent += 1
        self.w("_dlen = 8")
        self.indent -= 1
        self.w("_fmt = _cont_fmts.get(_c, '')")
        self.w("_lbl = _cont_lbls.get(_c, '')")
        self.w("print(f'  {_i:<3} {_c:<10} {_typ:<6} {_dlen:<5} {_fmt:<8} {_lbl}')")
        self.indent -= 1

    def _gen_proc_var(self, proc: A.ProcStep):
        """Generate the focused, read-only PROC VAR metadata report.

        The current runtime has durable per-dataset format and label maps
        (``_FMT``/``_LBL``), so LABEL and FORMAT statements are meaningful
        here.  It does not retain SAS variable lengths or informats after a
        DATA step; those statements are recognized and rejected explicitly
        instead of being allowed to look as though they changed descriptor
        metadata.  Character lengths in the report are therefore an honest
        observed-width estimate, and numeric columns use SAS's conventional
        8-byte representation.
        """
        allowed_options = {
            "data", "out", "noprint", "_data_options", "_extra",
            "_duplicate_options",
        }
        unknown_options = [key for key in proc.options if key not in allowed_options]
        if unknown_options:
            key = unknown_options[0]
            value = proc.options[key]
            detail = ""
            if key == "_extra":
                detail = " (unexpected PROC option token)"
            elif key == "_data_options":
                detail = " (DATA= dataset options are not supported)"
            rendered = "" if value is True else f"={value!r}"
            raise CodegenError(
                f"PROC VAR does not support option {key.upper()}{detail}{rendered}; "
                "supported options are DATA=, OUT=, and NOPRINT"
            )
        if proc.options.get("_extra"):
            raise CodegenError(
                "PROC VAR received unsupported or malformed PROC option token(s): "
                f"{proc.options['_extra']!r}"
            )
        if proc.options.get("_duplicate_options"):
            duplicates = ", ".join(
                sorted({str(key).upper() for key in proc.options["_duplicate_options"]})
            )
            raise CodegenError(
                f"PROC VAR option(s) may be specified only once: {duplicates}"
            )
        if proc.options.get("_data_options"):
            raise CodegenError(
                "PROC VAR supports only a plain DATA= member; DATA= dataset "
                f"options are not supported ({proc.options['_data_options']!r})"
            )

        data_raw = proc.options.get("data")
        if not isinstance(data_raw, str) or not data_raw.strip():
            raise CodegenError("PROC VAR requires DATA=<dataset>")
        data_raw = data_raw.strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)?", data_raw):
            raise CodegenError(
                f"PROC VAR DATA= has invalid dataset name {data_raw!r}"
            )
        dsname = normalize_dsname(data_raw)

        noprint = proc.options.get("noprint", False)
        if not isinstance(noprint, bool):
            raise CodegenError("PROC VAR NOPRINT is a flag and does not take a value")

        output_clauses = [payload for kind, payload in proc.clauses if kind == "output"]
        if len(output_clauses) > 1:
            raise CodegenError(
                "PROC VAR supports at most one OUTPUT statement"
            )
        proc_out_raw = proc.options.get("out")
        if proc_out_raw is not None and not isinstance(proc_out_raw, str):
            raise CodegenError("PROC VAR OUT= requires a dataset name")
        if isinstance(proc_out_raw, str):
            proc_out_raw = proc_out_raw.strip()
            if not proc_out_raw:
                raise CodegenError("PROC VAR OUT= requires a dataset name")
            if not re.fullmatch(
                r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)?",
                proc_out_raw,
            ):
                raise CodegenError(
                    f"PROC VAR OUT= has invalid dataset name {proc_out_raw!r}"
                )
            if normalize_dsname(proc_out_raw) == "_null_":
                raise CodegenError("PROC VAR OUT= cannot target _NULL_")

        # Validate the complete statement surface before resolving the input
        # frame.  In particular, an unknown statement must never be reduced to
        # a generic raw clause and silently ignored.
        for kind, payload in proc.clauses:
            if kind == "unsupported":
                detail = ""
                if isinstance(payload, dict):
                    detail = str(payload.get("raw", "")).strip()
                    name = str(payload.get("name", "unknown")).upper()
                else:
                    name = str(kind).upper()
                    detail = str(payload)
                suffix = f" ({detail})" if detail else ""
                raise CodegenError(
                    f"PROC VAR statement {name} is not supported{suffix}; supported "
                    "statements are LABEL, FORMAT, and OUTPUT"
                )
            if kind not in {"length", "label", "format", "informat", "output"}:
                raise CodegenError(
                    f"PROC VAR statement {kind.upper()} is not supported; supported "
                    "statements are LABEL, FORMAT, and OUTPUT"
                )

        def collect_metadata(statement: str) -> list:
            entries: list = []
            for kind, payload in proc.clauses:
                if kind != statement:
                    continue
                if not isinstance(payload, list):
                    raise CodegenError(
                        f"PROC VAR {statement.upper()} has an invalid AST payload"
                    )
                entries.extend(payload)
            seen: set[str] = set()
            for entry in entries:
                if not isinstance(entry, (tuple, list)) or not entry:
                    raise CodegenError(
                        f"PROC VAR {statement.upper()} contains a malformed metadata entry"
                    )
                name = str(entry[0]).lower()
                if not re.fullmatch(r"[a-z_][a-z0-9_]*", name):
                    raise CodegenError(
                        f"PROC VAR {statement.upper()} has invalid variable name {entry[0]!r}"
                    )
                if name in seen:
                    raise CodegenError(
                        f"PROC VAR {statement.upper()} contains duplicate variable name {name!r}"
                    )
                seen.add(name)
            return entries

        # Check duplicate names in the parsed-but-unsupported metadata forms
        # too.  This keeps the focused duplicate-name diagnostic useful even
        # when a caller also supplied an unsupported statement.
        for metadata_kind in ("length", "informat"):
            seen_metadata: set[str] = set()
            for kind, payload in proc.clauses:
                if kind != metadata_kind:
                    continue
                if not isinstance(payload, list):
                    raise CodegenError(
                        f"PROC VAR {metadata_kind.upper()} has an invalid AST payload"
                    )
                for entry in payload:
                    if not isinstance(entry, (tuple, list)) or not entry:
                        raise CodegenError(
                            f"PROC VAR {metadata_kind.upper()} contains a malformed metadata entry"
                        )
                    name = str(entry[0]).lower()
                    if name in seen_metadata:
                        raise CodegenError(
                            f"PROC VAR {metadata_kind.upper()} contains duplicate variable name {name!r}"
                        )
                    seen_metadata.add(name)

        # LENGTH and INFORMAT are parsed so their unsupported nature is
        # explicit at code-generation time; do not silently treat them as
        # DATA-step declarations or report fabricated metadata.
        for kind, _payload in proc.clauses:
            if kind == "length":
                raise CodegenError(
                    "PROC VAR LENGTH statements are not supported: this runtime "
                    "does not retain SAS variable lengths after a DATA step; "
                    "reported LENGTH values are derived from the stored pandas data"
                )
            if kind == "informat":
                raise CodegenError(
                    "PROC VAR INFORMAT statements are not supported: this runtime "
                    "does not retain SAS informats as dataset metadata; only "
                    "existing FORMAT metadata is available"
                )

        label_entries = collect_metadata("label")
        format_entries = collect_metadata("format")
        labels = {
            str(name).lower(): str(value)
            for name, value in label_entries
        }
        formats = {
            str(name).lower(): str(fmt)
            for name, fmt in format_entries
        }

        out_raw = proc_out_raw
        if output_clauses:
            output = output_clauses[0]
            if not isinstance(output, dict):
                raise CodegenError("PROC VAR OUTPUT has an invalid AST payload")
            if output.get("unsupported"):
                tokens = ", ".join(str(item) for item in output["unsupported"])
                raise CodegenError(
                    f"PROC VAR OUTPUT supports only OUT=; unsupported token(s): {tokens}"
                )
            if output.get("duplicate_out"):
                raise CodegenError("PROC VAR OUTPUT OUT= may be specified only once")
            if out_raw is not None:
                raise CodegenError(
                    "PROC VAR OUT= may be specified either on the PROC statement "
                    "or in OUTPUT, not both"
                )
            out_raw = output.get("out_raw")
            if not isinstance(out_raw, str) or not out_raw.strip():
                raise CodegenError("PROC VAR OUTPUT requires OUT=<dataset>")
            out_raw = out_raw.strip()
            if not re.fullmatch(
                r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)?",
                out_raw,
            ):
                raise CodegenError(
                    f"PROC VAR OUTPUT OUT= has invalid dataset name {out_raw!r}"
                )
            if normalize_dsname(out_raw) == "_null_":
                raise CodegenError("PROC VAR OUTPUT OUT= cannot target _NULL_")

        source_expr = self._proc_src(proc, dsname)
        self.w(
            f"_var_meta = _r.proc_var_metadata({source_expr}, "
            f"formats=dict(_FMT.get({dsname!r}, {{}}), **{formats!r}), "
            f"labels=dict(_LBL.get({dsname!r}, {{}}), **{labels!r}), "
            f"format_overrides={formats!r}, label_overrides={labels!r}, "
            f"dataset_name={dsname!r}, noprint={noprint!r})"
        )
        if out_raw is not None:
            self._store_out(out_raw, normalize_dsname(out_raw), "_var_meta")

    def _apply_inline_title_clauses(self, proc: A.ProcStep) -> None:
        """Generate code to apply any inline TITLE/FOOTNOTE clauses from a PROC."""
        for ck, cv in proc.clauses:
            if ck not in ("title", "footnote"):
                continue
            var = "_TITLES" if ck == "title" else "_FOOTNOTES"
            # cv is raw like "title 'text';" or "title2 'more';" or "title;"
            m = re.match(r"(?i)(?:title|footnote)(\d*)\s*(?:'([^']*)'|\"([^\"]*)\")?", cv.strip())
            if not m:
                continue
            slot = int(m.group(1)) - 1 if m.group(1) else 0
            text = m.group(2) if m.group(2) is not None else (m.group(3) if m.group(3) is not None else "")
            self.w(f"for _i in range({slot}, 10): {var}[_i] = ''")
            self.w(f"{var}[{slot}] = {text!r}")

    def _gen_proc_print(self, proc: A.ProcStep):
        dsname = self._resolve_ds(proc)
        self.w(f"_df = {self._proc_src(proc, dsname)}.reset_index(drop=True)")
        # Preserve original 1-based obs numbers before WHERE/OBS filtering
        self.w("_df.index = range(1, len(_df) + 1)")
        self._gen_proc_filters(proc, obs_by_index=True)
        self._apply_inline_title_clauses(proc)
        self.w("for _t in _TITLES:")
        self.indent += 1
        self.w("if _t: print(_t)")
        self.indent -= 1
        var_clause = self._clause(proc, "var")
        id_clause = self._clause(proc, "id")
        by_clause = self._clause(proc, "by")
        id_cols_all = [n for n, _ in id_clause] if id_clause else []
        by_cols = [n for n, _ in by_clause] if by_clause else []
        id_only_cols = []
        by_only_cols = []
        if var_clause:
            cols = [n for n, _ in var_clause]
            # An ID or BY variable is shown (as the row label, or the
            # "--- var=value ---" group header) even if it wasn't
            # requested via VAR -- both must survive this column
            # subsetting, so pull them along here and drop them again
            # after indexing/grouping below.
            id_only_cols = [c for c in id_cols_all if c not in cols]
            by_only_cols = [c for c in by_cols if c not in cols and c not in id_only_cols]
            keep_cols = cols + id_only_cols + by_only_cols
            self.w(f"_req = {cols!r}")
            self.w("_col_map = {str(c).lower(): c for c in _df.columns}")
            self.w("_miss = [c for c in _req if c.lower() not in _col_map]")
            self.w("if _miss: print(f\"warning: PROC PRINT VAR not found: {', '.join(_miss)}\")")
            self.w(f"_df = _df[[_col_map[c.lower()] for c in {keep_cols!r} if c.lower() in _col_map]]")
        if proc.options.get("round") is True:
            self.w("_df = _df.copy()")
            self.w("for _rc in _df.select_dtypes(include='number').columns:")
            self.indent += 1
            self.w("_df[_rc] = _df[_rc].round(0)")
            self.indent -= 1
        self.w(f"_fmts = dict(_FMT.get({dsname!r}, {{}}))")
        fmt_clause = self._clause(proc, "format")
        if fmt_clause:
            inline = {v: f for v, f in fmt_clause}
            self.w(f"_fmts.update({inline!r})")
            self.w(f"_FMT[{dsname!r}] = dict(_fmts)")
        if by_cols:
            self.w("_by_map = {str(c).lower(): c for c in _df.columns}")
            self.w(f"_bycols = [_by_map[c.lower()] for c in {by_cols!r} if c.lower() in _by_map]")
            self.w(f"_bymiss = [c for c in {by_cols!r} if c.lower() not in _by_map]")
            self.w("if _bymiss: print(f\"warning: PROC PRINT BY not found: {', '.join(_bymiss)}\")")
            self.w("if _bycols:")
            self.indent += 1
            self.w("_df = _df.sort_values(by=_bycols, kind='mergesort')")
            self.w("_df.index = range(1, len(_df) + 1)")
            self.indent -= 1
        sum_clause = self._clause(proc, "sum")
        sum_vars = []
        if isinstance(sum_clause, str):
            sum_vars = [t for t in re.split(r"[\s,;]+", sum_clause.strip().lower()) if t and t != "sum"]
        # Factor the per-table rendering into a helper so BY groups can
        # reuse it (each BY value gets its own table + subtotal).
        self.w("def _print_pf(_pf):")
        self.indent += 1
        if by_only_cols:
            self.w(f"_pf = _pf.drop(columns=[c for c in {by_only_cols!r} if c in _pf.columns])")
        # Compute SUM totals from original numeric values BEFORE applying formats
        # (applying a dollar/comma format converts columns to object dtype, making
        # pd.to_numeric coerce fail and return NaN, so sum → 0).
        if sum_vars:
            self.w(f"_pre_sum = {{}}")
            for _c in sum_vars:
                self.w(f"if {_c!r} in _pf.columns:")
                self.indent += 1
                self.w(f"_pre_sum[{_c!r}] = pd.to_numeric(_pf[{_c!r}], errors='coerce').sum()")
                self.indent -= 1
        self.w("for _c, _fmt in _fmts.items():")
        self.indent += 1
        self.w("if _c in _pf.columns:")
        self.indent += 1
        self.w("_pf[_c] = _pf[_c].map(lambda v: _r.apply_format(v, _fmt))")
        self.indent -= 1
        self.indent -= 1
        if id_cols_all:
            # ID column(s) always serve as the row identifier (whether or not
            # NOOBS is set); NOOBS only suppresses the automatic "Obs" column.
            self.w(f"_idcols = [c for c in {id_cols_all!r} if c in _pf.columns]")
            self.w("if _idcols:")
            self.indent += 1
            self.w("_pf.index = _pf[_idcols].apply(lambda s: ' '.join(_r._sas_num_fmt(v) if isinstance(v, float) else str(v) for v in s), axis=1)")
            self.w("_pf.index.name = ' '.join(_idcols)")
            # Drop ID columns from the data body — they are already the index.
            self.w("_pf = _pf.drop(columns=_idcols)")
            self.indent -= 1
            self.w("else:")
            self.indent += 1
            self.w("_pf.index.name = None if " + repr(bool(proc.options.get("noobs"))) + " else 'Obs'")
            self.indent -= 1
        elif not proc.options.get("noobs"):
            self.w("_pf.index.name = 'Obs'")
        if sum_vars:
            # Build the Total row: numeric for sum vars, empty for string cols,
            # NaN for other numeric cols.  Using NaN (not '') for numeric avoids
            # upcasting those columns to object dtype (which breaks float_format).
            # Use _pre_sum (computed before formatting) to get the real numeric sums.
            self.w("_tot_dict = {c: ('' if _pf[c].dtype == object or str(_pf[c].dtype) in ('string','str') else float('nan')) for c in _pf.columns}")
            for _c in sum_vars:
                self.w(f"if {_c!r} in _pre_sum:")
                self.indent += 1
                self.w(f"_tot_dict[{_c!r}] = _r.apply_format(_pre_sum[{_c!r}], _fmts.get({_c!r}, '')) if {_c!r} in _fmts else _pre_sum[{_c!r}]")
                self.indent -= 1
            self.w("_pf.loc['Total'] = _tot_dict")
            if proc.options.get("noobs"):
                # index (and its 'Total' label) is hidden with NOOBS, so
                # stamp the label into the first column instead
                self.w("_v0 = _pf.iloc[-1, 0]")
                self.w("if len(_pf) and (str(_v0) in ('', 'nan', 'NaN', 'None') or (isinstance(_v0, float) and _v0 != _v0)):")
                self.indent += 1
                self.w("_pf.iloc[-1, 0] = 'Total'")
                self.indent -= 1
        # Apply labels as column headers only when LABEL option is set (SAS default is no labels)
        use_labels = bool(proc.options.get("label"))
        if use_labels:
            self.w(f"_lbls = dict(_LBL.get({dsname!r}, {{}}))")
            # Also apply any inline LABEL statement within this PROC PRINT
            lbl_clause = self._clause(proc, "label")
            if lbl_clause and isinstance(lbl_clause, str):
                # Parse "label var1 = 'Lab1' var2 = 'Lab2';" string
                inline_lbls: dict = {}
                _lbl_text = re.sub(r"(?i)^\s*label\s+", "", lbl_clause.rstrip(";").strip())
                for _m in re.finditer(r"(\w+)\s*=\s*(?:'([^']*)'|\"([^\"]*)\")", _lbl_text):
                    _vn = _m.group(1).lower()
                    _lt = _m.group(2) if _m.group(2) is not None else _m.group(3)
                    inline_lbls[_vn] = _lt
                if inline_lbls:
                    self.w(f"_lbls.update({inline_lbls!r})")
            self.w("if _lbls: _pf = _pf.rename(columns=_lbls)")
        if proc.options.get("noobs") and not id_cols_all:
            # NOOBS with no ID: suppress the index column entirely
            self.w("print(_pf.to_string(index=False, na_rep='.', float_format=_r._sas_num_fmt))")
        else:
            # sas_print_df merges the named index line onto the header line
            # so "Obs" appears as the first column header (SAS format).
            # When NOOBS+ID, the ID value is still printed (index=True) but
            # the index name is None so no "Obs" header appears.
            self.w("_r.sas_print_df(_pf, na_rep='.', float_format=_r._sas_num_fmt)")
        self.indent -= 1
        if by_cols:
            self.w("if _bycols:")
            self.indent += 1
            self.w("for _bkey, _bdf in _df.groupby(_bycols, dropna=False):")
            self.indent += 1
            self.w("_bkey = _bkey if isinstance(_bkey, tuple) else (_bkey,)")
            self.w("_blab = ', '.join(f'{c}={_r.sas_str(v)}' for c, v in zip(_bycols, _bkey))")
            self.w("print(f'--- {_blab} ---')")
            # Drop the BY columns from detail rows; their values are shown in the header.
            self.w("_bdf = _bdf.drop(columns=[c for c in _bycols if c in _bdf.columns])")
            self.w("_print_pf(_bdf.copy())")
            self.indent -= 1
            self.indent -= 1
            self.w("else:")
            self.indent += 1
            self.w("_print_pf(_df.copy())")
            self.indent -= 1
        else:
            self.w("_print_pf(_df.copy())")
        # N option: print the row count after the table
        if proc.options.get("n") not in (None, False, "0", 0):
            self.w(f"print(f'N = {{len(_df)}}')")
        self.w("for _f in _FOOTNOTES:")
        self.indent += 1
        self.w("if _f: print(_f)")
        self.indent -= 1

    def _gen_proc_sort(self, proc: A.ProcStep):
        dsname = self._resolve_ds(proc)
        out = normalize_dsname(proc.options["out"]) if isinstance(proc.options.get("out"), str) else dsname
        by_clause = self._clause(proc, "by")
        if not by_clause:
            raise CodegenError("PROC SORT requires a BY statement")
        cols = [n for n, _ in by_clause]
        ascending = [not desc for _, desc in by_clause]
        self.w(f"_df = ({self._proc_src(proc, dsname)}).copy()")
        self._gen_proc_filters(proc)
        sortseq = proc.options.get("sortseq", proc.options.get("trantab"))
        if sortseq is not None:
            if sortseq is True or not isinstance(sortseq, str) or not sortseq.strip():
                raise CodegenError("PROC SORT SORTSEQ= requires a named translation table")
            self.w(
                f"_df = _r.apply_translation_table(_df, {cols!r}, {sortseq.strip()!r}, "
                f"ascending={ascending!r})"
            )
        else:
            self.w(f"_df = _df.sort_values(by={cols!r}, ascending={ascending!r}, kind='mergesort')")
        dupout_raw = proc.options.get("dupout") if isinstance(proc.options.get("dupout"), str) else None
        if proc.options.get("nodupkey"):
            if dupout_raw:
                self.w(f"_dups = _df[_df.duplicated(subset={cols!r}, keep='first')]")
            self.w(f"_df = _df.drop_duplicates(subset={cols!r}, keep='first')")
        elif proc.options.get("nodup") or proc.options.get("noduprecs") or proc.options.get("noduplicates"):
            if dupout_raw:
                self.w("_dups = _df[_df.duplicated(keep='first')]")
            self.w("_df = _df.drop_duplicates(keep='first')")
        self.w("_df = _df.reset_index(drop=True)")
        if dupout_raw:
            self._store_out(dupout_raw, normalize_dsname(dupout_raw), "_dups")
        if out != dsname:
            self.w(f"if {dsname!r} in _FMT: _FMT[{out!r}] = _FMT[{dsname!r}]")
            self.w(f"if {dsname!r} in _LBL: _LBL[{out!r}] = _LBL[{dsname!r}]")
        self._store_out(
            proc.options.get("out") if isinstance(proc.options.get("out"), str) else None,
            out, "_df",
        )

    @staticmethod
    def _validate_means_alpha(proc: A.ProcStep) -> float:
        """Return PROC MEANS/SUMMARY's validated significance level."""
        label = f"PROC {proc.name.upper()} ALPHA="
        if "alpha" not in proc.options:
            return 0.05

        raw = proc.options["alpha"]
        if raw is None or (isinstance(raw, str) and raw.strip() in {"", "."}):
            raise CodegenError(
                f"{label} requires a finite numeric value strictly between 0 and 1"
            )
        if isinstance(raw, bool):
            raise CodegenError(f"{label} must be finite and numeric")
        try:
            alpha = float(raw)
        except (TypeError, ValueError, OverflowError):
            raise CodegenError(
                f"{label} must be finite and numeric, got {raw!r}"
            ) from None
        if not math.isfinite(alpha):
            raise CodegenError(f"{label} must be finite, got {raw!r}")
        if not 0.0 < alpha < 1.0:
            raise CodegenError(
                f"{label} must be strictly between 0 and 1, got {raw!r}"
            )
        return alpha

    def _requested_stats(self, proc: A.ProcStep) -> list:
        requested = []
        for s in list(_STAT_EXPR) + ["clm"]:
            if proc.options.get(s) is True:
                if s == "clm":
                    if "lclm" not in requested:
                        requested.append("lclm")
                    if "uclm" not in requested:
                        requested.append("uclm")
                elif s not in requested:
                    requested.append(s)
        return requested or list(_DEFAULT_MEANS_STATS)

    @staticmethod
    def _means_combos(proc: A.ProcStep, class_list: list) -> list:
        """CLASS-variable combinations from TYPES/WAYS statements; default
        is the single full-interaction combo (existing behavior)."""
        combos: list = []
        for k, raw in proc.clauses:
            if k == "types" and isinstance(raw, str):
                body = re.sub(r"(?i)^\s*types\b", "", raw).strip().rstrip(";")
                for tok in body.split():
                    if tok.strip("();") == "":
                        # () means the overall (empty) combo
                        if [] not in combos:
                            combos.append([])
                        continue
                    combo = [v.lower() for v in tok.split("*") if v]
                    combo = [v for v in combo if v in class_list]
                    if combo not in combos:
                        combos.append(combo)
            elif k == "ways" and isinstance(raw, str):
                body = re.sub(r"(?i)^\s*ways\b", "", raw).strip().rstrip(";")
                for tok in body.split():
                    try:
                        n = int(tok.rstrip(";"))
                    except ValueError:
                        continue
                    if n <= 0:
                        if [] not in combos:
                            combos.append([])
                    else:
                        for combo in itertools.combinations(class_list, min(n, len(class_list))):
                            if list(combo) not in combos:
                                combos.append(list(combo))
        return combos or [class_list]

    def _gen_proc_means(self, proc: A.ProcStep):
        alpha = self._validate_means_alpha(proc)
        dsname = self._resolve_ds(proc)
        raw_class_clause = self._clause(proc, "class")
        by_only_clause = self._clause(proc, "by") if not raw_class_clause else None
        class_clause = raw_class_clause or by_only_clause
        # BY-only mode: simpler grouping without _TYPE_/_FREQ_ all-subsets
        by_only_mode = bool(by_only_clause and not raw_class_clause)
        var_clause = self._clause(proc, "var")
        output_clause = self._clause(proc, "output")
        stat_names = self._requested_stats(proc)
        # Also compute any stats needed by the OUTPUT clause
        if output_clause:
            for statkw, _var, _newname in output_clause.get("stats", []):
                if statkw in _STAT_EXPR and statkw not in stat_names:
                    stat_names = list(stat_names) + [statkw]
        freq_clause = self._clause(proc, "freq")
        freq_var = freq_clause[0][0] if freq_clause else None
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        # FREQ statement: expand rows by frequency weight before analysis
        if freq_var:
            self.w(f"if {freq_var!r} in _df.columns:")
            self.indent += 1
            self.w(f"_freq_wt = pd.to_numeric(_df[{freq_var!r}], errors='coerce').fillna(0).astype(int).clip(lower=0)")
            self.w("_df = _df.loc[_df.index.repeat(_freq_wt)].reset_index(drop=True)")
            self.indent -= 1
        if var_clause:
            var_list = [n for n, _ in var_clause]
        else:
            self.w("_var_list = [c for c in _df.columns if pd.api.types.is_numeric_dtype(_df[c])]")
            var_list = None
        vl = repr(var_list) if var_list is not None else "_var_list"
        class_list = [n for n, _ in class_clause] if class_clause else []
        combos = self._means_combos(proc, class_list) if class_list else [[]]
        # For CLASS-based output, default generates ALL subsets of class vars
        # (_type_ from 0 to 2^n - 1) unless TYPES/WAYS explicitly controls the combos.
        # BY-only mode: no all-subsets, just the one full grouping.
        has_types_or_ways = any(k in ("types", "ways") for k, _ in proc.clauses)
        nway = "nway" in (proc.options or {})
        if class_list and nway:
            # NWAY: only the full combination of all CLASS variables
            combos = [class_list]
        elif class_list and not has_types_or_ways and not by_only_mode:
            # Generate all 2^n subsets in bitmask order (0=overall, ..., full)
            n_cls = len(class_list)
            combos = []
            for bits in range(2 ** n_cls):
                combo = [class_list[i] for i in range(n_cls) if bits & (1 << (n_cls - 1 - i))]
                combos.append(combo)
        elif by_only_mode:
            # BY only: one combo = all BY vars grouped together
            combos = [class_list] if class_list else [[]]
        weight_clause = self._clause(proc, "weight")
        weight_var = weight_clause[0][0] if weight_clause else None

        # Bitmask for each combo based on its position in class_list
        # combo=[] → _type_=0; combo=class_list → _type_=2^len-1 (all bits set)
        def _type_for_combo(combo, cl):
            bits = 0
            for i, v in enumerate(cl):
                if v in combo:
                    bits |= (1 << (len(cl) - 1 - i))
            return bits

        chartype = bool(proc.options.get("chartype"))

        self.w(f"_means_alpha = {alpha!r}")
        self.w("_rows = []")
        for combo in combos:
            type_val = _type_for_combo(combo, class_list)
            if combo:
                self.w(f"for _key, _grp in _df.groupby({combo!r}, dropna=False):")
                self.indent += 1
                self.w("_key = _key if isinstance(_key, tuple) else (_key,)")
                self.w(f"_row = dict(zip({combo!r}, _key))")
            else:
                self.w("for _grp in [_df]:")
                self.indent += 1
                self.w("_row = {}")
            if not by_only_mode:
                if chartype and class_list:
                    type_str = format(type_val, f"0{len(class_list)}b")
                    self.w(f"_row['_type_'] = {type_str!r}")
                else:
                    self.w(f"_row['_type_'] = {type_val}")
                self.w("_row['_freq_'] = len(_grp)")
            self.w(f"for _v in {vl}:")
            self.indent += 1
            if weight_var:
                self.w(f"_mask = _grp[_v].notna() & _grp.get({weight_var!r}, pd.Series(1.0, index=_grp.index)).notna()")
                self.w(f"_s = _grp[_v][_mask]")
                self.w(f"_sw = _grp.get({weight_var!r}, pd.Series(1.0, index=_grp.index))[_mask]")
                self.w(f"_sw_sum = float(_sw.sum())")
                self.w(f"_wmean = float((_s * _sw).sum() / _sw_sum) if _sw_sum else float('nan')")
                # for weighted stats, substitute _s expressions with weighted versions
                _weighted_stat_expr = {
                    "n":       "float(len(_s))",
                    "mean":    "_wmean",
                    "sum":     "float((_s * _sw).sum())",
                    "sumwgt":  "_sw_sum",
                    "nmiss":   "float(len(_grp[_v]) - len(_s))",
                    "nobs":    "float(len(_grp[_v]))",
                    "min":     "_s.min() if len(_s) else float('nan')",
                    "max":     "_s.max() if len(_s) else float('nan')",
                    "std":     "float((_sw * (_s - _wmean)**2).sum() / (_sw_sum - 1))**0.5 if len(_s) > 1 and _sw_sum > 1 else float('nan')",
                    "var":     "float((_sw * (_s - _wmean)**2).sum() / (_sw_sum - 1)) if len(_s) > 1 and _sw_sum > 1 else float('nan')",
                    "median":  "_s.median() if len(_s) else float('nan')",
                }
                for stat in stat_names:
                    expr = _weighted_stat_expr.get(stat, _STAT_EXPR.get(stat, "float('nan')"))
                    self.w(f"_row[_v + '_{stat}'] = {expr}")
            else:
                self.w("_s = _grp[_v].dropna()")
                for stat in stat_names:
                    self.w(f"_row[_v + '_{stat}'] = {_STAT_EXPR[stat]}")
            self.indent -= 1
            self.w("_rows.append(_row)")
            self.indent -= 1

        # Print in SAS tall format: one row per (class-group, variable)
        noprint = bool(proc.options.get("noprint"))
        maxdec_raw = proc.options.get("maxdec")
        try:
            maxdec = int(maxdec_raw) if maxdec_raw is not None else None
        except (TypeError, ValueError):
            maxdec = None
        stat_labels = [_STAT_LABEL.get(s, s.upper()) for s in stat_names]
        if not noprint:
            self._apply_inline_title_clauses(proc)
            self.w("for _t in _TITLES:")
            self.indent += 1
            self.w("if _t: print(_t)")
            self.indent -= 1
            self.w("print('\\nThe MEANS Procedure\\n')")
            self.w("_disp_rows = []")
            self.w(f"for _r2 in _rows:")
            self.indent += 1
            self.w(f"for _v2 in {vl}:")
            self.indent += 1
            self.w("_d2 = {}")
            for cls in class_list:
                self.w(f"_d2[{cls!r}] = _r2.get({cls!r})")
            self.w("_d2['Variable'] = _v2")
            for stat, lbl in zip(stat_names, stat_labels):
                self.w(f"_d2[{lbl!r}] = _r2.get(_v2 + '_{stat}')")
            self.w("_disp_rows.append(_d2)")
            self.indent -= 1
            self.indent -= 1
            if maxdec is not None:
                self.w(f"print(pd.DataFrame(_disp_rows).to_string(index=False, na_rep='.', float_format=lambda v: (f'{{int(v)}}' if v == int(v) and abs(v) < 1e15 else f'{{v:.{maxdec}f}}')))")
            else:
                self.w("print(pd.DataFrame(_disp_rows).to_string(index=False, na_rep='.', float_format=_r._sas_num_fmt))")
            self.w("print()")
        if output_clause and output_clause.get("out"):
            self._apply_output_rename(output_clause, var_list, class_list)
            out = output_clause["out"]
            self._store_out(output_clause.get("out_raw"), out, "pd.DataFrame(_rows)")

    def _apply_output_rename(self, output_clause: dict, var_list, class_list=None):
        renames: dict[str, str] = {}
        keep_cols: set[str] = set()
        stat_entries = output_clause.get("stats", [])
        unsupported = [t.lower() for t in output_clause.get("unsupported_tokens", [])]
        autoname = "autoname" in unsupported
        for entry in stat_entries:
            statkw, var, newname_or_names = entry
            if var is not None:
                orig = f"{var}_{statkw}"
                newname = newname_or_names if newname_or_names else orig
                if newname and newname != orig:
                    renames[orig] = newname
                keep_cols.add(newname if newname else orig)
            elif var_list and isinstance(newname_or_names, list):
                if newname_or_names:
                    for v, newname in zip(var_list, newname_or_names):
                        orig = f"{v}_{statkw}"
                        if newname and newname != orig:
                            renames[orig] = newname
                        keep_cols.add(newname if newname else orig)
                elif autoname:
                    # AUTONAME with no explicit names: keep {var}_{stat} as-is
                    for v in var_list:
                        keep_cols.add(f"{v}_{statkw}")
                else:
                    # No explicit names and no AUTONAME: SAS renames to var itself
                    # (mean of x → x, mean of y → y); only keep those columns
                    for v in var_list:
                        orig = f"{v}_{statkw}"
                        renames[orig] = v
                        keep_cols.add(v)
        if renames:
            mapping_lit = repr(renames)
            line = ("_rows = [{" + mapping_lit + ".get(k, k): v for k, v in r.items()} for r in _rows]")
            self.w(line)
        # Only subset columns when specific stats were listed in OUTPUT clause;
        # an empty OUTPUT OUT=ds keeps all computed stats.
        if stat_entries and keep_cols:
            class_cols = set(class_list or []) | {"_type_", "_freq_"}
            keep_lit = repr(sorted(keep_cols | class_cols))
            self.w(f"_rows = [{{k: v for k, v in r.items() if k in {keep_lit}}} for r in _rows]")

    @staticmethod
    def _parse_freq_testp_option(table_opts: str):
        """Parse a TABLES ``TESTP=(...)`` option for one-way PROC FREQ.

        TABLES options are retained as raw text by the general PROC parser.
        Keep the list grammar strict here rather than accepting a partially
        numeric value and silently changing the null hypothesis.  SAS accepts
        blanks or commas between the values, and the values themselves may use
        ordinary signed decimal/scientific notation.
        """
        text = re.sub(r"/\*.*?\*/", " ", table_opts or "", flags=re.S)
        matches = list(re.finditer(
            r"(?i)(?<![A-Za-z0-9_])TESTP(?![A-Za-z0-9_])", text
        ))
        if not matches:
            return None
        if len(matches) > 1:
            raise CodegenError("PROC FREQ TESTP= may be specified only once")

        match = matches[0]
        pos = match.end()
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos >= len(text) or text[pos] != "=":
            raise CodegenError(
                "PROC FREQ TESTP= requires a parenthesized list of numeric "
                "proportions separated by blanks or commas"
            )
        pos += 1
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos >= len(text) or text[pos] != "(":
            raise CodegenError(
                "PROC FREQ TESTP= requires a parenthesized list of numeric "
                "proportions separated by blanks or commas"
            )

        close = text.find(")", pos + 1)
        if close < 0:
            raise CodegenError(
                "PROC FREQ TESTP= has an unterminated parenthesized list"
            )
        body = text[pos + 1:close]
        if "(" in body or ")" in body:
            raise CodegenError(
                "PROC FREQ TESTP= must be a parenthesized list of numeric "
                "proportions separated by blanks or commas"
            )
        stripped = body.strip()
        if not stripped:
            raise CodegenError(
                "PROC FREQ TESTP= must contain at least one proportion"
            )

        # A comma is a separator, so a leading/trailing comma or two commas
        # in one separator run is malformed.  Whitespace around a single comma
        # remains valid (``0.2 , 0.8``).
        if stripped.startswith(",") or stripped.endswith(","):
            raise CodegenError(
                "PROC FREQ TESTP= has a malformed proportion list; separate "
                "values with blanks or commas"
            )
        separator_runs = re.findall(r"[,\s]+", body)
        if any(run.count(",") > 1 for run in separator_runs):
            raise CodegenError(
                "PROC FREQ TESTP= has a malformed proportion list; separate "
                "values with blanks or commas"
            )
        parts = [part for part in re.split(r"[,\s]+", stripped) if part]
        number = re.compile(
            r"[+-]?(?:(?:\d+(?:\.\d*)?)|(?:\.\d+))(?:[eE][+-]?\d+)?"
        )
        values = []
        nonfinite_words = {
            "nan", "+nan", "-nan", "inf", "+inf", "-inf",
            "infinity", "+infinity", "-infinity",
        }
        for part in parts:
            if part.lower() in nonfinite_words:
                raise CodegenError(
                    f"PROC FREQ TESTP= proportions must be finite; got {part!r}"
                )
            if number.fullmatch(part) is None:
                raise CodegenError(
                    "PROC FREQ TESTP= must be a parenthesized list of numeric "
                    f"proportions; got {part!r}"
                )
            values.append(float(part))

        # A second closing parenthesis or a value glued directly to the list
        # is almost always an omitted option separator.  Reject it rather than
        # accepting a prefix of malformed input.
        after = text[close + 1:]
        if after and not after[0].isspace():
            raise CodegenError(
                "PROC FREQ TESTP= has trailing text after its parenthesized "
                "proportion list"
            )

        try:
            # Keep the finite/nonnegative/sum checks in one runtime helper so
            # direct runtime callers and generated code use identical rules.
            return list(_rt._validate_freq_testp(values))
        except ValueError as exc:
            raise CodegenError(str(exc)) from None

    def _gen_proc_freq(self, proc: A.ProcStep):
        dsname = self._resolve_ds(proc)
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        # PROC FREQ permits more than one TABLES statement in a step.  Keep
        # each statement's options attached to its own request(s); otherwise a
        # CHISQ= option on the first table would incorrectly be applied to a
        # later n-way table.
        tables_clauses = [
            raw for key, raw in proc.clauses
            if key == "tables" and isinstance(raw, str) and raw.strip()
        ]
        if tables_clauses:
            raw_table_specs = []
            for raw in tables_clauses:
                request_part, separator, options_part = raw.partition("/")
                raw_table_specs.append((request_part.strip(), options_part.strip()))
        else:
            var_clause = self._clause(proc, "var") or []
            raw_table_specs = [(" ".join(n for n, _ in var_clause), "")]

        # Each entry is (variables, options-dict).  The options dictionary is
        # consumed by both the table formatter and the statistical reports.
        parsed_requests = []
        table_out_specs = []
        for request_text, raw_options in raw_table_specs:
            option_text = f" {raw_options} "
            testp = self._parse_freq_testp_option(raw_options)
            # Accept the equivalent PROC-level spellings as well as the usual
            # TABLES option list.  The generic PROC parser retains bare flags
            # and scalar values in ``options`` rather than discarding them.
            for option_name in (
                "missing", "noprint", "nocum", "norow", "nocol", "nlevels", "order",
            ):
                if option_name not in proc.options:
                    continue
                option_value = proc.options[option_name]
                if option_value is True:
                    option_text += f" {option_name} "
                elif option_value is not None and option_value is not False:
                    option_text += f" {option_name}={option_value} "

            want_chisq = bool(re.search(r"(?i)\bchisq\b", option_text)) or testp is not None
            want_exact = bool(re.search(r"(?i)\bexact\b", option_text))
            want_measures = bool(re.search(
                r"(?i)\b(measures|relrisk|riskdiff)\b", option_text
            ))
            want_agree = bool(re.search(r"(?i)\bagree\b", option_text))
            include_missing = bool(re.search(r"(?i)\bmissing\b", option_text))
            noprint = bool(re.search(r"(?i)\bnoprint\b", option_text))
            nocum = bool(re.search(r"(?i)\bnocum\b", option_text))
            norow = bool(re.search(r"(?i)\bnorow\b", option_text))
            nocol = bool(re.search(r"(?i)\bnocol\b", option_text))
            show_frequency = not bool(re.search(r"(?i)\bnofreq\b", option_text))
            show_percent = not bool(re.search(r"(?i)\bnopercent\b", option_text))
            cumcol = bool(re.search(r"(?i)\bcumcol\b", option_text))
            want_list = bool(re.search(r"(?i)\blist\b", option_text))
            want_expected = bool(re.search(r"(?i)\bexpected\b", option_text))
            want_cellchi2 = bool(re.search(r"(?i)\bcellchi2\b", option_text))
            want_deviation = bool(re.search(r"(?i)\bdeviation\b", option_text))
            want_residual = bool(re.search(r"(?i)\bresidual\b", option_text))
            nlevels = None
            nlevels_match = re.search(r"(?i)\bnlevels\s*=\s*(\d+)", option_text)
            if nlevels_match:
                nlevels = int(nlevels_match.group(1))
                if nlevels < 1:
                    raise CodegenError("PROC FREQ NLEVELS= must be a positive integer")
            order_match = re.search(
                r"(?i)\border\s*=\s*([A-Za-z_][A-Za-z0-9_]*)", option_text
            )
            order = order_match.group(1).lower() if order_match else "internal"
            tables_out_match = re.search(
                r"(?i)(?<![A-Za-z0-9_])out\s*=\s*([A-Za-z_][A-Za-z0-9_.]*)",
                option_text,
            )
            tables_out_raw = tables_out_match.group(1) if tables_out_match else None
            tables_out = normalize_dsname(tables_out_raw) if tables_out_raw else None
            if tables_out and (tables_out_raw, tables_out) not in table_out_specs:
                table_out_specs.append((tables_out_raw, tables_out))
            options = {
                "want_chisq": want_chisq,
                "testp": testp,
                "want_measures": want_measures,
                "want_agree": want_agree,
                "include_missing": include_missing,
                "noprint": noprint,
                "nocum": nocum,
                "norow": norow,
                "nocol": nocol,
                "show_frequency": show_frequency,
                "show_percent": show_percent,
                "cumcol": cumcol,
                "expected": want_expected,
                "cellchi2": want_cellchi2,
                "deviation": want_deviation,
                "residual": want_residual,
                "nlevels": nlevels,
                "order": order,
                "want_exact": want_exact,
                "want_list": want_list,
            }

            # TABLES requests are separated by whitespace, but whitespace is
            # also allowed on either side of ``*`` (``a * b`` is the same
            # request as ``a*b``).
            requests = re.findall(
                r"[A-Za-z_][A-Za-z0-9_]*(?:\s*\*\s*[A-Za-z_][A-Za-z0-9_]*)*",
                request_text,
            )
            for request in requests:
                variables = tuple(
                    part.strip().lower() for part in request.split("*") if part.strip()
                )
                if variables:
                    if testp is not None and len(variables) != 1:
                        raise CodegenError(
                            "PROC FREQ TESTP= is supported only for one-way "
                            f"TABLES requests, not two-way/n-way tables; got {'*'.join(variables)!r}"
                        )
                    parsed_requests.append((variables, options))

        weight_clause = self._clause(proc, "weight")
        weight_var = weight_clause[0][0] if weight_clause else None

        by_clause = self._clause(proc, "by")
        by_vars = [n for n, _ in by_clause] if by_clause else []
        self.w(f"_freq_byvars = {by_vars!r}")
        if by_vars:
            self.w("_freq_groups = _df.groupby(_freq_byvars, dropna=False, sort=False)")
        else:
            self.w("_freq_groups = [((), _df)]")

        output_clause = self._clause(proc, "output")
        out = output_clause.get("out") if output_clause else None
        has_cell_output = bool(out or table_out_specs)
        if has_cell_output:
            self.w("_freq_rows = []")

        # The procedure heading is printed once per PROC, while each BY group
        # receives its own table/statistics block below.
        if any(not options["noprint"] for _variables, options in parsed_requests):
            self.w("_r.proc_freq_header()")
        self.w("for _freq_key, _freq_df in _freq_groups:")
        self.indent += 1
        self.w("_freq_key = _freq_key if isinstance(_freq_key, tuple) else (_freq_key,)")
        if by_vars:
            self.w(
                "_freq_label = ', '.join(f'{c}={_r.sas_str(v)}' "
                "for c, v in zip(_freq_byvars, _freq_key))"
            )
            self.w("print(f'--- {_freq_label} ---')")
            self.w("_freq_byvals = dict(zip(_freq_byvars, _freq_key))")

        if not parsed_requests:
            self.w("_r.log_listing_warning('PROC FREQ requires a TABLES or VAR statement')")
        for variables, options in parsed_requests:
            include_missing = options["include_missing"]
            noprint = options["noprint"]
            nocum = options["nocum"]
            norow = options["norow"]
            nocol = options["nocol"]
            nlevels = options["nlevels"]
            order = options["order"]
            want_chisq = options["want_chisq"]
            want_measures = options["want_measures"]
            want_agree = options["want_agree"]
            want_exact = options.get("want_exact", False)
            # The runtime formatter returns long-form rows, including complete
            # percentage/cumulative/total metadata for OUTPUT OUT=.
            self.w(
                f"_freq_records = _r.proc_freq_table("
                f"_freq_df, {list(variables)!r}, "
                f"include_missing={include_missing!r}, noprint={noprint!r}, "
                f"nocum={nocum!r}, norow={norow!r}, nocol={nocol!r}, "
                f"show_frequency={options['show_frequency']!r}, "
                f"show_percent={options['show_percent']!r}, "
                f"cumcol={options['cumcol']!r}, expected={options['expected']!r}, "
                f"cellchi2={options['cellchi2']!r}, deviation={options['deviation']!r}, "
                f"residual={options['residual']!r}, testp={options['testp']!r}, "
                f"order={order!r}, nlevels={nlevels!r}, "
                f"weight_var={weight_var!r}, list_format={options['want_list']!r})"
            )
            if has_cell_output:
                if by_vars:
                    self.w(
                        "_freq_rows.extend([{**_freq_byvals, **r} "
                        "for r in _freq_records])"
                    )
                else:
                    self.w("_freq_rows.extend(_freq_records)")
            if len(variables) > 2 and (want_chisq or want_measures or want_agree):
                option_name = (
                    "CHISQ" if want_chisq else
                    "MEASURES" if want_measures else "AGREE"
                )
                raise CodegenError(
                    f"PROC FREQ {option_name} is supported only for one- or two-way "
                    f"TABLES requests; got {'*'.join(variables)!r}"
                )
            if len(variables) > 2 and any(
                options[name] for name in (
                    "expected", "cellchi2", "deviation", "residual", "cumcol",
                )
            ):
                raise CodegenError(
                    "PROC FREQ EXPECTED/CELLCHI2/DEVIATION/RESIDUAL/CUMCOL "
                    "options are supported only for one- or two-way TABLES"
                )
            # Statistics remain visible with NOPRINT; only the frequency
            # tables themselves are suppressed. TESTP= invokes the
            # goodness-of-fit test even when CHISQ was not repeated.
            if len(variables) == 2:
                if want_chisq:
                    self.w(
                        f"_r.proc_freq_chisq(_freq_df, {variables[0]!r}, {variables[1]!r}, "
                        f"order={order!r}, nlevels={nlevels!r})"
                    )
                if want_exact:
                    self.w(
                        f"_r.proc_freq_exact(_freq_df, {variables[0]!r}, {variables[1]!r}, "
                        f"order={order!r}, nlevels={nlevels!r})"
                    )
                if want_measures:
                    self.w(
                        f"_r.proc_freq_measures(_freq_df, {variables[0]!r}, {variables[1]!r}, "
                        f"order={order!r}, nlevels={nlevels!r})"
                    )
                if want_agree:
                    self.w(
                        f"_r.proc_freq_agree(_freq_df, {variables[0]!r}, {variables[1]!r}, "
                        f"order={order!r}, nlevels={nlevels!r})"
                    )
            elif want_chisq:
                self.w(
                    f"_r.proc_freq_chisq_oneway(_freq_df, {variables[0]!r}, "
                    f"testp={options['testp']!r}, include_missing={include_missing!r}, "
                    f"order={order!r}, nlevels={nlevels!r})"
                )
        self.indent -= 1
        if has_cell_output:
            # Keep the output dataset's schema useful even when the filtered
            # input has no observations (SAS still creates the variables).
            output_columns = list(by_vars)
            for variables, _options in parsed_requests:
                output_columns.extend(variables)
                output_columns.extend([
                    "count", "frequency", "percent",
                    "cumulative_frequency", "cumulative_percent",
                    "cumulative_column_percent", "row_percent", "column_percent",
                    "row_total", "column_total", "expected", "cell_chi_square",
                    "deviation", "residual",
                ])
            output_columns = list(dict.fromkeys(output_columns))
            self.w("_freq_output = pd.DataFrame(_freq_rows)")
            self.w(
                f"if _freq_output.empty: _freq_output = pd.DataFrame(columns={output_columns!r})"
            )
            for tables_out_raw, tables_out in table_out_specs:
                self._store_out(tables_out_raw, tables_out, "_freq_output")
            if out:
                self._store_out(output_clause.get("out_raw"), out, "_freq_output")

    def _gen_proc_transpose(self, proc: A.ProcStep):
        dsname = self._resolve_ds(proc)
        _out_raw = proc.options.get("out")
        out = normalize_dsname(_out_raw) if isinstance(_out_raw, str) else f"{dsname}_transposed"
        _out_dsopts = parse_ds_options(_out_raw) if isinstance(_out_raw, str) else {}
        by_clause = self._clause(proc, "by")
        var_clause = self._clause(proc, "var")
        id_clause = self._clause(proc, "id")
        by_vars = [n for n, _ in by_clause] if by_clause else []
        var_list = [n for n, _ in var_clause] if var_clause else None
        idvar = id_clause[0][0] if id_clause else None

        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(f"_byvars = {by_vars!r}")
        self.w(f"_varlist_fixed = {var_list!r}")
        self.w(f"_idvar = {idvar!r}")
        self.w("if _byvars:")
        self.indent += 1
        self.w("_group_iter = list(_df.groupby(_byvars, dropna=False, sort=False))")
        self.indent -= 1
        self.w("else:")
        self.indent += 1
        self.w("_group_iter = [((), _df)]")
        self.indent -= 1
        self.w("_rows = []")
        self.w("for _key, _grp in _group_iter:")
        self.indent += 1
        self.w("_key = _key if isinstance(_key, tuple) else (_key,)")
        self.w("_recs = _grp.to_dict('records')")
        self.w("if _varlist_fixed is not None:")
        self.indent += 1
        self.w("_vlist = _varlist_fixed")
        self.indent -= 1
        self.w("else:")
        self.indent += 1
        self.w(
            "_vlist = [c for c in _grp.columns if c not in _byvars "
            "and c != _idvar and pd.api.types.is_numeric_dtype(_grp[c])]"
        )
        self.indent -= 1
        id_prefix = proc.options.get("prefix") or ""
        if not isinstance(id_prefix, str):
            id_prefix = ""
        self.w("if _idvar:")
        self.indent += 1
        self.w(f"_idpfx = {id_prefix!r}")
        self.w("for _v in _vlist:")
        self.indent += 1
        self.w("_row = dict(zip(_byvars, _key))")
        self.w("_row['_name_'] = _v")
        self.w("for _rec in _recs:")
        self.indent += 1
        self.w("_colname = _idpfx + _r.sas_text(_rec.get(_idvar)).strip()")
        self.w("_row[_colname] = _rec.get(_v)")
        self.indent -= 1
        self.w("_rows.append(_row)")
        self.indent -= 1
        self.indent -= 1
        self.w("else:")
        self.indent += 1
        self.w("for _v in _vlist:")
        self.indent += 1
        self.w("_row = dict(zip(_byvars, _key))")
        name_col = proc.options.get("name", "_name_")
        if not isinstance(name_col, str):
            name_col = "_name_"
        self.w(f"_row[{name_col!r}] = _v")
        self.w("for _i, _rec in enumerate(_recs):")
        self.indent += 1
        stem = proc.options.get("prefix")
        stem = stem if isinstance(stem, str) else "col"
        delim = proc.options.get("delimiter")
        delim = delim if isinstance(delim, str) else ""
        suffix = proc.options.get("suffix")
        suffix = suffix if isinstance(suffix, str) else ""
        self.w(f"_row[{stem!r} + {delim!r} + str(_i + 1) + {suffix!r}] = _rec.get(_v)")
        self.indent -= 1
        self.w("_rows.append(_row)")
        self.indent -= 1
        self.indent -= 1
        self.indent -= 1
        # Apply OUT dataset rename options (e.g. rename=(col1=sales _name_=quarter))
        if _out_dsopts.get("rename"):
            _rename_map = repr(_out_dsopts["rename"])
            self.w(f"_rename_map = {_rename_map}")
            self.w("_rows = [{_rename_map.get(k, k): v for k, v in r.items()} for r in _rows]")
        self._store_out(_out_raw if isinstance(_out_raw, str) else None, out, "pd.DataFrame(_rows)")

    def _gen_proc_import(self, proc: A.ProcStep):
        datafile = proc.options.get("datafile")
        out = proc.options.get("out")
        if not isinstance(datafile, str) or not isinstance(out, str):
            raise CodegenError("PROC IMPORT requires DATAFILE= and OUT=")
        raw_out = out
        out = normalize_dsname(out)
        dbms = str(proc.options.get("dbms", "csv")).lower()
        # Infer DBMS from file extension when not specified or when it's
        # the default "csv" but the filename extension says otherwise
        if dbms == "csv" and isinstance(datafile, str):
            ext = datafile.rsplit(".", 1)[-1].lower() if "." in datafile else ""
            if ext in ("xlsx", "xls", "xlsm", "xlsb"):
                dbms = ext
        if dbms in ("xlsx", "xls", "xlsm", "xlsb", "excel"):
            sheet = proc.options.get("sheet", proc.options.get("range", None))
            sheet_code = repr(str(sheet)) if sheet else "0"
            getnames = proc.options.get("getnames", "yes")
            header = "0" if str(getnames).lower() in ("yes", "1", "true") else "None"
            self.w(f"_df = pd.read_excel({datafile!r}, sheet_name={sheet_code}, header={header})")
            self.w("_df.columns = [str(c).strip().lower() for c in _df.columns]")
            self._store_out(raw_out, out, "_df")
            return
        if dbms not in ("csv", "dlm", "tab"):
            raise CodegenError(
                f"PROC IMPORT: DBMS={dbms.upper()} is not supported; "
                "supported: CSV, DLM, TAB, XLSX, XLS, XLSM, XLSB, EXCEL"
            )
        sep = "\t" if dbms == "tab" else ","
        # GETNAMES=YES (default) uses first row as header
        getnames = proc.options.get("getnames", "yes")
        header = "0" if str(getnames).lower() in ("yes", "1", "true") else "None"
        self.w(f"_df = pd.read_csv({datafile!r}, sep={sep!r}, header={header})")
        self.w("_df.columns = [str(c).strip().lower() for c in _df.columns]")
        self._store_out(raw_out, out, "_df")

    def _gen_proc_export(self, proc: A.ProcStep):
        outfile = proc.options.get("outfile")
        dsname = self._resolve_ds(proc)
        if not isinstance(outfile, str):
            raise CodegenError("PROC EXPORT requires OUTFILE=")
        dbms = str(proc.options.get("dbms", "csv")).lower()
        if dbms == "csv" and isinstance(outfile, str):
            ext = outfile.rsplit(".", 1)[-1].lower() if "." in outfile else ""
            if ext in ("xlsx", "xls", "xlsm"):
                dbms = ext
        if dbms in ("xlsx", "xls", "xlsm", "excel"):
            sheet = proc.options.get("sheet", "Sheet1")
            self.w(f"({self._proc_src(proc, dsname)}).to_excel({outfile!r}, sheet_name={str(sheet)!r}, index=False)")
            return
        if dbms not in ("csv", "dlm", "tab"):
            raise CodegenError(
                f"PROC EXPORT: DBMS={dbms.upper()} is not supported; "
                "supported: CSV, DLM, TAB, XLSX, XLS, XLSM, EXCEL"
            )
        sep = "\t" if dbms == "tab" else ","
        # Convert integer-valued float columns to int before exporting so that
        # values like 1.0, 2.0 export as 1, 2 (matching real SAS CSV output).
        self.w(f"_exp_df = {self._proc_src(proc, dsname)}.copy()")
        self.w("for _col in _exp_df.select_dtypes(include='float').columns:")
        self.indent += 1
        self.w("_s = _exp_df[_col]")
        self.w("if _s.dropna().apply(lambda v: v == int(v)).all():")
        self.indent += 1
        self.w("_exp_df[_col] = _s.astype('Int64')")
        self.indent -= 1
        self.indent -= 1
        self.w(f"_exp_df.to_csv({outfile!r}, sep={sep!r}, index=False)")

    def _gen_proc_json(self, proc: A.ProcStep):
        self._validate_proc_options(proc, ("out", "pretty", "nosastags"), "JSON")
        out_raw = proc.options.get("out")
        if not isinstance(out_raw, str) or not out_raw:
            raise CodegenError('PROC JSON requires OUT="file.json"')
        exports: list[str] = []
        for ckw, raw in proc.clauses:
            if ckw != "export":
                raise CodegenError(
                    f"PROC JSON: unsupported {ckw.upper()} statement; "
                    "supported statements are EXPORT"
                )
            body, sep, rest = self._strip_stmt_keyword(raw, "export").partition("/")
            if sep and rest.strip():
                raise CodegenError(
                    f"PROC JSON EXPORT options ({rest.strip().upper()}) are not supported"
                )
            exports.extend(re.findall(r"[A-Za-z_][\w.]*", body))
        if not exports:
            raise CodegenError("PROC JSON requires an EXPORT statement naming at least one dataset")
        pretty = bool(proc.options.get("pretty"))
        parts = []
        for name in exports:
            flat = normalize_dsname(name)
            if "." in name and name.split(".", 1)[0].lower() in self.db_libs and name.split(".", 1)[0].lower() != "work":
                lib, tbl = name.split(".", 1)
                expr = f"_r.db_read_table({lib.lower()!r}, {tbl.lower()!r})"
            else:
                expr = f"_r.get_proc_df(_DS, {flat!r})"
            parts.append(f"{flat!r}: {expr}")
        self.w(f"_r.proc_json_export({out_raw!r}, {{{', '.join(parts)}}}, pretty={pretty!r})")

    def _gen_proc_http(self, proc: A.ProcStep):
        self._validate_proc_options(proc, ("url", "out", "in", "method", "ct", "timeout"), "HTTP")
        if proc.clauses:
            raise CodegenError("PROC HTTP takes no statements")
        url = proc.options.get("url")
        out_raw = proc.options.get("out")
        if not isinstance(url, str) or not url:
            raise CodegenError('PROC HTTP requires URL="..."')
        if not isinstance(out_raw, str) or not out_raw:
            raise CodegenError('PROC HTTP requires OUT="file" for the response body')
        method = str(proc.options.get("method", "get")).upper()
        if method not in ("GET", "POST", "PUT", "DELETE", "HEAD", "PATCH"):
            raise CodegenError(
                f"PROC HTTP METHOD={method} is not supported "
                "(supported: GET, POST, PUT, DELETE, HEAD, PATCH)"
            )
        in_raw = proc.options.get("in")
        if in_raw is not None and (not isinstance(in_raw, str) or not in_raw):
            raise CodegenError('PROC HTTP IN= requires a request-body file path')
        ct_raw = proc.options.get("ct")
        if ct_raw is not None and (not isinstance(ct_raw, str) or not ct_raw):
            raise CodegenError("PROC HTTP CT= requires a content-type value")
        timeout = 30.0
        if proc.options.get("timeout") is not None:
            try:
                timeout = float(proc.options.get("timeout"))
            except (TypeError, ValueError):
                raise CodegenError("PROC HTTP TIMEOUT= requires a numeric value")
        self.w(
            f"_r.proc_http_fetch({url!r}, {out_raw!r}, method={method!r}, "
            f"in_path={in_raw!r}, content_type={ct_raw!r}, timeout={timeout!r})"
        )

    def _gen_proc_catalog(self, proc: A.ProcStep):
        """Generate a deliberately narrow PROC CATALOG implementation.

        The compiler has no persistent SAS catalog object model.  This
        implementation therefore treats the current in-memory WORK library
        as the catalog namespace: CONTENTS lists those datasets, DELETE
        removes them (and their per-dataset format/label metadata), and
        CHANGE/RENAME moves them.  Validation is done here, before Python is
        emitted, so unsupported catalog objects and options cannot be
        silently treated as no-ops.
        """
        catalog = self._catalog_option(proc)
        if not proc.clauses:
            raise CodegenError(
                "PROC CATALOG requires at least one CONTENTS, DELETE, or "
                "CHANGE/RENAME action"
            )

        for clause_name, payload in proc.clauses:
            if not isinstance(payload, A.CatalogAction):
                raise CodegenError(
                    f"PROC CATALOG {clause_name.upper()} clause has invalid AST payload"
                )
            action_kind = payload.kind
            action_options = payload.options
            entries = payload.entries
            changes = payload.changes

            if action_kind in ("change", "rename"):
                self._validate_catalog_action_options(action_options, "CHANGE/RENAME")
                if not changes:
                    raise CodegenError("PROC CATALOG CHANGE/RENAME requires an old=new entry pair")
                pairs = []
                for pair in changes:
                    if not isinstance(pair, (tuple, list)) or len(pair) < 2:
                        raise CodegenError(
                            "PROC CATALOG CHANGE/RENAME AST entries must contain "
                            "old and new names"
                        )
                    old_raw, new_raw = (
                        (pair[2], pair[3]) if len(pair) >= 4 else (pair[0], pair[1])
                    )
                    old = self._catalog_entry_name(old_raw, "CHANGE/RENAME source")
                    new = self._catalog_entry_name(new_raw, "CHANGE/RENAME target")
                    if old == new:
                        raise CodegenError(
                            f"PROC CATALOG CHANGE/RENAME source and target are both {old_raw!r}"
                        )
                    pairs.append((old, new))
                self.w(
                    f"_r.proc_catalog_change(_DS, _FMT, _LBL, {pairs!r}, {catalog!r})"
                )
                # Keep compile-time default-DATA= resolution in step with
                # the runtime mutation for a following PROC with no DATA=.
                for old, new in pairs:
                    if self.last_ds_name == old:
                        self.last_ds_name = new
                continue

            if action_kind == "delete":
                self._validate_catalog_action_options(action_options, "DELETE")
                if not entries:
                    raise CodegenError("PROC CATALOG DELETE requires at least one entry name")
                names = []
                for entry in entries:
                    if not isinstance(entry, (tuple, list)) or len(entry) < 2:
                        raise CodegenError(
                            "PROC CATALOG DELETE AST entries must contain normalized and raw names"
                        )
                    names.append(self._catalog_entry_name(entry[1], "DELETE"))
                self.w(
                    f"_r.proc_catalog_delete(_DS, _FMT, _LBL, {names!r}, {catalog!r})"
                )
                if self.last_ds_name in names:
                    self.last_ds_name = None
                continue

            if action_kind == "contents":
                self._validate_catalog_action_options(action_options, "CONTENTS", contents=True)
                if "positional" in action_options:
                    raise CodegenError(
                        "PROC CATALOG CONTENTS does not accept a positional catalog name; "
                        "use CATALOG= on the PROC statement"
                    )
                out_raw = action_options.get("out_raw", action_options.get("out"))
                out = None
                if out_raw is not None:
                    out = self._catalog_entry_name(out_raw, "CONTENTS OUT= target")
                self.w(f"_catalog_df = _r.proc_catalog_contents(_DS, {catalog!r})")
                if out is not None:
                    self._store_out(out_raw, out, "_catalog_df")
                continue

            action_label = action_options.get("action", action_kind)
            raise CodegenError(
                f"PROC CATALOG action {str(action_label).upper()} is not supported; "
                "supported actions are CONTENTS, DELETE, and CHANGE/RENAME"
            )

    @staticmethod
    def _catalog_entry_name(raw: str, role: str) -> str:
        if not isinstance(raw, str) or not raw:
            raise CodegenError(f"PROC CATALOG {role} has an empty entry name")
        parts = raw.lower().split(".")
        valid = all(re.fullmatch(r"[a-z_][a-z0-9_]*", part or "") for part in parts)
        if not valid:
            raise CodegenError(f"PROC CATALOG {role} has invalid entry name {raw!r}")
        if len(parts) == 1:
            return parts[0]
        if len(parts) == 2 and parts[0] == "work":
            return parts[1]
        raise CodegenError(
            f"PROC CATALOG {role} only supports entries in the current WORK library; "
            f"got {raw!r}"
        )

    def _catalog_option(self, proc: A.ProcStep) -> str:
        aliases = [key for key in ("catalog", "cat", "c") if key in proc.options]
        if not aliases:
            catalog = "work.formats"
        else:
            values = [proc.options[key] for key in aliases]
            if any(not isinstance(value, str) for value in values):
                raise CodegenError("PROC CATALOG CATALOG= requires a catalog name")
            normalized = [str(value).lower() for value in values]
            if len(set(normalized)) != 1:
                raise CodegenError(
                    "PROC CATALOG CATALOG=, CAT=, and C= aliases specify different catalogs"
                )
            catalog = normalized[0]
        parts = catalog.split(".")
        valid_catalog = (
            (len(parts) == 1 and parts[0] == "work")
            or (len(parts) == 2 and parts[0] == "work" and parts[1] == "formats")
        )
        if not valid_catalog or any(
            not re.fullmatch(r"[a-z_][a-z0-9_]*", part or "") for part in parts
        ):
            raise CodegenError(
                "PROC CATALOG supports only the current WORK catalog (WORK or WORK.FORMATS) "
                f"in this compiler; CATALOG={catalog!r} is not supported"
            )

        allowed = {"catalog", "cat", "c", "entrytype", "et"}
        unknown = sorted(set(proc.options) - allowed)
        if unknown:
            raise CodegenError(
                "PROC CATALOG does not support option(s): "
                + ", ".join(key.upper() for key in unknown)
            )
        self._validate_catalog_entrytype(proc.options, "PROC CATALOG")
        return catalog

    @staticmethod
    def _validate_catalog_entrytype(options: dict, action: str):
        values = [options[key] for key in ("entrytype", "et") if key in options]
        if not values:
            return
        if any(not isinstance(value, str) for value in values):
            raise CodegenError(f"{action} ENTRYTYPE= requires a value")
        normalized = [str(value).lower() for value in values]
        if len(set(normalized)) != 1:
            raise CodegenError(
                f"{action} specifies conflicting ENTRYTYPE= and ET= values"
            )
        if normalized[0] != "dataset":
            raise CodegenError(
                f"{action} only supports ENTRYTYPE=DATASET for the current WORK "
                f"catalog; got {values[0]!r}"
            )

    @staticmethod
    def _validate_catalog_action_options(options: dict, action: str, contents: bool = False):
        allowed = {"entrytype", "et"}
        if contents:
            allowed.update({"out", "out_raw", "file"})
        unknown = sorted(set(options) - allowed)
        if unknown:
            raise CodegenError(
                f"PROC CATALOG {action} does not support option(s): "
                + ", ".join(key.upper() for key in unknown)
            )
        if "file" in options:
            raise CodegenError(
                "PROC CATALOG CONTENTS FILE= is not supported; use OUT= to create a listing dataset"
            )
        if contents and ("entrytype" in options or "et" in options):
            raise CodegenError(
                "PROC CATALOG CONTENTS does not accept ENTRYTYPE= in this WORK-dataset subset"
            )
        et_values = [options[key] for key in ("entrytype", "et") if key in options]
        if et_values:
            if any(not isinstance(value, str) for value in et_values):
                raise CodegenError(f"PROC CATALOG {action} ENTRYTYPE= requires a value")
            if len(set(str(value).lower() for value in et_values)) != 1:
                raise CodegenError(
                    f"PROC CATALOG {action} specifies conflicting ENTRYTYPE= and ET= values"
                )
            if str(et_values[0]).lower() != "dataset":
                raise CodegenError(
                    f"PROC CATALOG {action} only supports ENTRYTYPE=DATASET for the "
                    f"current WORK catalog; got {et_values[0]!r}"
                )

    def _gen_proc_datasets(self, proc: A.ProcStep):
        for (kind, payload) in proc.clauses:
            if kind == "modify":
                ds_name, mod_clauses = payload
                for sub_kind, sub_payload in mod_clauses:
                    if sub_kind == "rename":
                        for old_v, new_v in sub_payload:
                            self.w(f"if {ds_name!r} in _DS:")
                            self.indent += 1
                            self.w(f"_DS[{ds_name!r}] = _DS[{ds_name!r}].rename(columns={{{old_v!r}: {new_v!r}}})")
                            self.w(f"if {ds_name!r} in _FMT and {old_v!r} in _FMT[{ds_name!r}]:")
                            self.indent += 1
                            self.w(f"_FMT[{ds_name!r}][{new_v!r}] = _FMT[{ds_name!r}].pop({old_v!r})")
                            self.indent -= 1
                            self.w(f"if {ds_name!r} in _LBL and {old_v!r} in _LBL[{ds_name!r}]:")
                            self.indent += 1
                            self.w(f"_LBL[{ds_name!r}][{new_v!r}] = _LBL[{ds_name!r}].pop({old_v!r})")
                            self.indent -= 1
                            self.indent -= 1
                    elif sub_kind == "label":
                        for var_n, lbl_v in sub_payload:
                            self.w(f"if {ds_name!r} in _DS:")
                            self.indent += 1
                            self.w(f"_LBL.setdefault({ds_name!r}, dict())[{var_n!r}] = {lbl_v!r}")
                            self.indent -= 1
                continue
            if kind == "delete":
                for entry in payload:
                    flat, raw = entry if isinstance(entry, tuple) else (entry, entry)
                    self.w(f"_DS.pop({flat!r}, None)")
                    self.w(f"_FMT.pop({flat!r}, None)")
                    self.w(f"_LBL.pop({flat!r}, None)")
                    if isinstance(raw, str) and "." in raw:
                        lib, tbl = raw.split(".", 1)
                        if lib.lower() in self.db_libs and lib.lower() != "work":
                            self.w(f"_r.db_delete_table({lib.lower()!r}, {tbl.lower()!r})")
            elif kind == "change":
                for entry in payload:
                    if len(entry) == 4:
                        old, new, old_raw, new_raw = entry
                    else:
                        old, new = entry[:2]
                        old_raw = new_raw = None
                    self.w(f"if {old!r} in _DS: _DS[{new!r}] = _DS.pop({old!r})")
                    self.w(f"if {old!r} in _FMT: _FMT[{new!r}] = _FMT.pop({old!r})")
                    self.w(f"if {old!r} in _LBL: _LBL[{new!r}] = _LBL.pop({old!r})")
                    self.last_ds_name = new
                    if isinstance(new_raw, str) and "." in new_raw:
                        lib, new_tbl = new_raw.split(".", 1)
                        old_tbl = old_raw.split(".", 1)[1] if isinstance(old_raw, str) and "." in old_raw else None
                        if lib.lower() in self.db_libs and lib.lower() != "work" and old_tbl:
                            self.w(f"_r.db_rename_table({lib.lower()!r}, {old_tbl.lower()!r}, {new_tbl.lower()!r})")

    def _gen_proc_univariate(self, proc: A.ProcStep):
        """PROC UNIVARIATE: moments, quantiles, normality tests, and optional
        HISTOGRAM statement. The HISTOGRAM extension renders a matplotlib
        histogram PNG for one variable (``HISTOGRAM var;`` or
        ``HISTOGRAM var / NORMAL;``) and returns that path. ``NORMAL`` is the
        only supported distribution overlay; SAS's other HISTOGRAM distribution
        options (WEIBULL, ... ) are rejected with a clear compile error rather
        than being approximated."""
        dsname = self._resolve_ds(proc)
        var_clause = self._clause(proc, "var")
        by_clause = self._clause(proc, "by")
        freq_clause = self._clause(proc, "freq")
        freq_var = freq_clause[0][0] if freq_clause else None
        by_vars = [n for n, _ in by_clause] if by_clause else []
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        # FREQ statement: expand rows by frequency weight before analysis
        if freq_var:
            self.w(f"if {freq_var!r} in _df.columns:")
            self.indent += 1
            self.w(f"_freq_wt = pd.to_numeric(_df[{freq_var!r}], errors='coerce').fillna(0).astype(int).clip(lower=0)")
            self.w("_df = _df.loc[_df.index.repeat(_freq_wt)].reset_index(drop=True)")
            self.indent -= 1
        if var_clause:
            var_list = [n for n, _ in var_clause]
        else:
            self.w("_var_list = [c for c in _df.columns if pd.api.types.is_numeric_dtype(_df[c])]")
            var_list = None
        vl = repr(var_list) if var_list is not None else "_var_list"
        noprint = bool(proc.options.get("noprint"))
        if not noprint:
            self.w("print()")
            self.w("print('The UNIVARIATE Procedure')")
            self.w("print()")
        self.w("_uni_rows = []")
        # BY-group loop: when BY statement is present, iterate over groups
        if by_vars:
            self.w(f"for _by_key, _by_grp in _df.groupby({by_vars!r}, dropna=False):")
            self.indent += 1
            self.w("_by_key = _by_key if isinstance(_by_key, tuple) else (_by_key,)")
            self.w(f"_by_dict = dict(zip({by_vars!r}, _by_key))")
            self.w(f"for _v in {vl}:")
            self.indent += 1
            self.w("_s = _by_grp[_v].dropna()")
        else:
            self.w(f"for _v in {vl}:")
            self.indent += 1
            self.w("_s = _df[_v].dropna()")
        self.w("_urow = {'_varname_': _v, '_n_': len(_s), '_nmiss_': _df[_v].isna().sum(),")
        self.indent += 1
        self.w("'_mean_': _s.mean() if len(_s) else float('nan'),")
        self.w("'_std_': _s.std() if len(_s) > 1 else float('nan'),")
        self.w("'_stderr_': _s.sem() if len(_s) > 1 else float('nan'),")
        self.w("'_variance_': _s.var() if len(_s) > 1 else float('nan'),")
        self.w("'_min_': _s.min() if len(_s) else float('nan'),")
        self.w("'_max_': _s.max() if len(_s) else float('nan'),")
        self.w("'_median_': _s.median() if len(_s) else float('nan'),")
        self.w("'_q1_': _s.quantile(0.25) if len(_s) else float('nan'),")
        self.w("'_q3_': _s.quantile(0.75) if len(_s) else float('nan'),")
        self.w("'_range_': (_s.max() - _s.min()) if len(_s) else float('nan'),")
        self.w("'_cv_': ((_s.std() / _s.mean()) * 100) if len(_s) > 1 and _s.mean() != 0 else float('nan'),")
        self.w("'_skewness_': _s.skew() if len(_s) > 2 else float('nan'),")
        self.w("'_kurtosis_': _s.kurt() if len(_s) > 3 else float('nan')}")
        self.indent -= 1
        if by_vars:
            self.w("_urow.update(_by_dict)")
        self.w("_uni_rows.append(_urow)")
        if not noprint:
            self.w("_fmt = _r._sas_num_fmt")
            self.w("print(f'Variable: {_v}')")
            self.w("print('Moments:')")
            self.w("print(f'  N                     {len(_s)}')")
            self.w("_mn = _s.mean() if len(_s) else float('nan')")
            self.w("_sd = _s.std() if len(_s) > 1 else float('nan')")
            self.w("_se = _s.sem() if len(_s) > 1 else float('nan')")
            self.w("_vr = _s.var() if len(_s) > 1 else float('nan')")
            self.w("_sk = _s.skew() if len(_s) > 2 else float('nan')")
            self.w("_kt = _s.kurt() if len(_s) > 3 else float('nan')")
            self.w("print(f'  Mean                  {_fmt(_mn)}')")
            self.w("print(f'  Std Deviation         {_fmt(_sd)}')")
            self.w("print(f'  Variance              {_fmt(_vr)}')")
            self.w("print(f'  Skewness              {_fmt(_sk)}')")
            self.w("print(f'  Kurtosis              {_fmt(_kt)}')")
            self.w("_mode = _s.mode()")
            self.w("print(f'  Mode                  ' + (_fmt(float(_mode.iloc[0])) if len(_mode) else '.'))")
            self.w("print('Quantiles:')")
            self.w("for _q in (100, 99, 95, 90, 75, 50, 25, 10, 5, 1, 0):")
            self.indent += 1
            self.w("_qv = _s.max() if _q == 100 else (_s.min() if _q == 0 else _s.quantile(_q / 100))")
            self.w("print(f'  {_q:>3}%  {_fmt(float(_qv))}')")
            self.indent -= 1
            self.w("_sorted = _s.sort_values()")
            self.w("print('Extreme Observations (lowest / highest):')")
            self.w("print('  lowest: ' + ', '.join(_fmt(float(v)) for v in _sorted.head(5).tolist()))")
            self.w("print('  highest: ' + ', '.join(_fmt(float(v)) for v in _sorted.tail(5).tolist()))")
            self.w("_r.proc_univariate_normality(_s)")
            self.w("print()")
        self.indent -= 1  # end of _v loop
        if by_vars:
            self.indent -= 1  # end of _by_key loop
        output_clause = self._clause(proc, "output")
        if output_clause and output_clause.get("out"):
            out = output_clause["out"]
            stat_entries = output_clause.get("stats", [])
            # Detect requested p1-p99 percentiles so they can be added to _urow
            import re as _re
            _pct_re = _re.compile(r'^p(\d+)$')
            needed_pcts = []
            for stat_kw, _fmt2, aliases in stat_entries:
                m = _pct_re.match(stat_kw.lower())
                if m:
                    p = int(m.group(1))
                    if 1 <= p <= 99:
                        needed_pcts.append(p)
            # Inject percentile computation into _urow (re-opened with update)
            if needed_pcts:
                pct_lines = ", ".join(
                    f"'_p{p}_': _s.quantile({p / 100}) if len(_s) else float('nan')"
                    for p in needed_pcts
                )
                self.w(f"for _urow in _uni_rows:")
                self.indent += 1
                self.w(f"_s = _df[_urow['_varname_']].dropna()")
                self.w(f"_urow.update({{{pct_lines}}})")
                self.indent -= 1
            # Build column rename map from OUTPUT stat=alias pairs
            # output_clause['stats'] is a list of (stat_kw, _fmt, [alias,...]) tuples
            # Map internal column names (_mean_, _std_, etc.) → user aliases
            _stat_to_col = {
                "mean": "_mean_", "std": "_std_", "stderr": "_stderr_",
                "var": "_variance_", "variance": "_variance_",
                "min": "_min_", "max": "_max_", "median": "_median_",
                "q1": "_q1_", "q3": "_q3_", "p25": "_q1_", "p75": "_q3_",
                "n": "_n_", "nmiss": "_nmiss_", "range": "_range_",
                "cv": "_cv_", "skewness": "_skewness_", "kurtosis": "_kurtosis_",
            }
            # Add p1-p99 mappings
            for _p in range(1, 100):
                _stat_to_col[f"p{_p}"] = f"_p{_p}_"
            # Build rename map and kept columns
            rename_map_code_parts = []
            for stat_kw, _fmt, aliases in stat_entries:
                sk = stat_kw.lower()
                internal = _stat_to_col.get(sk)
                if internal and aliases:
                    rename_map_code_parts.append(f"{internal!r}: {aliases[0]!r}")
            if rename_map_code_parts:
                rename_map_literal = "{" + ", ".join(rename_map_code_parts) + "}"
                # Keep only the user-named columns plus BY vars, dropping internal _xxx_ ones
                kept_cols = by_vars + [aliases[0] for _, _, aliases in stat_entries if aliases]
                self.w(f"_uni_df = pd.DataFrame(_uni_rows).rename(columns={rename_map_literal})")
                self.w(f"_uni_df = _uni_df[[c for c in {kept_cols!r} if c in _uni_df.columns]]")
            else:
                self.w("_uni_df = pd.DataFrame(_uni_rows)")
            self._store_out(output_clause.get("out_raw"), out, "_uni_df")
        # HISTOGRAM var [/ NORMAL] -- render after the per-variable block so
        # the filtered _df is already available. Each HISTOGRAM statement
        # produces one PNG file (default univariate_N.png like SGPLOT).
        hist_clauses = [payload for k, payload in proc.clauses if k == "histogram"]
        for raw in hist_clauses:
            # Raw payload may be "histogram x / normal" (generic parser includes
            # the keyword) or just "x / normal"; handle both.
            text = str(raw).strip() if isinstance(raw, str) else ""
            if text.lower().startswith("histogram"):
                text = text[9:].strip()
            text = text.rstrip(";").strip()
            # Strip optional "/ NORMAL" suffix case-insensitively.
            normal = bool(re.search(r"(?i)\bnormal\b", text))
            # Reject unsupported distribution overlays explicitly.
            if re.search(r"(?i)\b(weibull|gamma|beta|exponential|lognormal)\b", text):
                raise CodegenError(
                    "PROC UNIVARIATE HISTOGRAM only supports / NORMAL overlay; "
                    f"got {raw!r}"
                )
            # Variable name is the first token before "/" and whitespace.
            before_slash = text.split("/")[0].strip()
            tokens = [tok for tok in re.split(r"[\s,]+", before_slash) if tok]
            if not tokens:
                raise CodegenError("PROC UNIVARIATE HISTOGRAM requires a variable name")
            if len(tokens) > 1:
                raise CodegenError(
                    f"PROC UNIVARIATE HISTOGRAM supports one variable per statement; got {tokens!r}"
                )
            var_name = tokens[0].lower()
            if not re.fullmatch(r"[a-z_]\w*", var_name):
                raise CodegenError(f"PROC UNIVARIATE HISTOGRAM has invalid variable name {var_name!r}")
            self.univariate_counter += 1
            hist_path = f"univariate_{self.univariate_counter}.png"
            self.w(f"_r.proc_univariate_histogram(_df, {var_name!r}, {hist_path!r}, normal={normal!r})")

        # PROBPLOT var [/ NORMAL(MU=... SIGMA=...)] -- a Normal probability
        # plot of one variable, one PNG per statement, using the same
        # univariate_N.png naming as HISTOGRAM above. NORMAL is the only
        # supported distribution here, as for HISTOGRAM; MU=/SIGMA= pin the
        # reference line's intercept/slope and default to the sample
        # estimates (SAS's own MU=EST SIGMA=EST).
        probplot_clauses = [payload for k, payload in proc.clauses if k == "probplot"]
        for raw in probplot_clauses:
            var_name, normal, mu, sigma = self._parse_univariate_probplot(raw)
            self.univariate_counter += 1
            pp_path = f"univariate_{self.univariate_counter}.png"
            self.w(
                f"_r.proc_univariate_probplot(_df, {var_name!r}, {pp_path!r}, "
                f"normal={normal!r}, mu={mu!r}, sigma={sigma!r})"
            )

    @staticmethod
    def _parse_univariate_probplot(raw) -> tuple:
        """Parse one ``PROBPLOT var [/ NORMAL(MU=.. SIGMA=..)];`` statement.

        Returns ``(var, normal, mu, sigma)``.  ``mu``/``sigma`` are ``None``
        when omitted or given as SAS's ``EST`` keyword, meaning "estimate the
        reference line from the sample".  Distribution options other than
        NORMAL are rejected rather than approximated, matching the HISTOGRAM
        statement's scope cut."""
        text = str(raw).strip() if isinstance(raw, str) else ""
        if text.lower().startswith("probplot"):
            text = text[8:].strip()
        text = text.rstrip(";").strip()
        if re.search(r"(?i)\b(weibull|gamma|beta|exponential|lognormal)\b", text):
            raise CodegenError(
                "PROC UNIVARIATE PROBPLOT only supports the NORMAL distribution; "
                f"got {raw!r}"
            )
        before_slash, _, after_slash = text.partition("/")
        tokens = [tok for tok in re.split(r"[\s,]+", before_slash.strip()) if tok]
        if not tokens:
            raise CodegenError("PROC UNIVARIATE PROBPLOT requires a variable name")
        if len(tokens) > 1:
            raise CodegenError(
                f"PROC UNIVARIATE PROBPLOT supports one variable per statement; got {tokens!r}"
            )
        var_name = tokens[0].lower()
        if not re.fullmatch(r"[a-z_]\w*", var_name):
            raise CodegenError(
                f"PROC UNIVARIATE PROBPLOT has invalid variable name {var_name!r}"
            )
        normal = bool(re.search(r"(?i)\bnormal\b", after_slash))
        params: dict = {}
        for key in ("mu", "sigma"):
            m = re.search(r"(?i)\b" + key + r"\s*=\s*([A-Za-z_0-9.+-]+)", after_slash)
            if not m:
                continue
            value = m.group(1)
            if value.lower().startswith("est"):
                continue
            try:
                params[key] = float(value)
            except ValueError:
                raise CodegenError(
                    f"PROC UNIVARIATE PROBPLOT {key.upper()}= requires a number or EST; "
                    f"got {value!r}"
                ) from None
        if "sigma" in params and params["sigma"] <= 0:
            raise CodegenError("PROC UNIVARIATE PROBPLOT SIGMA= must be positive")
        return var_name, normal, params.get("mu"), params.get("sigma")

    def _gen_proc_capability(self, proc: A.ProcStep):
        """PROC CAPABILITY: Normal-distribution process capability indices
        (Cp/Cpk/Pp/Ppk) plus an estimated percent-out-of-spec, for a single
        `VAR var;` against `SPEC LSL=lo USL=hi;` tolerance limits. See the
        docstring on `runtime.proc_capability_report` for the full scope
        cut list (Normal-distribution only, no HISTOGRAM/PPPLOT/QQPLOT/
        CDFPLOT/goodness-of-fit, Pp/Ppk numerically identical to Cp/Cpk
        since there's no subgrouping input here to estimate a separate
        short-term/within-subgroup sigma from)."""
        dsname = self._resolve_ds(proc)
        var_clause = self._clause(proc, "var")
        if not var_clause:
            raise CodegenError("PROC CAPABILITY requires a VAR statement naming the variable to analyze")
        if len(var_clause) != 1:
            raise CodegenError("PROC CAPABILITY supports exactly one VAR variable")
        varname = var_clause[0][0]

        spec_raw = self._clause(proc, "spec")
        lsl = usl = None
        if isinstance(spec_raw, str):
            m_lsl = re.search(r"\bLSL\s*=\s*(-?\d+(?:\.\d+)?)", spec_raw, re.I)
            m_usl = re.search(r"\bUSL\s*=\s*(-?\d+(?:\.\d+)?)", spec_raw, re.I)
            if m_lsl:
                lsl = float(m_lsl.group(1))
            if m_usl:
                usl = float(m_usl.group(1))
        if lsl is None and usl is None:
            raise CodegenError(
                "PROC CAPABILITY requires a SPEC statement with LSL= and/or USL="
            )

        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(f"_s = pd.to_numeric(_df[{varname!r}], errors='coerce').dropna()")
        self.w(f"_cap_row = _r.proc_capability_report(_s, {lsl!r}, {usl!r})")

        output_clause = self._clause(proc, "output")
        if output_clause and output_clause.get("out"):
            out = output_clause["out"]
            self._store_out(output_clause.get("out_raw"), out, "pd.DataFrame([_cap_row])")

    @staticmethod
    def _parse_model_stmt(raw: str):
        m = re.match(r"^\s*([A-Za-z_]\w*)\s*(?:\([^)]*\))?\s*=\s*(.+)$", raw, re.S)
        if not m:
            raise CodegenError(f"could not parse MODEL statement: {raw!r}")
        y = m.group(1).lower()
        rhs = m.group(2)
        # Strip a trailing `/ options` clause (e.g. `model y = x1 x2 / vif;`)
        # before tokenizing predictors, so option keywords never leak into xs.
        rhs = rhs.split("/", 1)[0]
        xs = [tok.lower() for tok in re.split(r"[\s+]+", rhs.strip()) if tok and tok != "+"]
        return y, xs

    @staticmethod
    def _split_gam_top_level(text: str, separators: str = " \t\r\n,+/") -> list[str]:
        """Split a PROC GAM fragment without splitting function arguments.

        MODEL and SPLINE effects use nested parentheses (``spline(x, df=4)``),
        so a plain ``str.split`` would make the option look like another
        predictor.  This small scanner is deliberately kept local to GAM
        rather than changing the established generic MODEL parser used by
        REG/GLM/etc.
        """
        if text.count("(") != text.count(")"):
            raise CodegenError(f"PROC GAM: unbalanced parentheses in {text!r}")
        parts: list[str] = []
        start = 0
        depth = 0
        for i, ch in enumerate(text):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(0, depth - 1)
            elif depth == 0 and ch in separators:
                part = text[start:i].strip()
                if part:
                    parts.append(part)
                start = i + 1
        part = text[start:].strip()
        if part:
            parts.append(part)
        return parts

    @classmethod
    def _parse_gam_option_tokens(cls, text: str) -> dict:
        """Parse the small option vocabulary accepted by PROC GAM.

        The actual SAS spelling is commonly ``DF=4`` inside a SPLINE effect;
        accepting ``spline=(df=4 degree=3)`` and the equivalent model/PROC
        suffixes keeps the implementation useful for the plain numeric
        ``MODEL y = x1 x2`` form used by this compiler without pretending to
        implement the rest of SAS PROC GAM.
        """
        text = text.strip()
        if not text:
            return {}
        # Parenthesized option lists are one balanced outer expression.  The
        # scanner above intentionally keeps such a list intact, so remove only
        # that outer pair here.
        if text.startswith("(") and text.endswith(")"):
            text = text[1:-1].strip()
        # Permit whitespace around '=' (``df = 4``) before tokenization.
        text = re.sub(r"\s*=\s*", "=", text)
        spline_m = re.match(r"^(spline|splines)(?:=(.+)|\((.*)\))$", text, re.I | re.S)
        if spline_m:
            nested = (spline_m.group(2) or spline_m.group(3) or "").strip()
            if nested.startswith("(") and nested.endswith(")"):
                nested = nested[1:-1].strip()
            options = cls._parse_gam_option_tokens(nested)
            options["spline"] = True
            return options
        options: dict = {}
        for token in cls._split_gam_top_level(text, " \t\r\n,+/"):
            m = re.match(r"^([A-Za-z_]\w*)\s*=\s*(.+)$", token, re.S)
            if not m:
                key = token.lower()
                if key in ("spline", "splines"):
                    options["spline"] = True
                    continue
                raise CodegenError(
                    f"PROC GAM: unsupported MODEL/PROC option syntax {token!r}; "
                    "use DF=, DEGREE=, or SPLINE"
                )
            key = m.group(1).lower()
            value = m.group(2).strip()
            if value.startswith("(") and value.endswith(")"):
                value = value[1:-1].strip()
            if not value:
                raise CodegenError(f"PROC GAM: option {key.upper()}= has no value")
            if key in options:
                raise CodegenError(f"PROC GAM: option {key.upper()}= was specified more than once")
            options[key] = value
        return options

    @classmethod
    def _parse_gam_rhs_terms(cls, rhs: str) -> list[tuple[str, dict]]:
        """Parse bare numeric names and the supported ``SPLINE(name)`` form."""
        terms: list[tuple[str, dict]] = []
        i = 0
        while i < len(rhs):
            while i < len(rhs) and (rhs[i].isspace() or rhs[i] in ",+"):
                i += 1
            if i >= len(rhs):
                break
            m = re.match(r"[A-Za-z_]\w*", rhs[i:])
            if not m:
                raise CodegenError(
                    "PROC GAM: MODEL right-hand side must contain plain numeric "
                    f"predictors or SPLINE(name[, DF=n]) effects; got {rhs!r}"
                )
            name = m.group(0).lower()
            i += len(m.group(0))
            while i < len(rhs) and rhs[i].isspace():
                i += 1

            if i < len(rhs) and rhs[i] == "(":
                start = i
                depth = 0
                while i < len(rhs):
                    if rhs[i] == "(":
                        depth += 1
                    elif rhs[i] == ")":
                        depth -= 1
                        if depth == 0:
                            i += 1
                            break
                    i += 1
                if depth != 0:
                    raise CodegenError(f"PROC GAM: unbalanced parentheses in {rhs!r}")
                inner = rhs[start + 1:i - 1]
                if name not in ("spline", "splines"):
                    if name in ("loess", "spline2", "param"):
                        raise CodegenError(
                            f"PROC GAM: {name.upper()} effects are not supported; "
                            "use a numeric predictor or SPLINE(name[, DF=n])"
                        )
                    raise CodegenError(
                        f"PROC GAM: unsupported effect {name.upper()}(...); only "
                        "numeric predictors and SPLINE(name) are supported"
                    )
                pieces = cls._split_gam_top_level(inner, " \t\r\n,+")
                if not pieces:
                    raise CodegenError("PROC GAM: SPLINE effect requires a predictor name")
                var = pieces[0].strip().lower()
                if not re.fullmatch(r"[a-z_]\w*", var):
                    raise CodegenError(
                        f"PROC GAM: SPLINE effect must name one numeric predictor; got {var!r}"
                    )
                effect_options: dict = {}
                for option_piece in pieces[1:]:
                    parsed = cls._parse_gam_option_tokens(option_piece)
                    for key, value in parsed.items():
                        if key not in ("df", "degree"):
                            raise CodegenError(
                                f"PROC GAM: unsupported SPLINE option {key.upper()}=; "
                                "only DF= and DEGREE= are supported"
                            )
                        if key in effect_options:
                            raise CodegenError(
                                f"PROC GAM: SPLINE option {key.upper()}= was specified more than once"
                            )
                        effect_options[key] = value
                terms.append((var, effect_options))
            else:
                if (i < len(rhs) and rhs[i] not in " \t\r\n,+"
                        and not re.match(r"[A-Za-z_]", rhs[i])):
                    raise CodegenError(
                        "PROC GAM: interactions and compound MODEL terms are not "
                        f"supported; use separate numeric predictors (got {rhs!r})"
                    )
                terms.append((name, {}))
        if not terms:
            raise CodegenError("PROC GAM: MODEL must name at least one numeric predictor")
        names = [name for name, _ in terms]
        if len(set(names)) != len(names):
            raise CodegenError("PROC GAM: MODEL contains a duplicate predictor")
        return terms

    @classmethod
    def _parse_gam_model(cls, raw):
        """Parse the deliberately small PROC GAM MODEL grammar.

        Returns ``(response, [(predictor, effect_options), ...], model_options)``.
        Bare predictors are smooth by default, which is the useful plain-numeric
        form required by this compiler.  The native SAS ``SPLINE(x[, DF=n])``
        spelling is accepted as an explicit equivalent.  The parser normally
        supplies an :class:`~sas_compiler.ast_nodes.ProcGamModel`; accepting a
        raw string as well keeps this helper useful to direct callers and to
        older ASTs produced before GAM's structured parser node was added.
        """
        if isinstance(raw, A.ProcGamModel):
            if raw.trials or raw.response_options:
                raise CodegenError(
                    "PROC GAM: response options and event/trials responses are "
                    "not supported; use MODEL response = numeric_predictors"
                )
            y = raw.response
            terms = cls._parse_gam_rhs_terms(raw.effects)
            model_options = cls._parse_gam_option_tokens(raw.options)
        else:
            fragments = cls._split_gam_top_level(raw, "/")
            if len(fragments) > 2:
                raise CodegenError("PROC GAM: MODEL has more than one '/ options' section")
            model_text = fragments[0]
            equal_at = None
            depth = 0
            for i, ch in enumerate(model_text):
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth = max(0, depth - 1)
                elif ch == "=" and depth == 0:
                    equal_at = i
                    break
            if equal_at is None:
                raise CodegenError(f"could not parse PROC GAM MODEL statement: {raw!r}")
            lhs = model_text[:equal_at].strip()
            rhs = model_text[equal_at + 1:].strip()
            if not re.fullmatch(r"[A-Za-z_]\w*", lhs):
                if "(" in lhs or "/" in lhs:
                    raise CodegenError(
                        "PROC GAM: response options and event/trials responses are not "
                        "supported; use MODEL response = numeric_predictors"
                    )
                raise CodegenError(f"could not parse PROC GAM MODEL response {lhs!r}")
            y = lhs.lower()
            terms = cls._parse_gam_rhs_terms(rhs)
            model_options = cls._parse_gam_option_tokens(
                fragments[1] if len(fragments) == 2 else ""
            )
        allowed = {"spline", "splines", "df", "degree"}
        unknown = sorted(set(model_options) - allowed)
        if unknown:
            raise CodegenError(
                "PROC GAM: unsupported MODEL option(s): "
                + ", ".join(name.upper() + "=" for name in unknown)
                + "; supported options are DF=, DEGREE=, and SPLINE"
            )
        return y, terms, model_options

    @staticmethod
    def _coerce_gam_int(value, label: str, default: int | None = None,
                        minimum: int | None = None) -> int | None:
        if value is None:
            return default
        if isinstance(value, bool):
            raise CodegenError(f"PROC GAM: {label} must be an integer")
        if isinstance(value, dict):
            # Parenthesized PROC options are represented as a dict by the
            # parser; accept a one-value dict for simple scalar options.
            values = list(value.values())
            if len(values) != 1:
                raise CodegenError(f"PROC GAM: {label} must be a single integer")
            value = values[0]
        if isinstance(value, (list, tuple)):
            if len(value) != 1:
                raise CodegenError(f"PROC GAM: {label} must be a single integer")
            value = value[0]
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise CodegenError(f"PROC GAM: {label} must be an integer; got {value!r}") from None
        if not math.isfinite(number) or number != int(number):
            raise CodegenError(f"PROC GAM: {label} must be an integer; got {value!r}")
        result = int(number)
        if minimum is not None and result < minimum:
            raise CodegenError(f"PROC GAM: {label} must be at least {minimum}; got {result}")
        return result

    @staticmethod
    def _gam_output_stats(output_clause: dict) -> dict:
        """Normalize GAM OUTPUT keywords to the regression-style p/r mapping."""
        if not output_clause.get("out"):
            raise CodegenError("PROC GAM: OUTPUT requires OUT=<dataset>")
        unsupported = output_clause.get("unsupported_tokens", [])
        aliases = {
            "p": "p", "pred": "p", "predicted": "p",
            "r": "r", "resid": "r", "residual": "r",
        }
        bare_stats: list[str] = []
        unknown_stats: list[str] = []
        for item in unsupported:
            key = str(item).lower()
            if key in aliases:
                bare_stats.append(key)
            else:
                unknown_stats.append(str(item))
        if unknown_stats:
            raise CodegenError(
                "PROC GAM: unsupported OUTPUT statistic(s): "
                + ", ".join(unknown_stats)
            )
        result: dict[str, list[str]] = {}
        for statkw in bare_stats:
            canonical = aliases[statkw]
            name = "P_y" if canonical == "p" else "R_y"
            result.setdefault(canonical, [])
            if name not in result[canonical]:
                result[canonical].append(name)
        for statkw, var, names in output_clause.get("stats", []):
            key = str(statkw).lower()
            if key not in aliases:
                raise CodegenError(
                    f"PROC GAM: OUTPUT statistic {statkw.upper()}= is not supported; "
                    "use P=/PREDICTED= and RESIDUAL=/R="
                )
            canonical = aliases[key]
            if var is not None:
                # The native ``STAT(response)=prefix`` spelling is not a GAM
                # output statistic in this baseline.  Reject it explicitly
                # instead of silently assigning an unrelated column.
                raise CodegenError(
                    f"PROC GAM: OUTPUT {statkw.upper()}(...) form is not supported; "
                    f"use {statkw.upper()}=column-name"
                )
            if not names:
                name = "P_y" if canonical == "p" else "R_y"
            elif len(names) == 1:
                name = names[0]
            else:
                raise CodegenError(
                    f"PROC GAM: OUTPUT {statkw.upper()}= accepts one column name; "
                    "this response-only model emits one statistic"
                )
            result.setdefault(canonical, [])
            if name in result[canonical]:
                raise CodegenError(
                    f"PROC GAM: OUTPUT column {name.upper()}= is specified more than once"
                )
            result[canonical].append(name)
        if not result:
            # SAS creates fitted values when OUTPUT OUT= has no statistic
            # keyword.  Keep that useful behavior explicit and deterministic.
            result["p"] = ["P_y"]
        return result

    @staticmethod
    def _parse_gam_option_value(value):
        """Normalize a GAM PROC option into a scalar or a small options dict."""
        if isinstance(value, dict):
            return value
        if value is True:
            return True
        return value

    def _gen_proc_gam(self, proc: A.ProcStep):
        """Generate a Gaussian/identity additive B-spline regression.

        This baseline expands every plain numeric MODEL predictor into its own
        deterministic B-spline basis and fits the resulting additive design by
        OLS.  It is intentionally not a claim to reproduce SAS PROC GAM's
        penalized backfitting/GCV implementation; DIST=, LINK=, CLASS, LOESS,
        SCORE, and the other GAM-specific analyses are rejected explicitly.
        """
        model_clauses = [value for key, value in proc.clauses if key == "model"]
        if not model_clauses:
            raise CodegenError("PROC GAM requires a MODEL statement")
        if len(model_clauses) > 1:
            raise CodegenError("PROC GAM supports exactly one MODEL statement")
        y, terms, model_options = self._parse_gam_model(model_clauses[0])
        output_clauses = [value for key, value in proc.clauses if key == "output"]
        if len(output_clauses) > 1:
            raise CodegenError("PROC GAM supports at most one OUTPUT statement")
        spline_clauses = [value for key, value in proc.clauses if key == "spline"]
        if len(spline_clauses) > 1:
            raise CodegenError("PROC GAM supports at most one SPLINE statement")

        allowed_clauses = {"model", "output", "where", "spline"}
        unsupported_clauses = sorted({key for key, _ in proc.clauses if key not in allowed_clauses})
        if unsupported_clauses:
            raise CodegenError(
                "PROC GAM: statement(s) not supported by this compiler: "
                + ", ".join(name.upper() for name in unsupported_clauses)
                + "; supported statements are MODEL, OUTPUT, and WHERE"
            )

        # A separate SPLINE statement is not native old-style PROC GAM syntax,
        # but accepting its simple DF=/DEGREE= form is useful for teaching
        # examples and keeps the option grammar in one place.
        merged_options: dict = {}
        proc_spline = self._parse_gam_option_value(proc.options.get("spline"))
        if isinstance(proc_spline, dict):
            merged_options.update(proc_spline)
        elif proc_spline not in (None, False, True):
            merged_options.update(self._parse_gam_option_tokens(str(proc_spline)))
        if "df" in proc.options:
            merged_options["df"] = proc.options["df"]
        if "degree" in proc.options:
            merged_options["degree"] = proc.options["degree"]
        for key, value in proc.clauses:
            if key == "spline" and value:
                spline_text = str(value).strip().rstrip(";").strip()
                merged_options.update(self._parse_gam_option_tokens(spline_text))
        # MODEL options are allowed to refine the global defaults, but a
        # conflicting explicit value must not silently win by source order.
        # Reject PROC/separate-SPLINE versus MODEL conflicts so a caller's
        # intended DF/DEGREE is unambiguous.
        for key, value in model_options.items():
            if key in merged_options and merged_options[key] != value:
                raise CodegenError(
                    f"PROC GAM: conflicting {key.upper()}= values were supplied "
                    "at both PROC/MODEL levels"
                )
            merged_options[key] = value
        unknown = sorted(set(merged_options) - {"spline", "splines", "df", "degree"})
        if unknown:
            raise CodegenError(
                "PROC GAM: unsupported option(s): "
                + ", ".join(name.upper() + "=" for name in unknown)
            )

        global_df = self._coerce_gam_int(merged_options.get("df"), "DF", 4)
        global_degree = self._coerce_gam_int(merged_options.get("degree"), "DEGREE", 3, 1)
        if global_degree > 3:
            raise CodegenError(
                "PROC GAM: DEGREE= must be 1, 2, or 3; higher-order bases are not supported"
            )
        xs: list[str] = []
        spline_dfs: list[int] = []
        spline_degrees: list[int] = []
        for name, effect_options in terms:
            xs.append(name)
            degree = self._coerce_gam_int(
                effect_options.get("degree"), f"DEGREE for {name}", global_degree, 1
            )
            if degree > 3:
                raise CodegenError(
                    f"PROC GAM: DEGREE for {name} must be 1, 2, or 3; got {degree}"
                )
            requested_df = self._coerce_gam_int(
                effect_options.get("df"), f"DF for {name}", global_df
            )
            minimum_df = degree + 1
            if requested_df < minimum_df:
                raise CodegenError(
                    f"PROC GAM: DF for {name} must be at least {minimum_df} "
                    f"when DEGREE={degree}; got {requested_df}"
                )
            spline_dfs.append(requested_df)
            spline_degrees.append(degree)

        allowed_proc_options = {
            "data", "df", "degree", "spline", "obs", "firstobs",
            "_data_where", "_data_options",
        }
        unknown_proc = sorted(set(proc.options) - allowed_proc_options)
        if unknown_proc:
            raise CodegenError(
                "PROC GAM: unsupported PROC option(s): "
                + ", ".join(name.upper() for name in unknown_proc)
            )
        if proc.options.get("_data_options"):
            raise CodegenError(
                "PROC GAM: DATA= options support only WHERE=, OBS=, and "
                "FIRSTOBS=; other dataset options are not supported"
            )

        output_clause = self._clause(proc, "output")
        if output_clause is not None:
            out_stats = self._gam_output_stats(output_clause)
            out = output_clause["out"]
            out_raw = output_clause.get("out_raw")
            out_stats_lit = repr(out_stats)
        else:
            out = None
            out_raw = None
            out_stats_lit = "None"

        dsname = self._resolve_ds(proc)
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        data_where = proc.options.get("_data_where")
        if data_where is not None:
            self.w(
                "_df = _r.apply_ds_opts(_df, where=(lambda row: "
                f"_r.truthy({self.gen_expr(data_where, varmap='row')})))"
            )
        self._gen_proc_filters(proc)
        self.w(
            f"_scored = _r.proc_gam_fit(_df, {y!r}, {xs!r}, "
            f"spline_df={spline_dfs!r}, degree={spline_degrees!r}, "
            f"out_stats={out_stats_lit})"
        )
        if out:
            self._store_out(out_raw, out, "_scored")

    @staticmethod
    def _output_stat_dict(output_clause: dict) -> dict:
        # Normalize long-form aliases to the short canonical keys used by runtimes.
        # Note: "pred" is NOT normalized because PROC COUNTREG specifically uses
        # out_stats.get("pred", []); only "predicted" → "p" and "residual" → "r".
        _aliases = {
            "predicted": "p",
            "residual": "r",
        }
        out_stats: dict = {}
        for (statkw, var, names) in output_clause.get("stats", []):
            if var is None and isinstance(names, list):
                key = _aliases.get(statkw.lower(), statkw)
                out_stats.setdefault(key, []).extend(names)
        return out_stats

    def _src_for_option(self, proc: A.ProcStep, key: str) -> tuple:
        """Like _proc_src but for a PROC option other than DATA= (e.g.
        PROC COMPARE's BASE=/COMPARE=). Returns (python_expr, flat_name)."""
        raw = proc.options.get(key)
        if not isinstance(raw, str):
            raise CodegenError(f"PROC {proc.name.upper()} requires {key.upper()}=")
        flat = normalize_dsname(raw)
        if "." in raw:
            lib, tbl = raw.split(".", 1)
            if lib.lower() in self.db_libs and lib.lower() != "work":
                return f"_r.db_read_table({lib.lower()!r}, {tbl.lower()!r})", flat
        return f"_DS[{flat!r}]", flat

    def _gen_proc_compare(self, proc: A.ProcStep):
        # DATA= is a synonym for BASE= in PROC COMPARE
        if "data" in proc.options and "base" not in proc.options:
            proc.options["base"] = proc.options["data"]
        base_expr, _ = self._src_for_option(proc, "base")
        compare_expr, _ = self._src_for_option(proc, "compare")
        id_clause = self._clause(proc, "id")
        var_clause = self._clause(proc, "var")
        by_clause = self._clause(proc, "by")
        id_vars = [n for n, _ in id_clause] if id_clause else None
        var_list = [n for n, _ in var_clause] if var_clause else None
        by_vars = [n for n, _ in by_clause] if by_clause else None
        criterion_raw = proc.options.get("criterion")
        criterion = float(criterion_raw) if criterion_raw is not None else 0.0
        transform_clauses = [v for k, v in proc.clauses if k == "transform"]
        transforms: dict = {}
        for names, func_name in transform_clauses:
            for n in names:
                transforms[n] = func_name
        self.w(f"_base = {base_expr}")
        self.w(f"_compare = {compare_expr}")
        self.w(
            f"_cmp_diffs = _r.proc_compare_report(_base, _compare, "
            f"id_vars={id_vars!r}, var_list={var_list!r}, "
            f"by_vars={by_vars!r}, criterion={criterion!r}, "
            f"transforms={transforms!r})"
        )
        out_raw = proc.options.get("out")
        if isinstance(out_raw, str):
            out = normalize_dsname(out_raw)
            self._store_out(out_raw, out, "_cmp_diffs")

    def _gen_proc_corr(self, proc: A.ProcStep):
        dsname = self._resolve_ds(proc)
        var_clause = self._clause(proc, "var")
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        if var_clause:
            cols = [n for n, _ in var_clause]
        else:
            self.w("_cols = [c for c in _df.columns if pd.api.types.is_numeric_dtype(_df[c])]")
            cols = None
        cl = repr(cols) if cols is not None else "_cols"
        with_clause = self._clause(proc, "with")
        with_cols = [n for n, _ in with_clause] if with_clause else None
        methods = []
        if proc.options.get("spearman") not in (None, False, "0"):
            methods.append("spearman")
        if proc.options.get("kendall") not in (None, False, "0"):
            methods.append("kendall")
        noprint = bool(proc.options.get("noprint"))
        if with_cols:
            self.w(f"_corr = _r.proc_corr_with_report(_df, {cl}, {with_cols!r}, methods={methods!r}, noprint={noprint!r})")
        else:
            self.w(f"_corr = _r.proc_corr_report(_df, {cl}, methods={methods!r}, noprint={noprint!r})")
        out = proc.options.get("out") or proc.options.get("outp")
        raw_out = out
        if isinstance(out, str):
            out = normalize_dsname(out)
            self.w("_corr_out = _corr.reset_index().rename(columns={'index': '_name_'})")
            self._store_out(raw_out, out, "_corr_out")

    def _gen_proc_ttest(self, proc: A.ProcStep):
        dsname = self._resolve_ds(proc)
        var_clause = self._clause(proc, "var")
        class_clause = self._clause(proc, "class")
        paired_clause = self._clause(proc, "paired")
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        var_names = [n for n, _ in var_clause] if var_clause else []
        class_var = class_clause[0][0] if class_clause else None
        paired_pairs = paired_clause if paired_clause else []
        h0_raw = proc.options.get("h0", 0)
        try:
            h0 = float(h0_raw)
        except (TypeError, ValueError):
            h0 = 0.0
        self.w(
            f"_r.proc_ttest_report(_df, {var_names!r}, {class_var!r}, "
            f"{paired_pairs!r}, h0={h0!r})"
        )

    def _gen_proc_ftest(self, proc: A.ProcStep):
        """Generate the focused variance-test subset of PROC FTEST.

        Supported forms are a one-sample variance test for each VAR, or an
        independent two-sample test with one CLASS variable and exactly two
        observed levels.  H0= is a positive null variance/ratio and ALPHA=
        controls confidence limits and the reject decision.  Other forms are
        rejected explicitly instead of being silently ignored.
        """
        var_clauses = [p for k, p in proc.clauses if k == "var"]
        class_clauses = [p for k, p in proc.clauses if k == "class"]
        where_clauses = [p for k, p in proc.clauses if k == "where"]
        output_clauses = [p for k, p in proc.clauses if k == "output"]
        allowed_clauses = {"var", "class", "where", "output"}
        for kind, _payload in proc.clauses:
            if kind not in allowed_clauses:
                raise CodegenError(
                    f"PROC FTEST does not support the {kind.upper()} statement; "
                    "supported statements are VAR, CLASS, WHERE, and OUTPUT OUT="
                )
        if len(var_clauses) != 1 or not var_clauses[0]:
            raise CodegenError("PROC FTEST requires exactly one nonempty VAR statement")
        var_names = [name for name, _ in var_clauses[0]]
        if len(set(var_names)) != len(var_names):
            raise CodegenError("PROC FTEST VAR statement contains a duplicate variable")
        if len(where_clauses) > 1:
            raise CodegenError("PROC FTEST supports only one WHERE statement")
        if len(class_clauses) > 1:
            raise CodegenError("PROC FTEST supports only one CLASS statement")
        if class_clauses:
            class_names = [name for name, _ in class_clauses[0]]
            if len(class_names) != 1:
                raise CodegenError(
                    "PROC FTEST supports exactly one CLASS variable for the "
                    "two-independent-sample test"
                )
            class_var = class_names[0]
            if class_var in var_names:
                raise CodegenError(
                    "PROC FTEST CLASS variable must differ from the VAR response variable"
                )
        else:
            class_var = None

        allowed_options = {
            "data", "h0", "alpha", "out", "obs", "firstobs", "_data_where",
            "_data_options", "_extra",
        }
        for key in proc.options:
            if key not in allowed_options:
                if key == "_data_options":
                    detail = " (unsupported DATA= option)"
                elif key == "_extra":
                    detail = " (unexpected PROC option token)"
                else:
                    detail = ""
                raise CodegenError(
                    f"PROC FTEST does not support option {key.upper()}{detail}; "
                    "supported options are DATA=, H0=, ALPHA=, OUT=, OBS=, "
                    "and FIRSTOBS="
                )
        if proc.options.get("_data_options"):
            raise CodegenError(
                "PROC FTEST supports only OBS=, FIRSTOBS=, and WHERE= options "
                "inside DATA=; other DATA= options are not supported"
            )
        if proc.options.get("_extra"):
            raise CodegenError(
                "PROC FTEST received unsupported or malformed PROC option "
                f"token(s): {proc.options['_extra']!r}"
            )
        if proc.options.get("data") is not None:
            data_value = proc.options["data"]
            if not isinstance(data_value, str) or not data_value.strip() or data_value.strip() == ";":
                raise CodegenError("PROC FTEST DATA= must name a dataset")

        def _finite_option(key: str, default: float) -> float:
            raw = proc.options.get(key, default)
            if isinstance(raw, bool):
                raise CodegenError(f"PROC FTEST {key.upper()}= must be finite and numeric")
            try:
                value = float(raw)
            except (TypeError, ValueError, OverflowError):
                raise CodegenError(
                    f"PROC FTEST {key.upper()}= must be finite and numeric, got {raw!r}"
                ) from None
            if not math.isfinite(value):
                raise CodegenError(f"PROC FTEST {key.upper()}= must be finite")
            return value

        h0 = _finite_option("h0", 1.0)
        if h0 <= 0:
            raise CodegenError("PROC FTEST H0= must be strictly positive")
        alpha = _finite_option("alpha", 0.05)
        if not 0.0 < alpha < 1.0:
            raise CodegenError("PROC FTEST ALPHA= must be strictly between 0 and 1")

        for key in ("obs", "firstobs"):
            raw = proc.options.get(key)
            if raw is None:
                continue
            if isinstance(raw, bool):
                raise CodegenError(f"PROC FTEST {key.upper()}= must be a positive integer")
            try:
                numeric = float(raw)
                if not numeric.is_integer() or numeric < 1:
                    raise ValueError
                proc.options[key] = str(int(numeric))
            except (TypeError, ValueError, OverflowError):
                raise CodegenError(
                    f"PROC FTEST {key.upper()}= must be a positive integer"
                ) from None

        proc_out = proc.options.get("out")
        if proc_out is not None and (
            not isinstance(proc_out, str)
            or not proc_out.strip()
            or proc_out.strip() == ";"
        ):
            raise CodegenError("PROC FTEST OUT= must name a dataset")
        if len(output_clauses) > 1:
            raise CodegenError("PROC FTEST supports only one OUTPUT statement")
        output_clause = output_clauses[0] if output_clauses else None
        output_name = output_clause.get("out") if output_clause is not None else None
        if output_clause is not None and (
            output_clause.get("unsupported_tokens")
            or output_clause.get("stats")
            or not isinstance(output_name, str)
            or not output_name.strip()
            or output_name.strip() == ";"
        ):
            raise CodegenError(
                "PROC FTEST OUTPUT supports only OUT=<dataset>; statistic "
                "selection is not supported"
            )
        if output_clause is not None and proc_out is not None:
            raise CodegenError(
                "PROC FTEST accepts OUTPUT OUT= or the PROC-level OUT= alias, not both"
            )

        # Validate syntax before resolving DATA so a malformed step gets the
        # useful FTEST diagnostic rather than a secondary dataset error.
        dsname = self._resolve_ds(proc)
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        data_where = proc.options.get("_data_where")
        if data_where is not None:
            self.w(
                "_df = _r.apply_ds_opts(_df, where=(lambda row: "
                f"_r.truthy({self.gen_expr(data_where, varmap='row')})))"
            )
        self._gen_proc_filters(proc)
        self.w(
            f"_ftest_result = _r.proc_ftest_report(_df, {var_names!r}, "
            f"{class_var!r}, h0={h0!r}, alpha={alpha!r})"
        )
        if output_clause is not None:
            self._store_out(
                output_clause.get("out_raw"), output_clause["out"], "_ftest_result"
            )
        elif proc_out is not None:
            self._store_out(proc_out, normalize_dsname(proc_out), "_ftest_result")

    def _gen_proc_multtest(self, proc: A.ProcStep):
        """Adjust pre-computed p-values with a bounded set of SAS methods.

        Real SAS MULTTEST can also compute raw p-values from TEST/CLASS
        designs with bootstrap, permutation, bump-hunting, and bio-assay
        engines.  None of that is implemented here: this focused path only
        adjusts numeric p-value columns named by VAR.  Unsupported PROC
        methods and raw-test statements are therefore rejected rather than
        being mistaken for the supported p-value-input subset.

        Both PDATA= and this compiler's usual DATA= name the p-value input
        dataset.  Multiple selected methods always use the documented
        canonical method order for both the listing and OUT= columns, not
        their order of appearance in PROC source.  Omitting all method
        flags keeps the historical three-method default.
        """
        method_order = tuple(_rt.MULTTEST_METHOD_SPECS)
        if proc.options.get("_extra"):
            raise CodegenError(
                "PROC MULTTEST: unsupported or malformed PROC option token(s): "
                f"{proc.options['_extra']!r}; adjustment methods are bare keywords"
            )

        allowed_options = {"data", "pdata", "out", *method_order}
        unknown = [key for key in proc.options if key not in allowed_options]
        if unknown:
            rendered = []
            for key in unknown:
                value = proc.options[key]
                rendered.append(
                    key.upper() if value is True else f"{key.upper()}={value!r}"
                )
            supported = ", ".join(method.upper() for method in method_order)
            raise CodegenError(
                "PROC MULTTEST: unsupported PROC option(s): "
                + ", ".join(rendered)
                + "; supported options are DATA=, PDATA=, OUT=, and bare "
                + f"adjustment-method flags ({supported})"
            )

        for key in ("data", "pdata", "out"):
            if key in proc.options and (
                not isinstance(proc.options[key], str)
                or not proc.options[key].strip()
            ):
                raise CodegenError(
                    f"PROC MULTTEST {key.upper()}= requires a dataset name"
                )
        if "data" in proc.options and "pdata" in proc.options:
            raise CodegenError(
                "PROC MULTTEST: DATA= and PDATA= cannot both be specified"
            )
        malformed_flags = [
            method.upper()
            for method in method_order
            if method in proc.options and proc.options[method] is not True
        ]
        if malformed_flags:
            raise CodegenError(
                "PROC MULTTEST adjustment method(s) are flags and do not take "
                f"values: {', '.join(malformed_flags)}"
            )

        # VAR and WHERE are the complete statement surface for pre-computed
        # p-values.  In particular, reject TEST/CLASS/CONTRAST/FREQ/STRATA
        # rather than silently running the default adjustment as though those
        # raw-test engines had been honored.
        self._validate_proc_clauses(
            proc,
            ("var", "where"),
            "MULTTEST",
            "VAR and WHERE for pre-computed p-value input",
        )

        if "data" not in proc.options and isinstance(proc.options.get("pdata"), str):
            proc.options["data"] = proc.options["pdata"]
        dsname = self._resolve_ds(proc)
        var_clause = self._clause(proc, "var")
        if not var_clause:
            raise CodegenError(
                "PROC MULTTEST requires a VAR statement naming the raw "
                "p-value column(s) to adjust"
            )
        var_names = [n for n, _ in var_clause]
        methods = [
            method for method in method_order if proc.options.get(method) is True
        ]
        if not methods:
            # Preserve the original compiler default: the two new methods
            # are opt-in and do not silently change no-method output.
            methods = list(_rt.MULTTEST_DEFAULT_METHODS)
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(f"_multtest_out = _r.proc_multtest_report(_df, {var_names!r}, {methods!r})")
        out_raw = proc.options.get("out")
        if isinstance(out_raw, str):
            out = normalize_dsname(out_raw)
            self._store_out(out_raw, out, "_multtest_out")

    def _gen_proc_anova(self, proc: A.ProcStep):
        """One-way ANOVA (exactly one CLASS variable and a MODEL statement
        whose right-hand side is that same variable) is handled by the
        original, untouched code path below, ending in
        proc_anova_oneway_report. Two-way and N-way ANOVA (2+ CLASS
        variables) is routed to the newer proc_anova_multiway_report path,
        which supports main-effect (`a`) and `*`-interaction (`a*b`,
        `a*b*c`, ...) MODEL terms."""
        dsname = self._resolve_ds(proc)
        class_clause = self._clause(proc, "class")
        if not class_clause:
            raise CodegenError("PROC ANOVA requires a CLASS statement")
        if len(class_clause) == 1:
            # -- one-way path: unchanged from before multi-way support --
            class_var = class_clause[0][0]
            model_raw = self._clause(proc, "model")
            if not model_raw:
                raise CodegenError("PROC ANOVA requires a MODEL statement")
            y, xs = self._parse_model_stmt(model_raw)
            if len(xs) != 1:
                raise CodegenError(
                    "PROC ANOVA: multi-way ANOVA (more than one variable on the "
                    "right-hand side of MODEL) is not supported here; only "
                    "one-way ANOVA (MODEL y = class_var;) is supported"
                )
            if xs[0] != class_var:
                raise CodegenError(
                    f"PROC ANOVA: MODEL right-hand side variable {xs[0]!r} must "
                    f"match the CLASS variable {class_var!r} for one-way ANOVA"
                )
            self.w(f"_df = {self._proc_src(proc, dsname)}")
            self._gen_proc_filters(proc)
            self.w(f"_r.proc_anova_oneway_report(_df, {y!r}, {class_var!r})")
            # Process MEANS clauses (same grammar as PROC GLM MEANS)
            for kind, payload in proc.clauses:
                if kind != "means" or not isinstance(payload, str):
                    continue
                body = re.sub(r"(?i)^\s*means\s+", "", payload).rstrip(";").strip()
                parts = body.split("/", 1)
                var_part = parts[0].strip()
                opt_part = parts[1].strip().lower() if len(parts) > 1 else ""
                means_vars = [v.strip().lower() for v in var_part.split() if v.strip()]
                want_tukey = bool(re.search(r"\btukey\b", opt_part))
                want_bon = bool(re.search(r"\bbon(ferroni)?\b", opt_part))
                if means_vars:
                    self.w(
                        f"_r.proc_glm_means(_df, {y!r}, [{class_var!r}], [{class_var!r}], "
                        f"{means_vars!r}, tukey={want_tukey!r}, bon={want_bon!r}, dunnett=False)"
                    )
            return

        # -- multi-way path: 2+ CLASS variables --
        class_vars = [n for n, _ in class_clause]
        model_raw = self._clause(proc, "model")
        if not model_raw:
            raise CodegenError("PROC ANOVA requires a MODEL statement")
        y, xs = self._parse_model_stmt(model_raw)
        for term in xs:
            for v in term.split("*"):
                if v not in class_vars:
                    raise CodegenError(
                        f"PROC ANOVA: MODEL term {term!r} references {v!r}, "
                        f"which is not a declared CLASS variable "
                        f"({', '.join(class_vars)})"
                    )
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(f"_r.proc_anova_multiway_report(_df, {y!r}, {xs!r}, {class_vars!r})")
        # Process MEANS clauses for multi-way ANOVA
        for kind, payload in proc.clauses:
            if kind != "means" or not isinstance(payload, str):
                continue
            body = re.sub(r"(?i)^\s*means\s+", "", payload).rstrip(";").strip()
            parts = body.split("/", 1)
            var_part = parts[0].strip()
            opt_part = parts[1].strip().lower() if len(parts) > 1 else ""
            means_vars = [v.strip().lower() for v in var_part.split() if v.strip()]
            want_tukey = bool(re.search(r"\btukey\b", opt_part))
            want_bon = bool(re.search(r"\bbon(ferroni)?\b", opt_part))
            if means_vars:
                self.w(
                    f"_r.proc_glm_means(_df, {y!r}, {xs!r}, {class_vars!r}, "
                    f"{means_vars!r}, tukey={want_tukey!r}, bon={want_bon!r}, dunnett=False)"
                )

    def _gen_proc_nested(self, proc: A.ProcStep):
        self._validate_proc_options(proc, ("data", "obs", "firstobs"), "NESTED")
        self._validate_proc_clauses(proc, ("class", "var", "where"), "NESTED", "CLASS, VAR, WHERE")
        dsname = self._resolve_ds(proc)
        class_clause = self._clause(proc, "class")
        if not class_clause:
            raise CodegenError("PROC NESTED requires a CLASS statement (nesting factors, outer to inner)")
        var_clause = self._clause(proc, "var")
        if not var_clause:
            raise CodegenError("PROC NESTED requires a VAR statement")
        class_vars = [n for n, _ in class_clause]
        var_list = [n for n, _ in var_clause]
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(f"_r.proc_nested_fit(_df, {class_vars!r}, {var_list!r})")

    def _gen_proc_npar1way(self, proc: A.ProcStep):
        """Wilcoxon rank-sum (2-level CLASS) / Kruskal-Wallis (k>2-level
        CLASS) only -- other NPAR1WAY test options (EDF, MEDIAN, SAVAGE,
        etc.) are not implemented."""
        dsname = self._resolve_ds(proc)
        class_clause = self._clause(proc, "class")
        if not class_clause or len(class_clause) != 1:
            raise CodegenError(
                "PROC NPAR1WAY requires a CLASS statement with exactly one variable"
            )
        class_var = class_clause[0][0]
        var_clause = self._clause(proc, "var")
        if not var_clause:
            raise CodegenError("PROC NPAR1WAY requires a VAR statement")
        var_names = [n for n, _ in var_clause]
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(f"_r.proc_npar1way_report(_df, {var_names!r}, {class_var!r})")

    def _gen_proc_npvar(self, proc: A.ProcStep):
        """Generate the deliberately small, one-sample PROC NPVAR subset.

        The supported grammar is deliberately explicit rather than permissive:
        ``VAR`` names one or more numeric response variables, ``H0=`` is a
        finite numeric constant (default 0), and the ``WILCOXON``/``SIGN``
        PROC options select the two implemented two-sided location tests.
        With neither test selected both are run, matching the useful default
        of SAS's one-sample location-test reporting.  ``WHERE`` and an optional
        ``OUTPUT OUT=``/``OUT=`` are supported; classification, paired data,
        BY groups, weights, exact-test controls, confidence intervals, and all
        other real PROC NPVAR options/statements are rejected here instead of
        being silently ignored.
        """

        # VAR is intentionally required.  Requiring the statement keeps a
        # typo from turning a character/metadata column into an analysis
        # variable and makes this compiler's supported subset unambiguous.
        var_clauses = [payload for kind, payload in proc.clauses if kind == "var"]
        if not var_clauses:
            raise CodegenError("PROC NPVAR requires a VAR statement naming one or more numeric variables")
        if len(var_clauses) > 1:
            raise CodegenError("PROC NPVAR supports only one VAR statement")
        var_names = [name for name, _ in var_clauses[0]]
        if not var_names:
            raise CodegenError("PROC NPVAR requires a VAR statement naming one or more numeric variables")
        if len(set(var_names)) != len(var_names):
            raise CodegenError("PROC NPVAR VAR statement contains a duplicate variable name")

        allowed_clauses = {"var", "where", "output"}
        if sum(1 for kind, _payload in proc.clauses if kind == "where") > 1:
            raise CodegenError("PROC NPVAR supports only one WHERE statement")
        for kind, _payload in proc.clauses:
            if kind not in allowed_clauses:
                raise CodegenError(
                    f"PROC NPVAR does not support the {kind.upper()} statement; "
                    "supported statements are VAR, WHERE, and OUTPUT OUT="
                )

        allowed_options = {
            "data", "h0", "wilcoxon", "sign", "out", "obs", "firstobs",
        }
        for key, value in proc.options.items():
            if key not in allowed_options:
                raise CodegenError(
                    f"PROC NPVAR does not support option {key.upper()}; "
                    "supported options are DATA=, H0=, WILCOXON, SIGN, OUT=, "
                    "OBS=, and FIRSTOBS="
                )
            if key in ("wilcoxon", "sign") and value is not True:
                raise CodegenError(
                    f"PROC NPVAR option {key.upper()} is a flag and does not take a value"
                )
            if key in ("obs", "firstobs"):
                if isinstance(value, str):
                    if not value.isdigit():
                        raise CodegenError(
                            f"PROC NPVAR {key.upper()}= must be a positive integer"
                        )
                    limit = int(value)
                else:
                    try:
                        if isinstance(value, float) and not value.is_integer():
                            raise ValueError
                        limit = int(value)
                    except (TypeError, ValueError):
                        raise CodegenError(
                            f"PROC NPVAR {key.upper()}= must be a positive integer"
                        ) from None
                if limit < 1:
                    raise CodegenError(f"PROC NPVAR {key.upper()}= must be a positive integer")

        h0_raw = proc.options.get("h0", 0.0)
        if isinstance(h0_raw, bool):
            raise CodegenError("PROC NPVAR H0= must be a finite numeric constant")
        try:
            h0 = float(h0_raw)
        except (TypeError, ValueError, OverflowError):
            raise CodegenError(
                f"PROC NPVAR H0= must be a finite numeric constant, got {h0_raw!r}"
            ) from None
        if not math.isfinite(h0):
            raise CodegenError("PROC NPVAR H0= must be a finite numeric constant")

        tests = []
        if proc.options.get("wilcoxon") is True:
            tests.append("wilcoxon")
        if proc.options.get("sign") is True:
            tests.append("sign")
        if not tests:
            # Run both useful one-sample location tests when the source does
            # not select one; this compiler's documented default is explicit.
            tests = ["wilcoxon", "sign"]

        # OUTPUT has a deliberately small, documented shape: one result row
        # per VAR/test pair.  Statistic-selection keywords are not guessed at.
        output_clauses = [payload for kind, payload in proc.clauses if kind == "output"]
        if len(output_clauses) > 1:
            raise CodegenError("PROC NPVAR supports only one OUTPUT statement")
        output_clause = output_clauses[0] if output_clauses else None
        if output_clause is not None:
            if output_clause.get("unsupported_tokens"):
                raise CodegenError(
                    "PROC NPVAR OUTPUT supports only OUT=<dataset>; "
                    "unsupported OUTPUT syntax was rejected"
                )
            if output_clause.get("stats"):
                raise CodegenError(
                    "PROC NPVAR OUTPUT statistic-selection options are not supported; "
                    "use OUTPUT OUT= to write the standard result rows"
                )
            if not output_clause.get("out"):
                raise CodegenError("PROC NPVAR OUTPUT requires OUT=<dataset>")

        proc_out = proc.options.get("out")
        if proc_out is not None and not isinstance(proc_out, str):
            raise CodegenError("PROC NPVAR OUT= must name a dataset")
        if proc_out is not None and output_clause is not None:
            raise CodegenError(
                "PROC NPVAR accepts OUTPUT OUT= or the PROC-level OUT= alias, not both"
            )
        # Resolve DATA= only after syntax validation, so a malformed PROC gets
        # the useful statement/option diagnostic instead of a secondary
        # "no prior dataset" error.
        dsname = self._resolve_ds(proc)
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(
            f"_npvar_result = _r.proc_npvar_report(_df, {var_names!r}, "
            f"h0={h0!r}, tests={tests!r})"
        )
        if output_clause is not None:
            out = output_clause["out"]
            self._store_out(output_clause.get("out_raw"), out, "_npvar_result")
        elif proc_out is not None:
            self._store_out(proc_out, normalize_dsname(proc_out), "_npvar_result")

    def _gen_proc_reg(self, proc: A.ProcStep):
        self._validate_proc_options(proc, ("data", "obs", "firstobs"), "REG")
        self._validate_proc_clauses(
            proc,
            ("model", "output", "where"),
            "REG",
            "MODEL, OUTPUT, and WHERE",
        )
        model_clauses = [payload for kind, payload in proc.clauses if kind == "model"]
        if len(model_clauses) != 1 or not model_clauses[0]:
            if not model_clauses:
                raise CodegenError("PROC REG requires a MODEL statement")
            raise CodegenError("PROC REG supports only one MODEL statement")

        model_raw = model_clauses[0]
        y, xs = self._parse_model_stmt(model_raw)
        model_opts = model_raw.split("/", 1)[1] if "/" in model_raw else ""
        want_vif = bool(re.search(r"(?i)\bvif\b", model_opts))
        want_clparm = bool(re.search(r"(?i)\bclparm\b", model_opts))
        want_covb = bool(re.search(r"(?i)\bcovb\b", model_opts))
        selection_m = re.search(r"(?i)\bselection\s*=\s*(\w+)", model_opts)
        selection = selection_m.group(1).lower() if selection_m else None
        if selection not in (None, "backward", "forward", "stepwise"):
            raise CodegenError(
                f"PROC REG: unsupported SELECTION={selection.upper()}; "
                "use BACKWARD, FORWARD, or STEPWISE"
            )
        slstay_m = re.search(r"(?i)\bslstay\s*=\s*([\d.]+)", model_opts)
        slstay = float(slstay_m.group(1)) if slstay_m else 0.05
        slentry_m = re.search(r"(?i)\bslentry\s*=\s*([\d.]+)", model_opts)
        slentry = float(slentry_m.group(1)) if slentry_m else 0.05
        output_clause = self._clause(proc, "output")
        dsname = self._resolve_ds(proc)
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        out_stats_lit = "None"
        out = None
        if output_clause and output_clause.get("out"):
            out = output_clause["out"]
            out_stats_lit = repr(self._output_stat_dict(output_clause))
        self.w(
            f"_scored = _r.proc_reg_fit(_df, {y!r}, {xs!r}, out_stats={out_stats_lit}, "
            f"vif={want_vif!r}, clparm={want_clparm!r}, covb={want_covb!r}, "
            f"selection={selection!r}, slstay={slstay!r}, slentry={slentry!r})"
        )
        if out:
            self._store_out(output_clause.get("out_raw"), out, "_scored")

    def _gen_proc_surveyreg(self, proc: A.ProcStep):
        """Survey-weighted linear regression via statsmodels WLS --
        structurally identical to PROC REG, swapping OLS for weighted
        least squares with an optional WEIGHT statement supplying the
        survey weight (every row defaults to weight 1, i.e. plain OLS,
        when WEIGHT is omitted -- the same unweighted-fallback convention
        SURVEYMEANS/SURVEYFREQ use). Real SAS SURVEYREG's STRATA/CLUSTER
        design statements and its Taylor-series linearization variance
        estimator are out of scope: STRATA/CLUSTER both raise a clear
        compile error rather than being silently ignored, and the
        reported standard errors are WLS's own model-based standard
        errors. OUTPUT OUT= P=/R= mirrors PROC REG exactly."""
        dsname = self._resolve_ds(proc)
        model_raw = self._clause(proc, "model")
        if not model_raw:
            raise CodegenError("PROC SURVEYREG requires a MODEL statement")
        y, xs = self._parse_model_stmt(model_raw)

        if self._clause(proc, "strata") is not None:
            raise CodegenError(
                "PROC SURVEYREG: STRATA is not supported (only a plain "
                "WEIGHT statement is -- no STRATA/CLUSTER design "
                "information, no design-based Taylor-series standard errors)"
            )
        if self._clause(proc, "cluster") is not None:
            raise CodegenError(
                "PROC SURVEYREG: CLUSTER is not supported (only a plain "
                "WEIGHT statement is -- no STRATA/CLUSTER design "
                "information, no design-based Taylor-series standard errors)"
            )

        weight_clause = self._clause(proc, "weight")
        if weight_clause and len(weight_clause) > 1:
            raise CodegenError("PROC SURVEYREG supports only a single WEIGHT variable")
        weight_var = weight_clause[0][0] if weight_clause else None

        output_clause = self._clause(proc, "output")
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        out_stats_lit = "None"
        out = None
        if output_clause and output_clause.get("out"):
            out = output_clause["out"]
            out_stats_lit = repr(self._output_stat_dict(output_clause))
        self.w(
            f"_scored = _r.proc_surveyreg_fit(_df, {y!r}, {xs!r}, weight={weight_var!r}, "
            f"out_stats={out_stats_lit})"
        )
        if out:
            self._store_out(output_clause.get("out_raw"), out, "_scored")

    def _gen_proc_rsreg(self, proc: A.ProcStep):
        """PROC RSREG (response surface regression) -- structurally close
        to PROC REG: MODEL y = x1 x2 ...; is required, with a plain
        numeric predictor list (no CLASS, same scope cut as REG/GLM).
        Unlike REG, the runtime automatically expands the predictor list
        into a full quadratic design (linear + squared + pairwise
        interaction terms) before fitting OLS, and additionally performs
        RSREG's classic canonical analysis (stationary point + Minimum/
        Maximum/Saddle Point classification) on the fitted surface.
        OUTPUT OUT= P=/R= is handled by the same generic machinery as
        REG/GLM/ROBUSTREG/QUANTREG."""
        dsname = self._resolve_ds(proc)
        model_raw = self._clause(proc, "model")
        if not model_raw:
            raise CodegenError("PROC RSREG requires a MODEL statement")
        y, xs = self._parse_model_stmt(model_raw)
        output_clause = self._clause(proc, "output")
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        out_stats_lit = "None"
        out = None
        if output_clause and output_clause.get("out"):
            out = output_clause["out"]
            out_stats_lit = repr(self._output_stat_dict(output_clause))
        self.w(
            f"_scored = _r.proc_rsreg_fit(_df, {y!r}, {xs!r}, out_stats={out_stats_lit})"
        )
        if out:
            self._store_out(output_clause.get("out_raw"), out, "_scored")

    def _gen_proc_robustreg(self, proc: A.ProcStep):
        """Robust linear regression via statsmodels RLM -- structurally
        identical to PROC REG, swapping OLS for M-estimation with Huber's
        T norm (real SAS ROBUSTREG's default METHOD=). METHOD= is detected
        from the MODEL clause's raw `/`-suffix text exactly like PROC REG's
        VIF/SELECTION= options; only METHOD=M is supported (MM/LTS/S are
        out of scope). OUTPUT OUT= P=/R= mirrors PROC REG exactly, since
        RLM's fitted result exposes .predict()/.resid the same way OLS's
        does."""
        dsname = self._resolve_ds(proc)
        model_raw = self._clause(proc, "model")
        if not model_raw:
            raise CodegenError("PROC ROBUSTREG requires a MODEL statement")
        y, xs = self._parse_model_stmt(model_raw)
        model_opts = model_raw.split("/", 1)[1] if "/" in model_raw else ""
        method_m = re.search(r"(?i)\bmethod\s*=\s*(\w+)", model_opts)
        method = method_m.group(1).lower() if method_m else "m"
        if method != "m":
            raise CodegenError(
                f"PROC ROBUSTREG: unsupported METHOD={method.upper()}; "
                "only METHOD=M (M-estimation with Huber's T norm) is supported"
            )
        output_clause = self._clause(proc, "output")
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        out_stats_lit = "None"
        out = None
        if output_clause and output_clause.get("out"):
            out = output_clause["out"]
            out_stats_lit = repr(self._output_stat_dict(output_clause))
        self.w(
            f"_scored = _r.proc_robustreg_fit(_df, {y!r}, {xs!r}, out_stats={out_stats_lit})"
        )
        if out:
            self._store_out(output_clause.get("out_raw"), out, "_scored")

    def _gen_proc_quantreg(self, proc: A.ProcStep):
        """Quantile regression via statsmodels QuantReg -- structurally
        identical to PROC REG/PROC ROBUSTREG, swapping OLS/RLM for
        QuantReg.fit(q=quantile). QUANTILE= (a PROC-statement option here,
        rather than real SAS QUANTREG's separate QUANTILE statement) picks
        the single quantile to fit, defaulting to 0.5 (the median) exactly
        like real SAS QUANTREG's own default. Only a single quantile value
        is supported: real SAS QUANTREG can fit several quantiles in one
        run via a space-/paren-separated QUANTILE= list, which is out of
        scope here -- the parser collects every value given so this raises
        a clear error instead of silently keeping only the first. No CLASS
        statement (same plain-numeric-predictor scope cut as PROC REG), and
        no MODEL `/` options (VIF/SELECTION= etc. are PROC REG's own
        territory). OUTPUT OUT= P=/R= mirrors PROC REG exactly, since
        QuantReg's fitted result exposes .predict()/.resid the same way
        OLS's does."""
        dsname = self._resolve_ds(proc)
        model_raw = self._clause(proc, "model")
        if not model_raw:
            raise CodegenError("PROC QUANTREG requires a MODEL statement")
        y, xs = self._parse_model_stmt(model_raw)
        quantile_raw = proc.options.get("quantile")
        if isinstance(quantile_raw, list):
            quantile_list = [float(q) for q in quantile_raw]
        elif quantile_raw is not None:
            quantile_list = [float(quantile_raw)]
        else:
            quantile_list = [0.5]
        for q in quantile_list:
            if not 0.0 < q < 1.0:
                raise CodegenError(
                    f"PROC QUANTREG: QUANTILE={q!r} must be strictly between 0 and 1"
                )
        output_clause = self._clause(proc, "output")
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        out_stats_lit = "None"
        out = None
        if output_clause and output_clause.get("out"):
            out = output_clause["out"]
            out_stats_lit = repr(self._output_stat_dict(output_clause))
        if len(quantile_list) > 1:
            self.w(
                f"_scored = _r.proc_quantreg_multi(_df, {y!r}, {xs!r}, "
                f"quantiles={quantile_list!r}, out_stats={out_stats_lit})"
            )
        else:
            self.w(
                f"_scored = _r.proc_quantreg_fit(_df, {y!r}, {xs!r}, "
                f"quantile={quantile_list[0]!r}, out_stats={out_stats_lit})"
            )
        if out:
            self._store_out(output_clause.get("out_raw"), out, "_scored")

    def _gen_proc_countreg(self, proc: A.ProcStep):
        """Count-data regression (Poisson / Negative Binomial) via
        statsmodels.discrete.discrete_model.Poisson/NegativeBinomial --
        structurally identical to PROC REG/ROBUSTREG/QUANTREG (plain-numeric
        `MODEL y = x1 x2 ...;` predictors only, no CLASS support), but for a
        count-valued response instead of a continuous one. DIST= is detected
        from the MODEL clause's raw `/`-suffix text exactly like PROC
        GENMOD's DIST=/LINK= detection, independently of _parse_model_stmt
        (which only ever returns the clean (y, xs) predictor list from
        before the `/`); it defaults to POISSON when omitted, matching real
        SAS COUNTREG's own default. Only DIST=POISSON and DIST=NEGBIN
        (Negative Binomial, NB2 parameterization) are supported -- see
        runtime.proc_countreg_fit's docstring for the full scope cuts
        (no CLASS, no zero-inflated/hurdle variants, no OFFSET=/exposure).

        OUTPUT OUT= PRED= reuses the same generic _output_stat_dict/
        _store_out machinery PROC REG/QUANTREG use for their OUTPUT OUT=
        P=/R=, just with PRED= (real SAS COUNTREG's own OUTPUT keyword for
        the fitted mean count) as the recognized statistic instead of P=/R=."""
        dsname = self._resolve_ds(proc)
        model_raw = self._clause(proc, "model")
        if not model_raw:
            raise CodegenError("PROC COUNTREG requires a MODEL statement")
        y, xs = self._parse_model_stmt(model_raw)
        model_opts = model_raw.split("/", 1)[1] if "/" in model_raw else ""

        dist_m = re.search(r"(?i)\bdist\s*=\s*(\w+)", model_opts)
        dist = dist_m.group(1).lower() if dist_m else "poisson"
        if dist not in _rt.COUNTREG_DIST_NAMES:
            raise CodegenError(
                f"PROC COUNTREG: unsupported DIST={dist.upper()!r}; supported "
                "distributions are POISSON, NEGBIN"
            )

        output_clause = self._clause(proc, "output")
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        out_stats_lit = "None"
        out = None
        if output_clause and output_clause.get("out"):
            out = output_clause["out"]
            out_stats_lit = repr(self._output_stat_dict(output_clause))
        self.w(
            f"_scored = _r.proc_countreg_fit(_df, {y!r}, {xs!r}, dist={dist!r}, "
            f"out_stats={out_stats_lit})"
        )
        if out:
            self._store_out(output_clause.get("out_raw"), out, "_scored")

    def _gen_proc_loess(self, proc: A.ProcStep):
        """PROC LOESS (local regression smoothing via statsmodels'
        smoothers_lowess.lowess) -- structurally closest to PROC REG
        (MODEL y = x; is required and parsed via _parse_model_stmt, and
        OUTPUT OUT= P=/R= reuses the same generic _output_stat_dict/
        _store_out machinery), but unlike every other MODEL-using PROC
        here, LOESS is scoped to *exactly one* numeric predictor -- real
        SAS LOESS does support multivariate local regression, but that's
        a deliberate, documented scope cut here, so MODEL y = x1 x2 ...;
        naming more than one predictor is rejected at compile time.

        SMOOTH= (a PROC-statement option, real SAS LOESS's own name for
        its local smoothing-window-fraction tuning parameter) maps
        directly onto lowess's own `frac` parameter and is resolved here
        at codegen time to an explicit float when given (validated to be
        strictly between 0 and 1); when omitted, an explicit None is
        passed through and runtime.proc_loess_fit defaults it to 0.3
        (statsmodels' own lowess default) -- real SAS LOESS instead
        defaults to an automatic AICC-/GCV-selected smoothing parameter,
        which is out of scope here.

        OUTPUT OUT= P= (fitted/smoothed values) reuses PROC REG's own
        OUTPUT OUT= machinery. R= (residual, y - fitted) is also
        supported here even though real SAS LOESS's own OUTPUT statement
        doesn't have an R= keyword (its keywords are P=/L95=/U95=/etc.)
        -- a residual is a residual, computed the same straightforward
        way REG's R= is."""
        dsname = self._resolve_ds(proc)
        model_raw = self._clause(proc, "model")
        if not model_raw:
            raise CodegenError("PROC LOESS requires a MODEL statement")
        y, xs = self._parse_model_stmt(model_raw)
        if len(xs) != 1:
            raise CodegenError(
                "PROC LOESS: MODEL statement must name exactly one predictor "
                "(multivariate local regression is not supported); got "
                f"{len(xs)} ({' '.join(xs) if xs else '<none>'})"
            )
        smooth_raw = proc.options.get("smooth")
        if isinstance(smooth_raw, str):
            smooth = float(smooth_raw)
            if not 0.0 < smooth <= 1.0:
                raise CodegenError(
                    f"PROC LOESS: SMOOTH={smooth!r} must be strictly between 0 and 1"
                )
        else:
            smooth = None
        output_clause = self._clause(proc, "output")
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        out_stats_lit = "None"
        out = None
        if output_clause and output_clause.get("out"):
            out = output_clause["out"]
            out_stats_lit = repr(self._output_stat_dict(output_clause))
        self.w(
            f"_scored = _r.proc_loess_fit(_df, {y!r}, {xs[0]!r}, smooth={smooth!r}, "
            f"out_stats={out_stats_lit})"
        )
        if out:
            self._store_out(output_clause.get("out_raw"), out, "_scored")

    def _gen_proc_pls(self, proc: A.ProcStep):
        """PROC PLS (partial least squares regression via scikit-learn's
        PLSRegression). Structurally a regression method -- like PROC REG,
        MODEL y = x1 x2 ...; is required and parsed via _parse_model_stmt --
        but its report/OUT= shape mirrors PROC PRINCOMP (a standardized-data
        sklearn fit, a loadings table, score columns).

        NFAC= (PROC statement option, number of PLS components to extract)
        is resolved here at codegen time to an explicit int when given;
        when omitted, an explicit None is passed through and
        runtime.proc_pls_fit resolves the default itself (min(2, len(xs)),
        clamped to at least 1) -- real SAS PLS instead defaults to a
        cross-validation-selected number of factors, which is out of scope
        here.

        OUT= (PROC option or OUTPUT OUT=, same dual-form handling as PROC
        PRINCOMP -- copied exactly) gets the fit-subset rows (missing y/x
        values dropped) augmented with a `Predicted` column (the fitted response)
        and Factor1..FactorN score columns -- a documented naming choice of
        ours, not an attempt to replicate SAS PLS's own OUTPUT statement
        column names."""
        dsname = self._resolve_ds(proc)
        model_raw = self._clause(proc, "model")
        if not model_raw:
            raise CodegenError("PROC PLS requires a MODEL statement")
        y, xs = self._parse_model_stmt(model_raw)
        nfac_raw = proc.options.get("nfac")
        nfac = int(nfac_raw) if isinstance(nfac_raw, str) else None
        output_clause = self._clause(proc, "output")
        out = None
        out_raw = None
        if output_clause and output_clause.get("out"):
            out = output_clause["out"]
            out_raw = output_clause.get("out_raw")
        elif isinstance(proc.options.get("out"), str):
            out = normalize_dsname(proc.options["out"])
            out_raw = proc.options["out"]
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(f"_scored = _r.proc_pls_fit(_df, {y!r}, {xs!r}, nfac={nfac!r})")
        if out:
            self._store_out(out_raw, out, "_scored")

    def _gen_proc_genmod(self, proc: A.ProcStep):
        """Generalized linear models (Poisson/Gamma/Binomial/Gaussian) via
        statsmodels GLM -- generalizes PROC REG (Gaussian/identity) and
        PROC LOGISTIC (Binomial/logit) to other exponential-family
        distributions with a configurable link. DIST=/LINK= are detected
        from the MODEL clause's raw `/`-suffix text independently of
        _parse_model_stmt (which only ever returns the clean (y, xs)
        predictor list from before the `/`), mirroring exactly how PROC
        REG's VIF/SELECTION= options are detected.

        Scope cuts (see runtime.proc_genmod_fit's docstring for the
        runtime-side detail): no CLASS variable support, no LINK=POWER(...)
        (no clean way to parse its exponent without guessing), no
        OUTPUT OUT= (GENMOD's OUTPUT statement has many DIST-specific
        statistic keywords that are out of scope here). Print-only."""
        dsname = self._resolve_ds(proc)
        model_raw = self._clause(proc, "model")
        if not model_raw:
            raise CodegenError("PROC GENMOD requires a MODEL statement")
        # Handle events/trials syntax: "y/n = ..." before the "=" sign
        # Normalize it to "y = ..." for _parse_model_stmt and extract trials
        trials_var = None
        _lhs_match = re.match(r"(?i)\s*([A-Za-z_]\w*)\s*/\s*([A-Za-z_]\w*)\s*=", model_raw)
        if _lhs_match:
            trials_var = _lhs_match.group(2).lower()
            model_raw = re.sub(
                r"(?i)([A-Za-z_]\w*)\s*/\s*([A-Za-z_]\w*)\s*=",
                lambda m: m.group(1) + " =",
                model_raw, count=1,
            )
        y, xs = self._parse_model_stmt(model_raw)
        model_opts = model_raw.split("/", 1)[1] if "/" in model_raw else ""

        dist_m = re.search(r"(?i)\bdist\s*=\s*(\w+)", model_opts)
        dist = dist_m.group(1).lower() if dist_m else "normal"
        if dist not in _rt.GENMOD_DIST_NAMES:
            raise CodegenError(
                f"PROC GENMOD: unsupported DIST={dist.upper()!r}; supported "
                "distributions are NORMAL/GAUSSIAN, POISSON, GAMMA, BINOMIAL/BIN"
            )

        link_m = re.search(r"(?i)\blink\s*=\s*(\w+)", model_opts)
        link = link_m.group(1).lower() if link_m else None
        if link == "power":
            raise CodegenError(
                "PROC GENMOD: LINK=POWER(...) is not supported (no exponent "
                "parsing); use LINK=IDENTITY, LOG, or LOGIT"
            )
        if link is not None and link not in _rt.GENMOD_LINK_NAMES:
            raise CodegenError(
                f"PROC GENMOD: unsupported LINK={link.upper()!r}; supported "
                "links are IDENTITY, LOG, LOGIT"
            )

        class_clause = self._clause(proc, "class")
        class_vars = [n for n, _ in class_clause] if class_clause else []

        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(
            f"_r.proc_genmod_fit(_df, {y!r}, {xs!r}, dist={dist!r}, link={link!r}, "
            f"trials={trials_var!r}, class_vars={class_vars!r})"
        )

    def _gen_proc_gee(self, proc: A.ProcStep):
        """Generate the focused repeated-measures PROC GEE subset.

        The supported SAS-facing shape is deliberately narrow::

            PROC GEE DATA=work.long;
                CLASS subject;
                MODEL response = x1 x2 / DIST=NORMAL LINK=IDENTITY;
                REPEATED SUBJECT=subject / TYPE=EXCH;
                OUTPUT OUT=work.scored P=pred RESIDUAL=resid;
            RUN;

        Numeric predictors and an explicitly declared single subject identity
        are handled by ``statsmodels.GEE``.  Distribution/link/correlation
        compatibility and every unsupported statement or option are checked
        here so they cannot be silently accepted by the compiler's generic PROC
        parser.
        """
        allowed_proc_options = {
            "data", "obs", "firstobs", "_data_where", "_data_options",
        }
        unknown_proc = sorted(set(proc.options) - allowed_proc_options)
        if unknown_proc:
            raise CodegenError(
                "PROC GEE: unsupported PROC option(s): "
                + ", ".join(name.upper() for name in unknown_proc)
            )
        if proc.options.get("_data_options"):
            raise CodegenError(
                "PROC GEE: DATA= options support only WHERE=, OBS=, and "
                "FIRSTOBS=; other dataset options are not supported"
            )

        allowed_clauses = {"class", "model", "repeated", "output", "where"}
        for key, _value in proc.clauses:
            if key not in allowed_clauses:
                raise CodegenError(
                    f"PROC GEE: {key.upper()} statement is not supported; "
                    "the focused subset supports CLASS (subject only), MODEL, "
                    "REPEATED SUBJECT=, OUTPUT, and WHERE"
                )
        for statement in ("class", "model", "repeated", "output", "where"):
            if sum(kind == statement for kind, _payload in proc.clauses) > 1:
                raise CodegenError(
                    f"PROC GEE: specify at most one {statement.upper()} statement"
                )

        model_raw = self._clause(proc, "model")
        if not isinstance(model_raw, str) or not model_raw.strip():
            raise CodegenError("PROC GEE requires a MODEL statement")
        y, xs, dist, link = self._parse_gee_model(model_raw)

        repeated_raw = self._clause(proc, "repeated")
        if not isinstance(repeated_raw, str) or not repeated_raw.strip():
            raise CodegenError(
                "PROC GEE requires REPEATED SUBJECT=<variable> / TYPE=...;"
                " an explicit repeated/subject identity is required"
            )
        subject_var, corr = self._parse_gee_repeated(repeated_raw)

        class_clause = self._clause(proc, "class")
        class_vars = [name for name, _descending in (class_clause or [])]
        if not class_vars:
            raise CodegenError(
                "PROC GEE requires CLASS <subject>; listing the SUBJECT= "
                "variable in CLASS is required"
            )
        if class_vars != [subject_var]:
            raise CodegenError(
                "PROC GEE's focused subset supports only "
                f"CLASS {subject_var}; categorical model effects and other "
                "CLASS variables are not supported"
            )
        if subject_var == y or subject_var in xs:
            raise CodegenError(
                "PROC GEE: the REPEATED SUBJECT= variable must be distinct "
                "from the response and model predictors"
            )

        output_clause = self._clause(proc, "output")
        out = None
        out_raw = None
        out_stats_lit = "None"
        if output_clause is not None:
            if output_clause.get("unsupported_tokens"):
                raise CodegenError(
                    "PROC GEE: unsupported OUTPUT statistic(s): "
                    + ", ".join(output_clause["unsupported_tokens"])
                )
            if any(var is not None for _stat, var, _names in output_clause.get("stats", [])):
                raise CodegenError(
                    "PROC GEE OUTPUT uses the single-response form "
                    "P=name / PREDICTED=name / RESIDUAL=name / R=name"
                )
            if not output_clause.get("out"):
                raise CodegenError("PROC GEE OUTPUT requires OUT=<dataset>")
            supported_output_stats = {"p", "pred", "predicted", "residual", "r"}
            bad_stats = sorted({
                stat for stat, _var, _names in output_clause.get("stats", [])
                if stat not in supported_output_stats
            })
            if bad_stats:
                raise CodegenError(
                    "PROC GEE: unsupported OUTPUT statistic(s): "
                    + ", ".join(bad_stats)
                )
            out_stats = self._output_stat_dict(output_clause)
            empty_names = [
                stat for stat, names in out_stats.items() if not names
            ]
            if empty_names:
                raise CodegenError(
                    "PROC GEE: OUTPUT statistic(s) require at least one output "
                    "variable name: " + ", ".join(sorted(empty_names))
                )
            if not out_stats:
                raise CodegenError(
                    "PROC GEE OUTPUT requires at least one of P=, PREDICTED=, "
                    "RESIDUAL=, or R="
                )
            out = output_clause["out"]
            out_raw = output_clause.get("out_raw")
            out_stats_lit = repr(out_stats)

        # Resolve DATA= only after all syntax validation, ensuring a malformed
        # GEE program reports its own diagnostic rather than a secondary
        # "no prior dataset" error.
        dsname = self._resolve_ds(proc)
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        data_where = proc.options.get("_data_where")
        if data_where is not None:
            self.w(
                "_df = _r.apply_ds_opts(_df, where=(lambda row: "
                f"_r.truthy({self.gen_expr(data_where, varmap='row')})))"
            )
        self._gen_proc_filters(proc)
        self.w(
            f"_scored = _r.proc_gee_fit(_df, {y!r}, {xs!r}, "
            f"subject_var={subject_var!r}, dist={dist!r}, link={link!r}, "
            f"corr={corr!r}, out_stats={out_stats_lit})"
        )
        if out:
            self._store_out(out_raw, out, "_scored")

    @staticmethod
    def _glimmix_output_stats(output_clause):
        """Validate the deliberately tiny GLIMMIX OUTPUT surface."""
        if output_clause.get("unsupported_tokens"):
            tokens = ", ".join(
                str(token).upper()
                for token in output_clause.get("unsupported_tokens", [])
            )
            raise CodegenError(
                f"PROC GLIMMIX: unsupported OUTPUT statistic(s): {tokens}; "
                "the focused subset supports P= / PREDICTED="
            )
        aliases = {"p": "p", "pred": "p", "predicted": "p", "prediction": "p"}
        result: dict[str, list[str]] = {}
        used_names: set[str] = set()
        for statkw, var, names in output_clause.get("stats", []):
            key = str(statkw).lower()
            canonical = aliases.get(key)
            if canonical is None:
                raise CodegenError(
                    f"PROC GLIMMIX: unsupported OUTPUT statistic {str(statkw).upper()!r}; "
                    "the focused subset supports P= / PREDICTED="
                )
            if var is not None:
                raise CodegenError(
                    f"PROC GLIMMIX: OUTPUT {str(statkw).upper()}(...) form is "
                    "not supported; use P=column-name"
                )
            if isinstance(names, str):
                names = [names]
            names = list(names or [])
            if not names:
                raise CodegenError(
                    f"PROC GLIMMIX: OUTPUT {str(statkw).upper()}= requires an "
                    "output variable name"
                )
            for raw_name in names:
                name = str(raw_name).lower()
                if not re.fullmatch(r"[a-z_]\w*", name):
                    raise CodegenError(
                        f"PROC GLIMMIX: invalid OUTPUT column name {raw_name!r}"
                    )
                if name in used_names:
                    raise CodegenError(
                        f"PROC GLIMMIX: OUTPUT column {name.upper()!r} is specified "
                        "more than once"
                    )
                used_names.add(name)
                result.setdefault(canonical, []).append(name)
        if not result:
            raise CodegenError(
                "PROC GLIMMIX OUTPUT requires at least one of P= or PREDICTED="
            )
        return result

    @staticmethod
    def _panel_output_stats(output_clause, label="PANEL"):
        """Validate the fitted-value-only PANEL/TSCSREG OUTPUT surface."""
        if output_clause.get("unsupported_tokens"):
            tokens = ", ".join(
                str(token).upper()
                for token in output_clause.get("unsupported_tokens", [])
            )
            raise CodegenError(
                f"PROC PANEL: unsupported OUTPUT statistic(s): {tokens}; "
                "the focused subset supports P= / PREDICTED="
            )
        aliases = {"p": "p", "pred": "p", "predicted": "p", "prediction": "p"}
        result: dict[str, list[str]] = {}
        used_names: set[str] = set()
        for statkw, var, names in output_clause.get("stats", []):
            key = str(statkw).lower()
            canonical = aliases.get(key)
            if canonical is None:
                raise CodegenError(
                    f"PROC PANEL: unsupported OUTPUT statistic {str(statkw).upper()!r}; "
                    "the focused subset supports P= / PREDICTED="
                )
            if var is not None:
                raise CodegenError(
                    f"PROC PANEL: OUTPUT {str(statkw).upper()}(...) form is "
                    "not supported; use P=column-name"
                )
            if isinstance(names, str):
                names = [names]
            names = list(names or [])
            if not names:
                raise CodegenError(
                    f"PROC PANEL: OUTPUT {str(statkw).upper()}= requires an "
                    "output variable name"
                )
            for raw_name in names:
                name = str(raw_name).lower()
                if not re.fullmatch(r"[a-z_]\w*", name):
                    raise CodegenError(
                        f"PROC PANEL: invalid OUTPUT column name {raw_name!r}"
                    )
                if name in used_names:
                    raise CodegenError(
                        f"PROC PANEL: OUTPUT column {name.upper()!r} is specified "
                        "more than once"
                    )
                used_names.add(name)
                result.setdefault(canonical, []).append(name)
        if not result:
            raise CodegenError(
                "PROC PANEL OUTPUT requires at least one of P= or PREDICTED="
            )
        return result

    @classmethod
    def _parse_glimmix_model(cls, raw: str):
        """Parse ``MODEL y = x... / DIST=... LINK=...`` for GLIMMIX."""
        if not isinstance(raw, str) or not raw.strip():
            raise CodegenError("PROC GLIMMIX requires a MODEL statement")
        text = re.sub(r"/\*.*?\*/", " ", raw, flags=re.S).strip().rstrip(";").strip()
        if "=" not in text:
            raise CodegenError(
                "PROC GLIMMIX MODEL must have the form 'response = predictors'"
            )
        lhs, rhs_and_options = text.split("=", 1)
        if "/" in rhs_and_options:
            rhs, option_text = rhs_and_options.split("/", 1)
        else:
            rhs, option_text = rhs_and_options, ""
        lhs = lhs.strip()
        if not re.fullmatch(r"[A-Za-z_]\w*", lhs):
            raise CodegenError(
                "PROC GLIMMIX MODEL requires one plain numeric response variable; "
                f"got {lhs!r}"
            )
        y = lhs.lower()
        rhs = rhs.strip()
        if rhs:
            predictors = [
                token.lower()
                for token in re.split(r"[\s,+]+", rhs)
                if token and token != "+"
            ]
            if not all(re.fullmatch(r"[a-z_]\w*", token) for token in predictors):
                raise CodegenError(
                    "PROC GLIMMIX MODEL predictors must be plain numeric variable "
                    f"names; got {rhs!r}"
                )
        else:
            predictors = []
        if len(predictors) != len(set(predictors)):
            raise CodegenError("PROC GLIMMIX MODEL predictor names must be unique")
        if y in predictors:
            raise CodegenError(
                "PROC GLIMMIX MODEL response cannot also be a predictor"
            )

        # Keep this option parser local rather than reusing GEE's diagnostics:
        # GLIMMIX has a different distribution vocabulary and explicitly
        # rejects the NORMAL family (which belongs to PROC MIXED here).
        option_text = re.sub(r"\s+", " ", option_text.strip())
        options: dict[str, str] = {}
        if option_text:
            option_pattern = re.compile(
                r"([A-Za-z_]\w*)\s*=\s*([A-Za-z_]\w*)", re.I
            )
            matches = list(option_pattern.finditer(option_text))
            residue = option_pattern.sub("", option_text).strip(" ,")
            if not matches or residue:
                raise CodegenError(
                    f"PROC GLIMMIX: unsupported MODEL option syntax {option_text!r}; "
                    "use DIST=BINARY|POISSON and LINK=LOGIT|LOG"
                )
            for match in matches:
                key, value = match.group(1).lower(), match.group(2).lower()
                if key in options:
                    raise CodegenError(
                        f"PROC GLIMMIX: MODEL option {key.upper()}= was specified "
                        "more than once"
                    )
                options[key] = value
        unknown = sorted(set(options) - {"dist", "d", "link"})
        if unknown:
            raise CodegenError(
                "PROC GLIMMIX: unsupported MODEL option(s): "
                + ", ".join(name.upper() for name in unknown)
            )
        dist_entries = [options[key] for key in ("dist", "d") if key in options]
        dist_raw = dist_entries[0] if dist_entries else "binary"
        dist_aliases = {
            "binary": "binary", "binomial": "binary", "bin": "binary", "b": "binary",
            "poisson": "poisson", "pois": "poisson", "p": "poisson",
        }
        if dist_raw in {"normal", "gaussian", "nor", "n"}:
            raise CodegenError(
                "PROC GLIMMIX: DIST=NORMAL is not supported; use DIST=BINARY "
                "or DIST=POISSON (the Normal linear mixed model is PROC MIXED)"
            )
        if dist_raw not in dist_aliases:
            raise CodegenError(
                f"PROC GLIMMIX: unsupported DIST={dist_raw.upper()!r}; supported "
                "distributions are BINARY and POISSON"
            )
        dist = dist_aliases[dist_raw]
        link_raw = options.get("link")
        if link_raw is None:
            link = "logit" if dist == "binary" else "log"
        else:
            link_aliases = {
                "logit": "logit", "log": "log", "identity": "identity",
                "id": "identity", "cloglog": "cloglog",
            }
            if link_raw not in link_aliases:
                raise CodegenError(
                    f"PROC GLIMMIX: unsupported LINK={link_raw.upper()!r}; "
                    "BINARY supports LOGIT and POISSON supports LOG"
                )
            link = link_aliases[link_raw]
        if dist == "binary" and link != "logit":
            raise CodegenError(
                "PROC GLIMMIX: the BINARY distribution supports only LINK=LOGIT"
            )
        if dist == "poisson" and link != "log":
            raise CodegenError(
                "PROC GLIMMIX: the POISSON distribution supports only LINK=LOG"
            )
        return y, predictors, dist, link

    @staticmethod
    def _parse_glimmix_class(raw):
        if isinstance(raw, list):
            names = [str(item[0] if isinstance(item, (tuple, list)) else item).lower()
                     for item in raw]
        else:
            names = [str(raw).strip().lower()]
        if len(names) != 1 or not re.fullmatch(r"[a-z_]\w*", names[0]):
            raise CodegenError(
                "PROC GLIMMIX CLASS must contain exactly one bare subject variable"
            )
        return names[0]

    @staticmethod
    def _parse_glimmix_random(raw):
        if not isinstance(raw, str) or not raw.strip():
            raise CodegenError(
                "PROC GLIMMIX requires exactly one RANDOM INTERCEPT / "
                "SUBJECT= statement"
            )
        text = re.sub(r"/\*.*?\*/", " ", raw, flags=re.S).strip().rstrip(";").strip()
        text = re.sub(r"^random\b", "", text, count=1, flags=re.I).strip()
        if re.search(r"(?i)\b(?:cov|vcov|type|diag|un|rside|r-side|interaction)\b", text):
            raise CodegenError(
                "PROC GLIMMIX: R-side covariance structures are not supported; "
                "use one RANDOM INTERCEPT / SUBJECT=statement"
            )
        match = re.fullmatch(
            r"intercept\s*/\s*subject\s*=\s*([A-Za-z_]\w*)", text, flags=re.I
        )
        if match:
            return match.group(1).lower()
        raise CodegenError(
            "PROC GLIMMIX: RANDOM must be exactly "
            "'INTERCEPT / SUBJECT=subjectvar'; random slopes and R-side "
            "covariance structures are not supported"
        )

    def _gen_proc_glimmix(self, proc: A.ProcStep):
        """Generate the focused binary/Poisson GLIMMIX subset."""
        allowed_options = {
            "data", "obs", "firstobs", "_data_where", "_data_options",
            "_extra", "_duplicate_options",
        }
        for key in proc.options:
            if key not in allowed_options:
                raise CodegenError(
                    f"PROC GLIMMIX: unsupported PROC option {key.upper()}"
                )
        if proc.options.get("_extra"):
            raise CodegenError(
                "PROC GLIMMIX: unsupported or malformed PROC option token(s): "
                f"{proc.options['_extra']!r}"
            )
        if proc.options.get("_duplicate_options"):
            duplicates = ", ".join(
                sorted({str(key).upper() for key in proc.options["_duplicate_options"]})
            )
            raise CodegenError(
                f"PROC GLIMMIX: option(s) may be specified only once: {duplicates}"
            )
        if proc.options.get("_data_options"):
            names = ", ".join(
                sorted(str(key).upper() for key in proc.options["_data_options"])
            )
            raise CodegenError(
                "PROC GLIMMIX: DATA= options support only WHERE=, OBS=, and "
                f"FIRSTOBS=; unsupported option(s): {names}"
            )
        if "data" not in proc.options:
            raise CodegenError("PROC GLIMMIX requires DATA=<dataset>")
        data_value = proc.options.get("data")
        if data_value is not None and (
            not isinstance(data_value, str) or not data_value.strip()
        ):
            raise CodegenError("PROC GLIMMIX DATA= requires a dataset name")

        allowed_clauses = {"class", "model", "random", "output", "where"}
        for kind, _payload in proc.clauses:
            if kind not in allowed_clauses:
                raise CodegenError(
                    f"PROC GLIMMIX: {str(kind).upper()} statement is not supported; "
                    "supported statements are CLASS, MODEL, RANDOM, OUTPUT, and WHERE"
                )
        for statement in allowed_clauses:
            if sum(kind == statement for kind, _payload in proc.clauses) > 1:
                raise CodegenError(
                    f"PROC GLIMMIX: specify at most one {statement.upper()} statement"
                )
        model_raw = self._clause(proc, "model")
        if model_raw is None:
            raise CodegenError("PROC GLIMMIX requires a MODEL statement")
        class_raw = self._clause(proc, "class")
        if class_raw is None:
            raise CodegenError("PROC GLIMMIX requires one CLASS subject variable")
        random_raw = self._clause(proc, "random")
        if random_raw is None:
            raise CodegenError(
                "PROC GLIMMIX requires exactly one RANDOM INTERCEPT / SUBJECT= statement"
            )
        y, xs, dist, link = self._parse_glimmix_model(model_raw)
        subject_var = self._parse_glimmix_random(random_raw)
        class_var = self._parse_glimmix_class(class_raw)
        if class_var != subject_var:
            raise CodegenError(
                "PROC GLIMMIX: the CLASS subject variable and RANDOM SUBJECT= "
                f"variable must match (CLASS={class_var!r}, SUBJECT={subject_var!r})"
            )
        if subject_var == y or subject_var in xs:
            raise CodegenError(
                "PROC GLIMMIX: CLASS effect beyond the random-intercept subject "
                "is not supported; the SUBJECT= variable cannot be the response "
                "or a fixed-effect predictor"
            )

        output_clause = self._clause(proc, "output")
        out = None
        out_raw = None
        out_stats_lit = "None"
        if output_clause is not None:
            if not output_clause.get("out"):
                raise CodegenError("PROC GLIMMIX OUTPUT requires OUT=<dataset>")
            out = output_clause["out"]
            out_raw = output_clause.get("out_raw")
            if not isinstance(out_raw, str) or not re.fullmatch(
                r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)?", out_raw
            ):
                raise CodegenError("PROC GLIMMIX OUTPUT requires OUT=<dataset>")
            out_stats_lit = repr(self._glimmix_output_stats(output_clause))

        for option_name in ("obs", "firstobs"):
            if option_name not in proc.options:
                continue
            raw = proc.options[option_name]
            try:
                numeric = float(raw)
            except (TypeError, ValueError, OverflowError):
                raise CodegenError(
                    f"PROC GLIMMIX: {option_name.upper()}= must be a positive integer"
                ) from None
            if not math.isfinite(numeric) or numeric < 1 or numeric != int(numeric):
                raise CodegenError(
                    f"PROC GLIMMIX: {option_name.upper()}= must be a positive integer"
                )
            proc.options[option_name] = int(numeric)
        if proc.options.get("_data_where") is True:
            raise CodegenError("PROC GLIMMIX: DATA= WHERE= requires an expression")

        dsname = self._resolve_ds(proc)
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        data_where = proc.options.get("_data_where")
        if data_where is not None:
            self.w(
                "_df = _r.apply_ds_opts(_df, where=(lambda row: "
                f"_r.truthy({self.gen_expr(data_where, varmap='row')})))"
            )
        self._gen_proc_filters(proc)
        self.w(
            f"_scored = _r.proc_glimmix_fit(_df, {y!r}, {xs!r}, {subject_var!r}, "
            f"dist={dist!r}, link={link!r}, out_stats={out_stats_lit})"
        )
        if out is not None:
            self._store_out(out_raw, out, "_scored")

    @staticmethod
    def _parse_panel_id(raw):
        if isinstance(raw, list):
            names = [str(item[0] if isinstance(item, (tuple, list)) else item).lower()
                     for item in raw]
        else:
            text = re.sub(r"/\*.*?\*/", " ", str(raw or ""), flags=re.S)
            text = text.strip().rstrip(";").strip()
            if not re.fullmatch(
                r"[A-Za-z_]\w*(?:[\s,]+[A-Za-z_]\w*){1}", text
            ):
                raise CodegenError(
                    "PROC PANEL ID must name exactly one entity ID and one time ID"
                )
            names = [token.lower() for token in re.split(r"[\s,]+", text) if token]
        if len(names) != 2 or len(set(names)) != 2:
            raise CodegenError(
                "PROC PANEL ID must contain exactly two distinct variables: "
                "the entity ID followed by the time ID"
            )
        return names

    @classmethod
    def _parse_panel_model(cls, raw: str):
        if not isinstance(raw, str) or not raw.strip():
            raise CodegenError("PROC PANEL requires a MODEL statement")
        text = re.sub(r"/\*.*?\*/", " ", raw, flags=re.S).strip().rstrip(";").strip()
        if "=" not in text:
            raise CodegenError(
                "PROC PANEL MODEL must have the form 'response = predictors'"
            )
        lhs, rhs_and_options = text.split("=", 1)
        if "/" in rhs_and_options:
            rhs, option_text = rhs_and_options.split("/", 1)
        else:
            rhs, option_text = rhs_and_options, ""
        lhs = lhs.strip()
        if not re.fullmatch(r"[A-Za-z_]\w*", lhs):
            raise CodegenError(
                "PROC PANEL MODEL requires one plain numeric response variable"
            )
        y = lhs.lower()
        rhs = rhs.strip()
        predictors = [
            token.lower() for token in re.split(r"[\s,+]+", rhs) if token and token != "+"
        ]
        if not all(re.fullmatch(r"[a-z_]\w*", token) for token in predictors):
            raise CodegenError(
                "PROC PANEL MODEL predictors must be plain numeric main effects; "
                f"got {rhs!r}"
            )
        if len(predictors) != len(set(predictors)):
            raise CodegenError("PROC PANEL MODEL predictor names must be unique")
        if y in predictors:
            raise CodegenError("PROC PANEL MODEL response cannot also be a predictor")

        option_text = re.sub(r"\s+", " ", option_text.strip())
        pieces = [piece.lower() for piece in re.split(r"[\s,]+", option_text) if piece]
        methods: set[str] = set()
        for piece in pieces:
            if piece in {"fixonetime", "fixtwo", "fixdonetime", "fixdotwo",
                         "rantwo", "fdone", "fdonetime", "fdtwo", "btwng", "btwnt"}:
                raise CodegenError(
                    f"PROC PANEL: time-effect option {piece.upper()} is not supported; "
                    "only entity FIXONE and RANONE are available"
                )
            if piece in {"parks", "dasilva", "rho", "gmm1", "gmm2", "itgmm",
                         "dynamic", "lag", "lead", "instruments"}:
                raise CodegenError(
                    f"PROC PANEL: {piece.upper()} / dynamic-panel and Parks/GMM "
                    "options are not supported"
                )
            if piece == "fixone":
                methods.add("fixone")
            elif piece == "ranone":
                methods.add("ranone")
            elif piece == "pooled":
                methods.add("pooled")
            elif piece in {"hausman", "hausman.test"}:
                methods.update({"fixone", "ranone"})
            elif piece == "noint":
                raise CodegenError(
                    "PROC PANEL: NOINT is not supported by the focused pooled/"
                    "FIXONE/RANONE subset"
                )
            else:
                raise CodegenError(
                    f"PROC PANEL: unsupported MODEL option {piece.upper()!r}; "
                    "supported options are POOLED, FIXONE, RANONE, and HAUSMAN"
                )
        if not methods:
            methods = {"pooled"}
        if "pooled" in methods and len(methods) > 1:
            raise CodegenError(
                "PROC PANEL: POOLED cannot be combined with FIXONE or RANONE"
            )
        if len(methods) == 1:
            method = next(iter(methods))
        else:
            method = "both"
        return y, predictors, method

    def _gen_proc_panel(self, proc: A.ProcStep):
        """Generate PANEL and the TSCSREG alias using one focused path."""
        label = "PANEL" if proc.name.lower() == "panel" else "TSCSREG"
        allowed_options = {
            "data", "obs", "firstobs", "_data_where", "_data_options",
            "_extra", "_duplicate_options",
        }
        for key in proc.options:
            if key not in allowed_options:
                raise CodegenError(
                    f"PROC {label}: unsupported PROC option {key.upper()}"
                )
        if proc.options.get("_extra"):
            raise CodegenError(
                f"PROC {label}: unsupported or malformed PROC option token(s): "
                f"{proc.options['_extra']!r}"
            )
        if proc.options.get("_duplicate_options"):
            duplicates = ", ".join(
                sorted({str(key).upper() for key in proc.options["_duplicate_options"]})
            )
            raise CodegenError(
                f"PROC {label}: option(s) may be specified only once: {duplicates}"
            )
        if proc.options.get("_data_options"):
            names = ", ".join(
                sorted(str(key).upper() for key in proc.options["_data_options"])
            )
            raise CodegenError(
                f"PROC {label}: DATA= options support only WHERE=, OBS=, and "
                f"FIRSTOBS=; unsupported option(s): {names}"
            )
        if "data" not in proc.options:
            raise CodegenError(f"PROC {label} requires DATA=<dataset>")
        data_value = proc.options.get("data")
        if data_value is not None and (
            not isinstance(data_value, str) or not data_value.strip()
        ):
            raise CodegenError(f"PROC {label} DATA= requires a dataset name")

        allowed_clauses = {"id", "model", "output", "where", "hausman"}
        for kind, _payload in proc.clauses:
            if kind not in allowed_clauses:
                raise CodegenError(
                    f"PROC {label}: {str(kind).upper()} statement is not supported; "
                    "supported statements are ID, MODEL, OUTPUT, and WHERE"
                )
        for statement in allowed_clauses:
            if sum(kind == statement for kind, _payload in proc.clauses) > 1:
                raise CodegenError(
                    f"PROC {label}: specify at most one {statement.upper()} statement"
                )
        id_raw = self._clause(proc, "id")
        model_raw = self._clause(proc, "model")
        if id_raw is None:
            raise CodegenError(f"PROC {label} requires an ID entity time statement")
        if model_raw is None:
            raise CodegenError(f"PROC {label} requires a MODEL statement")
        entity_var, time_var = self._parse_panel_id(id_raw)
        y, xs, method = self._parse_panel_model(model_raw)
        hausman_clause = self._clause(proc, "hausman")
        if hausman_clause is not None:
            if isinstance(hausman_clause, str):
                hausman_text = hausman_clause.strip().rstrip(";").strip().lower()
            else:
                hausman_text = str(hausman_clause).strip().rstrip(";").strip().lower()
            if hausman_text not in {"", "hausman"}:
                raise CodegenError(
                    f"PROC {label}: HAUSMAN does not take options or arguments"
                )
            method = "both"
        if entity_var == y or entity_var in xs:
            raise CodegenError(
                f"PROC {label}: the entity ID cannot be the response or a predictor"
            )
        if time_var == y or time_var in xs:
            raise CodegenError(
                f"PROC {label}: time effects/dynamic regressors are not supported; "
                f"time ID {time_var!r} may not be used as a MODEL effect"
            )

        output_clause = self._clause(proc, "output")
        out = None
        out_raw = None
        out_stats_lit = "None"
        if output_clause is not None:
            if not output_clause.get("out"):
                raise CodegenError(f"PROC {label} OUTPUT requires OUT=<dataset>")
            out = output_clause["out"]
            out_raw = output_clause.get("out_raw")
            if not isinstance(out_raw, str) or not re.fullmatch(
                r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)?", out_raw
            ):
                raise CodegenError(f"PROC {label} OUTPUT requires OUT=<dataset>")
            out_stats_lit = repr(self._panel_output_stats(output_clause, label))

        for option_name in ("obs", "firstobs"):
            if option_name not in proc.options:
                continue
            raw = proc.options[option_name]
            try:
                numeric = float(raw)
            except (TypeError, ValueError, OverflowError):
                raise CodegenError(
                    f"PROC {label}: {option_name.upper()}= must be a positive integer"
                ) from None
            if not math.isfinite(numeric) or numeric < 1 or numeric != int(numeric):
                raise CodegenError(
                    f"PROC {label}: {option_name.upper()}= must be a positive integer"
                )
            proc.options[option_name] = int(numeric)
        if proc.options.get("_data_where") is True:
            raise CodegenError(f"PROC {label}: DATA= WHERE= requires an expression")

        dsname = self._resolve_ds(proc)
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        data_where = proc.options.get("_data_where")
        if data_where is not None:
            self.w(
                "_df = _r.apply_ds_opts(_df, where=(lambda row: "
                f"_r.truthy({self.gen_expr(data_where, varmap='row')})))"
            )
        self._gen_proc_filters(proc)
        self.w(
            f"_scored = _r.proc_panel_fit(_df, {y!r}, {xs!r}, "
            f"[{entity_var!r}, {time_var!r}], method={method!r}, "
            f"out_stats={out_stats_lit}, procedure={label!r})"
        )
        if out is not None:
            self._store_out(out_raw, out, "_scored")

    @staticmethod
    def _parse_gee_keyword_options(text: str, context: str) -> dict:
        """Parse the simple KEY=VALUE options in MODEL/REPEATED text.

        Supported values are identifiers, with the additional ``AR(1)``
        spelling accepted in a REPEATED statement.  Any unmatched text is an
        error instead of being silently discarded.
        """
        source = str(text or "").strip()
        if not source:
            return {}
        pattern = re.compile(
            r"\b([A-Za-z_]\w*)\s*=\s*([A-Za-z_]\w*(?:\s*\(\s*1\s*\))?)",
            re.I,
        )
        options: dict = {}
        for match in pattern.finditer(source):
            key = match.group(1).lower()
            value = re.sub(r"\s+", "", match.group(2)).lower()
            if key in options:
                raise CodegenError(
                    f"PROC GEE: {context} option {key.upper()}= was "
                    "specified more than once"
                )
            options[key] = value
        residue = pattern.sub("", source).strip()
        if residue:
            raise CodegenError(
                f"PROC GEE: unsupported {context} option syntax {residue!r}"
            )
        return options

    @classmethod
    def _parse_gee_model(cls, raw: str):
        """Parse the plain numeric single-response GEE MODEL statement."""
        if "=" not in raw:
            raise CodegenError(f"PROC GEE: could not parse MODEL statement: {raw!r}")
        lhs, rhs_and_options = raw.split("=", 1)
        if "/" in rhs_and_options:
            rhs, option_text = rhs_and_options.split("/", 1)
        else:
            rhs, option_text = rhs_and_options, ""
        response_match = re.fullmatch(r"\s*([A-Za-z_]\w*)\s*", lhs)
        if not response_match:
            raise CodegenError(
                "PROC GEE MODEL requires one numeric response variable; "
                "event/trial and character-response forms are not supported"
            )
        y = response_match.group(1).lower()
        predictors = [
            token.lower()
            for token in re.split(r"[\s,+]+", rhs.strip())
            if token
        ]
        if predictors and not all(re.fullmatch(r"[A-Za-z_]\w*", p) for p in predictors):
            raise CodegenError(
                "PROC GEE MODEL predictors must be plain numeric variable "
                f"names; got {rhs.strip()!r}"
            )
        if len(predictors) != len(set(predictors)):
            raise CodegenError("PROC GEE: MODEL predictor names must be unique")

        options = cls._parse_gee_keyword_options(option_text, "MODEL")
        unknown = sorted(set(options) - {"dist", "d", "error", "err", "link"})
        if unknown:
            raise CodegenError(
                "PROC GEE: unsupported MODEL option(s): "
                + ", ".join(name.upper() for name in unknown)
            )
        dist_entries = [
            options[name] for name in ("dist", "d", "error", "err")
            if name in options
        ]
        if len(dist_entries) > 1:
            raise CodegenError(
                "PROC GEE: specify only one DIST= option (D=/ERROR=/ERR= are synonyms)"
            )
        dist_raw = dist_entries[0] if dist_entries else "normal"
        dist_aliases = {
            "normal": "normal", "nor": "normal", "n": "normal",
            "gaussian": "normal",
            "binomial": "binomial", "bin": "binomial", "b": "binomial",
        }
        if dist_raw not in dist_aliases:
            raise CodegenError(
                f"PROC GEE: unsupported DIST={dist_raw.upper()!r}; supported "
                "distributions are NORMAL and BINOMIAL"
            )
        dist = dist_aliases[dist_raw]

        link_raw = options.get("link")
        if link_raw is None:
            link = "identity" if dist == "normal" else "logit"
        else:
            link_aliases = {
                "identity": "identity", "id": "identity",
                "logit": "logit", "probit": "probit",
                "cloglog": "cloglog", "cll": "cloglog",
            }
            if link_raw not in link_aliases:
                raise CodegenError(
                    f"PROC GEE: unsupported LINK={link_raw.upper()!r}; supported "
                    "combinations are NORMAL/IDENTITY and "
                    "BINOMIAL/LOGIT, PROBIT, or CLOGLOG"
                )
            link = link_aliases[link_raw]
        if dist == "normal" and link != "identity":
            raise CodegenError(
                "PROC GEE: the NORMAL distribution supports only LINK=IDENTITY"
            )
        if dist == "binomial" and link == "identity":
            raise CodegenError(
                "PROC GEE: the BINOMIAL distribution supports LOGIT, PROBIT, "
                "or CLOGLOG links, not IDENTITY"
            )
        return y, predictors, dist, link

    @classmethod
    def _parse_gee_repeated(cls, raw: str):
        """Parse ``REPEATED SUBJECT=var / TYPE=...`` and return canonical keys."""
        # The generic PROC-clause parser retains the statement keyword and a
        # trailing semicolon in this raw payload.  Normalize those lexical
        # edges here; everything between them is still validated strictly.
        source = re.sub(r"^\s*repeated\b", "", str(raw), count=1, flags=re.I)
        source = source.strip().rstrip(";").strip()
        if "/" in source:
            subject_text, option_text = source.split("/", 1)
        else:
            subject_text, option_text = source, ""
        subject_match = re.fullmatch(
            r"\s*subject\s*=\s*([A-Za-z_]\w*)\s*", subject_text, re.I
        )
        if not subject_match:
            raise CodegenError(
                "PROC GEE REPEATED requires one simple "
                "SUBJECT=<variable> identity; compound effects and "
                "WITHIN= ordering are not supported"
            )
        subject_var = subject_match.group(1).lower()

        options = cls._parse_gee_keyword_options(option_text, "REPEATED")
        unknown = sorted(set(options) - {"type", "corr"})
        if unknown:
            raise CodegenError(
                "PROC GEE: unsupported REPEATED option(s): "
                + ", ".join(name.upper() for name in unknown)
            )
        corr_entries = [options[name] for name in ("type", "corr") if name in options]
        if len(corr_entries) > 1:
            raise CodegenError(
                "PROC GEE: specify only one TYPE= option (CORR= is a synonym)"
            )
        corr_raw = corr_entries[0] if corr_entries else "ind"
        corr_aliases = {
            "ind": "independent", "independent": "independent",
            "exch": "exchangeable", "exchangeable": "exchangeable", "cs": "exchangeable",
            "ar": "ar1", "ar1": "ar1", "ar(1)": "ar1",
        }
        if corr_raw not in corr_aliases:
            raise CodegenError(
                f"PROC GEE: unsupported working correlation {corr_raw.upper()!r}; "
                "supported TYPE=/CORR= values are IND, EXCH, and AR/AR(1)"
            )
        return subject_var, corr_aliases[corr_raw]

    @staticmethod
    def _parse_hpmixed_model(raw):
        """Parse HPMIXED's intentionally tiny MODEL grammar.

        HPMIXED accepts only a response, an optional list of plain numeric
        main-effect variable names, and no slash options.  Keeping this parser
        separate from the permissive generic regression parser is important:
        expressions such as ``x1*x2`` and options such as ``/DDFM=...`` must
        fail rather than being reduced to a different, apparently supported
        model.
        """
        if not isinstance(raw, str) or not raw.strip():
            raise CodegenError("PROC HPMIXED requires a MODEL statement")
        text = re.sub(r"/\*.*?\*/", " ", raw, flags=re.S).strip()
        if text.endswith(";"):
            text = text[:-1].rstrip()
        if "*" in text or "|" in text:
            raise CodegenError(
                "PROC HPMIXED: interactions are not supported; MODEL accepts "
                "plain numeric main effects only"
            )
        if "/" in text:
            _, option_text = text.split("/", 1)
            raise CodegenError(
                "PROC HPMIXED: MODEL option(s) "
                f"{option_text.strip()!r} are not supported; use plain numeric "
                "main effects"
            )
        equal_at = text.find("=")
        if equal_at < 0 or text.find("=", equal_at + 1) >= 0:
            raise CodegenError(
                "PROC HPMIXED: MODEL must have the form 'response = effect ...'"
            )
        lhs = text[:equal_at].strip()
        if not re.fullmatch(r"[A-Za-z_]\w*", lhs):
            raise CodegenError(
                "PROC HPMIXED: MODEL response must be a plain numeric variable "
                f"name; got {lhs!r}"
            )
        response = lhs.lower()
        rhs = text[equal_at + 1:].strip()
        if not rhs:
            return response, []
        # Permit whitespace, commas, and the harmless leading/trailing plus
        # notation, but reject every other effect expression explicitly.
        rhs = rhs.strip(" +, \t\r\n")
        if not rhs:
            return response, []
        if not re.fullmatch(
            r"[A-Za-z_]\w*(?:[\s,+]+[A-Za-z_]\w*)*", rhs
        ):
            if any(token in rhs for token in ("(", ")", "[", "]", ":", "^")):
                raise CodegenError(
                    "PROC HPMIXED: MODEL effects must be plain numeric variable "
                    "names; transformations and compound effects are not supported"
                )
            raise CodegenError(
                "PROC HPMIXED: MODEL effects must be plain numeric variable "
                f"names; got {rhs!r}"
            )
        predictors = [token.lower() for token in re.findall(r"[A-Za-z_]\w*", rhs)]
        if len(predictors) != len(set(predictors)):
            raise CodegenError("PROC HPMIXED: MODEL contains a duplicate predictor")
        if response in predictors:
            raise CodegenError(
                "PROC HPMIXED: the response variable cannot also be a MODEL "
                "predictor"
            )
        return response, predictors

    @staticmethod
    def _parse_hpmixed_class(raw):
        """Parse the one bare CLASS subject declaration used by HPMIXED."""
        if isinstance(raw, list):
            names = []
            for item in raw:
                if isinstance(item, (tuple, list)) and item:
                    names.append(str(item[0]).lower())
                else:
                    names.append(str(item).lower())
            if len(names) != 1:
                raise CodegenError(
                    "PROC HPMIXED: CLASS must contain exactly one subject variable"
                )
            return names[0]
        if not isinstance(raw, str) or not raw.strip():
            raise CodegenError(
                "PROC HPMIXED requires one CLASS subject variable"
            )
        text = re.sub(r"/\*.*?\*/", " ", raw, flags=re.S).strip().rstrip(";").strip()
        if "/" in text:
            raise CodegenError(
                "PROC HPMIXED: CLASS options and CLASS effects are not supported; "
                "use one bare subject variable"
            )
        if not re.fullmatch(r"[A-Za-z_]\w*", text):
            raise CodegenError(
                "PROC HPMIXED: CLASS must name exactly one plain subject variable; "
                f"got {text!r}"
            )
        return text.lower()

    @staticmethod
    def _parse_hpmixed_random(raw):
        """Parse exactly ``INTERCEPT / SUBJECT=variable``."""
        if not isinstance(raw, str) or not raw.strip():
            raise CodegenError(
                "PROC HPMIXED requires exactly one RANDOM INTERCEPT / "
                "SUBJECT= statement"
            )
        text = re.sub(r"/\*.*?\*/", " ", raw, flags=re.S).strip().rstrip(";").strip()
        match = re.fullmatch(
            r"intercept\s*/\s*subject\s*=\s*([A-Za-z_]\w*)",
            text,
            flags=re.I,
        )
        if match:
            return match.group(1).lower()
        if "*" in text or (
            not re.match(r"^\s*intercept\b", text, flags=re.I)
            and re.match(r"^\s*[A-Za-z_]\w*", text)
        ):
            raise CodegenError(
                "PROC HPMIXED: random slopes are not supported; use exactly "
                "RANDOM INTERCEPT / SUBJECT=subject"
            )
        raise CodegenError(
            "PROC HPMIXED: RANDOM must be exactly "
            "'INTERCEPT / SUBJECT=subjectvar'; random slopes, repeated "
            "structures, and random options are not supported"
        )

    @staticmethod
    def _hpmixed_output_stats(output_clause):
        """Validate and normalize HPMIXED OUTPUT statistics.

        The focused output surface is intentionally just conditional fitted
        values, residuals, and the random-intercept BLUP.  Every other real
        PROC HPMIXED output statistic is rejected rather than silently
        omitted from the generated dataset.
        """
        if output_clause.get("unsupported_tokens"):
            tokens = ", ".join(
                str(token).upper()
                for token in output_clause.get("unsupported_tokens", [])
            )
            raise CodegenError(
                f"PROC HPMIXED: unsupported OUTPUT option/statistic(s): {tokens}; "
                "supported statistics are PREDICTED=/P=, RESIDUAL=/R=, and BLUP="
            )
        aliases = {
            "p": "p",
            "pred": "p",
            "predicted": "p",
            "prediction": "p",
            "r": "r",
            "resid": "r",
            "residual": "r",
            "blup": "blup",
        }
        defaults = {"p": "predicted", "r": "residual", "blup": "blup"}
        result: dict[str, list[str]] = {}
        used_names: set[str] = set()
        for statkw, var, names in output_clause.get("stats", []):
            key = str(statkw).lower()
            canonical = aliases.get(key)
            if canonical is None:
                raise CodegenError(
                    f"PROC HPMIXED: unsupported OUTPUT statistic {str(statkw).upper()!r}; "
                    "supported statistics are PREDICTED=/P=, RESIDUAL=/R=, and BLUP="
                )
            if var is not None:
                raise CodegenError(
                    f"PROC HPMIXED: OUTPUT {str(statkw).upper()}(...) form is "
                    "not supported; use PREDICTED=column-name"
                )
            if isinstance(names, str):
                names = [names]
            names = list(names or [])
            if not names:
                names = [defaults[canonical]]
            for raw_name in names:
                name = str(raw_name).lower()
                if not re.fullmatch(r"[a-z_]\w*", name):
                    raise CodegenError(
                        f"PROC HPMIXED: invalid OUTPUT column name {raw_name!r}"
                    )
                if name in used_names:
                    raise CodegenError(
                        f"PROC HPMIXED: OUTPUT column {name.upper()!r} is specified "
                        "more than once"
                    )
                used_names.add(name)
                result.setdefault(canonical, []).append(name)
        return result

    def _gen_proc_hpmixed(self, proc: A.ProcStep):
        """Generate the focused single-random-intercept PROC HPMIXED path."""
        allowed_clauses = {"model", "class", "random", "output", "where"}
        for kind, _payload in proc.clauses:
            if kind not in allowed_clauses:
                raise CodegenError(
                    f"PROC HPMIXED: {str(kind).upper()} statement is not supported; "
                    "supported statements are CLASS, MODEL, RANDOM, OUTPUT, and WHERE"
                )
        for statement in ("model", "class", "random", "output", "where"):
            count = sum(kind == statement for kind, _payload in proc.clauses)
            if count > 1:
                if statement == "random":
                    raise CodegenError(
                        "PROC HPMIXED supports exactly one RANDOM statement"
                    )
                raise CodegenError(
                    f"PROC HPMIXED: specify at most one {statement.upper()} statement"
                )
        if not any(kind == "model" for kind, _payload in proc.clauses):
            raise CodegenError("PROC HPMIXED requires a MODEL statement")
        if not any(kind == "class" for kind, _payload in proc.clauses):
            raise CodegenError("PROC HPMIXED requires one CLASS subject variable")
        if not any(kind == "random" for kind, _payload in proc.clauses):
            raise CodegenError(
                "PROC HPMIXED requires exactly one RANDOM INTERCEPT / "
                "SUBJECT= statement"
            )

        allowed_options = {
            "data", "method", "obs", "firstobs", "_data_where", "_proc_where",
            "_data_options", "_extra", "_duplicate_options",
        }
        for key, value in proc.options.items():
            if key not in allowed_options:
                raise CodegenError(
                    f"PROC HPMIXED: unsupported PROC option {key.upper()}"
                    + (f"={value!r}" if value is not True else "")
                )
        if proc.options.get("_extra"):
            raise CodegenError(
                "PROC HPMIXED: unsupported or malformed PROC option token(s): "
                f"{proc.options['_extra']!r}"
            )
        if proc.options.get("_duplicate_options"):
            duplicates = ", ".join(
                sorted({str(key).upper() for key in proc.options["_duplicate_options"]})
            )
            raise CodegenError(
                f"PROC HPMIXED: option(s) may be specified only once: {duplicates}"
            )
        if proc.options.get("_data_options"):
            names = ", ".join(
                sorted(str(key).upper() for key in proc.options["_data_options"])
            )
            raise CodegenError(
                "PROC HPMIXED: DATA= options support only WHERE=, OBS=, and "
                f"FIRSTOBS=; unsupported option(s): {names}"
            )
        if "data" not in proc.options:
            raise CodegenError("PROC HPMIXED requires DATA=<dataset>")
        if proc.options.get("data") is not None and (
            not isinstance(proc.options.get("data"), str)
            or not proc.options.get("data").strip()
        ):
            raise CodegenError("PROC HPMIXED: DATA= requires a dataset name")

        method_raw = proc.options.get("method", "REML")
        if method_raw is True or method_raw is None:
            raise CodegenError("PROC HPMIXED: METHOD= requires REML or ML")
        method = str(method_raw).strip().lower()
        if method not in {"reml", "ml"}:
            raise CodegenError(
                f"PROC HPMIXED: unsupported METHOD={str(method_raw).upper()}; "
                "only METHOD=REML and METHOD=ML are supported"
            )
        for option_name in ("obs", "firstobs"):
            if option_name not in proc.options:
                continue
            raw = proc.options[option_name]
            if isinstance(raw, bool):
                raise CodegenError(
                    f"PROC HPMIXED: {option_name.upper()}= requires a positive integer"
                )
            try:
                numeric = float(raw)
            except (TypeError, ValueError, OverflowError):
                raise CodegenError(
                    f"PROC HPMIXED: {option_name.upper()}= must be a positive integer"
                ) from None
            if not math.isfinite(numeric) or numeric < 1 or numeric != int(numeric):
                raise CodegenError(
                    f"PROC HPMIXED: {option_name.upper()}= must be a positive integer"
                )
            proc.options[option_name] = int(numeric)

        model_raw = self._clause(proc, "model")
        response, predictors = self._parse_hpmixed_model(model_raw)
        class_var = self._parse_hpmixed_class(self._clause(proc, "class"))
        subject_var = self._parse_hpmixed_random(self._clause(proc, "random"))
        if class_var != subject_var:
            raise CodegenError(
                "PROC HPMIXED: the CLASS subject variable and RANDOM "
                f"SUBJECT= variable must match (CLASS={class_var!r}, "
                f"SUBJECT={subject_var!r})"
            )
        if class_var in predictors or response == class_var:
            raise CodegenError(
                "PROC HPMIXED: the subject CLASS variable cannot be used as a "
                "fixed-effect or response effect; CLASS effects are not supported"
            )

        output_clause = self._clause(proc, "output")
        out_stats = None
        out = None
        out_raw = None
        if output_clause is not None:
            if not output_clause.get("out"):
                raise CodegenError("PROC HPMIXED: OUTPUT requires OUT=<dataset>")
            out = output_clause.get("out")
            out_raw = output_clause.get("out_raw")
            out_stats = self._hpmixed_output_stats(output_clause)
            if not isinstance(out_raw, str) or not re.fullmatch(
                r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)?", out_raw
            ):
                raise CodegenError("PROC HPMIXED: OUTPUT requires OUT=<dataset>")

        data_where = proc.options.get("_data_where")
        if data_where is True:
            raise CodegenError("PROC HPMIXED: DATA= WHERE= requires an expression")
        proc_where = proc.options.get("_proc_where")
        if proc_where is True:
            raise CodegenError("PROC HPMIXED: WHERE= requires an expression")
        dsname = self._resolve_ds(proc)
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        if data_where is not None:
            self.w(
                "_df = _r.apply_ds_opts(_df, where=(lambda row: "
                f"_r.truthy({self.gen_expr(data_where, varmap='row')})))"
            )
        if proc_where is not None:
            self.w(
                "_df = _r.apply_ds_opts(_df, where=(lambda row: "
                f"_r.truthy({self.gen_expr(proc_where, varmap='row')})))"
            )
        self._gen_proc_filters(proc)
        out_stats_lit = "None" if out_stats is None else repr(out_stats)
        self.w(
            f"_hpmixed_scored = _r.proc_hpmixed_fit(_df, {response!r}, "
            f"{predictors!r}, {subject_var!r}, method={method!r}, "
            f"out_stats={out_stats_lit})"
        )
        if out is not None:
            self._store_out(out_raw, out, "_hpmixed_scored")

    def _gen_proc_mixed(self, proc: A.ProcStep):
        """PROC MIXED, scoped down hard to a single random-intercept model:

            CLASS groupvar;
            MODEL y = x1 x2 groupvar;
            RANDOM INTERCEPT / SUBJECT=subjectvar;

        CLASS variables are dummy-encoded before fitting (matching PROC GLM).
        RANDOM statement is optional; without it, fits a fixed-effects-only
        mixed model (equivalent to PROC GLM for CLASS-only models). Exactly
        one random intercept grouping variable is supported: no random slopes,
        no multiple RANDOM statements, no REPEATED. Print-only (no
        OUTPUT OUT=/LSMEANS) -- see runtime.proc_mixed_fit's docstring."""
        self._validate_proc_options(proc, ("data", "obs", "firstobs"), "MIXED")
        allowed_clauses = {"model", "random", "where", "class", "lsmeans"}
        for kind, _payload in proc.clauses:
            if kind == "random_unsupported":
                raise CodegenError(
                    "PROC MIXED: unsupported RANDOM statement; only "
                    "RANDOM INTERCEPT / SUBJECT=<variable> is supported"
                )
            if kind not in allowed_clauses:
                raise CodegenError(
                    f"PROC MIXED: unsupported {str(kind).upper()} statement; "
                    "supported statements are CLASS, MODEL, LSMEANS, RANDOM INTERCEPT / "
                    "SUBJECT=<variable>, and WHERE"
                )
        for statement in ("model", "random", "where"):
            if sum(kind == statement for kind, _payload in proc.clauses) > 1:
                raise CodegenError(
                    f"PROC MIXED: specify at most one {statement.upper()} statement"
                )

        class_clause = self._clause(proc, "class")
        class_vars = [n for n, _ in class_clause] if class_clause else []

        model_clauses = [payload for kind, payload in proc.clauses if kind == "model"]
        if len(model_clauses) != 1 or not model_clauses[0]:
            if not model_clauses:
                raise CodegenError("PROC MIXED requires a MODEL statement")
            raise CodegenError("PROC MIXED supports only one MODEL statement")
        model_raw = model_clauses[0]
        self._reject_unsupported_model_options("MIXED", model_raw)
        y, xs = self._parse_model_stmt(model_raw)

        random_clauses = [payload for kind, payload in proc.clauses if kind == "random"]
        subject_var = None
        if random_clauses:
            if not random_clauses[0]:
                raise CodegenError(
                    "PROC MIXED: the RANDOM statement must be "
                    "RANDOM INTERCEPT / SUBJECT=<variable>"
                )
            subject_var = random_clauses[0]
            if not isinstance(subject_var, str) or not subject_var:
                raise CodegenError(
                    "PROC MIXED: the RANDOM statement must name one SUBJECT variable"
                )

        # Collect LSMEANS options (reuse GLM's raw-text parsing)
        lsmeans_vars: list = []
        lsmeans_opts: dict = {}
        for kind, payload in proc.clauses:
            if kind == "lsmeans" and isinstance(payload, str):
                body = re.sub(r"(?i)^\s*lsmeans\s+", "", payload).rstrip(";").strip()
                parts = body.split("/", 1)
                var_part = parts[0].strip()
                opt_part = parts[1] if len(parts) > 1 else ""
                lsmeans_vars.extend(
                    v.lower() for v in var_part.split() if re.match(r"^[A-Za-z_]\w*$", v)
                )
                if re.search(r"\bpdiff\b", opt_part, re.I):
                    lsmeans_opts["pdiff"] = True
                if re.search(r"\bstderr\b", opt_part, re.I):
                    lsmeans_opts["stderr"] = True

        dsname = self._resolve_ds(proc)
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(f"_r.proc_mixed_fit(_df, {y!r}, {xs!r}, {subject_var!r}, class_vars={class_vars!r})")
        if lsmeans_vars:
            self.w(
                f"_r.proc_glm_lsmeans(_df, {y!r}, {xs!r}, {class_vars!r}, "
                f"{lsmeans_vars!r}, {lsmeans_opts!r})"
            )

    def _gen_proc_varcomp(self, proc: A.ProcStep):
        """PROC VARCOMP, scoped down hard to the simplest, most common case:
        a one-way random-effects model with a single CLASS grouping
        variable, matching PROC ANOVA's own one-way path exactly:

            CLASS groupvar;
            MODEL y = groupvar;

        real SAS VARCOMP's multi-factor nested/crossed models (2+ CLASS
        variables, or a MODEL right-hand side naming more than the one
        CLASS variable, e.g. `a b(a)`) are a deliberate scope cut and raise
        a compile error rather than being approximated.

        Only METHOD=TYPE1 (the classic ANOVA method-of-moments estimator,
        real SAS VARCOMP's own default) is implemented; METHOD=REML/ML/
        MIVQUE0/GRR are out of scope and raise a clear compile error naming
        the unsupported method. Print-only (no OUTPUT OUT=), like
        `TTEST`/`ANOVA`/`CLUSTER`/`NLIN` -- see runtime.proc_varcomp_fit's
        docstring for the estimator itself."""
        dsname = self._resolve_ds(proc)
        class_clause = self._clause(proc, "class")
        if not class_clause:
            raise CodegenError("PROC VARCOMP requires a CLASS statement")
        if len(class_clause) != 1:
            raise CodegenError(
                "PROC VARCOMP: multi-factor random-effects models (more than "
                "one CLASS variable) are not supported here; only a one-way "
                "random-effects model (CLASS groupvar; MODEL y = groupvar;) "
                "is supported"
            )
        class_var = class_clause[0][0]

        method = proc.options.get("method")
        method = str(method).lower() if method is not None and method is not True else "type1"
        if method != "type1":
            raise CodegenError(
                f"PROC VARCOMP: unsupported METHOD={method.upper()}; only "
                "METHOD=TYPE1 (the classic ANOVA method-of-moments estimator) "
                "is supported -- REML/ML/MIVQUE0/GRR are not"
            )

        model_raw = self._clause(proc, "model")
        if not model_raw:
            raise CodegenError("PROC VARCOMP requires a MODEL statement")
        y, xs = self._parse_model_stmt(model_raw)
        if len(xs) != 1:
            raise CodegenError(
                "PROC VARCOMP: multi-factor random-effects models (more than "
                "one variable on the right-hand side of MODEL) are not "
                "supported here; only one-way random-effects models "
                "(MODEL y = class_var;) are supported"
            )
        if xs[0] != class_var:
            raise CodegenError(
                f"PROC VARCOMP: MODEL right-hand side variable {xs[0]!r} must "
                f"match the CLASS variable {class_var!r} for a one-way "
                "random-effects model"
            )

        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(f"_r.proc_varcomp_fit(_df, {y!r}, {class_var!r})")

    def _gen_proc_logistic(self, proc: A.ProcStep):
        self._validate_proc_options(proc, ("data", "obs", "firstobs", "descending",
                                            "order", "outest", "covout", "rocout"), "LOGISTIC")
        self._validate_proc_clauses(
            proc,
            ("model", "class", "output", "where", "roc"),
            "LOGISTIC",
            "MODEL, CLASS, OUTPUT, WHERE, and ROC",
        )
        model_clauses = [payload for kind, payload in proc.clauses if kind == "model"]
        if len(model_clauses) != 1 or not model_clauses[0]:
            if not model_clauses:
                raise CodegenError("PROC LOGISTIC requires a MODEL statement")
            raise CodegenError("PROC LOGISTIC supports only one MODEL statement")

        model_raw = model_clauses[0]
        y, xs = self._parse_model_stmt(model_raw)
        model_opts = model_raw.split("/", 1)[1] if "/" in model_raw else ""
        selection_m = re.search(r"(?i)\bselection\s*=\s*(\w+)", model_opts)
        selection = selection_m.group(1).lower() if selection_m else None
        if selection not in (None, "backward", "forward", "stepwise"):
            raise CodegenError(
                f"PROC LOGISTIC: unsupported SELECTION={selection.upper()}; "
                "use BACKWARD, FORWARD, or STEPWISE"
            )
        slstay_m = re.search(r"(?i)\bslstay\s*=\s*([\d.]+)", model_opts)
        slstay = float(slstay_m.group(1)) if slstay_m else 0.05
        slentry_m = re.search(r"(?i)\bslentry\s*=\s*([\d.]+)", model_opts)
        slentry = float(slentry_m.group(1)) if slentry_m else 0.05
        want_covb = bool(re.search(r"(?i)\bcovb\b", model_opts))
        class_clause = self._clause(proc, "class")
        class_vars = [n for n, _ in class_clause] if class_clause else []
        output_clause = self._clause(proc, "output")
        # ROCOUT= proc option: store ROC curve dataset
        rocout_raw = proc.options.get("rocout")
        rocout_ds = normalize_dsname(str(rocout_raw)) if rocout_raw else None
        dsname = self._resolve_ds(proc)
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        out_stats_lit = "None"
        out = None
        if output_clause and output_clause.get("out"):
            out = output_clause["out"]
            out_stats_lit = repr(self._output_stat_dict(output_clause))
        self.w(
            f"_scored = _r.proc_logistic_fit(_df, {y!r}, {xs!r}, out_stats={out_stats_lit}, "
            f"class_vars={class_vars!r}, selection={selection!r}, "
            f"covb={want_covb!r}, slstay={slstay!r}, slentry={slentry!r})"
        )
        if out:
            self._store_out(output_clause.get("out_raw"), out, "_scored")
        if rocout_ds and out:
            # Build ROC dataset from the scored output
            # Determine the probability column name from out_stats
            p_col = None
            if output_clause and isinstance(output_clause, dict):
                for sn, _fmt, scols in (output_clause.get("stats") or []):
                    if str(sn).lower() == "p" and scols:
                        p_col = str(scols[0]).lower()
                        break
            if p_col:
                self.w(
                    f"_roc = _r.proc_logistic_rocout(_scored, {y!r}, {p_col!r}, event='1')"
                )
                self._store_out(str(rocout_raw), rocout_ds, "_roc")

    def _gen_proc_probit(self, proc: A.ProcStep):
        """Binary probit regression via
        statsmodels.discrete.discrete_model.Probit.  Plain numeric MODEL
        predictors retain the original behavior.  A bare ``CLASS var1 ...;``
        list declares categorical predictors that must also appear as bare
        additive terms in MODEL; the runtime shares GLM/LOGISTIC's drop-first
        design builder for both character and numeric class levels.

        This focused subset deliberately rejects CLASS options, reference
        levels, interactions/effect notation, MODEL options, and non-default
        links rather than silently approximating them.  OUTPUT OUT= P=
        continues to return fitted probabilities Phi(X @ beta).
        """
        if "link" in proc.options:
            raise CodegenError(
                "PROC PROBIT: unsupported LINK= option; only the default "
                "normal/probit link is available"
            )
        self._validate_proc_options(proc, ("data", "obs", "firstobs"), "PROBIT")
        self._validate_proc_clauses(
            proc,
            ("model", "class", "output", "where"),
            "PROBIT",
            "MODEL, CLASS, OUTPUT, and WHERE",
        )
        model_clauses = [payload for kind, payload in proc.clauses if kind == "model"]
        if len(model_clauses) != 1 or not model_clauses[0]:
            if not model_clauses:
                raise CodegenError("PROC PROBIT requires a MODEL statement")
            raise CodegenError("PROC PROBIT supports only one MODEL statement")
        model_raw = model_clauses[0]
        self._reject_unsupported_model_options("PROBIT", model_raw)
        y, xs = self._parse_model_stmt(model_raw)

        invalid_effects = [
            term for term in xs
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", term)
        ]
        if invalid_effects:
            detail = ", ".join(repr(term) for term in invalid_effects)
            raise CodegenError(
                f"PROC PROBIT: unsupported MODEL effect syntax ({detail}); "
                "use bare additive predictor names (interactions and "
                "reference-level effects are not supported)"
            )

        class_raw = self._clause(proc, "class")
        class_vars = []
        if class_raw is not None:
            class_text = re.sub(r"\s+", " ", str(class_raw).strip()).strip()
            if not re.fullmatch(
                r"[A-Za-z_][A-Za-z0-9_]*(?: [A-Za-z_][A-Za-z0-9_]*)*",
                class_text,
            ):
                raise CodegenError(
                    "PROC PROBIT: CLASS accepts only bare variable names; "
                    "CLASS options, interactions, and reference-level syntax "
                    f"are not supported (got {str(class_raw).strip()!r})"
                )
            class_vars = [name.lower() for name in class_text.split()]
            duplicates = sorted({
                name for name in class_vars if class_vars.count(name) > 1
            })
            if duplicates:
                raise CodegenError(
                    "PROC PROBIT: duplicate CLASS variable(s): "
                    + ", ".join(duplicates)
                )
            unused = [name for name in class_vars if name not in xs]
            if unused:
                raise CodegenError(
                    "PROC PROBIT: every CLASS variable must be used as a bare "
                    "predictor in the MODEL statement; unused variable(s): "
                    + ", ".join(unused)
                )

        dsname = self._resolve_ds(proc)
        output_clause = self._clause(proc, "output")
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        out_stats_lit = "None"
        out = None
        if output_clause and output_clause.get("out"):
            out = output_clause["out"]
            out_stats_lit = repr(self._output_stat_dict(output_clause))
        self.w(
            f"_scored = _r.proc_probit_fit(_df, {y!r}, {xs!r}, "
            f"out_stats={out_stats_lit}, class_vars={class_vars!r})"
        )
        if out:
            self._store_out(output_clause.get("out_raw"), out, "_scored")

    def _gen_proc_tobit(self, proc: A.ProcStep):
        """Generate the focused, normal-latent PROC TOBIT subset.

        The canonical form is deliberately close to the other regression
        PROCs in this compiler::

            PROC TOBIT DATA=work.credit;
                MODEL amount = income age;
                OUTPUT OUT=work.scored P=fit PREDICTED=pred XBETA=xb;
            RUN;

        With no explicit censoring clause, every complete observation is
        treated as uncensored (the ordinary normal-regression case).  Fixed
        bounds are requested explicitly with ``CENSOR LOWER=...``/``UPPER=...``
        (or the MODEL option forms), while
        ``MODEL response*censor(1) = ... [SIDE=LEFT]`` requests status-based
        censoring and ``MODEL (lower, response) = ...`` uses a variable lower
        endpoint (a missing lower endpoint is left censoring).  Legacy
        ``OUTCOME``/``VAR`` and ``ENDOGENOUS response ~ CENSORED(...)``
        spellings are validated here as well.  The runtime helper does the
        actual maximum-likelihood fit; this method only validates the
        SAS-facing surface and emits the call.
        """
        allowed_clauses = {
            "model", "output", "censor", "censored", "endogenous",
            "outcome", "var", "where",
        }
        for key, _value in proc.clauses:
            if key not in allowed_clauses:
                raise CodegenError(
                    f"PROC TOBIT: {key.upper()} statement is not supported; "
                    "the focused subset supports MODEL, CENSOR/CENSORED, "
                    "ENDOGENOUS, OUTCOME/VAR, WHERE, and OUTPUT"
                )

        # Dataset options are handled by the common PROC filter helper.  A
        # PROC-level OUT= is accepted as a small convenience alias; all other
        # options are rejected instead of being silently ignored.
        for key, value in proc.options.items():
            if key in {
                "data", "out", "obs", "firstobs", "lower", "upper",
                "converge", "maxiter", "_data_where", "_data_options",
            }:
                continue
            raise CodegenError(
                f"PROC TOBIT: unsupported PROC option {key.upper()}"
                + (f"={value!r}" if value is not True else "")
            )
        if proc.options.get("_data_options"):
            raise CodegenError(
                "PROC TOBIT: DATA= options support only WHERE=, OBS=, and "
                "FIRSTOBS=; other dataset options are not supported"
            )

        model_raw = self._clause(proc, "model")
        outcome_raw = self._clause(proc, "outcome")
        var_clause = self._clause(proc, "var")
        censor_raw_values = [
            value for key, value in proc.clauses
            if key in ("censor", "censored")
        ]
        endogenous_raw_values = [
            value for key, value in proc.clauses if key == "endogenous"
        ]

        if len(censor_raw_values) > 1:
            raise CodegenError("PROC TOBIT: specify at most one CENSOR/CENSORED statement")
        if len(endogenous_raw_values) > 1:
            raise CodegenError("PROC TOBIT: specify at most one ENDOGENOUS statement")
        for statement in ("model", "output", "outcome", "var", "where"):
            if sum(kind == statement for kind, _payload in proc.clauses) > 1:
                raise CodegenError(
                    f"PROC TOBIT: specify at most one {statement.upper()} statement"
                )
        if model_raw and outcome_raw:
            raise CodegenError(
                "PROC TOBIT: MODEL and legacy OUTCOME forms cannot be combined"
            )
        if model_raw and var_clause:
            raise CodegenError(
                "PROC TOBIT: VAR cannot be combined with MODEL; put predictors "
                "on the right side of MODEL instead"
            )

        spec = {
            "lower_bound": None,
            "upper_bound": None,
            "censor_var": None,
            "censor_value": None,
            "censor_side": "right",
            "side_seen": False,
            "lower_var": None,
            "bound_seen": False,
            "converge": 1e-7,
            "maxiter": 1000,
        }

        # PROC-level LOWER=/UPPER= are accepted as a compact spelling of the
        # same fixed bounds available after MODEL/CENSOR.  Parse them before
        # statement-level options so conflicting spellings fail explicitly.
        for option_name, side in (("lower", "lower"), ("upper", "upper")):
            if option_name in proc.options:
                self._set_tobit_bound(
                    spec, side, proc.options[option_name]
                )
        for option_name in ("converge", "maxiter"):
            if option_name not in proc.options:
                continue
            raw_value = proc.options[option_name]
            if raw_value is True:
                raise CodegenError(
                    f"PROC TOBIT: {option_name.upper()}= requires a numeric value"
                )
            try:
                numeric_value = float(raw_value)
            except (TypeError, ValueError):
                raise CodegenError(
                    f"PROC TOBIT: {option_name.upper()}= must be numeric; got {raw_value!r}"
                ) from None
            if not math.isfinite(numeric_value) or numeric_value <= 0:
                raise CodegenError(
                    f"PROC TOBIT: {option_name.upper()}= must be a positive finite number"
                )
            spec[option_name] = (
                numeric_value if option_name == "converge" else int(numeric_value)
            )
            if option_name == "maxiter" and numeric_value != int(numeric_value):
                raise CodegenError("PROC TOBIT: MAXITER= must be an integer")

        model_y = None
        xs = []
        if model_raw:
            model_y, xs, model_lhs = self._parse_tobit_model(model_raw)
            model_options = model_lhs.pop("model_options", "")
            spec.update(model_lhs)
            if model_options:
                self._apply_tobit_options(spec, model_options, "MODEL")

        # CENSOR/CENSORED and ENDOGENOUS ... ~ CENSORED are alternative
        # censoring declarations.  Keeping both would make it unclear which
        # declaration owns the active bounds, so reject it rather than let one
        # silently overwrite the other.
        if censor_raw_values and endogenous_raw_values:
            raise CodegenError(
                "PROC TOBIT: use either CENSOR/CENSORED or ENDOGENOUS "
                "response ~ CENSORED(...), not both"
            )
        if censor_raw_values:
            self._parse_tobit_censor_clause(censor_raw_values[0], spec)
        endogenous_y = None
        if endogenous_raw_values:
            endogenous_y = self._parse_tobit_endogenous_clause(
                endogenous_raw_values[0], spec
            )

        if model_y is not None:
            y = model_y
        elif isinstance(outcome_raw, str):
            outcome_match = re.fullmatch(
                r"\s*([A-Za-z_]\w*)\s*", outcome_raw
            )
            if not outcome_match:
                raise CodegenError(
                    f"PROC TOBIT: could not parse OUTCOME statement: {outcome_raw!r}"
                )
            y = outcome_match.group(1).lower()
        elif endogenous_y is not None:
            # ENDOGENOUS is a response declaration as well as a censoring
            # declaration.  In the legacy spelling its response may therefore
            # be the sole source of the modeled variable, with predictors in a
            # following VAR statement.
            y = endogenous_y
        else:
            raise CodegenError(
                "PROC TOBIT requires MODEL response = predictors, legacy "
                "OUTCOME response with VAR predictors, or ENDOGENOUS "
                "response ~ CENSORED(...) with VAR predictors"
            )

        if endogenous_y is not None and endogenous_y != y:
            raise CodegenError(
                "PROC TOBIT: ENDOGENOUS response "
                f"{endogenous_y!r} does not match the modeled response {y!r}"
            )
        if model_y is None:
            xs = [name for name, _descending in (var_clause or [])]

        if not xs:
            # An intercept-only model is mathematically meaningful, but is
            # rarely what a caller intended and is especially fragile for a
            # censored likelihood.  Keep it explicit and useful rather than
            # silently treating an empty RHS as a typo.
            raise CodegenError(
                "PROC TOBIT: MODEL/legacy VAR syntax must name at least one "
                "predictor"
            )
        if len(set(xs)) != len(xs):
            raise CodegenError("PROC TOBIT: predictor names must be unique")
        if spec["lower_var"] is not None and spec["censor_var"] is not None:
            raise CodegenError(
                "PROC TOBIT: the endpoint MODEL form cannot also use a "
                "censor status variable"
            )
        if spec["lower_var"] is not None and spec["bound_seen"]:
            raise CodegenError(
                "PROC TOBIT: the endpoint MODEL form cannot also use fixed "
                "LOWER/UPPER bounds"
            )
        if spec["lower_var"] is not None and spec["side_seen"]:
            raise CodegenError(
                "PROC TOBIT: SIDE= is not valid with the endpoint MODEL form"
            )

        # No boundary means an uncensored normal regression.  Do not invent
        # a left-censoring-at-zero convention: a bound must be explicit so
        # negative responses remain ordinary observations in the no-boundary
        # case.  Status/endpoint forms below provide their own censoring
        # semantics.
        if spec["censor_var"] is not None and spec["censor_value"] is None:
            spec["censor_value"] = 1.0
        if spec["censor_var"] is None and spec["censor_value"] is not None:
            raise CodegenError(
                "PROC TOBIT: a censoring value was supplied without a censoring "
                "status variable"
            )
        if spec["censor_var"] is None and spec["side_seen"]:
            raise CodegenError(
                "PROC TOBIT: SIDE= is only valid with a censoring status variable"
            )
        if spec["censor_var"] is not None:
            # Status-variable censoring uses the observed response as the
            # censoring bound.  A simultaneous fixed bound is ambiguous.
            if spec["bound_seen"]:
                raise CodegenError(
                    "PROC TOBIT: a censoring status variable cannot be combined "
                    "with fixed LOWER/UPPER bounds"
                )
            spec["lower_bound"] = None
            spec["upper_bound"] = None
        if (spec["lower_bound"] is not None and spec["upper_bound"] is not None
                and spec["lower_bound"] >= spec["upper_bound"]):
            raise CodegenError(
                "PROC TOBIT: LOWER= must be less than UPPER="
            )

        output_clause = self._clause(proc, "output")
        out_stats_lit = "None"
        out = None
        out_raw = None
        if output_clause:
            if output_clause.get("unsupported_tokens"):
                raise CodegenError(
                    "PROC TOBIT: unsupported OUTPUT statistic(s): "
                    + ", ".join(output_clause["unsupported_tokens"])
                )
            out_stats = self._tobit_output_stats(output_clause)
            if output_clause.get("out"):
                out = output_clause["out"]
                out_raw = output_clause.get("out_raw")
                out_stats_lit = repr(out_stats)
            elif not isinstance(proc.options.get("out"), str):
                raise CodegenError("PROC TOBIT: OUTPUT requires OUT=<dataset>")
        if out is None and isinstance(proc.options.get("out"), str):
            out_raw = proc.options["out"]
            out = normalize_dsname(out_raw)
            out_stats_lit = repr(self._tobit_output_stats(output_clause or {}))
        if out is not None and out_stats_lit == "None":
            # OUTPUT OUT=ds; still creates a useful scored copy.  Unlike
            # older PROC helpers, an explicit empty stat list is distinguished
            # from no OUTPUT statement by passing an empty dictionary.
            out_stats_lit = "{}"

        # Resolve DATA= only after syntax validation, so malformed TOBIT
        # statements get their specific diagnostic rather than a secondary
        # "no prior dataset" error.
        dsname = self._resolve_ds(proc)
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        data_where = proc.options.get("_data_where")
        if data_where is not None:
            self.w(
                "_df = _r.apply_ds_opts(_df, where=(lambda row: "
                f"_r.truthy({self.gen_expr(data_where, varmap='row')})))"
            )
        self._gen_proc_filters(proc)
        self.w(
            f"_scored = _r.proc_tobit_fit(_df, {y!r}, {xs!r}, "
            f"lower_bound={spec['lower_bound']!r}, upper_bound={spec['upper_bound']!r}, "
            f"censor_var={spec['censor_var']!r}, censor_value={spec['censor_value']!r}, "
            f"censor_side={spec['censor_side']!r}, lower_var={spec['lower_var']!r}, "
            f"converge={spec['converge']!r}, maxiter={spec['maxiter']!r}, "
            f"out_stats={out_stats_lit})"
        )
        if out:
            self._store_out(out_raw, out, "_scored")

    @staticmethod
    def _parse_tobit_model(raw: str):
        """Parse the TOBIT MODEL forms supported by _gen_proc_tobit."""
        if not isinstance(raw, str) or "=" not in raw:
            raise CodegenError(f"PROC TOBIT: could not parse MODEL statement: {raw!r}")
        lhs, rhs = raw.split("=", 1)
        if "/" in rhs:
            rhs, model_options = rhs.split("/", 1)
        else:
            model_options = ""
        lhs = lhs.strip()

        lower_var = None
        status_var = None
        status_value = None
        if lhs.startswith("(") and lhs.endswith(")"):
            endpoints = [part.strip() for part in lhs[1:-1].split(",")]
            if len(endpoints) != 2 or not all(
                re.fullmatch(r"[A-Za-z_]\w*", part) for part in endpoints
            ):
                raise CodegenError(
                    "PROC TOBIT: interval MODEL syntax requires "
                    "MODEL (lower_endpoint, response) = ...;"
                )
            lower_var, y = (part.lower() for part in endpoints)
            if lower_var == y:
                raise CodegenError(
                    "PROC TOBIT: the lower endpoint and response variables "
                    "must be different"
                )
        else:
            status_match = re.fullmatch(
                r"([A-Za-z_]\w*)\s*\*\s*([A-Za-z_]\w*)\s*\(\s*([^)]*)\s*\)",
                lhs,
            )
            if status_match:
                y, status_var, value_text = status_match.groups()
                y, status_var = y.lower(), status_var.lower()
                status_value = CodeGen._parse_tobit_constant(
                    value_text, "censoring value"
                )
            else:
                simple = re.fullmatch(r"([A-Za-z_]\w*)", lhs)
                if not simple:
                    raise CodegenError(f"PROC TOBIT: invalid MODEL response: {lhs!r}")
                y = simple.group(1).lower()

        predictors = [part.lower() for part in re.split(r"[\s+]+", rhs.strip())
                      if part and part != "+"]
        if not predictors or not all(re.fullmatch(r"[A-Za-z_]\w*", p) for p in predictors):
            raise CodegenError(
                f"PROC TOBIT: MODEL predictors must be plain numeric variable "
                f"names; got {rhs.strip()!r}"
            )
        return y, predictors, {
            "lower_var": lower_var,
            "censor_var": status_var,
            "censor_value": status_value,
            "censor_side": "right",
            "model_options": model_options.strip(),
        }

    @staticmethod
    def _parse_tobit_constant(value: str, what: str = "bound"):
        text = str(value).strip()
        if text in {".", ""}:
            raise CodegenError(
                f"PROC TOBIT: {what} must be a finite numeric constant; got {value!r}"
            )
        try:
            number = float(text)
        except (TypeError, ValueError):
            raise CodegenError(
                f"PROC TOBIT: {what} must be a finite numeric constant; got {value!r}"
            ) from None
        if not math.isfinite(number):
            raise CodegenError(
                f"PROC TOBIT: {what} must be finite; got {value!r}"
            )
        return number

    @staticmethod
    def _parse_tobit_key_values(text: str, context: str) -> dict:
        """Parse the small ``KEY=VALUE`` option grammar used by TOBIT."""
        text = (text or "").strip().rstrip(";").strip()
        if text.startswith("(") and text.endswith(")"):
            text = text[1:-1].strip()
        if not text:
            return {}
        number = r"[-+]?(?:(?:\d+(?:\.\d*)?)|(?:\.\d+))(?:[eE][-+]?\d+)?"
        pattern = re.compile(
            rf"(?i)\b([A-Za-z_]\w*)\s*=\s*({number}|[A-Za-z_]\w*|\.)"
            rf"(?=\s*(?:,|/|$|[A-Za-z_]\w*\s*=))"
        )
        matches = list(pattern.finditer(text))
        if not matches:
            raise CodegenError(
                f"PROC TOBIT: could not parse {context} options {text!r}"
            )
        result = {}
        cursor = 0
        for match in matches:
            gap = text[cursor:match.start()]
            if gap.strip(" \t\r\n,/"):
                raise CodegenError(
                    f"PROC TOBIT: unexpected text {gap.strip()!r} in {context} "
                    f"options {text!r}"
                )
            key, value = match.group(1).lower(), match.group(2)
            if key in result:
                raise CodegenError(
                    f"PROC TOBIT: duplicate {key.upper()} in {context} options"
                )
            result[key] = value
            cursor = match.end()
        if text[cursor:].strip(" \t\r\n,/"):
            raise CodegenError(
                f"PROC TOBIT: unexpected text {text[cursor:].strip()!r} in "
                f"{context} options {text!r}"
            )
        return result

    @staticmethod
    def _set_tobit_bound(spec: dict, side: str, value):
        number = CodeGen._parse_tobit_constant(value, f"{side} bound")
        key = "lower_bound" if side == "lower" else "upper_bound"
        if key in spec and spec[key] is not None and spec[key] != number:
            raise CodegenError(
                f"PROC TOBIT: conflicting {side.upper()} bounds were specified"
            )
        spec[key] = number
        spec["bound_seen"] = True

    @staticmethod
    def _set_tobit_censor_var(spec: dict, value):
        if not re.fullmatch(r"[A-Za-z_]\w*", str(value)):
            raise CodegenError(
                "PROC TOBIT: censoring status variable must be a plain "
                f"identifier; got {value!r}"
            )
        name = str(value).lower()
        if spec["censor_var"] is not None and spec["censor_var"] != name:
            raise CodegenError(
                "PROC TOBIT: conflicting censoring status variables "
                f"{spec['censor_var']!r} and {name!r}"
            )
        spec["censor_var"] = name

    @staticmethod
    def _set_tobit_censor_value(spec: dict, value):
        number = CodeGen._parse_tobit_constant(value, "censoring value")
        if (spec["censor_value"] is not None
                and spec["censor_value"] != number):
            raise CodegenError(
                "PROC TOBIT: conflicting censoring values "
                f"{spec['censor_value']:g} and {number:g} were specified"
            )
        spec["censor_value"] = number

    @staticmethod
    def _set_tobit_censor_side(spec: dict, value):
        side = str(value).lower()
        if side not in {"left", "right"}:
            raise CodegenError(
                f"PROC TOBIT: censoring side must be LEFT or RIGHT; got {value!r}"
            )
        if spec["side_seen"] and spec["censor_side"] != side:
            raise CodegenError(
                "PROC TOBIT: conflicting LEFT and RIGHT censoring sides were specified"
            )
        spec["censor_side"] = side
        spec["side_seen"] = True

    @classmethod
    def _apply_tobit_options(cls, spec: dict, text: str, context: str):
        options = cls._parse_tobit_key_values(text, context)
        for key, value in options.items():
            if key in {"lb", "lower", "lowerbound", "left", "lower_bound"}:
                cls._set_tobit_bound(spec, "lower", value)
            elif key in {"ub", "upper", "upperbound", "right", "upper_bound"}:
                cls._set_tobit_bound(spec, "upper", value)
            elif key in {"cutoff", "threshold"}:
                # The documented statement-level shorthand is a left cutoff.
                cls._set_tobit_bound(spec, "lower", value)
            elif key in {"d", "dist", "distribution"}:
                if value.lower() != "normal":
                    raise CodegenError(
                        f"PROC TOBIT: unsupported {key.upper()}={value!r}; only "
                        "the normal latent distribution is supported"
                    )
            elif key in {"censor", "censored"}:
                # ``CENSOR=0`` is a compact left-cutoff spelling; an
                # identifier instead names a status variable.
                if re.fullmatch(r"[A-Za-z_]\w*", value):
                    cls._set_tobit_censor_var(spec, value)
                else:
                    cls._set_tobit_bound(spec, "lower", value)
            elif key in {"censorvar", "status", "statusvar"}:
                cls._set_tobit_censor_var(spec, value)
            elif key in {"value", "censored_value", "censor_value"}:
                cls._set_tobit_censor_value(spec, value)
            elif key in {"side", "direction"}:
                cls._set_tobit_censor_side(spec, value)
            elif key in {"converge", "maxiter"}:
                try:
                    numeric_value = float(value)
                except (TypeError, ValueError):
                    raise CodegenError(
                        f"PROC TOBIT: {key.upper()}= must be numeric; got {value!r}"
                    ) from None
                if not math.isfinite(numeric_value) or numeric_value <= 0:
                    raise CodegenError(
                        f"PROC TOBIT: {key.upper()}= must be a positive finite number"
                    )
                if key == "maxiter":
                    if numeric_value != int(numeric_value):
                        raise CodegenError("PROC TOBIT: MAXITER= must be an integer")
                    spec["maxiter"] = int(numeric_value)
                else:
                    spec["converge"] = numeric_value
            else:
                raise CodegenError(
                    f"PROC TOBIT: unsupported {context} option {key.upper()}"
                )

    @classmethod
    def _parse_tobit_censor_clause(cls, raw: str, spec: dict):
        text = (raw or "").strip().rstrip(";").strip()
        text = re.sub(r"(?i)^(?:censor|censored)\b", "", text).strip()
        if not text:
            # Bare CENSOR/CENSORED is the explicit default left-at-zero model.
            cls._set_tobit_bound(spec, "lower", "0")
            return

        # CENSOR(0) is accepted as a compact fixed-left-bound spelling.
        compact = re.fullmatch(r"\(\s*([^(),]+)\s*\)", text)
        if compact:
            inner = compact.group(1).strip()
            if "=" in inner:
                cls._apply_tobit_options(spec, inner, "CENSOR")
            else:
                cls._set_tobit_bound(spec, "lower", inner)
            return

        # Standard status form: CENSOR statusvar(1) [SIDE=RIGHT].
        status = re.match(
            r"^\s*([A-Za-z_]\w*)\s*(?:\(\s*([^)]*)\s*\))?\s*(.*)$", text
        )
        reserved = {
            "lb", "lower", "lowerbound", "ub", "upper", "upperbound",
            "left", "right", "cutoff", "threshold", "d", "dist",
            "distribution", "side", "direction", "censor", "censorvar",
            "status", "statusvar", "value", "censored_value", "censor_value",
        }
        if status and (status.group(2) is not None
                       or status.group(1).lower() not in reserved):
            cls._set_tobit_censor_var(spec, status.group(1))
            value_text = status.group(2)
            if value_text is not None:
                cls._set_tobit_censor_value(spec, value_text)
            elif spec["censor_value"] is None:
                spec["censor_value"] = 1.0
            trailing = status.group(3).strip()
            if trailing:
                cls._apply_tobit_options(spec, trailing, "CENSOR")
            return

        if "=" not in text and re.fullmatch(r"[A-Za-z_]\w*", text):
            cls._set_tobit_censor_var(spec, text)
            if spec["censor_value"] is None:
                spec["censor_value"] = 1.0
            return
        cls._apply_tobit_options(spec, text, "CENSOR")

    @classmethod
    def _parse_tobit_endogenous_clause(cls, raw: str, spec: dict):
        text = (raw or "").strip().rstrip(";").strip()
        match = re.fullmatch(
            r"(?is)\s*([A-Za-z_]\w*)\s*~\s*censored"
            r"(?:\s*\((.*)\))?\s*",
            text,
        )
        if not match:
            raise CodegenError(
                "PROC TOBIT ENDOGENOUS syntax requires exactly "
                f"ENDOGENOUS response ~ CENSORED(...); got {raw!r}"
            )
        response, options = match.group(1).lower(), match.group(2)
        cls._apply_tobit_options(spec, options or "", "ENDOGENOUS")
        if spec["censor_var"] is not None:
            raise CodegenError(
                "PROC TOBIT: ENDOGENOUS ... ~ CENSORED accepts fixed numeric "
                "bounds, not a status variable"
            )
        if spec["side_seen"]:
            raise CodegenError(
                "PROC TOBIT: SIDE= is only valid with a censoring status variable"
            )
        if not spec["bound_seen"]:
            # CENSORED without an explicit bound is the classic left-censored
            # model; make that implicit default visible to the caller.
            cls._set_tobit_bound(spec, "lower", "0")
        return response

    @staticmethod
    def _tobit_output_stats(output_clause: dict) -> dict:
        allowed = {
            "p", "pred", "predicted", "xb", "xbeta", "eta", "mean",
            "expected", "residual", "r", "prob", "probability", "censored",
            "censor", "lower", "upper", "scale", "sigma",
        }
        result = {}
        for statkw, _var, names in output_clause.get("stats", []):
            key = str(statkw).lower()
            if key not in allowed:
                raise CodegenError(
                    f"PROC TOBIT: unsupported OUTPUT statistic {statkw.upper()!r}; "
                    "supported statistics are P/PRED/PREDICTED, "
                    "XBETA/ETA, MEAN/EXPECTED, RESIDUAL/R, "
                    "PROB/PROBABILITY, CENSORED/CENSOR, LOWER, UPPER, "
                    "SCALE/SIGMA"
                )
            if not isinstance(names, list):
                names = [names]
            if not names:
                names = [key]
            result.setdefault(key, []).extend(str(name).lower() for name in names)
        return result

    def _gen_proc_lifereg(self, proc: A.ProcStep):
        """Generate the focused right-censored Weibull AFT LIFEREG subset.

        The compiler-facing grammar is intentionally small.  A single MODEL
        statement names a numeric response, plain numeric predictors (or an
        empty RHS for an intercept-only fit), and the optional SAS status form
        ``time*censor(value)``.  All observations are right-censored when the
        status value is present; otherwise the response is treated as an exact
        event.  The runtime helper performs the deterministic likelihood fit;
        this method validates the surface and emits the common PROC data
        filtering/output machinery.
        """
        allowed_clauses = {"model", "output", "where"}
        for key, _payload in proc.clauses:
            if key not in allowed_clauses:
                raise CodegenError(
                    f"PROC LIFEREG: {key.upper()} statement is not supported; "
                    "the focused subset supports MODEL, WHERE, and OUTPUT"
                )

        for statement in ("model", "output", "where"):
            count = sum(kind == statement for kind, _payload in proc.clauses)
            if count > 1:
                raise CodegenError(
                    f"PROC LIFEREG: specify at most one {statement.upper()} statement"
                )
        if not any(kind == "model" for kind, _payload in proc.clauses):
            raise CodegenError("PROC LIFEREG requires exactly one MODEL statement")

        allowed_options = {
            "data", "obs", "firstobs", "_data_where", "_data_options",
            "d", "dist", "distribution",
        }
        for key, value in proc.options.items():
            if key not in allowed_options:
                detail = "" if value is True else f"={value!r}"
                raise CodegenError(
                    f"PROC LIFEREG: unsupported PROC option {key.upper()}{detail}"
                )
        if proc.options.get("_data_options"):
            names = ", ".join(
                sorted(str(key).upper() for key in proc.options["_data_options"])
            )
            raise CodegenError(
                "PROC LIFEREG: DATA= options support only WHERE=, OBS=, and "
                f"FIRSTOBS=; unsupported option(s): {names}"
            )

        # LIFEREG has no DATA-less source of its own.  The common resolver
        # supplies the prior WORK dataset when DATA= is omitted (or when the
        # DATA=(WHERE=...) shorthand is used).
        for option_name in ("obs", "firstobs"):
            if option_name not in proc.options:
                continue
            raw = proc.options[option_name]
            if raw is True or isinstance(raw, bool):
                raise CodegenError(
                    f"PROC LIFEREG: {option_name.upper()}= requires a positive integer"
                )
            try:
                numeric = float(raw)
            except (TypeError, ValueError, OverflowError):
                raise CodegenError(
                    f"PROC LIFEREG: {option_name.upper()}= must be a positive integer"
                ) from None
            if (not math.isfinite(numeric) or numeric < 1
                    or numeric != int(numeric)):
                raise CodegenError(
                    f"PROC LIFEREG: {option_name.upper()}= must be a positive integer"
                )
            proc.options[option_name] = int(numeric)

        # D=, DIST=, and DISTRIBUTION= are accepted aliases.  There is one
        # honest distribution in this implementation: Weibull on the log
        # response scale.
        for option_name in ("d", "dist", "distribution"):
            if option_name not in proc.options:
                continue
            value = proc.options[option_name]
            if value is True or not isinstance(value, str):
                raise CodegenError(
                    f"PROC LIFEREG: {option_name.upper()}= requires WEIBULL"
                )
            if value.strip().lower() != "weibull":
                raise CodegenError(
                    f"PROC LIFEREG: unsupported {option_name.upper()}={value!r}; "
                    "only WEIBULL is supported"
                )
        # Multiple aliases spelling the same supported distribution are
        # harmless; a missing distribution is the documented default.

        model_raw = self._clause(proc, "model")
        y, xs, censor_var, censor_value = self._parse_lifereg_model(model_raw)
        if len(set(xs)) != len(xs):
            raise CodegenError("PROC LIFEREG: MODEL predictor names must be unique")
        if y in xs:
            raise CodegenError(
                "PROC LIFEREG: the response variable cannot also be a MODEL predictor"
            )
        if censor_var == y:
            raise CodegenError(
                "PROC LIFEREG: the censoring variable cannot be the response variable"
            )

        output_clause = self._clause(proc, "output")
        out_stats = None
        out = None
        out_raw = None
        if output_clause is not None:
            if not output_clause.get("out"):
                raise CodegenError("PROC LIFEREG: OUTPUT requires OUT=<dataset>")
            if output_clause.get("unsupported_tokens"):
                tokens = ", ".join(
                    str(token).upper()
                    for token in output_clause["unsupported_tokens"]
                )
                raise CodegenError(
                    f"PROC LIFEREG: unsupported OUTPUT statistic(s): {tokens}"
                )
            out_stats = self._lifereg_output_stats(output_clause)
            out = output_clause["out"]
            out_raw = output_clause.get("out_raw")
            if (not isinstance(out_raw, str)
                    or not re.fullmatch(
                        r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)?", out_raw
                    )):
                raise CodegenError(
                    "PROC LIFEREG: OUTPUT requires OUT=<dataset>"
                )

        # Resolve DATA= only after all syntax checks, so unsupported options
        # and malformed MODEL statements receive their specific diagnostic.
        dsname = self._resolve_ds(proc)
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        data_where = proc.options.get("_data_where")
        if data_where is not None:
            self.w(
                "_df = _r.apply_ds_opts(_df, where=(lambda row: "
                f"_r.truthy({self.gen_expr(data_where, varmap='row')})))"
            )
        self._gen_proc_filters(proc)
        out_stats_lit = "None" if out_stats is None else repr(out_stats)
        self.w(
            f"_scored = _r.proc_lifereg_fit(_df, {y!r}, {xs!r}, "
            f"censor_var={censor_var!r}, censor_value={censor_value!r}, "
            f"out_stats={out_stats_lit}, data_set_name={dsname!r})"
        )
        if out is not None:
            self._store_out(out_raw, out, "_scored")

    @staticmethod
    def _parse_lifereg_model(raw: str):
        """Parse the deliberately narrow LIFEREG MODEL grammar.

        Returns ``(response, predictors, censor_var, censor_value)``.  The
        scanner finds the top-level ``=`` and ``/`` without confusing the
        parentheses in ``response*censor(value)`` for model options.
        """
        if not isinstance(raw, str) or not raw.strip():
            raise CodegenError("PROC LIFEREG requires a MODEL statement")
        text = raw.strip()
        depth = 0
        equal_at = None
        slash_at = None
        for pos, char in enumerate(text):
            if char == "(":
                depth += 1
            elif char == ")":
                depth = max(0, depth - 1)
            elif depth == 0 and char == "=" and equal_at is None:
                equal_at = pos
            elif depth == 0 and char == "/" and slash_at is None:
                slash_at = pos
        if depth != 0 or equal_at is None:
            raise CodegenError(
                f"PROC LIFEREG: could not parse MODEL statement: {raw!r}"
            )
        lhs = text[:equal_at].strip()
        rhs_all = text[equal_at + 1:].strip()
        if slash_at is not None:
            rhs = rhs_all[:slash_at - equal_at - 1].strip()
            model_options = rhs_all[slash_at - equal_at - 1:].strip()
            if model_options:
                option_words = re.findall(r"[A-Za-z_]\w*", model_options)
                shown = ", ".join(word.upper() for word in option_words)
                raise CodegenError(
                    "PROC LIFEREG: unsupported MODEL option(s): "
                    + (shown or model_options)
                    + "; the focused subset has no MODEL options"
                )
        else:
            rhs = rhs_all
        if not lhs:
            raise CodegenError("PROC LIFEREG: MODEL response is missing")

        censor_var = None
        censor_value = None
        stars = lhs.count("*")
        if stars == 0:
            response_match = re.fullmatch(r"[A-Za-z_]\w*", lhs)
            if response_match is None:
                raise CodegenError(
                    f"PROC LIFEREG: MODEL response must be a plain numeric variable; got {lhs!r}"
                )
            response = response_match.group(0).lower()
        elif stars == 1:
            status_match = re.fullmatch(
                r"\s*([A-Za-z_]\w*)\s*\*\s*([A-Za-z_]\w*)\s*"
                r"\(\s*([^()]*)\s*\)\s*",
                lhs,
            )
            if status_match is None:
                raise CodegenError(
                    "PROC LIFEREG: censoring syntax must be "
                    "MODEL response*censor(value) with one finite numeric value"
                )
            response = status_match.group(1).lower()
            censor_var = status_match.group(2).lower()
            value_text = status_match.group(3).strip()
            if (not value_text or "," in value_text
                    or re.search(r"\s", value_text)
                    or not re.fullmatch(
                        r"[-+]?(?:(?:\d+(?:\.\d*)?)|(?:\.\d+))"
                        r"(?:[eE][-+]?\d+)?",
                        value_text,
                    )):
                raise CodegenError(
                    "PROC LIFEREG: censoring value must be one finite numeric "
                    f"constant; got {value_text!r}"
                )
            try:
                censor_value = float(value_text)
            except (TypeError, ValueError, OverflowError):
                raise CodegenError(
                    "PROC LIFEREG: censoring value must be one finite numeric "
                    f"constant; got {value_text!r}"
                ) from None
            if not math.isfinite(censor_value):
                raise CodegenError(
                    "PROC LIFEREG: censoring value must be one finite numeric "
                    f"constant; got {value_text!r}"
                )
        else:
            raise CodegenError(
                "PROC LIFEREG: invalid censoring syntax; use "
                "MODEL response*censor(value)"
            )

        if not rhs:
            predictors = []
        else:
            tokens = [token for token in re.split(r"\s+", rhs.strip()) if token]
            if not all(re.fullmatch(r"[A-Za-z_]\w*", token) for token in tokens):
                raise CodegenError(
                    "PROC LIFEREG: MODEL predictors must be plain numeric "
                    f"variable names; got {rhs!r}"
                )
            predictors = [token.lower() for token in tokens]
        return response, predictors, censor_var, censor_value

    @staticmethod
    def _lifereg_output_stats(output_clause: dict) -> dict:
        """Normalize the supported LIFEREG OUTPUT statistic aliases."""
        allowed = {
            "p", "predicted", "cdf", "xbeta", "eta", "censored",
            "std", "std_err",
        }
        if output_clause.get("unsupported_tokens"):
            raise CodegenError(
                "PROC LIFEREG: unsupported OUTPUT statistic(s): "
                + ", ".join(
                    str(token).upper()
                    for token in output_clause["unsupported_tokens"]
                )
            )
        result: dict[str, list[str]] = {}
        for statkw, var, names in output_clause.get("stats", []):
            key = str(statkw).lower()
            if key not in allowed:
                raise CodegenError(
                    f"PROC LIFEREG: unsupported OUTPUT statistic {key.upper()!r}; "
                    "supported statistics are P/PREDICTED, CDF, XBETA/ETA, "
                    "CENSORED, and STD/STD_ERR"
                )
            if var is not None:
                raise CodegenError(
                    f"PROC LIFEREG: OUTPUT {key.upper()}(...) form is not supported; "
                    f"use {key.upper()}=column-name"
                )
            if not isinstance(names, list):
                names = [names]
            if not names:
                names = [key]
            for name in names:
                name = str(name).lower()
                if not re.fullmatch(r"[a-z_]\w*", name):
                    raise CodegenError(
                        f"PROC LIFEREG: invalid OUTPUT column name {name!r}"
                    )
                result.setdefault(key, []).append(name)
        return result

    def _gen_proc_surveylogistic(self, proc: A.ProcStep):
        """PROC SURVEYLOGISTIC, scoped down to a WEIGHT-only survey design:

            MODEL y = x1 x2 ...;
            WEIGHT wtvar;

        MODEL is required and parsed via _parse_model_stmt exactly like
        PROC LOGISTIC/REG (plain numeric predictors, no CLASS support).
        `y` must be a binary (0/1) response -- checked at runtime, same
        as PROC LOGISTIC. An optional WEIGHT statement names a numeric
        weight column; when omitted every row is weighted 1, which is
        equivalent to plain unweighted PROC LOGISTIC -- the same
        "WEIGHT omitted means weight 1" convention SURVEYMEANS/
        SURVEYFREQ/SURVEYREG use elsewhere in this compiler.

        Real PROC SURVEYLOGISTIC's defining feature versus plain LOGISTIC
        is a full complex survey design: STRATA/CLUSTER statements and
        Taylor-series linearization standard errors that account for
        stratification/clustering. None of that is implemented here --
        only WEIGHT is supported, and STRATA/CLUSTER raise a clear
        compile error rather than being silently ignored (mirroring how
        PROC SURVEYREG documents this same scope cut in this codebase).
        The standard errors/p-values SURVEYLOGISTIC reports are therefore
        the weighted-GLM model's own model-based standard errors, not a
        design-based (Taylor-series) variance estimate -- see
        runtime.proc_surveylogistic_fit's docstring for the weighting
        convention itself (var_weights, not freq_weights)."""
        dsname = self._resolve_ds(proc)
        model_raw = self._clause(proc, "model")
        if not model_raw:
            raise CodegenError("PROC SURVEYLOGISTIC requires a MODEL statement")
        y, xs = self._parse_model_stmt(model_raw)
        if self._clause(proc, "strata") is not None:
            raise CodegenError(
                "PROC SURVEYLOGISTIC: STRATA is not supported by this compiler "
                "(no design-based/Taylor-series variance estimation is "
                "implemented -- only a WEIGHT statement is supported)"
            )
        if self._clause(proc, "cluster") is not None:
            raise CodegenError(
                "PROC SURVEYLOGISTIC: CLUSTER is not supported by this compiler "
                "(no design-based/Taylor-series variance estimation is "
                "implemented -- only a WEIGHT statement is supported)"
            )
        weight_clause = self._clause(proc, "weight")
        if weight_clause and len(weight_clause) > 1:
            raise CodegenError("PROC SURVEYLOGISTIC supports only a single WEIGHT variable")
        weight_var = weight_clause[0][0] if weight_clause else None
        output_clause = self._clause(proc, "output")
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        out_stats_lit = "None"
        out = None
        if output_clause and output_clause.get("out"):
            out = output_clause["out"]
            out_stats_lit = repr(self._output_stat_dict(output_clause))
        self.w(
            f"_scored = _r.proc_surveylogistic_fit(_df, {y!r}, {xs!r}, "
            f"weight_var={weight_var!r}, out_stats={out_stats_lit})"
        )
        if out:
            self._store_out(output_clause.get("out_raw"), out, "_scored")

    def _gen_proc_glm(self, proc: A.ProcStep):
        self._validate_proc_options(proc, ("data", "obs", "firstobs"), "GLM")
        self._validate_proc_clauses(
            proc,
            ("model", "class", "output", "where", "lsmeans", "means"),
            "GLM",
            "MODEL, CLASS, LSMEANS, MEANS, OUTPUT, and WHERE",
        )
        model_clauses = [payload for kind, payload in proc.clauses if kind == "model"]
        if len(model_clauses) != 1 or not model_clauses[0]:
            if not model_clauses:
                raise CodegenError("PROC GLM requires a MODEL statement")
            raise CodegenError("PROC GLM supports only one MODEL statement")

        model_raw = model_clauses[0]
        y, xs = self._parse_model_stmt(model_raw)
        class_clause = self._clause(proc, "class")
        class_vars = [n for n, _ in class_clause] if class_clause else []
        output_clause = self._clause(proc, "output")
        # Collect all lsmeans clauses: payload is raw text "lsmeans vars / opts;"
        lsmeans_vars: list[str] = []
        lsmeans_opts: dict = {}
        for kind, payload in proc.clauses:
            if kind == "lsmeans" and isinstance(payload, str):
                # Strip the leading "lsmeans" keyword and trailing semicolon
                body = re.sub(r"(?i)^\s*lsmeans\s+", "", payload).rstrip(";").strip()
                # Split on "/" to separate vars from options
                parts = body.split("/", 1)
                var_part = parts[0].strip()
                opt_part = parts[1] if len(parts) > 1 else ""
                lsmeans_vars.extend(
                    v.lower() for v in var_part.split() if re.match(r"^[A-Za-z_]\w*$", v)
                )
                if re.search(r"\bpdiff\b", opt_part, re.I):
                    lsmeans_opts["pdiff"] = True
                if re.search(r"\bstderr\b", opt_part, re.I):
                    lsmeans_opts["stderr"] = True
        dsname = self._resolve_ds(proc)
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        out_stats_lit = "None"
        out = None
        if output_clause and output_clause.get("out"):
            out = output_clause["out"]
            out_stats_lit = repr(self._output_stat_dict(output_clause))
        self.w(
            f"_scored = _r.proc_glm_fit(_df, {y!r}, {xs!r}, {class_vars!r}, "
            f"out_stats={out_stats_lit})"
        )
        if out:
            self._store_out(output_clause.get("out_raw"), out, "_scored")
        if lsmeans_vars:
            self.w(
                f"_r.proc_glm_lsmeans(_df, {y!r}, {xs!r}, {class_vars!r}, "
                f"{lsmeans_vars!r}, {lsmeans_opts!r})"
            )
        # MEANS clause: compute and display group means per listed CLASS var
        for kind, payload in proc.clauses:
            if kind != "means" or not isinstance(payload, str):
                continue
            body = re.sub(r"(?i)^\s*means\s+", "", payload).rstrip(";").strip()
            parts = body.split("/", 1)
            var_part = parts[0].strip()
            opt_part = parts[1].strip().lower() if len(parts) > 1 else ""
            means_vars = [v.strip().lower() for v in var_part.split() if v.strip()]
            want_tukey = bool(re.search(r"\btukey\b", opt_part))
            want_bon = bool(re.search(r"\bbon(ferroni)?\b", opt_part))
            want_dunnett = bool(re.search(r"\bdunnett\b", opt_part))
            if means_vars:
                self.w(
                    f"_r.proc_glm_means(_df, {y!r}, {xs!r}, {class_vars!r}, "
                    f"{means_vars!r}, tukey={want_tukey!r}, bon={want_bon!r}, "
                    f"dunnett={want_dunnett!r})"
                )

    def _gen_proc_phreg(self, proc: A.ProcStep):
        """PROC PHREG (Cox proportional hazards regression). The MODEL
        statement has a different shape from the ordinary `y = x1 x2`
        form shared by REG/LOGISTIC/GLM/ANOVA:

            MODEL timevar*censorvar(censorvalue) = x1 x2 ...;

        so this parses the raw MODEL clause text with its own regex
        rather than calling `_parse_model_stmt`. Scope cut: a single
        censor value (matching PROC LIFETEST's convention in this
        codebase, if present), no OUTPUT OUT=, no STRATA, no
        time-dependent covariates."""
        self._validate_proc_options(proc, ("data", "obs", "firstobs"), "PHREG")
        self._validate_proc_clauses(
            proc,
            ("model", "where"),
            "PHREG",
            "MODEL and WHERE",
        )
        model_clauses = [payload for kind, payload in proc.clauses if kind == "model"]
        if len(model_clauses) != 1 or not model_clauses[0]:
            if not model_clauses:
                raise CodegenError("PROC PHREG requires a MODEL statement")
            raise CodegenError("PROC PHREG supports only one MODEL statement")
        model_raw = model_clauses[0]
        self._reject_unsupported_model_options("PHREG", model_raw)

        m = re.match(
            r"^\s*([A-Za-z_]\w*)\s*\*\s*([A-Za-z_]\w*)\s*\(\s*([\d.]+)\s*\)\s*=\s*(.+)$",
            model_raw,
            re.S,
        )
        if not m:
            raise CodegenError(
                "PROC PHREG: MODEL statement must have the form "
                "'timevar*censorvar(censorvalue) = predictors' "
                f"(got: {model_raw!r})"
            )
        timevar = m.group(1).lower()
        censorvar = m.group(2).lower()
        censorvalue = float(m.group(3))
        rhs = m.group(4)
        # MODEL options were rejected above; keep this split for the clean
        # predictor text and as a defensive guard for future parser changes.
        rhs = rhs.split("/", 1)[0]
        xs = [tok.lower() for tok in re.split(r"[\s+]+", rhs.strip()) if tok and tok != "+"]
        if not xs:
            raise CodegenError("PROC PHREG: MODEL statement has no predictors")
        dsname = self._resolve_ds(proc)
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(
            f"_r.proc_phreg_fit(_df, {timevar!r}, {censorvar!r}, {censorvalue!r}, {xs!r})"
        )

    def _gen_proc_fastclus(self, proc: A.ProcStep):
        dsname = self._resolve_ds(proc)
        var_clause = self._clause(proc, "var")
        if not var_clause:
            raise CodegenError("PROC FASTCLUS requires a VAR statement")
        var_list = [n for n, _ in var_clause]
        k = int(proc.options.get("maxclusters", 2))
        output_clause = self._clause(proc, "output")
        out = None
        out_raw = None
        if output_clause and output_clause.get("out"):
            out = output_clause["out"]
            out_raw = output_clause.get("out_raw")
        elif isinstance(proc.options.get("out"), str):
            out = normalize_dsname(proc.options["out"])
            out_raw = proc.options["out"]
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(f"_clustered = _r.proc_fastclus_fit(_df, {var_list!r}, {k})")
        if out:
            self._store_out(out_raw, out, "_clustered")

    def _gen_proc_modeclus(self, proc: A.ProcStep):
        """PROC MODECLUS (density-based clustering via scikit-learn's
        DBSCAN, standing in for real SAS MODECLUS's own kernel-density
        mode-seeking algorithm -- see proc_modeclus_fit's docstring for
        the exact scope cut). VAR is required, but -- unlike CLUSTER,
        which needs at least 2 variables for pairwise distances to be
        meaningful -- a single variable is allowed here, since 1-D
        density-based clustering is still meaningful. R= (this
        compiler's own option name, mapped onto DBSCAN's eps=) and
        MIN_SAMPLES= (mapped onto DBSCAN's min_samples=) are optional
        PROC-statement options. OUTPUT OUT=/OUT= (same dual-form
        handling as FASTCLUS/PRINCOMP) gets the input rows plus a
        Cluster column."""
        dsname = self._resolve_ds(proc)
        var_clause = self._clause(proc, "var")
        if not var_clause:
            raise CodegenError("PROC MODECLUS requires a VAR statement")
        var_list = [n for n, _ in var_clause]
        r_raw = proc.options.get("r")
        eps = float(r_raw) if r_raw is not None else 0.5
        min_samples_raw = proc.options.get("min_samples")
        min_samples = int(min_samples_raw) if min_samples_raw is not None else 5
        output_clause = self._clause(proc, "output")
        out = None
        out_raw = None
        if output_clause and output_clause.get("out"):
            out = output_clause["out"]
            out_raw = output_clause.get("out_raw")
        elif isinstance(proc.options.get("out"), str):
            out = normalize_dsname(proc.options["out"])
            out_raw = proc.options["out"]
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(
            f"_clustered = _r.proc_modeclus_fit(_df, {var_list!r}, "
            f"eps={eps!r}, min_samples={min_samples!r})"
        )
        if out:
            self._store_out(out_raw, out, "_clustered")

    def _gen_proc_princomp(self, proc: A.ProcStep):
        dsname = self._resolve_ds(proc)
        var_clause = self._clause(proc, "var")
        if not var_clause:
            raise CodegenError("PROC PRINCOMP requires a VAR statement")
        var_list = [n for n, _ in var_clause]
        n_raw = proc.options.get("n")
        n = int(n_raw) if isinstance(n_raw, str) else None
        cov = bool(proc.options.get("cov"))
        std = bool(proc.options.get("std"))
        output_clause = self._clause(proc, "output")
        out = None
        out_raw = None
        if output_clause and output_clause.get("out"):
            out = output_clause["out"]
            out_raw = output_clause.get("out_raw")
        elif isinstance(proc.options.get("out"), str):
            out = normalize_dsname(proc.options["out"])
            out_raw = proc.options["out"]
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(f"_scored = _r.proc_princomp_fit(_df, {var_list!r}, n={n!r}, use_cov={cov!r}, std_scores={std!r})")
        if out:
            self._store_out(out_raw, out, "_scored")

    def _gen_proc_factor(self, proc: A.ProcStep):
        """PROC FACTOR (exploratory factor analysis via scikit-learn's
        FactorAnalysis). Mirrors _gen_proc_princomp's structure closely:
        VAR is required, N= (default: the Kaiser criterion -- see
        runtime.proc_factor_fit's docstring) picks the number of factors,
        and OUT= (PROC option or OUTPUT OUT=, same dual-form handling as
        PRINCOMP) gets the fit-subset rows plus Factor1..FactorN score
        columns."""
        dsname = self._resolve_ds(proc)
        var_clause = self._clause(proc, "var")
        if not var_clause:
            raise CodegenError("PROC FACTOR requires a VAR statement")
        var_list = [n for n, _ in var_clause]
        n_raw = proc.options.get("n")
        n = int(n_raw) if isinstance(n_raw, str) else None
        output_clause = self._clause(proc, "output")
        out = None
        out_raw = None
        if output_clause and output_clause.get("out"):
            out = output_clause["out"]
            out_raw = output_clause.get("out_raw")
        elif isinstance(proc.options.get("out"), str):
            out = normalize_dsname(proc.options["out"])
            out_raw = proc.options["out"]
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(f"_scored = _r.proc_factor_fit(_df, {var_list!r}, n={n!r})")
        if out:
            self._store_out(out_raw, out, "_scored")

    def _gen_proc_kde(self, proc: A.ProcStep):
        """PROC KDE (univariate kernel density estimation via scipy's
        gaussian_kde). VAR names exactly one numeric variable -- real SAS
        KDE also supports a BIVAR statement for two-variable joint density
        estimation, which is an explicit scope cut here, so more than one
        VAR variable (or no VAR statement at all) raises a clear compile
        error rather than being silently mishandled.

        OUT= is read as a plain PROC-statement option here (real SAS
        KDE's own OUT= option shape -- unlike PRINCOMP/PLS, real KDE has
        no OUTPUT OUT= statement, so there's no dual form to support; this
        mirrors only the `proc.options.get("out")` half of PRINCOMP/PLS's
        handling)."""
        dsname = self._resolve_ds(proc)
        var_clause = self._clause(proc, "var")
        if not var_clause or len(var_clause) != 1:
            raise CodegenError(
                "PROC KDE requires exactly one VAR variable "
                "(BIVAR two-variable joint density estimation is not supported)"
            )
        var = var_clause[0][0]
        out = None
        out_raw = None
        if isinstance(proc.options.get("out"), str):
            out = normalize_dsname(proc.options["out"])
            out_raw = proc.options["out"]
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(f"_kde_grid = _r.proc_kde_fit(_df, {var!r})")
        if out:
            self._store_out(out_raw, out, "_kde_grid")

    def _gen_proc_discrim(self, proc: A.ProcStep):
        """PROC DISCRIM (linear discriminant analysis / classification via
        scikit-learn's LinearDiscriminantAnalysis). CLASS names the single
        grouping/response variable (required -- real SAS DISCRIM also only
        ever accepts one CLASS variable, so this isn't even a scope cut),
        and VAR lists the predictors (required, mirroring
        PROC RANK/FASTCLUS's exact "requires a VAR statement" pattern).

        OUT= (PROC option or OUTPUT OUT=, handled the same dual-form way as
        PROC FASTCLUS/PRINCOMP) gets the fit-subset rows augmented with a
        predicted-class column (real SAS calls it `_INTO_`; used here for
        fidelity) and one posterior-probability column per distinct class
        level, named `prob_<level>` -- a documented naming choice of ours,
        not an attempt to replicate SAS's own naming convention for these.

        Like PROC FASTCLUS/PRINCOMP, the classification summary (resub-
        stitution confusion matrix + accuracy) is always printed, whether
        or not OUT= was given; only the returned/stored dataset is
        conditional on OUT= being present.

        Scope cuts (see runtime.proc_discrim_fit's docstring for the
        runtime-side detail): resubstitution (apparent) error rate only --
        no cross-validated error rate; no PRIORS=; no POOL=; no quadratic
        discriminant analysis (METHOD=)."""
        dsname = self._resolve_ds(proc)
        class_clause = self._clause(proc, "class")
        if not class_clause or len(class_clause) != 1:
            raise CodegenError(
                "PROC DISCRIM requires a CLASS statement with exactly one variable"
            )
        class_var = class_clause[0][0]
        var_clause = self._clause(proc, "var")
        if not var_clause:
            raise CodegenError("PROC DISCRIM requires a VAR statement")
        var_list = [n for n, _ in var_clause]
        output_clause = self._clause(proc, "output")
        out = None
        out_raw = None
        if output_clause and output_clause.get("out"):
            out = output_clause["out"]
            out_raw = output_clause.get("out_raw")
        elif isinstance(proc.options.get("out"), str):
            out = normalize_dsname(proc.options["out"])
            out_raw = proc.options["out"]
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(f"_classified = _r.proc_discrim_fit(_df, {class_var!r}, {var_list!r})")
        if out:
            self._store_out(out_raw, out, "_classified")

    @staticmethod
    def _candisc_name_list(raw, role: str) -> list[str]:
        """Parse the deliberately small CANDISC CLASS/VAR name grammar."""
        if isinstance(raw, list):
            names: list[str] = []
            for item in raw:
                if not isinstance(item, (tuple, list)) or len(item) != 2:
                    raise CodegenError(f"PROC CANDISC: malformed {role} statement")
                name, descending = item
                if descending:
                    raise CodegenError(
                        f"PROC CANDISC: {role} DESCENDING is not supported"
                    )
                name = str(name).strip().lower()
                if not re.fullmatch(r"[a-z_]\w*", name):
                    raise CodegenError(
                        f"PROC CANDISC: {role} accepts plain variable names only; "
                        f"got {name!r}"
                    )
                names.append(name)
            return names

        if not isinstance(raw, str) or not raw.strip():
            raise CodegenError(f"PROC CANDISC requires a nonempty {role} statement")
        text = raw.strip().rstrip(";").strip()
        if not text:
            raise CodegenError(f"PROC CANDISC requires a nonempty {role} statement")
        if "/" in text or "$" in text or any(ch in text for ch in "()=*+<>%"):
            raise CodegenError(
                f"PROC CANDISC: {role} accepts only plain numeric variable names"
            )
        if re.search(r"\bdescending\b", text, flags=re.IGNORECASE):
            raise CodegenError(
                f"PROC CANDISC: {role} DESCENDING is not supported"
            )
        tokens = [token for token in re.split(r"[\s,]+", text) if token]
        if not tokens:
            raise CodegenError(f"PROC CANDISC requires a nonempty {role} statement")

        names: list[str] = []
        range_name = re.compile(
            r"^([A-Za-z_][A-Za-z0-9_]*?)([0-9]+)-"
            r"([A-Za-z_][A-Za-z0-9_]*?)([0-9]+)$"
        )
        for token in tokens:
            expanded = None
            if "-" in token:
                match = range_name.fullmatch(token)
                if not match:
                    raise CodegenError(
                        f"PROC CANDISC: unsupported {role} name/range {token!r}; "
                        "use plain names or a simple range such as x1-x3"
                    )
                left_prefix, left_num, right_prefix, right_num = match.groups()
                if left_prefix.lower() != right_prefix.lower():
                    raise CodegenError(
                        f"PROC CANDISC: {role} range {token!r} must use one "
                        "common variable prefix"
                    )
                first, last = int(left_num), int(right_num)
                if first > last:
                    raise CodegenError(
                        f"PROC CANDISC: {role} range {token!r} is descending; "
                        "ranges must be increasing"
                    )
                width = len(left_num) if left_num.startswith("0") else 0
                expanded = [
                    f"{left_prefix}{number:0{width}d}" if width else
                    f"{left_prefix}{number}"
                    for number in range(first, last + 1)
                ]
            else:
                if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", token):
                    raise CodegenError(
                        f"PROC CANDISC: {role} accepts plain variable names only; "
                        f"got {token!r}"
                    )
                expanded = [token]
            names.extend(name.lower() for name in expanded)

        if len(set(names)) != len(names):
            raise CodegenError(f"PROC CANDISC: {role} statement contains a duplicate variable")
        return names

    @staticmethod
    def _candisc_priors(raw):
        """Parse the supported PRIORS statement forms.

        ``PRIORS EQUAL;`` and ``PRIORS class=value ...;`` are the SAS-style
        forms.  A whitespace/comma-separated numeric list is accepted as a
        small explicit compiler extension and is interpreted in deterministic
        class-level order; it is never guessed from the input frequencies.
        """
        if not isinstance(raw, str) or not raw.strip():
            raise CodegenError("PROC CANDISC: PRIORS statement must not be empty")
        text = raw.strip().rstrip(";").strip()
        if text.lower() == "equal":
            return "equal"

        number = r"[+-]?(?:(?:\d+(?:\.\d*)?)|(?:\.\d+))(?:[eE][+-]?\d+)?"
        label = (
            r"(?:'(?:''|[^'])*'|"
            + r'"(?: ""|[^"])*"'
            + r"|[A-Za-z_][A-Za-z0-9_.]*|"
            + number
            + r")"
        )
        assignment = re.compile(rf"(?P<label>{label})\s*=\s*(?P<value>{number})")
        result: dict[str, float] = {}
        pos = 0
        found_assignment = False
        while pos < len(text):
            while pos < len(text) and (text[pos].isspace() or text[pos] == ","):
                pos += 1
            if pos >= len(text):
                break
            match = assignment.match(text, pos)
            if not match:
                # A positional list is unambiguous only when every token is
                # numeric and no assignment was seen.
                if not found_assignment:
                    tokens = [part for part in re.split(r"[\s,]+", text) if part]
                    if tokens and all(re.fullmatch(number, part) for part in tokens):
                        try:
                            values = [float(part) for part in tokens]
                        except (TypeError, ValueError, OverflowError):
                            values = []
                        if values and all(math.isfinite(value) for value in values):
                            return values
                raise CodegenError(
                    f"PROC CANDISC: unsupported PRIORS syntax near {text[pos:]!r}; "
                    "use EQUAL or class=value assignments"
                )
            found_assignment = True
            label_text = match.group("label")
            if len(label_text) >= 2 and label_text[0] == label_text[-1] and label_text[0] in "'\"":
                quote = label_text[0]
                label_text = label_text[1:-1].replace(quote * 2, quote)
            key = str(label_text)
            if key in result:
                raise CodegenError(
                    f"PROC CANDISC: PRIORS assigns class {key!r} more than once"
                )
            try:
                value = float(match.group("value"))
            except (TypeError, ValueError, OverflowError):
                raise CodegenError(
                    f"PROC CANDISC: invalid PRIORS value {match.group('value')!r}"
                ) from None
            if not math.isfinite(value):
                raise CodegenError("PROC CANDISC: PRIORS values must be finite")
            result[key] = value
            pos = match.end()
            if pos < len(text) and not (text[pos].isspace() or text[pos] == ","):
                raise CodegenError(
                    f"PROC CANDISC: PRIORS assignments must be separated by "
                    "whitespace or commas"
                )
        if not result:
            raise CodegenError(
                "PROC CANDISC: PRIORS requires EQUAL, class=value assignments, "
                "or an explicit numeric prior list"
            )
        return result

    def _gen_proc_candisc(self, proc: A.ProcStep):
        """Generate the focused pooled-covariance PROC CANDISC classifier.

        The supported analysis surface is intentionally small: one CLASS
        variable, a plain numeric VAR list, optional DATA/WHERE/OBS/FIRSTOBS
        filtering, optional PRIORS, and OUT= (either as a PROC option or an
        OUTPUT OUT= statement).  Every other SAS CANDISC statement/option is
        rejected before code generation rather than being silently ignored.
        """
        allowed_clauses = {"class", "var", "priors", "output", "where"}
        for kind, _payload in proc.clauses:
            if kind in allowed_clauses:
                continue
            if kind in {"by", "freq", "weight", "testclass", "testdata", "testout"}:
                raise CodegenError(
                    f"PROC CANDISC: {kind.upper()} is not supported; this focused "
                    "classifier fits one pooled-covariance LDA to DATA= rows"
                )
            if kind == "unsupported":
                raise CodegenError(
                    "PROC CANDISC received unsupported CLASS/VAR/PRIORS syntax; "
                    "use plain variable names and the documented PRIORS forms"
                )
            raise CodegenError(
                f"PROC CANDISC: {kind.upper()} statement is not supported; "
                "supported statements are CLASS, VAR, PRIORS, OUTPUT, and WHERE"
            )
        for statement in ("class", "var", "priors", "output", "where"):
            count = sum(kind == statement for kind, _payload in proc.clauses)
            if count > 1:
                raise CodegenError(
                    f"PROC CANDISC: specify at most one {statement.upper()} statement"
                )

        class_clause = self._clause(proc, "class")
        if class_clause is None:
            raise CodegenError("PROC CANDISC requires a CLASS statement")
        class_names = self._candisc_name_list(class_clause, "CLASS")
        if len(class_names) != 1:
            raise CodegenError(
                "PROC CANDISC requires a CLASS statement with exactly one variable"
            )
        class_var = class_names[0]

        var_clause = self._clause(proc, "var")
        if var_clause is None:
            raise CodegenError("PROC CANDISC requires a VAR statement")
        var_names = self._candisc_name_list(var_clause, "VAR")
        if not var_names:
            raise CodegenError("PROC CANDISC requires at least one VAR variable")
        if class_var in var_names:
            raise CodegenError(
                "PROC CANDISC: the CLASS variable cannot also be a VAR predictor"
            )

        allowed_options = {
            "data", "out", "obs", "firstobs", "_data_where", "_data_options",
            "_extra", "_duplicate_options",
        }
        for key, value in proc.options.items():
            if key not in allowed_options:
                if key == "priors":
                    raise CodegenError(
                        "PROC CANDISC: use a PRIORS statement (PRIORS EQUAL; or "
                        "PRIORS class=value ...;); PRIORS= is not a PROC option"
                    )
                raise CodegenError(
                    f"PROC CANDISC: unsupported PROC option {key.upper()}"
                    + (f"={value!r}" if value is not True else "")
                    + "; supported options are DATA=, OUT=, OBS=, and FIRSTOBS="
                )
        if proc.options.get("_extra"):
            raise CodegenError(
                "PROC CANDISC received unsupported or malformed PROC option "
                f"token(s): {proc.options['_extra']!r}"
            )
        if proc.options.get("_duplicate_options"):
            duplicates = ", ".join(
                sorted({str(key).upper() for key in proc.options["_duplicate_options"]})
            )
            raise CodegenError(
                f"PROC CANDISC: option(s) may be specified only once: {duplicates}"
            )
        if proc.options.get("_data_options"):
            names = ", ".join(
                sorted(str(key).upper() for key in proc.options["_data_options"])
            )
            raise CodegenError(
                "PROC CANDISC: DATA= options support only WHERE=, OBS=, and "
                f"FIRSTOBS=; unsupported option(s): {names}"
            )
        if "data" in proc.options and proc.options["data"] is not None:
            data_value = proc.options["data"]
            if not isinstance(data_value, str) or not data_value.strip() or data_value.strip() == ";":
                raise CodegenError("PROC CANDISC: DATA= requires a dataset name")
        for option_name in ("obs", "firstobs"):
            if option_name not in proc.options:
                continue
            raw = proc.options[option_name]
            if isinstance(raw, bool):
                raise CodegenError(
                    f"PROC CANDISC: {option_name.upper()}= requires a positive integer"
                )
            try:
                numeric = float(raw)
            except (TypeError, ValueError, OverflowError):
                raise CodegenError(
                    f"PROC CANDISC: {option_name.upper()}= must be a positive integer"
                ) from None
            if not math.isfinite(numeric) or numeric < 1 or numeric != int(numeric):
                raise CodegenError(
                    f"PROC CANDISC: {option_name.upper()}= must be a positive integer"
                )
            proc.options[option_name] = int(numeric)

        priors_clause = self._clause(proc, "priors")
        priors = (
            self._candisc_priors(priors_clause)
            if priors_clause is not None
            else None
        )
        output_clause = self._clause(proc, "output")
        out = None
        out_raw = None
        if output_clause is not None:
            if not isinstance(output_clause, dict):
                raise CodegenError("PROC CANDISC: malformed OUTPUT statement")
            if output_clause.get("unsupported_tokens"):
                tokens = ", ".join(
                    str(token).upper() for token in output_clause["unsupported_tokens"]
                )
                raise CodegenError(
                    f"PROC CANDISC: unsupported OUTPUT statistic/token(s): {tokens}; "
                    "use OUTPUT OUT=<dataset> only"
                )
            if output_clause.get("stats"):
                stats = ", ".join(
                    str(item[0]).upper() for item in output_clause["stats"]
                )
                raise CodegenError(
                    f"PROC CANDISC: OUTPUT statistics are not supported ({stats}); "
                    "use OUTPUT OUT=<dataset> only"
                )
            if not output_clause.get("out"):
                raise CodegenError("PROC CANDISC: OUTPUT requires OUT=<dataset>")
            out = output_clause["out"]
            out_raw = output_clause.get("out_raw")
        elif "out" in proc.options:
            out_raw = proc.options["out"]
            if not isinstance(out_raw, str) or not out_raw.strip():
                raise CodegenError("PROC CANDISC: OUT= requires a dataset name")
            out = normalize_dsname(out_raw)
        if output_clause is not None and proc.options.get("out") is not None:
            raise CodegenError(
                "PROC CANDISC accepts OUTPUT OUT= or the PROC-level OUT= alias, not both"
            )
        if out_raw is not None and (
            not isinstance(out_raw, str)
            or not re.fullmatch(
                r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)?", out_raw.strip()
            )
        ):
            raise CodegenError(
                f"PROC CANDISC: invalid OUT= dataset name {out_raw!r}"
            )

        dsname = self._resolve_ds(proc)
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        data_where = proc.options.get("_data_where")
        if data_where is not None:
            self.w(
                "_df = _r.apply_ds_opts(_df, where=(lambda row: "
                f"_r.truthy({self.gen_expr(data_where, varmap='row')})))"
            )
        self._gen_proc_filters(proc)
        self.w(
            f"_candisc_scored = _r.proc_candisc_fit(_df, {class_var!r}, "
            f"{var_names!r}, priors={priors!r})"
        )
        if out is not None:
            self._store_out(out_raw, out, "_candisc_scored")

    def _gen_proc_stepdisc(self, proc: A.ProcStep):
        """PROC STEPDISC (stepwise discriminant variable selection via
        Wilks' Lambda, computed directly from group/overall scatter
        matrices with numpy/pandas -- no scikit-learn model object
        involved, unlike PROC DISCRIM's LDA). `CLASS groupvar;` names
        the single grouping variable (required, mirroring PROC DISCRIM's
        own CLASS requirement) and `VAR var1 var2 ...;` lists the
        candidate numeric predictors to select among (required, and at
        least 2 candidates, for selection to be meaningful).

        Only forward selection is implemented (real SAS STEPDISC's
        default METHOD=STEPWISE also considers removing already-entered
        variables, and METHOD=BACKWARD starts full and removes -- both
        out of scope, mirroring PROC REG's own SELECTION=STEPWISE scope
        cut); an explicit `METHOD=BACKWARD` or `METHOD=STEPWISE`
        PROC-statement option raises a clear compile error naming the
        unsupported method, the same style as PROC REG's SELECTION=
        validation.

        No `OUT=`: real SAS STEPDISC has no canonical "scored dataset"
        output the way DISCRIM does -- STEPDISC's job is variable
        *selection*, not classification/scoring -- so this compiler
        simply reports the selected variable list through the printed
        report (see runtime.proc_stepdisc_fit's docstring for the
        selection-algorithm/stopping-rule detail). A documented scope
        cut, not an oversight."""
        dsname = self._resolve_ds(proc)
        class_clause = self._clause(proc, "class")
        if not class_clause or len(class_clause) != 1:
            raise CodegenError(
                "PROC STEPDISC requires a CLASS statement with exactly one variable"
            )
        class_var = class_clause[0][0]
        var_clause = self._clause(proc, "var")
        if not var_clause:
            raise CodegenError("PROC STEPDISC requires a VAR statement")
        var_list = [n for n, _ in var_clause]
        if len(var_list) < 2:
            raise CodegenError(
                "PROC STEPDISC requires at least 2 candidate variables in "
                "the VAR statement"
            )
        method = proc.options.get("method")
        method = method.lower() if isinstance(method, str) else None
        if method in ("backward", "stepwise"):
            raise CodegenError(
                f"PROC STEPDISC: METHOD={method.upper()} is not supported; "
                "only forward selection (the default) is implemented"
            )
        if method not in (None, "forward"):
            raise CodegenError(
                f"PROC STEPDISC: unsupported METHOD={method.upper()}; "
                "only forward selection (the default) is implemented"
            )
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(f"_r.proc_stepdisc_fit(_df, {class_var!r}, {var_list!r})")

    def _gen_proc_cancorr(self, proc: A.ProcStep):
        """PROC CANCORR (canonical correlation analysis via scikit-learn's
        `cross_decomposition.CCA`). `VAR` names one set of numeric
        variables and `WITH` names the other (both required -- real SAS
        CANCORR also requires both to define the two variable sets between
        which canonical correlations are found). `VAR`/`WITH` are parsed
        via the same generic statement-clause path PRINCOMP's `VAR`/PROC
        TTEST's `WITH`(-shaped) statements already use -- no parser changes
        needed.

        `n_components = min(len(var_list), len(with_list))`, matching real
        SAS CANCORR's own default. `OUT=`/`OUTPUT OUT=` (PROC option or
        OUTPUT statement, same dual-form handling as PRINCOMP/FACTOR/PLS/
        DISCRIM) gets the fit-subset rows augmented with VAR-side
        `Can1..CanN` and WITH-side `With1..WithN` canonical variate score
        columns.  Both score sets are taken from the same CCA fit, preserving
        the existing VAR-side scores and keeping corresponding variates
        paired; canonical variate signs remain the fit's sign convention.

        Scope cuts (see runtime.proc_cancorr_fit's docstring for the
        runtime-side detail): no significance testing (no Wilks' Lambda /
        approximate F tests -- only the canonical correlation coefficients
        themselves are printed)."""
        dsname = self._resolve_ds(proc)
        var_clause = self._clause(proc, "var")
        if not var_clause:
            raise CodegenError("PROC CANCORR requires a VAR statement")
        with_clause = self._clause(proc, "with")
        if not with_clause:
            raise CodegenError("PROC CANCORR requires a WITH statement")
        var_list = [n for n, _ in var_clause]
        with_list = [n for n, _ in with_clause]
        output_clause = self._clause(proc, "output")
        out = None
        out_raw = None
        if output_clause and output_clause.get("out"):
            out = output_clause["out"]
            out_raw = output_clause.get("out_raw")
        elif isinstance(proc.options.get("out"), str):
            out = normalize_dsname(proc.options["out"])
            out_raw = proc.options["out"]
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(f"_scored = _r.proc_cancorr_fit(_df, {var_list!r}, {with_list!r})")
        if out:
            self._store_out(out_raw, out, "_scored")

    def _gen_proc_mds(self, proc: A.ProcStep):
        """PROC MDS (multidimensional scaling via scikit-learn's
        `manifold.MDS`). `VAR` names the numeric columns to embed
        (required, mirroring PRINCOMP/FACTOR's own "requires a VAR
        statement" pattern) -- at least 2 variables, since pairwise
        distances between fewer than 2 dimensions aren't meaningful.

        `DIMENSION=k` (PROC-statement option) sets the number of output
        embedding dimensions; omitted, it defaults to 2, matching real SAS
        MDS's own default. That's the only tuning option supported --
        see runtime.proc_mds_fit's docstring for the full list of scope
        cuts versus real SAS MDS's much richer input-data-type/LEVEL=
        options.

        `OUT=`/`OUTPUT OUT=` (PROC option or OUTPUT statement, same
        dual-form handling as PRINCOMP/FACTOR/CANCORR) gets the fit-subset
        rows (missing VAR values dropped) augmented with 1-based
        `Dim1..DimK` embedding-coordinate columns -- real SAS MDS's own
        naming convention for these."""
        dsname = self._resolve_ds(proc)
        var_clause = self._clause(proc, "var")
        if not var_clause:
            raise CodegenError("PROC MDS requires a VAR statement")
        var_list = [n for n, _ in var_clause]
        dim_raw = proc.options.get("dimension")
        k = int(dim_raw) if isinstance(dim_raw, str) else 2
        output_clause = self._clause(proc, "output")
        out = None
        out_raw = None
        if output_clause and output_clause.get("out"):
            out = output_clause["out"]
            out_raw = output_clause.get("out_raw")
        elif isinstance(proc.options.get("out"), str):
            out = normalize_dsname(proc.options["out"])
            out_raw = proc.options["out"]
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(f"_scored = _r.proc_mds_fit(_df, {var_list!r}, k={k!r})")
        if out:
            self._store_out(out_raw, out, "_scored")

    def _gen_proc_corresp(self, proc: A.ProcStep):
        """PROC CORRESP (simple correspondence analysis via SVD). `TABLES
        rowvar, colvar;` (required, comma-separated -- reuses the same
        generic raw-text `tables` clause PROC FREQ's own `TABLES` statement
        parses, just split on ',' here instead of FREQ's '*'-separated
        request list) names exactly the two categorical variables to cross;
        naming anything other than exactly two is a compile error, since
        multiple correspondence analysis (MCA, 3+ variables) is out of
        scope -- see runtime.proc_corresp_fit's docstring for the rest of
        the scope cuts.

        `DIMENSION=k` (PROC-statement option, default 2, matching how PROC
        MDS-shaped `DIMENSION=` options in this compiler default) picks how
        many dimensions to retain. `OUT=` (PROC-statement option only, no
        `OUTPUT OUT=` form -- real SAS CORRESP's own `OUT=` is a
        PROC-statement option too) gets the stacked row/column coordinate
        dataset `proc_corresp_fit` returns."""
        dsname = self._resolve_ds(proc)
        tables_raw = self._clause(proc, "tables")
        if not tables_raw:
            raise CodegenError("PROC CORRESP requires a TABLES statement")
        table_vars = [v.strip() for v in tables_raw.split(",") if v.strip()]
        if len(table_vars) != 2:
            raise CodegenError(
                "PROC CORRESP requires a TABLES statement naming exactly "
                "two variables (rowvar, colvar); multiple correspondence "
                f"analysis (3+ variables) is not supported, got {table_vars!r}"
            )
        row_var, col_var = table_vars
        dim_raw = proc.options.get("dimension")
        dimension = int(dim_raw) if isinstance(dim_raw, str) else 2
        out = normalize_dsname(proc.options["out"]) if isinstance(proc.options.get("out"), str) else None
        out_raw = proc.options.get("out") if isinstance(proc.options.get("out"), str) else None
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(
            f"_scored = _r.proc_corresp_fit(_df, {row_var!r}, {col_var!r}, "
            f"dimension={dimension!r})"
        )
        if out:
            self._store_out(out_raw, out, "_scored")

    def _gen_proc_glmselect(self, proc: A.ProcStep):
        """PROC GLMSELECT (regularized linear model selection via
        scikit-learn's LassoCV/ElasticNetCV) -- a natural sibling of PROC
        REG's own `SELECTION=` machinery, swapping REG's greedy p-value-
        threshold stepwise search (BACKWARD/FORWARD) for regularization-
        based selection: predictors are driven to an exactly-zero
        coefficient by an L1 penalty whose strength is chosen via cross-
        validation, rather than being added/dropped one at a time by a
        significance test. Same plain-numeric `MODEL y = x1 x2 ...;`
        baseline as REG (no CLASS statement).

        `SELECTION=` is detected from the MODEL clause's raw `/`-suffix
        text exactly like REG's own VIF/SELECTION= options.
        `SELECTION=LASSO` (the default, omitted == real SAS GLMSELECT's
        own default) fits LassoCV; `SELECTION=ELASTICNET` fits
        ElasticNetCV instead. Every other SELECTION= value real SAS
        GLMSELECT supports (FORWARD/BACKWARD/STEPWISE/LAR/RIDGE/...) is a
        deliberate scope cut and raises a compile error, mirroring REG's
        own SELECTION=STEPWISE scope-cut error, rather than being
        approximated.

        OUTPUT OUT= P=/R= mirrors REG exactly, via the same generic
        _output_stat_dict/_store_out machinery."""
        dsname = self._resolve_ds(proc)
        model_raw = self._clause(proc, "model")
        if not model_raw:
            raise CodegenError("PROC GLMSELECT requires a MODEL statement")
        y, xs = self._parse_model_stmt(model_raw)
        model_opts = model_raw.split("/", 1)[1] if "/" in model_raw else ""
        selection_m = re.search(r"(?i)\bselection\s*=\s*(\w+)", model_opts)
        selection = selection_m.group(1).lower() if selection_m else "lasso"
        if selection not in ("lasso", "elasticnet", "ridge"):
            raise CodegenError(
                f"PROC GLMSELECT: unsupported SELECTION={selection.upper()}; "
                "only SELECTION=LASSO (the default), SELECTION=ELASTICNET, "
                "and SELECTION=RIDGE are supported"
            )
        outest_raw = proc.options.get("outest")
        outest_ds = normalize_dsname(str(outest_raw)) if outest_raw else None
        nfolds_raw = proc.options.get("nfolds") or proc.options.get("cvmethod")
        nfolds = int(nfolds_raw) if nfolds_raw is not None else None
        output_clause = self._clause(proc, "output")
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        out_stats_lit = "None"
        out = None
        if output_clause and output_clause.get("out"):
            out = output_clause["out"]
            out_stats_lit = repr(self._output_stat_dict(output_clause))
        if nfolds is not None:
            if outest_ds:
                self.w(
                    f"_scored, _est = _r.proc_glmselect_cv(_df, {y!r}, {xs!r}, "
                    f"selection={selection!r}, nfolds={nfolds!r}, "
                    f"out_stats={out_stats_lit}, outest=True)"
                )
                self._store_out(str(outest_raw), outest_ds, "_est")
            else:
                self.w(
                    f"_scored = _r.proc_glmselect_cv(_df, {y!r}, {xs!r}, "
                    f"selection={selection!r}, nfolds={nfolds!r}, "
                    f"out_stats={out_stats_lit})"
                )
        elif outest_ds:
            self.w(
                f"_scored, _est = _r.proc_glmselect_fit(_df, {y!r}, {xs!r}, "
                f"selection={selection!r}, out_stats={out_stats_lit}, outest=True)"
            )
            self._store_out(str(outest_raw), outest_ds, "_est")
        else:
            self.w(
                f"_scored = _r.proc_glmselect_fit(_df, {y!r}, {xs!r}, "
                f"selection={selection!r}, out_stats={out_stats_lit})"
            )
        if out:
            self._store_out(output_clause.get("out_raw"), out, "_scored")

    def _gen_proc_mianalyze(self, proc: A.ProcStep):
        """PROC MIANALYZE (combining multiple-imputation analysis results
        via Rubin's rules). Unlike every other PROC here, `DATA=` does not
        hold individual observations to fit a model on -- each row is one
        imputation's already-fit point estimate/standard-error pair for
        every named parameter, wide-format: `MODELEFFECTS var1 var2 ...;`
        names the point-estimate columns and a parallel `STDERR se1 se2
        ...;` names the corresponding standard-error columns, in the same
        order (validated to have equal counts here; the runtime side pools
        each column pair across the DATA= dataset's rows -- one row per
        imputation). Both statements are parsed via the same generic
        statement-clause path VAR/WITH/CLASS/etc. already use (`parser.py`
        now recognizes `modeleffects`/`stderr` there too).

        Scope cuts (see runtime.proc_mianalyze_report's docstring for the
        runtime-side detail): only this wide-format MODELEFFECTS/STDERR
        column-pair input form is supported -- real SAS MIANALYZE's `COVB`
        (covariance-matrix) input and direct combination of raw multiply-
        imputed datasets are out of scope, as are missing-data-pattern
        diagnostics; the classic ("old") Rubin's-rules degrees-of-freedom
        formula is used, not SAS's own default small-sample adjustment."""
        dsname = self._resolve_ds(proc)
        effects_clause = self._clause(proc, "modeleffects")
        if not effects_clause:
            raise CodegenError("PROC MIANALYZE requires a MODELEFFECTS statement")
        stderr_clause = self._clause(proc, "stderr")
        if not stderr_clause:
            raise CodegenError("PROC MIANALYZE requires a STDERR statement")
        effect_cols = [n for n, _ in effects_clause]
        stderr_cols = [n for n, _ in stderr_clause]
        if len(effect_cols) != len(stderr_cols):
            raise CodegenError(
                "PROC MIANALYZE: MODELEFFECTS and STDERR must name the same "
                f"number of columns ({len(effect_cols)} vs {len(stderr_cols)})"
            )
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(
            f"_mianalyze = _r.proc_mianalyze_report(_df, {effect_cols!r}, "
            f"{stderr_cols!r})"
        )
        out_raw = proc.options.get("out")
        if isinstance(out_raw, str):
            out = normalize_dsname(out_raw)
            self._store_out(out_raw, out, "_mianalyze")

    def _gen_proc_fmm(self, proc: A.ProcStep):
        """PROC FMM (finite mixture models). Real SAS FMM is a general
        finite-mixture-of-regression-models procedure: a `MODEL response =
        predictors / K=n DIST=...;` statement fits a mixture of regression
        models (with a choice of response distribution family) per
        component. None of that regression-mixture generality is
        implemented here -- this is a deliberate, large, and explicitly
        documented scope cut. Instead, this PROC fits a plain Gaussian
        mixture *density* model on the `VAR` columns directly via
        scikit-learn's `mixture.GaussianMixture` -- conceptually closer to
        FASTCLUS's k-means clustering with soft (probabilistic) rather
        than hard cluster assignments than to real SAS FMM's own
        regression-mixture modeling.

        `VAR var1 var2 ...;` is required (at least one variable -- unlike
        CLUSTER/MDS, which need pairwise distances between at least two
        variables to be meaningful, a mixture of univariate Gaussians is
        already a meaningful model with a single variable).

        `K=n` (a PROC-statement option, matching real SAS FMM's own K=
        component-count option name on its MODEL statement -- applied
        here as a simple PROC-statement option since there's no MODEL
        statement) sets the number of mixture components; defaults to 2
        when omitted. Real SAS FMM has no single universal default the
        way FASTCLUS's MAXCLUSTERS=2 does -- this default of 2 is this
        compiler's own choice, not a reproduction of SAS's behavior. Only
        a fixed component count is supported: no automatic component-
        count selection via information criteria, which real SAS FMM can
        do.

        OUTPUT OUT=/OUT= (PROC option or OUTPUT statement, same dual-form
        handling as FASTCLUS/MODECLUS/PRINCOMP) gets the fit-subset rows
        augmented with a 1-based hard `Cluster` column (the most likely
        component per row, via `GaussianMixture.predict` -- the same
        discrete-assignment convention FASTCLUS/MODECLUS already use)
        plus per-component posterior probability columns `Prob1..ProbK`
        (via `GaussianMixture.predict_proba`) -- this soft-clustering
        information is this compiler's own added value/column-naming
        choice, not a literal SAS FMM OUTPUT convention."""
        dsname = self._resolve_ds(proc)
        var_clause = self._clause(proc, "var")
        if not var_clause:
            raise CodegenError("PROC FMM requires a VAR statement")
        var_list = [n for n, _ in var_clause]
        k_raw = proc.options.get("k")
        k = int(k_raw) if k_raw is not None else 2
        output_clause = self._clause(proc, "output")
        out = None
        out_raw = None
        if output_clause and output_clause.get("out"):
            out = output_clause["out"]
            out_raw = output_clause.get("out_raw")
        elif isinstance(proc.options.get("out"), str):
            out = normalize_dsname(proc.options["out"])
            out_raw = proc.options["out"]
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(f"_fmm_out = _r.proc_fmm_fit(_df, {var_list!r}, {k!r})")
        if out:
            self._store_out(out_raw, out, "_fmm_out")

    def _gen_proc_anom(self, proc: A.ProcStep):
        """PROC ANOM (Analysis of Means): a one-way `CLASS groupvar; VAR
        var;` comparison -- both statements required, exactly one variable
        each -- of each group's mean of VAR against the grand mean, using
        Bonferroni-corrected t-based decision limits computed by
        runtime.proc_anom_fit (see its docstring for the full rationale;
        this is a documented conservative approximation to real SAS
        ANOM's exact studentized-maximum-modulus-based decision limits).

        An `ALPHA=` PROC-statement option sets the overall significance
        level (default 0.05, matching real SAS ANOM's own default);
        `alpha_adj = ALPHA / (2*k)` (the Bonferroni correction across the
        k simultaneous group-mean comparisons) is computed at runtime,
        inside proc_anom_fit, once k is known.

        `OUT="path.png"` PROC-statement option (same convention PROC
        SGPLOT already uses) names the output chart file; omitted, it
        defaults to an auto-numbered `anom_N.png`, mirroring SGPLOT's own
        `sgplot_N.png` default-filename convention.

        Only this single CLASS/single VAR one-way means comparison is
        supported -- real SAS ANOM's other chart types (e.g. for
        proportions/counts) are out of scope."""
        dsname = self._resolve_ds(proc)
        class_clause = self._clause(proc, "class")
        if not class_clause or len(class_clause) != 1:
            raise CodegenError(
                "PROC ANOM requires a CLASS statement with exactly one variable"
            )
        class_var = class_clause[0][0]
        var_clause = self._clause(proc, "var")
        if not var_clause or len(var_clause) != 1:
            raise CodegenError(
                "PROC ANOM requires a VAR statement with exactly one variable"
            )
        y = var_clause[0][0]
        alpha = float(proc.options.get("alpha", 0.05))
        self.anom_counter += 1
        out_path = proc.options.get("out")
        if not isinstance(out_path, str):
            out_path = f"anom_{self.anom_counter}.png"
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(
            f"_r.proc_anom_fit(_df, {y!r}, {class_var!r}, alpha={alpha!r}, "
            f"out_path={out_path!r})"
        )

    def _gen_proc_mi(self, proc: A.ProcStep):
        """PROC MI (multiple imputation of missing values via stochastic
        linear-regression imputation). The companion generator to PROC
        MIANALYZE (which instead *combines* already-computed
        per-imputation results, e.g. from PROC REG fits on each of PROC
        MI's own output copies -- see `_gen_proc_mianalyze`'s docstring);
        the two are conceptually a pair but otherwise unrelated in
        implementation.

        `VAR var1 var2 ...;` (required -- real SAS MI's own statement,
        parsed via the same generic statement-clause path VAR/BY/CLASS/
        etc. already use, no parser changes needed) names the numeric
        columns to impute. `NIMPUTE=` (PROC-statement option, real SAS
        MI's own option name) is the number of imputed copies to
        generate, defaulting to `5` -- real SAS MI's own default. `SEED=`
        seeds the imputation's randomness, the same reproducible-vs-
        random convention `_gen_proc_surveyselect` already uses (default
        `None`: a fresh random seed each run).

        `OUT=` (PROC-statement option, real SAS MI's own option name) is
        required here -- unlike PROC MIANALYZE (a print-only PROC where
        the printed pooled-estimates table already is the useful output,
        so OUT= is optional there), PROC MI's entire purpose is producing
        the imputed dataset, so without OUT= there would be no way to use
        it; mirrors `_gen_proc_surveyselect`'s own hard OUT= requirement
        for the same reason (its whole purpose is producing a sampled
        dataset).

        See runtime.proc_mi_impute's docstring for the imputation-method
        detail and full list of scope cuts (only simple stochastic
        linear-regression imputation; no MCMC/FCS/monotone-pattern/
        propensity-score methods; no categorical/classification VAR
        columns; no missing-data-pattern diagnostics beyond a simple
        per-column N-missing/N-observed/percent-missing summary; each
        column's imputation model is fit independently in one pass, not
        via iterative chained-equations/Gibbs-sampling refinement)."""
        dsname = self._resolve_ds(proc)
        out_raw = proc.options.get("out") if isinstance(proc.options.get("out"), str) else None
        if not out_raw:
            raise CodegenError("PROC MI requires OUT=")
        out = normalize_dsname(out_raw)

        var_clause = self._clause(proc, "var")
        if not var_clause:
            raise CodegenError("PROC MI requires a VAR statement")
        var_list = [n for n, _ in var_clause]

        nimpute_opt = proc.options.get("nimpute")
        nimpute = int(float(nimpute_opt)) if nimpute_opt is not None else 5

        seed_opt = proc.options.get("seed")
        seed_val = int(float(seed_opt)) if seed_opt is not None else None

        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(
            f"_df = _r.proc_mi_impute(_df, {var_list!r}, nimpute={nimpute!r}, "
            f"seed={seed_val!r})"
        )
        self._store_out(out_raw, out, "_df")

    def _gen_proc_hpsplit(self, proc: A.ProcStep):
        """PROC HPSPLIT (decision tree classification via scikit-learn's
        DecisionTreeClassifier). CLASS names the single categorical
        response variable (required -- mirrors PROC DISCRIM's CLASS
        groupvar requirement); MODEL target = x1 x2 ...; (the shared
        MODEL syntax, parsed via _parse_model_stmt like REG/GLM/PLS)
        names the response again on its left-hand side -- it must match
        the CLASS variable -- and the numeric predictors on its
        right-hand side. Predictors are treated as plain numeric only, no
        dummy-encoding of categorical predictors (matching REG's
        plain-numeric baseline; a deliberate scope cut versus
        GLM/LOGISTIC's CLASS-driven predictor dummy-encoding, which
        doesn't apply here since trees split numeric thresholds
        natively).

        MAXDEPTH=n (PROC-statement option) sets the fitted tree's
        max_depth; omitted, it passes straight through to scikit-learn's
        own default (None, unlimited depth), matching real SAS HPSPLIT's
        own default of unlimited depth up to its stopping criteria.

        OUTPUT OUT=/OUT= (dual-form, same handling as PROC DISCRIM/
        FASTCLUS/PRINCOMP/PLS) gets the fit-subset rows augmented with a
        predicted-class column named `_INTO_` (mirroring PROC DISCRIM's
        own naming choice for the same kind of column, not necessarily
        real SAS HPSPLIT's own output variable naming).

        Like PROC DISCRIM, the classification summary (resubstitution
        confusion matrix + accuracy) plus a feature-importance table are
        always printed, whether or not OUT= was given.

        Scope cuts (see runtime.proc_hpsplit_fit's docstring for the
        runtime-side detail): classification only (a CLASS statement is
        required; real SAS HPSPLIT also supports regression trees, out of
        scope here -- omitting CLASS raises a compile error rather than
        silently doing something else); resubstitution error rate only,
        no cross-validated pruning / PRUNE= (matching PROC DISCRIM's own
        scope cut); MAXDEPTH= is the only supported tuning option (no
        MAXBRANCH=, MINLEAFSIZE=, SPLITCRIT=, ...); no CODE=/RULES=
        scoring-code export; no tree-plot/ODS graphics output (that's
        this compiler's separate SGPLOT-based plotting infrastructure,
        out of scope for this integration)."""
        dsname = self._resolve_ds(proc)
        class_clause = self._clause(proc, "class")
        model_raw = self._clause(proc, "model")
        if not model_raw:
            raise CodegenError("PROC HPSPLIT requires a MODEL statement")
        y, xs = self._parse_model_stmt(model_raw)
        if class_clause:
            if len(class_clause) != 1:
                raise CodegenError(
                    "PROC HPSPLIT requires a CLASS statement with exactly one variable"
                )
            class_var = class_clause[0][0]
            if y != class_var:
                raise CodegenError(
                    f"PROC HPSPLIT: MODEL response {y!r} must match the CLASS "
                    f"variable {class_var!r}"
                )
            mode = "classification"
        else:
            class_var = y
            mode = "regression"
        maxdepth_raw = proc.options.get("maxdepth")
        max_depth = int(maxdepth_raw) if isinstance(maxdepth_raw, str) else None
        minnodes_raw = proc.options.get("minnodes")
        minnodes = int(minnodes_raw) if isinstance(minnodes_raw, str) else None
        minleafsize_raw = proc.options.get("minleafsize")
        minleafsize = int(minleafsize_raw) if isinstance(minleafsize_raw, str) else None
        criterion_raw = proc.options.get("criterion") or proc.options.get("splitcrit")
        criterion = str(criterion_raw).lower() if criterion_raw else None
        # PRUNING=COSTCOMPLEXITY ALPHA= for cost-complexity pruning (ccp_alpha)
        prune_raw = proc.options.get("pruning") or proc.options.get("prune")
        ccp_alpha = 0.0
        if prune_raw and str(prune_raw).lower() in ("costcomplexity", "cc"):
            alpha_raw = proc.options.get("alpha")
            if alpha_raw is not None:
                try:
                    ccp_alpha = float(alpha_raw)
                except (TypeError, ValueError):
                    raise CodegenError("PROC HPSPLIT ALPHA= requires a numeric value")
        output_clause = self._clause(proc, "output")
        out = None
        out_raw = None
        if output_clause and output_clause.get("out"):
            out = output_clause["out"]
            out_raw = output_clause.get("out_raw")
        elif isinstance(proc.options.get("out"), str):
            out = normalize_dsname(proc.options["out"])
            out_raw = proc.options["out"]
        outvarimp_raw = proc.options.get("outvarimp")
        outvarimp_ds = normalize_dsname(str(outvarimp_raw)) if outvarimp_raw else None
        cv_raw = proc.options.get("crossvalidate") or proc.options.get("cv")
        crossvalidate = int(cv_raw) if cv_raw is not None else 0
        scoredata_raw = proc.options.get("scoredata")
        scoredata_ds = normalize_dsname(str(scoredata_raw)) if scoredata_raw else None
        scoreout_raw = proc.options.get("scoreout")
        scoreout_ds = normalize_dsname(str(scoreout_raw)) if scoreout_raw else None
        # STORE statement: STORE OUT=item_name; (saves model for PROC PLM)
        store_clause = self._clause(proc, "store")
        store_item = None
        if store_clause:
            store_text = str(store_clause).rstrip(";")
            sm = re.search(r"\bout\s*=\s*(\w+)", store_text, re.I) or \
                 re.search(r"(\w+)", store_text)
            store_item = sm.group(1) if sm else None
        elif proc.options.get("store"):
            store_item = str(proc.options["store"]).strip("'\"")
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        if scoredata_ds:
            self.w(f"_score_src = _r.get_proc_df(_DS, {scoredata_ds!r})")
            self.w(
                f"_classified = _r.proc_hpsplit_score(_df, _score_src, {class_var!r}, {xs!r}, "
                f"max_depth={max_depth!r}, mode={mode!r}, minnodes={minnodes!r}, "
                f"minleafsize={minleafsize!r}, criterion={criterion!r}, "
                f"ccp_alpha={ccp_alpha!r})"
            )
            self._store_out(str(scoreout_raw or scoredata_raw),
                            scoreout_ds or scoredata_ds, "_classified")
        elif outvarimp_ds:
            self.w(
                f"_classified, _varimp = _r.proc_hpsplit_fit(_df, {class_var!r}, {xs!r}, "
                f"max_depth={max_depth!r}, mode={mode!r}, minnodes={minnodes!r}, "
                f"minleafsize={minleafsize!r}, criterion={criterion!r}, "
                f"ccp_alpha={ccp_alpha!r}, outvarimp=True, crossvalidate={crossvalidate!r}, "
                f"store={store_item!r})"
            )
            self._store_out(str(outvarimp_raw), outvarimp_ds, "_varimp")
        else:
            self.w(
                f"_classified = _r.proc_hpsplit_fit(_df, {class_var!r}, {xs!r}, "
                f"max_depth={max_depth!r}, mode={mode!r}, minnodes={minnodes!r}, "
                f"minleafsize={minleafsize!r}, criterion={criterion!r}, "
                f"ccp_alpha={ccp_alpha!r}, crossvalidate={crossvalidate!r}, "
                f"store={store_item!r})"
            )
        if out:
            self._store_out(out_raw, out, "_classified")

    def _gen_proc_hpforest(self, proc: A.ProcStep):
        """PROC HPFOREST (random forest classification via scikit-learn's
        RandomForestClassifier). Structurally almost identical to PROC
        HPSPLIT (its direct template) -- an ensemble of trees rather
        than a single tree. CLASS names the single categorical response
        variable (required -- mirrors PROC DISCRIM/HPSPLIT's CLASS
        groupvar requirement); MODEL target = x1 x2 ...; (the shared
        MODEL syntax, parsed via _parse_model_stmt like REG/GLM/PLS/
        HPSPLIT) names the response again on its left-hand side -- it
        must match the CLASS variable -- and the numeric predictors on
        its right-hand side. Predictors are treated as plain numeric
        only, no dummy-encoding of categorical predictors (matching
        HPSPLIT's own plain-numeric baseline; trees split numeric
        thresholds natively so this isn't a real limitation).

        NTREES=n (PROC-statement option) sets the number of trees in the
        forest (n_estimators); omitted, it passes straight through to
        scikit-learn's own default (100), matching this compiler's
        "let scikit-learn's default stand in for the real SAS default"
        philosophy used elsewhere (e.g. HPSPLIT's MAXDEPTH=). MAXDEPTH=n
        sets each tree's max_depth, identical in meaning to HPSPLIT's
        own MAXDEPTH=; omitted, it passes straight through to scikit-
        learn's own default (None, unlimited depth).

        OUTPUT OUT=/OUT= (dual-form, same handling as PROC HPSPLIT/
        DISCRIM/FASTCLUS/PRINCOMP/PLS) gets the fit-subset rows
        augmented with a predicted-class column named `_INTO_`
        (mirroring HPSPLIT's own naming choice for the same kind of
        column, not necessarily real SAS HPFOREST's own output variable
        naming).

        Like PROC HPSPLIT, the classification summary (resubstitution
        confusion matrix + accuracy) plus a feature-importance table
        (averaged across all trees in the forest, via scikit-learn's
        native `.feature_importances_` on the fitted
        RandomForestClassifier) are always printed, whether or not OUT=
        was given.

        Scope cuts (see runtime.proc_hpforest_fit's docstring for the
        runtime-side detail): classification only (a CLASS statement is
        required; real SAS HPFOREST also supports regression forests,
        out of scope here -- omitting CLASS raises a compile error
        rather than silently doing something else); resubstitution
        error rate only, no out-of-bag (OOB) error estimate and no
        cross-validation (matching PROC HPSPLIT/DISCRIM's own scope
        cut); MAXDEPTH=/NTREES= are the only supported tuning options
        (no MTRY=, VOTE=, LEAFSIZE=, ...); no CODE=/scoring-code export;
        no tree-plot/ODS graphics output (this compiler's separate
        SGPLOT-based plotting infrastructure, out of scope for this
        integration). A fixed random_state is used internally for
        reproducibility -- a random forest is otherwise nondeterministic
        (unlike a single unconstrained decision tree, which HPSPLIT fits
        deterministically in most cases), so this compiler pins it so
        that compiled output is deterministic across runs."""
        dsname = self._resolve_ds(proc)
        class_clause = self._clause(proc, "class")
        model_raw = self._clause(proc, "model")
        if not model_raw:
            raise CodegenError("PROC HPFOREST requires a MODEL statement")
        y, xs = self._parse_model_stmt(model_raw)
        if class_clause:
            if len(class_clause) != 1:
                raise CodegenError(
                    "PROC HPFOREST requires a CLASS statement with exactly one variable"
                )
            class_var = class_clause[0][0]
            if y != class_var:
                raise CodegenError(
                    f"PROC HPFOREST: MODEL response {y!r} must match the CLASS "
                    f"variable {class_var!r}"
                )
            mode = "classification"
        else:
            class_var = y
            mode = "regression"
        maxdepth_raw = proc.options.get("maxdepth")
        max_depth = int(maxdepth_raw) if isinstance(maxdepth_raw, str) else None
        ntrees_raw = proc.options.get("ntrees") or proc.options.get("maxtrees")
        n_estimators = int(ntrees_raw) if isinstance(ntrees_raw, str) else None
        vars_to_try_raw = proc.options.get("vars_to_try") or proc.options.get("mtry")
        vars_to_try = int(vars_to_try_raw) if isinstance(vars_to_try_raw, str) else None
        leafsize_raw = proc.options.get("leafsize") or proc.options.get("minleafsize")
        leafsize = int(leafsize_raw) if isinstance(leafsize_raw, str) else None
        oob_raw = proc.options.get("oob")
        oob = str(oob_raw).upper() not in ("0", "NO", "FALSE") if oob_raw else False
        output_clause = self._clause(proc, "output")
        out = None
        out_raw = None
        if output_clause and output_clause.get("out"):
            out = output_clause["out"]
            out_raw = output_clause.get("out_raw")
        elif isinstance(proc.options.get("out"), str):
            out = normalize_dsname(proc.options["out"])
            out_raw = proc.options["out"]
        outvarimp_raw = proc.options.get("outvarimp")
        outvarimp_ds = normalize_dsname(str(outvarimp_raw)) if outvarimp_raw else None
        cv_raw = proc.options.get("crossvalidate") or proc.options.get("cv")
        crossvalidate = int(cv_raw) if cv_raw is not None else 0
        scoredata_raw = proc.options.get("scoredata")
        scoredata_ds = normalize_dsname(str(scoredata_raw)) if scoredata_raw else None
        scoreout_raw = proc.options.get("scoreout")
        scoreout_ds = normalize_dsname(str(scoreout_raw)) if scoreout_raw else None
        # STORE OUT=item — save fitted model for PROC PLM
        store_clause = self._clause(proc, "store")
        store_item = None
        if store_clause:
            store_text = str(store_clause).rstrip(";")
            sm = re.search(r"\bout\s*=\s*(\w+)", store_text, re.I) or \
                 re.search(r"(\w+)", store_text)
            store_item = sm.group(1) if sm else None
        elif proc.options.get("store"):
            store_item = str(proc.options["store"]).strip("'\"")
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        if scoredata_ds:
            self.w(f"_score_src = _r.get_proc_df(_DS, {scoredata_ds!r})")
            self.w(
                f"_classified = _r.proc_hpforest_score(_df, _score_src, {class_var!r}, {xs!r}, "
                f"max_depth={max_depth!r}, n_estimators={n_estimators!r}, mode={mode!r}, "
                f"vars_to_try={vars_to_try!r}, leafsize={leafsize!r})"
            )
            self._store_out(str(scoreout_raw or scoredata_raw),
                            scoreout_ds or scoredata_ds, "_classified")
        elif outvarimp_ds:
            self.w(
                f"_classified, _varimp = _r.proc_hpforest_fit(_df, {class_var!r}, {xs!r}, "
                f"max_depth={max_depth!r}, n_estimators={n_estimators!r}, mode={mode!r}, "
                f"vars_to_try={vars_to_try!r}, leafsize={leafsize!r}, oob={oob!r}, "
                f"outvarimp=True, crossvalidate={crossvalidate!r}, store={store_item!r})"
            )
            self._store_out(str(outvarimp_raw), outvarimp_ds, "_varimp")
        else:
            self.w(
                f"_classified = _r.proc_hpforest_fit(_df, {class_var!r}, {xs!r}, "
                f"max_depth={max_depth!r}, n_estimators={n_estimators!r}, mode={mode!r}, "
                f"vars_to_try={vars_to_try!r}, leafsize={leafsize!r}, oob={oob!r}, "
                f"crossvalidate={crossvalidate!r}, store={store_item!r})"
            )
        if out:
            self._store_out(out_raw, out, "_classified")

    def _gen_proc_hpneural(self, proc: A.ProcStep):
        """PROC HPNEURAL (feedforward neural network classification via
        scikit-learn's MLPClassifier). Structurally close to
        _gen_proc_hpsplit: CLASS names the single required categorical
        response variable (required, mirroring PROC DISCRIM's own
        "requires a CLASS statement" scope cut) and the shared
        MODEL target = x1 x2 ...; syntax (parsed via _parse_model_stmt
        like REG/GLM/HPSPLIT) names the response again on its left-hand
        side -- it must match the CLASS variable, same check HPSPLIT
        already does -- and the numeric predictors on its right-hand
        side.

        HIDDEN=n (PROC-statement option) sets the single hidden layer's
        unit count (hidden_layer_sizes=(n,)); omitted, it defaults to 10
        -- this compiler's own default, not a reproduction of any real
        SAS HPNEURAL default (real SAS HPNEURAL's own HIDDEN statement
        supports several layers with per-layer options; this compiler
        only supports one layer sized by a single PROC-statement option).

        OUTPUT OUT=/OUT= (dual-form, same handling as PROC DISCRIM/
        HPSPLIT) gets the fit-subset rows augmented with a predicted-
        class column named `_INTO_` (mirroring PROC DISCRIM/HPSPLIT's
        own naming choice for the same kind of column).

        Like PROC DISCRIM/HPSPLIT, the classification summary
        (resubstitution confusion matrix + accuracy) plus a network
        architecture summary are always printed, whether or not OUT= was
        given.

        Scope cuts (see runtime.proc_hpneural_fit's docstring for the
        runtime-side detail): classification only (a CLASS statement is
        required, matching HPSPLIT's own scope cut -- real SAS HPNEURAL
        also supports regression, out of scope here); only a single
        hidden layer via HIDDEN=n is supported (real SAS HPNEURAL's own
        multi-layer HIDDEN statement and its rich per-layer ACT=/COMBINE=
        options are out of scope); no TRAIN/SCORE-statement-driven
        separate train/score datasets -- like DISCRIM/HPSPLIT, this PROC
        fits and reports resubstitution performance on the same DATA=
        dataset; activation function and solver are scikit-learn's own
        MLPClassifier defaults (relu activation, adam solver), not
        exposed as tunable options; no early stopping / validation-set-
        based training control."""
        dsname = self._resolve_ds(proc)

        # Support both real SAS HPNEURAL syntax (INPUT/TARGET statements)
        # and the compiler's own CLASS/MODEL syntax.
        input_clauses = [(k, v) for k, v in proc.clauses if k == "input"]
        target_raw = self._clause(proc, "target")
        class_clause = self._clause(proc, "class")
        model_raw = self._clause(proc, "model")

        mode = "classification"
        if input_clauses or target_raw is not None:
            # Real SAS HPNEURAL: INPUT var1 var2 /LEVEL=INT; TARGET var /LEVEL=NOM|INT;
            if target_raw is None:
                raise CodegenError("PROC HPNEURAL requires a TARGET statement")
            target_text = str(target_raw).rstrip(";").strip()
            target_parts_full = target_text.split()
            if target_parts_full and target_parts_full[0].lower() == "target":
                target_parts_full = target_parts_full[1:]
            # Detect LEVEL=INT on target → regression mode
            level_part = "/".join(target_text.split("/")[1:])
            if re.search(r"\blevel\s*=\s*int\b", level_part, re.I):
                mode = "regression"
            target_parts = target_text.split("/")[0].strip().split()
            if target_parts and target_parts[0].lower() == "target":
                target_parts = target_parts[1:]
            if not target_parts:
                raise CodegenError("PROC HPNEURAL TARGET statement has no variable")
            class_var = target_parts[0].lower()
            xs = []
            for _, inp_raw in input_clauses:
                inp_text = str(inp_raw).rstrip(";").split("/")[0].strip()
                inp_parts = inp_text.split()
                if inp_parts and inp_parts[0].lower() == "input":
                    inp_parts = inp_parts[1:]
                xs.extend(v.lower() for v in inp_parts if v)
        elif model_raw is not None:
            y, xs = self._parse_model_stmt(model_raw)
            if class_clause is not None:
                # CLASS/MODEL syntax (classification)
                if len(class_clause) != 1:
                    raise CodegenError(
                        "PROC HPNEURAL requires a CLASS statement with exactly one variable"
                    )
                class_var = class_clause[0][0]
                if y != class_var:
                    raise CodegenError(
                        f"PROC HPNEURAL: MODEL response {y!r} must match the CLASS "
                        f"variable {class_var!r}"
                    )
            else:
                # MODEL without CLASS → regression
                class_var = y
                mode = "regression"
        else:
            raise CodegenError(
                "PROC HPNEURAL requires a MODEL or TARGET statement"
            )

        # Collect all HIDDEN statements (multi-layer: each contributes one entry).
        # The parser stores repeated statements; collect them all.
        hidden_stmts = [v for k, v in proc.clauses if k == "hidden"]
        if hidden_stmts:
            hidden_list = []
            for hs in hidden_stmts:
                m = re.search(r"\b(\d+)\b", str(hs))
                hidden_list.append(int(m.group(1)) if m else 10)
            hidden = hidden_list[0] if len(hidden_list) == 1 else hidden_list
        else:
            hidden_raw_opt = proc.options.get("hidden")
            if isinstance(hidden_raw_opt, str) and " " in hidden_raw_opt.strip():
                # Space-separated list of hidden layer sizes: "10 5" → [10, 5]
                hidden = [int(v) for v in hidden_raw_opt.split()]
            elif hidden_raw_opt is not None:
                hidden = int(hidden_raw_opt)
            else:
                # Check ARCHITECTURE statement: ARCHITECTURE hidden=10 5;
                arch_clause = self._clause(proc, "architecture")
                if arch_clause:
                    arch_text = str(arch_clause).rstrip(";").strip()
                    hm = re.search(r"\bhidden\s*=\s*([\d\s]+)", arch_text, re.I)
                    if hm:
                        hidden = [int(v) for v in hm.group(1).split()]
                    else:
                        hidden = 10
                else:
                    hidden = 10

        # PARTITION FRACTION(TRAIN=n) for train/test split
        train_frac = None
        partition_raw = self._clause(proc, "partition")
        if partition_raw:
            m = re.search(r"train\s*=\s*([0-9]*\.?[0-9]+)", str(partition_raw), re.I)
            if m:
                train_frac = float(m.group(1))

        # Score/output dataset: SCORE OUT=ds; or OUTPUT OUT=ds;
        out = None
        out_raw = None
        score_clause = self._clause(proc, "score")
        if score_clause:
            m = re.search(
                r"out\s*=\s*([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)?)",
                str(score_clause), re.I,
            )
            if m:
                out_raw = m.group(1)
                out = normalize_dsname(out_raw)
        if out is None:
            output_clause = self._clause(proc, "output")
            if output_clause and output_clause.get("out"):
                out = output_clause["out"]
                out_raw = output_clause.get("out_raw")
            elif isinstance(proc.options.get("out"), str):
                out = normalize_dsname(proc.options["out"])
                out_raw = proc.options["out"]

        # TRAIN statement: LEARNINGRATE=, MAXITER=, SOLVER=
        train_clause = self._clause(proc, "train")
        learning_rate = None
        nn_maxiter = None
        solver = None
        activation = None
        weight_decay = None
        if train_clause:
            ts = str(train_clause)
            m = re.search(r"\blearningrate\s*=\s*([0-9]*\.?[0-9]+)", ts, re.I)
            if m:
                learning_rate = float(m.group(1))
            m = re.search(r"\bmaxiter\s*=\s*(\d+)", ts, re.I)
            if m:
                nn_maxiter = int(m.group(1))
            m = re.search(r"\bsolver\s*=\s*(\w+)", ts, re.I)
            if m:
                solver = m.group(1).lower()
            m = re.search(r"\bweightdecay\s*=\s*([0-9]*\.?[0-9]+(?:e[+-]?\d+)?)", ts, re.I)
            if m:
                weight_decay = float(m.group(1))
        # PROC-level ACTIVATION= (global default for hidden layers)
        act_raw = proc.options.get("activation") or proc.options.get("act")
        if act_raw:
            activation = str(act_raw).lower()

        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(
            f"_classified = _r.proc_hpneural_fit(_df, {class_var!r}, {xs!r}, "
            f"hidden={hidden!r}, train_frac={train_frac!r}, mode={mode!r}, "
            f"learning_rate={learning_rate!r}, maxiter={nn_maxiter!r}, "
            f"solver={solver!r}, activation={activation!r}, "
            f"weight_decay={weight_decay!r})"
        )
        if out:
            self._store_out(out_raw, out, "_classified")

    def _gen_proc_cluster(self, proc: A.ProcStep):
        """Agglomerative/hierarchical clustering (scipy). Print-only, like
        PROC TTEST/ANOVA/NPAR1WAY -- no OUT=-like dataset here (real PROC
        CLUSTER's equivalent is the OUTTREE= tree-structure dataset, which
        is out of scope; see proc_cluster_report's docstring)."""
        dsname = self._resolve_ds(proc)
        var_clause = self._clause(proc, "var")
        if not var_clause:
            raise CodegenError("PROC CLUSTER requires a VAR statement")
        var_list = [n for n, _ in var_clause]
        method = str(proc.options.get("method", "average")).lower()
        if method not in _CLUSTER_METHODS:
            raise CodegenError(
                f"PROC CLUSTER: unrecognized METHOD= {method!r}; supported "
                f"methods are {sorted(_CLUSTER_METHODS)!r}"
            )
        id_clause = self._clause(proc, "id")
        id_var = id_clause[0][0] if id_clause else None
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(
            f"_r.proc_cluster_report(_df, {var_list!r}, {method!r}, id_var={id_var!r})"
        )

    def _gen_proc_varclus(self, proc: A.ProcStep):
        """PROC VARCLUS (variable clustering via hierarchical clustering on
        correlation distance -- see runtime.proc_varclus_fit's docstring
        for the full algorithmic detail and documented scope cut versus
        real SAS VARCLUS's own divisive/eigenvalue algorithm). `VAR`
        names the numeric variables to cluster (required, same "requires
        a VAR statement" pattern as CLUSTER/FASTCLUS/PRINCOMP) -- at
        least 2 variables, since clustering variables needs at least a
        pair to compute a correlation between.

        `MAXCLUSTERS=n` (PROC-statement option, same name/handling as
        FASTCLUS's own) sets the number of variable clusters to cut the
        dendrogram into; defaults to 2 when omitted, matching FASTCLUS's
        own MAXCLUSTERS default.

        `OUTPUT OUT=`/`OUT=` (PROC option or OUTPUT statement, same
        dual-form handling as FASTCLUS/PRINCOMP) gets a small dataset
        with one row per VAR variable: the variable name and its
        assigned 1-based cluster number."""
        dsname = self._resolve_ds(proc)
        var_clause = self._clause(proc, "var")
        if not var_clause:
            raise CodegenError("PROC VARCLUS requires a VAR statement")
        var_list = [n for n, _ in var_clause]
        if len(var_list) < 2:
            raise CodegenError("PROC VARCLUS requires at least 2 VAR variables")
        k = int(proc.options.get("maxclusters", 2))
        output_clause = self._clause(proc, "output")
        out = None
        out_raw = None
        if output_clause and output_clause.get("out"):
            out = output_clause["out"]
            out_raw = output_clause.get("out_raw")
        elif isinstance(proc.options.get("out"), str):
            out = normalize_dsname(proc.options["out"])
            out_raw = proc.options["out"]
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(f"_clustered = _r.proc_varclus_fit(_df, {var_list!r}, {k})")
        if out:
            self._store_out(out_raw, out, "_clustered")

    def _gen_proc_hpclus(self, proc: A.ProcStep):
        """PROC HPCLUS — high-performance k-means clustering.

        MAXCLUSTERS=n (default 2) sets k. VAR statement names numeric
        columns (required). MAXITER=n controls max KMeans iterations.
        IMPUTE statement triggers mean imputation of missing values.
        OUTPUT OUT=/OUT= gets fit rows with a CLUSTER column (1-based).
        """
        dsname = self._resolve_ds(proc)
        var_clause = self._clause(proc, "var")
        if not var_clause:
            raise CodegenError("PROC HPCLUS requires a VAR statement")
        var_list = [n for n, _ in var_clause]
        k_raw = proc.options.get("maxclusters")
        k = int(k_raw) if isinstance(k_raw, str) else 2
        maxiter_raw = proc.options.get("maxiter")
        max_iter = int(maxiter_raw) if isinstance(maxiter_raw, str) else 300
        impute_clause = self._clause(proc, "impute")
        impute = impute_clause is not None or bool(proc.options.get("impute"))
        output_clause = self._clause(proc, "output")
        out = None
        out_raw = None
        if output_clause and output_clause.get("out"):
            out = output_clause["out"]
            out_raw = output_clause.get("out_raw")
        elif isinstance(proc.options.get("out"), str):
            out = normalize_dsname(proc.options["out"])
            out_raw = proc.options["out"]
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(
            f"_clustered = _r.proc_hpclus_fit(_df, {var_list!r}, k={k}, "
            f"max_iter={max_iter}, impute={impute!r})"
        )
        if out:
            self._store_out(out_raw, out, "_clustered")

    def _gen_proc_hplogistic(self, proc: A.ProcStep):
        """PROC HPLOGISTIC — high-performance logistic regression.

        Syntax:
          proc hplogistic data=ds;
            class y;              /* names the response variable */
            model y = x1 x2;     /* or INPUT/TARGET form */
            selection method=stepwise; /* optional selection statement */
            output out=scored p=p_y;   /* probability column */
          run;

        Options (proc-level):
          EVENT='value'      event class (default: highest numeric level)
          SELECTION=method   STEPWISE|FORWARD|BACKWARD (proc option or SELECTION stmt)
          SLENTRY=<v>        entry significance (default 0.05)
          SLSTAY=<v>         stay significance (default 0.05)

        OUTPUT statement: OUT= dataset, P=<colname> renames the P_<event> column.
        """
        dsname = self._resolve_ds(proc)
        class_clause = self._clause(proc, "class")
        model_raw = self._clause(proc, "model")

        if not model_raw:
            raise CodegenError("PROC HPLOGISTIC requires a MODEL statement")
        y, xs = self._parse_model_stmt(model_raw)

        # CLASS var must match MODEL response (like HPSPLIT)
        if class_clause:
            if len(class_clause) != 1:
                raise CodegenError(
                    "PROC HPLOGISTIC CLASS statement must name exactly one variable"
                )
            class_var = class_clause[0][0]
            if y != class_var:
                raise CodegenError(
                    f"PROC HPLOGISTIC: MODEL response {y!r} must match CLASS variable {class_var!r}"
                )
        else:
            class_var = y

        # Event specification
        event_raw = proc.options.get("event")
        event = str(event_raw).strip("'\"") if event_raw else None

        # Variable selection — from SELECTION statement or proc option
        sel_clause = self._clause(proc, "selection")
        if sel_clause:
            sel_text = str(sel_clause).rstrip(";").strip()
            m = re.search(r"\bmethod\s*=\s*(\w+)", sel_text, re.I)
            selection = m.group(1).lower() if m else None
        else:
            sel_raw = proc.options.get("selection")
            selection = str(sel_raw).lower() if sel_raw else None

        slentry_raw = proc.options.get("slentry")
        slentry = float(slentry_raw) if slentry_raw is not None else 0.05
        slstay_raw = proc.options.get("slstay")
        slstay = float(slstay_raw) if slstay_raw is not None else 0.05

        # OUTPUT statement
        output_clause = self._clause(proc, "output")
        out = None
        out_raw = None
        out_pred_col = None
        if output_clause:
            if hasattr(output_clause, "get"):
                if output_clause.get("out"):
                    out = output_clause["out"]
                    out_raw = output_clause.get("out_raw")
                # p=<colname> is stored as stats=[('p', None, [colname]), ...]
                for stat_name, _fmt, stat_cols in (output_clause.get("stats") or []):
                    if str(stat_name).lower() == "p" and stat_cols:
                        out_pred_col = str(stat_cols[0]).lower()
                        break
            else:
                # raw string form: parse p=<name>
                m = re.search(r"\bp\s*=\s*(\w+)", str(output_clause), re.I)
                if m:
                    out_pred_col = m.group(1).lower()
        elif isinstance(proc.options.get("out"), str):
            out = normalize_dsname(proc.options["out"])
            out_raw = proc.options["out"]

        # ODDSRATIO statement — presence triggers OR table in output
        oddsratio_clause = self._clause(proc, "oddsratio")
        oddsratio = oddsratio_clause is not None or bool(proc.options.get("oddsratio"))

        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(
            f"_scored = _r.proc_hplogistic_fit(_df, {class_var!r}, {xs!r}, "
            f"selection={selection!r}, slentry={slentry!r}, slstay={slstay!r}, "
            f"event={event!r}, out_pred_col={out_pred_col!r}, oddsratio={oddsratio!r})"
        )
        if out:
            self._store_out(out_raw, out, "_scored")

    def _gen_proc_hpreg(self, proc: A.ProcStep):
        """PROC HPREG — high-performance linear regression.

        Identical to PROC REG in syntax and output except for the header.
        Uses the same MODEL slash options (SELECTION=, SLENTRY=, SLSTAY=,
        VIF, CLPARM, COVB) and OUTPUT statement as PROC REG.
        """
        self._validate_proc_options(proc, ("data", "obs", "firstobs"), "HPREG")
        model_clauses = [payload for kind, payload in proc.clauses if kind == "model"]
        if not model_clauses:
            raise CodegenError("PROC HPREG requires a MODEL statement")
        model_raw = model_clauses[0]
        y, xs = self._parse_model_stmt(model_raw)
        model_opts = model_raw.split("/", 1)[1] if "/" in model_raw else ""
        want_vif = bool(re.search(r"(?i)\bvif\b", model_opts))
        want_clparm = bool(re.search(r"(?i)\bclparm\b", model_opts))
        want_covb = bool(re.search(r"(?i)\bcovb\b", model_opts))
        selection_m = re.search(r"(?i)\bselection\s*=\s*(\w+)", model_opts)
        selection = selection_m.group(1).lower() if selection_m else None
        if selection not in (None, "backward", "forward", "stepwise"):
            raise CodegenError(
                f"PROC HPREG: unsupported SELECTION={selection.upper()!r}; "
                "use BACKWARD, FORWARD, or STEPWISE"
            )
        slstay_m = re.search(r"(?i)\bslstay\s*=\s*([\d.]+)", model_opts)
        slstay = float(slstay_m.group(1)) if slstay_m else 0.05
        slentry_m = re.search(r"(?i)\bslentry\s*=\s*([\d.]+)", model_opts)
        slentry = float(slentry_m.group(1)) if slentry_m else 0.05
        output_clause = self._clause(proc, "output")
        dsname = self._resolve_ds(proc)
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        out_stats_lit = "None"
        out = None
        if output_clause and output_clause.get("out"):
            out = output_clause["out"]
            out_stats_lit = repr(self._output_stat_dict(output_clause))
        self.w(
            f"_scored = _r.proc_hpreg_fit(_df, {y!r}, {xs!r}, "
            f"out_stats={out_stats_lit}, vif={want_vif!r}, clparm={want_clparm!r}, "
            f"covb={want_covb!r}, selection={selection!r}, "
            f"slstay={slstay!r}, slentry={slentry!r})"
        )
        if out:
            self._store_out(output_clause.get("out_raw"), out, "_scored")

    def _gen_proc_svmachine(self, proc: A.ProcStep):
        """PROC SVMACHINE — Support Vector Machine (sklearn SVC/SVR).

        Syntax mirrors PROC HPSPLIT/HPFOREST:
          proc svmachine data=ds;
            class grp;                   /* classification; omit for regression */
            input x1 x2 / level=int;     /* or: model y = x1 x2; */
            target grp / level=nom;      /* or CLASS/MODEL form */
          run;

        Options (proc-level):
          KERNEL=LINEAR|RBF|POLY|SIGMOID  (default RBF)
          C=<value>                        cost/regularisation (default 1.0)
          GAMMA=<value>                    RBF/poly gamma (default 'scale')
          DEGREE=<n>                       poly kernel degree (default 3)
          EPSILON=<value>                  SVR insensitive zone (default 0.1)
          COEF0=<value>                    poly/sigmoid independent term
        """
        dsname = self._resolve_ds(proc)
        input_clauses = [(k, v) for k, v in proc.clauses if k == "input"]
        target_raw = self._clause(proc, "target")
        class_clause = self._clause(proc, "class")
        model_raw = self._clause(proc, "model")

        mode = "classification"
        if input_clauses or target_raw is not None:
            if target_raw is None:
                raise CodegenError("PROC SVMACHINE requires a TARGET statement")
            target_text = str(target_raw).rstrip(";").strip()
            level_part = "/".join(target_text.split("/")[1:])
            if re.search(r"\blevel\s*=\s*int\b", level_part, re.I):
                mode = "regression"
            target_parts = target_text.split("/")[0].strip().split()
            if target_parts and target_parts[0].lower() == "target":
                target_parts = target_parts[1:]
            if not target_parts:
                raise CodegenError("PROC SVMACHINE TARGET statement has no variable")
            class_var = target_parts[0].lower()
            xs = []
            for _, inp_raw in input_clauses:
                inp_text = str(inp_raw).rstrip(";").split("/")[0].strip()
                inp_parts = inp_text.split()
                if inp_parts and inp_parts[0].lower() == "input":
                    inp_parts = inp_parts[1:]
                xs.extend(v.lower() for v in inp_parts if v)
        elif model_raw is not None:
            y, xs = self._parse_model_stmt(model_raw)
            if class_clause is not None:
                if len(class_clause) != 1:
                    raise CodegenError(
                        "PROC SVMACHINE requires a CLASS statement with exactly one variable"
                    )
                class_var = class_clause[0][0]
                if y != class_var:
                    raise CodegenError(
                        f"PROC SVMACHINE: MODEL response {y!r} must match CLASS variable {class_var!r}"
                    )
            else:
                class_var = y
                mode = "regression"
        else:
            raise CodegenError("PROC SVMACHINE requires a MODEL or TARGET statement")

        kernel = str(proc.options.get("kernel", "rbf")).lower()
        c_raw = proc.options.get("c")
        c = float(c_raw) if c_raw is not None else 1.0
        gamma_raw = proc.options.get("gamma")
        gamma = float(gamma_raw) if gamma_raw is not None and re.match(r"[0-9.]", str(gamma_raw)) else "scale"
        degree_raw = proc.options.get("degree")
        degree = int(degree_raw) if degree_raw is not None else 3
        epsilon_raw = proc.options.get("epsilon")
        epsilon = float(epsilon_raw) if epsilon_raw is not None else 0.1
        coef0_raw = proc.options.get("coef0")
        coef0 = float(coef0_raw) if coef0_raw is not None else 0.0

        output_clause = self._clause(proc, "output")
        out = None
        out_raw = None
        if output_clause and output_clause.get("out"):
            out = output_clause["out"]
            out_raw = output_clause.get("out_raw")
        elif isinstance(proc.options.get("out"), str):
            out = normalize_dsname(proc.options["out"])
            out_raw = proc.options["out"]

        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(
            f"_scored = _r.proc_svmachine_fit(_df, {class_var!r}, {xs!r}, "
            f"mode={mode!r}, kernel={kernel!r}, c={c!r}, gamma={gamma!r}, "
            f"degree={degree!r}, epsilon={epsilon!r}, coef0={coef0!r})"
        )
        if out:
            self._store_out(out_raw, out, "_scored")

    def _gen_proc_gradboost(self, proc: A.ProcStep):
        """PROC GRADBOOST — Gradient Boosting (sklearn GradientBoostingClassifier/Regressor).

        Syntax mirrors PROC HPFOREST:
          proc gradboost data=ds;
            class grp;
            model grp = x1 x2;         /* or INPUT/TARGET real-SAS form */
          run;

        Options (proc-level):
          NTREES=<n>      number of boosting rounds (default 100)
          MAXDEPTH=<n>    max depth per tree (default 3)
          LEARNINGRATE=<v> shrinkage / eta (default 0.1)
          SUBSAMPLE=<v>   row sub-sampling fraction (default 1.0)
          MAXFEATURES=<n> columns per tree (default None = all)
          LOSS=<name>     loss function (classification: log_loss|exponential;
                          regression: squared_error|absolute_error|huber)
        """
        dsname = self._resolve_ds(proc)
        input_clauses = [(k, v) for k, v in proc.clauses if k == "input"]
        target_raw = self._clause(proc, "target")
        class_clause = self._clause(proc, "class")
        model_raw = self._clause(proc, "model")

        mode = "classification"
        if input_clauses or target_raw is not None:
            if target_raw is None:
                raise CodegenError("PROC GRADBOOST requires a TARGET statement")
            target_text = str(target_raw).rstrip(";").strip()
            level_part = "/".join(target_text.split("/")[1:])
            if re.search(r"\blevel\s*=\s*int\b", level_part, re.I):
                mode = "regression"
            target_parts = target_text.split("/")[0].strip().split()
            if target_parts and target_parts[0].lower() == "target":
                target_parts = target_parts[1:]
            if not target_parts:
                raise CodegenError("PROC GRADBOOST TARGET statement has no variable")
            class_var = target_parts[0].lower()
            xs = []
            for _, inp_raw in input_clauses:
                inp_text = str(inp_raw).rstrip(";").split("/")[0].strip()
                inp_parts = inp_text.split()
                if inp_parts and inp_parts[0].lower() == "input":
                    inp_parts = inp_parts[1:]
                xs.extend(v.lower() for v in inp_parts if v)
        elif model_raw is not None:
            y, xs = self._parse_model_stmt(model_raw)
            if class_clause is not None:
                if len(class_clause) != 1:
                    raise CodegenError(
                        "PROC GRADBOOST requires a CLASS statement with exactly one variable"
                    )
                class_var = class_clause[0][0]
                if y != class_var:
                    raise CodegenError(
                        f"PROC GRADBOOST: MODEL response {y!r} must match CLASS variable {class_var!r}"
                    )
            else:
                class_var = y
                mode = "regression"
        else:
            raise CodegenError("PROC GRADBOOST requires a MODEL or TARGET statement")

        ntrees_raw = proc.options.get("ntrees") or proc.options.get("maxtrees")
        ntrees = int(ntrees_raw) if ntrees_raw is not None else 100
        maxdepth_raw = proc.options.get("maxdepth")
        max_depth = int(maxdepth_raw) if maxdepth_raw is not None else 3
        lr_raw = proc.options.get("learningrate") or proc.options.get("shrinkage")
        learning_rate = float(lr_raw) if lr_raw is not None else 0.1
        sub_raw = proc.options.get("subsample") or proc.options.get("samplingrate")
        subsample = float(sub_raw) if sub_raw is not None else 1.0
        mf_raw = proc.options.get("maxfeatures") or proc.options.get("vars_to_try")
        max_features = int(mf_raw) if mf_raw is not None else None
        loss_raw = proc.options.get("loss")
        loss = str(loss_raw).lower() if loss_raw else None
        outvarimp_raw = proc.options.get("outvarimp")
        outvarimp_ds = normalize_dsname(str(outvarimp_raw)) if outvarimp_raw else None
        cv_raw = proc.options.get("crossvalidate") or proc.options.get("cv")
        crossvalidate = int(cv_raw) if cv_raw is not None else 0
        scoredata_raw = proc.options.get("scoredata")
        scoredata_ds = normalize_dsname(str(scoredata_raw)) if scoredata_raw else None
        scoreout_raw = proc.options.get("scoreout")
        scoreout_ds = normalize_dsname(str(scoreout_raw)) if scoreout_raw else None

        output_clause = self._clause(proc, "output")
        out = None
        out_raw = None
        if output_clause and output_clause.get("out"):
            out = output_clause["out"]
            out_raw = output_clause.get("out_raw")
        elif isinstance(proc.options.get("out"), str):
            out = normalize_dsname(proc.options["out"])
            out_raw = proc.options["out"]

        # STORE OUT=item — save fitted model for PROC PLM
        store_clause = self._clause(proc, "store")
        store_item = None
        if store_clause:
            store_text = str(store_clause).rstrip(";")
            sm = re.search(r"\bout\s*=\s*(\w+)", store_text, re.I) or \
                 re.search(r"(\w+)", store_text)
            store_item = sm.group(1) if sm else None
        elif proc.options.get("store"):
            store_item = str(proc.options["store"]).strip("'\"")
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        if scoredata_ds:
            self.w(f"_score_src = _r.get_proc_df(_DS, {scoredata_ds!r})")
            self.w(
                f"_scored = _r.proc_gradboost_score(_df, _score_src, {class_var!r}, {xs!r}, "
                f"mode={mode!r}, ntrees={ntrees!r}, max_depth={max_depth!r}, "
                f"learning_rate={learning_rate!r}, subsample={subsample!r}, "
                f"max_features={max_features!r})"
            )
            self._store_out(str(scoreout_raw or scoredata_raw),
                            scoreout_ds or scoredata_ds, "_scored")
        elif outvarimp_ds:
            self.w(
                f"_scored, _varimp = _r.proc_gradboost_fit(_df, {class_var!r}, {xs!r}, "
                f"mode={mode!r}, ntrees={ntrees!r}, max_depth={max_depth!r}, "
                f"learning_rate={learning_rate!r}, subsample={subsample!r}, "
                f"max_features={max_features!r}, loss={loss!r}, outvarimp=True, "
                f"crossvalidate={crossvalidate!r}, store={store_item!r})"
            )
            self._store_out(str(outvarimp_raw), outvarimp_ds, "_varimp")
        else:
            self.w(
                f"_scored = _r.proc_gradboost_fit(_df, {class_var!r}, {xs!r}, "
                f"mode={mode!r}, ntrees={ntrees!r}, max_depth={max_depth!r}, "
                f"learning_rate={learning_rate!r}, subsample={subsample!r}, "
                f"max_features={max_features!r}, loss={loss!r}, "
                f"crossvalidate={crossvalidate!r}, store={store_item!r})"
            )
        if out:
            self._store_out(out_raw, out, "_scored")

    def _gen_proc_assess(self, proc: A.ProcStep):
        """PROC ASSESS — model assessment (ROC, Gains, Lift, K-S).

        Real SAS PROC ASSESS post-processes a scored dataset to produce
        assessment plots and statistics. This compiler version accepts:

          proc assess data=scored_ds;
            var p_<event> / event='1' type=prob;  /* probability column */
            response y;                            /* actual binary response */
          run;

        or the compact form:
          proc assess data=scored_ds response=y event='1' var=p_y;

        Prints: ROC table, Gains table, K-S statistic, AUC.
        Plots:  ROC curve, Gains/Lift chart, K-S curve.
        """
        dsname = self._resolve_ds(proc)
        var_clause = self._clause(proc, "var")
        response_clause = self._clause(proc, "response")

        # Support compact proc-level options as fallback
        var_col = None
        response_col = None
        event_val = "1"
        if var_clause:
            var_col = var_clause[0][0]
            # event= from slash options
            var_text = str(var_clause)
            m = re.search(r"\bevent\s*=\s*['\"]?(\w+)['\"]?", var_text, re.I)
            if m:
                event_val = m.group(1)
        elif proc.options.get("var"):
            var_col = str(proc.options["var"]).lower()
        if response_clause:
            # response clause is a raw string like 'response y;'
            resp_text = str(response_clause).rstrip(";").strip()
            resp_parts = resp_text.split()
            # skip leading keyword 'response' if present
            if resp_parts and resp_parts[0].lower() == "response":
                resp_parts = resp_parts[1:]
            response_col = resp_parts[0].lower() if resp_parts else None
        elif proc.options.get("response"):
            response_col = str(proc.options["response"]).lower()
        if proc.options.get("event"):
            event_val = str(proc.options["event"]).strip("'\"")

        if not var_col:
            raise CodegenError("PROC ASSESS requires a VAR statement naming the probability column")
        if not response_col:
            raise CodegenError("PROC ASSESS requires a RESPONSE statement naming the actual outcome column")

        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(
            f"_r.proc_assess(_df, response={response_col!r}, prob_col={var_col!r}, "
            f"event={event_val!r})"
        )

    def _gen_proc_distance(self, proc: A.ProcStep):
        """PROC DISTANCE: pairwise row-to-row distance/dissimilarity matrix
        (scipy.spatial.distance.pdist/squareform) over VAR columns. Its
        closest sibling is PROC CLUSTER (_gen_proc_cluster above), which
        already computes a distance matrix internally as part of its
        hierarchical-clustering pipeline -- PROC DISTANCE exposes that
        matrix-computation step directly as its own output instead of
        feeding it straight into a clustering algorithm.

        VAR var1 var2 ...; is required and must name at least 2 numeric
        columns (with only 1, there is no meaningful pairwise distance to
        compute between variables -- distances are still row-to-row over
        however many VAR columns are given, but real SAS DISTANCE, like
        this compiler, needs at least 2 to make the computation worthwhile).

        METHOD= (PROC-statement option) selects the distance metric --
        EUCLID (default, matching real SAS DISTANCE's own default),
        CITYBLOCK (Manhattan/L1, real SAS DISTANCE's own option name), or
        CORR (1 - Pearson correlation between each pair of rows, treated as
        vectors across the VAR columns). Scope cut: real SAS DISTANCE's
        much richer similarity-coefficient framework for nominal/ordinal/
        mixed data (GOWER, DGOWER, L(p), SIZE, SHAPE, HAMMING, DICE,
        JACCARD, ...) is not implemented -- any other METHOD= raises a
        clear compile error naming it.

        STD= (PROC-statement option) optionally standardizes each VAR
        column to zero mean / unit sample (ddof=1) variance before
        computing distances -- only STD=STD is implemented (the same
        standardization convention PRINCOMP/FACTOR/PLS/CANCORR already use
        in this compiler); omitted, no standardization is applied, matching
        real SAS DISTANCE's own default. Any other STD= value real SAS
        DISTANCE supports (RANGE, MAXABS, MEAN, L(p), ...) raises a clear
        compile error naming it.

        ID idvar; (optional, same convention as PROC CLUSTER's own ID
        statement) labels rows by that variable's values instead of plain
        1-based observation numbers in the printed matrix.

        OUT= (PROC-statement option) gets the full NxN distance matrix as
        a dataset, one row per observation, with columns
        Distance1..DistanceN -- this compiler's own OUT= column-naming
        choice, not necessarily identical to real SAS DISTANCE's own
        _NAME_/column-per-observation convention."""
        dsname = self._resolve_ds(proc)
        var_clause = self._clause(proc, "var")
        if not var_clause or len(var_clause) < 2:
            raise CodegenError(
                "PROC DISTANCE requires a VAR statement naming at least 2 variables"
            )
        var_list = [n for n, _ in var_clause]

        method = str(proc.options.get("method", "euclid")).lower()
        if method not in _DISTANCE_METHODS:
            raise CodegenError(
                f"PROC DISTANCE: unrecognized METHOD= {method!r}; supported "
                f"methods are {sorted(_DISTANCE_METHODS)!r}"
            )

        std_raw = proc.options.get("std")
        std_name = str(std_raw).lower() if isinstance(std_raw, str) else None
        if std_name is not None and std_name not in _DISTANCE_STD_METHODS:
            raise CodegenError(
                f"PROC DISTANCE: unrecognized STD= {std_raw!r}; supported "
                f"methods are {sorted(_DISTANCE_STD_METHODS)!r}"
            )
        want_std = std_name == "std"

        id_clause = self._clause(proc, "id")
        id_var = id_clause[0][0] if id_clause else None

        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(
            f"_dist = _r.proc_distance_fit(_df, {var_list!r}, method={method!r}, "
            f"std={want_std!r}, id_var={id_var!r})"
        )
        out_raw = proc.options.get("out")
        if isinstance(out_raw, str):
            out = normalize_dsname(out_raw)
            self._store_out(out_raw, out, "_dist")

    def _gen_proc_lifetest(self, proc: A.ProcStep):
        """Kaplan-Meier survival curve estimation (statsmodels SurvfuncRight).
        Print-only, like PROC TTEST/ANOVA/CLUSTER -- no OUTSURV=-style
        output dataset here.

        TIME timevar*censorvar(censorvalue); is required -- there is
        nothing to estimate without it. Scoped to exactly one censor
        value (real SAS allows a list, CENSOR(0, 2); out of scope here --
        see proc_lifetest_km's docstring). STRATA is optional and, when
        given, prints one KM table per stratum plus an overall log-rank
        test (SurvfuncRight/survdiff) comparing survival across strata."""
        dsname = self._resolve_ds(proc)
        time_clause = next((c[1] for c in proc.clauses if c[0] == "time"), None)
        if not time_clause:
            raise CodegenError("PROC LIFETEST requires a TIME statement")
        timevar, censorvar, censorvalue = time_clause
        strata_clause = self._clause(proc, "strata")
        strata_var = strata_clause[0][0] if strata_clause else None
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(
            f"_r.proc_lifetest_km(_df, {timevar!r}, {censorvar!r}, {censorvalue!r}, "
            f"strata={strata_var!r})"
        )

    def _gen_proc_reliability(self, proc: A.ProcStep):
        """PROC RELIABILITY: parametric lifetime-distribution fitting via
        right-censored maximum likelihood (see runtime.proc_reliability_fit's
        docstring for the likelihood construction and full scope cuts).

        `VAR time;` is required and names the single numeric time-to-event
        column. An optional `CENSOR(censorvalue)=censorvar;` names a
        censoring-status column and the single value of it meaning
        "censored" -- the identical one-value convention PROC LIFETEST's
        `TIME timevar*censorvar(censorvalue);` and PROC PHREG's `MODEL
        timevar*censorvar(censorvalue) = ...;` already use, just spelled as
        its own statement (RELIABILITY's VAR statement only ever carries the
        time variable, unlike LIFETEST/PHREG's combined syntax). Without
        CENSOR, every observation is treated as an observed failure time.

        DISTRIBUTION= is a PROC-statement option selecting the fitted
        distribution: WEIBULL (default, matching real SAS RELIABILITY's own
        default), EXPONENTIAL, or LOGNORMAL -- any other value (real SAS
        RELIABILITY also has LOGLOGISTIC/GAMMA/NORMAL/etc., out of scope
        here) is a clear compile-time error rather than a runtime surprise.

        No OUTPUT OUT= dataset: this proc's whole framing is a single fitted
        distribution's parameters, not a per-observation curve, so
        (following PROC TTEST/ANOVA/CLUSTER/LIFETEST's own precedent for
        procs whose result is a report, not a transformed dataset) it is
        print-only. See README.md for the full list of documented scope
        cuts (single CENSOR value, three distributions, no PROBPLOT/
        goodness-of-fit statistics)."""
        dsname = self._resolve_ds(proc)
        var_clause = self._clause(proc, "var")
        if not var_clause:
            raise CodegenError("PROC RELIABILITY requires a VAR statement naming the time variable")
        timevar = var_clause[0][0]

        censor_clause = self._clause(proc, "censor")
        censorvar, censorvalue = (censor_clause if censor_clause else (None, None))

        dist = str(proc.options.get("distribution", "weibull")).lower()
        if dist not in _rt.RELIABILITY_DIST_NAMES:
            raise CodegenError(
                f"PROC RELIABILITY: unsupported DISTRIBUTION={dist.upper()!r}; "
                "supported distributions are WEIBULL, EXPONENTIAL, LOGNORMAL"
            )

        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(
            f"_r.proc_reliability_fit(_df, {timevar!r}, {censorvar!r}, "
            f"{censorvalue!r}, dist={dist!r})"
        )

    @staticmethod
    def _parse_severity_namelist(label: str, raw: str | None, single: bool = False) -> list:
        """Split a PROC SEVERITY LOSS/DIST payload into lowercase names."""
        names = re.findall(r"[A-Za-z_]\w*", CodeGen._strip_stmt_keyword(raw, label))
        names = [n.lower() for n in names]
        if single and len(names) != 1:
            raise CodegenError(
                f"PROC SEVERITY {label} requires exactly one variable (got {raw!r})"
            )
        return names

    def _gen_proc_severity(self, proc: A.ProcStep):
        self._validate_proc_options(proc, ("data", "outest", "obs", "firstobs"), "SEVERITY")
        self._validate_proc_clauses(proc, ("loss", "dist", "where"), "SEVERITY", "LOSS, DIST, WHERE")
        dsname = self._resolve_ds(proc)
        loss_clause = self._clause(proc, "loss")
        if loss_clause is None:
            raise CodegenError("PROC SEVERITY requires a LOSS statement")
        (loss_var,) = self._parse_severity_namelist("LOSS", loss_clause, single=True)
        dist_clause = self._clause(proc, "dist")
        if dist_clause is None:
            raise CodegenError("PROC SEVERITY requires a DIST statement")
        dists = self._parse_severity_namelist("DIST", dist_clause)
        if not dists:
            raise CodegenError("PROC SEVERITY DIST requires at least one distribution")
        for dist_name in dists:
            if dist_name not in _rt._SEVERITY_DISTS:
                raise CodegenError(
                    f"PROC SEVERITY distribution {dist_name.upper()} is not supported "
                    "(supported: EXPONENTIAL, LOGNORMAL, WEIBULL, GAMMA, NORMAL, PARETO)"
                )
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(f"_sev = _r.proc_severity_fit(_df, {loss_var!r}, {dists!r})")
        outest = proc.options.get("outest")
        if isinstance(outest, str) and outest:
            self._store_out(proc.options.get("outest"), normalize_dsname(outest), "_sev")

    def _gen_proc_arima(self, proc: A.ProcStep):
        """PROC ARIMA, scoped to a single IDENTIFY/ESTIMATE/FORECAST block
        (see _parse_proc_arima's docstring for the full list of scope
        cuts: no differencing-in-VAR, no seasonal terms, no INPUT=
        transfer functions, no OUTLIER, FORECAST ID= parsed but not used
        for real date extrapolation -- forecast periods are always
        sequential integers 1..LEAD).

        IDENTIFY VAR= is required -- there is nothing to model without it.
        ESTIMATE is also required: with no ESTIMATE, real SAS defaults to
        p=0/d=0/q=0 (a degenerate white-noise model), and silently fitting
        that would be more confusing than useful, so this compiler asks
        for it explicitly instead of defaulting it.
        FORECAST is optional: without it, PROC ARIMA just fits and prints
        the model summary (print-only, like PROC TTEST/ANOVA/CLUSTER)."""
        dsname = self._resolve_ds(proc)
        identify = next((c[1] for c in proc.clauses if c[0] == "identify"), None)
        if not identify or not identify.get("var"):
            raise CodegenError("PROC ARIMA requires an IDENTIFY statement with VAR=")
        estimate = next((c[1] for c in proc.clauses if c[0] == "estimate"), None)
        if not estimate:
            raise CodegenError("PROC ARIMA requires an ESTIMATE statement with P=/D=/Q=")
        forecast = next((c[1] for c in proc.clauses if c[0] == "forecast"), None)

        var = identify["var"]
        order = (estimate.get("p", 0), estimate.get("d", 0), estimate.get("q", 0))
        lead = forecast.get("lead") if forecast else None

        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(f"_fcst = _r.proc_arima_fit(_df, {var!r}, order={order!r}, lead={lead!r})")
        if forecast and forecast.get("out"):
            self._store_out(forecast.get("out_raw"), forecast["out"], "_fcst")

    def _gen_proc_spectra(self, proc: A.ProcStep):
        """Generate the focused, unwindowed PROC SPECTRA subset.

        The v1 contract intentionally follows SAS's result naming and
        frequency convention, but does not silently accept the much larger
        SPECTRA grammar.  All syntax/option validation happens here so an
        unsupported form is a compile-time ``CodegenError`` rather than a
        runtime no-op.
        """
        allowed_options = {
            "data", "out", "p", "coef", "adjmean", "center", "obs", "firstobs",
            # Internal parser fields for DATA=(WHERE=...)/observation windows.
            "_data_where", "_data_options", "_extra", "_duplicates",
        }
        forbidden_options = {"s", "cross", "a", "k", "ph", "altw", "whitetest"}
        present_forbidden = sorted(forbidden_options & set(proc.options))
        if present_forbidden:
            raise CodegenError(
                "PROC SPECTRA: unsupported option(s) "
                + ", ".join(name.upper() for name in present_forbidden)
                + " are not supported in the v1 unwindowed subset"
            )
        unknown_options = sorted(set(proc.options) - allowed_options)
        if unknown_options:
            raise CodegenError(
                "PROC SPECTRA: unsupported option(s) "
                + ", ".join(name.upper() + ("=" if name not in {"_extra", "_data_options", "_duplicates"} else "") for name in unknown_options)
                + "; supported options are DATA=, OUT=, P, COEF, ADJMEAN, "
                "CENTER, OBS=, and FIRSTOBS="
            )

        data_options = proc.options.get("_data_options")
        if data_options:
            names = ", ".join(sorted(str(name).upper() for name in data_options))
            raise CodegenError(
                "PROC SPECTRA: DATA= dataset options support only WHERE=, OBS=, "
                f"and FIRSTOBS=; unsupported option(s): {names}"
            )
        if proc.options.get("_duplicates"):
            raise CodegenError("PROC SPECTRA: duplicate DATA= dataset options are not supported")
        if proc.options.get("_extra"):
            raise CodegenError(
                "PROC SPECTRA: unsupported PROC option syntax near "
                + " ".join(str(token) for token in proc.options["_extra"])
            )

        def flag(name: str) -> bool:
            raw = proc.options.get(name)
            if raw is None:
                return False
            if raw is not True:
                raise CodegenError(
                    f"PROC SPECTRA: {name.upper()} is a flag and does not take a value"
                )
            return True

        p = flag("p")
        coef = flag("coef")
        adjmean = flag("adjmean")
        center = flag("center")
        centered = adjmean or center

        data_raw = proc.options.get("data")
        if data_raw is not None and (
            not isinstance(data_raw, str) or not data_raw.strip()
        ):
            raise CodegenError("PROC SPECTRA: DATA= must name a dataset")
        out_raw = proc.options.get("out")
        if out_raw is not None and (
            not isinstance(out_raw, str) or not out_raw.strip()
        ):
            raise CodegenError("PROC SPECTRA: OUT= must name a dataset")
        out = normalize_dsname(out_raw) if out_raw is not None else None

        def observation_option(name: str) -> int | None:
            raw = proc.options.get(name)
            if raw is None:
                return None
            if isinstance(raw, bool):
                raise CodegenError(f"PROC SPECTRA: {name.upper()}= must be a positive integer")
            try:
                value = float(raw)
            except (TypeError, ValueError, OverflowError):
                raise CodegenError(
                    f"PROC SPECTRA: {name.upper()}= must be a positive integer, got {raw!r}"
                ) from None
            if not math.isfinite(value) or value < 1 or not value.is_integer():
                raise CodegenError(
                    f"PROC SPECTRA: {name.upper()}= must be a positive integer, got {raw!r}"
                )
            return int(value)

        # Validate numeric options and normalize them to integers so the
        # generated filter helper also handles forms such as +5/05 correctly.
        obs_value = observation_option("obs")
        if obs_value is not None:
            proc.options["obs"] = obs_value
        firstobs_value = observation_option("firstobs")
        if firstobs_value is not None:
            proc.options["firstobs"] = firstobs_value

        var_clauses = [payload for kind, payload in proc.clauses if kind == "var"]
        if len(var_clauses) != 1:
            raise CodegenError("PROC SPECTRA requires exactly one VAR statement")
        var_payload = var_clauses[0]
        if not isinstance(var_payload, dict):
            raise CodegenError("PROC SPECTRA: malformed VAR statement")
        var_names = list(var_payload.get("names", []))
        if var_payload.get("extra") or "descending" in var_names:
            raise CodegenError("PROC SPECTRA: malformed or unsupported VAR statement")
        if len(var_names) < 2:
            raise CodegenError("PROC SPECTRA: VAR must name at least 2 numeric series")
        if len(var_names) > 99:
            raise CodegenError("PROC SPECTRA: VAR supports at most 99 series")
        if len(set(var_names)) != len(var_names):
            raise CodegenError("PROC SPECTRA: VAR statement contains a duplicate variable")
        if any(not isinstance(name, str) or not name.strip() for name in var_names):
            raise CodegenError("PROC SPECTRA: VAR statement contains an invalid variable name")

        by_clauses = [payload for kind, payload in proc.clauses if kind == "by"]
        if len(by_clauses) > 1:
            raise CodegenError("PROC SPECTRA supports only one BY statement")
        by_vars: list[str] = []
        if by_clauses:
            by_payload = by_clauses[0]
            if not isinstance(by_payload, dict):
                raise CodegenError("PROC SPECTRA: malformed BY statement")
            by_vars = list(by_payload.get("names", []))
            if by_payload.get("descending") or "descending" in by_vars:
                raise CodegenError("PROC SPECTRA: BY DESCENDING is not supported")
            if by_payload.get("extra"):
                raise CodegenError("PROC SPECTRA: malformed BY statement")
            if not by_vars:
                raise CodegenError("PROC SPECTRA: BY statement must name at least one variable")
            if len(set(by_vars)) != len(by_vars):
                raise CodegenError("PROC SPECTRA: BY statement contains a duplicate variable")
            if any(not isinstance(name, str) or not name.strip() for name in by_vars):
                raise CodegenError("PROC SPECTRA: BY statement contains an invalid variable name")
            overlap = sorted(set(by_vars) & set(var_names))
            if overlap:
                raise CodegenError(
                    "PROC SPECTRA: BY variable(s) cannot also be VAR series: "
                    + ", ".join(overlap)
                )

        where_clauses = [payload for kind, payload in proc.clauses if kind == "where"]
        if len(where_clauses) > 1:
            raise CodegenError("PROC SPECTRA supports only one WHERE statement")
        if where_clauses:
            where_payload = where_clauses[0]
            if (
                not isinstance(where_payload, dict)
                or where_payload.get("expr") is None
                or where_payload.get("extra")
            ):
                raise CodegenError("PROC SPECTRA: malformed WHERE statement")

        # Reject every statement outside the v1 grammar, naming the common
        # unsupported forms explicitly for useful diagnostics.
        for kind, _payload in proc.clauses:
            if kind in {"var", "by", "where"}:
                continue
            if kind == "output":
                raise CodegenError(
                    "PROC SPECTRA: OUTPUT statements are not supported; use the PROC-level OUT= option"
                )
            if kind == "weights":
                raise CodegenError(
                    "PROC SPECTRA: WEIGHTS statements are not supported; v1 is unwindowed"
                )
            if kind == "unsupported":
                detail = str(_payload).strip()
                if detail:
                    raise CodegenError(
                        f"PROC SPECTRA: unsupported statement {detail!r}"
                    )
                raise CodegenError("PROC SPECTRA: unsupported statement")
            raise CodegenError(f"PROC SPECTRA: unsupported statement {str(kind).upper()}")

        dsname = self._resolve_ds(proc)
        self.w(f"_df = {self._proc_src(proc, dsname)}")

        # DATA=(WHERE=...) is applied before the ordinary statement/window
        # filters, matching SAS data-set option ordering.
        data_where = proc.options.get("_data_where")
        if data_where is not None:
            if not isinstance(data_where, A.Expr):
                raise CodegenError("PROC SPECTRA: DATA=(WHERE=...) requires an expression")
            where_code = self.gen_expr(data_where, varmap="row")
            self.w(
                "_df = _r.apply_ds_opts(_df, where=(lambda row: "
                f"_r.truthy({where_code})))"
            )
        self._gen_proc_filters(proc)
        self.w(
            f"_spectra_result = _r.proc_spectra_periodogram(_df, {var_names!r}, "
            f"by_vars={by_vars!r}, center={centered!r}, p={p!r}, coef={coef!r})"
        )
        if out is not None:
            self._store_out(out_raw, out, "_spectra_result")

    def _gen_proc_expand(self, proc: A.ProcStep):
        """PROC EXPAND: numeric time-index interpolation/expansion.

        This is intentionally a small, explicit compiler subset rather than
        a source-text rewrite of the full SAS/ETS grammar.  The generated
        step delegates the numerical work to runtime.proc_expand and keeps
        all syntax/option validation here so unsupported forms fail during
        compilation with a useful message.
        """
        data_raw = proc.options.get("data")
        if not isinstance(data_raw, str) or not data_raw.strip():
            raise CodegenError("PROC EXPAND requires an explicit DATA= dataset")
        dsname = normalize_dsname(data_raw)

        allowed_options = {
            "data", "out", "method", "delta", "limit", "extrapolate",
            "from", "to",  # calendar frequency conversion
            # These are the standard dataset options understood by the
            # common PROC filter helper and are harmless here.
            "obs", "firstobs",
        }
        unknown_options = sorted(set(proc.options) - allowed_options)
        if unknown_options:
            raise CodegenError(
                "PROC EXPAND: unsupported option(s) "
                + ", ".join(name.upper() + "=" for name in unknown_options)
                + "; supported options are DATA=, OUT=, FROM=, TO=, METHOD=, DELTA=, "
                "LIMIT=, and EXTRAPOLATE"
            )

        def parse_method(raw, where="METHOD="):
            if raw is None:
                return None
            if not isinstance(raw, str):
                raise CodegenError(f"PROC EXPAND: {where} must be a method name")
            value = raw.strip().lower()
            if "(" in value or ")" in value:
                raise CodegenError(
                    f"PROC EXPAND: constrained {where}SPLINE(...) is not supported; "
                    "use METHOD=SPLINE, METHOD=LINEAR/JOIN, METHOD=STEP, or METHOD=NONE"
                )
            aliases = {
                "linear": "linear",
                # JOIN is real SAS's name for the piecewise-linear curve;
                # LINEAR is the clearer compiler spelling.
                "join": "linear",
                "step": "step",
                "none": "none",
                "spline": "spline",
            }
            if value not in aliases:
                raise CodegenError(
                    f"PROC EXPAND: unsupported {where}{str(raw).upper()!r}; supported methods are "
                    "LINEAR/JOIN, SPLINE, STEP, and NONE"
                )
            return aliases[value]

        method = parse_method(proc.options.get("method"), "METHOD=") or "linear"

        delta_raw = proc.options.get("delta")
        delta = None
        if delta_raw is not None:
            if isinstance(delta_raw, bool):
                raise CodegenError("PROC EXPAND: DELTA= must be a positive numeric value")
            try:
                delta = float(delta_raw)
            except (TypeError, ValueError) as exc:
                raise CodegenError(
                    f"PROC EXPAND: DELTA= must be a positive numeric value, got {delta_raw!r}"
                ) from exc
            if not math.isfinite(delta) or delta <= 0:
                raise CodegenError(
                    f"PROC EXPAND: DELTA= must be a positive finite number, got {delta_raw!r}"
                )

        limit_raw = proc.options.get("limit")
        limit = None
        if limit_raw is not None:
            if isinstance(limit_raw, bool):
                raise CodegenError("PROC EXPAND: LIMIT= must be a non-negative integer")
            try:
                limit_float = float(limit_raw)
            except (TypeError, ValueError) as exc:
                raise CodegenError(
                    f"PROC EXPAND: LIMIT= must be a non-negative integer, got {limit_raw!r}"
                ) from exc
            if not math.isfinite(limit_float) or limit_float < 0 or not limit_float.is_integer():
                raise CodegenError(
                    f"PROC EXPAND: LIMIT= must be a non-negative integer, got {limit_raw!r}"
                )
            limit = int(limit_float)

        extrapolate_opt = proc.options.get("extrapolate")
        if not isinstance(extrapolate_opt, (bool, type(None))):
            raise CodegenError("PROC EXPAND: EXTRAPOLATE is a flag and takes no value")
        extrapolate = bool(extrapolate_opt)
        if limit is not None:
            # LIMIT= is a bounded-extrapolation shorthand in this subset:
            # supplying it enables EXTRAPOLATE with that many DELTA steps on
            # each side.  Explicit EXTRAPOLATE remains useful when the
            # default one-step extension is desired or LIMIT=0 is supplied.
            extrapolate = True

        # OUTPUT OUT= is accepted as the familiar dual form, but an OUT= is
        # still mandatory: this procedure's result is a transformed data set.
        if len([key for key, _ in proc.clauses if key == "output"]) > 1:
            raise CodegenError("PROC EXPAND supports only one OUTPUT statement")
        output_clause = self._clause(proc, "output")
        out = None
        out_raw = None
        if output_clause is not None:
            if output_clause.get("stats"):
                raise CodegenError(
                    "PROC EXPAND: OUTPUT statistics are not supported; use OUTPUT OUT= only"
                )
            out = output_clause.get("out")
            out_raw = output_clause.get("out_raw")
        if isinstance(proc.options.get("out"), str):
            option_out = normalize_dsname(proc.options["out"])
            if out is not None and out != option_out:
                raise CodegenError(
                    "PROC EXPAND: conflicting OUT= and OUTPUT OUT= dataset names"
                )
            out = option_out
            out_raw = proc.options["out"]
        if not out:
            raise CodegenError("PROC EXPAND requires an explicit OUT= dataset")

        # ID is a structured AST clause, rather than a raw source fragment.
        id_clauses = [value for key, value in proc.clauses if key == "id"]
        if len(id_clauses) != 1:
            raise CodegenError("PROC EXPAND requires exactly one ID time variable")
        id_clause = id_clauses[0]
        if not isinstance(id_clause, A.ProcExpandId) or not id_clause.variable:
            raise CodegenError("PROC EXPAND requires an ID time variable")
        if id_clause.interval is not None or id_clause.options:
            raise CodegenError(
                "PROC EXPAND: ID INTERVAL= and other ID options are not supported; "
                "use a numeric ID variable and DELTA="
            )
        id_var = id_clause.variable

        by_clause = self._clause(proc, "by")
        by_vars = []
        if by_clause is not None:
            names, extra = by_clause
            if extra:
                raise CodegenError(
                    "PROC EXPAND: DESCENDING/malformed BY syntax is not supported"
                )
            by_vars = list(names)
            if not by_vars:
                raise CodegenError("PROC EXPAND: BY statement must name at least one variable")
        if len([key for key, _ in proc.clauses if key == "by"]) > 1:
            raise CodegenError("PROC EXPAND supports only one BY statement")

        # VAR is a convenient compiler extension alongside real SAS's
        # CONVERT statement.  If neither is present, runtime selects all
        # numeric columns except ID/BY, matching real PROC EXPAND's useful
        # default behavior.
        var_clause = self._clause(proc, "var")
        if var_clause is not None:
            names, extra = var_clause
            if extra:
                raise CodegenError("PROC EXPAND: malformed VAR statement")
            if not names:
                raise CodegenError("PROC EXPAND: VAR statement must name at least one variable")
            if len(set(names)) != len(names):
                raise CodegenError("PROC EXPAND: VAR statement names a variable more than once")
        else:
            names = []
        if len([key for key, _ in proc.clauses if key == "var"]) > 1:
            raise CodegenError("PROC EXPAND supports only one VAR statement")

        convert_specs = []
        methods = {}
        for key, value in proc.clauses:
            if key not in ("convert", "expand"):
                continue
            if not isinstance(value, list) or not value:
                raise CodegenError("PROC EXPAND: CONVERT/EXPAND statement names no variable")
            for spec in value:
                if not isinstance(spec, A.ProcExpandConvert) or not spec.source or not spec.target:
                    raise CodegenError("PROC EXPAND: malformed CONVERT/EXPAND variable specification")
                unsupported = sorted(
                    opt for opt in spec.options
                    if opt not in ("method",)
                )
                if unsupported:
                    raise CodegenError(
                        "PROC EXPAND: unsupported CONVERT option(s): "
                        + ", ".join(unsupported)
                    )
                series_method = parse_method(spec.method, "CONVERT METHOD=") or method
                if spec.source in methods:
                    raise CodegenError(
                        f"PROC EXPAND: variable {spec.source!r} is listed more than once"
                    )
                methods[spec.source] = series_method
                convert_specs.append((spec.source, spec.target))

        if len({target for _source, target in convert_specs}) != len(convert_specs):
            raise CodegenError("PROC EXPAND: CONVERT/EXPAND output names must be unique")
        if names and convert_specs:
            raise CodegenError(
                "PROC EXPAND: use VAR or CONVERT/EXPAND to name series, not both"
            )
        if names:
            specs = [(name, name) for name in names]
            methods = {name: method for name in names}
        elif convert_specs:
            specs = convert_specs
        else:
            specs = None
            methods = {}

        if id_var in by_vars:
            raise CodegenError("PROC EXPAND: ID variable cannot also be a BY variable")
        for source, target in (specs or []):
            if source in by_vars or target in by_vars:
                raise CodegenError(
                    "PROC EXPAND: BY variables cannot also be converted series variables"
                )
            if source == id_var or target == id_var:
                raise CodegenError("PROC EXPAND: ID variable cannot be a converted series variable")

        unsupported_clauses = [
            (key, value) for key, value in proc.clauses
            if key not in ("id", "by", "var", "convert", "expand", "output", "where")
        ]
        if unsupported_clauses:
            key, value = unsupported_clauses[0]
            detail = ""
            if isinstance(value, (list, tuple)) and value:
                detail = ": " + " ".join(str(item) for item in value)
            raise CodegenError(
                f"PROC EXPAND: unsupported statement {str(key).upper()!r}{detail}"
            )

        from_freq = (proc.options.get("from") or "").strip().lower() or None
        to_freq = (proc.options.get("to") or "").strip().lower() or None
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(
            f"_df = _r.proc_expand(_df, {id_var!r}, {specs!r}, "
            f"method={method!r}, delta={delta!r}, limit={limit!r}, "
            f"extrapolate={extrapolate!r}, by_vars={by_vars!r}, methods={methods!r}, "
            f"from_freq={from_freq!r}, to_freq={to_freq!r})"
        )
        self._store_out(out_raw, out, "_df")

    @staticmethod
    def _parse_varmax_model(raw: str | None) -> tuple[list, dict]:
        """Parse ``MODEL y1 y2 ... [/ P= Q= DIF=]`` for PROC VARMAX."""
        body, sep, rest = (raw or "").partition("/")
        names = [n.lower() for n in re.findall(r"[A-Za-z_]\w*", body)]
        if not names:
            raise CodegenError("PROC VARMAX MODEL requires at least one series variable")
        opts: dict[str, int] = {"p": 1, "q": 0, "dif": 0}
        if sep:
            seen = {}
            for key, value in re.findall(r"([A-Za-z_]\w*)\s*=\s*(-?[A-Za-z_0-9.]+)", rest):
                key = key.lower()
                if key not in opts:
                    raise CodegenError(
                        f"PROC VARMAX MODEL option {key.upper()}= is not supported "
                        "(supported: P=, Q=, DIF=)"
                    )
                try:
                    seen[key] = int(float(value))
                except ValueError:
                    raise CodegenError(f"PROC VARMAX MODEL {key.upper()}= requires an integer")
                if seen[key] < 0:
                    raise CodegenError(f"PROC VARMAX MODEL {key.upper()}= must be nonnegative")
            opts.update(seen)
            leftover = re.sub(r"[A-Za-z_]\w*\s*=\s*-?[A-Za-z_0-9.]+", "", rest).strip()
            if leftover:
                raise CodegenError(
                    f"PROC VARMAX MODEL option(s) ({leftover.upper()}) are not supported "
                    "(supported: P=, Q=, DIF=)"
                )
        return names, opts

    def _gen_proc_varmax(self, proc: A.ProcStep):
        self._validate_proc_options(proc, ("data", "obs", "firstobs"), "VARMAX")
        model_clauses = [raw for ckw, raw in proc.clauses if ckw == "model"]
        if len(model_clauses) != 1:
            raise CodegenError("PROC VARMAX requires exactly one MODEL statement")
        output_clause = self._clause(proc, "output")
        for ckw, _ in proc.clauses:
            if ckw not in ("model", "output", "where"):
                raise CodegenError(
                    f"PROC VARMAX: unsupported {ckw.upper()} statement; "
                    "supported statements are MODEL, OUTPUT"
                )
        var_names, opts = self._parse_varmax_model(model_clauses[0])
        outputs: list = []
        out = out_raw = None
        if output_clause is not None:
            for token in output_clause.get("unsupported_tokens", []):
                raise CodegenError(
                    f"PROC VARMAX: unsupported OUTPUT item {token.upper()}; "
                    "supported statistics are P=/R="
                )
            outputs = [(stat, var, names) for stat, var, names in output_clause.get("stats", [])]
            out = output_clause.get("out")
            out_raw = output_clause.get("out_raw")
        self.w(f"_df = {self._proc_src(proc, self._resolve_ds(proc))}")
        self._gen_proc_filters(proc)
        self.w(
            f"_vout = _r.proc_varmax_fit(_df, {var_names!r}, p={opts['p']!r}, "
            f"q={opts['q']!r}, dif={opts['dif']!r}, outputs={outputs!r})"
        )
        if out:
            self._store_out(out_raw, out, "_vout")

    @staticmethod
    def _parse_ucm_forecast(raw: str | None) -> tuple[int, str | None]:
        """Parse ``FORECAST LEAD=n [OUTFOR=ds]`` for PROC UCM."""
        lead = None
        outfor = None
        text = CodeGen._strip_stmt_keyword(raw, "forecast")
        for key, value in re.findall(r"([A-Za-z_]\w*)\s*=\s*([\w.]+)", text):
            key = key.lower()
            if key == "lead":
                try:
                    lead = int(float(value))
                except ValueError:
                    raise CodegenError("PROC UCM FORECAST LEAD= requires an integer")
            elif key == "outfor":
                outfor = value
            else:
                raise CodegenError(
                    f"PROC UCM FORECAST {key.upper()}= is not supported "
                    "(supported: LEAD=, OUTFOR=)"
                )
        if lead is None:
            raise CodegenError("PROC UCM FORECAST requires LEAD=")
        if lead <= 0:
            raise CodegenError("PROC UCM FORECAST LEAD= must be positive")
        leftover = re.sub(r"[A-Za-z_]\w*\s*=\s*[\w.]+", "", text).strip()
        if leftover:
            raise CodegenError(
                f"PROC UCM FORECAST option(s) ({leftover.upper()}) are not supported "
                "(supported: LEAD=, OUTFOR=)"
            )
        return lead, outfor

    def _gen_proc_ucm(self, proc: A.ProcStep):
        self._validate_proc_options(proc, ("data", "obs", "firstobs"), "UCM")
        model_clauses = [raw for ckw, raw in proc.clauses if ckw == "model"]
        if len(model_clauses) != 1:
            raise CodegenError("PROC UCM requires exactly one MODEL statement")
        model_names = [n.lower() for n in re.findall(r"[A-Za-z_]\w*", model_clauses[0] or "")]
        if len(model_names) != 1:
            raise CodegenError("PROC UCM MODEL requires exactly one response variable")
        if "/" in (model_clauses[0] or ""):
            raise CodegenError("PROC UCM MODEL takes no options")
        flags = {"irregular": False, "level": False, "slope": False}
        seasonal_period = None
        lead = 0
        outfor = None
        for ckw, raw in proc.clauses:
            if ckw in flags:
                if self._strip_stmt_keyword(raw, ckw):
                    raise CodegenError(
                        f"PROC UCM {ckw.upper()} takes no options in this subset "
                        "(deterministic components are not supported)"
                    )
                flags[ckw] = True
            elif ckw == "season":
                text = self._strip_stmt_keyword(raw, "season")
                if text.startswith("(") and text.endswith(")"):
                    text = text[1:-1].strip()
                m = re.fullmatch(r"(?:length\s*=\s*)?(\d+)", text, re.I)
                if not m:
                    raise CodegenError(
                        "PROC UCM SEASON requires a period length (e.g. SEASON(LENGTH=12))"
                    )
                seasonal_period = int(m.group(1))
                if seasonal_period < 2:
                    raise CodegenError("PROC UCM SEASON length must be at least 2")
            elif ckw == "estimate":
                if self._strip_stmt_keyword(raw, "estimate"):
                    raise CodegenError("PROC UCM ESTIMATE takes no options in this subset")
            elif ckw == "forecast":
                lead, outfor = self._parse_ucm_forecast(raw)
            elif ckw in ("model", "where"):
                continue
            else:
                raise CodegenError(
                    f"PROC UCM: unsupported {ckw.upper()} statement; supported statements "
                    "are MODEL, IRREGULAR, LEVEL, SLOPE, SEASON, ESTIMATE, FORECAST"
                )
        if not (flags["irregular"] or flags["level"] or flags["slope"] or seasonal_period):
            flags["irregular"] = True
        self.w(f"_df = {self._proc_src(proc, self._resolve_ds(proc))}")
        self._gen_proc_filters(proc)
        self.w(
            f"_ucm_fc = _r.proc_ucm_fit(_df, {model_names[0]!r}, "
            f"level={flags['level']!r}, slope={flags['slope']!r}, "
            f"irregular={flags['irregular']!r}, "
            f"seasonal_period={seasonal_period!r}, lead={lead!r})"
        )
        if outfor:
            self._store_out(outfor, normalize_dsname(outfor), "_ucm_fc")

    @staticmethod
    def _parse_syslin_model(raw: str | None) -> tuple[str, list]:
        """Parse one ``MODEL lhs = rhs1 rhs2 ...`` equation for PROC SYSLIN."""
        body = (raw or "").split("/", 1)[0]
        if "/" in (raw or ""):
            raise CodegenError(
                "PROC SYSLIN MODEL takes no / options in this subset (2SLS only)"
            )
        if "=" not in body:
            raise CodegenError(
                f"PROC SYSLIN MODEL requires the form lhs = rhs ... (got {body.strip()!r})"
            )
        lhs_text, _, rhs_text = body.partition("=")
        lhs_names = [n.lower() for n in re.findall(r"[A-Za-z_]\w*", lhs_text)]
        rhs_names = [n.lower() for n in re.findall(r"[A-Za-z_]\w*", rhs_text)]
        if len(lhs_names) != 1:
            raise CodegenError("PROC SYSLIN MODEL requires exactly one response variable")
        if not rhs_names:
            raise CodegenError("PROC SYSLIN MODEL requires at least one regressor")
        return lhs_names[0], rhs_names

    def _gen_proc_syslin(self, proc: A.ProcStep):
        method_raw = proc.options.get("method", "2sls")
        if not isinstance(method_raw, str) or method_raw.lower() != "2sls":
            raise CodegenError(
                "PROC SYSLIN only supports METHOD=2SLS (two-stage least squares); "
                "OLS/3SLS/LIML/FIML are not supported"
            )
        self._validate_proc_options(proc, ("data", "method", "obs", "firstobs"), "SYSLIN")
        endo_clause = self._clause(proc, "endogenous")
        if endo_clause is None:
            raise CodegenError("PROC SYSLIN requires an ENDOGENOUS statement")
        endogenous = [n.lower() for n in re.findall(r"[A-Za-z_]\w*", self._strip_stmt_keyword(endo_clause, "endogenous"))]
        if not endogenous:
            raise CodegenError("PROC SYSLIN ENDOGENOUS must name at least one variable")
        inst_clause = self._clause(proc, "instruments")
        instruments = [n.lower() for n in re.findall(r"[A-Za-z_]\w*", self._strip_stmt_keyword(inst_clause, "instruments"))] if inst_clause is not None else []
        model_clauses = [raw for ckw, raw in proc.clauses if ckw == "model"]
        if not model_clauses:
            raise CodegenError("PROC SYSLIN requires at least one MODEL statement")
        equations = [self._parse_syslin_model(raw) for raw in model_clauses]
        output_clause = self._clause(proc, "output")
        outputs: list = []
        out = out_raw = None
        for ckw, _ in proc.clauses:
            if ckw not in ("endogenous", "instruments", "model", "output", "where"):
                raise CodegenError(
                    f"PROC SYSLIN: unsupported {ckw.upper()} statement; supported statements "
                    "are ENDOGENOUS, INSTRUMENTS, MODEL, OUTPUT"
                )
        if output_clause is not None:
            for token in output_clause.get("unsupported_tokens", []):
                raise CodegenError(
                    f"PROC SYSLIN: unsupported OUTPUT item {token.upper()}; "
                    "supported statistics are P=/R="
                )
            outputs = [(stat, var, names) for stat, var, names in output_clause.get("stats", [])]
            out = output_clause.get("out")
            out_raw = output_clause.get("out_raw")
        self.w(f"_df = {self._proc_src(proc, self._resolve_ds(proc))}")
        self._gen_proc_filters(proc)
        self.w(
            f"_sout = _r.proc_syslin_2sls(_df, {equations!r}, {endogenous!r}, "
            f"{instruments!r}, outputs={outputs!r})"
        )
        if out:
            self._store_out(out_raw, out, "_sout")

    def _gen_proc_timeseries(self, proc: A.ProcStep):
        """PROC TIMESERIES, scoped down hard to decomposing an already
        regularly-spaced series (one row per period, in row order). Real
        SAS TIMESERIES is primarily about *accumulating* irregular
        transaction-level data up to a regular interval via
        `ID date INTERVAL=month;` before optionally decomposing it -- that
        accumulation machinery is entirely out of scope here: no ID, no
        INTERVAL=, no accumulation statistics. Also out of scope: CORR,
        SPECTRA, SEASON, TREND statements, and OUTDECOMP='s precise
        per-component column layout (see proc_timeseries_decomp's own
        docstring for the columns this compiler produces instead).

        VAR names exactly one series to decompose (real SAS can decompose
        several VAR variables in one run, each in its own section; this
        compiler requires exactly one, an explicit scope cut).
        DECOMP is required -- matching real SAS's requirement that
        decomposition be explicitly requested -- and is detected by
        scanning proc.clauses directly for a "decomp"-tagged tuple (the
        parser's generic catch-all clause rule already captures a bare
        `DECOMP;` this way; no dedicated parser support is needed).
        PERIOD= is a PROC-statement option (our own default of 12 when
        omitted -- real SAS derives the natural period from INTERVAL=,
        which isn't implemented here)."""
        dsname = self._resolve_ds(proc)
        var_clause = self._clause(proc, "var")
        if not var_clause or len(var_clause) != 1:
            raise CodegenError("PROC TIMESERIES requires exactly one VAR variable")
        var = var_clause[0][0]

        has_decomp = any(k == "decomp" for k, _ in proc.clauses)
        if not has_decomp:
            raise CodegenError("PROC TIMESERIES requires a DECOMP statement")

        period = int(proc.options.get("period", 12))
        model = proc.options.get("model", "additive")
        if not isinstance(model, str):
            model = "additive"

        output_clause = self._clause(proc, "output")
        out = None
        out_raw = None
        if output_clause and output_clause.get("out"):
            out = output_clause["out"]
            out_raw = output_clause.get("out_raw")
        elif isinstance(proc.options.get("out"), str):
            out = normalize_dsname(proc.options["out"])
            out_raw = proc.options["out"]

        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(
            f"_decomp = _r.proc_timeseries_decomp(_df, {var!r}, period={period!r}, model={model.lower()!r})"
        )
        if out:
            self._store_out(out_raw, out, "_decomp")

    def _gen_proc_esm(self, proc: A.ProcStep):
        """PROC ESM, a deliberate simplification of real SAS ESM's richer
        `ID timevar INTERVAL=...;` / `FORECAST var / MODEL=...;` syntax
        down to a single already-regularly-spaced series (one row per
        period, in row order -- the same simplifying assumption
        _gen_proc_timeseries makes): `VAR var;` names exactly one series
        to forecast (required -- there is nothing to forecast without it;
        real SAS ESM's FORECAST statement can list several variables,
        each forecast independently -- that's out of scope here, an
        explicit scope cut).

        `LEAD=` is a PROC-statement option (real SAS ESM's own option
        name) giving the forecast horizon, defaulting to 1 when omitted.
        `TREND=ADDITIVE` is an optional PROC-statement flag selecting
        Holt's linear (additive trend) method instead of plain/simple
        exponential smoothing -- the only two modes implemented; see
        proc_esm_fit's docstring for the full list of MODEL= types real
        SAS ESM supports that are out of scope here (seasonal Winters'
        methods included).

        `OUT=` is a PROC-statement option (matching real SAS ESM's own
        OUT= option name, not a separate OUTPUT statement like
        TIMESERIES's OUTPUT OUT=) holding the LEAD= forecast rows."""
        dsname = self._resolve_ds(proc)
        var_clause = self._clause(proc, "var")
        if not var_clause or len(var_clause) != 1:
            raise CodegenError("PROC ESM requires exactly one VAR variable")
        var = var_clause[0][0]

        lead = int(proc.options.get("lead", 1) or 1)
        trend_opt = proc.options.get("trend")
        additive_trend = isinstance(trend_opt, str) and trend_opt.lower() == "additive"

        out = None
        out_raw = None
        if isinstance(proc.options.get("out"), str):
            out = normalize_dsname(proc.options["out"])
            out_raw = proc.options["out"]

        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(
            f"_fcst = _r.proc_esm_fit(_df, {var!r}, lead={lead!r}, trend={additive_trend!r})"
        )
        if out:
            self._store_out(out_raw, out, "_fcst")

    @staticmethod
    def _collect_expr_vars(e: A.Expr) -> set:
        """Walk an expression AST collecting every A.Var name it
        references -- used by PROC NLIN to figure out which names in a
        MODEL expression are x-variables (everything not a PARMS name)."""
        names: set = set()
        if isinstance(e, A.Var):
            names.add(e.name)
            return names
        if dataclasses.is_dataclass(e):
            for f in dataclasses.fields(e):
                v = getattr(e, f.name)
                if isinstance(v, A.Expr):
                    names |= CodeGen._collect_expr_vars(v)
                elif isinstance(v, (list, tuple)):
                    for item in v:
                        if isinstance(item, A.Expr):
                            names |= CodeGen._collect_expr_vars(item)
        return names

    def _gen_proc_nlin(self, proc: A.ProcStep):
        """PROC NLIN: nonlinear least-squares regression against an
        arbitrary user-specified expression, e.g.
        `model y = b0 * exp(b1 * x);`. Unlike every other MODEL-using PROC
        here, NLIN's right-hand side is a genuine algebraic expression, not
        a flat predictor list -- so it's parsed with this codebase's own
        DATA-step expression parser/codegen (Parser.parse_expr() +
        CodeGen.gen_expr()) instead of _parse_model_stmt, reusing the exact
        same operator/function-call codegen (EXP, LOG, **, ...) every other
        SAS expression already gets. PARMS declares the parameters to
        estimate (with starting values); every other A.Var name found in
        the parsed expression is treated as an x-variable pulled from the
        data. Print-only (no OUTPUT OUT=, which has many derivative-/CI-
        related keywords out of scope here)."""
        dsname = self._resolve_ds(proc)
        parms_clause = next((c[1] for c in proc.clauses if c[0] == "parms"), None)
        if not parms_clause:
            raise CodegenError("PROC NLIN requires a PARMS statement")
        model_raw = self._clause(proc, "model")
        if not model_raw:
            raise CodegenError("PROC NLIN requires a MODEL statement")
        m = re.match(r"^\s*([A-Za-z_]\w*)\s*=\s*(.+)$", model_raw, re.S)
        if not m:
            raise CodegenError(f"PROC NLIN: could not parse MODEL statement: {model_raw!r}")
        y_name = m.group(1).lower()
        rhs_text = m.group(2)
        try:
            expr = Parser(rhs_text).parse_expr()
        except Exception as e:
            raise CodegenError(
                f"PROC NLIN: could not parse MODEL expression {rhs_text!r}: {e}"
            ) from e

        parm_names = [p for p, _ in parms_clause]
        start_values = [v for _, v in parms_clause]
        referenced = self._collect_expr_vars(expr)
        x_names = sorted(v for v in referenced if v not in parm_names)

        expr_code = self.gen_expr(expr, varmap="_p")
        self.w("def _nlin_model(_p):")
        self.indent += 1
        self.w(f"return {expr_code}")
        self.indent -= 1

        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(
            f"_r.proc_nlin_fit(_df, {y_name!r}, {parm_names!r}, {start_values!r}, "
            f"{x_names!r}, _nlin_model)"
        )

    # ---- PROC POWER ----
    _POWER_KV_RE = re.compile(r'([A-Za-z_]\w*)\s*=\s*([^\s;]+)')
    _POWER_ALLOWED_OPTS = {
        "twosamplemeans": {"meandiff", "stddev", "npergroup", "power", "alpha", "sides"},
        "onesamplemeans": {"meandiff", "stddev", "ntotal", "power", "alpha", "sides"},
    }

    def _gen_proc_power(self, proc: A.ProcStep):
        """PROC POWER: statistical power / sample-size analysis. Unlike
        every other PROC here, POWER has no DATA= input at all -- it
        takes a single analysis statement whose options are literal
        numbers, with exactly one of them given as SAS's missing-value
        `.` marking the quantity to solve for. Only `TWOSAMPLEMEANS`
        (two-sample t-test, via runtime's proc_power_twosamplemeans/
        statsmodels TTestIndPower) and `ONESAMPLEMEANS` (one-sample
        t-test, via proc_power_onesamplemeans/TTestPower) are
        implemented -- real SAS POWER's `ONESAMPLEFREQ`/`TWOSAMPLEFREQ`/
        `PAIREDMEANS`/`ONEWAYANOVA`/`MULTREG`/`LOGISTIC`/survival-
        analysis statements and its `PLOT` statement (power curves) are
        all out of scope and raise a clear CodegenError naming the
        unsupported statement. Only single scalar option values are
        supported -- no parenthesized/multi-value option lists (real
        SAS's mechanism for generating a power-curve grid).

        The analysis statement (e.g. `TWOSAMPLEMEANS meandiff=5
        stddev=10 npergroup=. power=0.8;`) isn't a keyword this parser's
        PROC-statement clause loop recognizes, so it falls through to
        the generic fallback in Parser.parse_proc_step and arrives here
        as a single `(name, raw_text)` clause tuple, `raw_text` being
        the untouched source text from the statement keyword through
        (but not past) its terminating `;`. `OUT=` is read as a PROC
        POWER *statement*-level option (`proc.options`), a deliberate
        simplification vs. real SAS, which allows OUT= on the analysis
        statement itself."""
        if not proc.clauses:
            raise CodegenError(
                "PROC POWER requires an analysis statement -- TWOSAMPLEMEANS or "
                "ONESAMPLEMEANS (the only ones supported here)"
            )
        analysis, raw = proc.clauses[0]
        if analysis not in self._POWER_ALLOWED_OPTS:
            raise CodegenError(
                f"PROC POWER: {analysis.upper()} is not supported by this compiler "
                f"-- only TWOSAMPLEMEANS and ONESAMPLEMEANS are implemented"
            )
        if "(" in raw or ")" in raw:
            raise CodegenError(
                f"PROC POWER {analysis.upper()}: parenthesized/list-valued options "
                f"(e.g. GROUPMEANS=(10 12), or several values for one option to "
                f"produce a power-curve table) are not supported here -- only a "
                f"single scalar value per option is"
            )
        kv = {k.lower(): v.rstrip(";") for k, v in self._POWER_KV_RE.findall(raw)}

        allowed = self._POWER_ALLOWED_OPTS[analysis]
        unknown = sorted(set(kv) - allowed)
        if unknown:
            raise CodegenError(
                f"PROC POWER {analysis.upper()}: unsupported option(s) "
                f"{', '.join(u.upper() + '=' for u in unknown)} -- supported "
                f"options are {', '.join(sorted(a.upper() + '=' for a in allowed))}"
            )

        def _num(key: str, required: bool = True, default: float | None = None) -> float | None:
            if key not in kv:
                if required:
                    raise CodegenError(f"PROC POWER {analysis.upper()} requires {key.upper()}=")
                return default
            raw_v = kv[key]
            if raw_v == ".":
                raise CodegenError(
                    f"PROC POWER {analysis.upper()}: {key.upper()}= cannot be given "
                    f"as '.' (missing) -- only the solved-for quantity may be '.'"
                )
            try:
                return float(raw_v)
            except ValueError:
                raise CodegenError(
                    f"PROC POWER {analysis.upper()}: {key.upper()}={raw_v!r} is not numeric"
                )

        meandiff = _num("meandiff")
        stddev = _num("stddev")
        alpha = _num("alpha", required=False, default=0.05)
        sides_f = _num("sides", required=False, default=2.0)
        sides = int(sides_f)
        if sides not in (1, 2):
            raise CodegenError(
                f"PROC POWER {analysis.upper()}: SIDES= must be 1 or 2, got {sides_f!r}"
            )

        solve_key = "npergroup" if analysis == "twosamplemeans" else "ntotal"
        if solve_key not in kv or "power" not in kv:
            raise CodegenError(
                f"PROC POWER {analysis.upper()} requires both {solve_key.upper()}= "
                f"and POWER=, with exactly one of them given as '.' to solve for"
            )
        n_raw = kv[solve_key]
        power_raw = kv["power"]
        n_missing = n_raw == "."
        power_missing = power_raw == "."
        if n_missing == power_missing:
            raise CodegenError(
                f"PROC POWER {analysis.upper()}: exactly one of {solve_key.upper()}= "
                f"or POWER= must be '.' (the quantity to solve for) and the other a "
                f"number -- got {'both' if n_missing else 'neither'} as '.'"
            )
        n_val = None if n_missing else float(n_raw)
        power_val = None if power_missing else float(power_raw)

        fn = "proc_power_twosamplemeans" if analysis == "twosamplemeans" else "proc_power_onesamplemeans"
        self.w(
            f"_power_result = _r.{fn}(meandiff={meandiff!r}, stddev={stddev!r}, "
            f"alpha={alpha!r}, sides={sides!r}, {solve_key}={n_val!r}, power={power_val!r})"
        )
        out_raw = proc.options.get("out")
        if isinstance(out_raw, str):
            out = normalize_dsname(out_raw)
            self.w("_power_df = pd.DataFrame([_power_result])")
            self._store_out(out_raw, out, "_power_df")

    # ---- PROC REPORT ----
    _REPORT_STAT_WORDS = {"sum", "mean", "n", "min", "max", "std", "median"}
    _REPORT_STAT_METHOD = {
        "sum": "sum", "mean": "mean", "n": "count",
        "min": "min", "max": "max", "std": "std", "median": "median",
    }

    @classmethod
    def _classify_report_define(cls, mods: list) -> tuple:
        """Return (usage, stat) for a DEFINE var / mod1 mod2 ...; clause.
        usage is 'group', 'analysis', or 'display' (SAS's default)."""
        modset = set(mods)
        if "group" in modset:
            return ("group", None)
        if "display" in modset:
            return ("display", None)
        stat = next((m for m in mods if m in cls._REPORT_STAT_WORDS), None)
        if "analysis" in modset or stat:
            return ("analysis", stat or "sum")
        return ("display", None)

    def _gen_compute_blocks(self, compute_blocks) -> None:
        """Emit per-row COMPUTE-block execution over _rows (list of dicts):
        each row becomes the PDV, the block's statements run via the normal
        statement generator, and results merge back into the row (DELETE
        inside a block drops the row)."""
        self.w("_lag = _r.new_lag_state()")
        self.w("_hashes = {}")
        self.w("_kept = []")
        self.w("for _rrow in _rows:")
        self.indent += 1
        self.w("pdv = dict(_rrow)")
        self.w("try:")
        self.indent += 1
        for _, body in compute_blocks:
            for st in body:
                self.gen_stmt(st)
        self.indent -= 1
        self.w("except _r._RowDelete:")
        self.indent += 1
        self.w("continue")
        self.indent -= 1
        self.w("except _r._RowReturn:")
        self.indent += 1
        self.w("pass")
        self.indent -= 1
        self.w("_rrow.update(pdv)")
        self.w("_kept.append(_rrow)")
        self.indent -= 1
        self.w("_rows = _kept")

    def _report_breaks(self, proc: A.ProcStep) -> tuple:
        """Return (rbreak_summarize, [break_vars]) from BREAK/RBREAK
        ... / SUMMARIZE statements (parsed as raw-text clauses)."""
        rbreak, breaks = False, []
        for k, raw in proc.clauses:
            if not isinstance(raw, str):
                continue
            low = raw.lower()
            if k == "rbreak" and "summarize" in low:
                rbreak = True
            elif k == "break" and "summarize" in low:
                m = re.search(r"after\s+([a-z_]\w*)", low)
                if m:
                    breaks.append(m.group(1))
        return rbreak, breaks

    def _gen_proc_report(self, proc: A.ProcStep):
        dsname = self._resolve_ds(proc)
        column_clause = self._clause(proc, "column")
        if not column_clause:
            raise CodegenError("PROC REPORT requires a COLUMN statement")
        define_map = {}
        for k, v in proc.clauses:
            if k == "define":
                var, mods = v
                define_map[var] = mods

        group_vars, analysis_vars, display_vars = [], [], []
        for col in column_clause:
            usage, stat = self._classify_report_define(define_map.get(col, []))
            if usage == "group":
                group_vars.append(col)
            elif usage == "analysis":
                analysis_vars.append((col, stat))
            else:
                display_vars.append(col)

        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        rbreak, breaks = self._report_breaks(proc)
        breaks = [b for b in breaks if b in group_vars]
        compute_blocks = [v for k, v in proc.clauses if k == "compute"]
        if group_vars and analysis_vars:
            self.w("_rows = []")
            self.w(f"for _key, _g in _df.groupby({group_vars!r}, dropna=False):")
            self.indent += 1
            self.w("_key = _key if isinstance(_key, tuple) else (_key,)")
            self.w(f"_row = dict(zip({group_vars!r}, _key))")
            for var, stat in analysis_vars:
                method = self._REPORT_STAT_METHOD[stat]
                self.w(f"_row[{var!r}] = _g[{var!r}].{method}()")
            self.w("_rows.append(_row)")
            for b in breaks:
                self.w(f"_sub = {{{b!r}: _key[{group_vars!r}.index({b!r})]}}")
                for g2 in group_vars:
                    if g2 != b:
                        self.w(f"_sub[{g2!r}] = ''")
                for var, stat in analysis_vars:
                    method = self._REPORT_STAT_METHOD[stat]
                    self.w(f"_sub[{var!r}] = _g[{var!r}].{method}()")
                self.w("_rows.append(_sub)")
            self.indent -= 1
            self.w("_report_df = pd.DataFrame(_rows)")
            if compute_blocks:
                self._gen_compute_blocks(compute_blocks)
                self.w("_report_df = pd.DataFrame(_rows)")
            if rbreak:
                self.w(f"_tot = {{{group_vars[0]!r}: 'Total'}}")
                for g2 in group_vars[1:]:
                    self.w(f"_tot[{g2!r}] = ''")
                for var, stat in analysis_vars:
                    method = self._REPORT_STAT_METHOD[stat]
                    self.w(f"_tot[{var!r}] = _df[{var!r}].{method}()")
                self.w("_report_df = pd.concat([_report_df, pd.DataFrame([_tot])], ignore_index=True)")
            self.w("print(_report_df.to_string(index=False))")
        else:
            self.w(f"_report_df = _df[{column_clause!r}]")
            if compute_blocks:
                self.w("_rows = _report_df.to_dict('records')")
                self._gen_compute_blocks(compute_blocks)
                self.w("_report_df = pd.DataFrame(_rows)")
            if rbreak:
                self.w("_numcols = [c for c in _report_df.columns if pd.api.types.is_numeric_dtype(_report_df[c])]")
                self.w("_tot = {c: _report_df[c].sum() for c in _numcols}")
                self.w("for c in _report_df.columns:")
                self.indent += 1
                self.w("_tot.setdefault(c, 'Total' if c == _report_df.columns[0] else '')")
                self.indent -= 1
                self.w("_report_df = pd.concat([_report_df, pd.DataFrame([_tot])], ignore_index=True)")
            self.w("_pf = _report_df.copy()")
            self.w("_pf.index = range(1, len(_pf) + 1)")
            self.w("_pf.index.name = 'Obs'")
            self.w("print(_pf.to_string())")

    # ---- PROC TABULATE ----
    _TABULATE_STATS = {
        "sum", "mean", "n", "min", "max", "std", "var", "median",
        "pctsum", "pctn", "nmiss", "cv", "stderr", "clm", "uclm", "lclm",
        "range", "mode", "skewness", "kurtosis", "css", "uss", "probt",
    }
    _TABULATE_AGGFUNCS = {
        "sum": "sum", "mean": "mean", "n": "count",
        "min": "min", "max": "max", "std": "std", "var": "var", "median": "median",
        "pctsum": "sum", "pctn": "count", "nmiss": "count",
        "cv": "std", "stderr": "std", "clm": "mean", "lclm": "mean", "uclm": "mean",
        "range": "max", "mode": lambda x: x.mode().iloc[0] if len(x) > 0 else float('nan'),
    }

    @classmethod
    def _split_tabulate_axis(cls, text: str) -> list:
        """Split a TABLE axis on '*' but keep parenthesized groups together."""
        parts, buf, depth = [], "", 0
        for c in text:
            if c == "(":
                depth += 1
            elif c == ")":
                depth = max(0, depth - 1)
            if c == "*" and depth == 0:
                if buf.strip():
                    parts.append(buf.strip().lower())
                buf = ""
            else:
                buf += c
        if buf.strip():
            parts.append(buf.strip().lower())
        return parts

    @classmethod
    def _tabulate_tokenize(cls, text: str) -> list:
        """Tokenize a TABULATE expression into tokens: identifiers, '*', '(', ')'."""
        tokens, buf = [], ""
        for c in text:
            if c in "*()" :
                if buf.strip():
                    tokens.append(buf.strip().lower())
                    buf = ""
                tokens.append(c)
            elif c in " \t\n":
                if buf.strip():
                    tokens.append(buf.strip().lower())
                    buf = ""
            else:
                buf += c
        if buf.strip():
            tokens.append(buf.strip().lower())
        return tokens

    @classmethod
    def _tabulate_parse_group(cls, tokens: list, pos: int) -> tuple:
        """Parse a parenthesized group, returning (items, new_pos).
        items is a list of token strings (identifiers) inside the group."""
        # pos points past the '('
        items = []
        while pos < len(tokens) and tokens[pos] != ")":
            if tokens[pos] not in ("(", "*"):
                items.append(tokens[pos])
            pos += 1
        return items, pos + 1  # skip ')'

    @classmethod
    def _tabulate_expand(cls, text: str, known_stats: set, known_vars: set,
                         declared_avars: set | None = None) -> list:
        """Expand a TABULATE axis expression into a list of tuples.

        Returns tuples of (var, stat) or ('_COL_CLASS_', col_class, analysis_var, stat)
        for 3-way crossed terms (class_var × analysis_var × stat).

        declared_avars: the set of analysis variables from the VAR statement.
        When given, it's used to distinguish analysis vars from class vars in
        3-way crossings. Without it, any non-stat token is treated as an analysis var.
        """
        toks = cls._tabulate_tokenize(text)
        avars_set = declared_avars if declared_avars is not None else known_vars
        result = []

        def parse_factor(pos):
            """Parse one factor (identifier or parenthesized group); returns (items, new_pos)."""
            if pos >= len(toks):
                return [], pos
            if toks[pos] == "(":
                items, npos = cls._tabulate_parse_group(toks, pos + 1)
                return items, npos
            else:
                return [toks[pos]], pos + 1

        def parse_term(pos):
            """Parse one crossed term: factor(*factor)*. Returns (pairs, new_pos) where
            pairs is a list of (var_or_None, stat_or_None)."""
            lhs, pos = parse_factor(pos)
            while pos < len(toks) and toks[pos] == "*":
                pos += 1  # skip '*'
                rhs, pos = parse_factor(pos)
                # Cross lhs × rhs
                new_lhs = []
                for a in lhs:
                    for b in rhs:
                        new_lhs.append((a, b))
                lhs = new_lhs
            # At this point lhs is either a list of strings (single factor, no crossing)
            # or a list of (a, b) tuples from crossing.
            if lhs and isinstance(lhs[0], tuple):
                return lhs, pos
            else:
                # Single factor - return as (item, None) since we don't know yet if it's
                # a var or stat - caller resolves
                return [(item,) for item in lhs], pos

        # Parse space-separated terms at the top level
        terms = []
        pos = 0
        while pos < len(toks):
            if toks[pos] == "*":
                pos += 1
                continue
            term_pairs, pos = parse_term(pos)
            terms.extend(term_pairs)

        def flatten_tuple(t):
            """Recursively flatten a nested tuple of strings into a flat list."""
            if isinstance(t, str):
                return [t]
            result_flat = []
            for item in t:
                result_flat.extend(flatten_tuple(item))
            return result_flat

        # Resolve each term into (col_class_or_None, var_or_None, stat_or_None)
        for term in terms:
            # Flatten nested tuples to get a list of all tokens in this term
            flat = flatten_tuple(term)
            # Classify each token
            stats_in = [t for t in flat if t in known_stats]
            non_stats = [t for t in flat if t not in known_stats and t != "all"]
            has_all_tok = "all" in flat

            if has_all_tok:
                result.append(("_ALL_", None))
                # Also emit the var*stat pair so col_var_stats is populated
                # (e.g. all * sales * sum still contributes ('sales', 'sum'))
                avars_in_all = [v for v in non_stats if v in avars_set]
                for av in avars_in_all:
                    for s in stats_in:
                        result.append((av, s))
                continue

            if not non_stats and stats_in:
                # All tokens are stats
                for s in stats_in:
                    result.append((None, s))
                continue

            # Classify non-stat tokens into analysis_vars vs class_vars
            avars = [v for v in non_stats if v in avars_set]
            cvars = [v for v in non_stats if v not in avars_set]

            if not stats_in:
                # No stat: could be a plain class var or analysis var
                for v in non_stats:
                    result.append((v, None))
                continue

            # We have at least one stat and at least one var
            if len(avars) == 1 and not cvars:
                # Simple: one analysis var, one or more stats
                for s in stats_in:
                    result.append((avars[0], s))
            elif len(cvars) == 1 and len(avars) == 1:
                # col_class × analysis_var × stat pattern
                for s in stats_in:
                    result.append(("_COL_CLASS_", cvars[0], avars[0], s))
            elif avars and stats_in:
                # Multiple analysis vars × stats
                for av in avars:
                    for s in stats_in:
                        result.append((av, s))
            else:
                # Fallback
                for v in non_stats:
                    result.append((v, stats_in[0] if stats_in else None))

        return result

    def _gen_proc_tabulate(self, proc: A.ProcStep):
        dsname = self._resolve_ds(proc)
        table_raw = self._clause(proc, "table")
        if not table_raw:
            raise CodegenError("PROC TABULATE requires a TABLE statement")

        # Gather declared var/class variables from clause structures
        def _extract_varnames(clause_val) -> set:
            if not clause_val:
                return set()
            if isinstance(clause_val, str):
                return {v.strip().lower() for v in clause_val.split()}
            result = set()
            for item in clause_val:
                if isinstance(item, (list, tuple)):
                    result.add(str(item[0]).strip().lower())
                else:
                    result.add(str(item).strip().lower())
            return result

        declared_vars = _extract_varnames(self._clause(proc, "var"))
        declared_class = _extract_varnames(self._clause(proc, "class"))
        all_known = declared_vars | declared_class

        # Split row vs column dimension
        if "," in table_raw:
            row_text, col_text = table_raw.split(",", 1)
        else:
            row_text, col_text = "", table_raw.strip()

        # --- Parse the two axes ---
        # The column axis may have:
        #   A) class_var * analysis_var * stat  → pivot: class_var values become columns
        #   B) analysis_var * stat(s)            → old per-stat block behavior
        #   C) (var1 var2) * (stat1 stat2)       → multi-var side-by-side

        # Use old split-based parse for the row axis (always class vars).
        # _split_tabulate_axis splits on '*'; also tokenize by spaces within
        # each '*'-piece so that "dept all" (space-separated, no '*') yields
        # ['dept', 'all'] rather than the single token 'dept all'.
        _raw_row_parts = self._split_tabulate_axis(row_text.strip()) if row_text.strip() else []
        row_parts = []
        for _rp in _raw_row_parts:
            for _tok in _rp.split():
                row_parts.append(_tok.lower())
        row_classes = [p for p in row_parts if p not in self._TABULATE_STATS and p != "all"]

        # Parse column axis with the full expander (pass declared_vars to distinguish avars from class vars)
        col_items = self._tabulate_expand(col_text.strip(), self._TABULATE_STATS, all_known, declared_vars) if col_text.strip() else []

        # Identify 3-way crossed items: ('_COL_CLASS_', col_class, analysis_var, stat)
        col_class_triplets = [t for t in col_items if isinstance(t, tuple) and len(t) == 4 and t[0] == "_COL_CLASS_"]
        # Regular (var, stat) pairs from col_items
        col_items_2 = [t for t in col_items if isinstance(t, tuple) and len(t) == 2]

        # Identify col_classes from triplets: the unique class vars in col dimension
        col_class_vars_from_triplets = list(dict.fromkeys(t[1] for t in col_class_triplets))
        # Also check 2-tuples: class vars that appear without being analysis vars in col_items
        col_class_vars_from_2 = [v for v, s in col_items_2 if v and v in declared_class and v not in declared_vars and s is None]
        col_class_vars = col_class_vars_from_triplets or col_class_vars_from_2
        # Remove col_class_vars from row_classes if they snuck in
        row_classes = [v for v in row_classes if v not in col_class_vars]

        # Collect analysis var * stat pairs from triplets or 2-tuples
        if col_class_triplets:
            # For triplets, the analysis var and stat are items [2] and [3]
            col_var_stats = list(dict.fromkeys((t[2], t[3]) for t in col_class_triplets))
        else:
            col_var_stats = [(v, s) for v, s in col_items_2 if v and v in declared_vars and s]
            col_var_stats += [(v, "sum") for v, s in col_items_2 if v and v in declared_vars and not s]

        # If no col var*stat, check the row dimension for var*stat (no-comma form)
        if not col_var_stats:
            row_items2 = self._tabulate_expand(row_text.strip(), self._TABULATE_STATS, all_known, declared_vars) if row_text.strip() else []
            row_triplets = [t for t in row_items2 if isinstance(t, tuple) and len(t) == 4 and t[0] == "_COL_CLASS_"]
            row_items_2 = [t for t in row_items2 if isinstance(t, tuple) and len(t) == 2]
            if row_triplets:
                # In a no-comma form like region*amount*sum: region is the class var, amount is analysis var
                col_class_vars = list(dict.fromkeys(t[1] for t in row_triplets))
                col_var_stats = list(dict.fromkeys((t[2], t[3]) for t in row_triplets))
                row_classes = [v for v in row_classes if v not in col_class_vars]
            else:
                row_var_stats = [(v, s) for v, s in row_items_2 if v and v in declared_vars and s]
                row_var_stats += [(v, "sum") for v, s in row_items_2 if v and v in declared_vars and not s]
                if row_var_stats:
                    col_var_stats = row_var_stats
                    row_classes = []

        # Fallback: use first declared var with 'sum'
        if not col_var_stats and declared_vars:
            col_var_stats = [(sorted(declared_vars)[0], "sum")]

        has_all = "all" in row_parts or any(
            sub.strip().lower() == "all"
            for tok in self._split_tabulate_axis(col_text.strip())
            for sub in tok.split()
        )

        # Determine the distinct analysis variable(s)
        col_analysis_vars = list(dict.fromkeys(v for v, _ in col_var_stats))

        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w("_tab_outs = []")

        # ---- CASE A: col_class_vars present → pivot table ----
        if col_class_vars:
            analysis_var = col_analysis_vars[0] if col_analysis_vars else sorted(declared_vars)[0]
            stats = list(dict.fromkeys(s for _, s in col_var_stats))
            if not stats:
                stats = ["sum"]
            for stat in stats:
                aggfunc = self._tabulate_aggfunc_expr(stat)
                self.w(f"print('--- {stat.upper()} ---')")
                self.w(
                    f"_piv = pd.pivot_table(_df, values={analysis_var!r}, "
                    f"index={row_classes!r} or None, columns={col_class_vars!r}, "
                    f"aggfunc={aggfunc})"
                )
                if stat == "pctsum":
                    self.w(f"_piv = _piv * (100.0 / pd.to_numeric(_df.get({analysis_var!r}, pd.Series(dtype=float)), errors='coerce').sum())")
                elif stat == "pctn":
                    self.w(f"_piv = _piv * (100.0 / len(_df))")
                if has_all:
                    self.w("_piv.columns.name = None")
                    self.w("_piv['ALL'] = _piv.sum(axis=1)")
                    if row_classes:
                        self.w("_piv.loc['ALL'] = _piv.sum(axis=0)")
                    else:
                        self.w("_piv.index = ['ALL']")
                self.w("_piv.columns.name = None")
                self.w("print(_piv.to_string())")
                self.w(f"_t = _piv.reset_index(); _t['_stat_'] = {stat!r}; _tab_outs.append(_t)")

        # ---- CASE B: single analysis var, one or more stats → per-stat headers ----
        elif len(col_analysis_vars) == 1:
            analysis_var = col_analysis_vars[0]
            stats = list(dict.fromkeys(s for _, s in col_var_stats))
            for stat in stats:
                aggfunc = self._tabulate_aggfunc_expr(stat)
                self.w(f"print('--- {stat.upper()} ---')")
                if row_classes:
                    self.w(
                        f"_piv = pd.pivot_table(_df, values={analysis_var!r}, "
                        f"index={row_classes!r} or None, columns=None, "
                        f"aggfunc={aggfunc})"
                    )
                    if stat == "pctsum":
                        self.w(f"_piv = _piv * (100.0 / pd.to_numeric(_df.get({analysis_var!r}, pd.Series(dtype=float)), errors='coerce').sum())")
                    elif stat == "pctn":
                        self.w(f"_piv = _piv * (100.0 / len(_df))")
                    if has_all:
                        self.w("_piv.columns.name = None")
                        self.w("_piv.loc['ALL'] = _piv.sum(axis=0)")
                    self.w("_piv.columns.name = None")
                    self.w("print(_piv.to_string())")
                    self.w(f"_t = _piv.reset_index(); _t['_stat_'] = {stat!r}; _tab_outs.append(_t)")
                else:
                    # No row classes: single scalar
                    self.w(f"_av = pd.to_numeric(_df.get({analysis_var!r}, pd.Series(dtype=float)), errors='coerce')")
                    self.w(f"_val = _av.agg({aggfunc})")
                    self.w(f"print(pd.DataFrame({{'{analysis_var}': [_val]}}).to_string(index=False))")
                    self.w(f"_tab_outs.append(pd.DataFrame({{'{analysis_var}': [_val], '_stat_': [{stat!r}]}}))")

        # ---- CASE C: multiple analysis vars → side-by-side columns ----
        else:
            if row_classes:
                self.w("_tab_parts = []")
                for av, stat in col_var_stats:
                    aggfunc = self._tabulate_aggfunc_expr(stat)
                    col_name = f"{av}_{stat}"
                    self.w(f"if {av!r} in _df.columns:")
                    self.indent += 1
                    self.w(f"_av = pd.to_numeric(_df[{av!r}], errors='coerce')")
                    self.w(f"_tmp = _df[{row_classes!r}].copy(); _tmp[{av!r}] = _av")
                    self.w(f"_grp = _tmp.groupby({row_classes!r})[{av!r}].agg({aggfunc}).reset_index()")
                    if stat == "pctsum":
                        self.w(f"_grp[{av!r}] = _grp[{av!r}] * 100.0 / _av.sum()")
                    elif stat == "pctn":
                        self.w(f"_grp[{av!r}] = _grp[{av!r}] * 100.0 / len(_df)")
                    self.w(f"_grp = _grp.rename(columns={{{av!r}: {col_name!r}}})")
                    self.w(f"_tab_parts.append(_grp)")
                    self.indent -= 1
                self.w("if _tab_parts:")
                self.indent += 1
                self.w(f"_result = _tab_parts[0]")
                self.w(f"for _p in _tab_parts[1:]:")
                self.indent += 1
                self.w(f"_result = _result.merge(_p, on={row_classes!r}, how='outer')")
                self.indent -= 1
                self.w("print(_result.to_string(index=False))")
                self.w("_tab_outs.append(_result)")
                self.indent -= 1
            else:
                self.w("_tab_parts = []")
                for av, stat in col_var_stats:
                    aggfunc = self._tabulate_aggfunc_expr(stat)
                    col_name = f"{av}_{stat}"
                    self.w(f"if {av!r} in _df.columns:")
                    self.indent += 1
                    self.w(f"_av = pd.to_numeric(_df[{av!r}], errors='coerce')")
                    self.w(f"_val = _av.agg({aggfunc})")
                    self.w(f"_tab_parts.append(pd.DataFrame({{'{col_name}': [_val]}}))")
                    self.indent -= 1
                self.w("if _tab_parts:")
                self.indent += 1
                self.w("_result = pd.concat(_tab_parts, axis=1)")
                self.w("print(_result.to_string(index=False))")
                self.w("_tab_outs.append(_result)")
                self.indent -= 1

        out = proc.options.get("out")
        if isinstance(out, str):
            out_name = normalize_dsname(out)
            self.w("if _tab_outs:")
            self.indent += 1
            self.w("_piv_out = pd.concat(_tab_outs, ignore_index=True)")
            self.indent -= 1
            self._store_out(out, out_name, "_piv_out")

    @staticmethod
    def _tabulate_aggfunc_expr(stat: str) -> str:
        """Return the aggfunc expression string (suitable for passing to pivot_table or agg)."""
        if stat == "n":
            return "'count'"
        if stat == "nmiss":
            return "lambda x: float(x.isna().sum())"
        if stat == "cv":
            return "lambda x: x.std() / x.mean() * 100 if x.mean() != 0 else float('nan')"
        if stat == "stderr":
            return "lambda x: x.std() / (len(x) ** 0.5) if len(x) > 0 else float('nan')"
        if stat in ("clm", "lclm"):
            return "lambda x: x.mean() - 1.96 * x.std() / (len(x) ** 0.5) if len(x) > 0 else float('nan')"
        if stat == "uclm":
            return "lambda x: x.mean() + 1.96 * x.std() / (len(x) ** 0.5) if len(x) > 0 else float('nan')"
        if stat == "range":
            return "lambda x: x.max() - x.min()"
        if stat == "pctsum":
            return "'sum'"  # percentage is computed after
        if stat == "pctn":
            return "'count'"  # count then scale by 100/N
        return repr(stat)

    # ---- PROC SGPLOT ----
    _SGPLOT_KV_RE = re.compile(r"([A-Za-z_]\w*)\s*=\s*([A-Za-z_]\w*)")
    _SGPLOT_KINDS = ("scatter", "series", "vbar", "hbar", "histogram", "density", "refline", "vbox", "hbox")

    def _parse_sgplot_stmt(self, ckw: str, raw: str) -> dict:
        kv = {k.lower(): v.lower() for k, v in self._SGPLOT_KV_RE.findall(raw)}
        if ckw in ("scatter", "series"):
            if "x" not in kv or "y" not in kv:
                raise CodegenError(f"PROC SGPLOT {ckw.upper()} requires X= and Y=")
            return {
                "kind": ckw,
                "x": kv["x"],
                "y": kv["y"],
                "datalabel": kv.get("datalabel"),
            }
        if ckw in ("vbar", "hbar"):
            body = raw.split("/", 1)[0]
            m = re.search(r"(?:vbar|hbar)\s+([A-Za-z_]\w*)", body, re.I)
            if not m:
                raise CodegenError(f"PROC SGPLOT {ckw.upper()} requires a category variable")
            return {"kind": ckw, "category": m.group(1).lower(), "response": kv.get("response")}
        if ckw in ("histogram", "density"):
            m = re.search(r"(?:histogram|density)\s+([A-Za-z_]\w*)", raw, re.I)
            if not m:
                raise CodegenError(f"PROC SGPLOT {ckw.upper()} requires a variable")
            return {"kind": ckw, "var": m.group(1).lower()}
        if ckw in ("vbox", "hbox"):
            m = re.search(r"(?:vbox|hbox)\s+([A-Za-z_]\w*)", raw, re.I)
            if not m:
                raise CodegenError(f"PROC SGPLOT {ckw.upper()} requires a variable")
            return {
                "kind": ckw,
                "var": m.group(1).lower(),
                "category": kv.get("category"),
                "datalabel": kv.get("datalabel"),
            }
        if ckw == "refline":
            body = raw.split("/", 1)[0]
            vals = [float(v) for v in re.findall(r"-?\d+\.?\d*(?:[eE][+-]?\d+)?", body)]
            return {"kind": ckw, "values": vals}
        raise CodegenError(f"unrecognized PROC SGPLOT statement: {ckw!r}")

    def _gen_proc_sgplot(self, proc: A.ProcStep):
        dsname = self._resolve_ds(proc)
        plots = [
            self._parse_sgplot_stmt(ckw, raw)
            for ckw, raw in proc.clauses
            if ckw in self._SGPLOT_KINDS
        ]
        if not plots:
            raise CodegenError(
                "PROC SGPLOT requires at least one SCATTER/SERIES/VBAR/HBAR/HISTOGRAM/DENSITY/VBOX/HBOX/REFLINE statement"
            )
        self.sgplot_counter += 1
        out_path = proc.options.get("out")
        if not isinstance(out_path, str):
            out_path = f"sgplot_{self.sgplot_counter}.png"
        title = proc.options.get("title") if isinstance(proc.options.get("title"), str) else None
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(f"_r.proc_sgplot_render(_df, {plots!r}, {out_path!r}, title={title!r})")

    @staticmethod
    def _parse_panelby_clause(raw: str | None) -> tuple[list, dict]:
        """Parse ``PANELBY a [b] [/ ROWS= COLUMNS= LAYOUT= UNISCALE=]``."""
        body, sep, rest = CodeGen._strip_stmt_keyword(raw, "panelby").partition("/")
        names = [n.lower() for n in re.findall(r"[A-Za-z_]\w*", body)]
        if not names:
            raise CodegenError("PROC SGPANEL requires PANELBY with at least one variable")
        if len(names) > 2:
            raise CodegenError(
                "PROC SGPANEL PANELBY supports at most two variables "
                f"(got {len(names)})"
            )
        opts: dict[str, str] = {}
        if sep:
            for key, value in re.findall(r"([A-Za-z_]\w*)\s*=\s*([A-Za-z_0-9.]+)", rest):
                opts[key.lower()] = value.lower()
            unknown_keys = sorted(set(opts) - {"rows", "columns", "layout", "uniscale"})
            if unknown_keys:
                raise CodegenError(
                    f"PROC SGPANEL PANELBY option(s) ({', '.join(k.upper() for k in unknown_keys)}) "
                    "are not supported (supported: ROWS=, COLUMNS=, LAYOUT=, UNISCALE=)"
                )
            leftover = re.sub(r"[A-Za-z_]\w*\s*=\s*[A-Za-z_0-9.]+", "", rest).strip()
            if leftover:
                raise CodegenError(
                    f"PROC SGPANEL PANELBY option(s) ({leftover.upper()}) are not supported "
                    "(supported: ROWS=, COLUMNS=, LAYOUT=, UNISCALE=)"
                )
        layout = opts.get("layout", "lattice")
        if layout not in ("lattice", "panel"):
            raise CodegenError(
                f"PROC SGPANEL PANELBY LAYOUT={layout.upper()} is not supported "
                "(supported: LATTICE, PANEL)"
            )
        uniscale = opts.get("uniscale", "all")
        if uniscale != "all":
            raise CodegenError(
                "PROC SGPANEL requires UNISCALE=ALL (shared axes); "
                f"UNISCALE={uniscale.upper()} is not supported"
            )
        grid: dict[str, int | None] = {"rows": None, "cols": None}
        for key, out_key in (("rows", "rows"), ("columns", "cols")):
            if key in opts:
                try:
                    grid[out_key] = int(float(opts[key]))
                except ValueError:
                    raise CodegenError(f"PROC SGPANEL PANELBY {key.upper()}= requires an integer")
                if grid[out_key] is not None and grid[out_key] <= 0:
                    raise CodegenError(f"PROC SGPANEL PANELBY {key.upper()}= must be positive")
        return names, grid

    def _gen_proc_sgpanel(self, proc: A.ProcStep):
        dsname = self._resolve_ds(proc)
        plots = [
            self._parse_sgplot_stmt(ckw, raw)
            for ckw, raw in proc.clauses
            if ckw in self._SGPLOT_KINDS
        ]
        if not plots:
            raise CodegenError(
                "PROC SGPANEL requires at least one SCATTER/SERIES/VBAR/HBAR/HISTOGRAM/DENSITY/VBOX/HBOX/REFLINE statement"
            )
        panel_raw = self._clause(proc, "panelby")
        if panel_raw is None:
            raise CodegenError("PROC SGPANEL requires a PANELBY statement")
        for ckw, _ in proc.clauses:
            if ckw not in self._SGPLOT_KINDS and ckw not in ("panelby", "where"):
                raise CodegenError(
                    f"PROC SGPANEL: unsupported {ckw.upper()} statement; "
                    "supported statements are PANELBY plus the SGPLOT plot statements"
                )
        panel_vars, grid = self._parse_panelby_clause(panel_raw)
        self.sgpanel_counter += 1
        out_path = proc.options.get("out")
        if not isinstance(out_path, str):
            out_path = f"sgpanel_{self.sgpanel_counter}.png"
        title = proc.options.get("title") if isinstance(proc.options.get("title"), str) else None
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(
            f"_r.proc_sgpanel_render(_df, {plots!r}, {panel_vars!r}, {out_path!r}, "
            f"title={title!r}, rows={grid['rows']!r}, cols={grid['cols']!r})"
        )

    @staticmethod
    def _parse_sgscatter_matrix(raw: str | None) -> list:
        body, sep, rest = CodeGen._strip_stmt_keyword(raw, "matrix").partition("/")
        if sep and rest.strip():
            raise CodegenError(
                f"PROC SGSCATTER MATRIX options ({rest.strip().upper()}) are not supported"
            )
        names = [n.lower() for n in re.findall(r"[A-Za-z_]\w*", body)]
        if len(names) < 2:
            raise CodegenError("PROC SGSCATTER MATRIX requires at least two variables")
        return names

    @staticmethod
    def _parse_sgscatter_plot(raw: str | None) -> list:
        body, sep, rest = CodeGen._strip_stmt_keyword(raw, "plot").partition("/")
        if sep and rest.strip():
            raise CodegenError(
                f"PROC SGSCATTER PLOT options ({rest.strip().upper()}) are not supported"
            )
        pairs = []
        for token in body.split():
            if "=" in token:
                raise CodegenError(
                    "PROC SGSCATTER PLOT group overlays (Y*X=group) are not supported; "
                    "give bare Y*X pairs"
                )
            parts = token.split("*")
            if len(parts) != 2 or not all(re.fullmatch(r"[A-Za-z_]\w*", p or "") for p in parts):
                raise CodegenError(
                    f"PROC SGSCATTER PLOT expects Y*X pairs (got {token!r})"
                )
            pairs.append((parts[0].lower(), parts[1].lower()))
        if not pairs:
            raise CodegenError("PROC SGSCATTER PLOT requires at least one Y*X pair")
        return pairs

    @staticmethod
    def _parse_sgscatter_compare(raw: str | None) -> dict:
        text = CodeGen._strip_stmt_keyword(raw, "compare")
        m = re.fullmatch(r"([A-Za-z_]\w*)\s*=\s*\(([^)]*)\)", text)
        if not m:
            raise CodegenError(
                "PROC SGSCATTER COMPARE requires the form COMPARE y = (x1 x2 ...)"
            )
        xs = [n.lower() for n in re.findall(r"[A-Za-z_]\w*", m.group(2))]
        if not xs:
            raise CodegenError("PROC SGSCATTER COMPARE requires at least one X variable")
        return {"y": m.group(1).lower(), "xs": xs}

    def _gen_proc_sgscatter(self, proc: A.ProcStep):
        dsname = self._resolve_ds(proc)
        spec: dict = {}
        for ckw, raw in proc.clauses:
            if ckw == "matrix":
                if "matrix" in spec:
                    raise CodegenError("PROC SGSCATTER supports only one MATRIX statement")
                spec["matrix"] = self._parse_sgscatter_matrix(raw)
            elif ckw == "plot":
                spec.setdefault("plots", []).extend(self._parse_sgscatter_plot(raw))
            elif ckw == "compare":
                spec.setdefault("compares", []).append(self._parse_sgscatter_compare(raw))
            elif ckw == "where":
                continue
            else:
                raise CodegenError(
                    f"PROC SGSCATTER: unsupported {ckw.upper()} statement; "
                    "supported statements are MATRIX, PLOT, COMPARE"
                )
        if not spec:
            raise CodegenError("PROC SGSCATTER requires a MATRIX, PLOT, or COMPARE statement")
        self.sgscatter_counter += 1
        out_path = proc.options.get("out")
        if not isinstance(out_path, str):
            out_path = f"sgscatter_{self.sgscatter_counter}.png"
        title = proc.options.get("title") if isinstance(proc.options.get("title"), str) else None
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(f"_r.proc_sgscatter_render(_df, {spec!r}, {out_path!r}, title={title!r})")

    @staticmethod
    def _parse_plot_pairs(raw: str | None, label: str, symbols: bool = False) -> list:
        """Parse legacy ``PLOT y*x='c' ...`` pair lists (PROC PLOT).

        With ``symbols=False`` (PROC GPLOT) an inline ``=`` is rejected:
        symbols come from SYMBOL statements instead.
        """
        pairs = []
        for token in CodeGen._strip_stmt_keyword(raw, "plot").split():
            m = re.fullmatch(r"([A-Za-z_]\w*)\*([A-Za-z_]\w*)(?:=(?:'(.?)'|\"(.?)\"))?", token)
            if not m:
                raise CodegenError(f"PROC {label} PLOT expects Y*X pairs (got {token!r})")
            sym = m.group(3) if m.group(3) is not None else m.group(4)
            if sym is not None and not symbols:
                raise CodegenError(
                    f"PROC {label} PLOT takes bare Y*X pairs; "
                    "inline symbols belong to PROC PLOT, not GPLOT"
                )
            pairs.append((m.group(1).lower(), m.group(2).lower(), sym or "*"))
        if not pairs:
            raise CodegenError(f"PROC {label} PLOT requires at least one Y*X pair")
        return pairs

    def _gen_proc_plot(self, proc: A.ProcStep):
        dsname = self._resolve_ds(proc)
        plots = []
        for ckw, raw in proc.clauses:
            if ckw == "plot":
                plots.extend(self._parse_plot_pairs(raw, "PLOT", symbols=True))
            elif ckw == "where":
                continue
            else:
                raise CodegenError(
                    f"PROC PLOT: unsupported {ckw.upper()} statement; "
                    "supported statements are PLOT"
                )
        if not plots:
            raise CodegenError("PROC PLOT requires a PLOT statement (e.g. PLOT y*x;)")
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(f"_r.proc_plot_text(_df, {plots!r})")

    @staticmethod
    def _parse_gplot_symbol(raw: str | None) -> dict:
        """Parse ``SYMBOLn I=JOIN V=STAR ...`` into {i, v}; other options fail."""
        sym: dict[str, str] = {}
        text = re.sub(r"(?i)^symbol\d*", "", (raw or "").strip()).strip().rstrip(";").strip()
        for token in text.split():
            if "=" not in token:
                raise CodegenError(f"PROC GPLOT SYMBOL option {token!r} requires a value")
            key, _, value = token.partition("=")
            key = key.lower()
            if key == "i":
                if value.lower() not in ("join", "none"):
                    raise CodegenError(
                        f"PROC GPLOT SYMBOL I={value.upper()} is not supported "
                        "(supported: JOIN, NONE)"
                    )
                sym["i"] = value.lower()
            elif key == "v":
                word = value.strip("'\"")
                if len(word) == 1:
                    sym["v"] = word
                elif word.lower() in ("dot", "point", "star", "circle", "plus", "x",
                                       "square", "diamond", "triangle"):
                    sym["v"] = word.lower()
                else:
                    raise CodegenError(
                        f"PROC GPLOT SYMBOL V={value.upper()} is not supported "
                        "(use a single marker character or DOT/STAR/CIRCLE/PLUS/X/SQUARE/DIAMOND/TRIANGLE)"
                    )
            else:
                raise CodegenError(
                    f"PROC GPLOT SYMBOL {key.upper()}= is not supported "
                    "(supported: I=, V=)"
                )
        return sym

    def _gen_proc_gplot(self, proc: A.ProcStep):
        dsname = self._resolve_ds(proc)
        plots = []
        symbols: dict[int, dict] = {}
        for ckw, raw in proc.clauses:
            if ckw == "plot":
                body, sep, rest = self._strip_stmt_keyword(raw, "plot").partition("/")
                if sep:
                    opts = [o for o in rest.split() if o]
                    bad = [o for o in opts if o.lower() != "overlay"]
                    if bad:
                        raise CodegenError(
                            f"PROC GPLOT PLOT option(s) ({' '.join(bad).upper()}) are not supported "
                            "(PLOT pairs are always overlaid)"
                        )
                for token in body.split():
                    parts = token.split("*")
                    if len(parts) != 2 or not all(re.fullmatch(r"[A-Za-z_]\w*", p or "") for p in parts):
                        raise CodegenError(f"PROC GPLOT PLOT expects Y*X pairs (got {token!r})")
                    plots.append((parts[0].lower(), parts[1].lower()))
            elif ckw == "where":
                continue
            elif re.fullmatch(r"symbol\d*", ckw):
                m = re.fullmatch(r"symbol(\d*)", ckw)
                idx = int(m.group(1)) - 1 if m.group(1) else 0
                if idx < 0:
                    raise CodegenError("PROC GPLOT SYMBOL numbering starts at 1")
                symbols[idx] = self._parse_gplot_symbol(raw)
            else:
                raise CodegenError(
                    f"PROC GPLOT: unsupported {ckw.upper()} statement; "
                    "supported statements are PLOT, SYMBOL"
                )
        if not plots:
            raise CodegenError("PROC GPLOT requires a PLOT statement (e.g. PLOT y*x;)")
        sym_list = [symbols.get(i, {}) for i in range(len(plots))]
        self.gplot_counter += 1
        out_path = proc.options.get("out")
        if not isinstance(out_path, str):
            out_path = f"gplot_{self.gplot_counter}.png"
        title = proc.options.get("title") if isinstance(proc.options.get("title"), str) else None
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(f"_r.proc_gplot_render(_df, {plots!r}, {sym_list!r}, {out_path!r}, title={title!r})")

    @staticmethod
    def _parse_gchart_stmt(ckw: str, raw: str | None) -> dict:
        """Parse ``VBAR/HBAR/PIE var [/ SUMVAR= TYPE=]``."""
        body, sep, rest = CodeGen._strip_stmt_keyword(raw, ckw).partition("/")
        names = [n.lower() for n in re.findall(r"[A-Za-z_]\w*", body)]
        if len(names) != 1:
            raise CodegenError(f"PROC GCHART {ckw.upper()} requires exactly one variable")
        chart = {"kind": ckw, "var": names[0], "sumvar": None, "type": "freq"}
        if sep:
            for key, value in re.findall(r"([A-Za-z_]\w*)\s*=\s*([A-Za-z_0-9.]+)", rest):
                key = key.lower()
                if key == "sumvar":
                    chart["sumvar"] = value.lower()
                elif key == "type":
                    chart["type"] = value.lower()
                else:
                    raise CodegenError(
                        f"PROC GCHART {key.upper()}= is not supported "
                        "(supported: SUMVAR=, TYPE=)"
                    )
            leftover = re.sub(r"[A-Za-z_]\w*\s*=\s*[A-Za-z_0-9.]+", "", rest).strip()
            if leftover:
                raise CodegenError(
                    f"PROC GCHART option(s) ({leftover.upper()}) are not supported "
                    "(supported: SUMVAR=, TYPE=)"
                )
        if chart["type"] not in ("freq", "sum", "mean", "percent"):
            raise CodegenError(
                f"PROC GCHART TYPE={chart['type'].upper()} is not supported "
                "(supported: FREQ, SUM, MEAN, PERCENT)"
            )
        return chart

    def _gen_proc_gchart(self, proc: A.ProcStep):
        dsname = self._resolve_ds(proc)
        charts = []
        for ckw, raw in proc.clauses:
            if ckw in ("vbar", "hbar", "pie"):
                charts.append(self._parse_gchart_stmt(ckw, raw))
            elif ckw == "where":
                continue
            else:
                raise CodegenError(
                    f"PROC GCHART: unsupported {ckw.upper()} statement; "
                    "supported statements are VBAR, HBAR, PIE"
                )
        if not charts:
            raise CodegenError("PROC GCHART requires a VBAR, HBAR, or PIE statement")
        self.gchart_counter += 1
        out_path = proc.options.get("out")
        if not isinstance(out_path, str):
            out_path = f"gchart_{self.gchart_counter}.png"
        title = proc.options.get("title") if isinstance(proc.options.get("title"), str) else None
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(f"_r.proc_gchart_render(_df, {charts!r}, {out_path!r}, title={title!r})")

    # ---- PROC SHEWHART ----
    # Real SAS SHEWHART supports many chart-type statements (XRCHART,
    # SCHART, PCHART, UCHART, CCHART, IRCHART, ...). This compiler only
    # implements XRCHART (paired X-bar/R charts for variables data with
    # rational subgroups) -- see README.md for the full scope-cut writeup.
    # Any of the other statement names is named explicitly in the error
    # below rather than silently ignored.
    _SHEWHART_UNSUPPORTED_CHARTS = ("schart", "pchart", "uchart", "cchart", "irchart")

    def _gen_proc_shewhart(self, proc: A.ProcStep):
        dsname = self._resolve_ds(proc)
        unsupported = [ckw for ckw, _ in proc.clauses if ckw in self._SHEWHART_UNSUPPORTED_CHARTS]
        if unsupported:
            raise CodegenError(
                f"PROC SHEWHART {unsupported[0].upper()} is not supported by this compiler "
                "(only XRCHART -- paired X-bar and R charts -- is implemented)"
            )
        xrchart_clauses = [raw for ckw, raw in proc.clauses if ckw == "xrchart"]
        if not xrchart_clauses:
            raise CodegenError(
                "PROC SHEWHART requires an XRCHART statement (e.g. XRCHART measurementvar*subgroupvar;)"
            )
        if len(xrchart_clauses) > 1:
            raise CodegenError("PROC SHEWHART supports only a single XRCHART statement")
        m = re.search(r"xrchart\s+([A-Za-z_]\w*)\s*\*\s*([A-Za-z_]\w*)", xrchart_clauses[0], re.I)
        if not m:
            raise CodegenError(
                "PROC SHEWHART XRCHART requires 'measurementvar*subgroupvar' "
                "(e.g. XRCHART weight*lot;)"
            )
        var, subgroup = m.group(1).lower(), m.group(2).lower()

        self.shewhart_counter += 1
        out_path = proc.options.get("out")
        if not isinstance(out_path, str):
            out_path = f"shewhart_{self.shewhart_counter}.png"
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(f"_r.proc_shewhart_xrchart(_df, {var!r}, {subgroup!r}, {out_path!r})")

    def _gen_proc_cusum(self, proc: A.ProcStep):
        dsname = self._resolve_ds(proc)
        var_clause = self._clause(proc, "var")
        if not var_clause:
            raise CodegenError("PROC CUSUM requires a VAR statement")
        if len(var_clause) != 1:
            raise CodegenError("PROC CUSUM supports only a single VAR variable (individual observations, not subgrouped)")
        var_name = var_clause[0][0]

        k_opt = proc.options.get("k")
        k_val = float(k_opt) if k_opt is not None else 0.5
        h_opt = proc.options.get("h")
        h_val = float(h_opt) if h_opt is not None else 5.0
        mu0_opt = proc.options.get("mu0")
        mu0_val = float(mu0_opt) if mu0_opt is not None else None
        sigma0_opt = proc.options.get("sigma0")
        sigma0_val = float(sigma0_opt) if sigma0_opt is not None else None

        self.cusum_counter += 1
        out_path = proc.options.get("out")
        if not isinstance(out_path, str):
            out_path = f"cusum_{self.cusum_counter}.png"

        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(
            f"_r.proc_cusum_fit(_df, {var_name!r}, k={k_val!r}, h={h_val!r}, "
            f"mu0={mu0_val!r}, sigma0={sigma0_val!r}, out_path={out_path!r})"
        )

    def _gen_proc_rank(self, proc: A.ProcStep):
        dsname = self._resolve_ds(proc)
        out = normalize_dsname(proc.options["out"]) if isinstance(proc.options.get("out"), str) else dsname
        var_clause = self._clause(proc, "var")
        if not var_clause:
            raise CodegenError("PROC RANK requires a VAR statement")
        var_list = [n for n, _ in var_clause]
        ranks_clause = self._clause(proc, "ranks")
        rank_names = ranks_clause if ranks_clause else var_list
        by_clause = self._clause(proc, "by")
        ascending = not proc.options.get("descending")

        # TIES= maps to pandas rank method
        ties_map = {"mean": "average", "low": "min", "high": "max",
                    "dense": "dense", "split": "first"}
        ties_raw = str(proc.options.get("ties", "mean")).lower()
        pandas_method = ties_map.get(ties_raw, "average")

        # NORMAL= inverse-normal transformation
        normal_raw = str(proc.options.get("normal", "")).lower()
        normal_valid = {"blom", "tukey", "vw", "rankit"}
        if normal_raw and normal_raw not in normal_valid:
            raise CodegenError(
                f"PROC RANK: NORMAL={normal_raw.upper()} is not supported "
                f"(supported: {', '.join(v.upper() for v in sorted(normal_valid))})"
            )

        self.w(f"_df = ({self._proc_src(proc, dsname)}).copy()")
        self._gen_proc_filters(proc)
        groups = proc.options.get("groups")
        ngroups = None
        if isinstance(groups, (int, float)) or (isinstance(groups, str) and str(groups).isdigit()):
            ngroups = int(groups)
        if by_clause:
            by_list = [n for n, _ in by_clause]
            self.w(f"_rank_src = _df.groupby({by_list!r}, dropna=False)[{var_list!r}]")
        else:
            self.w(f"_rank_src = _df[{var_list!r}]")
        if ngroups:
            # GROUPS=n: 0-based ntile buckets from the average ranks
            self.w(f"_ranked = _rank_src.rank(method='average', ascending={ascending!r}, na_option='keep')")
            self.w(f"_ranked = (((_ranked - 1) * {ngroups} // _ranked.count()).clip(upper={ngroups - 1}).astype('Int64'))")
        elif normal_raw:
            # Compute fractional ranks then apply inverse-normal formula
            self.w(f"_ranked = _rank_src.rank(method={pandas_method!r}, ascending={ascending!r}, na_option='keep')")
            self.w(f"_n = _ranked.count()")
            if normal_raw == "blom":
                self.w(f"_p = (_ranked - 0.375) / (_n + 0.25)")
            elif normal_raw == "tukey":
                self.w(f"_p = (_ranked - 1/3) / (_n + 1/3)")
            else:  # vw or rankit
                self.w(f"_p = (_ranked - 0.5) / _n")
            self.w(f"import scipy.stats as _sst")
            self.w(f"_ranked = _p.apply(lambda s: s.apply(lambda x: _sst.norm.ppf(x) if (x == x and 0 < x < 1) else float('nan')))")
        else:
            self.w(f"_ranked = _rank_src.rank(method={pandas_method!r}, ascending={ascending!r}, na_option='keep')")
        for v, rn in zip(var_list, rank_names):
            self.w(f"_df[{rn!r}] = _ranked[{v!r}]")
        self._store_out(
            proc.options.get("out") if isinstance(proc.options.get("out"), str) else None,
            out, "_df",
        )

    def _gen_proc_standard(self, proc: A.ProcStep):
        dsname = self._resolve_ds(proc)
        out = normalize_dsname(proc.options["out"]) if isinstance(proc.options.get("out"), str) else dsname
        var_clause = self._clause(proc, "var")
        if not var_clause:
            raise CodegenError("PROC STANDARD requires a VAR statement")
        var_list = [n for n, _ in var_clause]
        target_mean = float(proc.options.get("mean", 0))
        target_std = float(proc.options.get("std", 1))
        replace = bool(proc.options.get("replace"))

        self.w(f"_df = ({self._proc_src(proc, dsname)}).copy()")
        self._gen_proc_filters(proc)
        self.w(f"_df = _r.proc_standardize(_df, {var_list!r}, {target_mean!r}, {target_std!r}, {replace!r})")
        self._store_out(
            proc.options.get("out") if isinstance(proc.options.get("out"), str) else None,
            out, "_df",
        )

    def _gen_proc_stdize(self, proc: A.ProcStep):
        self._validate_proc_options(
            proc,
            ("data", "out", "outstat", "method", "location", "scale", "replace", "missing", "obs", "firstobs"),
            "STDIZE",
        )
        self._validate_proc_clauses(proc, ("var", "where"), "STDIZE", "VAR, WHERE")
        dsname = self._resolve_ds(proc)
        out = normalize_dsname(proc.options["out"]) if isinstance(proc.options.get("out"), str) else dsname
        var_clause = self._clause(proc, "var")
        if not var_clause:
            raise CodegenError("PROC STDIZE requires a VAR statement")
        var_list = [n for n, _ in var_clause]
        method_raw = proc.options.get("method", "std")
        if not isinstance(method_raw, str) or not method_raw:
            raise CodegenError("PROC STDIZE METHOD= requires a method name")
        method = method_raw.lower()
        if method not in ("std", "ustd", "mean", "median", "range", "maxabs", "sum", "iqr", "l1"):
            raise CodegenError(
                f"PROC STDIZE METHOD={method_raw.upper()} is not supported "
                "(supported: STD, MEAN, MEDIAN, RANGE, MAXABS, SUM, IQR, L1)"
            )
        location = scale = None
        for key in ("location", "scale"):
            raw = proc.options.get(key)
            if raw is None:
                continue
            try:
                value = float(raw)
            except (TypeError, ValueError):
                raise CodegenError(f"PROC STDIZE {key.upper()}= requires a numeric value")
            if key == "location":
                location = value
            else:
                scale = value
        missing = None
        if proc.options.get("missing") is not None:
            try:
                missing = float(proc.options.get("missing"))
            except (TypeError, ValueError):
                raise CodegenError("PROC STDIZE MISSING= requires a numeric value")
        replace = bool(proc.options.get("replace"))
        outstat_raw = proc.options.get("outstat")
        outstat_name = normalize_dsname(outstat_raw) if isinstance(outstat_raw, str) else None
        self.w(f"_df = ({self._proc_src(proc, dsname)}).copy()")
        self._gen_proc_filters(proc)
        if outstat_name:
            self.w(
                f"_df, _stdize_stats = _r.proc_stdize(_df, {var_list!r}, method={method!r}, "
                f"location={location!r}, scale={scale!r}, replace={replace!r}, "
                f"missing={missing!r}, outstat=True)"
            )
            self._store_out(outstat_raw, outstat_name, "_stdize_stats")
        else:
            self.w(
                f"_df = _r.proc_stdize(_df, {var_list!r}, method={method!r}, "
                f"location={location!r}, scale={scale!r}, replace={replace!r}, missing={missing!r})"
            )
        self._store_out(
            proc.options.get("out") if isinstance(proc.options.get("out"), str) else None,
            out, "_df",
        )

    def _gen_proc_transreg(self, proc: A.ProcStep):
        """PROC TRANSREG — transformation regression / Box-Cox search."""
        self._validate_proc_options(
            proc,
            ("data", "out", "obs", "firstobs"),
            "TRANSREG",
        )
        self._validate_proc_clauses(proc, ("model", "where"), "TRANSREG", "MODEL, WHERE")
        dsname = self._resolve_ds(proc)
        out = normalize_dsname(proc.options["out"]) if isinstance(proc.options.get("out"), str) else dsname

        model_raw = self._clause(proc, "model")
        if not isinstance(model_raw, str) or not model_raw.strip():
            raise CodegenError("PROC TRANSREG requires a MODEL statement")

        model_txt = re.sub(r"/\*.*?\*/", " ", model_raw, flags=re.S).strip().lower()

        # Parse MODEL: lhs_transform(dep_var /option) = rhs_transform(x1 x2 ...)
        model_match = re.match(
            r"(\w+)\s*\(\s*(\w+)([^)]*)\)\s*=\s*(\w+)\s*\(([^)]+)\)", model_txt
        )
        if not model_match:
            raise CodegenError(
                "PROC TRANSREG MODEL statement must be: "
                "transform(depvar /options) = identity(x1 x2 ...) or similar"
            )
        lhs_fn = model_match.group(1).strip()
        dep_var = model_match.group(2).strip()
        lhs_opts = model_match.group(3).strip()
        indep_vars = model_match.group(5).split()

        convenient = "convenient" in lhs_opts or "c" in lhs_opts.split()
        out_var = None
        out_match = re.search(r"out\s*=\s*(\w+)", lhs_opts)
        if out_match:
            out_var = out_match.group(1)

        if lhs_fn not in ("boxcox", "identity", "log", "logit"):
            raise CodegenError(
                f"PROC TRANSREG: transform {lhs_fn.upper()} is not supported "
                "(supported: BOXCOX, IDENTITY, LOG, LOGIT)"
            )

        self.w(f"_df = ({self._proc_src(proc, dsname)}).copy()")
        self._gen_proc_filters(proc)
        self.w(
            f"_df = _r.proc_transreg_fit(_df, {dep_var!r}, {indep_vars!r}, "
            f"transform={lhs_fn!r}, convenient={convenient!r}, out_var={out_var!r})"
        )
        self._store_out(
            proc.options.get("out") if isinstance(proc.options.get("out"), str) else None,
            out, "_df",
        )

    def _gen_proc_hpdmdb(self, proc: A.ProcStep):
        """PROC HPDMDB — High-Performance Data Model Database / data profiling."""
        self._validate_proc_options(
            proc,
            ("data", "out", "outclass", "maxlevels", "obs", "firstobs"),
            "HPDMDB",
        )
        self._validate_proc_clauses(proc, ("class", "var", "id", "where"), "HPDMDB", "CLASS, VAR, ID, WHERE")
        dsname = self._resolve_ds(proc)
        out_raw = proc.options.get("out") or proc.options.get("outclass")
        out = normalize_dsname(out_raw) if isinstance(out_raw, str) else None

        class_clause = self._clause(proc, "class")
        class_vars = [n for n, _ in class_clause] if class_clause else []
        var_clause = self._clause(proc, "var")
        var_names = [n for n, _ in var_clause] if var_clause else []
        id_clause = self._clause(proc, "id")
        id_vars = [n for n, _ in id_clause] if id_clause else []

        if not class_vars and not var_names:
            raise CodegenError("PROC HPDMDB requires at least one CLASS or VAR statement")

        maxlevels_raw = proc.options.get("maxlevels", 25)
        try:
            maxlevels = int(maxlevels_raw)
        except (TypeError, ValueError):
            raise CodegenError("PROC HPDMDB MAXLEVELS= requires an integer")

        self.w(f"_df = ({self._proc_src(proc, dsname)}).copy()")
        self._gen_proc_filters(proc)
        self.w(
            f"_dmdb_out = _r.proc_hpdmdb_fit(_df, {class_vars!r}, {var_names!r}, "
            f"{id_vars!r}, maxlevels={maxlevels!r})"
        )
        if out:
            self._store_out(out_raw, out, "_dmdb_out")

    def _gen_proc_hpimpute(self, proc: A.ProcStep):
        """PROC HPIMPUTE — High-Performance missing value imputation."""
        self._validate_proc_options(
            proc,
            ("data", "out", "method", "constant", "obs", "firstobs"),
            "HPIMPUTE",
        )
        self._validate_proc_clauses(proc, ("input", "class", "where"), "HPIMPUTE", "INPUT, CLASS, WHERE")
        dsname = self._resolve_ds(proc)
        out_raw = proc.options.get("out")
        out = normalize_dsname(out_raw) if isinstance(out_raw, str) else dsname

        # INPUT var /LEVEL=INT  for continuous variables
        input_clauses = [(k, v) for k, v in proc.clauses if k == "input"]
        int_vars = []
        for _, inp_raw in input_clauses:
            inp_text = str(inp_raw).rstrip(";").split("/")[0].strip()
            inp_parts = inp_text.split()
            if inp_parts and inp_parts[0].lower() == "input":
                inp_parts = inp_parts[1:]
            int_vars.extend(v.lower() for v in inp_parts if v)

        # CLASS var  for nominal variables
        class_clause = self._clause(proc, "class")
        nom_vars = [n for n, _ in class_clause] if class_clause else []

        if not int_vars and not nom_vars:
            raise CodegenError("PROC HPIMPUTE requires at least one INPUT or CLASS statement")

        method_raw = proc.options.get("method", "mean")
        method = str(method_raw).lower()
        if method not in ("mean", "median", "midrange", "mode", "constant"):
            raise CodegenError(
                f"PROC HPIMPUTE: METHOD={method_raw.upper()} is not supported "
                "(supported: MEAN, MEDIAN, MIDRANGE, MODE, CONSTANT)"
            )
        constant = None
        if method == "constant":
            const_raw = proc.options.get("constant")
            if const_raw is None:
                raise CodegenError("PROC HPIMPUTE: METHOD=CONSTANT requires CONSTANT=")
            try:
                constant = float(const_raw)
            except (TypeError, ValueError):
                raise CodegenError("PROC HPIMPUTE: CONSTANT= requires a numeric value")

        self.w(f"_df = ({self._proc_src(proc, dsname)}).copy()")
        self._gen_proc_filters(proc)
        self.w(
            f"_df = _r.proc_hpimpute_fit(_df, {int_vars!r}, {nom_vars!r}, "
            f"method={method!r}, constant={constant!r})"
        )
        self._store_out(out_raw, out, "_df")

    def _gen_proc_hpkde(self, proc: A.ProcStep):
        """PROC HPKDE — Kernel Density Estimation.

        Syntax:
          proc hpkde data=ds;
            var x1 x2;
            output out=densout;
          run;

        Options (proc-level):
          BANDWIDTH=<value>   kernel bandwidth (default: Silverman's rule)
          NGRID=<n>           number of density grid points (default 100)

        Output: OUT= long-format dataset with _VAR_, _VALUE_, _DENSITY_."""
        dsname = self._resolve_ds(proc)
        var_clause = self._clause(proc, "var")
        if not var_clause:
            raise CodegenError("PROC HPKDE requires a VAR statement")
        var_list = [n for n, _ in var_clause]
        bw_raw = proc.options.get("bandwidth") or proc.options.get("bw")
        bandwidth = float(bw_raw) if bw_raw is not None else None
        ngrid_raw = proc.options.get("ngrid")
        ngrid = int(ngrid_raw) if ngrid_raw is not None else 100
        output_clause = self._clause(proc, "output")
        out = None
        out_raw = None
        if output_clause and output_clause.get("out"):
            out = output_clause["out"]
            out_raw = output_clause.get("out_raw")
        elif isinstance(proc.options.get("out"), str):
            out = normalize_dsname(proc.options["out"])
            out_raw = proc.options["out"]
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(
            f"_density = _r.proc_hpkde_fit(_df, {var_list!r}, "
            f"bandwidth={bandwidth!r}, ngrid={ngrid!r})"
        )
        if out:
            self._store_out(out_raw, out, "_density")

    def _gen_proc_scorecard(self, proc: A.ProcStep):
        """PROC SCORECARD — credit scorecard points via logistic regression.

        Syntax:
          proc scorecard data=binned_ds;
            model y = woe_x1 woe_x2;
            score pdo=20 odds=1 points=600;
            output out=scored;
          run;

        SCORE statement options (or proc-level options):
          PDO=<value>     points to double the odds (default 20)
          ODDS=<value>    baseline odds at POINTS (default 1.0)
          POINTS=<value>  score at baseline odds (default 600)

        Returns scored dataset with _SCORE_ column."""
        dsname = self._resolve_ds(proc)
        model_raw = self._clause(proc, "model")
        if not model_raw:
            raise CodegenError("PROC SCORECARD requires a MODEL statement")
        y, xs = self._parse_model_stmt(model_raw)
        # SCORE statement or proc options for PDO/ODDS/POINTS
        score_clause = self._clause(proc, "score")
        score_text = str(score_clause).rstrip(";") if score_clause else ""
        def _score_opt(name, default):
            m = re.search(rf"(?i)\b{name}\s*=\s*([\d.]+)", score_text)
            if m:
                return float(m.group(1))
            raw = proc.options.get(name.lower())
            return float(raw) if raw is not None else default
        pdo = _score_opt("PDO", 20.0)
        odds = _score_opt("ODDS", 1.0)
        points = _score_opt("POINTS", 600.0)
        output_clause = self._clause(proc, "output")
        out = None
        out_raw = None
        if output_clause and output_clause.get("out"):
            out = output_clause["out"]
            out_raw = output_clause.get("out_raw")
        elif isinstance(proc.options.get("out"), str):
            out = normalize_dsname(proc.options["out"])
            out_raw = proc.options["out"]
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(
            f"_scored = _r.proc_scorecard_fit(_df, {y!r}, {xs!r}, "
            f"pdo={pdo!r}, odds={odds!r}, points={points!r})"
        )
        if out:
            self._store_out(out_raw, out, "_scored")

    def _gen_proc_adaptivereg(self, proc: A.ProcStep):
        """PROC ADAPTIVEREG — Multivariate Adaptive Regression Splines (MARS).

        Syntax:
          proc adaptivereg data=ds;
            model y = x1 x2 / degree=2 nk=21;
            output out=predicted p=p_y;
          run;

        Options (proc-level or MODEL slash options):
          DEGREE=<n>     maximum interaction degree (1=additive, 2=pairwise)
          NK=<n>         maximum number of knots (default 21)

        OUTPUT OUT= adds predicted-value column (P= names it)."""
        dsname = self._resolve_ds(proc)
        model_raw = self._clause(proc, "model")
        if not model_raw:
            raise CodegenError("PROC ADAPTIVEREG requires a MODEL statement")
        y, xs = self._parse_model_stmt(model_raw)
        model_text = str(model_raw).rstrip(";")
        # DEGREE= and NK= from model /option text or proc options
        degree_raw = proc.options.get("degree")
        if degree_raw is None:
            m = re.search(r"\bdegree\s*=\s*(\d+)", model_text, re.I)
            degree_raw = m.group(1) if m else None
        degree = int(degree_raw) if degree_raw is not None else 1
        nk_raw = proc.options.get("nk") or proc.options.get("maxknots")
        if nk_raw is None:
            m = re.search(r"\bnk\s*=\s*(\d+)", model_text, re.I)
            nk_raw = m.group(1) if m else None
        nk = int(nk_raw) if nk_raw is not None else 21
        output_clause = self._clause(proc, "output")
        out = None
        out_raw = None
        out_stats_lit = "None"
        if output_clause and output_clause.get("out"):
            out = output_clause["out"]
            out_raw = output_clause.get("out_raw")
            out_stats_lit = repr(self._output_stat_dict(output_clause))
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(
            f"_scored = _r.proc_adaptivereg_fit(_df, {y!r}, {xs!r}, "
            f"degree={degree!r}, nk={nk!r}, out_stats={out_stats_lit})"
        )
        if out:
            self._store_out(out_raw, out, "_scored")

    def _gen_proc_plm(self, proc: A.ProcStep):
        """PROC PLM — score data using a previously stored model.

        Syntax:
          proc plm restore=item_name;
            score data=ds out=scored predicted=p_y;
          run;

        RESTORE= names the item stored via STORE statement in a prior
        modelling proc (HPSPLIT/HPFOREST/etc.).  The SCORE statement's
        OUT= names the output dataset; PREDICTED= names the prediction
        column (default _PREDICTED_)."""
        item_raw = proc.options.get("restore") or proc.options.get("item")
        if not item_raw:
            raise CodegenError("PROC PLM requires a RESTORE= (or ITEM=) option")
        item = str(item_raw).strip("'\"")
        # SCORE statement: DATA= (overrides proc DATA=), OUT=, PREDICTED=
        score_clause = self._clause(proc, "score")
        score_text = str(score_clause).rstrip(";") if score_clause else ""
        # DATA= in SCORE statement overrides proc-level DATA=
        score_data_m = re.search(
            r"\bdata\s*=\s*([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)?)", score_text, re.I
        )
        if score_data_m:
            dsname = normalize_dsname(score_data_m.group(1))
        else:
            dsname = self._resolve_ds(proc)
        pred_m = re.search(r"\bpredicted\s*=\s*(\w+)", score_text, re.I)
        pred_col = pred_m.group(1).lower() if pred_m else None
        out_m = re.search(
            r"\bout\s*=\s*([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)?)", score_text, re.I
        )
        out = normalize_dsname(out_m.group(1)) if out_m else None
        out_raw = out_m.group(1) if out_m else None
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(
            f"_scored = _r.proc_plm_score(_df, {item!r}, "
            f"out_pred_col={pred_col!r})"
        )
        if out:
            self._store_out(out_raw, out, "_scored")

    def _gen_proc_optex(self, proc: A.ProcStep):
        """Generate a focused D-optimal exact design with PROC OPTEX."""
        self._validate_proc_options(
            proc,
            ("data", "seed", "obs", "firstobs"),
            "OPTEX",
        )
        self._validate_proc_clauses(proc, ("model", "generate", "where"), "OPTEX", "MODEL, GENERATE, WHERE")
        if not isinstance(proc.options.get("data"), str) or not proc.options.get("data"):
            raise CodegenError("PROC OPTEX requires DATA=")
        model_raw = self._clause(proc, "model")
        if not isinstance(model_raw, str) or not model_raw.strip():
            raise CodegenError("PROC OPTEX requires a MODEL statement")
        model_text = re.sub(r"/\*.*?\*/", " ", model_raw, flags=re.S).strip()
        if "/" in model_text:
            raise CodegenError(
                "PROC OPTEX supports only main-effect MODEL terms; "
                "MODEL options and interactions are not supported"
            )
        # A bare whitespace/comma-separated list is the complete focused
        # grammar.  Reject punctuation instead of silently dropping an
        # interaction or a response variable.
        model_for_tokens = model_text.replace(",", " ")
        model_names = re.findall(r"[A-Za-z_]\w*", model_for_tokens)
        leftover = re.sub(r"[A-Za-z_]\w*", "", model_for_tokens).strip()
        if not model_names or leftover or "*" in model_text:
            raise CodegenError(
                "PROC OPTEX MODEL accepts numeric main-effect names only; "
                "interactions and response syntax are not supported"
            )
        if len(set(model_names)) != len(model_names):
            raise CodegenError("PROC OPTEX MODEL variables must be unique")

        generate_raw = self._clause(proc, "generate")
        if not isinstance(generate_raw, str) or not generate_raw.strip():
            raise CodegenError("PROC OPTEX requires a GENERATE N=... OUT=... statement")
        generate_text = self._strip_stmt_keyword(generate_raw, "generate")
        generate_text = re.sub(r"/\*.*?\*/", " ", generate_text, flags=re.S).strip()
        if "/" in generate_text:
            raise CodegenError("PROC OPTEX GENERATE options after '/' are not supported")
        option_re = re.compile(
            r"\b(n|out)\s*=\s*([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)?|[-+]?\d+)",
            flags=re.I,
        )
        pairs = [(m.group(1).lower(), m.group(2)) for m in option_re.finditer(generate_text)]
        if not pairs:
            raise CodegenError("PROC OPTEX GENERATE requires N= and OUT=")
        remainder = option_re.sub("", generate_text).strip()
        if remainder:
            raise CodegenError(
                "PROC OPTEX GENERATE accepts only N= and OUT= options"
            )
        values: dict[str, str] = {}
        for key, value in pairs:
            if key in values:
                raise CodegenError(f"PROC OPTEX GENERATE specifies {key.upper()}= more than once")
            values[key] = value
        if "n" not in values or "out" not in values:
            raise CodegenError("PROC OPTEX GENERATE requires both N= and OUT=")
        try:
            design_n = int(values["n"])
        except (TypeError, ValueError):
            raise CodegenError("PROC OPTEX GENERATE N= requires a positive integer")
        if design_n < 1:
            raise CodegenError("PROC OPTEX GENERATE N= requires a positive integer")
        out_raw = values["out"]
        if not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)?", out_raw):
            raise CodegenError("PROC OPTEX GENERATE OUT= requires a dataset name")
        out = normalize_dsname(out_raw)
        seed_raw = proc.options.get("seed", 1)
        if seed_raw is True:
            raise CodegenError("PROC OPTEX SEED= requires an integer")
        try:
            seed_value = float(seed_raw)
        except (TypeError, ValueError, OverflowError):
            raise CodegenError("PROC OPTEX SEED= requires an integer")
        if not math.isfinite(seed_value) or not seed_value.is_integer():
            raise CodegenError("PROC OPTEX SEED= requires an integer")
        seed = int(seed_value)
        if seed < 0:
            raise CodegenError("PROC OPTEX SEED= must be non-negative")

        dsname = self._resolve_ds(proc)
        self.w(f"_df = ({self._proc_src(proc, dsname)}).copy()")
        self._gen_proc_filters(proc)
        self.w(
            f"_df = _r.proc_optex(_df, {model_names!r}, {design_n!r}, seed={seed!r})"
        )
        self._store_out(out_raw, out, "_df")

    def _gen_proc_timeid(self, proc: A.ProcStep):
        """Generate the focused sorted-date TIMEID report."""
        self._validate_proc_options(
            proc, ("data", "obs", "firstobs", "interval"), "TIMEID"
        )
        self._validate_proc_clauses(proc, ("id", "where"), "TIMEID", "ID, WHERE")
        id_clause = self._clause(proc, "id")
        id_var = None
        clause_interval = None
        if isinstance(id_clause, str):
            body = self._strip_stmt_keyword(id_clause, "id")
            body = re.sub(r"/\*.*?\*/", " ", body, flags=re.S).strip()
            match = re.match(r"^([A-Za-z_]\w*)(.*)$", body, flags=re.S)
            if not match:
                raise CodegenError("PROC TIMEID ID requires a date/datetime variable")
            id_var = match.group(1).lower()
            tail = match.group(2).strip()
            if tail:
                interval_match = re.fullmatch(
                    r"interval\s*=\s*([A-Za-z_]\w*)", tail, flags=re.I
                )
                if not interval_match:
                    raise CodegenError(
                        "PROC TIMEID ID accepts only INTERVAL=DAY|WEEK|MONTH|QTR|YEAR"
                    )
                clause_interval = interval_match.group(1).upper()
        elif id_clause:
            names = [n for n, _ in id_clause]
            if len(names) != 1:
                raise CodegenError("PROC TIMEID ID requires exactly one date/datetime variable")
            id_var = str(names[0]).lower()
        if not id_var:
            raise CodegenError("PROC TIMEID requires an ID date/datetime statement")

        option_interval = proc.options.get("interval")
        if option_interval is None:
            option_interval = None
        elif option_interval is True or not str(option_interval).strip():
            raise CodegenError("PROC TIMEID INTERVAL= requires an interval name")
        else:
            option_interval = str(option_interval).strip().upper()
        if clause_interval is not None and option_interval is not None:
            raise CodegenError("PROC TIMEID INTERVAL= may be specified only once")
        interval = clause_interval or option_interval
        if interval is not None and interval not in ("DAY", "WEEK", "MONTH", "QTR", "YEAR"):
            raise CodegenError(
                f"PROC TIMEID INTERVAL={interval} is not supported "
                "(supported: DAY, WEEK, MONTH, QTR, YEAR)"
            )
        dsname = self._resolve_ds(proc)
        self.w(f"_df = ({self._proc_src(proc, dsname)}).copy()")
        self._gen_proc_filters(proc)
        self.w(
            f"_r.proc_timeid(_df, {id_var!r}, interval={interval!r})"
        )

    def _gen_proc_trantab(self, proc: A.ProcStep):
        """Generate focused named TRANSLATE table definitions."""
        self._validate_proc_options(proc, ("table", "name"), "TRANTAB")
        clauses = [payload for key, payload in proc.clauses if key == "translate"]
        if not clauses:
            raise CodegenError("PROC TRANTAB requires a TRANSLATE statement")
        unknown = [key for key, _payload in proc.clauses if key != "translate"]
        if unknown:
            raise CodegenError(
                "PROC TRANTAB: unsupported "
                + ", ".join(sorted({str(key).upper() for key in unknown}))
                + " statement; supported statements are TRANSLATE"
            )

        def read_literal(text: str, label: str) -> str:
            value = text.strip()
            if not value:
                raise CodegenError(f"PROC TRANTAB {label} mapping is empty")
            # SAS doubled quotes are not Python string escapes.
            if value.startswith("'") and value.endswith("'"):
                value = value.replace("''", "'")
            elif value.startswith('"') and value.endswith('"'):
                value = value.replace('""', '"')
            if value[:1] in ("'", '"'):
                quote = value[0]
                if len(value) < 2 or value[-1] != quote:
                    raise CodegenError(f"PROC TRANTAB {label} mapping is not a valid string literal")
                # SAS represents an embedded quote by doubling it.  Decode
                # that form directly rather than feeding it to Python's
                # different backslash/escape rules.
                return value[1:-1].replace(quote * 2, quote)
            if re.fullmatch(r"[A-Za-z_]\w*", value):
                return value
            raise CodegenError(
                f"PROC TRANTAB {label} mapping must be a quoted string or simple name"
            )

        def read_value(text: str, position: int = 0):
            while position < len(text) and text[position].isspace():
                position += 1
            if position >= len(text):
                raise CodegenError("PROC TRANTAB TRANSLATE is missing a mapping value")
            if text[position] == "(":
                depth = 0
                end = None
                quote = None
                index = position
                while index < len(text):
                    char = text[index]
                    if quote is not None:
                        if char == quote:
                            if index + 1 < len(text) and text[index + 1] == quote:
                                index += 2
                                continue
                            quote = None
                        index += 1
                        continue
                    if char in ("'", '"'):
                        quote = char
                    elif char == "(":
                        depth += 1
                    elif char == ")":
                        depth -= 1
                        if depth == 0:
                            end = index
                            break
                    index += 1
                if end is None:
                    raise CodegenError("PROC TRANTAB TRANSLATE has an unterminated parenthesized mapping")
                return text[position + 1:end].strip(), end + 1
            if text[position] in ("'", '"'):
                quote = text[position]
                end = position + 1
                while end < len(text):
                    if text[end] == quote:
                        if end + 1 < len(text) and text[end + 1] == quote:
                            end += 2
                            continue
                        return text[position:end + 1], end + 1
                    end += 1
                raise CodegenError("PROC TRANTAB TRANSLATE has an unterminated string mapping")
            end = position
            while end < len(text) and not text[end].isspace():
                end += 1
            return text[position:end], end

        default_name = proc.options.get("table") or proc.options.get("name") or "default"
        if not isinstance(default_name, str) or not re.fullmatch(r"[A-Za-z_]\w*", default_name):
            raise CodegenError("PROC TRANTAB TABLE= requires a one-level name")
        default_name = default_name.lower()

        for raw in clauses:
            text = self._strip_stmt_keyword(raw, "translate")
            text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S).strip()
            first_open = text.find("(")
            if first_open < 0:
                # Also accept the compact keyword form
                # ``TRANSLATE [name] FROM='...' TO='...'``.  The
                # parenthesized form above remains the documented spelling;
                # this branch is useful when a table is generated from
                # another NLS tool.
                from_match = re.search(r"(?is)\bfrom\s*=", text)
                to_match = re.search(r"(?is)\bto\s*=", text)
                if not from_match or not to_match or to_match.start() < from_match.end():
                    raise CodegenError(
                        "PROC TRANTAB TRANSLATE requires the form TRANSLATE [name] (from) TO (to)"
                    )
                prefix = text[:from_match.start()].strip()
                if prefix.lower() in ("from", "from="):
                    prefix = ""
                if prefix:
                    prefix_match = re.fullmatch(
                        r"(?:table\s*=\s*)?([A-Za-z_]\w*)", prefix, flags=re.I
                    )
                    if not prefix_match:
                        raise CodegenError("PROC TRANTAB TRANSLATE table name is invalid")
                    table_name = prefix_match.group(1).lower()
                else:
                    table_name = default_name
                from_text, after_from = read_value(text, from_match.end())
                tail = text[after_from:]
                tail_from = re.search(r"(?is)\bto\s*=", tail)
                if not tail_from:
                    raise CodegenError("PROC TRANTAB TRANSLATE requires TO=...")
                to_text, after_to = read_value(tail, tail_from.end())
                if tail[after_to:].strip():
                    raise CodegenError("PROC TRANTAB TRANSLATE has trailing text")
                from_value = read_literal(from_text, "FROM")
                to_value = read_literal(to_text, "TO")
                if len(from_value) > 256 or len(to_value) > 256:
                    raise CodegenError("PROC TRANTAB translation mappings cannot exceed 256 characters")
                self.w(
                    f"_r.proc_trantab({table_name!r}, {from_value!r}, {to_value!r})"
                )
                continue
            prefix = text[:first_open].strip()
            if prefix and prefix.lower() not in ("from", "from="):
                # Accept ``name (from) TO (to)`` as well as the explicit
                # ``name FROM (from) TO (to)`` spelling.  A bare ``from``
                # before the first value is a keyword, not a table name.
                prefix_match = re.fullmatch(
                    r"(?:table\s*=\s*)?([A-Za-z_]\w*)(?:\s+from\s*=?\s*)?", prefix, flags=re.I
                )
                if not prefix_match:
                    raise CodegenError("PROC TRANTAB TRANSLATE table name is invalid")
                table_name = prefix_match.group(1).lower()
            else:
                table_name = default_name
            try:
                from_text, position = read_value(text, first_open)
            except CodegenError:
                raise
            rest = text[position:].strip()
            if not rest:
                raise CodegenError("PROC TRANTAB TRANSLATE requires TO (to)")
            rest_match = re.match(r"(?is)^(to|from)\s*(?:=\s*)?(.*)$", rest)
            if not rest_match:
                raise CodegenError("PROC TRANTAB TRANSLATE requires TO (to)")
            keyword = rest_match.group(1).lower()
            value_text = rest_match.group(2).strip()
            if keyword == "from":
                try:
                    _, after_from = read_value(value_text)
                except CodegenError:
                    raise
                tail = value_text[after_from:].strip()
                tail_match = re.match(r"(?is)^to\s*(?:=\s*)?(.*)$", tail)
                if not tail_match:
                    raise CodegenError("PROC TRANTAB TRANSLATE requires TO (to)")
                to_text_raw = tail_match.group(1).strip()
            else:
                to_text_raw = value_text
            try:
                to_text, after_to = read_value(to_text_raw)
            except CodegenError:
                raise
            if to_text_raw[after_to:].strip():
                raise CodegenError("PROC TRANTAB TRANSLATE has trailing text after TO mapping")
            from_value = read_literal(from_text, "FROM")
            to_value = read_literal(to_text, "TO")
            if len(from_value) > 256 or len(to_value) > 256:
                raise CodegenError("PROC TRANTAB translation mappings cannot exceed 256 characters")
            self.w(
                f"_r.proc_trantab({table_name!r}, {from_value!r}, {to_value!r})"
            )

    def _gen_proc_ginside(self, proc: A.ProcStep):
        """Generate the focused point-in-polygon PROC GINSIDE step."""
        self._validate_proc_options(
            proc,
            (
                "data", "map", "polygon", "polygons", "out",
                "includeborder", "insideonly", "obs", "firstobs",
            ),
            "GINSIDE",
        )
        self._validate_proc_clauses(proc, ("id", "x", "y", "where"), "GINSIDE", "ID, X, Y, WHERE")
        id_clause = self._clause(proc, "id")
        if isinstance(id_clause, str):
            id_text = self._strip_stmt_keyword(id_clause, "id")
            id_names = re.findall(r"[A-Za-z_]\w*", id_text)
            if not id_names or re.sub(r"[A-Za-z_]\w*", "", id_text).strip():
                raise CodegenError("PROC GINSIDE ID accepts one polygon ID variable")
        elif id_clause:
            id_names = [n for n, _ in id_clause]
        else:
            id_names = []
        if len(id_names) != 1:
            raise CodegenError("PROC GINSIDE requires exactly one ID polygon variable")

        def coordinate(key: str) -> str:
            raw = self._clause(proc, key)
            if not isinstance(raw, str):
                raise CodegenError(f"PROC GINSIDE requires an {key.upper()} statement")
            text = self._strip_stmt_keyword(raw, key)
            text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S).strip()
            if not re.fullmatch(r"[A-Za-z_]\w*", text):
                raise CodegenError(
                    f"PROC GINSIDE {key.upper()} accepts one coordinate variable name"
                )
            return text.lower()

        x_name = coordinate("x")
        y_name = coordinate("y")
        if "data" in proc.options and (
            not isinstance(proc.options.get("data"), str)
            or not proc.options.get("data", "").strip()
        ):
            raise CodegenError("PROC GINSIDE DATA= requires a dataset name")
        map_values = [
            (key, proc.options[key])
            for key in ("map", "polygon", "polygons")
            if key in proc.options
        ]
        for key, value in map_values:
            if not isinstance(value, str) or not value.strip():
                raise CodegenError(f"PROC GINSIDE {key.upper()}= requires a dataset name")
        if len({str(value).lower() for _key, value in map_values}) > 1:
            raise CodegenError("PROC GINSIDE specifies more than one polygon dataset option")
        dsname = self._resolve_ds(proc)
        map_key = map_values[0][0] if map_values else None
        if map_key is None:
            map_expr = "None"
        else:
            map_expr, _flat = self._src_for_option(proc, map_key)
        out_raw = proc.options.get("out")
        if out_raw is not None and (
            not isinstance(out_raw, str) or not out_raw.strip()
        ):
            raise CodegenError("PROC GINSIDE OUT= requires a dataset name")
        out = normalize_dsname(out_raw) if out_raw else dsname
        self.w(f"_df = ({self._proc_src(proc, dsname)}).copy()")
        self._gen_proc_filters(proc)
        self.w(
            f"_df = _r.proc_ginside(_df, {map_expr}, datasets=_DS, "
            f"id_var={id_names[0]!r}, x_var={x_name!r}, y_var={y_name!r}, "
            f"include_border={bool(proc.options.get('includeborder'))!r}, "
            f"inside_only={bool(proc.options.get('insideonly'))!r})"
        )
        self._store_out(out_raw, out, "_df")

    def _gen_proc_hpbin(self, proc: A.ProcStep):
        dsname = self._resolve_ds(proc)
        out = normalize_dsname(proc.options["out"]) if isinstance(proc.options.get("out"), str) else dsname
        var_clause = self._clause(proc, "var")
        if not var_clause:
            raise CodegenError("PROC HPBIN requires a VAR statement")
        var_list = [n for n, _ in var_clause]

        numbin_opt = proc.options.get("numbin")
        if isinstance(numbin_opt, (int, float)) or (isinstance(numbin_opt, str) and str(numbin_opt).isdigit()):
            numbin = int(numbin_opt)
        else:
            numbin = 10

        method_opt = proc.options.get("method")
        method = str(method_opt).lower() if method_opt is not None and method_opt is not True else "bucket"
        if method not in ("bucket", "quantile", "woe"):
            raise CodegenError(
                f"PROC HPBIN METHOD={method.upper()} is not supported "
                "(supported: BUCKET, QUANTILE, WOE)"
            )

        # WoE requires a TARGET variable
        target_raw = proc.options.get("target")
        target = str(target_raw).lower() if isinstance(target_raw, str) else None
        if method == "woe" and not target:
            raise CodegenError("PROC HPBIN METHOD=WOE requires TARGET=<response-variable>")

        event_raw = proc.options.get("event")
        event = str(event_raw).strip("'\"") if event_raw else "1"

        self.w(f"_df = ({self._proc_src(proc, dsname)}).copy()")
        self._gen_proc_filters(proc)
        self.w(
            f"_df = _r.proc_hpbin_fit(_df, {var_list!r}, {numbin!r}, {method!r}, "
            f"target={target!r}, event={event!r})"
        )
        self._store_out(
            proc.options.get("out") if isinstance(proc.options.get("out"), str) else None,
            out, "_df",
        )

    def _gen_proc_plan(self, proc: A.ProcStep):
        # PROC PLAN has no DATA= input at all -- like PROC SURVEYSELECT it
        # generates its dataset from scratch, so there's no _resolve_ds
        # call and no _gen_proc_filters (no WHERE/OBS= to apply to nothing).
        seed_opt = proc.options.get("seed")
        seed_val = int(float(seed_opt)) if seed_opt is not None else None

        factors = self._clause(proc, "factors")
        if not factors:
            raise CodegenError("PROC PLAN requires a FACTORS statement")
        if len(factors) != 2:
            raise CodegenError(
                "PROC PLAN only supports exactly two FACTORS (an experimental-unit "
                "factor followed by a treatment factor) -- real SAS PLAN's general "
                "nested/crossed multi-factor FACTORS syntax, and its TREATMENTS/BLOCKS "
                "statements, are not supported"
            )
        (units_name, units_n), (trt_name, trt_k) = factors
        if not isinstance(units_n, int) or units_n <= 0:
            raise CodegenError(f"PROC PLAN: FACTORS {units_name}= must be a positive integer level count")
        if not isinstance(trt_k, int) or trt_k <= 0:
            raise CodegenError(f"PROC PLAN: FACTORS {trt_name}= must be a positive integer level count")
        if units_n % trt_k != 0:
            raise CodegenError(
                f"PROC PLAN: treatment level count ({trt_k}) must evenly divide the "
                f"experimental-unit count ({units_n}) -- unbalanced allocations are not supported"
            )

        output_clause = self._clause(proc, "output")
        out = output_clause.get("out") if output_clause else None
        if not out:
            raise CodegenError("PROC PLAN requires an OUTPUT OUT= statement")

        self.w(
            f"_df = _r.proc_plan_design({units_name!r}, {units_n!r}, {trt_name!r}, {trt_k!r}, "
            f"seed={seed_val!r})"
        )
        self._store_out(output_clause.get("out_raw"), out, "_df")

    def _gen_proc_score(self, proc: A.ProcStep):
        """Generate the focused, metadata-aware PROC SCORE subset.

        The public grammar is intentionally small: ``DATA=``, ``SCORE=`` and
        ``OUT=`` are required; ``TYPE=`` may select ``SCORE``, ``USCORE`` or
        ``PARMS``; ``NOSTD`` suppresses the standard coefficient metadata
        preprocessing; and ``VAR`` plus an optional ``ID`` statement name the
        numeric predictors and copied identifiers.  In particular, this is
        not the permissive historical implementation that treated every row
        of an arbitrary coefficient table as a score: standard SAS OUTSTAT
        rows are selected by ``_TYPE_`` and named by ``_NAME_``/``_MODEL_``
        in the runtime.

        ``WHERE`` and the usual ``OBS=``/``FIRSTOBS=`` DATA= filters remain
        available because they are part of this compiler's common PROC
        surface.  Every other statement/option is rejected at compile time
        rather than being silently ignored.
        """
        var_clauses = [payload for kind, payload in proc.clauses if kind == "var"]
        id_clauses = [payload for kind, payload in proc.clauses if kind == "id"]
        where_clauses = [payload for kind, payload in proc.clauses if kind == "where"]

        # Validate the complete clause surface first.  This is intentionally
        # done before resolving DATA= so a malformed step reports the useful
        # PROC SCORE diagnostic instead of a secondary dataset lookup error.
        for kind, _payload in proc.clauses:
            if kind == "by":
                raise CodegenError(
                    "PROC SCORE does not support the BY statement; this focused "
                    "subset scores the complete DATA= rows with one coefficient set"
                )
            if kind not in {"var", "id", "where"}:
                if kind == "unsupported":
                    raise CodegenError(
                        "PROC SCORE received unsupported VAR/ID syntax; only "
                        "one or more numeric variable names are supported"
                    )
                raise CodegenError(
                    f"PROC SCORE does not support the {kind.upper()} statement; "
                    "supported statements are VAR, ID, and WHERE"
                )
        if len(var_clauses) != 1 or not var_clauses[0]:
            raise CodegenError("PROC SCORE requires one nonempty VAR statement")
        if len(id_clauses) > 1:
            raise CodegenError("PROC SCORE supports at most one ID statement")
        if len(where_clauses) > 1:
            raise CodegenError("PROC SCORE supports at most one WHERE statement")

        var_names = [str(name).lower() for name, _descending in var_clauses[0]]
        if any(descending for _name, descending in var_clauses[0]):
            raise CodegenError("PROC SCORE VAR does not support DESCENDING")
        if len(set(var_names)) != len(var_names):
            raise CodegenError("PROC SCORE VAR statement contains a duplicate variable")
        if any(name in {"_type_", "_name_", "_model_"} for name in var_names):
            raise CodegenError(
                "PROC SCORE VAR may not name coefficient-dataset metadata variables"
            )

        id_vars: list[str] = []
        if id_clauses:
            id_vars = [str(name).lower() for name, _descending in id_clauses[0]]
            if any(descending for _name, descending in id_clauses[0]):
                raise CodegenError("PROC SCORE ID does not support DESCENDING")
            if not id_vars:
                raise CodegenError("PROC SCORE ID statement may not be empty")
            if len(set(id_vars)) != len(id_vars):
                raise CodegenError("PROC SCORE ID statement contains a duplicate variable")

        allowed_options = {
            "data", "score", "out", "type", "nostd", "obs", "firstobs",
            "_data_where", "_data_options", "_extra", "_duplicate_options",
        }
        unknown_options = [key for key in proc.options if key not in allowed_options]
        if unknown_options:
            key = unknown_options[0]
            detail = " (unsupported DATA= option)" if key == "_data_options" else ""
            if key == "_extra":
                detail = " (unexpected PROC option token)"
            raise CodegenError(
                f"PROC SCORE does not support option {key.upper()}{detail}; "
                "supported options are DATA=, SCORE=, OUT=, TYPE=, NOSTD, "
                "OBS=, and FIRSTOBS="
            )
        if proc.options.get("_extra"):
            raise CodegenError(
                "PROC SCORE received unsupported or malformed PROC option "
                f"token(s): {proc.options['_extra']!r}"
            )
        if proc.options.get("_duplicate_options"):
            duplicates = ", ".join(
                sorted({str(key).upper() for key in proc.options["_duplicate_options"]})
            )
            raise CodegenError(
                f"PROC SCORE option(s) may be specified only once: {duplicates}"
            )
        if proc.options.get("_data_options"):
            raise CodegenError(
                "PROC SCORE supports only WHERE=, OBS=, and FIRSTOBS= inside "
                "DATA=; other DATA= options are not supported"
            )

        required_options = ("data", "score", "out")
        for key in required_options:
            value = proc.options.get(key)
            if not isinstance(value, str) or not value.strip() or value.strip() == ";":
                raise CodegenError(f"PROC SCORE requires {key.upper()}=<dataset>")

        out_raw = proc.options["out"].strip()
        out = normalize_dsname(out_raw)

        type_raw = proc.options.get("type")
        if type_raw is None:
            type_filter = None
        elif isinstance(type_raw, str) and type_raw.strip():
            type_filter = type_raw.strip().upper()
            if type_filter not in {"SCORE", "USCORE", "PARMS"}:
                raise CodegenError(
                    f"PROC SCORE does not support TYPE={type_filter}; supported "
                    "types are SCORE, USCORE, and PARMS"
                )
        else:
            raise CodegenError("PROC SCORE TYPE= must name SCORE, USCORE, or PARMS")

        nostd = proc.options.get("nostd", False)
        if nostd not in (True, False):
            raise CodegenError("PROC SCORE NOSTD is a flag and does not take a value")

        # Validate numeric-looking OBS/FIRSTOBS values before emitting Python;
        # this mirrors the focused FTEST/GAM handlers and avoids a later int()
        # traceback for malformed source.
        for key in ("obs", "firstobs"):
            raw = proc.options.get(key)
            if raw is None:
                continue
            if isinstance(raw, bool):
                raise CodegenError(f"PROC SCORE {key.upper()}= must be a positive integer")
            try:
                numeric = float(raw)
                if not numeric.is_integer() or numeric < 1:
                    raise ValueError
                proc.options[key] = str(int(numeric))
            except (TypeError, ValueError, OverflowError):
                raise CodegenError(
                    f"PROC SCORE {key.upper()}= must be a positive integer"
                ) from None

        dsname = self._resolve_ds(proc)
        score_expr, _score_flat = self._src_for_option(proc, "score")
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        data_where = proc.options.get("_data_where")
        if data_where is not None:
            self.w(
                "_df = _r.apply_ds_opts(_df, where=(lambda row: "
                f"_r.truthy({self.gen_expr(data_where, varmap='row')})))"
            )
        self._gen_proc_filters(proc)
        self.w(f"_score_df = {score_expr}")
        self.w(
            f"_df = _r.proc_score(_df, _score_df, {var_names!r}, {id_vars!r}, "
            f"type_filter={type_filter!r}, nostd={nostd!r})"
        )
        self._store_out(out_raw, out, "_df")

    _CATMOD_OUTPUT_ALIASES = {
        "p": "predicted",
        "pred": "predicted",
        "predicted": "predicted",
        "prob": "predicted",
        "probability": "predicted",
    }

    @staticmethod
    def _catmod_split_reference_values(text: str) -> list[str]:
        """Split the contents of a CATMOD ``REF=(...)`` value list."""
        values: list[str] = []
        i = 0
        n = len(text)
        while i < n:
            while i < n and (text[i].isspace() or text[i] == ","):
                i += 1
            if i >= n:
                break
            if text[i] in {"'", '"'}:
                quote = text[i]
                i += 1
                chars = []
                while i < n and text[i] != quote:
                    chars.append(text[i])
                    i += 1
                if i >= n:
                    raise CodegenError(
                        f"PROC CATMOD: unterminated quoted CLASS reference in {text!r}"
                    )
                i += 1  # closing quote
                value = "".join(chars)
            else:
                start = i
                while i < n and not text[i].isspace() and text[i] != ",":
                    i += 1
                value = text[start:i]
            if not value:
                raise CodegenError(
                    "PROC CATMOD: CLASS REF= contains an empty reference value"
                )
            values.append(value)
        if not values:
            raise CodegenError("PROC CATMOD: CLASS REF= requires at least one value")
        return values

    @classmethod
    def _parse_catmod_class_clause(cls, raw):
        """Parse the deliberately small CATMOD CLASS grammar.

        Bare names use deterministic treatment (drop-first) coding.  The
        only supported option is ``REF=...``.  A reference list is positional
        when more than one CLASS variable is present, e.g.::

            CLASS group sex / REF=('control' 'female')

        Keeping this as a small raw-text parser is intentional: the generic
        parser used by older PROCs discards CLASS options, which would make a
        bad reference indistinguishable from an omitted one.
        """
        if isinstance(raw, list):
            # Defensive compatibility with callers constructing an AST by
            # hand (the normal CATMOD parser path stores a raw string).
            names = []
            for item in raw:
                if not isinstance(item, (tuple, list)) or len(item) != 2:
                    raise CodegenError("PROC CATMOD: malformed CLASS statement")
                name, descending = item
                if descending:
                    raise CodegenError(
                        "PROC CATMOD: CLASS DESCENDING/reference ordering controls "
                        "are not supported"
                    )
                names.append(str(name).lower())
            if not names:
                raise CodegenError("PROC CATMOD: CLASS statement names no variables")
            if len(set(names)) != len(names):
                raise CodegenError("PROC CATMOD: CLASS statement contains a duplicate variable")
            return names, {}

        if not isinstance(raw, str) or not raw.strip():
            raise CodegenError("PROC CATMOD: CLASS statement must name at least one variable")

        text = raw.strip()
        slash = None
        quote = None
        for pos, char in enumerate(text):
            if quote:
                if char == quote:
                    quote = None
            elif char in {"'", '"'}:
                quote = char
            elif char == "/":
                slash = pos
                break
        if slash is None:
            head, tail = text, ""
        else:
            head, tail = text[:slash].strip(), text[slash + 1:].strip()
        if not re.fullmatch(
            r"[A-Za-z_]\w*(?:[\s,]+[A-Za-z_]\w*)*", head
        ):
            raise CodegenError(
                "PROC CATMOD: CLASS accepts only plain variable names; "
                f"got {head!r}"
            )
        class_vars = [token.lower() for token in re.split(r"[\s,]+", head) if token]
        if not class_vars:
            raise CodegenError("PROC CATMOD: CLASS statement names no variables")
        if "descending" in class_vars:
            raise CodegenError(
                "PROC CATMOD: CLASS DESCENDING is not supported; use the "
                "documented REF= treatment coding"
            )
        if len(set(class_vars)) != len(class_vars):
            raise CodegenError("PROC CATMOD: CLASS statement contains a duplicate variable")
        if not tail:
            return class_vars, {}

        # Parse one or more REF= options.  PARAM= and all other SAS CLASS
        # coding controls are intentionally rejected rather than guessed.
        i = 0
        refs: list[str] = []
        while i < len(tail):
            while i < len(tail) and (tail[i].isspace() or tail[i] == ","):
                i += 1
            if i >= len(tail):
                break
            match = re.match(r"(?i)REF\s*=", tail[i:])
            if not match:
                option = re.split(r"[\s,=()]+", tail[i:], maxsplit=1)[0]
                if option.upper() == "PARAM":
                    raise CodegenError(
                        "PROC CATMOD: CLASS PARAM= coding is not supported; "
                        "use treatment coding with optional REF= only"
                    )
                raise CodegenError(
                    f"PROC CATMOD: unsupported CLASS option {option or tail[i:]!r}; "
                    "only REF= is supported"
                )
            i += match.end()
            while i < len(tail) and tail[i].isspace():
                i += 1
            if i >= len(tail):
                raise CodegenError("PROC CATMOD: CLASS REF= requires a value")
            if tail[i] == "(":
                depth = 1
                j = i + 1
                quote = None
                while j < len(tail) and depth:
                    ch = tail[j]
                    if quote:
                        if ch == quote:
                            quote = None
                    elif ch in {"'", '"'}:
                        quote = ch
                    elif ch == "(":
                        depth += 1
                    elif ch == ")":
                        depth -= 1
                    j += 1
                if depth:
                    raise CodegenError("PROC CATMOD: unterminated CLASS REF= list")
                refs.extend(cls._catmod_split_reference_values(tail[i + 1:j - 1]))
                i = j
            else:
                if tail[i] in {"'", '"'}:
                    quote = tail[i]
                    j = i + 1
                    while j < len(tail) and tail[j] != quote:
                        j += 1
                    if j >= len(tail):
                        raise CodegenError("PROC CATMOD: unterminated quoted CLASS reference")
                    refs.append(tail[i + 1:j])
                    i = j + 1
                else:
                    j = i
                    while j < len(tail) and not tail[j].isspace() and tail[j] != ",":
                        j += 1
                    refs.append(tail[i:j])
                    i = j
        if len(refs) != len(class_vars):
            raise CodegenError(
                "PROC CATMOD: CLASS REF= must provide one reference value per "
                f"CLASS variable ({len(class_vars)} expected, {len(refs)} supplied)"
            )
        return class_vars, dict(zip(class_vars, refs))

    @staticmethod
    def _parse_catmod_model(raw: str):
        """Parse only ``MODEL response = effect ...;`` for CATMOD.

        CATMOD's focused implementation deliberately has no response options,
        interactions, functions, or slash options.  Rejecting those forms is
        safer than reusing the permissive flat MODEL parser, which would
        otherwise turn an unsupported effect into a different model.
        """
        if not isinstance(raw, str) or not raw.strip():
            raise CodegenError("PROC CATMOD requires a MODEL statement")
        text = raw.strip()
        depth = 0
        equal_at = None
        slash_at = None
        for pos, char in enumerate(text):
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth < 0:
                    raise CodegenError(
                        f"PROC CATMOD: unbalanced parentheses in MODEL statement: {raw!r}"
                    )
            elif depth == 0 and char == "=" and equal_at is None:
                equal_at = pos
            elif depth == 0 and char == "/" and slash_at is None:
                slash_at = pos
        if depth != 0 or equal_at is None:
            raise CodegenError(
                "PROC CATMOD: MODEL must have the form 'response = effect ...'"
            )
        lhs = text[:equal_at].strip()
        if not re.fullmatch(r"[A-Za-z_]\w*", lhs):
            raise CodegenError(
                "PROC CATMOD: MODEL response must be a plain variable name; "
                f"got {lhs!r}"
            )
        response = lhs.lower()
        rhs_all = text[equal_at + 1:].strip()
        if slash_at is not None:
            rhs = text[equal_at + 1:slash_at].strip()
            options = text[slash_at + 1:].strip()
            if not options:
                raise CodegenError("PROC CATMOD: MODEL slash options are not supported")
            raise CodegenError(
                "PROC CATMOD: MODEL option(s) "
                f"{options!r} are not supported; use a plain effect list"
            )
        rhs = rhs_all
        if not rhs:
            predictors: list[str] = []
        else:
            tokens = re.findall(r"[A-Za-z_]\w*", rhs)
            if not tokens or not re.fullmatch(
                r"[A-Za-z_]\w*(?:[\s,+]+[A-Za-z_]\w*)*", rhs
            ):
                bad_text = re.findall(r"[^\s,+]+", rhs) or [rhs.strip()]
                raise CodegenError(
                    "PROC CATMOD: MODEL effects must be plain numeric variable "
                    f"names; unsupported effect token(s): {', '.join(bad_text)}"
                )
            predictors = [token.lower() for token in tokens]
        if len(set(predictors)) != len(predictors):
            raise CodegenError("PROC CATMOD: MODEL contains a duplicate predictor")
        if response in predictors:
            raise CodegenError(
                "PROC CATMOD: the response variable cannot also be a MODEL predictor"
            )
        if any(name == "const" for name in predictors):
            raise CodegenError(
                "PROC CATMOD: predictor name 'const' is reserved for the intercept"
            )
        return response, predictors

    @classmethod
    def _catmod_output_stats(cls, output_clause: dict) -> dict[str, list[str]]:
        """Validate and normalize CATMOD's predicted-probability OUTPUT stats."""
        if output_clause.get("unsupported_tokens"):
            tokens = ", ".join(
                str(token).upper() for token in output_clause["unsupported_tokens"]
            )
            raise CodegenError(
                f"PROC CATMOD: unsupported OUTPUT token(s): {tokens}; supported "
                "statistics are P/PREDICTED/PROB"
            )
        result: dict[str, list[str]] = {}
        for statkw, var, names in output_clause.get("stats", []):
            key = str(statkw).lower()
            canonical = cls._CATMOD_OUTPUT_ALIASES.get(key)
            if canonical is None:
                raise CodegenError(
                    f"PROC CATMOD: unsupported OUTPUT statistic {str(statkw).upper()!r}; "
                    "supported statistics are P/PREDICTED/PROB"
                )
            if var is not None:
                raise CodegenError(
                    f"PROC CATMOD: OUTPUT {str(statkw).upper()}(...) form is not "
                    "supported; use PREDICTED=column-name"
                )
            if isinstance(names, str):
                names = [names]
            if not names:
                raise CodegenError(
                    f"PROC CATMOD: OUTPUT {str(statkw).upper()}= requires a column name"
                )
            for name in names:
                name = str(name).lower()
                if not re.fullmatch(r"[a-z_]\w*", name):
                    raise CodegenError(
                        f"PROC CATMOD: invalid OUTPUT column name {name!r}"
                    )
                result.setdefault(canonical, []).append(name)
        return result

    def _gen_proc_catmod(self, proc: A.ProcStep):
        """Generate the focused multinomial-logit PROC CATMOD subset.

        Supported source is a nominal/categorical ``MODEL response = ...``
        with plain numeric predictors.  A bare ``CLASS`` statement may mark
        selected predictors as categorical; treatment coding uses the first
        sorted observed level as the reference, and the documented
        ``CLASS ... / REF=...`` form may select references explicitly.
        ``OUTPUT OUT=`` writes complete-case rows augmented by one predicted
        probability column per response level for each requested base name.

        The implementation is intentionally ML/MNLogit-only.  Statements and
        options for SAS CATMOD's direct matrices, population scores, response
        declarations, repeated measures, weights, contrasts, and alternate
        estimation/reporting modes are rejected explicitly.
        """
        # Validate the complete statement surface before resolving DATA= so a
        # malformed PROC reports the CATMOD diagnostic rather than a secondary
        # dataset lookup error.
        allowed_clauses = {"model", "class", "output", "where"}
        for kind, _payload in proc.clauses:
            if kind in allowed_clauses:
                continue
            if kind == "weight":
                raise CodegenError(
                    "PROC CATMOD: WEIGHT is not supported; this focused subset "
                    "fits an unweighted multinomial-logit model"
                )
            if kind == "direct":
                raise CodegenError(
                    "PROC CATMOD: DIRECT is not supported; supply response and "
                    "predictor variables through DATA= and MODEL"
                )
            if kind == "response":
                raise CodegenError(
                    "PROC CATMOD: RESPONSE is not supported; name the response "
                    "on the MODEL statement"
                )
            if kind == "population":
                raise CodegenError(
                    "PROC CATMOD: POPULATION is not supported; this subset does "
                    "not accept population scores/values"
                )
            raise CodegenError(
                f"PROC CATMOD: {kind.upper()} statement is not supported; "
                "supported statements are MODEL, CLASS, OUTPUT, and WHERE"
            )
        for statement in ("model", "class", "output", "where"):
            count = sum(kind == statement for kind, _payload in proc.clauses)
            if count > 1:
                raise CodegenError(
                    f"PROC CATMOD: specify at most one {statement.upper()} statement"
                )
        if not any(kind == "model" for kind, _payload in proc.clauses):
            raise CodegenError("PROC CATMOD requires exactly one MODEL statement")

        allowed_options = {
            "data", "obs", "firstobs", "_data_where", "_data_options",
            "_extra", "_duplicate_options",
        }
        for key, value in proc.options.items():
            if key not in allowed_options:
                raise CodegenError(
                    f"PROC CATMOD: unsupported PROC option {key.upper()}"
                    + (f"={value!r}" if value is not True else "")
                    + "; supported options are DATA=, OBS=, and FIRSTOBS="
                )
        if proc.options.get("_extra"):
            raise CodegenError(
                "PROC CATMOD: unsupported or malformed PROC option token(s): "
                f"{proc.options['_extra']!r}"
            )
        if proc.options.get("_duplicate_options"):
            duplicates = ", ".join(
                sorted({str(key).upper() for key in proc.options["_duplicate_options"]})
            )
            raise CodegenError(
                f"PROC CATMOD: option(s) may be specified only once: {duplicates}"
            )
        if proc.options.get("_data_options"):
            names = ", ".join(
                sorted(str(key).upper() for key in proc.options["_data_options"])
            )
            raise CodegenError(
                "PROC CATMOD: DATA= options support only WHERE=, OBS=, and "
                f"FIRSTOBS=; unsupported option(s): {names}"
            )
        if "data" in proc.options and proc.options["data"] is not None:
            data_value = proc.options["data"]
            if not isinstance(data_value, str) or not data_value.strip():
                raise CodegenError("PROC CATMOD: DATA= requires a dataset name")
        for option_name in ("obs", "firstobs"):
            if option_name not in proc.options:
                continue
            raw = proc.options[option_name]
            if isinstance(raw, bool):
                raise CodegenError(
                    f"PROC CATMOD: {option_name.upper()}= requires a positive integer"
                )
            try:
                numeric = float(raw)
            except (TypeError, ValueError, OverflowError):
                raise CodegenError(
                    f"PROC CATMOD: {option_name.upper()}= must be a positive integer"
                ) from None
            if not math.isfinite(numeric) or numeric < 1 or numeric != int(numeric):
                raise CodegenError(
                    f"PROC CATMOD: {option_name.upper()}= must be a positive integer"
                )
            proc.options[option_name] = int(numeric)

        model_raw = self._clause(proc, "model")
        response, predictors = self._parse_catmod_model(model_raw)
        class_vars, class_refs = ([], {})
        class_clause = self._clause(proc, "class")
        if class_clause is not None:
            class_vars, class_refs = self._parse_catmod_class_clause(class_clause)
        class_set = set(class_vars)
        if class_set - set(predictors):
            missing = sorted(class_set - set(predictors))
            raise CodegenError(
                "PROC CATMOD: every CLASS variable must also occur in MODEL; "
                f"missing from MODEL: {', '.join(missing)}"
            )
        if response in class_set:
            raise CodegenError(
                "PROC CATMOD: the response variable cannot also be a CLASS variable"
            )

        output_clause = self._clause(proc, "output")
        out_stats = None
        out = None
        out_raw = None
        if output_clause is not None:
            if not output_clause.get("out"):
                raise CodegenError("PROC CATMOD: OUTPUT requires OUT=<dataset>")
            out_stats = self._catmod_output_stats(output_clause)
            out = output_clause["out"]
            out_raw = output_clause.get("out_raw")
            if (
                not isinstance(out_raw, str)
                or not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)?", out_raw)
            ):
                raise CodegenError("PROC CATMOD: OUTPUT requires OUT=<dataset>")

        dsname = self._resolve_ds(proc)
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        data_where = proc.options.get("_data_where")
        if data_where is not None:
            self.w(
                "_df = _r.apply_ds_opts(_df, where=(lambda row: "
                f"_r.truthy({self.gen_expr(data_where, varmap='row')})))"
            )
        self._gen_proc_filters(proc)
        out_stats_lit = "None" if out_stats is None else repr(out_stats)
        self.w(
            f"_scored = _r.proc_catmod_fit(_df, {response!r}, {predictors!r}, "
            f"class_vars={class_vars!r}, class_refs={class_refs!r}, "
            f"out_stats={out_stats_lit})"
        )
        if out is not None:
            self._store_out(out_raw, out, "_scored")

    def _gen_proc_surveyselect(self, proc: A.ProcStep):
        dsname = self._resolve_ds(proc)
        out_raw = proc.options.get("out") if isinstance(proc.options.get("out"), str) else None
        if not out_raw:
            raise CodegenError("PROC SURVEYSELECT requires OUT=")
        out = normalize_dsname(out_raw)

        method = proc.options.get("method")
        method = str(method).lower() if method is not None and method is not True else "srs"
        if method != "srs":
            raise CodegenError(f"PROC SURVEYSELECT METHOD={method.upper()} is not supported (only METHOD=SRS)")

        n_opt = proc.options.get("n")
        samprate_opt = proc.options.get("samprate")
        if n_opt is None and samprate_opt is None:
            raise CodegenError("PROC SURVEYSELECT requires exactly one of N= or SAMPRATE=")
        if n_opt is not None and samprate_opt is not None:
            raise CodegenError("PROC SURVEYSELECT accepts only one of N= or SAMPRATE=, not both")
        n_val = int(float(n_opt)) if n_opt is not None else None
        samprate_val = float(samprate_opt) if samprate_opt is not None else None

        seed_opt = proc.options.get("seed")
        seed_val = int(float(seed_opt)) if seed_opt is not None else None

        strata_clause = self._clause(proc, "strata")
        strata_list = [n for n, _ in strata_clause] if strata_clause else None

        self.w(f"_df = ({self._proc_src(proc, dsname)}).copy()")
        self._gen_proc_filters(proc)
        self.w(
            f"_df = _r.proc_surveyselect(_df, n={n_val!r}, samprate={samprate_val!r}, "
            f"seed={seed_val!r}, strata={strata_list!r})"
        )
        self._store_out(out_raw, out, "_df")

    def _gen_proc_surveymeans(self, proc: A.ProcStep):
        dsname = self._resolve_ds(proc)
        var_clause = self._clause(proc, "var")
        if not var_clause:
            raise CodegenError("PROC SURVEYMEANS requires a VAR statement")
        var_list = [n for n, _ in var_clause]

        weight_clause = self._clause(proc, "weight")
        if weight_clause and len(weight_clause) > 1:
            raise CodegenError("PROC SURVEYMEANS supports only a single WEIGHT variable")
        weight_var = weight_clause[0][0] if weight_clause else None

        output_clause = self._clause(proc, "output")

        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)
        self.w(f"_stats_df = _r.proc_surveymeans(_df, {var_list!r}, weight={weight_var!r})")
        if output_clause and output_clause.get("out"):
            self._store_out(output_clause.get("out_raw"), output_clause["out"], "_stats_df")

    def _gen_proc_surveyfreq(self, proc: A.ProcStep):
        dsname = self._resolve_ds(proc)
        self.w(f"_df = {self._proc_src(proc, dsname)}")
        self._gen_proc_filters(proc)

        if self._clause(proc, "strata") is not None:
            raise CodegenError(
                "PROC SURVEYFREQ: STRATA is not supported (only a plain "
                "WEIGHT statement is -- no STRATA/CLUSTER design "
                "information, no VARMETHOD=)"
            )
        if self._clause(proc, "cluster") is not None:
            raise CodegenError(
                "PROC SURVEYFREQ: CLUSTER is not supported (only a plain "
                "WEIGHT statement is -- no STRATA/CLUSTER design "
                "information, no VARMETHOD=)"
            )

        tables_raw = self._clause(proc, "tables")
        if not tables_raw:
            raise CodegenError("PROC SURVEYFREQ requires a TABLES statement")
        table_part = tables_raw.split("/", 1)[0].strip()
        requested = table_part.split()
        if len(requested) != 1 or "*" in table_part:
            raise CodegenError(
                "PROC SURVEYFREQ only supports a single one-way TABLES "
                "variable here (e.g. 'tables var;'); two-way 'tables a*b;' "
                "crosstabs are out of scope"
            )
        var = requested[0]

        weight_clause = self._clause(proc, "weight")
        weight_var = weight_clause[0][0] if weight_clause else None

        output_clause = self._clause(proc, "output")
        out = output_clause.get("out") if output_clause else None

        self.w(
            f"_sf_out = _r.proc_surveyfreq_report(_df, {var!r}, "
            f"weight_var={weight_var!r})"
        )
        if out:
            self._store_out(output_clause.get("out_raw"), out, "_sf_out")

    def _gen_proc_factex(self, proc: A.ProcStep):
        """PROC FACTEX: two-level factorial experimental design generation.
        Unlike every other PROC here, FACTEX has no DATA= input at all --
        it *generates* a dataset from scratch (the closest kinship in this
        codebase is PROC SURVEYSELECT's OUT=-producing shape, minus the
        DATA=/_resolve_ds/_gen_proc_filters machinery, since there's no
        source dataset to read or filter).

        `FACTORS f1 f2 ... / NLEV=2;` (required) names >=2 factor
        variables; NLEV=2 (two-level designs) is the only level count
        supported -- NLEV= may be omitted since 2 is also its default, but
        any other value raises a clear compile error naming it (real SAS
        FACTEX's NLEV= supports arbitrary level counts; out of scope here).

        `SIZE DESIGN=n;` is optional; omitted (or n == 2**k for k factors)
        requests the full factorial (every +-1 combination across all
        factors, 2**k runs). The only supported fractional design is the
        classic half-fraction (n == 2**(k-1)): the full factorial in the
        first k-1 factors, with the last factor's levels set to the
        elementwise product of all the others (the standard textbook
        Resolution-max half-fraction generator). Any other requested n is
        a compile error naming both the requested size and what's
        supported, since it's a purely syntactic (data-independent)
        mismatch that can be caught before generating any code.

        `OUTPUT OUT=ds;` is optional -- without it FACTEX just prints its
        report, the same "print-only" convention PROC TTEST/ANOVA/NLIN
        follow when OUT=/OUTPUT is omitted -- but it's required in
        practice since a generated design with no OUT= can't be used
        anywhere else in the compiled program."""
        factors_raw = self._clause(proc, "factors")
        if not factors_raw:
            raise CodegenError("PROC FACTEX requires a FACTORS statement")
        if "/" in factors_raw:
            names_part, opts_part = factors_raw.split("/", 1)
        else:
            names_part, opts_part = factors_raw, ""
        factors = [n.lower() for n in names_part.split()]
        if len(factors) < 2:
            raise CodegenError(
                "PROC FACTEX requires at least 2 factors in the FACTORS "
                f"statement, got {len(factors)}"
            )
        nlev_m = re.search(r"(?i)\bnlev\s*=\s*(\d+)", opts_part)
        nlev = int(nlev_m.group(1)) if nlev_m else 2
        if nlev != 2:
            raise CodegenError(
                f"PROC FACTEX: NLEV={nlev} is not supported; only "
                "two-level (NLEV=2) designs are supported"
            )

        size_raw = self._clause(proc, "size")
        design_n = None
        if size_raw:
            design_m = re.search(r"(?i)\bdesign\s*=\s*(\d+)", size_raw)
            if design_m:
                design_n = int(design_m.group(1))

        k = len(factors)
        full_n = 2 ** k
        half_n = 2 ** (k - 1)
        if design_n is not None and design_n not in (full_n, half_n):
            raise CodegenError(
                f"PROC FACTEX: SIZE DESIGN={design_n} is not supported for "
                f"{k} factors; only the full factorial (DESIGN={full_n}) or "
                f"the half-fraction (DESIGN={half_n}) is supported"
            )

        output_clause = self._clause(proc, "output")

        self.w(f"_df = _r.proc_factex_design({factors!r}, design_n={design_n!r})")
        if output_clause and output_clause.get("out"):
            out = output_clause["out"]
            self._store_out(output_clause.get("out_raw"), out, "_df")

    def _opt_src(self, raw: str | None, flat: str) -> str:
        """Like _proc_src but for BASE=/DATA= style options carrying a raw
        dotted name plus its normalized flat name."""
        if isinstance(raw, str) and "." in raw:
            lib, tbl = raw.split(".", 1)
            if lib.lower() in self.db_libs and lib.lower() != "work":
                return f"_r.db_read_table({lib.lower()!r}, {tbl.lower()!r})"
        return f"_DS[{flat!r}]"

    def _gen_proc_append(self, proc: A.ProcStep):
        base_raw = proc.options.get("base") if isinstance(proc.options.get("base"), str) else None
        data_raw = proc.options.get("data") if isinstance(proc.options.get("data"), str) else None
        base = normalize_dsname(base_raw) if base_raw else None
        data = normalize_dsname(data_raw) if data_raw else None
        if not base or not data:
            raise CodegenError("PROC APPEND requires BASE= and DATA=")
        self.w(f"_DS[{base!r}] = pd.concat([{self._opt_src(base_raw, base)}, {self._opt_src(data_raw, data)}], ignore_index=True)")
        if isinstance(base_raw, str) and "." in base_raw:
            lib, tbl = base_raw.split(".", 1)
            if lib.lower() in self.db_libs and lib.lower() != "work":
                self.w(f"_r.db_write_table({lib.lower()!r}, {tbl.lower()!r}, _DS[{base!r}])")
        self.last_ds_name = base


# ---------------------------------------------------------------------------
# New procedures, part 1: utilities (COPY, PRINTTO, JSON, HTTP).
# ---------------------------------------------------------------------------

    @staticmethod
    def _strip_stmt_keyword(raw: str | None, keyword: str) -> str:
        """Drop a leading statement keyword from a generic raw clause.

        The parser's catch-all clause branch retains the keyword itself
        (e.g. a SELECT payload arrives as ``"select a b"``), so focused
        statement parsers strip it before reading names/options. The
        trailing statement ``;`` (retained by that same branch) is stripped
        too.
        """
        text = (raw or "").strip()
        m = re.match(r"[A-Za-z_]\w*", text)
        if m and m.group(0).lower() == keyword.lower():
            text = text[m.end():].strip()
        return text.rstrip(";").strip()

    @staticmethod
    def _parse_copy_namelist(label: str, raw: str | None) -> list | None:
        """Parse a PROC COPY SELECT/EXCLUDE payload into member names.

        A trailing ``/`` starts statement options in real SAS; this focused
        implementation supports none, so anything after ``/`` is named
        explicitly instead of silently changing the member list.
        """
        if raw is None:
            return None
        body, sep, rest = CodeGen._strip_stmt_keyword(raw, label).partition("/")
        if sep and rest.strip():
            raise CodegenError(
                f"PROC COPY {label} options ({rest.strip().upper()}) are not supported"
            )
        names = re.findall(r"[A-Za-z_]\w*", body)
        return [n.lower() for n in names]

    def _gen_proc_copy(self, proc: A.ProcStep):
        self._validate_proc_options(proc, ("in", "out"), "COPY")
        selects: list[str] = []
        excludes: list[str] = []
        for ckw, raw in proc.clauses:
            if ckw == "select":
                selects.extend(self._parse_copy_namelist("SELECT", raw) or [])
            elif ckw == "exclude":
                excludes.extend(self._parse_copy_namelist("EXCLUDE", raw) or [])
            else:
                raise CodegenError(
                    f"PROC COPY: unsupported {ckw.upper()} statement; "
                    "supported statements are SELECT, EXCLUDE"
                )
        in_raw = proc.options.get("in", "work")
        out_raw = proc.options.get("out", "work")
        for label, raw in (("IN", in_raw), ("OUT", out_raw)):
            if not isinstance(raw, str) or not raw:
                raise CodegenError(f"PROC COPY {label}= requires a library name")
            if raw.lower() in self.db_libs and raw.lower() != "work":
                raise CodegenError(
                    f"PROC COPY {label}={raw.upper()} names a database-backed library; "
                    "only WORK-style libraries are supported"
                )
        if selects and excludes:
            raise CodegenError("PROC COPY: SELECT and EXCLUDE are mutually exclusive")
        self.w(f"_r.proc_copy(_DS, {in_raw!r}, {out_raw!r}, {selects!r}, {excludes!r})")

    def _gen_proc_printto(self, proc: A.ProcStep):
        self._validate_proc_options(proc, ("print", "log", "new", "mod"), "PRINTTO")
        if proc.clauses:
            raise CodegenError("PROC PRINTTO takes no statements")
        if proc.options.get("new") and proc.options.get("mod"):
            raise CodegenError("PROC PRINTTO: NEW and MOD are mutually exclusive")

        def _dest(opt, word: str) -> str | None:
            if opt is None:
                return None
            if opt is True:
                return word
            if isinstance(opt, str) and opt:
                return opt
            raise CodegenError(f"PROC PRINTTO {word}= requires a file path or {word}")

        print_dest = _dest(proc.options.get("print"), "PRINT")
        log_dest = _dest(proc.options.get("log"), "LOG")
        reset = print_dest is None and log_dest is None
        append = bool(proc.options.get("mod"))
        self.w(
            f"_r.proc_printto(print_dest={print_dest!r}, log_dest={log_dest!r}, "
            f"append={append!r}, reset={reset!r})"
        )


def generate(prog: A.Program, nested: bool = False, macro_state: dict | None = None) -> str:
    if macro_state is None:
        macro_state = getattr(prog, "macro_state", None)
    return CodeGen(macro_state=macro_state).generate(prog, nested=nested)

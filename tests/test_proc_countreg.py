"""Tests for PROC COUNTREG (count-data regression via statsmodels
Poisson/NegativeBinomial, DIST=POISSON default / DIST=NEGBIN)."""
import re

import pytest

from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse
from sas_compiler.codegen import generate, CodegenError


def run_sas(source: str) -> dict:
    """Compile and execute SAS source, returning the _DS dict of datasets."""
    expanded = MacroProcessor().expand(source)
    prog = parse(expanded)
    code = generate(prog)
    g = {}
    exec(compile(code, "<test>", "exec"), g)
    return g["_DS"]


def _extract_coef(output: str, name: str) -> float:
    """Pull a coefficient value out of a printed statsmodels summary table
    row, e.g. 'x              0.2202      0.056 ...'."""
    m = re.search(rf"^{re.escape(name)}\s+([-\d.]+)", output, re.M)
    assert m, f"could not find coefficient {name!r} in output:\n{output}"
    return float(m.group(1))


# Mildly overdispersed, monotonically increasing counts -- a positive
# x-coefficient should be recovered by both DIST=POISSON and DIST=NEGBIN.
_COUNT_DATA = """
data src;
  input x y;
  datalines;
1 1
2 2
3 2
4 3
5 4
6 5
7 6
8 7
9 9
10 10
;
run;
"""

_OVERDISPERSED_DATA = """
data src;
  input x y;
  datalines;
1 0
2 1
3 0
4 3
5 2
6 5
7 1
8 4
9 7
10 3
11 8
12 5
13 10
14 6
15 9
;
run;
"""


# ---------------- default DIST= (POISSON) ----------------
def test_countreg_default_dist_is_poisson(capsys):
    src = _COUNT_DATA + """
    proc countreg data=src;
      model y = x;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "The COUNTREG Procedure" in out
    assert "DIST=POISSON" in out
    assert "Poisson Regression Results" in out
    slope = _extract_coef(out, "x")
    assert slope == pytest.approx(0.22, abs=0.1)
    assert slope > 0


def test_countreg_prints_log_likelihood(capsys):
    src = _COUNT_DATA + """
    proc countreg data=src;
      model y = x;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "Log Likelihood:" in out
    assert "Log-Likelihood" in out  # from the statsmodels summary table too


# ---------------- explicit DIST=POISSON ----------------
def test_countreg_explicit_dist_poisson(capsys):
    src = _COUNT_DATA + """
    proc countreg data=src;
      model y = x / dist=poisson;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "DIST=POISSON" in out


# ---------------- DIST=NEGBIN ----------------
def test_countreg_dist_negbin(capsys):
    src = _OVERDISPERSED_DATA + """
    proc countreg data=src;
      model y = x / dist=negbin;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "The COUNTREG Procedure" in out
    assert "DIST=NEGBIN" in out
    assert "NegativeBinomial Regression Results" in out
    # NB2 dispersion parameter is reported as its own coefficient row.
    assert re.search(r"^alpha\s+", out, re.M)
    slope = _extract_coef(out, "x")
    assert slope > 0


# ---------------- OUTPUT OUT= PRED= ----------------
def test_countreg_output_out_pred_column():
    src = _COUNT_DATA + """
    proc countreg data=src;
      model y = x;
      output out=scored pred=predicted;
    run;
    """
    ds = run_sas(src)
    df = ds["scored"]
    assert "predicted" in df.columns
    assert len(df) == 10
    # Predicted counts should be strictly increasing with x (positive slope).
    preds = df["predicted"].tolist()
    assert all(a < b for a, b in zip(preds, preds[1:]))
    assert all(p > 0 for p in preds)


def test_countreg_no_output_statement_returns_no_out_ds():
    src = _COUNT_DATA + """
    proc countreg data=src;
      model y = x;
    run;
    """
    ds = run_sas(src)
    assert "scored" not in ds


# ---------------- missing-value row dropping ----------------
def test_countreg_drops_rows_with_missing_values():
    src = """
    data src;
      input x y;
      datalines;
    1 1
    2 .
    3 2
    4 3
    5 4
    6 5
    7 6
    8 7
    9 9
    10 10
    ;
    run;
    proc countreg data=src;
      model y = x;
      output out=scored pred=predicted;
    run;
    """
    ds = run_sas(src)
    df = ds["scored"]
    # 10 input rows minus 1 with a missing y value.
    assert len(df) == 9


# ---------------- compile-time validation ----------------
def test_countreg_requires_model_statement():
    src = """
    data src;
      x = 1;
    run;
    proc countreg data=src;
    run;
    """
    with pytest.raises(CodegenError, match="MODEL"):
        run_sas(src)


def test_countreg_rejects_unsupported_dist():
    src = _COUNT_DATA + """
    proc countreg data=src;
      model y = x / dist=zip;
    run;
    """
    with pytest.raises(CodegenError, match="DIST"):
        run_sas(src)


# ---------------- runtime validation ----------------
def test_countreg_too_few_observations_raises_clear_error():
    src = """
    data src;
      input x1 x2 y;
      datalines;
    1 2 3
    2 3 4
    ;
    run;
    proc countreg data=src;
      model y = x1 x2;
    run;
    """
    with pytest.raises(RuntimeError, match="too few"):
        run_sas(src)

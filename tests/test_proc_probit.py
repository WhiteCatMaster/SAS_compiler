"""Tests for PROC PROBIT (binary probit regression via statsmodels
discrete.discrete_model.Probit)."""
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
    row, e.g. 'x              0.5124      0.211 ...'."""
    m = re.search(rf"^{re.escape(name)}\s+([-\d.]+)", output, re.M)
    assert m, f"could not find coefficient {name!r} in output:\n{output}"
    return float(m.group(1))


# Clearly separable binary outcome -- a positive x-coefficient should be
# recovered.
_SEPARABLE_DATA = """
data src;
  input x y;
  datalines;
1 0
1.5 0
2 0
2.5 0
3 0
8 1
8.5 1
9 1
9.5 1
10 1
;
run;
"""

# Weaker/monotone but noisier binary outcome, used for OUTPUT OUT= checks.
_MONOTONE_DATA = """
data src;
  input hours pass;
  datalines;
1 0
2 0
3 0
4 1
5 0
6 1
7 1
8 0
9 1
10 1
;
run;
"""


# ---------------- basic fit ----------------
def test_probit_fits_and_prints_header(capsys):
    src = _SEPARABLE_DATA + """
    proc probit data=src;
      model y = x;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "The PROBIT Procedure" in out
    assert "Probit Regression Results" in out
    slope = _extract_coef(out, "x")
    assert slope > 0


def test_probit_prints_log_likelihood(capsys):
    src = _SEPARABLE_DATA + """
    proc probit data=src;
      model y = x;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "Log Likelihood:" in out
    assert "Log-Likelihood" in out  # from the statsmodels summary table too


def test_probit_coefficient_table_has_pvalue_column(capsys):
    src = _SEPARABLE_DATA + """
    proc probit data=src;
      model y = x;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    # Same statsmodels coefficient-table column shape as LOGISTIC/COUNTREG.
    assert "coef" in out
    assert "std err" in out
    assert "P>|z|" in out


# ---------------- OUTPUT OUT= P= ----------------
def test_probit_output_out_p_column_in_unit_interval():
    src = _MONOTONE_DATA + """
    proc probit data=src;
      model pass = hours;
      output out=scored p=predicted_prob;
    run;
    """
    ds = run_sas(src)
    df = ds["scored"]
    assert len(df) == 10
    assert df["predicted_prob"].between(0, 1).all()
    # predicted probability should be monotonically increasing with hours
    assert df.sort_values("hours")["predicted_prob"].is_monotonic_increasing


def test_probit_no_output_statement_returns_no_out_ds():
    src = _SEPARABLE_DATA + """
    proc probit data=src;
      model y = x;
    run;
    """
    ds = run_sas(src)
    assert "scored" not in ds


# ---------------- missing-value row dropping ----------------
def test_probit_drops_rows_with_missing_values():
    src = """
    data src;
      input x y;
      datalines;
    1 0
    2 .
    3 0
    4 0
    5 1
    6 1
    7 1
    8 1
    ;
    run;
    proc probit data=src;
      model y = x;
      output out=scored p=predicted;
    run;
    """
    ds = run_sas(src)
    df = ds["scored"]
    # 8 input rows minus 1 with a missing x value.
    assert len(df) == 7


# ---------------- compile-time validation ----------------
def test_probit_rejects_link_option_in_model():
    src = _SEPARABLE_DATA + """
    proc probit data=src;
      model y = x / link=logistic;
    run;
    """
    with pytest.raises(CodegenError, match="LINK"):
        run_sas(src)


def test_probit_rejects_link_option_on_proc_statement():
    src = _SEPARABLE_DATA + """
    proc probit data=src link=logistic;
      model y = x;
    run;
    """
    with pytest.raises(CodegenError, match="LINK"):
        run_sas(src)


def test_probit_rejects_other_unsupported_model_options():
    src = _SEPARABLE_DATA + """
    proc probit data=src;
      model y = x / noint;
    run;
    """
    with pytest.raises(CodegenError, match="MODEL|option"):
        run_sas(src)


def test_probit_rejects_class_statement():
    src = _SEPARABLE_DATA + """
    proc probit data=src;
      model y = x;
      class response_group;
    run;
    """
    with pytest.raises(CodegenError, match="CLASS"):
        run_sas(src)


def test_probit_requires_model_statement():
    src = """
    data src;
      x = 1;
    run;
    proc probit data=src;
    run;
    """
    with pytest.raises(CodegenError, match="MODEL"):
        run_sas(src)


# ---------------- runtime validation ----------------
def test_probit_too_few_observations_raises_clear_error():
    src = """
    data src;
      input x1 x2 y;
      datalines;
    1 2 0
    2 3 1
    ;
    run;
    proc probit data=src;
      model y = x1 x2;
    run;
    """
    with pytest.raises(RuntimeError, match="too few complete observations"):
        run_sas(src)


def test_probit_non_binary_response_raises_clear_error():
    src = """
    data src;
      input x y;
      datalines;
    1 0
    2 1
    3 2
    4 0
    5 1
    ;
    run;
    proc probit data=src;
      model y = x;
    run;
    """
    with pytest.raises(RuntimeError, match="binary"):
        run_sas(src)

"""Comprehensive tests for PROC REG (linear regression)."""
import pytest
import pandas as pd

from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse
from sas_compiler.codegen import generate, CodegenError
from sas_compiler import runtime as _r


def run_sas(source: str) -> dict:
    expanded = MacroProcessor().expand(source)
    prog = parse(expanded)
    code = generate(prog)
    g = {}
    exec(compile(code, "<test>", "exec"), g)
    return g["_DS"]


_DATA8 = """
    data src;
      input x1 x2 y;
      datalines;
    1 2 7
    2 3 11
    3 4 15
    4 5 19
    5 6 23
    6 7 27
    7 8 31
    8 9 35
    ;
    run;
"""


# ── basic fit & output ──────────────────────────────────────────────────────

def test_reg_predicted_and_residual_output():
    src = _DATA8 + """
    proc reg data=src;
      model y = x1 x2;
      output out=scored p=pred r=resid;
    run;
    """
    ds = run_sas(src)
    df = ds["scored"]
    assert "pred" in df.columns and "resid" in df.columns
    assert len(df) == 8
    assert all(abs(r) < 1e-6 for r in df["resid"])


def test_reg_perfect_fit_exact_coefficients():
    """y = 3*x exactly → intercept≈0, slope≈3."""
    src = """
    data src;
      input x y;
      datalines;
    1 3
    2 6
    3 9
    4 12
    5 15
    ;
    run;
    proc reg data=src;
      model y = x;
      output out=scored p=pred r=resid;
    run;
    """
    ds = run_sas(src)
    df = ds["scored"]
    assert all(abs(r) < 1e-6 for r in df["resid"])
    assert df["pred"].round(4).tolist() == [3.0, 6.0, 9.0, 12.0, 15.0]


def test_reg_multiple_predictors_zero_residuals():
    src = _DATA8 + """
    proc reg data=src;
      model y = x1 x2;
      output out=scored p=pred;
    run;
    """
    ds = run_sas(src)
    df = ds["scored"]
    assert all(abs(df["pred"] - df["y"]) < 1e-6)


# ── stepwise selection ──────────────────────────────────────────────────────

def test_reg_selection_backward_keeps_relevant_predictor():
    """With x2=noise, backward selection should eliminate it."""
    import numpy as np
    rng = np.random.default_rng(42)
    n = 30
    x1 = rng.uniform(0, 10, n)
    x2 = rng.normal(0, 1, n)
    y = 2.0 * x1 + rng.normal(0, 0.01, n)
    df = pd.DataFrame({"x1": x1, "x2": x2, "y": y})

    result = _r.proc_reg_fit(df, "y", ["x1", "x2"],
                              selection="backward", slstay=0.05,
                              out_stats={"p": ["pred"]})
    # backward should keep x1 (slope≈2) and drop x2
    assert "pred" in result.columns
    corr = result["pred"].corr(pd.Series(y))
    assert corr > 0.99


def test_reg_selection_forward_adds_relevant_predictor():
    src = """
    data src;
      input x1 x2 y;
      datalines;
    1 99 3
    2 99 5
    3 99 7
    4 99 9
    5 99 11
    ;
    run;
    proc reg data=src;
      model y = x1 x2 / selection=forward slentry=0.05;
      output out=scored p=pred;
    run;
    """
    ds = run_sas(src)
    df = ds["scored"]
    assert all(abs(df["pred"] - df["y"]) < 1.0)


def test_reg_selection_stepwise():
    src = _DATA8 + """
    proc reg data=src;
      model y = x1 x2 / selection=stepwise;
      output out=scored p=pred;
    run;
    """
    ds = run_sas(src)
    assert "pred" in ds["scored"].columns


# ── R² and F-statistic sanity ───────────────────────────────────────────────

def test_reg_r2_near_one_on_exact_linear_data():
    import statsmodels.api as sm
    df = pd.DataFrame({
        "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        "y": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0],
    })
    result = _r.proc_reg_fit(df, "y", ["x"], out_stats={"p": ["pred"]})
    ss_res = ((result["pred"] - df["y"]) ** 2).sum()
    ss_tot = ((df["y"] - df["y"].mean()) ** 2).sum()
    r2 = 1.0 - ss_res / ss_tot
    assert r2 > 0.9999


# ── confidence limits & VIF ─────────────────────────────────────────────────

def test_reg_clb_does_not_error():
    src = _DATA8 + """
    proc reg data=src;
      model y = x1 x2 / clb;
    run;
    """
    run_sas(src)


def test_reg_vif_does_not_error():
    src = _DATA8 + """
    proc reg data=src;
      model y = x1 x2 / vif;
    run;
    """
    run_sas(src)


# ── error cases ─────────────────────────────────────────────────────────────

def test_reg_requires_model_statement():
    src = """
    data src;
      input x y;
      datalines;
    1 2
    2 4
    ;
    run;
    proc reg data=src;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)


def test_reg_rejects_proc_level_out_option():
    src = "proc reg data=src out=foo; model y = x; run;"
    with pytest.raises(CodegenError):
        generate(parse(MacroProcessor().expand(src)))


# ── missing values dropped ──────────────────────────────────────────────────

def test_reg_drops_missing_rows():
    src = """
    data src;
      input x y;
      datalines;
    1 2
    . 4
    3 6
    4 .
    5 10
    ;
    run;
    proc reg data=src;
      model y = x;
      output out=scored p=pred;
    run;
    """
    ds = run_sas(src)
    # Rows with missing x or y are dropped; output has 3 complete rows
    assert len(ds["scored"]) == 3


# ── runtime oracle cross-check ──────────────────────────────────────────────

def test_reg_runtime_oracle_vs_statsmodels():
    """Cross-check proc_reg_fit against a hand-built statsmodels OLS call."""
    import statsmodels.api as sm

    df = pd.DataFrame({
        "x1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        "x2": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
        "y": [2.1, 4.2, 6.3, 8.4, 10.5, 12.6, 14.7, 16.8],
    })
    result = _r.proc_reg_fit(df, "y", ["x1", "x2"], out_stats={"p": ["pred"]})

    X = sm.add_constant(df[["x1", "x2"]])
    oracle = sm.OLS(df["y"], X).fit()
    expected = oracle.predict(X)

    assert result["pred"].round(4).tolist() == expected.round(4).tolist()

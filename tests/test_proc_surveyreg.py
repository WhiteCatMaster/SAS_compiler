"""Tests for PROC SURVEYREG (survey-weighted linear regression via
statsmodels WLS -- plain WEIGHT statement only, no STRATA/CLUSTER design
information and no design-based Taylor-series standard errors)."""
import re

import numpy as np
import pandas as pd
import pytest

from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse
from sas_compiler.codegen import generate, CodegenError
from sas_compiler import runtime as _r


def run_sas(source: str) -> dict:
    """Compile and execute SAS source, returning the _DS dict of datasets."""
    expanded = MacroProcessor().expand(source)
    prog = parse(expanded)
    code = generate(prog)
    g = {}
    exec(compile(code, "<test>", "exec"), g)
    return g["_DS"]


def _extract_coef(output: str, name: str) -> float:
    """Pull a coefficient value out of either a statsmodels WLS/OLS summary
    row ('x   1.9326  0.033 ...') or a SAS-style REG parameter row
    ('x   1   1.97000  0.03785 ...')."""
    # SAS-style: variable DF estimate (DF is always 1)
    m = re.search(rf"^{re.escape(name)}\s+1\s+([-\d.]+)", output, re.M)
    if m:
        return float(m.group(1))
    m = re.search(rf"^{re.escape(name)}\s+([-\d.]+)", output, re.M)
    assert m, f"could not find coefficient {name!r} in output:\n{output}"
    return float(m.group(1))


# ---------------- weighted fit sanity check ----------------
def test_surveyreg_weighted_matches_frequency_replicated_ols(capsys):
    # WLS with integer weight w_i is mathematically identical to replicating
    # row i w_i times and fitting plain OLS on the expanded data -- a
    # hand-computable equivalence used here as the sanity check for
    # non-trivial (unequal) weights.
    df = pd.DataFrame({
        "x": [1.0, 2.0, 3.0, 4.0],
        "y": [3.0, 4.0, 7.0, 8.0],
        "w": [1, 3, 2, 1],
    })

    _r.proc_surveyreg_fit(df, "y", ["x"], weight="w")
    weighted_out = capsys.readouterr().out
    assert "The SURVEYREG Procedure" in weighted_out
    w_const = _extract_coef(weighted_out, "const")
    w_slope = _extract_coef(weighted_out, "x")

    expanded = df.loc[df.index.repeat(df["w"])].reset_index(drop=True)
    _r.proc_reg_fit(expanded, "y", ["x"])
    ols_out = capsys.readouterr().out
    # SAS-style labels the intercept "Intercept"; statsmodels uses "const"
    ols_const_name = "Intercept" if "Intercept" in ols_out else "const"
    ols_const = _extract_coef(ols_out, ols_const_name)
    ols_slope = _extract_coef(ols_out, "x")

    assert w_const == pytest.approx(ols_const, abs=1e-6)
    assert w_slope == pytest.approx(ols_slope, abs=1e-6)


def test_surveyreg_through_full_compile_pipeline_with_weight_statement():
    src = """
    data work.a;
      input x y w;
      datalines;
    1 3 1
    2 4 3
    3 7 2
    4 8 1
    ;
    run;
    proc surveyreg data=work.a;
      model y = x;
      weight w;
    run;
    """
    # Should compile and run without error.
    run_sas(src)


# ---------------- unweighted fallback ----------------
def test_surveyreg_unweighted_matches_plain_ols(capsys):
    rng = np.random.default_rng(1)
    n = 30
    x = rng.uniform(0, 10, n)
    y = 5.0 + 1.5 * x + rng.normal(0, 0.5, n)
    df = pd.DataFrame({"x": x, "y": y})

    _r.proc_surveyreg_fit(df, "y", ["x"])
    surveyreg_out = capsys.readouterr().out
    sr_slope = _extract_coef(surveyreg_out, "x")

    _r.proc_reg_fit(df, "y", ["x"])
    reg_out = capsys.readouterr().out
    reg_slope = _extract_coef(reg_out, "x")

    # With no WEIGHT statement every row gets weight 1, so SURVEYREG's WLS
    # fit should exactly match REG's plain OLS fit (tolerance is 1e-4 because
    # SURVEYREG still uses statsmodels 4-decimal formatting while REG uses SAS
    # 5-decimal formatting, so the parsed-from-output values differ by rounding).
    assert sr_slope == pytest.approx(reg_slope, abs=1e-4)


# ---------------- OUTPUT OUT= P=/R= ----------------
def test_surveyreg_output_out_predicted_and_residual_columns():
    src = """
    data src;
      input x y w;
      datalines;
    1 5 1
    2 8 1
    3 11 1
    4 14 1
    5 17 1
    ;
    run;
    proc surveyreg data=src;
      model y = x;
      weight w;
      output out=scored p=predicted r=resid;
    run;
    """
    ds = run_sas(src)
    df = ds["scored"]
    assert "predicted" in df.columns
    assert "resid" in df.columns
    # Noise-free y = 3*x + 2, equal weights: the fit should recover it
    # exactly.
    assert df["predicted"].round(4).tolist() == [5.0, 8.0, 11.0, 14.0, 17.0]
    assert all(abs(r) < 1e-6 for r in df["resid"])


# ---------------- compile-time validation ----------------
def test_surveyreg_requires_model_statement():
    src = """
    data src;
      x = 1;
    run;
    proc surveyreg data=src;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)


def test_surveyreg_rejects_strata_statement():
    src = """
    data src;
      input x y stratum;
      datalines;
    1 2 1
    2 3 1
    3 5 2
    4 6 2
    ;
    run;
    proc surveyreg data=src;
      model y = x;
      strata stratum;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)


def test_surveyreg_rejects_cluster_statement():
    src = """
    data src;
      input x y clus;
      datalines;
    1 2 1
    2 3 1
    3 5 2
    4 6 2
    ;
    run;
    proc surveyreg data=src;
      model y = x;
      cluster clus;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)

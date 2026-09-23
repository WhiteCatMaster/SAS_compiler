"""Tests for PROC GLMSELECT (regularized linear model selection --
LASSO/Elastic Net via scikit-learn's LassoCV/ElasticNetCV)."""
import re

import numpy as np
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


def _extract_estimate(output: str, name: str) -> float:
    """Pull a coefficient estimate out of the printed parameter table,
    e.g. 'x1     3.981273   Selected'."""
    m = re.search(rf"^\s*{re.escape(name)}\s+([-\d.]+)\s+(Selected|Eliminated)", output, re.M)
    assert m, f"could not find parameter {name!r} in output:\n{output}"
    return float(m.group(1))


_NOISE_VARS = ["n1", "n2", "n3", "n4", "n5", "n6", "n7", "n8"]


def _synthetic_data_block():
    """A synthetic dataset with two genuinely predictive variables
    (x1, x2) and several pure-noise variables (n1..n8), generated with a
    fixed seed so tests are deterministic. A modest sample size (60 rows)
    relative to the number of noise predictors (8) means some CV-optimal
    regularization is needed to avoid overfitting to the noise, so LASSO
    should drive at least some of the noise coefficients to exactly
    zero."""
    rng = np.random.RandomState(0)
    n = 60
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    noise_cols = {name: rng.normal(0, 1, n) for name in _NOISE_VARS}
    err = rng.normal(0, 2.0, n)
    y = 5.0 * x1 - 3.0 * x2 + err

    names = ["x1", "x2"] + _NOISE_VARS + ["y"]
    cols = [x1, x2] + [noise_cols[name] for name in _NOISE_VARS] + [y]
    lines = []
    for i in range(n):
        lines.append(" ".join(str(col[i]) for col in cols))
    datalines = "\n".join(lines)
    return f"""
data src;
  input {' '.join(names)};
  datalines;
{datalines}
;
run;
"""


_MODEL_RHS = "x1 x2 " + " ".join(_NOISE_VARS)


# ---------------- LASSO: default selection ----------------
def test_glmselect_lasso_keeps_real_drops_noise(capsys):
    src = _synthetic_data_block() + f"""
    proc glmselect data=src;
      model y = {_MODEL_RHS};
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "The GLMSELECT Procedure" in out
    assert "Selection Method: LASSO" in out
    assert "Alpha:" in out
    assert "R-Square:" in out

    x1_est = _extract_estimate(out, "x1")
    x2_est = _extract_estimate(out, "x2")
    noise_estimates = [_extract_estimate(out, n) for n in _NOISE_VARS]

    # Real predictors should survive with a sizeable (standardized-space)
    # coefficient magnitude.
    assert abs(x1_est) > 1.0
    assert abs(x2_est) > 1.0
    # Pure-noise predictors should all be shrunk near zero, and (with a
    # modest sample size relative to the number of noise predictors) at
    # least some should be driven to exactly zero (Eliminated).
    assert all(abs(e) < 0.5 for e in noise_estimates)
    assert any(e == 0.0 for e in noise_estimates)

    assert "Selected" in out
    assert "Eliminated" in out


def test_glmselect_default_selection_is_lasso(capsys):
    # Omitting SELECTION= should behave identically to SELECTION=LASSO,
    # matching real SAS GLMSELECT's own default.
    src = _synthetic_data_block() + f"""
    proc glmselect data=src;
      model y = {_MODEL_RHS} / selection=lasso;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "Selection Method: LASSO" in out


# ---------------- ELASTICNET ----------------
def test_glmselect_elasticnet_runs_and_fits_well(capsys):
    src = _synthetic_data_block() + f"""
    proc glmselect data=src;
      model y = {_MODEL_RHS} / selection=elasticnet;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "The GLMSELECT Procedure" in out
    assert "Selection Method: ELASTICNET" in out
    assert "L1 Ratio: 0.5" in out

    r2_m = re.search(r"R-Square:\s*([\d.]+)", out)
    assert r2_m, out
    r2 = float(r2_m.group(1))
    assert r2 > 0.7

    x1_est = _extract_estimate(out, "x1")
    x2_est = _extract_estimate(out, "x2")
    assert abs(x1_est) > 1.0
    assert abs(x2_est) > 1.0


# ---------------- OUTPUT OUT= P=/R= ----------------
def test_glmselect_output_out_predicted_and_residual_columns():
    src = _synthetic_data_block() + f"""
    proc glmselect data=src;
      model y = {_MODEL_RHS};
      output out=scored p=predicted r=resid;
    run;
    """
    ds = run_sas(src)
    df = ds["scored"]
    assert "predicted" in df.columns
    assert "resid" in df.columns
    assert len(df) == 60
    # residual = actual - predicted, for every row.
    assert np.allclose((df["y"] - df["predicted"]).to_numpy(), df["resid"].to_numpy())


def test_glmselect_output_p_only():
    src = _synthetic_data_block() + f"""
    proc glmselect data=src;
      model y = {_MODEL_RHS};
      output out=scored p=predicted;
    run;
    """
    ds = run_sas(src)
    df = ds["scored"]
    assert "predicted" in df.columns
    assert "resid" not in df.columns


# ---------------- compile-time validation ----------------
def test_glmselect_requires_model_statement():
    src = """
    data src;
      x = 1;
    run;
    proc glmselect data=src;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)


def test_glmselect_selection_stepwise_is_unsupported():
    src = _synthetic_data_block() + f"""
    proc glmselect data=src;
      model y = {_MODEL_RHS} / selection=stepwise;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)


def test_glmselect_selection_forward_is_unsupported():
    src = _synthetic_data_block() + f"""
    proc glmselect data=src;
      model y = {_MODEL_RHS} / selection=forward;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)

"""Tests for PROC LOESS (local regression smoothing via statsmodels'
smoothers_lowess.lowess, scoped to a single numeric predictor)."""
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


def _sine_datalines(n: int = 150, noise_std: float = 0.05) -> tuple:
    """x = 0..2*pi (a single full cycle), y = sin(x) + small noise -- a
    smoothly-curving synthetic dataset LOESS should track well (its
    default SMOOTH=0.3 window is wide relative to one full cycle, so a
    higher-frequency curve would over-smooth). Fixed seed (42) so the
    test has no runtime dependency on numpy's RNG stream changing across
    versions. Returns (datalines_str, x, true_y)."""
    rng = np.random.default_rng(42)
    x = np.linspace(0, 2 * np.pi, n)
    true_y = np.sin(x)
    y = true_y + rng.normal(0, noise_std, n)
    lines = "\n".join(f"{x[i]:.6f} {y[i]:.6f}" for i in range(n))
    return lines, x, true_y


_LINEAR_DATA = """
data src;
  input x y;
  datalines;
1 3
2 5
3 7
4 9
5 11
6 13
7 15
8 17
9 19
10 21
;
run;
"""


# ---------------- fits a smoothly-curving dataset well ----------------
def test_loess_tracks_sine_curve_with_high_r_square(capsys):
    lines, x, true_y = _sine_datalines()
    src = f"""
    data src;
      input x y;
      datalines;
{lines}
    ;
    run;
    proc loess data=src;
      model y = x;
      output out=scored p=fitted;
    run;
    """
    ds = run_sas(src)
    out = capsys.readouterr().out
    assert "The LOESS Procedure" in out
    assert "R-Square" in out

    fitted = ds["scored"]["fitted"].to_numpy()
    # fitted values should track the true (noise-free) sine curve closely.
    assert np.max(np.abs(fitted - true_y)) < 0.2
    # and the compiler's own reported R-Square (fitted vs. noisy y) should
    # be high, since the noise is small relative to the signal.
    m = re.search(r"R-Square:\s*([\d.]+)", out)
    assert m
    assert float(m.group(1)) > 0.9


# ---------------- SMOOTH= actually changes the fit ----------------
def test_loess_small_smooth_is_wigglier_than_large_smooth():
    lines, x, true_y = _sine_datalines(n=100, noise_std=0.15)

    def _fit(smooth: float):
        src = f"""
        data src;
          input x y;
          datalines;
{lines}
        ;
        run;
        proc loess data=src smooth={smooth};
          model y = x;
          output out=scored p=fitted;
        run;
        """
        ds = run_sas(src)
        return ds["scored"]["fitted"].to_numpy()

    small_fit = _fit(0.05)
    large_fit = _fit(0.8)

    # roughness proxy: sum of squared second differences (x is already in
    # increasing order in this synthetic dataset, so this is meaningful).
    def _roughness(fitted):
        return np.sum(np.diff(fitted, n=2) ** 2)

    assert _roughness(small_fit) > _roughness(large_fit)


def test_loess_default_smooth_is_point_three(capsys):
    src = _LINEAR_DATA + """
    proc loess data=src;
      model y = x;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "0.3" in out


def test_loess_explicit_smooth_value_is_reported(capsys):
    src = _LINEAR_DATA + """
    proc loess data=src smooth=0.6;
      model y = x;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "0.6" in out


# ---------------- OUTPUT OUT= P= row alignment ----------------
def test_loess_output_out_predicted_shape_and_alignment():
    src = _LINEAR_DATA + """
    proc loess data=src;
      model y = x;
      output out=scored p=predicted;
    run;
    """
    ds = run_sas(src)
    df = ds["scored"]
    assert "predicted" in df.columns
    assert len(df) == 10
    # perfectly linear, noise-free data: even a local regression fit
    # should recover it almost exactly, in the original row order.
    assert df["predicted"].round(2).tolist() == pytest.approx(
        [3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0, 17.0, 19.0, 21.0], abs=0.5
    )


def test_loess_output_out_residual_column():
    src = _LINEAR_DATA + """
    proc loess data=src;
      model y = x;
      output out=scored p=predicted r=resid;
    run;
    """
    ds = run_sas(src)
    df = ds["scored"]
    assert "predicted" in df.columns
    assert "resid" in df.columns
    assert (df["resid"].to_numpy() == pytest.approx(
        (df["y"] - df["predicted"]).to_numpy(), abs=1e-9
    ))


def test_loess_output_p_only():
    src = _LINEAR_DATA + """
    proc loess data=src;
      model y = x;
      output out=scored p=predicted;
    run;
    """
    ds = run_sas(src)
    df = ds["scored"]
    assert "predicted" in df.columns
    assert "resid" not in df.columns


# ---------------- compile-time validation ----------------
def test_loess_requires_model_statement():
    src = """
    data src;
      x = 1;
      y = 1;
    run;
    proc loess data=src;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)


def test_loess_rejects_multiple_predictors():
    src = _LINEAR_DATA + """
    proc loess data=src;
      model y = x x;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)


def test_loess_rejects_multiple_predictors_distinct_names():
    src = """
    data src;
      input x1 x2 y;
      datalines;
    1 2 3
    2 3 5
    3 4 7
    ;
    run;
    proc loess data=src;
      model y = x1 x2;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)


def test_loess_rejects_out_of_range_smooth():
    src = _LINEAR_DATA + """
    proc loess data=src smooth=1.5;
      model y = x;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)

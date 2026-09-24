"""Tests for PROC GAM's honest Gaussian/identity additive-spline baseline."""
import re

import numpy as np
import pandas as pd
import pytest

from sas_compiler import runtime as _r
from sas_compiler.codegen import CodegenError, generate
from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse


def run_sas(source: str) -> dict:
    """Compile and execute SAS source, returning the generated WORK datasets."""
    expanded = MacroProcessor().expand(source)
    program = parse(expanded)
    code = generate(program)
    namespace: dict = {}
    exec(compile(code, "<test>", "exec"), namespace)
    return namespace["_DS"]


def _datalines(x: np.ndarray, y: np.ndarray) -> str:
    return "\n".join(f"{xi:.8f} {yi:.8f}" for xi, yi in zip(x, y))


def _base_source(x: np.ndarray, y: np.ndarray) -> str:
    return f"""
data src;
  input x y;
  datalines;
{_datalines(x, y)}
;
run;
"""


def _nonlinear_data(n: int = 90):
    # A smooth quadratic-plus-wave relationship is representative of the
    # nonlinear signal GAM is meant to represent without making the test
    # depend on a particular optimizer or random seed.
    x = np.linspace(-4.0, 4.0, n)
    y = 1.25 * x**2 - 0.35 * x + 0.6 * np.sin(1.5 * x)
    return x, y


# ---------------- fit quality and report ----------------
def test_gam_smooths_a_nonlinear_relationship(capsys):
    x, y = _nonlinear_data()
    source = _base_source(x, y) + """
proc gam data=src;
  model y = x;
  output out=scored p=predicted residual=resid;
run;
"""
    datasets = run_sas(source)
    report = capsys.readouterr().out
    assert "The GAM Procedure" in report
    assert "Additive B-Spline Model" in report
    assert "Parameter Estimates" in report
    assert "x_spline1" in report
    assert re.search(r"R-Square:\s+[-+\d.]", report)

    scored = datasets["scored"]
    assert scored["predicted"].notna().all()
    # The fixed cubic basis should capture this smooth nonlinear signal well;
    # this is deliberately much stronger than a straight-line fit.
    baseline = np.polyval(np.polyfit(x, y, 1), x)
    baseline_r2 = 1.0 - np.sum((y - baseline) ** 2) / np.sum((y - y.mean()) ** 2)
    fit_r2 = 1.0 - np.sum((y - scored["predicted"].to_numpy()) ** 2) / np.sum(
        (y - y.mean()) ** 2
    )
    assert fit_r2 > 0.95
    assert fit_r2 > baseline_r2 + 0.10


def test_gam_reports_coefficients_and_fit_statistics(capsys):
    x, y = _nonlinear_data(60)
    run_sas(_base_source(x, y) + """
proc gam data=src;
  model y = x;
run;
""")
    report = capsys.readouterr().out
    assert "Std Error" in report
    assert "Pr > |t|" in report
    assert "R-Square:" in report
    assert "Adjusted R-Square:" in report
    assert "Residual DF" in report
    assert "RMSE" in report


# ---------------- options and native-style effect syntax ----------------
def test_gam_default_options_are_documented_in_report(capsys):
    x, y = _nonlinear_data(50)
    run_sas(_base_source(x, y) + """
proc gam data=src;
  model y = x;
run;
""")
    report = capsys.readouterr().out
    assert "DF per Effect: x=4" in report
    assert "Degree per Effect: x=3" in report
    assert "Penalty: none" in report


def test_gam_explicit_df_and_native_spline_syntax_agree():
    x, y = _nonlinear_data(70)
    base = _base_source(x, y)
    plain = run_sas(base + """
proc gam data=src;
  model y = x / df=6 degree=2;
  output out=plain p=predicted;
run;
""")["plain"]
    native = run_sas(base + """
proc gam data=src;
  model y = spline(x, df=6) / degree=2;
  output out=native p=predicted;
run;
""")["native"]
    assert plain["predicted"].to_numpy() == pytest.approx(
        native["predicted"].to_numpy(), abs=1e-10
    )
    assert plain["predicted"].notna().all()


def test_gam_explicit_options_are_reported(capsys):
    x, y = _nonlinear_data(60)
    run_sas(_base_source(x, y) + """
proc gam data=src df=6 degree=1;
  model y = x;
run;
""")
    report = capsys.readouterr().out
    assert "DF per Effect: x=6" in report
    assert "Degree per Effect: x=1" in report


def test_gam_rejects_conflicting_proc_and_model_options():
    x, y = _nonlinear_data(40)
    with pytest.raises(CodegenError, match="DF"):
        run_sas(_base_source(x, y) + """
proc gam data=src df=5;
  model y = x / df=6;
run;
""")
    with pytest.raises(CodegenError, match="DEGREE"):
        run_sas(_base_source(x, y) + """
proc gam data=src degree=1;
  model y = x / degree=2;
run;
""")


# ---------------- additive predictors, output, and order ----------------
def test_gam_multiple_predictors_are_additive_and_preserve_row_order():
    rng = np.random.default_rng(20260924)
    n = 80
    x1 = rng.uniform(-3.0, 3.0, n)
    x2 = rng.uniform(-2.0, 2.0, n)
    y = 1.0 + 0.8 * x1**2 - 0.4 * x2 + rng.normal(0.0, 0.03, n)
    # Keep the three-column DATALINES formatting explicit (the helper above
    # intentionally handles the one-predictor case used by the other tests).
    rows = "\n".join(
        f"{a:.8f} {b:.8f} {c:.8f}" for a, b, c in zip(x1, x2, y)
    )
    source = f"""
data src;
  input x1 x2 y;
  datalines;
{rows}
;
run;
proc gam data=src;
  model y = x1 x2;
  output out=scored p=predicted r=resid;
run;
"""
    scored = run_sas(source)["scored"]
    assert list(scored.columns) == ["x1", "x2", "y", "predicted", "resid"]
    assert scored["x1"].to_numpy() == pytest.approx(x1)
    assert scored["x2"].to_numpy() == pytest.approx(x2)
    assert scored["resid"].to_numpy() == pytest.approx(
        scored["y"].to_numpy() - scored["predicted"].to_numpy(), abs=1e-10
    )
    # Repeating the fit must not change the deterministic basis/predictions.
    again = run_sas(source)["scored"]
    assert again["predicted"].to_numpy() == pytest.approx(
        scored["predicted"].to_numpy(), abs=1e-12
    )


def test_gam_output_accepts_residual_alias_and_default_fitted_column():
    x, y = _nonlinear_data(40)
    base = _base_source(x, y)
    explicit = run_sas(base + """
proc gam data=src;
  model y = x;
  output out=explicit p=fit residual=error;
run;
""")["explicit"]
    assert list(explicit.columns) == ["x", "y", "fit", "error"]

    default = run_sas(base + """
proc gam data=src;
  model y = x;
  output out=defaulted;
run;
""")["defaulted"]
    assert list(default.columns) == ["x", "y", "P_y"]
    assert default["P_y"].notna().all()


def test_gam_accepts_prediction_and_residual_aliases_together():
    x, y = _nonlinear_data(40)
    scored = run_sas(_base_source(x, y) + """
proc gam data=src;
  model y = x;
  output out=scored p=fit predicted=prediction r=resid residual=error;
run;
""")["scored"]
    assert list(scored.columns) == [
        "x", "y", "fit", "prediction", "resid", "error"
    ]
    assert scored["fit"].equals(scored["prediction"])
    assert scored["resid"].equals(scored["error"])


def test_gam_data_options_filter_before_observation_window():
    rows = "\n".join(f"{i} {i + 1}" for i in range(1, 11))
    source = f"""
data src;
  input x y;
  datalines;
{rows}
;
run;
proc gam data=src(where=(x >= 2) firstobs=2 obs=5);
  model y = x;
  output out=scored;
run;
"""
    scored = run_sas(source)["scored"]
    assert scored["x"].tolist() == [3.0, 4.0, 5.0, 6.0, 7.0]


# ---------------- missing and invalid data ----------------
def test_gam_drops_missing_rows_and_preserves_remaining_order():
    x = np.arange(1.0, 13.0)
    y = x**2
    x = x.copy()
    y = y.copy()
    x[4] = np.nan
    y[8] = np.nan
    source = f"""
data src;
  input x y;
  datalines;
{_datalines(x, y)}
;
run;
proc gam data=src;
  model y = x;
  output out=scored p=predicted r=resid;
run;
"""
    scored = run_sas(source)["scored"]
    assert len(scored) == 10
    assert scored["x"].tolist() == [1.0, 2.0, 3.0, 4.0, 6.0, 7.0, 8.0, 10.0, 11.0, 12.0]


def test_gam_numeric_coercion_drops_invalid_values_like_other_regressions():
    frame = pd.DataFrame({
        "x": ["1", "2", "not-a-number", "4", "5", "6", "7", "8", "9", "10"],
        "y": [1, 4, 9, 16, 25, 36, 49, 64, 81, 100],
    })
    result = _r.proc_gam_fit(
        frame, "y", ["x"], out_stats={"p": ["predicted"], "r": ["resid"]}
    )
    assert result["x"].tolist() == ["1", "2", "4", "5", "6", "7", "8", "9", "10"]
    assert len(result) == 9


def test_gam_rejects_constant_predictor_and_empty_complete_data():
    constant = pd.DataFrame({"x": np.ones(20), "y": np.arange(20.0)})
    with pytest.raises(ValueError, match="distinct"):
        _r.proc_gam_fit(constant, "y", ["x"])

    empty = pd.DataFrame({"x": [np.nan, np.nan], "y": [1.0, 2.0]})
    with pytest.raises(RuntimeError, match="no complete observations"):
        _r.proc_gam_fit(empty, "y", ["x"])


# ---------------- unsupported syntax and required model ----------------
def test_gam_requires_model_statement():
    with pytest.raises(CodegenError, match="MODEL"):
        run_sas("data src; x=1; y=1; run; proc gam data=src; run;")


@pytest.mark.parametrize(
    "model, match",
    [
        ("y = x / dist=poisson link=log", "DIST"),
        ("y = x / link=identity", "LINK"),
        ("y = x / method=gcv", "METHOD"),
        ("y = loess(x)", "LOESS"),
        ("y = spline2(x1, x2)", "SPLINE2"),
        ("y = x1 * x2", "interactions"),
    ],
)
def test_gam_rejects_unsupported_model_constructs(model, match):
    source = """
data src;
  input x1 x2 y;
  datalines;
1 2 3
2 3 5
3 4 9
4 5 17
5 6 27
6 7 39
7 8 53
8 9 69
9 10 87
10 11 107
;
run;
"""
    with pytest.raises(CodegenError, match=match):
        run_sas(source + f"proc gam data=src; model {model}; run;")


def test_gam_rejects_class_and_unsupported_output_statistic():
    source = """
data src;
  input grp $ x y;
  datalines;
A 1 1
A 2 4
B 3 9
B 4 16
A 5 25
B 6 36
A 7 49
B 8 64
;
run;
"""
    with pytest.raises(CodegenError, match="CLASS|statement"):
        run_sas(source + """
proc gam data=src;
  class grp;
  model y = x;
run;
""")
    with pytest.raises(CodegenError, match="OUTPUT statistic"):
        run_sas(source + """
proc gam data=src;
  model y = x;
  output out=o uclm=upper;
run;
""")


def test_gam_full_compile_run_pipeline_preserves_output_dataset():
    x, y = _nonlinear_data(55)
    source = _base_source(x, y) + """
proc gam data=work.src df=5;
  model y = x;
  output out=work.fitted p=prediction residual=error;
run;
proc print data=work.fitted;
  var x y prediction error;
run;
"""
    datasets = run_sas(source)
    assert "fitted" in datasets
    assert list(datasets["fitted"].columns) == ["x", "y", "prediction", "error"]
    assert len(datasets["fitted"]) == len(x)

"""Tests for PROC RSREG (response surface regression: automatic full
quadratic expansion of the MODEL predictors, fit via statsmodels OLS,
plus canonical analysis of the fitted surface's stationary point)."""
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


def _extract_stationary(output: str, name: str) -> float:
    """Pull a stationary-point coordinate out of the Canonical Analysis
    section, e.g. '  x1                2.0013'."""
    section = output.split("Stationary Point", 1)[1]
    m = re.search(rf"^\s*{re.escape(name)}\s+([-\d.]+)", section, re.M)
    assert m, f"could not find stationary coordinate {name!r} in output:\n{output}"
    return float(m.group(1))


def _gen_quadratic_data(n_side: int = 9):
    """Generate a small grid of (x1, x2) points for a synthetic quadratic
    surface, as SAS `datalines`."""
    lines = []
    for i in range(n_side):
        x1 = -3 + i * 0.75
        for j in range(n_side):
            x2 = -3 + j * 0.75
            lines.append((x1, x2))
    return lines


def _datalines_for(points, yfunc):
    rows = []
    for x1, x2 in points:
        y = yfunc(x1, x2)
        rows.append(f"{x1} {x2} {y}")
    return "\n".join(rows)


_POINTS = _gen_quadratic_data()


# ---------------- minimum-shaped surface ----------------
def test_rsreg_recovers_minimum():
    # y = (x1 - 2)^2 + (x2 + 1)^2, minimum at (2, -1).
    body = _datalines_for(_POINTS, lambda x1, x2: (x1 - 2) ** 2 + (x2 + 1) ** 2)
    src = f"""
    data src;
      input x1 x2 y;
      datalines;
{body}
;
    run;
    proc rsreg data=src;
      model y = x1 x2;
    run;
    """
    run_sas(src)


def test_rsreg_minimum_classification_and_stationary_point(capsys):
    body = _datalines_for(_POINTS, lambda x1, x2: (x1 - 2) ** 2 + (x2 + 1) ** 2)
    src = f"""
    data src;
      input x1 x2 y;
      datalines;
{body}
;
    run;
    proc rsreg data=src;
      model y = x1 x2;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "The RSREG Procedure" in out
    assert "Canonical Analysis" in out
    assert "Classification: Minimum" in out
    x1_star = _extract_stationary(out, "x1")
    x2_star = _extract_stationary(out, "x2")
    assert x1_star == pytest.approx(2.0, abs=1e-3)
    assert x2_star == pytest.approx(-1.0, abs=1e-3)


# ---------------- maximum-shaped surface ----------------
def test_rsreg_maximum_classification(capsys):
    # y = -(x1 - 1)^2 - (x2 - 3)^2, maximum at (1, 3).
    body = _datalines_for(_POINTS, lambda x1, x2: -((x1 - 1) ** 2) - (x2 - 3) ** 2)
    src = f"""
    data src;
      input x1 x2 y;
      datalines;
{body}
;
    run;
    proc rsreg data=src;
      model y = x1 x2;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "Classification: Maximum" in out
    x1_star = _extract_stationary(out, "x1")
    x2_star = _extract_stationary(out, "x2")
    assert x1_star == pytest.approx(1.0, abs=1e-3)
    assert x2_star == pytest.approx(3.0, abs=1e-3)


# ---------------- saddle-shaped surface ----------------
def test_rsreg_saddle_classification(capsys):
    # y = x1^2 - x2^2, saddle point at the origin.
    body = _datalines_for(_POINTS, lambda x1, x2: x1 ** 2 - x2 ** 2)
    src = f"""
    data src;
      input x1 x2 y;
      datalines;
{body}
;
    run;
    proc rsreg data=src;
      model y = x1 x2;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "Classification: Saddle Point" in out
    x1_star = _extract_stationary(out, "x1")
    x2_star = _extract_stationary(out, "x2")
    assert x1_star == pytest.approx(0.0, abs=1e-3)
    assert x2_star == pytest.approx(0.0, abs=1e-3)


# ---------------- R-square reporting ----------------
def test_rsreg_reports_rsquare(capsys):
    body = _datalines_for(_POINTS, lambda x1, x2: (x1 - 2) ** 2 + (x2 + 1) ** 2)
    src = f"""
    data src;
      input x1 x2 y;
      datalines;
{body}
;
    run;
    proc rsreg data=src;
      model y = x1 x2;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    m = re.search(r"R-Square:\s+([\d.]+)", out)
    assert m, f"could not find R-Square in output:\n{out}"
    assert float(m.group(1)) == pytest.approx(1.0, abs=1e-6)


# ---------------- OUTPUT OUT= P=/R= ----------------
def test_rsreg_output_out_predicted_and_residual_columns():
    body = _datalines_for(_POINTS, lambda x1, x2: (x1 - 2) ** 2 + (x2 + 1) ** 2)
    src = f"""
    data src;
      input x1 x2 y;
      datalines;
{body}
;
    run;
    proc rsreg data=src;
      model y = x1 x2;
      output out=scored p=predicted r=resid;
    run;
    """
    ds = run_sas(src)
    df = ds["scored"]
    assert "predicted" in df.columns
    assert "resid" in df.columns
    assert (df["predicted"].round(6) - df["y"].round(6)).abs().max() < 1e-4
    assert df["resid"].abs().max() < 1e-4


def test_rsreg_output_p_only():
    body = _datalines_for(_POINTS, lambda x1, x2: (x1 - 2) ** 2 + (x2 + 1) ** 2)
    src = f"""
    data src;
      input x1 x2 y;
      datalines;
{body}
;
    run;
    proc rsreg data=src;
      model y = x1 x2;
      output out=scored p=predicted;
    run;
    """
    ds = run_sas(src)
    df = ds["scored"]
    assert "predicted" in df.columns
    assert "resid" not in df.columns


# ---------------- compile-time validation ----------------
def test_rsreg_requires_model_statement():
    src = """
    data src;
      x1 = 1;
      x2 = 1;
      y = 1;
    run;
    proc rsreg data=src;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)

"""Tests for PROC SVMACHINE (Support Vector Machine)."""
import math
import pytest
import pandas as pd
import numpy as np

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


def _binary_df():
    rng = np.random.default_rng(42)
    n = 60
    x1 = np.concatenate([rng.normal(0, 1, n // 2), rng.normal(5, 1, n // 2)])
    x2 = np.concatenate([rng.normal(0, 1, n // 2), rng.normal(5, 1, n // 2)])
    grp = ["A"] * (n // 2) + ["B"] * (n // 2)
    return pd.DataFrame({"x1": x1, "x2": x2, "grp": grp})


def _reg_df():
    rng = np.random.default_rng(7)
    x = rng.uniform(0, 10, 50)
    y = 3 * x + rng.normal(0, 1, 50)
    return pd.DataFrame({"x": x, "y": y})


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

def test_svmachine_classification_produces_into(capsys):
    df = _binary_df()
    result = _r.proc_svmachine_fit(df, "grp", ["x1", "x2"])
    assert "_INTO_" in result.columns
    assert set(result["_INTO_"].unique()) <= {"A", "B"}


def test_svmachine_rbf_high_accuracy():
    df = _binary_df()
    result = _r.proc_svmachine_fit(df, "grp", ["x1", "x2"], kernel="rbf", c=10.0)
    acc = (result["_INTO_"] == result["grp"]).mean()
    assert acc > 0.9


def test_svmachine_linear_kernel():
    df = _binary_df()
    result = _r.proc_svmachine_fit(df, "grp", ["x1", "x2"], kernel="linear")
    assert "_INTO_" in result.columns


def test_svmachine_poly_kernel():
    df = _binary_df()
    result = _r.proc_svmachine_fit(df, "grp", ["x1", "x2"], kernel="poly", degree=2)
    assert "_INTO_" in result.columns


def test_svmachine_prints_sas_header(capsys):
    df = _binary_df()
    _r.proc_svmachine_fit(df, "grp", ["x1", "x2"])
    out = capsys.readouterr().out
    assert "SVMACHINE Procedure" in out
    assert "Support Vector" in out


def test_svmachine_prints_misclassification_rate(capsys):
    df = _binary_df()
    _r.proc_svmachine_fit(df, "grp", ["x1", "x2"])
    out = capsys.readouterr().out
    assert "Misclassification" in out or "Fit Statistics" in out


def test_svmachine_requires_model_or_target():
    with pytest.raises(CodegenError):
        generate(parse(MacroProcessor().expand("""
            proc svmachine data=x;
                class y;
            run;
        """)))


# ---------------------------------------------------------------------------
# Regression
# ---------------------------------------------------------------------------

def test_svmachine_regression_produces_predicted():
    df = _reg_df()
    result = _r.proc_svmachine_fit(df, "y", ["x"], mode="regression")
    assert "_PREDICTED_" in result.columns


def test_svmachine_regression_low_mse():
    df = _reg_df()
    result = _r.proc_svmachine_fit(df, "y", ["x"], mode="regression", kernel="rbf", c=100.0)
    rmse = math.sqrt(((result["_PREDICTED_"] - result["y"]) ** 2).mean())
    assert rmse < 5.0


def test_svmachine_via_full_compile_pipeline():
    sas_code = """
        data src;
            input x1 x2 grp $;
            datalines;
        -1 -1 A
        -1  0 A
         0 -1 A
         5  5 B
         5  6 B
         6  5 B
        ;
        proc svmachine data=src kernel=rbf c=10;
            class grp;
            model grp = x1 x2;
            output out=scored;
        run;
    """
    ds = run_sas(sas_code)
    assert "scored" in ds
    assert "_INTO_" in ds["scored"].columns

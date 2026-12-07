"""Tests for PROC GRADBOOST (Gradient Boosting)."""
import math
import pytest
import pandas as pd
import numpy as np

from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse
from sas_compiler.codegen import generate, CodegenError
from sas_compiler import runtime as _r


def _binary_df():
    rng = np.random.default_rng(42)
    n = 80
    x1 = np.concatenate([rng.normal(0, 1, n // 2), rng.normal(5, 1, n // 2)])
    x2 = np.concatenate([rng.normal(0, 1, n // 2), rng.normal(5, 1, n // 2)])
    return pd.DataFrame({"x1": x1, "x2": x2,
                          "grp": ["A"] * (n // 2) + ["B"] * (n // 2)})


def _reg_df():
    rng = np.random.default_rng(99)
    x = rng.uniform(0, 10, 100)
    y = 2.5 * x + rng.normal(0, 1, 100)
    return pd.DataFrame({"x": x, "y": y})


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

def test_gradboost_produces_into_column():
    df = _binary_df()
    result = _r.proc_gradboost_fit(df, "grp", ["x1", "x2"])
    assert "_INTO_" in result.columns


def test_gradboost_high_accuracy_on_separable_data():
    df = _binary_df()
    result = _r.proc_gradboost_fit(df, "grp", ["x1", "x2"], ntrees=200)
    acc = (result["_INTO_"] == result["grp"]).mean()
    assert acc > 0.9


def test_gradboost_ntrees_accepted():
    df = _binary_df()
    result = _r.proc_gradboost_fit(df, "grp", ["x1", "x2"],
                                    ntrees=50, max_depth=2, learning_rate=0.05)
    assert "_INTO_" in result.columns


def test_gradboost_prints_sas_header(capsys):
    df = _binary_df()
    _r.proc_gradboost_fit(df, "grp", ["x1", "x2"])
    out = capsys.readouterr().out
    assert "GRADBOOST Procedure" in out
    assert "Number of Trees" in out
    assert "Variable Importance" in out


def test_gradboost_variable_importance_printed(capsys):
    df = _binary_df()
    _r.proc_gradboost_fit(df, "grp", ["x1", "x2"])
    out = capsys.readouterr().out
    assert "x1" in out or "x2" in out


def test_gradboost_requires_model_or_target():
    with pytest.raises(CodegenError):
        generate(parse(MacroProcessor().expand("""
            proc gradboost data=x;
                class y;
            run;
        """)))


def test_gradboost_subsample_accepted():
    df = _binary_df()
    result = _r.proc_gradboost_fit(df, "grp", ["x1", "x2"],
                                    ntrees=50, subsample=0.8)
    assert "_INTO_" in result.columns


# ---------------------------------------------------------------------------
# Regression
# ---------------------------------------------------------------------------

def test_gradboost_regression_produces_predicted():
    df = _reg_df()
    result = _r.proc_gradboost_fit(df, "y", ["x"], mode="regression")
    assert "_PREDICTED_" in result.columns


def test_gradboost_regression_low_rmse():
    df = _reg_df()
    result = _r.proc_gradboost_fit(df, "y", ["x"], mode="regression",
                                    ntrees=200, learning_rate=0.05)
    rmse = math.sqrt(((result["_PREDICTED_"] - result["y"]) ** 2).mean())
    assert rmse < 3.0


def test_gradboost_via_full_compile_pipeline():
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
        proc gradboost data=src ntrees=100;
            class grp;
            model grp = x1 x2;
            output out=scored;
        run;
    """
    expanded = MacroProcessor().expand(sas_code)
    prog = parse(expanded)
    code = generate(prog)
    g = {}
    exec(compile(code, "<test>", "exec"), g)
    assert "scored" in g["_DS"]
    assert "_INTO_" in g["_DS"]["scored"].columns

"""Tests for PROC HPFOREST in regression mode (no CLASS statement)."""
import pytest
import math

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


def _linear_src(extra_opts: str = "") -> str:
    return f"""
    data pts;
      input x y z;
      datalines;
    1 2 5
    2 4 9
    3 6 13
    4 8 17
    5 10 21
    6 12 25
    7 14 29
    8 16 33
    ;
    run;
    proc hpforest data=pts out=scored {extra_opts};
      model z = x y;
    run;
    """


def test_hpforest_regression_produces_predicted_column():
    ds = run_sas(_linear_src())
    df = ds["scored"]
    assert "_PREDICTED_" in df.columns
    assert len(df) == 8
    assert "_INTO_" not in df.columns


def test_hpforest_regression_low_error_on_linear_data():
    ds = run_sas(_linear_src())
    df = ds["scored"]
    rmse = math.sqrt(((df["_PREDICTED_"] - df["z"]) ** 2).mean())
    assert rmse < 2.0


def test_hpforest_regression_ntrees_accepted():
    src = """
    data pts;
      input x z;
      datalines;
    1 3
    2 6
    3 9
    4 12
    5 15
    6 18
    ;
    run;
    proc hpforest data=pts ntrees=50 out=scored;
      model z = x;
    run;
    """
    ds = run_sas(src)
    assert "_PREDICTED_" in ds["scored"].columns


def test_hpforest_regression_runtime_direct():
    import pandas as pd
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0], "y": [2.0, 4.0, 6.0, 8.0, 10.0]})
    result = _r.proc_hpforest_fit(df, "y", ["x"], mode="regression")
    assert "_PREDICTED_" in result.columns
    assert len(result) == 5


def test_hpforest_regression_requires_model():
    src = """
    data pts;
      input x z;
      datalines;
    1 2
    2 4
    ;
    run;
    proc hpforest data=pts out=s;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)

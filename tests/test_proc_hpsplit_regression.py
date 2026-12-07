"""Tests for PROC HPSPLIT in regression mode (no CLASS statement)."""
import pytest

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
    proc hpsplit data=pts out=scored {extra_opts};
      model z = x y;
    run;
    """


def test_hpsplit_regression_produces_predicted_column():
    ds = run_sas(_linear_src())
    df = ds["scored"]
    assert "_PREDICTED_" in df.columns
    assert len(df) == 8
    assert "_INTO_" not in df.columns


def test_hpsplit_regression_low_error_on_exact_linear_data():
    ds = run_sas(_linear_src())
    df = ds["scored"]
    import math
    rmse = math.sqrt(((df["_PREDICTED_"] - df["z"]) ** 2).mean())
    assert rmse < 1.0


def test_hpsplit_regression_maxdepth_constrains_fit():
    # Depth-1 tree can only do one split, so it won't perfectly fit 8 points.
    # Unconstrained depth should do better (lower RMSE).
    src_shallow = """
    data pts;
      input x z;
      datalines;
    1 1
    2 4
    3 9
    4 16
    5 25
    6 36
    7 49
    8 64
    ;
    run;
    proc hpsplit data=pts maxdepth=1 out=shallow;
      model z = x;
    run;
    proc hpsplit data=pts out=deep;
      model z = x;
    run;
    """
    ds = run_sas(src_shallow)
    import math
    shallow_rmse = math.sqrt(((ds["shallow"]["_PREDICTED_"] - ds["shallow"]["z"]) ** 2).mean())
    deep_rmse = math.sqrt(((ds["deep"]["_PREDICTED_"] - ds["deep"]["z"]) ** 2).mean())
    assert deep_rmse < shallow_rmse


def test_hpsplit_regression_runtime_function_direct():
    import pandas as pd
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [2.0, 4.0, 6.0, 8.0]})
    result = _r.proc_hpsplit_fit(df, "y", ["x"], mode="regression")
    assert "_PREDICTED_" in result.columns
    assert len(result) == 4


def test_hpsplit_regression_no_class_no_model_error():
    src = """
    data pts;
      input x z;
      datalines;
    1 2
    2 4
    ;
    run;
    proc hpsplit data=pts out=s;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)


def test_hpsplit_regression_output_out_form():
    src = """
    data pts;
      input x y z;
      datalines;
    1 2 5
    2 4 9
    3 6 13
    ;
    run;
    proc hpsplit data=pts;
      model z = x y;
      output out=scored2;
    run;
    """
    ds = run_sas(src)
    assert "_PREDICTED_" in ds["scored2"].columns
    assert len(ds["scored2"]) == 3

"""Tests for PROC HPNEURAL in regression mode and multi-layer HIDDEN."""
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


_LINEAR_DATA = """
    data pts;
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
    9 10 39
    10 11 43
    ;
    run;
"""


def test_hpneural_regression_produces_predicted_column():
    src = _LINEAR_DATA + """
    proc hpneural data=pts out=scored;
      model y = x1 x2;
    run;
    """
    ds = run_sas(src)
    df = ds["scored"]
    assert "_PREDICTED_" in df.columns
    assert len(df) == 10
    assert "_INTO_" not in df.columns


def test_hpneural_regression_reasonable_fit_on_linear_data():
    src = _LINEAR_DATA + """
    proc hpneural data=pts hidden=20 out=scored;
      model y = x1 x2;
    run;
    """
    ds = run_sas(src)
    df = ds["scored"]
    import math
    rmse = math.sqrt(((df["_PREDICTED_"] - df["y"]) ** 2).mean())
    # Neural nets can overfit perfectly here; just verify it converges
    assert rmse < 10.0


def test_hpneural_regression_target_statement_level_int():
    """TARGET var /LEVEL=INT triggers regression mode in real SAS HPNEURAL syntax."""
    src = _LINEAR_DATA + """
    proc hpneural data=pts out=scored;
      input x1 x2 /level=int;
      target y /level=int;
    run;
    """
    ds = run_sas(src)
    df = ds["scored"]
    assert "_PREDICTED_" in df.columns
    assert len(df) == 10


def test_hpneural_multilayer_hidden_statement():
    """Multiple HIDDEN statements build a multi-layer network."""
    src = _LINEAR_DATA + """
    proc hpneural data=pts out=scored;
      model y = x1 x2;
      hidden 8;
      hidden 4;
    run;
    """
    ds = run_sas(src)
    df = ds["scored"]
    assert "_PREDICTED_" in df.columns
    assert len(df) == 10


def test_hpneural_regression_runtime_direct():
    import pandas as pd
    df = pd.DataFrame({
        "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        "y": [3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0, 17.0],
    })
    result = _r.proc_hpneural_fit(df, "y", ["x"], hidden=10, mode="regression")
    assert "_PREDICTED_" in result.columns
    assert len(result) == 8


def test_hpneural_multilayer_hidden_list_in_runtime():
    import pandas as pd
    df = pd.DataFrame({
        "x": [float(i) for i in range(1, 11)],
        "y": [float(i * 2) for i in range(1, 11)],
    })
    result = _r.proc_hpneural_fit(df, "y", ["x"], hidden=[8, 4], mode="regression")
    assert "_PREDICTED_" in result.columns


def test_hpneural_regression_requires_model_or_target():
    src = """
    data pts;
      input x y;
      datalines;
    1 2
    2 4
    ;
    run;
    proc hpneural data=pts;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)


def test_hpneural_regression_partition_train():
    """PARTITION FRACTION(TRAIN=n) works in regression mode."""
    src = _LINEAR_DATA + """
    proc hpneural data=pts out=scored;
      model y = x1 x2;
      partition fraction(train=0.7);
    run;
    """
    ds = run_sas(src)
    # Scored output covers ALL input rows (predict on full set)
    assert "_PREDICTED_" in ds["scored"].columns

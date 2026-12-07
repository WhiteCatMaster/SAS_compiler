"""Tests for PROC HPREG (high-performance linear regression)."""
import pytest
import pandas as pd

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


_BASIC_DATA = """
    data src;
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
    ;
    run;
"""


def test_hpreg_basic_fit_and_output():
    src = _BASIC_DATA + """
    proc hpreg data=src;
      model y = x1 x2;
      output out=scored p=predicted r=resid;
    run;
    """
    ds = run_sas(src)
    df = ds["scored"]
    assert "predicted" in df.columns
    assert "resid" in df.columns
    assert len(df) == 8
    assert all(abs(r) < 1e-6 for r in df["resid"])


def test_hpreg_predicted_values_match_proc_reg():
    """PROC HPREG and PROC REG should produce identical predictions."""
    src = _BASIC_DATA + """
    proc hpreg data=src;
      model y = x1 x2;
      output out=hpreg_scored p=hpreg_pred;
    run;
    proc reg data=src;
      model y = x1 x2;
      output out=reg_scored p=reg_pred;
    run;
    """
    ds = run_sas(src)
    hpreg_pred = ds["hpreg_scored"]["hpreg_pred"].round(6).tolist()
    reg_pred = ds["reg_scored"]["reg_pred"].round(6).tolist()
    assert hpreg_pred == reg_pred


def test_hpreg_requires_model_statement():
    src = """
    data src;
      input x y;
      datalines;
    1 2
    2 4
    ;
    run;
    proc hpreg data=src;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)


def test_hpreg_selection_forward():
    src = """
    data src;
      input x1 x2 x3 y;
      datalines;
    1 0 0 2
    2 0 0 4
    3 0 0 6
    4 0 0 8
    5 0 0 10
    ;
    run;
    proc hpreg data=src;
      model y = x1 x2 x3 / selection=forward slentry=0.05;
      output out=scored p=predicted;
    run;
    """
    ds = run_sas(src)
    assert "predicted" in ds["scored"].columns


def test_hpreg_runtime_function_matches_proc_reg_fit():
    """proc_hpreg_fit is a thin wrapper — results must match proc_reg_fit."""
    df = pd.DataFrame({
        "x": [1.0, 2.0, 3.0, 4.0, 5.0],
        "y": [2.0, 4.0, 6.0, 8.0, 10.0],
    })
    result_hpreg = _r.proc_hpreg_fit(df, "y", ["x"], out_stats={"p": ["pred"]})
    result_reg = _r.proc_reg_fit(df, "y", ["x"], out_stats={"p": ["pred"]})
    assert result_hpreg["pred"].round(6).tolist() == result_reg["pred"].round(6).tolist()


def test_hpreg_no_output_runs_print_only():
    src = _BASIC_DATA + """
    proc hpreg data=src;
      model y = x1 x2;
    run;
    """
    ds = run_sas(src)
    assert "hpreg_scored" not in ds

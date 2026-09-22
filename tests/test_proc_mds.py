"""Tests for PROC MDS (multidimensional scaling via scikit-learn's
manifold.MDS)."""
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


def _points_datalines() -> str:
    """A handful of points in 3D, fixed seed so the test has no runtime
    dependency on numpy's RNG stream."""
    rng = np.random.default_rng(11)
    n = 15
    x = rng.uniform(0, 10, n)
    y = rng.uniform(0, 10, n)
    z = rng.uniform(0, 10, n)
    lines = [f"{x[i]:.4f} {y[i]:.4f} {z[i]:.4f}" for i in range(n)]
    return "\n".join(lines)


def _mds_src(extra_proc_opts: str = "", extra_stmts: str = "") -> str:
    return f"""
    data src;
      input x y z;
      datalines;
{_points_datalines()}
    ;
    run;
    proc mds data=src {extra_proc_opts};
      var x y z;
      {extra_stmts}
    run;
    """


def test_mds_default_dimension_prints_stress_and_configuration():
    import io
    import contextlib

    src = _mds_src(extra_stmts="output out=scores;")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ds = run_sas(src)
    captured = buf.getvalue()

    assert "The MDS Procedure" in captured
    assert "Stress" in captured
    assert "Configuration" in captured

    df = ds["scores"]
    assert len(df) == 15
    assert "Dim1" in df.columns
    assert "Dim2" in df.columns
    assert "Dim3" not in df.columns


def test_mds_dimension_option_controls_component_count():
    src = _mds_src("dimension=3", extra_stmts="output out=scores;")
    ds = run_sas(src)
    df = ds["scores"]
    assert "Dim1" in df.columns
    assert "Dim2" in df.columns
    assert "Dim3" in df.columns
    assert "Dim4" not in df.columns


def test_mds_out_option_form_also_works():
    src = _mds_src("out=scores2")
    ds = run_sas(src)
    df = ds["scores2"]
    assert len(df) == 15
    assert "Dim1" in df.columns
    assert "Dim2" in df.columns


def test_mds_requires_var_statement():
    src = """
    data src;
      x = 1; y = 2; z = 3;
    run;
    proc mds data=src out=scores;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)


def test_mds_too_few_variables_raises():
    src = """
    data src;
      input x;
      datalines;
    1
    2
    3
    4
    ;
    run;
    proc mds data=src out=scores;
      var x;
    run;
    """
    with pytest.raises(RuntimeError):
        run_sas(src)


def test_mds_too_few_observations_raises():
    src = """
    data src;
      input x y;
      datalines;
    1 2
    3 4
    ;
    run;
    proc mds data=src out=scores dimension=3;
      var x y;
    run;
    """
    with pytest.raises(RuntimeError):
        run_sas(src)


def test_mds_drops_rows_with_missing_var_values():
    src = """
    data src;
      input x y z;
      datalines;
    1 2 3
    4 5 6
    . 8 9
    10 11 .
    13 14 15
    16 17 18
    ;
    run;
    proc mds data=src out=scores;
      var x y z;
    run;
    """
    ds = run_sas(src)
    df = ds["scores"]
    assert len(df) == 4


def test_mds_is_deterministic_across_runs():
    src = _mds_src(extra_stmts="output out=scores;")
    ds1 = run_sas(src)
    ds2 = run_sas(src)
    df1 = ds1["scores"][["Dim1", "Dim2"]].reset_index(drop=True)
    df2 = ds2["scores"][["Dim1", "Dim2"]].reset_index(drop=True)
    assert df1.round(8).equals(df2.round(8))

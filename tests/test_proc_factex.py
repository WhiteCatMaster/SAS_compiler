"""Tests for PROC FACTEX (two-level factorial experimental design
generation), scoped to NLEV=2 designs and either the full factorial or the
single half-fraction (SIZE DESIGN=2**(k-1))."""
import contextlib
import io
import itertools

import pytest

from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse
from sas_compiler.codegen import generate, CodegenError


def run_sas(source: str) -> dict:
    """Compile and execute SAS source, returning the _DS dict of datasets.
    Like PROC POWER-shaped PROCs, FACTEX has no DATA= input, so there's no
    DATA step boilerplate here -- just the PROC step itself."""
    expanded = MacroProcessor().expand(source)
    prog = parse(expanded)
    code = generate(prog)
    g = {}
    exec(compile(code, "<test>", "exec"), g)
    return g["_DS"]


def run_sas_captured(source: str):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ds = run_sas(source)
    return ds, buf.getvalue()


def test_full_factorial_3_factors_has_8_rows_covering_all_combinations():
    src = """
    proc factex;
      factors x1 x2 x3 / nlev=2;
      size design=8;
      output out=ds;
    run;
    """
    ds, captured = run_sas_captured(src)
    df = ds["ds"]
    assert len(df) == 8
    assert list(df.columns) == ["x1", "x2", "x3"]
    got = {tuple(row) for row in df[["x1", "x2", "x3"]].itertuples(index=False)}
    expected = set(itertools.product([-1, 1], repeat=3))
    assert got == expected
    assert "The FACTEX Procedure" in captured
    assert "Number of Factors: 3" in captured
    assert "Design Points: 8" in captured


def test_size_design_omitted_defaults_to_full_factorial():
    src = """
    proc factex;
      factors x1 x2 x3;
      output out=ds;
    run;
    """
    ds = run_sas(src)
    df = ds["ds"]
    assert len(df) == 8
    got = {tuple(row) for row in df[["x1", "x2", "x3"]].itertuples(index=False)}
    assert got == set(itertools.product([-1, 1], repeat=3))


def test_half_fraction_3_factors_has_4_rows_and_correct_generator():
    src = """
    proc factex;
      factors a b c / nlev=2;
      size design=4;
      output out=ds;
    run;
    """
    ds, captured = run_sas_captured(src)
    df = ds["ds"]
    assert len(df) == 4
    assert list(df.columns) == ["a", "b", "c"]
    # Classic half-fraction generator: C = A*B (elementwise).
    assert (df["c"] == df["a"] * df["b"]).all()
    # Every row is a genuine +-1 combination, and all 4 rows are distinct.
    assert set(df["a"]) <= {-1, 1}
    assert set(df["b"]) <= {-1, 1}
    assert set(df["c"]) <= {-1, 1}
    assert len(set(df.itertuples(index=False, name=None))) == 4
    assert "Design Points: 4" in captured
    assert "Half-fraction" in captured


def test_full_factorial_4_factors_has_16_rows():
    src = """
    proc factex;
      factors w x y z / nlev=2;
      size design=16;
      output out=ds;
    run;
    """
    ds = run_sas(src)
    df = ds["ds"]
    assert len(df) == 16
    got = {tuple(row) for row in df[["w", "x", "y", "z"]].itertuples(index=False)}
    assert got == set(itertools.product([-1, 1], repeat=4))


def test_output_out_produces_expected_shape_and_columns():
    src = """
    proc factex;
      factors p1 p2 / nlev=2;
      output out=design1;
    run;
    """
    ds = run_sas(src)
    df = ds["design1"]
    assert list(df.columns) == ["p1", "p2"]
    assert len(df) == 4
    for col in ("p1", "p2"):
        assert set(df[col]) == {-1, 1}


def test_unsupported_size_design_raises_codegen_error():
    src = """
    proc factex;
      factors a b c;
      size design=5;
      output out=ds;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)


def test_nlev_other_than_2_raises_codegen_error():
    src = """
    proc factex;
      factors a b c / nlev=3;
      output out=ds;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)


def test_fewer_than_2_factors_raises_codegen_error():
    src = """
    proc factex;
      factors a;
      output out=ds;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)


def test_missing_factors_statement_raises_codegen_error():
    src = """
    proc factex;
      size design=4;
      output out=ds;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)


def test_no_output_statement_still_prints_report():
    src = """
    proc factex;
      factors a b;
    run;
    """
    ds, captured = run_sas_captured(src)
    assert "The FACTEX Procedure" in captured
    assert "Design Points: 4" in captured
    assert ds == {}

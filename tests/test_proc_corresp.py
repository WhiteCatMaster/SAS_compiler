"""Tests for PROC CORRESP (simple correspondence analysis via SVD)."""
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


def _two_cluster_src(extra_proc_opts: str = "") -> str:
    """Four row categories (R1..R4) crossed with two column categories
    (A, B): R1/R2 strongly associate with A, R3/R4 strongly associate
    with B -- an obvious two-cluster row/column association pattern.
    A 4x2 table has rank <= min(4,2)-1 == 1, so all of the association is
    necessarily carried by the first (only non-degenerate) dimension."""
    rows = (
        ["R1 A"] * 6 + ["R1 B"] * 1 +
        ["R2 A"] * 5 + ["R2 B"] * 1 +
        ["R3 A"] * 1 + ["R3 B"] * 6 +
        ["R4 A"] * 1 + ["R4 B"] * 5
    )
    datalines = "\n".join(rows)
    return f"""
    data src;
      input grp $ cat $;
      datalines;
{datalines}
    ;
    run;
    proc corresp data=src {extra_proc_opts};
      tables grp, cat;
    run;
    """


def test_corresp_separates_two_clusters_along_first_dimension():
    src = _two_cluster_src("out=coords")
    ds = run_sas(src)
    df = ds["coords"]

    rows = df[df["_TYPE_"] == "ROW"].set_index("_NAME_")
    cols = df[df["_TYPE_"] == "COLUMN"].set_index("_NAME_")

    # Only one non-degenerate dimension exists for a 4x2 table.
    assert "Dim1" in df.columns
    assert "Dim2" not in df.columns

    r1, r2 = rows.loc["R1", "Dim1"], rows.loc["R2", "Dim1"]
    r3, r4 = rows.loc["R3", "Dim1"], rows.loc["R4", "Dim1"]
    a, b = cols.loc["A", "Dim1"], cols.loc["B", "Dim1"]

    # R1/R2 share a sign, R3/R4 share the opposite sign.
    assert r1 * r2 > 0
    assert r3 * r4 > 0
    assert r1 * r3 < 0

    # Each row cluster lands on the same side as the column it associates
    # with (the standard CA property: strongly-associated row/column
    # categories share a sign on a given dimension).
    assert r1 * a > 0
    assert r3 * b > 0
    assert a * b < 0


def test_corresp_out_has_type_name_and_dim_columns_stacked_rows_and_cols():
    src = _two_cluster_src("out=coords dimension=2")
    ds = run_sas(src)
    df = ds["coords"]

    assert list(df.columns[:2]) == ["_TYPE_", "_NAME_"]
    assert set(df["_TYPE_"]) == {"ROW", "COLUMN"}
    # 4 row categories + 2 column categories.
    assert len(df) == 6
    assert set(df[df["_TYPE_"] == "ROW"]["_NAME_"]) == {"R1", "R2", "R3", "R4"}
    assert set(df[df["_TYPE_"] == "COLUMN"]["_NAME_"]) == {"A", "B"}


def test_corresp_prints_procedure_header_and_tables(capsys):
    src = _two_cluster_src()
    run_sas(src)
    out = capsys.readouterr().out
    assert "The CORRESP Procedure" in out
    assert "Inertia and Chi-Square Decomposition" in out
    assert "Row Coordinates" in out
    assert "Column Coordinates" in out


def test_corresp_inertia_percent_sums_to_full_retained_total():
    # A 3x3 table with two independent-ish diagonal association blocks,
    # so the full rank (2) is retained with DIMENSION=2.
    rows = (
        ["G1 X"] * 8 + ["G1 Y"] * 1 + ["G1 Z"] * 1 +
        ["G2 X"] * 1 + ["G2 Y"] * 8 + ["G2 Z"] * 1 +
        ["G3 X"] * 1 + ["G3 Y"] * 1 + ["G3 Z"] * 8
    )
    datalines = "\n".join(rows)
    src = f"""
    data src2;
      input grp $ cat $;
      datalines;
{datalines}
    ;
    run;
    proc corresp data=src2 dimension=2;
      tables grp, cat;
    run;
    """
    import io
    import contextlib

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        run_sas(src)
    captured = buf.getvalue()

    cum_values = [
        float(v) for v in re.findall(r"Dim2\s+[\d.eE+-]+\s+[\d.eE+-]+\s+[\d.eE+-]+\s+([\d.eE+-]+)", captured)
    ]
    assert cum_values, f"couldn't find Dim2's Cumulative Percent in:\n{captured}"
    # The cumulative percent through the last retained dimension should be
    # (approximately) the full 100%.
    assert cum_values[0] == pytest.approx(100.0, abs=1e-6)


def test_corresp_requires_exactly_two_tables_variables_one_given():
    src = """
    data src;
      input grp $ cat $;
      datalines;
    A P
    B Q
    ;
    run;
    proc corresp data=src;
      tables grp;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)


def test_corresp_requires_exactly_two_tables_variables_three_given():
    src = """
    data src;
      input grp $ cat $ extra $;
      datalines;
    A P M
    B Q N
    ;
    run;
    proc corresp data=src;
      tables grp, cat, extra;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)

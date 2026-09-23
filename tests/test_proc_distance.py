import math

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


def test_distance_euclid_matches_hand_computed_values(capsys):
    # Two points: (0, 0) and (3, 4) -> Euclidean distance = 5.
    src = """
    data points;
      input x y;
      datalines;
    0 0
    3 4
    ;
    run;
    proc distance data=points method=euclid out=dmat;
      var x y;
    run;
    """
    ds = run_sas(src)
    out = capsys.readouterr().out

    assert "The DISTANCE Procedure" in out
    assert "Distance Method: EUCLID" in out

    dmat = ds["dmat"]
    assert dmat.iloc[0, 0] == pytest.approx(0.0)
    assert dmat.iloc[0, 1] == pytest.approx(5.0)
    assert dmat.iloc[1, 0] == pytest.approx(5.0)
    assert dmat.iloc[1, 1] == pytest.approx(0.0)


def test_distance_cityblock_matches_hand_computed_values(capsys):
    # Same two points: (0, 0) and (3, 4) -> Manhattan distance = 3 + 4 = 7.
    src = """
    data points;
      input x y;
      datalines;
    0 0
    3 4
    ;
    run;
    proc distance data=points method=cityblock out=dmat;
      var x y;
    run;
    """
    ds = run_sas(src)
    out = capsys.readouterr().out

    assert "Distance Method: CITYBLOCK" in out
    dmat = ds["dmat"]
    assert dmat.iloc[0, 1] == pytest.approx(7.0)
    assert dmat.iloc[1, 0] == pytest.approx(7.0)


def test_distance_corr_perfectly_correlated_rows(capsys):
    # Row 1: 1 2 3 4 ; Row 2: 2 4 6 8 (perfectly positively correlated,
    # same shape scaled up) -> CORR distance ~ 0.
    # Row 3: -1 -2 -3 -4 (perfectly negatively correlated with row 1) ->
    # CORR distance ~ 2.
    src = """
    data rows;
      input a b c d;
      datalines;
    1 2 3 4
    2 4 6 8
    -1 -2 -3 -4
    ;
    run;
    proc distance data=rows method=corr out=dmat;
      var a b c d;
    run;
    """
    ds = run_sas(src)
    dmat = ds["dmat"]
    assert dmat.iloc[0, 0] == pytest.approx(0.0, abs=1e-6)  # self-distance
    assert dmat.iloc[0, 1] == pytest.approx(0.0, abs=1e-6)  # vs. row 2 (positively correlated)
    assert dmat.iloc[0, 2] == pytest.approx(2.0, abs=1e-6)  # vs. row 3 (negatively correlated)


def test_distance_std_changes_distances_relative_to_unstandardized(capsys):
    # Two variables on very different scales: x in {0, 1}, y in {0, 100}.
    # Unstandardized Euclidean distance between the two rows is dominated
    # by y; standardizing each column to unit sample variance should
    # change the computed distance.
    src_raw = """
    data points;
      input x y;
      datalines;
    0 0
    1 100
    ;
    run;
    proc distance data=points method=euclid out=draw;
      var x y;
    run;
    """
    ds_raw = run_sas(src_raw)
    raw_dist = ds_raw["draw"].iloc[0, 1]

    src_std = """
    data points;
      input x y;
      datalines;
    0 0
    1 100
    ;
    run;
    proc distance data=points method=euclid std=std out=dstd;
      var x y;
    run;
    """
    ds_std = run_sas(src_std)
    out_std = capsys.readouterr().out
    assert "Standardized (STD)" in out_std
    std_dist = ds_std["dstd"].iloc[0, 1]

    assert raw_dist == pytest.approx(math.hypot(1, 100))
    assert std_dist != pytest.approx(raw_dist)
    # With only 2 observations, standardizing each column to zero mean /
    # unit sample (ddof=1) variance makes both columns' two values land at
    # +/- 1/sqrt(2) -- i.e. a difference of sqrt(2) on *each* standardized
    # column -- so the standardized Euclidean distance is
    # sqrt(sqrt(2)**2 + sqrt(2)**2) = 2.
    assert std_dist == pytest.approx(2.0, abs=1e-6)


def test_distance_out_produces_nxn_shape(capsys):
    src = """
    data points;
      input x y;
      datalines;
    1 1
    2 2
    3 3
    ;
    run;
    proc distance data=points method=euclid out=dmat;
      var x y;
    run;
    """
    ds = run_sas(src)
    out_df = ds["dmat"]

    assert list(out_df.columns) == ["Distance1", "Distance2", "Distance3"]
    assert len(out_df) == 3
    # Diagonal is all zero (self-distance).
    for i in range(3):
        assert out_df.iloc[i, i] == pytest.approx(0.0)
    # Symmetric.
    assert out_df.iloc[0, 1] == pytest.approx(out_df.iloc[1, 0])


def test_distance_requires_var_statement():
    src = """
    data points;
      input x y;
      datalines;
    1 1
    2 2
    ;
    run;
    proc distance data=points;
    run;
    """
    with pytest.raises(CodegenError, match="VAR statement"):
        run_sas(src)


def test_distance_requires_at_least_two_var_variables():
    src = """
    data points;
      input x y;
      datalines;
    1 1
    2 2
    ;
    run;
    proc distance data=points;
      var x;
    run;
    """
    with pytest.raises(CodegenError, match="at least 2 variables"):
        run_sas(src)


def test_distance_unsupported_method_raises():
    src = """
    data points;
      input x y;
      datalines;
    1 1
    2 2
    ;
    run;
    proc distance data=points method=gower;
      var x y;
    run;
    """
    with pytest.raises(CodegenError, match="unrecognized METHOD"):
        run_sas(src)


def test_distance_unsupported_std_raises():
    src = """
    data points;
      input x y;
      datalines;
    1 1
    2 2
    ;
    run;
    proc distance data=points std=range;
      var x y;
    run;
    """
    with pytest.raises(CodegenError, match="unrecognized STD"):
        run_sas(src)

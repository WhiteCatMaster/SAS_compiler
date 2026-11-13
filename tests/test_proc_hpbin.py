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


def test_proc_hpbin_bucket_default_equal_width():
    src = """
    data src;
      input x;
      datalines;
    1
    2
    3
    4
    5
    6
    7
    8
    9
    10
    ;
    run;
    proc hpbin data=src out=binned method=bucket numbin=5;
      var x;
    run;
    """
    ds = run_sas(src)
    out = ds["binned"]
    # x is 1..10 spanning min=1, max=10 -> equal-width edges every 1.8:
    # 1, 2.8, 4.6, 6.4, 8.2, 10
    assert list(out["x_bin"]) == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]


def test_proc_hpbin_bucket_prints_expected_edges(capsys):
    src = """
    data src;
      input x;
      datalines;
    1
    2
    3
    4
    5
    6
    7
    8
    9
    10
    ;
    run;
    proc hpbin data=src out=binned method=bucket numbin=5;
      var x;
    run;
    """
    run_sas(src)
    captured = capsys.readouterr().out
    assert "The HPBIN Procedure" in captured
    for edge in ("2.8", "4.6", "6.4", "8.2"):
        assert edge in captured
    # integer-valued edges render without decimal (SAS BEST12. style)
    assert "1" in captured and "10" in captured


def test_proc_hpbin_quantile_more_balanced_than_bucket():
    # A skewed distribution: nine "low" values clustered from 1-9, plus one
    # large outlier (50).
    skewed_datalines = "\n".join(str(v) for v in [1, 2, 3, 4, 5, 6, 7, 8, 9, 50])

    bucket_src = f"""
    data src;
      input x;
      datalines;
    {skewed_datalines}
    ;
    run;
    proc hpbin data=src out=binned method=bucket numbin=5;
      var x;
    run;
    """
    quantile_src = f"""
    data src;
      input x;
      datalines;
    {skewed_datalines}
    ;
    run;
    proc hpbin data=src out=binned method=quantile numbin=5;
      var x;
    run;
    """
    bucket_counts = run_sas(bucket_src)["binned"]["x_bin"].value_counts().sort_index()
    quantile_counts = run_sas(quantile_src)["binned"]["x_bin"].value_counts().sort_index()

    # BUCKET (equal-width) piles almost everything into the first bin
    # because of the 50 outlier stretching the range.
    assert bucket_counts.max() >= 9
    # QUANTILE (equal-frequency) is much more balanced -- with 10 distinct
    # observations and NUMBIN=5, every bin gets exactly 2.
    assert len(quantile_counts) == 5
    assert (quantile_counts == 2).all()
    # Balance check: QUANTILE's counts have far less spread than BUCKET's.
    assert quantile_counts.std() < bucket_counts.std()


def test_proc_hpbin_multiple_vars_independent_bins():
    src = """
    data src;
      input x y;
      datalines;
    1 100
    2 200
    3 300
    4 400
    5 500
    ;
    run;
    proc hpbin data=src out=binned method=bucket numbin=5;
      var x y;
    run;
    """
    ds = run_sas(src)
    out = ds["binned"]
    assert "x_bin" in out.columns
    assert "y_bin" in out.columns
    # Both x and y are perfectly uniform 5-point ranges, so each should
    # independently land in its own distinct bin 1..5.
    assert list(out["x_bin"]) == [1, 2, 3, 4, 5]
    assert list(out["y_bin"]) == [1, 2, 3, 4, 5]


def test_proc_hpbin_output_out_shape():
    src = """
    data src;
      input x;
      datalines;
    1
    2
    3
    4
    5
    ;
    run;
    proc hpbin data=src out=binned numbin=3;
      var x;
    run;
    """
    ds = run_sas(src)
    out = ds["binned"]
    # Same row count as input, original column preserved, plus the new
    # bin-index column.
    assert len(out) == 5
    assert "x" in out.columns
    assert "x_bin" in out.columns
    # src itself is untouched since OUT= was given.
    assert "x_bin" not in ds["src"].columns


def test_proc_hpbin_out_defaults_to_input_dataset():
    src = """
    data src;
      input x;
      datalines;
    1
    2
    3
    4
    5
    ;
    run;
    proc hpbin data=src numbin=3;
      var x;
    run;
    """
    ds = run_sas(src)
    assert "x_bin" in ds["src"].columns


def test_proc_hpbin_missing_values_get_missing_bin_index():
    src = """
    data src;
      input x;
      datalines;
    1
    2
    .
    4
    5
    ;
    run;
    proc hpbin data=src out=binned method=bucket numbin=5;
      var x;
    run;
    """
    ds = run_sas(src)
    out = ds["binned"]
    assert len(out) == 5
    # The missing x row keeps its place (not dropped) with a missing bin.
    assert pd_isna(out["x_bin"].iloc[2])
    # The other rows still get real bin indices.
    assert not pd_isna(out["x_bin"].iloc[0])
    assert not pd_isna(out["x_bin"].iloc[3])


def pd_isna(v):
    import pandas as pd
    return pd.isna(v)


def test_proc_hpbin_requires_var():
    src = """
    data src;
      input x;
      datalines;
    1
    2
    3
    ;
    run;
    proc hpbin data=src out=binned;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)


def test_proc_hpbin_unsupported_method_raises():
    src = """
    data src;
      input x;
      datalines;
    1
    2
    3
    ;
    run;
    proc hpbin data=src out=binned method=winsorized;
      var x;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)

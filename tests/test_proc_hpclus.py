"""Tests for PROC HPCLUS (high-performance k-means clustering)."""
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


def _two_cluster_src(extra_opts: str = "") -> str:
    return f"""
    data pts;
      input x y;
      datalines;
    1 1
    1.1 0.9
    0.9 1.1
    1.2 1.0
    0.8 1.2
    10 10
    10.1 9.9
    9.9 10.1
    10.2 10.0
    9.8 10.2
    ;
    run;
    proc hpclus data=pts maxclusters=2 {extra_opts};
      var x y;
      output out=clustered;
    run;
    """


def test_hpclus_separates_two_obvious_clusters():
    ds = run_sas(_two_cluster_src())
    df = ds["clustered"]
    assert len(df) == 10
    assert "cluster" in df.columns
    assert set(df["cluster"].unique()) == {1, 2}
    low = df[df["x"] < 5]["cluster"]
    high = df[df["x"] > 5]["cluster"]
    assert low.nunique() == 1
    assert high.nunique() == 1
    assert low.iloc[0] != high.iloc[0]


def test_hpclus_cluster_labels_are_one_based():
    ds = run_sas(_two_cluster_src())
    assert min(ds["clustered"]["cluster"]) == 1


def test_hpclus_three_clusters():
    src = """
    data pts;
      input x y;
      datalines;
    1 1
    1.1 0.9
    1.2 1.1
    10 10
    10.1 9.9
    10.2 10.1
    20 1
    20.1 0.9
    20.2 1.1
    ;
    run;
    proc hpclus data=pts maxclusters=3;
      var x y;
      output out=clustered;
    run;
    """
    ds = run_sas(src)
    df = ds["clustered"]
    assert set(df["cluster"].unique()) == {1, 2, 3}
    # Each region of 3 points should map to the same cluster
    c1 = set(df[df["x"] < 5]["cluster"])
    c2 = set(df[(df["x"] > 5) & (df["x"] < 15)]["cluster"])
    c3 = set(df[df["x"] > 15]["cluster"])
    assert len(c1) == 1
    assert len(c2) == 1
    assert len(c3) == 1
    assert c1 != c2
    assert c2 != c3


def test_hpclus_default_k_is_two():
    src = """
    data pts;
      input x;
      datalines;
    1
    1.1
    0.9
    10
    10.1
    9.9
    ;
    run;
    proc hpclus data=pts;
      var x;
      output out=clustered;
    run;
    """
    ds = run_sas(src)
    assert set(ds["clustered"]["cluster"].unique()) == {1, 2}


def test_hpclus_impute_handles_missing_values():
    src = """
    data pts;
      input x y;
      datalines;
    1 1
    . 0.9
    0.9 .
    10 10
    10.1 .
    . 10.1
    ;
    run;
    proc hpclus data=pts maxclusters=2 impute;
      var x y;
      output out=clustered;
    run;
    """
    ds = run_sas(src)
    df = ds["clustered"]
    assert len(df) == 6
    assert set(df["cluster"].unique()) == {1, 2}


def test_hpclus_requires_var_statement():
    src = """
    data pts;
      input x;
      datalines;
    1
    2
    ;
    run;
    proc hpclus data=pts maxclusters=2;
      output out=clustered;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)


def test_hpclus_cluster_means_are_correct():
    df = pd.DataFrame({
        "x": [1.0, 1.0, 1.0, 9.0, 9.0, 9.0],
        "y": [1.0, 1.0, 1.0, 9.0, 9.0, 9.0],
    })
    result = _r.proc_hpclus_fit(df, ["x", "y"], k=2)
    means = result.groupby("cluster")[["x", "y"]].mean().sort_values("x")
    assert means.iloc[0].tolist() == [1.0, 1.0]
    assert means.iloc[1].tolist() == [9.0, 9.0]


def test_hpclus_maxiter_accepted():
    ds = run_sas(_two_cluster_src("maxiter=100"))
    assert "cluster" in ds["clustered"].columns


def test_hpclus_out_proc_option_form():
    src = """
    data pts;
      input x y;
      datalines;
    1 1
    1.2 0.9
    10 10
    10.2 9.8
    ;
    run;
    proc hpclus data=pts maxclusters=2 out=clustered;
      var x y;
    run;
    """
    ds = run_sas(src)
    assert "cluster" in ds["clustered"].columns
    assert len(ds["clustered"]) == 4

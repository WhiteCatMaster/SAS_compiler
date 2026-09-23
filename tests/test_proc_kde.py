"""Tests for PROC KDE (univariate kernel density estimation via scipy's
gaussian_kde)."""
import numpy as np
import pandas as pd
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


def _bimodal_datalines() -> str:
    """Two well-separated clusters (means -5 and 5, small spread) so the
    fitted density has a clear local maximum near each mean. Generated
    once (fixed seed 42) and pasted as literal datalines so the test has
    no runtime dependency on numpy's RNG stream."""
    rng = np.random.default_rng(42)
    cluster_a = rng.normal(-5, 0.8, 60)
    cluster_b = rng.normal(5, 0.8, 60)
    values = np.concatenate([cluster_a, cluster_b])
    return "\n".join(f"{v:.4f}" for v in values)


def _kde_src(extra_proc_opts: str = "") -> str:
    return f"""
    data src;
      input x;
      datalines;
{_bimodal_datalines()}
    ;
    run;
    proc kde data=src {extra_proc_opts};
      var x;
    run;
    """


def test_kde_out_has_value_and_density_columns_of_expected_length():
    src = _kde_src("out=grid")
    ds = run_sas(src)
    df = ds["grid"]
    assert list(df.columns) == ["Value", "Density"]
    assert len(df) == 401


def test_kde_density_grid_has_local_maxima_near_each_cluster():
    src = _kde_src("out=grid")
    ds = run_sas(src)
    df = ds["grid"].reset_index(drop=True)

    # A local maximum is a point whose density exceeds both neighbors.
    density = df["Density"].to_numpy()
    value = df["Value"].to_numpy()
    is_peak = np.zeros(len(density), dtype=bool)
    is_peak[1:-1] = (density[1:-1] > density[:-2]) & (density[1:-1] > density[2:])
    peak_values = value[is_peak]

    assert any(abs(v - (-5)) < 1.5 for v in peak_values), (
        f"expected a density peak near -5, peaks found at {peak_values}"
    )
    assert any(abs(v - 5) < 1.5 for v in peak_values), (
        f"expected a density peak near 5, peaks found at {peak_values}"
    )


def test_kde_value_grid_spans_observed_min_max():
    src = _kde_src("out=grid")
    ds = run_sas(src)
    df = ds["grid"]
    x = ds["src"]["x"]
    assert df["Value"].min() == pytest.approx(x.min())
    assert df["Value"].max() == pytest.approx(x.max())


def test_kde_prints_summary_not_full_grid(capsys):
    src = _kde_src("out=grid")
    run_sas(src)
    out = capsys.readouterr().out
    assert "The KDE Procedure" in out
    assert "Bandwidth" in out
    assert "N observations used: 120" in out
    # Only a short summary should reach the console -- not all 401 rows.
    assert out.count("\n") < 20


def test_kde_requires_var_statement():
    src = """
    data src;
      x = 1;
    run;
    proc kde data=src out=grid;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)


def test_kde_rejects_more_than_one_var():
    src = """
    data src;
      input x y;
      datalines;
    1 2
    2 3
    3 4
    4 5
    ;
    run;
    proc kde data=src out=grid;
      var x y;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)


def test_kde_out_is_optional():
    # Without OUT=, PROC KDE still runs and prints, it just produces no dataset.
    src = _kde_src()
    ds = run_sas(src)
    assert "grid" not in ds

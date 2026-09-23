"""Tests for PROC FMM (finite mixture models / Gaussian mixture
clustering via scikit-learn's GaussianMixture)."""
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


def _two_blobs_src(extra_opts: str = "") -> str:
    # Two well-separated 2-D Gaussian blobs: 30 points near (0, 0) and 30
    # points near (20, 20), so K=2 should recover both cleanly.
    rng = np.random.RandomState(42)
    blob1 = rng.normal(loc=0.0, scale=1.0, size=(30, 2))
    blob2 = rng.normal(loc=20.0, scale=1.0, size=(30, 2))
    lines = []
    for x, y in blob1:
        lines.append(f"{x} {y}")
    for x, y in blob2:
        lines.append(f"{x} {y}")
    datalines = "\n".join(lines)
    return f"""
    data points;
      input x y;
      datalines;
{datalines}
    ;
    run;
    proc fmm data=points {extra_opts};
      var x y;
      output out=scored;
    run;
    """


def test_fmm_recovers_component_means_and_weights(capsys):
    src = _two_blobs_src("k=2")
    ds = run_sas(src)
    out = capsys.readouterr().out

    assert "The FMM Procedure" in out
    assert "Log Likelihood" in out

    df = ds["scored"]
    assert len(df) == 60

    # The two fitted component means should land close to (0, 0) and
    # (20, 20), in either order.
    clusters = sorted(df["Cluster"].unique())
    assert clusters == [1, 2]
    means = df.groupby("Cluster")[["x", "y"]].mean()
    low = means.min(axis=0)
    high = means.max(axis=0)
    assert low["x"] == pytest.approx(0.0, abs=2.0)
    assert low["y"] == pytest.approx(0.0, abs=2.0)
    assert high["x"] == pytest.approx(20.0, abs=2.0)
    assert high["y"] == pytest.approx(20.0, abs=2.0)

    # Mixing proportions should be close to the true 50/50 split.
    sizes = df["Cluster"].value_counts(normalize=True)
    for prop in sizes:
        assert prop == pytest.approx(0.5, abs=0.15)


def test_fmm_output_has_cluster_and_prob_columns_summing_to_one():
    src = _two_blobs_src("k=2")
    ds = run_sas(src)
    df = ds["scored"]

    assert "Cluster" in df.columns
    assert "Prob1" in df.columns
    assert "Prob2" in df.columns
    assert "Prob3" not in df.columns

    prob_sums = df["Prob1"] + df["Prob2"]
    assert prob_sums.round(6).eq(1.0).all()

    # The hard Cluster assignment should match the argmax of the
    # posterior probabilities.
    argmax_cluster = df[["Prob1", "Prob2"]].to_numpy().argmax(axis=1) + 1
    assert (df["Cluster"].to_numpy() == argmax_cluster).all()


def test_fmm_default_k_is_two(capsys):
    src = _two_blobs_src()  # no K= option
    run_sas(src)
    out = capsys.readouterr().out
    assert "Number of Components: 2" in out


def test_fmm_requires_var_statement():
    src = """
    data src;
      x = 1;
    run;
    proc fmm data=src out=scored;
    run;
    """
    with pytest.raises(CodegenError, match="VAR statement"):
        run_sas(src)

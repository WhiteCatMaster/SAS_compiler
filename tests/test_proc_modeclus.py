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


_TWO_BLOBS_PLUS_NOISE = """
data points;
  input x y;
  datalines;
1 1
1.1 0.9
0.9 1.1
1.05 1.0
0.95 0.95
10 10
10.1 9.9
9.9 10.1
10.05 10.0
9.95 9.95
50 -30
-40 60
;
run;
"""


def test_modeclus_finds_two_clusters_and_flags_noise(capsys):
    src = _TWO_BLOBS_PLUS_NOISE + """
    proc modeclus data=points r=0.5 min_samples=3;
      var x y;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out

    assert "The MODECLUS Procedure" in out
    assert "Cluster Summary" in out
    # 2 dense blobs -> clusters 1 and 2 in the output, plus the 2 far-flung
    # scattered points reported as unclustered (Cluster 0 / noise).
    assert "Cluster 0 (unclustered / noise) observations: 2" in out


def test_modeclus_output_out_has_cluster_column(capsys):
    src = _TWO_BLOBS_PLUS_NOISE + """
    proc modeclus data=points r=0.5 min_samples=3;
      var x y;
      output out=clustered;
    run;
    """
    ds = run_sas(src)
    capsys.readouterr()

    out_df = ds["clustered"]
    assert "Cluster" in out_df.columns
    assert len(out_df) == 12  # all input rows, none dropped (no missing VAR values)
    # Exactly 2 rows should land in the noise bucket (Cluster 0).
    assert (out_df["Cluster"] == 0).sum() == 2
    # The rest should be split across exactly 2 real clusters (1 and 2).
    assert set(out_df.loc[out_df["Cluster"] != 0, "Cluster"].unique()) == {1, 2}


def test_modeclus_proc_level_out_option(capsys):
    src = _TWO_BLOBS_PLUS_NOISE + """
    proc modeclus data=points out=clustered r=0.5 min_samples=3;
      var x y;
    run;
    """
    ds = run_sas(src)
    capsys.readouterr()

    assert "Cluster" in ds["clustered"].columns


def test_modeclus_tiny_radius_drives_everything_to_noise(capsys):
    src = _TWO_BLOBS_PLUS_NOISE + """
    proc modeclus data=points r=0.0001 min_samples=3;
      var x y;
      output out=clustered;
    run;
    """
    ds = run_sas(src)
    out = capsys.readouterr().out

    # A radius far tighter than any real inter-point distance means no
    # point has enough neighbors within eps -> everything is noise.
    assert (ds["clustered"]["Cluster"] == 0).all()
    assert "Cluster 0 (unclustered / noise) observations: 12" in out


def test_modeclus_single_var_is_allowed(capsys):
    src = """
    data points;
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
    proc modeclus data=points r=0.6 min_samples=2;
      var x;
      output out=clustered;
    run;
    """
    ds = run_sas(src)
    capsys.readouterr()

    assert "Cluster" in ds["clustered"].columns
    assert len(ds["clustered"]) == 6


def test_modeclus_requires_var_statement(capsys):
    src = """
    data points;
      input x y;
      datalines;
    1 1
    2 2
    ;
    run;
    proc modeclus data=points;
    run;
    """
    with pytest.raises(CodegenError, match="VAR statement"):
        run_sas(src)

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


def test_varclus_two_correlated_groups_cluster_together(capsys):
    src = """
    data points;
      input a b c d;
      datalines;
    1 1.1 10 20.5
    2 2.2 9 19.0
    3 2.9 11 21.2
    4 4.1 8 18.7
    5 5.0 12 22.1
    6 6.2 7 17.9
    7 6.9 13 23.0
    8 8.1 6 16.8
    ;
    run;
    proc varclus data=points maxclusters=2;
      var a b c d;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out

    assert "The VARCLUS Procedure" in out
    assert "Number of Clusters: 2" in out
    assert "Cluster Summary" in out
    for name in ("a", "b", "c", "d"):
        assert name in out


def test_varclus_output_out_has_variable_and_cluster_columns():
    src = """
    data points;
      input a b c d;
      datalines;
    1 1.1 10 20.5
    2 2.2 9 19.0
    3 2.9 11 21.2
    4 4.1 8 18.7
    5 5.0 12 22.1
    6 6.2 7 17.9
    7 6.9 13 23.0
    8 8.1 6 16.8
    ;
    run;
    proc varclus data=points maxclusters=2;
      var a b c d;
      output out=clustered;
    run;
    """
    ds = run_sas(src)
    df = ds["clustered"]
    assert len(df) == 4
    assert list(df.columns) == ["Variable", "Cluster"]
    assert set(df["Variable"]) == {"a", "b", "c", "d"}
    assert set(df["Cluster"].unique()) == {1, 2}

    # a/b are strongly positively correlated with each other, c/d are
    # strongly negatively correlated with each other, and the two pairs
    # are essentially uncorrelated across groups -- they should land in
    # separate clusters, with a/b sharing one cluster and c/d the other.
    by_var = df.set_index("Variable")["Cluster"]
    assert by_var["a"] == by_var["b"]
    assert by_var["c"] == by_var["d"]
    assert by_var["a"] != by_var["c"]


def test_varclus_out_as_proc_statement_option():
    src = """
    data points;
      input a b c d;
      datalines;
    1 1.1 10 20.5
    2 2.2 9 19.0
    3 2.9 11 21.2
    4 4.1 8 18.7
    5 5.0 12 22.1
    6 6.2 7 17.9
    7 6.9 13 23.0
    8 8.1 6 16.8
    ;
    run;
    proc varclus data=points maxclusters=2 out=clustered;
      var a b c d;
    run;
    """
    ds = run_sas(src)
    assert "clustered" in ds
    assert len(ds["clustered"]) == 4


def test_varclus_default_maxclusters_is_two():
    src = """
    data points;
      input a b c;
      datalines;
    1 1.1 10
    2 2.2 9
    3 2.9 11
    4 4.1 8
    ;
    run;
    proc varclus data=points;
      var a b c;
      output out=clustered;
    run;
    """
    ds = run_sas(src)
    df = ds["clustered"]
    assert len(set(df["Cluster"].unique())) <= 2


def test_varclus_requires_var_statement():
    src = """
    data src;
      a = 1;
      b = 2;
    run;
    proc varclus data=src maxclusters=2;
    run;
    """
    with pytest.raises(CodegenError, match="VAR statement"):
        run_sas(src)


def test_varclus_requires_at_least_two_variables():
    src = """
    data src;
      input a;
      datalines;
    1
    2
    3
    ;
    run;
    proc varclus data=src maxclusters=2;
      var a;
    run;
    """
    with pytest.raises(CodegenError, match="at least 2 VAR variables"):
        run_sas(src)

import pytest

from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse
from sas_compiler.codegen import generate, CodegenError
from sas_compiler.runtime import t_crit


def run_sas(source: str) -> dict:
    """Compile and execute SAS source, returning the _DS dict of datasets."""
    expanded = MacroProcessor().expand(source)
    prog = parse(expanded)
    code = generate(prog)
    g = {}
    exec(compile(code, "<test>", "exec"), g)
    return g["_DS"]


WEIGHTED_DATA = """
data src;
  input x w;
  datalines;
10 1
20 2
30 3
40 4
;
run;
"""


def test_surveymeans_weighted_mean_and_stderr():
    src = WEIGHTED_DATA + """
    proc surveymeans data=src;
      var x;
      weight w;
      output out=stats;
    run;
    """
    ds = run_sas(src)
    row = ds["stats"].iloc[0]

    # Hand-computed: sum(w*x)/sum(w) = (10*1+20*2+30*3+40*4)/10 = 30
    assert row["Mean"] == pytest.approx(30.0)
    assert row["N"] == 4

    # weighted variance = sum(w*(x-mean)**2)/sum(w) = 1000/10 = 100
    # stderr = sqrt(variance / N) = sqrt(100/4) = 5
    assert row["StdErr"] == pytest.approx(5.0)

    tcrit = t_crit(3)
    assert row["LowerCL"] == pytest.approx(30.0 - tcrit * 5.0)
    assert row["UpperCL"] == pytest.approx(30.0 + tcrit * 5.0)


def test_surveymeans_unweighted_matches_plain_mean():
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
    proc surveymeans data=src;
      var x;
      output out=stats;
    run;
    """
    ds = run_sas(src)
    row = ds["stats"].iloc[0]
    assert row["Mean"] == pytest.approx(3.0)
    assert row["N"] == 5


def test_surveymeans_output_out_shape():
    src = WEIGHTED_DATA + """
    proc surveymeans data=src;
      var x w;
      output out=stats;
    run;
    """
    ds = run_sas(src)
    out = ds["stats"]
    assert list(out.columns) == ["Variable", "N", "Mean", "StdErr", "LowerCL", "UpperCL"]
    assert len(out) == 2
    assert set(out["Variable"]) == {"x", "w"}


def test_surveymeans_prints_report(capsys):
    src = WEIGHTED_DATA + """
    proc surveymeans data=src;
      var x;
      weight w;
    run;
    """
    run_sas(src)
    captured = capsys.readouterr()
    assert "The SURVEYMEANS Procedure" in captured.out


def test_surveymeans_missing_var_raises():
    src = WEIGHTED_DATA + """
    proc surveymeans data=src;
      weight w;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)


def test_surveymeans_multiple_weight_vars_raises():
    src = WEIGHTED_DATA + """
    proc surveymeans data=src;
      var x;
      weight w x;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)

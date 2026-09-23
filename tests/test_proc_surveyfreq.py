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


WEIGHTED_DATA = """
data one;
  input grp $ w;
  datalines;
A 10
A 20
B 5
B 15
B 25
;
run;
"""


def test_surveyfreq_weighted_frequency_percent_matches_hand_computation(capsys):
    # Weights: A -> 10, 20 (sum 30); B -> 5, 15, 25 (sum 45); total 75.
    # Percent(A) = 30/75*100 = 40.0, Percent(B) = 60.0.
    # Hand-derived SRSWR ratio-estimator std err of percent for both
    # categories works out to 4/15*100 = 26.6667 (see runtime.py's
    # _survey_ratio_stderr for the formula).
    src = WEIGHTED_DATA + """
    proc surveyfreq data=one;
      tables grp;
      weight w;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out

    assert "The SURVEYFREQ Procedure" in out
    assert "30.0000" in out and "40.0000" in out
    assert "45.0000" in out and "60.0000" in out
    assert "26.6667" in out


def test_surveyfreq_unweighted_matches_plain_freq_percentages(capsys):
    # No WEIGHT statement -> every row counts as weight 1, so percentages
    # must match plain unweighted PROC FREQ percentages (3/5=60%, 2/5=40%).
    src = """
    data two;
      input g $;
      datalines;
    A
    A
    A
    B
    B
    ;
    run;
    proc surveyfreq data=two;
      tables g;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out

    assert "60.0000" in out
    assert "40.0000" in out


def test_surveyfreq_output_out_dataset_shape():
    src = WEIGHTED_DATA + """
    proc surveyfreq data=one;
      tables grp;
      weight w;
      output out=outds;
    run;
    """
    ds = run_sas(src)
    out = ds["outds"]
    assert set(out.columns) == {"grp", "Frequency", "Percent", "StdErr"}
    assert len(out) == 2

    row_a = out.loc[out["grp"] == "A"].iloc[0]
    row_b = out.loc[out["grp"] == "B"].iloc[0]
    assert row_a["Frequency"] == pytest.approx(30.0)
    assert row_a["Percent"] == pytest.approx(40.0)
    assert row_b["Frequency"] == pytest.approx(45.0)
    assert row_b["Percent"] == pytest.approx(60.0)


def test_surveyfreq_missing_tables_raises():
    src = WEIGHTED_DATA + """
    proc surveyfreq data=one;
      weight w;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)


def test_surveyfreq_two_way_tables_raises():
    # Two-way TABLES a*b crosstabs are an explicit, documented scope cut.
    src = WEIGHTED_DATA + """
    proc surveyfreq data=one;
      tables grp*w;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)


def test_surveyfreq_strata_raises():
    # STRATA/CLUSTER design statements are out of scope -- only a plain
    # WEIGHT statement is supported.
    src = WEIGHTED_DATA + """
    proc surveyfreq data=one;
      tables grp;
      strata w;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)

"""Tests for the focused PROC CANDISC pooled-covariance classifier."""
import contextlib
import io

import pytest

from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse
from sas_compiler.codegen import generate, CodegenError


def run_sas(source: str) -> dict:
    expanded = MacroProcessor().expand(source)
    prog = parse(expanded)
    code = generate(prog)
    namespace = {}
    exec(compile(code, "<test>", "exec"), namespace)
    return namespace["_DS"]


def run_and_capture(source: str) -> str:
    expanded = MacroProcessor().expand(source)
    prog = parse(expanded)
    code = generate(prog)
    namespace = {}
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        exec(compile(code, "<test>", "exec"), namespace)
    return output.getvalue()


def _basic_source(extra_proc: str = "", extra_statements: str = "") -> str:
    return f"""
    data candisc_points;
      input x1 x2 group $;
      datalines;
    1 2 A
    2 1 A
    1.5 1.5 A
    2.5 2.5 A
    0.5 1.0 A
    .  1.5 A
    20 21 B
    21 20 B
    20.5 20.5 B
    19.5 20 B
    21.5 21 B
    20 19.5 B
    ;
    run;
    proc candisc data=candisc_points out=scored {extra_proc};
      class group;
      var x1 x2;
      {extra_statements}
    run;
    """


def test_candisc_scores_complete_rows_in_input_order_with_posteriors():
    ds = run_sas(_basic_source())
    result = ds["scored"]

    # The row with a missing predictor is omitted, while the remaining rows
    # stay in their original order (including the original x1/x2 values).
    assert len(result) == 11
    assert result[["x1", "x2"]].values.tolist() == [
        [1.0, 2.0], [2.0, 1.0], [1.5, 1.5], [2.5, 2.5], [0.5, 1.0],
        [20.0, 21.0], [21.0, 20.0], [20.5, 20.5], [19.5, 20.0],
        [21.5, 21.0], [20.0, 19.5],
    ]
    assert "_INTO_" in result.columns
    assert {"prob_A", "prob_B"}.issubset(result.columns)
    assert (result["_INTO_"] == result["group"]).mean() > 0.9
    sums = result["prob_A"] + result["prob_B"]
    assert (sums.round(6) == 1.0).all()


def test_candisc_report_has_class_summary_and_pooled_covariance():
    output = run_and_capture(_basic_source())
    assert "The CANDISC Procedure" in output
    assert "Observations Read: 12" in output
    assert "Observations Used: 11" in output
    assert "Class Summary" in output
    assert "Frequency" in output
    assert "Mean_x1" in output
    assert "Pooled Covariance Matrix" in output
    assert "Classification Summary (Resubstitution)" in output
    assert "Resubstitution Accuracy" in output
    assert "Resubstitution Error Rate" in output


def test_candisc_prior_statement_is_applied_and_validated():
    source = _basic_source(extra_statements="priors A=0.8 B=0.2;")
    output = run_and_capture(source)
    assert "Prior" in output
    assert "0.800000" in output
    assert "0.200000" in output

    bad = _basic_source(extra_statements="priors A=0.8 B=0.9;")
    with pytest.raises(RuntimeError, match="sum to 1"):
        run_sas(bad)


def test_candisc_output_statement_and_work_dataset_conventions():
    source = """
    data work.points;
      input x1 x2 group $;
      datalines;
    1 2 A
    2 1 A
    20 21 B
    21 20 B
    ;
    run;
    proc candisc data=work.points;
      class group;
      var x1 x2;
      output out=work.scored;
    run;
    """
    ds = run_sas(source)
    assert "scored" in ds
    assert len(ds["scored"]) == 4
    assert set(ds["scored"]["_INTO_"]) <= {"A", "B"}


def test_candisc_accepts_simple_numeric_var_ranges():
    source = """
    data points;
      input x1 x2 x3 group $;
      datalines;
    1 2 3 A
    2 1 4 A
    3 2 5 A
    4 3 6 A
    20 21 22 B
    21 20 23 B
    22 21 24 B
    23 22 25 B
    ;
    run;
    proc candisc data=points out=scored;
      class group;
      var x1-x3;
    run;
    """
    result = run_sas(source)["scored"]
    assert len(result) == 8
    assert {"prob_A", "prob_B"}.issubset(result.columns)


def test_candisc_requires_one_class_and_nonempty_var_statements():
    source = """
    data points;
      input x1 x2 group $;
      datalines;
    1 2 A
    2 1 B
    ;
    run;
    proc candisc data=points;
      var x1 x2;
    run;
    """
    with pytest.raises(CodegenError, match="CLASS"):
        run_sas(source)

    source = source.replace("      var x1 x2;", "      class group;")
    with pytest.raises(CodegenError, match="VAR"):
        run_sas(source)

    source = source.replace("class group;", "class group group2;")
    with pytest.raises(CodegenError, match="exactly one"):
        # The DATA step has no GROUP2 column, but syntax validation should
        # reject the multiple CLASS declaration before runtime lookup.
        run_sas(source)


def test_candisc_rejects_unsupported_statements_options_and_output_stats():
    source = _basic_source(extra_proc="anova distance")
    with pytest.raises(CodegenError, match="unsupported PROC option"):
        run_sas(source)

    source = _basic_source(extra_statements="by group;")
    with pytest.raises(CodegenError, match="BY"):
        run_sas(source)

    source = _basic_source(extra_statements="output out=other p=prob;")
    with pytest.raises(CodegenError, match="OUTPUT statistics"):
        run_sas(source)


def test_candisc_rejects_non_numeric_predictor():
    source = """
    data points;
      input x1 $ x2 group $;
      datalines;
    A 2 A
    2 1 B
    20 21 B
    21 20 B
    ;
    run;
    proc candisc data=points;
      class group;
      var x1 x2;
    run;
    """
    with pytest.raises(RuntimeError, match="must be numeric"):
        run_sas(source)


def test_candisc_missing_class_is_filtered_before_label_normalization():
    source = """
    data points;
      input x1 x2 group $;
      datalines;
    1 2 A
    2 1 B
    20 21 B
    21 20 B
    22 23
    ;
    run;
    proc candisc data=points out=scored;
      class group;
      var x1 x2;
    run;
    """
    result = run_sas(source)["scored"]
    assert len(result) == 4
    assert "nan" not in set(result["_INTO_"])
    assert "nan" not in set(result["group"])

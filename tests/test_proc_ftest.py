"""Tests for the deliberately scoped PROC FTEST variance-test subset.

The supported grammar is a one-sample ``H0: variance =`` test or a
two-independent-sample test with one CLASS variable and exactly two observed
levels.  These tests use small samples so the variance ratios and confidence
limits are hand-checkable, while SciPy supplies an independent p-value
reference.
"""
import math

import numpy as np
import pytest
from scipy import stats as _stats

from sas_compiler import compile_source
from sas_compiler.codegen import CodegenError, generate
from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import ParseError, parse


def run_sas(source: str) -> dict:
    expanded = MacroProcessor().expand(source)
    program = parse(expanded)
    code = generate(program)
    namespace: dict = {}
    exec(compile(code, "<test_proc_ftest>", "exec"), namespace)
    return namespace["_DS"]


def _one_sample_source(values: str, options: str = "", output: str | None = None) -> str:
    output_stmt = f" output out={output};" if output else ""
    return f"""
    data one;
      input x;
      datalines;
    {values}
    ;
    run;
    proc ftest data=one {options};
      var x;
      {output_stmt}
    run;
    """


# ---------------- one-sample variance test ----------------
def test_ftest_one_sample_defaults_and_hand_computable_f(capsys):
    values = [1, 2, 3, 4, 5]
    variance = float(np.var(values, ddof=1))
    upper = float(_stats.chi2.sf((len(values) - 1) * variance, len(values) - 1))
    two_sided = 2.0 * min(upper, 1.0 - upper)

    run_sas(_one_sample_source("1\n2\n3\n4\n5"))
    out = capsys.readouterr().out

    assert "The FTEST Procedure" in out
    assert "H0: Variance = 1.0000" in out
    assert "N          5" in out
    assert f"Variance   {variance:.4f}" in out
    assert f"F Value    {variance:.4f}" in out
    assert "DF Numerator   4" in out
    assert "DF Denominator ." in out
    assert f"Pr > F     {upper:.4f}" in out
    assert f"Two-sided p-value {two_sided:.4f}" in out


def test_ftest_one_sample_explicit_h0_alpha_limits_and_output(capsys):
    values = [1, 2, 3, 4, 5, 6, 7, 8]
    variance = float(np.var(values, ddof=1))
    h0 = 4.0
    alpha = 0.10
    f_value = variance / h0
    upper = float(_stats.chi2.sf((len(values) - 1) * f_value, len(values) - 1))
    lower = float(_stats.chi2.cdf((len(values) - 1) * f_value, len(values) - 1))
    p_two = 2.0 * min(upper, lower)
    chi_hi = _stats.chi2.ppf(1 - alpha / 2, len(values) - 1)
    chi_lo = _stats.chi2.ppf(alpha / 2, len(values) - 1)

    result = run_sas(
        _one_sample_source(
            "1\n2\n3\n4\n5\n6\n7\n8",
            options="h0=4 alpha=.1",
            output="stats",
        )
    )
    out = capsys.readouterr().out
    row = result["stats"].iloc[0]

    assert "H0: Variance = 4.0000" in out
    assert "Alpha: 0.1000" in out
    assert row["Variable"] == "x"
    assert row["H0"] == pytest.approx(h0)
    assert row["Alpha"] == pytest.approx(alpha)
    assert row["FValue"] == pytest.approx(f_value)
    assert row["DF1"] == 7
    assert math.isinf(row["DF2"])
    assert row["PValueUpper"] == pytest.approx(upper)
    assert row["PValue"] == pytest.approx(p_two)
    assert row["LowerCL"] == pytest.approx((len(values) - 1) * variance / chi_hi)
    assert row["UpperCL"] == pytest.approx((len(values) - 1) * variance / chi_lo)
    assert bool(row["RejectH0"]) == (p_two < alpha)


def test_ftest_alpha_changes_limits_but_not_pvalue(capsys):
    source_default = _one_sample_source("1\n2\n3\n4\n5\n6\n7\n8", output="a")
    source_wide = _one_sample_source(
        "1\n2\n3\n4\n5\n6\n7\n8", options="alpha=.2", output="b"
    )
    result = run_sas(source_default + source_wide)
    out = capsys.readouterr().out
    assert "Alpha: 0.0500" in out
    assert "Alpha: 0.2000" in out
    assert result["a"].iloc[0]["PValue"] == pytest.approx(
        result["b"].iloc[0]["PValue"]
    )
    assert result["a"].iloc[0]["LowerCL"] < result["b"].iloc[0]["LowerCL"]
    assert result["a"].iloc[0]["UpperCL"] > result["b"].iloc[0]["UpperCL"]


def test_ftest_uses_most_recent_dataset_when_data_is_omitted(capsys):
    source = """
    data one;
      input x;
      datalines;
    1
    2
    3
    4
    5
    ;
    run;
    proc ftest;
      var x;
    run;
    """
    run_sas(source)
    out = capsys.readouterr().out
    assert "The FTEST Procedure" in out
    assert "N          5" in out
    assert "H0: Variance = 1.0000" in out


# ---------------- independent two-sample variance test ----------------
def test_ftest_two_sample_matches_hand_ratio_and_scipy(capsys):
    # A has variance 5/3; B has variance 4.  The first-appearance class
    # order is A/B, so the numerator/denominator ratio is 5/12.
    source = """
    data two;
      input group $ x;
      datalines;
    A 1
    A 2
    A 3
    A 4
    B 1
    B 3
    B 5
    ;
    run;
    proc ftest data=two h0=1 alpha=.05;
      class group;
      var x;
    run;
    """
    result = run_sas(source + "proc ftest data=two; class group; var x; output out=r; run;")
    out = capsys.readouterr().out
    a = np.array([1.0, 2.0, 3.0, 4.0])
    b = np.array([1.0, 3.0, 5.0])
    v1, v2 = a.var(ddof=1), b.var(ddof=1)
    f_value = v1 / v2
    upper = float(_stats.f.sf(f_value, len(a) - 1, len(b) - 1))
    lower = float(_stats.f.cdf(f_value, len(a) - 1, len(b) - 1))
    p_two = 2.0 * min(upper, lower)
    row = result["r"].iloc[0]

    assert "The FTEST Procedure" in out
    assert "Class: group" in out
    assert "A            N=4" in out
    assert "B            N=3" in out
    assert f"F Value    {f_value:.4f}" in out
    assert "DF Numerator   3" in out
    assert "DF Denominator 2" in out
    assert f"Pr > F     {upper:.4f}" in out
    assert f"Two-sided p-value {p_two:.4f}" in out
    assert row["Level1"] == "A"
    assert row["Level2"] == "B"
    assert row["Variance1"] == pytest.approx(v1)
    assert row["Variance2"] == pytest.approx(v2)
    assert row["VarianceRatio"] == pytest.approx(f_value)
    assert row["FValue"] == pytest.approx(f_value)
    assert row["DF1"] == 3 and row["DF2"] == 2
    assert row["PValueUpper"] == pytest.approx(upper)
    assert row["PValue"] == pytest.approx(p_two)


def test_ftest_two_sample_missing_values_are_omitted_pairwise(capsys):
    source = """
    data two;
      input group $ x;
      datalines;
    B 10
    A 1
    A .
    B 14
    . 99
    A 3
    B 18
    A 5
    ;
    run;
    proc ftest data=two;
      class group;
      var x;
      output out=missing_results;
    run;
    """
    result = run_sas(source)
    out = capsys.readouterr().out
    row = result["missing_results"].iloc[0]
    # B=[10,14,18] (variance 16), A=[1,3,5] (variance 4); the
    # missing response and missing CLASS row are excluded, not reordered.
    assert row["Level1"] == "B"
    assert row["Level2"] == "A"
    assert row["N"] == 6
    assert row["NMissing"] == 2
    assert row["N1"] == 3 and row["N2"] == 3
    assert row["Variance1"] == pytest.approx(16.0)
    assert row["Variance2"] == pytest.approx(4.0)
    assert row["FValue"] == pytest.approx(4.0)
    assert "N=3" in out


def test_ftest_class_arity_is_exactly_two(capsys):
    one_level = """
    data one;
      input group $ x;
      datalines;
    A 1
    A 2
    A 3
    ;
    run;
    proc ftest data=one; class group; var x; run;
    """
    with pytest.raises(ValueError, match="exactly 2"):
        run_sas(one_level)

    three_levels = one_level.replace("A 3", "A 3\nB 4\nC 5")
    with pytest.raises(ValueError, match="exactly 2"):
        run_sas(three_levels)


# ---------------- missing/degenerate data ----------------
def test_ftest_missing_values_change_n_but_not_analysis_values(capsys):
    source = """
    data d;
      input x;
      datalines;
    1
    .
    2
    4
    5
    ;
    run;
    proc ftest data=d;
      var x;
      output out=r;
    run;
    """
    result = run_sas(source)
    out = capsys.readouterr().out
    expected = _stats.chi2.sf(3 * np.var([1, 2, 4, 5], ddof=1), 3)
    row = result["r"].iloc[0]
    assert "N          4" in out
    assert "N Missing  1" in out
    assert row["N"] == 4 and row["NMissing"] == 1
    assert row["PValueUpper"] == pytest.approx(expected)


def test_ftest_constant_and_insufficient_samples_raise_clear_errors():
    constant = """
    data d;
      input x;
      datalines;
    2
    2
    2
    ;
    run;
    proc ftest data=d; var x; run;
    """
    with pytest.raises(ValueError, match="zero or non-finite"):
        run_sas(constant)

    insufficient = """
    data d;
      input x;
      datalines;
    2
    ;
    run;
    proc ftest data=d; var x; run;
    """
    with pytest.raises(ValueError, match="at least 2"):
        run_sas(insufficient)

    constant_group = """
    data d;
      input group $ x;
      datalines;
    A 1
    A 2
    B 4
    B 4
    ;
    run;
    proc ftest data=d; class group; var x; run;
    """
    with pytest.raises(ValueError, match="zero or non-finite"):
        run_sas(constant_group)


def test_ftest_nonnumeric_response_is_rejected():
    source = """
    data d;
      input x $;
      datalines;
    alpha
    beta
    gamma
    ;
    run;
    proc ftest data=d; var x; run;
    """
    with pytest.raises(ValueError, match="numeric"):
        run_sas(source)


# ---------------- options, filters, output, and unsupported syntax ----------------
def test_ftest_where_and_data_observation_options_preserve_row_order(capsys):
    source = """
    data d;
      input keep x;
      datalines;
    1 1
    0 100
    1 2
    1 4
    1 5
    ;
    run;
    proc ftest data=d(where=(keep = 1));
      var x;
      output out=filtered;
    run;
    proc ftest data=d(firstobs=2 obs=3);
      var x;
      output out=window;
    run;
    """
    result = run_sas(source)
    out = capsys.readouterr().out
    filtered = result["filtered"].iloc[0]
    window = result["window"].iloc[0]
    assert filtered["N"] == 4 and filtered["NMissing"] == 0
    assert filtered["Variance1"] == pytest.approx(np.var([1, 2, 4, 5], ddof=1))
    # FIRSTOBS=2 OBS=3 selects the original rows 2..4, not the filtered
    # result: [100, 2, 4] is still a three-observation input.
    assert "The FTEST Procedure" in out
    assert window["N"] == 3


def test_ftest_where_and_window_valid_case(capsys):
    source = """
    data d;
      input keep x;
      datalines;
    1 1
    0 100
    1 2
    1 4
    1 5
    ;
    run;
    proc ftest data=d(where=(keep = 1) firstobs=2 obs=3);
      var x;
      output out=window;
    run;
    """
    result = run_sas(source)
    row = result["window"].iloc[0]
    # WHERE leaves [1,2,4,5], then FIRSTOBS=2 OBS=3 leaves [2,4,5].
    assert row["N"] == 3
    assert row["Variance1"] == pytest.approx(np.var([2, 4, 5], ddof=1))


def test_ftest_output_has_stable_long_form_columns_and_var_order(capsys):
    source = """
    data d;
      input y x;
      datalines;
    10 1
    20 2
    30 3
    40 4
    ;
    run;
    proc ftest data=d out=results;
      var y x;
    run;
    """
    result = run_sas(source)
    out = result["results"]
    assert list(out["Variable"]) == ["y", "x"]
    assert list(out.columns) == [
        "Variable", "Test", "H0", "Alpha", "N", "NMissing", "N1", "N2",
        "Level1", "Level2", "Variance1", "Variance2", "VarianceRatio",
        "FValue", "DF1", "DF2", "PValue", "PValueUpper", "LowerCL", "UpperCL",
        "RejectH0",
    ]
    assert len(out) == 2
    assert out["PValue"].between(0, 1).all()


def test_ftest_explicit_alpha_h0_and_negative_constant_validation():
    source = _one_sample_source("1\n2\n3\n4", options="h0=2 alpha=.1")
    run_sas(source)

    with pytest.raises(CodegenError, match="H0"):
        generate(parse("proc ftest data=d h0=-2; var x; run;"))
    with pytest.raises(CodegenError, match="H0"):
        generate(parse("proc ftest data=d h0=0; var x; run;"))
    with pytest.raises(CodegenError, match="ALPHA"):
        generate(parse("proc ftest data=d alpha=0; var x; run;"))
    with pytest.raises(CodegenError, match="ALPHA"):
        generate(parse("proc ftest data=d alpha=1; var x; run;"))
    with pytest.raises(CodegenError, match="H0"):
        generate(parse("proc ftest data=d h0=target; var x; run;"))


def test_ftest_rejects_unsupported_statements_options_and_output_syntax():
    base = """
    data d;
      input x;
      datalines;
    1
    2
    3
    4
    ;
    run;
    """
    with pytest.raises(CodegenError, match="PAIRED"):
        generate(parse(base + "proc ftest data=d; var x; paired x*x; run;"))
    with pytest.raises(CodegenError, match="BY"):
        generate(parse(base + "proc ftest data=d; by x; var x; run;"))
    with pytest.raises(CodegenError, match="MODEL"):
        generate(parse(base + "proc ftest data=d; model y=x; var x; run;"))
    with pytest.raises(CodegenError, match="option"):
        generate(parse("proc ftest data=d bogus=1; var x; run;"))
    with pytest.raises(CodegenError, match="exactly one CLASS"):
        generate(parse(base + "proc ftest data=d; class x x; var x; run;"))
    with pytest.raises(CodegenError, match="OUTPUT"):
        generate(parse(base + "proc ftest data=d; var x; output out=r pvalue=x; run;"))
    with pytest.raises(CodegenError, match="UNSUPPORTED"):
        generate(parse(base + "proc ftest data=d; var x $; run;"))


def test_ftest_requires_var_and_rejects_duplicate_h0():
    with pytest.raises(CodegenError, match="VAR"):
        generate(parse("proc ftest data=d; run;"))
    with pytest.raises(ParseError, match="only once"):
        parse("proc ftest data=d h0=1 h0=2; var x; run;")


def test_ftest_full_compile_run_pipeline_with_macro_and_output(capsys):
    source = """
    %let null = 4;
    data measurements;
      input id value;
      datalines;
    1 1
    2 2
    3 .
    4 4
    5 5
    6 6
    7 7
    ;
    run;
    proc ftest data=measurements h0=&null alpha=.1;
      var value;
      output out=ftest_stats;
    run;
    """
    code = compile_source(source)
    assert "_r.proc_ftest_report" in code
    namespace: dict = {}
    exec(compile(code, "<pipeline>", "exec"), namespace)
    out = capsys.readouterr().out
    result = namespace["_DS"]["ftest_stats"]
    assert "The FTEST Procedure" in out
    assert "H0: Variance = 4.0000" in out
    assert len(result) == 1
    assert result.loc[0, "N"] == 6
    assert result.loc[0, "NMissing"] == 1
    assert result.loc[0, "H0"] == pytest.approx(4.0)
    assert result.loc[0, "Alpha"] == pytest.approx(0.1)

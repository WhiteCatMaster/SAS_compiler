"""Focused tests for the deliberately one-sample PROC NPVAR subset.

The implementation is intentionally smaller than a general nonparametric
procedure: it covers two-sided Wilcoxon signed-rank and sign tests, H0=, VAR,
and an optional result dataset.  Unsupported classification/paired/weight/
exact-test syntax is rejected during code generation.
"""
import numpy as np
import pytest
from scipy import stats as _stats

from sas_compiler import compile_source
from sas_compiler.codegen import CodegenError, generate
from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse


def run_sas(source: str) -> dict:
    """Compile and execute SAS source, returning the generated _DS mapping."""
    expanded = MacroProcessor().expand(source)
    prog = parse(expanded)
    code = generate(prog)
    namespace: dict = {}
    exec(compile(code, "<test_proc_npvar>", "exec"), namespace)
    return namespace["_DS"]


def _source(values: str = "1\n2\n3\n4\n5\n6") -> str:
    return f"""
    data one;
      input x;
      datalines;
    {values}
    ;
    run;
    """


# ---------------- normal one-sample paths ----------------
def test_npvar_wilcoxon_matches_scipy_and_h0(capsys):
    values = [1, 2, 3, 4, 5, 6]
    src = _source("1\n2\n3\n4\n5\n6") + """
    proc npvar data=one wilcoxon h0=2;
      var x;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out

    expected = _stats.wilcoxon(
        [v - 2 for v in values], alternative="two-sided", zero_method="wilcox"
    )
    expected_p = float(expected.pvalue)
    differences = np.array([v - 2 for v in values if v - 2 != 0])
    ranks = _stats.rankdata(np.abs(differences), method="average")
    expected_w_plus = float(ranks[differences > 0].sum())
    # W+ is printed explicitly, so this remains useful across SciPy releases
    # whose returned statistic convention differs.
    assert "The NPVAR Procedure" in out
    assert "H0: Median = 2.0" in out
    assert "Wilcoxon Signed-Rank Test" in out
    assert f"Positive-rank sum (W+) {expected_w_plus:.4f}" in out
    assert f"{expected_p:.4f}" in out
    assert "Sign Test" not in out


def test_npvar_sign_matches_exact_binomial_test(capsys):
    values = [1, 2, 3, 4, 8, 9]
    src = _source("1\n2\n3\n4\n8\n9") + """
    proc npvar data=one sign h0=3.5;
      var x;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out

    expected = _stats.binomtest(3, n=6, p=0.5, alternative="two-sided")
    assert "The NPVAR Procedure" in out
    assert "Sign Test" in out
    assert "Positive (S+)       3" in out
    assert "Negative (S-)       3" in out
    assert f"{expected.pvalue:.4f}" in out
    assert "Wilcoxon Signed-Rank Test" not in out


def test_npvar_default_h0_and_both_tests(capsys):
    src = _source() + """
    proc npvar data=one;
      var x;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "H0: Median = 0.0" in out
    assert "Wilcoxon Signed-Rank Test" in out
    assert "Sign Test" in out


def test_npvar_keeps_signs_aligned_with_input_order_for_signed_rank(capsys):
    values = [3, -1, 2, -2, 1]
    src = _source("3\n-1\n2\n-2\n1") + """
    proc npvar data=one wilcoxon;
      var x;
      output out=ordered;
    run;
    """
    ds = run_sas(src)
    out = capsys.readouterr().out
    differences = np.asarray(values, dtype=float)
    ranks = _stats.rankdata(np.abs(differences), method="average")
    expected_w_plus = float(ranks[differences > 0].sum())
    result = ds["ordered"]
    assert "The NPVAR Procedure" in out
    assert f"Positive-rank sum (W+) {expected_w_plus:.4f}" in out
    assert result.loc[0, "TPlus"] == pytest.approx(expected_w_plus)


def test_npvar_negative_h0_is_parsed_as_one_value(capsys):
    src = _source() + """
    proc npvar data=one sign h0=-2;
      var x;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "H0: Median = -2.0" in out
    # All six values are above -2, an intentionally simple exact sign case.
    assert "Positive (S+)       6" in out
    assert "Negative (S-)       0" in out


# ---------------- missing values, ordering, and output ----------------
def test_npvar_omits_missing_and_zero_differences_sas_style(capsys):
    # The missing x and the x=0 observation are both excluded from the
    # signed-rank sample; their presence must not change the p-value.
    src = """
    data one;
      input x;
      datalines;
    1
    .
    2
    0
    3
    4
    ;
    run;
    proc npvar data=one wilcoxon;
      var x;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    expected = _stats.wilcoxon([1, 2, 3, 4], alternative="two-sided")
    assert "N          5" in out
    assert "N Nonzero  4" in out
    assert "N Zero     1" in out
    assert "N Missing  1" in out
    assert f"{expected.pvalue:.4f}" in out


def test_npvar_var_and_result_row_order_is_declaration_order(capsys):
    src = """
    data one;
      input y x;
      datalines;
    10 1
    20 2
    30 3
    40 4
    ;
    run;
    proc npvar data=one wilcoxon;
      var y x;
      output out=npvar_results;
    run;
    """
    ds = run_sas(src)
    out = capsys.readouterr().out
    result = ds["npvar_results"]
    assert "The NPVAR Procedure" in out
    assert list(result["Variable"]) == ["y", "x"]
    assert list(result["Test"]) == ["Wilcoxon Signed-Rank", "Wilcoxon Signed-Rank"]
    assert list(result.columns) == [
        "Variable", "Test", "H0", "N", "NMissing", "NZero", "NNonzero",
        "Positive", "Negative", "Statistic", "TPlus", "TMinus", "PValue",
    ]


def test_npvar_where_filter_is_applied_before_analysis(capsys):
    src = """
    data one;
      input keep x;
      datalines;
    1 100
    0 1
    1 2
    0 3
    ;
    run;
    proc npvar data=one sign;
      where keep = 1;
      var x;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "N          2" in out
    assert "Positive (S+)       2" in out
    assert "Negative (S-)       0" in out


def test_npvar_uses_most_recent_data_when_data_option_is_omitted(capsys):
    src = _source("1\n2\n3") + """
    proc npvar sign;
      var x;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "The NPVAR Procedure" in out
    assert "N          3" in out


# ---------------- invalid input and unsupported syntax ----------------
def test_npvar_requires_var_statement():
    src = _source() + """
    proc npvar data=one sign;
    run;
    """
    with pytest.raises(CodegenError, match="VAR"):
        run_sas(src)


def test_npvar_rejects_class_statement_at_compile_time():
    src = _source() + """
    proc npvar data=one sign;
      class group;
      var x;
    run;
    """
    with pytest.raises(CodegenError, match="CLASS"):
        run_sas(src)


def test_npvar_rejects_unknown_option_instead_of_ignoring_it():
    src = _source() + """
    proc npvar data=one alpha=0.1 sign;
      var x;
    run;
    """
    with pytest.raises(CodegenError, match="ALPHA"):
        run_sas(src)


def test_npvar_rejects_output_statistic_selection():
    src = _source() + """
    proc npvar data=one sign;
      var x;
      output out=results wilcoxon=stat;
    run;
    """
    with pytest.raises(CodegenError, match="OUTPUT"):
        run_sas(src)


def test_npvar_rejects_non_numeric_h0():
    src = _source() + """
    proc npvar data=one sign h0=target;
      var x;
    run;
    """
    with pytest.raises(CodegenError, match="H0"):
        run_sas(src)


def test_npvar_all_missing_values_raise_clear_runtime_error():
    src = """
    data one;
      input x;
      datalines;
    .
    .
    ;
    run;
    proc npvar data=one sign;
      var x;
    run;
    """
    with pytest.raises(ValueError, match="no non-missing"):
        run_sas(src)


def test_npvar_character_values_raise_clear_runtime_error():
    src = """
    data one;
      input x $;
      datalines;
    alpha
    beta
    ;
    run;
    proc npvar data=one sign;
      var x;
    run;
    """
    with pytest.raises(ValueError, match="numeric"):
        run_sas(src)


# ---------------- full public compile/run pipeline ----------------
def test_npvar_full_compile_run_pipeline_with_output(capsys):
    source = """
    %let null = 0;
    data measurements;
      input id value;
      datalines;
    1 1
    2 2
    3 .
    4 4
    5 5
    6 6
    ;
    run;
    proc npvar data=measurements wilcoxon h0=&null out=npvar_stats;
      var value;
    run;
    """
    code = compile_source(source)
    assert "_r.proc_npvar_report" in code
    namespace: dict = {}
    exec(compile(code, "<pipeline>", "exec"), namespace)
    out = capsys.readouterr().out
    result = namespace["_DS"]["npvar_stats"]
    assert "The NPVAR Procedure" in out
    assert len(result) == 1
    assert result.loc[0, "N"] == 5
    assert result.loc[0, "NMissing"] == 1
    assert result.loc[0, "Test"] == "Wilcoxon Signed-Rank"

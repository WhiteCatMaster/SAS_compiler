import re

import numpy as np
import pytest
from scipy import stats as _stats

from sas_compiler import compile_source
from sas_compiler.codegen import CodegenError


def _data_step() -> str:
    return """
    data one;
      input g $;
      datalines;
    A
    A
    A
    A
    A
    A
    B
    B
    B
    C
    ;
    run;
    """


def _run(source: str):
    namespace: dict = {}
    exec(compile(compile_source(source), "<freq-testp>", "exec"), namespace)
    return namespace["_DS"]


def test_freq_testp_custom_proportions_invokes_chisq(capsys):
    source = _data_step() + """
    proc freq data=one;
      tables g / testp=(0.5, 0.3, 0.2);
    run;
    """
    _run(source)
    output = capsys.readouterr().out

    observed = np.array([6, 3, 1], dtype=float)
    expected = observed.sum() * np.array([0.5, 0.3, 0.2])
    chi2, p = _stats.chisquare(observed, f_exp=expected)

    assert "Chi-Square Goodness-of-Fit Test" in output
    assert f"{chi2:.4f}" in output
    assert f"{p:.4f}" in output
    assert "2" in output  # degrees of freedom are printed in the report.


def test_freq_testp_accepts_sum_within_documented_tolerance(capsys):
    source = _data_step() + """
    proc freq data=one;
      tables g / testp=(0.3333333332 0.3333333333 0.3333333333);
    run;
    """
    _run(source)
    output = capsys.readouterr().out
    assert "Chi-Square Goodness-of-Fit Test" in output
    assert "nan" not in output.lower()


def test_freq_testp_uses_sorted_display_levels(capsys):
    # The input/data-order levels are C, B, A, while the FREQ table's
    # deterministic internal order is A, B, C.  TESTP follows that output
    # order, not pandas' value-count order or the order of input rows.
    source = """
    data one;
      input g $;
      datalines;
    C
    C
    C
    B
    A
    A
    ;
    run;
    proc freq data=one;
      tables g / testp=(0.5 0.3 0.2);
    run;
    """
    _run(source)
    output = capsys.readouterr().out

    observed = np.array([2, 1, 3], dtype=float)  # A, B, C
    expected = observed.sum() * np.array([0.5, 0.3, 0.2])
    chi2, p = _stats.chisquare(observed, f_exp=expected)
    assert f"{chi2:.4f}" in output
    assert f"{p:.4f}" in output
    # The listing itself makes the sorted mapping visible.  Restrict the
    # search to the level rows because "Cumulative" appears in the header.
    level_rows = [line for line in output.splitlines()
                  if re.match(r"^[ABC]\s+", line)]
    assert [line.split()[0] for line in level_rows[:3]] == ["A", "B", "C"]


@pytest.mark.parametrize(
    ("option", "message"),
    [
        ("testp=()", "at least one"),
        ("testp=(0.2 nope)", "numeric"),
        ("testp=(0.2 0.7)", "sum to 1"),
        ("testp=(-0.1 1.1)", "nonnegative"),
        ("testp=(1e999 0)", "finite"),
        ("testp=(nan 1)", "finite"),
        ("testp=(0.2 0.8", "unterminated"),
        ("testp=(0.2,,0.8)", "malformed"),
        ("testp", "parenthesized"),
    ],
)
def test_freq_testp_malformed_lists_are_rejected(option, message):
    source = _data_step() + f"""
    proc freq data=one;
      tables g / {option};
    run;
    """
    with pytest.raises(CodegenError, match=re.compile(message, re.I)):
        compile_source(source)


def test_freq_testp_length_must_match_displayed_levels():
    source = _data_step() + """
    proc freq data=one;
      tables g / testp=(0.5 0.5);
    run;
    """
    with pytest.raises(ValueError, match=r"proportion.*level"):
        _run(source)


def test_freq_testp_rejects_two_way_tables():
    source = _data_step() + """
    proc freq data=one;
      tables g * g / testp=(0.5 0.5);
    run;
    """
    with pytest.raises(CodegenError, match=r"one-way.*two-way|two-way.*one-way"):
        compile_source(source)


def test_freq_testp_zero_proportion_is_not_nan(capsys):
    source = _data_step() + """
    proc freq data=one;
      tables g / testp=(0 0 1);
    run;
    """
    _run(source)
    output = capsys.readouterr().out
    assert "nan" not in output.lower()
    assert "inf" in output.lower()

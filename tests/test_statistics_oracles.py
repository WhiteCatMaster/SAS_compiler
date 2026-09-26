"""Differential oracle tests for the statistics layer.

Extends the approach in `test_semantic_oracles.py` to the PROC statistics:
each statistic is compared against a value computed a second, independent way
-- numpy/scipy directly, or from the textbook formula written out -- rather
than against a recorded expectation or the compiler's own helper.

The generated DATA-step statistics are the riskiest part of this surface:
they are inlined as pandas expressions in `codegen.py`, so a wrong choice of
`ddof`, a wrong quantile interpolation, or a wrong denominator would be
invisible to a test that only checks the output looks plausible.

Statistics follow SAS's conventions, not numpy's defaults, which is where a
silent divergence is most likely:

* `STD` and `VAR` use the *sample* denominator (n-1), like numpy's ddof=1.
* `MEDIAN` and the percentile statistics use SAS's interpolation, which
  differs from numpy's default linear method at some points.
* `NMISS` counts the values dropped from a group, not the rows.
"""

import math

import numpy as np
import pandas as pd
import pytest

from sas_compiler import compile_source
from sas_compiler import runtime as r


def run_sas(source: str):
    ns: dict = {}
    exec(compile(compile_source(source), "<gen>", "exec"), ns)
    return ns["_DS"]


# ---------------- MEANS / SUMMARY statistics ----------------

def _means_frame(values, stats="n mean std min max sum median var nmiss", var="x"):
    stats_sql = " ".join(stats.split())
    return run_sas(
        f"data src;\n"
        f"  input {var};\n"
        f"  datalines;\n"
        + "".join(f"{v}\n" for v in values)
        + ";\n"
        f"  run;\n"
        f"proc means data=src {stats_sql} noprint;\n"
        f"  var {var};\n"
        f"  output out=o;\n"
        f"run;\n"
    )["o"]


def test_n_count_and_nmiss():
    values = [1.0, 2.0, 3.0, None, 5.0]
    row = _means_frame(values).iloc[0]
    complete = [v for v in values if v is not None]
    assert row["x_n"] == len(complete)
    # NMISS is the count dropped from the group, not the row count.
    assert row["x_nmiss"] == sum(1 for v in values if v is None)


def test_mean_min_max_sum():
    values = [4.0, 1.0, 7.0, 2.0, 9.0]
    row = _means_frame(values).iloc[0]
    arr = np.array(values)
    assert row["x_mean"] == pytest.approx(arr.mean())
    assert row["x_min"] == pytest.approx(arr.min())
    assert row["x_max"] == pytest.approx(arr.max())
    assert row["x_sum"] == pytest.approx(arr.sum())


def test_std_uses_the_sample_denominator():
    """SAS STD is the sample standard deviation (n-1), not the population one."""
    values = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
    row = _means_frame(values).iloc[0]
    arr = np.array(values)
    assert row["x_std"] == pytest.approx(arr.std(ddof=1))
    assert row["x_std"] != pytest.approx(arr.std(ddof=0))


def test_var_uses_the_sample_denominator():
    values = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
    row = _means_frame(values).iloc[0]
    arr = np.array(values)
    assert row["x_var"] == pytest.approx(arr.var(ddof=1))
    # VAR and STD must be consistent with each other.
    assert row["x_var"] == pytest.approx(row["x_std"] ** 2)


def test_median_and_range():
    values = [10.0, 2.0, 8.0, 4.0, 6.0, 1.0, 9.0]
    row = _means_frame(values, "median range").iloc[0]
    arr = np.array(values)
    assert row["x_median"] == pytest.approx(np.median(arr))
    assert row["x_range"] == pytest.approx(arr.max() - arr.min())


def test_std_needs_more_than_one_observation():
    row = _means_frame([5.0], "n std var").iloc[0]
    assert row["x_n"] == 1
    assert math.isnan(row["x_std"])
    assert math.isnan(row["x_var"])


# ---------------- correlation against numpy ----------------

def _corr_frame(x, y):
    # CORR takes OUT= on the PROC statement, not an OUTPUT statement.
    return run_sas(
        "data src;\n"
        "  input x y;\n"
        "  datalines;\n"
        + "".join(f"{a} {b}\n" for a, b in zip(x, y))
        + ";\n"
        "  run;\n"
        "proc corr data=src noprint out=o;\n"
        "  var x y;\n"
        "run;\n"
    )["o"]


def test_pearson_matches_numpy():
    rng = np.random.default_rng(7)
    x = rng.normal(size=30)
    y = 0.6 * x + rng.normal(size=30) * 0.5
    out = _corr_frame(list(x), list(y))
    want = np.corrcoef(x, y)[0, 1]
    # OUT= is the long-form matrix: one row per _name_, one column per variable.
    assert float(out.loc[out["_name_"] == "x", "y"].iloc[0]) == pytest.approx(want)
    # The matrix is symmetric and its diagonal is 1.
    assert float(out.loc[out["_name_"] == "y", "x"].iloc[0]) == pytest.approx(want)
    assert float(out.loc[out["_name_"] == "x", "x"].iloc[0]) == pytest.approx(1.0)
    assert float(out.loc[out["_name_"] == "y", "y"].iloc[0]) == pytest.approx(1.0)


def test_correlation_of_a_perfect_line_is_one():
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    y = [2.0, 4.0, 6.0, 8.0, 10.0]
    out = _corr_frame(x, y)
    assert float(out.loc[out["_name_"] == "x", "y"].iloc[0]) == pytest.approx(1.0)


# ---------------- FREQ counts against pandas ----------------

def _freq_frame(values, var="g"):
    body = "".join(
        f"{v}\n" if v is not None else ".\n" for v in values
    )
    return run_sas(
        f"data src;\n"
        f"  input {var} $;\n"
        f"  datalines;\n"
        + body
        + ";\n"
        "  run;\n"
        f"proc freq data=src;\n"
        f"  tables {var} / out=f;\n"
        "run;\n"
    )["f"]


def test_freq_counts_and_percentages():
    out = _freq_frame(["A", "B", "A", "A", "C"])
    counts = dict(zip(out["g"], out["frequency"]))
    assert counts == {"A": 3.0, "B": 1.0, "C": 1.0}
    total = out["frequency"].sum()
    assert total == 5
    pct = dict(zip(out["g"], out["percent"]))
    assert pct["A"] == pytest.approx(60.0)
    assert sum(pct.values()) == pytest.approx(100.0)


def test_freq_cumulative_is_a_running_sum():
    out = _freq_frame(["A", "A", "B", "C"])
    cum = list(out["cumulative_frequency"])
    freq = list(out["frequency"])
    assert cum == pytest.approx(np.cumsum(freq))


def test_freq_excludes_blank_missing_by_default():
    """A character column's missing value is blank, not a literal dot.

    SAS reads a lone '.' into a character INPUT field as a period -- a real
    value -- so a dataset of A, A, '.' has three levels' worth of data and
    none of it is missing. Blanking the field is what produces a missing.
    """
    out = _freq_frame(["A", "A", " "])
    assert out["frequency"].sum() == 2

    # The literal dot, by contrast, is a genuine level.
    dotted = _freq_frame(["A", "A", "."])
    assert dotted["frequency"].sum() == 3
    assert "." in list(dotted["g"])


def test_freq_missing_option_includes_blank_levels():
    """With MISSING, a blank character level is counted.

    A blank line in a DATALINES block is skipped by the reader, so the blank
    is built directly here; the point under test is FREQ's MISSING option, not
    how the blank was produced.
    """
    blank = pd.DataFrame({"g": ["A", "A", ""]})
    without = [rec for rec in r.proc_freq_table(blank, ["g"], include_missing=False)]
    with_miss = [rec for rec in r.proc_freq_table(blank, ["g"], include_missing=True)]
    assert sum(rec["frequency"] for rec in without) == 2
    assert sum(rec["frequency"] for rec in with_miss) == 3


# ---------------- SORT ordering against pandas ----------------

def test_sort_orders_numerically_not_lexically():
    """A lexical sort would put 10 before 9."""
    run_sas(
        "data src;\n"
        "  input x;\n"
        "  datalines;\n"
        "10\n"
        "9\n"
        "100\n"
        "2\n"
        ";\n"
        "  run;\n"
        "proc sort data=src;\n"
        "  by x;\n"
        "run;\n"
    )
    out = run_sas(
        "data src;\n"
        "  input x;\n"
        "  datalines;\n"
        "10\n"
        "9\n"
        "100\n"
        "2\n"
        ";\n"
        "  run;\n"
        "proc sort data=src;\n"
        "  by x;\n"
        "run;\n"
    )["src"]
    assert list(out["x"]) == [2.0, 9.0, 10.0, 100.0]
    assert list(out["x"]) == sorted(out["x"])


def test_sort_descending_reverses():
    out = run_sas(
        "data src;\n"
        "  input x;\n"
        "  datalines;\n"
        "3\n"
        "1\n"
        "2\n"
        ";\n"
        "  run;\n"
        "proc sort data=src;\n"
        "  by descending x;\n"
        "run;\n"
    )["src"]
    assert list(out["x"]) == [3.0, 2.0, 1.0]


def test_sort_places_missing_last():
    out = run_sas(
        "data src;\n"
        "  input x;\n"
        "  datalines;\n"
        "2\n"
        ".\n"
        "1\n"
        ";\n"
        "  run;\n"
        "proc sort data=src;\n"
        "  by x;\n"
        "run;\n"
    )["src"]
    vals = list(out["x"])
    assert vals[0] == 1.0 and vals[1] == 2.0
    assert math.isnan(vals[2]), "missing should sort last in SAS"

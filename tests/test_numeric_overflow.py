"""Regression tests for numeric overflow and non-real results.

SAS numerics are 64-bit IEEE doubles with no complex type, so two things
must never appear in a numeric column:

* **A complex value.** Python's ``**`` returns complex for a negative base
  with a fractional exponent -- ``(-8) ** (1/3)`` is ``1+1.732j`` -- and that
  complex number was previously written straight into the dataset.
* **An infinity.** Python arithmetic overflows (``1e308 + 1e308``) where SAS
  yields missing, and no SAS numeric column can hold an infinity.

Overflow is cleaned at the dataset boundary in ``finalize_dataset`` rather
than in each arithmetic operator, so it also covers the ``+``/``-``/``*``
operators that codegen inlines as plain Python.
"""

import math

import numpy as np
import pandas as pd
import pytest

import sas_compiler.runtime as r

INF = float("inf")


# --- exponentiation never yields a complex number ---

def test_negative_base_fractional_exponent_is_missing():
    assert r.is_missing(r.spow(-8.0, 1.0 / 3.0))
    assert r.is_missing(r.spow(-1.0, 0.5))


def test_other_non_real_powers_are_missing():
    assert r.is_missing(r.spow(0.0, -1.0))  # 0 ** -1 is undefined
    assert r.is_missing(r.spow(1e300, 10.0))  # overflow


def test_spow_keeps_real_results():
    assert r.spow(2.0, 10.0) == 1024.0
    assert r.spow(2.0, 0.5) == pytest.approx(math.sqrt(2.0))
    assert r.is_missing(r.spow(float("nan"), 2.0))


# --- the dataset boundary converts infinities to missing ---

def test_finalize_dataset_cleans_numeric_infinities():
    df = r.finalize_dataset(
        [
            {"a": 1.0, "b": INF, "c": -INF},
            {"a": 2.0, "b": 3.0, "c": 4.0},
        ]
    )
    assert df["a"].tolist() == [1.0, 2.0]
    assert df["b"].isna().tolist() == [True, False]
    assert df["c"].isna().tolist() == [True, False]
    assert not np.isinf(df.to_numpy(dtype=float, na_value=np.nan)).any()


def test_finalize_dataset_leaves_character_columns_alone():
    df = r.finalize_dataset([{"s": "x", "n": 1.0}, {"s": "y", "n": 2.0}])
    assert df["s"].tolist() == ["x", "y"]


def test_finalize_dataset_keeps_booleans_out_of_the_numeric_sweep():
    # A bool column is not a SAS numeric and must not be swept.
    df = r.finalize_dataset([{"flag": True, "n": 1.0}])
    assert df["flag"].tolist() == [True]
    assert df["n"].tolist() == [1.0]


def test_sas_numeric_columns_detection():
    df = pd.DataFrame(
        {
            "num": [1.0, 2.0],
            "obj_num": pd.Series([1.0, 2.0], dtype=object),
            "char": ["a", "b"],
            "flag": [True, False],
        }
    )
    cols = set(r._sas_numeric_columns(df))
    assert "num" in cols
    assert "obj_num" in cols  # all-numeric object column
    assert "char" not in cols
    assert "flag" not in cols


# --- end to end through a DATA step ---

def _run(source: str) -> dict:
    from sas_compiler import compile_source

    ns: dict = {}
    exec(compile(compile_source(source), "<gen>", "exec"), ns)
    return ns["_DS"]


def test_data_step_arithmetic_overflow_is_missing():
    ds = _run(
        "data out;\n"
        "  a = 1e308 + 1e308;\n"
        "  b = 2 ** 1024;\n"
        "  c = (-8) ** (1/3);\n"
        "  d = 1.0 + 1.0;\n"
        "run;\n"
    )
    row = ds["out"].iloc[0]
    assert np.isnan(row["a"])
    assert np.isnan(row["b"])
    assert np.isnan(row["c"])
    assert row["d"] == 2.0


def test_datalines_value_too_large_reads_as_missing():
    """A constant larger than a double has no SAS representation."""
    ds = _run(
        "data src;\n"
        "  input x;\n"
        "  datalines;\n"
        "1e400\n"
        "2\n"
        ";\n"
        "run;\n"
    )
    col = ds["src"]["x"].tolist()
    assert np.isnan(col[0])
    assert col[1] == 2.0


def test_overflowed_row_is_excluded_rather_than_kept_as_infinity():
    """SAS treats overflow as missing, so the complete-case filter drops it."""
    ds = _run(
        "data src;\n"
        "  input x;\n"
        "  datalines;\n"
        "1\n"
        "2\n"
        ";\n"
        "run;\n"
        "data src2;\n"
        "  set src;\n"
        "  y = 1e308 * 10;\n"
        "run;\n"
    )
    assert ds["src2"]["y"].isna().all()

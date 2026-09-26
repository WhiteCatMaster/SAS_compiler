"""Differential oracle tests for shared runtime semantics.

These do not check the compiler against a recorded expectation. Each case
computes the answer a second, independent way -- with plain Python or a
hand-written SAS rule -- and compares it to what the runtime returns. That
catches a helper being wrong *and* self-consistent, which a test written
against the helper's own output cannot.

The comparison operators, the BY-group flags, and the interval functions are
where that distinction has actually mattered: each had a bug that a test
asserting the buggy value would have happily locked in.
"""

import math
from datetime import date, timedelta

import pandas as pd
import pytest

import sas_compiler.runtime as r

NAN = float("nan")


# ---------------- character comparison vs. the SAS blank-pad rule ----------------

STRING_VALUES = ["", "a", "A ", "ab", "ab ", "abc", "a b", " b", "b", "A"]


def sas_str_cmp(a: str, b: str):
    """SAS character comparison, written directly from the rule.

    Both operands are blank-padded to a common width, then compared. Missing
    is not involved for character values here.
    """
    width = max(len(a), len(b))
    x, y = a.ljust(width), b.ljust(width)
    return (x > y) - (x < y)


@pytest.mark.parametrize("a", STRING_VALUES)
@pytest.mark.parametrize("b", STRING_VALUES)
def test_string_comparisons_match_blank_pad_rule(a, b):
    want = sas_str_cmp(a, b)
    assert int(r._cmp(a, b)) == want
    assert r.eq(a, b) == (want == 0)
    assert r.ne(a, b) == (want != 0)
    assert r.lt(a, b) == (want < 0)
    assert r.gt(a, b) == (want > 0)
    assert r.le(a, b) == (want <= 0)
    assert r.ge(a, b) == (want >= 0)


def test_equality_is_transitive_over_padding():
    """Padding must make == an equivalence on trailing blanks."""
    for a in STRING_VALUES:
        for b in STRING_VALUES:
            if r.eq(a, b) != r.eq(a.rstrip(), b.rstrip()):
                pytest.fail(f"eq({a!r},{b!r}) disagrees with trailing-blank rule")


# ---------------- missing ordering vs. an explicit rank ----------------

def test_missing_sorts_below_every_number():
    for n in (-1e18, -1.0, -0.5, 0.0, 0.5, 1.0, 1e18):
        assert r.lt(NAN, n), f"missing should sort below {n}"
        assert not r.gt(NAN, n)
        assert not r.ge(NAN, n)


def test_missing_equals_missing():
    assert r.eq(NAN, NAN)
    assert not r.ne(NAN, NAN)
    assert not r.lt(NAN, NAN)
    assert r.le(NAN, NAN)
    assert r.ge(NAN, NAN)


# ---------------- BY first./last. vs. a direct scan ----------------

def _expected_first_last(rows, by_vars):
    """first/last computed by scanning neighbours, independently."""
    out = []
    for i, row in enumerate(rows):
        key = tuple(row[v] for v in by_vars)
        prev = tuple(rows[i - 1][v] for v in by_vars) if i > 0 else None
        nxt = tuple(rows[i + 1][v] for v in by_vars) if i + 1 < len(rows) else None
        flags = {}
        for j, v in enumerate(by_vars):
            def changed(a, b):
                if a is None or b is None:
                    return True
                return any(a[k] != b[k] for k in range(j + 1))
            flags[v] = (changed(prev, key), changed(key, nxt))
        out.append(flags)
    return out


@pytest.mark.parametrize(
    "rows,by",
    [
        ([{"g": "X"}, {"g": "X"}, {"g": "Y"}], ["g"]),
        ([{"g": "A"}, {"g": "B"}, {"g": "C"}], ["g"]),
        ([{"a": 1, "b": 1}, {"a": 1, "b": 1}, {"a": 1, "b": 2}], ["a", "b"]),
        ([{"a": 1, "b": 2}, {"a": 2, "b": 1}, {"a": 2, "b": 2}], ["a", "b"]),
        ([{"g": "Z"}], ["g"]),
    ],
)
def test_concat_by_flags_match_direct_scan(rows, by):
    df = pd.DataFrame(rows)
    got = [f for _, f in r.iter_concat_by([df], by)]
    assert got == _expected_first_last(rows, by)


# ---------------- date intervals vs. a day-by-day scan ----------------

def _date(y, m, d) -> float:
    return float((date(y, m, d) - date(1960, 1, 1)).days)


def test_intck_day_matches_plain_day_difference():
    a, b = _date(2010, 3, 1), _date(2010, 6, 15)
    assert r.intck("day", a, b) == (b - a)


def test_intck_week_equals_count_of_sundays_in_range():
    """Cross-check the closed form by counting Sundays directly."""
    start, end = _date(2010, 1, 1), _date(2010, 4, 20)
    sundays = 0
    d = date(2010, 1, 1)
    stop = date(2010, 4, 20)
    while d <= stop:
        if d.isoweekday() % 7 == 0 and d > date(2010, 1, 1):
            sundays += 1
        d += timedelta(days=1)
    assert r.intck("week", start, end) == sundays


def test_intnx_day_matches_timedelta():
    d = _date(2011, 7, 4)
    for n in (1, 5, 37, -3):
        want = float((date(1960, 1, 1) + timedelta(days=int(d) + n) - date(1960, 1, 1)).days)
        assert r.intnx("day", d, n) == want


def test_intnx_month_preserves_day_of_month():
    for y, m, dd in [(2010, 1, 15), (2010, 5, 28), (2012, 2, 29), (2010, 11, 30)]:
        base = _date(y, m, dd)
        got = date(1960, 1, 1) + timedelta(days=int(r.intnx("month", base, 1)))
        want_day = dd
        # A day that does not exist in the target month clamps to its last day.
        nxt_month = (m % 12) + 1
        nxt_year = y + (1 if m == 12 else 0)
        while True:
            try:
                date(nxt_year, nxt_month, want_day)
                break
            except ValueError:
                want_day -= 1
        assert got == date(nxt_year, nxt_month, want_day), (y, m, dd)


def test_intck_agrees_with_intnx_by_construction():
    """INTCK must equal the count of INTNX steps that land at or before end."""
    for a, b in [
        (date(2010, 1, 15), date(2010, 3, 20)),
        (date(2012, 1, 31), date(2012, 2, 29)),
        (date(2010, 2, 15), date(2010, 8, 1)),
        (date(2009, 11, 1), date(2011, 3, 3)),
    ]:
        for unit in ("month", "qtr", "semiyear", "year"):
            sa = float((a - date(1960, 1, 1)).days)
            sb = float((b - date(1960, 1, 1)).days)
            count = 0
            for n in range(1, 400):
                step = date(1960, 1, 1) + timedelta(days=int(r.intnx(unit, sa, n)))
                if step <= b:
                    count = n
                else:
                    break
            assert r.intck(unit, sa, sb) == count, (unit, a, b)


# ---------------- macro %SYSFUNC mirrors the runtime ----------------

@pytest.mark.parametrize(
    "unit,start,n",
    [
        ("day", date(2010, 1, 15), 30),
        ("week", date(2010, 1, 1), 2),
        ("month", date(2010, 2, 15), 3),
        ("qtr", date(2010, 2, 15), 1),
        ("semiyear", date(2010, 5, 15), 1),
        ("year", date(2010, 3, 15), 2),
    ],
)
def test_macro_intnx_agrees_with_runtime(unit, start, n):
    from sas_compiler.macro import MacroProcessor

    sa = float((start - date(1960, 1, 1)).days)
    got = int(MacroProcessor().expand("%%sysfunc(intnx(%s,%d,%d))" % (unit, sa, n)).strip())
    assert got == r.intnx(unit, sa, n)


# ---------------- character functions vs. their stated contract ----------------

def test_missing_argument_yields_blank_not_dot():
    """A missing is the absence of a value, so it is blank to a character
    function -- even though the formatting path renders it as '.'."""
    for fn, args in [
        ("upcase", (NAN,)), ("lowcase", (NAN,)), ("trim", (NAN,)),
        ("strip", (NAN,)), ("left", (NAN,)), ("compress", (NAN,)),
        ("compbl", (NAN,)), ("reverse_", (NAN,)), ("substr", (NAN, 1, 3)),
        ("scan", (NAN, 1)),
    ]:
        got = getattr(r, fn)(*args)
        assert got == "", f"{fn} gave {got!r}, expected blank"
        assert "." not in got
    # The searching functions return a numeric position, so "blank" means 0.
    assert r.index_(NAN, "a") == 0
    assert r.find_(NAN, "a") == 0.0
    assert r.findc(NAN, "a") == 0
    assert r.findw(NAN, "a") == 0.0


def test_length_of_missing_is_one():
    """A numeric missing renders as '.', so it is a non-blank one-character
    value under LENGTH, LENGTHN, and LENGTHC alike."""
    assert r.length(NAN) == 1
    assert r.lengthn(NAN) == 1
    assert r.lengthc(NAN) == 1


def test_cat_ignores_missing_operands():
    assert r.cat(NAN, "a") == "a"
    assert r.cat("a", NAN, "b") == "ab"
    assert r.cats(NAN, "a") == "a"


def test_tranwrd_with_missing_target_is_identity():
    assert r.tranwrd("hello", NAN, "x") == "hello"
    assert r.tranwrd(NAN, "a", "b") == ""


# ---------------- functions whose rule is easy to get wrong ----------------

def test_length_excludes_trailing_blanks():
    """LENGTH ignores trailing blanks; LENGTHC is the variant that counts them.

    LENGTH reports a blank value as 1 and LENGTHN as 0 ("LENGTH returns a value
    of 1 for blank character strings, whereas LENGTHN returns a value of 0"),
    so the three functions have to be checked separately on a blank.
    """
    for s, want, want_n, want_c in [
        ("abc  ", 3, 3, 5), ("  abc  ", 5, 5, 7), ("abc", 3, 3, 3),
        ("", 1, 0, 0), ("   ", 1, 0, 3), ("  ", 1, 0, 2), ("a b ", 3, 3, 4),
    ]:
        assert r.length(s) == want, s
        assert r.lengthn(s) == want_n, s
        assert r.lengthc(s) == want_c, s


def test_substr_requires_a_one_based_start():
    """A start below 1 returns blank rather than clamping to position 1."""
    for start in (0, -1, -5):
        assert r.substr("abc", start, 2) == ""
        assert r.substr("abc", start) == ""
    assert r.substr("abc", 1, 2) == "ab"
    assert r.substr("abc", 2) == "bc"
    assert r.substr("abc", 4, 2) == ""
    assert r.substr("abc", 0, 0) == ""


def test_compbl_keeps_a_real_blank_value():
    """A blank string is a value, not an absence, so COMPBL returns a blank."""
    assert r.compbl(" ") == " "
    assert r.compbl("  ") == " "
    assert r.compbl("   ") == " "
    assert r.compbl("a  b") == "a b"
    assert r.compbl("") == ""
    assert r.compbl(NAN) == ""


# ---------------- numeric results are real and finite ----------------

def test_no_numeric_result_is_complex():
    for base, exp in [(-8.0, 1 / 3), (-1.0, 0.5), (-27.0, 1 / 3)]:
        v = r.spow(base, exp)
        assert not isinstance(v, complex)
        assert r.is_missing(v), f"({base})**({exp}) should be missing, got {v!r}"


def test_arithmetic_overflow_lands_as_missing_in_a_dataset():
    # Plain Python raises OverflowError for 2.0 ** 1024; the compiler's spow
    # catches that, and plain + overflows to inf. Both must end up missing.
    rows = [{"v": 1e308 + 1e308}, {"v": r.spow(2.0, 1024.0)}, {"v": 1.0 + 1.0}]
    df = r.finalize_dataset(rows)
    vals = df["v"].to_numpy(dtype="float64", na_value=float("nan"))
    assert math.isnan(vals[0]) and math.isnan(vals[1])
    assert vals[2] == 2.0
    assert not any(math.isinf(v) for v in vals)


def test_boolean_columns_survive_the_overflow_sweep():
    df = r.finalize_dataset([{"ok": True, "n": 1.0}, {"ok": False, "n": 2.0}])
    assert df["ok"].tolist() == [True, False]

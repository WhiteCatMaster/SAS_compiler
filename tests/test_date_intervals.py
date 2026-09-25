"""Regression tests for SAS date-interval functions (INTCK / INTNX).

SAS has two easily-confused behaviours here:

* ``INTNX`` with the default alignment keeps the **day-of-month**, so
  INTNX('month', 15JAN2020, 1) is 15FEB2020 and not 01FEB2020, clamping to
  the last valid day when the day does not exist in the target month.
  ``WEEK`` is the exception: its boundaries are Sundays.
* ``INTCK`` counts the interval boundaries inside ``(start, end]`` -- not
  whole days divided by the interval length.  A week boundary is a Sunday, so
  '01JAN2010'd (a Friday) to '10JAN2010'd crosses two of them.

These are pinned here directly against the runtime, against the macro
``%SYSFUNC`` path (which keeps a mirrored standalone copy), and end to end.
"""

from datetime import date, timedelta

import sas_compiler.runtime as r
from sas_compiler.macro import MacroProcessor


def D(y: int, m: int, d: int) -> float:
    """SAS date literal as a day count from 1960-01-01."""
    return float((date(y, m, d) - date(1960, 1, 1)).days)


def as_date(sasnum: float) -> date:
    return date(1960, 1, 1) + timedelta(days=int(sasnum))


# --- INTNX keeps the day-of-month ---

def test_intnx_day_and_week():
    assert as_date(r.intnx("day", D(2010, 1, 15), 30)) == date(2010, 2, 14)
    assert as_date(r.intnx("day", D(2010, 1, 15), -15)) == date(2009, 12, 31)
    # 01JAN2010 is a Friday; one week later lands on the next Sunday, 03JAN.
    assert as_date(r.intnx("week", D(2010, 1, 1), 1)) == date(2010, 1, 3)
    assert as_date(r.intnx("week", D(2010, 1, 15), 2)) == date(2010, 1, 24)


def test_intnx_month_and_year_keep_day_of_month():
    assert as_date(r.intnx("month", D(2010, 1, 15), 1)) == date(2010, 2, 15)
    assert as_date(r.intnx("month", D(2010, 1, 15), 12)) == date(2011, 1, 15)
    # A year keeps both month and day.
    assert as_date(r.intnx("year", D(2010, 3, 15), 1)) == date(2011, 3, 15)
    assert as_date(r.intnx("year", D(2010, 3, 15), -1)) == date(2009, 3, 15)


def test_intnx_clamps_to_last_valid_day():
    # 31JAN has no counterpart in February, so SAS lands on the last day.
    assert as_date(r.intnx("month", D(2010, 1, 31), 1)) == date(2010, 2, 28)
    # 2012 *is* a leap year, so February 29 is reachable.
    assert as_date(r.intnx("month", D(2012, 1, 31), 1)) == date(2012, 2, 29)
    # 29FEB advancing a year clamps back to 28FEB.
    assert as_date(r.intnx("year", D(2012, 2, 29), 1)) == date(2013, 2, 28)
    # A 31st-of-the-month start clamps inside the quarter target too.
    assert as_date(r.intnx("qtr", D(2010, 11, 30), 1)) == date(2011, 1, 30)


def test_intnx_quarter_and_semiyear_land_on_period_start():
    # The canonical SAS example: 15FEB + 1 quarter is 15APR, not 15MAY.
    assert as_date(r.intnx("qtr", D(2010, 2, 15), 1)) == date(2010, 4, 15)
    assert as_date(r.intnx("qtr", D(2010, 1, 15), 1)) == date(2010, 4, 15)
    assert as_date(r.intnx("qtr", D(2010, 1, 1), -1)) == date(2009, 10, 1)
    # H1 runs Jan-Jun, so 15FEB + 1 semiyear is 15JUL.
    assert as_date(r.intnx("semiyear", D(2010, 2, 15), 1)) == date(2010, 7, 15)


def test_intnx_rejects_unknown_interval():
    assert r.is_missing(r.intnx("fortnight", D(2010, 1, 1), 1))
    assert r.is_missing(r.intck("fortnight", D(2010, 1, 1), D(2010, 2, 1)))


# --- INTCK counts boundaries, not elapsed/interval ---

def test_intck_day_counts_whole_days():
    assert r.intck("day", D(2010, 1, 1), D(2010, 1, 10)) == 9
    assert r.intck("day", D(2010, 1, 1), D(2010, 1, 1)) == 0
    # Unlike the coarser intervals, DAY is signed when end precedes start.
    assert r.intck("day", D(2010, 1, 10), D(2010, 1, 1)) == -9


def test_intck_week_counts_sundays_crossed():
    # 01JAN2010 is a Friday, so 09JAN crosses one Sunday (03JAN) and
    # 10JAN crosses two (03JAN and 10JAN).  Elapsed-days//7 would say 1 for
    # both, which is the bug this pins.
    assert r.intck("week", D(2010, 1, 1), D(2010, 1, 9)) == 1
    assert r.intck("week", D(2010, 1, 1), D(2010, 1, 10)) == 2
    assert r.intck("week", D(2010, 1, 1), D(2010, 1, 1)) == 0
    assert r.intck("week", D(2010, 1, 1), D(2010, 1, 16)) == 2


def test_intck_month_and_coarser():
    assert r.intck("month", D(2010, 1, 15), D(2010, 2, 14)) == 0
    assert r.intck("month", D(2010, 1, 15), D(2010, 2, 15)) == 1
    assert r.intck("qtr", D(2010, 1, 1), D(2010, 4, 1)) == 1
    assert r.intck("year", D(2010, 1, 1), D(2010, 12, 31)) == 0
    assert r.intck("year", D(2010, 1, 1), D(2011, 1, 1)) == 1


def test_intck_is_consistent_with_intnx():
    """intck(unit, a, b) must equal the number of n>0 with intnx(a,n) <= b."""
    pairs = [
        ("month", date(2010, 1, 31), date(2010, 2, 28)),
        ("month", date(2012, 1, 31), date(2012, 2, 29)),
        ("qtr", date(2010, 2, 15), date(2010, 4, 15)),
        ("week", date(2010, 1, 1), date(2010, 3, 1)),
        ("year", date(2010, 1, 1), date(2014, 1, 1)),
    ]
    for unit, a, b in pairs:
        got = r.intck(unit, float((a - date(1960, 1, 1)).days), float((b - date(1960, 1, 1)).days))
        expected = 0
        for n in range(1, 400):
            if as_date(r.intnx(unit, float((a - date(1960, 1, 1)).days), n)) <= b:
                expected = n
            else:
                break
        assert got == expected, (unit, a, b, got, expected)


def test_intck_clamps_to_zero_for_reversed_span():
    # Coarser intervals count boundaries, so a reversed span is 0, not negative.
    assert r.intck("week", D(2010, 1, 10), D(2010, 1, 1)) == 0
    assert r.intck("month", D(2010, 2, 15), D(2010, 1, 15)) == 0
    assert r.intck("year", D(2011, 1, 1), D(2010, 1, 1)) == 0


# --- the macro %SYSFUNC path mirrors the runtime ---

def test_macro_sysfunc_intnx_matches_runtime():
    mp = MacroProcessor()
    for unit, y, m, d, n in [
        ("day", 2010, 1, 15, 30),
        ("week", 2010, 1, 1, 1),
        ("month", 2010, 2, 15, 1),
        ("month", 2010, 1, 31, 1),
        ("qtr", 2010, 2, 15, 1),
        ("semiyear", 2010, 2, 15, 1),
        ("year", 2010, 3, 15, 1),
    ]:
        start = D(y, m, d)
        got = int(mp.expand("%%sysfunc(intnx(%s,%d,%d))" % (unit, start, n)).strip())
        assert got == r.intnx(unit, start, n), (unit, y, m, d, n)


def test_macro_sysfunc_intck_matches_runtime():
    mp = MacroProcessor()
    for unit, a, b in [
        ("day", date(2010, 1, 1), date(2010, 1, 10)),
        ("week", date(2010, 1, 1), date(2010, 1, 10)),
        ("month", date(2010, 1, 15), date(2010, 2, 15)),
        ("qtr", date(2010, 1, 1), date(2010, 4, 1)),
    ]:
        sa = float((a - date(1960, 1, 1)).days)
        sb = float((b - date(1960, 1, 1)).days)
        got = float(mp.expand("%%sysfunc(intck(%s,%d,%d))" % (unit, sa, sb)).strip())
        assert got == r.intck(unit, sa, sb), (unit, a, b)


# --- end to end ---

def test_e2e_date_intervals_in_data_step():
    from sas_compiler import compile_source

    prog = compile_source(
        "data out;\n"
        "  a = intnx('month', '15JAN2010'd, 1);\n"
        "  b = intck('week', '01JAN2010'd, '10JAN2010'd);\n"
        "  c = intnx('qtr', '15FEB2010'd, 1);\n"
        "  d = intnx('month', '31JAN2010'd, 1);\n"
        "run;\n"
    )
    ns: dict = {}
    exec(compile(prog, "<gen>", "exec"), ns)
    row = ns["_DS"]["out"].iloc[0]
    assert as_date(row["a"]) == date(2010, 2, 15)
    assert row["b"] == 2
    assert as_date(row["c"]) == date(2010, 4, 15)
    assert as_date(row["d"]) == date(2010, 2, 28)

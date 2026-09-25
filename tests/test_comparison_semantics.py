"""Regression tests for SAS character/numeric comparison semantics.

SAS compares character values as if both operands were blank-padded to the
length of the longer one, so ``'A' = 'A '`` is true and ``'A' < 'A '`` is
false.  Numeric missing values sort *lowest*, so a missing compares less than
every number but equals another missing.  These rules underpin ``=``/``<``/
``>``, ``BETWEEN``, and the ``IN`` operator, so they are pinned here directly
against the runtime helpers and once end to end through generated code.
"""

import math

import sas_compiler.runtime as r
from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse
from sas_compiler.codegen import generate

NAN = float("nan")


def run_sas(source: str) -> dict:
    expanded = MacroProcessor().expand(source)
    prog = parse(expanded)
    code = generate(prog)
    ns: dict = {}
    exec(compile(code, "<test>", "exec"), ns)
    return ns["_DS"]


# --- character comparison: trailing blanks are insignificant ---

def test_trailing_blanks_are_ignored_for_equality():
    assert r.eq("A", "A ") is True
    assert r.eq("A ", "A") is True
    assert r.eq("A", "A  ") is True
    assert r.eq("A B", "A B ") is True
    # An all-blank value equals an empty string once padded.
    assert r.eq("", "  ") is True
    # Differing characters are still unequal.
    assert r.eq("AB", "A") is False
    assert r.eq("abc", "abd") is False


def test_trailing_blanks_do_not_affect_ordering():
    # 'A ' padded to 'A  ' equals 'A', so 'A' is not strictly less than it.
    assert r.lt("A", "A ") is False
    assert r.gt("A", "A ") is False
    assert r.le("A", "A ") is True
    assert r.ge("A", "A ") is True
    # A longer value with a real character still sorts after the shorter one,
    # because the short value is padded with blanks (which sort first).
    assert r.lt("A", "AB") is True
    assert r.lt("AB", "A") is False
    assert r.gt("ab", "abc") is False


def test_leading_and_embedded_blanks_stay_significant():
    # Only *trailing* blanks are insignificant in SAS.
    assert r.eq("A", " A") is False
    assert r.eq("A B", "AB") is False
    # A blank sorts *before* any letter, so the leading-blank value is lower.
    assert r.lt(" A", "A") is True
    assert r.lt("A", " A") is False


def test_character_comparison_is_case_sensitive():
    assert r.eq("abc", "ABC") is False
    assert r.lt("ABC", "abc") is True  # 'A' (65) < 'a' (97)


# --- numeric missing values sort lowest ---

def test_missing_sorts_lowest_against_numbers():
    assert r.lt(NAN, 1) is True
    assert r.lt(NAN, -5) is True
    assert r.gt(NAN, 1) is False
    assert r.eq(NAN, 0) is False
    assert r.ge(NAN, 0) is False


def test_missing_equals_missing():
    assert r.eq(NAN, NAN) is True
    assert r.ne(NAN, NAN) is False
    assert r.lt(NAN, NAN) is False
    assert r.le(NAN, NAN) is True


def test_numeric_comparison_unaffected_by_padding():
    assert r.eq(1, 1.0) is True
    assert r.lt(1, 2) is True
    assert r.gt(2, 1) is True


# --- IN must agree with the ordinary comparison operators ---

def test_in_agrees_with_equality_including_padding():
    for a, b in [("ABC", "ABC "), ("A B", "A B"), ("A", "A  "), ("AB", "A ")]:
        assert r.sas_in(a, (b,)) is r.eq(a, b), (a, b)


def test_in_ignores_trailing_blanks_only():
    # 'ABC' padded against 'A  ' is not equal, so this is false.
    assert r.sas_in("ABC", ("A ", "B")) is False
    # Embedded and leading blanks remain significant.
    assert r.sas_in("A B", ("A", "B")) is False
    assert r.sas_in("ABC", ("ABC ",)) is True


def test_in_coerces_numeric_to_character_text():
    # sas_text renders 1.0 as '1', so a numeric value matches '1' but not '01'.
    assert r.sas_in(1.0, ("1", "2")) is True
    assert r.sas_in(1.0, ("01",)) is False


# --- BETWEEN inherits the same comparison semantics ---

def test_between_uses_padded_comparison():
    # 'A' is between 'A ' and 'B' because 'A ' pads to 'A  '.
    assert r.sas_between("A", "A ", "B") is True
    # 'AB' sorts after 'A  ' and before 'B  ', so it is also in range.
    assert r.sas_between("AB", "A ", "B") is True
    # 'B ' pads to 'B  ', which is the upper bound itself.
    assert r.sas_between("B ", "A ", "B") is True
    assert r.sas_between("C", "A ", "B") is False


# --- end to end through generated code ---

def test_e2e_padded_character_comparison_in_data_step():
    ds = run_sas(
        """
        data out;
          a = 'A' = 'A ';
          b = 'A' < 'A ';
          c = 'A' < 'AB';
          d = 'A' = ' A';
          e = 'A' eq: 'A';
          f = 'AB' between 'A ' and 'B';
          g = 'ABC' in ('A ', 'B');
          h = 'C' between 'A ' and 'B';
        run;
        """
    )
    row = ds["out"].iloc[0]
    assert bool(row["a"]) is True
    assert bool(row["b"]) is False
    assert bool(row["c"]) is True
    assert bool(row["d"]) is False
    assert bool(row["e"]) is True
    assert bool(row["f"]) is True
    assert bool(row["g"]) is False
    assert bool(row["h"]) is False


def test_e2e_character_column_with_trailing_blanks_matches_literal():
    """A blank-padded column value must match an unpadded literal."""
    ds = run_sas(
        """
        data out;
          input name $5.;
          datalines;
        ABC
        AB
        ;
        run;
        data out2;
          set out;
          hit = name = 'ABC';
        run;
        """
    )
    assert list(ds["out2"]["hit"]) == [True, False]

"""Regression tests for character functions given a missing argument.

In SAS a numeric missing is the *absence* of a value, not a one-character
dot. A character function receiving one therefore sees a blank:

    upcase(missing)   ->  blank
    substr(missing)   ->  blank
    cat('v=', miss)   ->  'v='
    length(missing)   ->  1   (the missing renders as '.', so LENGTH is 1)

The distinction matters because ``sas_text`` deliberately renders a numeric
missing as ``'.'`` for *formatting* paths such as ``PUT``. Reusing that helper
inside character functions leaked a literal dot into results, so a
``upcase`` of a missing value produced ``'.'`` instead of blank.

Also covered: LENGTHN, the CAT family, QUOTE/DEQUOTE, TRANWRD, REVERSE,
COMPBL, INDEX, SCAN, and that a genuine empty string or a real number is not
mistaken for a missing value.
"""

import sas_compiler.runtime as r

NAN = float("nan")


def _f(name):
    return getattr(r, name)


# --- single-value character functions return blank ---

def test_case_and_trim_functions_return_blank_for_missing():
    assert _f("upcase")(NAN) == ""
    assert _f("lowcase")(NAN) == ""
    assert _f("propcase")(NAN) == ""
    assert _f("trim")(NAN) == ""
    assert _f("strip")(NAN) == ""
    assert _f("left")(NAN) == ""
    assert _f("compress")(NAN) == ""
    assert _f("compbl")(NAN) == ""
    assert _f("reverse_")(NAN) == ""


def test_substr_and_scan_return_blank_for_missing():
    assert _f("substr")(NAN, 1, 3) == ""
    assert _f("scan")(NAN, 1) == ""
    assert _f("index_")(NAN, "a") == 0
    assert _f("dequote")(NAN) == ""


def test_search_functions_treat_missing_as_blank():
    # A blank source contains nothing, so all of these are 0.
    assert _f("find_")(NAN, "a") == 0.0
    assert _f("findc")(NAN, "a") == 0
    assert _f("findw")(NAN, "a") == 0.0
    assert _f("count_")(NAN, "a") == 0.0
    assert _f("countc")(NAN, "a") == 0.0
    assert _f("countw")(NAN) == 0.0


def test_length_of_missing_is_one():
    """The missing renders as a single '.', so LENGTH/LENGTHN are 1."""
    assert _f("length")(NAN) == 1
    assert _f("lengthn")(NAN) == 1


# --- concatenation family ---

def test_cat_ignores_missing_arguments():
    assert _f("cat")(NAN, "a") == "a"
    assert _f("cat")("a", NAN, "b") == "ab"
    assert _f("cats")(NAN, "a") == "a"
    assert _f("catx")("|", NAN, "a") == "a"


def test_tranwrd_on_missing_is_blank():
    assert _f("tranwrd")(NAN, "a", "b") == ""
    # An empty needle would otherwise splice the replacement between every
    # character; the source comes back unchanged instead.
    assert _f("tranwrd")("hello", NAN, "b") == "hello"


def test_quote_of_missing_is_empty_quotes():
    assert _f("quote_")(NAN) == '""'


# --- non-missing values must be unaffected ---

def test_real_values_are_unchanged():
    assert _f("upcase")("abc") == "ABC"
    assert _f("lowcase")("ABC") == "abc"
    assert _f("trim")("  a  ") == "  a"
    assert _f("strip")("  a  ") == "a"
    assert _f("compress")("a-b-c", "-") == "abc"
    assert _f("compbl")("a    b") == "a b"
    assert _f("reverse_")("abc") == "cba"
    assert _f("index_")("abc", "b") == 2
    assert _f("scan")("a b c", 2) == "b"
    assert _f("substr")("hello", 2, 3) == "ell"
    assert _f("length")("abc") == 3
    assert _f("cat")("a", "b") == "ab"
    assert _f("tranwrd")("hello", "el", "X") == "hXlo"
    assert _f("quote_")('a"b') == '"a""b"'
    assert _f("dequote")('"abc"') == "abc"


def test_empty_string_and_zero_are_not_treated_alike():
    """A blank string counts as missing here, but a real 0 does not.

    This runtime represents a blank character value as missing, which is a
    documented simplification (SAS distinguishes the two). What must not
    happen is a real numeric 0 being swept up with them.
    """
    assert r.is_missing("")  # documented simplification
    assert not r.is_missing(0.0)
    assert not r.is_missing(0)
    assert _f("upcase")("") == ""
    assert _f("length")("") == 1  # blank renders as '.', so length is 1
    assert _f("upcase")(0.0) == "0"
    assert _f("cat")(0.0, "x") == "0x"


def test_sas_text_still_renders_dot_for_formatting():
    """The formatting path must keep its '.' -- only functions changed."""
    assert r.sas_text(NAN) == "."


def test_missing_string_also_blank():
    assert _f("upcase")("") == ""
    assert _f("length")("") == 1

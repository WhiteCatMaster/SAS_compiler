"""Differential oracle tests for the DATA-step function library.

The two previous oracle suites recomputed *semantics* (comparison, BY flags,
date intervals) and *statistics* a second, independent way. This one does the
same for the built-in functions themselves, which is the layer where a helper
is most likely to be wrong *and* self-consistent: a test that asserts
``scan(s, 2) == scan(s, 2)`` proves nothing, and a test written from the
compiler's own output would happily lock in whatever the implementation did.

Three kinds of check appear here.

* **A second derivation.** ROUND is reimplemented from the documented rule
  using :mod:`decimal`; the word split behind SCAN/COUNTW is rebuilt with a
  hand-written scanner instead of the regex the runtime uses; CATX is rebuilt
  by accumulating into a list. The two answers are computed by different code,
  so agreeing on a generated input space is real evidence.
* **A documented example.** Several functions carry a worked example in the
  SAS Language Reference whose printed output is a table of exact values. Those
  tables are transcribed here verbatim, so the check is against SAS itself
  rather than against this compiler's reading of SAS.
* **The two implementations agreeing.** Every one of these functions exists
  twice: once in ``sas_compiler/runtime.py`` for the DATA step and once in
  ``sas_compiler/macro.py`` for ``%SYSFUNC``. They are written separately on
  purpose (the macro pass does not import the runtime), which means they can
  drift apart silently -- and did: ``%SYSFUNC(ROUND(2.5))`` answered 2 while
  the DATA step did too, ``%SYSFUNC(LENGTH('abc  '))`` counted trailing
  blanks, and ``%SYSFUNC(REPEAT('x',2))`` repeated twice instead of three
  times. A cross-check table catches the next one.

The last section is a fail-closed sweep: every supported function is called
with 0 to 5 arguments, and the compiler must either accept the call or reject
it while generating code. A ``TypeError`` escaping into a running program --
which is what an unchecked argument count used to produce -- is a bug even
when the user made a mistake, because it arrives once per row instead of at
compile time with the offending expression in the message.
"""

import math
from decimal import ROUND_FLOOR, ROUND_HALF_UP, Decimal

import pytest

import sas_compiler.runtime as r
from sas_compiler import compile_source
from sas_compiler.codegen import _DIRECT_FUNCS, _FUNC_ARITY, _FUNC_MAP, CodegenError
from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import ParseError

NAN = float("nan")

# The functions the compiler maps onto a runtime helper, by SAS name.
SURFACE = sorted(set(_FUNC_MAP) | set(_DIRECT_FUNCS))

# TRANSLATE's two-argument form is this project's documented extension (look
# the table name up in the PROC TRANTAB registry), so a call that is legal by
# arity can still be refused for its *value*. Those are the only functions
# where a two-argument call may fail at run time.
VALUE_ERRORS_OK = {"translate", "translate_table", "tran_table"}


def run_sas(source: str):
    """Compile and execute a program, returning the dataset dictionary."""
    ns: dict = {}
    exec(compile(compile_source(source), "<gen>", "exec"), ns)
    return ns["_DS"]


def expr_value(expression: str):
    """The value of a single DATA-step expression, through the whole pipeline."""
    return run_sas(f"data out;\n  v = {expression};\nrun;\n")["out"].iloc[0]["v"]


def macro_value(source: str) -> str:
    return MacroProcessor().expand(source).strip()


# ================= second derivations of the documented rules =================

def round_ref(value, unit=1.0):
    """ROUND re-derived by quantizing on the unit's own decimal scale.

    A deliberately different route to the same answer: when the unit is a power
    of ten the value is quantized straight onto that step, rather than
    dividing by the unit and scaling the quotient back.  Any other unit
    (0.25, 3, 0.1111, 1/7) falls back to comparing the two neighbouring
    multiples directly, which applies the tie rule without a quotient at all.
    """
    d = Decimal(repr(float(value)))
    u = Decimal(repr(float(unit)))
    power_of_ten = Decimal(1).scaleb(u.adjusted())
    if u == power_of_ten:
        return float(d.quantize(power_of_ten, rounding=ROUND_HALF_UP))
    floor_multiple = int((d / u).to_integral_value(rounding=ROUND_FLOOR))
    low = floor_multiple * u
    high = low + u
    if d - low < high - d:
        return float(low)
    if high - d < d - low:
        return float(high)
    # A tie goes to the multiple with the larger absolute value.
    return float(low if abs(low) >= abs(high) else high)


def words_ref(text: str, delimiters: str) -> list:
    """Split ``text`` into words the way SAS defines one, without a regex.

    A word holds no delimiter and is non-empty; leading, trailing, and
    repeated delimiters only separate words, they are not words themselves.
    """
    words, current = [], []
    for char in text:
        if char in delimiters:
            if current:
                words.append("".join(current))
                current = []
        else:
            current.append(char)
    if current:
        words.append("".join(current))
    return words


def catx_ref(separator: str, *items) -> str:
    """CATX rebuilt by accumulating, following the documented item rule.

    "if item-i contains at least one non-blank character, CATX appends
    delimiter and item-i to the result, omitting leading and trailing blanks
    from item-i" -- so a blank item appends nothing at all, not even a
    delimiter.
    """
    out = []
    for item in items:
        trimmed = item.strip()
        if trimmed:
            if out:
                out.append(separator)
            out.append(trimmed)
    return "".join(out)


# ---------------- ROUND ----------------

def test_round_breaks_a_tie_away_from_zero():
    """ROUND returns "the multiple with the larger absolute value" on a tie.

    Python's round() is the tie-to-even rule, so it is wrong in both directions
    here: ROUND(2.5) is 3, not 2, and ROUND(-0.5) is -1, not 0.
    """
    for value, want in [
        (0.5, 1.0), (1.5, 2.0), (2.5, 3.0), (3.5, 4.0), (4.5, 5.0),
        (-0.5, -1.0), (-1.5, -2.0), (-2.5, -3.0), (-3.5, -4.0),
    ]:
        assert r.round_(value) == want, value

    # A tie is the only place the two rules differ, so a value that is not
    # halfway must be unaffected.
    assert r.round_(2.4) == 2.0
    assert r.round_(2.6) == 3.0
    assert r.round_(-2.4) == -2.0
    assert r.round_(-2.6) == -3.0


def test_round_rounds_on_the_decimal_value():
    """SAS "returns the value that is based on decimal arithmetic"."""
    # 3*0.1 is 0.30000000000000004 in binary; ROUND(0.33, 0.1) is 0.3.
    assert r.round_(0.33, 0.1) == 0.3
    assert 3 * 0.1 != 0.3
    assert r.round_(2.675, 0.01) == 2.68
    assert r.round_(1.005, 0.01) == 1.01


@pytest.mark.parametrize(
    "value,unit",
    [
        (1234.56789, 100), (1234.56789, 10), (1234.56789, 1), (1234.56789, 0.1),
        (1234.56789, 0.01), (1234.56789, 0.001), (1234.56789, 0.0001),
        (1234.56789, 0.00001), (0.44, 0.01), (-1234.56789, 10), (2.5, 0.5),
        (7, 1), (-7, 1), (123.456, 0.1), (0, 0.5), (99.4, 1), (0.05, 0.01),
        (0.125, 0.25), (-0.125, 0.25), (7.3, 0.25), (1234.56789, 0.1111),
        (0.44, 0.25), (1.0, 3.0), (-1.0, 3.0),
    ],
)
def test_round_matches_the_decimal_rederivation(value, unit):
    assert r.round_(value, unit) == round_ref(value, unit)


def test_round_without_a_unit_is_the_same_function():
    for value in (2.5, -2.5, 1234.56789, 0.5, 7.0, -0.25):
        assert r.round_(value, 1) == r.round_(value)


def test_round_worked_example_from_the_language_reference():
    """The ROUND entry's own example table, transcribed.

    The entry subtracts the decimal-arithmetic answer from each rounded value
    and prints the difference; every documented difference is 0.  The 0.1111
    and 0.11111 units are the "special case" ones -- neither a power of ten nor
    the reciprocal of an integer -- where SAS multiplies an integer by the unit
    instead of dividing.
    """
    value = 1234.56789
    for unit, want in [
        (100, 1200), (10, 1230), (1, 1235), (0.1, 1234.6), (0.01, 1234.57),
        (0.001, 1234.568), (0.0001, 1234.5679), (0.1111, 1234.5432),
    ]:
        got = r.round_(value, unit)
        assert got == want, (unit, got, want)
    assert r.round_(value, 0.11111) == pytest.approx(1234.54321, abs=1e-9)


def test_round_of_a_reciprocal_unit_divides_rather_than_multiplies():
    """ROUND(pi, 1/7) is 22/7, so it can be compared with the ratio itself.

    The ROUND entry notes that when the unit is the reciprocal of an integer
    the result is computed by dividing, which is why ``round(pi, 1/7) - 22/7``
    is exactly 0 in its example while ``round(pi, 1/7) - 22*unit`` is not.
    """
    pi = math.acos(-1.0)
    assert r.round_(pi, 1 / 7) == 22 / 7


def test_round_of_a_missing_value_is_missing_and_does_not_raise():
    assert math.isnan(r.round_(NAN))
    # A missing *unit* used to reach round(nan), which raises ValueError.
    assert math.isnan(r.round_(1.0, NAN))
    # A zero or negative unit is not a legal rounding unit.
    assert math.isnan(r.round_(1.4, 0))
    assert math.isnan(r.round_(1.4, -10))


def test_exp_overflow_is_missing_not_a_crash():
    """SAS has no infinity, so a value too large for a double is missing."""
    assert math.isnan(r.exp_(1000.0))
    assert math.isnan(r.exp_(1e5))
    assert r.exp_(0) == 1.0
    assert r.exp_(1) == pytest.approx(math.e)


# ---------------- word delimiters: SCAN, COUNTW, FINDW ----------------

def test_default_delimiters_are_the_documented_ascii_set():
    """SCAN and COUNTW document one fixed default set for an ASCII machine.

    "If your computer uses ASCII characters, then the default delimiters are as
    follows: blank ! $ % & ( ) * + , - . / ; < ^ |".  The compiler previously
    used a narrower guess (blank, comma, semicolon, period, hyphen, slash),
    which merged words SAS splits and split words SAS keeps together.
    """
    assert r.DEFAULT_DELIMITERS == " !$%&()*+,-./;<^|"
    for delimiter in r.DEFAULT_DELIMITERS:
        if delimiter == " ":
            continue
        assert r.scan(f"a{delimiter}b", 2) == "b", delimiter
        assert r.countw(f"a{delimiter}b") == 2.0, delimiter
        assert r.findw(f"a{delimiter}b", "b") == 3.0, delimiter
    # Characters outside the set are ordinary word characters.
    for kept in ("_", "\\", "@", "#", "a", "0x"):
        assert r.scan(f"x{kept}", 1) == f"x{kept}", kept
        assert r.countw(f"x{kept}") == 1.0, kept


def test_countw_worked_example_from_the_language_reference():
    """The COUNTW entry's printed output, transcribed.

    Two of these rows are only right with the full delimiter set: '+' must be a
    delimiter for "2+2=4" to be two words, and a backslash must not be one.
    """
    for text, want_default, want_blank in [
        ("The quick brown fox jumps over the lazy dog.", 9.0, 9.0),
        ("  Leading blanks", 2.0, 2.0),
        ("2+2=4", 2.0, 1.0),
        ("/unix/path/names/use/slashes", 5.0, 1.0),
        ("\\Windows\\Path\\Names\\Use\\Backslashes", 1.0, 1.0),
    ]:
        assert r.countw(text) == want_default, text
        assert r.countw(text, " ") == want_blank, text


WORD_SOURCES = [
    "The quick brown fox jumps over the lazy dog.",
    "  leading and trailing blanks  ",
    "2+2=4",
    "/unix/path/names/use/slashes",
    "\\Windows\\Path\\Names\\Use\\Backslashes",
    "a,b;c.d",
    "one",
    "",
    "   ",
    "a!$%&()*+,;<^|b",
    "  a  b  c  ",
    "no-delimiters-at-all",
]


@pytest.mark.parametrize("text", WORD_SOURCES)
def test_scan_agrees_with_the_hand_written_word_split(text):
    """SCAN's words, counted and addressed, must be one consistent list."""
    words = words_ref(text, r.DEFAULT_DELIMITERS)
    assert r.countw(text) == float(len(words)), text
    for position in range(1, len(words) + 3):
        want = words[position - 1] if position <= len(words) else ""
        assert r.scan(text, position) == want, (text, position)
    for position, want in zip(range(1, len(words) + 1), words):
        # A negative count selects the same word from the other end.
        assert r.scan(text, position - len(words) - 1) == want, (text, position)


@pytest.mark.parametrize("text", WORD_SOURCES)
def test_scan_answers_exactly_as_many_words_as_countw_counts(text):
    """A word is never empty, so SCAN's last answer marks COUNTW's total."""
    total = int(r.countw(text))
    for n in range(1, total + 4):
        assert (r.scan(text, n) != "") == (n <= total), (text, n)


def test_explicit_delimiters_replace_the_defaults():
    assert r.scan("a.b.c", 2, ".") == "b"
    assert r.scan("a b", 2, ".") == ""  # a blank is no longer a delimiter
    assert r.countw("a b", ".") == 1.0
    assert r.countw("a.b", "") == 1.0
    assert r.countw("", ",") == 0.0
    assert r.countw("a,b,,c", ",") == 3.0
    assert r.countw("  a b  c  ", " ", "t") == 3.0


def test_findw_uses_the_same_default_delimiters_as_countw():
    """FINDW shares SCAN's word definition, so its default chars agree."""
    for text in WORD_SOURCES:
        for word in words_ref(text, r.DEFAULT_DELIMITERS):
            assert r.findw(text, word) == text.find(word) + 1.0, (text, word)
            assert r.findw(text, word.upper(), None, "i") == text.lower().find(word.lower()) + 1.0


# ---------------- CATX / CATS / CAT ----------------

CATX_SOURCES = [
    ("a", "b"),
    ("  a  ", "  b  "),
    ("  a  ", "", "  b  "),
    ("", "a", ""),
    ("   ", "a", "   "),
    ("a", "", "b"),
    (" a ", " b ", " c "),
]


@pytest.mark.parametrize("items", CATX_SOURCES)
def test_catx_matches_the_accumulating_rederivation(items):
    assert r.catx("-", *items) == catx_ref("-", *items)


def test_catx_items_are_trimmed_and_blank_items_add_nothing():
    """A blank item produces no delimiter, not an empty one between two."""
    assert r.catx("-", "  a  ", "  b  ") == "a-b"
    assert r.catx("-", "a", "  ", "b") == "a-b"
    assert r.catx("-", "  ", "a") == "a"
    assert r.catx("-", "a", "  ") == "a"
    assert r.catx("-", "a", "", "b") == "a-b"
    assert r.catx("-", NAN, "a") == "a"
    assert r.catx("-") == ""


def test_cats_strips_each_item_but_cat_keeps_them():
    assert r.cats("  a  ", "  b  ") == "ab"
    assert r.cat("  a  ", "  b  ") == "  a    b  "
    assert r.cats(NAN, "a") == "a"
    assert r.cat("a", NAN, "b") == "ab"


# ---------------- the LENGTH family ----------------

def test_length_lengthn_and_lengthc_differ_where_the_reference_says_they_do():
    """"LENGTH returns a value of 1 for blank character strings, whereas LENGTHN
    returns a value of 0" -- so the three are not interchangeable."""
    for text, want, want_n, want_c in [
        ("abc", 3, 3, 3),
        ("abc  ", 3, 3, 5),
        ("  abc  ", 5, 5, 7),
        ("a b ", 3, 3, 4),
        (" ", 1, 0, 1),
        ("    ", 1, 0, 4),
    ]:
        assert r.length(text) == want, text
        assert r.lengthn(text) == want_n, text
        assert r.lengthc(text) == want_c, text


def test_length_matches_a_straight_rstrip():
    # The blank and empty values are left out: this runtime treats a blank
    # string as a missing value that renders as '.', so LENGTH is 1 for a blank
    # (test_char_missing.py pins that convention down).
    for text in [t for t in WORD_SOURCES if t.strip()] + ["x", "x ", "  x"]:
        assert r.length(text) == len(text.rstrip(" ")), text


# ---------------- INDEX / INDEXC / VERIFY take a list of excerpts ----------------

def test_indexc_worked_example_from_the_language_reference():
    """INDEXC(a, '0123', ';()=.') is 4 -- the excerpts are a list.

    Reading the second excerpt as a modifier argument, or searching only the
    first, answers 11 (the '2' of 'X2') instead of the documented 4 (the '.').
    """
    a = "ABC.DEP (X2=Y1)"
    assert r.indexc(a, "0123", ";()=.") == 4
    assert r.indexc(a, "0123") == 11
    assert r.indexc("have a good day", "pleasant", "very") == 2
    assert r.indexc("abc", "z") == 0


def test_verify_collects_every_excerpt():
    """VERIFY returns the first position of a character in no excerpt at all."""
    assert r.verify("ABC", "A", "B") == 3
    assert r.verify("ABC", "A", "B", "C") == 0
    assert r.verify("ABC", "AB") == 3
    assert r.verify("", "A") == 0
    # The entry's own example flags the one grade outside 'abcdf'.
    assert r.verify("q", "abcdf") == 1
    assert r.verify("a", "abcdf") == 0
    assert r.verify("d", "abcdf") == 0


def test_index_concatenates_its_excerpts():
    assert r.index_("abcdef", "abc") == 1
    assert r.index_("abcdef", "a", "bc") == 1
    assert r.index_("abc", "z") == 0
    # The documented INDEX/INDEXW/TRIM example is about a fixed-length variable
    # carrying trailing blanks, which is what makes the untrimmed search miss.
    assert r.index_("ABC.DEF (X=Y)", "X=Y           ") == 0
    assert r.index_("ABC.DEF (X=Y)", "X=Y") == 10


# ---------------- COUNTC ----------------

def test_countc_counts_characters_in_a_list():
    """The COUNTC entry's own example string.

    'Baboons Eat Bananas ' is 20 characters holding 5 'a', 1 'b' and 2 'B', so
    8 of them are in the list 'abc' ignoring case and 12 are not.  (The
    printed table's V column reads 16, which only adds up for a 24-character
    value; 12 is what the 20-character literal gives, and the I V T column of
    the same table -- 11 -- is only consistent with 12 once the trailing blank
    is trimmed, so the T modifier is the part that is checked here.)
    """
    s = "Baboons Eat Bananas "
    assert len(s) == 20
    assert r.countc(s, "a") == 5.0
    assert r.countc(s, "b") == 1.0
    assert r.countc(s, "b", "i") == 3.0
    assert r.countc(s, "abc", "i") == 8.0
    # The V modifier counts the complement, blanks included.
    assert r.countc(s, "abc", "iv") == 12.0
    # 't' trims trailing blanks first, so the trailing blank leaves the count.
    assert r.countc(s, "abc", "ivt") == 11.0
    assert r.countc("aaa", "a") == 3.0
    assert r.countc("abc", "ab") == 2.0
    assert r.countc("abc", "z") == 0.0
    # 't' removes *trailing* blanks only, so an interior run still counts.
    assert r.countc("a  b", " ") == 2.0
    assert r.countc("a  b", " ", "t") == 2.0
    assert r.countc("a b  ", " ") == 3.0
    assert r.countc("a b  ", " ", "t") == 1.0


def test_count_is_not_countc():
    """COUNT counts substrings; COUNTC counts characters of a list."""
    assert r.count_("abc", "abc") == 1.0
    assert r.count_("aaaa", "aa") == 2.0  # non-overlapping
    assert r.count_("abc", "b") == 1.0
    assert r.count_("abc", "") == 0.0
    assert r.count_("abc", "z") == 0.0


# ---------------- MOD keeps the sign of the dividend ----------------

def test_mod_follows_the_dividend_sign_not_the_divisor():
    """MOD is the one "obvious bug" that is not one.

    The Language Reference: "the MOD function returns the remainder from the
    division of argument-1 by argument-2. When the result is non-zero, the
    result has the same sign as the first argument. The sign of the second
    argument is ignored."  That is the C ``fmod`` convention, not Python's
    ``%`` operator, so a "fix" that switched to ``%`` would break it.
    """
    for a, b, want in [
        (10, 3, 1.0), (-10, 3, -1.0), (10, -3, 1.0), (-10, -3, -1.0),
        (-3, 2, -1.0), (3, -2, 1.0), (-3.5, 2, -1.5), (7.0, 7.0, 0.0),
    ]:
        assert r.mod_(a, b) == want, (a, b)
    # The two conventions disagree exactly where a negative dividend meets a
    # positive divisor, which is the case the project's own test pinned.
    assert -10 % 3 != r.mod_(-10, 3)
    assert math.isnan(r.mod_(1.0, 0.0))
    assert macro_value("%sysfunc(mod(-10,3))") == "-1"


# ================= the two implementations must agree =================
#
# (SAS function name, the runtime helper's answer, %SYSFUNC source). Character
# results are compared as text and numeric ones as numbers, so the two
# implementations are free to pick int or float.
#
# Two cases are deliberately left out.  The empty string, because this runtime
# treats a blank string as a missing value (which renders as '.', so LENGTH is
# 1) while the macro processor has no missing value and reports a zero-length
# value as 0.  And arguments with leading or trailing blanks, because a macro
# value has no trailing blanks to begin with: %SYSFUNC(UPCASE('a  ')) cannot
# even express the input that the DATA step would be handed.  Both differences
# are properties of the macro language, not of either implementation.

def same_result(text: str, value) -> bool:
    if isinstance(value, str):
        return text == value
    return float(text) == float(value)


CROSS_PATH_CHARACTER = [
    ("upcase", r.upcase("aBc"), "%sysfunc(upcase('aBc'))"),
    ("lowcase", r.lowcase("AbC"), "%sysfunc(lowcase('AbC'))"),
    ("strip", r.strip("  a  b  "), "%sysfunc(strip('  a  b  '))"),
    ("trim", r.trim("a  b"), "%sysfunc(trim('a  b'))"),
    ("left", r.left("  a  b"), "%sysfunc(left('  a  b'))"),
    ("propcase", r.propcase("hello there"), "%sysfunc(propcase('hello there'))"),
    ("reverse", r.reverse_("abc"), "%sysfunc(reverse('abc'))"),
    ("compress", r.compress("a b  c", "b"), "%sysfunc(compress('a b  c','b'))"),
    ("compbl", r.compbl("a    b"), "%sysfunc(compbl('a    b'))"),
    ("countw", r.countw("a b  c"), "%sysfunc(countw('a b  c'))"),
    ("countw-delims", r.countw("a,b,,c", ","), "%sysfunc(countw('a,b,,c',','))"),
    ("length", r.length("abc"), "%sysfunc(length('abc'))"),
    ("length-blank", r.length("   "), "%sysfunc(length('   '))"),
    ("lengthn", r.lengthn("abc"), "%sysfunc(lengthn('abc'))"),
    ("lengthn-blank", r.lengthn("   "), "%sysfunc(lengthn('   '))"),
    ("lengthc", r.lengthc("abc"), "%sysfunc(lengthc('abc'))"),
    ("scan", r.scan("a b c", 2), "%sysfunc(scan('a b c',2))"),
    ("scan-neg", r.scan("a b c", -1), "%sysfunc(scan('a b c',-1))"),
    ("scan-default-delims", r.scan("a!b", 2), "%sysfunc(scan('a!b',2))"),
    ("scan-explicit-delims", r.scan("a.b.c", 2, "."), "%sysfunc(scan('a.b.c',2,'.'))"),
    ("substr", r.substr("abcdef", 2, 3), "%sysfunc(substr('abcdef',2,3))"),
    ("substr-start", r.substr("abc", 0, 2), "%sysfunc(substr('abc',0,2))"),
    ("substr-open", r.substr("abc", 2), "%sysfunc(substr('abc',2))"),
    ("cat", r.cat("a", "b"), "%sysfunc(cat('a','b'))"),
    ("cats", r.cats(" a ", " b "), "%sysfunc(cats(' a ',' b '))"),
    ("catx", r.catx("-", " a ", " b "), "%sysfunc(catx('-',' a ',' b '))"),
    ("catx-blank", r.catx("-", "a", "  ", "b"), "%sysfunc(catx('-','a','  ','b'))"),
    ("tranwrd", r.tranwrd("hello", "l", "L"), "%sysfunc(tranwrd('hello','l','L'))"),
    ("quote", r.quote_('a"b'), "%sysfunc(quote('a\"b'))"),
    ("dequote", r.dequote('"abc"'), "%sysfunc(dequote('\"abc\"'))"),
    ("dequote-plain", r.dequote("abc"), "%sysfunc(dequote('abc'))"),
    ("repeat", r.repeat("ab", 2), "%sysfunc(repeat('ab',2))"),
    ("repeat-zero", r.repeat("ab", 0), "%sysfunc(repeat('ab',0))"),
    ("compbl", r.compbl("a    b"), "%sysfunc(compbl('a    b'))"),
]

CROSS_PATH_NUMERIC = [
    ("round-tie", r.round_(2.5), "%sysfunc(round(2.5))"),
    ("round-neg-tie", r.round_(-0.5), "%sysfunc(round(-0.5))"),
    ("round-unit", r.round_(1234.56789, 0.1), "%sysfunc(round(1234.56789,0.1))"),
    ("round-decimal", r.round_(2.675, 0.01), "%sysfunc(round(2.675,0.01))"),
    ("int", r.int_(-2.9), "%sysfunc(int(-2.9))"),
    ("ceil", r.ceil_(-2.1), "%sysfunc(ceil(-2.1))"),
    ("floor", r.floor_(-2.1), "%sysfunc(floor(-2.1))"),
    ("abs", r.abs_(-3.5), "%sysfunc(abs(-3.5))"),
    ("sign", r.sign_(-5.0), "%sysfunc(sign(-5))"),
    ("sqrt", r.sqrt_(9.0), "%sysfunc(sqrt(9))"),
    ("mod", r.mod_(-10.0, 3.0), "%sysfunc(mod(-10,3))"),
    ("index", r.index_("abcabc", "bc"), "%sysfunc(index('abcabc','bc'))"),
    ("verify", r.verify("abc", "ab"), "%sysfunc(verify('abc','ab'))"),
    ("countc", r.countc("abc", "abc"), "%sysfunc(countc('abc','abc'))"),
    ("count", r.count_("abcabc", "abc"), "%sysfunc(count('abcabc','abc'))"),
    ("min", r.min_(3.0, 1.0, 4.0), "%sysfunc(min(3,1,4))"),
    ("max", r.max_(3.0, 1.0, 4.0), "%sysfunc(max(3,1,4))"),
    ("sum", r.sum_(1.0, 2.0, 3.0), "%sysfunc(sum(1,2,3))"),
    ("mean", r.mean_(2.0, 4.0), "%sysfunc(mean(2,4))"),
]


@pytest.mark.parametrize(
    "name,expected,source", CROSS_PATH_CHARACTER, ids=[c[0] for c in CROSS_PATH_CHARACTER]
)
def test_macro_sysfunc_character_matches_the_runtime(name, expected, source):
    got = macro_value(source)
    assert same_result(got, expected), f"%SYSFUNC gave {got!r}, runtime {expected!r}"


@pytest.mark.parametrize(
    "name,expected,source", CROSS_PATH_NUMERIC, ids=[c[0] for c in CROSS_PATH_NUMERIC]
)
def test_macro_sysfunc_numeric_matches_the_runtime(name, expected, source):
    got = macro_value(source)
    assert same_result(got, expected), f"%SYSFUNC gave {got!r}, runtime {expected!r}"


# ================= fail closed on the argument count =================

def call_arguments(name: str, nargs: int) -> str:
    """Argument list for the sweep below.

    PUT and INPUT are special: their second argument is a format, so a bare
    number there is a syntax error rather than a value to check.
    """
    if name in ("put", "input") and nargs >= 2:
        return ", ".join(["1", "'best.'"] + ["1"] * (nargs - 2))
    return ", ".join(["1"] * nargs)


@pytest.mark.parametrize("name", SURFACE)
@pytest.mark.parametrize("nargs", range(0, 6))
def test_argument_count_is_reported_at_compile_time(name, nargs):
    """No supported call may reach the runtime with the wrong number of args."""
    source = f"data out;\n  v = {name}({call_arguments(name, nargs)});\nrun;\n"
    lo, hi = _FUNC_ARITY[name]
    too_few = nargs < lo
    too_many = hi is not None and nargs > hi
    if too_few or too_many:
        with pytest.raises(CodegenError) as excinfo:
            compile_source(source)
        message = str(excinfo.value)
        assert name.upper() in message
        assert "line 2" in message
        return
    # Inside the supported range the call must simply work.  TRANSLATE's
    # two-argument form is a table lookup, so a number there is a value error
    # rather than an arity one.
    try:
        run_sas(source)
    except (ValueError, TypeError) as exc:  # pragma: no cover - see above
        assert name in VALUE_ERRORS_OK, f"{name}() failed at run time: {exc}"


@pytest.mark.parametrize(
    "call,fragment",
    [
        ("compress('a1b2','12','k')", "COMPRESS"),
        ("scan('a b',1,' ','t')", "SCAN"),
        ("indexw('a b','b',' ','i')", "INDEXW"),
        ("propcase('a b','-')", "PROPCASE"),
        ("substr('abc',1,2,3)", "SUBSTR"),
        ("intck('day',1,2,'same')", "INTCK"),
        ("translate('abc','x','y','z')", "TRANSLATE"),
        ("upcase('a','b')", "UPCASE"),
        ("today(1)", "TODAY"),
        ("put(1,1,1)", "PUT"),
    ],
)
def test_undocumented_argument_forms_are_compile_errors(call, fragment):
    """The wider SAS signature is refused, not silently mis-called.

    Each of these is legal SAS but outside what this compiler implements, so
    the answer has to be an error naming the function -- not a TypeError from
    the runtime, and not a wrong answer.  A form whose leftover text is not even
    a comma (``put(1,1,1)``, where the second argument is not a format) is
    caught by the parser instead, which is the earlier and better place for it.
    """
    with pytest.raises((CodegenError, ParseError)) as excinfo:
        compile_source(f"data out;\n  v = {call};\nrun;\n")
    message = str(excinfo.value)
    assert fragment in message
    assert "line 2" in message


def test_a_working_call_is_not_mistaken_for_an_arity_error():
    """The bounds are the SAS ones, so every documented form still compiles."""
    for call, want in [
        ("compress('a1b2','12')", "ab"),
        ("scan('a b',1,' ')", "a"),
        ("indexw('a b','b',' ')", 3.0),
        ("propcase('a b')", "A B"),
        ("substr('abcdef',2,3)", "bcd"),
        ("intck('day',0,10)", 10.0),
        ("upcase('a')", "A"),
        ("put(1,'comma5.')", "1"),
        # A width-only format written without quotes, as in PUT(x, 8.1).
        ("put(1234.5, 8.1)", "1234.5"),
        ("input('42', 8.)", 42.0),
        ("length('ab')", 2.0),
        ("translate('abc','x','a')", "xbc"),
    ]:
        assert expr_value(call) == want, call

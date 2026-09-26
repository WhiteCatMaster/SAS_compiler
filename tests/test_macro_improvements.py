"""Tests for the extended macro language improvements.

Covers:
- new macro functions %VERIFY, %TRANWRD, %REPEAT, %LEFT/%QLEFT, %RIGHT/%QRIGHT, %TRIM/%QTRIM,
  %SYMEXIST/%SYMGLOBL/%SYMLOCAL/%SYMDEL/%SYMGET
- expanded %SYSFUNC coverage (ABS, CEIL, FLOOR, ROUND, MOD, INT, SQRT, LOG, SIGN, MIN/MAX/SUM/MEAN,
  VERIFY, SYMGET/SYMEXIST, REPEAT, etc.)
- %EVAL / %SYSEVALF IN predicate and MOD operator
- %INCLUDE robustness (macro-var path, SOURCE2 option, circular detection, depth guard,
  missing file error with line/col, doubled-quote path handling)
"""
import os
import tempfile

import pytest

from sas_compiler.macro import MacroProcessor, MacroError


# ---------------- macro text functions ----------------
def test_verify_basic():
    mp = MacroProcessor()
    assert mp.expand("%verify(hello world,helo)").strip() == "6"  # space not in set at pos 6
    assert mp.expand("%verify(abc,ab)").strip() == "3"
    assert mp.expand("%verify(abc,abc)").strip() == "0"
    assert mp.expand("%verify(,abc)").strip() == "0"
    assert mp.expand("%verify(abc,)").strip() == "1"


def test_tranwrd_macro_level():
    mp = MacroProcessor()
    assert mp.expand("%tranwrd(hello world,world,there)").strip() == "hello there"
    assert mp.expand("%tranwrd(a-b-c,-,.)").strip() == "a.b.c"
    assert mp.expand("%tranwrd(hello,xyz,123)").strip() == "hello"


def test_repeat_macro():
    assert MacroProcessor().expand("%repeat(ab,3)").strip() == "ababab"
    assert MacroProcessor().expand("%repeat(x,0)").strip() == ""
    assert MacroProcessor().expand("%repeat(hi,1)").strip() == "hi"


def test_left_right_trim_variants():
    mp = MacroProcessor()
    # left removes leading blanks only; we check raw (without outer strip)
    assert mp.expand("%left(  hello  )") == "hello  "
    assert mp.expand("%qleft(  hello  )") == "hello  "
    assert mp.expand("%right(  hello  )") == "  hello"
    assert mp.expand("%qright(  hello  )") == "  hello"
    # trim (SAS %TRIM strips both here, matching this impl's documented behavior)
    assert "hello" in mp.expand("%trim(  hello  )")
    assert mp.expand("%qtrim(  hello  )").strip() == "hello"
    assert mp.expand("%cmpres(a   b   c)").strip() == "a b c"
    assert mp.expand("%qcmpres(a   b   c)").strip() == "a b c"


def test_symexist_symget_symdel():
    mp = MacroProcessor()
    mp.expand("%let myvar = hello;")
    assert mp.expand("%symexist(myvar)").strip() == "1"
    assert mp.expand("%symexist(missing)").strip() == "0"
    assert mp.expand("%symget(myvar)").strip() == "hello"
    assert mp.expand("%symglobl(myvar)").strip() == "1"
    assert mp.expand("%symlocal(myvar)").strip() == "0"
    # symdel
    mp.expand("%symdel(myvar)")
    assert mp.expand("%symexist(myvar)").strip() == "0"
    # quoted arg form
    mp.expand("%let x = foo;")
    assert mp.expand("%symget('x')").strip() == "foo"
    assert mp.expand("%symexist(\"x\")").strip() == "1"


def test_symlocal_inside_macro():
    src = """
    %macro foo;
      %local inner;
      %let inner = 123;
      %symlocal(inner)
    %mend foo;
    %let outer = 1;
    %foo
    """
    out = MacroProcessor().expand(src).strip()
    assert out == "1"
    # outer is not local
    mp = MacroProcessor()
    mp.expand("%let outer=1;")
    assert mp.expand("%symlocal(outer)").strip() == "0"
    assert mp.expand("%symglobl(outer)").strip() == "1"


# ---------------- %SYSFUNC expanded ----------------
def test_sysfunc_math_helpers():
    mp = MacroProcessor()
    assert mp.expand("%sysfunc(abs(-5))").strip() == "5"
    assert mp.expand("%sysfunc(ceil(2.1))").strip() == "3"
    assert mp.expand("%sysfunc(ceil(-2.1))").strip() == "-2"
    assert mp.expand("%sysfunc(floor(2.9))").strip() == "2"
    assert mp.expand("%sysfunc(floor(-2.1))").strip() == "-3"
    assert mp.expand("%sysfunc(int(2.9))").strip() == "2"
    assert mp.expand("%sysfunc(int(-2.9))").strip() == "-2"
    assert mp.expand("%sysfunc(sqrt(9))").strip() == "3"
    assert mp.expand("%sysfunc(mod(10,3))").strip() == "1"
    assert mp.expand("%sysfunc(mod(-10,3))").strip() == "-1"
    assert mp.expand("%sysfunc(sign(-5))").strip() == "-1"
    assert mp.expand("%sysfunc(sign(0))").strip() == "0"
    assert mp.expand("%sysfunc(sign(4))").strip() == "1"
    assert mp.expand("%sysfunc(min(3,1,4))").strip() == "1"
    assert mp.expand("%sysfunc(max(3,1,4))").strip() == "4"
    assert mp.expand("%sysfunc(sum(1,2,3))").strip() == "6"
    assert mp.expand("%sysfunc(mean(2,4))").strip() == "3"
    assert mp.expand("%sysfunc(verify(abc,ab))").strip() == "3"
    # REPEAT(string, n) is the string repeated n+1 times: "the first argument
    # appears n + 1 times in the result".
    assert mp.expand("%sysfunc(repeat(ab,2))").strip() == "ababab"
    assert mp.expand("%sysfunc(repeat(ab,0))").strip() == "ab"


def test_sysfunc_round_and_log():
    assert MacroProcessor().expand("%sysfunc(round(2.6))").strip() == "3"
    # SAS ROUND(value, unit) – round to nearest multiple of unit
    assert MacroProcessor().expand("%sysfunc(round(123.456,0.1))").strip().startswith("123.5")
    # A tie goes to the multiple with the larger absolute value, and the
    # rounding is done in decimal arithmetic, not on the binary value.
    assert MacroProcessor().expand("%sysfunc(round(2.5))").strip() == "3"
    assert MacroProcessor().expand("%sysfunc(round(-0.5))").strip() == "-1"
    assert MacroProcessor().expand("%sysfunc(round(0.5))").strip() == "1"
    assert MacroProcessor().expand("%sysfunc(round(0.33,0.1))").strip() == "0.3"
    assert MacroProcessor().expand("%sysfunc(round(2.675,0.01))").strip() == "2.68"
    assert MacroProcessor().expand("%sysfunc(log(1))").strip() == "0"
    assert MacroProcessor().expand("%sysfunc(log10(100))").strip() == "2"
    assert MacroProcessor().expand("%sysfunc(exp(0))").strip() == "1"


def test_sysfunc_symget_symexist():
    mp = MacroProcessor()
    mp.expand("%let myvar = hello;")
    assert mp.expand("%sysfunc(symget(myvar))").strip() == "hello"
    assert mp.expand("%sysfunc(symexist(myvar))").strip() == "1"
    assert mp.expand("%sysfunc(symexist(nope))").strip() == "0"
    assert mp.expand("%sysfunc(symglobl(myvar))").strip() == "1"
    assert mp.expand("%sysfunc(symlocal(myvar))").strip() == "0"


# ---------------- %EVAL / %SYSEVALF extensions ----------------
def test_eval_in_predicate():
    mp = MacroProcessor()
    assert mp.expand("%eval(2 in (1,2,3))").strip() == "1"
    assert mp.expand("%eval(5 in (1,2,3))").strip() == "0"
    assert mp.expand("%eval(hello in (hello world))").strip() == "1"
    assert mp.expand("%eval(2 in (1, 2, 3))").strip() == "1"
    # not in via logical NOT.  NOT binds to its operand before the comparison
    # level ("Macro Expressions" numbers NOT 3 and the comparisons 6), so the
    # membership test has to be parenthesized -- the same trap SAS has for
    # `not a = b`, and the documented reason to write `not (a = b)`.
    assert mp.expand("%eval(not (2 in (1,2,3)))").strip() == "0"
    assert mp.expand("%eval(not (5 in (1,2,3)))").strip() == "1"
    assert mp.expand("%eval(not 2 in (1,2,3))").strip() == "0"  # (not 2) in (...)
    assert mp.expand("%eval(not 5 in (1,2,3))").strip() == "0"  # (not 5) is 0


def test_eval_mod_operator():
    assert MacroProcessor().expand("%eval(10 mod 3)").strip() == "1"
    assert MacroProcessor().expand("%eval(10 mod 0)").strip() == "0"
    assert MacroProcessor().expand("%eval(-10 mod 3)").strip() == "-1"
    assert MacroProcessor().expand("%sysevalf(10 mod 3)").strip() == "1"


def test_eval_in_and_mod_composed_with_if(capsys):
    src = """
    %if 2 in (1,2,3) %then %put IN_OK;
    %if 10 mod 3 = 1 %then %put MOD_OK;
    """
    MacroProcessor().expand(src)
    out = capsys.readouterr().out
    assert "IN_OK" in out
    assert "MOD_OK" in out


# ---------------- %INCLUDE robustness ----------------
def test_include_with_macro_var_path():
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "inc.sas")
        with open(p, "w") as f:
            f.write("%let via_inc = 42;")
        mp = MacroProcessor()
        mp.set_global("inc_path", p)
        out = mp.expand('%include "&inc_path"; &via_inc')
        assert out.strip() == "42"


def test_include_with_source2_option_is_ignored():
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "inc.sas")
        with open(p, "w") as f:
            f.write("%let x=7;")
        out = MacroProcessor().expand(f'%include "{p}" / source2; &x')
        assert out.strip() == "7"


def test_include_circular_detection_has_line_col():
    with tempfile.TemporaryDirectory() as td:
        a = os.path.join(td, "a.sas")
        b = os.path.join(td, "b.sas")
        with open(a, "w") as f:
            f.write(f'%include "{b}";')
        with open(b, "w") as f:
            f.write(f'%include "{a}";')
        with pytest.raises(MacroError, match=r"line \d+, col \d+.*circular"):
            MacroProcessor().expand(f'%include "{a}";')


def test_include_missing_file_has_line_col():
    with pytest.raises(MacroError, match=r"line \d+, col \d+.*cannot read"):
        MacroProcessor().expand('%include "no_such_file_12345.sas";')


def test_include_missing_semicolon_has_line_col():
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "inc.sas")
        with open(p, "w") as f:
            f.write("%let x=1;")
        with pytest.raises(MacroError, match=r"line \d+, col \d+.*missing terminating"):
            MacroProcessor().expand(f'%include "{p}"')


def test_include_nesting_limit():
    with tempfile.TemporaryDirectory() as td:
        # build a chain deeper than the limit (20) by self-include via many levels
        # Instead of creating 21 files, we can temporarily lower the limit
        mp = MacroProcessor()
        mp._include_limit = 2
        p1 = os.path.join(td, "p1.sas")
        p2 = os.path.join(td, "p2.sas")
        p3 = os.path.join(td, "p3.sas")
        with open(p1, "w") as f:
            f.write(f'%include "{p2}";')
        with open(p2, "w") as f:
            f.write(f'%include "{p3}";')
        with open(p3, "w") as f:
            f.write("x=1;")
        with pytest.raises(MacroError, match=r"nesting limit"):
            mp.expand(f'%include "{p1}";')

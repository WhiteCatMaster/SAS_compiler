"""Tests for robustness improvements: macro quoting, %SYSFUNC coverage,
DATA step INFILE/INPUT handling, and error reporting with line/col."""

import datetime
import re

import pytest

from sas_compiler.macro import MacroProcessor, MacroError
from sas_compiler.parser import parse, ParseError


# ---- %SYSFUNC new coverage ----

def test_sysfunc_substr():
    assert MacroProcessor().expand("%sysfunc(substr(hello world,7,5))").strip() == "world"
    assert MacroProcessor().expand("%sysfunc(substr(hello world,1,5))").strip() == "hello"
    assert MacroProcessor().expand("%sysfunc(substr('hello world',7,5))").strip() == "world"
    # without length
    assert MacroProcessor().expand("%sysfunc(substr(hello,2))").strip() == "ello"


def test_sysfunc_scan():
    assert MacroProcessor().expand("%sysfunc(scan(a-b-c,2,-))").strip() == "b"
    assert MacroProcessor().expand("%sysfunc(scan('a b c',2))").strip() == "b"


def test_sysfunc_length():
    assert MacroProcessor().expand("%sysfunc(length(hello))").strip() == "5"
    assert MacroProcessor().expand("%sysfunc(length(''))").strip() == "0"


def test_sysfunc_index():
    assert MacroProcessor().expand("%sysfunc(index(hello world,world))").strip() == "7"
    assert MacroProcessor().expand("%sysfunc(index(hello,xyz))").strip() == "0"


def test_sysfunc_tranwrd():
    assert MacroProcessor().expand("%sysfunc(tranwrd(hello world,world,there))").strip() == "hello there"
    assert MacroProcessor().expand("%sysfunc(tranwrd('a,b,c',',',';'))").strip() == "a;b;c"
    # quoted commas inside source must not split incorrectly (quote-aware split)
    assert MacroProcessor().expand("%sysfunc(tranwrd('a,b,c',',','-'))").strip() == "a-b-c"


def test_sysfunc_dequote_quote():
    assert MacroProcessor().expand("%sysfunc(dequote('hello'))").strip() == "hello"
    assert MacroProcessor().expand('%sysfunc(dequote("hello"))').strip() == "hello"
    out = MacroProcessor().expand("%sysfunc(quote(hello))").strip()
    assert out == '"hello"'
    out2 = MacroProcessor().expand("%sysfunc(quote('hi\"there'))").strip()
    assert out2.startswith('"') and out2.endswith('"')


def test_sysfunc_strip_left_right():
    assert MacroProcessor().expand("%sysfunc(strip(  hello  ))").strip() == "hello"
    assert MacroProcessor().expand("%sysfunc(left(  hello))") == "hello"
    assert MacroProcessor().expand("%sysfunc(right(hello  ))") == "hello"


def test_sysfunc_cats_catx():
    assert MacroProcessor().expand("%sysfunc(cats( a , b , c ))").strip() == "abc"
    assert MacroProcessor().expand("%sysfunc(catx(|,a,b,c))").strip() == "a|b|c"
    # catx skips empty
    assert MacroProcessor().expand("%sysfunc(catx(|,a,,c))").strip() == "a|c"


def test_sysfunc_compress_with_chars():
    assert MacroProcessor().expand("%sysfunc(compress(a-b-c,-))").strip() == "abc"
    assert MacroProcessor().expand("%sysfunc(compress('a b c'))").strip() == "abc"


def test_sysfunc_today_time_datetime():
    today_days = (datetime.date.today() - datetime.date(1960, 1, 1)).days
    assert MacroProcessor().expand("%sysfunc(today())").strip() == str(today_days)
    # time returns numeric seconds string
    t = MacroProcessor().expand("%sysfunc(time())").strip()
    assert t.isdigit()
    dt = MacroProcessor().expand("%sysfunc(datetime())").strip()
    assert dt.isdigit()


def test_sysfunc_outer_format():
    out = MacroProcessor().expand("%sysfunc(today(),comma10.)")
    # should contain comma if large enough, at least formatted
    assert out.strip() != ""
    # mdy with outer format
    out2 = MacroProcessor().expand("%sysfunc(mdy(1,1,1960),comma5.)")
    assert "0" in out2


def test_sysfunc_putc_inputc():
    assert MacroProcessor().expand("%sysfunc(putn(1234.5,comma8.1))").strip() == "1,234.5"
    assert MacroProcessor().expand("%sysfunc(inputn(42.5,8.))").strip() == "42.5"


# ---- macro quoting edge cases ----

def test_str_masks_semicolon_and_percent():
    # %str(a;b) should preserve semicolon inside without terminating let
    mp = MacroProcessor()
    mp.expand("%let x = %str(a;b);")
    assert mp.get_var("x") == "a;b"
    # %% inside %str yields %
    assert MacroProcessor().expand("%str(%%)").strip() == "%"
    assert MacroProcessor().expand("%str(a%%b)").strip() == "a%b"


def test_superq_masks_value():
    mp = MacroProcessor()
    mp.set_global("myvar", "a &b %c")
    # superq should return raw value without resolving &b
    assert mp.expand("%superq(myvar)").strip() == "a &b %c"
    # normal & resolution for a plain variable
    mp.set_global("b", "X")
    assert mp.expand("&b").strip() == "X"
    # superq remains masked even after b is defined
    assert mp.expand("%superq(myvar)").strip() == "a &b %c"


def test_unquote_and_dequote():
    assert MacroProcessor().expand("%unquote(%str(a%%b))").strip() == "a%b"
    assert MacroProcessor().expand("%dequote('hello')").strip() == "hello"
    assert MacroProcessor().expand('%dequote("hi")').strip() == "hi"


def test_str_with_nested_parens():
    # %str with parentheses and commas should not split macro call args
    src = """
    %macro foo(a,b);
    &a|&b
    %mend foo;
    %foo(%str(a,b),c)
    """
    out = MacroProcessor().expand(src)
    # first arg is "a,b" second is "c"
    assert "a,b|c" in out.replace(" ", "").replace("\n", "")


# ---- error reporting with line/col ----

def test_let_missing_equals_has_line_col():
    with pytest.raises(MacroError, match=r"line \d+, col \d+.*%let missing"):
        MacroProcessor().expand("%let x 1;")


def test_unterminated_macro_call_has_line_col():
    mp = MacroProcessor()
    mp.expand("%macro foo(x); hi &x %mend foo;")
    with pytest.raises(MacroError, match=r"line \d+, col \d+.*unterminated call"):
        mp.expand("%foo(")


def test_malformed_do_has_line_col():
    with pytest.raises(MacroError, match=r"line \d+, col \d+.*malformed %do"):
        MacroProcessor().expand("%do i 1 %to 5; %end;")


def test_unterminated_str_has_line_col():
    with pytest.raises(MacroError, match=r"line \d+, col \d+.*unterminated"):
        MacroProcessor().expand("%str(hello")


def test_unterminated_macro_block_has_line_col():
    with pytest.raises(MacroError, match=r"line \d+, col \d+.*unterminated %macro"):
        MacroProcessor().expand("%macro foo; %put hi;")


# ---- parser INFILE/INPUT edge cases and error reporting ----

def test_infile_unsupported_option_has_line_col():
    with pytest.raises(ParseError, match=r"line \d+, col \d+.*unsupported INFILE option"):
        parse('data out; infile "x" lrecl=200; input x; run;')


def test_infile_valid_edge_delimiter():
    prog = parse('data out; infile "x" dlm="," dsd firstobs=2 obs=10; input a b; run;')
    stmt = prog.steps[0].statements[0]
    assert stmt.dlm == ","
    assert stmt.dsd is True
    assert stmt.firstobs == 2
    assert stmt.obs == 10


def test_parser_error_has_snippet():
    try:
        parse('data out; set src mystery=1; run;')
    except ParseError as e:
        msg = str(e)
        assert "line" in msg.lower()
        assert "MYSTERY" in msg
        assert "mystery=1" in msg
    else:
        pytest.fail("expected ParseError")


def test_input_column_range_parsing():
    prog = parse('data out; infile "x"; input name $ 1-7 age 8-10; run;')
    inp = prog.steps[0].statements[1]
    assert inp.items is not None
    # items should contain column range entries
    assert any(item[0] == "var" and item[5] == 1 and item[6] == 7 for item in inp.items)


def test_lexer_bom_and_string_edge():
    from sas_compiler.lexer import Lexer
    # BOM should be stripped
    lex = Lexer("\ufeffdata out; x=1; run;")
    toks = lex.tokenize()
    assert toks[0].value.lower() == "data"
    # quoted string with doubled quotes
    lex2 = Lexer("x = 'it''s';")
    toks2 = lex2.tokenize()
    # the STRING token value should be unescaped
    str_toks = [t for t in toks2 if t.value == "it's"]
    assert len(str_toks) == 1

"""Tests for the extended string function library (FIND, COUNT, COUNTC, enhanced COUNTW/FINDW/FINDC)."""
import math
import pandas as pd
import pytest

import sas_compiler.runtime as r
from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse
from sas_compiler.codegen import generate, CodegenError


def run_sas(source: str) -> dict:
    expanded = MacroProcessor().expand(source)
    prog = parse(expanded)
    code = generate(prog)
    ns: dict = {}
    exec(compile(code, "<test>", "exec"), ns)
    return ns["_DS"]


# --- runtime direct checks ---

def test_find_basic_and_modifiers():
    assert r.find_("hello world", "world") == 7.0
    assert r.find_("Hello World", "world", "i") == 7.0
    assert r.find_("Hello World", "World") == 7.0
    assert r.find_("Hello World", "world") == 0.0  # case-sensitive miss
    assert r.find_("  hello  ", "hello", "t") == 1.0
    assert r.find_("  hello  ", "  hello  ", "") == 1.0  # without t, substring includes blanks but still at 1
    assert r.find_("  hello  ", "hello", "i") == 3.0  # leading blanks matter without t
    assert r.find_("abc abc abc", "abc", None, 5) == 5.0
    # A negative start searches right-to-left and reports a negative position.
    assert r.find_("abc abc", "abc", None, -4) == -1.0
    assert r.find_("abcabc", "b", None, -2) == -5.0
    assert r.find_("abcabc", "zz", None, -2) == 0.0  # no match is still 0
    # 3-arg shorthand: numeric third arg is startpos
    assert r.find_("abcabc", "b", 2) == 2.0
    assert r.find_("abcabc", "b", 4) == 5.0
    # missing handling: numeric missing string treated as blank -> 0
    assert r.find_(float("nan"), "a") == 0.0
    assert r.find_("abc", float("nan")) == 0.0


def test_findc_modifiers_and_negative_start():
    assert r.findc("abcABC", "B", "i") == 2.0
    assert r.findc("abcABC", "B") == 5.0
    assert r.findc("  abc  ", "a", "t") == 1.0
    assert r.findc("abc", "x") == 0.0
    assert r.findc("abcabc", "b", None, 4) == 5.0
    assert r.findc("abcabc", "b", None, -2) == -5.0  # negative returns negative pos
    assert r.findc("ABC", "b", "i", -1) == -2.0
    assert r.findc(float("nan"), "a") == 0.0


def test_findw_enhanced():
    assert r.findw("hello world test", "world") == 7.0
    assert r.findw("Hello World", "world", " ", "i") == 7.0
    assert r.findw("Hello World", "world") == 0.0
    assert r.findw("  hello  world  ", "world", " ", "t") == 8.0
    assert r.findw("a,b,c", "b", ",") == 3.0
    assert r.findw("one two three two", "two", " ", "", -5) == -5.0  # negative start
    assert r.findw("one two three", "two", " ", "", 10) == 0.0
    # No-delimiter branch: the whole string equals the word, so a forward
    # search finds it at 1 and a backward search reports -1.
    assert r.findw("word", "word", "") == 1.0
    assert r.findw("word", "word", "", "", -1) == -1.0
    assert r.findw(float("nan"), "word") == 0.0
    assert r.findw("a b c", float("nan")) == 0.0


def test_countw_modifiers():
    assert r.countw("a b c") == 3.0
    assert r.countw("a,b,,c", ",") == 3.0
    assert r.countw("  a b  c  ", " ", "t") == 3.0
    assert r.countw("", ",") == 0.0
    assert r.countw(float("nan")) == 0.0
    assert r.countw("a b c", " ", "i") == 3.0  # i doesn't change count
    assert r.countw("a b c", "", ) == 1.0  # no delimiters => whole string is one word
    assert math.isnan(r.countw("a b", ",", float("nan")))


def test_countc():
    assert r.countc("abc", "ab") == 2.0
    assert r.countc("ABC", "ab", "i") == 2.0
    assert r.countc("ABC", "ab") == 0.0
    assert r.countc("abc", "ab", "v") == 1.0  # c not in ab
    assert r.countc("ABC", "AB", "vi") == 1.0
    assert r.countc("", "ab") == 0.0
    assert r.countc(float("nan"), "ab") == 0.0
    assert math.isnan(r.countc("abc", "ab", float("nan")))


def test_count_substring():
    assert r.count_("aaa", "a") == 3.0
    assert r.count_("aaa", "aa") == 1.0  # non-overlapping
    assert r.count_("AaAa", "aa", "i") == 2.0
    assert r.count_("  AaAa  ", "aa", "it") == 2.0
    assert r.count_("abc", "") == 0.0
    assert r.count_(float("nan"), "a") == 0.0
    assert r.count_("abc", float("nan")) == 0.0


# --- end-to-end via generated SAS code ---

def test_e2e_new_string_funcs():
    ds = run_sas(
        """
        data out;
          s = "Hello World";
          p = find(s, "world", "i");
          p2 = find(s, "World", "i", 2);
          p3 = find("abc abc", "abc", "", -4);
          c = count("aaa", "a");
          c2 = count("AaAa", "aa", "i");
          cc = countc("abc", "ab");
          cc2 = countc("ABC", "ab", "i");
          cc3 = countc("abc", "ab", "v");
          w = countw("a,b,,c", ",");
          w2 = countw("  a b  c  ", " ", "t");
          fw = findw("hello world test", "world");
          fw2 = findw("Hello World", "world", " ", "i");
          fc = findc("abcABC", "B", "i");
        run;
        """
    )
    row = ds["out"].iloc[0]
    assert row["p"] == 7.0
    assert row["p2"] == 7.0
    assert row["p3"] == -1.0  # negative start searches right-to-left
    assert row["c"] == 3.0
    assert row["c2"] == 2.0
    assert row["cc"] == 2.0
    assert row["cc2"] == 2.0
    assert row["cc3"] == 1.0
    assert row["w"] == 3.0
    assert row["w2"] == 3.0
    assert row["fw"] == 7.0
    assert row["fw2"] == 7.0
    assert row["fc"] == 2.0


def test_e2e_find_shorthand_startpos():
    ds = run_sas(
        """
        data out;
          p = find("abcabc", "b", 2);
          q = findc("abcabc", "b", 4);
        run;
        """
    )
    row = ds["out"].iloc[0]
    assert row["p"] == 2.0
    assert row["q"] == 5.0


def test_codegen_arity_validation():
    bad = [
        ('data out; x=countc("a"); run;', "COUNTC"),
        ('data out; x=count("a"); run;', "COUNT"),
        ('data out; x=find("a"); run;', "FIND"),
        ('data out; x=findw("a"); run;', "FINDW"),
        ('data out; x=countw("a",",","i","extra"); run;', "COUNTW"),
    ]
    for src, msg in bad:
        with pytest.raises(CodegenError, match=msg):
            generate(parse(src))

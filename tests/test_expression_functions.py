"""End-to-end coverage for the focused DATA-step expression additions."""

import pytest

from sas_compiler.codegen import CodegenError, generate
from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import ParseError, parse


def run_sas(source: str) -> dict:
    expanded = MacroProcessor().expand(source)
    code = generate(parse(expanded))
    namespace: dict = {}
    exec(compile(code, "<expression-test>", "exec"), namespace)
    return namespace["_DS"]


def test_lpad_rpad_end_to_end():
    ds = run_sas(
        """
        data out;
          left_id = lpad("7", 5, "0");
          right_id = rpad("7", 5, "0");
          patterned = lpad("7", 5, "*-");
          clipped_left = lpad("abcdef", 3);
          clipped_right = rpad("abcdef", 3, "x");
          zero_width = rpad("x", 0, "x");
        run;
        """
    )
    row = ds["out"].iloc[0]
    assert row["left_id"] == "00007"
    assert row["right_id"] == "70000"
    assert row["patterned"] == "*-*-7"
    assert row["clipped_left"] == "abc"
    assert row["clipped_right"] == "abc"
    assert row["zero_width"] == ""


def test_indexw_uses_word_boundaries_and_is_case_sensitive():
    ds = run_sas(
        """
        data out;
          p1 = indexw("one two three", "two");
          p2 = indexw("abc,def", "def", ",");
          p3 = indexw("one two", "TWO");
          p4 = indexw("abc,def", "abcde", ",");
          p5 = indexw("  alpha  ", "alpha");
        run;
        """
    )
    row = ds["out"].iloc[0]
    assert row["p1"] == 5.0
    assert row["p2"] == 5.0
    assert row["p3"] == 0.0
    assert row["p4"] == 0.0
    # The default delimiter is blank, so punctuation is not a word boundary.
    assert row["p5"] == 3.0


def test_strtok_is_stateless_and_supports_part_numbers():
    ds = run_sas(
        """
        data out;
          first = strtok(",,alpha,beta,,", ",");
          second = strtok("alpha,beta,gamma", ",", 2);
          third = strtok("alpha,beta,gamma", ",", 3);
          default_delim = strtok("  alpha beta");
          no_token = strtok("alpha,beta", ",", 9);
          empty_delim = strtok("alpha,beta", "");
        run;
        """
    )
    row = ds["out"].iloc[0]
    assert row["first"] == "alpha"
    assert row["second"] == "beta"
    assert row["third"] == "gamma"
    assert row["default_delim"] == "alpha"
    assert row["no_token"] == ""
    assert row["empty_delim"] == "alpha,beta"


def test_not_in_has_sas_character_padding_and_case_semantics():
    ds = run_sas(
        """
        data out;
          trailing_blank_match = "A " not in ("A", "B");
          case_mismatch = "a" not in ("A", "B");
          leading_blank_mismatch = " A" not in ("A", "B");
          numeric_match = 3 not in (1, 2);
          numeric_membership = 2 in (1 2);
        run;
        """
    )
    row = ds["out"].iloc[0]
    assert bool(row["trailing_blank_match"]) is False
    assert bool(row["case_mismatch"]) is True
    assert bool(row["leading_blank_mismatch"]) is True
    assert bool(row["numeric_match"]) is True
    assert bool(row["numeric_membership"]) is True


@pytest.mark.parametrize(
    "source, message",
    [
        ("data out; x = 1 not in (); run;", "at least one value"),
        ("data out; x = 1 not in (1,); run;", "trailing comma"),
        ("data out; x = 1 not in (1:3); run;", "range/prefix"),
        ("data out; x = 1 in (1, 2 in (3, 4)); run;", "nested"),
    ],
)
def test_in_lists_reject_unsupported_or_malformed_forms(source, message):
    with pytest.raises(ParseError, match=message):
        parse(source)


def test_registry_backed_inputn_is_rejected():
    source = 'data out; x = inputn("1", "best12."); run;'
    with pytest.raises(CodegenError, match=r"INPUTN.*registry"):
        generate(parse(source))


def test_putn_and_putc_are_supported():
    """PUTN/PUTC are PUT with explicit typing — they should compile and run."""
    import io, sys
    code = generate(parse('data out; n1 = putn(12345.678, "comma12.2"); c1 = putc("hello", "$upcase10."); output; run;'))
    g = {}
    buf = io.StringIO()
    old = sys.stdout; sys.stdout = buf
    exec(compile(code, "<t>", "exec"), g)
    sys.stdout = old
    row = g["_DS"]["out"].iloc[0]
    assert row["n1"] == "12,345.68"
    assert row["c1"] == "HELLO"


def test_new_functions_validate_their_supported_arity():
    cases = [
        ("data out; x = lpad('x'); run;", "LPAD"),
        ("data out; x = indexw('x'); run;", "INDEXW"),
        ("data out; x = strtok('x', ',', 1, 'extra'); run;", "STRTOK"),
    ]
    for source, message in cases:
        with pytest.raises(CodegenError, match=message):
            generate(parse(source))

"""Regression tests for compile-time fail-closed validation outside PROCs."""

import re

import pytest

from sas_compiler.cli import main as cli_main
from sas_compiler.codegen import CodegenError, generate
from sas_compiler.parser import ParseError, parse


def test_attach_is_not_silently_skipped_at_top_level():
    source = "data out;\n  x = 1;\nrun;\nattach database='training';\n"

    with pytest.raises(ParseError) as excinfo:
        parse(source)

    message = str(excinfo.value)
    assert re.search(r"(?i)unsupported top-level statement.*attach", message)
    assert "line 4" in message
    assert "attach database='training';" in message


def test_unknown_set_option_is_rejected_with_source_context():
    source = "data out;\n  set src mystery=yes;\nrun;\n"

    with pytest.raises(ParseError) as excinfo:
        parse(source)

    message = str(excinfo.value)
    assert "unsupported SET option MYSTERY=" in message
    assert "line 2" in message
    assert "set src mystery=yes;" in message


def test_unknown_infile_option_is_rejected():
    source = 'data out;\n  infile "input.txt" lrecl=200;\n  input x;\nrun;\n'

    with pytest.raises(ParseError) as excinfo:
        parse(source)

    message = str(excinfo.value)
    assert "unsupported INFILE option LRECL=" in message
    assert "line 2" in message
    assert "lrecl=200" in message


@pytest.mark.parametrize("routine", ["RAND", "NO_SUCH_ROUTINE"])
def test_unknown_call_routines_are_compile_errors(routine):
    source = f"data out;\n  set src;\n  call {routine}(1);\nrun;\n"

    with pytest.raises(CodegenError) as excinfo:
        generate(parse(source))

    message = str(excinfo.value)
    assert "unsupported CALL routine" in message
    assert routine in message
    assert "line 3" in message
    assert re.search(r"(?i)call\s+" + re.escape(routine) + r"\(1\);", message)


def test_unknown_top_level_statement_is_rejected():
    source = "data out;\n  x = 1;\nrun;\nmake_report everything;\n"

    with pytest.raises(ParseError) as excinfo:
        parse(source)

    message = str(excinfo.value)
    assert re.search(r"(?i)unsupported top-level statement.*make_report", message)
    assert "line 4" in message
    assert "make_report everything;" in message


def test_unknown_global_and_data_options_are_rejected():
    with pytest.raises(ParseError, match="unsupported global option BOGUS="):
        parse("options bogus=1;\ndata out;\nrun;\n")

    with pytest.raises(ParseError, match="unsupported DATA output option BOGUS="):
        parse("data out(bogus=1);\n  x = 1;\nrun;\n")


def test_check_runs_codegen_validation(tmp_path, capsys):
    source = tmp_path / "bad_call.sas"
    source.write_text("data out;\n  set src;\n  call rand(1);\nrun;\n")

    assert cli_main([str(source), "--check"]) == 1
    error = capsys.readouterr().err
    assert "RAND" in error
    assert "line 3" in error

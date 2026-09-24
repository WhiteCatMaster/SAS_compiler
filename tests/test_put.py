"""Focused DATA-step PUT expression, format, and destination tests."""

import pytest

from sas_compiler import runtime
from sas_compiler.codegen import CodegenError, generate
from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import ParseError, parse


def run_sas(source: str) -> dict:
    expanded = MacroProcessor().expand(source)
    code = generate(parse(expanded))
    namespace: dict = {}
    exec(compile(code, "<test_put>", "exec"), namespace)
    return namespace["_DS"]


def test_put_evaluates_expressions_literals_and_explicit_separator(capsys):
    run_sas(
        """
        data _null_;
          input x;
          put x+1 "answer" 7;
          put "left", "right";
          datalines;
        4
        ;
        run;
        """
    )
    output = capsys.readouterr().out
    assert "5 answer 7" in output
    assert "leftright" in output


def test_put_common_numeric_and_character_formats(capsys):
    run_sas(
        """
        data _null_;
          input amount rate label $;
          put amount comma10.2 rate percent8.1 label $10.;
          datalines;
        1234.5 .1 A
        ;
        run;
        """
    )
    output = capsys.readouterr().out
    assert "1,234.50 10.0% A" in output


def test_put_trailing_at_continues_the_same_record(capsys):
    run_sas(
        """
        data _null_;
          put "left" @;
          put "right";
        run;
        """
    )
    output = capsys.readouterr().out
    assert "leftright\n" in output


def test_put_file_and_log_destinations(tmp_path):
    output_path = tmp_path / "put-values.txt"
    log_path = tmp_path / "run.log"
    runtime.configure_log(str(log_path), echo=False)
    try:
        run_sas(
            f"""
            data _null_;
              file "{output_path}";
              put "file", "value";
              file log;
              put "log-value";
            run;
            """
        )
    finally:
        runtime.close_log()

    assert output_path.read_text() == "filevalue\n"
    assert "log-value\n" in log_path.read_text()


@pytest.mark.parametrize("tail", ["x @5;", "x #2;", "x / y;", "x +5;"])
def test_put_rejects_unsupported_controls(tail):
    with pytest.raises((ParseError, CodegenError), match="PUT control.*not supported"):
        parse(f"data _null_; put {tail} run;")

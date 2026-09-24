import sys

import pytest

from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse
from sas_compiler.codegen import generate, CodegenError
from sas_compiler import runtime as _rt


@pytest.fixture(autouse=True)
def _restore_listing():
    yield
    _rt._printto_reset_listing()
    sys.stdout = sys.__stdout__


def run_sas(source: str) -> dict:
    """Compile and execute SAS source, returning the _DS dict of datasets."""
    expanded = MacroProcessor().expand(source)
    prog = parse(expanded)
    code = generate(prog)
    g = {}
    exec(compile(code, "<test>", "exec"), g)
    return g["_DS"]


def check_sas(source: str):
    """Parse + validate code generation without executing."""
    expanded = MacroProcessor().expand(source)
    prog = parse(expanded)
    return generate(prog)


def test_printto_redirect_and_reset(tmp_path):
    lst = tmp_path / "out.lst"
    src = (
        "data a; x = 1; run;\n"
        f'proc printto print="{lst}" new; run;\n'
        "proc print data=a; run;\n"
        "proc printto print=print; run;\n"
        "data b; y = 2; run;\n"
    )
    ds = run_sas(src)
    assert "b" in ds
    text = lst.read_text()
    assert "x" in text


def test_printto_log_to_file(tmp_path):
    log = tmp_path / "out.log"
    src = (
        "data a; x = 1; run;\n"
        f'proc printto log="{log}" new; run;\n'
        "proc print data=a; run;\n"
        "proc printto log=log; run;\n"
    )
    run_sas(src)
    assert log.exists()


def test_printto_bare_resets(capsys):
    run_sas(
        "data a; x = 1; run;\n"
        "proc printto; run;\n"
        "proc print data=a; run;\n"
    )
    assert "x" in capsys.readouterr().out


def test_printto_mod_appends(tmp_path):
    lst = tmp_path / "out.lst"
    lst.write_text("first\n")
    run_sas(
        "data a; x = 1; run;\n"
        f'proc printto print="{lst}" mod; run;\n'
        "proc print data=a; run;\n"
        "proc printto print=print; run;\n"
    )
    assert lst.read_text().startswith("first\n")


def test_printto_new_and_mod_rejected():
    with pytest.raises(CodegenError):
        check_sas('proc printto print="x.lst" new mod; run;\n')


def test_printto_no_statements():
    with pytest.raises(CodegenError):
        check_sas("proc printto; select a; run;\n")

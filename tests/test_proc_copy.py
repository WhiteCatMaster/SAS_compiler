import pytest

from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse
from sas_compiler.codegen import generate, CodegenError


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


_DATA = """
data alpha;
  input x;
  datalines;
1
2
;
run;
data beta;
  input y;
  datalines;
10
20
;
run;
"""


def test_copy_select():
    ds = run_sas(_DATA + "proc copy in=work out=arc; select alpha; run;\n")
    assert "arc_alpha" in ds
    assert "arc_beta" not in ds
    assert list(ds["arc_alpha"]["x"]) == [1, 2]


def test_copy_exclude_and_all():
    ds = run_sas(_DATA + "proc copy in=work out=arc; exclude beta; run;\n")
    assert "arc_alpha" in ds
    assert "arc_beta" not in ds


def test_copy_lib_prefix_roundtrip():
    ds = run_sas(
        "data mylib.t; input x; datalines;\n5\n;\nrun;\n"
        "proc copy in=mylib out=work; run;\n"
    )
    assert list(ds["t"]["x"]) == [5]


def test_copy_select_and_exclude_rejected():
    with pytest.raises(CodegenError):
        check_sas(_DATA + "proc copy in=work out=arc; select alpha; exclude beta; run;\n")


def test_copy_missing_member_warns(capsys):
    ds = run_sas(_DATA + "proc copy in=work out=arc; select nope alpha; run;\n")
    assert "arc_alpha" in ds
    assert "WARNING" in capsys.readouterr().out


def test_copy_unknown_statement_rejected():
    with pytest.raises(CodegenError):
        check_sas(_DATA + "proc copy in=work out=arc; clone alpha; run;\n")

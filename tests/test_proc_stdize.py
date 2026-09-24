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
data a;
  input x;
  datalines;
1
2
3
4
;
run;
"""


def test_stdize_std_default():
    ds = run_sas(_DATA + "proc stdize data=a out=b; var x; run;\n")
    assert abs(ds["b"]["x"].mean()) < 1e-9
    assert abs(ds["b"]["x"].std() - 1.0) < 1e-9


def test_stdize_in_place():
    ds = run_sas(_DATA + "proc stdize data=a; var x; run;\n")
    assert abs(ds["a"]["x"].mean()) < 1e-9


def test_stdize_range():
    ds = run_sas(_DATA + "proc stdize data=a out=b method=range; var x; run;\n")
    assert ds["b"]["x"].min() == 0.0
    assert ds["b"]["x"].max() == 1.0


def test_stdize_location_scale_override():
    ds = run_sas(_DATA + "proc stdize data=a out=b method=mean location=2; var x; run;\n")
    assert list(ds["b"]["x"]) == [-1.0, 0.0, 1.0, 2.0]


def test_stdize_replace_and_missing():
    src = (
        "data m; input x; datalines;\n1\n.\n3\n;\nrun;\n"
        "proc stdize data=m out=r method=mean replace; var x; run;\n"
        "proc stdize data=m out=c method=mean missing=9; var x; run;\n"
    )
    ds = run_sas(src)
    assert list(ds["r"]["x"].dropna()) == [-1.0, 0.0, 1.0]
    # MISSING= fills with the constant, then centers by the nonmissing mean.
    assert list(ds["c"]["x"].dropna()) == [-1.0, 7.0, 1.0]


def test_stdize_requires_var():
    with pytest.raises(CodegenError):
        check_sas(_DATA + "proc stdize data=a out=b; run;\n")


def test_stdize_bad_method_rejected():
    with pytest.raises(CodegenError):
        check_sas(_DATA + "proc stdize data=a out=b method=mad; var x; run;\n")

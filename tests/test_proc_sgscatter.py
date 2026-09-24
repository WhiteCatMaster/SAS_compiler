import os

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
data d;
  input x y z;
  datalines;
1 10 100
2 20 90
3 30 80
4 40 70
;
run;
"""


def _assert_real_png(path):
    assert os.path.exists(path)
    assert os.path.getsize(path) > 500


def test_sgscatter_matrix(tmp_path):
    out = tmp_path / "m.png"
    run_sas(_DATA + f'proc sgscatter data=d out="{out}"; matrix x y z; run;\n')
    _assert_real_png(out)


def test_sgscatter_plot_and_compare(tmp_path):
    out = tmp_path / "p.png"
    run_sas(_DATA + f'proc sgscatter data=d out="{out}"; plot y*x z*x; compare y=(x z); run;\n')
    _assert_real_png(out)


def test_sgscatter_requires_statement():
    with pytest.raises(CodegenError):
        check_sas(_DATA + 'proc sgscatter data=d out="x.png"; run;\n')


def test_sgscatter_bad_pair_rejected():
    with pytest.raises(CodegenError):
        check_sas(_DATA + 'proc sgscatter data=d out="x.png"; plot y; run;\n')


def test_sgscatter_bad_compare_rejected():
    with pytest.raises(CodegenError):
        check_sas(_DATA + 'proc sgscatter data=d out="x.png"; compare y=x; run;\n')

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
  input x y;
  datalines;
1 10
2 20
3 30
4 40
;
run;
"""


def test_plot_text_canvas(capsys):
    run_sas(_DATA + "proc plot data=d; plot y*x; run;\n")
    out = capsys.readouterr().out
    assert "Plot of y * x" in out
    assert "*" in out


def test_plot_custom_symbol(capsys):
    run_sas(_DATA + "proc plot data=d; plot y*x='o'; run;\n")
    assert "o" in capsys.readouterr().out


def test_plot_multiple_pairs(capsys):
    run_sas(_DATA + "proc plot data=d; plot y*x x*y; run;\n")
    out = capsys.readouterr().out
    assert out.count("Plot of") == 2


def test_plot_requires_statement():
    with pytest.raises(CodegenError):
        check_sas(_DATA + "proc plot data=d; run;\n")


def test_gplot_overlay_png(tmp_path):
    out = tmp_path / "g.png"
    run_sas(_DATA + f'proc gplot data=d out="{out}"; plot y*x; run;\n')
    assert os.path.exists(out)
    assert os.path.getsize(out) > 500


def test_gplot_symbol_join(tmp_path):
    out = tmp_path / "gj.png"
    run_sas(_DATA + f'proc gplot data=d out="{out}"; plot y*x; symbol1 i=join v=star; run;\n')
    assert os.path.getsize(out) > 500


def test_gplot_bad_symbol_option_rejected():
    with pytest.raises(CodegenError):
        check_sas(_DATA + 'proc gplot data=d out="x.png"; plot y*x; symbol1 c=red; run;\n')


def test_gchart_bars_and_pie(tmp_path):
    out = tmp_path / "c.png"
    src = (
        "data g; input c $ v; datalines;\na 1\nb 2\na 3\n;\nrun;\n"
        f'proc gchart data=g out="{out}"; vbar c; hbar c / sumvar=v type=mean; pie c; run;\n'
    )
    run_sas(src)
    assert os.path.getsize(out) > 500


def test_gchart_bad_type_rejected():
    with pytest.raises(CodegenError):
        check_sas(_DATA + 'proc gchart data=d out="x.png"; vbar x / type=cumulative; run;\n')

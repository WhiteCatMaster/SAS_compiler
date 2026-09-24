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
  input g $ x y;
  datalines;
a 1 10
b 2 20
a 3 30
b 4 40
a 5 50
b 6 60
;
run;
"""


def _assert_real_png(path):
    assert os.path.exists(path)
    assert os.path.getsize(path) > 500


def test_sgpanel_renders_cells(tmp_path):
    out = tmp_path / "panel.png"
    run_sas(_DATA + f'proc sgpanel data=d out="{out}"; panelby g; scatter x=x y=y; run;\n')
    _assert_real_png(out)


def test_sgpanel_rows_option(tmp_path):
    out = tmp_path / "panel2.png"
    run_sas(_DATA + f'proc sgpanel data=d out="{out}"; panelby g / rows=2; vbar g; run;\n')
    _assert_real_png(out)


def test_sgpanel_requires_panelby():
    with pytest.raises(CodegenError):
        check_sas(_DATA + 'proc sgpanel data=d out="x.png"; scatter x=x y=y; run;\n')


def test_sgpanel_bad_panelby_option_rejected():
    with pytest.raises(CodegenError):
        check_sas(_DATA + 'proc sgpanel data=d out="x.png"; panelby g / spin=1; scatter x=x y=y; run;\n')


def test_sgpanel_too_many_cells_rejected():
    import sas_compiler.runtime as _rt
    import pandas as pd
    df = pd.DataFrame({"g": [f"L{i}" for i in range(40)], "x": range(40), "y": range(40)})
    with pytest.raises(ValueError, match="36-cell"):
        _rt.proc_sgpanel_render(df, [{"kind": "scatter", "x": "x", "y": "y"}], ["g"], "x.png")

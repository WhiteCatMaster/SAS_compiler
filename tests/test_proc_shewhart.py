import os

import pytest

from sas_compiler.codegen import CodegenError, generate
from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse


def run_sas(source: str) -> dict:
    """Compile and execute SAS source, returning the _DS dict of datasets."""
    expanded = MacroProcessor().expand(source)
    prog = parse(expanded)
    code = generate(prog)
    g = {}
    exec(compile(code, "<test>", "exec"), g)
    return g["_DS"]


def _assert_real_png(path):
    assert os.path.exists(path)
    assert os.path.getsize(path) > 500  # a real rendered PNG, not a stub


# Three subgroups of 4 -- hand-computable control limits.
# Subgroup means: 10, 10, 10  -> Xbar-bar = 10, R for each = 2 -> Rbar = 2
# n=4: A2=0.729, D3=0, D4=2.282
#   UCL_x = 10 + 0.729*2 = 11.458   LCL_x = 10 - 0.729*2 = 8.542
#   UCL_r = 2.282*2 = 4.564         LCL_r = 0
_IN_CONTROL = """
data qc;
  input weight lot $;
  datalines;
9 g1
10 g1
10 g1
11 g1
9 g2
10 g2
10 g2
11 g2
9 g3
10 g3
10 g3
11 g3
;
run;
"""


def test_xbar_r_control_limits_hand_computed(capsys):
    run_sas(_IN_CONTROL + 'proc shewhart data=qc out="/tmp/_shewhart_hand.png"; xrchart weight*lot; run;\n')
    out = capsys.readouterr().out
    assert "The SHEWHART Procedure" in out
    assert "Number of subgroups: 3" in out
    assert "Subgroup size (n):   4" in out
    assert "Center (Xbar-bar): 10.0000" in out
    assert "UCL:               11.4580" in out
    assert "LCL:               8.5420" in out
    assert "Center (Rbar):     2.0000" in out
    assert "UCL:               4.5640" in out
    assert "LCL:               0.0000" in out
    assert "No subgroups out of control." in out


def test_out_of_control_point_flagged(capsys):
    # 20 in-control subgroups (mean 10, range 2) plus one subgroup shifted
    # far away (mean 25) -- with enough in-control subgroups feeding the
    # grand mean/Rbar, only the shifted subgroup crosses the limits.
    lines = []
    for i in range(20):
        for v in (9, 10, 10, 11):
            lines.append(f"{v} g{i + 1}")
    for v in (24, 25, 25, 26):
        lines.append(f"{v} g21")
    src = "data qc;\n  input weight lot $;\n  datalines;\n" + "\n".join(lines) + "\n;\nrun;\n"
    run_sas(src + 'proc shewhart data=qc out="/tmp/_shewhart_ooc.png"; xrchart weight*lot; run;\n')
    out = capsys.readouterr().out
    assert "Out-of-control subgroups (X-bar): g21" in out
    assert "g1," not in out


def test_creates_png_file(tmp_path):
    out = tmp_path / "shewhart.png"
    run_sas(_IN_CONTROL + f'proc shewhart data=qc out="{out}"; xrchart weight*lot; run;\n')
    _assert_real_png(out)


def test_out_option_custom_filename(tmp_path):
    out = tmp_path / "custom_spc_chart.png"
    run_sas(_IN_CONTROL + f'proc shewhart data=qc out="{out}"; xrchart weight*lot; run;\n')
    _assert_real_png(out)


def test_default_sequential_filenames(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    src = (
        _IN_CONTROL
        + "proc shewhart data=qc; xrchart weight*lot; run;\n"
        + "proc shewhart data=qc; xrchart weight*lot; run;\n"
    )
    run_sas(src)
    _assert_real_png(tmp_path / "shewhart_1.png")
    _assert_real_png(tmp_path / "shewhart_2.png")


def test_unequal_subgroup_sizes_raises_clear_error():
    src = """
data qc;
  input weight lot $;
  datalines;
9 g1
10 g1
10 g1
9 g2
10 g2
;
run;
proc shewhart data=qc; xrchart weight*lot; run;
"""
    with pytest.raises(RuntimeError, match="equal subgroup sizes"):
        run_sas(src)


def test_unsupported_chart_statement_raises_compile_error():
    src = """
data qc;
  input defects lot $;
  datalines;
1 g1
2 g2
;
run;
proc shewhart data=qc; pchart defects*lot; run;
"""
    with pytest.raises(CodegenError, match="PCHART"):
        run_sas(src)


def test_missing_xrchart_statement_raises_compile_error():
    src = """
data qc;
  input weight lot $;
  datalines;
1 g1
2 g2
;
run;
proc shewhart data=qc; run;
"""
    with pytest.raises(CodegenError, match="XRCHART"):
        run_sas(src)

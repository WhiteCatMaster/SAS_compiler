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


def run_print(source: str, capsys) -> str:
    run_sas(source)
    return capsys.readouterr().out


def _assert_real_png(path):
    assert os.path.exists(path)
    assert os.path.getsize(path) > 500  # a real rendered PNG, not a stub


# A stable (in-control) series: oscillates around a mean with no drift.
_STABLE = [10, 11, 9, 10, 12, 8, 10, 11, 9, 10, 12, 8, 10, 11, 9, 10, 12, 8, 10, 11]

# A 20-point stable baseline followed by a 10-point upward mean shift.
_BASE = [10, 11, 9, 10, 10, 9, 11, 10, 9, 11, 10, 9, 10, 11, 9, 10, 11, 9, 10, 10]
_SHIFT_TAIL = [15, 16, 14, 15, 16, 15, 14, 16, 15, 16]
_SHIFTED = _BASE + _SHIFT_TAIL


def _datalines(values):
    return "\n".join(str(v) for v in values) + "\n;\n"


def _data_step(dsname, values):
    return f"""
data {dsname};
  input x;
  datalines;
{_datalines(values)}run;
"""


def test_stable_series_has_no_out_of_control_points(tmp_path, capsys):
    out = tmp_path / "cusum_stable.png"
    src = _data_step("stable", _STABLE) + f'proc cusum data=stable out="{out}"; var x; run;\n'
    output = run_print(src, capsys)
    assert "The CUSUM Procedure" in output
    assert "Out-of-control observations: none" in output
    _assert_real_png(out)


def test_mean_shift_triggers_out_of_control_flag(tmp_path, capsys):
    out = tmp_path / "cusum_shift.png"
    src = _data_step("shifted", _SHIFTED) + f'proc cusum data=shifted out="{out}"; var x; run;\n'
    output = run_print(src, capsys)
    assert "Out-of-control observations: none" not in output
    assert "Out-of-control observations (0-based index):" in output
    # The shift starts at index 20 (0-based); flagged points must be at or
    # after the shift point, never in the stable baseline.
    line = [l for l in output.splitlines() if l.startswith("Out-of-control observations (0-based index):")][0]
    flagged = eval(line.split(":", 1)[1].strip())
    assert flagged
    assert all(i >= len(_BASE) for i in flagged)
    _assert_real_png(out)


def test_smaller_h_is_more_sensitive_than_larger_h(tmp_path, capsys):
    out_small = tmp_path / "cusum_h_small.png"
    out_large = tmp_path / "cusum_h_large.png"
    src_small = _data_step("shifted", _SHIFTED) + (
        f'proc cusum data=shifted out="{out_small}"; var x; run;\n'
    )
    output_small = run_print(src_small, capsys)
    assert "Out-of-control observations: none" not in output_small

    src_large = _data_step("shifted", _SHIFTED) + (
        f'proc cusum data=shifted h=20 out="{out_large}"; var x; run;\n'
    )
    output_large = run_print(src_large, capsys)
    assert "Out-of-control observations: none" in output_large


def test_mu0_sigma0_override_changes_cusum_values(tmp_path, capsys):
    out_default = tmp_path / "cusum_default.png"
    out_override = tmp_path / "cusum_override.png"

    src_default = _data_step("shifted", _SHIFTED) + (
        f'proc cusum data=shifted out="{out_default}"; var x; run;\n'
    )
    output_default = run_print(src_default, capsys)
    assert "Target Mean (Mu0): 11.700000" in output_default

    src_override = _data_step("shifted", _SHIFTED) + (
        f'proc cusum data=shifted mu0=10 sigma0=1 out="{out_override}"; var x; run;\n'
    )
    output_override = run_print(src_override, capsys)
    assert "Target Mean (Mu0): 10.000000" in output_override
    assert "Target Sigma (Sigma0): 1.000000" in output_override
    # With a tighter override target/sigma, the shift is flagged earlier
    # than with the data-driven default target/sigma.
    assert "Out-of-control observations: none" not in output_override


def test_out_creates_real_png(tmp_path):
    out = tmp_path / "cusum_out.png"
    src = _data_step("stable", _STABLE) + f'proc cusum data=stable out="{out}"; var x; run;\n'
    run_sas(src)
    _assert_real_png(out)


def test_default_out_filename_when_omitted(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    src = _data_step("stable", _STABLE) + "proc cusum data=stable; var x; run;\n"
    run_sas(src)
    _assert_real_png(tmp_path / "cusum_1.png")


def test_missing_var_statement_raises():
    src = _data_step("stable", _STABLE) + "proc cusum data=stable; run;\n"
    with pytest.raises(CodegenError):
        run_sas(src)


def test_multiple_var_variables_rejected():
    src = """
data src;
  input x y;
  datalines;
1 2
3 4
;
run;
proc cusum data=src; var x y; run;
"""
    with pytest.raises(CodegenError):
        run_sas(src)

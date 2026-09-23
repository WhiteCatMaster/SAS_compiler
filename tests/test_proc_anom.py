import contextlib
import io
import os

import numpy as np
import pytest
from scipy import stats as _stats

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


def _expected_anom(groups: dict, alpha: float = 0.05) -> dict:
    """Independently compute the Bonferroni-t-based ANOM decision limits
    this feature documents (grand mean, pooled SD from the one-way ANOVA
    SS/DF/MS decomposition, alpha_adj = alpha / (2*k), and per-group
    UDL/LDL/flag), so tests assert against a from-scratch calculation
    rather than mirroring runtime.py's own code."""
    all_vals = np.concatenate([np.asarray(v, dtype=float) for v in groups.values()])
    grand_mean = all_vals.mean()
    k = len(groups)
    n = len(all_vals)
    sse = sum(((np.asarray(v, dtype=float) - np.mean(v)) ** 2).sum() for v in groups.values())
    df_error = n - k
    mse = sse / df_error
    s_pooled = mse**0.5
    alpha_adj = alpha / (2 * k)
    tcrit = _stats.t.ppf(1 - alpha_adj / 2, df_error)
    rows = {}
    for lvl, vals in groups.items():
        n_i = len(vals)
        mean_i = float(np.mean(vals))
        half = tcrit * s_pooled * ((k - 1) / (k * n_i)) ** 0.5
        udl = grand_mean + half
        ldl = grand_mean - half
        rows[lvl] = dict(
            n=n_i,
            mean=mean_i,
            udl=udl,
            ldl=ldl,
            flagged=bool(mean_i > udl or mean_i < ldl),
        )
    return dict(grand_mean=grand_mean, s_pooled=s_pooled, k=k, rows=rows)


def _make_src(groups: dict, alpha: float | None = None, out: str | None = None) -> str:
    lines = ["data one;", "  input grp $ y;", "  datalines;"]
    for lvl, vals in groups.items():
        for v in vals:
            lines.append(f"{lvl} {v}")
    lines.append(";")
    lines.append("run;")
    opts = "data=one"
    if alpha is not None:
        opts += f" alpha={alpha}"
    if out is not None:
        opts += f' out="{out}"'
    lines.append(f"proc anom {opts};")
    lines.append("  class grp;")
    lines.append("  var y;")
    lines.append("run;")
    return "\n".join(lines)


def _group_line(out: str, label: str) -> str:
    for line in out.splitlines():
        if line.startswith(f"{label:<15}"):
            return line.rstrip()
    raise AssertionError(f"no report line found for group {label!r} in:\n{out}")


def test_dramatic_outlier_group_flagged(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    groups = {
        "A": [9, 10, 11, 10, 10],
        "B": [10, 9, 11, 10, 10],
        "C": [10, 11, 9, 10, 10],
        "D": [9, 10, 11, 10, 10],
        "E": [13, 14, 15, 14, 14],
    }
    exp = _expected_anom(groups)
    assert exp["rows"]["E"]["flagged"] is True
    for lvl in ("A", "B", "C", "D"):
        assert exp["rows"][lvl]["flagged"] is False

    run_sas(_make_src(groups))
    out = capsys.readouterr().out
    assert "The ANOM Procedure" in out
    assert f"Grand Mean: {exp['grand_mean']:.6f}" in out
    assert f"Pooled Standard Deviation: {exp['s_pooled']:.6f}" in out
    for lvl, r in exp["rows"].items():
        line = _group_line(out, lvl)
        assert f"{r['mean']:>16.6f}" in line
        assert f"{r['ldl']:>16.6f}" in line
        assert f"{r['udl']:>16.6f}" in line
        if r["flagged"]:
            assert line.endswith("*")
        else:
            assert not line.endswith("*")


def test_similar_groups_produce_no_flags(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    groups = {
        "A": [10, 11, 9, 10, 10],
        "B": [11, 10, 9, 10, 11],
        "C": [9, 10, 11, 11, 9],
        "D": [10, 10, 9, 11, 10],
    }
    exp = _expected_anom(groups)
    assert all(not r["flagged"] for r in exp["rows"].values())

    run_sas(_make_src(groups))
    out = capsys.readouterr().out
    for lvl in groups:
        line = _group_line(out, lvl)
        assert not line.endswith("*")


def test_unbalanced_group_sizes_have_sensible_per_group_limits(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    # Same underlying mean/spread for every group but different n -- the
    # sqrt((k-1)/(k*n_i)) term should make the smaller group's decision
    # limits wider (larger half-width) than the bigger group's.
    groups = {
        "small": [8, 12, 9],  # n=3
        "medium": [8, 12, 9, 10, 11, 9],  # n=6
        "large": [8, 12, 9, 10, 11, 9, 10, 11, 9, 10],  # n=10
    }
    exp = _expected_anom(groups)
    half_small = (exp["rows"]["small"]["udl"] - exp["rows"]["small"]["ldl"]) / 2
    half_medium = (exp["rows"]["medium"]["udl"] - exp["rows"]["medium"]["ldl"]) / 2
    half_large = (exp["rows"]["large"]["udl"] - exp["rows"]["large"]["ldl"]) / 2
    assert half_small > half_medium > half_large

    run_sas(_make_src(groups))
    out = capsys.readouterr().out
    for lvl, r in exp["rows"].items():
        line = _group_line(out, lvl)
        assert f"{r['n']:>6}" in line
        assert f"{r['udl']:>16.6f}" in line
        assert f"{r['ldl']:>16.6f}" in line


def test_alpha_option_widens_detection(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    groups = {
        "A": [10, 11, 9, 10, 10, 9, 11],
        "B": [10, 9, 11, 10, 10, 11, 9],
        "C": [10, 11, 9, 10, 10, 9, 11],
        "D": [11, 12, 10, 11, 11, 10, 12],
    }
    exp_default = _expected_anom(groups, alpha=0.05)
    exp_wide = _expected_anom(groups, alpha=0.4)
    assert all(not r["flagged"] for r in exp_default["rows"].values())
    assert exp_wide["rows"]["D"]["flagged"] is True
    # Larger ALPHA= -> smaller t_crit -> narrower decision limits.
    width_default = exp_default["rows"]["D"]["udl"] - exp_default["rows"]["D"]["ldl"]
    width_wide = exp_wide["rows"]["D"]["udl"] - exp_wide["rows"]["D"]["ldl"]
    assert width_wide < width_default

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        run_sas(_make_src(groups))
    out_default = buf.getvalue()
    assert "Alpha: 0.0500" in out_default
    assert not _group_line(out_default, "D").endswith("*")

    buf2 = io.StringIO()
    with contextlib.redirect_stdout(buf2):
        run_sas(_make_src(groups, alpha=0.4))
    out_wide = buf2.getvalue()
    assert "Alpha: 0.4000" in out_wide
    assert _group_line(out_wide, "D").endswith("*")


def test_png_written(tmp_path):
    out = tmp_path / "anom_chart.png"
    groups = {
        "A": [9, 10, 11, 10, 10],
        "B": [10, 9, 11, 10, 10],
        "C": [50, 49, 51, 50, 50],
    }
    run_sas(_make_src(groups, out=str(out)))
    assert os.path.exists(out)
    assert os.path.getsize(out) > 500  # a real rendered PNG, not a stub


def test_default_out_filename_when_omitted(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    groups = {"A": [1, 2, 3], "B": [4, 5, 6]}
    run_sas(_make_src(groups))
    out = capsys.readouterr().out
    assert "anom_1.png" in out
    assert os.path.exists(tmp_path / "anom_1.png")
    assert os.path.getsize(tmp_path / "anom_1.png") > 500


def test_requires_class_statement():
    src = """
    data one;
      input grp $ y;
      datalines;
    A 1
    B 2
    ;
    run;
    proc anom data=one;
      var y;
    run;
    """
    with pytest.raises(CodegenError, match="CLASS statement"):
        run_sas(src)


def test_requires_var_statement():
    src = """
    data one;
      input grp $ y;
      datalines;
    A 1
    B 2
    ;
    run;
    proc anom data=one;
      class grp;
    run;
    """
    with pytest.raises(CodegenError, match="VAR statement"):
        run_sas(src)


def test_requires_at_least_two_groups():
    src = """
    data one;
      input grp $ y;
      datalines;
    A 1
    A 2
    A 3
    ;
    run;
    proc anom data=one;
      class grp;
      var y;
    run;
    """
    with pytest.raises(ValueError, match="at least 2"):
        run_sas(src)

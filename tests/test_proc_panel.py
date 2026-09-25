"""Focused tests for PROC PANEL and its TSCSREG alias."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from sas_compiler import runtime as _r
from sas_compiler.codegen import CodegenError, generate
from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse


def run_sas(source: str) -> dict:
    """Compile and execute SAS source, returning the generated WORK datasets."""
    expanded = MacroProcessor().expand(source)
    program = parse(expanded)
    code = generate(program)
    namespace: dict = {}
    exec(compile(code, "<test_proc_panel>", "exec"), namespace)
    return namespace["_DS"]


def compile_only(source: str) -> str:
    return generate(parse(MacroProcessor().expand(source)))


def panel_data(seed: int = 20260927, n_firms: int = 30, periods: int = 8):
    rng = np.random.default_rng(seed)
    rows = []
    for firm in range(n_firms):
        entity_effect = rng.normal(0.0, 1.8)
        for year in range(periods):
            x1 = rng.normal()
            x2 = rng.normal()
            y = 0.75 + 0.8 * x1 - 0.45 * x2 + entity_effect + rng.normal(0.0, 0.55)
            rows.append((f"F{firm:02d}", year + 2000, x1, x2, y))
    return pd.DataFrame(rows, columns=["firm", "year", "x1", "x2", "y"])


def sas_source(frame: pd.DataFrame, procedure: str = "panel", option: str = "") -> str:
    rows = "\n".join(
        f"{row.firm} {int(row.year)} {row.x1:.10g} {row.x2:.10g} {row.y:.10g}"
        for row in frame.itertuples(index=False)
    )
    model = f"model y = x1 x2{(' / ' + option) if option else ''};"
    return f"""
data panel_demo;
  input firm $ year x1 x2 y;
  datalines;
{rows}
;
run;
proc {procedure} data=panel_demo;
  id firm year;
  {model}
  output out=panel_scores p=predicted;
run;
"""


def estimate(report: str, name: str) -> float:
    match = re.search(
        rf"^{re.escape(name)}\s+([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)",
        report,
        re.M,
    )
    assert match, f"could not find {name} in report:\n{report}"
    return float(match.group(1))


def test_panel_default_pooled_ols_recovers_coefficients(capsys):
    frame = panel_data(seed=4, n_firms=24, periods=7)
    result = _r.proc_panel_fit(
        frame, "y", ["x1", "x2"], ["firm", "year"], method="pooled"
    )
    assert result is None
    report = capsys.readouterr().out
    assert "The PANEL Procedure" in report
    assert "Panel Estimation Method: Pooled OLS" in report
    assert estimate(report, "x1") == pytest.approx(0.8, abs=0.2)
    assert estimate(report, "x2") == pytest.approx(-0.45, abs=0.2)


def test_panel_fixone_within_transformation_recovers_slopes(capsys):
    frame = panel_data(seed=5, n_firms=28, periods=8)
    result = _r.proc_panel_fit(
        frame, "y", ["x1", "x2"], ["firm", "year"], method="fixone"
    )
    assert result is None
    report = capsys.readouterr().out
    assert "Panel Estimation Method: FIXONE" in report
    assert estimate(report, "x1") == pytest.approx(0.8, abs=0.18)
    assert estimate(report, "x2") == pytest.approx(-0.45, abs=0.18)


def test_panel_ranone_uses_mixedlm_and_scores_conditional_fits():
    frame = panel_data(seed=6, n_firms=26, periods=8)
    scored = _r.proc_panel_fit(
        frame, "y", ["x1", "x2"], ["firm", "year"], method="ranone",
        out_stats={"p": ["fit"]},
    )
    assert scored is not None
    assert list(scored.columns) == ["firm", "year", "x1", "x2", "y", "fit"]
    assert len(scored) == len(frame)
    assert scored["fit"].notna().all()
    assert (scored.groupby("firm")["fit"].nunique() > 1).all()


def test_panel_fixone_and_ranone_report_hausman_statistic(capsys):
    frame = panel_data(seed=8, n_firms=24, periods=7)
    _r.proc_panel_fit(
        frame, "y", ["x1", "x2"], ["firm", "year"], method="both"
    )
    report = capsys.readouterr().out
    assert "Panel Estimation Methods: FIXONE and RANONE" in report
    assert "Hausman Test for Random Effects" in report
    assert re.search(r"DF:\s+2", report)
    assert re.search(r"Value:\s+[0-9]", report)
    assert re.search(r"Pr > ChiSq:\s+[0-9]", report)

    # A standalone HAUSMAN request is accepted as a small teaching-friendly
    # alias for requesting both component fits.
    hausman_source = sas_source(frame, "panel", "pooled").replace(
        "output out=panel_scores", "hausman;\n  output out=panel_scores"
    )
    assert "_r.proc_panel_fit" in compile_only(hausman_source)


def test_panel_pipeline_and_tscsreg_alias_write_output():
    frame = panel_data(seed=9, n_firms=20, periods=6)
    datasets = run_sas(sas_source(frame, "panel", "fixone"))
    scored = datasets["panel_scores"]
    assert len(scored) == len(frame)
    assert scored["predicted"].notna().all()
    assert "_r.proc_panel_fit" in compile_only(sas_source(frame, "panel", "fixone"))

    alias_source = sas_source(frame, "tscsreg", "ranone")
    assert "_r.proc_panel_fit" in compile_only(alias_source)
    alias_scored = run_sas(alias_source)["panel_scores"]
    assert alias_scored["predicted"].notna().all()


def test_panel_fixone_is_invariant_to_entity_level_shifts(capsys):
    frame = panel_data(seed=10, n_firms=18, periods=6)
    shifted = frame.copy()
    effects = {
        firm: (index + 1) * 17.0
        for index, firm in enumerate(sorted(shifted["firm"].unique()))
    }
    shifted["y"] += shifted["firm"].map(effects)
    first = _r.proc_panel_fit(
        frame, "y", ["x1", "x2"], ["firm", "year"], method="fixone"
    )
    second = _r.proc_panel_fit(
        shifted, "y", ["x1", "x2"], ["firm", "year"], method="fixone"
    )
    assert first is None and second is None
    report = capsys.readouterr().out
    assert report.count("x1") >= 2
    # The two printed FIXONE estimates are invariant to arbitrary entity-level
    # shifts; the second run is the shifted-data result.
    x1_rows = re.findall(r"^x1\s+([-+]?\d+(?:\.\d*)?)", report, re.M)
    assert len(x1_rows) == 2
    assert float(x1_rows[0]) == pytest.approx(float(x1_rows[1]), abs=1e-7)


def test_panel_rejects_time_parks_gmm_and_dynamic_options():
    base = """
data s;
  input firm year x1 y;
  datalines;
F1 2000 0 1
F1 2001 1 2
F2 2000 0 2
F2 2001 1 3
F3 2000 0 2
F3 2001 1 3
;
run;
"""
    cases = [
        ("fixonetime", "time"),
        ("fixtwo", "time"),
        ("rantwo", "time"),
        ("parks", "parks"),
        ("gmm1", "gmm"),
        ("dynamic", "dynamic"),
        ("lag", "dynamic"),
    ]
    for option, pattern in cases:
        source = base + (
            "proc panel data=s; id firm year; model y=x1 / "
            f"{option}; run;"
        )
        with pytest.raises(CodegenError, match=re.compile(pattern, re.I)):
            compile_only(source)


def test_panel_rejects_time_id_as_regressor_and_bad_id_statements():
    base = """
data s;
  input firm year x1 y;
  datalines;
F1 2000 0 1
F1 2001 1 2
F2 2000 0 2
F2 2001 1 3
F3 2000 0 2
F3 2001 1 3
;
run;
"""
    cases = [
        "id firm; model y=x1 / fixone;",
        "id firm firm; model y=x1 / fixone;",
        "id firm year; model y=year / fixone;",
    ]
    for statements in cases:
        with pytest.raises(CodegenError):
            compile_only(base + "proc panel data=s; " + statements + " run;")

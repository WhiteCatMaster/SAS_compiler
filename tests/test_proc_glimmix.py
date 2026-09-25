"""Focused tests for the binary/Poisson PROC GLIMMIX subset."""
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
    exec(compile(code, "<test_proc_glimmix>", "exec"), namespace)
    return namespace["_DS"]


def compile_only(source: str) -> str:
    return generate(parse(MacroProcessor().expand(source)))


def binary_panel(seed: int = 20260925, n_subjects: int = 28, per: int = 7):
    rng = np.random.default_rng(seed)
    rows = []
    for subject in range(n_subjects):
        effect = rng.normal(0.0, 0.55)
        for _visit in range(per):
            x1 = rng.normal()
            x2 = rng.normal()
            eta = -0.25 + 0.9 * x1 - 0.55 * x2 + effect
            rows.append((f"S{subject:02d}", x1, x2, int(rng.logistic() < eta)))
    return pd.DataFrame(rows, columns=["subject", "x1", "x2", "y"])


def poisson_panel(seed: int = 20260926, n_subjects: int = 24, per: int = 7):
    rng = np.random.default_rng(seed)
    rows = []
    for subject in range(n_subjects):
        effect = rng.normal(0.0, 0.35)
        for _visit in range(per):
            x1 = rng.normal()
            x2 = rng.normal()
            eta = 0.15 + 0.75 * x1 - 0.35 * x2 + effect
            rows.append((f"S{subject:02d}", x1, x2, int(rng.poisson(np.exp(eta)))))
    return pd.DataFrame(rows, columns=["subject", "x1", "x2", "y"])


def sas_source(frame: pd.DataFrame, dist: str = "binary") -> str:
    rows = "\n".join(
        f"{row.subject} {row.x1:.10g} {row.x2:.10g} {int(row.y)}"
        for row in frame.itertuples(index=False)
    )
    return f"""
data glim_demo;
  input subject $ x1 x2 y;
  datalines;
{rows}
;
run;
proc glimmix data=glim_demo;
  class subject;
  model y = x1 x2 / dist={dist} link={'logit' if dist == 'binary' else 'log'};
  random intercept / subject=subject;
  output out=glim_scores p=predicted;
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


def test_glimmix_binary_recovers_fixed_effects_and_reports_model(capsys):
    frame = binary_panel()
    result = _r.proc_glimmix_fit(
        frame, "y", ["x1", "x2"], "subject", dist="binary", link="logit"
    )
    assert result is None
    report = capsys.readouterr().out
    assert "The GLIMMIX Procedure" in report
    assert "Distribution: Binary" in report
    assert "Link Function: Logit" in report
    assert "single random intercept" in report
    assert estimate(report, "x1") == pytest.approx(0.9, abs=0.35)
    assert estimate(report, "x2") == pytest.approx(-0.55, abs=0.35)


def test_glimmix_binary_full_pipeline_writes_fitted_probabilities():
    frame = binary_panel(seed=12, n_subjects=22, per=6)
    datasets = run_sas(sas_source(frame, "binary"))
    scored = datasets["glim_scores"]
    assert len(scored) == len(frame)
    assert list(scored.columns) == ["subject", "x1", "x2", "y", "predicted"]
    assert scored["subject"].tolist() == frame["subject"].tolist()
    assert scored["predicted"].between(0.0, 1.0).all()
    assert scored["predicted"].notna().all()


def test_glimmix_poisson_uses_poisson_bayes_glm_and_recovers_slopes(capsys):
    frame = poisson_panel(seed=19, n_subjects=25, per=7)
    result = _r.proc_glimmix_fit(
        frame, "y", ["x1", "x2"], "subject", dist="poisson", link="log"
    )
    assert result is None
    report = capsys.readouterr().out
    assert "Distribution: Poisson" in report
    assert "Link Function: Log" in report
    assert estimate(report, "x1") == pytest.approx(0.75, abs=0.25)
    assert estimate(report, "x2") == pytest.approx(-0.35, abs=0.25)


def test_glimmix_poisson_pipeline_output_is_nonnegative_mean():
    frame = poisson_panel(seed=7, n_subjects=20, per=6)
    datasets = run_sas(sas_source(frame, "poisson"))
    scored = datasets["glim_scores"]
    assert (scored["predicted"] >= 0).all()
    assert np.isfinite(scored["predicted"]).all()


def test_glimmix_missing_rows_are_deleted_jointly_and_keep_input_order(capsys):
    frame = binary_panel(seed=33, n_subjects=16, per=5)
    frame.loc[2, "x1"] = np.nan
    frame.loc[17, "y"] = np.nan
    scored = _r.proc_glimmix_fit(
        frame, "y", ["x1", "x2"], "subject", dist="binary",
        out_stats={"p": ["fit"]},
    )
    assert scored.index.tolist() == [
        i for i in range(len(frame)) if i not in (2, 17)
    ]
    assert "Observations Excluded: 2" in capsys.readouterr().out


def test_glimmix_rejects_normal_class_effects_and_r_side_covariance():
    base = """
data s;
  input subject x1 x2 y;
  datalines;
1 0 0 1
1 1 0 0
2 0 1 1
2 1 1 1
3 0 0 0
3 1 0 1
;
run;
"""
    cases = [
        ("class subject; model y=x1 / dist=normal; random intercept / subject=subject;", "NORMAL|MIXED"),
        ("class subject other; model y=x1 / dist=binary; random intercept / subject=subject;", "CLASS"),
        ("class subject; model y=subject / dist=binary; random intercept / subject=subject;", "CLASS effect|response|predictor"),
        ("class subject; model y=x1 / dist=binary; random intercept / subject=subject cov(un);", "covariance"),
        ("class subject; model y=x1 / dist=binary; random intercept / subject=subject; repeated subject=subject / type=un;", "REPEATED"),
    ]
    for statements, pattern in cases:
        source = base + "proc glimmix data=s; " + statements + " run;"
        with pytest.raises(CodegenError, match=re.compile(pattern, re.I)):
            compile_only(source)


def test_glimmix_rejects_unsupported_output_and_data_options():
    base = """
data s;
  input subject x1 y;
  datalines;
1 0 1
1 1 0
2 0 1
2 1 1
;
run;
"""
    cases = [
        "class subject; model y=x1 / dist=binary; random intercept / subject=subject; output p=fit;",
        "class subject; model y=x1 / dist=binary; random intercept / subject=subject; output out=o p=;",
        "class subject; model y=x1 / dist=binary; random intercept / subject=subject; output out=o r=resid;",
    ]
    for statements in cases:
        with pytest.raises(CodegenError):
            compile_only(base + "proc glimmix data=s; " + statements + " run;")
    with pytest.raises(CodegenError, match="DATA= options"):
        compile_only(
            base
            + "proc glimmix data=s(keep=y); class subject; model y=x1 / dist=binary; "
            "random intercept / subject=subject; run;"
        )

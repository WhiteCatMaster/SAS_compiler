"""Tests for the focused PROC HPMIXED random-intercept subset."""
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
    expanded = MacroProcessor().expand(source)
    program = parse(expanded)
    code = generate(program)
    namespace: dict = {}
    exec(compile(code, "<test_proc_hpmixed>", "exec"), namespace)
    return namespace["_DS"]


def grouped_data(seed: int = 20260924, n_subjects: int = 18, per: int = 7):
    rng = np.random.default_rng(seed)
    rows = []
    for subject in range(n_subjects):
        effect = rng.normal(0.0, 2.5)
        for _ in range(per):
            x = rng.uniform(-2.0, 2.0)
            y = 1.25 + 0.8 * x + effect + rng.normal(0.0, 0.7)
            rows.append((f"S{subject}", x, y))
    return pd.DataFrame(rows, columns=["subject", "x", "y"])


def sas_data_source(frame: pd.DataFrame) -> str:
    rows = "\n".join(
        f"{row.subject} {row.x:.12g} {row.y:.12g}"
        for row in frame.itertuples(index=False)
    )
    return f"""
data work.mixed;
  input subject $ x y;
  datalines;
{rows}
;
run;
"""


def test_hpmixed_reports_fit_components_and_scores_fields(capsys):
    frame = grouped_data()
    datasets = run_sas(
        sas_data_source(frame)
        + """
proc hpmixed data=work.mixed method=ml;
  class subject;
  model y = x;
  random intercept / subject=subject;
  output out=scored predicted=fit residual=resid blup=effect;
run;
"""
    )
    report = capsys.readouterr().out
    assert "The HPMIXED Procedure" in report
    assert "Mixed Linear Model" in report
    assert "Method: ML" in report
    assert "Convergence: converged" in report
    assert "Converged: Yes" in report
    assert "Parameter Estimates (Fixed Effects)" in report
    assert "Variance Components" in report
    assert "Subject Variance" in report and "Residual Variance" in report
    assert "Number of Subjects: 18" in report
    assert "Fitted Values" in report

    scored = datasets["scored"]
    assert list(scored.columns) == ["subject", "x", "y", "fit", "resid", "effect"]
    assert len(scored) == len(frame)
    assert scored["fit"].notna().all()
    assert scored["resid"].notna().all()
    assert np.allclose(scored["resid"], scored["y"] - scored["fit"])
    # A scalar random-intercept BLUP is constant within each subject.
    assert (scored.groupby("subject")["effect"].nunique() == 1).all()


def test_hpmixed_default_is_reml_and_direct_runtime_accepts_both_methods(capsys):
    frame = grouped_data(seed=11, n_subjects=16, per=8)
    _r.proc_hpmixed_fit(frame, "y", ["x"], "subject", method="REML")
    reml_report = capsys.readouterr().out
    assert "Method: REML" in reml_report

    _r.proc_hpmixed_fit(frame, "y", ["x"], "subject", method="ML")
    ml_report = capsys.readouterr().out
    assert "Method: ML" in ml_report
    assert "Converged: Yes" in ml_report


def test_hpmixed_intercept_only_model_is_supported(capsys):
    frame = grouped_data(seed=5, n_subjects=14, per=6)
    datasets = run_sas(
        sas_data_source(frame)
        + """
proc hpmixed data=work.mixed;
  class subject;
  model y =;
  random intercept / subject=subject;
  output out=scored p=fit;
run;
"""
    )
    assert datasets["scored"]["fit"].notna().all()
    assert "Intercept" in capsys.readouterr().out


def test_hpmixed_missing_rows_are_deleted_and_output_keeps_input_order():
    frame = grouped_data(seed=8, n_subjects=12, per=6)
    frame.loc[3, "x"] = np.nan
    frame.loc[17, "y"] = np.nan
    scored = run_sas(
        sas_data_source(frame)
        + """
proc hpmixed data=work.mixed;
  class subject;
  model y = x;
  random intercept / subject=subject;
  output out=scored predicted=fit;
run;
"""
    )["scored"]
    assert len(scored) == len(frame) - 2
    assert scored.index.tolist() == [i for i in range(len(frame)) if i not in (3, 17)]


def test_hpmixed_where_obs_firstobs_and_data_options_are_applied():
    frame = grouped_data(seed=9, n_subjects=12, per=5)
    source = sas_data_source(frame)
    scored = run_sas(
        source
        + """
proc hpmixed data=work.mixed(where=(x >= 0)) firstobs=3 obs=9;
  class subject;
  model y = x;
  random intercept / subject=subject;
  output out=scored predicted=fit;
run;
"""
    )["scored"]
    assert len(scored) == 9
    assert scored["x"].to_numpy() == pytest.approx(
        frame.loc[(frame["x"] >= 0), "x"].reset_index(drop=True).iloc[2:11].to_numpy()
    )

    statement_scored = run_sas(
        source
        + """
proc hpmixed data=work.mixed;
  class subject;
  model y = x;
  random intercept / subject=subject;
  where x >= 0;
  output out=scored predicted=fit;
run;
"""
    )["scored"]
    assert statement_scored["x"].to_numpy() == pytest.approx(
        frame.loc[frame["x"] >= 0, "x"].to_numpy()
    )


def test_hpmixed_output_aliases_and_empty_output_copy():
    frame = grouped_data(seed=12, n_subjects=12, per=6)
    source = sas_data_source(frame)
    scored = run_sas(
        source
        + """
proc hpmixed data=work.mixed;
  class subject;
  model y = x;
  random intercept / subject=subject;
  output out=scored p=p1 predicted=p2 r=r1 residual=r2 blup=b1 blup=b2;
run;
"""
    )["scored"]
    assert list(scored.columns[-6:]) == ["p1", "p2", "r1", "r2", "b1", "b2"]
    assert np.allclose(scored["p1"], scored["p2"])
    assert np.allclose(scored["r1"], scored["r2"])
    assert np.allclose(scored["b1"], scored["b2"])

    copied = run_sas(
        source
        + """
proc hpmixed data=work.mixed;
  class subject;
  model y = x;
  random intercept / subject=subject;
  output out=copied;
run;
"""
    )["copied"]
    assert list(copied.columns) == ["subject", "x", "y"]


def test_hpmixed_compile_rejects_unsupported_statements_and_options():
    frame = grouped_data(seed=13, n_subjects=10, per=5)
    base = sas_data_source(frame)
    cases = [
        ("model y = x; random intercept / subject=subject;", "CLASS"),
        ("class subject; random intercept / subject=subject;", "MODEL"),
        ("class subject; model y = x;", "RANDOM"),
        ("class subject; model y = x; random intercept / subject=subject; random intercept / subject=subject;", "one RANDOM"),
        ("class subject other; model y = x; random intercept / subject=subject;", "CLASS"),
        ("class subject; model y = x * z; random intercept / subject=subject;", "interactions"),
        ("class subject; model y = subject; random intercept / subject=subject;", "CLASS effect"),
        ("class subject; model y = x / ddfm=satterth; random intercept / subject=subject;", "MODEL option"),
        ("class subject; model y = x; random intercept / subject=subject; lsmeans x;", "LSMEANS"),
        ("class subject; model y = x; random intercept / subject=subject; output out=o covb=c;", "OUTPUT statistic"),
        ("class subject; model y = x; random x / subject=subject;", "RANDOM"),
        ("class subject; model y = x; random intercept / subject=other;", "match"),
    ]
    for statements, pattern in cases:
        source = base + "proc hpmixed data=work.mixed; " + statements + " run;"
        with pytest.raises(CodegenError, match=re.compile(pattern, re.I)):
            run_sas(source)

    with pytest.raises(CodegenError, match="METHOD"):
        run_sas(base + "proc hpmixed data=work.mixed method=gls; class subject; model y=x; random intercept / subject=subject; run;")
    with pytest.raises(CodegenError, match="unsupported PROC option"):
        run_sas(base + "proc hpmixed data=work.mixed covb=o; class subject; model y=x; random intercept / subject=subject; run;")
    with pytest.raises(CodegenError, match="OUT="):
        run_sas(base + "proc hpmixed data=work.mixed; class subject; model y=x; random intercept / subject=subject; output p=p; run;")


def test_hpmixed_runtime_rejects_nonfinite_rank_and_insufficient_data():
    frame = grouped_data(seed=14, n_subjects=10, per=5)
    nonfinite = frame.copy()
    nonfinite.loc[0, "x"] = np.inf
    with pytest.raises(RuntimeError, match="non-finite"):
        _r.proc_hpmixed_fit(nonfinite, "y", ["x"], "subject")

    constant = frame.copy()
    constant["x"] = 1.0
    with pytest.raises(RuntimeError, match="rank deficient"):
        _r.proc_hpmixed_fit(constant, "y", ["x"], "subject")

    too_small = frame.iloc[:2].copy()
    with pytest.raises(RuntimeError, match="too few complete observations"):
        _r.proc_hpmixed_fit(too_small, "y", ["x"], "subject")

    one_subject = grouped_data(seed=15, n_subjects=1, per=12)
    with pytest.raises(RuntimeError, match="fewer than 2"):
        _r.proc_hpmixed_fit(one_subject, "y", ["x"], "subject")

    with pytest.raises(RuntimeError, match="numeric"):
        _r.proc_hpmixed_fit(
            frame.assign(x=frame["x"].astype(str)), "y", ["x"], "subject"
        )

"""Focused tests for the repeated-measures PROC GEE subset."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2

from sas_compiler import compile_source
from sas_compiler import runtime as _r
from sas_compiler.codegen import CodegenError, generate
from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import ParseError, parse


def run_sas(source: str) -> dict:
    code = compile_source(source)
    namespace: dict = {}
    exec(compile(code, "<test_proc_gee>", "exec"), namespace)
    return namespace["_DS"]


def compile_only(source: str) -> str:
    return generate(parse(MacroProcessor().expand(source)))


def continuous_data(seed: int = 20260924) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for subject in range(30):
        subject_effect = rng.normal(0.0, 1.0)
        subject_x = rng.normal()
        for visit in range(5):
            x = subject_x + 0.25 * visit + rng.normal(0.0, 0.35)
            y = 1.0 + 0.8 * x + subject_effect + rng.normal(0.0, 0.5)
            rows.append((subject, x, y))
    return pd.DataFrame(rows, columns=["subject", "x", "y"])


def binary_data(seed: int = 81) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for subject in range(30):
        for _visit in range(4):
            x = rng.normal()
            eta = -0.15 + 0.9 * x
            rows.append((f"S{subject:02d}", x, int(eta + rng.normal() >= 0.0)))
    return pd.DataFrame(rows, columns=["subject", "x", "y"])


def parameter_row(report: str, name: str) -> list[float]:
    match = re.search(
        rf"^{re.escape(name)}\s+"
        r"([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)\s+"
        r"([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)\s+"
        r"([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)\s+"
        r"([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)",
        report,
        re.M,
    )
    assert match, f"could not find GEE parameter row {name!r} in:\n{report}"
    return [float(value) for value in match.groups()]


def sas_rows(df: pd.DataFrame) -> str:
    return "\n".join(
        f"{row.subject:.10g} {row.x:.10g} {row.y:.10g}"
        for row in df.itertuples(index=False)
    )


def test_numeric_gee_report_uses_sandwich_uncertainty_and_working_correlation(capsys):
    data = continuous_data()

    result = _r.proc_gee_fit(
        data,
        "y",
        ["x"],
        "subject",
        dist="normal",
        link="identity",
        corr="exchangeable",
    )
    assert result is None
    report = capsys.readouterr().out

    estimate, std_error, wald, p_value = parameter_row(report, "x")
    assert 0.6 < estimate < 1.1
    assert std_error > 0.0
    assert p_value == pytest.approx(chi2.sf(wald, 1), rel=1e-8, abs=1e-12)
    assert "The GEE Procedure" in report
    assert "Distribution: Normal" in report
    assert "Link Function: Identity" in report
    assert "Working Correlation: Exchangeable" in report
    assert "30 clusters" in report
    assert "Working Correlation Estimate:" in report
    assert "Scale:" in report
    assert "empirical (sandwich) standard errors" in report

    # Cross-check the numerical path against the same statsmodels estimator,
    # independently of generated Python.
    import statsmodels.api as sm
    from statsmodels.genmod.cov_struct import Exchangeable

    complete = data.dropna().copy()
    expected = sm.GEE(
        complete["y"].to_numpy(),
        sm.add_constant(complete[["x"]]),
        groups=complete["subject"].to_numpy(),
        family=sm.families.Gaussian(),
        cov_struct=Exchangeable(),
    ).fit(cov_type="robust")
    assert estimate == pytest.approx(float(expected.params["x"]), abs=2e-6)
    assert std_error == pytest.approx(float(expected.bse["x"]), abs=2e-6)


@pytest.mark.parametrize(
    "link,display",
    [("logit", "Logit"), ("probit", "Probit"), ("cloglog", "CLogLog")],
)
def test_binary_distribution_supports_logit_probit_and_cloglog(
    link, display, capsys
):
    data = binary_data()
    scored = _r.proc_gee_fit(
        data,
        "y",
        ["x"],
        "subject",
        dist="binomial",
        link=link,
        corr="exchangeable",
        out_stats={"p": ["prob"], "residual": ["resid"]},
    )
    report = capsys.readouterr().out

    estimate, std_error, wald, p_value = parameter_row(report, "x")
    assert estimate > 0.45
    assert std_error > 0.0
    assert p_value == pytest.approx(chi2.sf(wald, 1), rel=1e-8, abs=1e-12)
    assert "Distribution: Binomial" in report
    assert f"Link Function: {display}" in report
    assert scored["prob"].between(0.0, 1.0).all()
    assert np.allclose(scored["resid"], scored["y"] - scored["prob"])


@pytest.mark.parametrize(
    "correlation,label",
    [
        ("independent", "Independent"),
        ("exchangeable", "Exchangeable"),
        ("ar1", "Autoregressive(1)"),
    ],
)
def test_supported_working_correlations_fit_and_report(
    correlation, label, capsys
):
    data = continuous_data(seed=31)
    _r.proc_gee_fit(
        data, "y", ["x"], "subject", corr=correlation
    )
    report = capsys.readouterr().out
    assert f"Working Correlation: {label}" in report
    assert "Wald Chi-Sq" in report
    assert "Pr > ChiSq" in report
    if correlation == "independent":
        assert "Working Correlation Estimate: not applicable" in report
    else:
        assert "Working Correlation Estimate:" in report
        assert "Working Correlation Estimate: ." not in report
    if correlation == "ar1":
        assert "retained input order within each subject" in report


def test_full_compile_run_pipeline_output_uses_marginal_fitted_values(capsys):
    data = continuous_data(seed=12)
    source = f"""
data longitudinal;
  input subject x y;
  datalines;
{sas_rows(data)}
;
run;
proc gee data=longitudinal;
  class subject;
  model y = x / dist=normal link=identity;
  repeated subject=subject / type=exch;
  output out=gee_scores p=pred residual=resid;
run;
"""
    datasets = run_sas(source)
    report = capsys.readouterr().out
    scored = datasets["gee_scores"]

    assert "_r.proc_gee_fit" in compile_source(source)
    assert scored["subject"].tolist() == data["subject"].tolist()
    assert np.allclose(scored["x"], data["x"])
    assert list(scored.columns[-2:]) == ["pred", "resid"]
    assert np.allclose(scored["resid"], scored["y"] - scored["pred"])
    estimate = parameter_row(report, "x")[0]
    expected = data["y"].mean() + estimate * (
        data["x"] - data["x"].mean()
    )
    assert np.allclose(scored["pred"], expected, atol=2e-6)
    assert "The GEE Procedure" in report


def test_complete_pipeline_accepts_binary_probit_and_prints_output_dataset(capsys):
    data = binary_data(seed=9)
    source = f"""
data longitudinal;
  input subject $ x y;
  datalines;
{chr(10).join(f"{r.subject} {r.x:.10g} {r.y}" for r in data.itertuples(index=False))}
;
run;
proc gee data=longitudinal;
  class subject;
  model y = x / d=bin link=probit;
  repeated subject=subject / type=ar(1);
  output out=prob_scores predicted=prob r=resid;
run;
"""
    scored = run_sas(source)["prob_scores"]
    report = capsys.readouterr().out
    assert "Distribution: Binomial" in report
    assert "Link Function: Probit" in report
    assert len(scored) == len(data)
    assert scored["prob"].between(0.0, 1.0).all()
    assert np.allclose(scored["resid"], scored["y"] - scored["prob"])


def test_missing_values_are_deleted_jointly_and_output_keeps_input_order(capsys):
    data = pd.DataFrame({
        "subject": [1, 1, 1, 2, 2, 2, 3, 3, np.nan, 4, 4, 4],
        "x": [0.0, 1.0, np.nan, 0.0, 1.0, 2.0, 0.0, np.nan, 2.0, 0.0, 1.0, 2.0],
        "y": [1.0, 2.0, 3.0, 2.0, np.nan, 4.0, 0.0, 1.0, 2.0, 1.0, 2.0, 3.0],
    })
    scored = _r.proc_gee_fit(
        data,
        "y",
        ["x"],
        "subject",
        corr="independent",
        out_stats={"p": ["fit"], "r": ["resid"]},
    )
    report = capsys.readouterr().out
    assert scored.index.tolist() == [0, 1, 3, 5, 6, 9, 10, 11]
    assert "Observations Excluded: 4" in report
    assert np.allclose(scored["resid"], scored["y"] - scored["fit"])


def test_data_options_filter_before_observation_window_and_where_statement():
    rows = "\n".join(
        f"{i % 3 + 1} {i} {2 * i + 1 + (0.2 if i % 2 else -0.2)}"
        for i in range(10)
    )
    source = f"""
data src;
  input subject x y;
  datalines;
{rows}
;
run;
proc gee data=src(where=(x >= 2) firstobs=2 obs=5);
  class subject;
  model y = x;
  repeated subject=subject;
  output out=filtered p=fit;
run;
"""
    scored = run_sas(source)["filtered"]
    assert scored["x"].tolist() == [3.0, 4.0, 5.0, 6.0, 7.0]
    assert scored["fit"].notna().all()


def test_intercept_only_model_and_character_subject_are_supported(capsys):
    data = pd.DataFrame({
        "sid": [f"s{i}" for i in range(12) for _ in range(2)],
        "y": [float(i % 3) for i in range(12) for _ in range(2)],
    })
    _r.proc_gee_fit(data, "y", [], "sid")
    report = capsys.readouterr().out
    assert "12 clusters" in report
    assert re.search(r"^Intercept\s+", report, re.M)
    assert len(parameter_row(report, "Intercept")) == 4


def test_invalid_runtime_data_fail_clearly():
    continuous = continuous_data(seed=2)
    with pytest.raises(RuntimeError, match="fewer than 2 distinct"):
        _r.proc_gee_fit(continuous[continuous.subject == 1], "y", ["x"], "subject")
    with pytest.raises(RuntimeError, match="too few complete subject clusters"):
        _r.proc_gee_fit(
            continuous[continuous.subject.isin([1, 2])], "y", ["x"], "subject"
        )

    constant_x = continuous.copy()
    constant_x["x"] = 1.0
    with pytest.raises(RuntimeError, match="rank deficient"):
        _r.proc_gee_fit(constant_x, "y", ["x"], "subject")

    nonnumeric = continuous.copy()
    nonnumeric["x"] = ["bad"] * len(nonnumeric)
    with pytest.raises(RuntimeError, match="must be numeric"):
        _r.proc_gee_fit(nonnumeric, "y", ["x"], "subject")

    all_binary = continuous.copy()
    all_binary["y"] = 2.0
    with pytest.raises(RuntimeError, match="only numeric 0/1"):
        _r.proc_gee_fit(
            all_binary, "y", ["x"], "subject", dist="binomial", link="logit"
        )

    invalid_correlation = pd.DataFrame({
        "subject": [1, 1, 2, 2, 3, 3, 4, 4],
        "x": [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        "y": [1.0, 2.0, 2.0, 4.0, 0.0, 1.0, 1.0, 3.0],
    })
    with pytest.raises(
        RuntimeError, match="working-correlation parameter is not valid"
    ):
        _r.proc_gee_fit(
            invalid_correlation, "y", ["x"], "subject", corr="exchangeable"
        )

    no_complete = continuous.head(4).copy()
    no_complete["y"] = np.nan
    with pytest.raises(RuntimeError, match="no complete observations"):
        _r.proc_gee_fit(no_complete, "y", ["x"], "subject")


def test_required_statements_and_explicit_subject_identity_are_validated():
    base_rows = "1 0 1\n1 1 2\n2 0 2\n2 1 3\n3 0 0\n3 1 1\n"
    base = f"data src; input subject x y; datalines;\n{base_rows}; run;\n"
    cases = [
        (
            "proc gee data=src; model y=x; repeated subject=subject; run;",
            "CLASS",
        ),
        (
            "proc gee data=src; class subject; repeated subject=subject; run;",
            "MODEL",
        ),
        (
            "proc gee data=src; class subject; model y=x; run;",
            "REPEATED",
        ),
        (
            "proc gee data=src; class subject; model y=x; repeated subject; run;",
            "SUBJECT",
        ),
        (
            "proc gee data=src; class subject; model y=x; "
            "repeated subject=subject(center); run;",
            "SUBJECT|compound",
        ),
    ]
    for proc, pattern in cases:
        with pytest.raises(CodegenError, match=pattern):
            compile_only(base + proc + "\n")

    with pytest.raises(CodegenError, match="CLASS"):
        compile_only(base + "proc gee data=src; id subject; model y=x; repeated subject=subject; run;\n")


def test_unsupported_model_distribution_link_and_model_options_are_rejected():
    base_rows = "1 0 1\n1 1 2\n2 0 2\n2 1 3\n3 0 0\n3 1 1\n"
    base = f"data src; input subject x y; datalines;\n{base_rows}; run;\n"
    cases = [
        ("model y=x / dist=poisson;", "DIST"),
        ("model y=x / dist=normal link=logit;", "NORMAL"),
        ("model y=x / dist=bin link=identity;", "BINOMIAL"),
        ("model y=x / link=power(-1);", "MODEL|LINK"),
        ("model y=x / noint;", "MODEL"),
        ("model y=x / offset=exposure;", "MODEL"),
        ("model y $ = x;", "response|numeric"),
        ("model y = x1*x2;", "predictors|variable"),
    ]
    for model, pattern in cases:
        source = base + (
            "proc gee data=src; class subject; "
            f"{model} repeated subject=subject; run;\n"
        )
        with pytest.raises(CodegenError, match=pattern):
            compile_only(source)


def test_unsupported_repeated_correlations_options_and_statements_are_rejected():
    base_rows = "1 0 1\n1 1 2\n2 0 2\n2 1 3\n3 0 0\n3 1 1\n"
    base = f"data src; input subject x y; datalines;\n{base_rows}; run;\n"
    cases = [
        ("repeated subject=subject / type=unstr;", "working correlation"),
        ("repeated subject=subject / type=mdep(2);", "REPEATED|TYPE"),
        ("repeated subject=subject / type=exch corr=ind;", "TYPE"),
        ("repeated subject=subject / corrw;", "REPEATED|CORRW"),
        ("repeated subject=subject / within=visit;", "REPEATED|WITHIN"),
        ("weight wt;", "WEIGHT"),
        ("freq wt;", "FREQ"),
    ]
    for repeated, pattern in cases:
        source = base + (
            "proc gee data=src; class subject; model y=x; "
            f"{repeated} run;\n"
        )
        with pytest.raises(CodegenError, match=pattern):
            compile_only(source)


def test_output_requires_supported_stats_and_explicit_out_dataset():
    base_rows = "1 0 1\n1 1 2\n2 0 2\n2 1 3\n3 0 0\n3 1 1\n"
    base = f"data src; input subject x y; datalines;\n{base_rows}; run;\n"
    cases = [
        ("output out=o;", "at least one"),
        ("output p=fit;", "OUT="),
        ("output out=o xbeta=xb;", "OUTPUT statistic"),
        ("output out=o p=;", "output variable name"),
    ]
    for output, pattern in cases:
        source = base + (
            "proc gee data=src; class subject; model y=x; "
            f"repeated subject=subject; {output} run;\n"
        )
        with pytest.raises(CodegenError, match=pattern):
            compile_only(source)


def test_unsupported_proc_and_dataset_options_are_not_silently_ignored():
    base_rows = "1 0 1\n1 1 2\n2 0 2\n2 1 3\n3 0 0\n3 1 1\n"
    base = f"data src; input subject x y; datalines;\n{base_rows}; run;\n"
    statements = "class subject; model y=x; repeated subject=subject;"
    with pytest.raises(CodegenError, match="PROC option.*DESCENDING"):
        compile_only(base + f"proc gee data=src descending; {statements} run;\n")
    with pytest.raises(CodegenError, match="DATA= options.*other dataset options"):
        compile_only(base + f"proc gee data=src(keep=y); {statements} run;\n")

    with pytest.raises((ParseError, CodegenError), match="CLASS"):
        compile_only(
            base
            + "proc gee data=src; class subject(group); model y=x; "
            "repeated subject=subject; run;\n"
        )
